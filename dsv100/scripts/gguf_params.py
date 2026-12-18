"""Sum parameter counts and per-tensor-type bytes across GGUF shards.

Reads only the header and tensor metadata; no tensor data is materialised, so
this runs in a second against a 129 GB model.
"""
import json
import struct
import sys
from collections import defaultdict

GGML_TYPE_SIZES = {
    # type id -> (block size in elements, bytes per block) for the types our
    # file actually uses. Unknown ids are reported rather than guessed.
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
}
TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4",
}


def read_string(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def read_kv(f, vtype):
    # GGUF metadata value types: 0 UINT8, 1 INT8, 2 UINT16, 3 INT16, 4 UINT32,
    # 5 INT32, 6 FLOAT32, 7 BOOL, 8 STRING, 9 ARRAY, 10 UINT64, 11 INT64, 12 FLOAT64.
    width = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if vtype in width:
        f.read(width[vtype])
        return None
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        (etype,) = struct.unpack("<I", f.read(4))
        (cnt,) = struct.unpack("<Q", f.read(8))
        vals = []
        for _ in range(cnt):
            v = read_kv(f, etype)
            if v is not None:
                vals.append(v)
        return vals
    raise ValueError(f"unknown kv type {vtype}")


def scan(path):
    out = {"path": path, "tensors": 0, "params": 0, "types": defaultdict(lambda: [0, 0])}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        (version,) = struct.unpack("<I", f.read(4))
        (n_tensors,) = struct.unpack("<Q", f.read(8))
        (n_kv,) = struct.unpack("<Q", f.read(8))
        for _ in range(n_kv):
            read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            read_kv(f, vtype)
        for _ in range(n_tensors):
            name = read_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            (ttype,) = struct.unpack("<I", f.read(4))
            (offset,) = struct.unpack("<Q", f.read(8))
            n = 1
            for d in dims:
                n *= d
            out["tensors"] += 1
            out["params"] += n
            rec = out["types"][ttype]
            rec[0] += 1
            rec[1] += n
            if ttype not in GGML_TYPE_SIZES:
                out.setdefault("unknown_types", set()).add(ttype)
        out["version"] = version
    return out


def main():
    total_p = 0
    total_types = defaultdict(lambda: [0, 0])
    for path in sys.argv[1:]:
        r = scan(path)
        total_p += r["params"]
        for t, (cnt, n) in r["types"].items():
            total_types[t][0] += cnt
            total_types[t][1] += n
        print(f"{path.rsplit('/', 1)[-1]}: v{r['version']} tensors={r['tensors']:,} params={r['params']:,}")
        if "unknown_types" in r:
            print(f"  UNKNOWN TYPE IDS: {sorted(r['unknown_types'])}")

    print(f"\nTOTAL params = {total_p:,}  ({total_p / 1e9:.2f} B)")
    print("\nby type:")
    for t, (cnt, n) in sorted(total_types.items(), key=lambda kv: -kv[1][1]):
        blk, size = GGML_TYPE_SIZES.get(t, (0, 0))
        bpw = 8.0 * size / blk if blk else float("nan")
        bytes_ = n / blk * size if blk else 0
        print(f"  {TYPE_NAMES.get(t, t):9s} tensors={cnt:5d} params={n:14,} bpw={bpw:5.2f} bytes={bytes_ / 1024**3:8.2f} GiB")


main()
