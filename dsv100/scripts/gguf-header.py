#!/usr/bin/env python3
"""gguf-header.py PATH: dump a GGUF header without touching tensor data.

The gguf package's GGUFReader mmaps the file and materialises arrays, so it fails
on a partially downloaded shard. The header sits at the very start of the file
(magic, version, counts, metadata, then one record per tensor), so a few MiB is
enough to answer "does this shard contain the engram hash tensors" long before
the download finishes.

Prints: version, split metadata, tensor count, the block range, any engram
tensors, and the first few tensor names. Exits 1 if the header is truncated.
"""
import struct
import sys

# GGUF metadata value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
SCALAR = {
    U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
    F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d",
}
TYPE_NAME = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16",
}


class Truncated(Exception):
    pass


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise Truncated("wanted %d bytes, got %d" % (n, len(b)))
        return b

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.unpack("<Q")
        if n > 64 << 20:
            raise Truncated("implausible string length %d" % n)
        return self.take(n).decode("utf-8", "replace")

    def value(self, vtype):
        if vtype in SCALAR:
            return self.unpack(SCALAR[vtype])
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            inner = self.unpack("<I")
            count = self.unpack("<Q")
            if inner == STRING:
                return [self.string() for _ in range(count)]
            if inner == ARRAY:
                raise Truncated("nested arrays unsupported")
            fmt = SCALAR.get(inner)
            if fmt is None:
                raise Truncated("array of type %d unsupported" % inner)
            size = struct.calcsize(fmt)
            return list(struct.unpack("<%d%s" % (count, fmt[1]),
                                      self.take(size * count)))
        raise Truncated("value type %d unsupported" % vtype)


def main(path):
    with open(path, "rb") as f:
        r = Reader(f)
        magic = r.take(4)
        if magic != b"GGUF":
            print("not a GGUF file (magic %r)" % magic)
            return 2
        version = r.unpack("<I")
        n_tensors = r.unpack("<Q")
        n_kv = r.unpack("<Q")
def parse(path):
    """Parse the header only. Returns a dict; raises Truncated on a short file."""
    with open(path, "rb") as f:
        r = Reader(f)
        magic = r.take(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file (magic %r)" % magic)
        version = r.unpack("<I")
        n_tensors = r.unpack("<Q")
        n_kv = r.unpack("<Q")

        split, arches = {}, []
        split, arches, kv = {}, [], {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.unpack("<I")
            val = r.value(vtype)
            kv[key] = val
            if key.startswith("split."):
                split[key] = val
            if key.startswith("general.architecture"):
                arches.append(val)

        names, types, blocks = [], {}, set()
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.unpack("<I")
            dims = [r.unpack("<Q") for _ in range(n_dims)]
            ttype = r.unpack("<I")
            r.unpack("<Q")  # offset into the data section, unused here
            names.append(name)
            types[name] = (TYPE_NAME.get(ttype, str(ttype)), dims)
            if name.startswith("blk."):
                part = name.split(".")[1]
                if part.isdigit():
                    blocks.add(int(part))

    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv,
            "split": split, "arch": arches[0] if arches else None,
            "names": names, "types": types, "blocks": blocks, "kv": kv}


def main(path):
    try:
        h = parse(path)
    except ValueError as e:
        print(e)
        return 2
    version, n_tensors, n_kv = h["version"], h["n_tensors"], h["n_kv"]
    split, names, types, blocks = h["split"], h["names"], h["types"], h["blocks"]
    print("version        %d" % version)
    print("tensors.count  %d (header claim)" % n_tensors)
    print("metadata pairs %d" % n_kv)
    print("architecture   %s" % (h["arch"] or "<none>"))
    for key in sorted(split):
        print("%-14s %s" % (key, split[key]))

    print("tensor infos   %d (actually parsed)" % len(names))
    if blocks:
        lo, hi = min(blocks), max(blocks)
        print("block range    %d..%d (%d blocks)" % (lo, hi, len(blocks)))

    eng = [n for n in names if "engram" in n]
    print("engram tensors %d%s" % (len(eng), (": " + ", ".join(eng[:8])) if eng else ""))
    for name in eng[:8]:
        tt, dims = types[name]
        print("   %-34s %-8s %s" % (name, tt, dims))

    print("first tensors  %s" % ", ".join(names[:6]))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--names":
        # Machine-readable: one tensor name per line, in header order. The human
        # output truncates to a few names, which is useless for set membership.
        if len(sys.argv) != 3:
            print("usage: gguf-header.py --names PATH", file=sys.stderr)
            raise SystemExit(2)
        try:
            for name in parse(sys.argv[2])["names"]:
                print(name)
        except Truncated as e:
            print("truncated header: %s" % e, file=sys.stderr)
            raise SystemExit(1)
        except ValueError as e:
            print(e, file=sys.stderr)
            raise SystemExit(2)
        raise SystemExit(0)
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        raise SystemExit(2)
    try:
        raise SystemExit(main(sys.argv[1]))
    except Truncated as e:
        print("truncated header: %s" % e, file=sys.stderr)
        raise SystemExit(1)
