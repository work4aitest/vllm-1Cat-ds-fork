#!/usr/bin/env python3
"""verify-tensor-coverage.py MODEL_DIR [first_shard_gguf]

Prove the four GGUF shards jointly satisfy the engine's own tensor contract before
spending 3-4 minutes on a boot that would fail at load time.

The adapter's build_name_map() raises on any missing or extra tensor, on any shape
mismatch, and on an unsupported quantisation type for experts. That check runs only
after the model has been resolved, so a bad shard set costs a full start-up cycle to
discover. Here the same three conditions are evaluated from headers alone, using the
adapter's own expected_shapes() -- so the answer cannot drift from the engine's.

Header-only matters: a shard still being downloaded has no readable tensor data, but
its header (a few MiB) is complete and lists every name, dim, and type.

Usage:
  verify-tensor-coverage.py /opt/dsv100-models/gguf
  verify-tensor-coverage.py /opt/dsv100-models/gguf /path/to/-00001-of-00004.gguf

Exits 0 on a clean contract, 1 on any violation, 2 on a missing or unreadable shard.
"""
import glob
import importlib.util
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def load_header_parser():
    spec = importlib.util.spec_from_file_location(
        "gguf_header", os.path.join(HERE, "gguf-header.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    if not 2 <= len(argv) <= 3:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    model_dir = argv[1]
    anchor = argv[2] if len(argv) == 3 else None

    gh = load_header_parser()

    # Locate the shard set. The pipeline loader keys off the first shard, so anchor
    # on it and derive the rest from the same stem when one is given.
    if anchor:
        stem = anchor.split("-of-")[0].rsplit("-", 1)[0]
        pattern = stem + "-*-of-*.gguf"
    else:
        cands = sorted(glob.glob(os.path.join(model_dir, "*-00001-of-*.gguf")))
        if len(cands) != 1:
            print("expected exactly one *-00001-of-*.gguf in %s, found %d"
                  % (model_dir, len(cands)), file=sys.stderr)
            return 2
        pattern = cands[0].split("-of-")[0].rsplit("-", 1)[0] + "-*-of-*.gguf"
    paths = sorted(glob.glob(pattern))
    if not paths:
        print("no shards match %s" % pattern, file=sys.stderr)
        return 2

    names, shapes, types, seen_no = {}, {}, {}, {}
    names, shapes, types, seen_no = set(), {}, {}, {}
    for path in paths:
        try:
            h = gh.parse(path)
        except gh.Truncated as e:
            print("%s: header truncated (%s); shard still downloading?"
                  % (os.path.basename(path), e), file=sys.stderr)
            return 2
        except ValueError as e:
            print("%s: %s" % (os.path.basename(path), e), file=sys.stderr)
            return 2
        no = h["split"].get("split.no")
        if no is None:
            print("%s: no split.no metadata" % os.path.basename(path), file=sys.stderr)
            return 2
        if no in seen_no:
            print("%s: split.no %d already used by %s"
                  % (os.path.basename(path), no, seen_no[no]), file=sys.stderr)
            return 2
        seen_no[no] = os.path.basename(path)
        for n in h["names"]:
            shapes[n] = tuple(int(d) for d in h["types"][n][1])
            types[n] = h["types"][n][0]
        names.update(h["names"])
        print("  shard %s: split.no=%d tensors=%d"
              % (os.path.basename(path), no, len(h["names"])))

    # Ask the engine what it expects, through the same code path the loader uses.
    from vllm.model_executor.model_loader.gguf_adapters import get_gguf_adapter
    from vllm.transformers_utils.config import get_config

    cfg_path = os.environ.get("HF_CONFIG_PATH", "/opt/dsv100-models/base")
    cfg = get_config(cfg_path, trust_remote_code=True)
    adapter = get_gguf_adapter(cfg, tp_size=int(os.environ.get("TP_SIZE", "4")))
    if adapter is None:
        print("no GGUF adapter for this config; cannot verify", file=sys.stderr)
        return 2
    expected = adapter.expected

    missing = sorted(expected.keys() - names)
    extra = sorted(names - expected.keys())
    wrong_shape = sorted(
        (n, shapes[n], tuple(expected[n])) for n in expected.keys() & names
        if shapes[n] != tuple(expected[n]))

    expert_ids = {16, 17, 29}  # IQ2_XXS, IQ2_XS, IQ1_M
    id_of = {v: k for k, v in gh.TYPE_NAME.items()}
    bad_type = sorted((n, types[n]) for n in types
                      if "_exps.weight" in n and id_of.get(types[n]) not in expert_ids)
    gate_up_split = [
        (L, types.get("blk.%d.ffn_gate_exps.weight" % L),
            types.get("blk.%d.ffn_up_exps.weight" % L))
        for L in range(int(getattr(adapter.config, "num_hidden_layers", 40)))
        if types.get("blk.%d.ffn_gate_exps.weight" % L)
        != types.get("blk.%d.ffn_up_exps.weight" % L)]
    # Only meaningful for layers fully present; a missing shard is already reported
    # as `missing`, and comparing against None would double-report it here.
    gate_up_split = [
        (L, types["blk.%d.ffn_gate_exps.weight" % L],
            types["blk.%d.ffn_up_exps.weight" % L])
        for L in range(int(getattr(adapter.config, "num_hidden_layers", 40)))
        if "blk.%d.ffn_gate_exps.weight" % L in types
        and "blk.%d.ffn_up_exps.weight" % L in types
        and types["blk.%d.ffn_gate_exps.weight" % L]
        != types["blk.%d.ffn_up_exps.weight" % L]]

    ok = True

    def report(label, items, fmt="  %s"):
        nonlocal ok
        if not items:
            print("  %-22s OK" % label)
            return
        ok = False
        print("  %-22s FAIL (%d)" % (label, len(items)))
        for item in items[:8]:
            print(fmt % (item,))
        if len(items) > 8:
            print("    ... %d more" % (len(items) - 8))

    print()
    print("tensor contract (%d expected, %d present across %d shards)"
          % (len(expected), len(names), len(paths)))
    report("missing", missing)
    report("extra", extra)
    report("shape mismatch", ["%s gguf=%s expected=%s" % t for t in wrong_shape])
    report("expert quant type", ["%s is %s" % t for t in bad_type])
    report("gate/up format", ["layer %d: %s vs %s" % t for t in gate_up_split])

    if ok:
        hist = Counter(types[n] for n in types if "_exps.weight" in n)
        print("\ntensor coverage: OK")
        print("  expert formats: %s"
              % ", ".join("%s x%d" % (k, v) for k, v in sorted(hist.items())))
        return 0
    print("\ntensor coverage: FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv))
    except SystemExit:
        raise
    except Exception as e:
        print("verify-tensor-coverage: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        raise SystemExit(2)
