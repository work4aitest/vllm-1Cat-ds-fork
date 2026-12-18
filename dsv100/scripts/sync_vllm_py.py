"""Sync the .py files of a source tree into the installed vllm package.

The deployment imports vllm from .venv-pp2/lib/python3.12/site-packages (env.sh
puts it first on PYTHONPATH and its guard rejects a source-tree vllm), so a
source edit has no effect until it is copied there. Compiled extensions (.so)
are not touched: this fork ships them in site-packages and the source tree has
only a placeholder.

Usage: sync_vllm_py.py <src-pp2> <site-packages> [--dry-run]
"""

import filecmp
import shutil
import sys
from pathlib import Path

src_root = Path(sys.argv[1])
pkg_root = Path(sys.argv[2]) / "vllm"
dry = "--dry-run" in sys.argv

copied, missing_src, same = [], [], 0

for src in sorted((src_root / "vllm").rglob("*.py")):
    rel = src.relative_to(src_root / "vllm")
    dst = pkg_root / rel
    if not dst.exists():
        missing_src.append(rel)
        continue
    if filecmp.cmp(src, dst, shallow=False):
        same += 1
        continue
    copied.append(rel)
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

# Files that exist only in the source tree (new modules) must be added.
added = []
for src in sorted((src_root / "vllm").rglob("*.py")):
    rel = src.relative_to(src_root / "vllm")
    if not (pkg_root / rel).exists():
        added.append(rel)
        if not dry:
            (pkg_root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, pkg_root / rel)

print(f"identical: {same}")
print(f"updated:   {len(copied)}")
for r in copied:
    print(f"  M {r}")
print(f"new:       {len(added)}")
for r in added:
    print(f"  A {r}")
if missing_src:
    print(f"source-only-missing-in-pkg-check: {len(missing_src)}")
if dry:
    print("(dry run)")
