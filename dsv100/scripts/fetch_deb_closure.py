"""Download a deb plus its full runtime dependency closure, no root needed.

apt-get install --download-only needs the dpkg lock; apt-get download does not.
This resolves Depends: recursively with apt-cache and fetches every package, so
the output directory can be carried to an offline identical-Debian machine and
installed with `dpkg -i *.deb`.

Usage: fetch_deb_closure.py <outdir> <package> [package ...]
"""

import re
import subprocess
import sys
from pathlib import Path

outdir = Path(sys.argv[1])
roots = sys.argv[2:]
outdir.mkdir(parents=True, exist_ok=True)

seen: set[str] = set()
queue = list(roots)
plan: list[str] = []

while queue:
    name = queue.pop(0)
    if name in seen:
        continue
    seen.add(name)
    plan.append(name)
    # Depends: of the candidate version, as written by apt.
    rc = subprocess.run(
        ["apt-cache", "depends", "--no-recommends", "--no-suggests", name],
        capture_output=True,
        text=True,
    )
    for line in rc.stdout.splitlines():
        m = re.match(r"\s*\|?Depends:\s*(\S+)", line)
        if not m:
            continue
        dep = m.group(1)
        # Strip version constraints and arch qualifiers.
        dep = re.split(r"[(<:]", dep)[0].strip().rstrip(",")
        if not dep or dep in seen:
            continue
        # Skip virtual packages apt cannot download directly.
        if subprocess.run(
            ["apt-cache", "show", dep], capture_output=True
        ).returncode != 0:
            continue
        queue.append(dep)

print(f"closure: {len(plan)} packages")

already = {p.name.split("_")[0] for p in outdir.glob("*.deb")}
todo = [p for p in plan if p not in already]
print(f"already present: {len(plan) - len(todo)}, to fetch: {len(todo)}")

if todo:
    rc = subprocess.run(
        ["apt-get", "download"] + todo, cwd=outdir, text=True
    )
    if rc.returncode != 0:
        print("apt-get download failed", file=sys.stderr)
        sys.exit(rc.returncode)

total = sum(p.stat().st_size for p in outdir.glob("*.deb"))
print(f"{len(list(outdir.glob('*.deb')))} debs, {total / 1e6:.1f} MB in {outdir}")
