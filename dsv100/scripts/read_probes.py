#!/usr/bin/env python3
"""Print the T07 probes from a server log, folded into short lines so the
transport's per-line display limit cannot cut the payload."""
import sys
import textwrap

path = sys.argv[1]
width = int(sys.argv[2]) if len(sys.argv) > 2 else 80
want = "T07DBG"
n = 0
with open(path, errors="replace") as fh:
    for line in fh:
        if want not in line:
            continue
        n += 1
        body = line[line.find(want) :].rstrip()
        body = body.replace(", (", ",\n  (")
        for chunk in textwrap.wrap(
            body, width=width, subsequent_indent="    ", break_long_words=True
        ):
            print(chunk)
        print("-" * 20)
print(f"lines={n}")
