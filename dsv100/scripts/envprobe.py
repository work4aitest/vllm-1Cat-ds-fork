import os
import sys

pid = sys.argv[1]
keys = sys.argv[2:]

raw = open("/proc/%s/environ" % pid, "rb").read()
env = {}
for item in raw.split(b"\0"):
    if not item:
        continue
    name, sep, value = item.partition(b"=")
    if sep:
        env[name.decode("utf-8", "replace")] = value.decode("utf-8", "replace")

missing = 0
for key in keys:
    value = env.get(key)
    if value is None:
        print("MISS %s" % key)
        missing += 1
    else:
        print("%-28s = %s" % (key, value))
sys.exit(1 if missing else 0)
