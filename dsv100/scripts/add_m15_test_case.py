import sys

PATH = sys.argv[1]

OLD = '@pytest.mark.parametrize("tokens", [1, 5])\n'
NEW = '@pytest.mark.parametrize("tokens", [1, 5, 15])\n'

src = open(PATH).read()
hits = src.count(OLD)
if hits != 1:
    print(f"expected exactly one match, found {hits}", file=sys.stderr)
    sys.exit(1)
open(PATH, "w").write(src.replace(OLD, NEW))
print("patched", PATH)
