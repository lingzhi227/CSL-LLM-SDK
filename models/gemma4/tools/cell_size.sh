#!/bin/sh
# Room left in the fullest cell, in a minute: one PE per class of a short region with half the experts; the other half's 16,384 bytes are added here.
# Needs cslc of SDK 2.10.1 (framework/tools/mini_link.py: ~/cerebras/sdk/2.10.1 or $CSLC) and readelf.
#   sh models/gemma4/tools/cell_size.sh [wmfm]
cd "$(dirname "$0")/../../.." || exit 1
b=${1:-wmfm}
f=$(echo "$b" | grep -q f && echo "--full 234:562")
python3 models/gemma4/gen/region.py --W 176 --H 16 --blocks "$b" --ex 64 $f --model CS3 --looped --out build/cellsize > /dev/null &&
python3 framework/tools/mini_link.py build/cellsize/layout.csl --min-stack 0 --keep > build/cellsize/link.log 2>&1
python3 - <<'PY'
import glob, subprocess
best = {}
for f in glob.glob("build/cellsize/layout-link-out/bin/*.elf"):
    d = open(f, "rb").read()
    for n in (b"cell.csl", b"mid.csl", b"band.csl", b"router.csl", b"stream.csl"):
        if n in d: break
    else: continue
    o = subprocess.run(["readelf", "-SW", f], capture_output=True, text=True).stdout
    for l in o.splitlines():
        if " .data.hi" in l:
            v = l.split(".data.hi")[1].split(); end = int(v[1], 16) + int(v[3], 16)
            if end > best.get(n, (0,))[0]: best[n] = (end, f)
for n, (e, f) in sorted(best.items()):
    e += 16384 if n == b"cell.csl" else 0
    print(f"{n.decode():12} ends at {e}, room for the stack {49152 - e}   ({f.split('/')[-1]})")
PY
