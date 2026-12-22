#!/bin/sh
# Room left in every program of a production region (N = 128, 256 experts, looped build), in minutes: one PE of each program class is linked (framework/tools/mini_link.py) with 128 experts
# in the cells, so that a cell that is too large still links; the other 128 experts' 13,056 bytes are added here. Needs cslc of SDK 2.10.1 (~/cerebras/sdk/2.10.1/cslc or $CSLC), readelf, Python 3 with numpy.
#   sh models/qwen4/tools/cell_size.sh [gen/region.py flags]        e.g. --ngram (layer 1), --sparse --final (layer 39), --draft (M), --rtr (the cells set their own routes at run time)
cd "$(dirname "$0")/../../.." || exit 1
PY=${PYTHON:-python3}
$PY models/qwen4/gen/region.py --N 128 --ex 128 --model CS3 --looped "$@" --out build/cellsize > /dev/null &&
$PY framework/tools/mini_link.py build/cellsize/layout.csl --min-stack 0 --keep > build/cellsize/link.log 2>&1
tail -1 build/cellsize/link.log
$PY - <<'PY'
import glob, subprocess
best = {}
for f in glob.glob("build/cellsize/layout-link-out/bin/*.elf"):
    d = open(f, "rb").read()
    n = next((n for n in (b"cell.csl", b"mid.csl", b"router.csl", b"stream.csl") if n in d), None)
    if not n: continue
    sec = {}
    for l in subprocess.run(["readelf", "-SW", f], capture_output=True, text=True).stdout.splitlines():
        p = l.replace("[ ", "[").split()
        if len(p) > 6 and p[0].startswith("[") and p[1].startswith("."): sec[p[1]] = (int(p[3], 16), int(p[5], 16))
    end = sum(sec.get(".data.hi", (0, 0))) or max(a + s for k, (a, s) in sec.items() if k.startswith(".data"))
    if end > best.get(n, (0,))[0]: best[n] = (end, f.split("/")[-1])
for n, (e, f) in sorted(best.items()):
    e += 13056 if n == b"cell.csl" else 0
    print(f"{n.decode():11} the fullest program ends at {e}, room for the stack {49152 - e}   ({f})")
PY
