#!/bin/sh
# Bytes of every program of the vocabulary at production width (hidden 2,048, both parts of the head, the drafting layer's lanes), in minutes: one PE of each program class is linked
# (framework/tools/mini_link.py). gen/strip.py's HEAD_REST and EMBED_REST (what a head or embedding PE needs besides its tables) come from this. Needs cslc of SDK 2.10.1
# (~/cerebras/sdk/2.10.1/cslc or $CSLC), readelf, Python 3 with numpy.
#   sh models/qwen4/tools/strip_size.sh [gen/strip.py flags]        the production one: --nt 616 --nt2 616 --nb 4 --bits 8 --ent 4160 --ebits 4
cd "$(dirname "$0")/../../.." || exit 1
PY=${PYTHON:-python3}
$PY models/qwen4/gen/strip.py --H 128 --parts 2 --shape 21 --side col --rows 109 --shape2 22 --rows2 19 --ids --draft --model CS3 --limit 131072 --out build/stripsize "$@" > /dev/null &&
$PY framework/tools/mini_link.py build/stripsize/layout.csl --min-stack 0 --keep > build/stripsize/link.log 2>&1
tail -1 build/stripsize/link.log
$PY - <<'PY'
import glob, subprocess
best = {}
for f in glob.glob("build/stripsize/layout-link-out/bin/*.elf"):
    d = open(f, "rb").read()
    n = next((n for n in (b"head.csl", b"hroot.csl", b"gate.csl", b"pick.csl", b"driver.csl", b"lookup.csl", b"embed.csl", b"eroot.csl", b"stub_m.csl", b"stub.csl", b"stub_ids.csl", b"idle.csl") if n in d), None)
    if not n: continue
    sec = {}
    for l in subprocess.run(["readelf", "-SW", f], capture_output=True, text=True).stdout.splitlines():
        p = l.replace("[ ", "[").split()
        if len(p) > 6 and p[0].startswith("[") and p[1].startswith("."): sec[p[1]] = (int(p[3], 16), int(p[5], 16))
    end = max(a + s for k, (a, s) in sec.items() if k in (".data.lo", ".text", ".data", ".bss", ".task_table", ".data.hi"))
    e = best.setdefault(n, [0, "", None, 0]); e[3] += 1
    if end > e[0]: e[:3] = [end, f.split("/")[-1], sec]
for n, (e, f, sec, k) in sorted(best.items()):
    text = sum(s for q, (a, s) in sec.items() if q == ".text"); data = sum(s for q, (a, s) in sec.items() if q in (".bss", ".data", ".data.lo", ".data.hi"))
    print(f"{n.decode():13} {k:3} classes; the fullest ends at {e:6}, room for the stack {49152 - e:6}; text {text:5}  data {data:6}  ({f})")
PY
