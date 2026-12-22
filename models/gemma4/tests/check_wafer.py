#!/usr/bin/env python3
"""Are the hand-offs of the generated layout text the ways that gen/wafer.py planned? Executes the text's loops and follows every stream PE's word from router to router.

    python3 models/gemma4/tests/check_wafer.py --dir hw/gemma4
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.wafer import plan_from_json                       # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
text = (Path(a.dir) / "layout.csl").read_text().split("\n")
STEP = dict(NORTH=(0, -1), SOUTH=(0, 1), EAST=(1, 0), WEST=(-1, 0))
BACK = dict(NORTH="SOUTH", SOUTH="NORTH", EAST="WEST", WEST="EAST")


def execute(lines):
    """Hand-off text -> {(x, y, color): (rx, tx)}. The text is loops, constants and @set_color_config only."""
    src, ind = ["def run(put):"], 1
    toks = re.findall(r"for \(@range\(u16, ([^|]*?)\)\) \|(\w+)\| \{|const (\w+) = ([^;]+);|@set_color_config\(([^,]+), ([^,]+), @get_color\((\d+)\), (.*?)\);|(\})", re.sub(r"//.*", "", "\n".join(lines)))
    for rng, var, cn, ce, x, y, c, cfg, close in toks:
        pad = "  " * ind
        if var: src.append(f"{pad}for {var} in range({rng}):"); ind += 1; src.append("  " * ind + "pass")
        elif cn: src.append(f"{pad}{cn} = {ce}")
        elif c:
            rx, tx = re.search(r"\.rx = \.\{ ?(\w+)", cfg)[1], re.search(r"\.tx = \.\{ ?(\w+)", cfg)[1]
            src.append(f"{pad}put({x}, {y}, {c}, '{rx}', '{tx}')")
        else: ind -= 1
    env, got = {}, {}

    def put(x, y, c, rx, tx):
        assert (x, y, c) not in got, f"PE ({x}, {y}) color {c} is set twice"
        got[(x, y, c)] = (rx, tx)
    exec("\n".join(src), env)                                             # pylint: disable=exec-used
    env["run"](put)
    return got


n = 0
for k, h in enumerate(w.hand):
    i = next(j for j, l in enumerate(text) if l.startswith(f"  // hand-off of region {h.a} to {h.a + 1},"))
    e = next(j for j in range(i + 1, len(text)) if text[j].startswith(("  // ", "  @export_name")))
    got = execute(text[i:e])
    want = {}
    for i_pe, way in enumerate(w.paths(h)):
        for (x, y), r in w.routes(way).items(): want[(x, y, h.color)] = (r.rx, r.tx[0])
        pos, c = way[0], h.color                                          # follow it
        while True:
            rx, tx = got[(*pos, c)]
            if tx == "RAMP": break
            q = (pos[0] + STEP[tx][0], pos[1] + STEP[tx][1])
            assert got[(*q, c)][0] == BACK[tx], f"hand-off {h.a}, stream PE {i_pe}: dropped at {q}"
            pos = q
        assert pos == way[-1] == (h.xb, h.rows[i_pe][1]), f"hand-off {h.a}, stream PE {i_pe} ends at {pos}"
    assert got == want, f"hand-off {h.a}: text and plan differ on {len(set(got.items()) ^ set(want.items()))} routes"
    n += len(got)
print(f"{len(w.hand)} hand-offs, {n} routes: the text is the plan, every way ends at the stream PE with the same number")
