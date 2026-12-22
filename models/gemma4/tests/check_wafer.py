#!/usr/bin/env python3
"""Are the hand-offs of the generated layout text the ways that gen/wafer.py planned? Executes the text's loops and follows every stream PE's word from router to router.
The same for the trains of keys and values from the last region's pools to the drafter's array, up to its last relay, and what csl/drelay.csl finds in them.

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

if w.strip and w.strip.draft:
    import numpy as np
    from models.gemma4.gen import pool
    from models.gemma4.host.drafter import SHAPE, places
    from models.gemma4.ref import fpool_engine, pool_engine
    q = w.strip.draft
    i = next(j for j, l in enumerate(text) if l.startswith("  // keys and values of the last two layers"))
    e = next(j for j in range(i + 1, len(text)) if text[j].startswith(("  // ", "  @export_name")))
    got, relays = execute(text[i:e]), {(q.x0 + q.xr, q.y0 + y) for y in range(q.RH)}
    for (c, y, xs, xr, _), full in zip(w.tap_ways, (False, True)):
        senders, pos, last = set(xs), (xs[0], y), None
        while pos not in relays:
            rx, tx = got[(*pos, c)]
            assert rx == ("RAMP" if pos == (xs[0], y) else BACK[last]), f"train {c}: {pos} listens to {rx}"
            senders.discard(pos[0]) if pos[1] == y else None
            last, pos = tx, (pos[0] + STEP[tx][0], pos[1] + STEP[tx][1])
        seen = 0
        while pos in relays:                                              # through the relay column
            r = q.more.at[(pos[0] - q.x0, pos[1] - q.y0)][c]
            assert r.rx == BACK[last], f"train {c}: relay {pos} listens to {r.rx}"
            seen += "RAMP" in r.tx
            on = [t for t in r.tx if t != "RAMP"]
            if not on: break
            last, pos = on[0], (pos[0] + STEP[on[0]][0], pos[1] + STEP[on[0]][1])
        assert not senders and seen == q.rows, f"train {c}: {len(senders)} senders off the way, {seen} relays hear it"
        # what a relay takes out of the train: K and V of a position with every number its own index
        heads, dim, n, of, soft, ref = (2, 512, 8, pool.FU_OF, pool.FC, fpool_engine) if full else (8, 256, 16, pool.U_OF, pool.SC, pool_engine)
        kd, vd = (ref.KDIMS, ref.VDIMS) if full else (ref.DIMS, ref.DIMS)
        assert len(xs) == heads * (len(of) + 1)
        train = np.concatenate([np.r_[[-1.] * (2 * (2 if full else 3))] if u == soft else np.r_[g * dim + kd[of.index(u)], 10000 + g * dim + vd[of.index(u)]] for g in range(heads) for u in range(len(of) + 1)]).reshape(-1, 2)
        for r, a in enumerate(places(SHAPE)[:, 3 * full:3 * full + 3]):
            g, k = divmod(r, SHAPE.head_rows(full))
            assert (train[a[0]:a[0] + n // 2].ravel() == g * dim + SHAPE.kdims(full)[k]).all() and (train[a[1]:a[1] + n // 2].ravel() == 10000 + g * dim + SHAPE.vdims(full)[k]).all() and train[a[2], 0] == -1, (full, r)
    print("the two trains of keys and values reach every relay of the drafter's array, and every relay finds its row's part")
