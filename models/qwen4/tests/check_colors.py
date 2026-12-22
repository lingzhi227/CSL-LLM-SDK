#!/usr/bin/env python3
"""Do colors that others have, and colors given from outside, do what gen/wafer.py says? A small chain with a link;
every refusal is provoked once.    python3 models/qwen4/tests/check_colors.py"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.gen.wafer import WaferPlan, plan_from_json            # noqa: E402

A = dict(slots=[(0, 3), (0, 2), (2, 2), (1, 2), (1, 3)], N=16, V=4, ex=2, model="SIM", kinds="gsg", pools={2: (2, 4)},
    spare=(3, 2))
P = WaferPlan(**A)
X0, Y0 = P.origin
h = [q.color for q in P.hand]
l = P.links[2].colors
# slot row 4 begins behind the spare rows
assert (X0, Y0) == (0, 2 * 17) and P.height == 3 * 17 + 2 and P.links[2].y == 2 * 17 + 2, (P.origin, P.height,
    P.links[2].y)


def refused(**k):
    try: WaferPlan(**A, **k)
    except AssertionError as e: return str(e)
    raise SystemExit(f"not refused: {k.keys()}")


# one PE on the way of the second hand-off has its color
q = P.paths(P.hand[1])[3][10]
far = (q[0] + X0, q[1] + Y0)
Q = WaferPlan(**A, busy=lambda x, y: {h[1]} if (x, y) == far else ())
assert Q.hand[1].color != h[1]
print(f"a foreign color {h[1]} on the PE {far} of hand-off 1: it takes {Q.hand[1].color} instead")
y = P.links[2].rows[0]
e = (P.at[2].xy(0, 0)[0] + X0, y + Y0)
Q = WaferPlan(**A, busy=lambda x, y: {l[0]} if (x, y) == e else ())
assert l[0] not in Q.links[2].colors
print(f"the same for a link: {l} -> {Q.links[2].colors}")
off = WaferPlan(**A, busy=lambda x, y: {h[1]} if (x, y) == (far[0], far[1] + 200) else ())
assert [c.color for c in off.hand] == h
print("a foreign color elsewhere changes nothing")
print("refused:", refused(busy=lambda x, y: set(range(24)) if (x, y) == far else ()))
print("refused:", refused(colors=dict(hand=[h[0], 9 if h[1] != 9 else 8, *h[2:]], link={2: l}), busy=lambda x, y: {8, 9}
    if (x, y) == far else ()))
print("refused:", refused(colors=dict(hand=h, link={2: (l[0], l[0])})))
R = P.region.colors()
own = sorted(R[(P.region.XC + 1, 0)])[0]
print("refused (the region's own color):", refused(colors=dict(hand=[own] * 4, link={2: l})))
d = json.loads(json.dumps(P.to_json()))
S = plan_from_json(d)
assert [c.color for c in S.hand] == h and S.links[2].colors == l and S.layout("csl") == P.layout("csl")
d["colors"]["hand"][1] = Q.hand[1].color
print("a plan read back from its file gives the same layout text")
print("OK")
