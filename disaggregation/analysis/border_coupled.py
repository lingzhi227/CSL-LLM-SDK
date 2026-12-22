#!/usr/bin/env python3
"""The rule "keep a layer whole if R + f > w" against the coupled runs of G4a and G4b.  The runs were made and predicted step by step before this rule was written; the rule itself is checked AFTER them.

Two placements with a full front: `by position` (every layer shared) and `mix` (as many whole layers as fit, the rest shared).  Both times grow with the added delay d as a straight line, so the border is where the lines cross.
    formula    R* = w - f        w = the front's own scan of a whole layer, f = intercept of the line through the server's two measured sizes (n - CAP and n - c of the mix)
    measured   R* = d* + H + (F - Fp)      d* = where the straight lines through the measured times cross (only delays at which the far side is the slower one, as the rule assumes);  H = the round trip of the messages;  F - Fp = what a shared layer costs the front more than a whole one
Run from analysis/.  Writes data/derived/border_coupled.csv"""
import csv
import json
from pathlib import Path

import g4a_predict as g

D = Path(__file__).resolve().parents[1] / "data"


def line(p):
    n = len(p); mx, my = sum(x for x, _ in p) / n, sum(y for _, y in p) / n
    b = sum((x - mx) * (y - my) for x, y in p) / sum((x - mx) ** 2 for x, _ in p)
    return my - b * mx, b


def main():
    rows = []
    print("front, nodes                 context   k   w us   f us   formula R*   measured R*   difference   delays at which the mix won")
    for what, parts, res, wafer in (("clock of the wafer, one node", "g3-local-001", "g4a_result_wafer-clock", True), ("clock of the wafer, two nodes", "g3-net-001", "g4b_result_two-nodes_wafer-clock", True),
                                    ("A100, one node", "g3-local-001", "g4a_result_two-gpus", False), ("A100, two nodes", "g3-net-001", "g4b_result_two-nodes", False)):
        p = json.load(open(D / f"gpu/{parts}_parts.json"))["rows"]
        one = lambda s: next(r["median_us"] for r in p if r["part"].startswith(s))
        size = lambda s, n: next(r["median_us"] for r in p if r["part"].startswith(s) and r.get("positions") == n)
        more = 0.0 if wafer else one("front: merge, rest of the layer, query") - one("front: merge, rest of the layer, pipelined")
        H, m = one("channel"), list(csv.DictReader(open(D / f"derived/{res}.csv")))
        for n in g.CONTEXTS:
            k, c = g.placements(n)[3][1:]
            a, b = n - g.CAP, n - c
            s = (size("server", b) - size("server", a)) / (b - a)
            f, w = size("server", a) - s * a, g.wafer_scan(n) if wafer else size("front: own scan", n)
            t = {q: {int(r["delay_us"]): float(r["measured_us"]) for r in m if r["placement"] == q and int(r["context"]) == n} for q in ("by position", "mix")}
            wins = [d for d in sorted(t["mix"]) if t["mix"][d] < t["by position"][d]]
            own = lambda q: g.wafer_scan(q) if wafer else size("front: own scan", q) if q else 0.0
            use = [d for d in sorted(t["mix"]) if H + d + size("server", a) > own(g.CAP) and H + d + size("server", b) > own(c)]      # the rule assumes that the far side is the slower one
            (a0, b0), (a1, b1) = line([(d, t["by position"][d]) for d in use]), line([(d, t["mix"][d]) for d in use])
            measured = (a1 - a0) / (b0 - b1) + H + more
            rows.append(dict(front=what, context=n, whole_layers=k, w_us=round(w, 1), f_us=round(f, 1), H_us=round(H, 1), extra_front_us=round(more, 1), formula_us=round(w - f, 1), measured_us=round(measured, 1), mix_wins_at_delay=" ".join(map(str, wins))))
            print(f"{what:29s}{n:7d}  {k:2d}  {w:5.0f}  {f:5.0f}   {w - f:8.0f}   {measured:10.0f}     {measured - (w - f):8.0f}        {wins}")
    with open(D / "derived/border_coupled.csv", "w", newline="") as o:
        x = csv.DictWriter(o, list(rows[0])); x.writeheader(); x.writerows(rows)


if __name__ == "__main__":
    main()
