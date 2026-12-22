#!/usr/bin/env python3
"""X4: the border between "share every layer" and "keep k whole layers".      x4_predict.py predict  -> data/derived/x4_prediction.csv, x4_borders.csv      x4_predict.py compare  -> data/derived/x4_result.csv

Prediction, made from the parts alone (data/gpu/x4-parts-001_parts-{1,4}.json: the server for every size, the messages) and the wafer's clock, committed BEFORE the coupled runs; nothing is fitted to a coupled run:

    token(k, d)  =  k (rest + W(n))  +  (16 - k) (rest + max( w, H + d + S(n - c) ))          rest = 110.1 us, W = a whole layer, w = 111.3 us (a full pool), H = messages, d = added delay, S = the server

Two statements are tested:
  1  the step times, and which k is the best at each delay;
  2  the RULE: going from no whole layer to k of them pays as soon as  R + f > W(n),  R = H + d, f = intercept of the line through the server's two sizes.  It assumes that the GPU is the slower side of a shared layer (true at the
     border, since there the crossing takes W + s (n - c) and W is at least w); the crossing of the step times is computed as well ("by steps") and differs only by the rounding of c to whole blocks."""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
CAP, LAYERS, REST, DEEPEST, SUBPOOL = 44352, 16, 1761.5 / 16, 111.3, 6000 / 749.0
NS, DELAYS = (57344, 65536, 81920, 98304, 114688, 130048), (0, 10, 20, 30, 40, 50, 60, 80, 100, 130)


def whole(n):
    return DEEPEST + SUBPOOL * math.ceil((n / CAP - 1) * 336 / 380)


def kc(n):
    most, v = LAYERS * CAP // n, []
    for k in (0, 1, most // 2, most):
        if not v or v[-1][0] != k:
            v.append((k, (LAYERS * CAP - k * n) // (LAYERS - k) // 64 * 64))
    return v


def parts(cards):
    r = json.load(open(D / f"gpu/x4-parts-001_parts-{cards}.json"))["rows"]
    return {x["positions"]: x["median_us"] for x in r if x["part"] == "server"}, next(x["median_us"] for x in r if x["part"] == "channel")


def step(S, H, n, k, c, d):
    return k * (REST + whole(n)) + (LAYERS - k) * (REST + max(DEEPEST if c else 0.0, H + d + S[n - c]))


def cross(f, lo=-200.0, hi=2000.0):
    """where f changes its sign from below to above 0"""
    if f(lo) > 0:
        return lo
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return (lo + hi) / 2


def predict():
    rows, borders = [], []
    for cards in (1, 4):
        S, H = parts(cards)
        for n in NS:
            for k, c in kc(n):
                rows += [dict(cards=cards, context=n, whole_layers=k, front_positions=c, delay_us=d, predicted_us=round(step(S, H, n, k, c, d), 1)) for d in DELAYS]
            c0 = kc(n)[0][1]
            for k, c in kc(n)[1:]:
                a, b = n - c0, n - c
                s = (S[b] - S[a]) / (b - a)
                f = S[a] - s * a
                by_steps = cross(lambda d: step(S, H, n, 0, c0, d) - step(S, H, n, k, c, d))
                borders.append(dict(cards=cards, context=n, whole_layers=k, W_us=round(whole(n), 1), f_us=round(f, 1), H_us=round(H, 1), rule_delay_us=round(whole(n) - f - H, 1), steps_delay_us=round(by_steps, 1)))
    for name, r in (("x4_prediction", rows), ("x4_borders", borders)):
        with open(D / f"derived/{name}.csv", "w", newline="") as o:
            w = csv.DictWriter(o, list(r[0])); w.writeheader(); w.writerows(r)
    print("cards context  k    W    f     delay of the border: rule, by steps")
    for b in borders:
        print(f"{b['cards']}  {b['context']:7d}  {b['whole_layers']:2d}  {b['W_us']:5.1f} {b['f_us']:6.1f}   {b['rule_delay_us']:7.1f} {b['steps_delay_us']:7.1f}")


def compare():
    pred = {(int(r["cards"]), int(r["context"]), int(r["whole_layers"]), float(r["delay_us"])): float(r["predicted_us"]) for r in csv.DictReader(open(D / "derived/x4_prediction.csv"))}
    bord = list(csv.DictReader(open(D / "derived/x4_borders.csv")))
    out, meas = [], {}
    for cards in (1, 4):
        for r in json.load(open(D / f"gpu/x4-run-001_run-{cards}.json"))["rows"]:
            key = (cards, r["context"], r["whole_layers"], float(r["delay_us"]))
            meas[key] = r["median_us"]
            out.append(dict(cards=cards, context=key[1], whole_layers=key[2], delay_us=key[3], predicted_us=pred[key], measured_us=r["median_us"], p10_us=r["p10_us"], p90_us=r["p90_us"], error_percent=round(100 * (pred[key] / r["median_us"] - 1), 2)))
    with open(D / "derived/x4_result.csv", "w", newline="") as o:
        w = csv.DictWriter(o, list(out[0])); w.writeheader(); w.writerows(out)
    e = sorted(abs(r["error_percent"]) for r in out)
    print(f"step times: {len(out)} runs, median error {e[len(e) // 2]:.2f} %, largest {e[-1]:.2f} %")
    right = close = cases = 0
    for cards in (1, 4):
        for n in NS:
            for d in DELAYS:
                ks = [k for k, _ in kc(n)]
                m, p = min(ks, key=lambda k: meas[cards, n, k, d]), min(ks, key=lambda k: pred[cards, n, k, d])
                cases += 1; right += m == p
                close += meas[cards, n, p, d] <= 1.005 * meas[cards, n, m, d]
    print(f"best k: predicted exactly in {right} of {cases} cases; the predicted k is within 0.5 % of the best measured one in {close}")
    print("border (added delay at which k whole layers become better than none):")
    print("cards context  k    rule   by steps   measured")
    diffs = []
    for b in bord:
        cards, n, k = int(b["cards"]), int(b["context"]), int(b["whole_layers"])
        g = [(d, meas[cards, n, 0, d] - meas[cards, n, k, d]) for d in DELAYS]
        if g[0][1] > 0:
            m = "at once"
        elif g[-1][1] < 0:
            m = "never up to 130"
        else:
            i = max(i for i, x in enumerate(g) if x[1] <= 0)
            m = g[i][0] + (g[i + 1][0] - g[i][0]) * -g[i][1] / (g[i + 1][1] - g[i][1])
            diffs.append((m - float(b["steps_delay_us"]), m - float(b["rule_delay_us"])))
        b["measured_delay_us"] = round(m, 1) if not isinstance(m, str) else m
        print(f"{cards}  {n:7d}  {k:2d}  {float(b['rule_delay_us']):7.1f}  {float(b['steps_delay_us']):7.1f}    {b['measured_delay_us']}")
    with open(D / "derived/x4_borders_result.csv", "w", newline="") as o:
        w = csv.DictWriter(o, list(bord[0])); w.writeheader(); w.writerows(bord)
    if diffs:
        print(f"borders inside the measured delays: {len(diffs)}; largest distance to the prediction by steps {max(abs(x[0]) for x in diffs):.1f} us, to the rule {max(abs(x[1]) for x in diffs):.1f} us")


if __name__ == "__main__":
    {"predict": predict, "compare": compare}[sys.argv[1]]()
