#!/usr/bin/env python3
"""X4b: the border of X4 again for four cards, now with the heads divided over the cards (users_run.cu, split 1), which needs no exchange between them.  In X4 the four cards divided the positions and merged over NVLink, and the start f of
their scan was 110 to 180 us, as large as the wafer's scan of a whole layer, so whole layers won at once.        x4b_heads.py make | predict | compare     (run from analysis/)

  make      data/derived/x4b-runs.txt (one user, six contexts, up to four k, ten delays) and x4b-sweep.txt (sizes only: the server's curve for placement.py, both models)
  predict   data/derived/x4b_prediction.csv, x4b_borders.csv from the parts alone (data/gpu/x1-dev-004_x4b-parts.json), before the runs
  compare   data/derived/x4b_result.csv, x4b_borders_result.csv"""
import csv
import json
import sys

import x2_users as X
import x4_predict as B

D = X.D
SWEEP = [64, 1024, 2048, 4096, 8192, 12288, 16384, 20480, 24576, 32768, 44352, 49152, 57344, 65536, 81920, 98304, 114688, 131072, 163840, 196608, 262144]


def make():
    i = 0
    with open(D / "derived/x4b-runs.txt", "w") as f:
        f.write("# " + " ".join(X.FIELDS) + "\n")
        for n in B.NS:
            for k, c in B.kc(n):
                for d in B.DELAYS:
                    f.write(f"{i} 0 {3 if k else 0} 1 1 4 {n} {c} 80 {d} {B.REST:.3f} {B.DEEPEST if c else 0} {k} {B.REST if k else 0:.3f} {B.whole(n) if k else 0:.3f} 0 1\n"); i += 1
    print("x4b-runs", i)
    with open(D / "derived/x4b-sweep.txt", "w") as f:
        f.write("# only the sizes count: gpu/users_run parts; four cards by head, and one card\n")
        for j, (m, T, s) in enumerate((m, T, s) for s in (1, 0) for m in (0, 1) for T in SWEEP if (T <= 131072 or (m == 0 and s))):
            f.write(f"{j} {m} 0 1 1 {4 if s else 1} {T} 0 10 0 1 0 0 0 0 0 {s}\n")


def step(req, H, n, k, c, d):
    return k * (B.REST + B.whole(n)) + (B.LAYERS - k) * (B.REST + max(B.DEEPEST if c else 0.0, H + d + req[0, 0, 1, n - c, 4][0]))


def predict():
    req, ch = X.load("x1-dev-004_x4b-parts")
    H = ch[4, 3072, 3096]
    rows, borders = [], []
    for r in X.runs("x4b-runs"):
        rows.append(dict(id=r["id"], context=r["n"], whole_layers=r["k"], front_positions=r["c"], delay_us=r["delay"], predicted_us=round(step(req, H, r["n"], r["k"], r["c"], r["delay"]), 1)))
    for n in B.NS:
        c0 = B.kc(n)[0][1]
        for k, c in B.kc(n)[1:]:
            a, b = n - c0, n - c
            S = lambda T: req[0, 0, 1, T, 4][0]
            s = (S(b) - S(a)) / (b - a)
            f = S(a) - s * a
            borders.append(dict(context=n, whole_layers=k, W_us=round(B.whole(n), 1), f_us=round(f, 1), H_us=round(H, 1), rule_delay_us=round(B.whole(n) - f - H, 1),
                                steps_delay_us=round(B.cross(lambda d: step(req, H, n, 0, c0, d) - step(req, H, n, k, c, d)), 1)))
    X.save("x4b_prediction", rows); X.save("x4b_borders", borders)
    print("context  k    W     f     delay of the border: rule, by steps        (messages alone", round(H, 1), "us)")
    for b in borders:
        print(f"{b['context']:7d}  {b['whole_layers']:2d}  {b['W_us']:5.1f} {b['f_us']:6.1f}   {b['rule_delay_us']:7.1f} {b['steps_delay_us']:7.1f}")


def compare():
    pred = {(int(r["context"]), int(r["whole_layers"]), float(r["delay_us"])): float(r["predicted_us"]) for r in csv.DictReader(open(D / "derived/x4b_prediction.csv"))}
    meas = {(r["context"], r["whole_layers"], float(r["delay_us"])): r for r in json.load(open(D / "gpu/x1-run-001_x4b-run.json"))["rows"]}
    X.save("x4b_result", [dict(context=k[0], whole_layers=k[1], delay_us=k[2], predicted_us=pred[k], measured_us=r["median_us"], error_percent=round(100 * (pred[k] / r["median_us"] - 1), 2)) for k, r in meas.items()])
    e = sorted(abs(pred[k] / r["median_us"] - 1) * 100 for k, r in meas.items())
    print(f"{len(e)} step times: median error {e[len(e) // 2]:.2f} %, largest {e[-1]:.2f} %")
    right, loss = 0, []
    for n in B.NS:
        for d in B.DELAYS:
            ks = [k for k, _ in B.kc(n)]
            m, p = (min(ks, key=lambda k: f(n, k, float(d))) for f in (lambda *a: meas[a]["median_us"], lambda *a: pred[a]))
            right += m == p; loss.append(meas[n, p, float(d)]["median_us"] / meas[n, m, float(d)]["median_us"] - 1)
    print(f"best k exactly predicted in {right} of {len(loss)} cases, otherwise at most {100 * max(loss):.1f} % slower")
    bord = list(csv.DictReader(open(D / "derived/x4b_borders.csv")))
    dist = []
    for b in bord:
        n, k = int(b["context"]), int(b["whole_layers"])
        g = [(d, meas[n, 0, float(d)]["median_us"] - meas[n, k, float(d)]["median_us"]) for d in B.DELAYS]
        if g[0][1] > 0:
            m = "at once"
        elif g[-1][1] < 0:
            m = "never up to 130"
        else:
            i = max(i for i, x in enumerate(g) if x[1] <= 0)
            m = round(g[i][0] + (g[i + 1][0] - g[i][0]) * -g[i][1] / (g[i + 1][1] - g[i][1]), 1)
            dist.append(abs(m - float(b["rule_delay_us"])))
        b["measured_delay_us"] = m
        print(f"{n:7d} k={k:2d}  rule {float(b['rule_delay_us']):6.1f}  measured {m}")
    X.save("x4b_borders_result", bord)
    if dist:
        print(f"{len(dist)} borders inside the delays, largest distance to the rule {max(dist):.1f} us")


if __name__ == "__main__":
    {"make": make, "predict": predict, "compare": compare}[sys.argv[1]]()
