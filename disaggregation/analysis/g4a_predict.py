#!/usr/bin/env python3
"""Prediction of a coupled step from its parts, made BEFORE the coupled run.      g4a_predict.py PARTS.json OUT.csv [--wafer]

Uses only the file that `split_run parts` wrote (front alone, server alone, channel alone) and the added delay.  No number is fitted to a coupled run.

    shared layer:  F + max( S0(c),  H + d + S1(n - c) )         F   front: merge, rest of the layer, query in host memory and seen by the CPU
    whole layer:   Fp + S0(n)                                   Fp  the same front work without a CPU in the loop;  S0 the front's own scan, pipelined
    token = k whole layers + (N - k) shared layers              H   round trip of the two messages between the CPUs;  S1 the server, from query to answer in host memory

--wafer: the front is a clock that replays the CS-3: F = Fp = 110.1 us, S0 = the measured scan of the wafer."""
import csv
import json
import sys

LAYERS, CAP, DELAYS, CONTEXTS = 16, 44352, (0, 20, 50, 100, 200, 500, 1000), (65536, 130048)
X, Y = [0, 1535, 8703, 16895, 33279, 44191], [17.3, 17.3, 34.1, 52.2, 87.6, 111.3]           # the same table as split_run.cu: wafer_scan


def wafer_scan(c):
    if c <= 0:
        return 0.0
    d = min(c, X[-1])
    i = next(i for i in range(1, 6) if d <= X[i])
    return Y[i - 1] + (Y[i] - Y[i - 1]) * (d - X[i - 1]) / (X[i] - X[i - 1]) + (13.4 if c > CAP else 0)


def placements(n):
    k = LAYERS * CAP // n
    return [("all on the server", 0, 0), ("by position", 0, CAP), ("whole layers", k, 0), ("mix", k, (LAYERS * CAP - k * n) // (LAYERS - k) // 64 * 64)]


def predict(parts, wafer):
    rows = parts["rows"]
    one = lambda s: next(r["median_us"] for r in rows if r["part"].startswith(s))
    size = lambda s, n: next(r["median_us"] for r in rows if r["part"].startswith(s) and r.get("positions") == n)
    F, Fp, H = one("front: merge, rest of the layer, query"), one("front: merge, rest of the layer, pipelined"), one("channel")
    S0 = lambda n: 0.0 if n == 0 else size("front: own scan", n)
    S1 = lambda n: size("server", n)
    if wafer:
        F = Fp = 1761.5 / LAYERS
        S0 = wafer_scan
    out = []
    for n in CONTEXTS:
        for name, k, c in placements(n):
            for d in DELAYS:
                path = H + d + S1(n - c)
                out.append(dict(context=n, placement=name, whole_layers=k, front_positions=c, delay_us=d, predicted_us=round(k * ((Fp + S0(n)) if k else 0) + (LAYERS - k) * (F + max(S0(c), path)), 1),
                                predicted_path_us=round(path, 1)))
    return out


if __name__ == "__main__":
    rows = predict(json.load(open(sys.argv[1])), "--wafer" in sys.argv)
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    for n in CONTEXTS:
        for d in DELAYS:
            r = sorted((x for x in rows if (x["context"], x["delay_us"]) == (n, d)), key=lambda x: x["predicted_us"])
            print(n, d, "  ".join(f"{x['placement']} {x['predicted_us'] / 1e3:.2f}" for x in r))
