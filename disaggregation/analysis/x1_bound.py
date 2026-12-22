#!/usr/bin/env python3
"""X1 as a bound, without a new run: how much could whole attention layers on the GPUs gain if their projection weights were divided over the four cards (tensor parallel over NVLink) and the exchange cost NOTHING?
Every AFDL request of X2 on four cards gets three quarters of its projection time back (projection time = measured AFDL request minus measured scan of nearly the same size; both in x2-dev-002_parts.json), and the runs are simulated again with the
model that predicted X2 within 0.2 % (median).  The truth lies between this bound and the measured AFDL.  Run from analysis/.  Writes data/derived/x1_bound.csv"""
import csv

import x2_users as X

req, ch = X.load("x2-dev-002_parts")
scan = {}
for (m, mode, u, T, h), v in req.items():
    if mode == 0 and h == 1:
        scan.setdefault((m, u), []).append((T, v[0]))
proj, better = {}, dict(req)
for (m, mode, u, T, h), v in req.items():
    if mode == 1 and h == 1 and (m, u) in scan:
        t0, s0 = max(scan[m, u])                                             # the largest scan measured for so many users, scaled to all positions
        proj[m, u] = v[0] - s0 * T / t0
        better[m, mode, u, T, h] = (v[0] - 0.75 * proj[m, u], v[1] - 0.75 * proj[m, u], v[2], v[3])
print("projection time of a request [us]:", {f"{X.DEF[m]['name']} {u} users": round(v) for (m, u), v in sorted(proj.items())})
meas = {(r["model"], int(r["cards"]), int(float(r["delay_us"])), int(r["users"])): r for r in csv.DictReader(open(X.D / "derived/x2_best.csv"))}
rows = []
for m in (0, 1):
    for d in X.DELAYS:
        for U in sorted({r["users"] for r in X.runs() if r["m"] == m and r["cards"] == 4}):
            R = [r for r in X.runs() if (r["m"], r["cards"], r["delay"], r["users"], X.KIND[r["mode"]]) == (m, 4, d, U, 1)]
            if any((m, 1, max(sum(1 for i in range(g * U // r["groups"], (g + 1) * U // r["groups"]) if i % 4 == c) for g in range(r["groups"]) for c in range(4)), X.CTX, 1) not in better for r in R):
                continue
            b = min(X.simulate(r, better, ch, 2) / 1e3 for r in R)
            k = meas[X.DEF[m]["name"], 4, d, U]
            rows.append(dict(model=X.DEF[m]["name"], delay_us=d, users=U, KV_measured_ms=float(k["KV_ms"]), AFDL_measured_ms=float(k["AFDL_ms"]), AFDL_bound_ms=round(b, 2), bound_over_KV=round(b / float(k["KV_ms"]), 2), measured_over_KV=float(k["AFDL_over_KV"])))
            print(f"{rows[-1]['model']:12s} +{d:3d} us {U:2d} users: KV {k['KV_ms']:>7s}  AFDL measured {k['AFDL_ms']:>7s}, with free tensor parallelism {b:6.2f} ms: {b / float(k['KV_ms']):.2f} of KV (measured {k['AFDL_over_KV']})")
with open(X.D / "derived/x1_bound.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
