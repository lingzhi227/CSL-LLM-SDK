#!/usr/bin/env python3
"""Coupled step against the prediction that was committed before it.      g4a_compare.py PREDICTION.csv RUN.json OUT.csv"""
import csv
import json
import sys

pred = {(int(r["context"]), r["placement"], float(r["delay_us"])): r for r in csv.DictReader(open(sys.argv[1]))}
rows = []
for r in json.load(open(sys.argv[2]))["rows"]:
    p = pred.get((r["context"], r["placement"], float(r["delay_us"])))
    if p:
        q = float(p["predicted_us"])
        rows.append(dict(context=r["context"], placement=r["placement"], delay_us=r["delay_us"], predicted_us=q, measured_us=r["median_us"], p10_us=r["p10_us"], p90_us=r["p90_us"],
                         error_percent=round(100 * (q / r["median_us"] - 1), 2), largest_difference=r["largest_difference"]))
with open(sys.argv[3], "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
e = sorted(abs(r["error_percent"]) for r in rows)
print(f"{len(rows)} runs: largest error {e[-1]:.2f} %, median {e[len(e) // 2]:.2f} %, all predictions {'below' if all(r['error_percent'] < 0 for r in rows) else 'on both sides of'} the measurement; largest numeric difference {max(r['largest_difference'] for r in rows):.1e}")
for key in sorted({(r["context"], r["delay_us"]) for r in rows}):
    g = [r for r in rows if (r["context"], r["delay_us"]) == key]
    a, b = min(g, key=lambda r: r["predicted_us"]), min(g, key=lambda r: r["measured_us"])
    order = [r["placement"] for r in sorted(g, key=lambda r: r["predicted_us"])] == [r["placement"] for r in sorted(g, key=lambda r: r["measured_us"])]
    print(*key, "predicted best:", a["placement"], "| measured best:", b["placement"], "| whole order right" if order else "| ORDER DIFFERS", "" if a["placement"] == b["placement"] else f"| loss from the wrong choice {100 * (a['measured_us'] / b['measured_us'] - 1):.2f} %")
