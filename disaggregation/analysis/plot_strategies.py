#!/usr/bin/env python3
"""figures/strategies.{png,svg}: speed of every user and number of machines for the ways to use wafers and GPUs, 64K tokens per user.  Data: data/derived/strategies.csv (analysis/strategies.py says what is measured and what is
composed).  Needs matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = [r for r in csv.DictReader(open(ROOT / "data/derived/strategies.csv")) if r["context"] == "65536" and r["link_us"] == "10"]
BLUE, AQUA, VIOLET, ORANGE, INK, MUTED, GRID = "#257de0", "#00b894", "#6a4ce2", "#f47230", "#1b1b1b", "#6b6b6b", "#e4e4e4"
WAYS = [("GPU", "no wafer: GPUs alone", ORANGE), ("AFD,", "all attention layers on GPUs", VIOLET), ("AFDL", "long-context attention layers on GPUs", VIOLET), ("KV", "only the KV that does not fit on GPUs", AQUA), ("PD, layers", "all KV on wafers, layers divided", BLUE), ("PD, copies", "all KV on wafers, full copies", BLUE)]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "svg.fonttype": "none"})
fig, ax = plt.subplots(2, 3, figsize=(11.6, 6.0), sharex=True, sharey=True)
for i, m in enumerate(("Qwen3.8-27B", "GPT-OSS-20B")):
    for j, U in enumerate((1, 4, 16)):
        a = ax[i][j]
        a.set_xscale("log"); a.set_xlim(15, 6000); a.set_ylim(-0.6, len(WAYS) - 0.4)
        a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(axis="y", length=0)
        for y, (key, label, col) in enumerate(WAYS):
            rs = [r for r in rows if r["model"] == m and int(r["users"]) == U and r["way"].startswith(key)]
            if not rs:
                a.text(20, y, "64K do not fit" if key == "PD, copies" else "does not fit on one A100" if key == "GPU" else "not needed: it fits on one wafer", fontsize=7.5, color=MUTED, va="center")
                continue
            top = min(float(r["ms_per_token"]) for r in rs)                  # the fewest cards within 15 % of the fastest
            r = min((r for r in rs if float(r["ms_per_token"]) <= 1.15 * top), key=lambda r: int(r["wafers"]) * 100 + int(r["a100_40"]))
            slow, best = 1e3 / float(r["ms_per_token"]), 1e3 / float(r["ms_per_token_best_case"] or r["ms_per_token"])
            if U > 1 and best > slow * 1.02:
                a.plot([slow, best], [y, y], color=col, lw=5, alpha=0.35, solid_capstyle="round")
            hollow = key != "GPU" and key != "PD, copies"
            a.plot([slow], [y], "o", ms=8, color=col, markerfacecolor="white" if hollow else col, markeredgewidth=2)
            w, g = int(r["wafers"]), int(r["a100_40"])
            a.text((max(slow, best) if U > 1 else slow) * 1.25, y, " + ".join(x for x in (f"{w} wafer{'s' * (w > 1)}" if w else "", f"{g} A100" if g else "") if x), fontsize=8, va="center", color=INK, fontweight="bold")
        a.set_title(f"{m}, {U} user{'s' * (U > 1)}", loc="left", fontsize=9.5, fontweight="bold")
        a.set_yticks(range(len(WAYS))); a.set_yticklabels([w[1] for w in WAYS], fontsize=8.5)
        a.set_xticks([20, 100, 500, 2000]); a.set_xticklabels(["20", "100", "500", "2000"]); a.minorticks_off()
        if i == 1:
            a.set_xlabel("tokens per second for each user (log)")
fig.suptitle("Writing at 64K tokens of context per user.  Filled: measured.  Open: composed from measured parts, link 10 \u00b5s; the bar reaches from \"nothing overlaps\"\nto \"everything overlaps\".  Several users on one wafer are not built in any engine.", x=0.01, ha="left", fontsize=8.5, color=MUTED)
fig.subplots_adjust(left=0.215, right=0.985, top=0.87, bottom=0.095, wspace=0.08, hspace=0.3)
for e in ("png", "svg"):
    fig.savefig(ROOT / f"figures/strategies.{e}", dpi=170, facecolor="white")
