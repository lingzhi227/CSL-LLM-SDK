#!/usr/bin/env python3
"""figures/users.{png,svg}: X1 (second version of X2: requests as CUDA graphs, users or heads over the cards, whichever is faster for each way).  Time of a token for each of several users at 64K tokens, one wafer (a clock) and four A100: predicted (lines) and measured (dots); below, what moving whole attention layers costs against moving only the scan.
Data: data/derived/x1_best.csv, x1_best_prediction.csv (analysis/x2_users.py); GPUs alone: vLLM, data/gpu/s1-*.  Needs matplotlib."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
AQUA, VIOLET, ORANGE, INK, MUTED, GRID = "#00b894", "#6a4ce2", "#f47230", "#1b1b1b", "#6b6b6b", "#e4e4e4"
read = lambda f: list(csv.DictReader(open(ROOT / f"data/derived/{f}.csv")))
MEAS, PRED = read("x1_best"), read("x1_best_prediction")
alone = {"Qwen3.8-27B": [(4, "s1-qwen-4x40-001"), (4, "s1-qwen-4x40-002")], "GPT-OSS-20B": [(1, "s1-oss-40-003")]}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none"})
fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.0), gridspec_kw=dict(height_ratios=[1.7, 1]), sharex="col")
for j, m in enumerate(("Qwen3.8-27B", "GPT-OSS-20B")):
    get = lambda rows, way, d: [(int(r["users"]), float(r[way + "_ms"])) for r in rows if r["model"] == m and r["cards"] == "4" and float(r["delay_us"]) == d and r[way + "_fits"] == "True"]
    a = ax[0][j]
    for way, col, label, dx, dy in (("KV", AQUA, "only the scan on GPUs", 6, -14), ("AFDL", VIOLET, "whole long attention layers on GPUs", 0, 9)):
        p, q = get(PRED, way, 0), get(MEAS, way, 0)
        a.plot(*zip(*p), color=col, lw=2, label=label)
        a.plot(*zip(*q), "o", color=col, ms=7, markeredgecolor="white", markeredgewidth=1)
    if j == 0:
        v = sorted((r["conversations"], r["ms_per_step"]) for f in ("s1-qwen-4x40-001",) for r in json.load(open(ROOT / f"data/gpu/{f}.json"))["write"] if r["context"] == 65536 and "ms_per_step" in r)
    else:                                                                    # one card measured; four cards: the same time for four times the users
        v = sorted((4 * r["conversations"], r["ms_per_step"]) for r in json.load(open(ROOT / "data/gpu/s1-oss-40-003.json"))["write"] if r["context"] == 65536 and "ms_per_step" in r)
    a.plot(*zip(*v), "s-", color=ORANGE, lw=1.5, ms=5.5, markeredgecolor="white", markeredgewidth=1, label="no wafer: 4 A100 with vLLM" if j == 0 else "")
    if j == 0:
        for x in (a, ax[1][0]):
            x.axvspan(6, 40, color="#f3f3f3", lw=0, zorder=0)
        a.text(6.3, 46, "more than 6 users: their recurrent\nstates do not fit on one wafer", fontsize=8, color=MUTED, va="center")
    a.set_yscale("log"); a.set_xscale("log", base=2)
    a.set_title(f"{m}, 64K tokens each", loc="left", fontsize=10, fontweight="bold")
    b = ax[1][j]
    for d, ls, mark in ((0, "-", "o"), (100, "--", "D")):
        r = lambda rows: [(int(x["users"]), float(x["AFDL_over_KV"])) for x in rows if x["model"] == m and x["cards"] == "4" and float(x["delay_us"]) == d and x["AFDL_fits"] == "True"]
        b.plot(*zip(*r(PRED)), ls, color=INK, lw=1.6, label=f"{'real network' if d == 0 else 'real network + 100 µs'}")
        b.plot(*zip(*r(MEAS)), mark, color=INK, ms=5.5, markerfacecolor=INK if d == 0 else "white", markeredgecolor=INK)
    b.axhline(1, color=MUTED, lw=1)
    b.set_ylim(0.9, 1.8)
    b.set_xlabel("users at the same time")
    for x in (a, b):
        x.grid(color=GRID, lw=0.6); x.set_axisbelow(True)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
    ticks = (1, 2, 4, 8, 16, 32) if j == 0 else (4, 8, 16, 32, 64)
    b.set_xticks(ticks); b.set_xticklabels(ticks)
    a.set_xlim(0.9 if j == 0 else 3.6, 36 if j == 0 else 72)
    a.set_yticks((2, 5, 10, 20, 50)); a.set_yticklabels(("2", "5", "10", "20", "50")); a.minorticks_off()
    a.set_ylim(1.4, 60)
ax[0][0].set_ylabel("ms per token of each user (log)"); ax[1][0].set_ylabel("whole layers / scan only")
ax[0][0].legend(frameon=False, fontsize=8.5, loc="lower right"); ax[1][1].legend(frameon=False, fontsize=8, loc="upper right")
fig.text(0.01, 0.985, "Lines: predicted from the parts before the runs.  Dots: coupled runs, four real A100 and messages over the network, a clock that replays one wafer in front.\nEach way with its best number of groups and of whole layers on the wafer, and with users or heads divided over the cards, whichever is faster.\n"
         "A wafer that serves several users in turn is not built.  GPUs alone, right: one card measured, four cards = four times the users.", fontsize=8.5, color=MUTED, va="top")
fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.08, wspace=0.14, hspace=0.14)
for e in ("png", "svg"):
    fig.savefig(ROOT / f"figures/users.{e}", dpi=170, facecolor="white")
