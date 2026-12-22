#!/usr/bin/env python3
"""figures/border.{png,svg}: X4 with one A100, X4b with four (heads divided over the cards).  Left and middle: what k whole layers save against sharing every layer, over the round trip, predicted (lines) and measured (dots), 98K tokens.
Right: every border inside the delays that were run, predicted against measured.  Data: data/derived/x4_result.csv, x4_borders_result.csv, x4b_result.csv, x4b_borders_result.csv.  Needs matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, AQUA, ORANGE, INK, MUTED, GRID = "#257de0", "#00b894", "#f47230", "#1b1b1b", "#6b6b6b", "#e4e4e4"
read = lambda f: list(csv.DictReader(open(ROOT / f"data/derived/{f}.csv")))
R = [{k: float(v) for k, v in r.items()} for r in [x for x in read("x4_result") if x["cards"] == "1"] + [dict(x, cards=4) for x in read("x4b_result")]]
B = [x for x in read("x4_borders_result") if x["cards"] == "1"] + [dict(x, cards="4") for x in read("x4b_borders_result")]
N = 98304
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none"})
fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
for a in ax:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
for a, cards in zip(ax, (1, 4)):
    H = float(next(b for b in B if int(b["cards"]) == cards)["H_us"])
    get = lambda k, f: [(r["delay_us"] + H, r[f] / 1e3) for r in R if (r["cards"], r["context"], r["whole_layers"]) == (cards, N, k)]
    zero = {f: dict(get(0, f)) for f in ("predicted_us", "measured_us")}
    ks = sorted({int(r["whole_layers"]) for r in R if (r["cards"], r["context"]) == (cards, N)} - {0, 1})
    for k, col in zip(ks, (AQUA, BLUE)):
        p, m = get(k, "predicted_us"), get(k, "measured_us")
        a.plot([x for x, _ in p], [zero["predicted_us"][x] - y for x, y in p], color=col, lw=2)
        a.plot([x for x, _ in m], [zero["measured_us"][x] - y for x, y in m], "o", color=col, ms=6, markeredgecolor="white", markeredgewidth=1)
        a.annotate(f"{k} layers whole", (p[-1][0], zero["predicted_us"][p[-1][0]] - p[-1][1]), xytext=(0, 8 if k == ks[-1] else -30), textcoords="offset points", ha="right", fontsize=8.5, fontweight="bold")
    a.axhline(0, color=INK, lw=0.9)
    a.set_title(f"{cards} A100, 98K tokens", loc="left", fontsize=9.5, fontweight="bold")
    a.set_xlabel("round trip between wafer and GPU [µs]")
    a.set_xlim(0, 145); a.set_ylim(-0.75, 1.55)
ax[0].set_ylabel("ms per token saved against\nsharing every layer")
ax[0].text(0.03, 0.93, "keep whole layers", transform=ax[0].transAxes, fontsize=8, color=MUTED); ax[0].text(0.97, 0.05, "share every layer", transform=ax[0].transAxes, ha="right", fontsize=8, color=MUTED)
a = ax[2]
a.plot([0, 120], [0, 120], color=MUTED, lw=1)
inside = 0
for cards, col, name in (("1", ORANGE, "one A100"), ("4", BLUE, "four A100")):
    pts = [(float(b["steps_delay_us"]), float(b["measured_delay_us"])) for b in B if b["cards"] == cards and b["measured_delay_us"] not in ("at once", "never up to 130")]
    inside += len(pts)
    a.plot(*zip(*pts), "o", color=col, ms=7, markeredgecolor="white", markeredgewidth=1, label=f"{name}: {len(pts)} borders")
a.legend(frameon=False, fontsize=8.5, loc="upper left")
a.set_xlim(0, 120); a.set_ylim(0, 120); a.set_aspect("equal")
a.set_xlabel("border predicted [µs of added delay]"); a.set_ylabel("border measured")
a.set_title(f"{inside} borders inside the runs", loc="left", fontsize=9.5, fontweight="bold")
a.text(0.97, 0.05, f"{len(B) - inside} more lie outside the\ndelays, all as predicted", transform=a.transAxes, ha="right", fontsize=8, color=MUTED)
fig.text(0.01, 0.975, "Lines: predicted from the parts before the runs.  Dots: coupled runs, real A100 and messages, a clock that replays the wafer in front.", fontsize=8.5, color=MUTED, va="top")
fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.14, wspace=0.28)
for e in ("png", "svg"):
    fig.savefig(ROOT / f"figures/border.{e}", dpi=170, facecolor="white")
