#!/usr/bin/env python3
"""figures/scan.{png,svg}: time of one KV scan against the context, wafer and GPU, all measured except the dashed bound.  Needs matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
g = [r for r in csv.DictReader(open(ROOT / "data/derived/gpu_scan.csv")) if r["card_GB"] == "40" and r["batch"] == "1" and int(r["context"]) >= 1024]
w = [r for r in csv.DictReader(open(ROOT / "data/derived/breakeven_measured.csv")) if r["card_GB"] == "40"]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1b1b1b", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), sharey=True)
for ax, (m, title) in zip(axes, [("qwen38_27b", "Qwen3.8-27B"), ("gptoss20b", "GPT-OSS-20B"), ("deepseek_v2_lite", "DeepSeek-V2-Lite")]):
    G, A = [r for r in g if r["model"] == m], [r for r in w if r["model"] == m]
    x = [int(r["context"]) / 1000 for r in G]
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1, 1000); ax.set_xlim(0.8, 160)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.plot(x, [float(r["best_handshake_us"]) for r in G], color=ORANGE, lw=2, marker="o", ms=4)
    ax.plot(x, [float(r["lower_bound_us"]) for r in G], color=ORANGE, lw=1.4, ls=(0, (4, 2)))
    ax.plot([max(int(r["context"]), 1) / 1000 for r in A], [float(r["wafer_scan_us"]) for r in A], color=BLUE, lw=2, marker="o", ms=4)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel("context (thousand tokens)")
    ax.set_xticks([1, 4, 16, 64, 128]); ax.set_xticklabels(["1", "4", "16", "64", "128"])
    ax.minorticks_off()
axes[0].set_ylabel("one KV scan (\u00b5s, log)")
h = [plt.Line2D([], [], color=BLUE, lw=2, marker="o", ms=4), plt.Line2D([], [], color=ORANGE, lw=2, marker="o", ms=4), plt.Line2D([], [], color=ORANGE, lw=1.4, ls=(0, (4, 2)))]
fig.legend(h, ["CS-3, the KV pool of one layer", "one A100 40 GB, best code, with launch and completion", "the same A100 if only memory bandwidth counted"],
           loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.suptitle("One new token, one conversation: the wafer scans its KV cache faster than an A100 at every context we measured", x=0.01, ha="left", fontsize=9.5)
fig.tight_layout(rect=(0, 0.07, 1, 0.98))
for ext in ("png", "svg"):
    fig.savefig(ROOT / f"figures/scan.{ext}", dpi=170, facecolor="white")
