#!/usr/bin/env python3
"""figures/breakeven.{png,svg}: round-trip allowance of split e (KV scan on the GPU) against context.  Needs matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "data/derived/breakeven.csv")))
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1b1b1b", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none"})
PANELS = [("qwen38_27b", "Qwen3.8-27B, 16 crossings"), ("gptoss20b", "GPT-OSS-20B, 12 crossings"),
          ("deepseek_v2_lite", "DeepSeek-V2-Lite, 27 crossings")]
fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), sharey=True)
for ax, (m, title) in zip(axes, PANELS):
    ax.set_yscale("log")
    ax.set_ylim(1.5, 3000)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axhspan(1200, 1350, color="#d9d9d9", lw=0)
    ax.axhspan(64.6, 130.7, color="#ececec", lw=0)
    ax.axhline(33, color="#b5b5b5", lw=1)
    for key, color in (("e_scan_R_gpu_us", ORANGE), ("e_scan_R_wafer_us", BLUE)):
        for gpu, dash in (("1xA100-80", "-"), ("4xA100-80", (0, (4, 2)))):
            pts = [(int(r["context"]) / 1000, float(r[key])) for r in rows if r["model"] == m and r["gpu"] == gpu]
            good = [(c, v) for c, v in pts if v >= 1.5]
            # follow a falling line to the bottom of the axis instead of stopping in the air
            for (c0, v0), (c1, v1) in zip(pts, pts[1:]):
                if v0 >= 1.5 > v1:
                    good.append((c0 + (v0 - 1.5) / (v0 - v1) * (c1 - c0), 1.5))
            ax.plot(*zip(*good), color=color, ls=dash, lw=2, solid_capstyle="round")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel("context (thousand tokens)")
    ax.set_xlim(0, 46 if m == "qwen38_27b" else 136)
axes[0].set_ylabel("round-trip allowance per crossing (µs, log)")
axes[1].text(2, 1480, "SDK host path, measured 1.2–1.35 ms", fontsize=7.5, color=MUTED)
axes[1].text(2, 142, "GPU put + doorbell, SQD on B200, 65–131 µs", fontsize=7.5, color=MUTED)
axes[1].text(2, 36.5, "RoCE small-message round trip, Lamina, 33 µs", fontsize=7.5, color=MUTED)
h = [plt.Line2D([], [], color=c, ls=d, lw=2) for c in (ORANGE, BLUE) for d in ("-", (0, (4, 2)))]
fig.legend(h, ["equal to GPU-only, 1 A100", "equal to GPU-only, 4 A100 (ideal)", "equal to wafer-only, 1 A100", "equal to wafer-only, 4 A100 (ideal)"],
           loc="lower center", ncol=4, frameon=False, fontsize=8.5)
fig.suptitle("The split pays only below the lines: wafer times measured on a CS-3, GPU times are HBM-read lower bounds, link modelled",
             x=0.01, ha="left", fontsize=9.5, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
for ext in ("png", "svg"):
    fig.savefig(ROOT / f"figures/breakeven.{ext}", dpi=170, facecolor="white")
