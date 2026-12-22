#!/usr/bin/env python3
"""figures/placement.{png,svg}: which placement of Qwen3.8's KV cache gives the shortest token, against the round trip of the link.  Composed from measured parts
(analysis/placement.py says how and what is assumed).  Needs matplotlib and numpy."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import placement as p

BLUE, AQUA, MIX, ORANGE, ALLGPU, INK, MUTED, GRID = "#257de0", "#00b894", "#6a4ce2", "#f47230", "#6b6b6b", "#1b1b1b", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none"})
GPU, base = "1x40", p.vllm()[p.M]["2x40"]
Rs = np.geomspace(1, 5000, 150)
Ts = np.linspace(8192, 130000, 140)


def kind(T, R):
    """0 wafer alone, 1 every layer shared by position, 2 whole layers first, 3 two A100 alone.  Sharing must win at least 2 % over the wafer
    alone, and whole layers at least 2 % over sharing every layer, so that kinks of the measured curves do not draw regions."""
    t, k, c = p.placements(T, R, GPU)["best mix"]
    if T <= p.C and t > 0.98 * (p.B + p.N * p.w(T)):
        return 0
    if t > p.at(base, T):
        return 3
    return 2 if k and t < 0.98 * p.placements(T, R, GPU)["by position"][0] else 1


grid = np.array([[kind(T, R) for R in Rs] for T in Ts])
fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.24))
a.pcolormesh(Rs, Ts / 1000, grid, cmap=ListedColormap([BLUE, AQUA, MIX, ORANGE]), vmin=-0.5, vmax=3.5, shading="nearest", alpha=0.45, rasterized=True)
a.contour(Rs, Ts / 1000, grid, levels=[0.5, 1.5, 2.5], colors="white", linewidths=1.6)
a.set_xscale("log"); a.set_xlim(1, 5000); a.set_ylim(8.2, 130)
a.set_xlabel("one round trip of the link (µs, log)"); a.set_ylabel("context (thousand tokens)")
a.set_yticks([16, 44, 64, 96, 128])
for x, y, s in ((150, 27, "wafer alone"), (3.4, 88, "every layer\nshared by\nposition"), (330, 80, "whole layers on\nthe wafer, the\nrest shared"), (3000, 118, "two\nA100\nalone")):
    a.text(x, y, s, ha="center", va="center", fontsize=9 if x < 3000 else 8, fontweight="bold")
a.set_title("Shortest token: wafer + one A100 40 GB", loc="left", fontsize=10, fontweight="bold")

T = 130000
P = [p.placements(T, R, GPU) for R in Rs]
b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1, 5000); b.set_ylim(3, 110)
b.grid(color=GRID, lw=0.6); b.set_axisbelow(True)
for s in ("top", "right"):
    b.spines[s].set_visible(False)
for name, col in (("all KV on the GPU", ALLGPU), ("by position", AQUA), ("best mix", MIX)):
    b.plot(Rs, [q[name][0] / 1e3 for q in P], color=col, lw=2.2 if name != "best mix" else 3, zorder=3 if name != "best mix" else 2)
b.axhline(p.at(base, T) / 1e3, color=ORANGE, lw=2)
b.plot(Rs, [p.two_wafers(T, R) / 1e3 for R in Rs], color=BLUE, lw=2, ls=(0, (4, 2)))
b.set_yticks([3, 5, 10, 20, 30, 50]); b.set_yticklabels(["3", "5", "10", "20", "30", "50"]); b.minorticks_off()
names = ["all KV on the GPU", "every layer shared by position", "best mix: whole layers first", "two A100 40 GB alone, measured", "two wafers, modelled"]
b.legend([plt.Line2D([], [], color=c, lw=l, ls=d) for c, l, d in ((ALLGPU, 2.2, "-"), (AQUA, 2.2, "-"), (MIX, 3, "-"), (ORANGE, 2, "-"), (BLUE, 2, (0, (4, 2))))], names, loc="upper left", frameon=False, fontsize=8.5, ncol=1)
for x, t in ((10.7, "two Perlmutter nodes (measured)"), (1700, "our SDK path to the CS-3 (measured)")):
    for ax in (a, b):
        ax.axvline(x, color=INK if ax is a else MUTED, lw=0.9, ls=(0, (1, 2)), zorder=2)
    a.text(x * 0.93, 10, t, fontsize=7, rotation=90, va="bottom", ha="right")
b.set_xlabel("one round trip of the link (µs, log)"); b.set_ylabel("ms per token (log)")
b.set_title("At 130,000 tokens, which do not fit on one wafer", loc="left", fontsize=10, fontweight="bold")
fig.suptitle("Qwen3.8-27B, one conversation, no speculation.  Composed from separately measured parts, not a coupled system.", x=0.01, ha="left", fontsize=9, color=MUTED)
fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.12)
for ext in ("png", "svg"):
    fig.savefig(p.ROOT / f"figures/placement.{ext}", dpi=170, facecolor="white")
