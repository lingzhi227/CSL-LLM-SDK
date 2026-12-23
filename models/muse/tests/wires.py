"""Where the cycles of an MLP block go that no PE spends on work, from the time stamps of tests/run_region.py --stamps. The PEs' clocks are not synchronous, so only differences on one PE are used:

    (stream: block start -> totals in) - (cell: A values in -> B sums sent)      = way of x' to the cell + everything from its sums to the root (a row's reduce, waiting for its slowest cell included)
    (cell: A sums sent -> B values in) - (mid: sums in -> packet out)            = a column's reduce from this cell on + way of the packet back to it, and what its arrival waits for in the cell

    python models/muse/tests/wires.py stamps-7000.npz
"""
import sys

import numpy as np

z = np.load(sys.argv[1])
c, st, m = z["cell"].astype(np.int64), z["stream"].astype(np.int64), z["mid"].astype(np.int64)                  # cell [H, W, 4 phases (MLP A, B, attention A, B), 5]
H, W = c.shape[:2]
NB = st.shape[1] - 4
d = lambda a, b: (b - a) & 0xFFFFFFFF
row = d(st[:, 4 + NB - 2], st[:, 1])[:, None] - d(c[:, :, 0, 0], c[:, :, 1, 4])
col = d(c[:, :, 0, 4], c[:, :, 1, 0]) - d(m[:, 0], m[:, 1])[None]
work = d(c[:, :, 0, 0], c[:, :, 0, 4]), d(c[:, :, 1, 0], c[:, :, 1, 4])
print("stream start -> totals:", np.percentile(d(st[:, 4 + NB - 2], st[:, 1]), (0, 50, 100)).astype(int), " mid sums -> packet:", np.percentile(d(m[:, 0], m[:, 1]), (0, 50, 100)).astype(int))
print("cell work A, B (values in -> sums sent):", *(np.percentile(w, (0, 50, 99, 100)).astype(int) for w in work))
x = np.abs(np.arange(W) + (np.arange(W) >= W // 2) - W // 2); y = np.abs(np.arange(H) + (np.arange(H) >= H // 2) - H // 2)
print("\nway of x' + row reduce, by the column's distance from the stream column (min / median / max over its cells)")
for a, b in ((1, 4), (5, 20), (40, 60), (100, 120), (200, 220), (290, 312)): print(f"  {a:3}-{b:3}: {np.percentile(row[:, (x >= a) & (x <= b)], (0, 50, 100)).astype(int)}")
print("column reduce + way of the packet, by the row's distance from the mid row")
for a, b in ((1, 4), (5, 20), (40, 60), (90, 104)): print(f"  {a:3}-{b:3}: {np.percentile(col[(y >= a) & (y <= b)], (0, 50, 100)).astype(int)}")
print("\nper row: slowest cell B work", np.percentile(work[1].max(1), (0, 50, 100)).astype(int), " per column: slowest cell A work", np.percentile(work[0].max(0), (0, 50, 100)).astype(int))
