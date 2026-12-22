"""Fill order of the KV pool: which rectangles of pages take the next positions (csl/fill.csl), by the cost of a step.

    python3 models/deepseek_v2_lite/plan/fill_plan.py [--total 163840]

Cost of an attention step beyond its fixed part, for the fullest page with n slots, r page rows in use and pages up to w columns from the centre:
    SLOT n + ROW (r - 1) + COL w
SLOT: simulator (tests/test_pool.py: 12,684 cycles at 38 slots, 3,266 at 1 .. 2, two page rows). ROW: 43 rows down and up at 2.33 cycles per hop and one chain stage. COL: one column
farther from the centre is one hop more for the queries and one for the sums. Replace them by the region's stamps on CS-3.
The plan grows: every segment adds a slot everywhere, a band of columns on both sides, or a page row, whichever keeps the cost lowest per position added.
"""
import argparse

SLOT, ROW, COL = 253.0, 212.0, 4.7
PW, R = 377, 4
C = PW // 2


def cost(r, w, n): return SLOT * n + ROW * (r - 1) + COL * w


def width(w): return min(PW, 2 * w + 1)


def best(T):
    """The cheapest rectangle for T positions, any shape (the lower bound of the plan)."""
    return min((cost(r, w, n), r, w, n) for r in range(1, R + 1) for n in range(1, 130) for w in range(4, C + 1, 4) if r * width(w) * n >= T)


def plan(total, step=24):
    r, w, n = 1, 24, 1
    segs = [(0, 1, C - w, C + w + 1, 1)]
    have = width(w)
    track = [(have, r, w, n)]
    while have < total:
        opts = []
        if n < 130:
            opts.append(("n", r, w, n + 1))
        if w < C:
            opts.append(("w", r, min(C, w + step), n))
        if r < R:
            opts.append(("r", r + 1, w, n))
        # look ahead: the cheapest configuration for 1.5 times as many positions tells the direction
        _, br, bw, bn = best(min(total, int(have * 1.5)))
        def badness(o):
            k, r2, w2, n2 = o
            cap = r2 * width(w2) * n2
            over = max(0, r2 - br) * 2 + max(0, w2 - bw) / 24 + max(0, n2 - bn)
            return (over, cost(r2, w2, n2) / cap)
        k, r2, w2, n2 = min(opts, key=badness)
        if k == "n":
            segs.append((0, r, C - w, C + w + 1, 1))
        elif k == "w":
            segs += [(0, r, C - w2, C - w, n), (0, r, C + w + 1, C + w2 + 1, n)]
        else:
            segs.append((r, r + 1, C - w, C + w + 1, n))
        r, w, n = r2, w2, n2
        have = r * width(w) * n
        track.append((have, r, w, n))
    # equal neighbours become one segment with more slots
    out = []
    for s in segs:
        if out and out[-1][:4] == s[:4]:
            out[-1] = (*s[:4], out[-1][4] + s[4])
        else:
            out.append(s)
    return out, track


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--total", type=int, default=163840 + 8); a = a.parse_args()
    segs, track = plan(a.total)
    print(len(segs), "segments,", sum((b - x) * (d - c) * n for x, b, c, d, n in segs), "positions, SF", max(t[3] for t in track))
    print(",".join(":".join(map(str, s)) for s in segs))
    for T in (50, 100, 200, 400, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 163840):
        h, r, w, n = next(t for t in track if t[0] >= T)
        print(f"T {T:7d}: rows {r} half-width {w} slots {n}: cost {cost(r, w, n):7.0f}, best possible {best(T)[0]:7.0f}")
