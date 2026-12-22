"""Where do the 15 regions go? Exhaustive search over the 4 x 5 grid of slots (177 x 234 PEs each).   python3 models/gemma4/plan/floorplan_search.py

A region is 177 x 177 PEs, the other 57 rows of its slot hold the band row and the KV pool of its window layers. Regions 2, 5, 8, 11, 14 hold a full-attention layer and take a
second slot for its pool. Rows of slots are mirrored in turn, so that regions meet at a seam (slot rows 0|1, 2|3) or pools do (1|2, 3|4): a double slot lies over a pool border.
The hidden vector goes from region to region along the rows of PEs: to the slot beside it straight, over a seam by nested detours (out along the own row, over the seam, back),
over a pool border the same with the pools in between. Cost: the longest path in hops.
"""
import sys
from functools import lru_cache

C, R, S, H = 4, 5, 177, 234
FULL = {2, 5, 8, 11, 14}
POOL_BORDER = {(1, 2), (2, 1), (3, 4), (4, 3)}


def hop(a, b):
    (xa, ya), (xb, yb) = a, b
    dx = abs(xa - xb)
    if ya == yb: return S * dx                                   # straight
    if abs(ya - yb) != 1: return None
    gap = 2 * 57 if (ya, yb) in POOL_BORDER else 0
    return 2 * S + gap + S * (dx if dx else 1)                   # farthest row: across the region's height twice, and the width of the detour


def search(start_cols=(3,), end_cols=(3,)):
    best = [10 ** 9, []]

    def go(k, at, used, cost, path):
        if cost >= best[0] + 1: return
        if k == 15:
            if path[-1][0][0] in end_cols:
                if cost < best[0]: best[0], best[1] = cost, []
                best[1].append(list(path))
            return
        for y in range(R):
            for x in range(C):
                s = (x, y)
                if s in used: continue
                h = 0 if at is None else hop(at, s)
                if h is None or (at is None and x not in start_cols): continue
                if at is not None and abs(at[0] - x) > 1: continue        # only neighbours: longer ways cross other regions
                ext = [None]
                if k in FULL: ext = [(x, yy) for yy in (y - 1, y + 1) if (y, yy) in POOL_BORDER and (x, yy) not in used]
                for e in ext:
                    path.append((s, e))
                    go(k + 1, s, used | {s} | ({e} if e else set()), cost + h, path)
                    path.pop()
    go(0, None, frozenset(), 0, [])
    return best


if __name__ == "__main__":
    for sc, ec in (((3,), (3,)), ((0, 1, 2, 3), (0, 1, 2, 3))):
        cost, paths = search(sc, ec)
        print(f"first region in columns {sc}, last in {ec}: {len(paths)} floorplans, hand-offs {cost} hops in all")
        def wrap(p): return abs(p[0][0][1] - p[-1][0][1])
        p = min(paths, key=wrap) if paths else []
        g = [["  . "] * C for _ in range(R)]
        for k, (s, e) in enumerate(p):
            g[s[1]][s[0]] = f"{k:3}{'F' if k in FULL else ' '}"
            if e: g[e[1]][e[0]] = f"  |{k:<2}"[:4] if k > 9 else f"  |{k}"
        print("\n".join(" ".join(r) for r in g), "\n")
