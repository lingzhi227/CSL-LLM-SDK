"""Which of the 5 x 9 slots of 129 x 129 PEs holds which layer? python3 models/qwen4/plan/slots.py [--seconds 60]
[--seed 0] [--out plan/slots.json]

41 slots hold the 40 layers and the drafting layer (M), 4 are free and hold the pools of the 11 sparse layers (every
4th layer and M), three of 36 rows in a slot, one above the other.
Rules: consecutive layers are neighbours, or in one row with one slot between them (the hand-off runs straight over
it: one more colour on its rows, about 300 cycles; M follows layer 39). With neighbours only there is no plan: the
chain alternates the colours of a chessboard, and the slots within two of a free one hold at most 8 of the 10 sparse
layers' colour; a sparse layer's pool is in a free slot of its column, at most two slots away (the links run straight
along the columns, through at most one other slot); at most 3 pools in a free slot. Layer 1 (n-gram rows) and layer 0
(embedding) are in the two eastern columns, M (head) too: the table and the vocabulary are in the strip east of the
grid.
Score: distance of layers 0, 1, 39, M from the strip and of pools from their regions (fewer passing links)."""
import argparse, itertools, json, random, time

W, H = 5, 9
NB = {(x, y): [(x + a, y + b) for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0)) if 0 <= x + a < W and 0 <= y + b < H]
    for x in range(W) for y in range(H)}
SPARSE = {l for l in range(40) if l % 4 == 3} | {40}


def match(pos, free):
    """a pool slot for every sparse layer, at most 3 each; the nearest first, with augmenting paths"""
    cand = {l: sorted((f for f in free if f[0] == pos[l][0] and 1 <= abs(f[1] - pos[l][1]) <= 2),
        key=lambda f: abs(f[1] - pos[l][1])) for l in SPARSE}
    got = {}
    def put(l, seen):
        for f in cand[l]:
            if f in seen: continue
            seen.add(f)
            here = [k for k, v in got.items() if v == f]
            if len(here) < 3:
                got[l] = f
                return True
            for k in here:
                if put(k, seen):
                    got[l] = f
                    return True
        return False
    return got if all(put(l, set()) for l in sorted(SPARSE, key=lambda l: len(cand[l]))) else None


HOP = {c: NB[c] + [(c[0] + a, c[1]) for a in (-2, 2) if 0 <= c[0] + a < W] for c in NB}
ID = {c: x for x, c in enumerate(sorted(NB))}
CELL = sorted(NB)
ADJ = [sum(1 << ID[n] for n in HOP[c]) for c in CELL]
ALL = (1 << W * H) - 1
COLS = [sum(1 << ID[c] for c in CELL if c[0] == x) for x in range(W)]
ROW = sum(1 << ID[c] for c in CELL if c[1] == 0)


def spread(m, free):  # all neighbours of a set of slots (column-major numbering: +-1 is north-south, +-H east-west)
    top = sum(1 << ID[(x, 0)] for x in range(W))
    bottom = sum(1 << ID[(x, H - 1)] for x in range(W))
    return (((m & ~bottom) << 1) | ((m & ~top) >> 1) | (m << H) | (m >> H) | (m << 2 * H) | (m >> 2 * H)) & free


def search(free, rng, budget):
    """a chain of 41 slots through all that are not free. Chessboard: it alternates colours, so it starts on the colour
    that has one slot more"""
    F = ALL ^ sum(1 << ID[f] for f in free)
    path, steps = [], 0
    ok = sum(1 << ID[c] for c in NB if any(f[0] == c[0] and 1 <= abs(f[1] - c[1]) <= 2 for f in free))
    east = COLS[W - 1] | COLS[W - 2]
    def good(left, c):  # the rest hangs together, beside c, and has at most one dead end
        if not left: return True
        seen = left & -left
        while True:
            n = seen | spread(seen, left)
            if n == seen: break
            seen = n
        if seen != left or not (ADJ[c] & left): return False
        ends, m = 0, left
        while m:
            i = (m & -m).bit_length() - 1
            m &= m - 1
            d = bin(ADJ[i] & left).count("1") + (ADJ[i] >> c & 1)
            if d == 0 or (d == 1 and (ends := ends + 1) > 1): return False
        return True

    def go(c, left):
        nonlocal steps
        steps += 1
        if steps > budget: return False
        l = len(path)
        bit = 1 << c
        if (l in SPARSE and not ok & bit) or ((l <= 1 or l == 40) and not east & bit): return False
        path.append(c)
        left &= ~bit
        if l == 40: return True
        if good(left, c):
            n, opt = ADJ[c] & left, []
            while n:
                i = (n & -n).bit_length() - 1
                n &= n - 1
                opt.append((2 * (abs(CELL[i][0] - CELL[c][0]) == 2) + .7 * bin(ADJ[i] & left).count("1") + rng.random(),
                    i))
            for _, i in sorted(opt):
                if go(i, left): return True
        path.pop()
        return False
    starts = [c for c in NB if c[0] >= W - 2 and c not in free]
    rng.shuffle(starts)
    for s in starts[:4]:
        steps = 0
        if go(ID[s], F): return [CELL[i] for i in path]
        path.clear()
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    rng, t0, best, tried, paths = random.Random(a.seed), time.time(), None, 0, 0
    while time.time() - t0 < a.seconds:
        free = rng.sample([c for c in CELL if 1 <= c[1] <= H - 2], 4)
        if len({f[0] for f in free}) < 3: continue
        tried += 1
        p = search(tuple(free), rng, 20000)
        if not p: continue
        paths += 1
        m = match(p, free)
        if not m: continue
        far = sum(abs(m[l][1] - p[l][1]) - 1 for l in SPARSE)
        hops = sum(abs(p[i][0] - p[i + 1][0]) == 2 for i in range(40))
        score = far + 1.5 * hops + 2 * (W - 1 - p[1][0]) + (W - 1 - p[0][0]) + 2 * (W - 1 - p[40][0]) + (W - 1 - p[39][0])
        if best is None or score < best[0]: best = (score, far, p, m, free)
    print(f"{tried} choices of free slots, {paths} chains, "
        + ("no plan" if not best else f"best score {best[0]} ({best[1]} pools one slot farther away)"))
    if best:
        _, _, p, m, free = best
        at = {c: f"{l:2}{'*' if l in SPARSE else ' '}" for l, c in enumerate(p)}
        at[p[40]] = " M*"
        for y in range(H): print("   ".join(at.get((x, y), "[P]") for x in range(W)))
        for f in sorted(free):
            print(f"pool slot {f}: layers", sorted(l if l < 40 else "M" for l in m if m[l] == f)
                if all(l < 40 for l in m if m[l] == f) else [l if l < 40 else "M"
                for l in sorted(k for k in m if m[k] == f)])
        turns = sum(p[i][0] == p[i + 1][0] for i in range(40))
        print(f"hand-offs: {40 - turns} east-west ({sum(abs(p[i][0] - p[i + 1][0]) == 2 for i in range(40))} of them over one slot), {turns} north-south")
        if a.out: json.dump(dict(slots=p, pools={str(k): v for k, v in m.items()}, free=free), open(a.out, "w"))
