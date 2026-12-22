"""Shapes and index maps of the Muse regions: which values live in which column (docs/design.md section 5). Imported by the generators, the packer, the twins and the tests.
Test sizes: a smaller Shape with the same structure (fewer heads, slices, columns). Nothing here imports numpy."""
from __future__ import annotations

from dataclasses import dataclass

X = 32                                  # hidden values per row
CH = 32                                 # channels per column
HIDDEN, FFN, HEADS, HD, KV_HEADS = 6656, 19968, 32, 128, 2
LAYERS, VOCAB, WINDOW = 52, 202048, 2048
REGIONS = ((0, 11, 2), (11, 22, 3), (22, 33, 3), (33, 44, 3), (44, 52, 2))        # (first layer, end, page rows of the pool)
FEATURES = (1, 13, 25, 37, 49)          # the drafter sees the hidden vector after these layers, one per region


def is_global(layer: int) -> bool: return layer % 4 == 3


@dataclass(frozen=True)
class Shape:
    H: int = HIDDEN // X                # cell rows
    W: int = FFN // CH                  # cell columns
    nh: int = HEADS // KV_HEADS         # query heads per KV group
    groups: int = KV_HEADS
    ns: int = 8                         # slices of 16 dims per head
    spare: int = 5                      # columns without attention behind every slice's block (production: 39 = 2 * 16 + 2 + 5)

    @property
    def qcols(s): return 2 * s.nh       # query columns of a slice: (head h, e), u = 2 h + e: each has 8 dims of one head
    @property
    def block(s): return s.qcols + 2 + s.spare                    # columns of a slice: query columns, k, v, spare

    def __post_init__(s):
        assert s.W == s.groups * s.ns * s.block, (s.W, s.groups * s.ns * s.block)
        assert s.W % 2 == 0 and s.H % 2 == 0

    # ---- what column j does in attention blocks
    def role(s, j: int):
        """('q', g, c, h, e) | ('k', g, c) | ('v', g, c) | None"""
        g, r = divmod(j, s.W // s.groups)
        c, u = divmod(r, s.block)
        if u < s.qcols: return "q", g, c, u >> 1, u & 1
        if u == s.qcols: return "k", g, c
        if u == s.qcols + 1: return "v", g, c
        return None

    def first(s, g: int, c: int) -> int: return g * (s.W // s.groups) + c * s.block

    # ---- dims of a head (0 .. 127) behind a role; HD = 16 ns
    def q_dims(s, c: int, e: int):
        """8 dims of a query column: 4 rope pairs (d, d + half); order: the 4 first halves, then the 4 second ones"""
        half = 8 * s.ns
        a = 8 * c + 4 * e
        return [a + i for i in range(4)] + [half + a + i for i in range(4)]
    def k_dims(s, c: int):
        """16 dims of a K slice: the 8 first halves of its rope pairs, then the 8 second ones"""
        half = 8 * s.ns
        return [8 * c + i for i in range(8)] + [half + 8 * c + i for i in range(8)]
    def v_dims(s, c: int): return list(range(16 * c, 16 * c + 16))
    def o_dims(s, c: int, e: int):
        """8 consecutive V dims of a query column: the inputs of its o tile, and the dims of its gate tile"""
        return list(range(16 * c + 8 * e, 16 * c + 8 * e + 8))

    # ---- positions -> PEs
    @property
    def XC(s): return s.W // 2          # stream column
    @property
    def YC(s): return s.H // 2          # mid row
    def xj(s, j): return j if j < s.XC else j + 1
    def yi(s, i): return i if i < s.YC else i + 1


PROD = Shape()


BACK = 64                                # positions behind the last accepted one that drafts may have used and that can be taken back (the tag's six bits)


@dataclass(frozen=True)
class Pool:
    """Pages of a region's pool, per KV group (docs/design.md section 7). The fill order of the global layers: plan/fill_plan.py."""
    rows: int                            # page rows
    width: int = 377                     # pages per page row
    win: int = WINDOW
    positions: int = 131072 + BACK

    @property
    def pages(s): return s.rows * s.width
    @property
    def slots(s):
        """per page of a global layer"""
        return -(-s.positions // s.pages)
    @property
    def ring(s):
        """The window layers' ring: (page rows, pages of each, slots of each). On the nearest pages, not on all: a step waits for the farthest page (docs/design.md section 7: measured against the full width)."""
        r, n = {2: (2, 4), 3: (3, 3)}[s.rows]
        return r, -(-(s.win + BACK) // (r * n)), n
    @property
    def entries(s): return s.ring[0] * s.ring[1] * s.ring[2]
    def words(s, n_global: int, n_window: int) -> int:
        """16-bit words of a cache PE's keys and values"""
        return 32 * (n_global * s.slots + n_window * s.ring[2])


if __name__ == "__main__":
    s = PROD
    seen = {}
    for j in range(s.W):
        r = s.role(j)
        seen.setdefault(None if r is None else r[0], 0); seen[None if r is None else r[0]] += 1
    print("columns by role:", seen)
    for rg, (a, b, n) in enumerate(REGIONS):
        p, glob = Pool(n), sum(is_global(l) for l in range(a, b))
        print(f"region {rg}: layers {a}-{b - 1}, {glob} global, {p.pages} pages per group, {p.slots} slots for {p.positions:,} positions, window ring {p.ring[0]} rows x {p.ring[1]} pages x {p.ring[2]} slots = {p.entries} entries: "
              f"{p.words(glob, b - a - glob)} words = {2 * p.words(glob, b - a - glob) / 1024:.1f} KB per cache PE")
