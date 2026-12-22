"""Shape and index maps of the drafter: which weights and values live in which row and column (docs/drafter.md section 3). Imported by its generator, packer, twin and tests. No numpy.

Rows are numbered R = H (s - 1) + i over the strips s = 1 .. `strips`: i is the number of the region's stream row beside it, so on the wafer the rows of a mirrored strip run northwards."""
from __future__ import annotations

from dataclasses import dataclass

XD, CH, HD_ROW = 64, 24, 8                   # hidden values per column; MLP channels per row; dims of a head per row
PART = 48                                    # tokens of a vocabulary tile
LANE = 32                                    # hidden values of a lane PE (a region's stream PE)


@dataclass(frozen=True)
class DraftShape:
    strips: int = 4
    H: int = 208                             # cell rows of a strip = stream rows of a region
    period: int = 26                         # rows per head; the first `hr` of them have a part of it
    hr: int = 16
    group: int = 4                           # heads per KV group
    A: int = 24                              # attention columns
    NL: int = 5                              # layers
    va: int = 2                              # parts of 48 tokens of the short vocabulary in a row with a part of a head
    vi: int = 3                              # and in the other rows, whose cells have more room
    PM: int = 6                              # longest block, and most context positions of a pass
    mid: int = 2                             # the strip whose region mid row is the drafter's mid row

    def __post_init__(s):
        assert s.H % 4 == 0 and (s.H // 2) % s.period == 0 and s.hr <= s.period and s.rows // s.period % s.group == 0, s
        assert s.rows * CH % 48 == 0 and 1 <= s.mid <= s.strips

    @property
    def W(s): return s.H // 2                # cell columns: 64 W = 32 H hidden values
    @property
    def rows(s): return s.strips * s.H
    @property
    def D(s): return XD * s.W
    @property
    def FF(s): return CH * s.rows
    @property
    def hd(s): return HD_ROW * s.hr
    @property
    def heads(s): return s.rows // s.period
    @property
    def sources(s): return s.strips + 1      # layers of the target that send their hidden vector

    # ---- what row R holds
    def strip(s, R: int): return R // s.H + 1, R % s.H
    def sources_of(s, R: int):
        """numbers (0 ..) of the target layers whose hidden vector the row's lane PE has"""
        k = R // s.H + 1
        return (0, 1) if k == 1 else (k,)
    def channels(s, R: int):
        """The 24 MLP channels, in the order of the inputs of `down`: 16 of one block, 8 of another (6-bit blocks of 16 inputs; two rows share three blocks)"""
        a, odd = 48 * (R // 2), R % 2
        return list(range(a + 16 * odd, a + 16 * odd + 16)) + list(range(a + 32 + 8 * odd, a + 40 + 8 * odd))
    def head(s, R: int):
        """(head, its row r) or None"""
        h, r = divmod(R, s.period)
        return (h, r) if r < s.hr else None
    def qk_dims(s, r: int):
        """4 rope pairs (d, d + hd / 2): the first halves, then the second ones"""
        return [4 * r + i for i in range(4)] + [s.hd // 2 + 4 * r + i for i in range(4)]
    def v_dims(s, r: int): return list(range(HD_ROW * r, HD_ROW * r + HD_ROW))

    def parts(s, R: int): return s.vi if s.head(R) is None else s.va
    def first_token(s, R: int):
        """place of the row's first token in the short list"""
        n, r = divmod(R, s.period)
        return PART * (n * (s.hr * s.va + (s.period - s.hr) * s.vi) + min(r, s.hr) * s.va + max(r - s.hr, 0) * s.vi)
    @property
    def vocab(s): return s.first_token(s.rows)

    # ---- columns of the block: lane PE, cells, row PE, cells, attention PEs
    @property
    def XR(s): return 1 + s.W // 2           # row PE
    def xj(s, j): return 1 + j if j < s.W // 2 else 2 + j
    @property
    def XA(s): return 2 + s.W                # first attention column
    @property
    def width(s): return s.XA + s.A


PROD = DraftShape()


# ---- cell memory, the tiles in the order of their use: sources, layers [(qkv, o), gate|up half 0, half 1, down], vocabulary
MLP_W, DOWN_W, QKV_W, OUT_W, SRC_W, VOC_W = 480, 704, 544, 256, 320, 608     # words of a tile (csl/dcell.csl ALL)


def cell_size(s: DraftShape, R=None) -> int:
    """words of a cell of row R; None: of the fullest one"""
    if R is None: return max(cell_size(s, k) for k in range(s.period))       # (strip 1 has two sources)
    return 2 * SRC_W * len(s.sources_of(R)) + s.NL * (2 * MLP_W + DOWN_W + (QKV_W + OUT_W if s.head(R) else 0)) + 2 * VOC_W * s.parts(R)


@dataclass(frozen=True)
class Places:
    """Where the strips stand: first row and mirrored or not, in rows from the top of strip 1. Rows that no strip covers belong to the pools."""
    H: int
    strips: tuple                            # ((y0, flip), ..)

    @property
    def height(p): return max(y for y, _ in p.strips) + p.H + 1
    def y(p, s: int, i: int) -> int:
        """row of stream row i of strip s = 1 .., the strip's own mid row: i = None"""
        y0, flip = p.strips[s - 1]
        k = p.H // 2 if i is None else i + (i >= p.H // 2)
        return y0 + (p.H - k if flip else k)


def places(shape: DraftShape, gaps) -> Places:
    """strips below each other, gaps[k] pool rows behind strip k + 1; the strips with an even number are mirrored, as their regions"""
    y, out = 0, []
    for k in range(shape.strips):
        out.append((y, k % 2 == 1))
        y += shape.H + 1 + (gaps[k] if k < shape.strips - 1 else 0)
    return Places(shape.H, tuple(out))


PROD_PLACES = places(PROD, (56, 0, 47))


if __name__ == "__main__":
    s, p = PROD, PROD_PLACES
    ch = sorted(c for R in range(s.rows) for c in s.channels(R))
    assert ch == list(range(s.FF)) and s.width == 130
    dims = sorted((h, d) for R in range(s.rows) if s.head(R) for h, r in [s.head(R)] for d in s.qk_dims(r))
    assert dims == [(h, d) for h in range(s.heads) for d in range(s.hd)]
    ys = sorted(p.y(*s.strip(R)) for R in range(s.rows))
    assert len(set(ys)) == s.rows
    print(f"D {s.D}, channels {s.FF}, heads {s.heads} x {s.hd}, {s.vocab} tokens; {s.rows} rows on {p.height}, mid row {p.y(s.mid, None)} ({sum(y < p.y(s.mid, None) for y in ys)} rows above), other mid rows {[p.y(k, None) for k in range(1, 5) if k != s.mid]}")
