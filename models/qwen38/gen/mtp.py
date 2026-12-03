#!/usr/bin/env python3
"""The MTP draft layer as its own region program (docs/mtp.md §6): geometry, row roles, collectives,
colors, the KV pools, per-PE parameters and the layout (WSE-3, SDK 2.10.1).

One MTP step (position t, the pair (token x_{t+1}, normed hidden n_t)) is three blocks on one rectangle,
each "A phase then B phase" as in the main region (docs/region.md):
  block 0  fc         A: the heads multicast a zero packet that the cells drop. B: every row end
                      normalizes its slice of [e | g] (pre_fc_norm_embedding / pre_fc_norm_hidden: sums
                      of squares allreduced along the row-end column) and multicasts it as bf16 along
                      its row; the cells' BF16 fc tiles (exact f32 GEMV) -> column sums -> heads, whose
                      residual from x = 0 leaves x = bf16(fc([e | g])).
  block 1  attention  heads: input_layernorm, 128-group FP8, A multicast; cells: q | gate, k, v pieces;
                      row ends: bf16 sums, q/k RMSNorm (allreduce), RoPE (slices 0, 1), FP8 KV codec, the
                      slice packet into the group's paged KV pool (gen/kv_pool.py; csl/attn/cache_kv.csl,
                      softmax_kv.csl unchanged), ob back, x sigmoid(gate), 128-group FP8 (allreduce of the
                      maxima) -> B (o_proj); heads: h1 = bf16(x + bf16(o)).
  block 2  MLP        heads: post_attention_layernorm, A (gate | up pieces); row ends: LUT SiLU * up, local
                      128-groups -> B (down); heads: y = bf16(h1 + bf16(down)).
y stays at the heads (the lm_head takes it; mtp.norm is the head's second gain, docs/mtp.md §4.6).
The heads (csl/mlp/head.csl) and the norm root (csl/mlp/normroot.csl) are the main region's programs
with L = 3 blocks; the A packet and the B sums are tile-agnostic, so only the cells and row ends are new.

Geometry (rectangle RW x (H + 1), RW = W + 2 + 9):
   x = 0          loader column (csl/mtp/loader.csl): streams row y's weights to its cells (counter filters)
   x = 1 .. W     head j = x - 1 on row 0 (16 hidden values each, 8-head FP8 groups); cell (i, j) on row i + 1
   x = XR = W + 1 row ends (rows 1 .. H); the norm root at (XR, 0)
   x = XP = W + 2 the KV page strip: group g's 8 pages on rows 1 + 8g .. 8 + 8g (8 cache PEs + softmax PE)
Rows i < 8G are attention rows (group g = i // 8, packet slice r = i % 8: q of the group's 6 heads, k and v
of dims slice_dims(r); output slice co = (r - 1) % 8: the pool returns ob of slice co to this row, which
holds gate of slice co), the F rows below hold no attention values. Every row has an MLP range (whole
128-groups) and an fc input range, chosen so that every cell holds about the same number of weight words.

Cells are memcpy-free (docs/context-max.md §6): the MTP layer's 477 MB do not fit 12,480 cells with the
memcpy runtime (~3 KB each). They pass the memcpy colors through, take their weights from the loader
stream once, and run arrival-driven passes; the host reads the heads and row ends only.

Engine order: ref/mtp_engine.py follows this plan (the collectives' routes give every summation order).

    python3 gen/mtp.py --W 16 --G 1 --I 1280 --F 2 --NR 16 --out debug/mtr/s16        # simulator shape
    python3 gen/mtp.py --out debug/mtr/prod                                            # production (NR 208)

In the closed loop (--loop; docs/pipeline.md §7.4, docs/mtp.md §7.6; off: the layout above, unchanged) nothing is
host-written per step:
  inputs  e and g reach the row ends over two lanes down the row-end column (csl/mtp/lane_rx.csl: a peel receive
          that stays armed, into a ring; bf16 pairs, the farthest row end's words first). No row end takes both:
          assign_rows puts the e / g boundary on a row edge. e enters at the column's top (the port at the norm
          root's PE, (XR, 0)), g at the bottom (the last row end's PE); the rows' ranges are stream positions, which
          descend from each lane's entry. The streams' orders (fc_order): g in ascending hidden index; e descending
          by head, each head's 16 values ascending (the wafer's e chain, docs/integrated-build.md §4.3), so the
          nearest e row end holds the lowest heads. Rings: e in order (E_RING slots), g indexed by the tag's g
          count (G_RING slots).
  tag     one word per step (t | (c mod 2^15) << 16 | KV-only << 31) into the norm root (csl/mlp/normroot.csl LT,
          its color from the wafer's tag segments: lt_in(RG)), which sends it one hop south to row end 0 (a RoPE
          row, no fc inputs). Row end 0 puts t, c and the bit into a first phase of the row-end column allreduce
          (XC), so every row end has them before it reads its inputs; the pools run in pass mode with t in the
          packet (gen/kv_pool.with_tag).
  passes  row ends start the next step when the previous one ends (row 0 contributes when the tag is in, e rows
          read their next e, g rows wait until their g count has passed c); the heads as the region heads.
  --test-feeders: the simulator's stand-ins for the lanes and the tag source (csl/mtp/feeder.csl at idle PEs of the
          page strip: e and the tag in row 0, g in the last row; host-written per step).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen import kv_pool as KP  # noqa: E402
from gen.attn import f32  # noqa: E402
from gen.attn_band import band_ex  # noqa: E402
from gen.region_attn import rope_struct  # noqa: E402
from gen.collectives import (CS3, SIM, ColorRegistry, LineCollective, PEResources, Region,  # noqa: E402
                             ResourceError, Route, Scope, best_segment, column_multicast, column_reduce,
                             csl_route, csl_struct, merge_routes, multicast_resources, reduce_resources,
                             row_multicast, row_reduce, verify)
from gen.mlp import (EPS, HEAD_GROUP, HO_ROLE_BOOLS, HO_ROLE_FIELDS, HO_ROLE_STRUCT, HO_ROLE_STUB, NEWTON,  # noqa: E402
                     PER_HEAD, RSQRT_MAGIC, _arr, _cfg_arrays, _route_classes, corner_params, head_params)

# ---------------------------------------------------------------- the layer's shapes
NH, HD, NC, SD = KP.NH, KP.HD, KP.NC, KP.D      # 6 query heads per KV group, head_dim 256, 8 slices of 32
BLOCKS = 3                                      # fc, attention, MLP (the heads' L)
A_PIECE = 32                                    # rows of an A piece (one 128-row block, one scale)
A_CHUNK = 2 * A_PIECE                           # A reduce length: a chunk = two pieces
B_SEG = 32                                      # inputs of a B segment (one scale)
FC_CHUNK = 8                                    # fc inputs per widening step (csl/mtp/cell.csl)
PIECE_WORDS = A_PIECE * PER_HEAD // 2           # 256 u16 words: 512 E4M3 codes, two per word (gen/weights.pack_tile)
SEG_WORDS = B_SEG * PER_HEAD // 2               # 256
ATT_CHUNKS = 7                                  # q (6 heads: 3 chunks), k | v, gate (3 chunks): 448 values
ROPE_SLICES = (0, 1)                            # dim slices with the rotary dims (gen/attn_band.slice_dims)
NV = 12                                         # allreduce slots per KV group (q/k norms: 0..6; maxima: 6 half + h)
PAGES = 8                                       # KV pages per group: one strip of 8 on the group's rows (default)
SRAM = 49152
CELL_FIXED = 7900                               # cell bytes besides weights (estimate; the link is the check)
WAFER_MEMCPY = dict(h2d=10)                     # --wafer: the wafer memcpy's colors the MTP keeps off: its streaming H2D
                                                # color (MEMCPYH2D_DATA_1_ID, the loaders' stream) and any in "reserve"
WAFER_PORTS = dict(e=9, g=6)                    # --wafer --loop: the colors the e / g streams arrive on from the EAST at
                                                # their ports (the wafer's relays: e on 9, the y lane has 7 there; g on 6,
                                                # the lanes' own, checked)
WAFER_TAG = 15                                  # --wafer --loop: the tag route's color into the norm root (the wafer's)
E_RING = 4                                      # loop: e slots per row end (the corner's window W = K + 1)
G_RING = 8                                      # loop: g slots (up to 2K + 1 newer g's before a step reads, K = 3)
E_BLOCK = 16                                    # the e stream's blocks: one head's 16 values (fc_order)


@dataclass(frozen=True)
class Dims:
    """Shapes of the MTP layer. The production layer is W = 320 (hidden 5120), G = 4 (24 query heads),
    I = 17408; reduced shapes for the simulator keep the head structure (6 heads of 256 per group)."""
    W: int = 320          # column heads, 16 hidden values each
    G: int = 4            # KV groups
    I: int = 17408        # MLP intermediate size (whole 128-groups)
    F: int = 7            # rows without an attention role

    @property
    def D(self) -> int:
        return PER_HEAD * self.W

    @property
    def H(self) -> int:
        return NC * self.G + self.F

    @property
    def NG(self) -> int:
        return self.I // 128


PRODUCTION = Dims()


@dataclass
class Row:
    """The roles of cell row i (its cells and its row end). Index ranges are into the layer's tensors."""
    i: int
    g: int = -1           # KV group (attention rows; -1: F row)
    r: int = -1           # packet slice (q of the group's heads, k, v)
    m0: int = 0           # first MLP 128-group
    m: int = 0            # MLP 128-groups
    f0: int = 0           # first fc input (index into [e | g], 2D values)
    nf: int = 0           # fc inputs (a multiple of FC_CHUNK)

    @property
    def attn(self) -> bool:
        return self.g >= 0

    @property
    def co(self) -> int:
        """The output slice this row receives from the pool (and whose gate it holds)."""
        return (self.r - 1) % NC if self.attn else -1

    def a_chunks(self, b: int) -> int:
        return (0, ATT_CHUNKS if self.attn else 0, 4 * self.m)[b]

    def b_segs(self, b: int) -> int:
        """B segments of block b (fc: inputs, not segments)."""
        return (self.nf, NH if self.attn else 0, 4 * self.m)[b]

    def b_words(self, b: int) -> int:
        """B packet words of block b: fc bf16 pairs; [scales | f16 pairs] otherwise; 0 = no packet."""
        if b == 0:
            return self.nf // 2
        n = self.b_segs(b)
        return n + n * B_SEG // 2 if n else 0

    def offsets(self) -> Dict[str, int]:
        """u16 word offsets of the cell's weight array: fc, A1 (attention pieces), B1 (o_proj segments),
        A2 (MLP pieces), B2 (down segments), then the BF16 scales in the same order (SC*)."""
        o = dict(FC=0)
        o["A1"] = o["FC"] + PER_HEAD * self.nf
        o["B1"] = o["A1"] + 2 * self.a_chunks(1) * PIECE_WORDS
        o["A2"] = o["B1"] + self.b_segs(1) * SEG_WORDS
        o["B2"] = o["A2"] + 2 * self.a_chunks(2) * PIECE_WORDS
        o["SC"] = o["B2"] + self.b_segs(2) * SEG_WORDS
        o["SA1"] = o["SC"]
        o["SB1"] = o["SA1"] + 2 * self.a_chunks(1)
        o["SA2"] = o["SB1"] + self.b_segs(1)
        o["SB2"] = o["SA2"] + 2 * self.a_chunks(2)
        o["END"] = o["SB2"] + self.b_segs(2)
        return o

    @property
    def words(self) -> int:
        """u16 weight words of a cell, padded to a multiple of 16 (the loader's 8 W-word chunks)."""
        return -(-self.offsets()["END"] // 16) * 16

    # ---------------------------------------------------------------- index maps (packer, reference)
    def a_pieces(self, b: int) -> List[Tuple[str, List[int]]]:
        """(tensor, 32 output rows) of every A piece of block b, in chunk order."""
        if b == 1 and self.attn:
            hs = [NH * self.g + h for h in range(NH)]
            q = [("q_proj", [512 * hh + d for d in slice_dims(self.r)]) for hh in hs]
            kv = [("k_proj", [HD * self.g + d for d in slice_dims(self.r)]),
                  ("v_proj", [HD * self.g + d for d in slice_dims(self.r)])]
            gate = [("q_proj", [512 * hh + HD + d for d in slice_dims(self.co)]) for hh in hs]
            return q + kv + gate
        if b == 2:
            out = []
            for k in range(4 * self.m):
                rows = list(range(128 * self.m0 + 32 * k, 128 * self.m0 + 32 * k + 32))
                out += [("gate_proj", rows), ("up_proj", rows)]
            return out
        return []

    def b_inputs(self, b: int) -> Tuple[str, List[List[int]]]:
        """(tensor, input columns per segment) of block b's B tile (fc: the nf positions, which fc_order maps to
        the fc inputs)."""
        if b == 0:
            return "fc", [list(range(self.f0, self.f0 + self.nf))]
        if b == 1:
            return "o_proj", ([[HD * (NH * self.g + h) + d for d in slice_dims(self.co)] for h in range(NH)]
                              if self.attn else [])
        return "down_proj", [list(range(128 * self.m0 + 32 * k, 128 * self.m0 + 32 * k + 32))
                             for k in range(4 * self.m)]

    def fc_parts(self, D: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """This row end's ranges of e = [0, D) and of g = [D, 2D), as stream positions inside each vector (fc_order
        maps them to the hidden index)."""
        lo, hi = self.f0, self.f0 + self.nf
        return (min(lo, D), min(hi, D)), (max(lo, D) - D, max(hi, D) - D)


def fc_order(D: int) -> List[int]:
    """The fc input at each position of the row ends' inputs (the rows' f0 .. f0 + nf, fc_parts): the e stream's
    order on [0, D), descending by head, each head's E_BLOCK values ascending (the wafer's e chain over region 0's
    heads arrives so, docs/integrated-build.md §4.3; the nearest e row end keeps the stream's tail, the lowest
    heads); g on [D, 2D) ascending (no map). The same in every mode: the weights' fc columns, the
    pre_fc_norm_embedding gains, the host-written inputs and the reference all follow it."""
    assert D % E_BLOCK == 0
    return [E_BLOCK * h + k for h in reversed(range(D // E_BLOCK)) for k in range(E_BLOCK)] + list(range(D, 2 * D))


def slice_dims(c: int) -> List[int]:
    """Head dims of slice c (gen/attn_band.py: slices 0 and 1 hold the RoPE pairs (d, d + 32))."""
    from gen.attn_band import slice_dims as sd
    return sd(c)


def _fc_fill(base: List[int], takes: List[bool], total: int) -> Tuple[int, List[int]]:
    """Water filling of `total` fc inputs over rows with weight words `base` (FC_CHUNK steps, rows with takes):
    (the level, inputs per row)."""
    lo, hi = 0, max(base) + PER_HEAD * total
    while lo < hi:                         # smallest level whose fill holds all fc inputs
        mid = (lo + hi) // 2
        fill = sum(max(0, (mid - b) // (PER_HEAD * FC_CHUNK)) * FC_CHUNK for b, t in zip(base, takes) if t)
        lo, hi = (mid + 1, hi) if fill < total else (lo, mid)
    nf = [max(0, (lo - b) // (PER_HEAD * FC_CHUNK)) * FC_CHUNK if t else 0 for b, t in zip(base, takes)]
    extra = sum(nf) - total
    for k in sorted(range(len(base)), key=lambda k: -(base[k] + PER_HEAD * nf[k])):
        if extra <= 0:
            break
        take = min(extra, nf[k])
        nf[k] -= take
        extra -= take
    return lo, nf


def assign_rows(d: Dims, split: bool = False) -> List[Row]:
    """Row roles with balanced cell weights: attention rows first, then the F rows; MLP groups go one by one to
    the row with the fewest weight words (contiguous ranges in row order); the fc inputs fill the rows up to a
    common level (water filling, FC_CHUNK steps), exactly 2D in all.
    split (the closed loop's lanes): no row takes both e and g. The rows above a boundary take e, the rows below
    take g (the boundary where the higher of the two levels is lowest); the e ranges (stream positions, fc_order)
    descend with the row (the e lane enters at the top: its farthest row end, the lowest one, takes the stream's
    first positions), the g ranges ascend (the g lane enters at the bottom)."""
    rows = [Row(i, g=i // NC, r=i % NC) if i < NC * d.G else Row(i) for i in range(d.H)]
    for _ in range(d.NG):                  # (the RoPE rows get no fc inputs: they take MLP groups first)
        min(rows, key=lambda rw: (rw.words - (4096 if rw.attn and rw.r in ROPE_SLICES else 0), -rw.i)).m += 1
    m0 = 0
    for rw in rows:
        rw.m0, m0 = m0, m0 + rw.m
    base = [rw.words for rw in rows]
    takes = [not (rw.attn and rw.r in ROPE_SLICES) for rw in rows]   # the RoPE rows' row ends are full (cos / sin)
    total = 2 * d.D
    if not split:
        _, nf = _fc_fill(base, takes, total)
        f0 = 0
        for rw, n in zip(rows, nf):
            rw.f0, rw.nf, f0 = f0, n, f0 + n
        assert f0 == total and m0 == d.NG
        return rows
    best = None
    for s in range(1, d.H):                # rows < s take e, rows >= s take g
        if not any(takes[:s]) or not any(takes[s:]):
            continue
        le, nfe = _fc_fill(base[:s], takes[:s], d.D)
        lg, nfg = _fc_fill(base[s:], takes[s:], d.D)
        if best is None or max(le, lg) < best[0]:
            best = (max(le, lg), nfe + nfg, s)
    _, nf, s = best
    f0 = 0
    for k in reversed(range(s)):           # e: the lowest e row has the stream's first positions
        rows[k].f0, rows[k].nf, f0 = f0, nf[k], f0 + nf[k]
    assert f0 == d.D
    for k in range(s, d.H):                # g: ascending with the row
        rows[k].f0, rows[k].nf, f0 = f0, nf[k], f0 + nf[k]
    assert f0 == total and m0 == d.NG
    assert all(rw.fc_parts(d.D)[0][1] == rw.fc_parts(d.D)[0][0] or rw.fc_parts(d.D)[1][1] == rw.fc_parts(d.D)[1][0]
               for rw in rows), "a row takes both e and g"
    return rows


# ---------------------------------------------------------------- the plan
@dataclass
class MtpPlan:
    dims: Dims
    NR: int = 208                     # KV positions per page (one layer; the softmax PE's buffers cap it, ~220)
    kv: str = "fp8"                   # KV format of the pools
    pages: int = PAGES                # KV pages per group: strips of 8 side by side east of the row ends (one in the
                                      # middle-strip rectangle; positions pages x NR; docs/integrated-build.md §5)
    kv_window: bool = False           # the pools hold the last pages x NR positions (csl/attn/kv_fill.csl WINDOW)
    rows: List[Row] = field(default_factory=list)
    colls: Dict[str, LineCollective] = field(default_factory=dict)
    colors: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    pools: List[KP.KVPool] = field(default_factory=list)
    load_color: int = -1
    h2d_color: int = -1
    cell_res: Dict[str, Dict[str, int]] = field(default_factory=dict)
    head_cls: List[int] = field(default_factory=list)
    head_params: List[Dict[str, object]] = field(default_factory=list)
    corner_params: Dict[str, object] = field(default_factory=dict)
    end_params: List[Dict[str, object]] = field(default_factory=list)
    checks: Dict[str, object] = field(default_factory=dict)
    loop: bool = False                # the closed loop's inputs and tag (see the module docstring; off: unchanged)
    e_ring: int = E_RING
    g_ring: int = G_RING
    feeders: bool = False             # the simulator's lane / tag stand-ins (csl/mtp/feeder.csl)
    lanes: Dict[str, object] = field(default_factory=dict)   # loop: the e / g lanes and the tag (plan.json "loop")
    wafer_memcpy: Optional[Dict[str, object]] = None   # a wafer build: the wafer memcpy's colors (WAFER_MEMCPY): the
                                                       # loaders stream on its H2D color, which nothing else uses
    e_port_c: int = 0                 # loop: the color the e / g streams arrive on at their ports (0: the lanes' own)
    g_port_c: int = 0
    port_holds: List[tuple] = field(default_factory=list)    # loop: (name, colors, scope) of the port colors' paths
    tag_c: int = 0                    # loop: the tag's color into the norm root, held there (0: a placeholder of its own)
    stress: bool = False              # tests: the heads with csl/mlp/head.csl DBG (weights[2] / [3]: delays, 16-cycle
                                      # units, before each pass start / y send; weights 5 words)

    @property
    def wafer(self) -> bool:
        return self.wafer_memcpy is not None

    # geometry (the attributes ref.mlp_slice.norm_order and the line-sum helpers read)
    @property
    def W(self) -> int:
        return self.dims.W

    @property
    def H(self) -> int:
        return self.dims.H

    @property
    def XR(self) -> int:
        return self.W + 1

    @property
    def XP(self) -> int:
        return self.W + 2

    @property
    def YH(self) -> int:
        return 0

    @property
    def RW(self) -> int:
        return self.XP + KP.WB * (self.pages // NC)

    def cell_x(self, j: int) -> int:
        return 1 + j

    def cell_y(self, i: int) -> int:
        return 1 + i

    def head_index(self, x: int) -> int:
        return x - 1

    @property
    def cslc_params(self) -> str:
        """The cslc flag this layout needs (the loaders' streaming color)."""
        return f"--params=MEMCPYH2D_DATA_1_ID:{self.h2d_color}"

    @property
    def tag(self) -> str:
        d = self.dims
        return f"mtp-w{d.W}g{d.G}i{d.I}f{d.F}-nr{self.NR}-{self.kv}"

    def to_json(self) -> Dict[str, object]:
        return dict(dims=asdict(self.dims), NR=self.NR, kv=self.kv, **({"pages": self.pages} if self.pages != PAGES else {}),
                    **({"kv_window": True} if self.kv_window else {}),
                    rows=[asdict(r) for r in self.rows], colors=self.colors,
                    load_color=self.load_color, h2d_color=self.h2d_color, cslc_params=self.cslc_params, XR=self.XR, XP=self.XP, RW=self.RW,
                    pools=[p.spec() for p in self.pools], checks=self.checks,
                    collectives={k: c.info for k, c in self.colls.items()},
                    **({"loop": dict(self.lanes, e_ring=self.e_ring, g_ring=self.g_ring, feeders=self.feeders,
                                     **({"e_port_c": self.e_port_c} if self.e_port_c else {}),
                                     **({"g_port_c": self.g_port_c} if self.g_port_c else {}),
                                     **({"tag_c": self.tag_c} if self.tag_c else {}))}
                       if self.loop else {}),
                    **({"wafer_memcpy": self.wafer_memcpy} if self.wafer else {}),
                    **({"stress": True} if self.stress else {}))


NR_MTP = 208                                    # positions per MTP page: softmax_kv.csl's NR-sized buffers (~170 B per
                                                # slot) end at 40,160 B (the cache PE would take 544 at NL = 1)


def mtp_plan(dims: Dims = PRODUCTION, NR: int = NR_MTP, model=SIM, seg_a: Optional[int] = None, kv: str = "fp8",
             loop: bool = False, e_ring: int = E_RING, g_ring: int = G_RING, feeders: bool = False,
             pages: int = PAGES, kv_window: bool = False, wafer_memcpy: Optional[Dict[str, object]] = None,
             e_port_c: int = 0, g_port_c: int = 0, tag_c: int = 0, stress: bool = False) -> MtpPlan:
    """The plan of the MTP region; kv: the KV cache format ('fp8': E4M3 + E8M0 per 32 dims, the production default;
    'f16': lossless, the exact option, ref/kv_pages.py). loop: the closed loop's lanes and tag (module docstring);
    feeders: their simulator stand-ins. wafer_memcpy (a wafer build, WAFER_MEMCPY): the wafer memcpy's colors; e_port_c,
    g_port_c: the colors the e / g streams arrive on at their ports; tag_c: the tag's color into the norm root (with
    wafer_memcpy and the loop: WAFER_PORTS e, WAFER_TAG unless given; g is checked against WAFER_PORTS)."""
    if wafer_memcpy is not None and loop:      # the wafer's relay and tag route colors unless given
        e_port_c = e_port_c or WAFER_PORTS["e"]
        tag_c = tag_c or WAFER_TAG
    p = MtpPlan(dims, NR, kv=kv, pages=pages, loop=loop, e_ring=e_ring, g_ring=g_ring, feeders=feeders and loop,
                kv_window=kv_window, wafer_memcpy=dict(wafer_memcpy) if wafer_memcpy is not None else None,
                e_port_c=e_port_c, g_port_c=g_port_c, tag_c=tag_c, stress=stress)
    assert loop or not (e_port_c or g_port_c or tag_c), "port and tag colors: a --loop build"
    assert pages >= NC and pages % NC == 0, "pages per group: strips of 8 (one per group's 8 rows)"
    W, H, XR = dims.W, dims.H, p.XR
    assert W % HEAD_GROUP == 0 and dims.I % 128 == 0 and dims.D % 128 == 0 and dims.G >= 1
    assert all(r > 0 and r & (r - 1) == 0 for r in (e_ring, g_ring)), "ring slots: powers of two"
    p.rows = assign_rows(dims, split=loop)

    # ---- scopes and colors (one registry; disjoint scopes share colors)
    cellcols = Scope("cellcols", (Region(1, 0, W, H + 1),))
    cellrows = Scope("cellrows", (Region(1, 1, W + 1, H),))
    loadrows = Scope("loadrows", (Region(0, 1, W + 1, H),))
    headrow = Scope("headrow", (Region(1, 0, W + 1, 1),))
    endcol = Scope("endcol", (Region(XR, 1, 1, H),))
    reg = ColorRegistry()
    if p.wafer:                            # the wafer memcpy's colors: its streaming color the loaders', nothing else's
        h2d = int(p.wafer_memcpy["h2d"])
        reg.reserve("memcpy.h2d_1", (h2d,))
        more = sorted({int(c) for c in p.wafer_memcpy.get("reserve", ())} - {h2d})
        if more:
            reg.reserve("memcpy.wafer", more)
    if tag_c:                              # the tag's color into the norm root (and the feeder's row): held there
        reg.hold("tag.in", (tag_c,), Scope("tag.in", (Region(XR, 0, 3 if p.feeders else 1, 1),)))
    col = Region(0, 0, 1, H + 1)              # column patterns: offset y (x is irrelevant)
    line = Region(1, 0, W + 1, H + 1)         # row lines: cells x = 1 .. W, root XR (offset W)
    hline = Region(1, 0, W + 1, 1)
    c = {}
    c["A.mcast"] = column_multicast(col, reg, 1 + PER_HEAD // 2, "A.mcast", root=0, model=model, scope=cellcols)
    c["B.reduce"] = column_reduce(col, reg, PER_HEAD, None, "B.reduce", root=0, model=model, root_owns=False,
                                  scope=cellcols)
    seg = seg_a or best_segment(W + 1, A_CHUNK, model)
    c["A.reduce"] = row_reduce(line, reg, A_CHUNK, seg if seg < W else None, "A.reduce", root=W, model=model,
                               root_owns=False, scope=cellrows)
    pmax = max(rw.b_words(b) for rw in p.rows for b in range(BLOCKS))
    c["B.mcast"] = row_multicast(line, reg, pmax, "B.mcast", root=W, model=model, scope=cellrows)
    for pos in c["B.mcast"].positions:
        pos.cfg["var_n"] = True
    c["norm.reduce"] = row_reduce(hline, reg, 1, HEAD_GROUP, "norm.reduce", root=W, model=model, root_owns=False,
                                  scope=headrow)
    c["norm.bcast"] = row_multicast(hline, reg, 1, "norm.bcast", root=W, model=model, scope=headrow)
    G8 = Region(0, 0, HEAD_GROUP, 1)
    c["HQ.chain"] = row_reduce(G8, reg, 1, None, "HQ.chain", root=HEAD_GROUP - 1, scope=headrow)
    c["HQ.scale"] = row_multicast(G8, reg, 1, "HQ.scale", root=HEAD_GROUP - 1, scope=headrow)
    ecol = Region(0, 0, 1, H)                 # the row-end column, offset i = row
    c["XC.red"] = column_reduce(ecol, reg, NV * dims.G, None, "XC.red", root=H // 2, model=model, scope=endcol)
    c["XC.bc"] = column_multicast(ecol, reg, NV * dims.G, "XC.bc", root=H // 2, model=model, scope=endcol)
    (p.load_color,) = reg.alloc("load", 1, scope=loadrows)
    (p.h2d_color,) = (h2d,) if p.wafer else reg.alloc("memcpy.h2d_1", 1)   # MEMCPYH2D_DATA_1 (the loaders'
                                                        # stream; memcpy routes it)
    p.colls = c
    if loop:
        plan_lanes(p, reg)
    p.checks["verify"] = {k: verify(v) for k, v in c.items()}
    p.colors = reg.table()
    p.checks["colors_used"] = len(reg.used())

    # ---- KV pools (one strip of 8 pages per group on the group's rows; x_in = the row-end column);
    # colors routed at the row-end column are reserved for the pools' packet / output links
    # (a port color: held on its path only, p.port_holds)
    on_port = {(f"{k}.{n}", c) for n, c in (("e", p.e_port_c), ("g", p.g_port_c)) if c for k in ("lane", "feeder")}
    at_xr = sorted({colr for x, y, colr, _, nm in region_routes(p) if x == XR and (nm, colr) not in on_port}
                   | {p.h2d_color})
    strips = [p.XP + KP.WB * k for k in range(pages // NC)]
    p.pools = [KP.KVPool([KP.SubPool(strips, p.cell_y(NC * g), NC)], NR, NL=1, kv=kv, steps=1, x_in=XR,
                         mode="pass" if loop else "launch", oret="ob", reserved=at_xr, reserved_in=tuple(p.port_holds),
                         seg_acc=None, seg_red=None,
                         col_dims={c: slice_dims(c) for c in range(NC)},
                         window=kv_window, **({"pk": KP.with_tag(KP.packet_layout(kv))} if loop else {}))
               for g in range(dims.G)]
    p.checks["pool_colors"] = [pl.reg.table() for pl in p.pools]

    # ---- per-PE parameters
    norm_common = dict(D=dims.D, EPS=f"{EPS:.10f}", RSQRT_MAGIC=RSQRT_MAGIC, NEWTON=NEWTON, fold=False)
    rc = PEResources()
    p.cell_res = dict(a_mc=multicast_resources(rc, "A.mcast", send=False),
                      a_rd=reduce_resources(rc, "A.reduce"),
                      b_mc=multicast_resources(rc, "B.mcast", send=False),
                      b_rd=reduce_resources(rc, "B.reduce", acc=False),
                      load=dict(iq=rc.iq("load.in"), ut=rc.ut("load"), done=rc.task("load.done")),
                      tasks=dict(start=rc.task("start"), chunk=rc.task("chunk"), bseg=rc.task("bseg")))
    p.checks["cell_queues"] = rc.table()
    hloop = dict(ZERO_START=True, SELF_START=True, KVO=True) if loop else {}   # the heads in the closed loop
    if stress:                             # tests (the stress gate): run-time delays in the heads (head.csl DBG)
        hloop = dict(hloop, DBG=True)
    hp = [dict(head_params(c, j, j % HEAD_GROUP, 0, False, "", norm_common), **hloop) for j in range(W)]
    uniq: List[Dict[str, object]] = []
    for prm in hp:
        if prm not in uniq:
            uniq.append(prm)
    p.head_cls, p.head_params = [uniq.index(prm) for prm in hp], uniq
    p.corner_params = corner_params(c, W, 0, False, norm_common,
                                    loop_tag=p.lanes["tag"]["relay_c"] if loop else None)
    if loop:                               # the KV-only signal: tag bit 31 -> a negative last factor (no y)
        p.corner_params["KVO"] = True
    p.end_params = [end_params(p, rw) for rw in p.rows]
    p.checks["classes"] = dict(head=len(p.head_params), cell=len(cell_classes(p)))
    p.checks["routes"] = check_routes(p)
    p.checks["cell_bytes"] = {k: 2 * rw.words for k, rw in enumerate(p.rows)}
    p.checks["cell_bytes_max"] = max(2 * rw.words for rw in p.rows)
    p.checks["cell_room_estimate"] = SRAM - CELL_FIXED - max(2 * rw.words for rw in p.rows) - pmax * 4
    return p


def plan_lanes(p: MtpPlan, reg: ColorRegistry) -> None:
    """The closed loop's e and g lanes down the row-end column and the tag's hop (module docstring): colors in the
    region's registry (scoped to the column, plus the feeders' row-0 / last-row PEs of the page strip), sinks in
    order from each lane's entry, the words each one keeps and forwards. The routes: lane_routes()."""
    H, XR, D = p.H, p.XR, p.dims.D
    col = Region(XR, 0, 1, H + 1)
    strip = [Region(XR, 0, p.RW - XR, 1), Region(XR, H, p.RW - XR, 1)] if p.feeders else []
    first_e = min(rw.i for rw in p.rows if rw.fc_parts(D)[0][1] > rw.fc_parts(D)[0][0])
    first_g = max(rw.i for rw in p.rows if rw.fc_parts(D)[1][1] > rw.fc_parts(D)[1][0])
    entry = dict(e=Region(XR, 0, 1, p.cell_y(first_e) + 1), g=Region(XR, p.cell_y(first_g), 1, H + 1 - p.cell_y(first_g)))
    east_row = dict(e=Region(XR, 0, p.RW - XR, 1), g=Region(XR, H, p.RW - XR, 1))
    for name, pc in (("e", p.e_port_c), ("g", p.g_port_c)):     # a given port color: on the port's path only, and
        if pc:                                                   # on its row east of it (the relay from the EAST)
            sc = Scope(f"lane.{name}.port", (entry[name], east_row[name]))
            reg.hold(f"lane.{name}.port", (pc,), sc)
            p.port_holds.append((f"lane.{name}.port", (pc,), sc))
    lane_c = reg.alloc("lane", 2, scope=Scope("lane", tuple([col] + strip)))
    (relay_c,) = reg.alloc("tag.relay", 1, scope=Scope("tag.relay", (Region(XR, 0, 1, 2),)))
    lanes: Dict[str, object] = {}
    for name, part, entry_y, step in (("e", 0, 0, 1), ("g", 1, H, -1)):
        sinks = [rw.i for rw in p.rows if rw.fc_parts(D)[part][1] > rw.fc_parts(D)[part][0]]
        sinks.sort(key=lambda i: i * step)  # from the entry
        words = [(lambda pr: (pr[1] - pr[0]) // 2)(p.rows[i].fc_parts(D)[part]) for i in sinks]
        fwd = [sum(words[k + 1:]) for k in range(len(sinks))]
        rng = [p.rows[i].fc_parts(D)[part] for i in sinks]
        assert all(rng[k][0] > rng[k + 1][0] for k in range(len(rng) - 1)), f"{name}: ranges must descend from the entry"
        port_c = p.e_port_c if name == "e" else p.g_port_c
        colors = [lane_c[k % 2] for k in range(len(sinks) + 1)]
        if port_c:                         # the stream arrives on the port color; the sinks forward on the lanes' own
            assert port_c not in lane_c
            colors = [port_c] + [lane_c[(k + 1) % 2] for k in range(len(sinks))]
        lanes[name] = dict(sinks=sinks, words=words, fwd=fwd, colors=colors,
                           port=[XR, entry_y], port_rx="EAST", slots=p.e_ring if name == "e" else p.g_ring,
                           total=sum(words))
    assert not (p.wafer and not p.g_port_c) or lanes["g"]["colors"][0] == WAFER_PORTS["g"], \
        f"the wafer's g relay arrives on {WAFER_PORTS['g']}: give --g-port-color"
    lanes["tag"] = dict(relay_c=relay_c, sink_row=0, word="t | (c mod 2^15) << 16 | kv_only << 31")
    # the tag's color into the norm root: tag_c (held in mtp_plan: the wafer's route, emit_parts), else a placeholder
    # (the feeder's route from the strip; or unused: the standalone layout's lt_in(RG))
    (in_c,) = (p.tag_c,) if p.tag_c else reg.alloc("tag.in", 1, scope=Scope("tag.in", (Region(XR, 0, 3 if p.feeders else 1, 1),)))
    lanes["tag"]["in_c"] = in_c
    if p.feeders:
        lanes["feeders"] = dict(e=[p.XP, 0], tag=[p.XP + 1, 0], g=[p.XP, H])
    assert not p.rows[0].nf and p.rows[0].attn, "row end 0 takes the tag: a RoPE row without fc inputs"
    p.lanes = lanes


def lane_routes(p: MtpPlan):
    """(x, y, color, route, name) of the loop's lanes, the tag's hop and (feeders) the stand-ins' links."""
    if not p.loop:
        return
    XR = p.XR
    for name in ("e", "g"):
        ln = p.lanes[name]
        ys = [p.cell_y(i) for i in ln["sinks"]]
        d_out, d_in = ("SOUTH", "NORTH") if name == "e" else ("NORTH", "SOUTH")
        py = ln["port"][1]
        # the entry: port (XR, py) -> the first sink, on colors[0]
        c0 = ln["colors"][0]
        if py == ys[0]:
            yield XR, py, c0, Route(ln["port_rx"], ("RAMP",)), f"lane.{name}"
        else:
            yield XR, py, c0, Route(ln["port_rx"], (d_out,)), f"lane.{name}"
            for y in _between(py, ys[0]):
                yield XR, y, c0, Route(d_in, (d_out,)), f"lane.{name}"
            yield XR, ys[0], c0, Route(d_in, ("RAMP",)), f"lane.{name}"
        for k in range(len(ys) - 1):       # sink k forwards to sink k + 1 on colors[k + 1]
            ck = ln["colors"][k + 1]
            yield XR, ys[k], ck, Route("RAMP", (d_out,)), f"lane.{name}"
            for y in _between(ys[k], ys[k + 1]):
                yield XR, y, ck, Route(d_in, (d_out,)), f"lane.{name}"
            yield XR, ys[k + 1], ck, Route(d_in, ("RAMP",)), f"lane.{name}"
    rc = p.lanes["tag"]["relay_c"]
    yield XR, 0, rc, Route("RAMP", ("SOUTH",)), "tag.relay"
    yield XR, 1, rc, Route("NORTH", ("RAMP",)), "tag.relay"
    if p.feeders:
        f = p.lanes["feeders"]
        e0, g0 = p.lanes["e"]["colors"][0], p.lanes["g"]["colors"][0]
        yield f["e"][0], 0, e0, Route("RAMP", ("WEST",)), "feeder.e"
        for x in range(XR + 1, f["e"][0]):
            yield x, 0, e0, Route("EAST", ("WEST",)), "feeder.e"
        yield f["g"][0], p.H, g0, Route("RAMP", ("WEST",)), "feeder.g"
        for x in range(XR + 1, f["g"][0]):
            yield x, p.H, g0, Route("EAST", ("WEST",)), "feeder.g"
        tc = p.lanes["tag"]["in_c"]
        yield f["tag"][0], 0, tc, Route("RAMP", ("WEST",)), "feeder.tag"
        for x in range(XR + 1, f["tag"][0]):
            yield x, 0, tc, Route("EAST", ("WEST",)), "feeder.tag"
        yield XR, 0, tc, Route("EAST", ("RAMP",)), "feeder.tag"


def _between(a: int, b: int) -> List[int]:
    return list(range(a + 1, b)) if a < b else list(range(a - 1, b, -1))


def end_params(p: MtpPlan, rw: Row) -> Dict[str, object]:
    """Parameters of the row end of row rw (csl/mtp/rowend.csl)."""
    c, y = p.colls, p.cell_y(rw.i)
    r = PEResources()
    a_rd = c["A.reduce"].positions[p.W].cfg
    b_mc = c["B.mcast"].positions[p.W].cfg
    xr, xb = c["XC.red"].positions[rw.i].cfg, c["XC.bc"].positions[rw.i].cfg
    (e0, e1), (g0, g1) = rw.fc_parts(p.dims.D)
    role = dict(attn=rw.attn, g=max(rw.g, 0), r=max(rw.r, 0), co=max(rw.co, 0), rope=rw.attn and rw.r in (0, 1),
                rope_out=rw.attn and rw.co in (0, 1), m=rw.m, nf=rw.nf, ne=e1 - e0, ng=g1 - g0,
                xc_root=rw.i == c["XC.red"].root)
    out = dict(role=role,
               a_rd=a_rd, a_rd_res=reduce_resources(r, "A.reduce", acc=a_rd["acc"], fwd=a_rd["fwd"], out=False),
               b_mc=b_mc, b_mc_res=multicast_resources(r, "B.mcast", recv=False),
               x_rd=xr, x_rd_res=reduce_resources(r, "XC.red", acc=xr["acc"], fwd=xr["fwd"], out=xr["out"]),
               x_bc=xb, x_bc_res=multicast_resources(r, "XC.bc", send=xb["send"], recv=xb["recv"]))
    if rw.attn:
        pool = p.pools[rw.g]
        s0 = pool.subs[0]
        qx = pool.qx[0][rw.r].cfg((p.XR, y))
        done_c = next(cc for cc in range(NC) if s0.yacc[cc] == y)
        assert done_c == rw.co
        dn = dict(is_reduce=False, n=pool.done[done_c].n, send=False, recv=True, c=pool.c_done)
        qx_res = multicast_resources(r, "kv.qx", recv=False)
        if p.loop:                         # the ob receive shares the qx send's microthread (armed after the send)
            done_res = dict(iq=r.iq("kv.done.in"), ut=qx_res["ut"], done=r.task("kv.done.done"))
        else:
            done_res = multicast_resources(r, "kv.done", send=False)
        out.update(qx=qx, qx_res=qx_res, done=dn, done_res=done_res)
    else:
        qx_ut = r.ut("kv.qx")
        out.update(qx=dict(is_reduce=False, n=1, send=False, recv=False, c=0), qx_res=dict(ut=qx_ut, done=r.task("kv.qx.done")),
                   done=dict(is_reduce=False, n=1, send=False, recv=False, c=0),
                   done_res=dict(ut=qx_ut if p.loop else r.ut("kv.done"), done=r.task("kv.done.done")))
    out["tasks"] = dict(sums=r.task("sums"), work=r.task("work"))
    if p.loop:
        out["role"].update(loop_role(p, rw, r))
    out["ex"] = band_ex()
    out["rc"] = rope_struct()
    out["nrm"] = dict(magic=RSQRT_MAGIC, newton=3, eps=f"@as(f32, {f32(EPS)!r})", inv_d=f"@as(f32, {f32(1.0 / p.dims.D)!r})",
                      inv_hd=f"@as(f32, {f32(1.0 / HD)!r})")
    return out


def loop_role(p: MtpPlan, rw: Row, r: PEResources) -> Dict[str, object]:
    """The row end's closed-loop fields (csl/mtp/rowend.csl LOOP): its lane (0 none, 1 e, 2 g) with the words it
    keeps and forwards, the colors in and on, the ring; row 0 takes the tag; resources for either (a free input
    queue, the lane's own microthread: the qx send and the ob receive share one)."""
    kind, ln = 0, None
    for k, name in ((1, "e"), (2, "g")):
        if rw.i in p.lanes[name]["sinks"]:
            kind, ln = k, p.lanes[name]
    tag_rx = rw.i == p.lanes["tag"]["sink_row"]
    assert not (kind and tag_rx)
    out = dict(lp=True, lane=kind, tag_rx=tag_rx, tag_at=p.pools[0].pk["tag"] if p.pools else 0,
               lane_w8=1, lane_fwd=0, lane_rc=0, lane_fc=0, lane_slots=1, lane_iq=0, lane_oq=0, lane_ut=0,
               lane_step=0, lane_done=0, tag_c=p.lanes["tag"]["relay_c"])
    if kind or tag_rx:
        out.update(lane_iq=r.iq("lane.in"), lane_ut=r.ut("lane"), lane_step=r.task("lane.step"),
                   lane_done=r.task("lane.done"))
    if kind:
        k = ln["sinks"].index(rw.i)
        out.update(lane_w8=ln["words"][k], lane_fwd=ln["fwd"][k], lane_rc=ln["colors"][k],
                   lane_fc=ln["colors"][k + 1] if ln["fwd"][k] else 0, lane_slots=ln["slots"])
        if ln["fwd"][k]:
            out["lane_oq"] = r.oq("lane.fwd")
    return out


def cell_classes(p: MtpPlan) -> List[Dict[str, object]]:
    """The cell program parameters that depend on the row (csl/mtp/cell.csl `row`)."""
    out = []
    for rw in p.rows:
        o = rw.offsets()
        out.append(dict(ATT=rw.attn, M=rw.m, NF=rw.nf, WTOT=rw.words,
                        **{f"AT_{k}": v for k, v in o.items() if k != "END"},
                        PB0=rw.b_words(0), PB1=rw.b_words(1), PB2=rw.b_words(2),
                        PMAX=max(1, *(rw.b_words(b) for b in range(BLOCKS)))))
    return out


# ---------------------------------------------------------------- routes
def region_routes(p: MtpPlan):
    """(x, y, color, route, name) of the region collectives (not the pools, not the load stream)."""
    c, H, W = p.colls, p.H, p.W
    for x in range(1, W + 1):
        for y in range(H + 1):
            for name in ("A.mcast", "B.reduce"):
                for colr, rt in c[name].positions[y].routes.items():
                    yield x, y, colr, rt, name
    for y in range(1, H + 1):
        for o in range(W + 1):
            for name in ("A.reduce", "B.mcast"):
                for colr, rt in c[name].positions[o].routes.items():
                    yield 1 + o, y, colr, rt, name
        for name in ("XC.red", "XC.bc"):
            for colr, rt in c[name].positions[y - 1].routes.items():
                yield p.XR, y, colr, rt, name
    for o in range(W + 1):
        for name in ("norm.reduce", "norm.bcast"):
            for colr, rt in c[name].positions[o].routes.items():
                yield 1 + o, 0, colr, rt, name
    for j in range(W):
        for name in ("HQ.chain", "HQ.scale"):
            for colr, rt in c[name].positions[j % HEAD_GROUP].routes.items():
                yield 1 + j, 0, colr, rt, name
    yield from lane_routes(p)


def all_routes(p: MtpPlan):
    yield from region_routes(p)
    for y in range(1, p.H + 1):
        yield 0, y, p.load_color, Route("RAMP", ("EAST",)), "load"
        for k in range(p.W):
            yield 1 + k, y, p.load_color, Route("WEST", ("RAMP", "EAST") if k + 1 < p.W else ("RAMP",)), "load"
    for g, pool in enumerate(p.pools):
        for (x, y), rts in pool.routes().items():
            for colr, rt in rts.items():
                yield x, y, colr, rt, f"pool{g}"


def check_routes(p: MtpPlan) -> Dict[str, int]:
    """No PE configures one color twice; memcpy colors (20..23) only as the cells' pass-through."""
    seen: Dict[Tuple[int, int, int], str] = {}
    n = 0
    for x, y, colr, rt, name in all_routes(p):
        key = (x, y, colr)
        if key in seen:
            raise ResourceError(f"PE ({x}, {y}) color {colr}: {seen[key]} and {name}")
        if colr >= 20:
            raise ResourceError(f"PE ({x}, {y}): {name} uses memcpy color {colr}")
        if p.tag_c and (x, y) == (p.XR, 0) and colr == p.tag_c and name != "feeder.tag":
            raise ResourceError(f"the norm root: {name} uses the tag's color {colr}")
        seen[key] = name
        n += 1
    return {"routes": n, "pes": p.RW * (p.H + 1)}


# ---------------------------------------------------------------- emission
def _layout_parts(p: MtpPlan, ho: str, lt: str, loader_mp: str, rg: bool) -> Tuple[List[str], List[str], int]:
    """The region's declarations and layout-block statements in rectangle coordinates, names unprefixed (the
    standalone layout's text; emit_parts prefixes them), and the number of cell classes. ho: the heads' `.ho`
    expression (x: the head's column); lt: the norm root's tag parameters (the loop); loader_mp: the loaders'
    memcpy module; rg: declare RG (the standalone's ho_role(RG, x), lt_in(RG))."""
    c, W, H, XR = p.colls, p.W, p.H, p.XR
    cell_amc = dict(c["A.mcast"].positions[1].cfg)
    cell_bmc = dict(c["B.mcast"].positions[0].cfg)
    assert cell_amc["recv"] and cell_bmc["recv"]
    ard_decl, ard_expr = _cfg_arrays("ARD", c["A.reduce"], "o")
    brd_decl, brd_expr = _cfg_arrays("BRD", c["B.reduce"], "y")
    col_rt = _route_classes("COL", [merge_routes(*(c[n].positions[y].routes for n in ("A.mcast", "B.reduce")))
                                    for y in range(H + 1)], "y", "x, y")
    row_rt = _route_classes("ROW", [merge_routes(*(c[n].positions[o].routes for n in ("A.reduce", "B.mcast")))
                                    for o in range(W + 1)], "o", "1 + o, y")
    norm_rt = _route_classes("NORM", [merge_routes(*(c[n].positions[o].routes for n in ("norm.reduce", "norm.bcast")))
                                      for o in range(W + 1)], "o", "1 + o, 0")
    hq_rt = _route_classes("HQ", [merge_routes(*(c[n].positions[k].routes for n in ("HQ.chain", "HQ.scale")))
                                  for k in range(HEAD_GROUP)], "k", "1 + j, 0")
    xc_rt = _route_classes("XC", [merge_routes(*(c[n].positions[i].routes for n in ("XC.red", "XC.bc")))
                                  for i in range(H)], "i", "XR, 1 + i")
    classes = cell_classes(p)
    cls_of = []
    uniq: List[Dict[str, object]] = []
    for prm in classes:
        if prm not in uniq:
            uniq.append(prm)
        cls_of.append(uniq.index(prm))
    cell_common = (".a_mc = CELL_AMC, .a_rd = a_rd, .b_mc = CELL_BMC, .b_rd = b_rd, .res = CELL_RES, "
                   f".LOAD = @get_color({p.load_color})")
    decls = [
        f"const L: u16 = {BLOCKS};      // blocks per pass (fc, attention, MLP)",
        "const P: u16 = 1;",
        "const NR: u16 = 1;",
        "const R: u16 = 0;",
        *(["const RG: u16 = 0;"] if rg else []),
        f"const W: u16 = {W};",
        f"const H: u16 = {H};",
        f"const XR: u16 = {XR};",
        f"const XP: u16 = {p.XP};",
        f"const RW: u16 = {p.RW};",
        "",
        f"const CELL_AMC = {csl_struct(cell_amc)};",
        f"const CELL_BMC = {csl_struct(cell_bmc)};",
        *ard_decl, *brd_decl,
        f"const CELL_RES = {csl_struct(p.cell_res)};",
        _arr("HEAD_CLS", "u16", p.head_cls),
        _arr("CELL_CLS", "u16", [0] + cls_of),
        *col_rt[0], *row_rt[0], *norm_rt[0], *hq_rt[0], *xc_rt[0],
    ]
    body = [
        "  // ---------------- heads, norm root, loaders, idle corner",
        "  for (@range(u16, W)) |j| {",
        "    const x = 1 + j;",
        "    const mp = memcpy.get_params(x);",
        "    const hc = HEAD_CLS[j];",
    ]
    for k, prm in enumerate(p.head_params):
        fields = ", ".join(f".{kk} = {_val(v)}" for kk, v in prm.items())
        body.append(f"    {'if' if k == 0 else 'else if'} (hc == {k}) {{ @set_tile_code(x, 0, \"../../mlp/head.csl\", "
                     f".{{ .memcpy_params = mp, .NR = NR, .R = R, .L = L, .P = P, {fields}, .ho = {ho} }}); }}")
    cfields = ", ".join(f".{kk} = {_val(v)}" for kk, v in p.corner_params.items())
    body += [
        "  }",
        f'  @set_tile_code(XR, 0, "../../mlp/normroot.csl", .{{ .memcpy_params = memcpy.get_params(XR), .NR = NR, .R = R, '
        f".L = L, .P = P, {cfields}{lt} }});",
        '  @set_tile_code(0, 0, "../../mlp/idle.csl", .{ .memcpy_params = memcpy.get_params(0) });',
        "  for (@range(u16, H)) |i| {",
        "    const y = 1 + i;",
        f'    @set_tile_code(0, y, "../../mtp/loader.csl", .{{ .memcpy_params = {loader_mp}.get_params(0), '
        f".LOAD = @get_color({p.load_color}), .CH = {8 * W}, .ut = 2, .t_go = 8, .t_fwd = 9 }});",
        "  }",
        "  // ---------------- cells (memcpy-free; one class per row kind)",
        "  for (@range(u16, H)) |i| {",
        "    const y = 1 + i;",
        "    const cc = CELL_CLS[y];",
        "    for (@range(u16, W)) |o| {",
        f"      const a_rd = {ard_expr};",
        f"      const b_rd = {brd_expr};",
    ]
    for k, prm in enumerate(uniq):
        body.append(f"      {'if' if k == 0 else 'else if'} (cc == {k}) {{ @set_tile_code(1 + o, y, \"../../mtp/cell.csl\", "
                     f".{{ {cell_common}, .row = {csl_struct(prm)} }}); }}")
    body += ["    }", "  }", "  // ---------------- row ends"]
    for rw, prm in zip(p.rows, p.end_params):
        fields = ", ".join(f".{kk} = {_val(v)}" for kk, v in prm.items())
        body.append(f'  @set_tile_code(XR, {p.cell_y(rw.i)}, "../../mtp/rowend.csl", .{{ .memcpy_params = '
                     f"memcpy.get_params(XR), .NR = NR, .R = R, {fields}, .dims = {csl_struct(rowend_dims(p))} }});")
    # ---------------- KV pools and idle PEs of the strip
    pool_pes = set()
    body.append("  // ---------------- KV pools (gen/kv_pool.py)")
    for pool in p.pools:
        for x, y, ln in pool.tiles("../../attn"):
            pool_pes.add((x, y))
            body.append(ln)
    feeders = {}
    if p.feeders:                          # the simulator's lane and tag stand-ins (csl/mtp/feeder.csl)
        f, ln = p.lanes["feeders"], p.lanes
        feeders = {tuple(f["e"]): (ln["e"]["colors"][0], ln["e"]["total"]), tuple(f["g"]): (ln["g"]["colors"][0], ln["g"]["total"]),
                   tuple(f["tag"]): (ln["tag"]["in_c"], 1)}
    for y in range(H + 1):
        for x in range(p.XP, p.RW):
            if (x, y) in feeders:
                fc, fn = feeders[(x, y)]
                body.append(f'  @set_tile_code({x}, {y}, "../../mtp/feeder.csl", .{{ .memcpy_params = memcpy.get_params({x}), '
                             f".c = {fc}, .N = {fn}, .oq = 2, .ut = 2, .t_sent = 8 }});")
            elif (x, y) not in pool_pes:
                body.append(f'  @set_tile_code({x}, {y}, "../../attn/idle.csl", .{{ .memcpy_params = memcpy.get_params({x}) }});')
    body += [
        "  // ---------------- A.mcast + B.reduce: every cell column (pattern along y)",
        "  for (@range(u16, W)) |j| {",
        "    const x = 1 + j;",
        "    for (@range(u16, H + 1)) |y| {",
        *[f"      {ln}" for ln in col_rt[1]],
        "    }",
        "  }",
        "  // ---------------- A.reduce + B.mcast (rows), load stream, memcpy pass-through of the cells",
        "  for (@range(u16, H)) |i| {",
        "    const y = 1 + i;",
        "    for (@range(u16, W + 1)) |o| {",
        *[f"      {ln}" for ln in row_rt[1]],
        "    }",
        f"    @set_color_config(0, y, @get_color({p.load_color}), .{{ .routes = .{{ .rx = .{{ RAMP }}, .tx = .{{ EAST }} }} }});",
        "    for (@range(u16, W)) |k| {",
        "      const x = 1 + k;",
        "      const filter = .{ .kind = .{ .counter = true }, .count_data = true, .count_control = false,",
        "                        .init_counter = (W - k) % W, .max_counter = 0, .limit1 = W - 1 };",
        "      if (k + 1 < W) {",
        f"        @set_color_config(x, y, @get_color({p.load_color}), .{{ .routes = .{{ .rx = .{{ WEST }}, .tx = .{{ RAMP, EAST }} }}, .filter = filter }});",
        "      } else {",
        f"        @set_color_config(x, y, @get_color({p.load_color}), .{{ .routes = .{{ .rx = .{{ WEST }}, .tx = .{{ RAMP }} }}, .filter = filter }});",
        "      }",
        "      @set_color_config(x, y, @get_color(22), .{ .routes = .{ .rx = .{ WEST }, .tx = .{ EAST } } });",
        "      @set_color_config(x, y, @get_color(21), .{ .routes = .{ .rx = .{ WEST }, .tx = .{ EAST } }, .teardown = true });",
        "      @set_color_config(x, y, @get_color(23), .{ .routes = .{ .rx = .{ WEST }, .tx = .{ EAST } }, .teardown = true });",
        "    }",
        "  }",
        "  // ---------------- head row: norm allreduce and 128-group chains",
        "  for (@range(u16, W + 1)) |o| {",
        *[f"    {ln}" for ln in norm_rt[1]],
        "  }",
        "  for (@range(u16, W)) |j| {",
        "    const k = j % 8;",
        *[f"    {ln}" for ln in hq_rt[1]],
        "  }",
        "  // ---------------- row-end column allreduce (sums, then maxima)",
        "  for (@range(u16, H)) |i| {",
        *[f"    {ln}" for ln in xc_rt[1]],
        "  }",
        *(["  // ---------------- the closed loop's lanes and tag (lane_routes)"]
          + [f"  @set_color_config({x}, {y}, @get_color({colr}), {csl_route(rt)});" for x, y, colr, rt, _ in lane_routes(p)]
          if p.loop else []),
        "  // ---------------- pool routes",
    ]
    for g, pool in enumerate(p.pools):
        for (x, y), rts in sorted(pool.routes().items()):
            for colr, rt in sorted(rts.items()):
                body.append(f"  @set_color_config({x}, {y}, @get_color({colr}), {csl_route(rt)});")
    return decls, body, len(uniq)


def exports(p: MtpPlan) -> List[str]:
    """The layout's host symbols (every program exports all of them) and entry points."""
    names = {"x": "f32", "y": "f32", "weights": "u16", "scales": "f32", "stats": "u32",
             **({"fbuf": "u32"} if p.feeders else {})}
    for n, t in KP.EXPORTS:
        names.setdefault(n, t)
    from gen.attn import EXPORTS as AE
    for n, t in AE:
        assert names.setdefault(n, t) == t, n
    return [f'  @export_name("{n}", [*]{t}, true);' for n, t in names.items()] + \
        ['  @export_name("f_init", fn()void);', '  @export_name("f_run", fn()void);']


def emit_layout(p: MtpPlan) -> str:
    """The standalone program: the region alone (the host's memcpy streams the loaders' weights)."""
    W, H, XR = p.W, p.H, p.XR
    decls, body, n_cls = _layout_parts(p, "ho_role(RG, x)", ", .LT_C = lt_in(RG), .LT_F = lt_fwd(RG)" if p.loop else "",
                                       "memcpy", rg=True)
    lines = [
        f"// GENERATED by gen/mtp.py ({p.tag}) — do not edit; regenerate instead.",
        "//",
        "// The MTP draft layer as one region (gen/mtp.py, docs/mtp.md §6): blocks fc, attention, MLP.",
        f"// Rectangle {p.RW} x {H + 1}: loader column 0, heads row 0 (x = 1 .. {W}), cells rows 1 .. {H},",
        f"// row ends x = {XR} (norm root at ({XR}, 0)), KV page strip x = {p.XP} .. {p.RW - 1} (groups on rows 1 .. {NC * p.dims.G}).",
        f"// Colors: {p.colors}; load {p.load_color}; pools {[pl.reg.table() for pl in p.pools]}",
        f"// Checks: {p.checks['routes']['routes']} routes, no PE with a color twice; cell classes {n_cls}",
        "",
        *decls,
        "",
        "// the loaders' streaming H2D color: the host finds it by this param name, which must be set on the",
        f"// command line (cslc --params=MEMCPYH2D_DATA_1_ID:{p.h2d_color}, plan.json cslc_params); memcpy routes it",
        "param MEMCPYH2D_DATA_1_ID: i16;",
        'const memcpy = @import_module("<memcpy/get_params>", .{ .width = RW, .height = H + 1, .MEMCPYH2D_1 = MEMCPYH2D_DATA_1_ID });',
        HO_ROLE_STRUCT,
        HO_ROLE_STUB,
        *(["fn lt_in(rg: u16) u16 { return " + str(p.lanes["tag"].get("in_c", 0)) + "; }   // the tag's color into "
            "the norm root (gen/wafer.py replaces it)",
            "fn lt_fwd(rg: u16) u16 { return 0; }   // the MTP root is the last tap"] if p.loop else []),
        "",
        "layout {",
        f"  @comptime_assert(MEMCPYH2D_DATA_1_ID == {p.h2d_color});",
        "  @set_rectangle(RW, H + 1);",
        *body,
        "",
        *exports(p),
        "}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the MTP region inside the wafer program (gen/wafer.py)
HO_CREDIT_FIELDS = ("cr", "cr_c", "cg", "cg_c", "cg_iq", "mq_iq", "mq_c", "r_rounds", "s_rounds", "mq_own", "mq_scale")
HO_BOOLS = frozenset(HO_ROLE_BOOLS) | {"cr", "cg"}      # (gen/handoff.role_function's fields and bools)
MEMCPY_PASS = (21, 22, 23)                              # the memcpy colors the memcpy-free cells pass on (WEST -> EAST)


def ho_fields(roles: Dict[int, Dict[str, int]]) -> List[str]:
    """The heads' hand-off role fields (csl/mlp/head.csl's ho): HO_ROLE_FIELDS, then the credit fields any role
    carries (gen/handoff.role_function's order)."""
    keys = {k for r in roles.values() for k in r}
    unknown = keys - set(HO_ROLE_FIELDS) - set(HO_CREDIT_FIELDS)
    assert not unknown, f"hand-off role fields the MTP heads do not take: {sorted(unknown)}"
    return list(HO_ROLE_FIELDS) + [f for f in HO_CREDIT_FIELDS if f in keys]


def emit_parts(p: MtpPlan, prog_dir: str, *, ho_roles: Dict[int, Dict[str, int]], e_port_c: int = 0, g_port_c: int = 0,
               tag_c: int = 0, wafer_memcpy: Optional[Dict[str, object]] = None,
               stream_memcpy: str = "stream_memcpy") -> Tuple[str, str]:
    """(top-level declarations, layout-block statements) of the MTP region in rectangle coordinates, for a wafer
    layout (gen/wafer.py; like gen/lmhead.emit_parts): every name is MT_-prefixed, and gen/wafer shifts the
    statements with offset_coordinates(body, "MT_OX", "MT_OY"). prog_dir: the csl/ directory relative to the layout.
    ho_roles: head x (1 .. W) -> its hand-off role (keys: ho_fields; missing: 0), emitted as per-x arrays MT_HO_*.
    e_port_c, g_port_c, tag_c, wafer_memcpy: the wafer's colors, which are the plan's (mtp_plan made with them;
    asserted here). stream_memcpy: the wafer's memcpy module with the streaming H2D color (the loaders' params;
    gen/mlp.py's mcfree name). The wafer layout declares param MEMCPYH2D_DATA_1_ID, memcpy and stream_memcpy, and
    exports exports(p); occupied(p) lists the routes."""
    assert p.wafer_memcpy == (dict(wafer_memcpy) if wafer_memcpy is not None else None), \
        f"wafer_memcpy {wafer_memcpy}: the plan has {p.wafer_memcpy} (mtp_plan(wafer_memcpy=...))"
    if p.loop:
        got = (p.lanes["e"]["colors"][0], p.lanes["g"]["colors"][0], p.lanes["tag"]["in_c"])
        assert got == (e_port_c, g_port_c, tag_c), \
            f"e / g port and tag colors {(e_port_c, g_port_c, tag_c)}: the plan has {got} (mtp_plan(e_port_c=, ...))"
    else:
        assert not (e_port_c or g_port_c or tag_c), "port and tag colors: a --loop plan"
    assert set(ho_roles) <= set(range(1, p.W + 1)), "ho_roles: the heads' x, 1 .. W"
    fields = ho_fields(ho_roles)
    ho = ".{ " + ", ".join(f".{f} = HO_{f.upper()}[x] == 1" if f in HO_BOOLS else f".{f} = HO_{f.upper()}[x]"
                           for f in fields) + " }"
    decls, body, n_cls = _layout_parts(p, ho, f", .LT_C = {tag_c}, .LT_F = 0" if p.loop else "", stream_memcpy,
                                       rg=False)
    decls += ["// hand-off role per head x (gen/handoff.py; 0: none)",
              *[_arr(f"HO_{f.upper()}", "u16", [int(ho_roles.get(x, {}).get(f, 0)) for x in range(p.W + 1)])
                for f in fields]]
    names = re.findall(r"^const (\w+)", "\n".join(decls), re.M)
    pat = re.compile(r"(?<![\w.])(" + "|".join(sorted(names, key=len, reverse=True)) + r")\b")
    head = [f"// ---- MTP draft layer (gen/mtp.py, {p.tag}): rectangle {p.RW} x {p.H + 1} (MT_RW x MT_H + 1), heads row 0",
            f"// (x = 1 .. {p.W}), cells rows 1 .. {p.H}, loaders x = 0, row ends x = {p.XR} (norm root at ({p.XR}, 0)), KV",
            f"// pages x = {p.XP} .. {p.RW - 1}; loaders on the wafer memcpy's H2D color {p.h2d_color}"
            + (f"; e port ({p.XR}, 0) on {e_port_c}, g port ({p.XR}, {p.H}) on {g_port_c}, both from the EAST; tag into"
               f" the norm root on {tag_c}" if p.loop else ""),
            f"// Colors: {p.colors}; load {p.load_color}; pools {[pl.reg.table() for pl in p.pools]}; cell classes {n_cls}"]
    body = [f"  @comptime_assert(MEMCPYH2D_DATA_1_ID == {p.h2d_color});   // the MTP loaders' stream"] + body
    return ("\n".join(head + [pat.sub(r"MT_\1", ln) for ln in decls]) + "\n",
            "\n".join(pat.sub(r"MT_\1", ln) for ln in body).replace('"../../', f'"{prog_dir}/') + "\n")


def occupied(p: MtpPlan) -> Set[Tuple[int, int, int]]:
    """(x, y, color) of every route the MTP program configures, rectangle-local: the collectives, the lanes, the
    load stream, the pools, and the cells' memcpy pass-through. (Not the wafer's own: the tag route into the norm
    root, the relays up to the ports' east neighbours, the memcpy streaming color.)"""
    occ = {(x, y, colr) for x, y, colr, _, _ in all_routes(p)}
    return occ | {(1 + k, p.cell_y(i), colr) for i in range(p.H) for k in range(p.W) for colr in MEMCPY_PASS}


def _val(v) -> str:
    from gen.collectives import csl_value
    return csl_value(v)


def rowend_dims(p: MtpPlan) -> Dict[str, object]:
    """Constants every row end shares."""
    return dict(D=p.dims.D, G=p.dims.G, NV=NV * p.dims.G, PMAX=p.colls["B.mcast"].info["n_words"],
                QW=p.pools[0].QW if p.pools else 1, ND=NH * SD, KV16=p.kv == "f16")


def write(p: MtpPlan, out_dir: Path) -> Path:
    """layout.csl (program paths relative to out_dir) and plan.json."""
    import os
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(ROOT / "csl", out_dir.resolve())
    (out_dir / "layout.csl").write_text(emit_layout(p).replace('"../../', f'"{rel}/'))
    (out_dir / "plan.json").write_text(json.dumps(p.to_json(), indent=1) + "\n")
    return out_dir / "layout.csl"


def plan_from_json(d: Dict[str, object]) -> MtpPlan:
    lp = d.get("loop") or {}
    return mtp_plan(Dims(**d["dims"]), int(d["NR"]), kv=d.get("kv", "fp8"), pages=int(d.get("pages", PAGES)),
                    kv_window=bool(d.get("kv_window", False)), wafer_memcpy=d.get("wafer_memcpy"),
                    e_port_c=int(lp.get("e_port_c", 0)), g_port_c=int(lp.get("g_port_c", 0)),
                    tag_c=int(lp.get("tag_c", 0)), stress=bool(d.get("stress", False)), loop=bool(lp),
                    e_ring=int(lp.get("e_ring", E_RING)), g_ring=int(lp.get("g_ring", G_RING)),
                    feeders=bool(lp.get("feeders", False)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--W", type=int, default=PRODUCTION.W)
    ap.add_argument("--G", type=int, default=PRODUCTION.G)
    ap.add_argument("--I", type=int, default=PRODUCTION.I)
    ap.add_argument("--F", type=int, default=PRODUCTION.F)
    ap.add_argument("--NR", type=int, default=NR_MTP, help="KV positions per page (<= ~220: the softmax PE)")
    ap.add_argument("--kv", choices=("fp8", "f16"), default="fp8", help="KV cache format")
    ap.add_argument("--pages", type=int, default=PAGES, help="KV pages per group, a multiple of 8 (strips of 9 columns "
                    "east of the row ends; one in the middle-strip rectangle); positions held: pages x NR")
    ap.add_argument("--wafer", action="store_true", help="a wafer build (WAFER_MEMCPY): the loaders stream on the wafer "
                    f"memcpy's H2D color ({WAFER_MEMCPY['h2d']}), which no route of the region uses (standalone: a color of "
                    f"its own); --loop: e arrives on {WAFER_PORTS['e']}, g on {WAFER_PORTS['g']} (checked), the tag on "
                    f"{WAFER_TAG}, unless given")
    ap.add_argument("--e-port-color", type=int, default=0, help="--loop: the color the e stream arrives on at its port "
                    f"(the wafer's relay's; default: {WAFER_PORTS['e']} with --wafer, else the lanes' own)")
    ap.add_argument("--g-port-color", type=int, default=0, help="--loop: the same for g (default: the lanes' own)")
    ap.add_argument("--stress", action="store_true", help="tests: the heads with csl/mlp/head.csl DBG (weights[2] / [3]: "
                    "delays in 16-cycle units before each pass start / before the y send; the heads' weights are 5 words: "
                    "the y count, 0, then the three DBG words); off: unchanged")
    ap.add_argument("--tag-color", type=int, default=0, help="--loop: the tag's color into the norm root (default: "
                    f"{WAFER_TAG} with --wafer, else a placeholder of its own)")
    ap.add_argument("--kv-window", action="store_true", help="the KV pools hold the last pages x NR positions (the "
                    "build's 1,664-position MTP window, docs/integrated-build.md §5; off: positions beyond them fail)")
    ap.add_argument("--loop", action="store_true", help="the closed loop's inputs: e / g lanes and the tag (module "
                    "docstring; off: the host writes them, the layout unchanged)")
    ap.add_argument("--e-ring", type=int, default=E_RING, help="--loop: e slots per row end")
    ap.add_argument("--g-ring", type=int, default=G_RING, help="--loop: g slots per row end")
    ap.add_argument("--test-feeders", action="store_true", help="--loop: the simulator's lane and tag stand-ins")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = mtp_plan(Dims(a.W, a.G, a.I, a.F), a.NR, kv=a.kv, loop=a.loop, e_ring=a.e_ring, g_ring=a.g_ring,
                 feeders=a.test_feeders, pages=a.pages, kv_window=a.kv_window,
                 wafer_memcpy=WAFER_MEMCPY if a.wafer else None, e_port_c=a.e_port_color, g_port_c=a.g_port_color,
                 tag_c=a.tag_color, stress=a.stress)
    layout = write(p, Path(a.out))
    print(json.dumps(dict(layout=str(layout), lines=layout.read_text().count("\n"), checks=p.checks,
                          colors=p.colors, rows=[asdict(r) for r in p.rows][:3] + ["..."]), indent=1, default=str))


if __name__ == "__main__":
    main()
