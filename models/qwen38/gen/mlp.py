#!/usr/bin/env python3
"""Layout generator for the multi-layer MLP region (csl/mlp/): L blocks of Qwen3_5DecoderLayer's
MLP half on one region, h = bf16(h + bf16(down(silu(gate(n)) * up(n)))) with
n = bf16(RMSNorm(h) * (1 + w_l)); block b uses layer b.

One block is: the head-row RMSNorm allreduce, the heads' 128-group quantization, an
orientation-A phase (gate/up), the row ends' SiLU*mul and quantization, an
orientation-B phase (down), and the residual add at the heads. The collectives all come
from gen/collectives.py:

  A.mcast      column heads -> their column (9 words: scale + 16 f16)
  A.reduce     64 gate/up partials of every cell along its row to the row end
  B.mcast      row ends -> their row (17 words: scale + 32 f16)
  B.reduce     16 down partials of every cell along its column to the head
  norm.reduce  each head's sum of squares along the head row to the norm root (tree)
  norm.bcast   the norm root's factor rsqrt(mean + eps) back along the head row
  HQ.chain/HQ.scale   heads' 128-group max chain (8 heads, east) + scale multicast (west)
  EQ.chain/EQ.scale   row ends' 128-group max chain (4 row ends, south) + scale (north)
  L.down/L.up  (--split) row end <-> helper, one hop east: 32 sums + the scale down,
               the helper's max |p| + its 8 packed words up
Heads and row ends hold no partials (`root_owns=False`); the norm root is the idle corner.

Geometry (rectangle (W+1) x (H+1), XR = row-end column, YH = head row):
  edge   : XR = W, YH = 0        heads (x<W, 0), cells (x<W, y>=1), row ends (W, y>=1)
  centre : XR = W/2, YH = H/2    the head row and the row-end column cross the middle;
           every reduction is two-armed and every multicast goes both ways
Cell (i, j) (row block i, input block j) sits at (cell_x(j), cell_y(i)); the corner
(XR, YH) is the norm root (csl/mlp/normroot.csl).
Split row ends (--split): a helper column XH = XR + 1 (csl/mlp/rowhelp.csl) does half of
each row end's SiLU*mul and quantization; the rectangle is (W+2) x (H+1) and (XH, YH) is
idle. With centre roots the helper column lies inside the cell-row and head-row lines,
which pass it through (row_reduce / row_multicast skip=[XH]).

Colors are scoped (gen.collectives.Scope): A.mcast/B.reduce live on the cell columns
(x != XR), A.reduce/B.mcast on the cell rows (y != YH), the norm and HQ on the head row,
EQ on the row-end column. Disjoint scopes share colors: the head row reuses the cell-row
colors and EQ reuses the cell-column colors. `check_routes` builds the whole layout's
route map and rejects any PE with one color configured twice; every line pattern is
walked by gen.collectives.verify and checked to lie inside its scope.

Queues: cells use all six user input queues (fixed); heads get queue IDs by role
(B.reduce root, norm tree role, group position), at most six each. The norm tree's
segments are aligned to the 8-head quantization groups, so its leaders are group-first
or group-last heads, the only heads with a free input queue.

The emitted layout is O(W + H) lines: per-axis arrays, route classes per offset, PE
classes, loops. PE programs: csl/mlp/{head,cell,rowend,normroot,rowhelp,idle}.csl.

    python3 gen/mlp.py --W 16 --H 8 --layers 4 --reduce tree --compile
    cs_python tests/test_mlp_slice.py --plan csl/mlp/build/w16h8l4-tree/plan.json
    python3 gen/mlp.py --W 320 --H 544 --layers 16 --centre --compile --fabric 762,1172   # full size

GDN layers (--gdn KINDS, e.g. gmgm; gen/region_band.py): H = 34 k rows (k key-head bands), a
band area right of the row ends (band column XB = XR + 1 with the band row roles
csl/gdn/region_{vz,qk,ba}.csl, 16 columns of state blocks csl/gdn/region_state.csl), linked to
the row ends by L.down/L.up; edge or centre roots (centre: the band area is skipped by the
cell-row and head-row lines), exact or folded norm; P = 1 (band step t = GDN layer t).

    python3 gen/mlp.py --W 16 --H 34 --gdn gmgm --compile          # tests/test_region_gdn.py

Attention layers ('a' in KINDS; gen/region_attn.AttnArea): H = 136 k rows (k KV groups), exact norm.
The attention area (band column XA = XB + 17 and, per KV group, a paged KV pool of --attn-R pages of
8 slice + 1 softmax PEs beside the band, --attn-NR positions per page, --attn-kv f16|fp8; gen/kv_pool.py) sits east of
the GDN band area; the row ends reach it over their own link LA.down / LA.up (32 sums down, 9 words
up), routed straight through the GDN area (whose band registry reserves the two colors). Per mixer
layer the row end uses the GDN or the attention link (csl/mlp/rowend.csl); the GDN band steps over
the GDN layers, the attention band over the attention layers at the run-time position ctl = [t, 0].

    python3 gen/mlp.py --W 16 --H 136 --gdn gmgmgmam --compile --channels 16   # tests/test_region_gdn.py --passes 3
    python3 gen/mlp.py --W 320 --H 544 --centre --gdn gmgmgmamgmgmgmamgmgmgmamgmgmgmam \\
            --attn-NR 136 --compile --fabric 762,1172                          # full size: 348 x 545 (fp8)

Block profile (--profile B0:NB, tools/block_profile.py): the heads, cells, row ends and the norm root
stamp their stage boundaries of blocks B0 .. B0+NB-1 (csl/lib/prof.csl) into their stats symbols;
without it (production) the programs compile to the same code as without the stamps.

Yielding tile decode (--yield-decode; docs/dataflow.md §2): the cells decode the next layer's tiles one
128-word chunk per task run (csl/mlp/cell.csl DEC_YIELD), so a packet or tree stage that arrives meanwhile
waits for one chunk, not the whole tile. Same values; off, the programs are main's.

Memcpy-free cells (--mcfree, the production build; gen/mcfree.py, docs/context-max.md §6.4): the cells
have no memcpy module (2,896 B more room each at full size), take their weights over the fabric from their column's
head (host/region_uploads.cell_streams: streaming H2D to the heads on the load color), and cannot be read
by the host (no stats, no stack probe, no profile: those need the default memcpy build). The program
rectangle gets an idle memcpy column east (x = RW), and cslc needs --params=MEMCPYH2D_DATA_1_ID:<load
color> (plan.json "cell_load"; --compile passes it).

    python3 gen/mlp.py --W 16 --H 8 --layers 4 --mcfree --compile    # tests/test_mlp_slice.py

For CS-3 (framework/tools/alcf_job.py skips build/ and out*/ dirs) generate outside build/ with
--out, and pass the plan.json beside the layout to the test (--plan ... --no-ref).
The compiled layout and its plan.json belong together: the test rebuilds the plan
(geometry, summation orders) from plan.json.
"""
from __future__ import annotations

import copy
import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]          # spatial/
sys.path.insert(0, str(ROOT))
from gen.collectives import (CS3, SIM, ColorRegistry, CostModel, LineCollective, PEResources,  # noqa: E402
                             Region, ResourceError, Route, Scope, best_segment, column_multicast,
                             column_reduce, csl_route, csl_struct, csl_value, merge_routes, multicast_resources,
                             reduce_resources, row_multicast, row_reduce, verify)
from framework.gen.simulator import cslc_args  # noqa: E402  (gen.collectives has put the repository root on the path)
from gen import mcfree as MCF  # noqa: E402

# Block shapes (csl/mlp/cell.csl): A packet = scale + 16 f16 (8 words); B packet = scale + 32 f16
A_WORDS, A_N = 1 + 16 // 2, 64          # x packet words; gate 32 + up 32 partials per cell
BA_WORDS = 16 // 2                      # GDN layers: the x packet's bf16 input words (b/a rows)
BA_BAND_ROW = 32                        # band row of a GDN key-head band holding b, a (gen/region_band.py)
BAND_ROWS_GDN = 34                      # rows per GDN key-head band (gen/region_band.BAND_H)
B_WORDS, B_N = 1 + 32 // 2, 16          # p packet words; down partials per cell
PER_HEAD = 16                           # hidden values per head
HEAD_GROUP, END_GROUP = 8, 4            # 128-groups: 128/16 heads, 128/32 row ends
LAYER_WORDS = 768                       # weight words per cell and MLP layer (gate/up 512 + down 256)
MIXER_WORDS = 384                       # GDN / attention layer: A 16 x 32 (256) + B 16 x 16 (128)
NR_SLOT_MTP = 136                       # positions per page at most of a slot-only KV pool (no far sub-pools) with
                                        # streamed verify (mtp_k > 0): the tag code (docs/mtp.md §7.4) must leave its
                                        # cache PEs 512 B of stack (NR 136 since the out-of-line arm, 7b4aa4a: 560 B)
MAX_LAYERS = 32                         # blocks per run (16 MLP + 16 mixer blocks: ~37 KB of weights)
MIXER_KINDS = "ga"                      # layer kinds with the mixer tile shape (GDN, attention)
# hand-off role of a head (csl/lib/handoff.csl): the layout function ho_role(rg, x) returns one;
# a region program has none (HO_ROLE_STUB), gen/wafer.py --handoff fills it in (gen/handoff.py)
# csl/mlp/idle_holder.csl's resources (an idle PE: memcpy keeps its own queues 0 / 1)
EMB_IDLE_RES = dict(iq=2, oq=2, oq_tok=3, ut=2, t_step=8)
HO_ROLE_FIELDS = ("recv", "r_c", "r_fc", "send", "s_c", "s_fc", "probe", "start")
HO_ROLE_BOOLS = ("recv", "send", "probe", "start", "embed")   # embed: an embedding holder's record (head.csl)
HO_ROLE_EMBED = HO_ROLE_FIELDS + ("embed",)     # with region 0's decode role (gen/wafer.py --embed-cells, --embed-decode)


def ho_role_struct(fields=HO_ROLE_FIELDS) -> str:
    return ("const HoRole = struct { "
            + ", ".join(f"{f}: {'bool' if f in HO_ROLE_BOOLS else 'u16'}" for f in fields) + " };")


LT_C_STUB = ("fn lt_in(rg: u16) u16 { return 0; }   // --loop-tag: the group tags' route colors into and on from\n"
             "fn lt_fwd(rg: u16) u16 { return 0; }  // region rg's norm root (gen/wafer.py replaces both)")
HO_ROLE_STRUCT = ho_role_struct()               # csl/mlp/head.csl reads `embed` only if the struct has it
HO_ROLE_STUB = ("fn ho_role(rg: u16, x: u16) HoRole { return .{ "
                + ", ".join(f".{f} = {'false' if f in HO_ROLE_BOOLS else 0}" for f in HO_ROLE_FIELDS) + " }; }")


def layer_words(kind: str) -> int:
    return MIXER_WORDS if kind in MIXER_KINDS else LAYER_WORDS


def gdn_mask(kinds: str) -> int:
    """bit l: block l is a GDN mixer block (its x packet carries the bf16 input for the b/a rows)."""
    return sum(1 << l for l, k in enumerate(kinds) if k == "g")
MAX_POSITIONS = 4                       # positions per pass (head.csl dispatch)
CELL_FLAGS = {"diet": ".PG_DIET = true", "nbuf1": ".ONE_BUF = true", "share": ".SHARE_TILES = true",
              "lean": ".LEAN_LOAD = true"}   # gen/mlp.py --cell-* -> csl/mlp/cell.csl params (memory levers at P >= 2, docs/dataflow.md §11)
EPS = 1e-6                              # Qwen3_5RMSNorm eps
RSQRT_MAGIC = 0x5F3759DF                # Newton rsqrt initial guess (csl/lib/headnorm.csl)
NEWTON = 3
USER_QUEUES = 6                         # input/output queues 2..7 per PE
PE_DIR = ROOT / "csl" / "mlp"


@dataclass
class SlicePlan:
    W: int
    H: int
    L: int
    reduce: str                 # "chain" | "tree" (A and B reductions)
    centre: bool
    seg_a: Optional[int]        # A.reduce segment (None = chain)
    seg_b: Optional[int]
    seg_n: int                  # norm.reduce segment (aligned to the head groups)
    P: int = 1                  # positions per pass (pipelined through every stage)
    fold: bool = False          # folded RMSNorm: quantize h*(1+w), r applied at the row ends
    split: bool = False         # row ends split over two columns (helper column XH = XR + 1)
    helper_params: Dict[str, object] = field(default_factory=dict)
    gdn: bool = False           # GDN band on the band column XB = XR + 1 (gen/region_band.py), edge roots
    kinds: str = ""             # per layer: "g" GDN mixer, "a" attention mixer, "m" MLP ("" = all MLP)
    mlp_rows: int = 0           # row ends with an MLP role (whole 128-groups); the rest send zeros
    attn_R: int = 8             # attention: KV pool rows (pages) per group, 112 .. 136 (older plans: < 112 = all 136)
    attn_NR: int = 8            # attention: positions per page (gen/kv_pool.py)
    attn_kv: str = "fp8"        # attention KV cache format: 'fp8' (E4M3 + E8M0 per 32 dims, production) or 'f16' (exact)
    attn_far: Optional[dict] = None   # far KV sub-pools (gen/region_attn.far_spec: bands per group, nr_far, reserved)
    pos_tag: bool = False       # the position tag (gen/ptag.py, docs/mtp.md §7.3-7.4, without drafts): attention takes
                                # each pass's position from it, so a new conversation is a pass at p = 0
    band: object = None
    attn: object = None         # gen/region_attn.AttnArea ('a' layers)
    mcfree: bool = False        # memcpy-free cells (gen/mcfree.py); False: the debug build (memcpy cells)
    embed_cells: int = 0        # memcpy-free cells' embedding holder role: tab words per cell (0: none;
                                # csl/mlp/cell.csl embed, docs/embedding.md §10)
    embed_rt: bool = False      # the holders' embedding routes from their tabs (D6, docs/embedding.md §10.7): EMBED_NRT
    hq_outer: bool = False      # the heads' 128-group max chains rooted at the group end away from the centre (west half)
    q_share: bool = False       # --head-q-share: the heads' Q.max / Q.scale share a microthread and (middle heads) a queue
                                # route-table words after the records of every cell / GDN idle holder
    embed_idle: int = 0         # the GDN band area's idle PEs as embedding holders: tab words each (0: none;
                                # csl/mlp/idle_holder.csl)
    load_color: int = -1        # memcpy-free cells: their load color = A.mcast's = the heads' streaming H2D color
    colls: Dict[str, LineCollective] = field(default_factory=dict)
    colors: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    scopes: Dict[str, str] = field(default_factory=dict)
    head_cls: List[int] = field(default_factory=list)          # head class per x (-1: corner)
    head_params: List[Dict[str, object]] = field(default_factory=list)
    end_cls: List[int] = field(default_factory=list)           # row-end class per y (-1: corner)
    end_params: List[Dict[str, object]] = field(default_factory=list)
    corner_params: Dict[str, object] = field(default_factory=dict)
    cell_res: Dict[str, Dict[str, int]] = field(default_factory=dict)
    checks: Dict[str, object] = field(default_factory=dict)
    ptag: object = None         # pos_tag: the tag's route (gen/ptag.PosTag)
    yield_decode: bool = False  # cells decode tiles one chunk per task run (csl/mlp/cell.csl DEC_YIELD)
    chunks: int = 1             # D1 prototype: the A side in row chunks (csl/mlp/cell.csl, rowend.csl CHUNKS)
    attn_pipe: bool = False     # attention softmax PEs: rounding and p per chunk (csl/attn/softmax_kv.csl PIPE)
    dsr_diet: bool = False      # heads / row ends: vector chains with explicit DSRs (head.csl, rowend.csl DSR_DIET)
    attn_qkt: bool = False      # attention cache PEs: QK over a full chunk's slots (csl/attn/cache_kv.csl QKT)
    attn_band_diet: bool = False   # attention band k / v rows: power-of-two E8M0 quantizer (region_band.csl BAND_DIET)
    loop_tag: bool = False      # the closed loop's tag (--loop-tag): the norm root sends each group's tag, which
                                # arrives over the wafer's tag route (gen/ptag.py src_root; docs/pipeline.md §7.2)
    mtp_k: Optional[int] = None  # streamed verify (docs/mtp.md §7.2-7.4): drafts in flight; GDN state versions k + 1,
                                 # conv rings k + 3, positions from the routed tag; 0: plain decode on that path; None: off

    @property
    def XR(self) -> int:
        return self.W // 2 if self.centre else self.W

    @property
    def YH(self) -> int:
        return self.H // 2 if self.centre else 0

    @property
    def XH(self) -> int:
        """Helper column (split row ends), right of the row-end column; -1 without split."""
        return self.XR + 1 if (self.split or self.gdn) else -1

    @property
    def RW(self) -> int:
        """Rectangle width: cells, the row-end column, the helper column or the GDN band area."""
        return self.W + 1 + self.SW

    @property
    def has_attn(self) -> bool:
        return "a" in self.kinds

    @property
    def GDN_W(self) -> int:
        """GDN band area width (band column + state blocks)."""
        from gen.region_band import STATE_W
        return 1 + STATE_W

    @property
    def ATTN_W(self) -> int:
        """Attention area width (band column + cache columns + softmax column)."""
        from gen.region_attn import AREA_W
        return AREA_W if self.has_attn else 0

    @property
    def SW(self) -> int:
        """Columns right of the row end that are not cells: the helper, or the band areas (GDN band
        column + state blocks, then the attention band column + cache grid columns)."""
        if self.gdn:
            return self.GDN_W + self.ATTN_W
        return int(self.split)

    @property
    def XA(self) -> int:
        """Attention band column (right of the GDN band area); -1 without attention layers."""
        return self.XH + self.GDN_W if self.has_attn else -1

    @property
    def RX(self) -> int:
        return self.RW

    @property
    def PW(self) -> int:
        """Program rectangle width: the region, plus an idle memcpy column east of memcpy-free cells (the
        east-most PE of every row must keep memcpy, docs/context-max.md §6.1)."""
        return self.RW + int(self.mcfree)

    def in_gdn(self, x: int) -> bool:
        return self.gdn and self.XH <= x < self.XH + self.GDN_W

    def in_attn(self, x: int) -> bool:
        return self.has_attn and self.XA <= x < self.XA + self.ATTN_W

    def in_band(self, x: int) -> bool:
        return self.in_gdn(x) or self.in_attn(x)

    @property
    def LW(self) -> int:
        """Width of the row lines (A.reduce, B.mcast, the head-row norm): with edge roots the
        helper column lies beyond the row end, with centre roots inside the line (skipped)."""
        return self.RW if (self.centre and (self.split or self.gdn)) else self.W + 1

    @property
    def skip_x(self) -> List[int]:
        return list(range(self.XH, self.XH + self.SW)) if (self.centre and (self.split or self.gdn)) else []

    def cell_x(self, j: int) -> int:
        return j if j < self.XR else j + 1 + self.SW

    def cell_y(self, i: int) -> int:
        return i if self.centre and i < self.YH else i + 1

    def head_index(self, x: int) -> int:
        return x if x < self.XR else x - 1 - self.SW

    def end_index(self, y: int) -> int:
        return y if (self.centre and y < self.YH) else y - 1

    @property
    def tag(self) -> str:
        return (f"w{self.W}h{self.H}l{self.L}p{self.P}-{self.reduce}" + ("-centre" if self.centre else "")
                + ("-fold" if self.fold else "") + ("-split" if self.split else "")
                + (f"-gdn{self.kinds}" if self.gdn else "")
                + (f"-r{self.attn_R}n{self.attn_NR}" if self.has_attn else "")
                + ("-f16kv" if self.has_attn and self.attn_kv == "f16" else "") + ("-mcf" if self.mcfree else "") + ("-ptag" if self.pos_tag else "")
                + ("-yd" if self.yield_decode else "") + (f"-c{self.chunks}" if self.chunks > 1 else "")
                + ("-sp" if self.attn_pipe else "") + ("-dd" if self.dsr_diet else "")
                + ("-qkt" if self.attn_qkt else "") + ("-bd" if self.attn_band_diet else "")
                + (f"-k{self.mtp_k}" if self.mtp_k is not None else ""))

    def to_json(self) -> Dict[str, object]:
        return dict(W=self.W, H=self.H, L=self.L, P=self.P, fold=self.fold, split=self.split, gdn=self.gdn,
                    kinds=self.kinds, mlp_rows=self.mlp_rows, band=self.band.spec() if self.band else None,
                    attn_R=self.attn_R, attn_NR=self.attn_NR, attn_kv=self.attn_kv, attn_far=self.attn_far,
                    pos_tag=self.pos_tag, ptag=self.ptag.spec() if self.ptag is not None else None, XA=self.XA,
                    **({"loop_tag": True} if self.loop_tag else {}),
                    attn=self.attn.spec() if self.attn else None,
                    reduce=self.reduce,
                    centre=self.centre, seg_a=self.seg_a,
                    seg_b=self.seg_b, seg_n=self.seg_n, XR=self.XR, YH=self.YH, colors=self.colors,
                    scopes=self.scopes, checks=self.checks,
                    collectives={k: c.info for k, c in self.colls.items()}, mcfree=self.mcfree,
                    embed_cells=self.embed_cells, embed_idle=self.embed_idle,
                    **({"embed_rt": True} if self.embed_rt else {}), **({"hq_outer": True} if self.hq_outer else {}),
                    **({"q_share": True} if self.q_share else {}),
                    **({"cell_load": MCF.stream_spec(self)} if self.mcfree else {}),
                    **({"yield_decode": True} if self.yield_decode else {}),
                    **({"chunks": self.chunks} if self.chunks > 1 else {}),
                    **({"attn_pipe": True} if self.attn_pipe else {}),
                    **({"dsr_diet": True} if self.dsr_diet else {}),
                    **({"attn_qkt": True} if self.attn_qkt else {}),
                    **({"attn_band_diet": True} if self.attn_band_diet else {}),
                    **({"mtp_k": self.mtp_k} if self.mtp_k is not None else {}))


def _segment(reduce: str, seg: Optional[int], N: int, n: int, centre: bool, model: CostModel) -> Optional[int]:
    """chain -> None; tree -> the given S, else the model's best S forced to a real tree."""
    if reduce == "chain":
        return None
    if seg:
        return seg
    arm = N // 2 if centre else N - 1
    S = best_segment(N, n, model, centre=centre)
    return S if S < arm else max(2, round(arm ** 0.5))


def _assign_queues(needs: List[Tuple[str, str]]) -> Dict[str, int]:
    """needs: [(kind 'iq'|'oq', name)] -> IDs 2..7 per kind in order (raises beyond six)."""
    out, nxt = {}, {"iq": 2, "oq": 2}
    for kind, name in needs:
        if nxt[kind] > 1 + USER_QUEUES:
            raise ResourceError(f"more than {USER_QUEUES} {kind}s needed: {needs}")
        out[name] = nxt[kind]
        nxt[kind] += 1
    return out


INERT = dict(is_reduce=False, n=1, send=False, recv=False, c=0)    # a multicast role-less PE


def head_params(c: Dict[str, LineCollective], x: int, k: int, YH: int, fold: bool, kinds: str,
                norm_common: Dict[str, object], plan=None) -> Dict[str, object]:
    """Parameters of the column head (csl/mlp/head.csl) at offset x of the head-row lines (norm.reduce,
    norm.bcast), position k in its 8-head quantization group; c: the plan's collectives (A.mcast,
    B.reduce, norm.*, HQ.*) rooted at row YH. Shared by gen/mlp.py and gen/mtp.py. plan: the region plan
    when its heads stream the memcpy-free cells' load (gen/mcfree.head_role); None: no load role."""
    a_mc, b_rd = c["A.mcast"].positions[YH].cfg, c["B.reduce"].positions[YH].cfg
    n_rd = c["norm.reduce"].positions[x].cfg
    n_mc = INERT if fold else c["norm.bcast"].positions[x].cfg
    hq, hs = c["HQ.chain"].positions[k].cfg, c["HQ.scale"].positions[k].cfg
    first, last = not hq["fwd"], not hq["out"]
    needs = [("oq", "A.mcast.out")]
    needs += [("iq", "B.reduce.acc")] if b_rd["acc"] else []
    needs += [("iq", "B.reduce.fwd")] if b_rd["fwd"] else []
    needs += [("iq", "norm.reduce.acc")] if n_rd["acc"] else []
    needs += [("iq", "norm.reduce.fwd")] if n_rd["fwd"] else []
    needs += [("oq", "norm.reduce.out")] if n_rd["out"] else []
    needs += [("iq", "norm.bcast.in")] if n_mc["recv"] else []
    needs += [("iq", "Q.max.in")] if not first else []
    needs += [("oq", "Q.max.out")] if not last else []
    needs += [("iq", "Q.scale.in")] if not last else []
    needs += [("oq", "Q.scale.out")] if last and not first else []
    # hand-off of h between regions (csl/lib/handoff.csl, used only in gen/wafer.py --handoff
    # programs): two output queues; a free input queue if there is one, else the norm factor
    # multicast's (rebound at run time while that collective is idle)
    needs += [("oq", "ho.send"), ("oq", "ho.fwd")]
    # the position tag's sender (gen/ptag.py): the head next to the corner of a pos_tag program
    tag_send = bool(plan is not None and getattr(plan, "ptag", None) is not None and x == plan.XR - 1
                    and not getattr(plan, "loop_tag", False))
    needs += [("oq", "ptag.out")] if tag_send else []
    needs += [("iq", "ho.in")] if sum(kind == "iq" for kind, _ in needs) < USER_QUEUES else []
    qid = _assign_queues(needs)
    r = PEResources()                         # microthreads and tasks: the same for every head
    ut = {n: r.ut(n) for n in ("A.mcast", "B.reduce", "norm.reduce", "norm.bcast", "Q.max", "Q.scale")}
    q_share = getattr(plan, "q_share", False)
    t = {n: r.task(n) for n in ("A.mcast.done", "B.reduce.done", "B.reduce.step", "norm.reduce.done",
                                "norm.reduce.step", "norm.bcast.done", "norm.ready", "Q.max", "Q.scale",
                                "ho.send", "ho.recv", "ho.sdone", "ho.rdone", "load.start")
         + (("e.send", "e.sdone") if q_share else ())}
    ho_shared = "ho.in" not in qid             # borrow the norm factor's queue (0: none to borrow)
    ho_res = dict(iq=qid["norm.bcast.in"] if ho_shared and n_mc["recv"] else qid.get("ho.in", 0),
                  iq_shared=ho_shared, c_iq=n_mc["c"] if ho_shared else 0, oq_s=qid["ho.send"],
                  oq_r=qid["ho.fwd"], ut=ut["A.mcast"], t_s=t["ho.send"], t_r=t["ho.recv"],
                  t_sdone=t["ho.sdone"], t_rdone=t["ho.rdone"])

    def red_res(name, cfg):
        d = {}
        if cfg["acc"]:
            d["iq_acc"] = qid[f"{name}.acc"]
        if cfg["fwd"]:
            d["iq_fwd"] = qid[f"{name}.fwd"]
        if cfg["out"]:
            d["oq"] = qid[f"{name}.out"]
        d.update(ut=ut[name], done=t[f"{name}.done"])
        if cfg["acc"]:
            d["step"] = t[f"{name}.step"]
        return d
    return dict(
        a_mc=a_mc, a_mc_res=dict(oq=qid["A.mcast.out"], ut=ut["A.mcast"], done=t["A.mcast.done"]),
        b_rd=b_rd, b_rd_res=red_res("B.reduce", b_rd),
        n_rd=n_rd, n_rd_res=red_res("norm.reduce", n_rd),
        n_mc=n_mc, n_mc_res=dict(**({"iq": qid["norm.bcast.in"]} if n_mc["recv"] else {}),
                                 ut=ut["norm.bcast"], done=t["norm.bcast.done"]),
        norm=dict(norm_common, is_root=False, ready=t["norm.ready"]),
        q={**dict(iq_max=qid.get("Q.max.in", 0), oq_max=qid.get("Q.max.out", 0),
                  iq_scale=qid.get("Q.scale.in", 0), oq_scale=qid.get("Q.scale.out", 0),
                  ut_max=ut["Q.max"], ut_scale=ut["Q.scale"], t_max=t["Q.max"], t_scale=t["Q.scale"]),
           **(q_share_free(first, last, qid, ut, needs, n_mc) if getattr(plan, "q_share", False) else {})},
        ho_res=ho_res,
        qk=dict(first=first, last=last, c_send=hq["c_out"] if hq["out"] else 0,
                c_recv=hq["c_fwd"] if hq["fwd"] else 0, c_scale=hs["c"]),
        GDN=gdn_mask(kinds),
        ptag=dict(send=tag_send, c=plan.ptag.color if tag_send else 0, oq=qid.get("ptag.out", 0)),
        load=(MCF.head_role(plan, t["load.start"]) if plan is not None else
              dict(on=False, c=0, north=False, south=False, t=t["load.start"])),
        **({"Q_SHARE": True} if q_share else {}),
        **({"e_res": e_res(q_share_free(first, last, qid, ut, needs, n_mc), t)} if q_share else {}))


def e_res(free: Dict[str, int], t: Dict[str, int]) -> Dict[str, object]:
    """The MTP e chain's send role resources (csl/lib/handoff.csl res; csl/mlp/head.csl e_res; docs/integrated-build.md
    §4.3): the merge input on the queue --head-q-share frees, the send on its free output queue and microthread. Only
    region 0's heads of a gen/wafer.py --mtp program use them (their hand-off role's e_s_c)."""
    return dict(iq=free["iq_free"], iq_shared=False, c_iq=0, oq_s=free["oq_free"], oq_r=free["oq_free"],
                ut=free["ut_free"], t_s=t["e.send"], t_r=t["e.send"], t_sdone=t["e.sdone"], t_rdone=t["e.sdone"])


def q_share_free(first: bool, last: bool, qid: Dict[str, int], ut: Dict[str, int], needs, n_mc) -> Dict[str, int]:
    """--head-q-share (csl/mlp/head.csl Q_SHARE): every head runs the max chain and the scale on the max chain's
    microthread; a middle head of a quantize group takes the scale on its max input queue (iq_scale = iq_max); a
    group end (one Q queue) with no free input queue takes its Q word on the norm factor queue (q_nq). Left for
    another role (the e chain, docs/integrated-build.md §4; 0: none): iq_free, ut_free, and oq_free, the head's
    first output queue no role takes (7 on most heads)."""
    mid = not first and not last
    used_oq = {qid[n] for kind, n in needs if kind == "oq"}
    oq_free = next((o for o in range(7, 1, -1) if o not in used_oq), 0)
    out = dict(ut_scale=ut["Q.max"], ut_free=ut["Q.scale"], oq_free=oq_free)
    if mid:
        return dict(out, iq_scale=qid["Q.max.in"], iq_free=qid["Q.scale.in"])
    used_iq = {qid[n] for kind, n in needs if kind == "iq"}
    spare = next((i for i in range(7, 1, -1) if i not in used_iq), 0)
    if spare or not n_mc["recv"] or (first and last):
        return dict(out, iq_free=spare)
    qname = "Q.scale.in" if first else "Q.max.in"            # the group end's one Q queue -> the norm factor's
    nq = qid["norm.bcast.in"]
    return dict(out, q_nq=1, iq_free=qid[qname], **({"iq_scale": nq} if first else {"iq_max": nq}))


def corner_params(c: Dict[str, LineCollective], xr: int, YH: int, fold: bool,
                  norm_common: Dict[str, object], loop_tag: Optional[int] = None) -> Dict[str, object]:
    """Parameters of the norm root (csl/mlp/normroot.csl) at offset xr of the head-row lines. loop_tag: the tag's
    color to the relay (--loop-tag): the root also takes each group's tag in and sends it on (its queues)."""
    n_rd = c["norm.reduce"].positions[xr].cfg
    n_mc = c["norm.r"].positions[YH].cfg if fold else c["norm.bcast"].positions[xr].cfg
    r = PEResources()
    return dict(
        n_rd=n_rd, n_rd_res=reduce_resources(r, "norm.reduce", acc=n_rd["acc"], fwd=n_rd["fwd"], out=False),
        n_mc=n_mc, n_mc_res=multicast_resources(r, "norm.r" if fold else "norm.bcast", recv=False),
        norm=dict(norm_common, is_root=True, ready=r.task("norm.ready"),
                  **({} if loop_tag is None else dict(lt_iq=r.iq("lt.in"), lt_oq=r.oq("lt.out"), lt_foq=r.oq("lt.fwd"),
                                                      lt_ut=r.ut("lt"),
                                                      lt_in=r.task("lt.in"), lt_out=r.task("lt.out"),
                                                      lt_c=loop_tag))))


def slice_plan(W: int, H: int, L: int = 1, reduce: str = "tree", centre: bool = False,
               seg_a: Optional[int] = None, seg_b: Optional[int] = None, seg_n: int = HEAD_GROUP,
               model: CostModel = SIM, P: int = 1, fold: bool = False, split: bool = False,
               gdn: bool = False, kinds: Optional[str] = None, attn_R: int = 8, attn_NR: int = 8,
               attn_kv: str = "fp8", mcfree: bool = False, attn_far: Optional[dict] = None,
               embed_cells: int = 0, embed_idle: int = 0, pos_tag: bool = False, yield_decode: bool = False,
               chunks: int = 1, attn_pipe: bool = False, dsr_diet: bool = False, attn_qkt: bool = False,
               attn_band_diet: bool = False, mtp_k: Optional[int] = None, embed_rt: bool = False,
               hq_outer: bool = False, loop_tag: bool = False,
               q_share: bool = False) -> SlicePlan:
    assert reduce in ("chain", "tree") and W >= 2 and H >= 2 and 1 <= L <= MAX_LAYERS
    assert 1 <= P <= MAX_POSITIONS
    kinds = kinds or "m" * L
    assert len(kinds) == L and set(kinds) <= {"g", "a", "m"}
    assert mtp_k is None or (mtp_k >= 0 and gdn), "streamed verify (--mtp-k): a GDN region (the tag's band column)"
    assert not loop_tag or mtp_k is not None, "--loop-tag: a streamed-verify region (--mtp-k)"
    assert P == 1 or not gdn or mtp_k is not None, \
        "P-groups in GDN / attention regions: the streamed-verify bands (--mtp-k; docs/dataflow.md §11)"
    nr_asked = attn_NR
    if mtp_k and "a" in kinds and attn_far is None:
        attn_NR = min(attn_NR, NR_SLOT_MTP)
    assert kinds == "m" * L or gdn, "mixer layers need the GDN band (--gdn)"
    if "a" in kinds:
        from gen.region_attn import GROUP_ROWS
        assert H % GROUP_ROWS == 0 and (not centre or (H // 2) % GROUP_ROWS == 0), \
            "attention: whole KV groups of 136 rows (centre roots: on both sides of the head row)"
    if gdn:
        from gen.region_band import BAND_H
        assert not split and H % BAND_H == 0 and (not centre or (H // 2) % BAND_H == 0), \
            "GDN region: whole bands (centre roots: on both sides of the head row)"
        assert P == 1 or mtp_k is not None, "GDN state per layer: band step t = GDN layer t (P = 1)"
        assert "g" in kinds, "--gdn needs at least one GDN layer (the band programs hold T = GDN layers)"
    assert W % HEAD_GROUP == 0 and (gdn or H % END_GROUP == 0), "128-groups must tile the heads / row ends"
    if centre:
        assert W % 2 == 0 and H % 2 == 0 and (W // 2) % HEAD_GROUP == 0 and (H // 2) % END_GROUP == 0, \
            "centre roots: no quantization group may straddle the root column / row"
    p = SlicePlan(W, H, L, reduce, centre, None, None, seg_n, P, fold, split, gdn=gdn, kinds=kinds,
                  mlp_rows=END_GROUP * (H // END_GROUP), attn_R=attn_R, attn_NR=attn_NR, attn_kv=attn_kv, mcfree=mcfree,
                  attn_far=attn_far, embed_cells=embed_cells, embed_idle=embed_idle, pos_tag=pos_tag, yield_decode=yield_decode,
                  chunks=chunks, attn_pipe=attn_pipe, dsr_diet=dsr_diet, attn_qkt=attn_qkt,
                  attn_band_diet=attn_band_diet, mtp_k=mtp_k, embed_rt=embed_rt, hq_outer=hq_outer,
                  q_share=q_share)
    assert not q_share or P == 1, "--head-q-share: P = 1 (the next job's max would not wait for this job's A input)"
    assert not embed_rt or embed_cells or embed_idle, "--embed-rt: with --embed-cells / --embed-idle"
    if attn_NR != nr_asked:
        p.checks["attn_NR"] = dict(asked=nr_asked, used=attn_NR, why="slot-only KV pool with streamed verify "
                                   f"(mtp_k = {mtp_k}): NR {NR_SLOT_MTP} leaves the cache PEs room for the tag code")
    assert chunks == 1 or (chunks in (2, 4) and P == 1 and kinds == "m" * L and not (fold or split or gdn)), \
        "--chunks: the D1 prototype takes MLP-only regions, P = 1, exact norm, unsplit row ends"
    assert not pos_tag or (gdn and "a" in kinds), "the position tag routes from the GDN band area to attention layers"
    assert not embed_cells or mcfree, "the cells' embedding role is for memcpy-free cells (--mcfree)"
    XR, YH, XH, RW, LW, skip = p.XR, p.YH, p.XH, p.RW, p.LW, p.skip_x
    p.seg_a = _segment(reduce, seg_a, W + 1, A_N, centre, model)
    p.seg_b = _segment(reduce, seg_b, H + 1, B_N, centre, model)

    # ---- scopes (unions of rectangles) and colors ----
    x1 = XR + 1 + p.SW                                        # first cell column right of the row ends
    cellcols = Scope("cellcols", (Region(0, 0, XR, H + 1), Region(x1, 0, RW - x1, H + 1)))
    cellrows = Scope("cellrows", (Region(0, 0, RW, YH), Region(0, YH + 1, RW, H - YH)))
    headrow = Scope("headrow", (Region(0, YH, RW, 1),))
    endcol = Scope("endcol", (Region(XR, 0, 1, YH), Region(XR, YH + 1, 1, H - YH)))
    rcol = Scope("rcol", (Region(XR, 0, 1, H + 1),))       # the row-end column with the corner
    link = Scope("link", (Region(XR, 0, 2, YH), Region(XR, YH + 1, 2, H - YH)))   # row end <-> helper
    reg = ColorRegistry()
    R = Region(0, 0, RW, H + 1)             # column patterns depend only on the offset along y
    RL = Region(0, 0, LW, H + 1)            # row lines (with the skipped helper column, centre roots)
    c = {}
    # GDN layers: the x packet also carries the bf16 input for the b/a rows (BA_WORDS more words)
    c["A.mcast"] = column_multicast(R, reg, A_WORDS + (BA_WORDS if gdn else 0), "A.mcast", root=YH, model=model,
                                    scope=cellcols)
    c["B.reduce"] = column_reduce(R, reg, B_N, p.seg_b, "B.reduce", root=YH, model=model, root_owns=False,
                                  scope=cellcols)
    c["A.reduce"] = row_reduce(RL, reg, A_N, p.seg_a, "A.reduce", root=XR, model=model, root_owns=False,
                               scope=cellrows, skip=skip)
    c["B.mcast"] = row_multicast(RL, reg, B_WORDS, "B.mcast", root=XR, model=model, scope=cellrows, skip=skip)
    c["norm.reduce"] = row_reduce(RL, reg, 1, seg_n, "norm.reduce", root=XR, model=model, root_owns=False,
                                  scope=headrow, skip=skip)
    if fold:      # r from the norm root (corner) down the row-end column to the row ends
        c["norm.r"] = column_multicast(R, reg, 1, "norm.r", root=YH, model=model, scope=rcol)
    else:         # r back along the head row to the heads
        c["norm.bcast"] = row_multicast(RL, reg, 1, "norm.bcast", root=XR, model=model, scope=headrow, skip=skip)
    G, E = Region(0, 0, HEAD_GROUP, 1), Region(0, 0, 1, END_GROUP)
    # --hq-outer (centre plans): in the west half the chain's root is the group's west end, the end away from the
    # centre, as it is in the east half; on the same colors (the halves' PEs are disjoint). The max is exact and its
    # order free, so the codes are the same. The group's centre-side head, which also leads the norm reduce's segment
    # (two norm inputs), then takes the scale: a queue a folded head that forwards a hand-off merge can borrow
    # (gen/handoff.py MQ), while the outer end, which ends the chain, keeps an input queue free.
    reg_hq = copy.deepcopy(reg) if hq_outer else None
    c["HQ.chain"] = row_reduce(G, reg, 1, None, "HQ.chain", root=HEAD_GROUP - 1, scope=headrow)
    c["HQ.scale"] = row_multicast(G, reg, 1, "HQ.scale", root=HEAD_GROUP - 1, scope=headrow)
    hq_w = None
    if hq_outer:
        assert centre, "--hq-outer: a centre plan (the head row's two halves)"
        hq_w = {"HQ.chain": row_reduce(G, reg_hq, 1, None, "HQ.chain", root=0, scope=headrow),
                "HQ.scale": row_multicast(G, reg_hq, 1, "HQ.scale", root=0, scope=headrow)}
        for nm in hq_w:
            assert hq_w[nm].colors == c[nm].colors, (nm, hq_w[nm].colors, c[nm].colors)
    c["EQ.chain"] = column_reduce(E, reg, 1, None, "EQ.chain", root=END_GROUP - 1, scope=endcol)
    c["EQ.scale"] = column_multicast(E, reg, 1, "EQ.scale", root=END_GROUP - 1, scope=endcol)
    if split or gdn:     # row end (offset 0) <-> helper / band PE (offset 1)
        LK = Region(0, 0, 2, 1)
        c["L.down"] = row_multicast(LK, reg, 2 * B_N, "L.down", root=0, scope=link)
        c["L.up"] = row_multicast(LK, reg, B_N // 2, "L.up", root=1, scope=link)
    if p.has_attn:       # row end (offset 0) <-> attention band PE (offset NA - 1), through the GDN area
        from gen.region_attn import LINK_WORDS_DOWN, LINK_WORDS_UP
        NA = p.XA - XR + 1
        alink = Scope("alink", (Region(XR, 0, NA, YH), Region(XR, YH + 1, NA, H - YH)))
        LA, thru = Region(0, 0, NA, 1), range(1, NA - 1)
        c["LA.down"] = row_multicast(LA, reg, LINK_WORDS_DOWN, "LA.down", root=0, scope=alink, skip=thru)
        c["LA.up"] = row_multicast(LA, reg, LINK_WORDS_UP, "LA.up", root=NA - 1, scope=alink, skip=thru)
    p.colls = c
    p.checks["verify"] = {k: verify(v) for k, v in c.items()}
    if any(k in MIXER_KINDS for k in kinds) or os.environ.get("MLP_FORCE_VAR_N") or chunks > 1:   # run-time lengths
        for name in ("A.reduce", "B.mcast") + (("A.mcast",) if gdn else ()):   # (MLP-only: fixed lengths)
            for pos in c[name].positions:
                if pos is not None:
                    pos.cfg["var_n"] = True
    # colors kept free for the on-fabric hand-off of h between regions (gen/handoff.py,
    # docs/region-handoff.md): "handoff" (2) on every region PE outside the GDN band area (vertical
    # hand-offs, lanes through cell rows; the band allocates on its own and may use them: lanes
    # that cross the band area pick a color free there), "handoff.row" (2) on the head row
    # (head-to-head chain hops; the GDN band never routes on row YH)
    reg.reserve("handoff", tuple(sorted(reg.free())[-2:]))
    reg.alloc("handoff.row", 2, scope=headrow)
    if mcfree:           # the cells' load stream: heads -> their column on the A.mcast lines (gen/mcfree.py)
        p.load_color = c["A.mcast"].colors[0]
        MCF.check_amc(p)
    if mtp_k is not None:  # streamed verify: the tag's route to the GDN band column (and the attention band roots)
        from gen.ptag import PosTag
        from gen.region_band import BAND_H, n_tag
        held = tuple(reg["handoff"]) + tuple(reg["handoff.row"])     # the wafer's hand-off lanes
        p.ptag = PosTag(p, reg, lambda y: bool(n_tag(p.end_index(y) % BAND_H)), held=held, src_root=loop_tag)
        p.loop_tag = loop_tag
    elif pos_tag:        # the position tag's route (gen/ptag.py), registered before the band areas and the pools
        from gen.ptag import PosTag
        held = tuple(reg["handoff"]) + tuple(reg["handoff.row"])     # the wafer's hand-off lanes
        p.ptag = PosTag(p, reg, None, held=held)                      # no band-column branch: attention only
    p.colors, p.scopes = reg.table(), reg.scopes()
    p.checks["colors_used"] = len(reg.used())

    # ---- every applied line lies inside its scope ----
    cols = [x for x in range(p.RX) if x not in (XR, XH) and not p.in_band(x)]
    rows = [y for y in range(H + 1) if y != YH]
    for x in cols:
        assert cellcols.contains_region(Region(x, 0, 1, H + 1))
    for y in rows:
        assert cellrows.contains_region(Region(0, y, LW, 1))
        if split or gdn:
            assert link.contains_region(Region(XR, y, 2, 1))
        if p.has_attn:
            assert alink.contains_region(Region(XR, y, p.XA - XR + 1, 1))
    assert headrow.contains_region(Region(0, YH, LW, 1))
    assert rcol.contains_region(Region(XR, 0, 1, H + 1))
    for g in range(W // HEAD_GROUP):
        assert headrow.contains_region(Region(p.cell_x(HEAD_GROUP * g), YH, HEAD_GROUP, 1))
        assert p.cell_x(HEAD_GROUP * g + HEAD_GROUP - 1) == p.cell_x(HEAD_GROUP * g) + HEAD_GROUP - 1
    for g in range(p.mlp_rows // END_GROUP):
        assert endcol.contains_region(Region(XR, p.cell_y(END_GROUP * g), 1, END_GROUP))
        assert p.cell_y(END_GROUP * g + END_GROUP - 1) == p.cell_y(END_GROUP * g) + END_GROUP - 1

    # ---- resources and per-PE parameters ----
    norm_common = dict(D=PER_HEAD * W, EPS=f"{EPS:.10f}", RSQRT_MAGIC=RSQRT_MAGIC, NEWTON=NEWTON, fold=fold)
    rc = PEResources()
    p.cell_res = dict(a_mc=multicast_resources(rc, "A.mcast", send=False),
                      a_rd=reduce_resources(rc, "A.reduce"),
                      b_mc=multicast_resources(rc, "B.mcast", send=False),
                      b_rd=reduce_resources(rc, "B.reduce"),
                      arm=dict(id=rc.task("cell.arm")))
    a_mc_res = p.cell_res["a_mc"]
    if mcfree:   # the cells' load role (csl/mlp/cell.csl `load`): the A.mcast receive's queue and microthread
        p.cell_res["load"] = dict(c=p.load_color, iq=a_mc_res["iq"], ut=a_mc_res["ut"], start=rc.task("cell.start"),
                                  step=rc.task("cell.load_step"), h=H, yh=YH, y0=0)   # y0: gen/mcfree.header_lines
    else:        # unused by the debug build; the same struct as before, so debug layouts do not change
        p.cell_res["load"] = dict(c=0, iq=1, ut=rc.ut("cell.load"), start=rc.task("cell.start"), h=H, yh=YH, y0=0)
    # the cells' embedding holder role (csl/mlp/cell.csl embed): memcpy's queues 0 / 1 and the seventh microthread,
    # free in a memcpy-free cell
    p.cell_res["embed"] = dict(on=bool(p.embed_cells), ntab=max(1, p.embed_cells), iq=0, oq=0, oq_tok=1, ut=7,
                               t_step=rc.task("cell.embed") if p.embed_cells else 0)
    if p.embed_cells and p.embed_rt:   # the route table after the records (csl/mlp/cell.csl reads it if present)
        p.cell_res["embed"].update(nrt=EMBED_NRT, rt_mask=0)
    if chunks > 1:       # the chunked A side's task
        p.cell_res["chunk"] = dict(id=rc.task("cell.chunk"))
    if yield_decode:     # the yielding decode's task: allocated last, the cell's highest local task ID
        p.cell_res["dec"] = dict(id=rc.task("cell.decode"))
    p.checks["cell_queues"] = rc.table()

    def classify(params: List[Optional[Dict[str, object]]]) -> Tuple[List[int], List[Dict[str, object]]]:
        uniq: List[Dict[str, object]] = []
        idx = []
        for prm in params:
            if prm is None:
                idx.append(-1)
                continue
            if prm not in uniq:
                uniq.append(prm)
            idx.append(uniq.index(prm))
        return idx, uniq

    p.hq_w = hq_w                       # --hq-outer: the west half's HQ chain / scale (rooted at the group's west end)
    p.head_cls, p.head_params = classify([None if (x in (XR, XH) or p.in_band(x)) else
                                          head_params(dict(c, **hq_w) if hq_w and x < XR else c, x,
                                                      p.head_index(x) % HEAD_GROUP, YH, fold, kinds, norm_common, plan=p)
                                          for x in range(p.RX)])

    def end_params(y: int) -> Dict[str, object]:
        k = p.end_index(y) % END_GROUP
        eq, es = c["EQ.chain"].positions[k].cfg, c["EQ.scale"].positions[k].cfg
        first, last = not eq["fwd"], not eq["out"]
        idle = p.end_index(y) >= p.mlp_rows               # no MLP role (beyond the last whole group)
        if idle:
            first, last = True, True
        a_rd, b_mc = c["A.reduce"].positions[XR].cfg, c["B.mcast"].positions[XR].cfg
        r = PEResources()
        a_rd_res = reduce_resources(r, "A.reduce", acc=a_rd["acc"], fwd=a_rd["fwd"], out=False)
        b_mc_res = multicast_resources(r, "B.mcast", recv=False)
        r_mc = c["norm.r"].positions[y].cfg if fold else INERT
        r_mc_res = multicast_resources(r, "norm.r", send=False, recv=fold)
        lk = dict(split=False, gdn=False)
        if split or gdn:
            lk = dict(split=split, gdn=gdn, c_down=c["L.down"].colors[0], c_up=c["L.up"].colors[0],
                      oq_down=r.oq("L.down"), iq_up=r.iq("L.up"), ut_up=r.ut("L.up"), t_up=r.task("L.up"))
        if gdn:
            from gen.region_band import BAND_H, n_fwd, n_up
            b = p.end_index(y) % BAND_H
            lk.update(mask=sum(1 << l for l, k in enumerate(kinds) if k == "g"), n_fwd=n_fwd(b), n_up=n_up(b),
                      mlp_idle=idle, attn=p.has_attn)
        if p.has_attn:   # attention link: its own queues; the up receive shares L.up's microthread and task
            from gen import region_attn as RA
            b = p.end_index(y) % RA.GROUP_ROWS
            lk.update(amask=sum(1 << l for l, k in enumerate(kinds) if k == "a"), a_fwd=RA.n_fwd(b), a_up=RA.n_up(b),
                      c_adown=c["LA.down"].colors[0], c_aup=c["LA.up"].colors[0],
                      oq_adown=r.oq("LA.down"),   # folded: L.up's queue, shared (rowend.csl)
                      iq_aup=lk["iq_up"] if fold else r.iq("LA.up"))
        q = dict(iq_max=r.iq("Q.max.in"), oq_max=r.oq("Q.max.out"), iq_scale=r.iq("Q.scale.in"),
                 oq_scale=r.oq("Q.scale.out"), ut_max=r.ut("Q.max"), ut_scale=r.ut("Q.scale"),
                 t_max=r.task("Q.max"), t_scale=r.task("Q.scale"))
        return dict(a_rd=a_rd, a_rd_res=a_rd_res, b_mc=b_mc, b_mc_res=b_mc_res, r_mc=r_mc, r_mc_res=r_mc_res, q=q,
                    link=lk,
                    qk=dict(first=first, last=last, c_send=eq["c_out"] if eq["out"] and not idle else 0,
                            c_recv=eq["c_fwd"] if eq["fwd"] and not idle else 0, c_scale=es["c"]))

    p.end_cls, p.end_params = classify([None if y == YH else end_params(y) for y in range(H + 1)])

    p.corner_params = corner_params(c, XR, YH, fold, norm_common, p.ptag.color if p.loop_tag else None)
    if split:
        r = PEResources()
        p.helper_params = dict(link=dict(c_down=c["L.down"].colors[0], c_up=c["L.up"].colors[0],
                                         iq_down=r.iq("L.down"), oq_up=r.oq("L.up"), ut_down=r.ut("L.down"),
                                         t_down=r.task("L.down")))
        p.checks["helper_queues"] = r.table()
    if gdn:
        from gen.region_band import Band
        p.band = Band(XH, [p.cell_y(BAND_H * k) for k in range(H // BAND_H)], kinds.count("g") * P,
                      c["L.down"].colors[0], c["L.up"].colors[0],
                      reserved=tuple(sorted({col for x, y, col, _, name in applied_routes(p)
                                             if p.in_gdn(x) and name != "ptag"})), k=mtp_k, pg=P)
        if p.ptag is not None:
            p.band.foreign.add(p.ptag.relay)
        p.band.dsr_diet = dsr_diet                                                 # v/z rows: quantize_f16_dsr
        p.band.lines("../..", state_prog(p), p.RW, H + 1)                        # fills its routes + resources
        if p.band.ver:       # the tag's band-column color, free on every column PE now that the band exists
            used: Dict[Tuple[int, int], set] = {}
            for x, y, col, _, name in applied_routes(p):
                if name != "ptag":
                    used.setdefault((x, y), set()).add(col)
            p.band.tag_c = p.ptag.route_column(used)
    if p.has_attn:       # attention area: region colors routed through it are reserved there, and the
        from gen.region_attn import GROUP_ROWS, AttnArea       # hand-off colors (gen/handoff.py lanes cross it)
        handoff = set(p.colors.get("handoff", ()) + p.colors.get("handoff.row", ()))
        p.attn = AttnArea(p.XA, [p.cell_y(GROUP_ROWS * k) for k in range(H // GROUP_ROWS)], attn_R, attn_NR,
                          kinds.count("a") * P, kinds.count("a"), c["LA.down"].colors[0], c["LA.up"].colors[0],
                          reserved=tuple(sorted(({col for x, y, col, _, _ in applied_routes(p) if p.in_attn(x)} | handoff
                                                 | ({p.ptag.color_b} if p.ptag is not None and p.attn_far is None else set()))
                                                - set(c["LA.down"].colors + c["LA.up"].colors))), kv=p.attn_kv,
                          tag_c=p.ptag.color_b if p.ptag is not None else None, smx_pipe=p.attn_pipe,
                          dsr_diet=p.dsr_diet, qkt=p.attn_qkt, band_diet=p.attn_band_diet, pg=P,
                          **({} if p.attn_far is None else
                             dict(far=p.attn_far["bands"], RH=H + 1, nr_far=p.attn_far.get("nr_far"),
                                  far_reserved=[(n, cs, Region(*rect)) for n, cs, rect in p.attn_far.get("reserved", ())],
                                  region_held=_attn_held(p, c), depth0=p.attn_far.get("depth0", "auto"))))
        p.attn.lines("../../../attn", "../../../attn/idle.csl", H + 1)           # fills its routes
        p.checks["attn_capacity"] = p.attn.capacity
        if p.ptag is not None:          # the tag to every group's band tree root
            p.ptag.route_attn(p.attn.tag_roots)
    if p.ptag is not None:              # the finished plan keeps the tag's colors free where it holds them
        p.checks["ptag"] = dict(p.ptag.spec(), pes_checked=p.ptag.check(applied_routes(p)))
    p.checks["classes"] = dict(head=len(p.head_params), rowend=len(p.end_params))
    p.checks["routes"] = check_routes(p)
    return p


def _attn_held(p: SlicePlan, c) -> List[Tuple[str, Tuple[int, ...], Region]]:
    """Far KV pools (gen/region_attn.AttnArea far): the region colors the pools must leave free in the attention
    area, where they are used: the region routes crossing it (per color and column, as row runs), the links on
    the band column, the hand-off colors on the rows near the head row (gen/handoff.py travels there)."""
    from gen.region_attn import AREA_W
    cols: Dict[Tuple[int, int], List[int]] = {}
    for x, y, col, _, _ in applied_routes(p):
        if p.in_attn(x):
            cols.setdefault((col, x), []).append(y)
    out = []
    for (col, x), ys in sorted(cols.items()):
        ys.sort()
        a = ys[0]
        for u, v in zip(ys, ys[1:] + [None]):
            if v != u + 1:
                out.append((f"region.{col}.{x}.{a}", (col,), Region(x, a, 1, u - a + 1)))
                a = v
    out.append(("region.links", tuple(c["LA.down"].colors + c["LA.up"].colors), Region(p.XA, 0, 1, p.H + 1)))
    if p.ptag is not None and p.ptag.color_b is not None:      # the position tag's attention branch (gen/ptag.py)
        out.append(("region.ptag", (p.ptag.color_b,), Region(p.XA, 0, 1, p.H + 1)))
    d = 64                                              # gen/handoff.py plan_handoff max_depth
    y0, y1 = max(0, p.YH - d), min(p.H, p.YH + d)
    out.append(("region.handoff", tuple(p.colors.get("handoff", ()) + p.colors.get("handoff.row", ())),
                Region(p.XA, y0, AREA_W, y1 - y0 + 1)))
    return out


# The embedding's route table per PE with the holder module (csl/lib/embed_holder.csl NRT): 5 words, up to 10
# routes (gen/embed_cells.py keeps every such PE within it). The layout holds their colors in teardown.
EMBED_NRT = 5


def plan_from_json(d: Dict[str, object]) -> SlicePlan:
    p = _plan_from_json(d)
    # what main() sets after slice_plan: the wafer (gen/wafer.py rebuilds the region from its plan.json) must get it
    # too, or its cells are built without the P >= 2 memory levers and its cache PEs with stamps
    if d.get("cell_flags"):
        p.cell_flags = tuple(sorted(d["cell_flags"]))
    if d.get("lean_cache"):
        p.attn.lean_cache()
        p.lean_cache = True
    return p


def _plan_from_json(d: Dict[str, object]) -> SlicePlan:
    return slice_plan(int(d["W"]), int(d["H"]), int(d.get("L", 1)), str(d["reduce"]), bool(d["centre"]),
                      d.get("seg_a"), d.get("seg_b"), int(d.get("seg_n", HEAD_GROUP)),
                      P=int(d.get("P", 1)), fold=bool(d.get("fold", False)), split=bool(d.get("split", False)),
                      gdn=bool(d.get("gdn", False)), kinds=d.get("kinds") or None,
                      attn_R=int(d.get("attn_R", 8)), attn_NR=int(d.get("attn_NR", 8)),
                      attn_kv=str(d.get("attn_kv", "fp8")), attn_far=d.get("attn_far"),
                      mcfree=bool(d.get("mcfree", False)), embed_cells=int(d.get("embed_cells", 0)),
                      embed_idle=int(d.get("embed_idle", 0)), pos_tag=bool(d.get("pos_tag", False)), yield_decode=bool(d.get("yield_decode", False)),
                      chunks=int(d.get("chunks", 1)), attn_pipe=bool(d.get("attn_pipe", False)),
                      dsr_diet=bool(d.get("dsr_diet", False)), attn_qkt=bool(d.get("attn_qkt", False)),
                      attn_band_diet=bool(d.get("attn_band_diet", False)),
                      mtp_k=None if d.get("mtp_k") is None else int(d["mtp_k"]),
                      embed_rt=bool(d.get("embed_rt", False)), hq_outer=bool(d.get("hq_outer", False)),
                      q_share=bool(d.get("q_share", False)),
                      loop_tag=bool(d.get("loop_tag", False)))


# ----------------------------------------------------------------------------
# Whole-layout route check
# ----------------------------------------------------------------------------

def applied_routes(p: SlicePlan):
    """Every (x, y, color, route, collective) the layout configures."""
    c, H, XR, YH, XH = p.colls, p.H, p.XR, p.YH, p.XH
    for x in range(p.RX):
        if x in (XR, XH) or p.in_band(x):
            continue
        for y in range(H + 1):
            for name in ("A.mcast", "B.reduce"):
                for col, rt in c[name].positions[y].routes.items():
                    yield x, y, col, rt, name
    for y in range(H + 1):
        if y == YH:
            continue
        for x in range(p.LW):
            for name in ("A.reduce", "B.mcast"):
                for col, rt in c[name].positions[x].routes.items():
                    yield x, y, col, rt, name
        if p.split or p.gdn:
            for o, x in ((0, XR), (1, XH)):
                for name in ("L.down", "L.up"):
                    for col, rt in c[name].positions[o].routes.items():
                        yield x, y, col, rt, name
        if p.has_attn:
            for o in range(p.XA - XR + 1):
                for name in ("LA.down", "LA.up"):
                    for col, rt in c[name].positions[o].routes.items():
                        yield XR + o, y, col, rt, name
    for x in range(p.LW):
        for name in ("norm.reduce", "norm.bcast"):
            if name in c:
                for col, rt in c[name].positions[x].routes.items():
                    yield x, YH, col, rt, name
    for x in range(p.RX):
        if x not in (XR, XH) and not p.in_band(x):
            k = p.head_index(x) % HEAD_GROUP
            hq = p.hq_w if getattr(p, "hq_w", None) and x < XR else c
            for name in ("HQ.chain", "HQ.scale"):
                for col, rt in hq[name].positions[k].routes.items():
                    yield x, YH, col, rt, name
    if "norm.r" in c:
        for y in range(H + 1):
            for col, rt in c["norm.r"].positions[y].routes.items():
                yield XR, y, col, rt, "norm.r"
    for y in range(H + 1):
        if y != YH and p.end_index(y) < p.mlp_rows:
            k = p.end_index(y) % END_GROUP
            for name in ("EQ.chain", "EQ.scale"):
                for col, rt in c[name].positions[k].routes.items():
                    yield XR, y, col, rt, name
    if p.band is not None:            # band column (state-block routes are checked by gen/gdn.py)
        for (x, y), routes in p.band.routes.items():
            for col, rt in routes.items():
                yield x, y, col, rt, "band"
    if p.attn is not None:            # attention area: band column, packet / output paths, cache grids
        for (x, y), routes in p.attn.routes.items():
            for col, rt in routes.items():
                yield x, y, col, rt, "attn"
    if p.mcfree:                      # memcpy-free cells: memcpy pass-through and the load color (+ heads)
        yield from MCF.routes(p)
    if p.ptag is not None:            # the position tag (gen/ptag.py)
        for (x, y), routes in p.ptag.routes.items():
            for col, rt in routes.items():
                yield x, y, col, rt, "ptag"


def check_routes(p: SlicePlan) -> Dict[str, int]:
    """No PE configures one color twice (scoped colors really are disjoint in this layout)."""
    seen: Dict[Tuple[int, int, int], str] = {}
    n = 0
    for x, y, col, rt, name in applied_routes(p):
        key = (x, y, col)
        if key in seen:
            raise ResourceError(f"PE ({x}, {y}) color {col}: {seen[key]} and {name}")
        seen[key] = name
        n += 1
    return {"routes": n, "pes": p.PW * (p.H + 1)}


# ----------------------------------------------------------------------------
# Emission
# ----------------------------------------------------------------------------

def _arr(name: str, typ: str, vals: List[object]) -> str:
    body = ", ".join(("true" if v else "false") if isinstance(v, bool) else str(v) for v in vals)
    return f"const {name} = [{len(vals)}]{typ}{{ {body} }};"


def _cfg_arrays(prefix: str, coll: LineCollective, idx: str) -> Tuple[List[str], str]:
    """Per-offset arrays for a reduce cfg, and the struct expression indexed by `idx`."""
    lines = []
    fields = []
    for key, typ in (("acc", "bool"), ("c_acc", "u16"), ("fwd", "bool"), ("c_fwd", "u16"),
                     ("out", "bool"), ("c_out", "u16")):
        nm = f"{prefix}_{key.upper()}"
        lines.append(_arr(nm, typ, [p.cfg[key] for p in coll.positions]))
        fields.append(f".{key} = {nm}[{idx}]")
    expr = (".{ .is_reduce = true, .n = " + str(coll.info["n"]) + ", " + ", ".join(fields)
            + (", .var_n = true" if coll.positions[0].cfg.get("var_n") else "") + " }")
    return lines, expr


def _route_classes(prefix: str, per_offset: List[Dict[int, Route]], idx: str, xy: str) -> Tuple[List[str], List[str]]:
    """Route class per offset + one block per class: `if (rc == k) { set_color_config ... }`."""
    classes: List[Tuple[Tuple[int, Route], ...]] = []
    cls = []
    for routes in per_offset:
        key = tuple(sorted(routes.items()))
        if key not in classes:
            classes.append(key)
        cls.append(classes.index(key))
    decl = [_arr(f"{prefix}_RT", "u16", cls)]
    body = [f"const rc = {prefix}_RT[{idx}];"]
    first = True
    for k, key in enumerate(classes):
        if not key:
            continue
        stmts = " ".join(f"@set_color_config({xy}, @get_color({c}), {csl_route(r)});" for c, r in key)
        body.append(f"{'if' if first else 'else if'} (rc == {k}) {{ {stmts} }}")
        first = False
    return decl, body


def _merged(p: SlicePlan, names: Tuple[str, ...], n: int) -> List[Dict[int, Route]]:
    return [merge_routes(*(p.colls[nm].positions[o].routes for nm in names)) for o in range(n)]


def _tile_fields(prm: Dict[str, object]) -> str:
    return ", ".join(f".{k} = {csl_value(v)}" for k, v in prm.items())


def emit_layout(p: SlicePlan) -> str:
    c = p.colls
    W, H, XR, YH = p.W, p.H, p.XR, p.YH
    cell_amc = dict(c["A.mcast"].positions[p.cell_y(0)].cfg)    # every cell is a receiver
    cell_bmc = dict(c["B.mcast"].positions[p.cell_x(0)].cfg)
    assert cell_amc["recv"] and cell_bmc["recv"]
    ard_decl, ard_expr = _cfg_arrays("ARD", c["A.reduce"], "x")
    brd_decl, brd_expr = _cfg_arrays("BRD", c["B.reduce"], "y")
    # memcpy-free cells: no A.mcast route at the heads (A.mcast's color is the heads' streaming H2D color, which
    # memcpy routes there; csl/lib/cellload.csl sets the A.mcast root route at start)
    col_merged = _merged(p, ("A.mcast", "B.reduce"), H + 1)
    if p.mcfree:
        col_merged[YH] = {col: rt for col, rt in col_merged[YH].items() if col != p.load_color}
    col_rt = _route_classes("COL", col_merged, "y", "x, y")
    row_rt = _route_classes("ROW", _merged(p, ("A.reduce", "B.mcast"), p.LW), "x", "x, y")
    norm_rt = _route_classes("NORM", _merged(p, tuple(n for n in ("norm.reduce", "norm.bcast") if n in c), p.LW),
                             "x", "x, YH")
    link_rt = _route_classes("LINK", _merged(p, ("L.down", "L.up"), 2) if (p.split or p.gdn) else [{}, {}],
                             "o", "XR + o, y")
    NA = p.XA - XR + 1 if p.has_attn else 0
    alink_rt = _route_classes("ALINK", _merged(p, ("LA.down", "LA.up"), NA), "o", "XR + o, y") if NA else ([], [])
    rcol_rt = _route_classes("NORMR", _merged(p, ("norm.r",), H + 1) if "norm.r" in c else [{}] * (H + 1),
                             "y", "XR, y")
    hq_per = _merged(p, ("HQ.chain", "HQ.scale"), HEAD_GROUP)
    if getattr(p, "hq_w", None):          # --hq-outer: the west half's groups at HQ_RT[HEAD_GROUP + k]
        hq_per = hq_per + [merge_routes(*(p.hq_w[nm].positions[o].routes for nm in ("HQ.chain", "HQ.scale")))
                           for o in range(HEAD_GROUP)]
    hq_rt = _route_classes("HQ", hq_per, "k", "x, YH")
    if getattr(p, "hq_w", None):          # the west half's offset into HQ_RT, an array (the layout walkers resolve lookups)
        hq_rt[0].append(_arr("HQ_HALF", "u16", [HEAD_GROUP if x < XR else 0 for x in range(p.RX)]))
    eq_rt = _route_classes("EQ", _merged(p, ("EQ.chain", "EQ.scale"), END_GROUP), "k", "XR, y")

    prof = getattr(p, "profile", None)               # (B0, NB) of --profile, else None (production)
    pf = ", .PROF_B0 = PROF_B0, .PROF_NB = PROF_NB" if prof else ""

    def tile_chain(cls_name: str, params: List[Dict[str, object]], prog: str, indent: str, extra: str = "",
                   mp: str = "mp") -> List[str]:
        extra += pf
        out = []
        for k, prm in enumerate(params):
            out.append(f"{indent}{'if' if k == 0 else 'else if'} ({cls_name} == {k}) {{ "
                       f'@set_tile_code(x, y, "../../{prog}", .{{ .memcpy_params = {mp}, .NR = NR, .R = R, .L = L, .P = P, '
                       f"{_tile_fields(prm)}{extra} }}); }}")
        return out

    L_ = [
        f"// GENERATED by gen/mlp.py ({p.tag}) — do not edit; regenerate instead.",
        "//",
        "// Multi-layer MLP region: L blocks of h = bf16(h + bf16(down(silu(gate(n)) * up(n)))),",
        "// n = bf16(RMSNorm(h) * (1 + w_l)), block b on layer b (see gen/mlp.py).",
        f"// Rectangle {p.RW} x {H + 1}; head row YH = {YH}, row-end column XR = {XR}"
        + (f", helper column XH = {p.XH} (split row ends)." if p.split else "."),
        "//   heads    (x != XR, YH)       residual stream h[16j ..), norm weights; A source, B root",
        "//   cells    (x != XR, y != YH)  FP8 tiles of L layers (gate/up/down)",
        "//   row ends (XR, y != YH)       SiLU*up, quantize; A root, B source",
        "//   (XR, YH)                     norm root of the head-row RMSNorm allreduce",
        "//   helpers  (XH, y != YH)       second half of the row end's SiLU*up and quantize (split;",
        "//                                heads and cells skip XH, (XH, YH) is idle)",
        f"// Reductions: {p.reduce}" + (f" (A segment {p.seg_a}, B segment {p.seg_b})" if p.reduce == "tree" else "")
        + f"; norm tree segment {p.seg_n}; {'folded' if p.fold else 'exact'} RMSNorm; P = {p.P} positions",
        f"// Colors ({p.checks['colors_used']} used; scopes {p.scopes}): {p.colors}",
        f"// Checks: {p.checks['routes']} routes, no PE with a color twice; head classes "
        f"{p.checks['classes']['head']}, row-end classes {p.checks['classes']['rowend']}",
        *(["// Memcpy-free cells (gen/mcfree.py): no memcpy module; weights over the fabric from the heads on the",
           f"// load color LC = {p.load_color} (A.mcast's; the heads' streaming H2D color: cslc --params=MEMCPYH2D_DATA_1_ID:"
           f"{p.load_color}); idle memcpy column at x = RW (program width PW = RW + 1)",
           "param MEMCPYH2D_DATA_1_ID: i16;    // the runtime finds the streaming color by this name"]
          if p.mcfree else []),
        "",
        f"const L: u16 = {p.L};      // layers = blocks per run",
        f"const P: u16 = {p.P};      // positions per pass (pipelined)",
        "const NR: u16 = 1;      // launch turns of csl/lib/runctl.csl (gen/wafer.py sets them)",
        "const R: u16 = 0;       // this PE's launch turn",
        "const RG: u16 = 0;      // region index (gen/wafer.py: the region loop variable)",
        f"const STACK_PROBE: u16 = {getattr(p, 'stack_probe', 0)};   // cell stack canary words (0 = off; tests only)",
        *([f"const PROF_B0: u16 = {prof[0]};   // block profile (csl/lib/prof.csl): blocks PROF_B0 ..",
           f"const PROF_NB: u16 = {prof[1]};   // .. PROF_B0 + PROF_NB - 1"] if prof else []),
        f"const W: u16 = {W};",
        f"const H: u16 = {H};",
        f"const XR: u16 = {XR};",
        f"const XH: u16 = {p.XH if (p.split or p.gdn) else 0xFFFF};   // helper / band column (none: out of range)",
        f"const RW: u16 = {p.RW};     // rectangle width",
        f"const RX: u16 = {p.RX};     // loop width",
        f"const PW: u16 = {p.PW};     // program rectangle width (memcpy-free cells: + an idle memcpy column)",
        f"const MEMCPY_CELLS: bool = {'false' if p.mcfree else 'true'};   // false: memcpy-free cells (production)",
        *([f"const LC: color = @get_color({p.load_color});   // memcpy-free cells: load color"] if p.mcfree else []),
        f"const BX0: u16 = {p.XH if p.gdn else 0xFFFF};   // band areas [BX0, BX1): GDN band column + state blocks,",
        f"const BX1: u16 = {p.XH + p.SW if p.gdn else 0xFFFF};   // then (attention layers) the attention band + cache grids",
        f"const XA: u16 = {p.XA if p.has_attn else 0xFFFF};   // attention band column (none: out of range)",
        f"const MLP_ROWS: u16 = {p.mlp_rows};   // row ends with an MLP role (whole 128-groups)",
        f"const SW: u16 = {p.SW};      // non-cell columns right of the row end (helper / band area)",
        f"const YH: u16 = {YH};",
        f"const HEAD_GROUP: u16 = {HEAD_GROUP};",
        f"const END_GROUP: u16 = {END_GROUP};",
        "",
        "// collectives.csl cfg structs of the cells (per-offset arrays, index = x or y) and their",
        "// queue / microthread / task IDs (gen/collectives.py PEResources)",
        f"const CELL_AMC = {csl_struct(cell_amc)};",
        f"const CELL_BMC = {csl_struct(cell_bmc)};",
        *ard_decl, *brd_decl,
        f"const CELL_RES = {csl_struct(p.cell_res)};",
        *([f"const RES_EMB_IDLE = {csl_struct(EMB_IDLE_RES)};   // csl/mlp/idle_holder.csl"] if p.embed_idle else []),
        "// PE classes along the head row (index x) and the row-end column (index y); -1 = corner",
        _arr("HEAD_CLS", "i16", p.head_cls),
        _arr("END_CLS", "i16", p.end_cls),
        "// cell rows on a GDN b/a band row (index y; csl/mlp/cell.csl BA_ROW)",
        _arr("BA_ROWS", "u16", [int(p.gdn and y != YH and p.end_index(y) % BAND_ROWS_GDN == BA_BAND_ROW)
                                for y in range(H + 1)]),
        "// route classes per offset",
        *col_rt[0], *row_rt[0], *norm_rt[0], *rcol_rt[0], *hq_rt[0], *eq_rt[0], *link_rt[0], *alink_rt[0],
        *(MCF.header_lines(p) if p.mcfree else []),
        "",
        *(['const memcpy = @import_module("<memcpy/get_params>", .{ .width = PW, .height = H + 1 });',
           "// the heads' memcpy also has the streaming H2D color (their cells' load stream); no other PE does",
           'const stream_memcpy = @import_module("<memcpy/get_params>", .{ .width = PW, .height = H + 1,',
           "                                                            .MEMCPYH2D_1 = MEMCPYH2D_DATA_1_ID });"]
          if p.mcfree else ['const memcpy = @import_module("<memcpy/get_params>", .{ .width = RW, .height = H + 1 });']),
        "",
        "fn head_index(x: u16) u16 { return if (x < XR) x else x - 1 - SW; }",
        "fn end_index(y: u16) u16 { return if (YH > 0 and y < YH) y else y - 1; }",
        "// hand-off role of the head at x of region rg (csl/lib/handoff.csl): none in a region program;",
        "// gen/wafer.py --handoff replaces this function with its hand-off plan (gen/handoff.py)",
        HO_ROLE_STRUCT,
        HO_ROLE_STUB,
        *([LT_C_STUB] if p.loop_tag else []),
        "",
        "layout {",
        *(["  @comptime_assert(MEMCPYH2D_DATA_1_ID == @as(i16, @get_int(LC)));",
           "  @set_rectangle(PW, H + 1);"] if p.mcfree else ["  @set_rectangle(RW, H + 1);"]),
        "",
        "  // ---------------- tile code ----------------",
        "  for (@range(u16, RX)) |x| {",
        "    if (x < BX0 or x >= BX1) {",
        "    for (@range(u16, H + 1)) |y| {",
        "      const mp = memcpy.get_params(x);",
        *(["      const mph = stream_memcpy.get_params(x);   // heads"] if p.mcfree else []),
        *(["      if (x == XH and y == YH) {",
           '        @set_tile_code(x, y, "../../idle.csl", .{ .memcpy_params = mp });',
           "      } else if (x == XH) {",
           f'        @set_tile_code(x, y, "../../rowhelp.csl", .{{ .memcpy_params = mp, .NR = NR, .R = R, .L = L, .P = P, '
           f"{_tile_fields(p.helper_params)} }});",
           "      } else if (x == XR and y == YH) {"] if p.split else ["      if (x == XR and y == YH) {"]),
        f'        @set_tile_code(x, y, "../../normroot.csl", .{{ .memcpy_params = mp, .NR = NR, .R = R, .L = L, .P = P, '
        f"{_tile_fields(p.corner_params)}{pf}{', .LT_C = lt_in(RG), .LT_F = lt_fwd(RG)' if p.loop_tag else ''} }});",
        "      } else if (y == YH) {",
        "        const hc = HEAD_CLS[x];",
        *tile_chain("hc", p.head_params, "head.csl", "        ", ", .ho = ho_role(RG, x)"
                    + (", .DSR_DIET = true" if p.dsr_diet else "") + (", .DBG = true" if getattr(p, "stress", False) else ""),
                    mp="mph" if p.mcfree else "mp"),
        "      } else if (x == XR) {",
        "        const ec = END_CLS[y];",
        *tile_chain("ec", p.end_params, "rowend.csl", "        ", (f", .CHUNKS = {p.chunks}" if p.chunks > 1 else "")
                    + (", .DSR_DIET = true" if p.dsr_diet else "")),
        "      } else {",
        f"        const a_rd = {ard_expr};   // A.reduce role: offset x along the row",
        f"        const b_rd = {brd_expr};   // B.reduce role: offset y along the column",
        "        @set_tile_code(x, y, \"../../cell.csl\", .{ .memcpy_params = "
        + (".{}" if p.mcfree else "mp") + ", .NR = NR, .R = R, .L = L, .P = P,",
        "          .MEMCPY = MEMCPY_CELLS, .load = " + ("cell_load(RG)" if p.mcfree else "CELL_RES.load") + ",",
        "          .a_mc = CELL_AMC, .a_rd = a_rd, .b_mc = CELL_BMC, .b_rd = b_rd,",
        "          .a_mc_res = CELL_RES.a_mc, .a_rd_res = CELL_RES.a_rd,",
        "          .b_mc_res = CELL_RES.b_mc, .b_rd_res = CELL_RES.b_rd, .arm_task = CELL_RES.arm.id,",
        "          .embed = CELL_RES.embed,",
        "          .STACK_PROBE = STACK_PROBE, .BA_ROW = BA_ROWS[y] == 1" + pf + ",",
        *(["          .DEC_YIELD = true, .dec_task = CELL_RES.dec.id,"] if p.yield_decode else []),
        *(["          " + ", ".join(CELL_FLAGS[k] for k in sorted(getattr(p, "cell_flags", ()))) + ","]
          if getattr(p, "cell_flags", ()) else []),
        *([f"          .CHUNKS = {p.chunks}, .chunk_task = CELL_RES.chunk.id,"] if p.chunks > 1 else []),
        f"          .GDN = {gdn_mask(p.kinds)},",
        f"          .MIX = {sum(1 << l for l, k in enumerate(p.kinds) if k in MIXER_KINDS)}, "
        f".WTOT = {sum(layer_words(k) for k in p.kinds)} }});",
        "      }",
        "    }",
        "    }",
        "  }",
        "",
        *(MCF.idle_column_lines() if p.mcfree else []),
        *(band_tiles(p) if p.gdn else []),
        *(p.ptag.layout_lines() if p.ptag is not None else []),
        "  // ---------------- A.mcast + B.reduce: every cell column (pattern along y) ----------------",
        "  for (@range(u16, RX)) |x| {",
        "    if (x != XR and x != XH and (x < BX0 or x >= BX1)) {",
        "      for (@range(u16, H + 1)) |y| {",
        *[f"        {ln}" for ln in col_rt[1]],
        "      }",
        "    }",
        "  }",
        "  // ---------------- A.reduce + B.mcast: every cell row (pattern along x) ----------------",
        "  for (@range(u16, H + 1)) |y| {",
        "    if (y != YH) {",
        f"      for (@range(u16, {p.LW})) |x| {{",
        *[f"        {ln}" for ln in row_rt[1]],
        "      }",
        *([f"      for (@range(u16, 2)) |o| {{", *[f"        {ln}" for ln in link_rt[1]], "      }"]
          if (p.split or p.gdn) else []),
        *([f"      for (@range(u16, {NA})) |o| {{   // attention link LA: row end -> through the GDN area -> XA",
           *[f"        {ln}" for ln in alink_rt[1]], "      }"] if p.has_attn else []),
        "    }",
        "  }",
        "  // ---------------- head row: norm allreduce (all x) and 128-group chains (heads) ----------------",
        "  for (@range(u16, RX)) |x| {",
        f"    if (x < {p.LW}) {{",
        *[f"      {ln}" for ln in norm_rt[1]],
        "    }",
        "    if (x != XR and x != XH and (x < BX0 or x >= BX1)) {",
        "      const k = head_index(x) % HEAD_GROUP" + (" + HQ_HALF[x];" if getattr(p, "hq_w", None) else ";"),
        *[f"      {ln}" for ln in hq_rt[1]],
        "    }",
        "  }",
        "  // ---------------- row-end column: folded-norm factor (all y) and 128-group chains ----------------",
        "  for (@range(u16, H + 1)) |y| {",
        "    {",
        *[f"      {ln}" for ln in rcol_rt[1]],
        "    }",
        "    if (y != YH and end_index(y) < MLP_ROWS) {",
        "      const k = end_index(y) % END_GROUP;",
        *[f"      {ln}" for ln in eq_rt[1]],
        "    }",
        "  }",
        *(MCF.layout_lines(p) if p.mcfree else []),
        *(MCF.cell_load_asserts() if p.mcfree else []),
        "",
        '  @export_name("x", [*]f32, true);',
        '  @export_name("y", [*]f32, true);',
        '  @export_name("weights", [*]u16, true);',
        '  @export_name("scales", [*]f32, true);',
        '  @export_name("stats", [*]u32, true);',
        '  @export_name("f_init", fn()void);',
        '  @export_name("f_run", fn()void);',
        *(['  @export_name("etab", [*]u32, true);', '  @export_name("erec", [*]u32, true);']
          if p.embed_idle else []),
        *(band_exports(p) if p.gdn else []),
        "}",
    ]
    return "\n".join(L_) + "\n"


def band_tiles(p: SlicePlan) -> List[str]:
    """Band area tiles and their band routes, before any region route that touches the band areas
    (the links): the GDN band area (gen/region_band.py), then the attention area (gen/region_attn.py)."""
    out = p.band.lines("../..", state_prog(p), p.RW, p.H + 1, holder_ntab=p.embed_idle,
                       holder_nrt=EMBED_NRT if p.embed_idle and p.embed_rt else 0) + [""]
    if p.attn is not None:
        out += p.attn.lines("../../../attn", "../../../attn/idle.csl", p.H + 1) + [""]
    return out


def state_prog(p: SlicePlan) -> str:
    """The GDN state PEs' program: the streamed-verify one (state versions, gen/mlp.py --mtp-k) or today's."""
    return "../../../gdn/region_state_ver.csl" if p.band.ver else "../../../gdn/region_state.csl"


def band_exports(p: SlicePlan) -> List[str]:
    """The band programs' host symbols (csl/gdn, csl/attn: every program of a family exports all of
    its family's symbols; names shared by the two families have the same type). Streamed verify adds the conv
    rings (cring) and, without attention layers, the tag source head's ctl."""
    from gen.gdn import SYMBOLS
    syms = dict(SYMBOLS)
    if p.band.ver:                  # right after the GDN family's: a symbol's id (its declaration order) sizes the
        from gen.region_band import REGION_SYMBOLS      # memcpy tables of the PEs that export it, and the v/z PE
        syms.update(REGION_SYMBOLS)                     # (cring) has ~700 B of room
    if p.has_attn:
        from gen.attn import EXPORTS
        from gen.kv_pool import EXPORTS as KV_EXPORTS
        for n, t in EXPORTS + KV_EXPORTS:
            assert syms.setdefault(n, t) == t, f"symbol {n}: {syms[n]} vs {t}"
    if p.band.ver:
        assert syms.setdefault("ctl", "u32") == "u32", "symbol ctl"    # the tag source head's (no attention: here)
    return [f'  @export_name("{n}", [*]{t}, true);' for n, t in syms.items()]


def predicted_cycles(p: SlicePlan, model: CostModel) -> Dict[str, float]:
    """Collective latencies of one block from the cost model (the compute stages are measured)."""
    W, H = p.W, p.H
    f_a = model.centre if p.centre else model.tree
    norm = (0.0, 0.0) if p.fold else (f_a(W + 1, 1, p.seg_n), model.multicast(max(p.XR, W - p.XR), 1))
    out = {"norm.reduce": norm[0], "norm.bcast": norm[1],     # folded: off the critical path
           "A.mcast": model.multicast(max(p.YH, H - p.YH), A_WORDS),
           "A.reduce": f_a(W + 1, A_N, p.seg_a),
           "B.mcast": model.multicast(max(p.XR, W - p.XR), B_WORDS),
           "B.reduce": f_a(H + 1, B_N, p.seg_b)}
    out["sum"] = sum(out.values())
    return out


def write(p: SlicePlan, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(PE_DIR, out_dir)
    text = emit_layout(p).replace('"../../', f'"{rel}/')
    (out_dir / "layout.csl").write_text(text)
    info = p.to_json()
    info["predicted_collective_cycles"] = {"sim": predicted_cycles(p, SIM), "cs3": predicted_cycles(p, CS3)}
    if getattr(p, "band_stress", False):
        info["band_stress"] = True
    if getattr(p, "lean_cache", False):
        info["lean_cache"] = True
    if getattr(p, "cell_flags", ()):
        info["cell_flags"] = list(p.cell_flags)
    if getattr(p, "profile", None):
        info["profile"] = list(p.profile)
    if getattr(p, "stress", False):
        info["stress"] = True
    (out_dir / "plan.json").write_text(json.dumps(info, indent=1) + "\n")
    return out_dir / "layout.csl"


def cslc_params(p: SlicePlan) -> List[str]:
    """cslc flags the layout needs (memcpy-free cells: the heads' streaming H2D color)."""
    return [f"--params=MEMCPYH2D_DATA_1_ID:{p.load_color}"] if p.mcfree else []


def compile_layout(p: SlicePlan, layout: Path, sdk: Path, fabric: Optional[str] = None,
                   channels: int = 1) -> Tuple[int, float]:
    """cslc from the spatial/ root (relative module imports resolve inside the tree).
    fabric: "762,1172" for the CS-3 fabric; default the smallest simulator fabric. channels: memcpy
    I/O channels (simulator builds: more channels = faster uploads; CS-3 runs use 1)."""
    out = layout.parent / "out"
    cmd = [str(sdk / "cslc"), str(layout.relative_to(ROOT)), *cslc_args(p.PW, p.H + 1, channels, fabric or ""), "-o", str(out.relative_to(ROOT))]
    cmd += cslc_params(p)
    t = time.time()
    with open(layout.parent / "compile.log", "w") as f:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--W", type=int, required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--layers", type=int, default=4, help=f"L, blocks per run (<= {MAX_LAYERS})")
    ap.add_argument("--positions", type=int, default=1, help=f"P, positions per pass (<= {MAX_POSITIONS})")
    ap.add_argument("--fold", action="store_true", help="folded RMSNorm (r applied at the row ends)")
    ap.add_argument("--split", action="store_true", help="split each row end over a helper column")
    ap.add_argument("--gdn", help="layer kinds, e.g. gm = GDN mixer then MLP (H = 34 k), gmgmgmam (+ attention: H = 136 k)")
    ap.add_argument("--attn-R", type=int, default=136, help="attention KV pool rows per group (112 .. 136; one page per row)")
    ap.add_argument("--attn-NR", type=int, default=8, help="attention positions per page (even; f16 <= 72, fp8 <= 136 at NL 4)")
    ap.add_argument("--attn-kv", choices=("f16", "fp8"), default="fp8",
                    help="attention KV cache format (gen/kv_pool.py): fp8 (E4M3 + E8M0 per 32 dims, production) or f16 (exact)")
    ap.add_argument("--reduce", choices=["chain", "tree"], default="tree")
    ap.add_argument("--centre", action="store_true", help="head row and row-end column in the middle")
    ap.add_argument("--seg-a", type=int)
    ap.add_argument("--seg-b", type=int)
    ap.add_argument("--profile", help="B0:NB: stamp the stage boundaries of blocks B0 .. B0+NB-1 (tools/block_profile.py)")
    ap.add_argument("--embed-idle", type=int, default=0,
                    help="the GDN band area's idle PEs as embedding holders: tab words each (csl/mlp/idle_holder.csl)")
    ap.add_argument("--head-q-share", action="store_true",
                    help="P = 1: the heads' quantize max chain and scale share a microthread and (middle heads of a group) an "
                         "input queue, rebound causally (csl/mlp/head.csl Q_SHARE): frees one of each per head (plan "
                         "q.iq_free / q.ut_free); off: programs unchanged")
    ap.add_argument("--hq-outer", action="store_true",
                    help="centre plans: the heads' 128-group max chains rooted at the group end away from the centre in both "
                         "halves (the same codes; a folded region with pipelined hand-offs needs it where a group's "
                         "centre-side head has no queue for the merge input, gen/handoff.py MQ)")
    ap.add_argument("--embed-rt", action="store_true",
                    help="the holders' embedding routes from their tabs (D6: route-table words after the records of "
                         "every cell / GDN idle holder; the wafer holds their colors in teardown)")
    ap.add_argument("--embed-cells", type=int, default=0,
                    help="memcpy-free cells: tab words of the embedding holder role per cell (docs/embedding.md §10)")
    ap.add_argument("--pos-tag", action="store_true",
                    help="the position tag without drafts (gen/ptag.py): attention takes positions from it, so a new "
                         "conversation needs no reload (host/session.py)")
    ap.add_argument("--mcfree", action="store_true",
                    help="memcpy-free cells (production; gen/mcfree.py): weights loaded through the heads, no cell readback")
    ap.add_argument("--yield-decode", action="store_true",
                    help="cells decode the next layer's tiles one chunk per task run (docs/dataflow.md §2)")
    ap.add_argument("--chunks", type=int, default=1,
                    help="D1 prototype: the A side (gate/up gemv, A reduce, SiLU*mul) in 2 or 4 row chunks (docs/dataflow.md §3)")
    ap.add_argument("--attn-band-diet", action="store_true",
                    help="attention band k / v rows: the E8M0 quantizer in power-of-two form, same codes (docs/dataflow.md)")
    ap.add_argument("--attn-qkt", action="store_true",
                    help="attention cache PEs: QK over a full chunk's slots, FP8 KV (docs/dataflow.md section 6.3)")
    ap.add_argument("--dsr-diet", action="store_true",
                    help="heads / row ends: vector chains with explicit DSRs, same results (docs/dataflow.md §10)")
    ap.add_argument("--attn-pipe", action="store_true",
                    help="attention softmax PEs round and form p per chunk (exact; docs/dataflow.md §6)")
    ap.add_argument("--loop-tag", action="store_true",
                    help="streamed verify in the closed loop (docs/pipeline.md §7.2): the norm root takes each group's "
                         "tag from the wafer's tag route and sends it to the bands (no host-written ctl); off: unchanged")
    ap.add_argument("--mtp-k", type=int, default=None,
                    help="streamed MTP verify: drafts in flight k (GDN state versions k + 1, conv rings k + 3, positions "
                         "from the routed tag; 0: plain decode on that path; docs/mtp.md §7)")
    ap.add_argument("--cell-nbuf1", action="store_true",
                    help="cells at P >= 2: one partials buffer per side (-320 B; docs/dataflow.md §11); off: unchanged")
    ap.add_argument("--cell-share-tiles", action="store_true",
                    help="cells: the gate/up and down tiles in one buffer (-1,024 B; docs/dataflow.md §11); off: unchanged")
    ap.add_argument("--cell-diet", action="store_true",
                    help="cells at P >= 2: job position / block from the job index (code size; docs/dataflow.md §11); off: unchanged")
    ap.add_argument("--cell-lean-load", action="store_true",
                    help="memcpy-free cells: the load's last step arms the first pass (no arm task, no armed flag) and "
                         "the trailing words of the load's last round land in acc_a (no load_junk word); off: programs "
                         "unchanged (csl/mlp/cell.csl LEAN_LOAD)")
    ap.add_argument("--lean-cache", action="store_true",
                    help="KV cache PEs without per-step timestamps (cache_kv.csl STAMPS = false: ~260 B of SRAM, so P-groups "
                         "fit at full size; tests then have no pool cycle breakdown; docs/dataflow.md §11); off: unchanged")
    ap.add_argument("--band-stress", action="store_true",
                    help="tests (with --mtp-k): run-time delay points in the GDN and attention band programs, the KV "
                         "pool PEs, the row ends' mixer jobs and the tag's source head (tests/test_region_gdn.py --band-stress; docs/dataflow.md §11); "
                         "off: programs unchanged")
    ap.add_argument("--out", help="output dir (default csl/mlp/build/<tag>)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--stress", action="store_true",
                    help="tests: run-time debug delays in the heads (csl/mlp/head.csl DBG; gen/wafer.py --pipeline "
                         "then also gives the corner its token delay); off: programs unchanged")
    ap.add_argument("--fabric", help='fabric dims for --compile, e.g. "762,1172" (CS-3)')
    ap.add_argument("--channels", type=int, default=1, help="memcpy channels for --compile (simulator speed)")
    ap.add_argument("--sdk", default=str(Path.home() / "cerebras/sdk/2.10.1"))
    a = ap.parse_args()
    p = slice_plan(a.W, a.H, len(a.gdn) if a.gdn else a.layers, a.reduce, a.centre, a.seg_a, a.seg_b,
                   P=a.positions, fold=a.fold, split=a.split, gdn=bool(a.gdn), kinds=a.gdn,
                   attn_R=a.attn_R, attn_NR=a.attn_NR, attn_kv=a.attn_kv, mcfree=a.mcfree, embed_cells=a.embed_cells,
                   embed_idle=a.embed_idle, pos_tag=a.pos_tag, yield_decode=a.yield_decode, chunks=a.chunks, attn_pipe=a.attn_pipe,
                   dsr_diet=a.dsr_diet, attn_qkt=a.attn_qkt, attn_band_diet=a.attn_band_diet, embed_rt=a.embed_rt,
                   hq_outer=a.hq_outer, q_share=a.head_q_share,
                   mtp_k=a.mtp_k, loop_tag=a.loop_tag)
    cell_flags = {k for k, on in (("diet", a.cell_diet), ("nbuf1", a.cell_nbuf1), ("share", a.cell_share_tiles),
                                  ("lean", a.cell_lean_load)) if on}
    assert not a.cell_lean_load or a.mcfree, "--cell-lean-load: memcpy-free cells (--mcfree)"
    if cell_flags:                  # cell memory levers at P >= 2 (csl/mlp/cell.csl; off: programs unchanged)
        p.cell_flags = tuple(sorted(cell_flags))
    if a.lean_cache:
        assert p.attn is not None, "--lean-cache: a region with attention layers"
        p.attn.lean_cache()
        p.lean_cache = True
    if a.band_stress:               # tests: delay points in the band, row-end and tag-source programs (off: unchanged)
        assert p.band is not None and p.band.ver, "--band-stress: a GDN region with --mtp-k"
        p.band_stress = True
        p.band.stress()
        if p.attn is not None:
            p.attn.stress()
        for prm in p.end_params:
            prm["DBG"] = True
        for prm in p.head_params:
            prm["TAG_DLY"] = True
    if a.profile:
        assert not a.mcfree, "--profile reads the cells' stamps: a memcpy (debug) build"
        b0, nb = (int(v) for v in a.profile.split(":"))
        assert 0 <= b0 and nb >= 1 and b0 + nb <= p.L and p.P == 1, "profile: blocks of the plan, P = 1"
        p.profile = (b0, nb)
    if a.stress:
        p.stress = True
    out = Path(a.out) if a.out else PE_DIR / "build" / p.tag
    layout = write(p, out.resolve())
    msg = dict(layout=str(layout.relative_to(ROOT)), lines=layout.read_text().count("\n"),
               bytes=layout.stat().st_size, seg_a=p.seg_a, seg_b=p.seg_b, seg_n=p.seg_n, checks=p.checks,
               colors=p.colors, scopes=p.scopes, cslc_params=cslc_params(p),
               predicted=json.loads((layout.parent / "plan.json").read_text())["predicted_collective_cycles"])
    if a.compile:
        rc, dt = compile_layout(p, layout, Path(a.sdk), a.fabric, a.channels)
        msg.update(compiled=rc == 0, compile_s=round(dt, 1))
    print(json.dumps(msg, indent=1))
    return 0 if msg.get("compiled", True) else 1


if __name__ == "__main__":
    sys.exit(main())
