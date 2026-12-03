"""Paged KV-cache pool of one KV group of the attention core: geometry, page map, colors, routes,
queues and the CSL parameters of every PE (WSE-3, SDK 2.10.1). docs/kv-pages.md is the design.

A *page* is one block row of 9 PEs: 8 cache PEs (one 32-dim slice each, csl/attn/cache_kv.csl)
and the softmax PE (csl/attn/softmax_kv.csl) in the middle. It holds NR position slots of the KV
group for each of the NL attention layers of the region. A *strip* is Gy pages stacked in the same 9
columns; a *sub-pool* (SubPool, one page rectangle) is Gx strips side by side (any x, gaps allowed) on
common rows; a pool is a chain of sub-pools joined by vertical corridors (9 lanes, 2 colors):

    x_in   strip 0 (x0[0] ..)      gap   strip 1 (x0[1] ..)       sub-pool 0: pages b = k*Gy + r
           K K K K S K K K K             K K K K S K K K K         (strip k, row r)
    src    K K K K S K K K K   ...       K K K K S K K K K
              | | corridor (other PEs pass the 2 colors)
           K K K K S K K K K   ...                                 sub-pool 1 (parent 0) ...

Page placement is a parameter (a list of SubPool rectangles, nearest first; `within_hops` drops pages
beyond a hop bound); nothing below assumes a particular floorplan. Positions fill the pages in the
hybrid order of PageFill: the near pages (sub-pool 0) breadth-first to a depth d0, then the far pages to
d0, then all pages breadth-first; a decode step sweeps exactly the filled slots (runtime lengths), so the
work per PE is the fullest page's slots whatever NR (the capacity) is, and a sub-pool that t has not
reached takes no part in the step (its parent skips the corridor: contexts below d0 x near pages never
pay the far pools' hops). d0 defaults to the step model's best for 1K-8K positions (best_depth0).

Per decode step (position t, layer l; csl/attn/cache_kv.csl, softmax_kv.csl):
  kv.qx    row multicast along row yq[c] from the source (x_in: the band's v row, or a test feeder)
           of slice c's column packet [q (6x32 f16) | k | v (| scales)]; the receivers are the
           relays: the column-c cache PE of every strip on that row
  kv.q     each relay re-multicasts the packet up and down its strip column (software relay:
           one receive + one send, ~2 x 140 cycles; no 8-color comb needed)
  kv.srow  row reduce of the partial scores S[j][h] of one chunk (<= CH slots, 6*n f32) to the
           softmax PE of the page (root without own data: y = arm 1, then + arm 2)
  kv.p     row multicast of p' (f16, one chunk of 6*n per op) from the softmax PE
  kv.red   column reduce (strip) + row chain along yred (strips) of the softmax PEs' 6 values:
           max first (m), then the sum of the exp (l), csl/lib/reduce_op.csl
  kv.bc    tree multicast from the final red root (strip 0, row yred): m, then r = 1/l
  kv.acc   column reduce (strip) to row yacc[c] + row chain along yacc[c] (strips) of acc[6][32]
  kv.done  the final owner of slice c (strip 0, column c, row yacc[c]) returns o / ob west along
           row yacc[c] to x_in
  kv.cout  corridor out (per sub-pool i >= 1): the parent's relay of slice c -> this sub-pool's strip-0
           relay (which re-sends along its row on kv.qx and down its column on kv.q); m and r from the
           parent's red root to this sub-pool's red root (which re-multicasts on its kv.bc)
  kv.cin   corridor in: this sub-pool's acc total (strip-0 owner -> the parent's owner) and its max / sum
           partials (red root -> the parent's red root), added after the parent's own
Colors come from one gen.collectives.ColorRegistry with scopes, so families on disjoint PE sets
share colors; queues / microthreads / tasks from gen.collectives.PEResources (aliases by role).

    python3 gen/kv_pool.py --Gx 2 --Gy 8 --NR 8 --NL 2 --T0 37 --steps 6 --out csl/attn/build/kv-g2y8
    python3 gen/kv_pool.py --Gx 1 --Gy 8 --sub2 8 --NR 8 --NL 2 --T0 37 --steps 6 --out csl/attn/build/kv-c2
    # writes layout.csl + spec.json (feeder test, tests/test_kv_pages.py)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen import attn as A  # noqa: E402
from gen.collectives import (CS3, MEMCPY_COLORS, SIM, ColorRegistry, PEResources, Region, Route,  # noqa: E402
                             Scope, best_segment, column_multicast, column_reduce, csl_color_configs,
                             csl_struct, merge_routes, row_reduce, verify)

NH, HD = A.NH, A.HD          # 6 query heads per KV group, head_dim 256
NC = 8                       # cache columns (dim slices) per page
D = HD // NC                 # 32 dims per cache PE: one E8M0 scale group
WB = NC + 1                  # page width (8 cache PEs + softmax PE)
XS = NC // 2                 # softmax PE offset inside a page
COLS = tuple(x for x in range(WB) if x != XS)   # page offsets of the cache columns, slice c -> COLS[c]
SRAM = 49152
KV_FORMATS = ("fp8", "f16")
EMIN, EMAX = -15, 7          # E8M0 exponent range: code·2^E is exact in f16 for every E4M3 code
N_TS = 6                     # cache PE timestamps per step (cache_kv.csl TS_*)
N_TSS = 8                    # softmax PE timestamps per step (softmax_kv.csl TSS_*)
N_FTS = 3                    # feeder timestamps per step (kv_feeder.csl FTS_*)
REC_SMX = 3 * NH             # softmax PE record per step: m, l_r, r (f32)
START_DELAY = 6000           # feeder cycles before the first packet (launch skew)
GAP = 4000                   # feeder cycles between a done and the next packet
# exports of the kv family (every kv program exports all of them; the test layout adds gen/attn.EXPORTS
# for the shared idle.csl)
EXPORTS = (("kv", "u32"), ("ctl", "u32"), ("ts", "u32"), ("rec", "u32"), ("pkts", "u32"))


def kv_bytes_per_slot(kv: str, NL: int) -> int:
    """Cache bytes per position slot on one cache PE (NL layers): FP8 codes of K and V + the two
    E8M0 scale bytes, or K and V as f16."""
    return NL * (2 * D + 2 if kv == "fp8" else 4 * D)


def layer_words(kv: str, NR: int) -> int:
    """u16 words of one layer's block on a cache PE: fp8 [kc NR*16 | vc NR*16 | sc NR], f16 [k NR*32 | v NR*32]."""
    return NR * (2 * (D // 2) + 1) if kv == "fp8" else NR * 2 * D


def packet_layout(kv: str) -> Dict[str, int]:
    """u16 offsets of the column packet (test feeder order): q of head h at q0 + h*qstep (D f16),
    then k, v (fp8: D/2 code words each, then one half of scales [E8M0 k | E8M0 v << 8]; f16: D each).
    The scales: E8M0 k in the low byte of half ks, E8M0 v in half vs shifted right by vsh (here one half,
    ks = vs, vsh = 8; gen/region_attn.band_packet: two halves, vsh = 0)."""
    q = NH * D
    if kv == "fp8":
        return {"q0": 0, "qstep": D, "k": q, "v": q + D // 2, "ks": q + D, "vs": q + D, "vsh": 8, "halves": q + D + 2}
    return {"q0": 0, "qstep": D, "k": q, "v": q + D, "ks": 0, "vs": 0, "vsh": 0, "halves": q + 2 * D}


def with_tag(pk: Dict[str, int]) -> Dict[str, int]:
    """The packet layout pk with the position tag appended (streamed verify, docs/mtp.md §7.4): one u32 word
    at u16 offset `tag` after the last half (rounded to a word); the cache PEs take the step's position from it."""
    tag = 2 * -(-pk["halves"] // 2)
    return dict(pk, tag=tag, halves=tag + 2)


class Fixed:
    """A ColorRegistry stand-in that hands out colors already allocated (per name suffix), so that a
    family of LineCollectives on disjoint PE sets (one per column, strip or row) shares them."""

    def __init__(self, **colors: Tuple[int, ...]):
        self.colors = colors

    def alloc(self, name: str, count: int = 1, switchable: bool = False, scope=None) -> Tuple[int, ...]:
        key = name.rsplit(".", 1)[-1] if "." in name else "c"
        got = self.colors.get(key, self.colors.get("c"))
        assert got is not None and len(got) == count, (name, count, self.colors)
        return got


def tree_routes(edges: Dict[Tuple[int, int], List[Tuple[int, int]]], root: Tuple[int, int],
                receivers: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], Route]:
    """Routes of a single-color multicast tree: edges = {pe: [child pe, ...]} between neighbours, root
    injects (rx RAMP), every receiver's router also delivers to its CE (tx RAMP)."""
    def d(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        return {(1, 0): "EAST", (-1, 0): "WEST", (0, 1): "SOUTH", (0, -1): "NORTH"}[(dx, dy)]
    parent = {c: p for p, cs in edges.items() for c in cs}
    rec = set(receivers)
    out = {}
    for pe in set(edges) | set(parent):
        rx = "RAMP" if pe == root else d(pe, parent[pe])
        tx = tuple((["RAMP"] if pe in rec else []) + [d(pe, c) for c in edges.get(pe, [])])
        if tx:
            out[pe] = Route(rx, tx)
    return out


def line_edges(path: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    return {a: [b] for a, b in zip(path, path[1:])}


def hpath(x0: int, x1: int, y: int) -> List[Tuple[int, int]]:
    s = 1 if x1 >= x0 else -1
    return [(x, y) for x in range(x0, x1 + s, s)]


def vpath(x: int, y0: int, y1: int) -> List[Tuple[int, int]]:
    s = 1 if y1 >= y0 else -1
    return [(x, y) for y in range(y0, y1 + s, s)]


@dataclass
class Tree:
    """A multicast tree on one color: routes per PE, the root, the receivers."""
    name: str
    color: int
    n: int
    root: Tuple[int, int]
    receivers: List[Tuple[int, int]]
    routes: Dict[Tuple[int, int], Route] = field(default_factory=dict)

    def cfg(self, pe, var_n: bool = False) -> dict:
        d = {"is_reduce": False, "n": self.n, "send": pe == self.root, "recv": pe in self.receivers, "c": self.color}
        if var_n:
            d["var_n"] = True
        return d


CTL_WORDS = 3            # ctl of a cache / softmax PE: [t0, l0, page word] (KVPool.ctl_word)


class PageFill:
    """Where every position lives: (page, slot) of position t, the filled slots of every page after t.
    ref/kv_pages.py and csl/attn/kv_fill.csl follow the same map.

    Hybrid fill with a depth d0 (slots per page): positions 0 .. A-1 (A = d0 N0) fill the N0 near pages
    (sub-pool 0) breadth-first; A .. B-1 (B = d0 NP) the NF = NP - N0 far pages (the other sub-pools, in
    page order) breadth-first, until every page holds d0; from B on all NP pages breadth-first, slots
    d0 .. NR-1. A context below A never reaches a far page (the far sub-pools and the corridor skip the
    step); past B the fullest page holds ceil((t+1) / NP) slots, as if all pages had been filled at once.
    d0 >= NR is near-first (the near pages full, then the far ones); one sub-pool is plain breadth-first.
    Each page sees two segments (first position, pages, its index, slots): the tier segment (near: 0, N0;
    far: A, NF) of d0 slots and the spread segment (B, NP) of NR - d0 slots."""

    NONE = 0xFFFFFFFF

    def __init__(self, NP: int, NR: int, N0: int, d0: int, window: bool = False):
        assert 0 < N0 <= NP and d0 >= 1
        self.NP, self.NR, self.N0, self.NF = NP, NR, N0, NP - N0
        self.window = window          # one segment that wraps: the last NP NR positions (csl/attn/kv_fill.csl WINDOW)
        assert not window or N0 == NP, "a window: one sub-pool, plain breadth-first"
        self.d0 = min(d0, NR) if self.NF else NR
        self.A, self.B = self.d0 * N0, self.d0 * NP

    def segments(self, b: int) -> List[Tuple[int, int, int, int]]:
        """(first position, pages, index of page b, slots) of page b's two segments (slots 0: unused)."""
        tier = (0, self.N0, b, self.d0) if b < self.N0 else (self.A, self.NF, b - self.N0, self.d0)
        q2 = self.NR - self.d0
        return [tier, (self.B, self.NP, b, q2) if q2 else (self.NONE, 1, 0, 0)]

    def fill(self, t: int) -> List[int]:
        """Filled slots of every page after position t was appended."""
        if self.window and t >= self.NP * self.NR:
            return [self.NR] * self.NP
        out = []
        for b in range(self.NP):
            n = 0
            for first, pages, idx, q in self.segments(b):
                u = t - first
                if q and u >= 0:
                    u = min(u, q * pages - 1)
                    n += u // pages + (u % pages >= idx)
            out.append(n)
        return out

    def where(self, t: int) -> Tuple[int, int]:
        """(page, slot) of position t."""
        if self.window:
            return t % self.NP, (t // self.NP) % self.NR
        assert 0 <= t < self.NP * self.NR
        if t < self.A:
            return t % self.N0, t // self.N0
        if t < self.B:
            return self.N0 + (t - self.A) % self.NF, (t - self.A) // self.NF
        return (t - self.B) % self.NP, self.d0 + (t - self.B) // self.NP

    def pos(self, b: int, j: int) -> int:
        """Position held by slot j of page b."""
        if j >= self.d0:
            return self.B + (j - self.d0) * self.NP + b
        return j * self.N0 + b if b < self.N0 else self.A + j * self.NF + (b - self.N0)

    def positions_of(self, b: int) -> List[int]:
        return [self.pos(b, j) for j in range(self.NR)]

    def positions(self) -> List[List[int]]:
        """[page][slot] position held by every page's slots (NP x NR)."""
        return [self.positions_of(b) for b in range(self.NP)]

    def positions_at(self, t: int) -> List[List[int]]:
        """[page][slot] position each slot holds after position t (a window: the latest one <= t of that slot;
        a slot not yet written: its first position, > t)."""
        cw = self.NP * self.NR
        out = []
        for b in range(self.NP):
            row = []
            for j in range(self.NR):
                p = self.pos(b, j)
                if self.window and t >= p:
                    p += (t - p) // cw * cw
                row.append(p)
            out.append(row)
        return out


class SubPool:
    """One rectangle of pages: Gx strips (first columns x0, >= 9 apart) on the rows y0 .. y0+Gy-1, with
    its special rows yq[c] (packet relay row of slice c), yacc[c] (acc root row of slice c, != yq[c]) and
    yred (softmax reduce root row); defaults yq[c] = y0 + c, yacc[c] = yq[c+1 mod 8], yred = y0 + Gy//2.
    parent: the sub-pool its corridor leads to (None for sub-pool 0, which the source feeds). A corridor
    is vertical: the strip 0 of a sub-pool and of its parent share their columns."""

    def __init__(self, x0: Sequence[int], y0: int, Gy: int, yq=None, yacc=None, yred=None, parent=None, k0: int = 0):
        self.x0, self.y0, self.Gy, self.parent, self.k0 = tuple(x0), y0, Gy, parent, k0
        self.Gx = len(self.x0)
        assert 0 <= k0 < self.Gx, "the root strip is one of the strips"
        assert all(b - a >= WB for a, b in zip(self.x0, self.x0[1:])), "strips overlap"
        assert Gy >= NC, "8 distinct relay rows and 8 distinct output rows per sub-pool"
        self.yq = tuple(yq) if yq is not None else tuple(y0 + c for c in range(NC))
        self.yacc = tuple(yacc) if yacc is not None else tuple(self.yq[(c + 1) % NC] for c in range(NC))
        self.yred = y0 + Gy // 2 if yred is None else yred
        rows = range(y0, y0 + Gy)
        assert len(set(self.yq)) == NC and len(set(self.yacc)) == NC and all(y in rows for y in self.yq + self.yacc)
        assert all(self.yq[c] != self.yacc[c] for c in range(NC)), "a relay is never its slice's owner"
        assert self.yred in rows

    @property
    def x_end(self) -> int:
        return self.x0[-1] + WB - 1

    @property
    def xr(self) -> int:
        """First column of the root strip (the corridor's or the source's side)."""
        return self.x0[self.k0]

    @property
    def mid(self) -> bool:
        """Strips on both sides of the root strip: the row chains run over the other strips to the east end,
        whose owner then sends the total to the root strip (the fin link)."""
        return 0 < self.k0 < self.Gx - 1

    @property
    def pages(self) -> int:
        return self.Gx * self.Gy

    def rects(self) -> List[Region]:
        return [Region(x, self.y0, WB, self.Gy) for x in self.x0]

    def spec(self) -> dict:
        return dict(x0=list(self.x0), y0=self.y0, Gy=self.Gy, yq=list(self.yq), yacc=list(self.yacc), yred=self.yred,
                    parent=self.parent, k0=self.k0)


def within_hops(subs: Sequence[SubPool], anchor: Tuple[int, int], max_hops: int = 450) -> List[SubPool]:
    """The sub-pools (nearest first) cut to the strips whose farthest page is within max_hops (Manhattan, as
    gen/floorplan.distance) of the band anchor (x, y); a sub-pool left with no strip, or whose parent was
    dropped, is dropped. Parents are renumbered."""
    ax, ay = anchor
    keep, out = {}, []
    for i, sp in enumerate(subs):
        far_y = max(abs(sp.y0 - ay), abs(sp.y0 + sp.Gy - 1 - ay))
        x0 = [x for x in sp.x0 if max(abs(x - ax), abs(x + WB - 1 - ax)) + far_y <= max_hops]
        if sp.xr not in x0 or (sp.parent is not None and sp.parent not in keep):
            continue
        keep[i] = len(out)
        out.append(SubPool(x0, sp.y0, sp.Gy, sp.yq, sp.yacc, sp.yred, None if sp.parent is None else keep[sp.parent],
                           k0=x0.index(sp.xr)))
    return out


def _free_iq(used, need: bool, pe) -> int:
    """An input queue (2..7) that a PE's other roles leave free, for its corridor link receive."""
    free = [q for q in PEResources.QUEUES if q not in used]
    if need and not free:
        raise RuntimeError(f"PE {pe}: no input queue left for the corridor link")
    return free[0] if free else PEResources.QUEUES[0]


def _unicast(name, color, n, path) -> Tree:
    t = Tree(name, color, n, path[0], [path[-1]])
    t.routes = tree_routes(line_edges(path), path[0], t.receivers)
    return t


def _link_cfg(n, send: bool, color: int) -> dict:
    """reduce cfg of one end of a corridor link (csl/lib/collectives.csl, reduce_op.csl): the child's
    root sends its total (out), the parent's root adds it (fwd)."""
    return {"is_reduce": True, "n": n, "acc": False, "c_acc": 0, "fwd": not send, "c_fwd": 0 if send else color,
            "out": send, "c_out": color if send else 0}


NO_RED = lambda n: {"is_reduce": True, "n": n, "acc": False, "c_acc": 0, "fwd": False, "c_fwd": 0, "out": False,  # noqa: E731
                    "c_out": 0}
NO_MC = lambda n, c: {"is_reduce": False, "n": n, "send": False, "recv": False, "c": c}  # noqa: E731


class KVPool:
    """The cache pool of one KV group: sub-pools (page rectangles, SubPool) joined by corridors.

    subs[0] is fed by the source column x_in (the band's v rows, or test feeders) west of its strip 0 and
    holds the final roots (red, acc owners, outputs). subs[i] (i >= 1) hangs off subs[parent] through a
    vertical corridor of 9 lanes (its strip 0's columns): per slice lane the packet goes out (relay to
    relay) and the sub-pool's acc total comes in (owner to owner); the softmax lane carries m and r out and
    the max / sum partials in. Two colors per corridor (out, in). Pages are numbered sub-pool by sub-pool
    (b = base + k*Gy + r); position t lives where PageFill puts it (KVPool.where).
    NR slots per page and layer, NL layers, kv 'fp8' or 'f16', CH slots per chunk. mode 'launch' (tests:
    f_run reads ctl and runs `steps` steps) or 'pass' (region run control)."""

    def __init__(self, subs: Sequence[SubPool], NR: int, NL: int = 1, kv: str = "fp8", CH: int = 16,
                 steps: int = 4, T0: int = 0, x_in: Optional[int] = None, col_dims=None, mode: str = "launch",
                 oret: str = "o_ob", reserved: Sequence[int] = (), seg_acc="auto", seg_red="auto",
                 pk: Optional[dict] = None, psteps: int = 2, depth0="auto", reserved_in=(), smx_pipe: bool = False,
                 qkt: bool = False, pg: int = 1, window: bool = False):
        assert kv in KV_FORMATS and mode in ("launch", "pass") and oret in ("ob", "o_ob")
        self.subs = list(subs)
        assert self.subs[0].parent is None and all(0 <= s.parent < i for i, s in enumerate(self.subs) if i)
        self.children = {i: [j for j, s in enumerate(self.subs) if s.parent == i] for i in range(len(self.subs))}
        assert all(len(c) <= 1 for c in self.children.values()), "one corridor child per sub-pool"
        assert self.subs[0].k0 == 0, "sub-pool 0's root strip is the one next to the source column"
        for i, s in enumerate(self.subs[1:], 1):
            assert s.xr == self.subs[s.parent].xr, "a corridor is vertical: the root strips of child and parent aligned"
            assert not (s.mid and self.children[i]), "a sub-pool with strips on both sides of its root has no child"
        self.NR, self.NL, self.kv = NR, NL, kv
        self.CH = 1 << (min(CH, NR).bit_length() - 1)          # a power of two <= min(CH, NR)
        self.base = [sum(s.pages for s in self.subs[:i]) for i in range(len(self.subs))]
        self.NP = sum(s.pages for s in self.subs)
        self.steps, self.T0, self.mode, self.oret, self.psteps = steps, T0, mode, oret, min(psteps, steps)
        assert NR % 2 == 0, "NR even (32-bit uploads)"
        s0 = self.subs[0]
        self.x_in = s0.x0[0] - 1 if x_in is None else x_in
        assert self.x_in < s0.x0[0]
        self.col_dims = col_dims or {c: list(range(c * D, (c + 1) * D)) for c in range(NC)}
        self.pk = dict(pk or packet_layout(kv))
        self.QW = -(-self.pk["halves"] // 2)
        self.tag = "tag" in self.pk          # streamed verify: positions from the packet (csl/attn/cache_kv.csl TAG)
        self.smx_pipe = smx_pipe             # softmax PE: rounding and p per chunk (csl/attn/softmax_kv.csl PIPE)
        self.qkt = qkt                       # QK over a full chunk's slots (cache_kv.csl / softmax_kv.csl QKT)
        self.pg = pg                         # P-groups: positions per pass, steps (layer, position inner); TAG only
        self.stamps = True                   # cache PE per-step timestamps (False: --lean-cache, ~260 B of SRAM)
        self.dbg = False                     # tests (--band-stress): run-time delay points in the cache and softmax
                                             # PEs (cache_kv.csl / softmax_kv.csl DBG; pkts holds the delays)
        assert pg == 1 or self.tag, "P-groups: positions from the packet's tag (with_tag)"
        assert not qkt or (kv == "fp8" and self.CH == 16), "--qkt: FP8 KV, chunks of 16"  # noqa: E501
        self.capacity = self.NP * NR
        self.window = window          # the last NP NR positions (kv_fill.csl WINDOW): one sub-pool, no capacity limit
        assert not window or (len(self.subs) == 1 and pg == 1), "a window: one sub-pool, P = 1"
        assert window or T0 + -(-steps // NL) <= self.capacity, "cache capacity"
        self.pf = PageFill(self.NP, NR, self.subs[0].pages, NR if depth0 == "auto" else int(depth0), window)
        self.reg = ColorRegistry(reserved=tuple(MEMCPY_COLORS) + tuple(reserved))
        for name, cols, scope in reserved_in:             # colors other routes use on some PEs only
            self.reg.hold(name, cols, scope)
        self._colors(seg_acc, seg_red)
        self._resources()
        if depth0 == "auto" and not window:                   # the step model's best depth (needs the routes)
            self.pf = PageFill(self.NP, NR, self.subs[0].pages, best_depth0(self))

    # ---------------------------------------------------------------- geometry
    def page_of(self, i: int, k: int, r: int) -> int:
        return self.base[i] + k * self.subs[i].Gy + r

    def locate(self, b: int) -> Tuple[int, int, int]:
        """(sub-pool, strip, row offset) of page b."""
        for i in range(len(self.subs) - 1, -1, -1):
            if b >= self.base[i]:
                k, r = divmod(b - self.base[i], self.subs[i].Gy)
                return i, k, r
        raise ValueError(b)

    def blocks(self):
        """(sub-pool i, strip k, row offset r, x of the page's first column, y, page) of every page."""
        for i, s in enumerate(self.subs):
            for k, x0 in enumerate(s.x0):
                for r in range(s.Gy):
                    yield i, k, r, x0, s.y0 + r, self.page_of(i, k, r)

    @property
    def depth0(self) -> int:
        return self.pf.d0

    def first_pos(self, i: int) -> int:
        """First position of sub-pool i: it takes part in the steps of positions >= first_pos(i)."""
        return min(self.pf.pos(self.base[i] + b, 0) for b in range(self.subs[i].pages))

    def fill(self, t: int) -> List[int]:
        """Filled slots of every page after position t was appended (PageFill)."""
        return self.pf.fill(t)

    def where(self, t: int) -> Tuple[int, int]:
        """(page, slot) of position t."""
        return self.pf.where(t)

    # ---------------------------------------------------------------- colors and routes
    def _colors(self, seg_acc, seg_red):
        reg, subs = self.reg, self.subs
        rects = [r for s in subs for r in s.rects()]
        grid = Scope("kv.grid", tuple(rects))
        cache_cols = Scope("kv.cache", tuple(Region(x + c, s.y0, 1, s.Gy) for s in subs for x in s.x0 for c in COLS))
        smx_cols = Scope("kv.smx", tuple(Region(x + XS, s.y0, 1, s.Gy) for s in subs for x in s.x0))

        def row_span(x0, x1, y):
            return Region(min(x0, x1), y, abs(x1 - x0) + 1, 1)
        qx_start = lambda i, c: self.x_in if i == 0 else subs[i].x0[0] + COLS[c]           # noqa: E731  (west end)
        qx_rows = Scope("kv.qx", tuple(row_span(qx_start(i, c), s.x_end, s.yq[c]) for i, s in enumerate(subs)
                                       for c in range(NC)))
        acc_rows = Scope("kv.accx", tuple(row_span(s.x0[0] + COLS[c], s.x_end, s.yacc[c]) for s in subs if s.Gx > 1
                                          for c in range(NC)) or (Region(0, 0, 1, 1),))
        red_rows = Scope("kv.redx", tuple(row_span(s.x0[0] + XS, s.x_end, s.yred) for s in subs if s.Gx > 1)
                         or (Region(0, 0, 1, 1),))
        done_rows = Scope("kv.done", tuple(row_span(self.x_in, s0x + COLS[c], subs[0].yacc[c])
                                           for c in range(NC) for s0x in (subs[0].x0[0],)))
        bc_scope = Scope("kv.bc", tuple(row_span(s.x0[0] + XS, s.x_end, s.yred) for s in subs) + smx_cols.rects)
        self.scopes = dict(grid=grid, cache=cache_cols, smx=smx_cols, qx=qx_rows, accx=acc_rows, redx=red_rows,
                           done=done_rows, bc=bc_scope)
        self.c_srow = reg.alloc("kv.srow", 2, scope=grid)
        (self.c_p,) = reg.alloc("kv.p", 1, scope=grid)
        (self.c_qx,) = reg.alloc("kv.qx", 1, scope=qx_rows)
        (self.c_q,) = reg.alloc("kv.q", 1, scope=cache_cols)
        n_acc = NH * D
        L = max(max(y - s.y0, s.y0 + s.Gy - 1 - y) for s in subs for y in s.yacc) + 1
        self.seg_acc = best_segment(L, n_acc) if seg_acc == "auto" else seg_acc
        tree_acc = bool(self.seg_acc) and self.seg_acc < L
        acc_seg = reg.alloc("kv.acc.seg", 2, scope=cache_cols)
        # the trees' lead colors only where a column is longer than a segment (a short far band's column is a chain)
        tall = lambda seg: [s for s in subs if seg and s.Gy > seg]        # noqa: E731
        acc_lead = reg.alloc("kv.acc.lead", 2, scope=Scope("kv.acc.tall", tuple(
            Region(x + c, s.y0, 1, s.Gy) for s in tall(self.seg_acc) for x in s.x0 for c in COLS))) if tree_acc else ()
        any_x = any(s.Gx > 1 for s in subs)
        accx = reg.alloc("kv.accx.seg", 2, scope=acc_rows) if any_x else ()
        Lr = max(max(s.yred - s.y0, s.y0 + s.Gy - 1 - s.yred) for s in subs) + 1
        self.seg_red = best_segment(Lr, NH) if seg_red == "auto" else seg_red
        tree_red = bool(self.seg_red) and self.seg_red < Lr
        red_seg = reg.alloc("kv.red.seg", 2, scope=smx_cols)
        red_lead = reg.alloc("kv.red.lead", 2, scope=Scope("kv.red.tall", tuple(
            Region(x + XS, s.y0, 1, s.Gy) for s in tall(self.seg_red) for x in s.x0))) if tree_red else ()
        redx = reg.alloc("kv.redx.seg", 2, scope=red_rows) if any_x else ()
        (self.c_bc,) = reg.alloc("kv.bc", 1, scope=bc_scope)
        (self.c_done,) = reg.alloc("kv.done", 1, scope=done_rows)
        # fin links (sub-pools with strips on both sides of the root strip): the acc rows' and the softmax row's
        # (yred is one of the yacc rows: two colors)
        fin_rows = tuple(row_span(s.x0[-1] + COLS[c], s.xr + COLS[c], s.yacc[c]) for s in subs if s.mid for c in range(NC))
        fins_rows = tuple(row_span(s.x0[-1] + XS, s.xr + XS, s.yred) for s in subs if s.mid)
        self.c_fin = reg.alloc("kv.fin", 1, scope=Scope("kv.fin", fin_rows))[0] if fin_rows else None
        self.c_fins = reg.alloc("kv.fins", 1, scope=Scope("kv.fins", fins_rows))[0] if fins_rows else None

        # row patterns (the same for every page): positions by offset inside the page
        g0 = Region(0, 0, WB, 1)
        self.srow = row_reduce(g0, Fixed(seg=self.c_srow), NH * self.CH, None, "kv.srow", root=XS, root_owns=False)
        self.p_mc = _row_multicast(g0, self.c_p, 3 * self.CH, XS)
        for coll in (self.srow, self.p_mc):
            for pp in coll.positions:
                pp.cfg["var_n"] = True
        fx = Fixed(seg=acc_seg, lead=acc_lead) if tree_acc else Fixed(seg=acc_seg)
        fr = Fixed(seg=red_seg, lead=red_lead) if tree_red else Fixed(seg=red_seg)
        self.q_col, self.acc_col, self.red_col, self.acc_x, self.red_x, self.qx, self.bc = [], [], [], [], [], [], []
        for i, s in enumerate(subs):
            col = lambda c: Region(0, s.y0, 1, s.Gy)        # noqa: E731  (column pattern; x is irrelevant)
            self.q_col.append({c: column_multicast(col(c), Fixed(c=(self.c_q,)), self.QW, "kv.q", root=s.yq[c] - s.y0)
                               for c in range(NC)})
            self.acc_col.append({c: column_reduce(col(c), fx, n_acc, self.seg_acc if tree_acc else None, "kv.acc",
                                                  root=s.yacc[c] - s.y0) for c in range(NC)})
            self.red_col.append(column_reduce(col(0), fr, NH, self.seg_red if tree_red else None, "kv.red",
                                              root=s.yred - s.y0))
            ax, rx = {}, None
            if s.Gx > 1:
                # chain members: every strip (root = the root strip k0 at one end), or, with strips on both sides of
                # the root strip, the others with the root at the east end (the root strip passes it through)
                members = [k for k in range(s.Gx) if not (s.mid and k == s.k0)]
                kr = s.Gx - 1 if s.mid else s.k0
                for c in range(NC):
                    xa = s.x0[0] + COLS[c]
                    parts = [s.x0[k] + COLS[c] - xa for k in members]
                    ax[c] = row_reduce(Region(xa, s.yacc[c], s.x0[-1] - s.x0[0] + 1, 1), Fixed(seg=accx), n_acc, None,
                                       "kv.accx", root=s.x0[kr] - s.x0[0],
                                       skip=[o for o in range(s.x0[-1] - s.x0[0] + 1) if o not in parts])
                xr = s.x0[0] + XS
                parts = [s.x0[k] + XS - xr for k in members]
                rx = row_reduce(Region(xr, s.yred, s.x0[-1] - s.x0[0] + 1, 1), Fixed(seg=redx), NH, None, "kv.redx",
                                root=s.x0[kr] - s.x0[0], skip=[o for o in range(s.x0[-1] - s.x0[0] + 1) if o not in parts])
            self.acc_x.append(ax)
            self.red_x.append(rx)
            qx = {}
            for c in range(NC):
                relays = [(x + COLS[c], s.yq[c]) for x in s.x0]
                root = (self.x_in, s.yq[c]) if i == 0 else relays[s.k0]
                recv = relays if i == 0 else [pe for pe in relays if pe != root]
                if recv:
                    t = Tree(f"kv.qx.{i}.{c}", self.c_qx, self.QW, root, recv)
                    edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
                    for end in {relays[0][0], relays[-1][0]} - {root[0]}:
                        for a, b in line_edges(hpath(root[0], end, s.yq[c])).items():
                            edges.setdefault(a, []).extend(b)
                    t.routes = tree_routes(edges, root, recv)
                    qx[c] = t
            self.qx.append(qx)
            root = (s.xr + XS, s.yred)
            edges = {}
            for end in {s.x0[0] + XS, s.x0[-1] + XS} - {root[0]}:
                spine = hpath(root[0], end, s.yred)
                for a, b in zip(spine, spine[1:]):
                    edges.setdefault(a, []).append(b)
            for x in s.x0:
                for part in (vpath(x + XS, s.yred, s.y0), vpath(x + XS, s.yred, s.y0 + s.Gy - 1)):
                    for a, b in zip(part, part[1:]):
                        edges.setdefault(a, []).append(b)
            smx = [(x + XS, y) for x in s.x0 for y in range(s.y0, s.y0 + s.Gy)]
            t = Tree(f"kv.bc.{i}", self.c_bc, NH, root, [pe for pe in smx if pe != root])
            t.routes = tree_routes(edges, root, t.receivers)
            self.bc.append(t)
        nd = 2 * NH * D if self.oret == "o_ob" else NH * D
        self.done = {c: _unicast(f"kv.done.{c}", self.c_done, nd, hpath(subs[0].x0[0] + COLS[c], self.x_in, subs[0].yacc[c]))
                     for c in range(NC)}
        # fin links of sub-pools with strips on both sides of the root strip: the chain root (east end) -> root strip
        self.fin: Dict[int, dict] = {}
        for i, s in enumerate(subs):
            if s.mid:
                self.fin[i] = dict(acc={c: _unicast(f"kv.fin.{i}.{c}", self.c_fin, n_acc,
                                                    hpath(s.x0[-1] + COLS[c], s.xr + COLS[c], s.yacc[c])) for c in range(NC)},
                                   red=_unicast(f"kv.fins.{i}", self.c_fins, NH, hpath(s.x0[-1] + XS, s.xr + XS, s.yred)))
        # corridors: lanes of the root strip's columns between a sub-pool and its parent
        self.corr: Dict[int, dict] = {}
        for i, s in enumerate(subs[1:], 1):
            p = subs[s.parent]
            x = s.xr
            lanes = [(x + COLS[c], p.yq[c], s.yq[c], s.yacc[c], p.yacc[c]) for c in range(NC)]
            lanes.append((x + XS, p.yred, s.yred, s.yred, p.yred))
            out_scope = Scope(f"kv.cout.{i}", tuple(Region(lx, min(a, b), 1, abs(a - b) + 1) for lx, a, b, _, _ in lanes))
            in_scope = Scope(f"kv.cin.{i}", tuple(Region(lx, min(a, b), 1, abs(a - b) + 1) for lx, _, _, a, b in lanes))
            (c_out,) = reg.alloc(f"kv.cout.{i}", 1, scope=out_scope)
            (c_in,) = reg.alloc(f"kv.cin.{i}", 1, scope=in_scope)
            out = {c: _unicast(f"kv.cout.{i}.{c}", c_out, self.QW, vpath(lx, a, b)) for c, (lx, a, b, _, _) in enumerate(lanes[:NC])}
            inn = {c: _unicast(f"kv.cin.{i}.{c}", c_in, n_acc, vpath(lx, a, b)) for c, (lx, _, _, a, b) in enumerate(lanes[:NC])}
            lx, a, b, a2, b2 = lanes[NC]
            self.corr[i] = dict(c_out=c_out, c_in=c_in, out=out, inn=inn, out_s=_unicast(f"kv.cout.{i}.s", c_out, NH, vpath(lx, a, b)),
                                in_s=_unicast(f"kv.cin.{i}.s", c_in, NH, vpath(lx, a2, b2)))
        self.checks = {"srow": verify(self.srow), "p": verify(self.p_mc)}
        for i in range(len(subs)):
            self.checks[f"red_col.{i}"] = verify(self.red_col[i])
            for c in range(NC):
                self.checks[f"q.{i}.{c}"] = verify(self.q_col[i][c])
                self.checks[f"acc.{i}.{c}"] = verify(self.acc_col[i][c])
                if self.acc_x[i]:
                    self.checks[f"accx.{i}.{c}"] = verify(self.acc_x[i][c])
            if self.red_x[i]:
                self.checks[f"red_x.{i}"] = verify(self.red_x[i])

    def routes(self) -> Dict[Tuple[int, int], Dict[int, Route]]:
        """Every route of the pool (incl. the pass-through PEs of rows, corridors and the source column)."""
        out: Dict[Tuple[int, int], List[Dict[int, Route]]] = {}

        def add(pe, rts):
            if rts:
                out.setdefault(pe, []).append(rts)
        for i, k, r, x0, y, b in self.blocks():
            for o in range(WB):
                pe = (x0 + o, y)
                add(pe, self.srow.positions[o].routes)
                add(pe, self.p_mc.positions[o].routes)
                if o == XS:
                    add(pe, self.red_col[i].positions[r].routes)
                else:
                    c = COLS.index(o)
                    add(pe, self.q_col[i][c].positions[r].routes)
                    add(pe, self.acc_col[i][c].positions[r].routes)
        for i, s in enumerate(self.subs):
            for c, coll in self.acc_x[i].items():
                for o, p in enumerate(coll.positions):
                    add((coll.region.x0 + o, coll.region.y0), p.routes)
            if self.red_x[i]:
                for o, p in enumerate(self.red_x[i].positions):
                    add((self.red_x[i].region.x0 + o, s.yred), p.routes)
        trees = [t for d in self.qx for t in d.values()] + self.bc + list(self.done.values())
        for cd in self.corr.values():
            trees += list(cd["out"].values()) + list(cd["inn"].values()) + [cd["out_s"], cd["in_s"]]
        for fd in self.fin.values():
            trees += list(fd["acc"].values()) + [fd["red"]]
        for t in trees:
            for pe, r in t.routes.items():
                add(pe, {t.color: r})
        return {pe: merge_routes(*r) for pe, r in out.items()}

    # ---------------------------------------------------------------- queues, microthreads, tasks
    def _resources(self):
        c = PEResources()          # cache PE family: aliases where roles never meet on one PE
        self.c_q_res = {"iq": c.iq("q.in"), "ut": c.ut("q"), "done": c.task("q.done")}   # qx, q or corridor
        self.c_qs_res = {"oq": c.oq("qs.out"), "ut": c.ut("qs"), "done": c.task("qs.done")}   # relay: column send
        self.c_qf_res = {"oq": c.oq("qf.out"), "ut": c.ut("qf"), "done": c.task("qf.done")}   # relay: row / corridor send
        self.c_srow_res = {"iq_fwd": c.iq("srow.fwd"), "oq": c.oq("srow.out"), "ut": c.ut("srow"), "done": c.task("srow.done")}
        self.c_p_res = {"iq": c.iq("p.in"), "ut": c.ut("p"), "done": c.task("p.done")}
        self.c_acc_res = {"iq_acc": c.iq("acc.acc"), "iq_fwd": c.iq("acc.fwd"), "oq": c.oq("acc.out"),
                          "ut": c.ut("acc"), "done": c.task("acc.done"), "step": c.task("acc.step")}
        # the strip owners' chain and the corridor links: one after another, on acc's ut and oq
        self.c_accx_res = {"iq_fwd": c.iq("accx.fwd"), "oq": self.c_acc_res["oq"], "ut": self.c_acc_res["ut"],
                           "done": c.task("accx.done")}
        # corridor links (from the child sub-pool / to the parent): the input queue is picked per PE among
        # the ones its other roles leave free (cache_fields)
        self.c_accd_res = {"iq_fwd": -1, "oq": self.c_acc_res["oq"], "ut": self.c_acc_res["ut"], "done": c.task("accd.done")}
        self.c_accu_res = {"iq_fwd": -1, "oq": self.c_acc_res["oq"], "ut": self.c_acc_res["ut"], "done": c.task("accu.done")}
        # final owner output: never on a relay (yq[c] != yacc[c]), so it reuses the relay send's oq/ut
        self.c_done_res = {"oq": self.c_qs_res["oq"], "ut": self.c_qs_res["ut"], "done": c.task("done.done")}
        self.cres = c
        s = PEResources()          # softmax PE family
        self.s_srow_res = {"iq_acc": s.iq("srow.acc"), "iq_fwd": s.iq("srow.fwd"), "ut": s.ut("srow"),
                           "done": s.task("srow.done"), "step": s.task("srow.step")}
        self.s_p_res = {"oq": s.oq("p.out"), "ut": s.ut("p"), "done": s.task("p.done")}
        self.s_red_res = {"iq_acc": s.iq("red.acc"), "iq_fwd": s.iq("red.fwd"), "oq": s.oq("red.out"),
                          "ut": s.ut("red"), "done": s.task("red.done"), "step": s.task("red.step")}
        self.s_redx_res = {"iq_fwd": s.iq("redx.fwd"), "oq": self.s_red_res["oq"], "ut": self.s_red_res["ut"],
                           "done": s.task("redx.done")}
        self.s_redd_res = {"iq_fwd": -1, "oq": self.s_red_res["oq"], "ut": self.s_red_res["ut"], "done": s.task("redd.done")}
        self.s_redu_res = {"iq_fwd": -1, "oq": self.s_red_res["oq"], "ut": self.s_red_res["ut"], "done": s.task("redu.done")}
        # m / r: the local tree (bc: the sub-pool root sends, the others receive) and the corridors (the
        # sub-root of a child sub-pool receives them on mi (it never receives bc), a parent sends them on mo)
        self.s_bc_res = {"iq": s.iq("bc.in"), "oq": s.oq("bc.out"), "ut": s.ut("bc"), "done": s.task("bc.done")}
        self.s_mi_res = {"iq": self.s_bc_res["iq"], "ut": s.ut("mi"), "done": s.task("mi.done")}
        self.s_mo_res = {"oq": s.oq("mo.out"), "ut": s.ut("mo"), "done": s.task("mo.done")}
        self.sres = s
        f = PEResources()          # test feeder / sink
        self.f_qx_res = {"oq": f.oq("qx.out"), "ut": f.ut("qx"), "done": f.task("qx.done")}
        self.f_done_res = {"iq": f.iq("done.in"), "ut": f.ut("done"), "done": f.task("done.done")}
        self.fres = f

    # ---------------------------------------------------------------- CSL parameters
    def dims(self) -> dict:
        return dict(NH=NH, D=D, NR=self.NR, NL=self.NL, NP=self.NP, CH=self.CH, CH_LOG2=self.CH.bit_length() - 1,
                    STEPS=self.steps, T0=self.T0, QW=self.QW, FP8=self.kv == "fp8", LAUNCH=self.mode == "launch", N_TS=N_TS)

    def fill_role(self, i, k, r) -> dict:
        """csl/attn/kv_fill.csl parameters of a page: its two PageFill segments (first position, pages, slots),
        the first position of its sub-pool and of the sub-pool's corridor child. All of them are the same on
        every page of a sub-pool; the page's own indices in the segments are run-time data (ctl_word)."""
        child = self.children[i][0] if self.children[i] else None
        (s1, n1, _, q1), (s2, n2, _, q2) = self.pf.segments(self.page_of(i, k, r))
        return dict(s1=s1, n1=n1, q1=q1, s2=s2, n2=n2, q2=q2, first=self.first_pos(i),
                    child_p=self.first_pos(child) if child is not None else PageFill.NONE)

    def ctl_word(self, b: int) -> int:
        """Word 2 of ctl on page b's 9 PEs (csl/attn/kv_fill.csl set_page): its index in each fill segment,
        L1 | L2 << 16. ctl = [t0, l0, ctl_word(b)] (CTL_WORDS)."""
        (_, _, l1, _), (_, _, l2, _) = self.pf.segments(b)
        assert 0 <= l1 < 1 << 16 and 0 <= l2 < 1 << 16
        return l1 | l2 << 16

    def cache_role(self, i, k, r, c) -> dict:
        s = self.subs[i]
        y = s.y0 + r
        relay, sowner = y == s.yq[c], y == s.yacc[c]
        child = self.children[i][0] if self.children[i] else None
        root = k == s.k0
        return dict(self.fill_role(i, k, r), relay=relay, sowner=sowner, fowner=sowner and i == 0 and root,
                    xchain=sowner and s.Gx > 1 and not (s.mid and root), cdn=sowner and root and child is not None,
                    cup=sowner and root and i > 0,
                    xfr=sowner and root and s.mid, xfs=sowner and s.mid and k == s.Gx - 1,
                    qf=relay and root and ((i > 0 and s.Gx > 1) or child is not None),
                    qf_corr=relay and root and child is not None and not (i > 0 and s.Gx > 1))

    def cache_fields(self, i: int, k: int, r: int, c: int, run: str) -> List[str]:
        s = self.subs[i]
        x, y = s.x0[k] + COLS[c], s.y0 + r
        role = self.cache_role(i, k, r, c)
        child = self.children[i][0] if self.children[i] else None
        if role["relay"]:
            q_cfg = (self.qx[i][c].cfg((x, y)) if (i == 0 or k != s.k0) else self.corr[i]["out"][c].cfg((x, y)))
            qs_cfg = self.q_col[i][c].positions[r].cfg
        else:
            q_cfg, qs_cfg = self.q_col[i][c].positions[r].cfg, NO_MC(self.QW, self.c_q)
        qf_cfg = NO_MC(self.QW, self.c_q)
        if role["qf"]:
            assert not (i > 0 and s.Gx > 1 and child is not None), "a relay sends at most two copies"
            qf_cfg = self.qx[i][c].cfg((x, y)) if (i > 0 and s.Gx > 1) else self.corr[child]["out"][c].cfg((x, y))
        accx_cfg = self.acc_x[i][c].positions[x - self.acc_x[i][c].region.x0].cfg if role["xchain"] else NO_RED(NH * D)
        # links on the accd (in) / accu (out) slots: the child's corridor, the parent's corridor, or the fin link of
        # a sub-pool with strips on both sides of its root strip (xfr: the root strip's owner; xfs: the east end's)
        accd_cfg = (_link_cfg(NH * D, False, self.corr[child]["c_in"]) if role["cdn"] else
                    _link_cfg(NH * D, False, self.c_fin) if role["xfr"] else NO_RED(NH * D))
        accu_cfg = (_link_cfg(NH * D, True, self.corr[i]["c_in"]) if role["cup"] else
                    _link_cfg(NH * D, True, self.c_fin) if role["xfs"] else NO_RED(NH * D))
        acfg = self.acc_col[i][c].positions[r].cfg
        used = {self.c_q_res["iq"], self.c_p_res["iq"]} | ({self.c_srow_res["iq_fwd"]} if self.srow.positions[COLS[c]].cfg["fwd"] else set()) \
            | ({self.c_acc_res["iq_acc"]} if acfg["acc"] else set()) | ({self.c_acc_res["iq_fwd"]} if acfg["fwd"] else set()) \
            | ({self.c_accx_res["iq_fwd"]} if accx_cfg["fwd"] else set())
        accd_res = dict(self.c_accd_res, iq_fwd=_free_iq(used, role["cdn"] or role["xfr"], (x, y)))
        ow = {"split": f"@as(f32, {A.SPLIT!r})", "unscale": f"@as(f32, {2.0 ** -A.PSHIFT!r})"}
        return [f".memcpy_params = memcpy.get_params({x})", run, f".dims = {csl_struct(self.dims())}",
                f".pk = {csl_struct({k_: v for k_, v in self.pk.items() if k_ not in ('halves', 'tag')})}",
                f".role = {csl_struct(role)}", f".ow = {csl_struct(ow)}", f".O_OB = {'true' if self.oret == 'o_ob' else 'false'}",
                f".q = {csl_struct(q_cfg)}", f".q_res = {csl_struct(self.c_q_res)}",
                f".qs = {csl_struct(qs_cfg)}", f".qs_res = {csl_struct(self.c_qs_res)}",
                f".qf = {csl_struct(qf_cfg)}", f".qf_res = {csl_struct(self.c_qf_res)}",
                f".srow = {csl_struct(self.srow.positions[COLS[c]].cfg)}", f".srow_res = {csl_struct(self.c_srow_res)}",
                f".pm = {csl_struct(self.p_mc.positions[COLS[c]].cfg)}", f".pm_res = {csl_struct(self.c_p_res)}",
                f".acc = {csl_struct(self.acc_col[i][c].positions[r].cfg)}", f".acc_res = {csl_struct(self.c_acc_res)}",
                f".accx = {csl_struct(accx_cfg)}", f".accx_res = {csl_struct(self.c_accx_res)}",
                f".accd = {csl_struct(accd_cfg)}", f".accd_res = {csl_struct(accd_res)}",
                f".accu = {csl_struct(accu_cfg)}", f".accu_res = {csl_struct(dict(self.c_accu_res, iq_fwd=accd_res['iq_fwd']))}",
                f".done_c = {self.c_done}", f".done_res = {csl_struct(self.c_done_res)}"] \
            + ([".TAG = true", f".TAG_AT = {self.pk['tag']}"] if self.tag else []) + ([".QKT = true"] if self.qkt else []) + ([f".PG = {self.pg}"] if self.pg > 1 else []) \
            + ([".WINDOW = true"] if self.window else []) \
            + ([".DBG = true"] if self.dbg else []) + ([] if self.stamps else [".STAMPS = false"])

    def softmax_fields(self, i: int, k: int, r: int, run: str) -> List[str]:
        s = self.subs[i]
        x, y = s.x0[k] + XS, s.y0 + r
        sroot = y == s.yred
        child = self.children[i][0] if self.children[i] else None
        root = k == s.k0
        role = dict(self.fill_role(i, k, r), sroot=sroot, froot=sroot and i == 0 and root,
                    subroot=sroot and root, xchain=sroot and s.Gx > 1 and not (s.mid and root),
                    cdn=sroot and root and child is not None, cup=sroot and root and i > 0,
                    xfr=sroot and root and s.mid, xfs=sroot and s.mid and k == s.Gx - 1)
        redx_cfg = self.red_x[i].positions[x - self.red_x[i].region.x0].cfg if role["xchain"] else NO_RED(NH)
        redd_cfg = (_link_cfg(NH, False, self.corr[child]["c_in"]) if role["cdn"] else
                    _link_cfg(NH, False, self.c_fins) if role["xfr"] else NO_RED(NH))
        redu_cfg = (_link_cfg(NH, True, self.corr[i]["c_in"]) if role["cup"] else
                    _link_cfg(NH, True, self.c_fins) if role["xfs"] else NO_RED(NH))
        mi_cfg = self.corr[i]["out_s"].cfg((x, y)) if role["cup"] else NO_MC(NH, self.c_bc)
        mo_cfg = self.corr[child]["out_s"].cfg((x, y)) if role["cdn"] else NO_MC(NH, self.c_bc)
        rcfg = self.red_col[i].positions[r].cfg
        used = {self.s_srow_res["iq_acc"], self.s_srow_res["iq_fwd"]} \
            | ({self.s_red_res["iq_acc"]} if rcfg["acc"] else set()) | ({self.s_red_res["iq_fwd"]} if rcfg["fwd"] else set()) \
            | ({self.s_redx_res["iq_fwd"]} if redx_cfg["fwd"] else set()) \
            | ({self.s_bc_res["iq"]} if (self.bc[i].cfg((x, y))["recv"] or role["cup"]) else set())
        redd_res = dict(self.s_redd_res, iq_fwd=_free_iq(used, role["cdn"] or role["xfr"], (x, y)))
        sd = dict(NH=NH, NR=self.NR, NL=self.NL, NP=self.NP, CH=self.CH, CH_LOG2=self.CH.bit_length() - 1,
                  STEPS=self.steps, T0=self.T0,
                  LAUNCH=self.mode == "launch", N_TSS=N_TSS, PSTEPS=self.psteps)
        rc = {"magic_hi": A.RCP_MAGIC_HI, "newton": A.NEWTON}
        return [f".memcpy_params = memcpy.get_params({x})", run, f".dims = {csl_struct(sd)}", f".role = {csl_struct(role)}",
                f".rc = {csl_struct(rc)}", f".ex = {csl_struct(A.exp_struct())}", f".MASK = @as(f32, {A.MASK!r})",
                f".srow = {csl_struct(self.srow.positions[XS].cfg)}", f".srow_res = {csl_struct(self.s_srow_res)}",
                f".pm = {csl_struct(self.p_mc.positions[XS].cfg)}", f".pm_res = {csl_struct(self.s_p_res)}",
                f".red = {csl_struct(self.red_col[i].positions[r].cfg)}", f".red_res = {csl_struct(self.s_red_res)}",
                f".redx = {csl_struct(redx_cfg)}", f".redx_res = {csl_struct(self.s_redx_res)}",
                f".redd = {csl_struct(redd_cfg)}", f".redd_res = {csl_struct(redd_res)}",
                f".redu = {csl_struct(redu_cfg)}", f".redu_res = {csl_struct(dict(self.s_redu_res, iq_fwd=redd_res['iq_fwd']))}",
                f".bc = {csl_struct(self.bc[i].cfg((x, y)))}", f".bc_res = {csl_struct(self.s_bc_res)}",
                f".mi = {csl_struct(mi_cfg)}", f".mi_res = {csl_struct(self.s_mi_res)}",
                f".mo = {csl_struct(mo_cfg)}", f".mo_res = {csl_struct(self.s_mo_res)}"] \
            + ([".TAG = true"] if self.tag else []) + ([".PIPE = true"] if self.smx_pipe else []) \
            + ([".QKT = true"] if self.qkt else []) + ([f".PG = {self.pg}"] if self.pg > 1 else []) \
            + ([".WINDOW = true"] if self.window else []) \
            + ([".DBG = true"] if self.dbg else [])

    def tiles(self, prog_dir: str, run: str = ".regions = 1, .region = 0"):
        """(x, y, @set_tile_code line) of every cache and softmax PE of the pool."""
        for i, k, r, x0, y, b in self.blocks():
            for o in range(WB):
                if o == XS:
                    f, prog = self.softmax_fields(i, k, r, run), "softmax_kv.csl"
                else:
                    f, prog = self.cache_fields(i, k, r, COLS.index(o), run), "cache_kv.csl"
                yield x0 + o, y, f'  @set_tile_code({x0 + o}, {y}, "{prog_dir}/{prog}", .{{ {", ".join(f)} }});'

    # ---------------------------------------------------------------- reference plan (ref/kv_pages.py)
    def ref_plan(self) -> dict:
        """Everything ref/kv_pages.engine_order needs: the page map and every reduction's order."""
        return dict(NP=self.NP, NR=self.NR, NL=self.NL, kv=self.kv, CH=self.CH, col_dims=self.col_dims, fill=self.fill,
                    positions=self.pf.positions(), depth0=self.depth0,
                    **({"positions_at": self.pf.positions_at, "where": self.pf.where} if self.window else {}), srow=self.srow, subs=[dict(Gx=s.Gx, Gy=s.Gy, base=self.base[i], red_col=self.red_col[i],
                                               red_x=self.red_x[i], acc_col=self.acc_col[i], acc_x=self.acc_x[i],
                                               child=(self.children[i][0] if self.children[i] else None),
                                               first=self.first_pos(i), k0=s.k0, mid=s.mid)
                                          for i, s in enumerate(self.subs)], steps=self.steps)

    def spec(self) -> dict:
        return dict(subs=[s.spec() for s in self.subs], NP=self.NP, NR=self.NR, NL=self.NL, kv=self.kv, CH=self.CH,
                    **({"window": True} if self.window else {}),
                    depth0=self.depth0, steps=self.steps, T0=self.T0, mode=self.mode, oret=self.oret, psteps=self.psteps, x_in=self.x_in,
                    QW=self.QW, pk=self.pk, capacity=self.capacity, layer_words=layer_words(self.kv, self.NR),
                    bytes_per_slot=kv_bytes_per_slot(self.kv, self.NL), col_dims=self.col_dims,
                    seg_acc=self.acc_col[0][0].info.get("segment"), seg_red=self.red_col[0].info.get("segment"),
                    colors=self.reg.table(), colors_used=len(self.reg.used()), scopes=self.reg.scopes(),
                    verify=self.checks, cache_resources=self.cres.table(), softmax_resources=self.sres.table(),
                    feeder_resources=self.fres.table(), N_TS=N_TS, N_TSS=N_TSS, N_FTS=N_FTS, REC_SMX=REC_SMX,
                    NH=NH, HD=HD, D=D)

    @classmethod
    def from_spec(cls, spec: dict) -> "KVPool":
        subs = [SubPool(s["x0"], s["y0"], s["Gy"], s["yq"], s["yacc"], s["yred"], s["parent"], s.get("k0", 0))
                for s in spec["subs"]]
        return cls(subs, spec["NR"], spec["NL"], spec["kv"], spec["CH"], spec["steps"], spec["T0"], x_in=spec["x_in"],
                   oret=spec["oret"], psteps=spec["psteps"], mode=spec["mode"], pk=spec["pk"],
                   depth0=spec.get("depth0", spec["NR"]), window=bool(spec.get("window", False)))


def _row_multicast(region: Region, color: int, n_words: int, root: int):
    """Row multicast from offset `root` (one fixed color), via gen.collectives.row_multicast."""
    from gen.collectives import row_multicast
    return row_multicast(region, Fixed(c=(color,)), n_words, "kv.p", root=root)


# ----------------------------------------------------------------------------
# Capacity and cost model
# ----------------------------------------------------------------------------

def capacity_nr(fixed_bytes: int, kv: str, NL: int, stack: int = 512) -> int:
    """Largest even NR whose cache fits next to `fixed_bytes` (code, buffers, runtime) and the stack."""
    return 2 * ((SRAM - fixed_bytes - stack) // kv_bytes_per_slot(kv, NL) // 2)


# Per-slot and per-chunk costs of the kernels (cycles), fitted to the CS-3 sweep kv-pages-hw-001 (docs/kv-pages.md
# §5: slots 1..136 per page; QK + score reduce 244 / slot, softmax 155 / slot, PV with the V decode 170 / slot)
KV_OPS = dict(qk_slot=217.0, pv_slot=152.0, pv_chunk=100.0, dec_slot=16.0, dec_chunk=60.0, smx_slot=155.0,
              smx_fix=1300.0, relay=180.0, append=120.0, epi=660.0)


def step_model(pool: KVPool, t: int, cm=SIM, ops=KV_OPS, pf: Optional[PageFill] = None) -> Dict[str, float]:
    """Critical path of one decode step at position t: the fullest page's slots s (the pool's PageFill, or
    pf), the collectives of the deepest chain of the sub-pools that t has reached."""
    pf = pf or pool.pf
    CH = pool.CH
    s = max(pf.fill(t))
    nch = -(-s // CH)
    fp8 = pool.kv == "fp8"
    act = [i for i, sp in enumerate(pool.subs) if t >= min(pf.pos(pool.base[i] + b, 0) for b in range(sp.pages))]
    Gy = max(pool.subs[i].Gy for i in act)
    Gx = max(pool.subs[i].Gx for i in act)
    depth = max(len(_chain(pool, i)) for i in act)
    corr = sum(abs(pool.subs[i].y0 - pool.subs[pool.subs[i].parent].y0) for i in act if i)
    xs = lambda n: (Gx - 1) * (cm.stage + (WB - 1) * cm.hop) + n * cm.elem + cm.fixed_chain if Gx > 1 else 0.0  # noqa: E731
    out = dict(q_row=cm.multicast(pool.subs[0].x_end - pool.x_in, pool.QW),
               q_relay=depth * ops["relay"] + cm.multicast(Gy // 2 + corr, pool.QW), append=ops["append"],
               k_decode=(ops["dec_slot"] * s + ops["dec_chunk"] * nch) if fp8 else 0.0, qk=ops["qk_slot"] * s,
               srow_last=cm.centre(WB, NH * min(s, CH), None), smx=ops["smx_fix"] + ops["smx_slot"] * s,
               red_bc=2 * (depth * cm.tree(Gy, NH, pool.seg_red) + xs(NH) + 2 * corr * cm.hop +
                           cm.multicast((Gx - 1) * WB + Gy // 2, NH)),
               p_first=cm.multicast(WB // 2, 3 * min(s, CH)),
               v_decode=(ops["dec_slot"] * min(s, CH) + ops["dec_chunk"]) if fp8 else 0.0,
               pv=ops["pv_slot"] * s + ops["pv_chunk"] * nch,
               acc=depth * (cm.tree(Gy, NH * D, pool.seg_acc) + NH * D * cm.elem) + xs(NH * D) + corr * cm.hop,
               epilogue=ops["epi"],
               out=cm.multicast(pool.subs[0].x0[0] + COLS[-1] - pool.x_in, 2 * NH * D if pool.oret == "o_ob" else NH * D))
    out["total"] = sum(out.values())
    out.update(s=s, chunks=nch)
    return out


def best_depth0(pool: KVPool, lo: int = 1024, hi: int = 8192, samples: int = 15) -> int:
    """PageFill depth d0 with the lowest mean step (step_model) over positions lo .. hi, among the depths that
    keep every context below lo on the near pages (d0 x near pages >= lo). One sub-pool: NR (no choice).
    A pool smaller than hi: the range scaled to its capacity."""
    N0, NR = pool.subs[0].pages, pool.NR
    if pool.NP == N0:
        return NR
    hi = min(hi, pool.capacity - 1)
    lo = min(lo, hi // 8)
    ts = [lo + (hi - lo) * k // (samples - 1) for k in range(samples)]
    cands = range(max(1, -(-lo // N0)), NR + 1)
    cost = {d: sum(step_model(pool, t, pf=PageFill(pool.NP, NR, N0, d))["total"] for t in ts) for d in cands}
    return min(cost, key=lambda d: (cost[d], d))


def _chain(pool: KVPool, i: int) -> List[int]:
    out = [i]
    while pool.subs[out[-1]].parent is not None:
        out.append(pool.subs[out[-1]].parent)
    return out


# ----------------------------------------------------------------------------
# Standalone test layout: feeder column x_in, the pool to its east
# ----------------------------------------------------------------------------

def emit_test_layout(pool: KVPool, prog_dir: str, W: int, H: int, passes: int = 1) -> str:
    routes = pool.routes()
    s0 = pool.subs[0]
    a_of = {s0.yq[c]: c for c in range(NC)}       # feeder row -> slice it sends
    b_of = {s0.yacc[c]: c for c in range(NC)}     # sink row -> slice it receives
    out = [f"// Generated by gen/kv_pool.py — paged KV pool test: {len(pool.subs)} sub-pool(s), {pool.NP} pages, "
           f"NR = {pool.NR}, NL = {pool.NL}, kv = {pool.kv}, CH = {pool.CH};",
           f"// feeders at x = {pool.x_in}; sub-pools {[s.spec() for s in pool.subs]}. Colors: {pool.reg.table()}",
           f'const memcpy = @import_module("<memcpy/get_params>", .{{ .width = {W}, .height = {H} }});',
           "", "layout {", f"  @set_rectangle({W}, {H});"]
    tiles = {(x, y): line for x, y, line in pool.tiles(prog_dir)}
    nd = pool.done[0].n
    for y in range(H):
        for x in range(W):
            mp = f"memcpy.get_params({x})"
            if (x, y) in tiles:
                out.append(tiles[(x, y)])
            elif x == pool.x_in and (y in a_of or y in b_of):
                a, b = a_of.get(y), b_of.get(y)
                role = dict(send=a is not None, recv=b is not None)
                qx_cfg = pool.qx[0][a].cfg((x, y)) if a is not None else NO_MC(pool.QW, pool.c_qx)
                fsteps = pool.steps * passes if pool.mode == "pass" else pool.steps
                fields = [f".memcpy_params = {mp}", f".STEPS = {fsteps}", f".PASS = {pool.steps if pool.mode == 'pass' else 0}",
                          f".QW = {pool.QW}", f".ND = {nd}",
                          f".N_FTS = {N_FTS}", f".GAP = {GAP}", f".START_DELAY = {START_DELAY}",
                          f".role = {csl_struct(role)}", f".qx = {csl_struct(qx_cfg)}", f".qx_res = {csl_struct(pool.f_qx_res)}",
                          f".done_c = {pool.c_done}", f".done_res = {csl_struct(pool.f_done_res)}"]
                out.append(f'  @set_tile_code({x}, {y}, "{prog_dir}/kv_feeder.csl", .{{ {", ".join(fields)} }});')
            else:
                out.append(f'  @set_tile_code({x}, {y}, "{prog_dir}/idle.csl", .{{ .memcpy_params = {mp} }});')
            if (x, y) in routes:
                out.extend(csl_color_configs(x, y, routes[(x, y)]))
    names = dict(A.EXPORTS)
    for n, t in EXPORTS:
        assert names.setdefault(n, t) == t
    out += [""] + [f'  @export_name("{n}", [*]{t}, true);' for n, t in names.items()]
    out += ['  @export_name("f_init", fn()void);', '  @export_name("f_run", fn()void);', "}"]
    return "\n".join(out) + "\n"


def test_geometry(Gx: int, Gy: int, gap: int, sub2: int = 0, sub2_Gx: int = 2, sub2_gap_rows: int = 1,
                  sub2_west: int = 0) -> List[SubPool]:
    """Test pools: sub-pool 0 = Gx strips x Gy rows next to the feeder column (x = 10 sub2_west); sub2 > 0 adds a
    second sub-pool of sub2_Gx strips x sub2 rows below it (sub2_gap_rows pass-through rows between: the
    corridor), its root strip under sub-pool 0's strip 0, with sub2_west of its strips west of the root strip."""
    w = sub2_west * (WB + gap)
    x0 = [w + 1 + k * (WB + gap) for k in range(Gx)]
    subs = [SubPool(x0, 0, Gy)]
    if sub2:
        subs.append(SubPool([1 + k * (WB + gap) for k in range(sub2_Gx)], Gy + sub2_gap_rows, sub2, parent=0,
                            k0=sub2_west))
    return subs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Gx", type=int, default=2, help="strips of sub-pool 0")
    ap.add_argument("--Gy", type=int, default=8, help="pages per strip of sub-pool 0")
    ap.add_argument("--gap", type=int, default=1, help="pass-through columns between strips")
    ap.add_argument("--sub2", type=int, default=0, help="rows of a second sub-pool below (corridor test); 0: none")
    ap.add_argument("--sub2-Gx", type=int, default=2)
    ap.add_argument("--sub2-gap", type=int, default=1, help="pass-through rows between the two sub-pools")
    ap.add_argument("--sub2-west", type=int, default=0, help="strips of the second sub-pool west of its root strip")
    ap.add_argument("--NR", type=int, default=8)
    ap.add_argument("--NL", type=int, default=1)
    ap.add_argument("--kv", choices=KV_FORMATS, default="fp8")
    ap.add_argument("--CH", type=int, default=16)
    ap.add_argument("--T0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--psteps", type=int, default=2, help="steps whose p packets the softmax PEs record (the last ones)")
    ap.add_argument("--passes", type=int, default=0, help="pass mode (region run control): f_init, then this many f_run "
                    "passes of NL steps (one position each); 0: launch mode")
    ap.add_argument("--band-packet", action="store_true", help="the band's packet order [v | k | q5 .. q0] and ob-only "
                    "outputs (gen/region_attn.band_packet), as in the region")
    ap.add_argument("--depth0", default="auto", help="PageFill depth: slots per page on the near pages before the far "
                    "ones (auto: best_depth0; NR or more: near-first)")
    ap.add_argument("--tag", action="store_true", help="streamed verify: the packet carries the step's position "
                    "(with_tag; the feeders' packets from tests/test_kv_pages.py --schedule)")
    ap.add_argument("--smx-pipe", action="store_true", help="softmax PE: rounding and p per chunk (docs/dataflow.md §6)")
    ap.add_argument("--pg", type=int, default=1, help="P-groups: positions per pass (with --tag --passes; docs/dataflow.md §11)")
    ap.add_argument("--qkt", action="store_true", help="QK over a full chunk's slots (FP8; docs/dataflow.md §6)")
    ap.add_argument("--window", action="store_true", help="the pool holds the last NP NR positions (one sub-pool; "
                    "csl/attn/kv_fill.csl WINDOW, docs/mtp.md §7.8)")
    ap.add_argument("--lean-cache", action="store_true", help="cache PEs without per-step timestamps (~260 B of SRAM; "
                    "the test's cycle breakdown is then not measured; docs/dataflow.md §11)")
    ap.add_argument("--band-stress", action="store_true", help="tests (pass mode): run-time delay points in the cache and "
                    "softmax PEs (tests/test_kv_pages.py --band-stress; docs/dataflow.md §11); off: programs unchanged")
    ap.add_argument("--out", required=True, help="build directory")
    a = ap.parse_args()
    subs = test_geometry(a.Gx, a.Gy, a.gap, a.sub2, a.sub2_Gx, a.sub2_gap, a.sub2_west)
    mode = "pass" if a.passes else "launch"
    extra = {}
    if a.band_packet:
        from gen.region_attn import band_packet
        extra = dict(pk=band_packet(a.kv), oret="ob")
    if a.tag:
        extra["pk"] = with_tag(extra.get("pk") or packet_layout(a.kv))
    pool = KVPool(subs, a.NR, a.NL, a.kv, a.CH, a.NL * a.pg if a.passes else a.steps, a.T0, x_in=subs[0].x0[0] - 1,
                  psteps=a.psteps, mode=mode, smx_pipe=a.smx_pipe, qkt=a.qkt, pg=a.pg, window=a.window,
                  depth0=a.depth0 if a.depth0 == "auto" else int(a.depth0), **extra)
    if a.band_stress:
        assert a.passes, "--band-stress: pass mode (delays written before every f_run)"
        pool.dbg = True
    if a.lean_cache:
        pool.stamps = False
    W = max(s.x_end for s in subs) + 1
    H = max(s.y0 + s.Gy for s in subs)
    bdir = Path(a.out).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    prog_dir = os.path.relpath(ROOT / "csl" / "attn", bdir)
    (bdir / "layout.csl").write_text(emit_test_layout(pool, prog_dir, W, H, max(a.passes, 1)))
    spec = dict(pool.spec(), W=W, H=H, fabric_dims=[W + 7, H + 2], passes=a.passes, **({"pg": a.pg} if a.pg > 1 else {}), **({"band_stress": True} if a.band_stress else {}), **({"lean_cache": True} if a.lean_cache else {}),
                model_sim={t: round(step_model(pool, t)["total"]) for t in (0, pool.NP, 4 * pool.NP, pool.capacity - 1)})
    (bdir / "spec.json").write_text(json.dumps(spec, indent=1, default=list) + "\n")
    print(json.dumps(dict(build=str(bdir), fabric_dims=spec["fabric_dims"], capacity=pool.capacity, depth0=pool.depth0,
                          colors=pool.reg.table(), colors_used=spec["colors_used"])))


if __name__ == "__main__":
    main()
