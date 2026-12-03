#!/usr/bin/env python3
"""Embedding holders on a floorplan: the table in spare words of PEs that run other programs, the rest
in whole PEs of one strip (WSE-3, SDK 2.10.1). Design and numbers: docs/embedding.md §9.

Every holder stores fixed 12-bit records of one 16-channel slice for a range of token ids and runs
csl/lib/embed_holder.csl (no decoder); region 0's head s decodes the 8 words that reach it on the lane
(csl/lib/embed_decode.csl). The plan is a function of the floorplan (gen/floorplan.py: region origins,
the strip) and of each holder's spare bytes (link-report ends of its host program, `spare_production`):

  strip          the strip right below region 0 (v3: the middle strip): whole holder PEs
                 (csl/embed/holder.csl). Slice s's home column is the strip column under head s; its
                 top PE is the lane top, whose 8 words go north on LANE (13: free along every cell
                 column of region 0) to head s. The other strip columns are extras areas, walked in
                 snake order; a slice takes a run of them (as many PEs as it still needs), whose first
                 PE reaches a relay in the home column by a T flow along its row.
  region columns the non-cell columns of the regions above and below the strip that hold spare words
                 (row ends; GDN state and idle PEs; the KV pages' softmax PEs: GDN-row pages and slot
                 pages), as trunks: a trunk is the next run of a column's holders (nearest the strip
                 first), sized to what the slice that reaches its attach PE still needs, hung off that
                 strip PE (one of the column's first k strip rows), its link running through the nearer
                 trunks; PEs of the column that hold nothing (KV cache PEs) are passed through. One
                 token route per column, re-sent by the strip PE nearest the region.
  lm_head        each vocabulary-head column as two trunks (above and below a root on a strip row),
                 linked along the root's row to the strip's east column; that strip PE re-sends the
                 token along the row, each root along its trunk.
A slice's tree (gen/embed.py's trunk/member chains, L per column) is filled in DFS pre-order, so every
subtree holds one contiguous token range (host/embed_pack12.py).

Colors: every link and token route takes the first color free on every PE of its path; "used" starts
from the host programs' routes (gen/handoff.region_route_set for every region, the floorplan's hand-offs,
gen/lmhead.applied_routes) and grows with each route placed. Per column, k and L follow from the colors
free along the whole column. Fixed: LANE 13 (heads' lanes), TOKEN 9 in the strip only (9 is the memcpy-
free cells' load color on cells and heads; the test's timing copy of the token to the heads extends the
strip's 9 tree north along the home columns: test build only). Never: 20-23 (memcpy).

    python3 gen/embed_holders.py --out debug/eh/v3                       # floorplan v3, full wafer
    python3 gen/embed_holders.py --reduced --V 288 --out debug/eh/r      # the simulator's reduced wafer
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen.embed import DIRS, OPP, _dir, _run_loops, _straight, _struct, snake  # noqa: E402

PE = Tuple[int, int]
SRAM = 49_152
STACK = 512                     # stack kept free on every holder
HOLDER_CODE = 1_152             # measured: module + its f_run / pass glue, no stamps: 1,136 B (debug/eh/probe)
STATE_VERSIONS = 3 * 6_144      # GDN state versions kept in every state PE (docs/context-max.md §2)
WHOLE_WORDS = 10_744            # tab of a whole strip PE: holder.csl with stamps = 5,600 B + tab + 512 B stack
REC_WORDS, RAW_WORDS, HDR_WORDS, CHILD_WORDS = 6, 8, 4, 3
LANE = 13
TOKEN = 9
AVOID = {TOKEN, 20, 21, 22, 23}
USER = tuple(range(20))
RES_HOLDER = dict(iq=2, oq=2, oq_tok=3, ut=2, t_step=8, t_pass=9)
RES_HEAD = dict(iq_tok=2, iq_lane=3, ut_tok=2, ut_lane=3, t_tok=8, t_lane=9)
RES_SRC = dict(oq=2, ut=2, t_sent=8)


# ----------------------------------------------------------------------------------------------
# What the host programs leave: words per holder kind, colors per PE
# ----------------------------------------------------------------------------------------------

def spare_production(region_link: dict, lm_ends: Dict[str, int], softmax_end: int) -> Dict[str, int]:
    """Words of tab per holder kind: SRAM - linked low-section end - STACK - HOLDER_CODE (- the GDN
    state versions), from the link reports (tools/data/sram-region-prod.json, docs/lmhead.md §2)."""
    pr = region_link["programs"]

    def room(end, extra=0):
        return max(0, SRAM - end - STACK - HOLDER_CODE - extra) // 4
    return dict(strip=WHOLE_WORDS, rowend=room(pr["rowend.csl"]["end"]), normroot=room(pr["normroot.csl"]["end"]),
                state=room(pr["region_state.csl"]["end"], STATE_VERSIONS), gdn_idle=room(pr["idle.csl"]["end"]),
                softmax=room(softmax_end), lm_cell=room(lm_ends["cell"]), lm_head=room(lm_ends["head"]),
                lm_rowend=room(lm_ends["rowend"]))


def spare_reduced() -> Dict[str, int]:
    """The reduced wafer: the production kinds at ~1/170 of their words (one to ten records each)."""
    return dict(strip=64, rowend=40, normroot=60, state=22, gdn_idle=62, softmax=46, lm_cell=16, lm_head=50,
                lm_rowend=40)


def host_used(fp, p, lp, head_xy: PE, lanes_per_half: int) -> Dict[PE, Set[int]]:
    """Colors the host programs configure on every wafer PE: every region's routes, the floorplan's
    hand-offs (region k -> k + 1), the vocabulary head's routes."""
    from gen.handoff import plan_handoff, region_route_set
    from gen.lmhead import applied_routes
    used: Dict[PE, Set[int]] = defaultdict(set)
    if p is not None:                    # p None: synthetic regions without programs (the mini build)
        rs = region_route_set(p)
        for ox, oy in fp.origins:
            for x, y, c in rs:
                used[(ox + x, oy + y)].add(c)
        hp = plan_handoff(p, list(fp.origins), region_routes=rs, lanes_per_half=lanes_per_half)
        for pe, byc in hp.routes.items():
            used[pe] |= set(byc)
    hx, hy = head_xy
    for x, y, c, *_ in applied_routes(lp):
        used[(hx + x, hy + y)].add(c)
    return used


# ----------------------------------------------------------------------------------------------
# Plan objects
# ----------------------------------------------------------------------------------------------

@dataclass
class Column:
    """A line of holder candidates off the strip (a region column, or one half of an lm_head column)."""
    name: str
    area: str                        # "region k" or "lm_head"
    pes: List[PE]                    # candidate holders, nearest the strip first
    attach: List[PE]                 # strip PEs its trunks may hang off
    k: int = 1                       # trunks at most
    L: int = 3                       # trunk/member chain period
    ptr: int = 0
    trunks: List["Trunk"] = field(default_factory=list)


@dataclass
class Trunk:
    col: Column
    pes: List[PE]                    # root first
    attach: PE


@dataclass
class Link:
    child: PE
    parent: Optional[PE]             # None: the lane top (its parent is the head)
    path: List[PE]
    kind: str
    color: int = -1


@dataclass
class HPlan:
    name: str
    W: int
    H: int
    strip: Tuple[int, int, int, int]
    heads: List[PE]
    HX: List[int]
    cap: Dict[PE, int]
    kind: Dict[PE, str]
    slices: List[List[PE]]           # per slice, its holders in DFS pre-order (the fill order)
    links: Dict[PE, Link]
    tok_routes: List[Tuple[str, int, PE, Dict[PE, Tuple[str, str]]]]
    tok_in: Dict[PE, int]
    tok_out: Dict[PE, int]
    source: PE
    entry: PE
    routes: Dict[PE, Dict[int, Tuple[str, str]]]
    stats: Dict[str, object] = field(default_factory=dict)


def sh_words(spare: Dict[str, int], fp, strip_name: str) -> int:
    """Record words of one home column (the strip's height of whole PEs)."""
    S = next(s for s in fp.strips if s.name == strip_name)
    return S.h * (spare["strip"] - HDR_WORDS - 3 * CHILD_WORDS)


def _chain(pes: List[PE], L: int, path: Callable[[int, int], List[PE]]) -> List[Tuple[PE, PE, List[PE]]]:
    """(child, parent, path child -> parent) of the trunk/member tree of a line, pes[0] the root:
    trunk nodes every L, each member of a group sends to its group's trunk node, each trunk node to
    the previous one (gen/embed.py)."""
    out = []
    for q in range(1, len(pes)):
        g, i = divmod(q, L)
        tgt = g * L if i else (g - 1) * L
        out.append((pes[q], pes[tgt], path(q, tgt)))
    return out


# ----------------------------------------------------------------------------------------------
# The planner
# ----------------------------------------------------------------------------------------------

class Planner:
    def __init__(self, fp, p, lp, spare: Dict[str, int], need_words: Sequence[int], strip_name: str = "middle strip",
                 head_xy: PE = (697, 0), k_max: int = 6, L_strip: int = 4, L_max: int = 3, L_lm: int = 4,
                 lanes_per_half: int = 3, page_cols: Optional[Tuple[int, int]] = None, margin: int = 0,
                 lm_depth: int = 4, attach_rows: int = 1, page_softmax: int = 4, host_regions: bool = True,
                 lm_margin: int = 2):
        self.fp, self.p, self.lp, self.spare = fp, p, lp, spare
        self.need = list(need_words)
        self.head_xy, self.k_max, self.L_strip, self.L_max, self.L_lm = head_xy, k_max, L_strip, L_max, L_lm
        self.margin, self.lm_depth, self.attach_rows = margin, lm_depth, attach_rows
        self.trunk_words = max(self.need) - sh_words(spare, fp, strip_name)
        self.strip = next(s for s in fp.strips if s.name == strip_name)
        self._page_cols = page_cols
        self.page_softmax, self.lm_margin = page_softmax, lm_margin
        self.host = host_used(fp, p if host_regions else None, lp, head_xy, lanes_per_half)
        self.used: Dict[PE, Set[int]] = defaultdict(set, {q: set(c) for q, c in self.host.items()})
        self.cap: Dict[PE, int] = {}
        self.kind: Dict[PE, str] = {}
        self.links: Dict[PE, Link] = {}
        self.routes: Dict[PE, Dict[int, Tuple[str, str]]] = defaultdict(dict)
        self.test_only: Set[PE] = set()
        self.owner: Dict[Tuple[PE, int], str] = {}

    # ---------------------------------------------------------------- holder inventory
    def page_cols(self) -> Tuple[int, int]:
        """Region x range of the GDN-row KV pages (gen/floorplan.gdn_slots: the 9 state columns next to XA)."""
        if self._page_cols:
            return self._page_cols
        p = self.p
        return (p.XA - 9, p.XA) if p.has_attn else (-1, -1)

    def region_kind(self, xr: int, yr: int) -> Optional[str]:
        """Holder kind of region PE (xr, yr) on floorplan v3, None for a PE without spare words."""
        p = self.p
        if xr == p.XR:
            return "normroot" if yr == p.YH else "rowend"
        b = p.band
        if b is not None and b.XB < xr <= b.XB + getattr(b, "W", 16):
            if yr == p.YH:
                return "gdn_idle"
            if any(0 <= yr - yk < getattr(b, "SR", 24) for yk in b.ys):
                return "state"
            lo, hi = self.page_cols()
            if lo <= xr < hi:                              # a KV page in a GDN idle row: its softmax PE
                return "softmax" if xr == lo + self.page_softmax else None
            return "gdn_idle"
        if p.has_attn and xr == p.XA + 5:                  # slot pages' softmax PEs, head row excluded
            return "softmax" if yr != p.YH else None
        return None

    def region_columns(self) -> List[int]:
        p = self.p
        cols = [p.XR]
        if p.band is not None:
            cols += list(range(p.band.XB + 1, p.band.XB + 1 + getattr(p.band, "W", 16)))
        if p.has_attn:
            cols.append(p.XA + 5)
        return cols

    def column_free(self, pes: Sequence[PE]) -> Set[int]:
        free = set(USER) - AVOID
        for q in pes:
            free -= self.used[q]
        return free

    def _set(self, q: PE, kind: str):
        self.cap[q], self.kind[q] = self.spare[kind], kind

    def trunk_shape(self, n: int, words: int) -> Optional[Tuple[int, int]]:
        """(k, L) of a column with n colors free along it, which needs 1 (token) + (L - 1) (members)
        + 2 (trunk nodes) + (k - 1) (the farther trunks' links through the nearer ones): enough trunks
        to drain its words with trunks of one slice's need plus one partial trunk (at most k_max), then
        the largest L <= L_max the colors leave (L = 1: every holder a trunk node)."""
        k = min(self.k_max, -(-words // self.trunk_words) + 1)
        if n - k - 1 < 1:
            k = n - 2
        return (k, min(self.L_max, n - k - 1)) if k >= 1 else None

    @staticmethod
    def run_root(run: List[PE], hx: int, sy0: int, sh: int, load: Dict[int, int]) -> int:
        """Index of the run PE whose T flow joins the home column: among the run's first strip-height
        PEs (one strip column at least, so every row is a candidate), the one on the row with the
        fewest T flows so far (the strip's edge rows count 2 more: lane tops, attach links), then the
        nearest the home column. Spreads the nested T flows over the rows instead of the snake's phase."""
        def cost(i):
            y = run[i][1] - sy0
            return (load[y] + (2 if min(y, sh - 1 - y) < 4 else 0), abs(run[i][0] - hx))
        m = min(range(min(len(run), sh)), key=cost)
        load[run[m][1] - sy0] += 1
        return m

    @staticmethod
    def opens(c: "Column") -> bool:
        """A slice that reaches an attach PE of column c opens one more trunk of it while c has holders
        and a trunk slot left (measured on v3: this uses 96 %% of the region columns' words and 70 %% of
        the vocabulary head's; keeping slots for slices that need more uses less)."""
        return c.ptr < len(c.pes) and len(c.trunks) < c.k

    # ---------------------------------------------------------------- columns
    def columns(self) -> List[Column]:
        fp, p, S = self.fp, self.p, self.strip
        sy0, sy1, sx0, sx1 = S.y, S.y + S.h, S.x, S.x + S.w
        RH = p.H + 1
        cols: List[Column] = []
        for k, (ox, oy) in enumerate(fp.origins):
            if oy + RH == sy0:
                edge, step, srow = oy + RH - 1, -1, (lambda i: sy0 + i)
            elif oy == sy1:
                edge, step, srow = oy, +1, (lambda i: sy1 - 1 - i)
            else:
                continue
            for xr in self.region_columns():
                x = ox + xr
                if not sx0 <= x < sx1 or x in self.HX:
                    continue
                line = [(x, edge + step * i) for i in range(RH)]
                pes = []
                for q in line:
                    kd = self.region_kind(xr, q[1] - oy)
                    if kd and self.spare[kd] >= HDR_WORDS + CHILD_WORDS + REC_WORDS:
                        self._set(q, kd)
                        pes.append(q)
                if not pes:
                    continue
                n = len(self.column_free(line + [(x, srow(i)) for i in range(S.h)])) - self.margin
                kL = self.trunk_shape(n, sum(self.cap[q] for q in pes))
                if kL is None:
                    continue
                rows = max(kL[0], self.attach_rows)
                cols.append(Column(f"region {k} x {x}", f"region {k}", pes, [(x, srow(i)) for i in range(rows)],
                                   k=kL[0], L=kL[1]))
        # the vocabulary head east of the strip, spanning its rows: two trunks per column
        hx0, hy0 = self.head_xy
        g = self.lp.g
        if hx0 == sx1 and hy0 <= sy0 and hy0 + g.H >= sy1:
            yh = hy0 + g.YH
            rows = [y for y in range(sy0, sy1 - 1) if y not in (yh - 1, yh) and abs(y - yh) > self.lm_margin]
            for j in range(g.W):
                x = hx0 + j
                ru = yh - 1 if j == g.XR else rows[(7 * j) % len(rows)]
                rl = yh + 1 if j == g.XR else ru + 1
                for nm, pes in (("up", [(x, y) for y in range(ru, hy0 - 1, -1)]),
                                ("down", [(x, y) for y in range(rl, hy0 + g.H)])):
                    for q in pes:
                        yy = q[1] - hy0
                        self._set(q, "lm_rowend" if j == g.XR else ("lm_head" if yy == g.YH else "lm_cell"))
                    att = [(sx1 - 1 - d, pes[0][1]) for d in range(self.lm_depth)]
                    n = len(self.column_free(pes)) - self.margin
                    L = min(self.L_lm, n - 2)
                    if L >= 1 and len(self.column_free(_straight(pes[0], att[-1])[1:])) >= 1:
                        cols.append(Column(f"lm x {x} {nm}", "lm_head", pes, att, k=1, L=L))
        return cols

    # ---------------------------------------------------------------- slices
    def build(self) -> HPlan:
        fp, p, S = self.fp, self.p, self.strip
        sx0, sy0, sw, sh = S.x, S.y, S.w, S.h
        sx1, sy1 = sx0 + sw, sy0 + sh
        ox0, oy0 = fp.origins[0]
        assert oy0 + p.H + 1 == sy0, "region 0 sits right above the strip (its heads' lanes go north)"
        self.HX = HX = [ox0 + x for x in range(p.RW) if p.head_cls[x] >= 0]
        heads = [(x, oy0 + p.YH) for x in HX]
        S_n = len(HX)
        assert len(self.need) == S_n, (len(self.need), S_n)
        for x in range(sx0, sx1):
            for y in range(sy0, sy1):
                self._set((x, y), "strip")
        cols = self.columns()
        attach_at: Dict[PE, List[Column]] = defaultdict(list)
        for c in cols:
            for a in c.attach:
                attach_at[a].append(c)

        def use(q: PE) -> int:                     # record words a holder gives (header: ~3 children)
            return max(0, self.cap[q] - HDR_WORDS - 3 * CHILD_WORDS)

        homes = [[(x, y) for y in range(sy0, sy1)] for x in HX]
        rest = [self.need[s] - sum(use(q) for q in homes[s]) for s in range(S_n)]
        hx_set = set(HX)
        areas, x = [], sx0
        while x < sx1:
            if x in hx_set:
                x += 1
                continue
            x1 = x
            while x1 < sx1 and x1 not in hx_set:
                x1 += 1
            areas.append((x, x1))
            x = x1
        paths = {a: [(px, py - 1 + sy0) for px, py in snake(a[0], a[1], sh)] for a in areas}
        def dist(s, a):
            return a[0] - HX[s] if HX[s] < a[0] else HX[s] - (a[1] - 1)

        def walk_area(a, rests):
            """Each slice of the area in turn takes the next PEs of its snake path and, at an attach PE,
            the next holders of the column (as one more trunk) while it needs words. Returns the runs and
            (slice, words short) if the path ran out."""
            for q in paths[a]:
                for c in attach_at[q]:
                    c.ptr, c.trunks = 0, []
            path, i, out = paths[a], 0, {}
            for s, need in rests:
                got, run = 0, []
                while got < need:
                    if i >= len(path):
                        return out, (s, need - got)
                    q = path[i]
                    i += 1
                    run.append(q)
                    got += use(q)
                    for c in sorted(attach_at[q], key=lambda c: c.ptr - len(c.pes)):
                        if got >= need or not self.opens(c):
                            continue
                        m0 = c.ptr
                        while c.ptr < len(c.pes) and got < need:
                            got += use(c.pes[c.ptr])
                            c.ptr += 1
                        c.trunks.append(Trunk(c, c.pes[m0:c.ptr], q))
                out[s] = run
            return out, None

        # slices per area: what a dry walk with the largest need serves, then fewer while a walk fails
        top = max(rest)
        count = {a: len(walk_area(a, [(i, top) for i in range(S_n)])[0]) for a in areas}
        if sum(count.values()) < S_n:
            raise SystemExit(f"the strip and its columns hold {sum(count.values())} of {S_n} slices")
        for it in range(10 * S_n):
            where, n = {}, defaultdict(int)
            for d, s, a in sorted((dist(s, a), s, a) for s in range(S_n) for a in areas):
                if s not in where and n[a] < count[a]:
                    where[s] = a
                    n[a] += 1
            if len(where) < S_n:
                raise SystemExit("slices could not be placed in the extras areas")
            runs: Dict[int, List[PE]] = {}
            ok = True
            for a in areas:
                mine = [s for s in range(S_n) if where[s] == a]
                west = sorted((s for s in mine if HX[s] < a[0]), key=lambda s: -HX[s])
                east = sorted((s for s in mine if HX[s] >= a[1]), key=lambda s: -HX[s])
                got, f = walk_area(a, [(s, rest[s]) for s in west + east])
                runs.update(got)
                if f:
                    count[a] -= 1
                    ok = False
            if ok:
                break
        self.assign_iterations = it + 1
        self.area_counts = {f'{a[0]}..{a[1] - 1}': n[a] for a in areas}
        trunks_at: Dict[PE, List[Trunk]] = defaultdict(list)
        for c in cols:
            for t in c.trunks:
                trunks_at[t.attach].append(t)
        # ---- trees, children in DFS order
        children: Dict[PE, List[PE]] = defaultdict(list)

        def add(child: PE, parent: Optional[PE], path: List[PE], kind: str):
            assert child not in self.links, child
            self.links[child] = Link(child, parent, path, kind)
            if parent is not None:
                children[parent].append(child)

        def line_path(pes):
            return lambda q, tgt: _straight(pes[q], pes[tgt])

        def snake_path(pes):
            return lambda q, tgt: list(reversed(pes[tgt:q + 1]))

        roots = []
        tflow_rows: Dict[int, int] = defaultdict(int)
        for s in sorted(range(S_n), key=lambda s: -abs(HX[s] - (runs[s][0][0] if runs[s] else HX[s]))):
            home, run = homes[s], runs[s]
            add(home[0], None, _straight(home[0], heads[s]), "lane")
            for c, par, path in _chain(home, self.L_strip, line_path(home)):
                add(c, par, path, "home")
            if run:
                m = self.run_root(run, HX[s], sy0, sh, tflow_rows)
                relay = (HX[s], run[m][1])
                add(run[m], relay, _straight(run[m], relay), "tflow")
                for arm in (run[m::-1], run[m:]):
                    for c, par, path in _chain(arm, self.L_strip, snake_path(arm)):
                        add(c, par, path, "snake")
            for q in run:
                for t in trunks_at[q]:
                    add(t.pes[0], t.attach, _straight(t.pes[0], t.attach), "attach")
                    for c, par, path in _chain(t.pes, t.col.L, line_path(t.pes)):
                        add(c, par, path, "trunk")
        slices = []
        for r in [h[0] for h in homes]:
            order, todo = [], [r]
            while todo:
                q = todo.pop()
                order.append(q)
                todo += list(reversed(children[q]))
            slices.append(order)
        member = {q for o in slices for q in o}
        self.slices, self.heads, self.cols, self.children = slices, heads, cols, children
        # ---- routes: lanes, token trees, then links (longest first)
        for ln in self.links.values():
            if ln.kind == "lane":
                ln.color = LANE
                self._place(ln.path, LANE, f"lane {ln.child}")
        self.tok_in, self.tok_out, self.tok_routes = {}, {}, []
        self._token_trees(member, sx0, sy0, sw, sh)
        for ln in sorted((l for l in self.links.values() if l.kind != "lane"), key=lambda l: -len(l.path)):
            ln.color = self._free(ln.path, f"{ln.kind} link {ln.child} -> {ln.parent}")
            self._place(ln.path, ln.color, f"{ln.kind} {ln.child}")
        W = self.head_xy[0] + self.lp.g.W if self.head_xy[0] >= fp.extent[0] else fp.extent[0]
        H = max(fp.extent[1], self.head_xy[1] + self.lp.g.H)
        hp = HPlan(fp.name, W, H, (sx0, sy0, sw, sh), heads, HX, {q: self.cap[q] for q in member},
                   {q: self.kind[q] for q in member}, slices, self.links, self.tok_routes, self.tok_in,
                   self.tok_out, self.source, self.entry, dict(self.routes))
        hp.stats = self.stats(hp, cols)
        return hp

    def stats(self, hp: HPlan, cols: List[Column]) -> dict:
        by_kind = defaultdict(lambda: [0, 0])
        for q, kd in hp.kind.items():
            by_kind[kd][0] += 1
            by_kind[kd][1] += 4 * hp.cap[q]
        avail = defaultdict(lambda: [0, 0])
        for q, kd in self.kind.items():
            avail[kd][0] += 1
            avail[kd][1] += 4 * self.cap[q]
        by_area = defaultdict(lambda: [0, 0, 0, 0])
        for c in cols:
            a = by_area[c.area]
            a[0] += 1
            a[1] += len(c.trunks)
            a[2] += sum(len(t.pes) for t in c.trunks)
            a[3] += sum(4 * self.cap[q] for t in c.trunks for q in t.pes)
        return dict(slices=len(hp.slices), holders=len(hp.cap), whole_pes=by_kind["strip"][0],
                    assign_iterations=self.assign_iterations, slices_per_area=self.area_counts,
                    strip_pes=hp.strip[2] * hp.strip[3],
                    used_by_kind={k: dict(pes=v[0], bytes=v[1]) for k, v in sorted(by_kind.items())},
                    available_by_kind={k: dict(pes=v[0], bytes=v[1]) for k, v in sorted(avail.items())},
                    trunks_by_area={k: dict(columns=v[0], trunks=v[1], pes=v[2], bytes=v[3])
                                    for k, v in sorted(by_area.items())},
                    column_kL=sorted({(c.k, c.L) for c in cols}),
                    colors_used=sorted({c for r in hp.routes.values() for c in r}),
                    max_children=max(len(v) for v in self.children.values()),
                    deepest=self.depth(hp))

    def depth(self, hp: HPlan) -> dict:
        """Deepest delivery path (hops, forwards) of any holder to its head."""
        best = (0, 0, None)
        for q in hp.cap:
            hops, fw, a = 0, 0, q
            while True:
                ln = hp.links[a]
                hops += len(ln.path) - 1
                if ln.parent is None:
                    break
                fw += 1
                a = ln.parent
            best = max(best, (hops, fw, q))
        return dict(hops=best[0], forwards=best[1], pe=list(best[2]))

    # ---------------------------------------------------------------- routing
    def _free(self, pes: Sequence[PE], who: str) -> int:
        for c in USER:
            if c not in AVOID and all(c not in self.used[q] for q in pes):
                return c
        why = {}
        for c in USER:
            if c in AVOID:
                continue
            q = next(q for q in pes if c in self.used[q])
            why[c] = f"{q}: " + ("host" if c in self.host.get(q, ()) else self.owner.get((q, c), "?"))
        raise RuntimeError(f"no color free along {who} ({len(pes)} PEs): first use per color {why}")

    def _put(self, pe: PE, c: int, rx: str, tx: str, who: str):
        old = self.routes[pe].get(c)
        if old is not None:
            raise RuntimeError(f"{pe} color {c}: {old} vs {(rx, tx)} ({who})")
        # the test's timing copy of the token (region 0's cells and heads) exists in the test build only
        assert c not in self.host.get(pe, ()) or pe in self.test_only, (pe, c, who)
        self.routes[pe][c] = (rx, tx)
        self.used[pe].add(c)
        self.owner[(pe, c)] = who

    def _place(self, path: List[PE], c: int, who: str):
        for k, a in enumerate(path):
            rx = "RAMP" if k == 0 else OPP[_dir(path[k - 1], a)]
            tx = "RAMP" if k == len(path) - 1 else _dir(a, path[k + 1])
            self._put(a, c, rx, tx, who)

    def _tree(self, name: str, src: PE, edges: Dict[PE, List[PE]], sinks: Set[PE],
              color: Optional[int] = None) -> int:
        """A multicast route on one color from src (RAMP) along edges (parent -> neighbour children),
        RAMP at the sinks; branches without a sink are left out."""
        order, todo = [src], [src]
        while todo:
            a = todo.pop()
            for b in edges.get(a, []):
                order.append(b)
                todo.append(b)
        live = set()
        for a in reversed(order):
            if a in sinks or any(b in live for b in edges.get(a, [])):
                live.add(a)
        edges = {a: [b for b in edges.get(a, []) if b in live] for a in order if a in live}
        pes, par = [a for a in order if a in live], {}
        for a in pes:
            for b in edges[a]:
                par[b] = a
        c = color if color is not None else self._free(pes, name)
        rt = {}
        for a in pes:
            rx = "RAMP" if a == src else OPP[_dir(par[a], a)]
            tx = (["RAMP"] if a in sinks and a != src else []) + [_dir(a, b) for b in edges.get(a, [])]
            self._put(a, c, rx, ",".join(tx), name)
            rt[a] = (rx, ",".join(tx))
        self.tok_routes.append((name, c, src, rt))
        return c

    def _resend(self, pe: PE, c: int):
        assert pe not in self.tok_out, (pe, "re-sends twice")
        self.tok_out[pe] = c

    def _token_trees(self, member: Set[PE], sx0: int, sy0: int, sw: int, sh: int):
        """The strip tree on TOKEN from the vocabulary head's argmax root (+ the test's timing copy to
        the heads); per column one route from its re-sending strip PE; lm_head rows and trunks."""
        hx0, hy0 = self.head_xy
        g = self.lp.g
        ey = hy0 + g.YH
        assert sy0 <= ey < sy0 + sh, "the token enters the strip on the vocabulary head's head row"
        self.source, self.entry = (hx0 + g.XR, ey), (sx0 + sw - 1, ey)
        edges: Dict[PE, List[PE]] = defaultdict(list)
        row = _straight(self.source, self.entry)
        for a, b in zip(row, row[1:]):
            edges[a].append(b)
        for x in range(sx0 + sw - 1, sx0, -1):
            edges[(x, ey)].append((x - 1, ey))
        for x in range(sx0, sx0 + sw):
            for y in range(ey, sy0, -1):
                edges[(x, y)].append((x, y - 1))
            for y in range(ey, sy0 + sh - 1):
                edges[(x, y)].append((x, y + 1))
        for x, hd in zip(self.HX, self.heads):          # test only: the timing copy up the lanes
            path = _straight((x, sy0), hd)
            for a, b in zip(path, path[1:]):
                edges[a].append(b)
            self.test_only |= set(path[1:])
        strip = {(x, y) for x in range(sx0, sx0 + sw) for y in range(sy0, sy0 + sh)} & member
        self._tree("token: strip", self.source, edges, strip | set(self.heads), color=TOKEN)
        for q in strip:
            self.tok_in[q] = TOKEN
        for c in self.cols:
            if not c.trunks or c.area == "lm_head":
                continue
            ms = [q for t in c.trunks for q in t.pes]
            att = [t.attach for t in c.trunks]
            above = c.pes[0][1] < sy0
            src = min(att, key=lambda q: q[1]) if above else max(att, key=lambda q: q[1])
            far = max(ms, key=lambda q: abs(q[1] - src[1]))
            path = _straight(src, far)
            e = {a: [b] for a, b in zip(path, path[1:])}
            col = self._tree(f"token: {c.name}", src, e, set(ms))
            self._resend(src, col)
            for q in ms:
                self.tok_in[q] = col
        lm_rows: Dict[int, List[Trunk]] = defaultdict(list)
        for c in self.cols:
            if c.area == "lm_head":
                for t in c.trunks:
                    lm_rows[t.attach[1]].append(t)
        for r, ts in sorted(lm_rows.items()):
            att = max((t.attach for t in ts), key=lambda q: q[0])   # the strip PE nearest the head re-sends
            roots = [t.pes[0] for t in ts]
            path = _straight(att, max(roots, key=lambda q: q[0]))
            e = {a: [b] for a, b in zip(path, path[1:])}
            col = self._tree(f"token: lm row {r}", att, e, set(roots))
            self._resend(att, col)
            for t in ts:
                self.tok_in[t.pes[0]] = col
                if len(t.pes) > 1:
                    e = {a: [b] for a, b in zip(t.pes, t.pes[1:])}
                    ct = self._tree(f"token: lm trunk {t.pes[0]}", t.pes[0], e, set(t.pes[1:]))
                    self._resend(t.pes[0], ct)
                    for q in t.pes[1:]:
                        self.tok_in[q] = ct


# ----------------------------------------------------------------------------------------------
# Checks, layout text, spec
# ----------------------------------------------------------------------------------------------

def walk(routes: Dict[PE, Dict[int, Tuple[str, str]]], src: PE, c: int) -> List[PE]:
    """PEs whose RAMP a wavelet sent from src's RAMP on color c reaches."""
    out, todo, seen = [], [(src, "RAMP")], set()
    while todo:
        pe, came = todo.pop()
        rx, tx = routes[pe][c]
        assert rx == came and pe not in seen, (pe, c, rx, came)
        seen.add(pe)
        for d in tx.split(","):
            if d == "RAMP":
                if pe != src:
                    out.append(pe)
                continue
            dx, dy = DIRS[d]
            todo.append(((pe[0] + dx, pe[1] + dy), OPP[d]))
    return out


def verify(hp: HPlan) -> Dict[str, int]:
    """Every link reaches exactly its parent's RAMP; every holder and head gets the token on its color."""
    for ch, ln in hp.links.items():
        want = ln.parent if ln.parent is not None else ln.path[-1]
        assert walk(hp.routes, ch, ln.color) == [want], (ch, ln.kind, ln.color, want)
    got = defaultdict(set)
    for name, c, src, rt in hp.tok_routes:
        for q in walk(hp.routes, src, c):
            got[q].add(c)
    for q in hp.cap:
        assert hp.tok_in[q] in got[q], (q, hp.tok_in[q])
    for q in hp.heads:
        assert TOKEN in got[q], q
    return dict(links=len(hp.links), token_routes=len(hp.tok_routes))


def emit_layout(hp: HPlan, prog_dir: str, NT: int, gap: int = 0) -> str:
    tiles: Dict[object, List[PE]] = defaultdict(list)
    for q, cap in hp.cap.items():
        tiles[("holder", cap, hp.links[q].color, hp.tok_in[q], hp.tok_out.get(q, -1))].append(q)
    for q in hp.heads:
        tiles[("head",)].append(q)
    tiles[("source",)].append(hp.source)
    busy = set(hp.cap) | set(hp.heads) | {hp.source}
    for x in range(hp.W):
        for y in range(hp.H):
            if (x, y) not in busy:
                tiles[("idle",)].append((x, y))

    def tile_stmt(key, xy):
        mp = f"memcpy.get_params({xy.split(',')[0].strip()})"
        if key[0] == "holder":
            _, cap, up, tin, tout = key
            return (f'@set_tile_code({xy}, "{prog_dir}/holder.csl", .{{ .memcpy_params = {mp}, .NTAB = {cap}, '
                    f".tok_c = {tin}, .tok_fwd = {'true' if tout >= 0 else 'false'}, .tok_out_c = {max(tout, 0)}, "
                    f".up_c = {up}, .res = RES_HOLDER, .stamp = true }});")
        if key[0] == "head":
            return (f'@set_tile_code({xy}, "{prog_dir}/head12.csl", .{{ .memcpy_params = {mp}, .NT = NT, '
                    f".tok_c = {TOKEN}, .lane_c = {LANE}, .res = RES_HEAD }});")
        if key[0] == "source":
            return (f'@set_tile_code({xy}, "{prog_dir}/hsource.csl", .{{ .memcpy_params = {mp}, .NT = NT, '
                    f".tok_c = {TOKEN}, .res = RES_SRC, .gap = GAP }});")
        return f'@set_tile_code({xy}, "{prog_dir}/hidle.csl", .{{ .memcpy_params = {mp} }});'

    tdecl, tloops = _run_loops("TC", tiles, tile_stmt)
    kinds: Dict[object, List[PE]] = defaultdict(list)
    for q, byc in hp.routes.items():
        for c, (rx, tx) in byc.items():
            kinds[(c, rx, tx)].append(q)

    def route_stmt(key, xy):
        c, rx, tx = key
        return f"@set_color_config({xy}, @get_color({c}), .{{ .routes = .{{ .rx = .{{{rx}}}, .tx = .{{{tx}}} }} }});"

    rdecl, rloops = _run_loops("RT", kinds, route_stmt)
    st = {k: hp.stats[k] for k in ("slices", "holders", "whole_pes", "colors_used")}
    L = [f"// GENERATED by gen/embed_holders.py ({hp.name}) — do not edit; regenerate instead.",
         "// Embedding holders, standalone test (docs/embedding.md §9): every holder at its floorplan place",
         "// (csl/embed/holder.csl stands in for its host program), region 0's heads (csl/embed/head12.csl), the",
         "// token source at the vocabulary head's argmax root (csl/embed/hsource.csl); every other PE idle.",
         f"// {st}", "",
         f"const W: u16 = {hp.W};", f"const H: u16 = {hp.H};", f"const NT: u16 = {NT};",
         f"const GAP: u32 = {gap};   // source: cycles between tokens (0: the host paces by reading the heads)",
         f"const RES_HOLDER = {_struct(RES_HOLDER)};", f"const RES_HEAD = {_struct(RES_HEAD)};",
         f"const RES_SRC = {_struct(RES_SRC)};", *tdecl, *rdecl, "",
         'const memcpy = @import_module("<memcpy/get_params>", .{ .width = W, .height = H });', "",
         "layout {", "  @set_rectangle(W, H);", *tloops, *rloops,
         '  @export_name("etab", [*]u32, true);', '  @export_name("erec", [*]u32, true);',
         '  @export_name("f_run", fn()void);', "}"]
    return "\n".join(L) + "\n"


def upload_rects(hp: HPlan) -> List[List[int]]:
    """Holders as rectangles of one tab size (x, y, w, h, NTAB), for the host's H2D / D2H."""
    by: Dict[int, Set[PE]] = defaultdict(set)
    for q, c in hp.cap.items():
        by[c].add(q)
    out = []
    for cap, pes in sorted(by.items()):
        left = set(pes)
        for q in sorted(pes, key=lambda q: (q[1], q[0])):
            if q not in left:
                continue
            x, y = q
            w = 1
            while (x + w, y) in left:
                w += 1
            h = 1
            while all((x + i, y + h) in left for i in range(w)):
                h += 1
            for i in range(w):
                for j in range(h):
                    left.discard((x + i, y + j))
            out.append([x, y, w, h, cap])
    return out


def tok_hops(hp: HPlan) -> Dict[PE, int]:
    """Hops of the token from the source to every PE its routes reach (re-sends count as 0 hops)."""
    nxt = defaultdict(list)
    for name, c, src, rt in hp.tok_routes:
        for a, (rx, tx) in rt.items():
            for d in tx.split(","):
                if d != "RAMP":
                    dx, dy = DIRS[d]
                    nxt[a].append((a[0] + dx, a[1] + dy))
    dist = {hp.source: 0}
    todo = [hp.source]
    while todo:
        a = todo.pop(0)
        for b in nxt[a]:
            if b not in dist:
                dist[b] = dist[a] + 1
                todo.append(b)
    return dist


def spec_of(hp: HPlan, NT: int, V: int) -> dict:
    th = tok_hops(hp)
    index = {q: (s, i) for s, o in enumerate(hp.slices) for i, q in enumerate(o)}

    def parent_index(q):
        ln = hp.links[q]
        return -1 if ln.parent is None else index[ln.parent][1]
    return dict(name=hp.name, W=hp.W, H=hp.H, NT=NT, V=V, strip=list(hp.strip), HX=hp.HX,
                heads=[list(q) for q in hp.heads], source=list(hp.source), entry=list(hp.entry), lane=LANE,
                token=TOKEN, stats=hp.stats,
                slices=[dict(pes=[list(q) for q in o], parent=[parent_index(q) for q in o],
                             color=[hp.links[q].color for q in o], cap=[hp.cap[q] for q in o],
                             kind=[hp.kind[q] for q in o],
                             hops=[len(hp.links[q].path) - 1 for q in o], tok_hops=[th[q] for q in o])
                        for o in hp.slices],
                head_tok_hops=[th[q] for q in hp.heads], rects=upload_rects(hp))


# ----------------------------------------------------------------------------------------------
# The two builds
# ----------------------------------------------------------------------------------------------

def need_words(V: int, raws: Sequence[int]) -> List[int]:
    """Record words per slice: 6 per row + 8 per raw row (host/embed_pack12.py)."""
    return [REC_WORDS * V + RAW_WORDS * r for r in raws]


def production(V: int, raws: Sequence[int]) -> Planner:
    from gen import floorplan as F
    from gen import lmhead as LM
    from gen.mlp import plan_from_json
    fp = F.get("v3")
    p = plan_from_json(json.loads((ROOT / "tools/data/wafer4-plan.json").read_text()))
    lp = LM.plan(LM.Geometry(**LM.PROD))
    link = json.loads((ROOT / "tools/data/sram-region-prod.json").read_text())
    lm_ends = dict(cell=44_304, head=12_640, rowend=19_792)       # docs/lmhead.md §2 (framework/tools/sram_classes.py)
    spare = spare_production(link, lm_ends, softmax_end=16_000)   # page softmax PE: assumption (docs §9.2)
    return Planner(fp, p, lp, spare, need_words(V, raws))


def reduced_floorplan(p, lg, regions: int = 2):
    """Region 0 above a 6-row strip, a second region below it (regions = 2), the strip 8 columns wider
    than the regions (an extras area east of region 0's heads), the vocabulary head east of the strip."""
    from gen import floorplan as F
    RW, RH = p.RW, p.H + 1
    top, mid, bot, gap = 2, 6, 2, 8
    ys = (top, top + RH + mid)
    W2 = RW + gap
    M = F.Rect("middle strip", 0, ys[0] + RH, W2, mid)
    T = F.Rect("top strip", 0, 0, RW, top)
    B = F.Rect("bottom strip", 0, ys[1] + RH, RW, bot)
    head_xy = (W2, M.y + M.h // 2 - lg.YH)
    Hh = ys[1] + RH + bot if regions == 2 else max(M.y + M.h, head_xy[1] + lg.H)
    origins = ((0, ys[0]), (0, ys[1]))[:regions]
    fp = F.Floorplan("reduced" if regions == 2 else "reduced1", f"region 0 above a 6-row strip, {regions - 1} below",
                     origins, (W2, Hh), (), (T, M, B)[:3 if regions == 2 else 2], (("middle strip",),) * regions,
                     geom=F.RegionGeometry(RW=RW, RH=RH, XA=p.XA, YH=p.YH))
    return fp, head_xy


def reduced(V: int, raws: Sequence[int], regions: int = 2) -> Planner:
    from gen import lmhead as LM
    from gen.mlp import plan_from_json
    p = plan_from_json(json.loads((ROOT / "debug/eh/region-small/plan.json").read_text()))
    lg = LM.Geometry(C=4, K=16, R=40, M=4, D=64, V=160)
    fp, head_xy = reduced_floorplan(p, lg, regions)
    b = p.band
    return Planner(fp, p, LM.plan(lg), spare_reduced(), need_words(V, raws), head_xy=head_xy, k_max=3,
                   L_strip=3, L_max=2, L_lm=3, lanes_per_half=1, page_cols=(b.XB + 1, b.XB + 10))


@dataclass
class MiniBand:
    XB: int
    ys: Tuple[int, ...]
    W: int = 4                           # state columns
    SR: int = 4                          # state rows per band (the rest idle)


@dataclass
class MiniRegion:
    """A synthetic region with the production's column kinds at a tenth of its size (no programs):
    heads x = 0, 1 and 8, 9, row ends x = 2, the band column x = 3, state columns 4..7 (GDN-row pages
    in 5..7, their softmax PE at 6), bands of 7 rows (4 state, 3 idle) on both sides of the head row."""
    RW: int = 10
    H: int = 14
    YH: int = 7
    XR: int = 2
    XA: int = -1
    has_attn: bool = False
    band: MiniBand = field(default_factory=lambda: MiniBand(3, (0, 8)))
    head_cls: List[int] = field(default_factory=lambda: [0, 0, -1, -1, -1, -1, -1, -1, 0, 0])


def mini(V: int, raws: Sequence[int]) -> Planner:
    """The simulator's build (~700 PEs, simfab runs ~0.8M tile-cycles/s per thread): two mini regions
    around a 6-row strip with 4 extras columns, a 5 x 21 vocabulary head; every holder kind and tree
    shape of the production plan, no host colors but the head's."""
    from gen import floorplan as F
    from gen import lmhead as LM
    p = MiniRegion()
    RW, RH = p.RW, p.H + 1
    top, mid, bot, gap = 1, 6, 1, 4
    ys = (top, top + RH + mid)
    W2 = RW + gap
    M = F.Rect("middle strip", 0, ys[0] + RH, W2, mid)
    lg = LM.Geometry(C=4, K=16, R=20, M=4, D=64, V=80)
    fp = F.Floorplan("mini", "two mini regions around a 6-row strip", ((0, ys[0]), (0, ys[1])),
                     (W2, ys[1] + RH + bot), (), (F.Rect("top strip", 0, 0, RW, top), M), (("middle strip",),) * 2,
                     geom=F.RegionGeometry(RW=RW, RH=RH, XA=0, YH=p.YH))
    spare = dict(strip=40, rowend=28, normroot=40, state=16, gdn_idle=40, softmax=34, lm_cell=13, lm_head=34,
                 lm_rowend=28)
    return Planner(fp, p, LM.plan(lg), spare, need_words(V, raws), head_xy=(W2, M.y + M.h // 2 - lg.YH),
                   k_max=3, L_strip=2, L_max=2, L_lm=2, lanes_per_half=1, page_cols=(5, 8), page_softmax=1,
                   host_regions=False, lm_depth=2, lm_margin=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reduced", action="store_true", help="the simulator's reduced wafer (debug/eh/region-small)")
    ap.add_argument("--regions", type=int, default=2, help="reduced: 2 (one region above the strip, one below) or 1")
    ap.add_argument("--mini", action="store_true", help="the simulator's build: synthetic mini regions (MiniRegion)")
    ap.add_argument("--V", type=int, default=248_320, help="vocabulary rows (reduced: device rows)")
    ap.add_argument("--raws", help="json list: raw rows per slice (host/embed_pack12.py raws); default 0.3 %%")
    ap.add_argument("--NT", type=int, default=32)
    ap.add_argument("--gap", type=int, default=0, help="source: cycles between tokens (simulator builds)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = 4 if a.mini else (16 if a.reduced else 320)
    raws = json.loads(Path(a.raws).read_text()) if a.raws else [int(0.003 * a.V) + 1] * S
    pl = mini(a.V, raws) if a.mini else (reduced(a.V, raws, a.regions) if a.reduced else production(a.V, raws))
    hp = pl.build()
    chk = verify(hp)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prog_dir = os.path.relpath(ROOT / "csl" / "embed", out)
    (out / "layout.csl").write_text(emit_layout(hp, prog_dir, a.NT, a.gap))
    spec = spec_of(hp, a.NT, a.V)
    spec["checks"], spec["gap"] = chk, a.gap
    (out / "spec.json").write_text(json.dumps(spec) + "\n")
    print(json.dumps(dict(out=str(out), W=hp.W, H=hp.H, stats=hp.stats, checks=chk, rects=len(spec["rects"])),
                     indent=1))


if __name__ == "__main__":
    main()
