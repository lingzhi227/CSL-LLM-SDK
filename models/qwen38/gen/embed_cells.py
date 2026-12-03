#!/usr/bin/env python3
"""Embedding holders on a production placement with memcpy-free cell holders (WSE-3, SDK 2.10.1).
Design and numbers: docs/embedding.md §10. The table's 12-bit records (host/embed_pack12.py) live in:

  cells        every memcpy-free region cell gives CELL_WORDS of tab (csl/mlp/cell.csl EMBED role, its words
               appended to the cells' load stream);
  spare words  the regions' non-cell PEs (row ends, GDN state and idle PEs, slot pages' softmax PEs) and the
               lm_head's PEs, as in docs/embedding.md §9;
  whole PEs    the placement's embedding rectangles (gen/floorplan.py, `embedding *`) and the idle gap column
               between the two region columns.

Slice s (channels 16s .. 16s + 15) is decoded by region 0's head s at (x_s, y_h). Its tree:

  home         region 0's whole column x_s: the lane top is the cell next to the head, its words go one hop on
               LANE (13) into it. East slices (x_s east of the row ends) take their lane from the north: the
               north arm and the top-strip whole PEs above it are the primary chain, the south arm hangs off
               the lane top by a link through the head (the only colors free along every cell column of
               region 0 are 9 and 13). West slices take it from the south: the south arm and the middle-strip
               whole PEs below it, then region 3's north arm column x_s, hung off the chain's last PE by one
               link straight through the middle strip's band PEs (the one route the embedding takes through a
               KV band: one of CROSS_COLORS, the colors the far pools hold there), region 3's south arm off
               that column's top through region 3's head; the north arm hangs off the lane top through the head.
  extras       areas: every other cell quadrant and non-cell column group of the four regions, each walked in
               snake order (columns, with the whole-PE rows that extend them: top strip, middle strip, the rows
               under the MTP region); a slice takes a run of an area and the run's T flow joins the slice's
               home along one row (on a row its home has; through the regions' middle columns only the GDN idle
               rows have colors). lm_head column halves hang off the east column of the region-1 / region-2
               areas (as §9's lm trunks), their links along their root rows.
  token        one tree per row zone (top regions' north arms with the top strip, their south arms with the
               middle strip, the bottom regions' north and south arms): from the vocabulary head's argmax root
               along its column to a spine row, the spine across the wafer, and up / down every column that has
               holders in the zone. The source sends the token once per zone color. The test's timing copy to
               region 0's heads extends the north zone's branches by one hop (test build only).

Colors: every route takes the first color free on every PE of its path against the host routes (every
region's routes, the placement's hand-offs with the vocabulary head as the last hop, the lm_head's, the
placement's reserved strip routes); KV bands and the MTP region are closed to the embedding except the west
slices' crossing links (one color, reported for the KV pools' plan).

    python3 gen/embed_cells.py --region-plan debug/ch/region-mcfree/plan.json --out debug/ch/v3pb16
    python3 gen/embed_cells.py --mini --V 120 --out debug/ch/m       # the simulator's build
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
from gen.embed import DIRS, OPP, _dir, _run_loops, _straight, _struct, snake  # noqa: E402,F401
from gen import embed_holders as EH  # noqa: E402

PE = Tuple[int, int]
# With run-time routes (RT_KINDS) the module carries ~760 B of route code (csl/lib/embed_holder.csl set_route: one
# call site per direction, which tile_config.color_config needs comptime), so the tabs shrink (measured with
# framework/tools/mini_link.py on the b16 region, 512 B of stack kept):
CELL_WORDS_RT = 248              # the fullest memcpy-free cell with the role: 47,628 B + (248 + EMBED_NRT) words
IDLE_WORDS_RT = 10_512           # csl/mlp/idle_holder.csl (GDN idle, whole and gap PEs): 6,572 B + (10,512 + 5) words
CELL_WORDS = 432                 # tab words of a memcpy-free cell: the fullest cell's room above its code (3,680 B)
                                 # - 512 B of stack - the role's 1,408 B (measured, docs/embedding.md §10.1)
LANE = 13
MEMCPY_COLORS = {20, 21, 22, 23}
from gen.mlp import EMBED_NRT  # noqa: E402  (route-table words of a PE with the holder module)
# The colors the KV far pools leave free in the middle-strip bands the west slices' crossing links pass
# (x 8 .. 159, rows 565 .. 608: tools/data/v3p-final-b16-bands.json reserved_routes "emb-xband", docs/kv-pages.md
# §8). A crossing link takes one of them, first in this order (8 is the token's, 13 the lane's: rarely free).
CROSS_COLORS = (12, 16, 17, 8, 13)
T_REACH = 545                   # rows a T flow may turn away from its run (CellPlanner.run_root3: 60 first)
# Holder kinds whose PEs set their embedding routes at run time from their tab (csl/lib/embed_holder.csl NRT;
# docs/embedding.md §11): every PE of these kinds runs the module, holder or not, at most 2 NRT embedding routes
# each; the layout routes none of them there (it holds their colors in teardown), so the embedding adds no
# program variety.
RT_KINDS = ("cell", "whole", "gap", "gdn_idle")
USER = tuple(range(20))
RES_SRC = dict(oq0=2, oq1=3, oq2=4, oq3=5, ut=2, t_sent=8)


def spare_words(link: dict, lm_ends: Dict[str, int], softmax_end: int, cell_words: int = CELL_WORDS) -> Dict[str, int]:
    s = EH.spare_production(link, lm_ends, softmax_end)
    s.update(cell=cell_words, whole=EH.WHOLE_WORDS, gap=EH.WHOLE_WORDS)
    return s


def step_path(a: PE, b: PE, closed: Set[PE] = frozenset()) -> List[PE]:
    """a -> b: straight if they share a row or a column, else an L: down / up a's column to b's row, then along
    it, or along a's row first if the first L crosses a closed PE."""
    if a[0] == b[0] or a[1] == b[1]:
        return _straight(a, b)
    for corner in ((a[0], b[1]), (b[0], a[1])):
        path = _straight(a, corner) + _straight(corner, b)[1:]
        if not any(q in closed for q in path):
            return path
    return path


def polyline(pes: Sequence[PE]) -> List[PE]:
    """The path through consecutive PEs of a list."""
    out = [pes[0]]
    for a, b in zip(pes, pes[1:]):
        out += step_path(a, b)[1:]
    return out


def chain(pes: List[PE], L: int) -> List[Tuple[PE, PE, List[PE]]]:
    """(child, parent, path) of a trunk/member chain along pes (pes[0] the root; consecutive PEs collinear)."""
    out = []
    for q in range(1, len(pes)):
        g, i = divmod(q, L)
        tgt = g * L if i else (g - 1) * L
        out.append((pes[q], pes[tgt], polyline(list(reversed(pes[tgt:q + 1])))))
    return out


def run_tree(run: List[PE], m: int, L: int, closed: Set[PE] = frozenset()) -> List[Tuple[PE, PE, List[PE]]]:
    """(child, parent, path) of a run's tree, rooted at run[m]: per column of the run, a chain from the member
    nearest the root's row up and down the column; the column roots chained along that row outward from the
    root's column (a run is ~7 columns of ~272 cells: ~40 forwards deep instead of ~len / L)."""
    root = run[m]
    yr = root[1]
    cols: Dict[int, List[PE]] = defaultdict(list)
    for q in run:
        cols[q[0]].append(q)
    xs = sorted(cols)
    croot = {}
    out = []
    for x in xs:
        ms = cols[x]
        r = root if x == root[0] else min(ms, key=lambda q: (abs(q[1] - yr), q[1]))
        croot[x] = r
        up = sorted((q for q in ms if q[1] < r[1]), key=lambda q: -q[1])
        dn = sorted((q for q in ms if q[1] > r[1]), key=lambda q: q[1])
        for arm in (up, dn):                 # each arm its own chain, its first PE linked to the column root
            if arm:
                out.append((arm[0], r, step_path(arm[0], r, closed)))
                out += chain2(arm, L)
    i0 = xs.index(root[0])
    for j in range(i0 + 1, len(xs)):
        a, b = croot[xs[j]], croot[xs[j - 1]]
        out.append((a, b, step_path(a, b, closed)))
    for j in range(i0 - 1, -1, -1):
        a, b = croot[xs[j]], croot[xs[j + 1]]
        out.append((a, b, step_path(a, b, closed)))
    return out


def chain2(pes: List[PE], L: int, L2: int = 4) -> List[Tuple[PE, PE, List[PE]]]:
    """A two-level chain: groups of L * L2 PEs, each a chain (period L) rooted at its first PE, and the group
    roots chained to each other. Depth ~ n / (L * L2) + L2 instead of n / L, at one more color (the group
    roots' links run through the group before them)."""
    G = L * L2
    out = []
    for g0 in range(0, len(pes), G):
        out += chain(pes[g0:g0 + G], L)
        if g0:
            out.append((pes[g0], pes[g0 - G], polyline(list(reversed(pes[g0 - G:g0 + 1])))))
    return out


@dataclass
class Piece:
    """A chain of holders hung off `parent` by the link `link` (pes[0] -> parent), or the lane top (parent None)."""
    pes: List[PE]
    parent: Optional[PE]
    link: List[PE]
    kind: str


@dataclass
class Area:
    name: str
    zone: str
    path: List[PE]                       # snake order (columns, extension rows included)
    rows: Set[int]                       # rows of its cells (T-flow roots)
    x0: int
    x1: int


@dataclass
class LmCol:
    """A half of an lm_head column in a zone: its holders from the root outward, the attach PEs."""
    name: str
    pes: List[PE]
    attach: List[PE]
    L: int
    ptr: int = 0
    trunks: List[Tuple[List[PE], PE]] = field(default_factory=list)


class CellPlanner(EH.Planner):
    """The holder plan on a placement (gen/floorplan.Placement) with memcpy-free cell holders."""

    def __init__(self, pl, p, lp, spare: Dict[str, int], need_words: Sequence[int], host: Dict[PE, Set[int]],
                 blocked: Set[PE], head_xy: PE, L_home: int = 4, L_area: int = 4, L_lm: int = 4, lm_depth: int = 2,
                 gap_column: bool = True, region3_south: bool = True, head_margin: int = 3, L_mid: int = 2,
                 kinds: Optional[Sequence[str]] = None, zone_colors: Optional[Sequence[int]] = None,
                 cross_colors: Sequence[int] = CROSS_COLORS, rt_routes: bool = True,
                 split_row: Optional[int] = None):
        self.pl, self.fp, self.p, self.lp, self.spare = pl, pl.fp, p, lp, spare
        self.need = list(need_words)
        self.host = host
        self.blocked = set(blocked)
        self.cross: Set[PE] = set()                  # blocked PEs the west crossing links may pass
        self.head_xy = head_xy
        self.L_home, self.L_area, self.L_lm, self.lm_depth, self.L_mid = L_home, L_area, L_lm, lm_depth, L_mid
        self.gap_column, self.region3_south, self.head_margin = gap_column, region3_south, head_margin
        self.kinds = set(kinds) if kinds else None       # holder kinds to use (None: all)
        self.fixed_zone_colors = list(zone_colors) if zone_colors else None
        self.cross_colors = tuple(cross_colors)          # the only colors a route through a KV band may take
        self.rt_routes = rt_routes                       # RT_KINDS PEs: routes from their tabs
        # whole PEs between the region rows (the middle strip) above split_row extend the top regions' south arms,
        # those at and below it the bottom regions' north arms (None: each arm takes the contiguous whole PEs)
        self.split_row = split_row
        self.rt_pos: Dict[PE, str] = {}                  # the PEs with run-time routes -> their kind
        self.used: Dict[PE, Set[int]] = defaultdict(set, {q: set(c) for q, c in host.items()})
        self.cap: Dict[PE, int] = {}
        self.kind: Dict[PE, str] = {}
        self.links: Dict[PE, EH.Link] = {}
        self.routes: Dict[PE, Dict[int, Tuple[str, str]]] = defaultdict(dict)
        self.test_only: Set[PE] = set()
        self.owner: Dict[Tuple[PE, int], str] = {}
        self._page_cols = (-1, -1)                   # no GDN-row KV pages on the production placements
        self.page_softmax = 4
        self.zone_map: Dict[PE, str] = {}           # holders outside the regions: their area's zone
        self.head_tok: Dict[PE, int] = {}           # test only: the color each head gets the timing copy on

    # ---------------------------------------------------------------- inventory
    def inventory(self):
        p, fp = self.p, self.fp
        RH = p.H + 1
        self.region_of: Dict[PE, Tuple[int, int, int]] = {}
        for k, (ox, oy) in enumerate(fp.origins):
            for xr in range(p.RW):
                for yr in range(RH):
                    q = (ox + xr, oy + yr)
                    self.region_of[q] = (k, xr, yr)
                    if p.head_cls[xr] >= 0 and yr != p.YH:
                        self._set(q, "cell")
                    else:
                        kd = self.region_kind(xr, yr)
                        if kd and self.spare[kd] >= EH.HDR_WORDS + EH.CHILD_WORDS + EH.REC_WORDS:
                            self._set(q, kd)
        for r in self.pl.embed_rects():
            for x in range(r.x, r.x + r.w):
                for y in range(r.y, r.y + r.h):
                    self._set((x, y), "whole")
        if self.gap_column:                          # the idle column between the region columns
            xg = fp.origins[0][0] + p.RW
            for y in range(fp.extent[1]):
                q = (xg, y)
                if q not in self.cap and not any(b.contains(xg, y) for b in self.band_rects()) and \
                        not any(r.contains(xg, y) for r in self.pl.reserved if not r.name.startswith("embedding")):
                    self._set(q, "gap")
        hx0, hy0 = self.head_xy
        g = self.lp.g
        for j in range(g.W):
            for yy in range(g.H):
                q = (hx0 + j, hy0 + yy)
                self._set(q, "lm_rowend" if j == g.XR else ("lm_head" if yy == g.YH else "lm_cell"))
        if self.rt_routes:
            self.rt_pos = {q: kd for q, kd in self.kind.items() if kd in RT_KINDS}

    def _put(self, pe: PE, c: int, rx: str, tx: str, who: str):
        super()._put(pe, c, rx, tx, who)
        if pe in self.rt_pos and len(self.routes[pe]) >= 2 * EMBED_NRT:   # its route table is full
            self.used[pe] |= set(USER)

    def test_route(self, q: PE, c: int) -> bool:
        """The test's timing copy of the token into region 0's head q (standalone layout only): q's own copy
        color. Another head's copy color at q is a real embedding link through the head (b16-session-hw-002 hung
        on 84 of those, dropped when any head's color counted)."""
        return q in self.test_only and self.head_tok.get(q) == c

    def rt_info(self) -> Dict[str, object]:
        """The run-time-route PEs after build(): pos {PE: kind}, nrt (route-table words), cap {kind: NTAB}, mask
        {kind: every color the kind's PEs route}, teardown {PE: mask - its host colors} (the colors the wafer's
        layout holds in teardown at the PE: every one it may route), test {PE: colors of test-only routes}."""
        mask: Dict[str, int] = defaultdict(int)
        for q, kd in self.rt_pos.items():
            for c in self.routes.get(q, {}):
                mask[kd] |= 1 << c
        teardown = {}
        for q, kd in self.rt_pos.items():
            m = mask[kd]
            for c in self.host.get(q, ()):
                m &= ~(1 << c)
            teardown[q] = m
        test = {q: {c for c in self.routes.get(q, {}) if self.test_route(q, c)} for q in self.rt_pos}
        return dict(pos=dict(self.rt_pos), nrt=EMBED_NRT, cap={kd: self.spare[kd] for kd in set(self.rt_pos.values())},
                    mask=dict(mask), teardown=teardown, test={q: s for q, s in test.items() if s})

    def _set(self, q: PE, kind: str):
        if self.kinds is None or kind in self.kinds:
            self.cap[q], self.kind[q] = self.spare[kind], kind

    def band_rects(self):
        return [b.rect() for b in self.pl.bands]

    def holder(self, q: PE) -> bool:
        return q in self.cap

    # ---------------------------------------------------------------- homes
    def homes(self) -> List[List[Piece]]:
        p, fp = self.p, self.fp
        ox0, oy0 = fp.origins[0]
        RH = p.H + 1
        XR = ox0 + p.XR
        below_region = [(ox, oy) for ox, oy in fp.origins if ox == ox0 and oy > oy0]
        out = []
        for xr in range(p.RW):
            if p.head_cls[xr] < 0:
                continue
            x = ox0 + xr
            head = (x, oy0 + p.YH)
            north = [(x, oy0 + y) for y in range(p.YH - 1, -1, -1)]
            south = [(x, oy0 + y) for y in range(p.YH + 1, RH)]
            above = []
            for y in range(oy0 - 1, -1, -1):
                if self.kind.get((x, y)) in ("whole", "gap"):
                    above.append((x, y))
                else:
                    break
            below = []
            for y in range(oy0 + RH, fp.extent[1]):
                if self.kind.get((x, y)) in ("whole", "gap") and (x, y) not in self.region_of and \
                        not self.split_below(y):
                    below.append((x, y))
                else:
                    break
            pieces = []
            if x > XR:                                  # east: the lane from the north
                prim = north + above
                pieces.append(Piece(prim, None, [prim[0], head], "home"))
                arm2 = south
                if self.split_row is not None and below_region:   # the open middle strip (the MTP rectangle as
                    bx, by = below_region[0]                      # holders): down through it into region 3's
                    mid = []                                      # north arm, so the bottom regions' areas can
                    for y in range(oy0 + RH, by):                 # serve this slice too
                        if self.kind.get((x, y)) not in ("whole", "gap") or (x, y) in self.region_of:
                            mid = None
                            break
                        mid.append((x, y))
                    if mid is not None:
                        arm2 = south + mid + [(x, by + y) for y in range(0, p.YH)]
                pieces.append(Piece(arm2, prim[0], [south[0], head, prim[0]], "home2"))
            else:                                       # west: the lane from the south
                prim = south + below
                pieces.append(Piece(prim, None, [prim[0], head], "home"))
                pieces.append(Piece(north + above, prim[0], [north[0], head, prim[0]], "home2"))
                if below_region:                        # straight to the lane top (one link up the column)
                    bx, by = below_region[0]
                    r3n = [(x, by + y) for y in range(0, p.YH)]
                    link = _straight(r3n[0], prim[0])
                    self.cross |= {q for q in link if q in self.blocked}
                    pieces.append(Piece(r3n, prim[0], link, "home3"))
                    if self.region3_south:              # through region 3's head to its north arm's top: one
                        r3s = [(x, by + y) for y in range(p.YH + 1, RH)]    # crossing link per column
                        pieces.append(Piece(r3s, r3n[0], _straight(r3s[0], r3n[0]), "home4"))
            out.append(pieces)
        return out

    # ---------------------------------------------------------------- areas
    def zone_of(self, q: PE) -> str:
        return self.zone_map.get(q) or self.zone_of_row(q[1])

    def split_below(self, y: int) -> bool:
        """A middle-strip row at or below split_row: not for a top region's south arm."""
        M = self.fp.strips[1]
        return self.split_row is not None and self.split_row <= y < M.y + M.h

    def split_above(self, y: int) -> bool:
        """A middle-strip row above split_row: not for a bottom region's north arm."""
        M = self.fp.strips[1]
        return self.split_row is not None and M.y <= y < self.split_row

    def zone_of_row(self, y: int) -> str:
        oy_top = self.fp.origins[0][1]
        oy_bot = max(oy for _, oy in self.fp.origins)
        YH = self.p.YH
        if y < oy_top + YH:
            return "N"
        if y < oy_bot:
            return "S" if y != oy_top + YH else "-"
        return "B" if y < oy_bot + YH else ("BS" if y > oy_bot + YH else "-")

    def areas(self, home_pes: Set[PE]) -> List[Area]:
        p, fp = self.p, self.fp
        RH = p.H + 1
        out = []
        cell_x = [x for x in range(p.RW) if p.head_cls[x] >= 0]
        west = [x for x in cell_x if x < p.XR]
        east = [x for x in cell_x if x > p.XR]
        mid = [x for x in range(p.RW) if p.head_cls[x] < 0]
        # the middle columns in groups of adjacent holder columns (a snake turn across a column without
        # holders, e.g. the GDN band column, finds no color)
        mids, cur = [], []
        for x in mid:
            if any(self.cap.get((fp.origins[0][0] + x, fp.origins[0][1] + y)) for y in range(RH)):
                if cur and x != cur[-1] + 1:
                    mids.append(cur)
                    cur = []
                cur.append(x)
        if cur:
            mids.append(cur)
        groups = [("w", west)] + [(f"m{g[0]}", g) for g in mids] + [("e", east)]
        for k, (ox, oy) in enumerate(fp.origins):
            for arm, ys in (("N", range(p.YH - 1, -1, -1)), ("S", range(p.YH + 1, RH))):
                for gname, xs in groups:
                    cols = []
                    for xr in xs:
                        x = ox + xr
                        col = [(x, oy + y) for y in ys if (x, oy + y) in self.cap and (x, oy + y) not in home_pes
                               and abs(y - p.YH) > self.head_margin]   # the head rows' neighbours: hand-off rows
                        if not col:
                            continue
                        # whole-PE rows that extend the column: above a north arm, below a south arm
                        ext = []
                        rng = range(oy - 1, -1, -1) if arm == "N" else range(oy + RH, fp.extent[1])
                        for y in rng:
                            q = (x, y)
                            if self.kind.get(q) in ("whole", "gap") and q not in home_pes and q not in self.region_of \
                                    and not (self.split_above(y) if arm == "N" else self.split_below(y)):
                                ext.append(q)
                            else:
                                break
                        # the column from the region edge... : extension rows first then the arm, ordered away
                        # from the arm's head row (north arm upward, south arm downward)
                        cols.append((x, col + ext))
                    if not cols:
                        continue
                    path = []
                    for j, (x, col) in enumerate(cols):
                        path += col if j % 2 == 0 else list(reversed(col))
                    rows = {q[1] for _, col in cols for q in col if q in self.region_of}
                    zone = self.zone_of_row(next(iter(rows)))
                    for q in path:
                        self.zone_map[q] = zone
                    out.append(Area(f"r{k}{arm}{gname}", zone, path, rows, cols[0][0], cols[-1][0]))
        if self.gap_column:
            xg = fp.origins[0][0] + p.RW
            for zone in ("N", "S", "B", "BS"):
                mid = [st for st in fp.strips[1:]]          # the middle / bottom strips: closed between bands
                col = [(xg, y) for y in range(fp.extent[1]) if self.kind.get((xg, y)) in ("gap", "whole")
                       and self.zone_of_row(y) == zone and (xg, y) not in home_pes
                       and not any(st.contains(xg, y) for st in mid)]
                if col:
                    out.append(Area(f"gap{zone}", zone, col, {q[1] for q in col}, xg, xg))
        return out

    def lm_columns(self, areas: List[Area]) -> List[LmCol]:
        """Two halves per lm_head column per zone, rooted on a row whose PE at the east edge of the areas is a
        holder of an area (the attach PEs: that PE and the lm_depth - 1 PEs west of it)."""
        hx0, hy0 = self.head_xy
        g = self.lp.g
        yh = hy0 + g.YH
        in_area = {q for a in areas for q in a.path}
        out = []
        for zone in ("N", "S", "B", "BS"):
            zrows = [y for y in range(hy0, hy0 + g.H) if self.zone_of_row(y) == zone and y != yh]
            roots = [y for y in zrows if all((hx0 - 1 - d, y) in in_area for d in range(self.lm_depth))]
            if not roots or not zrows:
                continue
            for j in range(g.W):
                x = hx0 + j
                r = roots[(37 * j) % len(roots)]
                up = [(x, y) for y in range(r, zrows[0] - 1, -1) if y in zrows]
                dn = [(x, y) for y in range(r + 1, zrows[-1] + 1) if y in zrows]
                for nm, pes in (("up", up), ("down", dn)):
                    pes = self._contiguous([q for q in pes if q in self.cap])
                    if pes:
                        att = [(hx0 - 1 - d, pes[0][1]) for d in range(self.lm_depth)]
                        out.append(LmCol(f"lm {x} {zone} {nm}", pes, att, self.L_lm))
        return out

    @staticmethod
    def _contiguous(pes: List[PE]) -> List[PE]:
        out = pes[:1]
        for q in pes[1:]:
            if abs(q[1] - out[-1][1]) != 1:
                break
            out.append(q)
        return out

    # ---------------------------------------------------------------- the plan
    def use(self, q: PE) -> int:
        return max(0, self.cap[q] - EH.HDR_WORDS - 3 * EH.CHILD_WORDS)

    def build(self) -> EH.HPlan:
        p, fp = self.p, self.fp
        self.inventory()
        homes = self.homes()
        S_n = len(homes)
        assert len(self.need) == S_n, (len(self.need), S_n)
        ox0, oy0 = fp.origins[0]
        self.HX = HX = [ox0 + x for x in range(p.RW) if p.head_cls[x] >= 0]
        self.heads = heads = [(x, oy0 + p.YH) for x in HX]
        home_pes = {q for pieces in homes for pc in pieces for q in pc.pes}
        home_rows = [{q[1] for pc in pieces for q in pc.pes} for pieces in homes]
        home_at = [{q[1]: q for pc in pieces for q in pc.pes} for pieces in homes]
        rest = [self.need[s] - sum(self.use(q) for pc in homes[s] for q in pc.pes) for s in range(S_n)]
        areas = self.areas(home_pes)
        lms = self.lm_columns(areas)
        attach_at: Dict[PE, List[LmCol]] = defaultdict(list)
        for c in lms:
            for a in c.attach:
                attach_at[a].append(c)
        self.areas_, self.lms_ = areas, lms
        # free host colors along rows as bitmasks (T-flow root choice)
        blocked = self.blocked

        def mask(q: PE) -> int:
            if q in blocked:
                return 0
            m = 0
            for c in USER:
                if c not in MEMCPY_COLORS and c not in self.host.get(q, ()):
                    m |= 1 << c
            return m
        mcache: Dict[PE, int] = {}

        def path_mask(a: PE, b: PE) -> int:
            m = (1 << 20) - 1
            for q in _straight(a, b):
                v = mcache.get(q)
                if v is None:
                    v = mcache[q] = mask(q)
                m &= v
                if not m:
                    break
            return m

        def compatible(s: int, a: Area) -> bool:
            return bool(a.rows & home_rows[s])

        def dist(s: int, a: Area) -> int:
            x = HX[s]
            return a.x0 - x if x < a.x0 else (x - a.x1 if x > a.x1 else 0)

        def walk_area(a: Area, order: List[Tuple[int, int]], commit: bool):
            for q in a.path:
                for c in attach_at[q]:
                    c.ptr, c.trunks = 0, []
            path, i, out = a.path, 0, {}
            for s, need in order:
                got, run = 0, []
                while got < need:
                    if i >= len(path):
                        return out, (s, need - got)
                    q = path[i]
                    i += 1
                    run.append(q)
                    got += self.use(q)
                    for c in attach_at[q]:
                        if got >= need or c.ptr >= len(c.pes) or len(c.trunks) >= 1:
                            continue
                        m0 = c.ptr
                        while c.ptr < len(c.pes) and got < need:
                            got += self.use(c.pes[c.ptr])
                            c.ptr += 1
                        c.trunks.append((c.pes[m0:c.ptr], q))
                out[s] = run
            return out, None

        # each slice: its areas nearest first, each area taking as many slices as a dry walk serves
        runs: Dict[int, List[Tuple[Area, List[PE]]]] = defaultdict(list)
        left = list(rest)
        # slices can take several areas: fill each slice from its nearest compatible areas, area by area
        def lm_room(a: Area) -> int:          # each lm_head column half once (it attaches at several area PEs)
            cols = {id(c): c for q in a.path for c in attach_at[q]}
            return sum(self.use(m) for c in cols.values() for m in c.pes)
        cap_left = {a.name: sum(self.use(q) for q in a.path) + lm_room(a) for a in areas}
        plan_slices: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        # a run ends on a PE boundary: keep one PE of slack per run
        slack = {a.name: max(self.use(q) for q in a.path) for a in areas}
        for s in sorted(range(S_n), key=lambda s: -left[s]):
            for a in sorted((a for a in areas if compatible(s, a)), key=lambda a: (dist(s, a), a.name)):
                if left[s] <= 0:
                    break
                take = min(left[s], cap_left[a.name] - slack[a.name])
                if take <= 0:
                    continue
                plan_slices[a.name].append((s, take))
                cap_left[a.name] -= take + slack[a.name]
                left[s] -= take
        short = sum(max(0, v) for v in left)
        if short > 0:
            raise SystemExit(f"the holders hold {4e-9 * (sum(rest) - short):.3f} of {4e-9 * sum(rest):.3f} GB beyond "
                             f"the homes: {4e-9 * short:.3f} GB short")
        for a in areas:
            order = plan_slices.get(a.name, [])
            if not order:
                continue
            west = sorted((o for o in order if HX[o[0]] < a.x0), key=lambda o: -HX[o[0]])
            east = sorted((o for o in order if HX[o[0]] > a.x1), key=lambda o: -HX[o[0]])
            inside = [o for o in order if a.x0 <= HX[o[0]] <= a.x1]
            got, f = walk_area(a, west + inside + east, True)
            if f:
                raise SystemExit(f"area {a.name}: out of PEs at slice {f[0]} ({f[1]} words short)")
            for s, run in got.items():
                runs[s].append((a, run))
            for q in a.path:
                for c in attach_at[q]:
                    c.saved = list(c.trunks)
        self.walked = True
        # ---- trees
        children: Dict[PE, List[PE]] = defaultdict(list)

        def add(child: PE, parent: Optional[PE], path: List[PE], kind: str):
            assert child not in self.links, (child, kind)
            self.links[child] = EH.Link(child, parent, path, kind)
            if parent is not None:
                children[parent].append(child)

        tflow_load: Dict[int, int] = defaultdict(int)
        trunks_at: Dict[PE, List[Tuple[LmCol, List[PE]]]] = defaultdict(list)
        for c in lms:
            for pes, att in getattr(c, "saved", []):
                trunks_at[att].append((c, pes))
        # the members are known from the walk: lanes and token trees first, then each run's T flow is routed as it
        # is chosen (against everything placed so far), then the chains
        member = {q for pieces in homes for pc in pieces for q in pc.pes}
        for s in range(S_n):
            for a_, run in runs[s]:
                member |= set(run)
                for q in run:
                    for lc, pes in trunks_at[q]:
                        member |= set(pes)
        for s in range(S_n):
            for pc in homes[s]:
                if pc.parent is None:
                    self._place(pc.link, LANE, f"lane {pc.pes[0]}")
        cross_color: Dict[PE, int] = {}                 # the crossing links first: their colors are few
        for s in range(S_n):
            for pc in homes[s]:
                if pc.parent is not None and any(q in self.cross for q in pc.link):
                    c = self._free(pc.link, f"{pc.kind} crossing link {pc.pes[0]} -> {pc.parent}")
                    self._place(pc.link, c, f"{pc.kind} crossing {pc.pes[0]}")
                    cross_color[pc.pes[0]] = c
        self.tok_in, self.tok_out, self.tok_routes = {}, {}, []
        self.zone_colors = self._zone_trees(member)

        def live_mask(path: List[PE]) -> int:
            m = 0
            for c in USER:
                if c not in MEMCPY_COLORS:
                    m |= 1 << c
            for q in path:
                if q in self.blocked and q not in self.cross:
                    return 0
                for c in self.used[q]:
                    m &= ~(1 << c)
                if not m:
                    return 0
            return m

        roots = []
        for s in range(S_n):
            for pc in homes[s]:
                if pc.parent is None:
                    add(pc.pes[0], None, pc.link, "lane")
                    self.links[pc.pes[0]].color = LANE
                    roots.append(pc.pes[0])
                else:
                    add(pc.pes[0], pc.parent, pc.link, pc.kind)
                    if pc.pes[0] in cross_color:
                        self.links[pc.pes[0]].color = cross_color[pc.pes[0]]
                for c, par, path in chain2(pc.pes, self.L_home):
                    add(c, par, path, pc.kind)
            for a_, run in runs[s]:
                m, yt, tpath, tc = self.run_root3(run, HX[s], home_rows[s], home_at[s], tflow_load, path_mask, live_mask,
                                                  self.jog_x, self.head_rows)
                add(run[m], home_at[s][yt], tpath, "tflow")
                self.links[run[m]].color = tc
                self._place(tpath, tc, f"tflow {run[m]}")
                La = self.L_area if a_.name[-1] in "we" else self.L_mid    # non-cell columns: fewer colors
                for c, par, path in run_tree(run, m, La, self.blocked):
                    add(c, par, path, "area")
                for q in run:
                    for lc, pes in trunks_at[q]:
                        add(pes[0], q, _straight(pes[0], q), "attach")
                        for c, par, path in chain(pes, lc.L):
                            add(c, par, path, "lm")
        slices = []
        for r in roots:
            order, todo = [], [r]
            while todo:
                q = todo.pop()
                order.append(q)
                todo += list(reversed(children[q]))
            slices.append(order)
        assert {q for o in slices for q in o} == member
        self.slices, self.children = slices, children
        W, H = self.head_xy[0] + self.lp.g.W, max(fp.extent[1], self.head_xy[1] + self.lp.g.H)
        detours = 0
        for ln in sorted((l for l in self.links.values() if l.color < 0), key=lambda l: -len(l.path)):
            who = f"{ln.kind} link {ln.child} -> {ln.parent}"
            try:
                ln.color = self._free(ln.path, who)
            except RuntimeError:                    # no color free on its own path: a short detour that has one
                found = self._detour(ln.path[0], ln.path[-1], W, H)
                if found is None:
                    raise
                ln.path, ln.color = found
                detours += 1
            self._place(ln.path, ln.color, f"{ln.kind} {ln.child}")
        self.detours = detours
        hp = EH.HPlan(self.pl.name, W, H, (0, 0, 0, 0), heads, HX, {q: self.cap[q] for q in member},
                      {q: self.kind[q] for q in member}, slices, self.links, self.tok_routes, self.tok_in,
                      self.tok_out, self.source, self.source, dict(self.routes))
        hp.stats = self.stats2(hp, rest)
        hp.stats["detours"] = detours
        return hp

    @property
    def head_rows(self) -> Set[int]:
        """The rows within head_margin of a region's head row: the home chains' links next to the heads need their
        colors, so no T flow runs along them."""
        return {oy + self.p.YH + d for _, oy in self.fp.origins for d in range(-self.head_margin, self.head_margin + 1)}

    @property
    def jog_x(self) -> Optional[int]:
        """The gap column between the region columns (whole PEs: colors to spare), where a T flow may change rows."""
        return self.fp.origins[0][0] + self.p.RW if self.gap_column else None

    @staticmethod
    def run_root3(run: List[PE], hx: int, rows: Set[int], home_at: Dict[int, PE], load: Dict[int, int], path_mask,
                  live_mask, jog_x: Optional[int] = None, avoid: Set[int] = frozenset()) -> Tuple[int, int, List[PE], int]:
        """(run index, turn row, path, color) of the run's T flow into its home: from a run PE down / up its
        column to a row the home has, then along that row to the home column. Candidates ranked on the host
        routes (the fewest flows per free color on the row, the shortest turn, the nearest), then the first
        with a color free against everything placed so far. Turns within 60 rows of the run first; if none is
        free, farther ones (up to T_REACH rows: the far KV pools' corridors close many rows of the bottom
        regions' middle columns, which the west slices' flows from region 2 cross). Last, for a run on the other
        side of the gap column jog_x than its home: a flow that changes rows in the gap column (run column to
        row y1, along y1 to jog_x, along jog_x to a home row y2, along y2 to the home), so the row that crosses
        the home's region need not be one the run's region leaves free."""
        n_cands = 0
        for d0, d1 in ((0, 60), (60, T_REACH)):
            cands = []
            for i, q in enumerate(run[:max(1, min(len(run), 300))]):
                for d in range(d0, d1):
                    for y in ((q[1] - d, q[1] + d) if d else (q[1],)):
                        if y not in rows or y in avoid:
                            continue
                        m = path_mask(q, (q[0], y)) & path_mask((q[0], y), (hx, y))
                        n = bin(m).count("1")
                        if n <= load[y]:
                            continue
                        cands.append(((load[y] / n, d, abs(q[0] - hx)), i, y))
            cands.sort()
            n_cands += len(cands)
            for key, i, y in cands[:200 if d0 == 0 else 2000]:
                q = run[i]
                path = _straight(q, (q[0], y)) + _straight((q[0], y), home_at[y])[1:]
                m = live_mask(path)
                if m:
                    load[y] += 1
                    return i, y, path, (m & -m).bit_length() - 1
        if jog_x is not None and (run[0][0] - jog_x) * (hx - jog_x) < 0:
            q0 = run[0]
            y2s = sorted((y for y in rows if y not in avoid), key=lambda y: (load[y], abs(y - q0[1])))
            tried = 0
            for i, q in enumerate(run[:max(1, min(len(run), 50))]):
                for d in range(0, 60):
                    for y1 in ((q[1] - d, q[1] + d) if d else (q[1],)):
                        if y1 in avoid:
                            continue
                        a = _straight(q, (q[0], y1)) + _straight((q[0], y1), (jog_x, y1))[1:]
                        ma = live_mask(a)
                        if not ma or tried >= 20:
                            continue
                        tried += 1
                        for y2 in y2s:
                            if y2 == y1:
                                continue
                            path = a + _straight((jog_x, y1), (jog_x, y2))[1:] + \
                                _straight((jog_x, y2), home_at[y2])[1:]
                            m = ma & live_mask(path)
                            if m:
                                load[y2] += 1
                                return i, y2, path, (m & -m).bit_length() - 1
        raise SystemExit(f"run at {run[0]} ({len(run)} PEs): no T flow into the home of column {hx} "
                         f"({n_cands} candidates)")

    # ---------------------------------------------------------------- routing (blocked PEs closed)
    def _detour(self, a: PE, b: PE, W: int, H: int, margin: int = 6) -> Optional[Tuple[List[PE], int]]:
        """The shortest path a -> b within `margin` PEs of the box of its ends, over open PEs (no closed KV / MTP PE),
        on which one color is free on every PE, and that color (the lowest one among the shortest); None if none."""
        x0, x1 = max(0, min(a[0], b[0]) - margin), min(W - 1, max(a[0], b[0]) + margin)
        y0, y1 = max(0, min(a[1], b[1]) - margin), min(H - 1, max(a[1], b[1]) + margin)
        best = None
        for c in (c for c in USER if c not in MEMCPY_COLORS):
            if c in self.used[a] or c in self.used[b]:
                continue
            prev = {a: None}
            todo = [a]
            while todo and b not in prev:
                nxt = []
                for q in todo:
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        n = (q[0] + dx, q[1] + dy)
                        if n in prev or not (x0 <= n[0] <= x1 and y0 <= n[1] <= y1) or c in self.used[n] or \
                                (n in self.blocked and n not in self.cross):
                            continue
                        prev[n] = q
                        nxt.append(n)
                todo = nxt
            if b in prev:
                path = [b]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                path.reverse()
                if best is None or len(path) < len(best[0]):
                    best = (path, c)
        return best

    def _free(self, pes: Sequence[PE], who: str) -> int:
        for q in pes:
            if q in self.blocked and q not in self.cross:
                raise RuntimeError(f"{who}: passes a closed PE {q} (KV band / MTP)")
        cands = self.cross_colors if any(q in self.cross for q in pes) else \
            tuple(c for c in USER if c not in MEMCPY_COLORS)
        for c in cands:
            if all(c not in self.used[q] for q in pes):
                return c
        why = {}
        for c in cands:
            q = next(q for q in pes if c in self.used[q])
            why[c] = f"{q}: " + ("host" if c in self.host.get(q, ()) else self.owner.get((q, c), "?"))
        raise RuntimeError(f"no color free along {who} ({len(pes)} PEs): first use per color {why}")

    def _zone_trees(self, member: Set[PE]) -> Dict[str, int]:
        """Per row zone: a spine tree from the source (up / down the source's column to the spine row, the row
        both ways, and to the re-sending member of every column that has members in the zone), and per column
        a tree from that member up and down over the column's members (heads: + one hop, test only)."""
        hx0, hy0 = self.head_xy
        g = self.lp.g
        self.source = src = (hx0 + g.XR, hy0 + g.YH)
        by_zone: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        for q in member:
            by_zone[self.zone_of(q)][q[0]].append(q[1])
        out = {}

        def free_mask(pes) -> int:
            m = 0
            for c in USER:
                if c not in MEMCPY_COLORS and c != LANE:
                    m |= 1 << c
            for q in pes:
                if q in self.blocked:
                    return 0
                for c in self.used[q]:
                    m &= ~(1 << c)
                if not m:
                    return 0
            return m

        def spine_rows(z):
            """(row, free-color mask) of the zone's spine candidates, the rows with the most members first."""
            cols = by_zone[z]
            rows_of = {x: sorted(v) for x, v in cols.items()}
            cand = sorted({y for v in rows_of.values() for y in v if self.zone_of_row(y) == z},
                          key=lambda y: -sum(1 for v in rows_of.values() if y in v))
            xs = sorted(cols)
            out_ = []
            for y in cand[:400]:
                spine = _straight(src, (src[0], y)) + _straight((min(xs + [src[0]]), y), (max(xs + [src[0]]), y))
                m = free_mask(spine)
                if m:
                    out_.append((y, m))
            return out_

        zones = [z for z in ("N", "S", "B", "BS") if by_zone.get(z)]
        cands = {z: spine_rows(z) for z in zones}
        # The spines leave the source on its column: zones on one color share one tree (its column segment
        # reaches every spine row), zones on different colors are separate trees. Each zone takes, fewest
        # options first, the first row whose mask has a color already chosen by another zone, else a new color.
        later, chosen, groups = [], [], defaultdict(list)
        host_src = set(self.used[src])

        for z in sorted(zones, key=lambda z: bin(_or([m for _, m in cands[z]])).count("1")):
            pick = None
            for y, m in cands[z]:
                share = [c for c in chosen if (m >> c) & 1 and (self.fixed_zone_colors is None or
                                                              c in self.fixed_zone_colors)]
                if share:
                    pick = (y, share[0])
                    break
            if pick is None and self.fixed_zone_colors is not None:
                for y, m in cands[z]:
                    ok = [c for c in self.fixed_zone_colors if (m >> c) & 1 and c not in host_src]
                    if ok:
                        pick = (y, ok[0])
                        if ok[0] not in chosen:
                            chosen.append(ok[0])
                        break
            if pick is None and self.fixed_zone_colors is None:
                for y, m in cands[z]:
                    new_c = [c for c in USER if (m >> c) & 1 and c not in host_src and c not in chosen]
                    if new_c:
                        pick = (y, new_c[0])
                        chosen.append(new_c[0])
                        break
            if pick is None:
                ms = sorted({m for _, m in cands[z]})
                raise RuntimeError(f"token zone {z}: no spine row with a free color: candidate masks "
                                   f"{[bin(m) for m in ms[:8]]} ({len(cands[z])} rows), chosen {chosen}")
            groups[pick[1]].append((z, pick[0]))
        for c, zs in groups.items():
            edges: Dict[PE, List[PE]] = defaultdict(list)
            ys = [y for _, y in zs]
            for y_end in (min(ys + [src[1]]), max(ys + [src[1]])):
                path = _straight(src, (src[0], y_end))
                for p_, q_ in zip(path, path[1:]):
                    if q_ not in edges[p_]:
                        edges[p_].append(q_)
            sinks = set()
            for z, y in zs:
                cols = by_zone.get(z)
                rows_of = {x: sorted(v) for x, v in cols.items()}
                xs = sorted(cols)
                lo, hi = min(xs + [src[0]]), max(xs + [src[0]])
                for x in range(src[0], hi):
                    edges[(x, y)].append((x + 1, y))
                for x in range(src[0], lo, -1):
                    edges[(x, y)].append((x - 1, y))
                resend = {}
                for x, rs in rows_of.items():
                    r = min(rs, key=lambda yy: abs(yy - y))         # the column's re-sender: nearest the spine
                    resend[x] = (x, r)
                    step = 1 if r > y else -1
                    for yy in range(y, r, step):
                        edges[(x, yy)].append((x, yy + step))
                sinks |= set(resend.values())
                out[z] = c
                later.append((z, c, resend, rows_of))
            pes = list(set(edges) | {b for v in edges.values() for b in v})
            cc = self._free(pes, f"token spines {[z for z, _ in zs]}")
            if cc != c:
                raise RuntimeError(f"token spines {[z for z, _ in zs]}: color {c} is not free on the whole tree "
                                   f"(first free {cc})")
            self._tree(f"token: zones {''.join(z for z, _ in zs)} spines", src, edges, sinks, color=c)
        # then every column tree (the spines first: they share the source's column and its PE)
        for z, c, resend, rows_of in later:
            for x, rq in resend.items():
                self.tok_in[rq] = c
                rs = rows_of[x]
                top, bot = rs[0], rs[-1]
                if z == "N" and x in self.HX:                       # test only: the timing copy into the head
                    bot = self.heads[0][1]
                    self.test_only.add((x, bot))
                e: Dict[PE, List[PE]] = defaultdict(list)
                for yy in range(rq[1], top, -1):
                    e[(x, yy)].append((x, yy - 1))
                for yy in range(rq[1], bot):
                    e[(x, yy)].append((x, yy + 1))
                sinks = {(x, yy) for yy in rs if (x, yy) != rq}
                if z == "N" and x in self.HX:
                    sinks.add((x, self.heads[0][1]))
                if not sinks:
                    continue
                pes = [rq] + [b for v in e.values() for b in v]
                cc = self._free(pes, f"token column {x} zone {z}")
                self._tree(f"token: zone {z} column {x}", rq, e, sinks, color=cc)
                self._resend(rq, cc)
                for q in sinks:
                    if q in member:
                        self.tok_in[q] = cc
                    else:
                        self.head_tok[q] = cc
        return out

    def stats2(self, hp: EH.HPlan, rest: List[int]) -> dict:
        by_kind = defaultdict(lambda: [0, 0])
        for q, kd in hp.kind.items():
            by_kind[kd][0] += 1
            by_kind[kd][1] += 4 * hp.cap[q]
        avail = defaultdict(lambda: [0, 0])
        for q, kd in self.kind.items():
            avail[kd][0] += 1
            avail[kd][1] += 4 * self.cap[q]
        crossing = sorted({c for q in self.cross for c in self.routes.get(q, {})})
        assert set(crossing) <= set(self.cross_colors), f"routes through the KV bands on {crossing}"
        return dict(slices=len(hp.slices), holders=len(hp.cap),
                    whole_pes=by_kind["whole"][0] + by_kind["gap"][0],
                    used_by_kind={k: dict(pes=v[0], bytes=v[1]) for k, v in sorted(by_kind.items())},
                    available_by_kind={k: dict(pes=v[0], bytes=v[1]) for k, v in sorted(avail.items())},
                    zone_colors=self.zone_colors, band_crossing_colors=crossing,
                    band_crossing_pes=len(self.cross),
                    colors_used=sorted({c for r in hp.routes.values() for c in r}),
                    max_children=max(len(v) for v in self.children.values()), deepest=self.depth(hp))


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------

def _or(ms: Sequence[int]) -> int:
    out = 0
    for m in ms:
        out |= m
    return out


def verify(hp: EH.HPlan, head_color: Dict[PE, int]) -> Dict[str, int]:
    """Every link reaches exactly its parent's RAMP; every holder gets the token on its color, every head
    the north zone's (the test's timing copy)."""
    for ch, ln in hp.links.items():
        want = ln.parent if ln.parent is not None else ln.path[-1]
        assert EH.walk(hp.routes, ch, ln.color) == [want], (ch, ln.kind, ln.color, want)
    got = defaultdict(set)
    for name, c, src, rt in hp.tok_routes:
        for q in EH.walk(hp.routes, src, c):
            got[q].add(c)
    for q in hp.cap:
        assert hp.tok_in[q] in got[q], (q, hp.tok_in[q])
    for q in hp.heads:
        assert head_color[q] in got[q], q
    return dict(links=len(hp.links), token_routes=len(hp.tok_routes))


def host_used_placement(pl, p, lp, head_xy: PE, lanes: int = 3, far: Optional[dict] = None) -> Dict[PE, Set[int]]:
    """Every host route on the placement: the regions', the hand-offs with the vocabulary head as the last
    hop (gen/wafer.py --head --floorplan), the head's, the placement's reserved strip routes. far
    (gen/wafer.far_regions, the wafer's --far-bands): the regions' own attention areas with their corridors
    (the union of the four region route sets), the far sub-pools' routes, and the hand-offs planned around them
    as gen/wafer.py plans them."""
    from gen import lmhead as LM
    from gen.handoff import HeadTarget, plan_handoff, region_route_set
    fp = pl.fp
    origins = list(fp.origins)
    RH = p.H + 1
    used: Dict[PE, Set[int]] = defaultdict(set)
    rs = far["region_routes"] if far else region_route_set(p)       # the hand-off planner's view
    for k, (ox, oy) in enumerate(origins):                              # each region's own routes
        for x, y, c in (far["region_route_sets"][k] if far else rs):
            used[(ox + x, oy + y)].add(c)
    occupied = None
    if far:
        occupied = {(x, y, c) for (x, y), by_c in far["routes"].items() for c in by_c}
        for (x, y), by_c in far["routes"].items():
            used[(x, y)] |= set(by_c)
    HX, HY = head_xy
    FH = max(fp.extent[1], HY + lp.g.H)
    free_rows = [y for y in range(FH) if not any(oy <= y < oy + RH for _, oy in origins)]
    hr = {(x, y, c) for x, y, c, _, _ in LM.applied_routes(lp)}
    target = HeadTarget((HX, HY), lp.g, hr, extra_rows=free_rows)
    hp = plan_handoff(p, origins, region_routes=rs, lanes_per_half=lanes, head=target, occupied=occupied)
    for pe, byc in hp.routes.items():
        used[pe] |= set(byc)
    for x, y, c in hr:
        used[(HX + x, HY + y)].add(c)
    for r in pl.routes:
        if r.color is not None:
            R = r.rect
            for x in range(R.x, R.x + R.w):
                for y in range(R.y, R.y + R.h):
                    used[(x, y)].add(r.color)
    return used


def blocked_pes(pl) -> Set[PE]:
    """KV bands and the MTP region: closed to the embedding's routes."""
    out = set()
    for R in [b.rect() for b in pl.bands] + [r for r in pl.reserved if r.name == "mtp"]:
        for x in range(R.x, R.x + R.w):
            for y in range(R.y, R.y + R.h):
                out.add((x, y))
    return out


def production(placement: str, region_plan: Path, V: int, raws: Sequence[int], far_bands: Optional[Path] = None,
               **kw) -> CellPlanner:
    """The planner on a production placement. far_bands (tools/data/v3p-*-bands.json): plan against the wafer
    with its far KV sub-pools (gen/wafer.py --far-bands): their corridors, routes and the hand-offs around them.
    The vocabulary head is planned as gen/wafer.py plans it: with the zone colors reserved."""
    from gen import floorplan as F
    from gen import lmhead as LM
    from gen.mlp import plan_from_json
    pl = F.get_placement(placement)
    plan = json.loads(Path(region_plan).read_text())
    p = plan_from_json(plan)
    assert p.mcfree, "the cell holders need the memcpy-free region plan (gen/mlp.py --mcfree)"
    zc = tuple(kw.get("zone_colors") or ())
    lp = LM.plan(LM.Geometry(**LM.PROD), reserve=zc) if zc else LM.plan(LM.Geometry(**LM.PROD))
    head_xy = (pl.fp.extent[0], 0)
    link = json.loads((ROOT / "tools/data/sram-region-prod.json").read_text())
    spare = spare_words(link, dict(cell=44_304, head=12_640, rowend=19_792), softmax_end=16_000)
    if kw.get("rt_routes", True):                   # the tab sizes the region gives (mini_link checks they fit)
        cw, iw = p.embed_cells or CELL_WORDS_RT, p.embed_idle or IDLE_WORDS_RT
        spare.update(cell=cw, whole=iw, gap=iw, gdn_idle=iw)
    mtp_emb = [r for r in pl.reserved if r.name == "embedding MTP"]     # the option placement (gen/floorplan)
    if mtp_emb and "split_row" not in kw:
        kw["split_row"] = mtp_emb[0].y + mtp_emb[0].h
    far = None
    if far_bands:
        from gen.wafer import far_regions
        far = far_regions(plan, list(pl.fp.origins), str(far_bands), '"../../')
    host = host_used_placement(pl, p, lp, head_xy, far=far)
    return CellPlanner(pl, p, lp, spare, EH.need_words(V, raws), host, blocked_pes(pl), head_xy, **kw)


# The standalone test's holder stand-ins stamp their owned lookups only below this tab size. With the stamps, the
# idle holders' 10,616 words leave holder.csl 416 B of stack; without them, 720 B (mini_link).
STAMP_MAX_TAB = 8192


def emit_layout(hp: EH.HPlan, prog_dir: str, NT: int, zone_colors: Dict[str, int], head_tok: Dict[PE, int],
                gap: int = 0, rt: Optional[Dict[str, object]] = None) -> str:
    """The standalone test program: holders as csl/embed/holder.csl stand-ins, region 0's heads (the timing
    copy on their column's token color), the source sending the token once per zone color, idle PEs. With rt
    (CellPlanner.rt_info): every PE of a run-time-route kind runs holder.csl with that kind's NRT / rt_mask and
    its routes come from its tab; the layout routes only the other PEs."""
    rt = rt or dict(pos={}, nrt=0, cap={}, mask={})
    tiles: Dict[object, List[PE]] = defaultdict(list)
    for q, kd in rt["pos"].items():                 # routes from the tabs, colors held by the module: one class per kind
        tiles[("holder", rt["cap"][kd], rt["nrt"], rt["mask"].get(kd, 0))].append(q)
    for q, cap in hp.cap.items():                   # colors from the tabs (rt_cfg): one class per tab size
        if q not in rt["pos"]:
            tiles[("holder", cap, 0, 0)].append(q)
    for q in hp.heads:
        tiles[("head", head_tok[q])].append(q)
    tiles[("source",)].append(hp.source)
    busy = set(hp.cap) | set(rt["pos"]) | set(hp.heads) | {hp.source}
    for x in range(hp.W):
        for y in range(hp.H):
            if (x, y) not in busy:
                tiles[("idle",)].append((x, y))
    zc = list(dict.fromkeys(zone_colors[z] for z in ("N", "S", "B", "BS") if z in zone_colors))
    cs = (zc + [0] * 4)[:4]

    def tile_stmt(key, xy):
        mp = f"memcpy.get_params({xy.split(',')[0].strip()})"
        if key[0] == "holder":
            return (f'@set_tile_code({xy}, "{prog_dir}/holder.csl", .{{ .memcpy_params = {mp}, .NTAB = {key[1]}, '
                    f".tok_c = {LANE}, .tok_fwd = false, .tok_out_c = {LANE}, .up_c = {LANE}, .res = RES_HOLDER, "
                    f".stamp = {str(key[1] < STAMP_MAX_TAB).lower()}, .rt_cfg = true, .NRT = {key[2]}, "
                    f".rt_mask = {key[3]:#x}" + " });")
        if key[0] == "head":
            return (f'@set_tile_code({xy}, "{prog_dir}/head12.csl", .{{ .memcpy_params = {mp}, .NT = NT, '
                    f".tok_c = {key[1]}, .lane_c = {LANE}, .res = RES_HEAD }});")
        if key[0] == "source":
            return (f'@set_tile_code({xy}, "{prog_dir}/hsource4.csl", .{{ .memcpy_params = {mp}, .NT = NT, '
                    f".ntok = {len(zc)}, .tok_c0 = {cs[0]}, .tok_c1 = {cs[1]}, .tok_c2 = {cs[2]}, .tok_c3 = {cs[3]}, "
                    f".res = RES_SRC, .gap = GAP }});")
        return f'@set_tile_code({xy}, "{prog_dir}/hidle.csl", .{{ .memcpy_params = {mp} }});'

    tdecl, tloops = _run_loops("TC", tiles, tile_stmt)
    kinds: Dict[object, List[PE]] = defaultdict(list)
    for q, byc in hp.routes.items():
        if q in rt["pos"]:                          # in its tab
            continue
        for c, (rx, tx) in byc.items():
            kinds[(c, rx, tx)].append(q)

    def route_stmt(key, xy):
        c, rx, tx = key
        return f"@set_color_config({xy}, @get_color({c}), .{{ .routes = .{{ .rx = .{{{rx}}}, .tx = .{{{tx}}} }} }});"

    rdecl, rloops = _run_loops("RT", kinds, route_stmt)
    st = {k: hp.stats[k] for k in ("slices", "holders", "whole_pes", "colors_used")}
    L = [f"// GENERATED by gen/embed_cells.py ({hp.name}) — do not edit; regenerate instead.",
         "// Embedding holders with memcpy-free cell holders, standalone test (docs/embedding.md §10): every holder",
         "// at its placement place (csl/embed/holder.csl stands in for its host program), region 0's heads",
         "// (csl/embed/head12.csl), the token source at the vocabulary head's argmax root (csl/embed/hsource4.csl).",
         f"// {st}", "",
         f"const W: u16 = {hp.W};", f"const H: u16 = {hp.H};", f"const NT: u16 = {NT};",
         f"const GAP: u32 = {gap};   // source: cycles between tokens (0: the host paces by reading the heads)",
         f"const RES_HOLDER = {_struct(EH.RES_HOLDER)};", f"const RES_HEAD = {_struct(EH.RES_HEAD)};",
         f"const RES_SRC = {_struct(RES_SRC)};", *tdecl, *rdecl, "",
         'const memcpy = @import_module("<memcpy/get_params>", .{ .width = W, .height = H });', "",
         "layout {", "  @set_rectangle(W, H);", *tloops, *rloops,
         '  @export_name("etab", [*]u32, true);', '  @export_name("erec", [*]u32, true);',
         '  @export_name("f_run", fn()void);', "}"]
    return "\n".join(L) + "\n"


def wafer_routes(hp: EH.HPlan, head_tok: Dict[PE, int]) -> Dict[PE, Dict[int, Tuple[str, str]]]:
    """The embedding routes the wafer program sets: the plan's less the standalone test's timing copy of the token
    into each of region 0's heads (head_tok {head: color}, the north zone's column trees extended by one hop):
    the head's own route on its copy color and, at the neighbour that sends it, the direction into the head.
    Without the second half the neighbour sends into a head with no route for the color, and every north-zone
    token column jams there (b16-session-hw-002). The plan keeps both: the standalone test routes the copy
    (emit_layout; rt_spec's rtab_test)."""
    out = {q: dict(byc) for q, byc in hp.routes.items()}
    for q, c in sorted(head_tok.items()):
        r = out.get(q, {}).pop(c, None)
        if r is None or r[0] == "RAMP":
            continue
        dx, dy = DIRS[r[0]]
        p = (q[0] + dx, q[1] + dy)
        rx, tx = out[p][c]
        rest = [d for d in tx.split(",") if d != OPP[r[0]]]
        assert rest and len(rest) < len(tx.split(",")), (q, c, p, (rx, tx))
        out[p][c] = (rx, ",".join(rest))
    return {q: byc for q, byc in out.items() if byc}


def rt_spec(hp: EH.HPlan, rt: Dict[str, object], head_tok: Dict[PE, int]) -> Dict[str, object]:
    """spec.json's run-time routes: nrt, rt_mask {kind: mask}, rtab [[x, y, entries..]] (host/embed_pack12
    route_entry of the PE's wafer routes, wafer_routes), rtab_test (the plan's entries where the standalone test
    routes differently: the timing copy's hop into a head; they replace the rtab entry of their color), and the
    upload rectangles over every PE with a tab (holders and PEs with routes; words = NTAB + NRT):
    rects [x, y, w, h, words] with rect_nrt (NRT per rectangle)."""
    from host import embed_rt as P                  # route_entry (no numpy: generators run without it)
    nrt = rt["nrt"]
    wr = wafer_routes(hp, head_tok)
    rtab, rtab_test = [], []
    for q, kd in sorted(rt["pos"].items()):
        byc, wbyc = hp.routes.get(q, {}), wr.get(q, {})
        assert len(byc) <= 2 * nrt, (q, len(byc))
        w = [P.route_entry(c, rx, tx) for c, (rx, tx) in sorted(wbyc.items())]
        x = [P.route_entry(c, rx, tx) for c, (rx, tx) in sorted(byc.items()) if wbyc.get(c) != (rx, tx)]
        if w:
            rtab.append([q[0], q[1]] + w)
        if x:
            rtab_test.append([q[0], q[1]] + x)

    def key(q: PE, cap: int) -> int:                # rectangles of one (words, NRT): words * 64 + NRT
        n = nrt if q in rt["pos"] else 0
        return (cap + n) * 64 + n
    keys = {q: key(q, cap) for q, cap in hp.cap.items()}
    for e in rtab + rtab_test:
        q = (e[0], e[1])
        keys.setdefault(q, key(q, rt["cap"][rt["pos"][q]]))
    shim = EH.HPlan(hp.name, hp.W, hp.H, hp.strip, [], [], keys, {}, [], {}, [], {}, {}, hp.source, hp.source, {})
    rects = EH.upload_rects(shim)
    return dict(nrt=nrt, rt_mask=dict(rt["mask"]), rtab=rtab, rtab_test=rtab_test,
                rects=[r[:4] + [r[4] // 64] for r in rects], rect_nrt=[r[4] % 64 for r in rects])


def teardown_lines(teardown: Dict[PE, int], prefix: str = "TD") -> Tuple[List[str], List[str]]:
    """Layout text that holds, at every PE with run-time routes, the colors of its mask in teardown with a
    placeholder route (wafer_parts()["teardown"]): (declarations, loop lines inside `layout {}`), one loop per
    color over runs of PEs."""
    by: Dict[object, List[PE]] = defaultdict(list)
    for q, m in teardown.items():
        for c in range(24):
            if (m >> c) & 1:
                by[c].append(q)

    def stmt(c, xy):
        return (f"@set_color_config({xy}, @get_color({c}), .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{}} }}, "
                ".teardown = true });")
    return _run_loops(prefix, by, stmt)


def wafer_parts(hp: EH.HPlan, rt: Dict[str, object], zone_colors: Dict[str, int], head_tok: Dict[PE, int]
                ) -> Dict[str, object]:
    """What gen/wafer.py places for the embedding (docs/embedding.md §10.4, §11), from a built plan:
      cells       {(x, y): True} region cells with the holder role (their tabs ride the load stream)
      programs    {(x, y): (kind, NTAB)} non-cell PEs with the module: every 'whole' / 'gap' / 'gdn_idle' PE
                  (holder or not: a PE without records still sets the routes that pass it), rt_cfg, no stamps,
                  with its kind's NRT / rt_mask; other kinds name their host program (docs/embedding.md §9.5)
      routes      [(x, y, color, rx, tx)] the embedding routes the layout sets: those at PEs without the module
                  (the module PEs' routes are in their tabs), none inside a region program's own routes
      heads       [(x, lane color, 'NORTH' | 'SOUTH')] region 0's heads: where their 8 words come from
      zone_colors the colors the vocabulary head's argmax root sends the token on (rx RAMP there)
      nrt         route-table words of every PE with the module (gen/mlp.EMBED_NRT; its rt_mask is 0 on the wafer)
      teardown    {(x, y): mask} every PE with the module: the colors the layout holds in teardown there (a
                  placeholder route, .teardown = true; teardown_lines writes them), every color its route table
                  may set (its kind's colors less the host's at the PE)
      rt_routes   {(x, y): mask} the colors each such PE's own route table sets (gen/wafer.held_colors checks
                  that the layout routes none of them there)"""
    wr = wafer_routes(hp, head_tok)
    cells, programs = {}, {}
    for q, kd in hp.kind.items():
        if kd == "cell":
            cells[q] = True
        else:
            programs[q] = (kd, hp.cap[q])
    for q, kd in rt["pos"].items():                 # every PE of a run-time-route kind runs the module
        if kd != "cell":
            programs.setdefault(q, (kd, rt["cap"][kd]))
    routes = [(x, y, c, rx, tx) for (x, y), byc in sorted(wr.items()) for c, (rx, tx) in sorted(byc.items())
              if (x, y) not in rt["pos"]]
    heads = []
    for s, (x, y) in enumerate(hp.heads):
        top = hp.slices[s][0]
        heads.append((x, LANE, "NORTH" if top[1] < y else "SOUTH"))
    return dict(cells=cells, programs=programs, routes=routes, heads=heads,
                zone_colors=sorted(set(zone_colors.values())), nrt=rt["nrt"], teardown=rt["teardown"],
                rt_routes={q: sum(1 << c for c in wr[q]) for q in rt["pos"] if wr.get(q)})


def tab_uploads(spec: dict, table, region_origins: Sequence[PE], p) -> Tuple[Dict[int, object], List[Tuple[int, int, object]]]:
    """The tabs for the wafer's upload, from a plan's spec.json, the table (V x 16 S bf16) and the region plan p
    (gen/mlp.py --mcfree --embed-cells CELL_WORDS): a tab is NTAB record words, then (run-time routes) the PE's
    NRT route-table words.
      per region k, the cells' (H, W, CELL_WORDS + NRT) u32 array for host/region_uploads.cell_streams(holder=);
      the other PEs' tabs as (x, y, words), for csl/embed/holder.csl's (or the host program's) "etab": holders,
      and PEs with routes only."""
    import numpy as np
    from host import embed_pack12 as P
    RH = p.H + 1
    cell_x = [x for x in range(p.RW) if p.head_cls[x] >= 0]
    col_of = {x: j for j, x in enumerate(cell_x)}
    nrt = spec.get("nrt", 0)
    ntab = p.embed_cells or CELL_WORDS
    nrt_c = nrt if p.embed_cells else 0
    per_region = {k: np.zeros((p.H, p.W, ntab + nrt_c), np.uint32) for k in range(len(region_origins))}
    others: Dict[PE, object] = {}

    def is_cell(x: int, y: int) -> bool:
        return any(ox <= x < ox + p.RW and oy <= y < oy + RH and (x - ox) in col_of and y - oy != p.YH
                   for ox, oy in region_origins)

    def cell_slot(x: int, y: int):
        k = next(k for k, (ox, oy) in enumerate(region_origins) if ox <= x < ox + p.RW and oy <= y < oy + RH)
        ox, oy = region_origins[k]
        yr = y - oy
        return k, yr if yr < p.YH else yr - 1, col_of[x - ox]
    for s, sl in enumerate(spec["slices"]):
        rows = np.ascontiguousarray(table[:, 16 * s:16 * s + 16]).astype(np.uint16)
        rec, raw = P.encode(rows)
        prs = P.pairs(rows)
        f = P.fill_slice(sl, raw)
        for i, (x, y) in enumerate(sl["pes"]):
            lo, n = int(f.lo[i]), int(f.n[i])
            to = sl["tok_out"][i]
            cfg = P.cfg_bits(sl["tok_in"][i], sl["color"][i], max(to, 0), to >= 0)
            tab = P.tab_words(sl["cap"][i], lo, n, f.entries[i], rec[lo:lo + n], raw[lo:lo + n], prs[lo:lo + n],
                              cfg=cfg)
            if sl["kind"][i] == "cell":
                k, i_, j_ = cell_slot(x, y)
                per_region[k][i_, j_, :len(tab)] = tab
            else:
                others[(x, y)] = np.concatenate([tab, np.zeros(nrt if sl["kind"][i] in RT_KINDS else 0, np.uint32)])
    kind_of = {}                                    # the route tables (spec rtab): cells, then the others
    for r, (x0, y0, w, h, words) in enumerate(spec["rects"]):
        n = spec.get("rect_nrt", [0] * len(spec["rects"]))[r]
        for i in range(w):
            for j in range(h):
                kind_of[(x0 + i, y0 + j)] = (words, n)
    for e in spec.get("rtab", []):
        x, y = e[0], e[1]
        words, n = kind_of[(x, y)]
        rw = P.pack_entries(e[2:], n)
        if (x, y) in others:
            others[(x, y)][words - n:] = rw
        elif is_cell(x, y):
            k, i_, j_ = cell_slot(x, y)
            per_region[k][i_, j_, ntab:] = rw
        else:
            others[(x, y)] = np.concatenate([np.zeros(words - n, np.uint32), rw])
    return per_region, [(x, y, w) for (x, y), w in sorted(others.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", default="v3p-final-b16")
    ap.add_argument("--region-plan", default="debug/ch/region-mcfree/plan.json")
    ap.add_argument("--V", type=int, default=248_320)
    ap.add_argument("--raws", help="json list: raw rows per slice")
    ap.add_argument("--NT", type=int, default=32)
    ap.add_argument("--gap", type=int, default=0)
    ap.add_argument("--gap-column", action="store_true", help="also the idle column between the region columns")
    ap.add_argument("--no-region3-south", action="store_true")
    ap.add_argument("--kinds", help="holder kinds to use, comma-separated (default all): e.g. cell,whole,gdn_idle "
                    "(the ones that need no change to a host program but the cell role)")
    ap.add_argument("--zone-colors", help="token tree colors, comma-separated (fixed up front, e.g. 8: the lm_head "
                    "plan reserves them)")
    ap.add_argument("--far-bands", help="plan against the wafer's far KV sub-pools (gen/wafer.py --far-bands)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raws = json.loads(Path(a.raws).read_text()) if a.raws else [int(0.003 * a.V) + 1] * 320
    pl = production(a.placement, ROOT / a.region_plan, a.V, raws, gap_column=a.gap_column,
                    region3_south=not a.no_region3_south, kinds=a.kinds.split(",") if a.kinds else None,
                    zone_colors=[int(c) for c in a.zone_colors.split(",")] if a.zone_colors else None,
                    far_bands=a.far_bands)
    hp = pl.build()
    chk = verify(hp, pl.head_tok)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prog_dir = os.path.relpath(ROOT / "csl" / "embed", out)
    rt = pl.rt_info()
    (out / "layout.csl").write_text(emit_layout(hp, prog_dir, a.NT, pl.zone_colors, pl.head_tok, a.gap, rt))
    spec = EH.spec_of(hp, a.NT, a.V)
    spec.update(rt_spec(hp, rt, pl.head_tok))       # run-time routes: rt, rtab, the rectangles of every tab
    spec["checks"], spec["gap"], spec["zone_colors"], spec["rt_cfg"] = chk, a.gap, pl.zone_colors, True
    for sl, o in zip(spec["slices"], hp.slices):    # the holders' token colors (their tabs carry them)
        sl["tok_in"] = [hp.tok_in[q] for q in o]
        sl["tok_out"] = [hp.tok_out.get(q, -1) for q in o]
    (out / "spec.json").write_text(json.dumps(spec) + "\n")
    print(json.dumps(dict(out=str(out), W=hp.W, H=hp.H, stats=hp.stats, checks=chk, rects=len(spec["rects"])),
                     indent=1))


if __name__ == "__main__":
    main()
