#!/usr/bin/env python3
"""Wafer floorplan: where the regions, the vocabulary head, the MTP layer and the KV pools go on the CS-3
program area, and how much context the KV pools hold (docs/context-max.md).

A Floorplan is data:
  origins    the 4 regions' origins in layer order (snake: 0 top-left, 1 top-right, 2 bottom-right,
             3 bottom-left);
  reserved   whole-PE components outside the regions: the vocabulary head, an MTP rectangle;
  strips     the free rectangles that hold KV pages (the spare rows and columns around the regions);
  zones      which strips each region's KV groups may use: the strips its attention corridors reach without
             crossing another region;
  extent     the program rectangle gen/wafer.py lays out (regions + strips; the head is added by --head).

KV pages and pools
  page       9 PEs side by side in one row: 8 slice PEs (32 head dims each, docs/attn-core.md) and the
             softmax PE of the row. A page holds NR positions of one KV group for the NL = 4 attention layers
             of its region (FP8 codes + E8M0 scales: 264 B per position on a slice PE).
  slot       a region's attention cache columns (x = XA + 1 .. XA + 9, beside its band column): one page per
             row on every row but the head row. The corridors of the groups farther from a strip run through
             the slot's 8 slice columns.
  gdn slot   the GDN area's idle rows (10 of every 34-row GDN band, x = XA - 9 .. XA - 1). Not KV pages: a
             sub-pool extends east of its source (docs/kv-pages.md §8 item 3); they hold embedding records.
  pool       the pages of one KV group: part of its region's slot and pages of the region's strips.
  groups     4 KV groups per region (16 for the 64 layers); with the MTP layer on the wafer, 4 more (one layer
             per page, NR_MTP = 208 positions per page: the softmax PE's cap, ~2.6 x the pages of 544).
`assign_pools` hands the pages out by water-filling: the group with the fewest positions takes its nearest
eligible free page (Manhattan hops from its band's centre to the page's far end). Every group must hold
every position of the context, so the context is the smallest group's positions.

Consumers
  gen/wafer.py --floorplan NAME   regions at the floorplan's origins, idle PEs on the rest of the extent,
                                  the floorplan and its pool summary in plan.json (`wafer.floorplan`)
  gen/wafer.py --embed            Rect and free_rects: the idle PEs around the regions, the vocabulary head and
                                  the strip embedding table of the earlier program (rc2, 18,496 positions)

The release program (rc3) uses the placement v3p-final-b16-trim: far KV pools beside the regions (44,352
positions) and the MTP region in the middle strip (tools/build_rc3.sh).

    python3 gen/floorplan.py --name v3 [--nr 136] [--nr-mtp 208] [--max-hops H] [--json OUT]
    python3 gen/floorplan.py --placement v3p-final-b16 [--bands-json tools/data/v3p-final-b16-bands.json] [--json OUT]

No SDK, no numpy. The region geometry (width, height, attention band column, KV group rows, head row) comes
from a region plan.json (default tools/data/wafer4-plan.json, the production region).
"""
from __future__ import annotations

import argparse
import heapq
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = (755, 1170)       # CS-3 fabric 762 x 1172 minus memcpy's 7 columns and 2 rows (offsets 4, 1)
PAGE_W = 9                  # 8 slice PEs + the softmax PE
HOP_CYCLES = 2.33           # measured: CS-3 cycles per hop on long rows (docs/region-handoff.md)
DEFAULT_NR = 136            # target positions per cache PE (docs/context-max.md §4: lean FP8 cache PE)
DEFAULT_NR_MTP = 208        # an MTP KV page holds one layer (f16, the MTP region's format): its softmax PE's
                            # NR-sized buffers cap it at ~220 (gen/mtp.NR_MTP), not the cache PE (544 at NL 1)


@dataclass(frozen=True)
class Rect:
    name: str
    x: int
    y: int
    w: int
    h: int
    note: str = ""

    @property
    def pes(self) -> int:
        return self.w * self.h

    def contains(self, x: int, y: int) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    def overlaps(self, o: "Rect") -> bool:
        return not (o.x >= self.x + self.w or self.x >= o.x + o.w or o.y >= self.y + self.h or self.y >= o.y + o.h)


@dataclass(frozen=True)
class RegionGeometry:
    """What the floorplan needs of a region (gen/mlp.py plan): size, attention band column, KV group rows."""
    RW: int = 348
    RH: int = 545
    XA: int = 178                                   # attention band column (cache columns XA+1 .. XA+9)
    YH: int = 272                                   # head row (crossed by the corridors; no page on it)
    group_y0: Tuple[int, ...] = (0, 136, 273, 409)  # first band row of each KV group
    band_rows: int = 112
    gdn_band_h: int = 34                            # GDN band rows (gen/region_band.BAND_H)
    gdn_idle: Tuple[int, int] = (24, 34)            # idle rows of a GDN band in the state columns (offsets)
    gdn_bands: int = 16

    def gdn_idle_rows(self) -> List[int]:
        """Region rows whose GDN state columns are idle (centre roots: bands split around the head row)."""
        half = self.gdn_bands // 2
        ys = [self.gdn_band_h * k for k in range(half)] + [self.YH + 1 + self.gdn_band_h * k for k in range(half)]
        return [y0 + o for y0 in ys for o in range(*self.gdn_idle)]

    @classmethod
    def from_plan(cls, path: Path) -> "RegionGeometry":
        d = json.loads(Path(path).read_text())
        a = d.get("attn") or {}
        w = d.get("wafer") or {}
        RW = w.get("RW") or d["W"] + 1 + 17 + (10 if a else 0)
        return cls(RW=RW, RH=d["H"] + 1, XA=d.get("XA", 178), YH=d.get("YH", 272),
                   group_y0=tuple(a.get("ys", (0, 136, 273, 409))), band_rows=a.get("band_rows", 112))


def free_rects(w: int, h: int, occupied: Sequence[Rect]) -> List[Rect]:
    """PEs of the rectangle [0, w) x [0, h) outside `occupied`, as rectangles (rows with the same free
    x-intervals merged)."""
    rows: List[Tuple[Tuple[int, int], ...]] = []
    for y in range(h):
        cuts = sorted((r.x, min(w, r.x + r.w)) for r in occupied if r.y <= y < r.y + r.h and r.x < w)
        free, x = [], 0
        for a, b in cuts:
            if a > x:
                free.append((x, a))
            x = max(x, b)
        if x < w:
            free.append((x, w))
        rows.append(tuple(free))
    out, y = [], 0
    while y < h:
        y1 = y
        while y1 + 1 < h and rows[y1 + 1] == rows[y]:
            y1 += 1
        out += [Rect(f"idle {a}..{b - 1} x {y}..{y1}", a, y, b - a, y1 - y + 1) for a, b in rows[y]]
        y = y1 + 1
    return out


@dataclass(frozen=True)
class Floorplan:
    name: str
    doc: str
    origins: Tuple[Tuple[int, int], ...]
    extent: Tuple[int, int]                         # program rectangle laid out by gen/wafer.py
    reserved: Tuple[Rect, ...] = ()
    strips: Tuple[Rect, ...] = ()
    zones: Tuple[Tuple[str, ...], ...] = ()         # per region: names of the strips its groups may use
    mtp: str = ""                                   # "": no MTP KV; "region:K": MTP KV in region K's zone;
                                                    # "rect:NAME": MTP KV in the strips around rectangle NAME
    mtp_zone: Tuple[str, ...] = ()                  # strips of the MTP KV ("rect:" case)
    geom: RegionGeometry = RegionGeometry()

    def regions(self) -> List[Rect]:
        g = self.geom
        return [Rect(f"region {k}", x, y, g.RW, g.RH) for k, (x, y) in enumerate(self.origins)]

    def validate(self) -> None:
        occ = self.regions() + list(self.reserved)
        for i, a in enumerate(occ):
            assert 0 <= a.x and 0 <= a.y and a.x + a.w <= PROGRAM[0] and a.y + a.h <= PROGRAM[1], a
            for b in occ[i + 1:]:
                assert not a.overlaps(b), (a, b)
        for s in self.strips:
            assert all(not s.overlaps(r) for r in occ), (s, "overlaps a region or a reserved rectangle")
        names = {s.name for s in self.strips}
        assert len(self.zones) == len(self.origins) and all(set(z) <= names for z in self.zones)
        assert set(self.mtp_zone) <= names

    def free_rects(self, w: int = PROGRAM[0], h: int = PROGRAM[1], occupied: Sequence[Rect] = ()) -> List[Rect]:
        """PEs of the rectangle [0, w) x [0, h) outside the regions and `occupied`, as rectangles (rows with
        the same free x-intervals merged). gen/wafer.py fills them with idle PEs."""
        return free_rects(w, h, self.regions() + list(occupied))

    def slots(self) -> List[Rect]:
        """Every region's attention cache columns, the head row excluded (two rectangles per region)."""
        g = self.geom
        out = []
        for k, (ox, oy) in enumerate(self.origins):
            out.append(Rect(f"slot r{k}", ox + g.XA + 1, oy, PAGE_W, g.YH))
            out.append(Rect(f"slot r{k}", ox + g.XA + 1, oy + g.YH + 1, PAGE_W, g.RH - g.YH - 1))
        return out

    def gdn_slots(self) -> List[Tuple[str, int, int]]:
        """(area, x, y) of every page in the GDN areas' idle rows (the 9 state columns next to XA)."""
        g = self.geom
        return [(f"gdn r{k}", ox + g.XA - PAGE_W, oy + y) for k, (ox, oy) in enumerate(self.origins)
                for y in g.gdn_idle_rows()]

    def groups(self) -> List[Tuple[str, Tuple[int, int], Tuple[str, ...]]]:
        """(name, band centre, eligible areas) of every KV group in layer order, then the MTP layer's."""
        g = self.geom
        out = []
        for k, (ox, oy) in enumerate(self.origins):
            for j, y0 in enumerate(g.group_y0):
                out.append((f"r{k}g{j}", (ox + g.XA, oy + y0 + g.band_rows // 2), (f"slot r{k}",) + self.zones[k]))
        if self.mtp.startswith("region:"):
            k = int(self.mtp.split(":")[1])
            out += [(f"mtp g{j}", a, z) for j, (_, a, z) in enumerate(out[4 * k:4 * k + 4])]
        elif self.mtp.startswith("rect:"):
            r = next(x for x in self.reserved if x.name == self.mtp.split(":", 1)[1])
            out += [(f"mtp g{j}", (r.x + r.w // 2, r.y + r.h // 2), self.mtp_zone) for j in range(4)]
        return out


# ------------------------------------------------------------------------------------------------
# KV pages and pools
# ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Page:
    x: int          # west PE (the page is x .. x + 8 in row y)
    y: int
    area: str       # "slot rK" or a strip name


def pages(fp: Floorplan) -> List[Page]:
    """The slots (one page per row) and the strips cut into pages (aligned to each strip's west edge)."""
    out = [Page(s.x, y, s.name) for s in fp.slots() for y in range(s.y, s.y + s.h)]
    out += [Page(x, y, a) for a, x, y in fp.gdn_slots()]
    for r in fp.strips:
        for y in range(r.y, r.y + r.h):
            out += [Page(r.x + PAGE_W * i, y, r.name) for i in range(r.w // PAGE_W)]
    return out


def distance(anchor: Tuple[int, int], p: Page) -> int:
    """Hops from a band centre to the far end of a page: into the cache columns, along them to the page's
    row (or the strip's), then along that row (Manhattan)."""
    ax, ay = anchor
    far = p.x + PAGE_W - 1 if p.x + PAGE_W - 1 - ax >= ax - p.x else p.x
    return abs(far - ax) + abs(p.y - ay)


@dataclass
class Pool:
    group: str
    anchor: Tuple[int, int]
    nr: int                                     # positions per page
    pages: List[Page] = field(default_factory=list)
    dist: List[int] = field(default_factory=list)

    @property
    def positions(self) -> int:
        return len(self.pages) * self.nr

    def summary(self) -> Dict[str, object]:
        by: Dict[str, int] = {}
        for p in self.pages:
            by[p.area] = by.get(p.area, 0) + 1
        d = sorted(self.dist)
        far = d[-1] if d else 0
        return dict(group=self.group, anchor=list(self.anchor), nr=self.nr, pages=len(self.pages),
                    pes=PAGE_W * len(self.pages), positions=self.positions, by_area=by, max_hops=far,
                    median_hops=d[len(d) // 2] if d else 0, corridor_cycles=round(2 * HOP_CYCLES * far))


def assign_pools(fp: Floorplan, nr: int, nr_mtp: int, max_hops: Optional[int] = None,
                 removed: int = 0) -> Tuple[List[Pool], int]:
    """Water-filling (see the module doc). `max_hops` bounds a page's distance from its band; `removed`
    pages are taken away first, spread over the strips (stand-in for strip PEs other components use).
    Returns the pools and the context (the smallest group's positions)."""
    allp = pages(fp)
    strip_idx = [i for i, p in enumerate(allp) if not p.area.startswith(("slot", "gdn"))]
    taken = [False] * len(allp)
    if removed:
        step = len(strip_idx) / removed
        for j in range(removed):
            taken[strip_idx[int(j * step)]] = True
    pools, order = [], []
    for name, anchor, areas in fp.groups():
        pools.append(Pool(name, anchor, nr_mtp if name.startswith("mtp") else nr))
        d = sorted((distance(anchor, q), i) for i, q in enumerate(allp) if q.area in areas)
        order.append([i for h, i in d if max_hops is None or h <= max_hops])
    nxt = [0] * len(pools)
    heap = [(0, k) for k in range(len(pools))]
    while heap:
        _, k = heapq.heappop(heap)
        o = order[k]
        while nxt[k] < len(o) and taken[o[nxt[k]]]:
            nxt[k] += 1
        if nxt[k] == len(o):
            break                                # group k is out of pages: the context is its positions
        i = o[nxt[k]]
        taken[i] = True
        pools[k].pages.append(allp[i])
        pools[k].dist.append(distance(pools[k].anchor, allp[i]))
        heapq.heappush(heap, (pools[k].positions, k))
    return pools, min(p.positions for p in pools)


def hop_limit(fp: Floorplan, nr: int, nr_mtp: int, keep: float = 0.99, removed: int = 0) -> int:
    """The smallest page-distance bound (hops, multiple of 25) that keeps `keep` of the unbounded context."""
    full = assign_pools(fp, nr, nr_mtp, removed=removed)[1]
    lo, hi = 0, 80                                  # bound = 25 * k
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if assign_pools(fp, nr, nr_mtp, 25 * mid, removed)[1] >= keep * full else (mid, hi)
    return 25 * hi


def summary(fp: Floorplan, nr: int, nr_mtp: int, max_hops: Optional[int] = None,
            removed: int = 0) -> Dict[str, object]:
    fp.validate()
    if max_hops is None:
        max_hops = hop_limit(fp, nr, nr_mtp, removed=removed)
    pools, ctx = assign_pools(fp, nr, nr_mtp, max_hops, removed)
    pg = pages(fp)
    return dict(
        name=fp.name, doc=fp.doc, program=list(PROGRAM), extent=list(fp.extent),
        origins=[list(o) for o in fp.origins], reserved=[asdict(r) for r in fp.reserved],
        strips=[asdict(r) for r in fp.strips], zones=[list(z) for z in fp.zones], mtp=fp.mtp,
        strip_pes=sum(r.pes for r in fp.strips), slot_pes=sum(s.pes for s in fp.slots()),
        gdn_slot_pes=PAGE_W * len(fp.gdn_slots()),
        pages=len(pg), page_pes=PAGE_W * len(pg), removed_pages=removed, nr=nr, nr_mtp=nr_mtp,
        max_hops=max_hops, context=ctx, context_unbounded=assign_pools(fp, nr, nr_mtp, removed=removed)[1],
        pools=[p.summary() for p in pools], unused_pages=len(pg) - removed - sum(len(p.pages) for p in pools))


# ------------------------------------------------------------------------------------------------
# The floorplans
# ------------------------------------------------------------------------------------------------

HEAD = Rect("lm_head", 697, 0, 58, 1167, "final norm + lm_head + argmax, K = 90 x M = 213 (docs/lmhead.md): built")
HEAD_YH, HEAD_XR = 583, 28  # the head row and row-end column of HEAD (gen/lmhead.Geometry(**PROD).YH, .XR)
HEAD12 = Rect("lm_head", 697, 0, 58, 876, "the same head with 12-bit lossless tiles (M = 284 rows per cell, "
                                          "875 row ends): not built")


def _snake(RW: int, ys: Sequence[int], gap: int = 1) -> Tuple[Tuple[int, int], ...]:
    """2 x 2 snake (0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left) with the region rows at ys."""
    xs = (0, RW + gap)
    return ((xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1]))


def floorplans(geom: RegionGeometry = RegionGeometry()) -> Dict[str, Floorplan]:
    RW, RH, XA = geom.RW, geom.RH, geom.XA
    W2 = 2 * RW + 1                                 # the two region columns and the gap column between them
    out: List[Floorplan] = []

    # v2, as built (gen/wafer.py snake, GAP = 1): the 79 spare rows below the regions. The top regions'
    # corridors to the south strip would cross the bottom regions' slots (> 20 colors with their pools), so
    # their zone is the 1-row gap between the region rows only.
    gap_row = Rect("gap row", 0, RH, W2, 1)
    south = Rect("south strip", 0, 2 * RH + 1, W2, PROGRAM[1] - 2 * RH - 1)
    out.append(Floorplan(
        "v2", "as built: regions 2 x 2 from (0, 0), 1 idle column / row between them, the head east of them, the "
              "79 spare rows below (south strip)",
        _snake(RW, (0, RH + 1)), (W2, 2 * RH + 1), (HEAD,), (gap_row, south),
        (("gap row",), ("gap row",), ("gap row", "south strip"), ("gap row", "south strip")), geom=geom))

    # v3: the 80 spare rows as strips of 20 / 40 / 20 rows above, between and below the region rows, so every
    # region has free rows along both of its long edges; the middle strip is shared by all four regions
    top, mid = 20, 40
    ys = (top, top + RH + mid)
    T = Rect("top strip", 0, 0, W2, top)
    M = Rect("middle strip", 0, ys[0] + RH, W2, mid)
    B = Rect("bottom strip", 0, ys[1] + RH, W2, PROGRAM[1] - ys[1] - RH)
    zones3 = (("top strip", "middle strip"),) * 2 + (("middle strip", "bottom strip"),) * 2
    doc3 = ("context-max: the spare rows as strips of 20 / 40 / 20 rows above, between and below the region rows; "
            "head as built")
    out.append(Floorplan("v3", doc3, _snake(RW, ys), (W2, PROGRAM[1]), (HEAD,), (T, M, B), zones3, geom=geom))

    # v3-b16: strips of 20 / 44 / 16 rows (the bottom regions 4 rows lower): with the 40-row MTP region in the
    # middle strip its 4 middle bands get 11 rows, the 2 bottom bands 8 (docs/context-max.md §11.6, §11.7)
    mid16 = 44
    ys16 = (top, top + RH + mid16)
    M16 = Rect("middle strip", 0, ys16[0] + RH, W2, mid16)
    B16 = Rect("bottom strip", 0, ys16[1] + RH, W2, PROGRAM[1] - ys16[1] - RH)
    out.append(Floorplan("v3-b16", doc3.replace("20 / 40 / 20", "20 / 44 / 16"), _snake(RW, ys16), (W2, PROGRAM[1]),
                         (HEAD,), (T, M16, B16), zones3, geom=geom))

    # v3-mtp-rect: the MTP layer as its own rectangle in the middle strip, between the attention columns of
    # the two region columns (13,560 PEs; estimate 14,080, docs/memory-budget.md), beside region 3 (its input
    # h) and on the way to the head (its output); its KV pages in any strip (its own band reaches them along
    # the strips)
    mx0, mx1 = XA + PAGE_W + 1, RW + 1 + XA
    mtp = Rect("mtp", mx0, M.y, mx1 - mx0, mid, "MTP layer (fc + attention + MLP) as its own small region")
    Mw, Me = Rect("middle strip", 0, M.y, mx0, mid), Rect("middle strip", mx1, M.y, W2 - mx1, mid)
    out.append(Floorplan("v3-mtp-rect", doc3 + "; the MTP layer in the middle of the middle strip",
                         _snake(RW, ys), (W2, PROGRAM[1]), (HEAD, mtp), (T, Mw, Me, B), zones3, mtp="rect:mtp",
                         mtp_zone=("top strip", "middle strip", "bottom strip"), geom=geom))

    # v3-mtp-region3: the MTP layer's blocks in region 3's cells (needs memcpy-free cells), its KV in region 3's
    # zone (one more KV group per region-3 group, 1 layer per page)
    out.append(Floorplan("v3-mtp-region3", doc3 + "; the MTP layer's blocks in region 3's cells",
                         _snake(RW, ys), (W2, PROGRAM[1]), (HEAD,), (T, M, B), zones3, mtp="region:3", geom=geom))

    # v3-max: v3-mtp-region3 + the 12-bit lm_head (58 x 876): the east strip below it is a KV strip that the
    # bottom regions reach through the bottom strip
    E = Rect("east strip", 697, HEAD12.h, PROGRAM[0] - 697, PROGRAM[1] - HEAD12.h)
    zones_max = zones3[:2] + (("middle strip", "bottom strip", "east strip"),) * 2
    out.append(Floorplan("v3-max", doc3.replace("head as built", "12-bit lm_head") + "; the MTP layer's blocks in "
                         "region 3's cells", _snake(RW, ys), (PROGRAM[0], PROGRAM[1]), (HEAD12,), (T, M, B, E),
                         zones_max, mtp="region:3", geom=geom))
    return {fp.name: fp for fp in out}


def get(name: str, plan: Optional[Path] = None) -> Floorplan:
    geom = RegionGeometry.from_plan(plan) if plan else RegionGeometry()
    fps = floorplans(geom)
    if name not in fps:
        raise SystemExit(f"unknown floorplan {name!r}; known: {', '.join(fps)}")
    fp = fps[name]
    fp.validate()
    return fp


# ------------------------------------------------------------------------------------------------
# Production placements of v3: every component's rectangles (docs/context-max.md §11)
# ------------------------------------------------------------------------------------------------
# The water-filling model above is an upper bound. The production placements below are explicit: the lm_head,
# the MTP region, the embedding's whole-PE remainder and one far KV sub-pool per KV group (a "band", the
# paged KV cache's strip plan, docs/kv-pages.md §8), plus the routes that cross the strips. A band is Gy
# rows of 9-column strips in the strip next to its region: strip 0 x-aligned with the group's slot (the
# corridor runs straight up or down the slot columns) and strips west and east of it. Each 10-row band row
# belongs to one group per region column; the context is the smallest group's positions.

NR_SLOT = 136               # measured: cache_kv.csl in a pool without far sub-pools (docs/kv-pages.md §3)
NR_FAR = 132                # measured: pools with far sub-pools need 512 B of stack (docs/kv-pages.md §8)
SLOT_PAGES = 136            # per KV group: the region's 544 slot pages (one per row, the head row excluded) / 4
BAND_ROWS = 10              # rows of a band (sub-pools need Gy >= 8)
MTP_RECT = Rect("mtp", 188, 565, 331, 40, "MTP region as built (gen/mtp.py --NR 208, docs/mtp.md §6): heads at "
                                          "y 565, KV pages x 510 .. 518, 8 per group")
MTP_KV_IN_RECT = 8 * DEFAULT_NR_MTP     # positions per MTP KV group in its own pages (f16, NR 208)
EMBED_WHOLE = {             # whole PEs the embedding's records still need after the spare words
    "today": 27_699,        # measured plan: holders without cell holders (docs/embedding.md §9.1)
    "final": 7_000,         # estimate: + memcpy-free cell holders in regions 1..3 (docs/embedding.md §9.8)
}


@dataclass(frozen=True)
class Band:
    """A KV group's far sub-pool: rows y0 .. y0 + Gy - 1, strip 0 at x = strip0 and the strips west / east of it
    (first columns, nearest first)."""
    group: str
    region: int
    kv_group: int
    y0: int
    Gy: int
    strip0: int
    west: Tuple[int, ...] = ()
    east: Tuple[int, ...] = ()

    @property
    def strips(self) -> int:
        return 1 + len(self.west) + len(self.east)

    @property
    def pages(self) -> int:
        return self.Gy * self.strips

    @property
    def x_range(self) -> Tuple[int, int]:
        return (min((self.strip0,) + self.west), max((self.strip0,) + self.east) + PAGE_W - 1)

    def rect(self) -> Rect:
        a, b = self.x_range
        return Rect(f"band {self.group}", a, self.y0, b - a + 1, self.Gy)

    def spec(self) -> dict:
        """gen/kv_pool.SubPool fields of the band (strips sorted west to east; strip 0 is `strip0`)."""
        return dict(group=self.group, region=self.region, kv_group=self.kv_group, y0=self.y0, Gy=self.Gy,
                    strip0=self.strip0, x0=sorted((self.strip0,) + self.west + self.east), west=list(self.west),
                    east=list(self.east), pages=self.pages, rect=asdict(self.rect()))


@dataclass(frozen=True)
class Route:
    """A route that crosses the strips (reserved: the PEs it passes keep its color free)."""
    name: str
    rect: Rect
    color: Optional[int]
    built: bool
    note: str = ""


@dataclass(frozen=True)
class Placement:
    name: str
    doc: str
    fp: Floorplan
    reserved: Tuple[Rect, ...]          # lm_head, MTP region, embedding rectangles (whole PEs)
    bands: Tuple[Band, ...]             # far sub-pools; a group without one runs on its slot alone
    embed_need: int                     # whole PEs the embedding needs in this configuration
    routes: Tuple[Route, ...] = ()

    def embed_rects(self) -> List[Rect]:
        return [r for r in self.reserved if r.name.startswith("embedding")]

    def validate(self) -> None:
        self.fp.validate()
        occ = self.fp.regions() + list(self.reserved) + [b.rect() for b in self.bands]
        for i, a in enumerate(occ):
            assert 0 <= a.x and 0 <= a.y and a.x + a.w <= PROGRAM[0] and a.y + a.h <= PROGRAM[1], a
            for b in occ[i + 1:]:
                assert not a.overlaps(b), (a.name, b.name)
        g = self.fp.geom
        for b in self.bands:
            ox, _ = self.fp.origins[b.region]
            assert b.strip0 == ox + g.XA + 1, (b.group, "strip 0 is x-aligned with the slot")
            assert b.Gy >= 8 and any(s.contains(b.x_range[0], b.y0) and s.contains(b.x_range[1], b.y0 + b.Gy - 1)
                                     for s in self.fp.strips), (b.group, "a band lies in one strip")
            xs = sorted((b.strip0,) + b.west + b.east)
            assert all(q - p >= PAGE_W for p, q in zip(xs, xs[1:]))
        assert sum(r.pes for r in self.embed_rects()) >= self.embed_need, "the embedding rectangles are too small"

    def groups(self) -> List[Dict[str, object]]:
        by = {b.group: b for b in self.bands}
        out = []
        for name, anchor, _ in self.fp.groups():
            if name.startswith("mtp"):
                continue
            b = by.get(name)
            nr = NR_FAR if b else NR_SLOT
            far = b.pages if b else 0
            hops = 0
            if b:
                a, z = b.x_range
                far_y = max(abs(b.y0 - anchor[1]), abs(b.y0 + b.Gy - 1 - anchor[1]))
                hops = max(abs(a - anchor[0]), abs(z - anchor[0])) + far_y
            out.append(dict(group=name, anchor=list(anchor), slot_pages=SLOT_PAGES, band_pages=far, nr=nr,
                            positions=(SLOT_PAGES + far) * nr, max_hops=hops,
                            band=b.spec() if b else None))
        return out

    def context(self) -> Tuple[int, str]:
        gs = self.groups()
        g = min(gs, key=lambda r: r["positions"])
        return g["positions"], g["group"]

    def summary(self) -> Dict[str, object]:
        self.validate()
        ctx, short = self.context()
        strips = sum(s.pes for s in self.fp.strips)
        bands = sum(b.rect().pes for b in self.bands)
        emb = sum(r.pes for r in self.embed_rects())
        mtp = sum(r.pes for r in self.reserved if r.name == "mtp")
        return dict(name=self.name, doc=self.doc, origins=[list(o) for o in self.fp.origins],
                    reserved=[asdict(r) for r in self.reserved], routes=[asdict(r) for r in self.routes],
                    strip_pes=strips, band_pes=bands, embedding_pes=emb, embedding_need=self.embed_need,
                    mtp_pes=mtp, idle_strip_pes=strips - bands - emb - mtp, context=ctx, binding_group=short,
                    mtp_kv_positions=MTP_KV_IN_RECT, groups=self.groups())


def _band(fp: Floorplan, region: int, kv_group: int, y0: int, x_lo: int, x_hi: int, max_strips: int = 99,
          side: str = "both", Gy: int = BAND_ROWS) -> Band:
    """The band of (region, kv_group) on rows y0 .. y0 + Gy - 1: strip 0 at the slot's x, then the strips that fit in
    [x_lo, x_hi] (nearest first; side 'west' / 'east' / 'both'), at most max_strips in all."""
    ox, _ = fp.origins[region]
    s0 = ox + fp.geom.XA + 1
    west = [s0 - PAGE_W * k for k in range(1, 40) if s0 - PAGE_W * k >= x_lo] if side in ("west", "both") else []
    east = [s0 + PAGE_W * k for k in range(1, 40) if s0 + PAGE_W * k + PAGE_W - 1 <= x_hi] if side in ("east", "both") else []
    keep = max_strips - 1
    w = list(west[:keep])
    e = list(east[:max(0, keep - len(w))])
    return Band(f"r{region}g{kv_group}", region, kv_group, y0, Gy, s0, tuple(w), tuple(e))


def _band_rows(fp: Floorplan) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """(first row, rows) of each group's band: in the strip next to the group's half of the region (2 bands in the
    top and bottom strips, 4 in the middle strip), the group nearer the region edge on the outer band (its
    corridor is the shorter one), the other on the inner."""
    T, M, B = fp.strips[0], fp.strips[1], fp.strips[2]
    t, m, b = T.h // 2, M.h // 4, B.h // 2
    rows = {}
    for r in (0, 1):                                   # top regions: g0 / g1 above, g2 / g3 below
        rows[(r, 0)], rows[(r, 1)] = (T.y, t), (T.y + t, T.h - t)
        rows[(r, 2)], rows[(r, 3)] = (M.y, m), (M.y + m, m)
    for r in (2, 3):                                   # bottom regions: g0 / g1 above, g2 / g3 below
        rows[(r, 0)], rows[(r, 1)] = (M.y + 2 * m, m), (M.y + 3 * m, M.h - 3 * m)
        rows[(r, 2)], rows[(r, 3)] = (B.y, b), (B.y + b, B.h - b)
    return rows


def _strip_routes(fp: Floorplan, mtp: bool) -> Tuple[Route, ...]:
    """Routes that cross the strips (gen/handoff.plan_handoff on the floorplan's origins with the head; measured
    on the check_main builds of v3 and v3-b16) and the planned ones."""
    M = fp.strips[1]
    last = M.y + M.h - 1
    out = [Route("hand-off 1 -> 2 (vertical lanes)", Rect("ho12", 349, M.y, 348, M.h), 17, True,
                 f"320 lanes down region 1 / 2's head columns x 349 .. 508, 537 .. 696 through the whole middle "
                 f"strip ({319 * M.h:,} PEs)"),
           Route("region 3 -> lm_head lane", Rect("ho3h-row", 298, last, 399, 1), 9, True,
                 f"along the middle strip's last row y {last} east to the head"),
           Route("region 3 -> lm_head lane (column)", Rect("ho3h-col", 537, M.y, 1, M.h), 16, True,
                 "up x 537 through the middle strip")]
    if mtp:
        out += [Route("MTP y -> lm_head (planned)", Rect("mtp-out", 519, MTP_RECT.y, 178, 20), None, False,
                      f"from the MTP heads (y {MTP_RECT.y}) east to the lm_head's column heads (697.., 583): one "
                      f"color along rows {MTP_RECT.y} .. {MTP_RECT.y + 19}, x 519 .. 696 (docs/mtp.md §6.7 item 3)"),
                Route("token / embedding row -> MTP row ends (planned)", Rect("mtp-in", 509, MTP_RECT.y, 1, 40), None,
                      False, "the MTP's inputs e and n reach its row-end column x 509 (docs/mtp.md §6.7 item 2)")]
    return tuple(out)


PRODUCTION = "v3p-final-b16"     # the production v3 target (docs/context-max.md §11.7)


def _final(fp: Floorplan, name: str, doc: str) -> Placement:
    """The final placement on a v3-shaped floorplan (cell holders built, ~7k whole embedding PEs): the MTP region in
    the middle strip as built, so the 8 middle-strip bands keep the strips on one side of strip 0 (west column: 19
    west; east column: 1 west + 17 east); the top-strip bands give their east strips to the embedding (home
    columns above region 0's east half, lanes south into region 0, extras above region 1); the bottom-strip bands
    stay whole; middle-strip rows below the MTP region (if any) hold embedding records."""
    RW = fp.geom.RW
    T, M, B = fp.strips
    bands = []
    for (r, g), (y0, gy) in sorted(_band_rows(fp).items()):
        lo, hi = (0, RW - 1) if fp.origins[r][0] == 0 else (RW + 1, 2 * RW)
        if y0 in range(M.y, M.y + M.h):
            if lo == 0:
                hi = MTP_RECT.x - 1
            else:
                lo = MTP_RECT.x + MTP_RECT.w
        bands.append(_band(fp, r, g, y0, lo, hi, side="west" if y0 in range(T.y, T.y + T.h) else "both", Gy=gy))
    emb = (Rect("embedding T0", 188, 0, 161, T.h, "above region 0's east half + the gap column: home columns of "
                "slices 160 .. 319 (lanes south through region 0's north-half cells on 13)"),
           Rect("embedding T1", 537, 0, 160, T.h, "above region 1 east of its band: extras (T flows along the top "
                "strip rows)"),
           Rect("embedding T0w", 0, 0, 8, T.h, "above region 0, west of its bands: home columns of slices 0 .. 7"),
           Rect("embedding T1w", 349, 0, 8, T.h, "above region 1, west of its bands: extras"),
           Rect("embedding M0w", 0, M.y, 8, M.h, "middle strip, west of the bands"),
           Rect("embedding M1e", 690, M.y, 7, M.h, "middle strip, east of the bands"))
    under = M.y + M.h - (MTP_RECT.y + MTP_RECT.h)
    if under > 0:
        emb += (Rect("embedding Mu", MTP_RECT.x, MTP_RECT.y + MTP_RECT.h, MTP_RECT.w, under,
                     "middle strip below the MTP region: extras (T flows along these rows)"),)
    return Placement(name, doc, fp, (HEAD, MTP_RECT) + emb, tuple(bands), EMBED_WHOLE["final"], _strip_routes(fp, True))


def _today(fp: Floorplan, final: Placement) -> Placement:
    """Today (no cell holders: 27,699 whole embedding PEs): the embedding takes the whole top strip and the middle
    strip beside the MTP region (home columns above and below region 0); the bottom-strip bands stay whole; 12
    groups run on their slots alone."""
    T, M, B = fp.strips
    W2 = 2 * fp.geom.RW + 1
    bands = [b for b in final.bands if b.y0 >= B.y]
    emb = (Rect("embedding T", 0, 0, W2, T.h, "home columns above region 0 (lanes south), extras above region 1"),
           Rect("embedding Mw", 0, M.y, MTP_RECT.x, M.h, "below region 0's west half: home columns of slices "
                "0 .. 159 (lanes north, as built), extras"),
           Rect("embedding Me", MTP_RECT.x + MTP_RECT.w, M.y, W2 - MTP_RECT.x - MTP_RECT.w, M.h, "extras"))
    under = M.y + M.h - (MTP_RECT.y + MTP_RECT.h)
    if under > 0:
        emb += (Rect("embedding Mu", MTP_RECT.x, MTP_RECT.y + MTP_RECT.h, MTP_RECT.w, under, "extras"),)
    return Placement(
        "v3p-today", f"today on {fp.name} (holders without cell holders, 27,699 whole embedding PEs): MTP region as "
                     "built, the embedding in the top strip and the middle strip beside the MTP, bands in the bottom "
                     "strip only", fp, (HEAD, MTP_RECT) + emb, tuple(bands), EMBED_WHOLE["today"], _strip_routes(fp, True))


def _today_balanced(fp: Floorplan, keep: Dict[str, int]) -> Placement:
    """Today, balanced (needs embedding lanes from the bottom strip north through region 3 and the middle strip):
    every band keeps strip 0 + keep[strip] - 1 strips, the embedding takes the rest of every strip."""
    RW = fp.geom.RW
    W2 = 2 * RW + 1
    T, M, B = fp.strips
    bands, emb = [], []
    for (r, g), (y0, gy) in sorted(_band_rows(fp).items()):
        lo, hi = (0, RW - 1) if fp.origins[r][0] == 0 else (RW + 1, W2 - 1)
        strip = T if y0 in range(T.y, T.y + T.h) else M if y0 in range(M.y, M.y + M.h) else B
        if strip is M:
            if lo == 0:
                hi = MTP_RECT.x - 1
            else:
                lo = MTP_RECT.x + MTP_RECT.w
        bands.append(_band(fp, r, g, y0, lo, hi, max_strips=keep[strip.name], side="west" if lo == 0 or strip is not M
                           else "both", Gy=gy))
    for st in (T, M, B):
        occ = [b.rect() for b in bands if st.contains(b.x_range[0], b.y0)] + ([MTP_RECT] if st is M else [])
        emb += [Rect(f"embedding {st.name.split()[0]} {f.x}..{f.x + f.w - 1} x {f.y}..{f.y + f.h - 1}", f.x, f.y, f.w,
                     f.h, "embedding records (whole PEs)")
                for f in free_rects(W2, PROGRAM[1], occ + fp.regions() + [
                    Rect("outside", 0, 0, W2, st.y), Rect("outside", 0, st.y + st.h, W2, PROGRAM[1] - st.y - st.h)])]
    return Placement(
        "v3p-today-b", f"today on {fp.name}, balanced: bands of {keep[T.name]} / {keep[M.name]} / {keep[B.name]} strips "
                       "(top / middle / bottom), the embedding in the rest of all three strips (needs lanes from the "
                       "bottom strip through region 3)", fp, (HEAD, MTP_RECT) + tuple(emb), tuple(bands),
        EMBED_WHOLE["today"], _strip_routes(fp, True) + (Route(
            "embedding lanes from the bottom strip (planned)", Rect("emb-b", 0, fp.origins[3][1], 348, fp.geom.RH),
            None, False, "north through region 3's cell columns (9 / 13 free) and the middle strip to region 0's "
            "heads: ~860 hops, +1.4k cycles per lookup"),))


def _mtp_as_embedding(final: Placement, mtp_holders: bool = True) -> Placement:
    """An option of the production placement for builds without the MTP region (the b16 milestone, 2026-12-01): the
    MTP rectangle holds embedding records (whole PEs, csl/mlp/idle_holder.csl), and the bands with pages beyond the
    binding groups' (the bottom bands, 296 far pages, and the west-column middle bands, 220) keep only as many strips
    as the binding top bands' 200 far pages need (25 and 19), their freed strip PEs holding records too. So the cell
    holders can give room to their run-time route code (docs/embedding.md §10.7) at the same context. Every other
    rectangle as in `final`; the MTP's planned routes are left out. Track A2 takes the rectangle back."""
    fp = final.fp
    RW = fp.geom.RW
    T, M, B = fp.strips
    need = min(b.pages for b in final.bands)                      # the binding groups' far pages
    bands = []
    for b in final.bands:
        lo, hi = (0, RW - 1) if fp.origins[b.region][0] == 0 else (RW + 1, 2 * RW)
        in_m = b.y0 in range(M.y, M.y + M.h)
        if in_m:
            if lo == 0:
                hi = MTP_RECT.x - 1
            else:
                lo = MTP_RECT.x + MTP_RECT.w
        side = "west" if b.y0 in range(T.y, T.y + T.h) else "both"
        keep = -(-need // b.Gy) if b.pages > need and -(-need // b.Gy) * b.Gy < b.pages else 99
        bands.append(_band(fp, b.region, b.kv_group, b.y0, lo, hi, max_strips=keep, side=side, Gy=b.Gy))
    emb = Rect("embedding MTP", MTP_RECT.x, MTP_RECT.y, MTP_RECT.w, MTP_RECT.h,
               "option: the MTP rectangle as embedding holders until the MTP region is built (rows above y 605 extend "
               "the top regions' south-arm columns; the rows below it, the bottom regions' north arms)")
    reserved = tuple(emb if r.name == "mtp" and mtp_holders else r for r in final.reserved)
    W2 = 2 * RW + 1
    freed = []
    for st in (M, B):                                             # the strip PEs no band, rectangle or region takes
        occ = [b.rect() for b in bands] + list(reserved) + fp.regions() + [
            Rect("outside", 0, 0, W2, st.y), Rect("outside", 0, st.y + st.h, W2, PROGRAM[1] - st.y - st.h),
            Rect("gap column", RW, 0, 1, PROGRAM[1])]
        freed += [Rect(f"embedding {st.name.split()[0]} {f.x}..{f.x + f.w - 1}", f.x, f.y, f.w, f.h,
                       "option: strip PEs of the trimmed bands") for f in free_rects(W2, PROGRAM[1], occ)]
    if not mtp_holders:                           # the trims alone (the MTP region stays): durable-room analyses
        return Placement(final.name + "-trim", final.doc + "; option: the trimmed bands' strips hold embedding records",
                         fp, reserved + tuple(freed), tuple(bands), final.embed_need, final.routes)
    routes = tuple(r for r in final.routes if r.color is not None)
    return Placement(final.name + "-mtpemb", final.doc + "; option: the MTP rectangle and the trimmed bands' strips "
                     "hold embedding records", fp, reserved + tuple(freed), tuple(bands), final.embed_need, routes)


# The MTP region's lanes on the integrated placement (docs/integrated-build.md §4), planned: one color and one route per
# lane (a chain: a head row with two alternating colors), which the placeholders of tools/ci_integrated.py hold until
# the real roles replace them; reserved in the placement, so the embedding plan and the far pools keep them free.
# (name, color, rect) in wafer coordinates.
# * e: region 0's head-row chain, then a lane to the MTP e port (the row-end column's top, taken from the EAST). No
#   one color is free from region 0's east end across region 1's row-end column, so the lane changes color at a relay
#   PE, the gap column's foot (MTP_E_RELAY; reserved: not an embedding holder).
# * y: the MTP heads' chain from the highest head to the lowest (the vocabulary columns get their values ascending:
#   docs/integrated-build.md §4.3), then from its west end north to y 563, east along it to the vocabulary head's east
#   column and south into the head row's highest column from the NORTH (the first row near the MTP with a color free
#   end to end).
# * g: the vocabulary head row's chain, then a lane to the MTP g port (the row-end column's bottom, from the EAST).
# * tag: the corner to the MTP norm root (the row-end column's top, from the EAST).
# The arrival report (deciding head -> corner) is inside the vocabulary head: gen/lmhead.plan(two=True) colors it.
MTP_LANE_COLORS = dict(e_chain=(11, 14), e_in=17, e=9, y_chain=(7, 11), y=9, g_chain=(2, 3), g=6, tag=15)
MTP_E_RELAY = (348, 564)
MTP_Y_ROW = 563             # the y lane's row: the first one near the MTP with a color free end to end
MTP_TAG_ROW = 598           # the tag's row (likewise)


def mtp_lanes(fp: Floorplan) -> List[Tuple[str, int, Rect]]:
    g, M, C = fp.geom, fp.strips[1], MTP_LANE_COLORS
    ox0, oy0 = fp.origins[0]
    yh, last = oy0 + g.YH, M.y - 1                       # region 0's head row; the top regions' last row
    xg = ox0 + g.RW                                      # the gap column
    assert MTP_E_RELAY == (xg, last)
    xm, ym = MTP_RECT.x, MTP_RECT.y
    xe, ybot = xm + 321, ym + MTP_RECT.h - 1             # the MTP row-end column (gen/mtp.py x 321) and its last row
    hx, hy, hw, hxr = HEAD.x, HEAD_YH, HEAD.w, HEAD_XR    # the vocabulary head: x 0, head row, width, corner column
    tag_row, y_row = MTP_TAG_ROW, MTP_Y_ROW
    return [("e chain: region 0 head row W -> E", c, Rect("e-chain", ox0, yh, g.RW - 1, 1)) for c in C["e_chain"]] + [
        ("e lane: region 0 east end -> the relay", C["e_in"], Rect("e-exit", xg - 1, yh, 2, 1)),
        ("e lane: down the gap column to the relay", C["e_in"], Rect("e-gap", xg, yh + 1, 1, last - yh)),
        ("e lane: the relay -> east along the top regions' last row", C["e"], Rect("e-row", xg, last, xe + 2 - xg, 1)),
        ("e lane: into the MTP e port from the east", C["e"], Rect("e-in", xe + 1, ym, 1, 1))] + [
        ("y chain: MTP head row", c, Rect("y-chain", xm + 1, ym, 320, 1)) for c in C["y_chain"]] + [
        ("y lane: from the lowest MTP head north", C["y"], Rect("y-up", xm + 1, y_row, 1, ym - y_row + 1)),
        ("y lane: east to the vocabulary head's east column", C["y"], Rect("y-row", xm + 2, y_row, hx + hw - xm - 2, 1)),
        ("y lane: south into the head row's highest column", C["y"], Rect("y-down", hx + hw - 1, y_row + 1, 1,
                                                                            hy - y_row - 1))] + [
        ("g chain: vocabulary head row", c, Rect("g-chain", hx, hy, hw, 1)) for c in C["g_chain"]] + [
        ("g lane: vocabulary head -> MTP g port", C["g"], Rect("g-col", hx, hy + 1, 1, ybot - hy)),
        ("g lane: into the MTP g port from the east", C["g"], Rect("g-row", xe + 1, ybot, hx - xe - 1, 1)),
        ("tag: corner -> south along the corner column", C["tag"], Rect("t-col", hx + hxr, hy + 1, 1, tag_row - hy)),
        ("tag: west along y 598", C["tag"], Rect("t-row", xe + 1, tag_row, hx + hxr - xe - 1, 1)),
        ("tag: north along x 510, into the MTP norm root from the east", C["tag"], Rect("t-up", xe + 1, ym, 1,
                                                                                         tag_row - ym))]


def mtp_paths(fp: Floorplan) -> Dict[str, Tuple[Tuple[int, int], ...]]:
    """The lanes' travel routes as gen/handoff.MtpTarget.paths: per travel, the corner points after its source (wafer
    coordinates; the planner starts each at the source: the chain's exit head, the corner or the relay), the last one
    its sink, or the port's east neighbour (e, g: the MTP region routes the port itself). The same routes mtp_lanes
    reserves."""
    g, M = fp.geom, fp.strips[1]
    ox0, oy0 = fp.origins[0]
    yh, last, xg = oy0 + g.YH, M.y - 1, ox0 + g.RW
    xm, ym = MTP_RECT.x, MTP_RECT.y
    xe, ybot = xm + 321, ym + MTP_RECT.h - 1
    hx, hy, hw, hxr = HEAD.x, HEAD_YH, HEAD.w, HEAD_XR
    return dict(
        y=((xm + 1, MTP_Y_ROW), (hx + hw - 1, MTP_Y_ROW), (hx + hw - 1, hy)),     # lowest MTP head -> highest column
        tag=((hx + hxr, MTP_TAG_ROW), (xe + 1, MTP_TAG_ROW), (xe + 1, ym), (xe, ym)),   # corner -> MTP norm root
        g=((hx, ybot), (xe + 1, ybot)),                                          # lowest column -> the g port's east
        e_in=((xg, yh), MTP_E_RELAY),                                            # region 0's east head -> the relay
        e=((xe + 1, last), (xe + 1, ym)))                                        # the relay -> the e port's east


def _with_mtp_lanes(p: Placement) -> Placement:
    """The placement with the MTP lanes reserved (planned routes with colors: the embedding plan keeps them free) and
    the e lane's relay PE (no embedding holder)."""
    lanes = tuple(Route(f"{n} (planned)", r, c, False) for n, c, r in mtp_lanes(p.fp))
    relay = Rect("e relay", MTP_E_RELAY[0], MTP_E_RELAY[1], 1, 1, "the e lane's relay (17 in from the north, 9 out "
                 "to the east)")
    return Placement(p.name, p.doc + "; the MTP lanes reserved (planned)", p.fp, p.reserved + (relay,), p.bands,
                     p.embed_need, p.routes + lanes)


def placements(geom: RegionGeometry = RegionGeometry()) -> Dict[str, Placement]:
    """The production placements of floorplan v3 (docs/context-max.md §11): the final one on v3-b16 (PRODUCTION)
    and on v3 (the option), and today's two on the production floorplan v3-b16."""
    fps = floorplans(geom)
    final16 = _final(fps["v3-b16"], "v3p-final-b16", "production v3 target: strips 20 / 44 / 16, cell holders, MTP "
                     "region as built; top bands 10 rows x 20 strips, middle 11 rows x 20 / 19, bottom 8 rows x 37; the "
                     "~7k whole embedding PEs east of the top bands and below the MTP region")
    final = _final(fps["v3"], "v3p-final", "option: strips 20 / 40 / 20, cell holders, MTP region in the middle strip "
                   "(as built), the ~7k whole embedding PEs in the top strip east of the top bands, 16 bands (top 20 "
                   "strips, middle 19-20, bottom 37)")
    fp16 = fps["v3-b16"]
    T, M, B = fp16.strips
    out = [final16, final, _today(fp16, final16),
           _today_balanced(fp16, {T.name: 10, M.name: 9, B.name: 13}), _mtp_as_embedding(final16),
           _with_mtp_lanes(_mtp_as_embedding(final16, mtp_holders=False))]
    return {p.name: p for p in out}


def get_placement(name: str, plan: Optional[Path] = None) -> Placement:
    geom = RegionGeometry.from_plan(plan) if plan else RegionGeometry()
    ps = placements(geom)
    if name not in ps:
        raise SystemExit(f"unknown placement {name!r}; known: {', '.join(ps)}")
    p = ps[name]
    p.validate()
    return p


def placement_report(p: Placement) -> Dict[str, object]:
    s = p.summary()
    print(f"{s['name']}: {s['doc']}")
    print(f"strips {s['strip_pes']:,} PEs: bands {s['band_pes']:,}, embedding {s['embedding_pes']:,} (needs "
          f"{s['embedding_need']:,}), MTP {s['mtp_pes']:,}, idle {s['idle_strip_pes']:,}")
    print(f"context: {s['context']:,} positions (the smallest group, {s['binding_group']}); MTP KV in its region: "
          f"{s['mtp_kv_positions']:,} positions per group")
    for g in s["groups"]:
        b = g["band"]
        where = (f"band y {b['y0']}..{b['y0'] + b['Gy'] - 1}, x {b['rect']['x']}..{b['rect']['x'] + b['rect']['w'] - 1}, "
                 f"{len(b['x0'])} strips" if b else "slot only")
        print(f"  {g['group']:5} slot {g['slot_pages']} + far {g['band_pages']:3} pages x NR {g['nr']} = "
              f"{g['positions']:6,} positions; {where}; hops <= {g['max_hops']}")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="v3")
    ap.add_argument("--plan", default=str(ROOT / "tools/data/wafer4-plan.json"), help="region plan.json")
    ap.add_argument("--nr", type=int, default=DEFAULT_NR, help="positions per page (main layers, NL = 4 per page)")
    ap.add_argument("--nr-mtp", type=int, default=DEFAULT_NR_MTP, help="positions per MTP KV page (one layer per page)")
    ap.add_argument("--max-hops", type=int, help="page distance bound (default: the smallest within 1 %% of unbounded)")
    ap.add_argument("--removed", type=int, default=0, help="strip pages given to other components (spread out)")
    ap.add_argument("--placement", help="a production placement of v3 instead (v3p-final-b16 = PRODUCTION, v3p-final, "
                    "v3p-today, v3p-today-b)")
    ap.add_argument("--bands-json", help="with --placement: write the bands (gen/kv_pool.SubPool fields) per group")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.placement:
        s = placement_report(get_placement(a.placement, Path(a.plan)))
        if a.bands_json:
            Path(a.bands_json).write_text(json.dumps(dict(
                placement=s["name"], doc=s["doc"], nr_far=NR_FAR, nr_slot=NR_SLOT, band_rows=BAND_ROWS,
                reserved_routes=s["routes"], groups=[dict(g, band=g["band"]) for g in s["groups"]]), indent=1) + "\n")
        if a.json:
            Path(a.json).write_text(json.dumps(s, indent=1) + "\n")
        return
    s = summary(get(a.name, Path(a.plan)), a.nr, a.nr_mtp, a.max_hops, a.removed)
    print(f"{s['name']}: {s['doc']}")
    print(f"strips {s['strip_pes']:,} PEs, slots {s['slot_pes']:,} PEs, GDN slots {s['gdn_slot_pes']:,} PEs; pages {s['pages']:,} ({s['page_pes']:,} PEs), "
          f"{s['removed_pages']:,} removed, {s['unused_pages']:,} unused")
    print(f"context at NR = {a.nr} (MTP pages: NR = {a.nr_mtp}), pages within {s['max_hops']} hops of their band: "
          f"{s['context']:,} positions (unbounded: {s['context_unbounded']:,})")
    for p in s["pools"]:
        print(f"  {p['group']:7} pages {p['pages']:4}  positions {p['positions']:6,}  hops max {p['max_hops']:4} "
              f"median {p['median_hops']:4}  corridor ~{p['corridor_cycles']:5,} cycles  {p['by_area']}")
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()
