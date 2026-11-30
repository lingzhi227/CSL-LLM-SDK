"""On-fabric hand-off of h between the regions of a wafer program (gen/wafer.py --handoff).

At the end of its pass every head of region r sends its final h (16 * P bf16 values packed into
W8 = 8 * P words) to the head of region r + 1 with the same channels; that head starts its pass
when its words are in (csl/lib/handoff.csl, csl/mlp/head.csl). This module plans the hand-offs
of a placement (regions in layer order, consecutive regions adjacent: gen/wafer.py's snake),
builds every route, checks them against the region routes, and emits the layout text: the
heads' hand-off roles (`ho_role`) and the route loops. Design and measurements: docs/region-handoff.md.

Lanes. A hand-off is a set of lanes; a lane moves the words of m source heads c_0 .. c_{m-1} to
m sink heads e_0 .. e_{m-1} (c_k's words go to e_k):
  merge hops  c_k -> c_{k+1} along the head row (c_k sends its own words, then forwards the
              k * W8 words from c_{k-1}: the stream leaving the exit c_{m-1} is c_{m-1} .. c_0);
  travel hop  c_{m-1} -> e_0, routers only;
  peel hops   e_k -> e_{k+1} (e_k forwards the first (m-1-k) * W8 words, keeps the last W8).
Every hop is one route on one color: the head-row hops alternate the two "handoff.row" colors
(A, B), an off-row travel hop prefers "handoff" color L, vertical hand-offs "handoff" color V;
where a preferred color is taken (another hand-off on the same PEs, or a region route), the
first free color is used instead.

Plans (direction d of the hand-off: east / west between regions side by side, south / north
between stacked regions):
  vertical    one lane per head column (m = 1): straight down / up the column, color V.
  horizontal  every run of heads (edge roots: the whole head row; centre roots: each half of
              it, split by the row-end column and the band area) is cut into K contiguous lanes
              (lanes_per_half, gen/wafer.py --lanes), all chained in direction d. The head-row
              hops are placed first; every travel hop then takes the first route that fits of:
              along the head row, then 1, 2, .. rows above / below it (west half above first),
              each with the first free color, so no directed link carries two lanes and lanes
              that cross use different colors. (One color cannot carry two lanes in one
              half-plane: their routes interleave.)
  ring        (test only) one more hand-off, last region -> region 0: region 0's heads time a
              whole wafer pass on their own TSC (head role start = false).
  head        (gen/wafer.py --head) one more hand-off, last region -> the vocabulary head
              (gen/lmhead.py; csl/lmhead/head.csl keeps its words with csl/lib/handoff.csl). Its heads
              hold K values (K/2 words, fewer in a partial last column), not 16, so a lane covers a
              whole number of both: lane_units x lcm(16, K) values of h. Its merge chain runs from
              the lane's highest head down to its lowest (the exit), so the stream is h in ascending
              order and every sink keeps one contiguous run of words: e_0 is the lane's highest head
              column, and e_k forwards the words of the lower columns first (run-time counts in the
              head's wt). Travel: rows near the source head row, then `extra_rows` (e.g. the free
              rows below the regions), each with a vertical leg at both ends.
  embedding   (gen/wafer.py --embed; the closed token loop, docs/lmhead.md §7) the on-wafer embedding
              table (gen/embed.py body) sends each slice's 8 words NORTH out of its lane top, in region 0's
              head columns: one straight lane per head column up to region 0's head (m = 1, a receive
              role with start: region 0's pass starts on arrival), each on the first of V, L, the rest
              that is free on its whole column (the table then sends each slice on its lane's color); and
              the token route from the vocabulary head's corner to the table's entry (TOK, fixed by the
              caller), along rows and columns no region occupies. Both are planned last, so the region
              hand-offs and the head lanes are the same as without them.

Checks: every route is walked from its source RAMP to its sink RAMP; no PE configures a color
twice (hand-off routes against each other and against every region route, region_route_set: GDN
band and state blocks included); color 0 is never used (the roles' "none"); a head that receives
or forwards has an input queue (gen/mlp.py ho_res). The directed-link loads are reported (words
per link, the bandwidth bound of each hand-off).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DIRS = {"EAST": (1, 0), "WEST": (-1, 0), "SOUTH": (0, 1), "NORTH": (0, -1)}
OPP = {"EAST": "WEST", "WEST": "EAST", "NORTH": "SOUTH", "SOUTH": "NORTH"}
PE = Tuple[int, int]


def _step(a: PE, b: PE) -> str:
    dx, dy = b[0] - a[0], b[1] - a[1]
    for name, (ux, uy) in DIRS.items():
        if (dx, dy) == (ux, uy):
            return name
    raise ValueError(f"not neighbours: {a} -> {b}")


def straight(a: PE, b: PE) -> List[PE]:
    """PEs from a to b inclusive along one row or column."""
    (x0, y0), (x1, y1) = a, b
    assert x0 == x1 or y0 == y1, (a, b)
    n = max(abs(x1 - x0), abs(y1 - y0))
    sx, sy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    return [(x0 + i * sx, y0 + i * sy) for i in range(n + 1)]


def polyline(*corners: PE) -> List[PE]:
    out: List[PE] = [corners[0]]
    for a, b in zip(corners, corners[1:]):
        out += straight(a, b)[1:]
    return out


@dataclass
class Hop:
    path: List[PE]        # wafer PEs, sending head first, receiving head last
    color: int
    words: int            # words this hop's links carry per hand-off


@dataclass
class Lane:
    sources: List[PE]     # c_0 .. c_{m-1} (wafer coordinates; exit last)
    sinks: List[PE]       # e_0 .. e_{m-1} (entry first)
    hops: List[Hop] = field(default_factory=list)   # merge hops, travel hop, peel hops


@dataclass
class HeadTarget:
    """The vocabulary head as the destination of one more hand-off, from the last region."""
    origin: PE                     # wafer coordinates of the head's (0, 0)
    g: object                      # gen.lmhead.Geometry
    routes: set                    # (x, y, color) of every route the head configures (head coordinates)
    lane_units: int = 1            # lane length in units of lcm(16, K) values of h
    extra_rows: Sequence[int] = () # wafer rows a travel hop may use after the rows near the source head row
                                   # (gen/wafer.py: every row no region occupies; tried nearest first)


@dataclass
class EmbedSource:
    """The on-wafer embedding table as the source of region 0's input h and the token's destination."""
    origin: PE                     # wafer coordinates of the table body's (0, 0)
    size: Tuple[int, int]          # body width, height
    tok_color: int                 # the token's color (the caller reserves it in the head)
    token_src: PE                  # wafer coordinates of the PE the token leaves (the head's corner)
    lane_tops: Sequence[PE]        # body coordinates of slice s's lane top (in region 0's head s's column)
    entry: PE                      # body coordinates of the entry PE (takes the token from the NORTH)
    table: Callable[[List[int]], set]   # the lane color of every slice -> the table's routes (x, y, c) in
                                   # body coordinates (gen/wafer.py: gen/embed.plan(tok, lane_of=...))
    lane_colors: Sequence[int] = ()  # candidates (default: V, L, then the other free colors)


@dataclass
class HandoffPlan:
    W8: int
    colors: Dict[str, int]
    handoffs: List[Dict[str, object]]                       # per hand-off: regions, direction, lanes
    lanes: List[Lane]
    roles: Dict[Tuple[int, int], Dict[str, int]]            # (region, region x) -> role fields
    counts: Dict[Tuple[int, int], Tuple[int, int]]          # (region, region x) -> (s_fwd, r_fwd) words
    routes: Dict[PE, Dict[int, Tuple[str, str]]]            # wafer PE -> color -> (rx, tx)
    stats: Dict[str, object]
    head_roles: Dict[int, Dict[str, int]] = field(default_factory=dict)   # vocabulary head x -> receive role
    head_counts: Dict[int, int] = field(default_factory=dict)             # vocabulary head x -> r_fwd words
    embed: Dict[str, object] = field(default_factory=dict)                # lane color, token route, stats


def region_route_set(p) -> set:
    """(x, y, color) of every route one region program configures: gen/mlp.applied_routes plus
    the GDN band area as emitted (gen/region_band.Band.lines: band 0's literal color configs,
    repeated per band by `+ BAND_H * kb` loops), whose state-block routes applied_routes leaves out,
    and the position tag's held colors where they are held but not yet routed (gen/ptag.PosTag.held_set)."""
    import re
    from gen.mlp import applied_routes
    out = {(x, y, c) for x, y, c, _, _ in applied_routes(p)}
    if getattr(p, "ptag", None) is not None:
        out |= p.ptag.held_set()
    if p.band is None:
        return out
    pat = re.compile(r"@set_color_config\((\d+), (\d+)(?: \+ (\d+) \* kb)?, @get_color\((\d+)\)")
    loop = re.compile(r"for \(@range\(u16, (\d+)\)\) \|kb\|")
    n_kb = 1
    for ln in p.band.lines("..", "..", p.RW, p.H + 1):
        m = loop.search(ln)
        if m:
            n_kb = int(m.group(1))
            continue
        if ln.strip() == "}":
            n_kb = 1
            continue
        for m in pat.finditer(ln):
            x, y, step, c = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0), int(m.group(4))
            for kb in range(n_kb if step else 1):
                out.add((x, y + step * kb, c))
    return out


def head_xs(p) -> List[int]:
    """Region x of every head, west to east (gen/mlp.py: HEAD_CLS >= 0)."""
    return [x for x in range(p.RX) if p.head_cls[x] >= 0]


def plan_handoff(p, origins: Sequence[PE], region_routes=None, lanes_per_half: int = 1,
                 max_depth: int = 64, ring: bool = False, head: Optional[HeadTarget] = None,
                 embed: Optional[EmbedSource] = None) -> HandoffPlan:
    """Hand-offs region k -> k + 1 for regions at `origins` (wafer coordinates of each region's
    (0, 0), in layer order, consecutive regions side by side or stacked). `region_routes`: the
    (x, y, color) set of one region (default: region_route_set(p)). `lanes_per_half`:
    lanes per run of heads (the head row's halves with centre roots, the whole row with edge
    roots) of a horizontal hand-off. `ring` (test only): one more hand-off, last region ->
    region 0, whose heads only time it (role start = false: their passes still start on f_run),
    so region 0's heads see a whole wafer pass on their own TSC. `head`: one more hand-off, last
    region -> the vocabulary head (module docstring), planned after every region hand-off so the
    region hand-offs are the same as without it.

    Placement: the head-row hops (merge and peel chains) first, on the two head-row colors;
    then every travel hop, the first that fits of: along the head row, then one row further
    above / below the head row at a time (west half above first), each with the first color in
    [L, V, any other] that no region route and no placed hand-off route uses on any of its PEs
    and whose links no placed hop uses (so lanes never share bandwidth)."""
    RW, RH, YH = p.RW, p.H + 1, p.YH
    L_, V_ = p.colors["handoff"]
    A_, B_ = p.colors["handoff.row"]
    ROW = (A_, B_)
    W8 = 8 * p.P
    xs = head_xs(p)
    runs_ = [[x for x in xs if x < p.XR], [x for x in xs if x > p.XR]] if p.centre else [xs]
    rset = region_routes if region_routes is not None else region_route_set(p)
    # color 0 is the roles' "none" (csl/lib/handoff.csl: r_fc / s_fc = 0: never forwards); 20-23: memcpy
    others = [c for c in range(1, 20) if c not in (L_, V_, A_, B_)]
    assert 0 not in (L_, V_, A_, B_), "hand-off colors: 0 means none in the head roles"
    routes: Dict[PE, Dict[int, Tuple[str, str]]] = defaultdict(dict)
    used_links: Dict[Tuple[PE, PE], int] = defaultdict(int)

    def in_head(pe: PE) -> Optional[Tuple[int, int]]:
        if head is None:
            return None
        lx, ly = pe[0] - head.origin[0], pe[1] - head.origin[1]
        return (lx, ly) if 0 <= lx < head.g.W and 0 <= ly < head.g.H else None

    table_routes: set = set()                       # the embedding table's routes (body coordinates)

    def in_table(pe: PE) -> Optional[Tuple[int, int]]:
        if embed is None:
            return None
        lx, ly = pe[0] - embed.origin[0], pe[1] - embed.origin[1]
        return (lx, ly) if 0 <= lx < embed.size[0] and 0 <= ly < embed.size[1] else None

    def region_uses(pe: PE, c: int) -> bool:
        for ox, oy in origins:
            lx, ly = pe[0] - ox, pe[1] - oy
            if 0 <= lx < RW and 0 <= ly < RH:
                return (lx, ly, c) in rset
        hl = in_head(pe)
        if hl is not None:
            return (hl[0], hl[1], c) in head.routes
        tl = in_table(pe)
        if tl is not None:
            return True                               # the table's PEs carry no other routes
        return False                                  # gap PEs: idle

    def fits(path: List[PE], c: int, links_free: bool) -> bool:
        if any(c in routes.get(pe, {}) or region_uses(pe, c) for pe in path):
            return False
        return not links_free or all(used_links.get(l, 0) == 0 for l in zip(path, path[1:]))

    def blocker(path: List[PE], c: int, links_free: bool):
        """Why color c does not fit path (the first PE that uses it, or "link"), for error messages."""
        pe = next((pe for pe in path if c in routes.get(pe, {}) or region_uses(pe, c)), None)
        if pe is None and links_free and any(used_links.get(l, 0) for l in zip(path, path[1:])):
            return "link"
        return pe

    def place(path: List[PE], c: int, words: int, rx0: str = "RAMP", tx_end: str = "RAMP") -> Hop:
        """Routes along path on color c: from the first PE's CE (rx0: or from that neighbour) to the last
        PE's CE (tx_end: or on to that neighbour)."""
        for i, pe in enumerate(path):
            rx = rx0 if i == 0 else OPP[_step(path[i - 1], pe)]
            tx = tx_end if i == len(path) - 1 else _step(pe, path[i + 1])
            assert c not in routes[pe], (pe, c)
            routes[pe][c] = (rx, tx)
        for l in zip(path, path[1:]):
            used_links[l] += 1
        return Hop(path, c, words)

    def chain(paths: List[List[PE]], i0: int, words: List[int]) -> List[Hop]:
        """Head-row hops in order: the two head-row colors alternating from hop index i0, else the
        first free color; consecutive hops share a head, so their colors differ."""
        hops: List[Hop] = []
        for i, path in enumerate(paths):
            prev = {hops[-1].color} if hops else set()
            pref = [ROW[(i0 + i) % 2], ROW[(i0 + i + 1) % 2]] + others + [L_, V_]
            c = next((c for c in pref if c not in prev and fits(path, c, False)), None)
            if c is None:
                raise ValueError(f"no free color for the head-row hop {path[0]} -> {path[-1]}")
            hops.append(place(path, c, words[i]))
        return hops

    lanes: List[Lane] = []
    handoffs = []
    pending = []                                      # (lane, travel candidates) placed in phase 2
    pairs = [(r, r + 1) for r in range(len(origins) - 1)] + ([(len(origins) - 1, 0)] if ring else [])
    for r, r1 in pairs:
        (ax, ay), (bx, by) = origins[r], origins[r1]
        if ay == by and ax != bx:
            d = "EAST" if bx > ax else "WEST"
        elif ax == bx and ay != by:
            d = "SOUTH" if by > ay else "NORTH"
        else:
            raise ValueError(f"regions {r} and {r1} are not side by side or stacked: {origins[r]}, {origins[r1]}")
        mine: List[Lane] = []
        if d in ("SOUTH", "NORTH"):
            for x in xs:
                src, dst = (ax + x, ay + YH), (bx + x, by + YH)
                lane = Lane([src], [dst])
                pending.append((lane, [straight(src, dst)], [V_, L_] + others, set()))
                mine.append(lane)
        else:
            groups = []
            for run in runs_:
                k = max(1, min(lanes_per_half, len(run)))
                cut = [round(i * len(run) / k) for i in range(k + 1)]
                groups += [run[cut[i]:cut[i + 1]] for i in range(k)]
            for gi, g in enumerate(groups):
                order = g if d == "EAST" else g[::-1]          # chain order: far end first, exit last
                m = len(order)
                src = [(ax + x, ay + YH) for x in order]
                dst = [(bx + x, by + YH) for x in order]
                lane = Lane(src, dst)
                merge = chain([straight(src[i], src[i + 1]) for i in range(m - 1)], 0,
                              [(i + 1) * W8 for i in range(m - 1)])
                peel = chain([straight(dst[i], dst[i + 1]) for i in range(m - 1)], m,
                             [(m - 1 - i) * W8 for i in range(m - 1)])
                lane.hops = merge + [None] + peel
                # travel candidates: along the head row, then 1, 2, .. rows off it (west half: above first)
                sides = [s for s in ((-1, 1) if gi < len(groups) / 2 else (1, -1))
                         if 0 <= YH + s <= p.H]
                cands = [straight(src[-1], dst[0])]
                for depth in range(1, max_depth + 1):
                    for s in sides:
                        if 0 <= YH + s * depth <= p.H:
                            y = src[-1][1] + s * depth
                            cands.append(polyline(src[-1], (src[-1][0], y), (dst[0][0], y), dst[0]))
                avoid = {h.color for h in (merge[-1:] + peel[:1])}
                pending.append((lane, cands, [ROW[(m - 1) % 2], L_, V_] + [c for c in others] + [ROW[m % 2]], avoid))
                mine.append(lane)
        handoffs.append(dict(src=r, dst=r1, direction=d.lower(), lanes=len(mine),
                             heads_per_lane=sorted({len(ln.sources) for ln in mine})))
        lanes += mine
    for lane, cands, colors, avoid in pending:        # phase 2: travel hops
        m = len(lane.sources)
        for path in cands:
            c = next((c for c in colors if c not in avoid and fits(path, c, True)), None)
            if c is not None:
                break
        else:
            raise ValueError(f"no free travel route for the lane {lane.sources[-1]} -> {lane.sinks[0]}")
        hop = place(path, c, m * W8)
        if m == 1:
            lane.hops = [hop]
        else:
            lane.hops[m - 1] = hop
    head_lanes: List[Lane] = []
    head_keep: Dict[int, int] = {}                    # vocabulary head x -> words it keeps
    if head is not None:                              # phase 3: last region -> vocabulary head
        g = head.g
        assert p.P == 1 and g.D == 16 * len(xs), "the vocabulary head takes one position of the region's h"
        (ax, ay), (hx, hy) = origins[-1], head.origin
        unit = head.lane_units * math.lcm(16, g.K)

        def head_lane(a0: int) -> Tuple[Lane, Dict[int, int]]:
            """Places the lane of h[a0 : a0 + unit] (merge, travel, peel): the lane and its columns' kept words."""
            a1 = min(a0 + unit, g.D)
            js = list(range(a1 // 16 - 1, a0 // 16 - 1, -1))            # source heads, highest first
            cs = list(range(-(-a1 // g.K) - 1, a0 // g.K - 1, -1))       # head columns, highest first
            keep = [g.keep_words(c) for c in cs]
            assert sum(keep) == len(js) * W8, (a0, a1, keep)
            src = [(ax + xs[j], ay + YH) for j in js]
            dst = [(hx + g.x_of(c), hy + g.YH) for c in cs]
            m, n = len(src), len(dst)
            lane = Lane(src, dst)
            merge = chain([straight(src[i], src[i + 1]) for i in range(m - 1)], 0, [(i + 1) * W8 for i in range(m - 1)])
            peel = chain([straight(dst[i], dst[i + 1]) for i in range(n - 1)], m,
                         [sum(keep[i + 1:]) for i in range(n - 1)])
            ys = [src[-1][1]] + [src[-1][1] + s * d for d in range(1, max_depth + 1) for s in (1, -1)]
            ys = [y for y in ys if any(oy <= y < oy + RH for _, oy in origins)] + \
                sorted(head.extra_rows, key=lambda y: abs(y - src[-1][1]))   # nearest free rows first
            cands = [polyline(src[-1], (src[-1][0], y), (dst[0][0], y), dst[0]) for y in ys]
            avoid = {h.color for h in (merge[-1:] + peel[:1])}
            for path in cands:
                c = next((c for c in [L_, V_] + others + list(ROW) if c not in avoid and fits(path, c, True)), None)
                if c is not None:
                    break
            else:
                why = {y: {c: blocker(path, c, True) for c in [L_, V_] + others if c not in avoid}
                       for y, path in list(zip(ys, cands))[:3]}
                raise ValueError(f"no free travel route for the head lane {src[-1]} -> {dst[0]}; on the nearest "
                                 f"rows, the first PE that uses each color: {why}")
            lane.hops = merge + [place(path, c, m * W8)] + peel
            return lane, {g.x_of(c_): keep[k] for k, c_ in enumerate(cs)}

        # Lanes west to east first. If one finds no route, all of them again east to west: a lane placed
        # later then starts at a head no earlier lane's travel crosses, and nests outside the earlier ones
        # (with the column snake of gen/wafer.py --embed, region 3's heads take the 2 -> 3 lanes on V and
        # the first lane's travel along the head row would leave the later exits no free color).
        starts = list(range(0, g.D, unit))
        saved = ({pe: dict(by_c) for pe, by_c in routes.items()}, dict(used_links))
        try:
            placed = [head_lane(a0) for a0 in starts]
        except ValueError:
            routes.clear()
            routes.update({pe: dict(by_c) for pe, by_c in saved[0].items()})
            used_links.clear()
            used_links.update(saved[1])
            placed = [head_lane(a0) for a0 in reversed(starts)][::-1]
        for lane, kept in placed:
            head_lanes.append(lane)
            head_keep.update(kept)
        handoffs.append(dict(src=len(origins) - 1, dst="head", direction="east" if hx > ax else "west",
                             lanes=len(head_lanes), heads_per_lane=sorted({len(ln.sources) for ln in head_lanes}),
                             columns_per_lane=sorted({len(ln.sinks) for ln in head_lanes})))

    embed_info: Dict[str, object] = {}
    embed_lanes: List[Hop] = []                       # table lane top -> region 0's head, one per column
    if embed is not None:                             # phase 4: the closed loop (module docstring)
        ox0, oy0 = origins[0]
        cands = list(embed.lane_colors) or [V_, L_] + [c for c in others if c != embed.tok_color]
        assert len(embed.lane_tops) == len(xs), (len(embed.lane_tops), len(xs))
        lane_of: List[int] = []
        for j, (tx_, ty_) in enumerate(embed.lane_tops):     # each lane: the first color free on its column
            x, ytop = embed.origin[0] + tx_, embed.origin[1] + ty_
            assert x == ox0 + xs[j], f"lane top {j} at x = {x}, region 0's head {j} at {ox0 + xs[j]}"
            path = straight((x, ytop - 1), (x, oy0 + YH))
            c = next((c for c in cands if fits(path, c, False)), None)   # links may be shared: other times
            if c is None:
                why = {c: blocker(path, c, False) for c in cands}
                raise ValueError(f"no free color for the embedding lane of head {j} (x = {x}); "
                                 f"first PEs that use each color: {why}")
            embed_lanes.append(place(path, c, W8, rx0="SOUTH"))
            lane_of.append(c)
        table_routes.update(embed.table(lane_of))
        entry = embed.entry
        # the token route: corner -> (corner x, y_r) -> (x_c, y_r) -> (x_c, entry y - 1) -> into the entry
        ent = (embed.origin[0] + entry[0], embed.origin[1] + entry[1])
        src = embed.token_src
        ext_w = max([ox + RW for ox, _ in origins] + [embed.origin[0] + embed.size[0], src[0] + 1] +
                    ([head.origin[0] + head.g.W] if head is not None else []))
        ext_h = max([oy + RH for _, oy in origins] + [embed.origin[1] + embed.size[1], src[1] + 1] +
                    ([head.origin[1] + head.g.H] if head is not None else []))
        free_y = [y for y in range(ext_h) if not any(oy <= y < oy + RH for _, oy in origins)] + [src[1]]
        free_x = [x for x in range(ext_w) if not any(ox <= x < ox + RW for ox, _ in origins)] + [ent[0]]
        options = []
        for y_r in set(free_y):
            for x_c in set(free_x):
                pts = [src, (src[0], y_r), (x_c, y_r), (x_c, ent[1] - 1), (ent[0], ent[1] - 1)]
                options.append((sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(pts, pts[1:])), y_r, x_c, pts))
        tok_hop = None
        for _, y_r, x_c, pts in sorted(options):
            path = polyline(*pts)
            if len(set(path)) == len(path) and fits(path, embed.tok_color, False):
                tok_hop = place(path, embed.tok_color, 1, tx_end="SOUTH")
                break
        if tok_hop is None:
            raise ValueError(f"no free route for the token {src} -> {ent} on color {embed.tok_color}")
        embed_info = dict(lane_of=lane_of, lane_colors=sorted(set(lane_of)), lanes=len(embed_lanes),
                          lane_hops=max(len(h.path) for h in embed_lanes),
                          tok_color=embed.tok_color, token_hops=len(tok_hop.path), token_path=[list(tok_hop.path[0]),
                          list(tok_hop.path[-1])], entry=list(ent))
        handoffs.append(dict(src="embed", dst=0, direction="north", lanes=len(embed_lanes), heads_per_lane=[1],
                             lane_colors={c: lane_of.count(c) for c in sorted(set(lane_of))}))

    # ---- roles and counts (region-local x) ----
    def local(pe: PE) -> Tuple[int, int]:
        for k, (ox, oy) in enumerate(origins):
            if ox <= pe[0] < ox + RW and oy <= pe[1] < oy + RH:
                return k, pe[0] - ox
        raise ValueError(pe)

    roles: Dict[Tuple[int, int], Dict[str, int]] = defaultdict(
        lambda: dict(recv=0, r_c=0, r_fc=0, send=0, s_c=0, s_fc=0, probe=0, start=0))
    counts: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])
    for ln in lanes:
        m = len(ln.sources)
        merge, travel, peel = ln.hops[:m - 1], ln.hops[m - 1], ln.hops[m:]
        for k, pe in enumerate(ln.sources):
            key = local(pe)
            assert not roles[key]["send"], f"head {key} sends twice"
            roles[key].update(send=1, s_c=(merge[k] if k < m - 1 else travel).color,
                              s_fc=merge[k - 1].color if k > 0 else 0)
            counts[key][0] = k * W8
        for k, pe in enumerate(ln.sinks):
            key = local(pe)
            assert not roles[key]["recv"], f"head {key} receives twice"
            roles[key].update(recv=1, r_c=(travel if k == 0 else peel[k - 1]).color,
                              r_fc=peel[k].color if k < m - 1 else 0, probe=int(k == 0), start=int(key[0] != 0))
            counts[key][1] = (m - 1 - k) * W8
    for hop in embed_lanes:                           # region 0's heads: start on the embedding row
        key = local(hop.path[-1])
        assert key[0] == 0 and not roles[key]["recv"], f"head {key} receives twice"
        roles[key].update(recv=1, r_c=hop.color, r_fc=0, probe=1, start=1)
        counts[key][1] = 0
    head_roles: Dict[int, Dict[str, int]] = {}
    head_counts: Dict[int, int] = {}
    for ln in head_lanes:                             # sources: region heads as above; sinks: vocabulary heads
        m, n = len(ln.sources), len(ln.sinks)
        merge, travel, peel = ln.hops[:m - 1], ln.hops[m - 1], ln.hops[m:]
        for k, pe in enumerate(ln.sources):
            key = local(pe)
            assert not roles[key]["send"], f"head {key} sends twice"
            roles[key].update(send=1, s_c=(merge[k] if k < m - 1 else travel).color,
                              s_fc=merge[k - 1].color if k > 0 else 0)
            counts[key][0] = k * W8
        for k, pe in enumerate(ln.sinks):
            x = pe[0] - head.origin[0]
            head_roles[x] = dict(recv=1, r_c=(travel if k == 0 else peel[k - 1]).color,
                                 r_fc=peel[k].color if k < n - 1 else 0, probe=int(k == 0))
            head_counts[x] = sum(head_keep[q[0] - head.origin[0]] for q in ln.sinks[k + 1:])
    for (rg, x), ro in roles.items():
        res = p.head_params[p.head_cls[x]]["ho_res"]
        if ro["recv"] or ro["s_fc"]:
            assert res["iq"] >= 2, f"head x={x}: hand-off needs an input queue (gen/mlp.py ho_res)"
        used = {ro["r_c"], ro["r_fc"], ro["s_c"], ro["s_fc"]} - {0}
        assert len(used) == sum(1 for c in (ro["r_c"], ro["r_fc"], ro["s_c"], ro["s_fc"]) if c), \
            f"head ({rg}, {x}): one color twice in its hand-off roles {ro}"

    # ---- walks, conflicts, link loads ----
    for hop in embed_lanes + ([tok_hop] if embed is not None else []):    # open-ended routes: walk them here
        pe = hop.path[0]
        for k, q in enumerate(hop.path):
            rx, tx = routes[q][hop.color]
            if k + 1 < len(hop.path):
                nxt = hop.path[k + 1]
                assert tx == _step(q, nxt) and routes[nxt][hop.color][0] == OPP[tx], (q, nxt, hop.color)
    lanes = lanes + head_lanes
    link_words: Dict[Tuple[PE, PE], int] = defaultdict(int)
    link_hops: Dict[Tuple[PE, PE], int] = defaultdict(int)
    for ln in lanes:
        for hop in ln.hops:
            for l in zip(hop.path, hop.path[1:]):
                link_words[l] += hop.words
                link_hops[l] += 1
    for ln in lanes:                                  # walk every hop on the final route map
        for hop in ln.hops:
            pe, seen = hop.path[0], 0
            assert routes[pe][hop.color][0] == "RAMP"
            while True:
                rx, tx = routes[pe][hop.color]
                if tx == "RAMP":
                    break
                nxt = (pe[0] + DIRS[tx][0], pe[1] + DIRS[tx][1])
                assert routes[nxt][hop.color][0] == OPP[tx], (pe, nxt, hop.color)
                pe, seen = nxt, seen + 1
            assert pe == hop.path[-1] and seen == len(hop.path) - 1
    for pe, by_color in routes.items():
        for k, (ox, oy) in enumerate(origins):
            lx, ly = pe[0] - ox, pe[1] - oy
            if 0 <= lx < RW and 0 <= ly < RH:
                for col in by_color:
                    if (lx, ly, col) in rset:
                        raise ValueError(f"hand-off route at wafer {pe} (region {k} ({lx}, {ly})) color {col}: "
                                         "the region routes it too")
        hl = in_head(pe)
        if hl is not None and any((hl[0], hl[1], col) in head.routes for col in by_color):
            raise ValueError(f"hand-off route at wafer {pe} (vocabulary head {hl}): the head routes its color too")
        if in_table(pe) is not None:
            raise ValueError(f"hand-off route at wafer {pe}: inside the embedding table")
    per_handoff = []
    i0 = 0
    for h in handoffs:
        if h["src"] == "embed":                       # straight lanes (embed_info), not Lane chains
            per_handoff.append(h)
            continue
        mine = lanes[i0:i0 + h["lanes"]]
        i0 += h["lanes"]
        links = [(a, b) for ln in mine for hop in ln.hops for a, b in zip(hop.path, hop.path[1:])]
        h.update(max_link_words=max(link_words[l] for l in links),
                 max_travel_hops=max(len(ln.hops[len(ln.sources) - 1].path) - 1 for ln in mine))
        per_handoff.append(h)
    stats = dict(routes=sum(len(v) for v in routes.values()), pes=len(routes),
                 shared_links=sum(1 for v in link_hops.values() if v > 1),
                 max_link_words=max(link_words.values()) if link_words else 0)
    return HandoffPlan(W8, dict(V=V_, L=L_, A=A_, B=B_), per_handoff, lanes, dict(roles),
                       {k: tuple(v) for k, v in counts.items()}, dict(routes), stats, head_roles, head_counts,
                       embed_info)


# ----------------------------------------------------------------------------
# Emission (gen/wafer.py)
# ----------------------------------------------------------------------------

from gen.mlp import HO_ROLE_BOOLS as BOOL_FIELDS, HO_ROLE_FIELDS as ROLE_FIELDS  # noqa: E402


def role_function(hp: HandoffPlan, NRG: int, RX: int) -> str:
    """The layout's ho_role(rg, x) for this plan (replaces gen/mlp.py's stub)."""
    lines = ["// hand-off role of the head at x of region rg (gen/handoff.py plan; csl/lib/handoff.csl),",
             "// index rg * RX + x; colors 0 = none"]
    for f in ROLE_FIELDS:
        vals = [hp.roles.get((rg, x), {}).get(f, 0) for rg in range(NRG) for x in range(RX)]
        lines.append(f"const HO_{f.upper()} = [{len(vals)}]u16{{ {', '.join(map(str, vals))} }};")
    body = ", ".join(f".{f} = HO_{f.upper()}[i] == 1" if f in BOOL_FIELDS else f".{f} = HO_{f.upper()}[i]"
                     for f in ROLE_FIELDS)
    lines += ["fn ho_role(rg: u16, x: u16) HoRole {",
              "  const i = rg * RX + x;",
              f"  return .{{ {body} }};",
              "}"]
    return "\n".join(lines) + "\n"


def _runs(pes: List[PE], axis: str) -> List[Tuple[int, int, int]]:
    """Maximal runs of consecutive PEs along `axis` ('x': same row): (x0, y0, length)."""
    key = (lambda pe: (pe[1], pe[0])) if axis == "x" else (lambda pe: (pe[0], pe[1]))
    out: List[Tuple[int, int, int]] = []
    for pe in sorted(pes, key=key):
        if out:
            x0, y0, n = out[-1]
            if (axis == "x" and pe == (x0 + n, y0)) or (axis == "y" and pe == (x0, y0 + n)):
                out[-1] = (x0, y0, n + 1)
                continue
        out.append((pe[0], pe[1], 1))
    return out


def route_text(hp: HandoffPlan) -> Tuple[str, str]:
    """(top-level arrays, layout-block loops) setting every hand-off route: per route kind
    (color, rx, tx) the maximal straight runs of PEs (rows or columns, whichever are fewer)."""
    kinds: Dict[Tuple[int, str, str], List[PE]] = defaultdict(list)
    for pe, by_color in hp.routes.items():
        for col, (rx, tx) in by_color.items():
            kinds[(col, rx, tx)].append(pe)
    decl, loops = ["// hand-off routes (gen/handoff.py): runs of PEs with one route each"], []
    for k, ((col, rx, tx), pes) in enumerate(sorted(kinds.items())):
        rx_runs, ry_runs = _runs(pes, "x"), _runs(pes, "y")
        axis, runs = ("x", rx_runs) if len(rx_runs) <= len(ry_runs) else ("y", ry_runs)
        nm = f"HO_RT{k}"
        for f, i in (("X", 0), ("Y", 1), ("N", 2)):
            decl.append(f"const {nm}_{f} = [{len(runs)}]u16{{ {', '.join(str(r[i]) for r in runs)} }};")
        xy = (f"{nm}_X[s] + d, {nm}_Y[s]" if axis == "x" else f"{nm}_X[s], {nm}_Y[s] + d")
        loops.append(f"  for (@range(u16, {len(runs)})) |s| {{ for (@range(u16, {nm}_N[s])) |d| {{ "
                     f"@set_color_config({xy}, @get_color({col}), .{{ .routes = .{{ .rx = .{{{rx}}}, "
                     f".tx = .{{{tx}}} }} }}); }} }}   // color {col}: {rx} -> {tx}")
    return "\n".join(decl) + "\n", "\n".join(loops) + "\n"


def head_runs(p) -> List[Tuple[int, int, int]]:
    """Runs of heads (first x, count, first head index): host.region_uploads.head_row's x_runs."""
    W, XR = p.W, p.XR
    return [(0, W, 0)] if XR == W else [(0, XR, 0), (XR + 1 + p.SW, W - XR, XR)]


def plan_json(hp: HandoffPlan, p, NRG: int, head_g=None) -> Dict[str, object]:
    """For plan.json (host/wafer_device.py): per region, the counts [s_fwd, r_fwd] of every head
    in head-row order (head_runs), plus colors, hand-offs and route stats; with a vocabulary head
    (head_g: its gen.lmhead.Geometry) also its heads' r_fwd counts and lane entries in column order."""
    counts, entries = [], []
    for rg in range(NRG):
        xs = [x for x0, nx, _ in head_runs(p) for x in range(x0, x0 + nx)]
        counts.append([list(hp.counts.get((rg, x), (0, 0))) for x in xs])
        entries.append([j for j, x in enumerate(xs) if hp.roles.get((rg, x), {}).get("probe")])
    out = dict(W8=hp.W8, colors=hp.colors, handoffs=hp.handoffs, stats=hp.stats, counts=counts,
               entries=entries, ring=any(h["dst"] == 0 and h["src"] != "embed" for h in hp.handoffs))
    if hp.embed:
        out["embed"] = hp.embed
    if head_g is not None:
        xs = [head_g.x_of(c) for c in range(head_g.C)]
        out["head"] = dict(counts=[hp.head_counts[x] for x in xs],
                           entries=[c for c, x in enumerate(xs) if hp.head_roles[x]["probe"]])
    return out
