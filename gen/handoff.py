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
  MTP lanes   (gen/wafer.py --mtp, docs/integrated-build.md §4.3; needs the credits and tags) planned last, on the
              design's routes and colors (gen/floorplan.mtp_paths / MTP_LANE_COLORS, which the placement reserves:
              until then no other hop may take them):
                * y: the MTP heads' merge chain highest -> lowest, travel to the vocabulary head row's highest column,
                  peel highest -> lowest (the vocabulary heads' second receive role, ho2; region 3's head-lane shape);
                * tag: the corner -> the MTP norm root, one word;
                * g: the vocabulary heads' merge chain highest column -> lowest, travel to the MTP g port's east
                  neighbour (the MTP region routes the port: gen/mtp.lane_routes);
                * e: region 0's heads' merge chain west -> east, travel to the relay PE (csl/mlp/relay.csl), which sends
                  the stream on to the e port's east neighbour on a second color.
              Other hops may cross the MTP rectangle on any color its program does not route there (gen/mtp.occupied;
              the region 0 -> 1 lanes do), never on the lanes' reserved routes.
              Every lane stream is W8 = 8 words per head (P = 1). Roles and counts: HandoffPlan.mtp.
  credits     (gen/wafer.py --pipeline, docs/pipeline.md; needs the embedding) planned after everything else,
              each on the first color free on every PE of its path:
                * region 0 -> the corner: from one of region 0's heads along its column to a row no region
                  occupies, along it to the corner's column, into the corner along that column;
                * region r + 1 -> region r (every boundary): from a head of region r + 1 that never forwards
                  (its peel-forward output queue carries the word) to a head of region r with a free input
                  queue (the gate; csl/mlp/head.csl GATE takes the word as a data task), straight along the
                  column when the regions are stacked, else along the column to a row no region occupies, along
                  it and back along the gate's column.
              Role fields: cr = 1, cr_c (the source), cg = 1, cg_c, cg_iq (the gate); the role function then
              returns HoRoleCr = HoRole + those fields (programs without credits: unchanged text).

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


def bfs_path(srcs: Sequence[PE], dsts: Sequence[PE], free: Callable[[PE], bool], bounds: Tuple[int, int],
             link_ok: Optional[Callable[[PE, PE], bool]] = None) -> Optional[List[PE]]:
    """The shortest path (any turns) from one of srcs to one of dsts over PEs where free(pe) holds (and, with
    link_ok, over links where link_ok(a, b) holds), inside 0 <= x < bounds[0], 0 <= y < bounds[1]; None if there
    is none. Region pipelining's credits use it where the straight polylines are blocked (the crowded b16 wafer),
    and so do the hand-off lanes' travel hops (plan_handoff)."""
    from collections import deque
    goal = {d for d in dsts if free(d)}
    prev = {s: None for s in srcs if free(s)}
    q = deque(prev)
    while q:
        pe = q.popleft()
        if pe in goal:
            out = [pe]
            while prev[out[-1]] is not None:
                out.append(prev[out[-1]])
            return out[::-1]
        for dx, dy in DIRS.values():
            nx_, ny_ = pe[0] + dx, pe[1] + dy
            nb = (nx_, ny_)
            if (0 <= nx_ < bounds[0] and 0 <= ny_ < bounds[1] and nb not in prev and free(nb)
                    and (link_ok is None or link_ok(pe, nb))):
                prev[nb] = pe
                q.append(nb)
    return None


def corners(path: List[PE]) -> List[List[int]]:
    """The turning points of a polyline path (its first and last PE included)."""
    out = [list(path[0])]
    for k in range(1, len(path) - 1):
        if _step(path[k - 1], path[k]) != _step(path[k], path[k + 1]):
            out.append(list(path[k]))
    return out + [list(path[-1])]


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
    decode: bool = False           # region 0's heads decode the words as embedding holder records (head.csl
                                   # embed; the strip table's bf16 pairs are raw rows to the decoder: gen/wafer.py
                                   # --embed-decode, so one region 0 program can serve both embeddings)


@dataclass
class MtpTarget:
    """The MTP region (gen/mtp.py --wafer --loop) as the y lane's source, the e / g lanes' and the tag's destination
    (docs/integrated-build.md §4.3). The routes and colors are the design's: the planner checks they are free."""
    origin: PE                     # wafer coordinates of the MTP rectangle's (0, 0)
    size: Tuple[int, int]          # rectangle width, height
    W: int                         # heads at x = 1 .. W of row 0
    XR: int                        # the row-end column: the norm root and the e port (XR, 0), the g port (XR, H)
    H: int                         # cell rows
    routes: set                    # (x, y, color) the MTP program routes, rectangle-local (gen/mtp.occupied)
    colors: Dict[str, object]      # gen/floorplan.MTP_LANE_COLORS: chains (two colors), travels (one); the port and
                                   # tag colors (e, g, tag) are the MTP plan's
    paths: Dict[str, Tuple[PE, ...]] = field(default_factory=dict)   # travel corner points after the source, per
                                   # lane (gen/floorplan.mtp_paths); a lane without one (test layouts): the shortest
                                   # free path (its color first, y / e_in: then any free one)
    relay: Optional[PE] = None     # the e lane's relay PE (None: one travel, on the e port's color)
    holds: set = field(default_factory=set)   # (x, y, color) the lanes reserve (gen/floorplan.mtp_lanes): no other hop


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
    credit: Dict[str, object] = field(default_factory=dict)               # credit routes: sources, gates, colors
    mtp: Dict[str, object] = field(default_factory=dict)                  # the MTP lanes' roles, counts, colors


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


USER_QUEUES = 6                                   # input queues 2 .. 7 (gen/mlp.py)


def head_input_queues(hp: dict) -> set:
    """The input queues a head's roles use (gen/mlp.head_params): B.reduce, norm.reduce, the norm factor, the
    quantize chain, the hand-off."""
    q = {hp[r][k] for r in ("b_rd_res", "n_rd_res") for k in ("iq_acc", "iq_fwd") if k in hp[r]}
    q |= {hp["n_mc_res"]["iq"]} if "iq" in hp["n_mc_res"] else set()
    q |= {hp["q"][k] for k in ("iq_max", "iq_scale") if hp["q"][k]}
    q |= {hp["ho_res"]["iq"]} if hp["ho_res"]["iq"] else set()
    return q


def head_xs(p) -> List[int]:
    """Region x of every head, west to east (gen/mlp.py: HEAD_CLS >= 0)."""
    return [x for x in range(p.RX) if p.head_cls[x] >= 0]


def plan_handoff(p, origins: Sequence[PE], region_routes=None, lanes_per_half: int = 1,
                 max_depth: int = 64, ring: bool = False, head: Optional[HeadTarget] = None,
                 embed: Optional[EmbedSource] = None, occupied: Optional[set] = None,
                 credit: bool = False, credit_corner: Optional[Tuple[PE, int]] = None,
                 tag: bool = False, mtp: Optional[MtpTarget] = None) -> HandoffPlan:
    """Hand-offs region k -> k + 1 for regions at `origins` (wafer coordinates of each region's
    (0, 0), in layer order, consecutive regions side by side or stacked). `region_routes`: the
    (x, y, color) set of every region (default: region_route_set(p)), or a list of one set per region. `lanes_per_half`:
    lanes per run of heads (the head row's halves with centre roots, the whole row with edge
    roots) of a horizontal hand-off. `ring` (test only): one more hand-off, last region ->
    region 0, whose heads only time it (role start = false: their passes still start on f_run),
    so region 0's heads see a whole wafer pass on their own TSC. `head`: one more hand-off, last
    region -> the vocabulary head (module docstring), planned after every region hand-off so the
    region hand-offs are the same as without it.
    `occupied`: (x, y, color) in wafer coordinates that other programs route (the KV groups' far sub-pools
    outside the regions, gen/region_attn.far_parts): no hop may use them.
    `mtp`: the MTP lanes (module docstring), planned after the tags.
    `credit`: region pipelining's credit routes (region 0 -> corner, region r + 1 -> region r) and MQ roles
    (module docstring), planned last; the corner and the token's color come from `embed`, or from `credit_corner`
    ((corner PE, token color): the cell-holder embedding, whose routes and run-time tables the caller puts in
    `occupied`).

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
    rsets = list(rset) if isinstance(rset, (list, tuple)) else [rset] * len(origins)   # per region, or one for all
    assert len(rsets) == len(origins)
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

    mtp_open = [False]                              # phase 6: the MTP lanes may use their held routes

    def in_mtp(pe: PE) -> Optional[Tuple[int, int]]:
        if mtp is None:
            return None
        lx, ly = pe[0] - mtp.origin[0], pe[1] - mtp.origin[1]
        return (lx, ly) if 0 <= lx < mtp.size[0] and 0 <= ly < mtp.size[1] else None

    def region_uses(pe: PE, c: int) -> bool:
        ml = in_mtp(pe)
        if ml is not None:                            # any hop may cross it on a color the MTP program leaves free
            return (ml[0], ml[1], c) in mtp.routes    # (region 0 -> 1 lanes do: it sits between them)
        for k, (ox, oy) in enumerate(origins):
            lx, ly = pe[0] - ox, pe[1] - oy
            if 0 <= lx < RW and 0 <= ly < RH:
                return (lx, ly, c) in rsets[k]
        hl = in_head(pe)
        if hl is not None:
            return (hl[0], hl[1], c) in head.routes
        tl = in_table(pe)
        if tl is not None:
            return True                               # the table's PEs carry no other routes
        return False                                  # gap PEs: idle

    taken = occupied or set()                       # (x, y, color) of other wafer programs (far sub-pools)

    mtp_holds: set = set()                          # the MTP lanes' reserved routes: the placement's, and every
    if mtp is not None:                             # design travel end to end (its sink PE included)
        mtp_holds = set(mtp.holds)
        if mtp.paths:
            hx_, hy_ = head.origin
            src_of = dict(y=(mtp.origin[0] + 1, mtp.origin[1]),
                          tag=embed.token_src if embed is not None else credit_corner[0],
                          g=(hx_ + head.g.x_of(0), hy_ + head.g.YH),
                          e_in=(origins[0][0] + xs[-1], origins[0][1] + YH), e=mtp.relay)
            for name, src0 in src_of.items():
                if name in mtp.paths and src0 is not None:
                    mtp_holds |= {(q[0], q[1], mtp.colors[name]) for q in polyline(src0, *mtp.paths[name])}

    def held(pe: PE, c: int) -> bool:               # an MTP lane's reserved route, before phase 6
        return not mtp_open[0] and (pe[0], pe[1], c) in mtp_holds

    def fits(path: List[PE], c: int, links_free: bool) -> bool:
        if any(c in routes.get(pe, {}) or region_uses(pe, c) or (pe[0], pe[1], c) in taken or held(pe, c)
               for pe in path):
            return False
        return not links_free or all(used_links.get(l, 0) == 0 for l in zip(path, path[1:]))

    def blocker(path: List[PE], c: int, links_free: bool):
        """Why color c does not fit path (the first PE that uses it, or "link"), for error messages."""
        for pe in path:                               # the first PE that takes c, and what takes it there
            why = ("hop" if c in routes.get(pe, {}) else "region/head/MTP" if region_uses(pe, c) else
                   "other program" if (pe[0], pe[1], c) in taken else "reserved MTP lane" if held(pe, c) else None)
            if why:
                return pe, why
        pe = None
        if links_free and any(used_links.get(l, 0) for l in zip(path, path[1:])):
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

    def chain(paths: List[List[PE]], i0: int, words: List[int], row: Tuple[int, int] = ROW) -> List[Hop]:
        """Head-row hops in order: the two head-row colors (`row`) alternating from hop index i0, else the
        first free color; consecutive hops share a head, so their colors differ."""
        hops: List[Hop] = []
        for i, path in enumerate(paths):
            prev = {hops[-1].color} if hops else set()
            pref = [row[(i0 + i) % 2], row[(i0 + i + 1) % 2]] + [c for c in others + [L_, V_] + list(ROW) if c not in row]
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
    lane_bounds = (max(ox_ + RW for ox_, _ in origins) + 1, max(oy_ + RH for _, oy_ in origins) + 1)
    for lane, cands, colors, avoid in pending:        # phase 2: travel hops
        m = len(lane.sources)
        for path in cands:
            c = next((c for c in colors if c not in avoid and fits(path, c, True)), None)
            if c is not None:
                break
        else:
            # No straight or one-row-off candidate fits: the shortest free path (any turns, free PEs and unused
            # links) on the first color that has one. Reached only where the candidates find nothing, so every
            # plan that builds with them keeps its lanes. (The b16 trims wafer with --fold: a horizontal lane's
            # travel down column 537 takes the only color the stacked region 1 -> 2 lane there had.)
            src, dst = cands[0][0], cands[0][-1]
            for c in (c for c in colors if c not in avoid):
                path = bfs_path([src], [dst], lambda pe, c=c: fits([pe], c, False), lane_bounds,
                                link_ok=lambda a, b: used_links.get((a, b), 0) == 0)
                if path is not None:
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
        assert g.D == 16 * len(xs), "the vocabulary head takes the region's h"
        W8 = 8                                        # one position per round (P-groups: send rounds, below)
        (ax, ay), (hx, hy) = origins[-1], head.origin
        unit = head.lane_units * math.lcm(16, g.K)

        def head_lane(a0: int, any_path: bool = False) -> Tuple[Lane, Dict[int, int]]:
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
                # No row fits: with any_path (the last attempt, below), the shortest free path (any turns, unused
                # links) on the first color that has one, as for the region lanes (the MTP rectangle between the
                # regions, gen/wafer.py --mtp, blocks the rows 595 .. 597 three of the production lanes took)
                hb = (max([ox_ + RW for ox_, _ in origins] + [hx + g.W]),          # exclusive ends: inside the
                      max([oy_ + RH for _, oy_ in origins] + [hy + g.H]))          # program rectangle
                path = None
                for c in (c for c in [L_, V_] + others + list(ROW) if c not in avoid and any_path):
                    path = bfs_path([src[-1]], [dst[0]], lambda pe, c=c: fits([pe], c, False), hb,
                                    link_ok=lambda a_, b_: used_links.get((a_, b_), 0) == 0)
                    if path is not None:
                        break
                if path is None:
                    why = {y: {c: blocker(path_, c, True) for c in [L_, V_] + others if c not in avoid}
                           for y, path_ in list(zip(ys, cands))[:3]}
                    raise ValueError(f"no free travel route for the head lane {src[-1]} -> {dst[0]}; on the nearest "
                                     f"rows, the first PE that uses each color: {why}")
            lane.hops = merge + [place(path, c, m * W8)] + peel
            return lane, {g.x_of(c_): keep[k] for k, c_ in enumerate(cs)}

        # Lanes west to east first. If one finds no route, all of them again east to west: a lane placed
        # later then starts at a head no earlier lane's travel crosses, and nests outside the earlier ones
        # (with the column snake of gen/wafer.py --embed, region 3's heads take the 2 -> 3 lanes on V and
        # the first lane's travel along the head row would leave the later exits no free color). If that fails
        # too, west to east again with the shortest-free-path fallback (so every plan either order builds keeps
        # its lanes).
        starts = list(range(0, g.D, unit))
        saved = ({pe: dict(by_c) for pe, by_c in routes.items()}, dict(used_links))

        def restore():
            routes.clear()
            routes.update({pe: dict(by_c) for pe, by_c in saved[0].items()})
            used_links.clear()
            used_links.update(saved[1])
        try:
            placed = [head_lane(a0) for a0 in starts]
        except ValueError:
            restore()
            try:
                placed = [head_lane(a0) for a0 in reversed(starts)][::-1]
            except ValueError:
                restore()
                placed = [head_lane(a0, any_path=True) for a0 in starts]
        for lane, kept in placed:
            head_lanes.append(lane)
            head_keep.update(kept)
        handoffs.append(dict(src=len(origins) - 1, dst="head", direction="east" if hx > ax else "west",
                             lanes=len(head_lanes), heads_per_lane=sorted({len(ln.sources) for ln in head_lanes}),
                             columns_per_lane=sorted({len(ln.sinks) for ln in head_lanes})))

    embed_info: Dict[str, object] = {}
    W8 = 8 * p.P                                      # the regions' own lanes: a pass's P positions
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

    credit_info: Dict[str, object] = {}
    cr_hop: Optional[Hop] = None
    if credit:                                        # phase 5: region pipelining's credit (module docstring)
        if embed is not None:
            cpe, tok_c = embed.token_src, embed.tok_color
        else:                                         # the cell holders: rows no region occupies, as for the token
            assert credit_corner is not None, "the credit goes to the closed loop's corner (embed or credit_corner)"
            cpe, tok_c = credit_corner
            ext_h = max([oy + RH for _, oy in origins] + [cpe[1] + 1] +
                        ([head.origin[1] + head.g.H] if head is not None else []))
            free_y = [y for y in range(ext_h) if not any(oy <= y < oy + RH for _, oy in origins)] + [cpe[1]]
        ox0, oy0 = origins[0]
        root_cr = bool(getattr(p, "fold", False) and p.P > 1)   # folded rows: the norm root credits (normroot.csl)
        heads0 = ([(ox0 + p.XR, oy0 + YH)] if root_cr else
                  sorted(((ox0 + x, oy0 + YH) for x in xs), key=lambda s: abs(s[0] - cpe[0]) + abs(s[1] - cpe[1])))
        rows = sorted(set(free_y) - {cpe[1]})
        colors = [c for c in others + [L_, V_, A_, B_] if c != tok_c]
        for s in heads0:
            for y_r in sorted(rows, key=lambda y: abs(y - s[1])):
                path = polyline(s, (s[0], y_r), (cpe[0], y_r), cpe)
                if len(set(path)) != len(path):
                    continue
                c = next((c for c in colors if fits(path, c, False)), None)
                if c is not None:
                    cr_hop = place(path, c, 1)
                    break
            if cr_hop is not None:
                break
        if cr_hop is None:                            # crowded columns (b16): the shortest free path, any turns
            bounds = (max([ox + RW for ox, _ in origins] + [cpe[0] + 2] +
                          ([head.origin[0] + head.g.W] if head is not None else [])),
                      max([oy + RH for _, oy in origins] + [cpe[1] + 2] +
                          ([head.origin[1] + head.g.H] if head is not None else [])))
            for c in colors:
                path = bfs_path(heads0, [cpe], lambda pe: fits([pe], c, False), bounds)
                if path is not None and len(path) > 1:
                    cr_hop = place(path, c, 1)
                    break
        if cr_hop is None:                            # why: per color, the first PE that takes it on the shortest paths
            tried = sorted((polyline(s, (s[0], y), (cpe[0], y), cpe) for s in heads0[:4] for y in rows[:8]), key=len)[:3]
            why = [{c: next((pe for pe in path if c in routes.get(pe, {}) or region_uses(pe, c)
                             or (pe[0], pe[1], c) in taken), None) for c in colors} for path in tried]
            raise ValueError(f"no free route for the credit from region 0's heads to the corner {cpe}; "
                             f"the shortest tried {[(t_[0], t_[-1], len(t_)) for t_ in tried]} blocked at {why}")
        credit_info = dict(head=None if root_cr else [0, cr_hop.path[0][0] - ox0],
                           **({"root": [0, p.XR]} if root_cr else {}), color=cr_hop.color, hops=len(cr_hop.path) - 1,
                           path=corners(cr_hop.path), boundaries=[])

    # ---- roles and counts (region-local x) ----
    def local(pe: PE) -> Tuple[int, int]:
        for k, (ox, oy) in enumerate(origins):
            if ox <= pe[0] < ox + RW and oy <= pe[1] < oy + RH:
                return k, pe[0] - ox
        raise ValueError(pe)

    roles: Dict[Tuple[int, int], Dict[str, int]] = defaultdict(
        lambda: dict(recv=0, r_c=0, r_fc=0, send=0, s_c=0, s_fc=0, probe=0, start=0, embed=0))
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
        roles[key].update(recv=1, r_c=hop.color, r_fc=0, probe=1, start=1, embed=int(embed.decode))
        if p.P > 1:                                   # one row per token: P receive rounds (csl/mlp/head.csl ROWS)
            assert not embed.decode, "P-groups: rows from the interim table (no decoded records yet)"
            roles[key]["r_rounds"] = p.P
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
            if p.P > 1:                               # the vocabulary head takes one position per pass
                roles[key]["s_rounds"] = p.P
            counts[key][0] = k * 8                    # per position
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

    cr_hops: List[Hop] = []
    if cr_hop is not None:
        if credit_info.get("head"):                   # region 0's credit head: its peel-forward queue is free
            key = tuple(credit_info["head"])          # (folded rows: the norm root sends it, gen/wafer.py)
            assert not roles[key]["r_fc"], f"credit head {key} forwards: its output queue is taken"
            roles[key].update(cr=1, cr_c=cr_hop.color)
        cr_hops.append(cr_hop)

        def e_iq(hp_, r: int, x: int) -> set:         # --mtp: region 0's heads take the e chain's merge input on the
            if mtp is None or r != 0 or x == xs[0]:   # queue --head-q-share frees (but its first head, x 0: no input)
                return set()
            return {hp_["q"].get("iq_free")} - {None, 0}

        def free_iq(x: int, r: int) -> int:           # an input queue the head at x of region r does not use (0: none)
            hp_ = p.head_params[p.head_cls[x]]
            used_q = {hp_[k].get(f) for k in ("b_rd_res", "n_rd_res", "n_mc_res") for f in ("iq_acc", "iq_fwd", "iq")}
            used_q |= {hp_["q"].get("iq_max"), hp_["q"].get("iq_scale"), hp_["ho_res"]["iq"]} | e_iq(hp_, r, x)
            return next((q for q in range(2, 8) if q not in used_q), 0)

        def merge_needs_free(r: int, x: int) -> bool:
            """A folded head that forwards a merge on its own hand-off queue and has no quantize-scale queue takes
            the merge input on a free input queue (MQ, below): it can be a gate head only with a second one."""
            hp_ = p.head_params[p.head_cls[x]]
            if hp_["n_mc"]["recv"] or hp_["ho_res"]["iq_shared"] or not roles[(r, x)]["s_fc"] or hp_["q"]["iq_scale"]:
                return False
            return len(set(range(2, 2 + USER_QUEUES)) - head_input_queues(hp_) - e_iq(hp_, r, x)) < 2

        colors_cr = [c for c in others + [L_, V_, A_, B_] if c != tok_c]
        rows_cr = sorted(set(free_y))
        for r in range(len(origins) - 1):             # region r + 1 -> region r's gate head
            (ox, oy), (ox1, oy1) = origins[r], origins[r + 1]
            gates = [x for x in xs if free_iq(x, r) and not merge_needs_free(r, x)]
            srcs = [x for x in xs if not roles[(r + 1, x)]["r_fc"]]
            assert gates and srcs, f"credit {r + 1} -> {r}: no gate head with a free input queue or no source"
            cands = []
            for g in gates:                           # the 3 sources nearest each gate's column
                for s in sorted(srcs, key=lambda s: abs(ox1 + s - ox - g))[:3]:
                    a_, b_ = (ox1 + s, oy1 + YH), (ox + g, oy + YH)
                    if a_[0] == b_[0]:
                        cands.append(straight(a_, b_))
                    else:
                        for y_r in sorted(rows_cr, key=lambda y: abs(y - a_[1]) + abs(y - b_[1]))[:2]:
                            cands.append(polyline(a_, (a_[0], y_r), (b_[0], y_r), b_))
            hop = None
            for path in sorted(cands, key=len):
                if len(set(path)) != len(path):
                    continue
                c = next((c for c in colors_cr if fits(path, c, False)), None)
                if c is not None:
                    hop = place(path, c, 1)
                    break
            if hop is None:                           # crowded columns (b16): the shortest free path, any turns
                bounds = (max(ox_ + RW for ox_, _ in origins) + 1, max(oy_ + RH for _, oy_ in origins) + 1)
                for c in colors_cr:
                    path = bfs_path([(ox1 + s, oy1 + YH) for s in srcs], [(ox + g, oy + YH) for g in gates],
                                    lambda pe: fits([pe], c, False), bounds)
                    if path is not None:
                        hop = place(path, c, 1)
                        break
            if hop is None:
                raise ValueError(f"no free route for the credit of region {r + 1} -> region {r}")
            s, g = hop.path[0][0] - ox1, hop.path[-1][0] - ox
            roles[(r + 1, s)].update(cr=1, cr_c=hop.color)
            roles[(r, g)].update(cg=1, cg_c=hop.color, cg_iq=free_iq(g, r))
            cr_hops.append(hop)
            credit_info["boundaries"].append(dict(src=[r + 1, s], gate=[r, g], color=hop.color, iq=free_iq(g, r),
                                                  hops=len(hop.path) - 1))
        mq, mqf, mqs, own = [], [], [], []            # heads with their own hand-off queue that forward a merge
        for (rg, x), ro in roles.items():             # chain: the merge input moves to the norm queue (MQ)
            hp_ = p.head_params[p.head_cls[x]]
            if ro["s_fc"] and not hp_["ho_res"]["iq_shared"]:
                own.append([rg, x])
                if hp_["n_mc"]["recv"]:
                    ro.update(mq_iq=hp_["n_mc_res"]["iq"], mq_c=hp_["n_mc"]["c"])
                    mq.append([rg, x])
                    continue
                # a folded head has no norm factor queue (csl/lib/handoff.csl header): a free input queue, bound to the
                # merge-input color for good, else its quantize-scale queue (idle from its last scale to its next max)
                free = sorted(set(range(2, 2 + USER_QUEUES)) - head_input_queues(hp_) - {ro.get("cg_iq", 0)}
                              - e_iq(hp_, rg, x))
                if free:
                    ro.update(mq_iq=free[0], mq_c=ro["s_fc"], mq_own=1)
                    mqf.append([rg, x])
                elif hp_["q"]["iq_scale"]:
                    ro.update(mq_iq=hp_["q"]["iq_scale"], mq_c=hp_["qk"]["c_scale"], mq_scale=1)
                    mqs.append([rg, x])
                else:
                    raise ValueError(f"head ({rg}, {x}): folded, it forwards a merge on its own hand-off queue, and it has "
                                     "no free input queue and no quantize-scale queue to take it on (it ends its "
                                     "quantization group's max chain): build the region with gen/mlp.py --hq-outer")
        credit_info["merge_on_norm_queue"] = mq
        credit_info["merge_on_free_queue"] = mqf          # folded heads: a free queue, never rebound
        credit_info["merge_on_scale_queue"] = mqs         # folded heads: the quantize-scale queue
        credit_info["merge_own_queue"] = own              # every head that needs one of them
    if credit and tag:                                # MTP verify (--loop-tag regions): the group tags' routes
        # corner -> region 0's norm root (XR, YH) -> region 1's -> ...: one point-to-point route per segment, each on
        # its own color (csl/lmhead/corner.csl LTAG sends; csl/mlp/normroot.csl LT takes a tag in, sends it to its
        # band relay and on to the next root)
        taps = [(ox + p.XR, oy + YH) for ox, oy in origins]
        bounds = (max([ox + RW for ox, _ in origins] + [cpe[0] + 2] + ([head.origin[0] + head.g.W] if head else [])),
                  max([oy + RH for _, oy in origins] + [cpe[1] + 2] + ([head.origin[1] + head.g.H] if head else [])))
        segs = []
        for a_, b_ in zip([cpe] + taps[:-1], taps):
            hop = None
            for c in colors:
                path = bfs_path([a_], [b_], lambda pe: fits([pe], c, False), bounds)
                if path is not None and len(path) > 1:
                    hop = place(path, c, 1)
                    break
            if hop is None:
                nb = lambda t: [(t[0] + dx, t[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]  # noqa: E731
                free_at = {t: {q: [c for c in colors if fits([q], c, False)] for q in [t] + nb(t)} for t in (a_, b_)}
                raise ValueError(f"no free route for the group tags {a_} -> {b_}; colors free around: {free_at}")
            segs.append(dict(src=list(a_), dst=list(b_), color=hop.color, hops=len(hop.path) - 1))
        credit_info["tag"] = dict(segments=segs, taps=[list(t) for t in taps], corner=list(cpe),
                                  color=segs[0]["color"])

    mtp_info: Dict[str, object] = {}
    mtp_hops: List[Hop] = []
    if mtp is not None:                               # phase 6: the MTP lanes (module docstring)
        assert head is not None and credit and tag and p.P == 1, "the MTP lanes: the closed loop, credits, tags, P = 1"
        mtp_open[0] = True
        hg, (hx0, hy0), (mx, my), mc = head.g, head.origin, mtp.origin, mtp.colors
        cols = list(range(hg.C - 1, -1, -1))         # vocabulary columns, highest first
        vh = [(hx0 + hg.x_of(c), hy0 + hg.YH) for c in cols]
        keep = [hg.keep_words(c) for c in cols]
        n = len(vh)

        bounds = (max([ox + RW for ox, _ in origins] + [hx0 + hg.W, mx + mtp.size[0]]),   # exclusive ends: the program
                  max([oy + RH for _, oy in origins] + [hy0 + hg.H, my + mtp.size[1]]))   # rectangle (gen/wafer place)

        def travel(name: str, src: PE, dst: PE, words: int, tx_end: str = "RAMP") -> Hop:
            c = mc[name]
            if name in mtp.paths:                     # the design's route (the placement reserves it)
                path = polyline(src, *mtp.paths[name])
                assert path[-1] == dst, (name, path[-1], dst)
                if len(set(path)) != len(path) or not fits(path, c, False):
                    raise ValueError(f"MTP lane {name} {corners(path)}: color {c} is taken at {blocker(path, c, False)}")
            else:                                     # a test layout: the shortest free path
                path = None
                for c in [c] + ([q for q in others + [L_, V_, A_, B_] if q != c] if name in ("y", "e_in") else []):
                    path = bfs_path([src], [dst], lambda pe, c=c: fits([pe], c, False), bounds)
                    if path is not None:
                        break
                if path is None:
                    raise ValueError(f"MTP lane {name}: no free route {src} -> {dst} on {mc[name]}")
            hop = place(path, c, words, tx_end=tx_end)
            mtp_hops.append(hop)
            return hop

        def merge(src: List[PE], words: List[int], row: Tuple[int, int]) -> List[Hop]:
            """The merge chain src[0] -> .. -> src[-1] (the exit); words[k]: head k's own words."""
            hops = chain([straight(src[i], src[i + 1]) for i in range(len(src) - 1)], 0,
                         [sum(words[:i + 1]) for i in range(len(src) - 1)], row=row)
            mtp_hops.extend(hops)
            return hops

        def sends(src: List[PE], words: List[int], hops: List[Hop], out: Hop, key):
            """(each source's send role, the words it forwards: its run-time count)."""
            return ({key(pe): dict(send=1, s_c=(hops[k] if k < len(src) - 1 else out).color,
                                   s_fc=hops[k - 1].color if k else 0) for k, pe in enumerate(src)},
                    {key(pe): sum(words[:k]) for k, pe in enumerate(src)})

        # g: the vocabulary heads highest -> lowest column, to the g port (the stream ascending; before the y peel, so it
        # keeps the head row's reserved pair)
        gm = merge(vh, keep, tuple(mc["g_chain"]))
        gt = travel("g", vh[-1], (mx + mtp.XR + 1, my + mtp.H), sum(keep), tx_end="WEST")
        g_send, g_fwd = sends(vh, keep, gm, gt, lambda pe: pe[0] - hx0)
        # y: MTP heads highest -> lowest, the vocabulary columns highest -> lowest (the stream ascending: §4.3)
        ysrc = [(mx + x, my) for x in range(mtp.W, 0, -1)]
        yw = [8] * len(ysrc)
        ym_ = merge(ysrc, yw, tuple(mc["y_chain"]))
        yt = travel("y", ysrc[-1], vh[0], sum(yw))
        assert sum(keep) == sum(yw), (sum(keep), sum(yw))
        yp = chain([straight(vh[i], vh[i + 1]) for i in range(n - 1)], len(ysrc), [sum(keep[i + 1:]) for i in range(n - 1)])
        mtp_hops.extend(yp)
        y_send, y_fwd = sends(ysrc, yw, ym_, yt, lambda pe: pe[0] - mx)
        y_recv = {pe[0] - hx0: dict(recv=1, r_c=(yt if k == 0 else yp[k - 1]).color, r_fc=yp[k].color if k < n - 1 else 0,
                                    probe=int(k == 0)) for k, pe in enumerate(vh)}
        y_rfwd = {pe[0] - hx0: sum(keep[k + 1:]) for k, pe in enumerate(vh)}
        # tag: the corner -> the MTP norm root
        cpe_ = tuple(credit_info["tag"]["corner"])
        tt = travel("tag", cpe_, (mx + mtp.XR, my), 1)
        # e: region 0's heads west -> east (the stream descending by head: gen/mtp.fc_order), via the relay if any
        ox0, oy0 = origins[0]
        esrc = [(ox0 + x, oy0 + YH) for x in xs]
        ew = [8] * len(esrc)
        em = merge(esrc, ew, tuple(mc["e_chain"]))
        eport = (mx + mtp.XR + 1, my)
        if mtp.relay is not None:
            et = travel("e_in", esrc[-1], mtp.relay, sum(ew))
            eo = travel("e", mtp.relay, eport, sum(ew), tx_end="WEST")
        else:
            et = eo = travel("e", esrc[-1], eport, sum(ew), tx_end="WEST")
        e_send, e_fwd = sends(esrc, ew, em, et, lambda pe: pe[0] - ox0)
        for x, ro in e_send.items():                 # region 0's heads: the e send in their hand-off role
            roles[(0, x)].update(e_s_c=ro["s_c"], e_s_fc=ro["s_fc"])
        for x in y_recv:                              # the vocabulary heads' three roles share no color
            hc = {head_roles[x][k] for k in ("r_c", "r_fc")} if x in head_roles else set()
            used = [y_recv[x]["r_c"], y_recv[x]["r_fc"], g_send[x]["s_c"], g_send[x]["s_fc"]]
            used = [c for c in used if c]
            assert len(set(used)) == len(used) and not (set(used) & hc), f"vocabulary head {x}: one color twice"
        mtp_info = dict(y=dict(send=y_send, fwd=y_fwd, recv=y_recv, rfwd=y_rfwd, chain=sorted({h.color for h in ym_}), color=yt.color,
                               peel=sorted({h.color for h in yp})),
                        tag=dict(color=tt.color, hops=len(tt.path) - 1),
                        g=dict(send=g_send, fwd=g_fwd, chain=sorted({h.color for h in gm}), color=gt.color,
                               port=list(gt.path[-1])),
                        e=dict(send=e_send, fwd=e_fwd, chain=sorted({h.color for h in em}), color=et.color,
                               relay=dict(pe=list(mtp.relay), c_in=et.color, c_out=eo.color, words=sum(ew))
                               if mtp.relay is not None else None, port_c=eo.color,
                               port=list(eo.path[-1])),
                        hops=len(mtp_hops))

    # ---- walks, conflicts, link loads ----
    for hop in embed_lanes + ([tok_hop] if embed is not None else []) + cr_hops + mtp_hops:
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
                    if (lx, ly, col) in rsets[k]:
                        raise ValueError(f"hand-off route at wafer {pe} (region {k} ({lx}, {ly})) color {col}: "
                                         "the region routes it too")
        hl = in_head(pe)
        if hl is not None and any((hl[0], hl[1], col) in head.routes for col in by_color):
            raise ValueError(f"hand-off route at wafer {pe} (vocabulary head {hl}): the head routes its color too")
        if in_table(pe) is not None:
            raise ValueError(f"hand-off route at wafer {pe}: inside the embedding table")
        ml = in_mtp(pe)
        if ml is not None and any((ml[0], ml[1], col) in mtp.routes for col in by_color):
            raise ValueError(f"hand-off route at wafer {pe} (MTP rectangle {ml}): the MTP region routes its color too")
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
                       embed_info, credit_info, mtp_info)


# ----------------------------------------------------------------------------
# Emission (gen/wafer.py)
# ----------------------------------------------------------------------------

from gen.mlp import HO_ROLE_BOOLS as BOOL_FIELDS, HO_ROLE_EMBED, HO_ROLE_FIELDS  # noqa: E402


def role_fields(hp: "HandoffPlan") -> tuple:
    """The HoRole fields of a plan: + `embed` when a head decodes embedding records (region 0's role)."""
    return HO_ROLE_EMBED if any(r.get("embed") for r in hp.roles.values()) else HO_ROLE_FIELDS


def role_function(hp: HandoffPlan, NRG: int, RX: int) -> str:
    """The layout's ho_role(rg, x) for this plan (replaces gen/mlp.py's stub). With the credit (region
    pipelining) the roles have two more fields, cr and cr_c, in a struct HoRoleCr declared here."""
    lines = ["// hand-off role of the head at x of region rg (gen/handoff.py plan; csl/lib/handoff.csl),",
             "// index rg * RX + x; colors 0 = none"]
    fields, bools, ret = list(role_fields(hp)), set(BOOL_FIELDS), "HoRole"
    if hp.credit:
        fields, ret = fields + ["cr", "cr_c", "cg", "cg_c", "cg_iq", "mq_iq", "mq_c"], "HoRoleCr"
        if any(r.get("r_rounds") or r.get("s_rounds") for r in hp.roles.values()):   # P-groups in the loop
            fields += ["r_rounds", "s_rounds"]
        if any(r.get("mq_own") or r.get("mq_scale") for r in hp.roles.values()):     # folded MQ heads (above)
            fields += ["mq_own", "mq_scale"]
        if any(r.get("e_s_c") for r in hp.roles.values()):                          # the MTP e chain (--mtp)
            fields += ["e_s_c", "e_s_fc"]
        bools |= {"cr", "cg"}
        lines.append("const HoRoleCr = struct { " + ", ".join(f"{f}: {'bool' if f in bools else 'u16'}" for f in fields)
                     + " };   // + region pipelining's credit (gen/handoff.py)")
    for f in fields:
        vals = [hp.roles.get((rg, x), {}).get(f, 0) for rg in range(NRG) for x in range(RX)]
        lines.append(f"const HO_{f.upper()} = [{len(vals)}]u16{{ {', '.join(map(str, vals))} }};")
    body = ", ".join(f".{f} = HO_{f.upper()}[i] == 1" if f in bools else f".{f} = HO_{f.upper()}[i]"
                     for f in fields)
    lines += [f"fn ho_role(rg: u16, x: u16) {ret} {{",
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
    rr = sorted(k for k, r in hp.roles.items() if r.get("r_rounds"))
    if rr:                                            # P-groups in the loop: region 0's rows (csl/mlp/head.csl ROWS)
        out["rows"] = dict(heads=[list(k) for k in rr], rounds=int(hp.roles[rr[0]]["r_rounds"]),
                           send_rounds=len([k for k, r in hp.roles.items() if r.get("s_rounds")]))
    if hp.credit:
        out["credit"] = hp.credit
    if head_g is not None:
        xs = [head_g.x_of(c) for c in range(head_g.C)]
        out["head"] = dict(counts=[hp.head_counts[x] for x in xs],
                           entries=[c for c, x in enumerate(xs) if hp.head_roles[x]["probe"]])
    if hp.mtp:                                        # the MTP lanes (HandoffPlan.mtp): run-time counts, colors
        m = hp.mtp
        assert head_g is not None
        rx = [x for x0, nx, _ in head_runs(p) for x in range(x0, x0 + nx)]
        out["head"].update(counts2=[m["y"]["rfwd"][x] for x in xs], gcounts=[m["g"]["fwd"][x] for x in xs],
                           entries2=[c for c, x in enumerate(xs) if m["y"]["recv"][x]["probe"]])
        out["mtp"] = dict(counts=[m["y"]["fwd"][x] for x in sorted(m["y"]["fwd"])],     # MTP heads x = 1 .. W
                          e_counts=[m["e"]["fwd"].get(x, 0) for x in rx],                 # region 0, head-row order
                          tag=m["tag"], relay=m["e"]["relay"], e_port_c=m["e"]["port_c"],
                          lanes={k: {f: v for f, v in m[k].items() if f in ("chain", "color", "peel", "port")}
                                 for k in ("y", "g", "e")})
    return out
