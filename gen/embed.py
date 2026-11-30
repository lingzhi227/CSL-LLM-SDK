#!/usr/bin/env python3
"""On-wafer token embedding: table PEs, delivery trees, routes and the layout (WSE-3, SDK 2.10.1).

Input: a token id (u32) at the table's entry. Output: the token's embedding row (5,120 bf16) at S
receivers, 16 values (8 words, bf16 pairs) each, in the format region 0's heads take from a
hand-off (csl/lib/handoff.csl). Design and measurements: docs/embedding.md.

Placement (layout coordinates, x east, y south; the wafer program puts row 1 at the south strip's
first row, y = 1091, so row 0 is region 3's last row and the receivers are region 0's heads):

    row 0         receivers at the head columns HX[s] (test stand-ins for region 0's heads, which
                  the lanes reach by going on north through region 3's head columns), the token
                  source at XTOK (test only: in the wafer program the token comes down the gap
                  column at XTOK), idle PEs elsewhere
    rows 1 .. HT  the table: slice s (channels 16s .. 16s + 15) has its head column (HT PEs at x =
                  HX[s]) and NX extras PEs in an extras area (column ranges beside the head columns)

Every table PE holds the packed rows (host/embed_pack.py) of one slice for a range of token ids,
and every PE is a node of its slice's delivery tree (csl/embed/table.csl):

    head column   a chain of trunk nodes every L rows (p = 0, L, 2L, ..; p = 0 is the lane top);
                  the L - 1 PEs below a trunk node are its members, each with its own color
                  M[i - 1] straight up to it; trunk node g sends on TR[g % 2] to trunk node g - 1
                  (its members pass that color through); the lane top sends on LANE to the receiver
    extras        the same structure along the slice's piece of a snake path through its extras
                  area (columns alternately down and up), rooted at the path's first PE, whose
                  parent is the relay: the head-column PE in the same row, reached by a T flow
                  along that row on a color T[k] that no overlapping T flow of that row uses
    tokens        each PE knows the token: it is the owner (decode, send) or forwards from the one
                  child whose subtree owns the token (one CE stage), or does nothing

The token reaches every PE on one multicast tree (TOK): from XTOK along row 1 both ways and down
every column (and, test only, west along row 0 to the receivers, which time it).

Colors: TOK, LANE, M[0 .. L-2], TR[0 .. 1], T[0 .. K-1] (K from the T-flow plan); memcpy keeps 20-23.

    python3 gen/embed.py --prod --out debug/emb/prod                       # 523 x 80, 320 slices
    python3 gen/embed.py --prod --rows 79 --heads 0:160,188:348 --extras 160:188,348: --xtok 348 --out D
    python3 gen/embed.py --S 8 --HT 9 --NX 5 --L 3 --NTAB 160 --out debug/emb/s8   # simulator size
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen.collectives import CS3, SIM, CostModel  # noqa: E402

# ---- the exponent code of the packed table (host/embed_pack.py packs with it, csl/embed/table.csl decodes)
# Levels of three exponents, most common first (full-table histogram, docs/embedding.md §3:
# 120 31 %, 119 22 %, 121 20 %, 118 12 %, 117 6.4 %, 116 3.3 %, 122 1.7 %, 115 1.6 %, 114 0.8 %, ...).
# Level l is l digits 3 then a digit 0 .. 2; at the last level digit 3 escapes to the raw 8 bits.
EXP_LEVELS = ((120, 119, 121), (118, 117, 116), (122, 115, 114), (113, 112, 111), (110, 109, 108),
              (107, 106, 105))
LMAX = len(EXP_LEVELS)


def sym7() -> List[int]:
    """EXP_LEVELS << 7, 3 per level, padded to 18 (table.csl param sym7)."""
    out = [e << 7 for row in EXP_LEVELS for e in row]
    return out + [0] * (18 - len(out))


PE = Tuple[int, int]
DIRS = {"EAST": (1, 0), "WEST": (-1, 0), "SOUTH": (0, 1), "NORTH": (0, -1)}
OPP = {"EAST": "WEST", "WEST": "EAST", "NORTH": "SOUTH", "SOUTH": "NORTH"}
USER_COLORS = tuple(range(20))      # 20-23: SDK 2.10 memcpy

# queues, microthreads and local tasks of each program (data task IDs = input queues; memcpy owns 0, 1)
RES_TABLE = dict(iq_tok=2, iq_dat=3, oq=2, ut_tok=2, ut_dat=3, t_tok=8, t_done=9)
RES_RECV = dict(iq_tok=2, iq_lane=3, ut_tok=2, ut_lane=3, t_tok=8, t_lane=9)
RES_SRC = dict(oq=2, ut=2, t_sent=8)


@dataclass(frozen=True)
class Geometry:
    S: int                                  # slices = receivers, 16 channels each
    HX: Tuple[int, ...]                     # head column of slice s
    HT: int                                 # table rows (1 .. HT)
    XT: int                                 # table columns (0 .. XT - 1)
    extras: Tuple[Tuple[int, int], ...]     # extras areas, column ranges [x0, x1)
    NX: int                                 # extras PEs per slice
    L: int                                  # trunk segment length
    XTOK: int                               # token entry column
    NTAB: int                               # u32 words of tab per table PE
    NT: int = 32                            # passes the receivers record (test)

    @property
    def W(self) -> int:
        return self.XT

    @property
    def H(self) -> int:
        return self.HT + 1

    @property
    def PES_PER_SLICE(self) -> int:
        return self.HT + self.NX

    def tag(self) -> str:
        return f"s{self.S}h{self.HT}x{self.NX}l{self.L}w{self.XT}"


def _runs_arg(txt: str, end: int) -> Tuple[Tuple[int, int], ...]:
    """'a:b,c:' -> ((a, b), (c, end))"""
    out = []
    for part in txt.split(","):
        a, b = part.split(":")
        out.append((int(a), int(b) if b else end))
    return tuple(out)


def strip_geometry(HT: int = 79, heads: str = "0:160,188:348", extras: str = "160:188,348:", XTOK: int = 348,
                   NX: int = 50, NTAB: int = 10700, L: int = 8, NT: int = 32) -> Geometry:
    """A table in a strip of HT rows (the floorplan places it; docs/embedding.md §6). heads: the
    columns of the S receivers (= the head columns the lanes go north in), as runs a:b, slice order
    west to east; extras: the column runs that hold the other NX PEs of every slice (an empty end
    = as far east as needed); XTOK: the entry column (the token comes from the north into (XTOK, 1)).
    Default: the south strip under the 2 x 2 wafer, head columns = region 0's (and region 3's)
    x = j (j < 160) and j + 28, extras in the 28 non-cell columns 160 .. 187 and from the gap column
    x = 348 east."""
    HX = tuple(x for a, b in _runs_arg(heads, 0) for x in range(a, b))
    S = len(HX)
    ex = list(_runs_arg(extras, -1))
    open_end = [i for i, (a, b) in enumerate(ex) if b == -1]
    assert len(open_end) <= 1 and (not open_end or open_end[0] == len(ex) - 1), "only the last extras run may be open"
    if open_end:
        x0 = ex[-1][0]
        fixed = sum((b - a) * HT // NX for a, b in ex[:-1])
        x1 = x0
        while fixed + ((x1 - x0) * HT) // NX < S:      # whole slices per area
            x1 += 1
        ex[-1] = (x0, x1)
    XT = max([max(HX) + 1] + [b for _, b in ex] + [XTOK + 1])
    return Geometry(S=S, HX=HX, HT=HT, XT=XT, extras=tuple(ex), NX=NX, L=L, XTOK=XTOK, NTAB=NTAB, NT=NT)


def prod_geometry(**kw) -> Geometry:
    """The production table: 320 slices in the 79-row south strip (strip_geometry defaults)."""
    return strip_geometry(**kw)


def small_geometry(S: int, HT: int, NX: int, L: int, NTAB: int, NT: int = 32) -> Geometry:
    """A reduced copy of the production shape for the simulator: two runs of S/2 head columns with a
    2-column middle extras area between them and an east extras area starting at XTOK."""
    assert S % 2 == 0
    h = S // 2
    HX = tuple(j if j < h else j + 2 for j in range(S))
    xe = S + 2
    cols = 0
    while (2 * HT) // NX + (cols * HT) // NX < S:
        cols += 1
    return Geometry(S=S, HX=HX, HT=HT, XT=xe + cols, extras=((h, h + 2), (xe, xe + cols)), NX=NX, L=L,
                    XTOK=xe, NTAB=NTAB, NT=NT)


# ----------------------------------------------------------------------------
# Plan: nodes, trees, routes
# ----------------------------------------------------------------------------

@dataclass
class Node:
    pe: PE
    slice: int
    order: int                  # position in the slice's token order (head p, then extras q)
    parent: Optional[PE]        # None: the receiver (lane top)
    color: int                  # parent link color
    path: List[PE]              # this PE .. the parent (or the receiver)
    children: List[Tuple[PE, int]] = field(default_factory=list)   # (child, color)


@dataclass
class Plan:
    g: Geometry
    colors: Dict[str, List[int]]
    nodes: Dict[PE, Node]
    slices: List[List[PE]]                          # per slice, its PEs in token order
    relays: List[PE]                                # per slice, the head-column PE its T flow ends at
    tflows: List[Dict[str, object]]                 # per slice: row, x0, x1, color, hops
    routes: Dict[PE, Dict[int, Tuple[str, str]]]    # pe -> color -> (rx, "tx1,tx2")
    stats: Dict[str, object]


def _dir(a: PE, b: PE) -> str:
    d = (b[0] - a[0], b[1] - a[1])
    for k, v in DIRS.items():
        if v == d:
            return k
    raise ValueError(f"not neighbours: {a} {b}")


def snake(x0: int, x1: int, HT: int) -> List[PE]:
    """Extras area [x0, x1) x rows 1 .. HT in snake order (even columns down, odd columns up)."""
    out = []
    for j, x in enumerate(range(x0, x1)):
        ys = range(1, HT + 1) if j % 2 == 0 else range(HT, 0, -1)
        out += [(x, y) for y in ys]
    return out


def assign_extras(g: Geometry) -> List[List[PE]]:
    """Per slice, its NX extras PEs (a piece of an area's snake path). Each area takes whole slices,
    nearest first; inside an area the slices west of it come first (nearest first, so the nested T
    flows of one side never cross), then the slices east of it (farthest first)."""
    areas = [(x0, x1, snake(x0, x1, g.HT)) for x0, x1 in g.extras]
    cap = [len(p) // g.NX for _, _, p in areas]
    assert sum(cap) >= g.S, f"extras areas hold {sum(cap)} slices < {g.S}"

    def dist(s, a):
        x0, x1, _ = areas[a]
        x = g.HX[s]
        return x0 - x if x < x0 else x - (x1 - 1)

    pairs = sorted((dist(s, a), s, a) for s in range(g.S) for a in range(len(areas)))
    where, left = {}, list(cap)
    for d, s, a in pairs:
        if s not in where and left[a] > 0:
            where[s] = a
            left[a] -= 1
    assert len(where) == g.S
    out: List[List[PE]] = [[] for _ in range(g.S)]
    for a, (x0, x1, path) in enumerate(areas):
        mine = [s for s in range(g.S) if where[s] == a]
        west = sorted((s for s in mine if g.HX[s] < x0), key=lambda s: -g.HX[s])
        east = sorted((s for s in mine if g.HX[s] >= x1), key=lambda s: -g.HX[s])
        for k, s in enumerate(west + east):
            out[s] = path[k * g.NX:(k + 1) * g.NX]
    return out


def _straight(a: PE, b: PE) -> List[PE]:
    (x0, y0), (x1, y1) = a, b
    assert x0 == x1 or y0 == y1
    n = max(abs(x1 - x0), abs(y1 - y0))
    sx, sy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    return [(x0 + i * sx, y0 + i * sy) for i in range(n + 1)]


def _color_tflows(rows: Dict[int, List[Tuple[int, int, int]]], pool: Sequence[int]) -> Dict[int, int]:
    """Interval coloring per row: (lo, hi, slice) -> color; overlapping intervals of a row (inclusive
    ends: a flow ending at x and one passing x share x's router) get different colors."""
    color = {}
    for y, ivs in rows.items():
        active: List[Tuple[int, int]] = []       # (hi, color)
        for lo, hi, s in sorted(ivs):
            active = [(h, c) for h, c in active if h >= lo]
            used = {c for _, c in active}
            free = [c for c in pool if c not in used]
            if not free:
                raise RuntimeError(f"row {y}: more than {len(pool)} overlapping T flows")
            color[s] = free[0]
            active.append((hi, free[0]))
    return color


def plan(g: Geometry, tok: Optional[int] = None, lane: Optional[int] = None,
         lane_of: Optional[Sequence[int]] = None) -> Plan:
    """tok, lane: the colors that meet the outside, fixed by the wafer program (gen/wafer.py --embed: free
    along the token route and the lanes); default: the first two of the pool. lane_of: a lane color per
    slice instead of one for all (the wafer program picks, per column, a color free on that lane);
    colors["LANE"] then lists them all, none of them used inside the table."""
    L = g.L
    lanes = list(lane_of) if lane_of is not None else None
    assert lanes is None or len(lanes) == g.S
    pool = [c for c in USER_COLORS if c not in {tok, lane} | set(lanes or ())]
    colors = {"TOK": [tok if tok is not None else pool.pop(0)],
              "LANE": sorted(set(lanes)) if lanes else [lane if lane is not None else pool.pop(0)],
              "M": [pool.pop(0) for _ in range(L - 1)], "TR": [pool.pop(0) for _ in range(2)]}
    extras = assign_extras(g)
    nodes: Dict[PE, Node] = {}
    slices: List[List[PE]] = []
    relays: List[PE] = []
    trows: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)

    def chain(pes: List[PE], s: int, order0: int):
        """Trunk/member tree along a path of PEs (pes[0] is the root; consecutive PEs neighbours)."""
        for q, pe in enumerate(pes):
            gq, i = divmod(q, L)
            if q == 0:
                continue
            tgt = gq * L if i else (gq - 1) * L
            col = colors["M"][i - 1] if i else colors["TR"][gq % 2]
            nodes[pe] = Node(pe, s, order0 + q, pes[tgt], col, list(reversed(pes[tgt:q + 1])))

    for s in range(g.S):
        x = g.HX[s]
        head = [(x, 1 + p) for p in range(g.HT)]
        nodes[head[0]] = Node(head[0], s, 0, None, lanes[s] if lanes else colors["LANE"][0], [head[0], (x, 0)])
        chain(head, s, 0)
        ex = extras[s]
        root = ex[0]
        relay = (x, root[1])
        relays.append(relay)
        nodes[root] = Node(root, s, g.HT, relay, -1, _straight(root, relay))
        chain(ex, s, g.HT)
        trows[root[1]].append((min(root[0], x), max(root[0], x), s))
        slices.append(head + ex)
    tcol_pool = pool
    tcolor = _color_tflows(trows, tcol_pool)
    K = max(tcol_pool.index(c) for c in tcolor.values()) + 1
    colors["T"] = tcol_pool[:K]
    tflows = []
    for s in range(g.S):
        root = extras[s][0]
        nodes[root].color = tcolor[s]
        tflows.append(dict(row=root[1], x_root=root[0], x_relay=g.HX[s], color=tcolor[s],
                           hops=abs(root[0] - g.HX[s])))
    for pe, nd in nodes.items():
        if nd.parent is not None:
            nodes[nd.parent].children.append((pe, nd.color))
    # routes: every parent link, then the token tree
    routes: Dict[PE, Dict[int, Tuple[str, str]]] = defaultdict(dict)

    def put(pe: PE, c: int, rx: str, tx: str):
        old = routes[pe].get(c)
        if old is not None and old != (rx, tx):
            raise RuntimeError(f"{pe}: color {c} configured twice: {old} vs {(rx, tx)}")
        routes[pe][c] = (rx, tx)

    for pe, nd in nodes.items():
        path = nd.path
        for k, a in enumerate(path):
            rx = "RAMP" if k == 0 else OPP[_dir(path[k - 1], a)]
            tx = "RAMP" if k == len(path) - 1 else _dir(a, path[k + 1])
            put(a, nd.color, rx, tx)
    tok = colors["TOK"][0]
    recv_x = set(g.HX)
    put((g.XTOK, 0), tok, "RAMP", "SOUTH,WEST" if g.XTOK > 0 else "SOUTH")
    for x in range(g.XTOK - 1, -1, -1):              # row 0, west to the receivers (test timing)
        tx = (["RAMP"] if x in recv_x else []) + (["WEST"] if x > 0 else [])
        if tx:
            put((x, 0), tok, "EAST", ",".join(tx))
    for x in range(g.XT):
        rx = "NORTH" if x == g.XTOK else ("EAST" if x < g.XTOK else "WEST")
        tx = ["RAMP", "SOUTH"] if g.HT > 1 else ["RAMP"]
        if x == g.XTOK:
            tx += [d for d, ok in (("WEST", x > 0), ("EAST", x < g.XT - 1)) if ok]
        elif x < g.XTOK and x > 0:
            tx.append("WEST")
        elif x > g.XTOK and x < g.XT - 1:
            tx.append("EAST")
        put((x, 1), tok, rx, ",".join(tx))
        for y in range(2, g.HT + 1):
            put((x, y), tok, "NORTH", "RAMP,SOUTH" if y < g.HT else "RAMP")
    # spare table PEs (no slice): token only
    stats = dict(colors_used=sum(len(v) for v in colors.values()), K=K,
                 tflow_hops_max=max(f["hops"] for f in tflows),
                 tflows_per_row_max=max(len(v) for v in trows.values()),
                 table_pes=g.XT * g.HT, slice_pes=g.S * g.PES_PER_SLICE,
                 spare_pes=g.XT * g.HT - g.S * g.PES_PER_SLICE,
                 max_children=max(len(n.children) for n in nodes.values()))
    assert stats["colors_used"] <= len(USER_COLORS), stats
    return Plan(g, colors, nodes, slices, relays, tflows, dict(routes), stats)


def verify(p: Plan) -> Dict[str, int]:
    """Walk every parent link on its color from the sending RAMP to the receiving RAMP, and the token
    tree from the source to every table PE and receiver."""
    def walk(src: PE, c: int) -> List[PE]:
        seen, out, todo = set(), [], [(src, "RAMP")]
        while todo:
            pe, came = todo.pop()
            rx, tx = p.routes[pe][c]
            assert rx == came, f"{pe} color {c}: rx {rx}, wavelet from {came}"
            assert pe not in seen, f"color {c} loops at {pe}"
            seen.add(pe)
            for d in tx.split(","):
                if d == "RAMP":
                    if pe != src:
                        out.append(pe)
                    continue
                dx, dy = DIRS[d]
                nxt = (pe[0] + dx, pe[1] + dy)
                todo.append((nxt, OPP[d]))
        return out

    n = 0
    for pe, nd in p.nodes.items():
        dst = walk(pe, nd.color)
        want = nd.parent if nd.parent is not None else (pe[0], 0)
        assert dst == [want], f"{pe} -> {dst}, want {want}"
        n += 1
    reach = set(walk((p.g.XTOK, 0), p.colors["TOK"][0]))
    table = {(x, y) for x in range(p.g.XT) for y in range(1, p.g.HT + 1)}
    assert table <= reach and set((x, 0) for x in p.g.HX) <= reach, "token tree misses PEs"
    return dict(links=n, token_reach=len(reach))


# ----------------------------------------------------------------------------
# Layout emission
# ----------------------------------------------------------------------------

def _runs(pes: List[PE], axis: str) -> List[Tuple[int, int, int]]:
    """Maximal straight runs (x, y, n) of a PE set along x or y."""
    out = []
    key = (lambda q: (q[1], q[0])) if axis == "x" else (lambda q: (q[0], q[1]))
    cur = None
    for q in sorted(pes, key=key):
        if cur and ((axis == "x" and q[1] == cur[1] and q[0] == cur[0] + cur[2]) or
                    (axis == "y" and q[0] == cur[0] and q[1] == cur[1] + cur[2])):
            cur[2] += 1
        else:
            if cur:
                out.append(tuple(cur))
            cur = [q[0], q[1], 1]
    if cur:
        out.append(tuple(cur))
    return out


def _run_loops(name: str, groups: Dict[object, List[PE]], body) -> Tuple[List[str], List[str]]:
    """Per group key, runs of its PEs as arrays + one loop; body(key, xy) is the statement."""
    decl, loops = [], []
    for k, (key, pes) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
        rx, ry = _runs(pes, "x"), _runs(pes, "y")
        axis, runs = ("x", rx) if len(rx) <= len(ry) else ("y", ry)
        nm = f"{name}{k}"
        for f, i in (("X", 0), ("Y", 1), ("N", 2)):
            decl.append(f"const {nm}_{f} = [{len(runs)}]u16{{ {', '.join(str(r[i]) for r in runs)} }};")
        xy = (f"{nm}_X[s] + d, {nm}_Y[s]" if axis == "x" else f"{nm}_X[s], {nm}_Y[s] + d")
        loops.append(f"  for (@range(u16, {len(runs)})) |s| {{ for (@range(u16, {nm}_N[s])) |d| {{ "
                     f"{body(key, xy)} }} }}")
    return decl, loops


def _struct(d: Dict[str, int]) -> str:
    return ".{ " + ", ".join(f".{k} = {v}" for k, v in d.items()) + " }"


def _pieces(p: Plan, prog_dir: str, body: bool, pre: str) -> Tuple[List[str], List[str]]:
    """Declarations and layout statements of the program (body: the table alone), names prefixed by pre."""
    g = p.g
    tok, lane = p.colors["TOK"][0], p.colors["LANE"][0]
    # tile code groups: table PEs by parent color (spare PEs: the lane color, never used)
    tiles: Dict[object, List[PE]] = defaultdict(list)
    for x in range(g.XT):
        for y in range(1, g.HT + 1):
            nd = p.nodes.get((x, y))
            tiles[("table", nd.color if nd else lane)].append((x, y))
    for x in range(g.XT if not body else 0):
        if x == g.XTOK:
            tiles[("source",)].append((x, 0))
        elif x in set(g.HX):
            tiles[("receiver",)].append((x, 0))
        else:
            tiles[("idle",)].append((x, 0))
    dy = 1 if body else 0                       # body: plan row y -> layout row y - 1
    tiles = {k: [(x, y - dy) for x, y in v] for k, v in tiles.items()}

    def tile_stmt(key, xy):
        mp = f"memcpy.get_params({xy.split(',')[0].strip()})"
        if key[0] == "table":
            return (f'@set_tile_code({xy}, "{prog_dir}/table.csl", .{{ .memcpy_params = {mp}, .NTAB = {pre}NTAB, '
                    f".LMAX = {pre}LMAX, .sym7 = {pre}SYM7, .tok_c = {tok}, .up_c = {key[1]}, .res = {pre}RES_TABLE }});")
        if key[0] == "receiver":
            return (f'@set_tile_code({xy}, "{prog_dir}/receiver.csl", .{{ .memcpy_params = {mp}, .NT = {pre}NT, '
                    f".tok_c = {tok}, .lane_c = {lane}, .res = {pre}RES_RECV }});")
        if key[0] == "source":
            return (f'@set_tile_code({xy}, "{prog_dir}/source.csl", .{{ .memcpy_params = {mp}, .NT = {pre}NT, '
                    f".tok_c = {tok}, .res = {pre}RES_SRC }});")
        return f'@set_tile_code({xy}, "{prog_dir}/idle.csl", .{{ .memcpy_params = {mp} }});'

    tdecl, tloops = _run_loops(f"{pre}TC", tiles, tile_stmt)
    kinds: Dict[object, List[PE]] = defaultdict(list)
    for pe, by_c in p.routes.items():
        if body and pe[1] == 0:
            continue
        for c, (rx, tx) in by_c.items():
            kinds[(c, rx, tx)].append((pe[0], pe[1] - dy))

    def route_stmt(key, xy):
        c, rx, tx = key
        return (f"@set_color_config({xy}, @get_color({c}), .{{ .routes = .{{ .rx = .{{{rx}}}, "
                f".tx = .{{{tx}}} }} }});")

    rdecl, rloops = _run_loops(f"{pre}RT", kinds, route_stmt)
    s7 = ", ".join(str(v) for v in sym7())
    H = g.HT if body else g.H
    decl = [
        f"const {pre}W: u16 = {g.W};",
        f"const {pre}H: u16 = {H};",
        f"const {pre}NTAB: u16 = {g.NTAB};",
        f"const {pre}NT: u16 = {g.NT};",
        f"const {pre}LMAX: u16 = {LMAX};",
        f"const {pre}SYM7 = [18]u16{{ {s7} }};",
        f"const {pre}RES_TABLE = {_struct(RES_TABLE)};",
        f"const {pre}RES_RECV = {_struct(RES_RECV)};",
        f"const {pre}RES_SRC = {_struct(RES_SRC)};",
        "// tile code runs",
        *tdecl,
        "// route runs (one route kind each: color, rx, tx)",
        *rdecl]
    return decl, tloops + rloops


def emit_parts(p: Plan, prog_dir: str, pre: str = "EM_") -> Tuple[str, str]:
    """(top-level declarations, layout-block statements) of the table alone (row 1 of the plan is row 0),
    every name prefixed by `pre`, for a wafer generator to put next to other bodies (gen/wafer.py --embed
    offsets the statements' coordinates with gen/wafer.offset_coordinates). The lane tops send NORTH out
    of the first row and the entry PE takes the token from the NORTH: the wafer program routes both."""
    decl, stmts = _pieces(p, prog_dir, True, pre)
    head = [f"// ---- token embedding (gen/embed.py, {p.g.tag()}): table {p.g.W} x {p.g.HT}, entry ({p.g.XTOK}, 0) "
            f"TOK {p.colors['TOK'][0]} from the north, lane tops LANE {'/'.join(map(str, p.colors['LANE']))} to the north"]
    return "\n".join(head + decl) + "\n", "\n".join(stmts) + "\n"


# host symbols of the table programs (a wafer program adds them to its own: gen/wafer.py --embed); the
# standalone test launches f_run only, a wafer program f_init once first
EXPORTS = ('  @export_name("etab", [*]u32, true);', '  @export_name("rec", [*]u32, true);',
           '  @export_name("f_init", fn()void);', '  @export_name("f_run", fn()void);')


def emit_layout(p: Plan, prog_dir: str, body: bool = False) -> str:
    """The standalone test program (W x (HT + 1): row 0 = receivers + token source), or with body=True
    the table alone (W x HT, row 1 of the plan is row 0): a position-independent layout for a wafer
    generator to place (gen/wafer.offset_coordinates rewrites its @set_tile_code / @set_color_config /
    memcpy.get_params coordinates). The body's lane tops send NORTH out of its first row and its entry
    PE takes the token from the NORTH: the wafer program routes both (docs/embedding.md §6)."""
    g = p.g
    decl, stmts = _pieces(p, prog_dir, body, "")
    H = g.HT if body else g.H
    rows = (f"// Table body only (rows 0 .. {g.HT - 1}): lane tops in row 0 send NORTH, the entry PE ({g.XTOK}, 0) "
            "takes the token from the NORTH." if body else
            "// Row 0 = receivers (test stand-ins for region 0's heads) at the head columns and the token source at "
            f"x = {g.XTOK}; rows 1 .. {g.HT} = the table.")
    L = [
        f"// GENERATED by gen/embed.py ({g.tag()}{', body' if body else ''}) — do not edit; regenerate instead.",
        "//",
        "// On-wafer token embedding (docs/embedding.md).",
        rows,
        f"// {g.S} slices x ({g.HT} head-column + {g.NX} extras PEs), trunk segments of {g.L}.",
        f"// Colors: {p.colors}",
        "",
        *decl,
        "",
        'const memcpy = @import_module("<memcpy/get_params>", .{ .width = W, .height = H });',
        "",
        "layout {",
        "  @set_rectangle(W, H);",
        *stmts,
        *EXPORTS,
        "}",
    ]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------
# Spec (what the host needs) and the latency model
# ----------------------------------------------------------------------------

def spec_of(p: Plan) -> dict:
    g = p.g
    return dict(
        geometry=asdict(g), colors=p.colors, stats=p.stats,
        slices=[[list(pe) for pe in pes] for pes in p.slices],
        parents=[[list(p.nodes[pe].parent) if p.nodes[pe].parent else None for pe in pes] for pes in p.slices],
        link_colors=[[p.nodes[pe].color for pe in pes] for pes in p.slices],
        tflows=p.tflows, model=dict(sim=model(p, SIM), cs3=model(p, CS3)),
        interface=dict(                     # what a wafer generator connects (table rows 1 .. HT)
            rect=[g.XT, g.HT], entry=dict(pe=[g.XTOK, 1], color=p.colors["TOK"][0], from_="NORTH"),
            lanes=dict(pes=[[x, 1] for x in g.HX], color=p.colors["LANE"][0], to="NORTH",
                       color_of=[p.nodes[(x, 1)].color for x in g.HX],
                       words=8, format="bf16 pairs, value 2w in the low half of word w (csl/lib/handoff.csl)"),
            colors_inside=sorted(c for v in p.colors.values() for c in v)))


@dataclass
class EmbedCosts:
    """Per-lookup costs that are not router hops (cycles), measured on CS-3 (embed-prod-hw-001,
    docs/embedding.md §4): owner = token task to the decode start + the send; decode = median over
    all owners; forward = one pre-armed fabin -> fabout CE stage of 8 words (besides its hop)."""
    owner: float = 62.0         # range check 25 + send issue 37
    decode: float = 1714.0      # 16 values; raw rows ~900, rows of the last PEs up to ~3.4k
    forward: float = 5.0        # per forwarding PE on the path
    words: float = 8.0          # the 8 words behind the first
    fixed: float = 40.0         # receive completion


def lookup_cycles(p: Plan, s: int, order: int, cm: CostModel, ec: EmbedCosts = EmbedCosts()) -> Dict[str, float]:
    """Model of one lookup of slice s whose owner is the slice's PE `order` (token order)."""
    g = p.g
    pe = p.slices[s][order]
    hops_tok = 1 + abs(pe[0] - g.XTOK) + (pe[1] - 1)
    path_hops, fwd = 0, 0
    cur = pe
    while True:
        nd = p.nodes[cur]
        path_hops += len(nd.path) - 1
        if nd.parent is None:
            break
        cur = nd.parent
        fwd += 1
    bc = hops_tok * cm.hop
    own = ec.owner + ec.decode
    lanes = path_hops * cm.hop + fwd * ec.forward + ec.words
    return dict(broadcast=bc, owner=own, lanes=lanes, total=bc + own + lanes + ec.fixed,
                hops_tok=hops_tok, path_hops=path_hops, forwards=fwd)


def model(p: Plan, cm: CostModel) -> Dict[str, object]:
    """Worst case over slices for a token at the head column's last PE, and for one at the end of the
    extras (the slowest), plus the head column's first PE (the fastest)."""
    g = p.g
    out = {}
    for name, order in (("lane_top", 0), ("head_last", g.HT - 1), ("extras_last", g.PES_PER_SLICE - 1)):
        per = [lookup_cycles(p, s, order, cm) for s in range(g.S)]
        worst = max(per, key=lambda d: d["total"])
        out[name] = {k: round(v, 1) for k, v in worst.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", action="store_true", help="production strip geometry (strip_geometry; the flags "
                    "--rows --heads --extras --xtok --NX --NTAB --L override its defaults)")
    ap.add_argument("--rows", type=int, help="strip rows (prod: 79)")
    ap.add_argument("--heads", help="receiver / head column runs a:b,c:d (prod: 0:160,188:348)")
    ap.add_argument("--extras", help="extras column runs, the last may be open a: (prod: 160:188,348:)")
    ap.add_argument("--xtok", type=int, help="entry column (prod: 348)")
    ap.add_argument("--S", type=int, default=8, help="reduced shape: slices")
    ap.add_argument("--HT", type=int, default=9, help="reduced shape: rows")
    ap.add_argument("--NX", type=int, help="extras PEs per slice (prod: 50; reduced: 5)")
    ap.add_argument("--L", type=int, help="trunk segment length (prod: 8; reduced: 3)")
    ap.add_argument("--NTAB", type=int, help="u32 words of tab per PE (prod: 10700; reduced: 160)")
    ap.add_argument("--NT", type=int, default=32)
    ap.add_argument("--body", action="store_true", help="also write body.csl: the table alone, for a wafer generator")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.prod:
        kw = {k: v for k, v in dict(HT=a.rows, heads=a.heads, extras=a.extras, XTOK=a.xtok, NX=a.NX,
                                    NTAB=a.NTAB, L=a.L, NT=a.NT).items() if v is not None}
        g = strip_geometry(**kw)
    else:
        g = small_geometry(a.S, a.HT, a.NX or 5, a.L or 3, a.NTAB or 160, a.NT)
    p = plan(g)
    chk = verify(p)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prog_dir = os.path.relpath(ROOT / "csl" / "embed", out)
    (out / "layout.csl").write_text(emit_layout(p, prog_dir))
    if a.body:
        (out / "body.csl").write_text(emit_layout(p, prog_dir, body=True))
    spec = spec_of(p)
    spec["checks"] = chk
    (out / "spec.json").write_text(json.dumps(spec) + "\n")
    print(json.dumps(dict(layout=str((out / "layout.csl").relative_to(ROOT)), W=g.W, H=g.H, colors=p.colors,
                          stats=p.stats, checks=chk, model=spec["model"]), indent=1))


if __name__ == "__main__":
    main()
