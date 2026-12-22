#!/usr/bin/env python3
"""Regions on the wafer, joined by hand-offs of the four streams (docs/design.md section 5).

    python3 models/qwen4/gen/wafer.py --layers 4 5 6 --out hw/chain
          regions of real layers where plan/slots.json has them, with a source in the slot of the layer before and a
          sink in the slot of the layer behind (tests/chain_feed.csl)
    python3 models/qwen4/gen/wafer.py --N 16 --ex 2 --slots 0,1 0,0 2,0 1,0 1,1 --out build/chain [--compile]
      a small chain: source, regions, sink

The grid: slots of (N + 1) x (N + 1) PEs; under one slot row there may be spare rows (production: 9 under row 3, so
slot row r begins at y = 129 r + (9 if r > 3 else 0)). Ways over that seam are longer by them. Stream PE i of a
region sends its 64 values and the position to stream PE i of the next region, through routers only:
  row    both in one slot row, neighbours or with one slot between them     straight along the PE's own row; a slot
    in between (a working region, an empty one, pools) lends its routers
  over   neighbours in one slot column                                       one of the two is mirrored north-south,
        so equal rows are equally far from the seam. Out along the own row to a column of its own, over the seam,
        back along the mirrored row. The farther a row from the seam, the farther out its column, so the ways lie in
        each other: no PE is on two of them. Half of the rows on each side of the stream column.
So a region is mirrored if the number of `over` hand-offs before it is odd. The mirrored form is the same programs
and data with the rows upside down (framework/gen/emit.Place.flip).
Every hand-off has one color for all its rows, free of the colors of every PE it crosses (the regions' own, other
hand-offs', later the links to the pools); stream PEs know the colors of their hand-offs when they are compiled,
nobody else does. Colors may be given from outside (`colors`), and PEs may have foreign ones (`busy`, a function of
the wafer's coordinates). `paths()` gives every way as a list of PEs; the plan follows every stream from router to
router; the layout text holds the ways as loops, tests/check_wafer.py executes it and compares.
Links: a sparse layer's mid PEs talk to their pool, which is in the region's slot column, next to it or one slot
farther (docs/qsa.md section 5): straight along the cell columns, two colors, free on the whole way. Here the pools
are rows of testers (tests/pool_stub.csl) in the first rows of the pool's slot. The n-gram block's words (layer 1)
come from a tester beside the last slot column.
--kinds: g GDN, s sparse attention, n GDN with the n-gram block before it, f sparse attention with the final mixer
  (layer 39), m the drafting layer (layer 40 of --layers, behind f, last), one letter per region;
--embed: the first region takes the embedding lane (17 words [16 f32 | tag]); with a source the source sends it over
the first hand-off's way, without one (--layers from 0) it comes from outside. --pools: for every s, f and m the slot
of its pool.
Lanes (the x of a final mixer to the head, the embedding into layer 0 and M): their ways belong to the vocabulary
(gen/strip.py), from end to end; this plan draws none of their routes and takes their colors from `colors` (head,
head_m, embed, embed_m; 13 and 16 if not given; region programs never use 13, 16, 17). Only --test-lanes draws lanes,
to testers: in a test chain that ends with f, its head lane beside the last hand-off and one PE farther east; in one
that ends with f and m (both in the last slot column), the head lanes of f and m along their cell rows to a column of
testers east of the grid, and M's embedding lane from a second column of testers east of that one, in the lanes' own
colors. Without a source (layers from 0) or a sink (layers up to 40) the chain has no first or last hand-off.
A slot of pools between two regions above each other (an `over` hand-off with rows in between) does not occur in
plan/slots.json and is not built.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import MEMCPY_COLORS, N_COLORS, Route, csl_route             # noqa: E402
from framework.gen.emit import HERE, Place, RouteMap, runs                                  # noqa: E402
from models.qwen4.gen.region import LANE_COLORS, RegionPlan                                 # noqa: E402

WAFER = (755, 1170)                              # PEs a program can use
SLOTS = ROOT / "models/qwen4/plan/slots.json"


class InLoop(Place):
    """Where the regions of one orientation sit, inside a loop over them: GX, GY are the loop's constants (GY: the row
    of local y = 0). Equal PEs of different regions share an image only if one statement places them."""

    def __init__(self, flip): super().__init__(0, 0, 0, flip)
    def x(self, e): return f"GX + {e}"
    def y(self, e): return f"GY - ({e})" if self.flip else f"GY + {e}"


# layer 40: the drafting layer M
def LAYER_KIND(l):
    return "g" if l == 0 else "n" if l == 1 else "f" if l == 39 else "m" if l == 40 else "s" if l % 4 == 3 else "g"


def mirrored(slots) -> List[bool]:
    """for every slot of the chain: is its region upside down?"""
    out = [False]
    for (xa, ya), (xb, yb) in zip(slots, slots[1:]):
        assert (ya == yb and 1 <= abs(xa - xb) <= 2) or (xa == xb
            and abs(ya - yb) == 1), f"no hand-off from slot {(xa, ya)} to {(xb, yb)}"
        out.append(out[-1] ^ (ya != yb))
    return out


@dataclass
class HandOff:
    a: int                                       # from place a of the chain to place a + 1
    kind: str                                    # 'row' or 'over'
    # stream columns
    xa: int
    xb: int
    rows: List[Tuple[int, int]]                  # per stream PE i: (y of the sender, y of the receiver)
    near: List[int]                              # stream PEs in the order of their distance from the seam
    color: int = -1


@dataclass
class Link:
    k: int                                       # place in the chain
    south: bool
    y: int                                       # row of its end
    rows: Tuple[int, int]                        # the rows between the mid row and the end
    colors: Tuple[int, int] = ()


class WaferPlan:
    """slots: (column, row) of the source, the regions in their order, the sink. kinds: a letter per region. pools:
    {number of the region in the chain, from 1: slot of its pool}. flip: is the source's slot upside down (a chain
    cut out of a longer one). spare: (slot row, number of rows that lie under it). busy: function (x, y) on the wafer
    -> colors that others have there; origin: the wafer's coordinates of the plan's corner (the smallest slot column
    and row). colors: dict(hand=[color per hand-off], link={region: (down, up)}), given from outside; they are
    checked like the ones that are chosen here"""

    def __init__(self, slots, N=128, V=8, ex=0, model="CS3", looped=False, seg=0, flip=False, positions=24, layers=(),
            kinds="", pools=None, spare=None, busy=None, colors=None, embed=False, test_lanes=False, rtr=False):
        kinds = kinds or "g" * (len(slots) - 2)
        pools = {int(k): tuple(p) for k, p in (pools or {}).items()}
        assert len(kinds) == len(slots) - 2 and set(pools) == {k + 1 for k, c in enumerate(kinds) if c in "sfm"}
        assert "f" not in kinds[:-2] and "m" not in kinds[:-1] and ("m" not in kinds
            or kinds[-2:] == "fm") and (not embed or kinds[0] == "g") and (slots[0] is not None or embed)
        assert all(s is not None for s in slots[1:-1]) and (slots[-1] is not None
            or kinds[-1] == "m") and (not test_lanes or (kinds[-1] == "f" and slots[-1] is not None)
            or kinds[-2:] == "fm")
        self.embed, self.test_lanes, self.rtr = embed, test_lanes, rtr
        self.par = dict(slots=[None if s is None else tuple(s) for s in slots], N=N, V=V, ex=ex, model=model,
            looped=looped, seg=seg, flip=flip, positions=positions, layers=list(layers), kinds=kinds, pools=pools,
            spare=list(spare) if spare else None, embed=embed, **(dict(test_lanes=True) if test_lanes else {}),
            **(dict(rtr=True) if rtr else {}))
        self.foreign, self.given = busy or (lambda x, y: ()), colors or {}
        # kinds[k]: of place k
        self.type = {c: RegionPlan(N, V, ex, model, looped, seg, sparse=c in "sfm", ngram=c == "n", final=c in "fm",
            draft=c == "m", rtr=rtr) for c in sorted(set(kinds))}
        self.kinds = " " + kinds + " "
        self.N, self.P, self.region, self.SW = N, positions, next(iter(self.type.values())), N + 1
        every = [*(s for s in slots if s is not None), *pools.values()]
        x0, y0 = min(x for x, _ in every), min(y for _, y in every)
        self.slots = [None if s is None else (s[0] - x0, s[1] - y0) for s in slots]
        self.pools = {k: (x - x0, y - y0) for k, (x, y) in pools.items()}
        here = [s for s in self.slots if s is not None]
        assert len(set(here)) == len(here) and len(slots) >= 3 and not set(here) & set(self.pools.values())
        # top(r): first row of slot row r of the plan
        under, n = spare or (-1, 0)
        wafer = lambda r: self.SW * r + (n if r > under >= 0 else 0)
        self.top = lambda r: wafer(r + y0) - wafer(y0)
        self.origin = (x0 * self.SW, wafer(y0))
        # (flip: that of the first slot there is)
        f0 = int(slots[0] is None)
        fl = [False] * f0 + mirrored([s for s in slots if s is not None]) + [False] * (slots[-1] is None)
        self.at = [None if s is None else Place(s[0] * self.SW, self.top(s[1]), self.SW, f ^ flip)
            for s, f in zip(self.slots, fl)]
        every = [*here, *self.pools.values()]
        self.cols, self.rows = 1 + max(x for x, _ in every), 1 + max(y for _, y in every)
        self.words = [k for k in range(1, len(slots) - 1) if self.kinds[k] == "n"]
        self.width, self.height = self.cols * self.SW + bool(self.words), self.top(self.rows - 1) + self.SW
        assert all(self.slots[k][0] == self.cols - 1
            for k in self.words), "the n-gram block's region is beside the strip"
        self.links = {k: self._link(k) for k in sorted(self.pools)}
        # (none from a missing source, none into a missing sink)
        self.hand = [None if self.slots[k] is None or self.slots[k + 1] is None else self._hand_off(k)
            for k in range(len(slots) - 1)]
        # a test's head lane: the last hand-off's ways with a color of its own, one PE farther
        self.lanes = [self._hand_off(len(slots) - 2)] if test_lanes and kinds[-1] == "f" else []
        self.east = []  # a test's lanes east of the grid: (name, region, color, ways)
        if test_lanes and kinds[-1] == "m":
            self.E1 = self.width
            self.width += 2
            g = lambda n, d: self.given.get(n, d)
            for k in range(1, len(slots) - 1):
                c = self.kinds[k]
                if c not in "fm": continue
                assert self.slots[k][0] == self.cols - 1, "the regions with lanes are in the last slot column"
                xs = self.at[k].xy(self.region.XC, 0)[0]
                ys = [self.at[k].xy(0, y)[1] for y in self.region.cell_y]
                self.east.append(("head" if c == "f" else "head_m", k, g("head" if c == "f" else "head_m", 13),
                    [[(x, y) for x in range(xs, self.E1 + 1)] for y in ys]))
                if c == "m":
                    self.east.append(("embed_m", k, g("embed_m", 16),
                        [[(x, y) for x in range(self.E1 + 1, xs - 1, -1)] for y in ys]))
        self.check = self._color()

    # ---- hand-offs ----
    def _hand_off(self, k) -> HandOff:
        p, (xa, ya), (xb, yb) = self.region, self.slots[k], self.slots[k + 1]
        col = lambda q: self.at[q].xy(p.XC, 0)[0]
        rows = [tuple(self.at[q].xy(0, y)[1] for q in (k, k + 1)) for y in p.cell_y]
        if ya == yb:
            assert all(a == b for a, b in rows)
            return HandOff(k, "row", col(k), col(k + 1), rows, list(range(self.N)))
        return HandOff(k, "over", col(k), col(k + 1), rows,
            sorted(range(self.N), key=lambda i: abs(rows[i][0] - rows[i][1])))

    def _link(self, k) -> Link:
        (x, y), (px, py) = self.slots[k], self.pools[k]
        assert x == px and 1 <= abs(y - py) <= 2, f"the pool of region {k} is in its slot column, at most two slots away"
        # pools of one slot: testers in row after row
        ym, south = self.at[k].xy(0, self.region.YC)[1], py > y
        n = sum(q < k and self.pools[q] == (px, py) and (self.pools[q][1] > self.slots[q][1]) == south
            for q in self.pools)
        ye = self.top(py) + n if south else self.top(py) + self.SW - 1 - n
        return Link(k, south, ye, (ym + 1, ye) if south else (ye + 1, ym))

    @staticmethod
    def out_column(h: HandOff, k: int) -> int:
        """The column over the seam of the k-th nearest row"""
        return h.xa + (k // 2 + 1) * (1 if k % 2 else -1)

    def paths(self, h: HandOff) -> List[List[Tuple[int, int]]]:
        """Per stream PE: the PEs of its way, sender first. A head lane ends one PE east of the hand-off's end"""
        if any(h is q for q in self.lanes): return [w + [(w[-1][0] + 1, w[-1][1])] for w in self._paths(h)]
        return self._paths(h)

    def _paths(self, h: HandOff) -> List[List[Tuple[int, int]]]:
        """Per stream PE: the PEs of its way, sender first"""
        out = [None] * self.N
        line = lambda a, b: range(a, b, 1 if b > a else -1)
        for k, i in enumerate(h.near):
            ya, yb = h.rows[i]
            if h.kind == "row":
                out[i] = [(x, ya) for x in line(h.xa, h.xb)] + [(h.xb, yb)]
                continue
            c = self.out_column(h, k)
            out[i] = [(x, ya) for x in line(h.xa, c)] + [(c, y) for y in line(ya, yb)] + [(x, yb)
                for x in line(c, h.xb)] + [(h.xb, yb)]
        return out

    @staticmethod
    def routes(way) -> Dict[Tuple[int, int], Route]:
        # step: side it arrives on, side it leaves by
        d = {(1, 0): ("WEST", "EAST"), (-1, 0): ("EAST", "WEST"), (0, 1): ("NORTH", "SOUTH"),
            (0, -1): ("SOUTH", "NORTH")}
        side = lambda p, q, e: d[(q[0] - p[0], q[1] - p[1])][e]
        return {p: Route("RAMP" if n == 0 else side(way[n - 1], p, 0),
            ("RAMP" if n == len(way) - 1 else side(p, way[n + 1], 1),)) for n, p in enumerate(way)}

    def _free(self, busy, pes, n, given, who) -> Tuple[int, ...]:
        """n colors that nobody has on any of the PEs; the given ones, if there are any"""
        x0, y0 = self.origin
        no = set(MEMCPY_COLORS).union(LANE_COLORS, *(busy.get(q, ()) for q in pes),
            *(self.foreign(x + x0, y + y0) for x, y in pes))
        free = tuple(c for c in range(N_COLORS) if c not in no)
        if given is None:
            assert len(free) >= n, f"{who}: {n} colors needed, {len(free)} free"
            return free[:n]
        given = (given,) if isinstance(given, int) else tuple(given)
        assert len(given) == n and len(set(given)) == n and set(given) <= set(free), f"{who}: the given colors {given} are not free, free are {free}"
        return given

    def _color(self) -> dict:
        """One color per hand-off, free on every PE it crosses; then every stream is followed to its end"""
        busy: Dict[Tuple[int, int], set] = {}
        own = {c: p.colors() for c, p in self.type.items()}
        for k in range(1, len(self.slots) - 1):
            for (x, y), cs in own[self.kinds[k]].items(): busy[self.at[k].xy(x, y)] = set(cs)
        longest = []
        for h in (h for h in self.hand if h is not None):
            ways = self.paths(h)
            pes = [q for w in ways for q in w]
            assert len(set(pes)) == len(pes), f"hand-off {h.a}: ways cross"
            assert all(0 <= x < self.width and 0 <= y < self.height for x, y in pes)
            free = self._free(busy, pes, 1, self.given.get("hand", {})[h.a] if "hand" in self.given else None,
                f"hand-off {h.a}")
            h.color = free[0]
            m = RouteMap()
            for w in ways:
                for q, r in self.routes(w).items(): m.add(*q, h.color, r, f"hand-off {h.a}")
            for w in ways: assert m.trace(*w[0], h.color) == [w[-1]], f"hand-off {h.a}: {w[0]} does not end at {w[-1]}"
            for q in pes: busy.setdefault(q, set()).add(h.color)
            longest.append(max(len(w) for w in ways) - 1)
        for h in self.lanes:
            ways = self.paths(h)
            pes = [q for w in ways for q in w]
            h.color = self._free(busy, pes, 1, self.given.get("lane"), "head lane")[0]
            m = RouteMap()
            for w in ways:
                for q, r in self.routes(w).items(): m.add(*q, h.color, r, "head lane")
            for w in ways: assert m.trace(*w[0], h.color) == [w[-1]], f"head lane: {w[0]} does not end at {w[-1]}"
            for q in pes: busy.setdefault(q, set()).add(h.color)
        for name, k, c, ways in self.east:
            pes = [q for w in ways for q in w]
            assert not any(c in busy.get(q, ()) for q in pes), f"{name}: color {c} is not free on its way"
            m = RouteMap()
            for w in ways:
                for q, r in self.routes(w).items(): m.add(*q, c, r, name)
            for w in ways: assert m.trace(*w[0], c) == [w[-1]], f"{name}: {w[0]} does not end at {w[-1]}"
            for q in pes: busy.setdefault(q, set()).add(c)
        for l in self.links.values():
            pes = [(self.at[l.k].xy(x, 0)[0], y) for x in self.region.cell_x
                for y in range(min(l.rows[0] - 1, l.y), max(l.rows[1], l.y) + 1)]
            l.colors = self._free(busy, pes, 2, self.given.get("link", {}).get(l.k), f"link of region {l.k}")
            for q in pes: busy.setdefault(q, set()).update(l.colors)
        return dict(hand=[(h.kind, h.color, n) for h, n in zip([h for h in self.hand if h is not None], longest)],
            links=[(l.k, "south" if l.south else "north", *l.colors, l.rows[1] - l.rows[0])
            for l in self.links.values()], max_colors=max(map(len, busy.values())), of=N_COLORS - len(MEMCPY_COLORS))

    # ---- layout ----
    def hand_ins_outs(self, k) -> dict:
        """the `ho` of the stream PEs of region k (csl/stream.csl): hand-offs in and out, the lanes' colors"""
        c, a, b = self.kinds[k], self.hand[k - 1], self.hand[k]
        g = lambda n, d: self.given.get(n, d)
        if c == "m":
            return dict(recv=True, c_embed=g("embed_m", 16), c_ring=a.color, send=False, c_out=0,
                c_head=g("head_m", 13))
        ho = dict(recv=True, c_embed=a.color if a else g("embed", 16)) if k == 1 and self.embed else dict(recv=True,
            c_in=a.color)
        ho.update(send=b is not None, c_out=b.color if b else 0)
        if c == "f": ho["c_head"] = self.lanes[0].color if self.lanes else g("head", 13)
        return ho

    def hand_text(self, h: HandOff, name="hand-off") -> List[str]:
        put = lambda x, y, rx, tx: f"@set_color_config({x}, {y}, @get_color({h.color}), {csl_route(Route(rx, (tx,)))});"
        # a head lane goes one PE farther
        end = (lambda x, y,
            rx: f"{put(x, y, rx, 'EAST')} {put(f'{x} + 1', y, 'WEST', 'RAMP')}") if name != "hand-off" else (lambda x,
            y, rx: put(x, y, rx, "RAMP"))
        o = [f"  // {name} {h.a} -> {h.a + 1} ({h.kind}), color {h.color}"]
        if h.kind == "row":
            e = h.xb > h.xa
            rx, tx = ("WEST", "EAST") if e else ("EAST", "WEST")
            a, b = (h.xa + 1, h.xb) if e else (h.xb + 1, h.xa)
            return o + [f"  for (@range(u16, {y0}, {y1}, 1)) |y| {{ {put(h.xa, 'y', 'RAMP', tx)} {end(h.xb, 'y', rx)} for (@range(u16, {a}, {b}, 1)) |x| {{ {put('x', 'y', rx, tx)} }} }}"
                for y0, y1 in runs([y for y, _ in h.rows])]
        down = h.rows[0][1] > h.rows[0][0]
        v_in, v_out = ("NORTH", "SOUTH") if down else ("SOUTH", "NORTH")
        # ways west and east of the stream column, the nearest rows first; runs of rows two apart (the mid row is not a
        # cell row)
        for s in (0, 1):
            out, back = ("WEST", "EAST") if s == 0 else ("EAST", "WEST")
            part = []
            for k in range(s, self.N, 2):
                q = (k, *h.rows[h.near[k]])
                if part and len(part[-1]) and abs(q[1] - part[-1][-1][1]) == 2: part[-1].append(q)
                else: part.append([q])
            for g in part:
                k0, ya, yb = g[0]
                sg = 1 if len(g) > 1 and g[1][1] > ya else -1
                c0 = self.out_column(h, k0)
                lin = lambda b, t: f"{b} + {t}" if t[0] != "-" else f"{b} - {t[1:]}"
                o.append(f"  for (@range(u16, {len(g)})) |m| {{ const ya = {lin(ya, '2 * m' if sg > 0 else '-2 * m')}; const yb = {lin(yb, '-2 * m' if sg > 0 else '2 * m')}; const c = {lin(c0, 'm' if s else '-m')};")
                lo, hi = ("c + 1", str(h.xa)) if s == 0 else (str(h.xa + 1), "c")
                for y, rx0, tx0, rxm, txm in (("ya", "RAMP", out, back, out), ("yb", out, "RAMP", out, back)):
                    o.append(f"    {end(h.xa, y, rx0) if tx0 == 'RAMP' else put(h.xa, y, rx0, tx0)} for (@range(u16, {lo}, {hi}, 1)) |x| {{ {put('x', y, rxm, txm)} }}")
                o += [f"    {put('c', 'ya', back, v_out)} {put('c', 'yb', v_in, back)}",
                    f"    for (@range(u16, {'ya + 1, yb' if down else 'yb + 1, ya'}, 1)) |y| {{ {put('c', 'y', v_in, v_out)} }}",
                    "  }"]
        return o

    def layout(self, csl_dir: str) -> str:
        p, n = self.region, len(self.slots)
        stub = f"\"{csl_dir}/../tests/pool_stub.csl\""
        idle = f"\"{csl_dir}/idle.csl\""
        feed = f"\"{csl_dir}/../tests/chain_feed.csl\""
        o = [f"// GENERATED by models/qwen4/gen/wafer.py: {self.par}. Do not edit.",
            *(l for q in self.type.values() for l in q.header())]
        # the links' colors, down and up, region by region in the loops below, per kind
        for c in sorted(q for q in self.type if q in "sfm"):
            for f in (0, 1):
                ks = [k for k in self.links if self.at[k].flip == bool(f) and self.kinds[k] == c]
                if ks:
                    o += [f"const {link_name(c, n, f)} = [{len(ks)}]u16{{ "
                        + ", ".join(str(self.links[k].colors[i]) for k in ks) + " };" for i, n in enumerate("DU")]
        o += p.frame(self.width, self.height)
        o.append("  // the regions: the stream PEs one region after the other (their hand-offs differ), everything else by kind and orientation")
        for k in range(1, n - 1):
            ho = self.hand_ins_outs(k)
            o += self.type[self.kinds[k]].tiles(csl_dir, self.at[k], ho, "stream")
        for c, flip in ((c, f) for c in self.type for f in (False, True)):
            ks = [k for k in range(1, n - 1) if self.at[k].flip == flip and self.kinds[k] == c]  # (kind m: one region)
            if not ks: continue
            arr = lambda v: f"[{len(v)}]u16{{ " + ", ".join(map(str, v)) + " }"
            g = [self.at[k].xy(0, 0) for k in ks]
            o += [f"  // regions {', '.join(map(str, ks))}{', mirrored' if flip else ''}",
                f"  for (@range(u16, {len(ks)})) |n| {{",
                f"    const GXS = {arr([x for x, _ in g])}; const GYS = {arr([y for _, y in g])}; const GX = GXS[n]; const GY = GYS[n];",
                *self.type[c].tiles(csl_dir, InLoop(flip), part="rest",
                link=(f"{link_name(c, 'D', int(flip))}[n]", f"{link_name(c, 'U', int(flip))}[n]") if c in "sfm"
                else None), "  }"]
        o.append("  // source, sink and PEs without work")
        used = {self.slots[k]: k for k in range(n) if self.slots[k] is not None}
        ends = {(self.pools[k][0], l.y): l for k, l in self.links.items()}
        assert len(ends) == len(self.links), "two links end in one row"
        for sx in range(self.cols):
            for sy in range(self.rows):
                k = used.get((sx, sy))
                x0, y0 = sx * self.SW, self.top(sy)
                if k is not None and 0 < k < n - 1: continue
                lane = k == n - 1 and bool(self.lanes)  # the sink's column of head testers is XC + 1
                xs = [(x0, x0 + self.SW)] if k is None else [(x0, x0 + p.XC), (x0 + p.XC + 1 + lane, x0 + self.SW)]
                rows = runs([y for y in range(y0, y0 + self.SW) if (sx, y) not in ends])
                o += [f"  for (@range(u16, {c}, {d}, 1)) |y| {{ for (@range(u16, {a}, {b}, 1)) |x| {{ @set_tile_code(x, y, {idle}, .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}"
                    for a, b in xs for c, d in rows]
                for y, l in ((y, l) for (x, y), l in ends.items() if x == sx and y0 <= y < y0 + self.SW):
                    a = "NORTH" if l.south else "SOUTH"
                    d, u = l.colors
                    xc = x0 + p.XC
                    o.append(f"  @set_tile_code({xc}, {y}, {idle}, .{{ .memcpy_params = memcpy.get_params({xc}) }});")
                    o += [f"  for (@range(u16, {x0 + xa}, {x0 + xb}, 1)) |x| {{ @set_tile_code(x, {y}, {stub}, .{{ .memcpy_params = memcpy.get_params(x), .down = {d}, .up = {u}, .P = {self.P} }}); "
                        f"@set_color_config(x, {y}, @get_color({d}), {csl_route(Route(a, ('RAMP',)))}); @set_color_config(x, {y}, @get_color({u}), {csl_route(Route('RAMP', (a,)))}); }}"
                        for xa, xb in runs(p.cell_x)]
                if k is None: continue
                src, c = k == 0, self.hand[0 if k == 0 else -1].color
                x = x0 + p.XC
                ys = runs([self.at[k].xy(0, y)[1] for y in p.cell_y])
                o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x}, y, {feed}, .{{ .memcpy_params = memcpy.get_params({x}), .src = {'true' if src else 'false'}, .c = {c}, .P = {self.P}, .L = {17 if src and self.embed else 65} }}); }}"
                    for a, b in ys]
                o.append(f"  @set_tile_code({x}, {y0 + p.YC}, {idle}, .{{ .memcpy_params = memcpy.get_params({x}) }});")
                if lane:
                    o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x + 1}, y, {feed}, .{{ .memcpy_params = memcpy.get_params({x + 1}), .src = false, .c = {self.lanes[0].color}, .P = {self.P}, .L = 8 }}); }}"
                        for a, b in ys]
                    o.append(f"  @set_tile_code({x + 1}, {y0 + p.YC}, {idle}, .{{ .memcpy_params = memcpy.get_params({x + 1}) }});")
        gap = [y for y in range(self.height) if not any(self.top(r) <= y < self.top(r) + self.SW
            for r in range(self.rows))]
        o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ for (@range(u16, 0, {self.cols * self.SW}, 1)) |x| {{ @set_tile_code(x, y, {idle}, .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}"
            for a, b in runs(gap)]
        if self.words:
            x = self.width - 1
            q = {self.at[k].xy(0, p.YC)[1]: self.type["n"].ng_c for k in self.words}
            o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x}, y, {idle}, .{{ .memcpy_params = memcpy.get_params({x}) }}); }}"
                for a, b in runs([y for y in range(self.height) if y not in q])]
            for y, c in q.items():
                o += [f"  @set_tile_code({x}, {y}, {feed}, .{{ .memcpy_params = memcpy.get_params({x}), .src = true, .c = {c}, .P = {self.P}, .L = {self.N} }});",
                    f"  @set_color_config({x}, {y}, @get_color({c}), {csl_route(Route('RAMP', ('WEST',)))});"]
        for h in self.hand:
            if h is not None: o += self.hand_text(h)
        for h in self.lanes: o += self.hand_text(h, "head lane")
        if self.east:
            E1, E2 = self.E1, self.E1 + 1
            ends = {}
            for name, k, c, ways in self.east:
                ys = [w[0][1] for w in ways]
                src = name.startswith("embed")
                x = E2 if src else E1
                for y in ys:
                    ends[(x,
                        y)] = f"{feed}, .{{ .memcpy_params = memcpy.get_params({x}), .src = {'true' if src else 'false'}, .c = {c}, .P = {2 * self.P if src else self.P}, .L = {17 if src else 8}, .Z = true }}"
            o.append("  // the testers of the lanes east of the grid")
            for x in (E1, E2):
                o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x}, y, {idle}, .{{ .memcpy_params = memcpy.get_params({x}) }}); }}"
                    for a, b in runs([y for y in range(self.height) if (x, y) not in ends])]
                # one statement per run of rows: one image for all of them
                for t in sorted({t for (xx, _), t in ends.items() if xx == x}):
                    o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x}, y, {t}); }}"
                        for a, b in runs([y for (xx, y), u in sorted(ends.items()) if xx == x and u == t])]
            for name, k, c, ways in self.east:
                put = lambda x, y, rx, tx: f"@set_color_config({x}, {y}, @get_color({c}), {csl_route(Route(rx, (tx,)))});"
                ys = [w[0][1] for w in ways]
                xa, xb = ways[0][0][0], ways[0][-1][0]
                rx, tx = ("WEST", "EAST") if xb > xa else ("EAST", "WEST")
                lo, hi = min(xa, xb) + 1, max(xa, xb)
                o.append(f"  // east lane {name} of region {k}, color {c}")
                o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {put(xa, 'y', 'RAMP', tx)} {put(xb, 'y', rx, 'RAMP')} for (@range(u16, {lo}, {hi}, 1)) |x| {{ {put('x', 'y', rx, tx)} }} }}"
                    for a, b in runs(ys)]
        for l in self.links.values():
            o += [f"  // link of region {l.k}"] + self.type[self.kinds[l.k]].link_text(self.at[l.k], l.south, l.colors,
                l.rows)
        # (M's stream PEs export their ring)
        return "\n".join(o + p.tail((("hs", "[*]u32"), ("ctl", "[*]u32"), ("tm", "[*]u32"),
            *((("lk", "[*]u32"),) if self.links else ()), *((("mring", "[*]f32"),) if "m" in self.type else ()),
            *((("rtw", "[*]u32"),) if self.rtr else ())))) + "\n"

    def to_json(self):
        return dict(self.par, colors=dict(hand=[None if h is None else h.color for h in self.hand],
            **{k: v for k, v in self.given.items() if k in LANES},
            **(dict(lane=self.lanes[0].color) if self.lanes else {}),
            link={k: l.colors for k, l in self.links.items()}), origin=self.origin, size=[self.width, self.height],
            check=self.check)


LANES = ("head", "head_m", "embed", "embed_m")          # colors of the lanes, given from outside (the vocabulary's)


# (kind s: the names of the first layouts)
def link_name(kind, d, flip): return f"{'' if kind == 's' else kind}L{d}{flip}"


def plan_from_json(d) -> WaferPlan:
    c = d.get("colors")
    c = c and dict(hand=c["hand"], link={int(k): tuple(v) for k, v in c["link"].items()},
        **{k: c[k] for k in ("lane", *LANES) if k in c})
    return WaferPlan(**{k: d[k] for k in ("slots", "N", "V", "ex", "model", "looped", "seg", "flip", "positions",
        "layers", "kinds", "pools")}, spare=d.get("spare"), colors=c, embed=d.get("embed", False),
        test_lanes=d.get("test_lanes", False), rtr=d.get("rtr", False))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--layers", type=int, nargs="+", help="consecutive layers of plan/slots.json")
    a.add_argument("--slots", nargs="+", help="column,row of the source, the regions and the sink")
    a.add_argument("--spare", type=int, nargs=2,
        help="slot row and number of the rows under it (layers of the floorplan: 3 9)")
    a.add_argument("--rtr", action="store_true",
        help="the cells set their own lines' routes at run time (gen/region.py rtr)")
    a.add_argument("--embed", action="store_true", help="the first region takes the embedding lane")
    a.add_argument("--test-lanes", action="store_true", help="a test chain ending with f: its head lane to a tester")
    a.add_argument("--source", help="column,row: a source tester in front of layer 0 (--layers from 0; a test)")
    a.add_argument("--kinds", default="")
    a.add_argument("--pools", nargs="*", default=[])
    a.add_argument("--N", type=int, default=128)
    a.add_argument("--V", type=int, default=8)
    a.add_argument("--ex", type=int, default=0)
    a.add_argument("--seg", type=int, default=0)
    a.add_argument("--positions", type=int, default=24)
    a.add_argument("--model", default="CS3", choices=["SIM", "CS3"])
    a.add_argument("--looped", action="store_true")
    a.add_argument("--out", required=True)
    a.add_argument("--compile", action="store_true")
    a.add_argument("--channels", type=int, default=1)
    a = a.parse_args()
    flip, kinds, pools = False, a.kinds, {k + 1: tuple(int(v) for v in x.split(","))
        for k, x in zip([i for i, c in enumerate(a.kinds) if c in "sfm"], a.pools)}
    if a.layers:
        F = json.loads(SLOTS.read_text())
        s = [tuple(x) for x in F["slots"]]
        kinds = "".join(LAYER_KIND(l) for l in a.layers)
        pools = {k + 1: F["pools"][str(l)] for k, l in enumerate(a.layers) if LAYER_KIND(l) in "sfm"}
        l0, l1 = a.layers[0], a.layers[-1]
        assert a.layers == list(range(l0, l1 + 1)) and l0 >= 0 and l1 <= 40
        # (layer 40 = M: no sink; layer 0: no source)
        slots, flip = [s[l] if 0 <= l < len(s) else None for l in range(l0 - 1, l1 + 2)], mirrored(s)[max(l0 - 1, 0)]
        a.embed = a.embed or l0 == 0
        # a test: the source sends layer 0 its embedding messages over a hand-off's way; layer 0 keeps its orientation
        if a.source:
            assert l0 == 0
            slots[0] = tuple(int(v) for v in a.source.split(","))
            flip = mirrored(s)[0] ^ (slots[0][1] != s[0][1])
    else: slots = [tuple(int(v) for v in x.split(",")) for x in a.slots]
    w = WaferPlan(slots, a.N, a.V, a.ex, a.model, a.looped, a.seg, flip, a.positions, a.layers or (), kinds, pools,
        a.spare or ((3, 9) if a.layers and a.N == 128 else None), embed=a.embed, test_lanes=a.test_lanes, rtr=a.rtr)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(w.layout(os.path.relpath(ROOT / "models/qwen4/csl", d)))
    (d / "plan.json").write_text(json.dumps(w.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, regions=len(slots) - 2, size=[w.width, w.height],
        mirrored=[None if p is None else int(p.flip) for p in w.at], **w.check)))
    if a.compile:
        assert 2 * a.channels <= w.height
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3",
            f"--fabric-dims={w.width + 7},{w.height + 2}", "--fabric-offsets=4,1", "--memcpy",
            f"--channels={a.channels}", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
