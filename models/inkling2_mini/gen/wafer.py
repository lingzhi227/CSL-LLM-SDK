#!/usr/bin/env python3
"""The whole model on the wafer: regions, their pools, hand-offs, junction, vocabulary strip (docs/design.md section 2: the floorplan).

    python3 -m models.inkling2_mini.gen.wafer --strip --out hw/inkling2_mini       production (models/inkling2_mini/program.json): 14 regions of 288 x 144 cells, all 24 layers, and the vocabulary strip
    python3 -m models.inkling2_mini.gen.wafer --out hw/inkling2_mini-layers        the 14 regions alone: the host gives the embeddings and makes the logits (tests/run_layers.py)
    python3 -m models.inkling2_mini.gen.wafer --small --W 36 --H 8 --out build/w   six small regions with the same kinds of hand-offs

Regions lie turned: local y (stream line, cell rows) along the wafer's x, local x along its y. A *spot* says where: the band of rows, the wafer x of local y = 0, and whether local y runs east (`right`: the ring lies to the right) or west.

Hand-offs: PE n of the stream line (local y, the root PE among them) sends to PE n of the next one, routers only. Its way: along the wafer's y to a row of its own, along x, along y to the target.
  same x                   straight on
  mirrored regions         the ways lie in each other: the PE that has the shortest way takes the row next to the stream line, the others follow, all below it or all above it (in turn above and below would be shorter by 100 hops, but
                           every other way that a PE passes on multiplies the number of different images, and with them the time of a program load)
  moved to the side        the PE that is foremost in the direction of the move turns first
One color for all ways of a hand-off, free on every PE they cross. `Way` keeps corner points; text and check are both made from them.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.gen.place import Either, Lay                                            # noqa: E402
from framework.gen.collectives import MEMCPY_COLORS, N_COLORS, PEResources, Region, Route, csl_route, csl_struct      # noqa: E402
from models.inkling2_mini.gen.region import DIR, FG, PASSES, RegionPlan, compile_args        # noqa: E402
from models.inkling2_mini.gen.vocab import NI, Line, Vocab                         # noqa: E402
from models.inkling2_mini.vit import gen as vit, shape as shapes                                        # noqa: E402

CAP = 8                                          # bundles of the host's source and sink

sign = lambda v: (v > 0) - (v < 0)
WAFER = (755, 1170)                              # PEs a program can use
ENCODER = ("INKLING", 0, 294)                    # the image encoder, in the largest free rectangle (0 .. 52, 294 .. 879)


@dataclass(frozen=True)
class Kind:
    """blocks of a region; gates: looped layers; fmt: of the expert weights; full: per attention block, whether it attends to everything; old: its old pool (gen/pool.py: lines, slots per page and pass, slots of a chunk, bits)"""
    blocks: str
    gates: bool = False
    fmt: int = 4
    full: Tuple[bool, ...] = ()
    old: tuple = ()


@dataclass(frozen=True)
class Spot:
    kind: str
    x: int                                       # wafer x of local y = 0
    band: int
    right: bool                                  # local y runs east


KINDS = dict(plain=Kind("amam", full=(False, False)), full=Kind("amam", full=(False, True), old=(53, 1024, 64, 8)), loop=Kind("amam", gates=True, full=(False, False)), loopf=Kind("amam", gates=True, full=(False, True), old=(162, 336, 64, 8)),
             m8=Kind("am", fmt=8, full=(False,)), m8f=Kind("am", fmt=8, full=(True,), old=(53, 1024, 64, 8)))
SPOTS = [Spot("plain", 539, 2, True), Spot("plain", 539, 0, True), Spot("full", 214, 0, False),
         Spot("loop", 376, 0, False), Spot("loop", 377, 0, True), Spot("loopf", 377, 1, True), Spot("loop", 377, 2, True), Spot("loop", 376, 2, False), Spot("loopf", 376, 1, False),
         Spot("plain", 214, 2, False), Spot("m8", 161, 3, False), Spot("m8", 162, 3, True), Spot("m8", 485, 3, False), Spot("m8f", 486, 3, True)]
LOOP, GAPS = (3, 8), (1, 4, 2, 6, 1)             # first and last looped region;  free rows above the first band, between the bands, below the last one


@dataclass
class Way:
    """One hand-off: corner points of all its ways, [n][corners][x, y]; consecutive corners differ in one coordinate"""
    name: str
    corners: List[List[Tuple[int, int]]]
    color: int = -1

    @staticmethod
    def _step(a, b): return (sign(b[0] - a[0]), sign(b[1] - a[1]))

    def pes(self, n) -> List[Tuple[int, int]]:
        c, o = self.corners[n], [self.corners[n][0]]
        for a, b in zip(c, c[1:]):
            dx, dy = self._step(a, b)
            while o[-1] != b: o.append((o[-1][0] + dx, o[-1][1] + dy))
        return o

    def check(self):
        seen = set()
        for n in range(len(self.corners)):
            p = self.pes(n)
            assert len(set(p)) == len(p) and not seen & set(p), f"{self.name}: the ways of two PEs meet"
            seen |= set(p)
        self.hops = max(len(self.pes(n)) - 1 for n in range(len(self.corners)))
        return seen

    def text(self, first=True, last=True) -> List[str]:
        """routes as loops over the PEs whose ways have the same shape; first, last: the senders' and the receivers' own routes as well"""
        names = {(1, 0): ("EAST", "WEST"), (-1, 0): ("WEST", "EAST"), (0, 1): ("SOUTH", "NORTH"), (0, -1): ("NORTH", "SOUTH")}          # step: side it leaves by, side it arrives on
        put = lambda x, y, rx, tx: f"@set_color_config({x}, {y}, @get_color({self.color}), {csl_route(Route(rx, (tx,)))});"
        groups: Dict[tuple, list] = {}
        for c in self.corners:
            c = [p for i, p in enumerate(c) if i == 0 or p != c[i - 1]]
            groups.setdefault(tuple(self._step(a, b) for a, b in zip(c, c[1:])), []).append(c)
        o = [f"  // hand-off {self.name}, color {self.color}, {self.hops} hops at most"]
        for steps, cs in groups.items():
            k = len(steps) + 1
            arr = lambda i, j: f"[{len(cs)}]u16{{ " + ", ".join(str(c[i][j]) for c in cs) + " }"
            o.append("  {")
            o.append("    " + " ".join(f"const X{i} = {arr(i, 0)}; const Y{i} = {arr(i, 1)};" for i in range(k)))
            o.append(f"    for (@range(u16, {len(cs)})) |n| {{")
            if first: o.append("      " + put("X0[n]", "Y0[n]", "RAMP", names[steps[0]][0]))
            for i, s in enumerate(steps):
                out, back = names[s]
                rng = (f"X{i}[n] + 1, X{i + 1}[n]" if s[0] > 0 else f"X{i + 1}[n] + 1, X{i}[n]") if s[0] else (f"Y{i}[n] + 1, Y{i + 1}[n]" if s[1] > 0 else f"Y{i + 1}[n] + 1, Y{i}[n]")
                o.append(f"      for (@range(u16, {rng}, 1)) |t| {{ " + (put("t", f"Y{i}[n]", back, out) if s[0] else put(f"X{i}[n]", "t", back, out)) + " }")
                if last or i + 1 < len(steps): o.append("      " + put(f"X{i + 1}[n]", f"Y{i + 1}[n]", back, names[steps[i + 1]][0] if i + 1 < len(steps) else "RAMP"))
            o += ["    }", "  }"]
        return o


class WaferPlan:
    def __init__(self, W=288, H=144, spots=SPOTS, kinds=KINDS, loop=LOOP, gaps=GAPS, size=WAFER, model="CS3", experts=128, ring=(16, 17, 1024), strip=(), encoder=()):
        """encoder: (its shape's name in vit/shape.py, first column, first row) of the image encoder, or nothing
        strip: (first column, tokens per row, lookup (Vocab.look), image slots per row) of the vocabulary strip; empty: the host gives and takes the bundles (csl/endpoint.csl)"""
        self.W, self.H, self.spots, self.kinds, self.loop, self.gaps, self.model, self.experts, self.ring, self.strip = W, H, list(spots), dict(kinds), tuple(loop), tuple(gaps), model, experts, tuple(ring), tuple(strip)
        self.width, self.height = size
        self.type: Dict[str, RegionPlan] = {n: RegionPlan(W, H, k.blocks, gates=k.gates, model=model, looped=True, experts=experts, fmt=k.fmt, kf=1 / FG if model == "CS3" else 1.0, ring=self.ring, full=k.full, old=k.old if self.ring else ())
                                            for n, k in self.kinds.items() if any(s.kind == n for s in self.spots)}
        self.plans = [self.type[s.kind] for s in self.spots]
        p = self.p0 = self.plans[0]
        self.RW, self.RH, self.XC, self.YC = p.RW, p.RH, p.XC, p.YC
        self.bands = len(gaps) - 1
        self.Y = [sum(gaps[:b + 1]) + b * self.RW for b in range(self.bands)]
        assert self.Y[-1] + self.RW + gaps[-1] == self.height, (self.Y, self.height)
        self.lays = [Lay(s.x, self.Y[s.band], (0, 1), (1 if s.right else -1, 0)) for s in self.spots]
        self.yj = self.Y[self.spots[loop[0]].band] + self.RW + 1                 # the junction's row: the second one below the loop's first region
        self._cover()
        self.ways = self._ways()
        self._color()
        self.vocab = self._vocab() if self.strip else None
        self.place = tuple(encoder)
        self.encoder = self._encoder(*encoder) if encoder else None

    def _key(self, r):
        """regions that differ in nothing but the pools share cells and mid lines"""
        k = self.kinds[self.spots[r].kind]
        return k.blocks, k.gates, k.fmt

    # ---- areas ----
    def lines(self, r) -> int:
        """local rows of region r: cells, mid line, band, ring, old pool"""
        return self.plans[r].TH

    def _cover(self):
        """who has which PE: region + 1, 100 the junction"""
        o = self.owner = [bytearray(self.width) for _ in range(self.height)]          # [y][x]

        def take(x, y, w, h, v):
            assert 0 <= x and x + w <= self.width and 0 <= y and y + h <= self.height and not any(any(q[x:x + w]) for q in o[y:y + h]), f"area {v}: {(x, y, w, h)} is outside or taken"
            for q in o[y:y + h]: q[x:x + w] = bytes([v]) * w
        for r, at in enumerate(self.lays):
            take(*at.rect(0, 0, self.RW, self.lines(r)), r + 1)
        x, _, w, _ = self.lays[self.loop[0]].rect(self.XC, 0, 1, self.RH)
        take(x, self.yj, w, 1, 100)
        # where bundles come from and go to: the second row below region 0 (the fourth, if the junction is there), the second one above the last region
        self.ye, self.yx = self.Y[self.spots[0].band] + self.RW + 1, self.Y[self.spots[-1].band] - 2
        if self.ye == self.yj: self.ye += 2
        for r, y, v in ((0, self.ye, 101), (len(self.spots) - 1, self.yx, 102)):
            x, _, w, _ = self.lays[r].rect(self.XC, 0, 1, self.RH)
            take(x, y, w, 1, v)
        self.take = take

    # ---- hand-offs ----
    def line(self, r) -> List[Tuple[int, int]]: return [self.lays[r].pe(self.XC, n) for n in range(self.RH)]

    def way(self, name, a, b, row=None, up=False) -> Way:
        """a, b: the PEs of both ends, by n. row: the first of the rows that ways moved to the side turn in (they go on from there in the direction of b). up: the ways between mirrored regions lie above the stream lines"""
        n, xa, xb, ya, yb = len(a), [p[0] for p in a], [p[0] for p in b], a[0][1], b[0][1]
        if xa == xb: return Way(name, [[p, q] for p, q in zip(a, b)])
        if xa[0] + xb[0] == xa[-1] + xb[-1]:                                     # mirrored
            assert ya == yb
            rank = {i: k for k, i in enumerate(sorted(range(n), key=lambda i: abs(xa[i] - xb[i])))}
            lv = [ya - 1 - rank[i] if up else ya + 1 + rank[i] for i in range(n)]
        else:
            assert xa[0] - xb[0] == xa[-1] - xb[-1] and ya != yb
            dx, dy = sign(xb[0] - xa[0]), sign(yb - ya)
            rank = {i: k for k, i in enumerate(sorted(range(n), key=lambda i: -dx * xa[i]))}
            first = ya + dy if row is None else row
            lv = [first + dy * rank[i] for i in range(n)]
            assert all(min(ya, yb) < v < max(ya, yb) for v in lv), f"{name}: no room for the rows"
        return Way(name, [[p, (p[0], v), (q[0], v), q] for p, q, v in zip(a, b, lv)])

    def _ways(self) -> Dict[str, Way]:
        f, l = self.loop
        o = {}
        self.junction = [(x, self.yj) for x, _ in self.line(f)]
        for r in range(len(self.spots) - 1):
            a, b = self.line(r), self.line(r + 1)
            if r + 1 == f: o["new"] = self.way("new", a, self.junction)
            else: o[f"h{r}"] = self.way(f"h{r}", a, b, row=self.Y[self.spots[r + 1].band] - 1, up=r < f)          # (above: the loop's own ways lie below)
        self.entry, self.exit = [(x, self.ye) for x, _ in self.line(0)], [(x, self.yx) for x, _ in self.line(-1)]
        o["entry"], o["exit"] = self.way("entry", self.entry, self.line(0)), self.way("exit", self.line(-1), self.exit)
        o["back"], o["in"] = self.way("back", self.line(l), self.junction), self.way("in", self.junction, self.line(f))
        return o

    def region_busy(self, r) -> Dict[Tuple[int, int], set]:
        """PE -> colors that the region itself routes there (local coordinates)"""
        p = self.plans[r]
        if not hasattr(p, "_busy"):
            u: Dict[Tuple[int, int], set] = {}
            take = lambda x, y, cs: u.setdefault((x, y), set()).update(cs)
            for l in p.lines.values():
                for (x, y), c, _ in l.routes(): take(x, y, (c,))
            for j, x in enumerate(p.cell_x):
                if p.side(j): take(x, p.YC, (p.ga[p.side(j)[0]],))
                if p.links:
                    for y in range(p.YC, p.RH + 1): take(x, y, p.links)
            take(p.XC, p.YC, p.ga)
            if p.pool:
                for (x, y), cs in p.pool.map.at.items():
                    for g in p.pool.gx: take(g + x, y, cs)
            p._busy = u
        return p._busy

    def _color(self):
        """One color per hand-off, free on every PE it crosses"""
        taken: Dict[Tuple[int, int], set] = {}
        inv = []
        for at in self.lays:
            d = at.v[0]
            inv.append(lambda x, y, at=at, d=d: (y - at.y0, (x - at.x0) * d))
        for w in sorted(self.ways.values(), key=lambda w: w.name not in ("back", "in", "new")):
            pes = w.check()
            no = set(MEMCPY_COLORS)
            for x, y in pes:
                no |= taken.get((x, y), set())
                r = self.owner[y][x] - 1
                if 0 <= r < 99: no |= self.region_busy(r).get(inv[r](x, y), set())
            free = [c for c in range(N_COLORS) if c not in no]
            assert free, f"hand-off {w.name}: no free color"
            w.color = free[0]
            for q in pes: taken.setdefault(q, set()).add(w.color)
        self.taken = taken

    def ho(self, r) -> dict:
        """the colors of region r's hand-offs (csl/handoff.csl)"""
        f, l = self.loop
        n = len(self.spots)
        c = lambda k: self.ways[k].color
        return dict(recv=True, c_in=c("entry") if r == 0 else c("in") if r == f else c(f"h{r - 1}"), send=True, c_out=c("new") if r == f - 1 else c("back") if r == l else c("exit") if r == n - 1 else c(f"h{r}"),
                    alt=r == l, c_alt=c(f"h{l}") if r == l else 0)

    def _vocab(self) -> Vocab:
        """The vocabulary strip at the right edge, its entry line below the first region, its exit line above the last one; the streams' ways lie in free rows"""
        x0, nt, look, ni = self.strip
        line = lambda pes, way: Line(pes[0][0], 1 if pes[-1][0] > pes[0][0] else -1, pes[0][1], "NORTH" if self.ways[way].corners[0][1 if way == "entry" else 0][1] < pes[0][1] else "SOUTH", self.ways[way].color)
        hold = [(k, (w.color,), [Region(x, y, 1, 1) for n in range(self.RH) for x, y in w.pes(n) if y in (self.ye, self.ye + 1, self.yx)]) for k, w in self.ways.items() if k not in ("entry", "exit")]
        v = Vocab(self.H, x0, self.height, self.ye + 1, nt, line(self.entry, "entry"), line(self.exit, "exit"), tuple(look), hold=[h for h in hold if h[2]], model=self.model, ni=ni)
        self.take(x0, 0, v.width, self.height, 103)
        for x, y in v.busy(): assert self.owner[y][x] in (0, 101, 102), f"the vocabulary's streams cross {(x, y)}"
        return v

    def _encoder(self, name, x0, y0):
        """The image encoder's region (docs/encoder.md): it touches nothing of the language model, no way may cross it"""
        r = vit.Region(getattr(shapes, name), x0, y0)
        w, h = r.s.W + 1, r.s.rows
        self.take(x0, y0, w, h, 104)
        busy = {q for v in self.ways.values() for n in range(self.RH) for q in v.pes(n)} | set(self.vocab.busy() if self.vocab else ())
        crossed = [(x, y) for x, y in busy if x0 <= x < x0 + w and y0 <= y < y0 + h]
        assert not crossed, f"ways cross the image encoder, at {crossed[:3]}"
        return r

    # ---- layout ----
    def layout(self, csl_dir: str, ways=True) -> str:
        """ways False: without the hand-offs' routes (for framework/tools/mini_link.py, which cannot read their loops and does not need them)"""
        p = self.p0
        o = [f"// GENERATED by {DIR}/gen/wafer.py: {len(self.spots)} regions, W {self.W} H {self.H}. Do not edit.", *self._header(), *p.frame(self.width, self.height)]
        o.append("  // ---------------- regions: stream lines one by one (their hand-offs differ), everything else by kind")
        for r, q in enumerate(self.plans): o += [f"  // region {r}: {self.spots[r]}", *q.edge(csl_dir, self.lays[r], self.ho(r))]
        arr = lambda v, t="u16": f"[{len(v)}]{t}{{ " + ", ".join(str(i).lower() if isinstance(i, bool) else str(i) for i in v) + " }"
        loop = lambda rs: f"    const GXS = {arr([self.spots[r].x for r in rs])}; const GYS = {arr([self.lays[r].y0 for r in rs])}; const GX = GXS[n]; const GY = GYS[n];"
        east, west = Lay(0, 0, (0, 1), (1, 0), "GX", "GY"), Lay(0, 0, (0, 1), (-1, 0), "GX", "GY")
        routes = []
        groups = lambda key: {k: [r for r in range(len(self.spots)) if key(r) == k] for k in dict.fromkeys(map(key, range(len(self.spots))))}
        either = lambda rs: [f"  for (@range(u16, {len(rs)})) |n| {{", loop(rs), f"    const RIGHTS = {arr([self.spots[r].right for r in rs], 'bool')}; const RIGHT = RIGHTS[n];"]
        for rs in groups(self._key).values(): o += [f"  // regions {', '.join(map(str, rs))}: cells and mid lines", *either(rs), *self.plans[rs[0]].cells(csl_dir, Either("RIGHT", east, west)), "  }"]
        for rs in groups(lambda r: self.spots[r].kind).values(): o += [f"  // regions {', '.join(map(str, rs))}: bands and rings", *either(rs), *self.plans[rs[0]].band(csl_dir, Either("RIGHT", east, west)), "  }"]
        for what, text in (("cells", lambda q, at: q.cell_routes(at)), ("bands and rings", lambda q, at: q.pool.routes(at) if q.pool else [])):          # (equal texts once)
            made = {(s.kind, s.right): "\n".join(text(self.type[s.kind], east if s.right else west)) for s in self.spots}
            for t, rs in groups(lambda r: made[self.spots[r].kind, self.spots[r].right]).items():
                if t: routes += [f"  // regions {', '.join(map(str, rs))}: routes of the {what}", f"  for (@range(u16, {len(rs)})) |n| {{", loop(rs), t, "  }"]
        c = {k: w.color for k, w in self.ways.items()}
        r = PEResources()
        ju = dict(iq_new=r.iq("new"), iq_back=r.iq("back"), oq=r.oq("out"), ut_in=r.ut("in"), ut_out=r.ut("out"), t_in=r.task("in"), t_out=r.task("out"))
        x0, x1 = min(x for x, _ in self.junction), max(x for x, _ in self.junction)
        o += ["  // junction", f"  for (@range(u16, {x0}, {x1 + 1}, 1)) |x| {{ @set_tile_code(x, {self.yj}, \"{csl_dir}/junction.csl\", .{{ .memcpy_params = memcpy.get_params(x), .c_new = {c['new']}, .c_back = {c['back']}, "
              f".c_out = {c['in']}, .res = {csl_struct(ju)}, .PASSES = {PASSES} }}); }}"]
        if self.encoder: o += self.encoder.tiles(csl_dir + "/../vit/csl") + self.encoder.idle(csl_dir); routes += self.encoder.routes()
        r = PEResources()
        en = csl_struct(dict(q=r.iq("q"), ut=r.ut("q"), t=r.task("q"), go=r.task("go")))
        if self.vocab: o += self.vocab.tiles(csl_dir); routes += self.vocab.routes()
        for name, pes, k in (("source", self.entry, "entry"), ("sink", self.exit, "exit")) if not self.vocab else ():
            x0, x1 = min(x for x, _ in pes), max(x for x, _ in pes)
            o.append(f"  for (@range(u16, {x0}, {x1 + 1}, 1)) |x| {{ @set_tile_code(x, {pes[0][1]}, \"{csl_dir}/endpoint.csl\", .{{ .memcpy_params = memcpy.get_params(x), .SOURCE = {str(k == 'entry').lower()}, .CAP = {CAP}, .c = {c[k]}, .res = {en} }}); }}")
        o += ["  // PEs without a task"] + [f"  for (@range(u16, {y}, {y + h}, 1)) |y| {{ for (@range(u16, {x}, {x + w}, 1)) |x| {{ @set_tile_code(x, y, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}" for x, y, w, h in self.free()]
        for k, w in self.ways.items(): routes += w.text(not (self.vocab and k == "entry"), not (self.vocab and k == "exit")) if ways else []          # (the vocabulary's lines route their own PEs)
        names = dict(p.EXPORTS + ((("bundles", "[*]u32"),) if not self.vocab else ()))
        for n, t in (self.vocab.EXPORTS if self.vocab else ()) + (vit.EXPORTS if self.encoder else ()): assert names.setdefault(n, t) == t, f"symbol {n} has two types"
        return "\n".join(o + routes + p.tail(tuple(names.items()))) + "\n"

    def free(self) -> List[Tuple[int, int, int, int]]:
        """the PEs that nobody has, as rectangles (x, y, w, h)"""
        a, o = [bytearray(v == 0 for v in q) for q in self.owner], []
        for y, q in enumerate(a):
            while (x := q.find(1)) >= 0:
                w = (q.find(0, x) if q.find(0, x) >= 0 else self.width) - x
                h = 1
                while y + h < self.height and a[y + h][x:x + w] == q[x:x + w]: h += 1
                for t in a[y:y + h]: t[x:x + w] = bytes(w)
                o.append((x, y, w, h))
        return o

    def _header(self) -> List[str]:
        """Constants of all kinds of regions; a constant that two of them have must be the same."""
        seen, o = {}, []
        for p in self.type.values():
            for line in "\n".join(p.header()).split("\n"):
                if not line.startswith("const "): o.append(line); continue
                n = line.split()[1].rstrip(":")
                if n in seen: assert seen[n] == line, f"constant {n} differs between the kinds of regions"
                else: seen[n] = line; o.append(line)
        return o + (self.vocab.header() if self.vocab else [])

    def to_json(self) -> dict:
        return dict(W=self.W, H=self.H, spots=[[s.kind, s.x, s.band, s.right] for s in self.spots], kinds={k: [v.blocks, v.gates, v.fmt, v.full, v.old] for k, v in self.kinds.items()}, loop=self.loop, gaps=self.gaps,
                    size=[self.width, self.height], model=self.model, experts=self.experts, ring=self.ring, strip=self.strip, encoder=self.place, ways={k: dict(color=w.color, hops=w.hops) for k, w in self.ways.items()})


def plan_from_json(d: dict) -> WaferPlan:
    return WaferPlan(d["W"], d["H"], [Spot(*s) for s in d["spots"]], {k: Kind(v[0], v[1], v[2], tuple(v[3]), tuple(v[4])) for k, v in d["kinds"].items()}, d["loop"], d["gaps"], tuple(d["size"]), d["model"], d["experts"], d["ring"], d["strip"], d.get("encoder", ()))


def small(W, H, blocks="am", ring=(2, 5, 8), experts=8, model="SIM", strip=(), old=(), encoder=False) -> WaferPlan:
    """Six regions with every kind of hand-off: one before the loop, four in it, one behind it:   A  < R0  < R1  R2 >     B  . < R4  R3 >     C  < R5
    old: an old pool for R4 (3 passes) and R5, whose last attention layers attend to everything then: where other regions have neighbours, these have room"""
    full = (False,) * blocks.count("a")
    kinds = dict(plain=Kind(blocks, full=full), loop=Kind(blocks, gates=True, full=full), plainf=Kind(blocks, full=(*full[1:], True), old=old), loopf=Kind(blocks, gates=True, full=(*full[1:], True), old=old))
    f, L = "f" if old else "", old[0] if old else 0
    q = RegionPlan(W, H, blocks, gates=False, model=model, looped=True, experts=experts)
    T = q.RH + 1 + (ring[0] if ring else 0)                                                       # lines of a region
    spots = [Spot("plain", T - 1, 0, False), Spot("loop", 2 * T - 1, 0, False), Spot("loop", 2 * T, 0, True), Spot("loop", 2 * T, 1, True), Spot("loop" + f, 2 * T - 1, 1, False), Spot("plain" + f, T - 1 + L, 2, False)]
    gaps = (1, 6, 3, 1)
    width = 3 * T + (H // 3 + 5 if strip else 0)                                                    # the encoder stands to the right of everything
    return WaferPlan(W, H, spots, kinds, (1, 4), gaps, (width + (shapes.SMALL.W + 1 if encoder else 0), sum(gaps) + 3 * q.RW), model, experts, ring, (3 * T + 3, *strip) if strip else (), ("SMALL", width, 0) if encoder else ())          # (strip: tokens per row, lookup, image slots per row)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--small", action="store_true"); a.add_argument("--W", type=int, default=288); a.add_argument("--H", type=int, default=144); a.add_argument("--blocks", default="am"); a.add_argument("--ex", type=int, default=8)
    a.add_argument("--ring", default="2:5:8", help="of --small"); a.add_argument("--old", default="", help="of --small: lines:slots per page and pass:slots of a chunk:bits"); a.add_argument("--strip", action="store_true", help="with the vocabulary: the closed loop")
    a.add_argument("--out", required=True); a.add_argument("--encoder", action="store_true", help="with the image encoder"); a.add_argument("--no-ways", action="store_true", help="for the link check"); a.add_argument("--compile", action="store_true"); a.add_argument("--channels", type=int, default=8)
    a = a.parse_args()
    w = small(a.W, a.H, a.blocks, tuple(int(v) for v in a.ring.split(":")) if a.ring else (), experts=a.ex, strip=(4, (3, 3, 4), 3) if a.strip else (), old=tuple(int(v) for v in a.old.split(":")) if a.old else (), encoder=a.encoder) if a.small else WaferPlan(a.W, a.H, strip=(701, 172, (8, 6, 16), NI) if a.strip else (), encoder=ENCODER if a.encoder else ())
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(w.layout(os.path.relpath(ROOT / DIR / "csl", d), not a.no_ways))
    (d / "plan.json").write_text(json.dumps(w.to_json()) + "\n")
    free = sum(q.count(0) for q in w.owner)
    print(json.dumps(dict(out=a.out, size=[w.width, w.height], free=free, ways={k: [v.color, v.hops] for k, v in w.ways.items()}, rects=len(w.free()))))
    if a.compile: sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *compile_args(w.width, w.height, "", a.channels), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
