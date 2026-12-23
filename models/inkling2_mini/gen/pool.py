#!/usr/bin/env python3
"""Band and ring below a region's cells (docs/pool.md): placement, colors, routes, layout text. What the host puts there: gen/pool_data.py.

    python3 -m models.inkling2_mini.gen.pool --R 2 --S 3 --win 20 --full 0 --passes 3 --out build/p [--compile]          one KV head alone, with a feeder line, for the simulator

A KV head has 36 columns u: 4 x 4 slice columns (s, c), the 4 softmax columns, 4 x 4 slice columns (gen/pack.py column). Band: one PE per column at y = y0. Ring: R lines below it; the columns with the same c of a line are
a page: 8 cache PEs and, in the middle, their softmax PE, so every line holds 4 pages side by side and 4 sets of streams. Old pool (regions with a full-attention layer): L more lines of the same shape behind the ring,
with many more slots; its sums run up a tree in every column and from its root into the ring's last line, where the ring's own sums begin.  A column without a role (the stream line; it may even lie inside a KV head) only passes them on.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.gen.place import HERE                                                        # noqa: E402
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope, best_segment, column_reduce, csl_route, csl_struct,          # noqa: E402
                                       csl_value, reduce_resources)
from framework.gen.emit import RouteMap, runs                                         # noqa: E402

DIR = "models/inkling2_mini"
GROUP, SOFT = 36, 16                                # columns of a KV head, the first of its softmax columns
R_PROD, S_PROD, WIN = 16, 17, 1024                  # production: 16 lines, 64 pages of 17 slots, a ring of 1,088 positions
CW = 33                                             # constants of a band PE per layer
BASES = 12                                          # inputs a feeder holds (tests)


def role(u):
    """(slice or None, c) of a KV head's column u"""
    return (None, u - SOFT) if SOFT <= u < SOFT + 4 else ((u if u < SOFT else u - 4) // 4, u % 4)


def column_of(s, c): return 4 * s + c + (4 if s >= 4 else 0)


def row_route(m: RouteMap, c, x0, hit, y, who=""):
    """color c from x0 along line y to the PEs `hit`, on either side; those between pass it on"""
    lo, hi = min(hit | {x0}), max(hit | {x0})
    m.add(x0, y, c, Route("RAMP", tuple(d for d, ok in (("WEST", lo < x0), ("EAST", hi > x0)) if ok)), who)
    for x in range(lo, x0): m.add(x, y, c, Route("EAST", (("RAMP",) if x in hit else ()) + (("WEST",) if x > lo else ())), who)
    for x in range(x0 + 1, hi + 1): m.add(x, y, c, Route("WEST", (("RAMP",) if x in hit else ()) + (("EAST",) if x < hi else ())), who)


def progressions(ys):
    """(first, last, step) of evenly spaced parts of a sorted list"""
    o, i = [], 0
    while i < len(ys):
        j, step = i + 1, ys[i + 1] - ys[i] if i + 1 < len(ys) else 1
        while j < len(ys) and ys[j] - ys[j - 1] == step: j += 1
        o.append((ys[i], ys[j - 1], step)); i = j
    return o


class Given(ColorRegistry):
    """hands out colors chosen before (framework's collectives ask for them by name)"""
    def __init__(self, **by): super().__init__(); self.by = by
    def alloc(self, name, count=1, switchable=False, scope=None): return tuple(self.by[name.rsplit(".", 1)[-1]][:count])


class Pool:
    """cell_x: x of every cell column; y0: the band's line; reg: the region's colors; links: the two colors to the mid PEs (down, up); full: per attention layer, whether it attends to everything (its taps then depend on the
    position); passes: of a looped region; old: (lines, slots per page and pass, slots of a chunk, bits of a key's or value's number: 16 or 8) of the old pool; model: of the cost of its tree. Columns that are left over (tests) get stubs."""

    def __init__(self, cell_x, y0: int, reg: ColorRegistry, links, full=(False,), passes=1, R=R_PROD, S=S_PROD, win=WIN, looped=False, old=(), model="SIM"):
        self.y0, self.reg, self.links, self.full, self.passes, self.R, self.S, self.win, self.looped = y0, reg, tuple(links), tuple(bool(f) for f in full), passes, R, S, win, looped
        self.P, self.LA = 4 * R, len(self.full)
        self.old = tuple(old)
        self.L, self.SP, self.CM, self.bits = self.old or (0, 0, 0, 0)
        assert not self.L or (sum(self.full) == 1 and self.full[-1]), "the old pool belongs to one layer, the region's last"
        assert self.SP % 16 == 0 and self.bits in (0, 8, 16) and (self.bits != 8 or self.CM % 16 == 0), "codes of values lie in groups of 16 slots"
        assert win < self.P * S, "the ring has to be longer than the window"
        self.KVH = len(cell_x) // GROUP
        self.gx = [cell_x[GROUP * g] for g in range(self.KVH)]
        self.dx = [x - cell_x[0] for x in cell_x[:GROUP]]
        assert all([x - self.gx[g] for x in cell_x[GROUP * g:GROUP * g + GROUP]] == self.dx for g in range(self.KVH)), "the KV heads must have the same shape"
        self.spare = list(cell_x[GROUP * self.KVH:])
        self.RW = cell_x[-1] + 1
        taken = {g + d for g in self.gx for d in self.dx}
        self.idle_band = [x for x in range(cell_x[0], self.RW) if x not in taken and x not in self.spare]
        self.idle_ring = [x for x in range(cell_x[0], self.RW) if x not in taken]
        band, ring = Region(0, y0, self.RW, 1), Region(0, y0 + 1, self.RW, R)
        sb, sr, both = Scope("band", (band,)), Scope("ring", (ring,)), Scope("band+ring", (band, ring))
        a = lambda n, k, s: reg.alloc(n, k, scope=s)
        self.cq, self.ca = a("ring.packet", 1, both)[0], a("ring.up", 2, both)
        self.cw, self.ce, self.cn, self.cr = a("band.west", 2, sb), a("band.east", 2, sb), a("band.squares", 2, sb), a("band.rel", 1, sb)[0]
        self.cs, self.cp = a("ring.scores", 8, sr), a("ring.weights", 4, sr)
        self.cd = a("band.dyn", 1, sb)[0] if any(self.full) else 0          # (last: regions with and without a full-attention layer have the same colors otherwise)
        if self.L: self._old_colors(a, {"SIM": SIM, "CS3": CS3}[model])
        self.map = self._routes()
        self.check = dict(pes=len(self.map.at) * self.KVH, colors_band=max(len(v) for (x, y), v in self.map.at.items() if y == y0), colors_ring=max(len(v) for (x, y), v in self.map.at.items() if y > y0))
        self.res = self._resources()

    def _old_colors(self, a, model):
        """The old pool's colors and the tree of its columns. 17 colors: three stay free for what crosses the pools (gen/wafer.py)."""
        yo = self.yo = self.y0 + 1 + self.R
        lines = Region(0, yo, self.RW, self.L)
        so = Scope("old", (lines,))
        self.co = a("old.packet", 1, Scope("band+ring+old", (Region(0, self.y0, self.RW, 1 + self.R + self.L),)))[0]
        up = self.ca[self.R & 1]                                      # the ring's last line hears the tree's root on this one; the tree uses it too, but not at its root
        self.reg.hold("old.up", (up,), so)
        self.ct = (up,) + a("old.tree", 3, so)
        self.cso, self.cpo = a("old.scores", 8, so), a("old.weights", 4, so)
        t = column_reduce(Region(0, yo, 1, self.L), Given(seg=self.ct[:2], lead=self.ct[2:]), 48, best_segment(self.L, 48, model), "t", root=0, model=model)
        assert up not in t.positions[0].routes
        self.tree, self.tree_cfg = t, [dict(p.cfg, out=True, c_out=up) if i == 0 else p.cfg for i, p in enumerate(t.positions)]          # (for the PEs the root is one more that sends its sums on)

    # ---- routes of one KV head, x relative to its first column ----
    def _routes(self) -> RouteMap:
        m, y0, R, dx = RouteMap(), self.y0, self.R, self.dx
        want = []                                                     # (source, color, the PEs that must hear it)
        at = {u: dx[u] for u in range(GROUP)}

        def row(c, u, sinks, y, who):
            row_route(m, c, at[u], {at[v] for v in sinks}, y, who)
            want.append(((at[u], y), c, sorted((at[v], y) for v in sinks)))
        groups = [4 * k for k in range(9)]                            # first columns of the 8 slices and of the softmax columns
        slices = [u for u in range(GROUP) if role(u)[0] is not None]
        for g in groups:                                              # packets into the ring: along the four columns, down all of them
            xs = [at[g + c] for c in range(4)]
            for x in range(xs[0], xs[3] + 1):
                tx = (("EAST",) if x < xs[3] else ()) + (("SOUTH",) if x in xs else ())
                m.add(x, y0, self.cq, Route("RAMP" if x == xs[0] else "WEST", tx), "packet")
            for x in xs:
                for r in range(R): m.add(x, y0 + 1 + r, self.cq, Route("NORTH", ("RAMP",) + (("SOUTH",) if r < R - 1 else ())), "packet")
            want.append(((xs[0], y0), self.cq, sorted((x, y0 + 1 + r) for x in xs for r in range(R))))
            for c in range(1, 4): row(self.cw[c & 1], g + c, [g + c - 1], y0, "west")
            if g != SOFT:
                for c in range(3): row(self.ce[c & 1], g + c, [g + c + 1], y0, "east")
        row(self.cr, SOFT, slices, y0, "rel")
        if any(self.full): row(self.cd, SOFT + 3, slices, y0, "dyn")
        nxt = lambda s: s + 1 if s < 3 else s - 1 if s > 4 else None          # the neighbour towards the softmax columns
        for s in range(8): row(self.cn[s & 1], column_of(s, 0), [SOFT if nxt(s) is None else column_of(nxt(s), 0)], y0, "squares")
        for r in range(R):
            y = y0 + 1 + r
            for c in range(4):
                for s in range(8): row(self.cs[2 * c + (s & 1)], column_of(s, c), [SOFT + c if nxt(s) is None else column_of(nxt(s), c)], y, "scores")
                row(self.cp[c], SOFT + c, [column_of(s, c) for s in range(8)], y, "weights")
            for u in range(GROUP):                                    # up the columns
                m.add(at[u], y, self.ca[r & 1], Route("RAMP", ("NORTH",)), "up")
                m.add(at[u], y - 1, self.ca[r & 1], Route("SOUTH", ("RAMP",)), "up")
                want.append(((at[u], y), self.ca[r & 1], [(at[u], y - 1)]))
        if self.L:
            for g in groups:                                          # packets into the old pool: the ring's routers pass them on
                xs = [at[g + c] for c in range(4)]
                for x in range(xs[0], xs[3] + 1): m.add(x, y0, self.co, Route("RAMP" if x == xs[0] else "WEST", (("EAST",) if x < xs[3] else ()) + (("SOUTH",) if x in xs else ())), "old")
                for x in xs:
                    for y in range(y0 + 1, self.yo + self.L): m.add(x, y, self.co, Route("NORTH", (("RAMP",) if y >= self.yo else ()) + (("SOUTH",) if y < self.yo + self.L - 1 else ())), "old")
                want.append(((xs[0], y0), self.co, sorted((x, self.yo + r) for x in xs for r in range(self.L))))
            for y in range(self.yo, self.yo + self.L):
                for c in range(4):
                    for s in range(8): row(self.cso[2 * c + (s & 1)], column_of(s, c), [SOFT + c if nxt(s) is None else column_of(nxt(s), c)], y, "scores")
                    row(self.cpo[c], SOFT + c, [column_of(s, c) for s in range(8)], y, "weights")
                for u in range(GROUP):
                    for c, r in self.tree.positions[y - self.yo].routes.items(): m.add(at[u], y, c, r, "tree")
            for u in range(GROUP): m.add(at[u], self.yo, self.ct[0], Route("RAMP", ("NORTH",)), "tree"); m.add(at[u], self.yo - 1, self.ct[0], Route("SOUTH", ("RAMP",)), "tree"); want.append(((at[u], self.yo), self.ct[0], [(at[u], self.yo - 1)]))
        for u in range(GROUP): m.add(at[u], y0, self.links[0], Route("NORTH", ("RAMP",)), "link"); m.add(at[u], y0, self.links[1], Route("RAMP", ("NORTH",)), "link")
        for src, c, sinks in want:
            got = m.trace(*src, c)
            assert got == sinks, (src, c, got, sinks)
        return m

    @staticmethod
    def _resources():
        o = {}
        r = PEResources()
        o["link"] = dict(iq=r.iq("link"), oq=r.oq("link"), ut=r.ut("link"), t_rec=r.task("record"), t_sums=r.task("sums"))
        o["slice"] = dict(iq_w=r.iq("w"), iq_rel=r.iq("rel"), iq_ret=r.iq("ret"), iq_dyn=r.iq("dyn"), iq_e=r.iq("e"), iq_n=r.iq("e"),          # (a head PE has nobody in the west, only it takes part in the squares' line)
                          oq_w=r.oq("w"), oq_q=r.oq("w"), oq_e=r.oq("e"), oq_n=r.oq("n"), oq_o=r.oq("o"), ut_rel=r.ut("rel"), ut_ret=r.ut("ret"), ut_n=r.ut("n"), ut_o=r.ut("o"),
                          **{f"t_{k}": r.task(k) for k in ("fw", "n", "rel", "i0", "i1", "i2", "r0", "r1", "r2", "gate")})
        r = PEResources(); r.iq("link"), r.oq("link"), r.ut("link"), r.task("record"), r.task("sums")
        o["soft"] = dict(iq_w=r.iq("w"), iq_ret=r.iq("ret"), iq_nw=r.iq("nw"), iq_ne=r.iq("ne"), oq_w=r.oq("w"), oq_q=r.oq("q"), oq_rel=r.oq("rel"), oq_dyn=r.oq("q"), oq_o=r.oq("o"), ut_ret=r.ut("ret"), t_ret=r.task("ret"))
        r = PEResources()
        o["cache"] = dict(iq_q=r.iq("q"), iq_s=r.iq("s"), iq_w=r.iq("w"), iq_a=r.iq("a"), oq_s=r.oq("s"), oq_a=r.oq("a"),
                          **{f"ut_{k}": r.ut(k) for k in "qswa"}, **{f"t_{k}": r.task(k) for k in ("s0", "s1", "s2", "u1", "u2", "where", "in", "v0", "v1", "v2", "end")})          # (of tasks that could run, the one with the lowest number was seen to go first)
        r = PEResources()
        o["softmax"] = dict(iq_q=r.iq("q"), iq_sw=r.iq("sw"), iq_se=r.iq("se"), iq_a=r.iq("a"), oq_w=r.oq("w"), oq_a=r.oq("a"),
                            **{f"ut_{k}": r.ut(k) for k in ("q", "sw", "se", "w", "a")}, **{f"t_{k}": r.task(k) for k in ("p1", "p2", "l1", "l2", "where", "in", "h0", "h1", "h2", "end")})
        r = PEResources()
        o["ocache"] = dict(iq_q=r.iq("q"), iq_s=r.iq("s"), iq_w=r.iq("w"), oq_s=r.oq("s"), **{f"ut_{k}": r.ut(k) for k in "qsw"}, **{f"t_{k}": r.task(k) for k in ("s", "w", "head", "in", "work")})
        o["ocache_tree"] = reduce_resources(r, "tree")
        r = PEResources()
        o["osoftmax"] = dict(iq_q=r.iq("q"), iq_sw=r.iq("sw"), iq_se=r.iq("se"), oq_w=r.oq("w"), **{f"ut_{k}": r.ut(k) for k in ("q", "sw", "se", "w")}, **{f"t_{k}": r.task(k) for k in ("w", "head", "in", "unit")})
        o["osoftmax_tree"] = reduce_resources(r, "tree")
        r = PEResources()
        o["stub"] = dict(iq=r.iq("lk"), oq=r.oq("lk"), ut_in=r.ut("in"), ut_out=r.ut("out"), t_in=r.task("in"), t_out=r.task("out"))
        return o

    # ---- layout text ----
    def header(self) -> List[str]:
        """constants that do not depend on which layers the region holds"""
        return [f"const pool_{k}_res = {csl_struct(v)};" for k, v in self.res.items()] + [f"const POOL_X = [{self.KVH}]u16{{ " + ", ".join(str(g) for g in self.gx) + " };"] + [f"const POOL_FILL = .{{ .P = {self.P}, .S = {self.S}, .WIN = {self.win} }};", f"const POOL_UP = [2]u16{{ {self.ca[0]}, {self.ca[1]} }};"] + self._old_header()

    def _old_header(self):
        if not self.L: return []
        arr = lambda f, ty: f"const OLD{self.L}_{f} = [{self.L}]{ty}{{ " + ", ".join(csl_value(p[f]) for p in self.tree_cfg) + " };"
        return [arr(f, "bool") for f in ("acc", "fwd")] + [arr(f, "u16") for f in ("c_acc", "c_fwd", "c_out")]

    def body(self, csl_dir: str, at=HERE) -> List[str]: return self.tiles(csl_dir, at) + self.routes(at)

    def tiles(self, csl_dir: str, at=HERE) -> List[str]:
        """tile code, then routes. The caller's layout knows `memcpy`."""
        y0, R, S, P = self.y0, self.R, self.S, self.P
        full = sum(1 << i for i, f in enumerate(self.full) if f)
        loop = csl_value(self.looped)
        tile = lambda x, y, prog, par: f"@set_tile_code({at.xy(x, y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.wx(x, y)}), {par} }});"
        o = ["  // band and ring", f"  for (@range(u16, {self.KVH})) |g| {{"]
        x = lambda u: f"POOL_X[g] + {self.dx[u]}"
        for u in range(GROUP):
            s, c = role(u)
            col = dict(rel=self.cr, dyn=self.cd, ret=self.ca[0], q=self.cq, wi=self.cw[(c + 1) & 1], wo=self.cw[c & 1])
            if s is not None:
                col.update(ei=self.ce[(c + 1) & 1], eo=self.ce[c & 1], ni=self.cn[(s + 1) & 1] if c == 0 else 0, no=self.cn[s & 1] if c == 0 else 0)          # (no more programs than there are differences)
                p = dict(c=c, n_in=c == 0 and s not in (0, 7), col=col, res="pool_slice_res", fill="POOL_FILL")
            else:
                col.update(nw=self.cn[1], ne=self.cn[0])
                p = dict(c=c, col=col, res="pool_soft_res", fill="POOL_FILL")
            p["old"] = dict(on=True, fill=dict(P=4 * self.L, S=self.SP, EXT=self.win)) if self.L and c == 0 else dict(on=False, fill={})
            if self.L and c == 0: col["old"] = self.co
            lk = f".lk = .{{ .down = {self.links[0]}, .up = {self.links[1]}, .iq = pool_link_res.iq, .oq = pool_link_res.oq, .ut = pool_link_res.ut, .t_rec = pool_link_res.t_rec, .t_sums = pool_link_res.t_sums }}"
            o.append("    " + tile(x(u), y0, "band", f".LOOP = {loop}, .LA = {self.LA}, .PASSES = {self.passes}, .FULL = {full}, .ROLE = {1 if s is not None else 2}, .p = {csl_struct(p)}, {lk}"))
        o.append(f"    for (@range(u16, {R})) |r| {{")
        last_old = f"r == {R - 1}" if self.L else "false"
        for u in range(GROUP):
            s, c = role(u)
            up = f".ai = POOL_UP[(r + 1) % 2], .ao = POOL_UP[r % 2], .last = r == {R - 1}, .old = {last_old}"
            y, com = f"{y0 + 1} + r", f".LOOP = {loop}, .LA = {self.LA}, .APPS = {self.LA * self.passes}, .P = {P}, .S = {S}"
            if s is not None: o.append("      " + tile(x(u), y, "rcache", f"{com}, .WIN = {self.win}, .c = .{{ .q = {self.cq}, .si = {self.cs[2 * c + ((s + 1) & 1)]}, .so = {self.cs[2 * c + (s & 1)]}, .w = {self.cp[c]}, .first = {csl_value(s in (0, 7))}, {up} }}, .res = pool_cache_res"))
            else: o.append("      " + tile(x(u), y, "rsoftmax", f"{com}, .c = .{{ .q = {self.cq}, .sw = {self.cs[2 * c + 1]}, .se = {self.cs[2 * c]}, .w = {self.cp[c]}, {up} }}, .res = pool_softmax_res"))
        o.append("    }")
        if self.L:
            o.append(f"    for (@range(u16, {self.L})) |r| {{")
            tree = lambda n: f".tree = .{{ .is_reduce = true, .n = {n}, .acc = OLD{self.L}_acc[r], .c_acc = OLD{self.L}_c_acc[r], .fwd = OLD{self.L}_fwd[r], .c_fwd = OLD{self.L}_c_fwd[r], .out = true, .c_out = OLD{self.L}_c_out[r] }}"
            com, y = f".LOOP = {loop}, .SP = {self.SP}, .PASSES = {self.passes}, .CM = {self.CM}, .INT8 = {csl_value(self.bits == 8)}", f"{self.yo} + r"
            for u in range(GROUP):
                s, c = role(u)
                if s is not None: o.append("      " + tile(x(u), y, "ocache", f"{com}, .c = .{{ .q = {self.co}, .si = {self.cso[2 * c + ((s + 1) & 1)]}, .so = {self.cso[2 * c + (s & 1)]}, .w = {self.cpo[c]}, .first = {csl_value(s in (0, 7))} }}, {tree(48)}, .res = pool_ocache_res, .tree_res = pool_ocache_tree_res"))
                else: o.append("      " + tile(x(u), y, "osoftmax", f"{com}, .c = .{{ .q = {self.co}, .sw = {self.cso[2 * c + 1]}, .se = {self.cso[2 * c]}, .w = {self.cpo[c]} }}, {tree(3)}, .res = pool_osoftmax_res, .tree_res = pool_osoftmax_tree_res"))
            o.append("    }")
        o.append("  }")
        for a, b in runs(self.idle_band): o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ " + tile("x", y0, "idle", "") + " }")
        for a, b in runs(self.idle_ring): o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ for (@range(u16, {y0 + 1}, {y0 + 1 + R + self.L}, 1)) |y| {{ " + tile("x", "y", "idle", "") + " } }")
        for a, b in runs(self.spare): o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ " + tile("x", y0, "stub", f".down = {self.links[0]}, .up = {self.links[1]}, .res = pool_stub_res") + " }")
        return o

    def routes(self, at=HERE) -> List[str]:
        put = lambda x, y, c, r: f"@set_color_config({at.xy(x, y)}, @get_color({c}), {csl_route(at.route(r))});"
        seen = {}                                                     # (x, color, route) -> lines;  then equal sets of lines of neighbouring columns together
        for (x, y), cs in self.map.at.items():
            for c, r in cs.items(): seen.setdefault((c, r.rx, r.tx, x), []).append(y)
        rect = {}
        for (c, rx, tx, x), ys in seen.items(): rect.setdefault((c, rx, tx, tuple(sorted(ys))), []).append(x)
        o = [f"  for (@range(u16, {self.KVH})) |g| {{"]
        for (c, rx, tx, ys), xs in sorted(rect.items()):
            for a, b in runs(xs):
                for p, q, step in progressions(ys): o.append(f"    for (@range(u16, {a}, {b}, 1)) |x| {{ for (@range(u16, {p}, {q + 1}, {step})) |y| {{ {put('POOL_X[g] + x', 'y', c, Route(rx, tx))} }} }}")
        o.append("  }")
        for a, b in runs(self.spare): o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ {put('x', self.y0, self.links[0], Route('NORTH', ('RAMP',)))} {put('x', self.y0, self.links[1], Route('RAMP', ('NORTH',)))} }}")
        return o

    def to_json(self): return dict(full=self.full, passes=self.passes, R=self.R, S=self.S, win=self.win, looped=self.looped, old=self.old, check=self.check, colors=self.reg.table(), resources=self.res)


# ---- one KV head with a feeder line ----
EXPORTS = (("w", "[*]u16"), ("c32", "[*]f32"), ("ctl", "[*]u32"), ("dbg", "[*]f32"), ("stats", "[*]u32"), ("vin", "[*]u32"), ("plan", "[*]u32"), ("vout", "[*]u32"))


def test_pool(d) -> Pool:
    """y = 0 feeders, y = 1 the band, y = 2 .. the ring. gap: a column without a role, as the stream line of a small region"""
    reg = ColorRegistry()
    reg.alloc("crossing", 3)                                          # what a wafer needs on every PE of band, ring and old pool
    xs = [u + (1 if d["gap"] and u >= d["gap"] else 0) for u in range(GROUP)]
    return Pool(xs, 1, reg, reg.alloc("link", 2, scope=Scope("link", (Region(0, 0, xs[-1] + 1, 2),))), d["full"], d["passes"], d["R"], d["S"], d["win"], looped=d["looped"], old=tuple(d["old"]))


def test_layout(d, csl_dir: str) -> str:
    p = test_pool(d)
    down, up = p.links
    r = lambda c, rx, tx: f"@set_color_config(x, 0, @get_color({c}), {csl_route(Route(rx, (tx,)))});"
    o = [f"// GENERATED by {DIR}/gen/pool.py: {d}", *p.header(), f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {p.RW}, .height = {2 + p.R + p.L} }});", "layout {", f"  @set_rectangle({p.RW}, {2 + p.R + p.L});"]
    m, w, n = RouteMap(), p.reg.alloc("feeders", 3, scope=Scope("feeders", (Region(0, 0, p.RW, 1),))), GROUP - 1               # they begin every step together: a word runs east from one to the next, the last one calls all
    for u in range(n): row_route(m, w[u & 1], p.dx[u], {p.dx[u + 1]}, 0)
    row_route(m, w[2], p.dx[n], set(p.dx[:n]), 0)
    for u, x in enumerate(p.dx):
        o.append(f"  @set_tile_code({x}, 0, \"{csl_dir}/feeder.csl\", .{{ .memcpy_params = memcpy.get_params({x}), .N = {d['steps']}, .B = {BASES}, "
                 f".c = .{{ .down = {down}, .up = {up}, .first = {csl_value(u == 0)}, .last = {csl_value(u == n)}, .wi = {w[(u + 1) & 1]}, .wo = {w[u & 1]}, .go = {w[2]} }} }}); " + r(down, 'RAMP', 'SOUTH').replace("(x,", f"({x},") + " " + r(up, 'SOUTH', 'RAMP').replace("(x,", f"({x},"))
    for x in p.idle_band: o.append(f"  @set_tile_code({x}, 0, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({x}) }});")
    o += [f"  @set_color_config({x}, 0, @get_color({c}), {csl_route(q)});" for (x, _), cs in m.at.items() for c, q in cs.items()]
    o += p.body(csl_dir) + [f"  @export_name(\"{n}\", {t}, true);" for n, t in EXPORTS]
    return "\n".join(o + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--R", type=int, default=R_PROD); a.add_argument("--S", type=int, default=S_PROD); a.add_argument("--win", type=int, default=WIN)
    a.add_argument("--full", default="0", help="per attention layer 0 or 1, e.g. 01"); a.add_argument("--passes", type=int, default=1)
    a.add_argument("--steps", type=int, default=96, help="steps per launch"); a.add_argument("--gap", type=int, default=0)
    a.add_argument("--old", default="", help="old pool: lines:slots per page and pass:slots of a chunk:bits (16 or 8)"); a.add_argument("--looped", action="store_true", help="as in the closed loop (for sizes)")
    a.add_argument("--channels", type=int, default=1); a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true")
    a = a.parse_args()
    j = dict(R=a.R, S=a.S, win=a.win, full=[c == "1" for c in a.full], passes=a.passes, steps=a.steps, gap=a.gap, looped=a.looped, old=[int(v) for v in a.old.split(":")] if a.old else [])
    p = test_pool(j)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(test_layout(j, os.path.relpath(ROOT / DIR / "csl", d)))
    (d / "plan.json").write_text(json.dumps(j, indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **p.check, colors=p.reg.table())))
    if a.compile:
        h = 2 + p.R + p.L
        assert 2 * a.channels <= h
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={p.RW + 7},{h + 2}", "--fabric-offsets=4,1", "--memcpy", f"--channels={a.channels}", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
