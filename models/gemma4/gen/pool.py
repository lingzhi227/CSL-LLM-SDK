#!/usr/bin/env python3
"""Band row and KV pools below a region (docs/design.md section 6).

    python3 models/gemma4/gen/pool.py --kinds ww --win 6:4:20 --out build/pool [--compile]         one KV head of the window pool alone, with a feeder row, for the simulator
    python3 models/gemma4/gen/pool.py --kinds f --full 5:24 --out build/fpool [--compile]          the same of the full-attention pool (pages : slots)

Band row (Band): one PE per cell column, between its mid PE and the pools; its roles in the window layers and in the full layer (csl/band.csl).

Window pool (WPool). A KV head (2 query heads, K and V of 256 dims) has 22 columns. In the band row y = 0 and in every pool row below it
    u = 0 .. 7    slices 0 .. 7 of 16 dims           u = 8    softmax column           u = 9 .. 16    slices 8 .. 15           u = 17 .. 21   spare
A pool row is a page: 16 cache PEs, each with S positions of its slice, and a softmax PE between them. P pages x S slots: a ring a little longer than the window (csl/wfill.csl).
Everything of a slice runs up and down its own column: [q0 q1 k v | tag] from the band PE to all pages (router multicast), the values' sums back (two-level tree, root at the first
pool row). The softmax column does the same with the norm factors and the sums of the weights. Along a row: scores to the softmax PE (a chain of 8 from each side), weights back.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, ResourceError, Route, Scope, best_segment, column_multicast,  # noqa: E402
                                       column_reduce, csl_route, csl_struct, csl_value, expand_skips, multicast_resources, reduce_resources, row_multicast, row_reduce)
from framework.gen.emit import HERE, Placed, check_routes, runs                # noqa: E402
from framework.gen.simulator import cslc_args                                  # noqa: E402
from models.gemma4.gen.rope_consts import CONSTS                               # noqa: E402

GW, SC, SLICES, D, HQ = 22, 8, 16, 16, 2            # columns of a KV head, its softmax column, slices, dims per slice, query heads
USED = SLICES + 1                                   # columns with a role
U_OF = [s if s < SC else s + 1 for s in range(SLICES)]          # slice -> column
QW, FW = 33, 5                                      # words of a slice's packet (4 x 16 f16 and the tag) and of the softmax column's (tag, 4 factors)
EPS_Q = 1e-12                                       # guard of the norms of q, k, v
CEXP = math.log2(math.e)
P_PROD, S_PROD, WIN = 56, 19, 1024                  # production: 56 pages of 19 slots, a ring of 1,064
GF, FC, FSL, FD, FH = 88, 32, 64, 8, 8              # full layers: columns of a KV head, its softmax column, slices, dims per slice, query heads
FUSED = FSL + 1
FU_OF = [s if s < FC else s + 1 for s in range(FSL)]
FROT = 16                                           # slices that rotate
FQW, FFW = 41, 10                                   # words of a slice's packet (64 q, 8 k, 8 v as f16 and the tag) and of the softmax column's (tag, 9 factors)
CM = 32                                             # slots of a chunk (csl/fchunks.csl)
# Softmax weights (csl/wweights.csl, csl/fweights.csl): the weights' common scale 2^PS, the bias 2^KB of a page's sums, and a degree-3 polynomial for 2^f on |f| <= 1/2, 7.5e-5 relative: the weights travel as f16
PS, KB = 10, 60
POLY = (0.9999280571937561, 0.6932609677314758, 0.2426111251115799, 0.0551716610789299)


class Fixed(ColorRegistry):
    """A registry that hands out colors chosen before: the lines of every KV head and the rows of every page use the same ones."""

    def __init__(self, **by):
        super().__init__()
        self.by = by

    def alloc(self, name, count=1, switchable=False, scope=None):
        c = self.by[name.rsplit(".", 1)[-1]]
        assert len(c) >= count, name
        return tuple(c[:count])


def tap_text(tap, P):
    """Parameter of csl/tap.csl for page k. tap: None or (color, condition on the layout's constants: this region has the drafter's taps)"""
    if not tap: return ".tap = .{ .on = false, .c = 0 }"
    return f".tap = .{{ .on = {tap[1]} and k == {P - 1}, .c = {tap[0]} }}"


class WPool:
    """Pool of a region's window layers. gx: the x of every KV head's first column; y0: the band row; RW: the region's width in PEs; reg: the region's colors below the band row."""

    def __init__(self, NL: int, P=P_PROD, S=S_PROD, win=WIN, model="SIM", reg=None, gx=(0,), y0=0, RW=GW):
        assert win < P * S <= win + P, "the ring has to be longer than the window, by at most one entry per page"
        self.NL, self.P, self.S, self.WIN, self.model, self.gx, self.y0, self.RW = NL, P, S, win, model, tuple(gx), y0, RW
        self.tap = None
        m = {"SIM": SIM, "CS3": CS3}[model]
        reg = self.reg = reg or ColorRegistry()
        band, pool = Scope("band", (Region(0, y0, RW, 1),)), Scope("pool", (Region(0, y0 + 1, RW, P),))
        both = Scope("band+pool", band.rects + pool.rects)
        self.cq = reg.alloc("w.q", 1, scope=both)[0]                       # band -> pool
        self.ret = reg.alloc("w.ret", 1, scope=both)[0]                    # first pool row -> band
        self.cn = reg.alloc("w.norm", 2, scope=band)
        self.cl = reg.alloc("w.l", 1, scope=band)[0]
        self.cs = reg.alloc("w.scores", 2, scope=pool)
        self.cp = reg.alloc("w.weights", 1, scope=pool)[0]
        self.ca = reg.alloc("w.sums", 4, scope=pool)
        row = lambda x, y: Region(x, y, USED, 1)
        NS = HQ * S
        # ---- one line of each kind (the twin sums over these) ----
        self.nrd = row_reduce(row(0, 0), Fixed(seg=self.cn), 4, None, "n", root=SC, model=m, root_owns=False)
        self.srd = row_reduce(row(0, 0), Fixed(seg=self.cs), NS, None, "s", root=SC, model=m, root_owns=False)
        seg = best_segment(P, HQ * D, m)
        tree = lambda n, y: column_reduce(Region(0, y, 1, P), Fixed(seg=self.ca[:2], lead=self.ca[2:]), n, seg, "a", root=0, model=m)
        self.ard, self.lrd = tree(HQ * D, 0), tree(HQ, 0)
        # ---- placed ----
        cols = tuple(x + u for x in self.gx for u in range(USED))
        rows = tuple(range(y0 + 1, y0 + 1 + P))
        L = self.lines = {}
        L["wq"] = Placed("wq", column_multicast(Region(0, y0, 1, P + 1), Fixed(q=(self.cq,)), QW, "q", root=0, model=m), cols)
        L["wa"] = Placed("wa", tree(HQ * D, y0 + 1), cols)
        for g, x in enumerate(self.gx):
            L[f"wn{g}"] = Placed(f"wn{g}", row_reduce(row(x, y0), Fixed(seg=self.cn), 4, None, "n", root=SC, model=m, root_owns=False), (y0,), False)
            L[f"wl{g}"] = Placed(f"wl{g}", row_multicast(row(x, y0), Fixed(l=(self.cl,)), HQ, "l", root=SC, model=m), (y0,), False)
            L[f"ws{g}"] = Placed(f"ws{g}", row_reduce(row(x, y0 + 1), Fixed(seg=self.cs), NS, None, "s", root=SC, model=m, root_owns=False), rows, False)
            L[f"wp{g}"] = Placed(f"wp{g}", row_multicast(row(x, y0 + 1), Fixed(p=(self.cp,)), 1 + S, "p", root=SC, model=m), rows, False)
        self.check = check_routes(list(L.values()))
        self._check_links(cols)
        self.res = self._resources()

    def _check_links(self, cols):
        """The one-hop returns against the lines."""
        used = {}
        for p in self.lines.values():
            for xy, c, _ in p.routes(): used.setdefault(xy, set()).add(c)
        for x in cols:
            for y, cs in ((self.y0, {self.ret}), (self.y0 + 1, {self.ret})):
                if cs & used[(x, y)]: raise ResourceError(f"PE ({x}, {y}): {cs & used[(x, y)]} used twice")

    def _resources(self):
        out = {}
        r = PEResources()
        out["cache"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s", acc=False), p_mc=multicast_resources(r, "p", send=False),
                            a_rd=reduce_resources(r, "a"), ret=dict(oq=r.oq("ret"), t=r.task("ret"), t_first=r.task("ret.first")))
        out["cache"]["tap"] = dict(oq=out["cache"]["ret"]["oq"], ut=r.ut("tap"), t=out["cache"]["ret"]["t"])                      # (the last page row is not the first)
        r = PEResources()
        out["softmax"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s", out=False), p_mc=multicast_resources(r, "p", recv=False),
                              l_rd=reduce_resources(r, "l"), ret=dict(oq=r.oq("ret"), ut=r.ut("ret"), t=r.task("ret")))
        out["softmax"]["tap"] = out["softmax"]["ret"]
        return out

    # ---- CSL text ----
    def header(self) -> List[str]:
        o = [p.cfg_arrays() for n, p in self.lines.items() if n in ("wa", "wn0", "ws0")]
        o += [f"const WFILL = .{{ .P = {self.P}, .S = {self.S}, .WIN = {self.WIN} }};",
              f"const WEXP = .{{ .S = {self.S}, .PS = {PS}, .KB = {KB}, .poly = .{{ " + ", ".join(f".c{i} = @as(f32, {c!r})" for i, c in enumerate(POLY)) + " } };",
              ]
        o += [f"const w_{n}_{k}_res = {csl_struct(v)};" for n in ("cache", "softmax") for k, v in self.res[n].items()]
        return o

    def body(self, csl_dir: str, at=HERE) -> List[str]:
        y0, P, L = self.y0, self.P, self.lines
        n = len(self.gx)
        o = [f"  const WGX = [{n}]u16{{ " + ", ".join(at.x(g) for g in self.gx) + " };"]
        mem = lambda x: f".memcpy_params = memcpy.get_params({x}), .LOOP = LOOP, .NL = {self.NL}"
        mc = lambda n, c, send: csl_struct(dict(is_reduce=False, n=n, send=send, recv=not send, c=c))
        o.append(f"  for (@range(u16, {n})) |g| {{")
        # pool rows
        o.append(f"    for (@range(u16, {P})) |k| {{ const y = {at.y(f'{y0 + 1} + k')};")
        ret = f".ret = .{{ .on = k == 0, .c = {self.ret} }}"
        tap = tap_text(self.tap, P)
        for a, b in ((0, SC), (SC + 1, USED)):
            x = f"WGX[g] + u"
            o.append(f"      for (@range(u16, {a}, {b}, 1)) |u| {{ @set_tile_code({x}, y, \"{csl_dir}/wcache.csl\", .{{ {mem(x)}, .fl_par = WFILL, .q_mc = {mc(QW, self.cq, False)}, .q_mc_res = w_cache_q_mc_res, "
                     f".s_rd = {L['ws0'].cfg('u')}, .s_rd_res = w_cache_s_rd_res, .p_mc = {mc(1 + self.S, self.cp, False)}, .p_mc_res = w_cache_p_mc_res, "
                     f".a_rd = {self._tree_cfg(HQ * D)}, .a_rd_res = w_cache_a_rd_res, {ret}, .ret_res = w_cache_ret_res, {tap}, .tap_res = w_cache_tap_res }}); }}")
        x = f"WGX[g] + {SC}"
        o.append(f"      @set_tile_code({x}, y, \"{csl_dir}/wsoftmax.csl\", .{{ {mem(x)}, .fl_par = WFILL, .w_par = WEXP, .q_mc = {mc(FW, self.cq, False)}, .q_mc_res = w_softmax_q_mc_res, "
                 f".s_rd = {L['ws0'].root_cfg()}, .s_rd_res = w_softmax_s_rd_res, .p_mc = {mc(1 + self.S, self.cp, True)}, .p_mc_res = w_softmax_p_mc_res, "
                 f".l_rd = {self._tree_cfg(HQ)}, .l_rd_res = w_softmax_l_rd_res, {ret}, .ret_res = w_softmax_ret_res, {tap}, .tap_res = w_softmax_tap_res }});")
        o += ["    }", "  }"]
        o += [p.route_loops(at=at) for p in L.values()]
        hop = lambda x, y, rx, tx: f"@set_color_config({at.x(x)}, {at.y(y)}, @get_color({self.ret}), {csl_route(at.route(Route(rx, (tx,))))});"
        for g in self.gx:
            o.append(f"  for (@range(u16, {g}, {g + USED}, 1)) |x| {{ {hop('x', y0 + 1, 'RAMP', 'NORTH')} {hop('x', y0, 'SOUTH', 'RAMP')} }}")
        return o

    def _tree_cfg(self, n):
        """cfg of the tree over the pages at row k, for n values"""
        return self.lines["wa"].cfg("k").replace(f".n = {HQ * D}", f".n = {n}")

    def band_role(self, x):
        """(0 none | 1 slice | 2 norm root, column within the head) of the band PE at x"""
        for g in self.gx:
            if g <= x < g + USED: return (2 if x - g == SC else 1), x - g
        return 0, 0

    def to_json(self):
        return dict(NL=self.NL, P=self.P, S=self.S, win=self.WIN, model=self.model, gx=self.gx, y0=self.y0, RW=self.RW, check=self.check, colors=self.reg.table())


class FPool:
    """Pool of a region's full-attention layer. P pages (rows) of S slots; skip: rows between the band row and the pool's first row (the window pool)."""

    def __init__(self, P: int, S: int, model="SIM", reg=None, gx=(0,), y0=0, RW=GF, skip=0):
        assert S % 2 == 0
        self.P, self.S, self.model, self.gx, self.y0, self.RW, self.skip = P, S, model, tuple(gx), y0, RW, skip
        self.yf = yf = y0 + 1 + skip
        self.tap = None
        m = {"SIM": SIM, "CS3": CS3}[model]
        reg = self.reg = reg or ColorRegistry()
        band, pool = Scope("fband", (Region(0, y0, RW, 1),)), Scope("fpool", (Region(0, yf, RW, P),))
        way = Scope("fway", (Region(0, y0, RW, 1 + skip + P),))
        self.cq = reg.alloc("f.q", 1, scope=way)[0]
        self.ret = reg.alloc("f.ret", 1, scope=way)[0]
        self.cn = reg.alloc("f.norm", 2, scope=band)
        self.cs = reg.alloc("f.scores", 4, scope=pool)
        self.cp = reg.alloc("f.weights", 1, scope=pool)[0]
        self.ca = reg.alloc("f.sums", 4, scope=pool)
        row = lambda x, y: Region(x, y, FUSED, 1)
        NS, PW = FH * CM, FH // 2 + FH * CM // 2
        fs = Fixed(seg=self.cs[:2], lead=self.cs[2:])
        self.nrd = row_reduce(row(0, 0), Fixed(seg=self.cn), 9, None, "n", root=FC, model=m, root_owns=False)
        self.srd = row_reduce(row(0, 0), fs, NS, "auto", "s", root=FC, model=m, root_owns=False)
        seg = best_segment(P, FH * FD, m)
        tree = lambda n, y: column_reduce(Region(0, y, 1, P), Fixed(seg=self.ca[:2], lead=self.ca[2:]), n, seg, "a", root=0, model=m)
        self.ard, self.lrd = tree(FH * FD, 0), tree(FH, 0)
        cols = tuple(x + u for x in self.gx for u in range(FUSED))
        rows = tuple(range(yf, yf + P))
        L = self.lines = {}
        q = column_multicast(Region(0, y0, 1, P + 1), Fixed(q=(self.cq,)), FQW, "q", root=0, model=m)
        L["fq"] = Placed("fq", expand_skips(q, range(1, 1 + skip), Region(0, y0, 1, 1 + skip + P)), cols, False) if skip else Placed("fq", q, cols, False)
        L["fa"] = Placed("fa", tree(FH * FD, yf), cols, False)
        for g, x in enumerate(self.gx):
            L[f"fn{g}"] = Placed(f"fn{g}", row_reduce(row(x, y0), Fixed(seg=self.cn), 9, None, "n", root=FC, model=m, root_owns=False), (y0,), False)
            L[f"fs{g}"] = Placed(f"fs{g}", row_reduce(row(x, yf), fs, NS, "auto", "s", root=FC, model=m, root_owns=False), rows)
            L[f"fp{g}"] = Placed(f"fp{g}", row_multicast(row(x, yf), Fixed(p=(self.cp,)), PW, "p", root=FC, model=m), rows)
        self.check = check_routes(list(L.values()))
        used = {}
        for p in L.values():
            for xy, c, _ in p.routes(): used.setdefault(xy, set()).add(c)
        for x in cols:
            for y in range(y0, yf + 1): assert self.ret not in used.get((x, y), ()), (x, y)
        self.res = {}
        r = PEResources()
        self.res["cache"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s"), p_mc=multicast_resources(r, "p", send=False), a_rd=reduce_resources(r, "a"),
                                 ret=dict(oq=r.oq("ret"), ut=r.ut("ret"), t=r.task("ret")))
        self.res["cache"]["tap"] = self.res["cache"]["ret"]                # (the last page row is not the first)
        self.t_work = r.task("work")
        r = PEResources()
        self.res["softmax"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s", out=False), p_mc=multicast_resources(r, "p", recv=False), l_rd=reduce_resources(r, "l"),
                                   tap=dict(oq=r.oq("tap"), ut=r.ut("tap"), t=r.task("tap")))

    @property
    def positions(self): return self.P * self.S

    def header(self) -> List[str]:
        o = [p.cfg_arrays() for n, p in self.lines.items() if n in ("fa", "fn0", "fs0")]
        o.append(f"const FEXP = .{{ .PS = {PS}, .KB = {KB}, .poly = .{{ " + ", ".join(f".c{i} = @as(f32, {c!r})" for i, c in enumerate(POLY)) + " } };")
        return o + [f"const f_{n}_{k}_res = {csl_struct(v)};" for n in ("cache", "softmax") for k, v in self.res[n].items()]

    def band_role(self, x):
        for g in self.gx:
            if g <= x < g + FUSED: return (2 if x - g == FC else 1), x - g
        return 0, 0

    def body(self, csl_dir: str, at=HERE) -> List[str]:
        y0, yf, P, L = self.y0, self.yf, self.P, self.lines
        n = len(self.gx)
        o = [f"  const FGX = [{n}]u16{{ " + ", ".join(at.x(g) for g in self.gx) + " };", f"  for (@range(u16, {n})) |g| {{", f"    for (@range(u16, {P})) |k| {{ const y = {at.y(f'{yf} + k')};"]
        mem = lambda x: f".memcpy_params = memcpy.get_params({x}), .LOOP = LOOP, .P = {P}, .S = {self.S}"
        mc = lambda n, c, send, var: csl_struct(dict(is_reduce=False, n=n, send=send, recv=not send, c=c, **(dict(var_n=True) if var else {})))
        PW = FH // 2 + FH * CM // 2
        ret = f".ret = .{{ .on = k == 0, .c = {self.ret} }}"
        tap = tap_text(self.tap, P)
        tree = lambda m: L["fa"].cfg("k").replace(f".n = {FH * FD}", f".n = {m}")
        for a, b in ((0, FC), (FC + 1, FUSED)):
            x = f"FGX[g] + u"
            o.append(f"      for (@range(u16, {a}, {b}, 1)) |u| {{ @set_tile_code({x}, y, \"{csl_dir}/fcache.csl\", .{{ {mem(x)}, .q_mc = {mc(FQW, self.cq, False, False)}, "
                     f".q_mc_res = f_cache_q_mc_res, .s_rd = {L['fs0'].cfg('u')}, .s_rd_res = f_cache_s_rd_res, .p_mc = {mc(PW, self.cp, False, True)}, .p_mc_res = f_cache_p_mc_res, "
                     f".a_rd = {tree(FH * FD)}, .a_rd_res = f_cache_a_rd_res, {ret}, .ret_res = f_cache_ret_res, {tap}, .tap_res = f_cache_tap_res, .t_work = {self.t_work} }}); }}")
        x = f"FGX[g] + {FC}"
        o.append(f"      @set_tile_code({x}, y, \"{csl_dir}/fsoftmax.csl\", .{{ {mem(x)}, .w_par = FEXP, .first_row = k == 0, .q_mc = {mc(FFW, self.cq, False, False)}, .q_mc_res = f_softmax_q_mc_res, "
                 f".s_rd = {L['fs0'].root_cfg()}, .s_rd_res = f_softmax_s_rd_res, .p_mc = {mc(PW, self.cp, True, True)}, .p_mc_res = f_softmax_p_mc_res, .l_rd = {tree(FH)}, .l_rd_res = f_softmax_l_rd_res, {tap}, .tap_res = f_softmax_tap_res }});")
        o += ["    }", "  }"]
        o += [p.route_loops(at=at) for p in L.values()]
        hop = lambda y, rx, tx: f"@set_color_config({at.x('x')}, {at.y(y)}, @get_color({self.ret}), {csl_route(at.route(Route(rx, (tx,))))});"
        for g in self.gx:
            o.append(f"  for (@range(u16, {g}, {g + FUSED}, 1)) |x| {{ {hop(yf, 'RAMP', 'NORTH')} {hop(y0, 'SOUTH', 'RAMP')}" +
                     (f" for (@range(u16, {y0 + 1}, {yf}, 1)) |y| {{ {hop('y', 'SOUTH', 'NORTH')} }}" if self.skip else "") + " }")
        return o

    def to_json(self):
        return dict(P=self.P, S=self.S, model=self.model, gx=self.gx, y0=self.y0, RW=self.RW, skip=self.skip, positions=self.positions, check=self.check, colors=self.reg.table())


class Band:
    """The band row: one PE for every cell column xs, with the roles the pools give it. links: (down, up) colors to the mid PEs. kinds: the region's attention layers, 'w' / 'f'."""

    def __init__(self, kinds: str, xs, y0: int, links, w: WPool = None, f: FPool = None):
        self.kinds, self.xs, self.y0, self.links, self.w, self.f = kinds, list(xs), y0, links, w, f
        self.role = {x: ((w.band_role(x) if w else (0, 0)), (f.band_role(x) if f else (0, 0))) for x in self.xs}
        self.res = {(a, b): self._resources(a, b) for a in range(3) for b in range(3)}

    @staticmethod
    def _resources(wr, fr):
        """The window and the full role are never at work at the same time: they share microthreads, not queues and tasks."""
        r = PEResources()
        link = dict(iq_down=r.iq("down"), oq_up=r.oq("up"), ut_down=r.ut("down"), ut_up=r.ut("up"), t_down=r.task("down"), t_up=r.task("up"))
        u = [r.ut(k) for k in ("a", "b", "c", "d")]
        w, wn, f, fn = {}, {}, {}, {}
        if wr: w = dict(iq_ret=r.iq("w.ret"), oq_q=r.oq("w.q"), ut_ret=u[0], ut_q=u[1], ut_l=u[2], t_ret=r.task("w.ret"), t_q=r.task("w.q"), t_l=r.task("w.l"))
        if wr == 1: w["iq_l"] = r.iq("w.l"); wn = dict(iq_fwd=r.iq("w.n"), oq=r.oq("w.n"), ut=u[3], done=r.task("w.n"))
        if wr == 2: w["oq_l"] = r.oq("w.l"); wn = dict(iq_acc=r.iq("w.n1"), iq_fwd=r.iq("w.n2"), ut=u[3], done=r.task("w.n"), step=r.task("w.n.step"))
        if fr: f = dict(oq_q=r.oq("f.q"), ut_q=u[1], t_q=r.task("f.q"))
        if fr == 1: f.update(iq_ret=r.iq("f.ret"), oq_up=link["oq_up"], ut_ret=u[0], t_ret=r.task("f.ret")); fn = dict(iq_fwd=r.iq("f.n"), oq=r.oq("f.n"), ut=u[3], done=r.task("f.n"))
        if fr == 2: fn = dict(iq_acc=r.iq("f.n1"), iq_fwd=r.iq("f.n2"), ut=u[3], done=r.task("f.n"), step=r.task("f.n.step"))
        return dict(link=link, w=w, wn=wn, f=f, fn=fn)

    def header(self) -> List[str]:
        o = ["const ROPE = .{ " + ", ".join(f".{k} = @as(f32, {v})" for k, v in CONSTS.items()) + " };"]
        used = {(a[0], b[0]) for a, b in self.role.values()}
        for (a, b) in sorted(used):
            o += [f"const band{a}{b}_{k}_res = {csl_struct(v)};" for k, v in self.res[(a, b)].items() if v]
        X = max(self.xs) + 1
        arr = lambda n, i: f"const {n} = [{X}]u16{{ " + ", ".join(str(self.role[x][i][1]) if x in self.role else "0" for x in range(X)) + " };"
        return o + [arr("WU", 0)] + ([arr("FU", 1)] if self.f else [])

    def body(self, csl_dir: str, at=HERE) -> List[str]:
        o = ["  // band row"]
        full = sum(1 << i for i, k in enumerate(self.kinds) if k == "f")
        y = at.y(self.y0)
        groups = {}
        for x in self.xs: groups.setdefault((self.role[x][0][0], self.role[x][1][0]), []).append(x)
        down, up = self.links
        for (wr, fr), xs in sorted(groups.items()):
            rs = f"band{wr}{fr}"
            wp = fp = "0"
            if wr:
                cfg = self.w.lines["wn0"].cfg("WU[x]") if wr == 1 else self.w.lines["wn0"].root_cfg()
                wp = (f".{{ .n_rd = {cfg}, .n_rd_res = {rs}_wn_res, .c = .{{ .q = {self.w.cq}, .ret = {self.w.ret}, .l = {self.w.cl} }}, .res = {rs}_w_res, " +
                      (".rope_c = ROPE }" if wr == 1 else f".CEXP = {CEXP!r}, .EPS = {EPS_Q!r} }}"))
            for a, b in runs(xs):
                cuts = [a, b]
                if fr == 1: cuts = sorted({a, b} | {g + FROT for g in self.f.gx if a < g + FROT < b})            # the slices that rotate are another program
                for a2, b2 in zip(cuts, cuts[1:]):
                    if fr:
                        cfg = self.f.lines["fn0"].cfg("FU[x]") if fr == 1 else self.f.lines["fn0"].root_cfg()
                        rot = self.role[a2][1][1] < FROT
                        fp = (f".{{ .n_rd = {cfg}, .n_rd_res = {rs}_fn_res, .c = .{{ .q = {self.f.cq}, .ret = {self.f.ret} }}, .res = {rs}_f_res, " +
                              (f".rope_c = ROPE, .ROT = {csl_value(rot)} }}" if fr == 1 else f".CEXP = {CEXP!r}, .EPS = {EPS_Q!r} }}"))
                    o.append(f"  for (@range(u16, {a2}, {b2}, 1)) |x| {{ @set_tile_code({at.x('x')}, {y}, \"{csl_dir}/band.csl\", .{{ .memcpy_params = memcpy.get_params({at.x('x')}), .LOOP = LOOP, "
                             f".NL = {len(self.kinds)}, .FULL = {full}, .WR = {wr}, .FR = {fr}, .wp = {wp}, .fp = {fp}, .c = .{{ .down = {down}, .up = {up} }}, .res = {rs}_link_res }}); }}")
        return o


EXPORTS = (("w", "[*]u16"), ("c32", "[*]f32"), ("ctl", "[*]u32"), ("dbg", "[*]f32"), ("stats", "[*]u32"), ("vin", "[*]u32"), ("vout", "[*]u32"))


TEST_TAP = 9


def tap_route(x, y, rx, tx, c, own=False):
    """One router of a train of keys and values (csl/tap.csl). own: its PE's words come behind those from the west"""
    more = ", .switches = .{ .pos1 = .{ .rx = RAMP }, .ring_mode = true, .pop_mode = .{ .always_pop = true } }" if own else ""
    return f"@set_color_config({x}, {y}, @get_color({c}), .{{ .routes = .{{ .rx = .{{{rx}}}, .tx = .{{{tx}}} }}{more} }});"


def test_pools(d):
    """(band, window pool, full pool, width, height) of the one-head test program: y = 0 feeders, y = 1 band, y = 2 .. pool. With a tap (csl/tap.csl) there is one more column, whose lowest PE gets
    the train of the last page row."""
    reg = ColorRegistry()
    links = reg.alloc("link", 2)
    if d["kinds"][0] == "w":
        w = WPool(len(d["kinds"]), *d["win"], model=d["model"], reg=reg, y0=1)
        return Band(d["kinds"], range(GW), 1, links, w=w), w, None, GW, 2 + w.P
    f = FPool(*d["full"], model=d["model"], reg=reg, y0=1)
    return Band("f", range(FUSED + 1), 1, links, f=f), None, f, FUSED + 1, 2 + f.P


def test_layout(d, csl_dir: str) -> str:
    """One KV head with a feeder row."""
    band, w, f, RW, RH = test_pools(d)
    if d.get("tap"): (w or f).tap = (TEST_TAP, "TAP")
    pool, used = w or f, USED if w else FUSED
    n, up = (97, 32) if f else (65, 16)
    down, upc = band.links
    o = [f"// GENERATED by models/gemma4/gen/pool.py: {d}", "const LOOP: bool = false; const TAP: bool = true;", *band.header(), *pool.header(),
         f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {RW + bool(d.get('tap'))}, .height = {RH} }});", "layout {", f"  @set_rectangle({RW + bool(d.get('tap'))}, {RH});",
         f"  for (@range(u16, {RW})) |x| {{ @set_tile_code(x, 0, \"{csl_dir}/feeder.csl\", .{{ .memcpy_params = memcpy.get_params(x), .NL = {len(d['kinds'])}, .ND = {n}, .NU = {up}, .c = .{{ .down = {down}, .up = {upc} }} }}); }}"]
    o += band.body(csl_dir) + pool.body(csl_dir)
    r = lambda y, c, rx, tx: f"@set_color_config(x, {y}, @get_color({c}), {csl_route(Route(rx, (tx,)))});"
    o += [f"  for (@range(u16, {RW})) |x| {{ {r(0, down, 'RAMP', 'SOUTH')} {r(1, down, 'NORTH', 'RAMP')} {r(1, upc, 'RAMP', 'NORTH')} {r(0, upc, 'SOUTH', 'RAMP')} }}",
          f"  for (@range(u16, 2, {RH}, 1)) |y| {{ for (@range(u16, {used}, {RW}, 1)) |x| {{ @set_tile_code(x, y, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}"]
    if d.get("tap"):
        words = 16 * SLICES + 3 if w else 8 * FSL + 2
        for p in pool.lines.values(): assert all(c != TEST_TAP for _, c, _ in p.routes())
        o.append(f"  for (@range(u16, {RH - 1})) |y| {{ @set_tile_code({RW}, y, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({RW}) }}); }}")
        o.append(f"  @set_tile_code({RW}, {RH - 1}, \"{csl_dir}/dstub.csl\", .{{ .memcpy_params = memcpy.get_params({RW}), .N = 0, .c_out = 0, .M = {words}, .c_in = {TEST_TAP} }});")
        o.append("  " + tap_route(0, RH - 1, "RAMP", "EAST", TEST_TAP, True) + f" for (@range(u16, 1, {used}, 1)) |x| {{ {tap_route('x', RH - 1, 'WEST', 'EAST', TEST_TAP, True)} }}")
        if used < RW: o.append(f"  for (@range(u16, {used}, {RW}, 1)) |x| {{ {tap_route('x', RH - 1, 'WEST', 'EAST', TEST_TAP)} }}")
        o.append("  " + tap_route(RW, RH - 1, "WEST", "RAMP", TEST_TAP))
        o += ["  @export_name(\"sv\", [*]u32, true);", "  @export_name(\"sx\", [*]u32, true);", "  @export_name(\"sn\", [*]u32, true);"]
    o += [f"  @export_name(\"{n}\", {t}, true);" for n, t in EXPORTS]
    return "\n".join(o + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--kinds", default="ww", help="w.. (window layers) or f")
    a.add_argument("--win", default=f"{P_PROD}:{S_PROD}:{WIN}"); a.add_argument("--full", default="5:24")
    a.add_argument("--model", default="SIM", choices=["SIM", "CS3"]); a.add_argument("--channels", type=int, default=1); a.add_argument("--tap", type=int, default=0)
    a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true")
    a = a.parse_args()
    ints = lambda s: tuple(int(v) for v in s.split(":"))
    j = dict(kinds=a.kinds, win=ints(a.win), full=ints(a.full), model=a.model, tap=a.tap)
    _, w, f, RW, RH = test_pools(j)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(test_layout(j, os.path.relpath(ROOT / "models/gemma4/csl", d)))
    (d / "plan.json").write_text(json.dumps(j, indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **(w or f).check)))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *cslc_args(RW + a.tap, RH, a.channels), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
