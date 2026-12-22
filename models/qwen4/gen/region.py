#!/usr/bin/env python3
"""Generator of a region: one layer on N x N cells (docs/design.md section 2). Cells, stream column, mid row, router PE.

    python3 models/qwen4/gen/region.py --N 16 --ex 16 --out build/gdn-16 [--compile]

Rectangle (N + 1) x (N + 1): stream column x = XC = N / 2, mid row y = YC = N / 2, router PE at (XC, YC). Production
N = 128; smaller N are complete small models (gen/pack.random_layer).
The drafting layer (draft): alone, testers west of the region send the embedding lane (x = 0) and layer 39's
hand-offs (x = 1); its stream column sums as a chain (the stream PE has no input queue left for a tree).
The final mixer (final): a third mix behind the experts, its x to the head on a lane of its own; alone, a tester east
of the stream column keeps it. In a chain the lanes' ways are the vocabulary's (gen/wafer.py).
The region's own colors never include 13, 16 and 17: the lanes use them. The embedding lane (embed, layer 0): 17
words [16 f32 | tag] instead of the hand-off; alone, a tester west of the region sends them.
The n-gram block (ngram): its words come along the mid row from the east, word j of a position to column j by a
counter in its router; alone, a tester in one more column sends them (tests/chain_feed.csl).
A layer with sparse attention (sparse): no GDN, the mid PEs talk to a pool instead (docs/qsa.md section 5):
`link_text` gives the two ways of every column through the region's rows to the north or the south.
--sparse alone puts a row of testers behind the region's southern (--link N: northern) edge that answers in the place
  of a pool (tests/pool_stub.csl).
Colors are scoped: column lines (A reduce, B multicast) live on x != XC, row lines (A multicast, B reduce) on y !=
YC, so the lines of the stream column reuse column colors and those of the mid row reuse row colors.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope, best_segment, column_multicast, column_reduce,      # noqa: E402
                                       csl_route, csl_struct, csl_value, multicast_resources, reduce_resources, row_multicast, row_reduce)
from framework.gen.emit import HERE, Place, Placed, check_routes, runs     # noqa: E402
from models.qwen4.gen.pack import experts, head_gates, outputs, router_cols, router_experts, side      # noqa: E402

A_WORDS, B_WORDS = 32, 64             # words per packet, at most: row, column
# f32 per reduce, at most: row, stream column, mid row (column: outputs(N)); words of a record on the mid row
B_N, N_N, M_N, Q_N = 64, 16, 64, 112
A_TREE, B_TREE, M_TREE = 64, 32, 64   # lengths for which the trees are cut into segments
LANE_COLORS = (13, 16, 17)            # the lanes' (gen/wafer.py): no region program uses them
# the lines whose routes the cells set themselves when rtr (the row lines along x, the column lines along y)
CELL_LINES = ("amc", "ard", "bmc", "brd")
# a colour's config register (0x7c00 + colour, WSE-3; experiments/route_probe)
RX_CODE = dict(WEST=0, EAST=1, SOUTH=2, NORTH=3, RAMP=4)
TX_BIT = dict(WEST=1, EAST=2, SOUTH=4, NORTH=8, RAMP=16)


def route_value(r: Route) -> int: return RX_CODE[r.rx] << 5 | sum(TX_BIT[d] for d in r.tx)


@dataclass
class RegionPlan:
    N: int
    V: int = 8                        # versions of the GDN state, a power of two
    ex: int = 0  # experts held by the cells (0: all the router knows; tests: fewer, numbers are taken modulo it)
    model: str = "SIM"                # cost model that picks the tree segments
    looped: bool = False              # part of the closed loop: passes follow the hand-offs, not launches
    # tests: length of the trees' segments (0: the cost model's choice; small regions would have chains only)
    seg: int = 0
    sparse: bool = False              # sparse attention instead of a GDN
    ngram: bool = False               # the n-gram block before the first mix (the model's layer 1)
    # the final mixer behind the experts (the last layer, the drafting layer; sparse attention only)
    final: bool = False
    embed: bool = False               # alone: the embedding lane comes in (layer 0); in a chain gen/wafer.py says it
    # the drafting layer M (docs/design.md section 6): sparse with the final mixer; the embedding lane comes in and, on
    # a lane of its own, layer 39's hand-offs
    draft: bool = False
    # the cells set the routes of the region's own lines at run time (f_init, from host words: route_words), the layout
    # has none for them (not the n-gram region's)
    rtr: bool = False

    def __post_init__(self):
        N = self.N
        # the n-gram cells have no room for the code (about 250 B; they keep about 450 B): the layout sets their routes
        if self.ngram: self.rtr = False
        assert N % 16 == 0 and N & (N - 1) == 0 and self.V & (self.V - 1) == 0
        self.E = experts(N)
        self.ex = self.ex or self.E
        assert self.ex & (self.ex - 1) == 0
        self.XC = self.YC = N // 2
        self.RW = self.RH = N + 1
        self.cell_x = [x for x in range(N + 1) if x != self.XC]        # cell column c -> x
        self.cell_y = [y for y in range(N + 1) if y != self.YC]
        m = {"SIM": SIM, "CS3": CS3}[self.model]
        XC = YC = self.XC
        W = N + 1
        R = Region(0, 0, W, W)
        cols = Scope("cellcols", (Region(0, 0, XC, W), Region(XC + 1, 0, W - XC - 1, W)))
        rows = Scope("cellrows", (Region(0, 0, W, YC), Region(0, YC + 1, W, W - YC - 1)))
        strm, mid = Scope("stream", (Region(XC, 0, 1, W),)), Scope("mid", (Region(0, YC, W, 1),))
        reg = self.reg = ColorRegistry()
        arm = N // 2 + 1
        seg = lambda n: self.seg or best_segment(arm, n, m)
        # (the drafting layer's first packet: e', h' 80 f16)
        a_mc = row_multicast(R, reg, 40 if self.draft else A_WORDS, "A.mcast", root=XC, model=m, scope=rows)
        a_rd = column_reduce(R, reg, outputs(N, self.sparse), seg(A_TREE), "A.reduce", root=YC, model=m,
            root_owns=False, scope=cols)
        b_mc = column_multicast(R, reg, B_WORDS, "B.mcast", root=YC, model=m, scope=cols)
        b_rd = row_reduce(R, reg, 80 if self.ngram else B_N, seg(B_TREE), "B.reduce", root=XC, model=m, root_owns=False,
            scope=rows)
        n_rd = column_reduce(R, reg, N_N, arm if self.draft else seg(5), "norm.reduce", root=YC, model=m,
            root_owns=False, scope=strm)
        r_mc = column_multicast(R, reg, 8 if self.ngram else 4, "record.col", root=YC, model=m, scope=strm)
        m_rd = None if self.sparse else row_reduce(R, reg, M_N, seg(M_TREE), "mid.reduce", root=XC, model=m,
            root_owns=False, scope=mid)
        q_mc = row_multicast(R, reg, Q_N, "record.row", root=XC, model=m, scope=mid)
        # the router's logits from the west, from the east
        self.ga = reg.alloc("router.gather", 2, switchable=True, scope=mid)
        cx, cy = tuple(self.cell_x), tuple(self.cell_y)
        # down, up: a program of this region alone; gen/wafer.py chooses colors that are free on the whole way
        self.link = reg.alloc("link", 2) if self.sparse else ()
        self.ng_c = reg.alloc("ngram.words", 1)[0] if self.ngram else 0
        # a program of this region alone; gen/wafer.py chooses its own
        self.head_c = reg.alloc("head", 1)[0] if self.final else 0
        self.emb_c = reg.alloc("embed", 1)[0] if self.embed or self.draft else 0
        self.ring_c = reg.alloc("ring", 1)[0] if self.draft else 0
        assert self.sparse or not self.final
        assert not (self.embed and (self.ngram or self.sparse))
        assert not self.draft or (self.sparse and self.final and not self.embed)
        # names of the layout's constants: regions of several kinds may be in one program (gen/wafer.py)
        self.kind = "n" if self.ngram else "m" if self.draft else "f" if self.final else "s" if self.sparse else "g"
        q = self.pre = self.kind + "_"
        self.lines: Dict[str, Placed] = {p.name[2:]: p for p in (Placed(q + "amc", a_mc, cy),
            Placed(q + "ard", a_rd, cx), Placed(q + "bmc", b_mc, cx), Placed(q + "brd", b_rd, cy),
            Placed(q + "nrd", n_rd, (XC,)), Placed(q + "rmc", r_mc, (XC,)),
            *(() if self.sparse else (Placed(q + "mrd", m_rd, (YC,)),)), Placed(q + "qmc", q_mc, (YC,)))}
        self.check = check_routes(list(self.lines.values()))
        self._check_mid()
        self.res = self._resources()
        assert not set().union(*self.colors().values(),
            self.link) & set(LANE_COLORS), f"region {self.kind} uses a lane's color"

    def _check_mid(self):
        used: Dict[int, set] = {x: set() for x in range(self.RW)}
        for p in self.lines.values():
            for (x, y), c, _ in p.routes():
                if y == self.YC: used[x].add(c)
        for j, x in enumerate(self.cell_x):
            assert not side(self.N, j) or self.ga[side(self.N, j)[0]] not in used[x]
        assert not set(self.ga) & used[self.XC]

    def _resources(self) -> Dict[str, Dict[str, dict]]:
        out = {}
        r = PEResources()
        out["cell"] = dict(a_mc=multicast_resources(r, "amc", send=False), a_rd=reduce_resources(r, "ard"),
            b_mc=multicast_resources(r, "bmc", send=False), b_rd=reduce_resources(r, "brd"))
        out["cell"]["a_rd"]["more"] = r.task("more")
        r = PEResources()
        s = multicast_resources(r, "amc", recv=False)
        s["start"] = r.task("start")
        out["stream"] = dict(a_mc=s, b_rd=reduce_resources(r, "brd", out=False),
            n_rd=reduce_resources(r, "nrd", acc=not self.draft), r_mc=multicast_resources(r, "rmc", send=False))
        # (it hands nothing on)
        if self.draft:
            self.ho_res = dict(iq=r.iq("ho"), ut_in=r.ut("ho.in"), t_in=r.task("ho.in"), iq_ring=r.iq("ring"),
                ut_ring=r.ut("ring"), t_ring=r.task("ring"))
        else:
            self.ho_res = dict(iq=r.iq("ho"), oq=r.oq("ho"), ut_in=r.ut("ho.in"), ut_out=r.ut("ho.out"),
                t_in=r.task("ho.in"), t_out=r.task("ho.out"))
        if self.final: self.ho_res.update(oq_head=r.oq("head"), t_head=r.task("head"))
        r = PEResources()
        out["mid"] = dict(a_rd=reduce_resources(r, "ard", out=False), b_mc=multicast_resources(r, "bmc", recv=False),
            m_rd={} if self.sparse else reduce_resources(r, "mrd"), q_mc=multicast_resources(r, "qmc", send=False))
        self.ga_res = dict(oq=r.oq("ga"), ut=r.ut("ga"), t_own=r.task("ga.own"))
        self.w_res = dict(t1=r.task("w1"), t2=r.task("w2"), t3=r.task("w3"), t4=r.task("w4"))
        self.lk_res = dict(iq=r.iq("lk"), oq=r.oq("lk"), ut_in=r.ut("lk.in"), ut_out=r.ut("lk.out"),
            t_in=r.task("lk.in"), t_out=r.task("lk.out")) if self.sparse else {}
        self.ng_res = dict(iq=r.iq("ng"), ut=r.ut("ng"), t=r.task("ng")) if self.ngram else {}
        r = PEResources()
        out["router"] = dict(n_rd=reduce_resources(r, "nrd", out=False), r_mc=multicast_resources(r, "rmc", recv=False),
            m_rd={} if self.sparse else reduce_resources(r, "mrd", out=False),
            q_mc=multicast_resources(r, "qmc", recv=False))
        self.gr_res = dict(iq_w=r.iq("ga.w"), iq_e=r.iq("ga.e"), ut_w=r.ut("ga.w"), ut_e=r.ut("ga.e"),
            t_w=r.task("ga.w"), t_e=r.task("ga.e"))
        self.t_step = r.task("step")
        return out

    def to_json(self) -> dict:
        return dict(N=self.N, V=self.V, ex=self.ex, model=self.model, looped=self.looped, seg=self.seg,
            sparse=self.sparse, ngram=self.ngram, final=self.final, embed=self.embed, draft=self.draft,
            **({"rtr": True} if self.rtr else {}), colors=self.reg.table(), check=self.check, resources=self.res,
            segments={k: p.coll.info.get("segment") for k, p in self.lines.items()})

    @property
    def CR(self): return max(8, 2 * self.V)                            # positions in the convolution's ring

    # ---- layout text ----
    EXPORTS = (("hd", "[*]u32"), ("wx", "[*]u16"), ("wm", "[*]u16"), ("s", "[*]f32"), ("h", "[*]f32"),
        ("c32", "[*]f32"), ("z", "[*]f32"), ("cn", "[*]f32"), ("cb", "[*]f16"), ("dbg", "[*]f32"), ("stats", "[*]u32"))

    def layout(self, csl_dir: str, south=True, positions=24) -> str:
        """A program of this region alone; a sparse layer's has a row of testers behind its southern or northern edge"""
        at = self.place(south)
        x0 = at.x0
        ho = dict(recv=True, c_embed=self.emb_c, send=False, c_out=0,
            **(dict(c_ring=self.ring_c) if self.draft else {}))
        body = self.tiles(csl_dir, at, ho if self.embed or self.draft else None)
        lane = lambda x, y, c, rx, tx: f"@set_color_config({x}, {y}, @get_color({c}), {csl_route(Route(rx, (tx,)))});"
        ys = runs([at.xy(0, y)[1] for y in self.cell_y])
        testers = ([(x0 + self.RW, self.head_c, False, 8, x0 + self.XC)] if self.final
            else []) + ([(0, self.emb_c, True, 17, x0 + self.XC)] if self.embed or self.draft
            else []) + ([(1, self.ring_c, True, 65, x0 + self.XC)] if self.draft else [])
        lanes = []
        # the head lane's end east of the region, the embedding lane's start (and the ring's) west of it
        for x, c, src, L, xr in testers:
            # (the drafting layer: two messages a position)
            feed = f"\"{csl_dir}/../tests/chain_feed.csl\", .{{ .memcpy_params = memcpy.get_params({x}), .src = {csl_value(src)}, .c = {c}, .P = {positions * (2 if self.draft and L == 17 else 1)}, .L = {L}{', .Z = true' if self.draft else ''} }}"
            body += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x}, y, {feed}); }}" for a, b in ys]
            body += [f"  @set_tile_code({x}, {y}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({x}) }});"
                for y in range(self.RH + self.sparse) if y not in [at.xy(0, q)[1] for q in self.cell_y]]
            xs, xe = (xr, x) if not src else (x, xr)
            lanes += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {lane(xs, 'y', c, 'RAMP', 'EAST')} {lane(xe, 'y', c, 'WEST', 'RAMP')} for (@range(u16, {xs + 1}, {xe}, 1)) |x| {{ {lane('x', 'y', c, 'WEST', 'EAST')} }} }}"
                for a, b in ys]
        body += lanes  # (a PE's routes after its program)
        if self.sparse:
            ye = self.RH if south else 0
            d, u = self.link
            a, b = ("NORTH", "SOUTH") if south else ("SOUTH", "NORTH")
            body += [f"  @set_tile_code({x0 + self.XC}, {ye}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({x0 + self.XC}) }});"]
            body += [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{ @set_tile_code(x, {ye}, \"{csl_dir}/../tests/pool_stub.csl\", .{{ .memcpy_params = memcpy.get_params(x), .down = {d}, .up = {u}, .P = {positions} }}); "
                f"@set_color_config(x, {ye}, @get_color({d}), {csl_route(Route(a, ('RAMP',)))}); @set_color_config(x, {ye}, @get_color({u}), {csl_route(Route('RAMP', (a,)))}); }}"
                for xa, xb in runs([x0 + x for x in self.cell_x])]
            body += self.link_text(at, south, self.link, (at.xy(0, self.YC)[1] + 1, self.RH) if south
                else (1, at.xy(0, self.YC)[1]))
        if self.ngram:
            idle = f"\"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({self.RW}) }}"
            assert not self.sparse
            body += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({self.RW}, y, {idle}); }}"
                for a, b in ((0, self.YC), (self.YC + 1, self.RH))]
            body += [f"  @set_tile_code({self.RW}, {self.YC}, \"{csl_dir}/../tests/chain_feed.csl\", .{{ .memcpy_params = memcpy.get_params({self.RW}), .src = true, .c = {self.ng_c}, .P = {positions}, .L = {self.N} }});",
                f"  @set_color_config({self.RW}, {self.YC}, @get_color({self.ng_c}), {csl_route(Route('RAMP', ('WEST',)))});"]
        feeds = self.ngram or self.final or self.embed or self.draft
        # (the order of main: hs, ctl, tm)
        more = ((("lk", "[*]u32"), ("ctl", "[*]u32")) if self.sparse
            else ()) + ((("hs", "[*]u32"), *(() if self.sparse else (("ctl", "[*]u32"),)), ("tm", "[*]u32")) if feeds
            else ()) + (("mring", "[*]f32"),) * self.draft
        more = more + ((("rtw", "[*]u32"),) if self.rtr else ())
        return "\n".join([f"// GENERATED by models/qwen4/gen/region.py: N {self.N} V {self.V} experts {self.ex} of {self.E}{', sparse attention' if self.sparse else ''}. Do not edit.",
            f"// {self.check}; colors {self.reg.table()}", "", *self.header(),
            *self.frame(self.width, self.RH + self.sparse), *body, *self.tail(more)]) + "\n"

    @property
    # columns of testers west of the region in a program of its own
    def west(self): return 2 if self.draft else int(self.embed)
    @property
    def width(self): return self.west + self.RW + self.ngram + self.final       # of a program of its own

    def place(self, south=True):
        """where the region lies in a program of its own: behind the columns of testers of the lanes that come in"""
        return HERE if south and not self.west else Place(self.west, 0 if south else 1, self.RH, False)

    def colors(self) -> Dict[tuple, set]:
        """local PE -> the colors its router has for the region itself"""
        used: Dict[tuple, set] = {}
        for p in self.lines.values():
            for xy, c, _ in p.routes(): used.setdefault(xy, set()).add(c)
        for j, x in enumerate(self.cell_x):
            s = side(self.N, j)
            if s: used[(x, self.YC)].add(self.ga[s[0]])
        used[(self.XC, self.YC)].update(self.ga)
        if self.ngram:
            for x in range(self.RW): used[(x, self.YC)].add(self.ng_c)
        return used

    @staticmethod
    def frame(w: int, h: int) -> List[str]:
        return ["", f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {w}, .height = {h} }});", "",
            "layout {", f"  @set_rectangle({w}, {h});"]

    @classmethod
    def tail(cls, more=()) -> List[str]:
        return [f"  @export_name(\"{n}\", {t}, true);" for n, t in (*cls.EXPORTS,
            *more)] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]

    def header(self) -> List[str]:
        """Constants that do not depend on the layer. Arrays over x."""
        q = self.pre
        o = [p.cfg_arrays() for p in self.lines.values()]
        o += [f"const {q}{role}_{k}_res = {csl_struct(d)};" for role, rs in self.res.items() for k, d in rs.items()]
        o += [f"const {q}{n} = {csl_struct(d)};" for n, d in dict(ho_res=self.ho_res, ga_res=self.ga_res,
            gr_res=self.gr_res, w_res=self.w_res, lk_res=self.lk_res, ng_res=self.ng_res).items()]
        col = [None] * self.RW
        for j, x in enumerate(self.cell_x): col[x] = j
        sd = [side(self.N, col[x]) if col[x] is not None else None for x in range(self.RW)]
        arr = lambda n, ty, f: f"const {q}{n} = [{self.RW}]{ty}{{ " + ", ".join(csl_value(f(x))
            for x in range(self.RW)) + " };"
        return o + [arr("RT", "bool", lambda x: sd[x] is not None),
            arr("GA_LAST", "bool", lambda x: bool(sd[x]) and sd[x][1] == router_cols(self.N)),
            arr("GA_C", "u16", lambda x: self.ga[sd[x][0]] if sd[x] else 0),
            arr("GA_TAG", "u16", lambda x: self.E - 1 - router_experts(self.N, col[x]) if sd[x] else 0),
            f"const {q}LOOP: bool = " + csl_value(self.looped) + ";"]

    def tiles(self, csl_dir: str, at, ho=None, part="all", link=None) -> List[str]:
        """Programs and routes of the region placed at `at`. ho: the stream PEs' hand-offs, dict(recv, c_in, send,
        c_out). part: 'stream', the programs of the stream PEs alone, 'rest', everything else (gen/wafer.py:
        hand-offs differ from region to region, the rest does not; equal PEs share an image only if one statement of
        the layout places them). link: a sparse layer's two colors, down and up"""
        L, N = self.lines, self.N
        ho = ho or dict(recv=False, c_in=0, send=False, c_out=0)
        if self.final and "c_head" not in ho: ho = dict(ho, c_head=self.head_c)
        if self.draft and "c_ring" not in ho: ho = dict(ho, c_ring=self.ring_c)
        f32 = lambda v: repr(float(np.float32(v)))

        q = self.pre
        ng = f", .NGRAM = {csl_value(self.ngram)}" + (", .FIN = true" if self.final
            else ", .FIN = false") + (", .DRAFT = true" if self.draft else "")

        def tile(prog, role, args, extra, x="x", y="y"):
            a = ", ".join(f".{k} = {q + v if v.endswith(('_recv', '_send')) else v}, .{k}_res = {q}{role}_{k}_res"
                for k, v in args.items())
            return f"@set_tile_code({at.x(x)}, {at.y(y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}), .SP = {csl_value(self.sparse)}{ng}, .LOOP = {q}LOOP, {a}{extra} }});"
        cell = tile("cell", "cell", dict(a_mc="amc_recv", a_rd=L["ard"].cfg("y"), b_mc="bmc_recv",
            b_rd=L["brd"].cfg("x")),
            f", .EX = {self.ex}, .RT = {q}RT[x], .V = {self.V}, .AO = {outputs(N, self.sparse)}"
            + (f", .RTR = true, .NRT = {self.NRT}" if self.rtr else ""))
        stream = tile("stream", "stream", dict(a_mc="amc_send", b_rd=L["brd"].root_cfg(), n_rd=L["nrd"].cfg("y"),
            r_mc="rmc_recv"), f", .ho = {csl_struct(ho)}, .ho_res = {q}ho_res", x=self.XC)
        mid = tile("mid", "mid", dict(a_rd=L["ard"].root_cfg(), b_mc="bmc_send", m_rd=".{}" if self.sparse
            else L["mrd"].cfg("x"), q_mc="qmc_recv"),
            f", .AO = {outputs(N, self.sparse)}, .HG = {head_gates(N)}, .CR = {self.CR}, .ga = .{{ .on = {q}RT[x], .last = {q}GA_LAST[x], .c = {q}GA_C[x], .tag = {q}GA_TAG[x], .mask = {self.E - 1} }}, .ga_res = {q}ga_res, .w_res = {q}w_res, .lk_c = .{{ {', '.join(f'.{k} = {c}' for k, c in zip(('down', 'up'), link or self.link))} }}, .lk_res = {q}lk_res, .ng_c = {self.ng_c}, .ng_res = {q}ng_res",
            y=self.YC)
        gr = csl_struct(dict(c_w=self.ga[0], c_e=self.ga[1]))
        router = tile("router", "router", dict(n_rd=L["nrd"].root_cfg(), r_mc="rmc_send", m_rd=".{}" if self.sparse
            else L["mrd"].root_cfg(), q_mc="qmc_send"),
            f", .E = {self.E}, .NG = {router_cols(N)}, .M1 = {f32(1 / (16 * N))}, .MN = {f32(1 / N)}, .RN = {f32(1 / math.sqrt(N))}, .RD = {f32(1 / math.sqrt(16 * N))}, .ga = {gr}, .ga_res = {q}gr_res, .t_step_id = {self.t_step}",
            x=self.XC, y=self.YC)
        o = []
        for ya, yb in runs(self.cell_y):
            o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{")
            if part != "stream":
                o += [f"    for (@range(u16, {xa}, {xb}, 1)) |x| {{ {cell} }}" for xa, xb in runs(self.cell_x)]
            o += ([f"    {stream}"] if part != "rest" else []) + ["  }"]
        if part == "stream": return o
        o += [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{ {mid} }}" for xa, xb in runs(self.cell_x)] + ["  " + router]
        lines = [p.route_loops(at=at) for k, p in L.items()
            if not (self.rtr and k in CELL_LINES)] + ([self._own_routes_of_others(at)] if self.rtr else [])
        return o + lines + self._gather_routes(at) + (self._words_routes(at) if self.ngram else [])

    def link_text(self, at, south: bool, colors, rows) -> List[str]:
        """The links of the region's cell columns: from the mid PEs through the PEs of the wafer rows `rows` (from, to)
        to the next PE, which is the link's end, and back. south: on the wafer. The end's own routes are not set
        here."""
        d, u = colors
        a, b = ("NORTH", "SOUTH") if south else ("SOUTH", "NORTH")
        put = lambda y, c, rx, tx: f"@set_color_config({at.x('x')}, {y}, @get_color({c}), {csl_route(Route(rx, (tx,)))});"
        y0 = at.xy(0, self.YC)[1]
        return [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{ {put(y0, d, 'RAMP', b)} {put(y0, u, b, 'RAMP')} for (@range(u16, {rows[0]}, {rows[1]}, 1)) |y| {{ {put('y', d, a, b)} {put('y', u, b, a)} }} }}"
            for xa, xb in runs(self.cell_x)]

    def _cell_routes(self, at):
        """{(local x, y) of a cell: [(colour, route on the wafer)]} of the region's own cell lines"""
        cx, cy, out = set(self.cell_x), set(self.cell_y), {}
        for k in CELL_LINES:
            for (x, y), col, rt in self.lines[k].routes():
                if x in cx and y in cy: out.setdefault((x, y), []).append((col, at.route(rt)))
        return out

    @property
    def NRT(self) -> int:
        """route words of a cell: the most colours of the region's own lines that one cell routes"""
        if not hasattr(self, "_nrt"): self._nrt = max(len(v) for v in self._cell_routes(HERE).values())
        return self._nrt

    def route_words(self, at=HERE):
        """u32 [row r][column c][NRT] (csl/cell.csl rtw): config register 0x7c00 + colour in the low half, its value in
        the high half (0: none); at: where the region lies (mirrored: north and south swap)"""
        w = np.zeros((self.N, self.N, self.NRT), np.uint32)
        rs = self._cell_routes(at)
        for c, x in enumerate(self.cell_x):
            for r, y in enumerate(self.cell_y):
                for i, (col, rt) in enumerate(rs[(x, y)]): w[r, c, i] = (0x7C00 + col) | route_value(rt) << 16
        return w

    def _own_routes_of_others(self, at) -> str:
        """the cell lines' routes at PEs that are not cells (the stream column, the mid row): the cells set theirs at
        run time"""
        o = ["  // the cells' own lines where they cross the stream column and the mid row (the cells set theirs at run time: rtw)"]
        for k in CELL_LINES:
            P = self.lines[k]
            c = P.coll
            base = c.region.x0 if c.axis == "x" else c.region.y0
            cells_along, cells_across = (set(self.cell_x), set(self.cell_y)) if c.axis == "x" else (set(self.cell_y),
                set(self.cell_x))
            across = "y" if c.axis == "x" else "x"
            for i, q in enumerate(c.positions):
                qs = [v for v in P.ortho if v not in cells_across] if base + i in cells_along else list(P.ortho)
                for a, b in runs(qs):
                    for col, rt in sorted(q.routes.items()):
                        xy = f"{at.x(base + i)}, {at.y(across)}" if c.axis == "x" else f"{at.x(across)}, {at.y(base + i)}"
                        o.append(f"  for (@range(u16, {a}, {b}, 1)) |{across}| {{ @set_color_config({xy}, @get_color({col}), {csl_route(at.route(rt))}); }}")
        return "\n".join(o)

    def _words_routes(self, at) -> List[str]:
        o = ["  // the n-gram block's words, from the east: every mid PE hears all of them, the counter in its router lets word (column) of N through"]
        for j, x in enumerate(self.cell_x):
            f = f".filter = .{{ .kind = .{{ .counter = true }}, .count_data = true, .count_control = false, .init_counter = {(self.N - j) % self.N}, .max_counter = 0, .limit1 = {self.N - 1} }}"
            o.append(f"  @set_color_config({at.x(x)}, {at.y(self.YC)}, @get_color({self.ng_c}), .{{ .routes = .{{ .rx = .{{EAST}}, .tx = .{{RAMP{', WEST' if x else ''}}} }}, {f} }});")
        return o + [f"  @set_color_config({at.x(self.XC)}, {at.y(self.YC)}, @get_color({self.ng_c}), .{{ .routes = .{{ .rx = .{{EAST}}, .tx = .{{WEST}} }} }});"]

    def _gather_routes(self, at) -> List[str]:
        put = lambda x, c, rx, tx: f"@set_color_config({at.x(x)}, {at.y(self.YC)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
        o = ["  // the router's logits, to the stream column: the PEs' own first, then, after their control wavelet, the outer PEs' (csl/mid.csl)"]
        for s, (step, rx, tx) in enumerate(((-1, "WEST", "EAST"), (1, "EAST", "WEST"))):
            c = self.ga[s]
            o.append("  " + put(self.XC, c, rx, "RAMP"))
            NG = router_cols(self.N)
            for d in range(1, NG + 1):
                more = f", .switches = .{{ .pos1 = .{{ .rx = {rx} }}, .pop_mode = .{{ .always_pop = true }} }}" if d < NG else ""
                o.append(f"  @set_color_config({at.x(self.XC + step * d)}, {at.y(self.YC)}, @get_color({c}), .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{{tx}}} }}{more} }});")
        return o


def plan_from_json(d: dict) -> RegionPlan:
    return RegionPlan(d["N"], d["V"], d["ex"], d["model"], d["looped"], d["seg"], d.get("sparse", False),
        d.get("ngram", False), d.get("final", False), d.get("embed", False), d.get("draft", False), d.get("rtr", False))


def compile_args(plan: RegionPlan, fabric: str = "", channels: int = 1) -> List[str]:
    assert 2 * channels <= plan.RH, f"{channels} host channels need at least {2 * channels} rows"
    return ["--arch=wse3", f"--fabric-dims={fabric or f'{plan.width + 7},{plan.RH + plan.sparse + 2}'}",
        "--fabric-offsets=4,1", "--memcpy", f"--channels={channels}"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, required=True)
    p.add_argument("--V", type=int, default=8)
    p.add_argument("--ex", type=int, default=0, help="experts held (tests: a smaller power of two)")
    p.add_argument("--model", default="SIM", choices=["SIM", "CS3"])
    p.add_argument("--seg", type=int, default=0, help="tests: segment length of the trees")
    p.add_argument("--looped", action="store_true", help="as in the closed loop (size checks)")
    p.add_argument("--ngram", action="store_true", help="the n-gram block before the layer")
    p.add_argument("--final", action="store_true", help="the final mixer behind it (with --sparse)")
    p.add_argument("--embed", action="store_true", help="the embedding lane comes in")
    p.add_argument("--draft", action="store_true", help="the drafting layer M (sparse, the final mixer)")
    p.add_argument("--rtr", action="store_true", help="the cells set their own lines' routes at run time")
    p.add_argument("--sparse", action="store_true", help="a layer with sparse attention")
    p.add_argument("--link", default="S", choices=["N", "S"], help="its link leaves to the north or the south")
    p.add_argument("--out", required=True, help="build directory, relative to the repository root")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--fabric", default="")
    p.add_argument("--channels", type=int, default=1)
    a = p.parse_args()
    plan = RegionPlan(a.N, a.V, a.ex, a.model, a.looped, a.seg, a.sparse or a.draft, a.ngram, a.final or a.draft,
        a.embed, a.draft, a.rtr)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(plan.layout(os.path.relpath(ROOT / "models/qwen4/csl", d), a.link == "S"))
    (d / "plan.json").write_text(json.dumps(dict(plan.to_json(), link=a.link), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **plan.check, colors=len(plan.reg.used()), segments=plan.to_json()["segments"])))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *compile_args(plan, a.fabric, a.channels), "-o",
            f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
