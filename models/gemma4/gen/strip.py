"""The vocabulary strip beside the regions: embedding, head, token loop (docs/design.md section 8), and the way to the drafter's array (section 13).

    python3 models/gemma4/gen/strip.py --H 8 --height 100 --nt 8 --draft 6:64:16 --out build/strip [--compile]          alone, with stubs in place of the first and the last region's stream PEs, for the simulator

Columns, west to east: TC = hidden / 64 of vocabulary PEs (csl/table.csl), the pick column (csl/pick.csl, with the driver in row yd) and the merge column (csl/merge.csl). Every row holds the embedding rows of
NT tokens, 64 values in each vocabulary PE, but for the driver's row, row RH (csl/hroot.csl) and the rows of the drafter's array, whose cells take the vocabulary columns' place there.

Embedding: [token, tag] from the driver west along its row and up and down every column; the column reduce brings the token's 64 values to row RE, from where four lanes of 16 values go to four stream
  PEs of the first region: along the column to the stream PE's row, then west. The rows of the stream PEs nearer to RE belong to columns nearer to the region, so a lane never meets another column's.
Head: stream PE i of the last region sends 16 f16 along its row to the merge column, where those of four stream PEs are joined; the 64 go back west to column i / 4 and along it to row RH, the root
  of the column's multicast. Here the rows nearer to RH belong to columns farther from the region. The logits are summed along the rows; the pick column finds the largest.
Pick column: from both ends toward the driver. n = number of rows with tokens between a PE and the driver; the PE at n sends to n - R^q, q = the number of times R divides n (2 at most), so it takes about 2 R steps and
  the way. Colors: two per q, in turn.
The drafter's array (gen/drafter.py) lies between RE and RH, its relay column just west of the strip. Column c is its lane c: from RE down to the array's cell row c, from RH up to the c-th from below and
  back, west to the relay column. The columns nearer to the relays turn off first, so lanes never cross, and the ways down and up can share a color. The ids turn off to its root in its middle row.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope, _compact, _multicast, _reduce, best_segment, csl_route, csl_struct,  # noqa: E402
                                       csl_value, expand_skips, multicast_resources, reduce_resources, row_reduce)
from framework.gen.emit import Place, Placed, RouteMap, check_routes, runs            # noqa: E402
from framework.gen.simulator import cslc_args                                  # noqa: E402
from models.gemma4.gen.drafter import BITS, DrafterPlan                       # noqa: E402

D = 64                                                  # hidden values of a vocabulary PE
R = 9                                                   # radix of the pick column
PMAX, LMAX, GMAX = 4096, 2048, 24
OWN = 24                                                # values of the drafter's head in a vocabulary PE
SCALE = 53.0


class Strip:
    """H: cell rows of a region (TC = H / 4); x0: the strip's first column; first, last: (x of the stream column, [y of stream PE i]) of the first and the last region; lanes: colors free on the ways
    through the regions, dict(s=[4], l=[1]); rows: (RE, RH, yd); tag_i: the stream PE of the first region that takes the tag; draft: None or the drafter's array, dict(west, rows, slots, y0: its first row, kv: colors of the
    trains of keys and values, if somebody sends them)."""

    def __init__(self, H, x0, height, nt, first, last, rows, lanes, tag_i, model="CS3", draft=None, limit=1 << 18, looped=True):
        m = {"SIM": SIM, "CS3": CS3}[model]
        assert H % 4 == 0 and nt <= 256
        self.H, self.x0, self.height, self.NT, self.first, self.last, self.lanes, self.tag_i, self.limit = H, x0, height, nt, first, last, lanes, tag_i, limit
        self.RE, self.RH, self.yd = rows
        assert len({self.RE, self.RH, self.yd}) == 3 and 0 < self.yd < height - 1
        self.TC = H // 4
        self.XP, self.XM = x0 + self.TC, x0 + self.TC + 1
        self.width = self.TC + 2
        self.zone = range(draft["y0"], draft["y0"] + draft["rows"] + 1) if draft else range(0)
        assert not draft or self.RE < self.zone[0] and self.zone[-1] < min(self.RH, self.yd)
        self.empty = {self.yd, self.RH, *self.zone}                                                    # rows without tokens
        self.token_rows = [y for y in range(height) if y not in self.empty]
        self.arms = [y for y in self.token_rows if y < self.yd][::-1], [y for y in self.token_rows if y > self.yd]              # of the pick column, from the driver on
        assert self.RE in self.token_rows and all(self.arms)
        self._rows()
        TB, PK = Region(x0, 0, self.TC, height), Region(self.XP, 0, 1, height)
        MG = Region(self.XM, 0, 1, height)
        table, pick, rowsc = Scope("table", (TB,)), Scope("pick", (PK,)), Scope("rows", (TB, PK))
        reg = self.reg = ColorRegistry()
        reg.hold("lanes.s", lanes["s"], table)
        reg.hold("lanes.l", lanes["l"], Scope("wide", (TB, PK, MG)))
        self.c_id = reg.alloc("id", scope=rowsc)[0]
        self.l2 = reg.alloc("merged", scope=Scope("wide2", (TB, PK, MG)))[0]
        S = best_segment(max(self.RE, height - 1 - self.RE) + 1 - len(self.zone), D, m)
        x_mc = self._line(lambda r, root: _multicast("head.mcast", r, "y", reg, 1 + D // 2, root, m, scope=table), TB, self.RH, self.zone)
        r_rd = row_reduce(Region(x0, 0, self.TC + 1, height), reg, nt, "auto", "logits.reduce", root=self.TC, model=m, root_owns=False, scope=rowsc)
        e_rd = self._line(lambda r, root: _reduce("embed.reduce", r, "y", reg, D, S, root, m, True, table), TB, self.RE, (*self.zone, self.RH))
        self.pc = reg.alloc("pick", 6, scope=pick)
        self.kc = reg.alloc("kind", scope=rowsc)[0]
        self.mc = reg.alloc("merge.chain", 2, scope=Scope("merge", (MG,)))
        cols = tuple(range(x0, x0 + self.TC))
        self.lines = {p.name: p for p in (Placed("vx", x_mc, cols, var_n=False), Placed("vr", r_rd, tuple(self.token_rows), var_n=False), Placed("ve", e_rd, cols, var_n=False))}
        self.draft = None
        if draft:
            self.dl = reg.alloc("drafter.in", scope=table)[0], reg.alloc("drafter.out", scope=table)[0]
            cross = {c for n in ("vx", "ve") for y in self.zone for c in self.lines[n].coll.positions[y].routes}
            self.draft = DrafterPlan(draft["west"] + self.TC, draft["rows"], self.TC, draft["west"], tuple(draft["slots"]), model, looped, x0 - 1 - draft["west"], self.zone[0], tuple(cross),
                                     (*self.dl, self.c_id, *draft.get("kv", ())))
            self.xr = x0 - 1
        self.resources()
        self.map = self._free_routes()
        self.check = self._check()

    @staticmethod
    def _line(make, region, root, skip):
        """A collective along the columns of `region` that the rows `skip` only pass on"""
        skip = sorted(skip)
        r, phys = _compact(region, "y", skip)
        return expand_skips(make(r, phys.index(root)), skip, region)

    # ---- geometry ----
    def _rows(self):
        """The rule that keeps the lanes apart (see above)."""
        ye, yh = self.first[1], self.last[1]
        assert len(ye) == len(yh) == self.H
        de, dh = [abs(y - self.RE) for y in ye], [abs(y - self.RH) for y in yh]
        assert de == sorted(de) and dh == sorted(dh, reverse=True) and (max(ye) < self.RE or min(ye) > self.RE) and (max(yh) < self.RH or min(yh) > self.RH), "rows RE, RH on the wrong side of the stream PEs"
        for ys in (ye, yh): assert all(abs(ys[i] - ys[i - 1]) == 1 for i in range(self.H) if i % 4), "four stream PEs are not neighbours"

    def lo(self, y):
        """First token of row y"""
        return 0xFFFFFFFF if y in self.empty else self.NT * self.token_rows.index(y)

    def lane_rows(self, c):
        """Rows of the array that belong to column c: of the embedding, of the hidden vectors"""
        q = self.draft
        return q.y0 + q.cell_y[c], q.y0 + q.cell_y[q.rows - 1 - c]

    @property
    def tokens(self): return self.NT * len(self.token_rows)

    # ---- pick column ----
    def arm(self, y): s = int(y > self.yd); return s, self.arms[s].index(y)
    def arm_len(self, s): return len(self.arms[s])
    def y_of(self, s, n): return self.arms[s][n]

    @staticmethod
    def level(n): return 2 if n % R ** 2 == 0 else 1 if n % R == 0 else 0

    def pick_out(self, s, n):
        """(target n or None for the driver, color)"""
        if n == 0: return None, self.pc[0] if s == 0 else self.pc[2]
        q = self.level(n)
        return n - R ** q, self.pc[2 * q + n // R ** q % 2]

    def pick_in(self, s, n):
        """color per input q = 0 .. 2, or None"""
        out = []
        for q in range(3):
            m = n + R ** q
            out.append(self.pick_out(s, m)[1] if m < self.arm_len(s) and self.level(m) == q and (n % R ** q == 0) else None)
        return out

    # ---- routes that are not line collectives ----
    def _free_routes(self) -> RouteMap:
        m = RouteMap()
        x0, XP, XM = self.x0, self.XP, self.XM
        v = lambda a, b: "SOUTH" if b > a else "NORTH"
        opp = dict(NORTH="SOUTH", SOUTH="NORTH", EAST="WEST", WEST="EAST")

        def way(pts, c, who):
            """a stream through PEs pts (neighbours), RAMP to RAMP"""
            d = [("EAST" if b[0] > a[0] else "WEST") if a[1] == b[1] else v(a[1], b[1]) for a, b in zip(pts, pts[1:])]
            for i, p in enumerate(pts): m.add(*p, c, Route("RAMP" if i == 0 else opp[d[i - 1]], ("RAMP" if i == len(pts) - 1 else d[i],)), who)
        line = lambda a, b: list(range(a, b, 1 if b > a else -1)) + [b]
        self.ways = []
        # id
        m.add(XP, self.yd, self.c_id, Route("RAMP", ("WEST",)), "id")
        for c in range(self.TC):
            for y in range(self.height):
                if y == self.yd: r = Route("EAST", ("RAMP", "NORTH", "SOUTH") + (("WEST",) if c else ()))
                else:
                    on, back = ("NORTH", "SOUTH") if y < self.yd else ("SOUTH", "NORTH")
                    here = ("RAMP",) if y not in self.zone and y != self.RH else ("WEST",) if self.draft and c == 0 and y == self.draft.y0 + self.draft.yx else ()
                    r = Route(back, here + ((on,) if 0 < y < self.height - 1 else ()))
                m.add(x0 + c, y, self.c_id, r, "id")
        if self.draft: m.add(self.xr, self.draft.y0 + self.draft.yx, self.c_id, Route("EAST", ("RAMP",)), "id")
        # the kinds of the head's packets: the last PE of row RH to the others and, by the pick column, to the driver
        for x in range(x0, x0 + self.TC): m.add(x, self.RH, self.kc, Route("RAMP", ("WEST", "EAST") if self.TC > 1 else ("EAST",)) if x == x0 + self.TC - 1 else Route("EAST", ("RAMP",) + (("WEST",) if x > x0 else ())), "kind")
        on = v(self.RH, self.yd)
        m.add(XP, self.RH, self.kc, Route("WEST", (on,)), "kind")
        for y in line(self.RH, self.yd)[1:]: m.add(XP, y, self.kc, Route(opp[on], ("RAMP",) if y == self.yd else (on,)), "kind")
        for c in range(self.TC) if self.draft else ():
            ye, yh = self.lane_rows(c)
            x = x0 + c
            down, up = [(x, self.RE), (x, ye), (self.xr, ye)], [(x, self.RH), (x, yh), (self.xr, yh)]
            for pts, col, who in ((down, self.dl[0], "to the drafter"), (up, self.dl[0], "to the drafter"), (up[::-1], self.dl[1], "from the drafter")):
                way([q for a, b in zip(pts, pts[1:]) for q in ([(k, a[1]) for k in line(a[0], b[0])] if a[1] == b[1] else [(a[0], k) for k in line(a[1], b[1])])[:-1]] + [pts[-1]], col, who)
                self.ways.append(("d", c, pts, col))
        for i in range(self.H):
            c, k = divmod(i, 4)
            # the embedding's lanes (the part in the strip and through the region to the stream PE)
            y, col = self.first[1][i], self.lanes["s"][k]
            way([(x0 + c, q) for q in line(self.RE, y)] + [(x, y) for x in line(x0 + c, self.first[0])[1:]], col, "lane")
            self.ways.append(("s", i, [(x0 + c, self.RE), (x0 + c, y), (self.first[0], y)], col))
            y = self.last[1][i]
            way([(x, y) for x in line(self.last[0], XM)], self.lanes["l"][0], "to merge")
            self.ways.append(("l", i, [(self.last[0], y), (XM, y)], self.lanes["l"][0]))
            if k: way([(XM, y), (XM, self.last[1][i - 1])], self.mc[k % 2], "merge"); self.ways.append(("m", i, [(XM, y), (XM, self.last[1][i - 1])], self.mc[k % 2]))
            else: way([(x, y) for x in line(XM, x0 + c)] + [(x0 + c, q) for q in line(y, self.RH)[1:]], self.l2, "merged"); self.ways.append(("h", i, [(XM, y), (x0 + c, y), (x0 + c, self.RH)], self.l2))
        for s in (0, 1):
            for n in range(self.arm_len(s)):
                to, col = self.pick_out(s, n)
                a, b = self.y_of(s, n), self.yd if to is None else self.y_of(s, to)
                way([(XP, q) for q in line(a, b)], col, "pick")
                self.ways.append(("p", n, [(XP, a), (XP, b)], col))
        return m

    def _check(self):
        """No color twice on a PE, over the lines and the free routes; nothing outside the strip but the lanes' own part."""
        c = check_routes(list(self.lines.values()))
        for p in self.lines.values():
            for xy, col, _ in p.routes(): assert col not in self.map.at.get(xy, {}), (p.name, xy, col)
        assert set(self.map.trace(self.XP, self.yd, self.c_id)) == {(self.x0 + i, y) for i in range(self.TC) for y in range(self.height) if y not in self.zone and y != self.RH} | ({(self.xr, self.draft.y0 + self.draft.yx)} if self.draft else set())
        if self.draft:
            used = {}
            for p in self.lines.values():
                for xy, col, _ in p.routes(): used.setdefault(xy, set()).add(col)
            for xy, d in self.map.at.items(): used.setdefault(xy, set()).update(d)
            for xy, col in self.draft.colors():
                assert col not in used.setdefault(xy, set()), ("the drafter's array", xy, col)
                used[xy].add(col)
        return dict(c, free_routes=sum(len(v) for v in self.map.at.values()), most=max(len(v) for (x, _), v in self.map.at.items() if x >= self.x0))

    # ---- queues, tasks ----
    def resources(self):
        r = PEResources()
        t = dict(r_rd=reduce_resources(r, "vr"), e_rd=reduce_resources(r, "ve"), x_mc=multicast_resources(r, "vx"))
        self.table_res = t
        oq = [r.oq(f"ln{k}") for k in range(3)] + [t["x_mc"]["oq"], t["e_rd"]["oq"]]                 # (the root of the embedding is not that of the head's packets, and passes no sums on)
        self.t_res = dict(iq_id=r.iq("id"), ut_id=r.ut("id"), t_id=r.task("id"), t_go=r.task("go"))
        uts = [r.ut("ln0"), r.ut("ln1"), t["e_rd"]["ut"], self.t_res["ut_id"]]                       # (free when the lanes go out: the id is in and the reduce is over)
        self.ln_res = dict(oq=oq, ut=uts, t=[r.task(f"ln{k}") for k in range(5)])
        r = PEResources()
        self.h_res = {**{f"iq_{k}": r.iq(k) for k in "tdk"}, **{f"oq_{k}": r.oq(k) for k in "xhk"}, **{f"ut_{k}": r.ut(k) for k in "tdkxh"}, **{f"t_{k}": r.task(k) for k in "tdkxh"}}
        r = PEResources()
        self.pick_res = dict(r_rd=reduce_resources(r, "vr", out=False))
        self.p_res = dict(iq=[r.iq(f"in{k}") for k in range(3)], ut=[r.ut(f"in{k}") for k in range(3)], t=[r.task(f"in{k}") for k in range(3)], oq=r.oq("out"), ut_out=r.ut("out"), t_out=r.task("out"))
        r = PEResources()
        self.m_res = dict(iq_own=r.iq("own"), iq_chain=r.iq("chain"), oq=r.oq("out"), **{f"ut_{k}": r.ut(k) for k in ("own", "chain", "out")}, **{f"t_{k}": r.task(k) for k in ("own", "chain", "out")})
        r = PEResources()
        self.d_res = dict(oq_id=r.oq("id"), **{f"iq_{k}": r.iq(k) for k in "nsk"}, **{f"ut_{k}": r.ut(k) for k in ("id", "n", "s", "k")}, **{f"t_{k}": r.task(k) for k in ("id", "n", "s", "k", "go")})

    # ---- text ----
    EXPORTS = (("w", "[*]u16"), ("ctl", "[*]u32"), ("stats", "[*]u32"), ("prompt", "[*]u32"), ("cnt", "[*]u32"), ("log", "[*]u32"), ("own", "[*]u16"))

    def header(self):
        arr = lambda v: "{ " + ", ".join(csl_value(x) for x in v) + " }"
        o = [p.cfg_arrays() for p in self.lines.values()]
        o += [f"const vt_{k}_res = {csl_struct(v)};" for k, v in self.table_res.items()]
        H = self.height
        has = [[False] * 3 if y in self.empty else [c is not None for c in self.pick_in(*self.arm(y))] for y in range(H)]
        col = [[0] * 3 if y in self.empty else [c or 0 for c in self.pick_in(*self.arm(y))] for y in range(H)]
        for q in range(3):
            o.append(f"const PK_H{q} = [{H}]bool{arr(h[q] for h in has)};")
            o.append(f"const PK_C{q} = [{H}]u16{arr(h[q] for h in col)};")
        o.append(f"const PK_OUT = [{H}]u16{arr(0 if y in self.empty else self.pick_out(*self.arm(y))[1] for y in range(H))};")
        return o + (self.draft.header() if self.draft else [])

    def first_colors(self, RH, rows):
        """Color of the lane to the stream PE at local y of the first region, for its hand-off in: [RH]"""
        c = [0] * RH
        for i, y in enumerate(rows): c[y] = self.lanes["s"][i % 4]
        return c

    def body(self, d):
        """Tile code, then routes. d: directory of the CSL files, as the layout sees it."""
        x0, XP, XM, H, NT = self.x0, self.XP, self.XM, self.height, self.NT
        A = lambda v: f"[{len(v)}]u16{{ " + ", ".join(str(x) for x in v) + " }"
        mp = lambda x: f".memcpy_params = memcpy.get_params({x})"
        off = csl_struct(dict(on=False))
        o = ["  // ---------------- the vocabulary strip"]

        def table(y, rowcfg, ln):
            return (f"@set_tile_code(x, {y}, \"{d}/table.csl\", .{{ {mp('x')}, .NT = {NT}, .SCALE = {SCALE}, .DRAFT = {BITS['draft']}, .c_id = {self.c_id}, .x_mc = vx_recv, .x_mc_res = vt_x_mc_res, "
                    f".r_rd = {rowcfg}, .r_rd_res = vt_r_rd_res, .e_rd = {self.lines['ve'].cfg(str(y))}, .e_rd_res = vt_e_rd_res, .ln = {ln}, "
                    f".ln_res = .{{ .oq = {A(self.ln_res['oq'])}, .ut = {A(self.ln_res['ut'])}, .t = {A(self.ln_res['t'])} }}, .res = {csl_struct(self.t_res)} }});")
        row = self.lines["vr"].cfg(f"x - {x0}" if x0 else "x")
        none = f".{{ .is_reduce = true, .n = {NT}, .acc = false, .fwd = false, .out = false, .c_acc = 0, .c_fwd = 0, .c_out = 0 }}"
        for a, b in runs([y for y in self.token_rows if y != self.RE]):
            o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ for (@range(u16, {x0}, {x0 + self.TC}, 1)) |x| {{ {table('y', row, off)} }} }}")
        o.append(f"  for (@range(u16, {x0}, {x0 + self.TC}, 1)) |x| {{ {table(self.yd, none, off)} }}")
        ic, ik = divmod(self.tag_i, 4)
        ln = f".{{ .on = true, .c = {A((*self.lanes['s'], self.dl[0] if self.draft else self.kc))}, .tag = if (x == {x0 + ic}) @as(u16, {ik}) else @as(u16, 4) }}"
        o.append(f"  for (@range(u16, {x0}, {x0 + self.TC}, 1)) |x| {{ {table(self.RE, row, ln)} }}")
        hc = csl_struct(dict(target=self.l2, draft=self.dl[1] if self.draft else 0, to_draft=self.dl[0] if self.draft else 0, kind=self.kc, x=self.lines["vx"].coll.colors[0]))
        o.append(f"  for (@range(u16, {x0}, {x0 + self.TC}, 1)) |x| {{ @set_tile_code(x, {self.RH}, \"{d}/hroot.csl\", .{{ {mp('x')}, .DECIDER = x == {x0 + self.TC - 1}, .HAS = {csl_value(bool(self.draft))}, .c = {hc}, .res = {csl_struct(self.h_res)} }}); }}")
        if self.draft: o += self.draft.body(d, Place(self.draft.x0, self.draft.y0))
        pc = ".{ .out = PK_OUT[y], .in = [3]u16{ PK_C0[y], PK_C1[y], PK_C2[y] }, .has = [3]bool{ PK_H0[y], PK_H1[y], PK_H2[y] } }"
        pr = self.p_res
        ps = f".{{ .iq = {A(pr['iq'])}, .ut = {A(pr['ut'])}, .t = {A(pr['t'])}, .oq = {pr['oq']}, .ut_out = {pr['ut_out']}, .t_out = {pr['t_out']} }}"
        for a, b in runs(self.token_rows):
            o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({XP}, y, \"{d}/pick.csl\", .{{ {mp(XP)}, .NT = {NT}, .r_rd = {self.lines['vr'].root_cfg()}, .r_rd_res = {csl_struct(self.pick_res['r_rd'])}, "
                     f".c = {pc}, .res = {ps} }}); }}")
        dc = dict(id=self.c_id, n=self.pc[0], s=self.pc[2], kind=self.kc)
        o.append(f"  @set_tile_code({XP}, {self.yd}, \"{d}/driver.csl\", .{{ {mp(XP)}, .PMAX = {PMAX}, .LMAX = {LMAX}, .GMAX = {GMAX}, .LIMIT = {self.limit}, .HAS = {csl_value(bool(self.draft))}, .BIT = {csl_struct(BITS)}, "
                 f".c = {csl_struct(dc)}, .res = {csl_struct(self.d_res)} }});")
        idle = lambda x, a, b: f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x}, y, \"{d}/idle.csl\", .{{ {mp(x)} }}); }}"
        for a, b in runs([*self.zone, self.RH]): o.append(idle(XP, a, b))
        for i, y in enumerate(self.last[1]):
            k = i % 4
            c = dict(own=self.lanes["l"][0], chain=self.mc[(k + 1) % 2], out=self.mc[k % 2] if k else self.l2)
            o.append(f"  @set_tile_code({XM}, {y}, \"{d}/merge.csl\", .{{ {mp(XM)}, .K = {k}, .c = {csl_struct(c)}, .res = {csl_struct(self.m_res)} }});")
        for a, b in runs([y for y in range(H) if y not in self.last[1]]): o.append(idle(XM, a, b))
        o += [p.route_loops() for p in self.lines.values()]
        return o + self._route_text()

    def _route_text(self):
        """The free routes: the id's tree and the head's order as loops, every way as its straight pieces."""
        put = lambda x, y, c, r: f"@set_color_config({x}, {y}, @get_color({c}), {csl_route(r)});"
        o = ["  // free routes of the strip"]
        done = set()

        def rect(xs, ys, c):
            """one route for a rectangle of PEs, taken from the map"""
            rs = {self.map.at[(x, y)][c] for x in xs for y in ys}
            assert len(rs) == 1, (c, rs)
            done.update((x, y, c) for x in xs for y in ys)
            r = rs.pop()
            sx, sy = len(xs) > 1, len(ys) > 1
            t = put("x" if sx else xs[0], "y" if sy else ys[0], c, r)
            if sy: t = f"for (@range(u16, {min(ys)}, {max(ys) + 1}, 1)) |y| {{ {t} }}"
            if sx: t = f"for (@range(u16, {min(xs)}, {max(xs) + 1}, 1)) |x| {{ {t} }}"
            o.append("  " + t)
        def alike(c, xs, ys):
            """rows of columns xs in turn, those with one route together"""
            ys, k = list(ys), 0
            while k < len(ys):
                j = k
                while j < len(ys) and ys[j] == ys[k] + j - k and self.map.at[(xs[0], ys[j])][c] == self.map.at[(xs[0], ys[k])][c]: j += 1
                rect(xs, ys[k:j], c); k = j
        cols, H, yd = range(self.x0, self.x0 + self.TC), self.height, self.yd
        alike(self.c_id, [self.XP], [yd]); alike(self.c_id, cols[:1], range(H))
        if len(cols) > 1: alike(self.c_id, cols[1:], range(H))
        if self.draft: rect([self.xr], [self.draft.y0 + self.draft.yx], self.c_id)
        for x in (*cols, self.XP): rect([x], [self.RH], self.kc)
        alike(self.kc, [self.XP], [y for y in range(min(yd, self.RH), max(yd, self.RH) + 1) if y != self.RH])
        for _, _, pts, c in self.ways:
            corner = set(pts)
            for p in pts: rect([p[0]], [p[1]], c)
            for a, b in zip(pts, pts[1:]):
                xs, ys = range(min(a[0], b[0]), max(a[0], b[0]) + 1), range(min(a[1], b[1]), max(a[1], b[1]) + 1)
                xs, ys = [x for x in xs if len(xs) == 1 or x not in (a[0], b[0])], [y for y in ys if len(ys) == 1 or y not in (a[1], b[1])]
                if xs and ys: rect(xs, ys, c)
            assert corner
        n = sum(len(v) for v in self.map.at.values())
        assert len(done) == n, (len(done), n)
        return o


def plan_alone(d): return alone(d["H"], d["nt"], d["height"], d["draft"], d["model"])


def alone(H, nt, height, draft=None, model="SIM"):
    """The strip with a column x = 0 of stubs: those of the first region in rows 1 .. H (PE 0 the lowest), of the last region below (PE 0 the lowest as well).
    draft: None or (cell columns west of the relays, cell rows, window slots, full slots); the array begins two rows below row RE, its west part lies between the stubs and the strip."""
    first, last = (0, list(range(H, 0, -1))), (0, list(range(height - 2, height - 2 - H, -1)))
    RE, RH = H + 1, height - 2 - H
    yd = RH - 1
    assert RE < yd, "more rows"
    d = dict(west=draft[0], rows=draft[1], slots=draft[2:], y0=RE + 2) if draft else None
    return Strip(H, 2 + draft[0] if draft else 1, height, nt, first, last, (RE, RH, yd), dict(s=(0, 1, 2, 3), l=(4,)), H // 2 - 1, model, d)


def _main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--H", type=int, default=8); a.add_argument("--nt", type=int, default=8); a.add_argument("--height", type=int, default=27); a.add_argument("--draft", default="", help="WEST:ROWS:SW:SF")
    a.add_argument("--model", default="SIM"); a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true"); a.add_argument("--channels", type=int, default=1)
    a = a.parse_args()
    j = dict(H=a.H, nt=a.nt, height=a.height, draft=[int(v) for v in a.draft.split(":")] if a.draft else None, model=a.model)
    s = plan_alone(j)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    c = os.path.relpath(ROOT / "models/gemma4/csl", d)
    W = s.x0 + s.width
    o = [f"// GENERATED by models/gemma4/gen/strip.py. {s.check} {s.reg.table()}", *s.header(), f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {W}, .height = {s.height} }});", "layout {", f"  @set_rectangle({W}, {s.height});"]
    mid = [c for c in range(24) if c not in (20, 21, 22, 23, *s.lanes["s"], *s.lanes["l"])][:s.H]               # a color per stream PE down the column of stubs
    routes = []
    for y in range(s.height):
        i0 = s.first[1].index(y) if y in s.first[1] else -1
        i1 = s.last[1].index(y) if y in s.last[1] else -1
        p = dict(first=i0 >= 0, n=17 if i0 == s.tag_i else 16, c_in=s.lanes["s"][i0 % 4], last=i1 >= 0, c_out=s.lanes["l"][0], c_mid=mid[max(i0, i1, 0)])
        o.append(f"  @set_tile_code(0, {y}, \"{c}/stub.csl\", .{{ .memcpy_params = memcpy.get_params(0), .p = {csl_struct(p)} }});")
    for i, (y0, y1) in enumerate(zip(s.first[1], s.last[1])):
        for y in range(y0, y1 + 1):
            r = Route("RAMP" if y == y0 else "NORTH", ("RAMP",) if y == y1 else ("SOUTH",))
            routes.append(f"  @set_color_config(0, {y}, @get_color({mid[i]}), {csl_route(r)});")
    for y0, y1 in runs([y for y in range(s.height) if y not in s.zone]) if s.x0 > 1 else ():                  # above and below the array's west part
        o.append(f"  for (@range(u16, {y0}, {y1}, 1)) |y| {{ for (@range(u16, 1, {s.x0}, 1)) |x| {{ @set_tile_code(x, y, \"{c}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}")
    o += routes
    o += s.body(c)
    names = {}
    for n, t in (*Strip.EXPORTS, *(DrafterPlan.EXPORTS if s.draft else ()), ("h", "[*]f32"), ("wn", "[*]f32"), ("delay", "[*]u32")): assert names.setdefault(n, t) == t, f"symbol {n} has two types"
    o += [f"  @export_name(\"{n}\", {t}, true);" for n, t in names.items()] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]
    (d / "layout.csl").write_text("\n".join(o) + "\n")
    (d / "plan.json").write_text(json.dumps(dict(j, colors=s.reg.table())))
    print(json.dumps(dict(out=a.out, size=[W, s.height], tokens=s.tokens, **s.check, colors=s.reg.used())))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *cslc_args(W, s.height, a.channels), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": _main()
