#!/usr/bin/env python3
"""Generator of the drafter's array (docs/design.md section 13): COLS x ROWS cells, a column of relay PEs and a row of hidden PEs through them, the root where they cross.

    python3 models/gemma4/gen/drafter.py --cols 8 --rows 64 --lanes 3 --west 4 --slots 4:4 --out build/drafter [--compile]        alone, with test PEs (csl/dstub.csl) in place of the rest of the wafer

Rectangle (COLS + 1) x (ROWS + 1): relay column x = xr (behind `west` cell columns), hidden row y = yx in the middle. Alone it has a stub row above and below (keys and values come by the relay column's ends)
and a stub column to the east (token ids; lanes of the embedding in the first `lanes` rows, of the hidden vectors, both ways, in the last ones).
"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, MEMCPY_COLORS, SIM, ColorRegistry, PEResources, Region, Route, Scope, column_multicast, column_reduce, csl_route, csl_struct, csl_value,      # noqa: E402
                                       row_multicast, row_reduce)
from framework.gen.emit import HERE, Placed, RouteMap, runs                                                      # noqa: E402
from models.gemma4.gen.pool import KB, POLY, PS                                                                                                                   # noqa: E402
from models.gemma4.gen.rope_consts import VALUES                                                                                                                  # noqa: E402

GROUP = 16                            # rows of a KV head of the window layers = segment of the column's tree
GELU = (3.0, (1.19, -1.6947, 1.8879, -1.2214, 0.3371))        # x P(x) up to X, P = 1/2 + t (a0 + a1 t^2 ..), t = x / X
BITS = dict(draft=31, start=30, which=27)                     # flags in the id word


@dataclass
class DrafterPlan:
    cols: int = 64
    rows: int = 128
    lanes: int = 44
    west: int = 20
    slots: tuple = (16, 16)           # positions per column: window layers, full layer
    model: str = "CS3"
    looped: bool = False
    x0: int = 0                       # where cell (0, 0) lies
    y0: int = 0
    avoid: tuple = ()                 # in the strip (gen/strip.py): colors of others that cross the array, and colors that others chose: of the lanes to it, from it, and of the ids, whose routes are the
                                      # strip's; of the two trains of keys and values
    outer: tuple = ()

    def __post_init__(self):
        assert self.rows % (2 * GROUP) == 0 and self.rows >= 4 * GROUP and 0 < self.west < self.cols and 2 * self.lanes <= self.rows
        self.xr, self.yx = self.west, self.rows // 2
        self.RW, self.RH = self.cols + 1, self.rows + 1
        self.cell_x = [x for x in range(self.RW) if x != self.xr]
        self.cell_y = [y for y in range(self.RH) if y != self.yx]
        m = {"SIM": SIM, "CS3": CS3}[self.model]
        R = Region(0, 0, self.RW, self.RH)
        xr, yx, RW, RH = self.xr, self.yx, self.RW, self.RH
        cols = Scope("d.cols", (Region(0, 0, xr, RH), Region(xr + 1, 0, RW - xr - 1, RH)))
        rows = Scope("d.rows", (Region(0, 0, RW, yx), Region(0, yx + 1, RW, RH - yx - 1)))
        col, row = Scope("d.relays", (Region(xr, 0, 1, RH),)), Scope("d.hidden", (Region(0, yx, RW, 1),))
        reg = self.reg = ColorRegistry((*MEMCPY_COLORS, *self.avoid, *self.outer))
        a = column_multicast(R, reg, 8, "d.a", root=yx, model=m, scope=cols)
        b = column_reduce(R, reg, 16, GROUP, "d.b", root=yx, model=m, root_owns=False, scope=cols)
        e = row_reduce(R, reg, 128, "auto", "d.e", root=xr, model=m, root_owns=False, scope=rows)
        f = row_multicast(R, reg, 41, "d.f", root=xr, model=m, scope=rows)
        n = row_reduce(R, reg, 3, "auto", "d.n", root=xr, model=m, root_owns=False, scope=row)
        mm = row_multicast(R, reg, 3, "d.m", root=xr, model=m, scope=row)
        c = column_multicast(R, reg, 1, "d.cm", root=yx, model=m, scope=col)
        self.g = reg.alloc("d.g", 1, scope=cols)[0]
        self.kw, self.kf = self.outer[3:] or reg.alloc("d.kv", 2, scope=col)
        if self.outer: self.lane_e = self.lane_h = self.outer[0]; self.lane_o, self.id = self.outer[1:3]
        else:
            sides = (Region(xr, 0, RW - xr + 1, yx), Region(xr, yx + 1, RW - xr + 1, RH - yx - 1))                         # from the relay column to the stubs east of the array
            self.lane_e, self.lane_h, self.lane_o = reg.alloc("d.lanes", 3, scope=Scope("d.east", sides))
            self.id = reg.alloc("d.id", 1, scope=Scope("d.id", (Region(xr, yx, RW - xr + 1, 1),)))[0]
        cx, cy = tuple(self.cell_x), tuple(self.cell_y)
        self.lines = {p.name: p for p in (Placed("da", a, cx), Placed("db", b, cx), Placed("de", e, cy), Placed("df", f, cy), Placed("dn", n, (yx,)), Placed("dm", mm, (yx,)), Placed("dc", c, (xr,)))}
        self._routes()
        self._resources()

    @property
    def leads(self): return [abs(y - self.yx) % GROUP == 1 for y in range(self.RH)]
    def row(self, y): return self.cell_y.index(y)
    def role(self, y): return 1 if self.row(y) < self.lanes else 2 if self.row(y) >= self.rows - self.lanes else 0
    @property
    def trains(self): return self.rows // GROUP * (GROUP * 16 + 3), 2 * (self.rows // 2 * 8 + 2)                 # words

    def _routes(self):
        """The routes that are no collective: group weights, keys and values, lanes, ids; and the check that no PE holds a color twice"""
        r = self.more = RouteMap()
        for y in self.cell_y:
            u, out, back = abs(y - self.yx), *(("NORTH", "SOUTH") if y < self.yx else ("SOUTH", "NORTH"))
            k = (u - 1) % GROUP
            for x in self.cell_x: r.add(x, y, self.g, Route("RAMP", (out,)) if k == 0 else Route(back, ("RAMP", out) if k < GROUP - 1 else ("RAMP",)), "g")
        for y in range(self.RH):
            here = ("RAMP",) if y != self.yx else ()
            r.add(self.xr, y, self.kw, Route("SOUTH", here + (("NORTH",) if y > 0 else ())), "kw")
            r.add(self.xr, y, self.kf, Route("NORTH", here + (("SOUTH",) if y < self.RH - 1 else ())), "kf")
        for y in () if self.outer else self.cell_y + [self.yx]:
            role = 3 if y == self.yx else self.role(y)
            c = {0: None, 1: self.lane_e, 2: self.lane_h, 3: self.id}[role]
            if c is None: continue
            for x in range(self.xr, self.RW): r.add(x, y, c, Route("EAST", ("RAMP",) if x == self.xr else ("WEST",)), "lane")
            if role == 2:
                for x in range(self.xr, self.RW): r.add(x, y, self.lane_o, Route("RAMP" if x == self.xr else "WEST", ("EAST",)), "lane out")
        used = {}
        for who in list(self.lines.values()):
            for xy, c, _ in who.routes():
                assert c not in used.setdefault(xy, set()), (who.name, xy, c)
                used[xy].add(c)
        for xy, d in self.more.at.items():
            assert not used.setdefault(xy, set()) & set(d), (xy, d)
            used[xy] |= set(d)
        self.check = dict(pes=len(used), max_colors=max(len(v) for v in used.values()))

    def colors(self):
        """((x, y), color) of every PE of the array, wafer coordinates"""
        for q in self.lines.values():
            for (x, y), c, _ in q.routes(): yield (self.x0 + x, self.y0 + y), c
        for (x, y), d in self.more.at.items():
            for c in d: yield (self.x0 + x, self.y0 + y), c

    def _resources(self):
        rcv = lambda r, n, ut=None: dict(iq=r.iq(n), ut=r.ut(ut or n), t=r.task(n))
        def sums(r, n, out=True, ut=None):                                                                    # csl/dsum.csl
            d = dict(iq_acc=r.iq(n + ".acc"), iq_fwd=r.iq(n + ".fwd"), ut=r.ut(ut or n), ut2=r.ut((ut or n) + ".2"), done=r.task(n + ".done"))
            return dict(d, oq=r.oq(n)) if out else d
        out = self.res = {}
        r = PEResources()
        out["cell"] = dict(a=rcv(r, "a"), f=rcv(r, "f"), b=sums(r, "b"), e=sums(r, "e", ut="b"))              # a cell's sums along the row and along the column take turns
        out["cell"]["g"] = dict(iq=out["cell"]["b"]["iq_acc"], oq=r.oq("g"), ut=r.ut("g"), t=r.task("g"))      # members of a segment have no segment to sum: the queue is free
        self.t_work = r.task("work")
        r = PEResources()
        out["relay"] = dict(e=sums(r, "e", out=False), f=dict(oq=r.oq("f")), cm=rcv(r, "cm"), kw=rcv(r, "kw"), kf=rcv(r, "kf", ut="kw"), ln=dict(rcv(r, "ln"), oq=r.oq("ln")),
                            tx=dict(ut=r.ut("tx"), t=r.task("tx")))
        r = PEResources()
        out["hidden"] = dict(a=dict(oq=r.oq("a"), ut=r.ut("a"), t=r.task("a")), b=sums(r, "b", out=False), n=sums(r, "n"), m=rcv(r, "m"))
        r = PEResources()
        out["root"] = dict(id=rcv(r, "id"), cm=dict(oq=r.oq("cm")), n=sums(r, "n", out=False), m=dict(oq=r.oq("m")))

    def to_json(self): return dict(cols=self.cols, rows=self.rows, lanes=self.lanes, west=self.west, slots=list(self.slots), model=self.model, looped=self.looped, x0=self.x0, y0=self.y0, avoid=list(self.avoid), outer=list(self.outer), check=self.check, colors=self.reg.table())

    # ---- layout text ----
    @staticmethod
    def _cfg(name, o): return ".{ " + ", ".join(f".{k} = {name}_{k}[{o}]" for k in ("acc", "fwd", "out", "c_acc", "c_fwd", "c_out"))
    def _root_cfg(self, name):
        q = self.lines[name].coll
        return csl_struct(dict({k: q.positions[q.root].cfg[k] for k in ("acc", "fwd", "out", "c_acc", "c_fwd", "c_out")}, lead=False))

    def header(self):
        o = [self.lines[k].cfg_arrays() for k in ("db", "de", "dn")]
        o += [f"const db_lead = [{self.RH}]bool{{ " + ", ".join(csl_value(v) for v in self.leads) + " };", f"const d_role = [{self.RH}]u16{{ " + ", ".join(str(0 if y == self.yx else self.role(y)) for y in range(self.RH)) + " };"]
        o += [f"const d_{role}_{k}_res = {csl_struct(d)};" for role, rs in self.res.items() for k, d in rs.items()]
        o += [f"const d_par = .{{ .PS = {PS}, .KB = {KB}, .poly = .{{ " + ", ".join(f".c{i} = @as(f32, {c!r})" for i, c in enumerate(POLY)) + " } };",
              "const d_relay_par = .{ .rope = .{ " + ", ".join(f".{k} = @as(f32, {v!r})" for k, v in VALUES.items()) + " }, .gelu = .{ " + f".r = @as(f16, {-1 / GELU[0]!r}), "
              + ", ".join(f".a{i} = @as(f16, {c!r})" for i, c in enumerate(GELU[1])) + " } };"]
        return o

    def body(self, csl_dir, at=HERE):
        L, rs = self.lines, self.res
        def tile(prog, role, args, extra, x, y):
            a = ", ".join(f".{k} = {v}, .{k}_res = d_{role}_{k[:-3] if k.endswith('_rd') else k}_res" for k, v in args.items())
            return (f"@set_tile_code({at.x(x)}, {at.y(y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}), .LOOP = {csl_value(self.looped)}, {a}{extra} }});").replace("_rd_res = ", "_res = ")
        c = lambda k: ".{ .c = %d }" % (L[k].coll.colors[0] if isinstance(k, str) else k)
        sw, sf = self.slots
        nw, nf = self.trains
        o = []
        for ya, yb in runs(self.cell_y):
            o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{")
            for xa, xb in runs(self.cell_x):
                o.append(f"    for (@range(u16, {xa}, {xb}, 1)) |x| {{ " + tile("dcell", "cell", dict(a=c("da"), f=c("df"), b_rd=self._cfg("db", "y") + ", .lead = db_lead[y] }", e_rd=self._cfg("de", "x") + ", .lead = false }", g=c(self.g)),
                         f", .COLS = {self.cols}, .SW = {sw}, .SF = {sf}, .par = d_par, .WD = {1 / 256}, .t_work = {self.t_work}", "x", "y") + " }")
            o.append("    " + tile("drelay", "relay", dict(e_rd=self._root_cfg("de"), f=c("df"), cm=c("dc"), kw=c(self.kw), kf=c(self.kf), ln=f".{{ .c_in = if (d_role[y] == 1) {self.lane_e} else {self.lane_h}, .c_out = {self.lane_o} }}"),
                                   f", .tx_res = d_relay_tx_res, .ROLE = d_role[y], .NKW = {nw}, .NKF = {nf}, .par = d_relay_par", self.xr, "y"))
            o.append("  }")
        for xa, xb in runs(self.cell_x):
            o.append(f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{ " + tile("dhidden", "hidden", dict(a=c("da"), b_rd=self._root_cfg("db"), n_rd=self._cfg("dn", "x") + ", .lead = false }", m=c("dm")),
                     f", .COLS = {self.cols}, .SF = {sf}, .par = d_par, .FD = {1 / (4 * self.rows)}", "x", self.yx) + " }")
        o.append("  " + tile("droot", "root", dict(id=c(self.id), cm=c("dc"), n_rd=self._root_cfg("dn"), m=c("dm")), f", .EPS = 1.0e-6, .DIM = {1 / (16 * self.cols)}, .BIT = {csl_struct(BITS)}", self.xr, self.yx))
        o += [p.route_loops(at=at) for p in L.values()]
        return o + self.map_text(self.more, at)

    @staticmethod
    def map_text(m, at=HERE):
        """A route map as text, neighbours with the same routes along x in one loop"""
        o, by = ["  // group weights, keys and values, lanes, ids"], {}
        for (x, y), d in m.at.items():
            for c, r in d.items(): by.setdefault((y, c, r), []).append(x)
        for (y, c, r), xs in sorted(by.items(), key=lambda q: (q[0][0], q[0][1], q[1])):
            for a, b in runs(xs): o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ @set_color_config({at.x('x')}, {at.y(y)}, @get_color({c}), {csl_route(at.route(r))}); }}")
        return o

    EXPORTS = (("w", "[*]u16"), ("kw", "[*]u16"), ("kf", "[*]u16"), ("wh", "[*]f16"), ("c32", "[*]f32"), ("freq", "[*]f32"), ("ctl", "[*]u32"), ("at", "[*]u32"), ("c2", "[*]f32"), ("dbg", "[*]f32"), ("stats", "[*]u32"), ("sx", "[*]u32"), ("sv", "[*]u32"), ("sn", "[*]u32"))

    def alone(self, csl_dir):
        """The array at (0, 1) with test PEs around it"""
        W, H = self.RW + 1, self.RH + 2
        at = type(HERE)(0, 1, self.RH, False)
        nw, nf = self.trains
        o = [f"// GENERATED by models/gemma4/gen/drafter.py: {self.to_json()}. Do not edit.", *self.header(), "", f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {W}, .height = {H} }});", "layout {",
             f"  @set_rectangle({W}, {H});", *self.body(csl_dir, at)]
        def stub(x, y, n, c_out, c_in, m=0): return (f"  @set_tile_code({x}, {y}, \"{csl_dir}/dstub.csl\", .{{ .memcpy_params = memcpy.get_params({x}), .N = {n}, .c_out = {c_out}, .M = {m}, .c_in = {c_in} }});")
        def route(x, y, c, r): return f"  @set_color_config({x}, {y}, @get_color({c}), {csl_route(r)});"
        for y in range(H):
            for x in range(W):
                if x < self.RW and 0 < y < H - 1: continue
                if y == 0 and x == self.xr: o += [stub(x, y, nf, self.kf, 0), route(x, y, self.kf, Route("RAMP", ("SOUTH",)))]
                elif y == H - 1 and x == self.xr: o += [stub(x, y, nw, self.kw, 0), route(x, y, self.kw, Route("RAMP", ("NORTH",)))]
                elif x == self.RW and 0 < y < H - 1 and (y - 1 == self.yx or self.role(y - 1)):
                    role = 3 if y - 1 == self.yx else self.role(y - 1)
                    n, c = {1: (32, self.lane_e), 2: (32, self.lane_h), 3: (2, self.id)}[role]
                    o += [stub(x, y, n, c, self.lane_o if role == 2 else 0, 32 if role == 2 else 0), route(x, y, c, Route("RAMP", ("WEST",)))]
                    if role == 2: o.append(route(x, y, self.lane_o, Route("WEST", ("RAMP",))))
                else: o.append(stub(x, y, 0, 0, 0))
        o += [f"  @export_name(\"{n}\", {t}, true);" for n, t in self.EXPORTS] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]
        return "\n".join(o) + "\n"


def plan_from_json(d): return DrafterPlan(d["cols"], d["rows"], d["lanes"], d["west"], tuple(d["slots"]), d["model"], d["looped"], d["x0"], d["y0"], tuple(d["avoid"]), tuple(d["outer"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cols", type=int, default=8); p.add_argument("--rows", type=int, default=64); p.add_argument("--lanes", type=int, default=3); p.add_argument("--west", type=int, default=4)
    p.add_argument("--slots", default="4:4"); p.add_argument("--model", default="SIM", choices=["SIM", "CS3"]); p.add_argument("--channels", type=int, default=1)
    p.add_argument("--out", required=True); p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    rows = a.rows + 3
    k = -(-rows // a.channels)
    assert a.channels == 1 or (rows - 1) // k == a.channels - 1 and rows % k != 1, "the simulator dies with a host channel of less than two rows"
    plan = DrafterPlan(a.cols, a.rows, a.lanes, a.west, tuple(int(v) for v in a.slots.split(":")), a.model)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(plan.alone(os.path.relpath(ROOT / "models/gemma4/csl", d)))
    (d / "plan.json").write_text(json.dumps(plan.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **plan.check)))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={plan.RW + 8},{plan.RH + 4}", "--fabric-offsets=4,1", "--memcpy", f"--channels={a.channels}", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
