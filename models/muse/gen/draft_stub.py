"""Stands for the drafter in tests of the target's side of it (docs/drafter.md sections 4 and 9): the lanes end in PEs that keep the packets, the centre PE answers commands with drafts the host has written.
The interface is the one gen/wafer.make_drafter describes. Used with small shapes of two or more regions."""
from framework.gen.collectives import PEResources, Route, csl_route, csl_struct, csl_value
from framework.gen.emit import runs
from models.muse.gen.front import Front


class Stub:
    EXPORTS = (("ring", "[*]u32"), ("got", "[*]u32"), ("table", "[*]u32"), ("cmds", "[*]u32"), ("ncmd", "[*]u32"))

    def __init__(self, spec, wafer):
        self.w, self.NP, self.NC = wafer, spec.get("positions", 256), spec.get("commands", 64)
        p, at = wafer.regions[1], wafer.at[1]
        self.centre = at.xy(wafer.XS + 1, p.YC)
        r = PEResources()
        self.lane_res = dict(iq=r.iq("lane"), ut=r.ut("lane"), t=r.task("lane"))
        self.bus_res = dict(iq=r.iq("bus"), oq=r.oq("bus"), ut=r.ut("bus"), t=r.task("bus"))

    def bus_routes(self):
        """(PE, color, route) of the bus in strip 1, whose row 0 lies at the seam to region 0"""
        p, at, x, (a, b), out = self.w.regions[1], self.w.at[1], self.w.XS, Front.BUS, []
        n = len(p.cell_y)
        for i, y in enumerate(p.cell_y):
            out.append((at.xy(x, y), (a, b)[i % 2], at.route(Route("NORTH", ("RAMP",)))))
            if i + 1 < n: out.append((at.xy(x, y), (a, b)[(i + 1) % 2], at.route(Route("RAMP", ("SOUTH",)))))
        out.append((at.xy(x, p.YC), (a, b)[p.YC % 2], at.route(Route("NORTH", ("SOUTH",)))))
        return out

    def colors(self):
        u = {}
        for q, c, _ in self.bus_routes(): u.setdefault(q, set()).add(c)
        return u

    def header(self): return []

    def body(self, d):
        from models.muse.gen.wafer import LANE
        w, x0, o = self.w, self.w.XS, ["  // ---------------- the drafter's stand-in"]
        put = lambda x, y, c, r: f"@set_color_config({x}, {y}, @get_color({c}), {csl_route(r)});"
        mp = lambda x: f".memcpy_params = memcpy.get_params({x})"
        for r in range(1, len(w.regions)):
            p, at = w.regions[r], w.at[r]
            for a, b in runs(p.cell_y):
                odd = f"(y - {int(a > p.YC)}) % 2 == 1"
                A, B = Front.BUS
                bus = f".{{ .on = true, .c_in = if ({odd}) {B} else {A}, .c_out = if ({odd}) {A} else {B}, .y0 = {at.xy(0, 0)[1]}, .gap = {p.YC}, .rows = {len(p.cell_y)}, " + csl_struct(self.bus_res)[2:] if r == 1 else ".{ .on = false }"
                lane = f".{{ .c = {LANE}, " + csl_struct(self.lane_res)[2:]
                o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ @set_tile_code({x0}, {at.y('y')}, \"{d}/dsink.csl\", .{{ {mp(x0)}, .lane = {lane}, .bus = {bus} }}); {put(x0, at.y('y'), LANE, Route('WEST', ('RAMP',)))} }}")
            o.append(f"  @set_tile_code({x0}, {at.y(p.YC)}, \"{d}/idle.csl\", .{{ {mp(x0)} }});")
            for x in range(x0 + 1, w.width):
                for y0, y1 in runs([y for y in range(p.RH) if at.xy(x, y) != self.centre]):
                    o.append(f"  for (@range(u16, {y0}, {y1}, 1)) |y| {{ @set_tile_code({x}, {at.y('y')}, \"{d}/idle.csl\", .{{ {mp(x)} }}); }}")
        for (x, y), c, r in self.bus_routes(): o.append("  " + put(x, y, c, r))
        x, y = self.centre
        o.append(f"  @set_tile_code({x}, {y}, \"{d}/dstub.csl\", .{{ {mp(x)}, .NP = {self.NP}, .NC = {self.NC}, .c_cmd = {w.c_draft[0]}, .c_dr = {w.c_draft[1]} }});")
        return o
