"""The strip beside region 0: embedding table, driver, lookup column (docs/design.md sections 3 and 8). Used by gen/wafer.py; local coordinates x = 0 .. at the strip's west edge, rows as the region's
(mid row YC; mirrored with the region).

  column 0            root PEs (csl/emb_root.csl): the token's 32 values of their row, sent on west through the region's cells to the stream PE
  columns 1 .. NE     embedding PEs (csl/emb.csl), NT tokens per column; the mid row's PEs (csl/relay.csl, columns 0 .. NE) send [token, tag] up and down the columns
  column NE + 1       the driver (csl/driver.csl) in the mid row
  column NE + 2       the lookup column (csl/lookup.csl) from the mid row on
"""
from framework.gen.collectives import CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope, column_multicast, csl_route, csl_struct, csl_value, multicast_resources, reduce_resources, row_multicast, row_reduce
from framework.gen.emit import HERE, Place, Placed, RouteMap, check_routes, runs

PMAX, LMAX, GMAX = 4096, 1024, 24
ID_WORDS = 2


class Front:
    """H, YC: the region's rows; NE, NT: embedding columns, tokens of each; look: (PEs, tokens of each) or None; no: colors in use on the region's cells in the way of the embedding (one color is
    chosen free of them, self.eo)."""

    EXPORTS = (("prompt", "[*]u32"), ("cnt", "[*]u32"), ("log", "[*]u32"), ("look", "[*]u32"), ("ctl", "[*]u32"))

    @staticmethod
    def width_of(NE): return NE + 3

    BUS = (12, 13)                                                     # colors of the bus to the drafter's first strip, in turn from the seam on (docs/drafter.md section 4)

    def __init__(self, RH, YC, cell_y, NE, NT, look=None, model="CS3", no=(), lane=-1):
        m = {"SIM": SIM, "CS3": CS3}[model]
        self.RH, self.YC, self.cell_y, self.NE, self.NT, self.look = RH, YC, list(cell_y), NE, NT, look
        self.XD, self.XL = NE + 1, NE + 2
        self.width = NE + 3
        self.lane = lane                                               # color on which region 0's stream PEs send h to the root PEs (-1: no drafter)
        self.c_begun = 0                                               # color of region 0's reports to the driver (gen/wafer.py)
        self.c_cmd = self.c_dr = 0                                     # colors of the drafter's commands and drafts (gen/wafer.py)
        R = Region(0, 0, NE + 1, RH)
        rows = Scope("rows", (Region(0, 0, NE + 1, YC), Region(0, YC + 1, NE + 1, RH - YC - 1)))
        mid = Scope("mid", (Region(0, YC, NE + 2, 1),))
        reg = self.reg = ColorRegistry()
        ve = row_reduce(R, reg, 32, "auto", "embed.reduce", root=0, model=m, root_owns=False, scope=rows)
        vc = column_multicast(R, reg, ID_WORDS, "id.col", root=YC, model=m, scope=Scope("cols", (R,)))
        vq = row_multicast(Region(0, 0, NE + 2, RH), reg, ID_WORDS, "id.row", root=NE + 1, model=m, scope=mid)
        self.lines = {p.name: p for p in (Placed("ve", ve, tuple(self.cell_y), var_n=False), Placed("vc", vc, tuple(range(NE + 1)), var_n=False), Placed("vq", vq, (YC,), var_n=False))}
        busy = {c for p in self.lines.values() for (x, y), c, _ in p.routes() if x == 0 and y in self.cell_y}
        free = [c for c in range(24) if c not in busy and c not in no and c not in (20, 21, 22, 23)]
        assert free, "no color free for the embedding's way to the stream PEs"
        self.eo = free[0]
        self.lk = reg.alloc("lookup", 3, scope=Scope("lookup", (Region(self.XD, YC, 1, 1), Region(self.XL, YC, 1, RH - YC)))) if look else (0, 0, 0)
        self.cres = None                                               # color of the results' last steps (gen/wafer.py)
        if look: assert look[0] <= RH - YC, "lookup column too long"
        self._resources()
        self.map = self._free()
        self.check = check_routes(list(self.lines.values()))
        for p in self.lines.values():
            for xy, c, _ in p.routes(): assert c not in self.map.at.get(xy, {}), (p.name, xy, c)

    def _resources(self):
        r = PEResources()
        self.emb_res = dict(vc=multicast_resources(r, "vc", send=False), ve=reduce_resources(r, "ve"))
        r = PEResources()
        self.root_res = dict(vc=multicast_resources(r, "vc", send=False), ve=reduce_resources(r, "ve", out=False))
        self.out_res = dict(oq=r.oq("out"), ut=r.ut("out"), t=r.task("out"))
        self.bus_res = dict(iq_lane=r.iq("lane"), iq_in=r.iq("bus"), oq=r.oq("bus"), oq_begun=r.oq("begun"), ut=r.ut("bus"), ut_lane=r.ut("lane"), t=r.task("bus"), t_lane=r.task("lane"))
        r = PEResources()
        self.relay_res = dict(vq=multicast_resources(r, "vq", send=False), vc=multicast_resources(r, "vc", recv=False))
        r = PEResources()
        self.d_res = dict(oq_id=r.oq("id"), oq_ask=r.oq("ask"), iq_r=r.iq("r"), iq_a=r.iq("a"), **{f"ut_{k}": r.ut(k) for k in ("id", "r", "a")}, **{f"t_{k}": r.task(k) for k in ("id", "r", "a", "go")})
        self.d_res |= dict(oq_cmd=r.oq("cmd"), iq_d=r.iq("d"), ut_d=r.ut("d"), t_d=r.task("d"), iq_b=r.iq("b"), ut_b=r.ut("b"), t_b=r.task("b"), t_pace=r.task("pace"))
        r = PEResources()
        self.l_res = dict(iq=r.iq("q"), iq_up=r.iq("up"), oq=r.oq("out"), ut=r.ut("q"), ut_up=r.ut("up"), t=r.task("q"), t_up=r.task("up"))

    @property
    def id_color(self): return next(c for (x, y), c, r in self.lines["vq"].routes() if x == self.XD and r.rx == "RAMP")

    def _free(self) -> RouteMap:
        m = RouteMap()
        if self.look:
            (q, *a), n = self.lk, self.look[0]
            m.add(self.XD, self.YC, q, Route("RAMP", ("EAST",)), "ask")
            for k in range(n):
                y = self.YC + k
                m.add(self.XL, y, q, Route("WEST" if k == 0 else "NORTH", ("RAMP",) + (("SOUTH",) if k < n - 1 else ())), "ask")
                m.add(self.XL, y, a[k % 2], Route("RAMP", ("WEST" if k == 0 else "NORTH",)), "answer")
                if k < n - 1: m.add(self.XL, y, a[(k + 1) % 2], Route("SOUTH", ("RAMP",)), "answer in")
            m.add(self.XD, self.YC, a[0], Route("EAST", ("RAMP",)), "answer")
        if self.lane >= 0:
            for i, y in enumerate(self.cell_y):
                m.add(0, y, self.lane, Route("WEST", ("RAMP",)), "lane")
                m.add(0, y, self.BUS[i % 2], Route("RAMP", ("NORTH",)), "bus out")                          # (row 0 lies at the seam to region 1)
                if i + 1 < len(self.cell_y): m.add(0, y, self.BUS[(i + 1) % 2], Route("SOUTH", ("RAMP",)), "bus in")
            m.add(0, self.YC, self.BUS[self.YC % 2], Route("SOUTH", ("NORTH",)), "bus past the mid row")
        return m

    def colors_at(self):
        """{(x, y): colors}, of everything in the strip"""
        u = {}
        for p in self.lines.values():
            for xy, c, _ in p.routes(): u.setdefault(xy, set()).add(c)
        for xy, d in self.map.at.items(): u.setdefault(xy, set()).update(d)
        return u

    def header(self):
        return [p.cfg_arrays() for p in self.lines.values()] + [f"const emb_{k}_res = {csl_struct(v)};" for k, v in self.emb_res.items()] + [f"const eroot_{k}_res = {csl_struct(v)};" for k, v in self.root_res.items()] + \
            [f"const relay_{k}_res = {csl_struct(v)};" for k, v in self.relay_res.items()]

    def body(self, d, at: Place, yt):
        """Tiles and routes of the strip placed at `at` (its x0 is the strip's west edge, mirrored as the region). yt: local row of the stream PE that takes the tag"""
        L, o = self.lines, ["  // ---------------- the embedding strip, driver and lookup"]
        mp = f".memcpy_params = memcpy.get_params({at.x('x')})"

        def bus(ya):
            """the bus as a root PE of the rows from ya on sees it; its colors alternate with the PE's number i (y - 1 behind the mid row)"""
            if self.lane < 0: return ".{ .on = false }"
            odd = f"(y - {int(ya > self.YC)}) % 2 == 1"
            (a, b), y0 = self.BUS, at.xy(0, 0)[1]
            return f".{{ .on = true, .c_lane = {self.lane}, .c_out = if ({odd}) {b} else {a}, .c_in = if ({odd}) {a} else {b}, .c_begun = {self.c_begun}, .y0 = {y0}, .gap = {self.YC}, .rows = {len(self.cell_y)} }}"
        for ya, yb in runs(self.cell_y):
            o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{")
            o.append(f"    {{ const x: u16 = 0; @set_tile_code({at.x(0)}, {at.y('y')}, \"{d}/emb_root.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(0)}), .TAG = y == {yt}, .vc = vc_recv, .vc_res = eroot_vc_res, "
                     f".ve = {L['ve'].root_cfg()}, .ve_res = eroot_ve_res, .c_out = {self.eo}, .out_res = {csl_struct(self.out_res)}, .bus = {bus(ya)}, .bus_res = {csl_struct(self.bus_res)} }}); }}")
            o.append(f"    for (@range(u16, 1, {self.NE + 1}, 1)) |x| {{ @set_tile_code({at.x('x')}, {at.y('y')}, \"{d}/emb.csl\", .{{ {mp}, .NT = {self.NT}, .vc = vc_recv, .vc_res = emb_vc_res, .ve = {L['ve'].cfg('x')}, .ve_res = emb_ve_res }}); }}")
            o.append("  }")
        o.append(f"  for (@range(u16, 0, {self.NE + 1}, 1)) |x| {{ @set_tile_code({at.x('x')}, {at.y(self.YC)}, \"{d}/relay.csl\", .{{ {mp}, .vq = vq_recv, .vq_res = relay_vq_res, .vc = vc_send, .vc_res = relay_vc_res }}); }}")
        dc = dict(id=self.id_color, res=self.cres, ask=self.lk[0], answer=self.lk[1], cmd=self.c_cmd, dr=self.c_dr, begun=self.c_begun)
        o.append(f"  @set_tile_code({at.x(self.XD)}, {at.y(self.YC)}, \"{d}/driver.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(self.XD)}), .PMAX = {PMAX}, .LMAX = {LMAX}, .GMAX = {GMAX}, .DRAFT = {csl_value(self.lane >= 0)}, .LOOK = {csl_value(bool(self.look))}, "
                 f".c = {csl_struct(dc)}, .res = {csl_struct(self.d_res)} }});")
        idle = lambda x, y: f"@set_tile_code({at.x(x)}, {at.y(y)}, \"{d}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}) }});"
        n = self.look[0] if self.look else 0
        for k in range(n):
            c = dict(down=self.lk[0], out=self.lk[1 + k % 2]); c["in"] = self.lk[1 + (k + 1) % 2]
            o.append(f"  @set_tile_code({at.x(self.XL)}, {at.y(self.YC + k)}, \"{d}/lookup.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(self.XL)}), .LO = {k * self.look[1]}, .N = {self.look[1]}, .last = {csl_value(k == n - 1)}, "
                     f".c = {csl_struct(c)}, .res = {csl_struct(self.l_res)} }});")
        for a, b in runs([y for y in range(self.RH) if y != self.YC]): o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {idle(self.XD, 'y')} }}")
        for a, b in runs([y for y in range(self.RH) if not self.YC <= y < self.YC + n]): o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {idle(self.XL, 'y')} }}")
        o += [p.route_loops(at=at) for p in L.values()]
        put = lambda x, y, c, r: f"  @set_color_config({at.x(x)}, {at.y(y)}, @get_color({c}), {csl_route(at.route(r))});"
        # the lookup's routes in loops of two (the answers alternate)
        for (x, y), cs in sorted(self.map.at.items()):
            for c, r in sorted(cs.items()): o.append(put(x, y, c, r))
        return o
