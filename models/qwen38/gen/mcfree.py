"""Memcpy-free cells (docs/context-max.md §6.4): what the region layout (gen/mlp.py --mcfree) adds for them.

A production cell (csl/mlp/cell.csl, MEMCPY = false) has no memcpy module, which leaves 2,896 B more of
its 48 KB for weights, embedding records or MTP blocks. Every PE of the program rectangle still sits in
memcpy's rows, so the layout gives each cell
  * pass-through routes for memcpy's colors: commands 22, D2H data 21 and H2D data 23 run west to east
    through every router of a row (rx WEST, tx EAST), 21 and 23 in teardown mode as memcpy configures
    them (the cell leaves teardown at start and in its task 29 handlers);
  * nothing for the load itself: the cell takes its words on the A.mcast receive (color LC, its input
    queue and microthread), before the first x packet. It receives its column's whole stream, NW32 rounds
    of H words (word i of a round for row block i, host/region_uploads.cell_streams), and keeps its own
    word of each round by stride-0 writes (csl/mlp/cell.csl). A router counter filter would save the
    receives, but on the A.mcast color it would have to switch to pass-all after the load, and that switch
    races with the other cells' last words still passing (simulator: rotated x packets).
The stream comes from the column's head: LC is also the heads' streaming H2D color (layout param
MEMCPYH2D_DATA_1_ID, given to the heads' memcpy only: `stream_memcpy`). memcpy forwards a streaming
H2D's words from its data color 23 into an output queue on LC and sets LC's route to rx RAMP, tx RAMP at
comptime, so the layout leaves LC unrouted at the heads, and csl/lib/cellload.csl sets the A.mcast root
route (rx RAMP, tx NORTH and / or SOUTH) at start: the load and then every A packet leave the head into
its column, and the head's CE does no work for the load. The load takes no color, queue or microthread
of its own (it uses the A.mcast receive's), so it leaves the wafer's hand-off lanes every color they had.

Other rules (verified on CS-3 with small benchmark programs, runs mcfree-hw-001 and colload-hw-009):
  * no PE east of the program's east-most memcpy PE on any row may be memcpy-free: a region-only
    program adds an idle memcpy column at x = RW; in the wafer program (gen/wafer.py, wafer_region_text)
    the vocabulary head is east of the regions, and without it gen/wafer.py adds one idle column east;
  * the host keeps cells out of every memcpy H2D / D2H region of interest;
  * one streaming H2D call carries < 32,768 32-bit words per PE (MAX_STREAM_WORDS).
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

from gen.collectives import Route

PASS_COLORS = (21, 22, 23)        # memcpy (SDK 2.10.1): D2H data, commands, H2D data
TEARDOWN_COLORS = (21, 23)        # in teardown mode, as memcpy sets them
MAX_STREAM_WORDS = 32000          # 32-bit words per PE and streaming H2D call (32,768 and more stall)


def load_route(p, y: int) -> Route:
    """The load color's (A.mcast's) route at the cell of row y (toward the head: rx; away from it: tx, but
    RAMP only at the column's ends)."""
    if y < p.YH:
        return Route("SOUTH", ("RAMP",) if y == 0 else ("RAMP", "NORTH"))
    return Route("NORTH", ("RAMP",) if y == p.H else ("RAMP", "SOUTH"))


def head_route(p) -> Route:
    """The load color's (A.mcast's) route at a head (set at run time by csl/lib/cellload.csl): into both
    column arms with centre roots, south with edge roots."""
    return Route("RAMP", ("NORTH", "SOUTH") if p.YH > 0 else ("SOUTH",))


def cell_xs(p) -> List[int]:
    """Cell (and head) columns of the region."""
    return [x for x in range(p.RX) if x not in (p.XR, p.XH) and not p.in_band(x)]


def check_amc(p) -> None:
    """The load rides the A.mcast routes: their shape must be the load's at every cell and head."""
    amc = p.colls["A.mcast"]
    assert amc.colors == (p.load_color,), (amc.colors, p.load_color)
    for y in range(p.H + 1):
        want = head_route(p) if y == p.YH else load_route(p, y)
        assert amc.positions[y].routes == {p.load_color: want}, (y, amc.positions[y].routes, want)


def routes(p) -> Iterator[Tuple[int, int, int, Route, str]]:
    """Every route this adds, as gen/mlp.applied_routes yields them: the cells' memcpy pass-through (the
    load uses the A.mcast routes, which applied_routes yields already; teardown mode is in layout_lines)."""
    passthrough = Route("WEST", ("EAST",))
    for x in cell_xs(p):
        for y in range(p.H + 1):
            if y != p.YH:
                for c in PASS_COLORS:
                    yield x, y, c, passthrough, "memcpy.pass"


def head_role(p, task: int) -> Dict[str, object]:
    """csl/lib/cellload.csl role of every head (task: its local task ID, field .t)."""
    hr = head_route(p)
    return dict(on=p.mcfree, c=p.load_color if p.mcfree else 0, north="NORTH" in hr.tx, south="SOUTH" in hr.tx,
                t=task)


# ---------------------------------------------------------------- region layout parts (gen/mlp.py)
# The cells' load role is per region: the cell's word of a round is its row block, i.e. its program row minus
# the region's origin row (y0). A region program has one region at y0 = 0; gen/wafer.py replaces
# the stub with the regions' origin rows (like the hand-off's ho_role stub). Cells of regions with different
# origin rows are then different ELFs (2 x 2 regions: two origin rows, twice the cell variants).
REGION_OY_STUB = "fn region_oy(rg: u16) u16 { return 0; }   // the region's origin row (gen/wafer.py sets it)"
WAFER_REGION_OY = "fn region_oy(rg: u16) u16 { return OY[rg]; }   // the region's origin row (gen/wafer.py)"
IDLE_BEGIN = "  // ---- idle memcpy column east of the memcpy-free cells (a region program only; gen/wafer.py drops it) ----"
IDLE_END = "  // ---- end of the idle memcpy column ----"


def header_lines(p) -> List[str]:
    """Layout declarations: the cells' load role of region rg (cell_load(RG) in their tile code)."""
    ld = p.cell_res["load"]
    fields = ", ".join(f".{k} = {ld[k]}" for k in ("c", "iq", "ut", "start", "step", "h", "yh"))
    return ["// memcpy-free cells' load role (csl/mlp/cell.csl `load`) in region rg: y0 = its origin row",
            "const CellLoad = struct { c: u16, iq: u16, ut: u16, start: u16, step: u16, h: u16, yh: u16, y0: u16 };",
            REGION_OY_STUB,
            f"fn cell_load(rg: u16) CellLoad {{ return .{{ {fields}, .y0 = region_oy(rg) }}; }}"]


def cell_load_asserts() -> List[str]:
    """Layout checks: the load receive is the A.mcast receive (its input queue, microthread, color)."""
    return ["  @comptime_assert(CELL_RES.a_mc.iq == cell_load(0).iq and CELL_RES.a_mc.ut == cell_load(0).ut"
            " and CELL_AMC.c == cell_load(0).c);"]


def idle_column_lines() -> List[str]:
    """The region program's idle memcpy column at x = RW (between markers, for wafer_region_text)."""
    return [IDLE_BEGIN,
            "  for (@range(u16, H + 1)) |y| {",
            '    @set_tile_code(RW, y, "../../idle.csl", .{ .memcpy_params = memcpy.get_params(RW) });',
            "  }",
            IDLE_END]


def wafer_region_text(text: str) -> str:
    """A memcpy-free region layout (gen/mlp.py --mcfree) in the form gen/wafer.place expects of a region:
      * the plain memcpy instance at the region's width RW (place() widens it to the program, FW x FH);
        the heads' stream_memcpy instance directly at FW x FH (place() declares FW, FH before it);
      * the rectangle line first (place() drops it; the stream color's assert stays, in the region loop);
      * no idle column east of the region: the wafer's east-most memcpy column is the vocabulary head's,
        or gen/wafer.py's own idle column (place(east_pad=1));
      * region_oy from the wafer's origin rows OY (the cells' row blocks)."""
    def rep(t, a, b):
        assert t.count(a) == 1, (t.count(a), a[:100])
        return t.replace(a, b)

    t = rep(text, 'const memcpy = @import_module("<memcpy/get_params>", .{ .width = PW, .height = H + 1 });',
            'const memcpy = @import_module("<memcpy/get_params>", .{ .width = RW, .height = H + 1 });')
    t = rep(t, 'const stream_memcpy = @import_module("<memcpy/get_params>", .{ .width = PW, .height = H + 1,',
            'const stream_memcpy = @import_module("<memcpy/get_params>", .{ .width = FW, .height = FH,')
    assrt = "  @comptime_assert(MEMCPYH2D_DATA_1_ID == @as(i16, @get_int(LC)));\n"
    t = rep(t, assrt + "  @set_rectangle(PW, H + 1);\n", "  @set_rectangle(RW, H + 1);\n" + assrt)
    a, b = t.index(IDLE_BEGIN), t.index(IDLE_END) + len(IDLE_END) + 1
    t = t[:a] + t[b:]
    return rep(t, REGION_OY_STUB, WAFER_REGION_OY)


def layout_lines(p) -> List[str]:
    """The cells' memcpy pass-through routes (layout loop over the cell columns)."""
    def cfg(c: str, rt: Route, extra: str = "") -> str:
        return (f"@set_color_config(x, y, {c}, .{{ .routes = .{{ .rx = .{{ {rt.rx} }}, "
                f".tx = .{{ {', '.join(rt.tx)} }} }}{extra} }});")

    pt = Route("WEST", ("EAST",))
    return [
        "  // ---------------- memcpy-free cells (gen/mcfree.py): memcpy pass-through ----------------",
        "  // 22 commands, 21 D2H data, 23 H2D data pass west to east (21, 23 in teardown mode, as memcpy has them)",
        "  for (@range(u16, RX)) |x| {",
        "    if (x != XR and x != XH and (x < BX0 or x >= BX1)) {",
        "      for (@range(u16, H + 1)) |y| {",
        "        if (y != YH) {",
        "          " + cfg("@get_color(22)", pt),
        *["          " + cfg(f"@get_color({c})", pt, ", .teardown = true") for c in TEARDOWN_COLORS],
        "        }",
        "      }",
        "    }",
        "  }",
    ]


def stream_spec(p) -> Dict[str, object]:
    """plan.json "mcfree": what the host needs to load the cells (host/region_uploads.cell_streams)."""
    from gen.mlp import layer_words
    nw16 = sum(layer_words(k) for k in p.kinds) + 3 * p.L
    return dict(color=p.load_color, words16=nw16, words32=(nw16 + 1) // 2, max_stream_words=MAX_STREAM_WORDS,
                program_width=p.PW)
