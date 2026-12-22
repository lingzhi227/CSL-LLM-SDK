#!/usr/bin/env python3
"""The tools that read a generated layout (mini_link, elf_model, elf_inventory, route_check) on small cases, without the SDK:  python3 framework/tests/test_layout_tools.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import elf_model                                                      # noqa: E402
import mini_link                                                      # noqa: E402
import route_check                                                    # noqa: E402
from elf_inventory import admit_wse3_sram                             # noqa: E402

# constants that are computed from an array of the same block, array lookups with an index that is still an expression, arrays that depend on the loop
LAYOUT = """
const memcpy = @import_module("<memcpy/get_params>", .{ .width = 6, .height = 4 });
const WIDE = [4]u16{ 2, 2, 1, 1 };
layout {
  @set_rectangle(6, 4);
  for (@range(u16, 0, 6, 1)) |x| { for (@range(u16, 0, 4, 1)) |y| {
    @set_tile_code(x, y, "pe.csl", .{ .memcpy_params = memcpy.get_params(x), .n = WIDE[y] });
  } }
  const VX = [3]u16{ 0, 2, 3 };
  const LU = [2]u16{ 5, 6 };
  for (@range(u16, 3)) |k| {
    const xv = 1 + VX[k]; const own = [2]u16{ k, k + 1 }; const end = own[1] + 1;
    for (@range(u16, k, end, 1)) |y| { @set_color_config(xv, y, @get_color(LU[(k + y) % 2]), .{ .routes = .{ .rx = .{ WEST }, .tx = .{ RAMP } } }); }
  }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    f = Path(tmp) / "layout.csl"
    f.write_text(LAYOUT)
    m = elf_model.model(f)
    for classes in (mini_link.classes, mini_link.classes_fast):
        assert len(classes(f)[1]) == 2, classes.__name__
    # images: 2 values of n, times edge column or not, times the routes: PEs (1, 0) 5, (1, 1) 6, (3, 1) 5, (3, 2) 6, (4, 2) 5, (4, 3) 6 differ by n and color
    want = {(1 + [0, 2, 3][k], y, [5, 6][(k + y) % 2]) for k in range(3) for y in range(k, k + 2)}
    n_of = [2, 2, 1, 1]
    routed = {(n_of[y], c) for x, y, c in want}
    plain = {(n_of[y], x in (0, 5)) for x in range(6) for y in range(4) if not any((x, y) == q[:2] for q in want)}
    assert m["elfs"] == len(routed) + len(plain) and m["pes"] == 24 and m["color_statements"] == 6 and m["orphan_color_pes"] == 0, m
    f.write_text(LAYOUT.replace("1 + VX[k]", "1 + UNKNOWN[k]"))
    try:
        elf_model.model(f)
        raise AssertionError("an unknown name must stop the walk")
    except ValueError as e:
        assert "UNKNOWN" in str(e) or "xv" in str(e), e


def end(*sections):
    """Last byte of memory of a program with code up to 40,000 and these sections (name, address, bytes[, type])."""
    s = [dict(name=".text", type=1, address=0, bytes=40000)] + [dict(name=q[0], address=q[1], bytes=q[2], type=q[3] if len(q) > 3 else 1) for q in sections]
    return admit_wse3_sram(dict(allocated_sections=s, static_allocated_section_bytes=0))["low_section_end"]


# register files as they stand in real programs: one register of FIFOs, and several loaded at comptime
assert end((".dds", 0xFDC0, 8), (".s1ds", 0xFD40, 8), (".xds", 0xFA80, 48), (".sr", 0xFB00, 26)) == 40000
assert end((".dds", 0xFDC0, 48), (".s0ds", 0xFCC0, 48), (".s1ds", 0xFD40, 48)) == 40000
assert end((".dds", 0xFDD0, 24), (".s0ds", 0xFCD0, 24), (".s1ds", 0xFD50, 24), (".fabric_routes", 63200, 64)) == 40000
# everything else counts: an unknown name, a register section that leaves its file, another type, data in SRAM
assert end((".new", 0xFDC0, 8)) == 0xFDC8 and end((".dds", 0xFDF8, 16)) == 0xFE08 and end((".dds", 0xFDC0, 8, 8)) == 0xFDC8 and end((".data.hi", 40960, 2048)) == 43008

# CSL `if` expressions, also inside larger expressions and nested, as the layouts of mirrored regions write coordinates
env = dict(R=True, L=False, GX=10, y=3, f=lambda a, b: (a, b), xs=[5, 6], n=7)
for expr, want in [("(if (R) GX + (y) else GX - (y))", 13), ("f((if (L) 1 else 2), 3)", (2, 3)), ("if (L) if (R) 1 else 2 else 3", 3),
                   ("if (R) if (L) 1 else 2 else 3", 2), ("if (L) 1 else if (R) 4 else 5", 4), ("xs[if (R) 0 else 1] + @as(u16, n / 2)", 8),
                   ("(if (R) f(1, 2) else f(3, 4))", (1, 2)), ("!L", True)]:
    assert eval(mini_link.to_py(expr), {}, env) == want, (expr, mini_link.to_py(expr))

# a gather through switched routers: each PE sends south into a router whose base rx is RAMP and whose switch position 1 takes NORTH
GATHER = """
const memcpy = @import_module("<memcpy/get_params>", .{ .width = 1, .height = 3 });
layout {
  @set_rectangle(1, 3);
  for (@range(u16, 0, 3, 1)) |y| { @set_tile_code(0, y, "pe.csl", .{ .memcpy_params = memcpy.get_params(0) }); }
  @set_color_config(0, 0, @get_color(4), .{ .routes = .{ .rx = .{RAMP}, .tx = .{SOUTH} }, .switches = .{ .pos1 = .{ .rx = NORTH }, .pop_mode = .{ .always_pop = true } } });
  @set_color_config(0, 1, @get_color(4), .{ .routes = .{ .rx = .{RAMP}, .tx = .{SOUTH} }, .switches = .{ .pos1 = .{ .rx = NORTH }, .pop_mode = .{ .always_pop = true } } });
  @set_color_config(0, 2, @get_color(4), .{ .routes = .{ .rx = .{RAMP}, .tx = .{RAMP} }, .switches = .{ .pos1 = .{ .rx = NORTH } } });
}
"""
with tempfile.TemporaryDirectory() as tmp:
    f = Path(tmp) / "layout.csl"
    f.write_text(GATHER)
    out = route_check.check(route_check.walk(f), [], set())
    assert not out["send"], out["send"]
    f.write_text(GATHER.replace(".switches = .{ .pos1 = .{ .rx = NORTH } }", ".switches = .{ .pos1 = .{ .tx = RAMP } }"))
    out = route_check.check(route_check.walk(f), [], set())
    assert out["send"] and out["send"][0]["n"] == 1, out["send"]           # the last router never takes the wavelet from the north


# the compile key's import scan: a path held in a constant, and a module's path written from the tile program's directory (as cslc resolves it)
import alcf_job                                                       # noqa: E402
NS: dict = {}
exec(alcf_job.KEY_FN, NS)                                             # pylint: disable=exec-used
with tempfile.TemporaryDirectory() as tmp:
    for name, text in {"hw/layout.csl": 'layout { @set_tile_code(0, 0, "../m/csl/pe.csl", .{}); }',
                       "m/csl/pe.csl": 'const r = @import_module("lib/red.csl", .{});',
                       "m/csl/lib/red.csl": 'const F = "lib/fifo.csl"; const N = "lib/none.csl";\nconst a = @import_module(F, .{}); const b = @import_module(if (A) F else N, .{});',
                       "m/csl/lib/fifo.csl": "", "m/csl/lib/none.csl": "", "m/csl/other.csl": ""}.items():
        (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
        (Path(tmp) / name).write_text(text)
    files = NS["closure"](tmp, "hw/layout.csl")
    assert files == ["hw/layout.csl", "m/csl/lib/fifo.csl", "m/csl/lib/none.csl", "m/csl/lib/red.csl", "m/csl/pe.csl"], files
    k = NS["key"](tmp, "hw/layout.csl", "--arch=wse3")
    (Path(tmp) / "m/csl/other.csl").write_text("// not reached")
    assert NS["key"](tmp, "hw/layout.csl", "--arch=wse3") == k              # a file the layout does not reach is not in the key

print("layout tools: all as expected")
