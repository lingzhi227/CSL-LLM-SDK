#!/usr/bin/env python3
"""framework/tools/stride_check.py on a small tree of programs, without the SDK:  python3 framework/tests/test_stride_check.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mini_link                                                      # noqa: E402
import stride_check                                                   # noqa: E402

LAYOUT = """
const memcpy = @import_module("<memcpy/get_params>", .{ .width = 4, .height = 1 });
const PAGE = [4]u16{ 72, 100, SLOTS, 100 };
const FILL = .{ .P = 56, .S = 19, .at = [3]u16{ 1, 2, 3 } };
layout {
  @set_rectangle(4, 1);
  for (@range(u16, 4)) |x| { @set_tile_code(x, 0, "csl/pe.csl", .{ .memcpy_params = memcpy.get_params(x), .S = PAGE[x], .role = .{ .step = 3, .far = x == 1 }, .fill = FILL }); }
}
"""
PE = """
param memcpy_params;
param S: u16;                          // .stride = 999 in a comment is nothing
param role;                            // .step .far
param more: u16 = 2; param fill;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const NT: u16 = 8 * role.step + more;
const k = @import_module("lib/kernel.csl", .{ .S = S, .NT = NT });
const sc = @import_module("lib/sizes.csl", .{ .n = 5 });
const other = if (role.far) @import_module("lib/far.csl", .{ .W = 7 }) else @import_module("lib/sizes.csl", .{ .n = 1 });
const picked = @import_module(if (more == 1) "lib/none.csl" else if (more == 2) "lib/picked.csl" else "lib/none.csl", .{ .f = fill });
var a = @zeros([64]u16);
const fixed = @get_dsd(mem1d_dsd, .{ .base_address = &a, .extent = 4, .stride = 2 });
fn f(n: u16) void {
  const twice = 2 * NT;
  @mov16(@get_dsd(mem1d_dsd, .{ .base_address = &a, .extent = n, .stride = @as(i16, twice) }), @get_dsd(mem1d_dsd, .{ .stride = sc.TC, .base_address = &a, .extent = n }));
}
fn back() void { @mov16(@get_dsd(mem1d_dsd, .{ .base_address = &a, .extent = 4, .stride = -256 }), fixed); }
"""
KERNEL = """param S: u16; param NT: u16;
const S_I = @as(i16, S);
var kv = @zeros([4096]u16);
fn put(slot: u16) void {
  @mov16(@get_dsd(mem1d_dsd, .{ .base_address = &kv[slot], .extent = 8, .stride = S_I }), @as(u16, 0));
}
noinline fn run(p: [*]u16, stride: i8) void { @mov16(@get_dsd(mem1d_dsd, .{ .base_address = p, .extent = 8, .stride = stride }), @as(u16, 0)); }
"""


def result(slots=200, kernel=KERNEL, pe=PE):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "csl/lib").mkdir(parents=True)
        (d / "csl/pe.csl").write_text(pe)
        (d / "csl/lib/kernel.csl").write_text(kernel)
        (d / "csl/lib/sizes.csl").write_text("param n: u16;\nconst TC: i16 = if (n > 3) 4 * n else 9;\n")
        (d / "csl/lib/picked.csl").write_text("param f;\nconst S: u16 = f.S;\nvar b = @zeros([9]u16);\nfn g() void { @mov16(@get_dsd(mem1d_dsd, .{ .base_address = &b, .extent = 1, .stride = @as(i16, S) }), b[0]); }\n")
        (d / "csl/lib/far.csl").write_text("param W: u16;\nvar b = @zeros([9]u16);\nfn g() void { @mov16(@get_dsd(mem1d_dsd, .{ .base_address = &b, .extent = 1, .stride = 100 * W }), b[0]); }\n")
        (d / "layout.csl").write_text(LAYOUT.replace("SLOTS", str(slots)))
        out = []
        for classes in (mini_link.classes, mini_link.classes_fast):
            header, cls, _ = classes(d / "layout.csl")
            found, problems = stride_check.check(d / "layout.csl", header, cls)
            out.append(({f"{p.name}:{line} {text}": sorted(v) for (p, line, text), v in found.items()}, sorted(f"{p.name}:{line} {what}" for p, line, what in problems)))
            stride_check.FILES.clear()
        assert out[0] == out[1], "the two ways of finding the classes give different results"
        return out[0]


found, problems = result()
assert found == {"pe.csl:13 2": [2], "pe.csl:16 @as(i16, twice)": [52], "pe.csl:16 sc.TC": [20], "pe.csl:18 -256": [-256], "kernel.csl:5 S_I": [72, 100, 200], "far.csl:3 100 * W": [700], "picked.csl:4 @as(i16, S)": [19]}, found
assert problems == ["far.csl:3 .stride = 100 * W is 700: it does not fit and becomes 188"], problems          # only the program with .far takes this module
found, problems = result(slots=562)                                    # the page size of production, where only one program has it
assert [p for p in problems if "kernel" in p] == ["kernel.csl:5 .stride = S_I is 562: it does not fit and becomes 50"], problems
assert not [p for p in result(slots=255)[1] if "kernel" in p] and "becomes -256" in [p for p in result(slots=256)[1] if "kernel" in p][0]
# what cannot be computed is said, not passed over: a run-time argument, an argument that hides a constant, a module imported in a block or with an unknown condition
for kernel in (KERNEL.replace("stride: i8", "stride: i16"), KERNEL.replace("fn put(slot: u16)", "fn put(slot: u16, S_I: i16)")):
    assert any("cannot be computed" in p and "kernel" in p for p in result(kernel=kernel)[1])
# a run-time value that a constant limits: the constant counts, if the function is really the smaller of the two
LEAST = KERNEL.replace("stride: i8)", "j: u16)").replace(".stride = stride", ".stride = @as(i8, left(j))") + "fn left(j: u16) u16 { return if (NT - j < MOST) NT - j else MOST; }\n"
found, problems = result(kernel=LEAST + "const MOST: u16 = 64;\n")
assert found["kernel.csl:7 @as(i8, left(j))"] == [64] and not [p for p in problems if "kernel" in p], (found, problems)
for kernel in (LEAST + "const MOST: u16 = 200;\n", LEAST.replace("NT - j else", "NT + j else") + "const MOST: u16 = 64;\n", LEAST.replace("(j: u16) u16", "(j: u16, MOST: u16) u16"), LEAST.replace("(j: u16) u16", "(j: u16) i16") + "const MOST: u16 = 64;\n",
               LEAST.replace("@as(i8, left(j))", "@as(i8, left(j) + left(j))") + "const MOST: u16 = 64;\n"):
    assert any("cannot be computed" in p and "kernel" in p for p in result(kernel=kernel)[1])
assert any("could not be followed" in p for p in result(pe=PE.replace("if (role.far)", "if (role.unheard_of)"))[1])
assert any("inside a function" in p for p in result(pe=PE + 'comptime { const z = @import_module("lib/sizes.csl", .{ .n = 1 }); }\n')[1])
print("stride check: all as expected")
