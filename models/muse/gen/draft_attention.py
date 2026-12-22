#!/usr/bin/env python3
"""The attention PEs of the drafter (docs/drafter.md section 6): per head a block of A columns and `hr` + 1 rows, the last one the softmax PEs. csl/datt.csl, csl/dsoft.csl, twin ref/draft_attention.py.

    h = HeadPlan(hr, A, S, NL, PM, model)
    h.header()                                                 # constants of the layout, once
    h.body(csl_dir, at, ao, ai, xw)                            # tiles and routes of one head at Place `at` (its local row 0 is the head's row 0; flip: the rows run northwards); ao, ai: the cfg structs of the
                                                               # two row lines of an attention PE, texts, ai a function of the column; xw: the program's x of column 0
    head(plan, h, csl_dir, at) -> (lines, rows)                # for gen/draft.py DraftPlan.body(attention = ..)

    python3 models/muse/gen/draft_attention.py --out build/a --compile [--rows 4 --cols 7 --S 5 --NL 2 --PM 3 --heads 2]            heads below each other, every second one mirrored, with feeders (csl/dafeed.csl)
                                                                                                                                   in the place of the row PEs, for the simulator (tests/test_datt.py)
Colors of a head: column reduce 0, 1 (down to the softmax PEs), weights 2 (up). On the rows: ao and ai as gen/draft.py has them.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import CS3, SIM, PEResources, Region, column_multicast, column_reduce, csl_struct, multicast_resources, reduce_resources, row_multicast, row_reduce      # noqa: E402
from framework.gen.emit import HERE, Place, Placed, check_routes                           # noqa: E402

COLORS = {"cr.seg": (0, 1), "wm": (2,), "ao": (5,), "ai.seg": (18, 19)}
EPS = 1e-5
PRE = 2.0 ** -24                                                                           # ref/pool_engine.py
POLY = (0.6931217908859253, 0.240247443318367, 0.05591786280274391, 0.009570102207362652)


class Table:
    """stands for the framework's ColorRegistry: the colors are fixed above"""
    @staticmethod
    def alloc(name, count=1, switchable=False, scope=None): return COLORS[name][:count]


def packet(P, T): return 4 * P + 8 * T + P + T                                             # words of a layer's packet
def answer(P): return 9 * P


class HeadPlan:
    def __init__(self, hr=16, A=24, S=43, NL=5, PM=6, model="CS3", looped=True, stamps=False):
        self.hr, self.A, self.S, self.NL, self.PM, self.looped, self.stamps = hr, A, S, NL, PM, looped, stamps
        m = {"SIM": SIM, "CS3": CS3}[model]
        R, cols = Region(0, 0, A, hr + 1), tuple(range(A))
        self.lines = {p.name: p for p in (
            Placed("cr", column_reduce(R, Table, max(S, PM + 2), None, "cr", root=hr, model=m, root_owns=False), cols),
            Placed("wm", column_multicast(R, Table, (S + 1) // 2 + 3, "wm", root=hr, model=m), cols))}
        self.check = check_routes(list(self.lines.values()))
        mc, rd = multicast_resources, reduce_resources
        r = PEResources()
        self.att = dict(ao=mc(r, "ao", send=False), ai=rd(r, "ai", acc=False), cr=rd(r, "cr", acc=False), wm=mc(r, "wm", send=False))
        self.t_work = r.task("work")
        r = PEResources()
        self.soft = dict(cr=rd(r, "cr", acc=False, out=False), wm=mc(r, "wm", recv=False))

    @property
    def rows(self): return self.hr + 1

    def header(self):
        o = [p.cfg_arrays().replace("const ", "const da_") for p in self.lines.values()]
        o += [f"const da_att_{k} = {csl_struct(d)};" for k, d in self.att.items()] + [f"const da_soft_{k} = {csl_struct(d)};" for k, d in self.soft.items()]
        return o + [f"const da_poly = .{{ {', '.join(f'.c{i + 1} = {c!r}' for i, c in enumerate(POLY))} }};"]

    def body(self, d, at: Place, ao: str, ai, xw: int):
        b = lambda v: str(v).lower()
        size = f".LOOP = {b(self.looped)}, .S = {self.S}, .NL = {self.NL}, .PM = {self.PM}"
        cr = self.lines["cr"]
        att = (f"@set_tile_code({at.x('x')}, {at.y('y')}, \"{d}/datt.csl\", .{{ .memcpy_params = memcpy.get_params({at.x('x')}), {size}, .STAMPS = {b(self.stamps)}, .A = {self.A}, .X0 = {xw}, .PRE = {PRE!r}, "
               f".ao = {ao}, .ao_res = da_att_ao, .ai = {ai('x')}, .ai_res = da_att_ai, .cr = {cr.cfg('y').replace(' cr_', ' da_cr_')}, .cr_res = da_att_cr, .wm = da_wm_recv, .wm_res = da_att_wm, .t_work = {self.t_work} }});")
        soft = (f"@set_tile_code({at.x('x')}, {at.y(self.hr)}, \"{d}/dsoft.csl\", .{{ .memcpy_params = memcpy.get_params({at.x('x')}), {size}, .E2 = {EPS * 8 * self.hr / 2!r}, .RK = {(8 * self.hr) ** .5!r}, .poly = da_poly, "
                f".cr = {cr.root_cfg()}, .cr_res = da_soft_cr, .wm = da_wm_send, .wm_res = da_soft_wm }});")
        return ([f"  for (@range(u16, 0, {self.hr}, 1)) |y| {{ for (@range(u16, 0, {self.A}, 1)) |x| {{ {att} }} }}", f"  for (@range(u16, 0, {self.A}, 1)) |x| {{ {soft} }}"]
                + [p.route_loops(at=at) for p in self.lines.values()])


def head(plan, hp: HeadPlan, d, at: Place, h: int):
    """head h of a drafter (gen/draft.py DraftPlan) in its place `at`: the lines of the layout, and the rows (of the drafter's block) that have a program now"""
    s = plan.s
    assert (hp.hr, hp.A, hp.NL, hp.PM) == (s.hr, s.A, s.NL, s.PM) and s.period > s.hr and not at.flip
    ys = [plan.where.y(*s.strip(h * s.period + r)) for r in range(hp.rows)]
    assert sorted(ys) == list(range(min(ys), max(ys) + 1)), (h, ys)
    here = Place(at.x0 + s.XA, at.y0 + min(ys), hp.rows, ys[0] > ys[-1])
    return hp.body(d, here, plan.stream("ao", False), lambda x: plan.cfg("ai", f"{s.W // 2 + 1} + {x}"), at.x0 + s.XA), ys


# ---- heads alone, for the simulator
class Alone:
    """x = 0 feeders, 1 .. attention columns; heads below each other, every second one mirrored"""
    EXPORTS = (("pk", "[*]u32"), ("out", "[*]f32"), ("cnt", "[*]u32"), ("kv", "[*]f16"), ("stats", "[*]u32"))

    def __init__(self, hp: HeadPlan, heads: int, model: str):
        self.hp, self.heads = hp, heads
        m = {"SIM": SIM, "CS3": CS3}[model]
        self.W, self.H = hp.A + 1, heads * hp.rows
        R = Region(0, 0, self.W, self.H)
        self.at = [Place(1, h * hp.rows, hp.rows, h % 2 == 1) for h in range(heads)]
        self.rows = [a.xy(0, r)[1] for a in self.at for r in range(hp.hr)]                 # row r of head h -> y
        ys = tuple(sorted(self.rows))
        self.lines = {p.name: p for p in (
            Placed("ao", row_multicast(R, Table, packet(hp.PM, 2 * hp.PM), "ao", root=0, model=m), ys),
            Placed("ai", row_reduce(R, Table, answer(hp.PM), None, "ai", root=0, model=m, root_owns=False), ys))}
        r = PEResources()
        self.feed = dict(ao=multicast_resources(r, "ao", recv=False), ai=reduce_resources(r, "ai", acc=False, out=False))
        self.t_go = r.task("go")

    def layout(self, d):
        hp, L = self.hp, self.lines
        o = [f"// GENERATED by models/muse/gen/draft_attention.py: {self.heads} heads of {hp.hr} rows x {hp.A} columns, {hp.S} slots. Do not edit.", *hp.header(), *[p.cfg_arrays() for p in L.values()],
             *[f"const feed_{k} = {csl_struct(v)};" for k, v in self.feed.items()], "", f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {self.W}, .height = {self.H} }});", "", "layout {", f"  @set_rectangle({self.W}, {self.H});"]
        for a in self.at: o += hp.body(d, a, "ao_recv", lambda x: L["ai"].cfg(f"{x} + 1"), 1)
        on = [p.route_loops() for p in L.values()]
        for y in range(self.H):
            if y in self.rows:
                o.append(f"  @set_tile_code(0, {y}, \"{d}/dafeed.csl\", .{{ .memcpy_params = memcpy.get_params(0), .NL = {hp.NL}, .PM = {hp.PM}, .ao = ao_send, .ao_res = feed_ao, .ai = {L['ai'].root_cfg()}, .ai_res = feed_ai, .t_go = {self.t_go} }});")
            else: o.append(f"  @set_tile_code(0, {y}, \"{d}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(0) }});")
        o += on + [f"  @export_name(\"{n}\", {t}, true);" for n, t in self.EXPORTS] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]
        return "\n".join(o) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in dict(rows=4, cols=7, S=5, NL=2, PM=3, heads=2).items(): a.add_argument(f"--{k}", type=int, default=v)
    a.add_argument("--model", default="SIM", choices=["SIM", "CS3"]); a.add_argument("--looped", action="store_true"); a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true")
    a = a.parse_args()
    assert 2 * a.PM <= a.cols
    hp = HeadPlan(a.rows, a.cols, a.S, a.NL, a.PM, a.model, a.looped, True)
    top = Alone(hp, a.heads, a.model)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(top.layout(os.path.relpath(ROOT / "models/muse/csl", d)))
    (d / "plan.json").write_text(json.dumps({k: getattr(a, k) for k in ("rows", "cols", "S", "NL", "PM", "heads", "model")}) + "\n")
    print(json.dumps(dict(out=a.out, size=[top.W, top.H], **hp.check)))
    if a.compile: sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={top.W + 7},{top.H + 2}", "--fabric-offsets=4,1", "--memcpy", "--channels=1", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
