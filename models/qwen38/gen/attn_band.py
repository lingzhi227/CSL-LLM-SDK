"""Row-end band of one KV group of a full-attention layer, feeding the attention core
(gen/attn.py) and taking its output back: geometry, colors, resources, layout (WSE-3, SDK 2.10.1).

Band (one column of row ends, x = XB; in the real layer the row-end column of the region):
NB = 8 slice groups x 14 rows. Slice group g (rows 14g .. 14g+13) holds dim slice c = 7 − g of
the group's 6 query heads, k and v:

    offset  0  1  2  3  4  5  6  7  8  9  10 11 12 13
    role    q0 g0 q1 g1 q2 g2 q3 g3 q4 g4 q5 g5 k  v       (q_h, gate_h: head h of the group)

A row end holds the 32 A-phase outputs of its (role, slice): the q_proj rows of head h, dims of
slice c (q half of the head's 512 outputs, Qwen3_5Attention `view(..., head_dim*2)` + chunk), the
gate rows of the same dims, or k_proj / v_proj rows. Slices: c = 0 -> dims [0,16) ∪ [32,48),
c = 1 -> [16,32) ∪ [48,64), c >= 2 -> [32c, 32c+32): every RoPE pair (d, d+32), d < 32, sits in
one row end (slices 0 and 1), so RoPE needs no exchange. The cache core uses the same slices.

Grid: the core's C = 8 cache columns + softmax column (gen/attn.plan) directly south of the band
(rows NB .. NB+R−1, x = 0..8); slice group g feeds grid column XG[g] (increasing with g, so no
two paths cross on one color).

Per decode step (csl/attn/band.csl, csl/attn/cache.csl, csl/attn/softmax.csl):
    band.bc      root (band centre) -> all row ends: go, then the tree results (12 f32)
    band.tree    two-level tree over the 112 row ends (n = 12): phase 1 sums of squares
                 (slot h for q_h, 6 for k), phase 2 FP8 group absmax (slot 6·half + h)
    band.gather  per slice group: q0 -> q1 -> .. -> q5 -> k -> v (send own 16 words, then forward);
                 v sends [v | k | q5 .. q0] (128 words) west and south on attn.q into the column
    attn.done    the slice owner (top cache row) returns ob[0..5][slice] (192 f32) north, east and
                 down the slice group's gate rows
    band.land    gate row end h -> q row end h above it: [scale | 16 FP8 operands]

Out-projection input (B phase, proposal): 16 operands + 1 scale per row end on the 96 q and gate
rows of the band: gate row (h, c) keeps operands of dims slice(c)[0:16], q row (h, c) gets
slice(c)[16:32]; a 128-group (h, half) = 8 row ends, one scale each.

    python3 gen/attn_band.py --R 8 --NR 8 --T0 60 --steps 4 --out csl/attn/build/band-r8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen import attn as A  # noqa: E402
from gen.collectives import (MEMCPY_COLORS, ColorRegistry, PEResources, Region, Route,  # noqa: E402
                             column_multicast, column_reduce, csl_color_configs, csl_struct,
                             merge_routes, reduce_resources, verify)

NG = 8                      # slice groups (= cache columns C)
GROUP = 14                  # rows per slice group
NB = NG * GROUP             # band rows
SEG = 32                    # values per row end
NV = 12                     # band tree / broadcast vector
KIND_Q, KIND_K, KIND_V, KIND_G = 0, 1, 2, 3
K_SLOT = 6                  # norm slot of k
GATHER_OFFSETS = (0, 2, 4, 6, 8, 10, 12, 13)   # q0 .. q5, k, v
EPS = 1e-6                  # rms_norm_eps
RSQRT_MAGIC = 0x5F3759DF
RSQRT_NEWTON = 3
LOG2E = 1.4426950408889634
N_BTS = 12                  # band.csl BTS_*
RECW = 96                   # band.csl record words per step
INW = 3 * SEG               # band.csl input words per step
START_DELAY = 8000
GAP = 4000
HOP, RX_DELAY = 2, 11


def role_of(offset: int) -> Tuple[int, int]:
    """(kind, head) of a row offset inside a slice group."""
    if offset < 12:
        return (KIND_Q if offset % 2 == 0 else KIND_G), offset // 2
    return (KIND_K, 0) if offset == 12 else (KIND_V, 0)


def slice_of_group(g: int) -> int:
    return NG - 1 - g


def slice_dims(c: int) -> List[int]:
    if c == 0:
        return list(range(0, 16)) + list(range(32, 48))
    if c == 1:
        return list(range(16, 32)) + list(range(48, 64))
    return list(range(32 * c, 32 * c + 32))


def band_ex() -> Dict[str, str]:
    d = {"neg_log2e": A.f32(-LOG2E), "ymin": A.YMIN, "split": A.SPLIT}
    d.update({f"c{k}": A.f32(c) for k, c in enumerate(A.POLY)})
    return {k: f"@as(f32, {v!r})" for k, v in d.items()}


def l_path(src: Tuple[int, int], corner: Tuple[int, int], dst: Tuple[int, int]) -> Dict[Tuple[int, int], Route]:
    """Routes of one stream src -> corner -> dst (two straight legs); dst has tx = (the caller's)."""
    steps = []
    for (a, b) in ((src, corner), (corner, dst)):
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = abs(dx) + abs(dy)
        d = ("EAST" if dx > 0 else "WEST") if dx else ("SOUTH" if dy > 0 else "NORTH")
        steps += [d] * n
    opp = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}
    mv = {"NORTH": (0, -1), "SOUTH": (0, 1), "EAST": (1, 0), "WEST": (-1, 0)}
    out, pos, rx = {}, src, "RAMP"
    for d in steps:
        out[pos] = Route(rx, (d,))
        pos = (pos[0] + mv[d][0], pos[1] + mv[d][1])
        rx = opp[d]
    out[pos] = Route(rx, ("RAMP",))
    return out


def plan(R: int = 8, NR: int = 8, T0: int = 60, steps: int = 4) -> dict:
    core = A.plan(NG, R, NR, T0, steps, owner="top", mroot="centre")
    assert core["C"] == NG and core["D"] == SEG and core["ro"] == 0
    W = core["W"] + 1                     # grid columns 0..8 + the band column
    XB = W - 1
    YG = NB                               # top cache row
    H = NB + R
    dy = YG - 1                           # core y (1..R) -> layout y
    cols = [x for x in range(core["W"]) if x != core["xs"]]
    XG = cols                             # grid column of slice group g
    c_q = core["q_mc"].colors[0]
    c_o = core["c_done"]
    breg = ColorRegistry(reserved=tuple(MEMCPY_COLORS) + (c_q, c_o))
    band = Region(XB, 0, 1, NB)
    root = NB // 2
    tree = column_reduce(band, breg, NV, "auto", "band.tree", root=root)
    bc = column_multicast(band, breg, NV, "band.bc", root=root)
    c_ga = breg.alloc("band.gather", 2)
    (c_ld,) = breg.alloc("band.land")
    checks = {"band.tree": verify(tree), "band.bc": verify(bc)}

    routes: Dict[Tuple[int, int], List[Dict[int, Route]]] = {}

    def add(pe, color, route):
        routes.setdefault(pe, []).append({color: route})

    for g in range(NG):
        y0 = GROUP * g
        # gather chain q0 -> .. -> v
        for s in range(len(GATHER_OFFSETS) - 1):
            a, b = y0 + GATHER_OFFSETS[s], y0 + GATHER_OFFSETS[s + 1]
            col = c_ga[s % 2]
            add((XB, a), col, Route("RAMP", ("SOUTH",)))
            for yy in range(a + 1, b):
                add((XB, yy), col, Route("NORTH", ("SOUTH",)))
            add((XB, b), col, Route("NORTH", ("RAMP",)))
        # packet: v row end -> west -> south into the cache column (the column multicast takes over)
        exit_y = y0 + GATHER_OFFSETS[-1]
        for pe, rt in l_path((XB, exit_y), (XG[g], exit_y), (XG[g], YG)).items():
            if pe[1] < YG:
                add(pe, c_q, rt)
        # o return: owner (XG[g], YG) -> north -> east -> down the group's rows to the last gate row
        last_gate = y0 + 11
        path = l_path((XG[g], YG), (XG[g], y0), (XB, y0))
        for pe, rt in path.items():
            if pe == (XB, y0):
                rt = Route(rt.rx, ("SOUTH",))
            add(pe, c_o, rt)
        for yy in range(y0 + 1, last_gate + 1):
            kind, _ = role_of(yy - y0)
            tx = (("RAMP",) if kind == KIND_G else ()) + (("SOUTH",) if yy < last_gate else ())
            add((XB, yy), c_o, Route("NORTH", tx))
        # landing: gate row end h -> q row end h (one hop north)
        for h in range(6):
            add((XB, y0 + 2 * h + 1), c_ld, Route("RAMP", ("NORTH",)))
            add((XB, y0 + 2 * h), c_ld, Route("SOUTH", ("RAMP",)))
    for y in range(NB):
        routes.setdefault((XB, y), []).extend([tree.pe(XB, y).routes, bc.pe(XB, y).routes])

    bres = PEResources()
    tree_res = reduce_resources(bres, "tree")
    bc_res = {"iq": bres.iq("bc.in"), "oq": bres.oq("bc.out"), "ut": bres.ut("bc"),
              "t_go": bres.task("bc.go"), "t_vec": bres.task("bc.vec")}
    ga_res = {"iq": bres.iq("ga.in"), "oq": bres.oq("ga.out"), "ut": bres.ut("ga"),
              "t_own": bres.task("ga.own"), "t_fwd": bres.task("ga.fwd")}
    o_res = {"iq": bres.iq("o.in"), "ut": bres.ut("o"), "t": bres.task("o")}
    ld_res = {"iq": bres.iq("ld.in"), "oq": bres.oq("ld.out"), "ut": bres.ut("ld"), "t": bres.task("ld")}
    start_eq = HOP * max(root, NB - 1 - root) + RX_DELAY + 40
    return dict(core=core, W=W, H=H, XB=XB, YG=YG, dy=dy, XG=XG, R=R, NR=NR, T0=T0, steps=steps,
                c_q=c_q, c_o=c_o, c_ga=c_ga, c_ld=c_ld, breg=breg, tree=tree, bc=bc, root=root,
                routes=routes, checks=checks, bres=bres, tree_res=tree_res, bc_res=bc_res, ga_res=ga_res,
                o_res=o_res, ld_res=ld_res, start_eq=start_eq)


def band_role(p: dict, y: int) -> dict:
    g, off = divmod(y, GROUP)
    kind, h = role_of(off)
    c = slice_of_group(g)
    slot = h if kind == KIND_Q else K_SLOT if kind == KIND_K else 6 * (c // 4) + h if kind == KIND_G else 0
    dist = abs(y - p["root"])
    wait_eq = max(0, p["start_eq"] - HOP * dist - RX_DELAY) if y != p["root"] else p["start_eq"]
    return dict(kind=kind, head=h, slot=slot, rope=(kind in (KIND_Q, KIND_K) and c in (0, 1)),
                root=(y == p["root"]), wait_eq=wait_eq, group=g, slice=c, offset=off)


def emit_layout(p: dict, prog_dir: str) -> str:
    core, W, H, XB = p["core"], p["W"], p["H"], p["XB"]
    dims = dict(STEPS=p["steps"], N_BTS=N_BTS, RECW=RECW, INW=INW, START_DELAY=START_DELAY,
                START_EQ=p["start_eq"], GAP=GAP, NV=NV)
    nrm = {"eps": f"@as(f32, {A.f32(EPS)!r})", "inv_hd": f"@as(f32, {1.0 / A.HD!r})",
           "magic": RSQRT_MAGIC, "newton": RSQRT_NEWTON}
    out = [f"// Generated by gen/attn_band.py — attention band of one KV group: {NB} row ends at x = {XB},",
           f"// cache grid ({core['C']} columns, R = {p['R']}, NR = {p['NR']}) at rows {p['YG']} .. {H - 1};",
           f"// band colors {p['breg'].table()}, core colors {core['reg'].table()}",
           f'const memcpy = @import_module("<memcpy/get_params>", .{{ .width = {W}, .height = {H} }});',
           "", "layout {", f"  @set_rectangle({W}, {H});"]
    routes = {pe: list(r) for pe, r in p["routes"].items()}
    # grid (core) PEs, the owner's output goes north on attn.done
    tiles = {}
    for x, y, line, rts in A.grid_tiles(core, prog_dir, dy=p["dy"], pk=A.packet_layout(SEG, "vkq"), done=False):
        tiles[(x, y)] = line
        routes.setdefault((x, y), []).extend(rts)
    for y in range(NB):
        r = band_role(p, y)
        ga_first = r["kind"] == KIND_G or r["offset"] == 0
        if r["kind"] == KIND_G:
            ga = dict(c_in=0, c_out=0, first=True, stage=0)
        else:
            s = GATHER_OFFSETS.index(r["offset"])
            c_out = p["c_q"] if r["kind"] == KIND_V else p["c_ga"][s % 2]
            ga = dict(c_in=p["c_ga"][(s - 1) % 2] if s else 0, c_out=c_out, first=ga_first, stage=s)
        role = {k: r[k] for k in ("kind", "head", "slot", "rope", "root", "wait_eq")}
        fields = [f".memcpy_params = memcpy.get_params({XB})", f".dims = {csl_struct(dims)}",
                  f".role = {csl_struct(role)}", f".nrm = {csl_struct(nrm)}", f".ex = {csl_struct(band_ex())}",
                  f".tree = {csl_struct(p['tree'].pe(XB, y).cfg)}", f".tree_res = {csl_struct(p['tree_res'])}",
                  f".bc_c = {p['bc'].colors[0]}", f".bc_res = {csl_struct(p['bc_res'])}",
                  f".ga = {csl_struct(ga)}", f".ga_res = {csl_struct(p['ga_res'])}",
                  f".o_c = {p['c_o']}", f".o_res = {csl_struct(p['o_res'])}",
                  f".ld_c = {p['c_ld']}", f".ld_res = {csl_struct(p['ld_res'])}"]
        tiles[(XB, y)] = f'  @set_tile_code({XB}, {y}, "{prog_dir}/band.csl", .{{ {", ".join(fields)} }});'
    for (x, y) in [(x, y) for y in range(H) for x in range(W)]:
        if (x, y) not in tiles:
            tiles[(x, y)] = (f'  @set_tile_code({x}, {y}, "{prog_dir}/idle.csl", '
                             f'.{{ .memcpy_params = memcpy.get_params({x}) }});')
    for y in range(H):
        for x in range(W):
            out.append(tiles[(x, y)])
            if (x, y) in routes:
                out.extend(csl_color_configs(x, y, merge_routes(*routes[(x, y)])))
    out += [""] + [f'  @export_name("{n}", [*]{t}, true);' for n, t in A.EXPORTS]
    out += ['  @export_name("f_init", fn()void);', '  @export_name("f_run", fn()void);', "}"]   # f_init: region protocol
    return "\n".join(out) + "\n"


def spec_of(p: dict) -> dict:
    core = p["core"]
    return dict(R=p["R"], NR=p["NR"], T0=p["T0"], steps=p["steps"], W=p["W"], H=p["H"], XB=p["XB"], YG=p["YG"],
                XG=p["XG"], NB=NB, GROUP=GROUP, NG=NG, SEG=SEG, NV=NV, root=p["root"], start_eq=p["start_eq"],
                N_BTS=N_BTS, RECW=RECW, INW=INW, N_TS=A.N_TS, N_TSS=A.N_TSS, PW=core["PW"], QW=core["QW"],
                xs=core["xs"], rm=core["rm"], EPS=EPS, colors_band=p["breg"].table(), colors_core=core["reg"].table(),
                verify=dict(p["checks"], **core["checks"]), tree_segment=p["tree"].info.get("segment"),
                band_resources=p["bres"].table(), cache_resources=core["cres"].table(),
                softmax_resources=core["sres"].table(), fabric_dims=[p["W"] + 7, p["H"] + 2],
                roles=[band_role(p, y) for y in range(NB)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=8, help="cache rows")
    ap.add_argument("--NR", type=int, default=8, help="positions per cache PE")
    ap.add_argument("--T0", type=int, default=60)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--out", required=True, help="build directory")
    a = ap.parse_args()
    bdir = Path(a.out).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    p = plan(a.R, a.NR, a.T0, a.steps)
    prog_dir = os.path.relpath(ROOT / "csl" / "attn", bdir)
    (bdir / "layout.csl").write_text(emit_layout(p, prog_dir))
    spec = spec_of(p)
    (bdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(json.dumps(dict(build=str(bdir), fabric_dims=spec["fabric_dims"], band_colors=spec["colors_band"],
                          core_colors=spec["colors_core"], tree_segment=spec["tree_segment"])))


if __name__ == "__main__":
    main()
