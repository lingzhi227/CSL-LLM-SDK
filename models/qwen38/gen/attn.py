"""Decode-step attention core of one KV head group over a distributed KV cache: constants,
geometry, colors, resources and layout emission (WSE-3, SDK 2.10.1).

Model (Qwen3.8 full-attention layer, `Qwen3_5Attention` + `eager_attention_forward`): 24 query
heads, 4 KV heads, head_dim 256, GQA group = 6 query heads per KV head, scaling 256^-0.5.
q, k arrive RMS-normed and RoPE'd (bf16), v plain (bf16).

Placement (layout coordinates, x east, y south; one KV group):

    y = 0          feeder row: feeder (x, 0) multicasts the column packet
                   [q[:, slice] (NH·D f16) | k[slice] (D f16) | v[slice] (D f16)] down column x.
                   In the real layer these are the q/k/v row ends.
    y = 1 .. R     cache rows: row r = y − 1 holds positions [r·NR, (r+1)·NR).
    x ≠ xs         cache column with dim slice c = x (x < xs) or x − 1 (x > xs), D = 256 / C dims:
                   cache PE (x, y) keeps K^T[slice][block] and V[block][slice] (f16).
    x = xs         softmax column: the row's score sum lands here (row reduce root, rounded to
                   bf16), the local max goes up/down the column (max reduce + broadcast), the row's
                   l = Σ 2^PSHIFT·exp(s − m) is summed to the l root, r = 1/l comes back, and the
                   softmax PE sends p' = f16(2^PSHIFT·bf16(e·r)) (the normalized bf16 probabilities)
                   along the row.

Per decode step (see csl/attn/cache.csl, softmax.csl):
    attn.q     column multicast feeder -> cache column (4D words); the owner row of position t
               appends k, v first
    attn.srow  row reduce of the partial scores S[j][h] (NR·NH f32) to the softmax PE
    attn.mx    max reduce (NH f32) along the softmax column to (xs, 1 + rm) (csl/attn/reduce_max.csl)
    attn.mbc   column multicast of the global max m from (xs, 1 + rm)
    attn.lsum  column reduce of l_r (NH f32) along the softmax column to the owner row (the root,
               lroot, inverts l: r = 1/l)
    attn.rbc   column multicast of r (NH f32) from lroot to every softmax PE, before PV
    attn.p     row multicast softmax PE -> cache row: p' (NR·NH f16)
    attn.acc   column reduce of acc (NH·D f32) to the owner row 1 + ro: o = acc·2^-PSHIFT, bf16
    attn.done  owner -> feeder of its column (1 word): "step done" (test closed loop)

Colors come from gen.collectives.ColorRegistry, queues/microthreads/tasks from PEResources.

    python3 gen/attn.py --C 8 --NR 8 --R 8 --T0 56 --steps 8 --out-dir csl/attn/build/c8r8n8
    # writes layout.csl + spec.json (fabric dims, colors, constants) for tests/test_attn_core.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]          # spatial/
sys.path.insert(0, str(ROOT))
from gen.collectives import (MEMCPY_COLORS, ColorRegistry, PEResources, Region, Route, column_multicast,  # noqa: E402
                             column_reduce, csl_color_configs, csl_struct, merge_routes,
                             multicast_resources, reduce_resources, row_multicast, row_reduce,
                             unicast_routes, verify)

# ----------------------------------------------------------------------------
# Model and kernel constants (the single source: ref/attn.py and the CSL get them from here)
# ----------------------------------------------------------------------------

NH = 6                       # query heads per KV group (24 / 4)
HD = 256                     # head_dim
SCALE = HD ** -0.5           # 1/16, a power of two
PSHIFT = 15                  # p' = 2^PSHIFT · exp(s − m): p' in (0, 2^15] stays a normal f16 down to p = 2^-29
YMIN = -125.0                # clamp of the exp2 argument (log2 units): keeps the exponent field normal
MASK = -(2.0 ** 100)         # score bias of a slot that holds no position yet (exp -> 2^-110 -> f16 0)
SPLIT = 65537.0              # 2^16 + 1: Veltkamp split, bf16 RNE in 3 ops (csl/lib/vecmath.csl)
RCP_MAGIC_HI = 0x7EF3        # 1/l start: high half of 0x7EF311C3 minus the high half of l (low half 0)
NEWTON = 3                   # Newton steps of 1/l
# 2^f on [-1/2, 1/2]: degree-4 minimax (relative error 2.7e-6; the degree-5 Taylor of vecmath.csl:
# 3.3e-6), f32 coefficients, then scaled by 2^PSHIFT (exact)
POLY = (0.9999992847442627, 0.6931217908859253, 0.240247443318367, 0.05591786280274391,
        0.009570102207362652)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


CEXP = f32(math.log2(math.e) * SCALE)          # exp2 argument per raw score unit (log2(e)/16)
POLY_SCALED = tuple(f32(f32(c) * 2.0 ** PSHIFT) for c in POLY)


def exp_struct() -> Dict[str, str]:
    """softmax_math.csl constants: exp2 (cexp, ymin, c0..c4), the bf16 split and p' = 2^PSHIFT·p."""
    d = {"cexp": CEXP, "ymin": YMIN, "split": SPLIT, "pscale": 2.0 ** PSHIFT}
    d.update({f"c{k}": c for k, c in enumerate(POLY_SCALED)})
    return {k: f"@as(f32, {v!r})" for k, v in d.items()}


START_DELAY = 6000           # feeder cycles before the first packet (launch skew)
GAP = 4000                   # feeder cycles between a step's done and the next packet
N_TS = 7                     # cache PE timestamps per step (cache.csl TS_*)
N_TSS = 8                    # softmax PE timestamps per step (softmax.csl TSS_*)
N_FTS = 3                    # feeder timestamps per step (feeder.csl FTS_*)


# ----------------------------------------------------------------------------
# Probe layout (tests/attn/probe_pe.csl)
# ----------------------------------------------------------------------------

def emit_probe_layout(D: int, NR: int, prog: str = "probe_pe.csl") -> str:
    """prog = path of tests/attn/probe_pe.csl relative to the layout file."""
    names = [("kt", "u16"), ("vv", "u16"), ("q", "u16"), ("s", "f32"), ("m", "f32"), ("e", "f32"),
             ("l", "f32"), ("p", "u16"), ("acc", "f32"), ("cvt_in", "f32"), ("cvt_out", "u16"),
             ("fm_acc", "f32"), ("fm_vec", "u16"), ("fm_sc", "u16"), ("fm_out", "f32"), ("cycles", "u32")]
    out = ["// Generated by gen/attn.py --probe: one PE of tests/attn/probe_pe.csl",
           'const memcpy = @import_module("<memcpy/get_params>", .{ .width = 1, .height = 1 });',
           "layout {", "  @set_rectangle(1, 1);",
           f'  @set_tile_code(0, 0, "{prog}", .{{ .memcpy_params = memcpy.get_params(0), .D = {D}, '
           f".NR = {NR}, .NH = {NH}, .ex = {csl_struct(exp_struct())} }});"]
    out += [f'  @export_name("{n}", [*]{t}, true);' for n, t in names]
    out += ['  @export_name("f_run", fn()void);', "}"]
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------
# Plan and layout of one KV group
# ----------------------------------------------------------------------------

def plan(C: int, R: int, NR: int, T0: int, steps: int, owner: str = "top", mroot: str = "centre",
         seg_acc=None, seg_mx=None, P: int = 1, mp: bool = False, reserved=(), NL: int = 1) -> dict:
    """C cache columns (D = 256/C dims each) x R cache rows (NR positions each), softmax column
    in the middle, feeder row on top. owner: column-reduce root row ('top' = first cache row,
    'centre'); mroot: max-reduce root row ('centre' or 'top'). seg_*: tree segment (None = chain,
    'auto' = gen.collectives.best_segment). P query positions per pass (MTP verify); mp=True uses
    the batched kernels csl/attn/cache_mp.csl / softmax_mp.csl (required for P > 1)."""
    assert HD % C == 0 and NR & (NR - 1) == 0 and 2 <= NR <= 64
    D = HD // C
    assert P == 1 or mp, "P > 1 needs the batched kernels (mp=True)"
    assert NL == 1 or not mp, "layers per cache PE: single-position kernels"
    assert T0 + -(-steps * P // NL) <= R * NR, "cache capacity"
    assert T0 + steps * P < 131072, "positions (ref/rope.py T_MAX)"
    W, H = C + 1, R + 1
    xs = C // 2
    ro = 0 if owner == "top" else R // 2
    rm = R // 2 if mroot == "centre" else 0
    NQ = NH * P                                            # query rows per pass
    QW = (NH + 2) * D * P // 2
    PW = NQ * NR // 2
    reg = ColorRegistry(reserved=tuple(MEMCPY_COLORS) + tuple(reserved))   # reserved: e.g. a region's link colors
    full = Region(0, 0, W, H)
    cache = Region(0, 1, W, R)
    smx = Region(xs, 1, 1, R)
    q_mc = column_multicast(full, reg, QW, "attn.q", root=0)
    srow = row_reduce(cache, reg, NQ * NR, None, "attn.srow", root=xs)
    p_mc = row_multicast(cache, reg, PW, "attn.p", root=xs)
    mx = column_reduce(smx, reg, NQ, seg_mx, "attn.mx", root=rm)
    mbc = column_multicast(smx, reg, NQ, "attn.mbc", root=rm)
    acc = column_reduce(cache, reg, NQ * D, seg_acc, "attn.acc", root=ro)
    lsum = column_reduce(smx, reg, NQ, None, "attn.lsum", root=ro)
    rbc = column_multicast(smx, reg, NQ, "attn.rbc", root=ro)   # r = 1/l from the l root, before PV
    (color_done,) = reg.alloc("attn.done")
    done_routes = unicast_routes(H, 1 + ro, 0, "y")        # offsets 1+ro .. 0 of each cache column
    checks = {c.name: verify(c) for c in (q_mc, srow, p_mc, mx, mbc, acc, lsum, rbc)}

    cres = PEResources()                                   # cache PE program
    q_res = {"iq": cres.iq("q"), "ut": cres.ut("q"), "t": cres.task("q")}
    c_srow = reduce_resources(cres, "srow")
    c_p = multicast_resources(cres, "p")
    c_acc = reduce_resources(cres, "acc")
    c_done_res = {"oq": cres.oq("done"), "ut": cres.ut("done")}
    sres = PEResources()                                   # softmax PE program
    s_srow = reduce_resources(sres, "srow")
    s_mx = reduce_resources(sres, "mx")
    s_mbc = multicast_resources(sres, "mbc")
    # the softmax PE only sends p: no input queue (the field is never bound); l_r's reduce needs
    # its acc input only at a two-armed root, which must then be the max root (no m receive there)
    s_p = {"iq": s_mbc["iq"], "oq": sres.oq("p.out"), "ut": sres.ut("p"), "done": sres.task("p.done")}
    if any(lsum.pe(xs, 1 + r).cfg["acc"] for r in range(R)):
        assert ro == rm, "a two-armed l root shares its input queue with the m multicast receive"
    s_ls = {"iq_acc": s_mbc["iq"], "iq_fwd": sres.iq("lsum.fwd"), "oq": sres.oq("lsum.out"),
            "ut": sres.ut("lsum"), "done": sres.task("lsum.done"), "step": sres.task("lsum.step")}
    s_rbc = rbc_resources(sres, R, xs, dict(srow=(srow, s_srow), mx=(mx, s_mx), mbc=(mbc, s_mbc), lsum=(lsum, s_ls)),
                          rbc)
    fres = PEResources()                                   # feeder program
    f_mc = multicast_resources(fres, "q")
    f_done = {"iq": fres.iq("done"), "ut": fres.ut("done"), "t": fres.task("done")}
    return dict(C=C, R=R, NR=NR, D=D, T0=T0, steps=steps, P=P, NQ=NQ, mp=mp, NL=NL, W=W, H=H, xs=xs, ro=ro, rm=rm,
                QW=QW, PW=PW,
                owner=owner, mroot=mroot, reg=reg, q_mc=q_mc, srow=srow, p_mc=p_mc, mx=mx, mbc=mbc, acc=acc, lsum=lsum,
                rbc=rbc, s_rbc=s_rbc,
                c_done=color_done, done_routes=done_routes, checks=checks,
                q_res=q_res, c_srow=c_srow, c_p=c_p, c_acc=c_acc, c_done_res=c_done_res,
                s_srow=s_srow, s_mx=s_mx, s_mbc=s_mbc, s_p=s_p, s_ls=s_ls, f_mc=f_mc, f_done=f_done,
                cres=cres, sres=sres, fres=fres)


def rbc_resources(sres: PEResources, R: int, xs: int, roles: dict, rbc) -> list:
    """Per softmax row: the `res` of its attn.rbc instance (the root sends r, the others receive it).
    The receive needs an input queue, and the softmax family already holds all six; every PE uses at
    most five of them (mx acc only at the max root, the m receive everywhere else), so each row takes
    an input queue its own roles leave free. Microthread, output queue and task are new."""
    common = {"oq": sres.oq("rbc.out"), "ut": sres.ut("rbc"), "done": sres.task("rbc.done")}
    keys = dict(acc="iq_acc", fwd="iq_fwd", recv="iq")
    out = []
    for r in range(R):
        used = set()
        for coll, res in roles.values():
            cfg = coll.pe(xs, 1 + r).cfg
            for flag, key in keys.items():
                if cfg.get(flag) and key in res:
                    used.add(res[key])
        free = [q for q in PEResources.QUEUES if q not in used]
        if not free and rbc.pe(xs, 1 + r).cfg["recv"]:
            raise RuntimeError(f"softmax row {r}: no input queue left for the r broadcast")
        out.append(dict(common, iq=free[0] if free else common["oq"]))
    return out


EXPORTS = (("kt", "u16"), ("vv", "u16"), ("orec", "f32"), ("obrec", "f32"), ("ts", "u32"), ("mrec", "f32"),
           ("prec", "u32"), ("pkts", "u32"), ("fts", "u32"), ("ctl", "u32"))   # ctl: cache, softmax, region band


def packet_layout(D: int, order: str = "qkv", P: int = 1) -> Dict[str, object]:
    """f16 offsets of the column packet. 'qkv' (feeder test): [q0 .. q5 | k | v];
    'vkq' (row-end gather chain, gen/attn_band.py): [v | k | q5 .. q0]."""
    # P positions ('qkv' only): q of (position p, head h) at (p·6 + h)·D, k / v of p at k / v + p·D
    if order == "qkv":
        return {"q0": 0, "qstep": D, "k": NH * D * P, "v": NH * D * P + D * P, "oret": False}
    assert P == 1
    return {"q0": (NH + 1) * D, "qstep": -D, "k": D, "v": 0, "oret": True}


def grid_tiles(p: dict, prog_dir: str, dy: int = 0, pk=None, done: bool = True, dx: int = 0,
               run: str = ".regions = 1, .region = 0"):
    """(x, y, @set_tile_code line, routes) of every softmax and cache PE of the core, at layout rows
    core y + dy (core y = 1 .. R). pk: packet layout (default 'qkv'); done=False leaves out the
    owner -> feeder done routes (the caller routes the owner's output itself). run: the run-control
    params of cache.csl / softmax.csl (csl/lib/runctl.csl; a region passes its layout constants)."""
    W, R, NR, D, S, xs = p["W"], p["R"], p["NR"], p["D"], p["steps"], p["xs"]
    cd = p["c_done"]
    ow = {"split": f"@as(f32, {SPLIT!r})", "unscale": f"@as(f32, {2.0 ** -PSHIFT!r})"}   # owner: bf16(acc·2^-PSHIFT)
    rc = {"magic_hi": RCP_MAGIC_HI, "newton": NEWTON}
    mp, P, NQ = p["mp"], p["P"], p["NQ"]
    NL = p.get("NL", 1)
    cdims = dict(NH=NH, D=D, NR=NR, STEPS=S, T0=p["T0"], NL=NL, N_TS=N_TS, QW=p["QW"], PW=p["PW"])
    sdims = dict(NH=NH, NR=NR, STEPS=S, T0=p["T0"], NL=NL, N_TSS=N_TSS, PW=p["PW"], PREC=p["PW"] + 2 * NH)
    if mp:
        cdims = dict(NH=NH, D=D, NR=NR, P=P, STEPS=S, T0=p["T0"], N_TS=N_TS, QW=p["QW"], PW=p["PW"])
        sdims = dict(NQ=NQ, HEADS=NH, P=P, NR=NR, STEPS=S, T0=p["T0"], N_TSS=N_TSS, PW=p["PW"],
                     PREC=p["PW"] + 2 * NQ)
    cache_prog, smx_prog = ("cache_mp.csl", "softmax_mp.csl") if mp else ("cache.csl", "softmax.csl")
    rf = [] if mp else [run]                               # the batched kernels have no run control
    pk = pk or packet_layout(D, P=P)
    for x in range(W):
        mp = f"memcpy.get_params({x + dx})"
        for y in range(1, R + 1):
            r = y - 1
            if x == xs:
                role = {"r": r, "mroot": r == p["rm"], "lroot": r == p["ro"]}
                fields = [f".memcpy_params = {mp}", *rf, f".dims = {csl_struct(sdims)}", f".role = {csl_struct(role)}",
                          f".rc = {csl_struct(rc)}", f".ex = {csl_struct(exp_struct())}",
                          f".MASK = @as(f32, {MASK!r})",
                          f".ls = {csl_struct(p['lsum'].pe(x, y).cfg)}", f".ls_res = {csl_struct(p['s_ls'])}",
                          f".srow = {csl_struct(p['srow'].pe(x, y).cfg)}", f".srow_res = {csl_struct(p['s_srow'])}",
                          f".mx = {csl_struct(p['mx'].pe(x, y).cfg)}", f".mx_res = {csl_struct(p['s_mx'])}",
                          f".mbc = {csl_struct(p['mbc'].pe(x, y).cfg)}", f".mbc_res = {csl_struct(p['s_mbc'])}",
                          f".pm = {csl_struct(p['p_mc'].pe(x, y).cfg)}", f".pm_res = {csl_struct(p['s_p'])}",
                          f".rb = {csl_struct(p['rbc'].pe(x, y).cfg)}", f".rb_res = {csl_struct(p['s_rbc'][r])}"]
                line = f'  @set_tile_code({x + dx}, {y + dy}, "{prog_dir}/{smx_prog}", .{{ {", ".join(fields)} }});'
                routes = [p["srow"].pe(x, y).routes, p["p_mc"].pe(x, y).routes, p["mx"].pe(x, y).routes,
                          p["mbc"].pe(x, y).routes, p["lsum"].pe(x, y).routes, p["rbc"].pe(x, y).routes]
            else:
                role = {"r": r, "owner": r == p["ro"]}
                fields = [f".memcpy_params = {mp}", *rf, f".dims = {csl_struct(cdims)}", f".pk = {csl_struct(pk)}",
                          f".role = {csl_struct(role)}",
                          f".ow = {csl_struct(ow)}", f".q_c = {p['q_mc'].colors[0]}", f".q_res = {csl_struct(p['q_res'])}",
                          f".srow = {csl_struct(p['srow'].pe(x, y).cfg)}", f".srow_res = {csl_struct(p['c_srow'])}",
                          f".pm = {csl_struct(p['p_mc'].pe(x, y).cfg)}", f".pm_res = {csl_struct(p['c_p'])}",
                          f".acc = {csl_struct(p['acc'].pe(x, y).cfg)}", f".acc_res = {csl_struct(p['c_acc'])}",
                          f".done_c = {cd}", f".done_res = {csl_struct(p['c_done_res'])}"]
                line = f'  @set_tile_code({x + dx}, {y + dy}, "{prog_dir}/{cache_prog}", .{{ {", ".join(fields)} }});'
                routes = [p["q_mc"].pe(x, y).routes, p["srow"].pe(x, y).routes, p["p_mc"].pe(x, y).routes,
                          p["acc"].pe(x, y).routes]
                if done and y in p["done_routes"]:
                    routes.append({cd: p["done_routes"][y]})
            yield x + dx, y + dy, line, routes


def emit_layout(p: dict, prog_dir: str) -> str:
    """layout.csl text; prog_dir = path of csl/attn relative to the layout file."""
    W, H, xs, R, NR, D, S = p["W"], p["H"], p["xs"], p["R"], p["NR"], p["D"], p["steps"]
    cd = p["c_done"]
    out = [f"// Generated by gen/attn.py — attention core of one KV group: {p['C']} cache columns "
           f"(D = {D}) x {R} rows (NR = {NR}),",
           f"// softmax column x = {xs}, feeder row y = 0, owner row y = {1 + p['ro']}, max root y = {1 + p['rm']}.",
           f"// T0 = {p['T0']} cached positions, {S} decode steps. Colors: {p['reg'].table()}",
           f'const memcpy = @import_module("<memcpy/get_params>", .{{ .width = {W}, .height = {H} }});',
           "", "layout {", f"  @set_rectangle({W}, {H});"]
    for x in range(W):
        mp = f"memcpy.get_params({x})"
        if x == xs:
            out.append(f'  @set_tile_code({x}, 0, "{prog_dir}/idle.csl", .{{ .memcpy_params = {mp} }});')
        else:
            fields = [f".memcpy_params = {mp}", f".STEPS = {S}", f".QW = {p['QW']}", f".N_FTS = {N_FTS}",
                      f".GAP = {GAP}", f".START_DELAY = {START_DELAY}",
                      f".mc = {csl_struct(p['q_mc'].pe(x, 0).cfg)}", f".mc_res = {csl_struct(p['f_mc'])}",
                      f".done_c = {cd}", f".done_res = {csl_struct(p['f_done'])}"]
            out.append(f'  @set_tile_code({x}, 0, "{prog_dir}/feeder.csl", .{{ {", ".join(fields)} }});')
            out.extend(csl_color_configs(x, 0, merge_routes(p["q_mc"].pe(x, 0).routes,
                                                            {cd: p["done_routes"][0]})))
    for x, y, line, routes in grid_tiles(p, prog_dir):
        out.append(line)
        out.extend(csl_color_configs(x, y, merge_routes(*routes)))
    out += [""] + [f'  @export_name("{n}", [*]{t}, true);' for n, t in EXPORTS]
    out += ['  @export_name("f_init", fn()void);', '  @export_name("f_run", fn()void);', "}"]   # f_init: region protocol
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------
# Critical-path model of one decode step (one KV group; the 4 groups of a layer run in parallel)
# ----------------------------------------------------------------------------

# PE-local costs fitted to the simulator runs (docs/attn-core.md §5; cycles). Per decode step:
#   QK  = 6·D ops of NR elements + per head:  6·D·(NR/2 + qk_op) + 6·qk_head
#   PV  = 6·NR ops of D elements + per head:  6·NR·(D/2 + pv_op) + 6·pv_head
#   softmax PE on n = 6·NR scores: transpose + max tree max_fix + max_el·n; exp/sum/f16 exp_fix + exp_el·n
#   owner on n = 6·D outputs: scale + bf16 epi_fix + epi_el·n; owner row of t: k append
#   fits: (D, NR) = (32, 8), (32, 32), (16, 16) within 1 % (QK, PV), 3 % (softmax), 1 % (owner)
OPS = dict(qk_op=1.07, qk_head=42.6, pv_op=0.92, pv_head=47.8, exp_fix=321.0, exp_el=12.8,
           max_fix=73.0, max_el=1.4, epi_fix=84.0, epi_el=3.0, append=80.0, p_rx=21.0, q_rx=0.0,
           recip=159.0, norm_op=22.0, norm_el=0.5)
# eager numerics: l reduce, 1/l at the l root and the r multicast (attn.rbc) precede
# the p packet, and p = f16(2^15 bf16(e r)) costs 6 ops on the softmax PE (recip measured in the
# c8r8n8 run; norm_* estimated with the generic op cost); measured c8r8n8 total 5,856 vs 5,015


def compute_costs(D: int, NR: int, ops: dict = OPS) -> Dict[str, float]:
    return dict(append_k=ops["append"], recip=ops["recip"],
                p_normalize=6 * (ops["norm_op"] + ops["norm_el"] * NH * NR),
                qk=NH * D * (0.5 * NR + ops["qk_op"]) + NH * ops["qk_head"],
                transpose_max=ops["max_fix"] + ops["max_el"] * NH * NR,
                exp_sum_f16=ops["exp_fix"] + ops["exp_el"] * NH * NR,
                pv=NH * NR * (0.5 * D + ops["pv_op"]) + NH * ops["pv_head"],
                epilogue=ops["epi_fix"] + ops["epi_el"] * NH * D)


def step_model(T: int, D: int, NR: int, Gx: int = 1, cm=None, ops: dict = OPS) -> Dict[str, float]:
    """Critical path of one decode step for T cached positions, per-PE shape (D dims, NR positions),
    position blocks on a Gx x Gy grid (each block: C = 256/D cache PEs + 1 softmax PE in a row).
    Collective costs from gen.collectives.CostModel (cm, default SIM): column packet down Gy rows;
    row reduce/multicast inside a block (centre root); the max reduce + broadcast over the grid
    (centre root: a tree along y, then a chain across the Gx block leaders, which are C + 1 hops
    apart); the acc reduce to an edge owner (best tree along y, then the chain across x). Gx = 1
    is the strip of the test (owner on the top cache row)."""
    from gen.collectives import SIM, best_segment
    cm = cm or SIM
    C = HD // D
    R = -(-T // NR)
    Gy = -(-R // Gx)
    Wb = C + 1
    QW, PW = (NH + 2) * D // 2, NH * NR // 2

    def centre_y(n):        # centre-rooted line over Gy rows (tree if it helps)
        if Gy == 1:
            return 0.0
        S = best_segment(Gy // 2 + 1, n, cm, centre=True)
        return cm.centre(Gy, n, S if S < Gy // 2 + 1 else None)

    def edge_y(n):          # edge-rooted line over Gy rows (tree if it helps)
        if Gy == 1:
            return 0.0
        return cm.tree(Gy, n, best_segment(Gy, n, cm))

    def chain_x(n, centre):  # chain over the Gx block leaders, Wb hops apart
        if Gx == 1:
            return 0.0
        stage = cm.stage + (Wb - 1) * cm.hop
        k = Gx // 2 if centre else Gx - 1
        return k * stage + n * cm.elem + cm.fixed_chain

    c = compute_costs(D, NR, ops)
    out = dict(q_delivery=cm.multicast(Gy, QW) + ops["q_rx"], append_k=c["append_k"], qk=c["qk"],
               row_reduce=cm.centre(Wb, NH * NR, None), transpose_max=c["transpose_max"],
               max_reduce_bcast=centre_y(NH) + chain_x(NH, True) + cm.multicast(Gx // 2 * Wb + Gy // 2, NH),
               exp_sum_f16=c["exp_sum_f16"],
               l_reduce_r_bcast=cm.chain(Gy, NH) + c["recip"] + cm.multicast(Gy, NH) if Gy > 1 else c["recip"],
               p_normalize=c["p_normalize"],
               p_mcast=cm.multicast(Wb // 2, PW) + ops["p_rx"], pv=c["pv"],
               acc_reduce=edge_y(NH * D) + chain_x(NH * D, True), epilogue=c["epilogue"])
    out["total"] = sum(out.values())
    out.update(C=C, R=R, Gx=Gx, Gy=Gy, width=Gx * Wb, height=Gy, cache_pes=C * R, softmax_pes=R,
               cache_bytes_per_pe=4 * D * NR)
    return out


# Batched kernels (cache_mp.csl / softmax_mp.csl), P query positions per pass: PE-local costs fitted
# linear in P to the simulator runs P = 1..4 at D = 32, NR = 8 (docs/attn-core.md §10; a + b·P).
OPS_MP = dict(append_qt=(20.0, 268.3), qk=(856.0, 710.0), block_max=(86.0, 21.0), exp=(344.5, 588.3),
              pv=(644.5, 743.5), epilogue=(-29.5, 767.7))


def step_model_mp(T: int, P: int, Gx: int = 1, cm=None, D: int = 32, NR: int = 8) -> Dict[str, float]:
    """Critical path of one verify pass with P query positions (batched kernels, D = 32, NR = 8):
    the PE-local fits of OPS_MP plus the collectives of step_model with every vector P times longer."""
    from gen.collectives import SIM, best_segment
    assert (D, NR) == (32, 8), "OPS_MP is fitted at D = 32, NR = 8"
    cm = cm or SIM
    C = HD // D
    R = -(-T // NR)
    Gy = -(-R // Gx)
    Wb = C + 1
    NQ = NH * P
    QW, PW = (NH + 2) * D * P // 2, NQ * NR // 2

    def centre_y(n):
        if Gy == 1:
            return 0.0
        S = best_segment(Gy // 2 + 1, n, cm, centre=True)
        return cm.centre(Gy, n, S if S < Gy // 2 + 1 else None)

    def edge_y(n):
        return 0.0 if Gy == 1 else cm.tree(Gy, n, best_segment(Gy, n, cm))

    def chain_x(n):
        return 0.0 if Gx == 1 else (Gx // 2) * (cm.stage + (Wb - 1) * cm.hop) + n * cm.elem + cm.fixed_chain

    f = {k: a + b * P for k, (a, b) in OPS_MP.items()}
    out = dict(q_delivery=cm.multicast(Gy, QW), append_qt=f["append_qt"], qk=f["qk"],
               row_reduce=cm.centre(Wb, NQ * NR, None), block_max=f["block_max"],
               max_reduce_bcast=centre_y(NQ) + chain_x(NQ) + cm.multicast(Gx // 2 * Wb + Gy // 2, NQ),
               exp_sum_f16=f["exp"],
               l_reduce_r_bcast=(cm.chain(Gy, NQ) + cm.multicast(Gy, NQ) if Gy > 1 else 0.0) + OPS["recip"],
               p_normalize=6 * (OPS["norm_op"] + OPS["norm_el"] * NQ * NR),
               p_mcast=cm.multicast(Wb // 2, PW) + OPS["p_rx"], pv=f["pv"],
               acc_reduce=edge_y(NQ * D) + chain_x(NQ * D), epilogue=f["epilogue"])
    out["total"] = sum(out.values())
    out.update(P=P, Gx=Gx, Gy=Gy, per_position=out["total"] / P)
    return out


def best_grid_mp(T: int, P: int, cm=None) -> Dict[str, float]:
    R = -(-T // 8)
    return min((step_model_mp(T, P, gx, cm) for gx in range(1, R + 1) if R % gx == 0), key=lambda m: m["total"])


def best_grid(T: int, D: int, NR: int, cm=None, ops: dict = OPS) -> Dict[str, float]:
    R = -(-T // NR)
    cands = [step_model(T, D, NR, gx, cm, ops) for gx in range(1, R + 1) if R % gx == 0]
    return min(cands, key=lambda m: m["total"])


def spec_of(p: dict) -> dict:
    return dict(C=p["C"], R=p["R"], NR=p["NR"], D=p["D"], T0=p["T0"], steps=p["steps"], P=p["P"], NQ=p["NQ"],
                mp=p["mp"], xs=p["xs"], ro=p["ro"],
                rm=p["rm"], owner=p["owner"], mroot=p["mroot"], QW=p["QW"], PW=p["PW"], NH=NH, HD=HD,
                N_TS=N_TS, N_TSS=N_TSS, N_FTS=N_FTS, GAP=GAP, START_DELAY=START_DELAY,
                seg_acc=p["acc"].info.get("segment"), seg_mx=p["mx"].info.get("segment"),
                colors=p["reg"].table(), verify=p["checks"],
                predicted=dict(acc=p["acc"].info.get("predicted_cycles"), mx=p["mx"].info.get("predicted_cycles"),
                               srow=p["srow"].info.get("predicted_cycles")),
                cache_resources=p["cres"].table(), softmax_resources=p["sres"].table(),
                feeder_resources=p["fres"].table(), fabric_dims=[p["W"] + 7, p["H"] + 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="write the layout of the probe (tests/attn/probe_pe.csl) to --out")
    ap.add_argument("--D", type=int, default=32, help="probe: dims per PE")
    ap.add_argument("--C", type=int, default=8, help="cache columns (D = 256 / C)")
    ap.add_argument("--NR", type=int, default=8, help="positions per cache PE")
    ap.add_argument("--R", type=int, default=8, help="cache rows")
    ap.add_argument("--T0", type=int, default=56, help="positions in the cache before the first step")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--owner", choices=("top", "centre"), default="top")
    ap.add_argument("--mroot", choices=("top", "centre"), default="centre")
    ap.add_argument("--seg-acc", default=None, help="column reduce segment: none (chain), auto, or an int")
    ap.add_argument("--P", type=int, default=1, help="query positions per pass (MTP verify)")
    ap.add_argument("--mp", action="store_true", help="batched kernels cache_mp.csl / softmax_mp.csl (P > 1 implies it)")
    ap.add_argument("--out", required=True, help="probe: layout file; else the build directory")
    a = ap.parse_args()
    if a.probe:
        lay = Path(a.out).resolve()
        lay.parent.mkdir(parents=True, exist_ok=True)
        lay.write_text(emit_probe_layout(a.D, a.NR, os.path.relpath(ROOT / "tests" / "attn" / "probe_pe.csl", lay.parent)))
        print(json.dumps(dict(layout=a.out, D=a.D, NR=a.NR, ex=exp_struct())))
        return
    seg = None if a.seg_acc in (None, "none") else ("auto" if a.seg_acc == "auto" else int(a.seg_acc))
    bdir = Path(a.out).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    p = plan(a.C, a.R, a.NR, a.T0, a.steps, a.owner, a.mroot, seg_acc=seg, P=a.P, mp=a.mp or a.P > 1)
    prog_dir = os.path.relpath(ROOT / "csl" / "attn", bdir)
    (bdir / "layout.csl").write_text(emit_layout(p, prog_dir))
    spec = spec_of(p)
    (bdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(json.dumps(dict(build=str(bdir), fabric_dims=spec["fabric_dims"], colors=spec["colors"],
                          verify=spec["verify"])))


if __name__ == "__main__":
    main()
