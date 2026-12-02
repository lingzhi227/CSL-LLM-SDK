"""Final RMSNorm + vocabulary head + greedy argmax, one position per pass (WSE-3, SDK 2.10.1).

    n      = bf16(RMSNorm(h) * (1 + w))      model.norm, in the region heads' exact order (csl/lib/headnorm.csl)
    logits = bf16(f16(n) . f16(lm_head * 2^WSHIFT)^T * 2^-WSHIFT)   (f32 accumulation, one rounding)
    token  = the first index of the maximum

Placement (head coordinates, x east, y south), centre roots like a region (gen/mlp.py --centre):

    rectangle (C + 1) x (R + 1);  XR = C // 2 (row-end column), YH = R // 2 (head row)
    heads    (x != XR, YH)       column chunk c: h[c·K .. (c+1)·K) and 1 + w of the norm gain (f32). Per
                                 position: sum of squares -> norm.reduce to the corner, the factor back
                                 (norm.bcast), n = bf16((h·r)·(1 + w)), f16(n) multicast up and down the
                                 column (lm.x, K/2 words)
    cells    (x != XR, y != YH)  f16 tile W[r·M .. (r+1)·M) x [c·K .. (c+1)·K), column-major; acc[M] by
                                 K @fmachs (DSR loop); row reduce (lm.row) to the row end, both arms
    row ends (XR, y != YH)       logits = bf16(acc·2^-WSHIFT); local max and first index; argmax phases
                                 on the row-end column (lm.col max reduce, lm.bc the global max back)
    corner   (XR, YH)            norm root (no values) and argmax root: holds the token (u32 id) of the
                                 pass in rec[0] (the host reads it with a 1-word d2h)

Cell (c, r) sits at x = c (c < XR) or c + 1, y = r (r < YH) or r + 1. Inputs past D and vocabulary rows
past V are zero padding: zero weights, zero h; the last row end ranks only its MV = V − (R−1)·M real rows.

Run control: csl/lib/runctl.csl, one f_run per position (pass), every PE unblocks once per launch when
its part of the pass is done. Where h comes from:
  standalone (this module's layout): the host writes h into the heads' x before f_run; the heads start
    on f_run;
  wafer program (gen/wafer.py --handoff --head): the last region's heads hand h to the heads over the
    fabric (gen/handoff.py plans the lanes, csl/lib/handoff.csl moves the words); a head starts when
    its K/2 words (fewer in the last column) are in.

Production (docs/lmhead.md): the east strip beside the 4-region program, C = 57 x K = 90 (5,130 inputs,
10 pads), R = 1,166 x M = 213 (248,358 rows, 38 pads): 58 x 1,167 = 67,686 PEs of the strip's 67,860.

    python3 gen/lmhead.py --prod --out debug/lmhead/prod                    # production rectangle
    python3 gen/lmhead.py --C 57 --K 90 --R 4 --M 213 --V 800 --out debug/lmhead/r4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen.collectives import (CS3, MEMCPY_COLORS, SIM, ColorRegistry, CostModel, LineCollective, PEResources, Region,  # noqa: E402
                             Route, best_segment, column_multicast, column_reduce, csl_route, csl_struct,
                             merge_routes, multicast_resources, reduce_resources, row_multicast, row_reduce,
                             verify)

WSHIFT = 16                 # weights prescaled by 2^16 in f16: checkpoint |w| < 0.5 -> < 32768 (docs/lmhead.md §3)
SPLIT = 65537.0             # bf16 Veltkamp split
NEG_BIG = -(2.0 ** 126)     # d · NEG_BIG <= −1 for every d >= 2^-126 (d = 0 stays −0)
IDX_BIG = 2.0 ** 30         # offset that pushes non-maximal entries below every index
NEG_INF = -3.0e38           # "no candidate" (finite): the corner's own value in both max phases
EPS = 1e-6                  # model.norm eps (config rms_norm_eps)
RSQRT_MAGIC = 0x5F3759DF    # Newton rsqrt start, as the region heads (gen/mlp.py)
NEWTON = 3
# records of the last pass (host symbol rec; overwritten every pass)
N_FTS = 5                   # head: f_run, pass start, first hand-off word, norm factor, x sent (head.csl FTS_*)
N_CTS = 2                   # cell: x in, FMA done (cell.csl CTS_*)
N_RTS = 5                   # row end: timestamps (rowend.csl RTS_*) after its N_RREC values (lmax, best, M*)
N_RREC = 3
N_KTS = 6                   # corner: token, M*, r, then timestamps (corner.csl KTS_*)

PROD = dict(C=57, K=90, R=1166, M=213, D=5120, V=248320)


@dataclass(frozen=True)
class Geometry:
    """Shape of the head: C x R cells of K inputs x M vocabulary rows; D hidden values, V vocabulary rows."""
    C: int
    K: int
    R: int
    M: int
    D: int
    V: int

    def __post_init__(self):
        assert self.K % 2 == 0 and self.K * self.M % 2 == 0, "f16 pairs: K and K·M even"
        assert self.C * self.K >= self.D > (self.C - 1) * self.K, "one partial column at most"
        assert self.R * self.M >= self.V > (self.R - 1) * self.M, "one partial row end at most"
        assert self.C >= 2 and self.R >= 2

    @property
    def XR(self) -> int:
        return self.C // 2

    @property
    def YH(self) -> int:
        return self.R // 2

    @property
    def W(self) -> int:
        return self.C + 1

    @property
    def H(self) -> int:
        return self.R + 1

    @property
    def MV(self) -> int:
        """Real vocabulary rows of the last row end."""
        return self.V - (self.R - 1) * self.M

    def x_of(self, c: int) -> int:
        return c if c < self.XR else c + 1

    def y_of(self, r: int) -> int:
        return r if r < self.YH else r + 1

    def col_of(self, x: int) -> int:
        assert x != self.XR
        return x if x < self.XR else x - 1

    def row_of(self, y: int) -> int:
        assert y != self.YH
        return y if y < self.YH else y - 1

    def keep_words(self, c: int) -> int:
        """Packed bf16 words of h that head c holds: K/2, fewer in a partial last column."""
        return (min((c + 1) * self.K, self.D) - c * self.K) // 2

    def tag(self) -> str:
        return f"c{self.C}k{self.K}r{self.R}m{self.M}v{self.V}"


@dataclass
class Plan:
    g: Geometry
    reserve: Tuple[int, ...]                       # colors kept free (the closed loop's token color)
    reg: ColorRegistry
    colls: Dict[str, LineCollective]
    res: Dict[str, Dict[str, Dict[str, int]]]      # program -> collective -> res struct
    pres: Dict[str, PEResources]
    checks: Dict[str, object] = field(default_factory=dict)
    gains: int = 1                                 # norm gains at the heads: 1, or 2 (+ mtp.norm: streamed MTP verify)


def plan(g: Geometry, model: CostModel = SIM, reserve: Tuple[int, ...] = (), credit: bool = False,
         gains: int = 1, tag: bool = False, two: bool = False) -> Plan:
    """Collectives, colors and per-program queues / microthreads / tasks. reserve: colors the head must
    not use (gen/wafer.py --embed: the token route leaves the corner on one). credit: the corner also takes
    region 0's credit words (region pipelining, gen/wafer.py --pipeline): an input queue, a microthread and a
    task for them; the color is the credit route's (emit_parts loop_credit). gains: 2 for a head that also
    takes the MTP layer's drafts (its own norm, mtp.norm; docs/mtp.md §4.6). two: the heads take region 3's h and
    the MTP's y on two permanently bound queues and the corner selects their order (docs/integrated-build.md §4.1):
    the heads get a second receive role (ho2), a selection task and the report queue; the corner the report input
    (a data task) and the norm root's idle task; a 1-hop report color from the deciding head (x = XR - 1)."""
    assert gains in (1, 2), gains
    assert not two or gains == 2, "two sources: the MTP gain (gains 2)"
    reg = ColorRegistry(tuple(MEMCPY_COLORS) + tuple(reserve))
    full = Region(0, 0, g.W, g.H)             # column patterns depend on y only, row patterns on x only
    head_row = Region(0, g.YH, g.W, 1)
    end_col = Region(g.XR, 0, 1, g.H)
    c: Dict[str, LineCollective] = {}
    c["lm.x"] = column_multicast(full, reg, g.K // 2, "lm.x", root=g.YH, model=model)
    c["lm.row"] = row_reduce(full, reg, g.M, "auto", "lm.row", root=g.XR, model=model, root_owns=False)
    c["norm.reduce"] = row_reduce(head_row, reg, 1, "auto", "norm.reduce", root=g.XR, model=model, root_owns=False)
    c["norm.bcast"] = row_multicast(head_row, reg, 1, "norm.bcast", root=g.XR, model=model)
    c["lm.col"] = column_reduce(end_col, reg, 1, best_segment(g.H, 1, model, centre=True), "lm.col", root=g.YH,
                                model=model)
    c["lm.bc"] = column_multicast(end_col, reg, 1, "lm.bc", root=g.YH, model=model)
    pres = {k: PEResources() for k in ("head", "cell", "rowend", "corner")}
    h, ce, re, k = pres["head"], pres["cell"], pres["rowend"], pres["corner"]
    res = dict(
        head={"rd": reduce_resources(h, "norm.reduce"), "mc": multicast_resources(h, "norm.bcast", send=False),
              "x": multicast_resources(h, "x", recv=False), "ready": {"id": h.task("norm.ready")},
              # hand-off receive (csl/lib/handoff.csl res; wafer programs only, a free input queue)
              "ho": dict(iq=h.iq("ho.in"), iq_shared=False, c_iq=0, oq_s=h.oq("ho.send"), oq_r=h.oq("ho.fwd"),
                         ut=h.ut("ho"), t_s=h.task("ho.send"), t_r=h.task("ho.recv"), t_sdone=h.task("ho.sdone"),
                         t_rdone=h.task("ho.rdone"))},
        cell={"x": multicast_resources(ce, "x", send=False), "row": reduce_resources(ce, "row")},
        rowend={"row": reduce_resources(re, "row", out=False), "col": reduce_resources(re, "col"),
                "bc": multicast_resources(re, "bc", send=False)},
        corner={"rd": reduce_resources(k, "norm.reduce", out=False),
                "mc": multicast_resources(k, "norm.bcast", recv=False),
                "col": reduce_resources(k, "col", out=False), "bc": multicast_resources(k, "bc", recv=False),
                "tok": multicast_resources(k, "tok", recv=False),      # closed loop: the token out
                "ready": {"id": k.task("norm.ready")}})
    if credit:                                        # region pipelining: region 0's credit words in
        res["corner"]["cr"] = (dict(iq=k.iq("cr.in"), data=1, c=0) if tag else   # tags: a data task (no microthread)
                               dict(iq=k.iq("cr.in"), ut=k.ut("cr"), done=k.task("cr.done"), c=0))
    if tag:                                           # MTP verify on --loop-tag regions: the group tags out
        res["corner"]["lt"] = dict(oq=k.oq("lt.out"), ut=k.ut("lt"), done=k.task("lt.done"), c=0)
    if two:                                           # §4.1: the MTP's y, the selection, the arrival report
        hr = res["head"]
        hr["ho2"] = dict(iq=h.iq("ho2.in"), iq_shared=False, c_iq=0, oq_s=hr["ho"]["oq_s"], oq_r=h.oq("ho2.fwd"),
                         ut=h.ut("ho2"), t_s=hr["ho"]["t_s"], t_r=h.task("ho2.recv"), t_sdone=hr["ho"]["t_sdone"],
                         t_rdone=h.task("ho2.rdone"))      # receive-only: oq_s / t_s / t_sdone are ho's (never used)
        hr["sel"] = h.task("sel.in")
        # §4.3 the g chain: send-only, its merge input on a queue of its own (bound once), out on ho's never-used oq_s
        hr["g"] = dict(iq=h.iq("g.in"), iq_shared=False, c_iq=0, oq_s=hr["ho"]["oq_s"], oq_r=hr["ho"]["oq_s"],
                       ut=h.ut("g"), t_s=h.task("g.send"), t_r=hr["ho"]["t_r"], t_sdone=h.task("g.sdone"),
                       t_rdone=hr["ho"]["t_rdone"])     # send-only: t_r / t_rdone are ho's (never bound here)
        hr["rep"] = h.oq("rep.out")                      # used by the deciding head only
        res["corner"]["rep"] = dict(iq=k.iq("rep.in"), c=reg.alloc("lm.rep")[0])   # a data task
        res["corner"]["idle"] = {"id": k.task("norm.idle")}
        if tag:                                       # §4.2: the MTP's own tag route out of the corner
            res["corner"]["mt"] = dict(oq=k.oq("mt.out"), c=0)
    p = Plan(g, tuple(reserve), reg, c, res, pres, gains=gains)
    p.two = two
    p.checks = {"verify": {n: verify(cl) for n, cl in c.items()}, "colors_used": len(reg.used()),
                "routes_checked": check_routes(p)}
    return p


def applied_routes(p: Plan):
    """(x, y, color, route, collective) of every route the layout applies."""
    g, c = p.g, p.colls
    for y in range(g.H):
        for x in range(g.W):
            names = []
            if x != g.XR:
                names.append("lm.x")
            if y != g.YH:
                names.append("lm.row")
            else:
                names += ["norm.reduce", "norm.bcast"]
            if x == g.XR:
                names += ["lm.col", "lm.bc"]
            for n in names:
                for col, rt in c[n].pe(x, y).routes.items():
                    yield x, y, col, rt, n
    if getattr(p, "two", False):                      # the arrival report (§4.1; emit_parts sets it in the layout)
        from gen.collectives import Route
        rc = p.res["corner"]["rep"]["c"]
        yield g.XR - 1, g.YH, rc, Route("RAMP", ("EAST",)), "rep"
        yield g.XR, g.YH, rc, Route("WEST", ("RAMP",)), "rep"


def check_routes(p: Plan) -> int:
    seen: Dict[Tuple[int, int, int], str] = {}
    n = 0
    for x, y, col, rt, name in applied_routes(p):
        if (x, y, col) in seen:
            raise RuntimeError(f"PE ({x}, {y}) color {col}: {seen[(x, y, col)]} and {name}")
        seen[(x, y, col)] = name
        n += 1
    return n


# ----------------------------------------------------------------------------
# Emission: loops over the rectangle with per-offset cfg arrays and route classes
# ----------------------------------------------------------------------------

def _arr(name: str, typ: str, vals: List[object]) -> str:
    body = ", ".join(("true" if v else "false") if isinstance(v, bool) else str(v) for v in vals)
    return f"const {name} = [{len(vals)}]{typ}{{ {body} }};"


REDUCE_FIELDS = (("acc", "bool"), ("c_acc", "u16"), ("fwd", "bool"), ("c_fwd", "u16"), ("out", "bool"),
                 ("c_out", "u16"))


def _reduce_cfg(prefix: str, coll: LineCollective, idx: str) -> Tuple[List[str], str]:
    """Per-offset arrays of a reduce cfg and the struct expression indexed by `idx`."""
    lines, fields = [], []
    for key, typ in REDUCE_FIELDS:
        nm = f"{prefix}_{key.upper()}"
        lines.append(_arr(nm, typ, [q.cfg[key] for q in coll.positions]))
        fields.append(f".{key} = {nm}[{idx}]")
    own = [q.cfg.get("own", True) for q in coll.positions]
    if not all(own):
        lines.append(_arr(f"{prefix}_OWN", "bool", own))
        fields.append(f".own = {prefix}_OWN[{idx}]")
    return lines, ".{ .is_reduce = true, .n = " + str(coll.info["n"]) + ", " + ", ".join(fields) + " }"


def _route_classes(prefix: str, per_offset: List[Dict[int, Route]], idx: str, xy: str) -> Tuple[List[str], List[str]]:
    """Route class per offset and one `if (rc == k) { @set_color_config ... }` block per class."""
    classes: List[Tuple] = []
    cls = []
    for routes in per_offset:
        key = tuple(sorted(routes.items()))
        if key not in classes:
            classes.append(key)
        cls.append(classes.index(key))
    body = [f"const rc = {prefix}_RT[{idx}];"]
    first = True
    for k, key in enumerate(classes):
        if key:
            stmts = " ".join(f"@set_color_config({xy}, @get_color({col}), {csl_route(r)});" for col, r in key)
            body.append(f"{'if' if first else 'else if'} (rc == {k}) {{ {stmts} }}")
            first = False
    return [_arr(f"{prefix}_RT", "u16", cls)], body


def _merged(p: Plan, names: Tuple[str, ...], offsets: List[Tuple[int, int]]) -> List[Dict[int, Route]]:
    return [merge_routes(*(p.colls[n].pe(x, y).routes for n in names)) for x, y in offsets]


def _f(v: float) -> str:
    return f"@as(f32, {v!r})"


# host symbols of the head's programs (every program exports all of them; "x" has the region heads' type)
SYMBOLS = (("wt", "u32"), ("lrec", "u32"), ("rec", "u32"), ("x", "f32"))
HO_FIELDS = ("recv", "r_c", "r_fc", "probe")       # a head's hand-off receive role (csl/lib/handoff.csl)


LOOP_EOS_MAX = 4           # closed loop: EOS ids the corner stops at (wt = [n_prompt, n_pass, turn, R, M, (W,) EOS ids, ring])
LOOP_WT_HEAD = 5           # closed loop: wt's words before the EOS ids: n_prompt, n_pass, turn, R, M
                           # (+ 1 with region pipelining: the window W, docs/pipeline.md)
LOOP_WINDOW = 6            # region pipelining: the default window (prompt passes in flight; host/closed_loop.py)
LOOP_DRAFTS = 64           # MTP verify step 1: the corner's draft ring (ids by position; docs/pipeline.md §7)
LOOP_PROMPT_MAX = 2048     # closed loop: the corner's prompt ring (longer prompts are streamed: host/wafer_device.run_closed)
LOOP_MAXP = 2048           # closed loop: the corner's token log, [passes, a ring of [token, TSC] per pass]
                           # (lrec; the host reads it at least every LOOP_MAXP passes). 24 KB with the prompt.


def emit_parts(p: Plan, prog_dir: str, ho: Optional[Dict[int, Dict[str, int]]] = None,
               loop_tok: Optional[int] = None, loop_ring: Tuple[int, int] = (LOOP_PROMPT_MAX, LOOP_MAXP),
               loop_pipe: bool = False, loop_credit: Optional[int] = None, loop_debug: bool = False,
               loop_verify: int = 0, loop_drafts: int = 0, loop_tag: Optional[int] = None,
               loop_selfcheck: bool = False, loop_group: int = 0,
               ho2: Optional[Dict[int, Dict[str, int]]] = None, loop_mtp_tag: Optional[int] = None,
               g_roles: Optional[Dict[int, Dict[str, int]]] = None) -> Tuple[str, str]:
    """(top-level declarations, layout-block statements) of the head in head coordinates; every name is
    LM_-prefixed so that gen/wafer.py can put both into a wafer layout next to the regions (it offsets
    the statements' coordinates, gen/wafer.offset_coordinates). ho: head x -> hand-off receive role
    (gen/handoff.py, keys HO_FIELDS); None: the heads take h from the host (standalone). loop_tok: the
    closed token loop's color (the corner sends each pass's next input token NORTH on it; the wafer
    program routes it to the embedding's entry); None: no loop. loop_pipe: region pipelining of the prompt
    (csl/lmhead/corner.csl PIPE, docs/pipeline.md); off, the layout text is the unpipelined one. loop_credit:
    the credit route's color (a plan made with credit=True; gen/handoff.py places the route). loop_verify: K
    drafts per pass (csl/lmhead/corner.csl VERIFY, docs/pipeline.md §7; P-group regions of K + 1 positions), with
    a draft ring of loop_drafts words; 0: off. ho2 (a plan made with two=True): head x -> the MTP y lane's receive
    role (gen/handoff.py), docs/integrated-build.md §4.1."""
    assert loop_tok is None or loop_tok in p.reserve, "the loop's token color must be reserved in the head plan"
    assert not loop_pipe or loop_tok is not None, "region pipelining is the closed loop's (loop_tok)"
    g, c, r = p.g, p.colls, p.res
    assert ("cr" in r["corner"]) == (loop_credit is not None), "the credit: a plan with credit=True and its color"
    assert loop_credit is None or loop_pipe, "the credit is region pipelining's"
    assert not loop_verify or (loop_credit is not None and loop_drafts > 0), "verify: the credit and a draft ring"
    assert ("lt" in r["corner"]) == (loop_tag is not None) and (loop_tag is None or loop_verify), \
        "the tag route: a plan with tag=True, its color, and --verify"
    if loop_tag is not None:
        r = dict(r, corner=dict(r["corner"], lt=dict(r["corner"]["lt"], c=loop_tag)))
    assert ("mt" in r["corner"]) == (loop_mtp_tag is not None), "the MTP tag route: a two-source plan with tags, its color"
    if loop_mtp_tag is not None:
        r = dict(r, corner=dict(r["corner"], mt=dict(r["corner"]["mt"], c=loop_mtp_tag)))
    if loop_credit is not None:
        r = dict(r, corner=dict(r["corner"], cr=dict(r["corner"]["cr"], c=loop_credit)))
    W, H, XR, YH = g.W, g.H, g.XR, g.YH
    mc_cell = c["lm.x"].pe(0, g.y_of(0)).cfg
    mc_head = c["lm.x"].pe(0, YH).cfg
    assert mc_cell["recv"] and mc_head["send"]
    row_decl, row_expr = _reduce_cfg("LM_ROW", c["lm.row"], "x")
    nrd_decl, nrd_expr = _reduce_cfg("LM_NRD", c["norm.reduce"], "x")
    col_decl, col_expr = _reduce_cfg("LM_COL", c["lm.col"], "y")
    bc_end, bc_root = c["lm.bc"].pe(XR, g.y_of(0)).cfg, c["lm.bc"].pe(XR, YH).cfg
    nb_head, nb_root = c["norm.bcast"].pe(0, YH).cfg, c["norm.bcast"].pe(XR, YH).cfg
    col_rt = _route_classes("LM_XC", _merged(p, ("lm.x",), [(0, y) for y in range(H)]), "y", "x, y")
    row_rt = _route_classes("LM_RW", _merged(p, ("lm.row",), [(x, 0) for x in range(W)]), "x", "x, y")
    head_rt = _route_classes("LM_HR", _merged(p, ("norm.reduce", "norm.bcast"), [(x, YH) for x in range(W)]),
                             "x", "x, LM_YH")
    end_rt = _route_classes("LM_EC", _merged(p, ("lm.col", "lm.bc"), [(XR, y) for y in range(H)]), "y", "LM_XR, y")
    norm = dict(D=g.D, EPS=_f(EPS), RSQRT_MAGIC=RSQRT_MAGIC, NEWTON=NEWTON)
    k = dict(wscale=_f(2.0 ** -WSHIFT), split=_f(SPLIT), neg_big=_f(NEG_BIG), idx_big=_f(IDX_BIG),
             neg_inf=_f(NEG_INF))
    role = {f: [0] * W for f in HO_FIELDS}
    role2 = {f: [0] * W for f in HO_FIELDS}
    GF = ("send", "s_c", "s_fc")
    groles = {f: [0] * W for f in GF}
    gch = g_roles is not None
    keep = [0] * W
    two = bool(getattr(p, "two", False))
    assert two == (ho2 is not None), "two sources: a plan with two=True and the y lane's roles"
    assert not gch or two, "the g chain: two sources"
    for x in range(W):
        if x != XR:
            keep[x] = g.keep_words(g.col_of(x))
            for f in HO_FIELDS:
                role[f][x] = int((ho or {}).get(x, {}).get(f, 0))
                role2[f][x] = int((ho2 or {}).get(x, {}).get(f, 0))
            for f in GF:
                groles[f][x] = int((g_roles or {}).get(x, {}).get(f, 0))
    rep_c = r["corner"]["rep"]["c"] if two else 0
    common = ".memcpy_params = mp, .NR = LM_NR, .R = LM_R"
    gains_arg = f" .GAINS = {p.gains}," if p.gains != 1 else ""   # two gains (MTP verify); one: main's text
    decls = "\n".join([
        f"// ---- vocabulary head (gen/lmhead.py, {g.tag()}): rectangle {W} x {H}, head row LM_YH = {YH},",
        f"// row-end column LM_XR = {XR}, corner (LM_XR, LM_YH); {g.MV} real rows in the last row end",
        f"// (y = {g.y_of(g.R - 1)}). Colors ({p.checks['colors_used']} used): {p.reg.table()}",
        f"// h: {'hand-off from the last region (gen/handoff.py)' if ho else 'written by the host into the heads x'}",
        f"const LM_W: u16 = {W};",
        f"const LM_H: u16 = {H};",
        f"const LM_XR: u16 = {XR};",
        f"const LM_YH: u16 = {YH};",
        f"const LM_Y_LAST: u16 = {g.y_of(g.R - 1)};   // the row end with padding rows",
        "const LM_NR: u16 = 1;   // csl/lib/runctl.csl: every launch is every head PE's",
        "const LM_R: u16 = 0;",
        f"const LM_MC_CELL = {csl_struct(mc_cell)};",
        f"const LM_MC_HEAD = {csl_struct(mc_head)};",
        f"const LM_NB_HEAD = {csl_struct(nb_head)};",
        f"const LM_NB_ROOT = {csl_struct(nb_root)};",
        f"const LM_BC_END = {csl_struct(bc_end)};",
        f"const LM_BC_ROOT = {csl_struct(bc_root)};",
        *row_decl, *nrd_decl, *col_decl,
        *[f"const LM_RES_{prog.upper()} = {csl_struct(v)};" for prog, v in r.items()],
        f"const LM_NORM = {csl_struct(norm)};",
        f"const LM_K_ROWEND = {csl_struct(k)};",
        "// hand-off receive role per head x (gen/handoff.py; zeros: h from the host) and its kept words",
        *[_arr(f"LM_HO_{f.upper()}", "u16", role[f]) for f in HO_FIELDS],
        *([_arr(f"LM_HO2_{f.upper()}", "u16", role2[f]) for f in HO_FIELDS] if two else []),
        *([_arr(f"LM_G_{f.upper()}", "u16", groles[f]) for f in GF] if gch else []),
        _arr("LM_KEEP", "u16", keep),
        *col_rt[0], *row_rt[0], *head_rt[0], *end_rt[0], ""])
    ho_expr = (".{ .recv = LM_HO_RECV[x] == 1, .r_c = LM_HO_R_C[x], .r_fc = LM_HO_R_FC[x], .send = false, "
               ".s_c = 0, .s_fc = 0, .probe = LM_HO_PROBE[x] == 1, .start = LM_HO_RECV[x] == 1 }")
    two_arg = ""
    if two:
        two_arg = (" .TWO = true, .ho2 = .{ .recv = LM_HO2_RECV[x] == 1, .r_c = LM_HO2_R_C[x], .r_fc = LM_HO2_R_FC[x],"
                   " .send = false, .s_c = 0, .s_fc = 0, .probe = LM_HO2_PROBE[x] == 1, .start = LM_HO2_RECV[x] == 1 },"
                   f" .KEEP2 = LM_KEEP[x], .DECIDE = x + 1 == LM_XR, .rep_c = {rep_c},")
    if gch:
        two_arg += (" .G = LM_G_SEND[x] == 1, .gro = .{ .recv = false, .r_c = 0, .r_fc = 0, .send = LM_G_SEND[x] == 1,"
                    " .s_c = LM_G_S_C[x], .s_fc = LM_G_S_FC[x], .probe = false, .start = false },")
    body = "\n".join([
        "  // ---------------- vocabulary head: tile code ----------------",
        "  for (@range(u16, LM_W)) |x| {",
        "    const mp = memcpy.get_params(x);",
        "    for (@range(u16, LM_H)) |y| {",
        "      if (x == LM_XR and y == LM_YH) {",
        f'        @set_tile_code(x, y, "{prog_dir}/corner.csl", .{{ {common}, .N_KTS = {N_KTS},',
        f"          .norm = LM_NORM, .n_rd = {nrd_expr},",
        "          .n_mc = LM_NB_ROOT, .col = " + col_expr + ", .bc = LM_BC_ROOT, .res = LM_RES_CORNER,",
        f"          .LOOP = {'true' if loop_tok is not None else 'false'}, .tok_c = {loop_tok or 0}, "
        f".EOS_MAX = {LOOP_EOS_MAX}, .PROMPT_MAX = {loop_ring[0] if loop_tok is not None else 1}, "
        f".MAXP = {loop_ring[1] if loop_tok is not None else 1},{' .PIPE = true,' if loop_pipe else ''}"
        f"{' .DBG = true,' if loop_debug else ''}"
        f"{f' .VK = {loop_verify}, .DRAFT_MAX = {loop_drafts},' if loop_verify else ''}"
        f"{f' .GP = {loop_group},' if loop_verify and loop_group and loop_group != loop_verify + 1 else ''}"
        f"{' .SELFCHECK = true,' if loop_selfcheck else ''}{' .TWO = true,' if two else ''}",
        f"          .neg_inf = {_f(NEG_INF)} }});",
        "      } else if (y == LM_YH) {",
        f'        @set_tile_code(x, y, "{prog_dir}/head.csl", .{{ {common}, .K = {g.K}, .N_FTS = {N_FTS},',
        f"          .norm = LM_NORM, .n_rd = {nrd_expr}, .n_mc = LM_NB_HEAD, .mc = LM_MC_HEAD,",
        f"          .ho = {ho_expr}, .KEEP = LM_KEEP[x],{gains_arg}{two_arg} .res = LM_RES_HEAD }});",
        "      } else if (x == LM_XR) {",
        f'        @set_tile_code(x, y, "{prog_dir}/rowend.csl", .{{ {common}, .M = {g.M},',
        f"          .MV = if (y == LM_Y_LAST) {g.MV} else {g.M}, .N_RTS = {N_RTS}, .N_RREC = {N_RREC}, .k = LM_K_ROWEND,",
        f"          .row = {row_expr}, .col = {col_expr}, .bc = LM_BC_END, .res = LM_RES_ROWEND }});",
        "      } else {",
        f'        @set_tile_code(x, y, "{prog_dir}/cell.csl", .{{ {common}, .K = {g.K}, .M = {g.M}, .N_CTS = {N_CTS},',
        f"          .mc = LM_MC_CELL, .row = {row_expr}, .res = LM_RES_CELL }});",
        "      }",
        "    }",
        "  }",
        "  // ---------------- vocabulary head: lm.x on every cell column (pattern along y) ----------------",
        "  for (@range(u16, LM_W)) |x| {",
        "    if (x != LM_XR) {",
        "      for (@range(u16, LM_H)) |y| {",
        *[f"        {ln}" for ln in col_rt[1]],
        "      }",
        "    }",
        "  }",
        "  // ---------------- vocabulary head: lm.row on every cell row (pattern along x) ----------------",
        "  for (@range(u16, LM_H)) |y| {",
        "    if (y != LM_YH) {",
        "      for (@range(u16, LM_W)) |x| {",
        *[f"        {ln}" for ln in row_rt[1]],
        "      }",
        "    }",
        "  }",
        "  // ---------------- vocabulary head: head row (norm.reduce, norm.bcast) ----------------",
        "  for (@range(u16, LM_W)) |x| {",
        *[f"    {ln}" for ln in head_rt[1]],
        "  }",
        *([ "  // ---------------- vocabulary head: the arrival report (deciding head -> corner, §4.1) ----------------",
            f"  @set_color_config(LM_XR - 1, LM_YH, @get_color({rep_c}), .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{EAST}} }} }});",
            f"  @set_color_config(LM_XR, LM_YH, @get_color({rep_c}), .{{ .routes = .{{ .rx = .{{WEST}}, .tx = .{{RAMP}} }} }});"]
          if two else []),
        "  // ---------------- vocabulary head: row-end column (lm.col, lm.bc) ----------------",
        "  for (@range(u16, LM_H)) |y| {",
        *[f"    {ln}" for ln in end_rt[1]],
        "  }", ""])
    return decls, body


def exports() -> List[str]:
    return [f'  @export_name("{n}", [*]{t}, true);' for n, t in SYMBOLS] + \
        ['  @export_name("f_init", fn()void);', '  @export_name("f_run", fn()void);']


def emit_layout(p: Plan, prog_dir: str) -> str:
    """The standalone program: the head alone, h from the host."""
    decls, body = emit_parts(p, prog_dir)
    return "\n".join([f"// GENERATED by gen/lmhead.py ({p.g.tag()}) — do not edit; regenerate instead.",
                      "// Final RMSNorm + vocabulary head + greedy argmax (gen/lmhead.py has the dataflow).",
                      decls,
                      'const memcpy = @import_module("<memcpy/get_params>", .{ .width = LM_W, .height = LM_H });',
                      "", "layout {", "  @set_rectangle(LM_W, LM_H);", body, *exports(), "}"]) + "\n"


# ----------------------------------------------------------------------------
# Host record layout (what tests read back) and the spec
# ----------------------------------------------------------------------------

def records(g: Geometry, gains: int = 1, two: bool = False) -> Dict[str, Dict[str, int]]:
    """Words per PE of each host symbol: wt in (weights; heads: [1 + w (gains x K) | hand-off forward count
    (| gain selector)]; row ends: their first vocabulary index), x in (heads: h of the pass, standalone),
    lrec/rec out (last pass)."""
    return dict(cell=dict(wt=g.K * g.M // 2, rec=N_CTS),
                head=dict(wt=gains * g.K + gains + (2 if two else 0), x=g.K, rec=N_FTS),   # two: + y / g forward counts
                rowend=dict(wt=1, lrec=g.M, rec=N_RREC + N_RTS),
                corner=dict(rec=N_KTS, loop_wt=LOOP_WT_HEAD + LOOP_EOS_MAX + LOOP_PROMPT_MAX, loop_lrec=1 + 2 * LOOP_MAXP))


def spec_of(p: Plan) -> dict:
    g = p.g
    return dict(geometry=vars(g) | dict(XR=g.XR, YH=g.YH, W=g.W, H=g.H, MV=g.MV), reserve=list(p.reserve), WSHIFT=WSHIFT,
                EPS=EPS, RSQRT_MAGIC=RSQRT_MAGIC, NEWTON=NEWTON, N_FTS=N_FTS, N_CTS=N_CTS, N_RTS=N_RTS,
                N_RREC=N_RREC, N_KTS=N_KTS, colors=p.reg.table(), checks=p.checks, records=records(g, p.gains, bool(getattr(p, "two", False))),
                gains=p.gains, **({"two": True} if getattr(p, "two", False) else {}),
                segments={n: cl.info.get("segment") for n, cl in p.colls.items() if cl.kind == "reduce"},
                resources={n: r.table() for n, r in p.pres.items()}, fabric_dims=[g.W + 7, g.H + 2],
                model=dict(sim=model(p, SIM), cs3=model(p, CS3)))


def geometry_of(spec: dict) -> Geometry:
    gg = spec["geometry"]
    return Geometry(*(gg[k] for k in ("C", "K", "R", "M", "D", "V")))


def plan_from_spec(spec: dict) -> Plan:
    p = plan(geometry_of(spec), reserve=tuple(spec.get("reserve", ())), gains=int(spec.get("gains", 1)),
             two=bool(spec.get("two", False)))
    assert p.reg.table() == {k: tuple(v) for k, v in spec["colors"].items()}, "spec colors differ from the plan"
    return p


# ----------------------------------------------------------------------------
# Critical-path model (one position)
# ----------------------------------------------------------------------------
# PE-local terms fitted to the simulator (docs/lmhead.md):
#   cell FMA: K @fmachs over M rows (@map, DSRs): K·(M/2 + FMA_OP) + FMA_FIX
#   row end: ~10 elementwise ops on M + two halving trees: ARG_FIX + ARG_EL·M + ARG_LV·levels
#   norm at a head (squares, halving tree, Newton rsqrt at the corner, apply, f16): NORM_FIX + NORM_EL·K on
#   top of the head-row reduce and the factor multicast (fit: K = 16 -> 726, K = 90 -> 1,545 cycles, simulator)
OPS = dict(FMA_OP=0.8, FMA_FIX=60.0, ARG_FIX=200.0, ARG_EL=8.0, ARG_LV=40.0, MC_RX=28.0, BC_RX=41.0,
           NORM_FIX=457.0, NORM_EL=9.0)


def model(p: Plan, cm: CostModel = SIM, ops: dict = OPS) -> Dict[str, float]:
    """Cycles from the heads' norm start to the token at the corner (the plan's segments)."""
    g, c = p.g, p.colls
    seg = lambda n: c[n].info.get("segment")  # noqa: E731
    arm_x, arm_y = max(g.XR, g.C - g.XR), max(g.YH, g.R - g.YH)
    norm = ops["NORM_FIX"] + ops["NORM_EL"] * g.K + cm.centre(g.W, 1, seg("norm.reduce")) + cm.multicast(arm_x, 1)
    mc = cm.multicast(arm_y, g.K // 2) + ops["MC_RX"]
    fma = g.K * (g.M / 2 + ops["FMA_OP"]) + ops["FMA_FIX"]
    row = cm.centre(g.W, g.M, seg("lm.row"))
    arg = ops["ARG_FIX"] + ops["ARG_EL"] * g.M + ops["ARG_LV"] * math.ceil(math.log2(g.M))
    col = cm.centre(g.H, 1, seg("lm.col"))
    bcast = cm.multicast(arm_y, 1) + ops["BC_RX"]
    out = dict(norm=norm, multicast=mc, fma=fma, row_reduce=row, local_argmax=arg, col_max_reduce=col,
               bcast_and_index_reduce=bcast + col)
    out["total"] = sum(out.values())
    out["weights_bytes_per_cell"] = 2 * g.K * g.M
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", action="store_true", help="production geometry (PROD)")
    for k, v in PROD.items():
        ap.add_argument(f"--{k}", type=int, default=None, help=f"default {v} (production)")
    ap.add_argument("--reserve", default="", help="colors the head must not use, e.g. 0 (the closed loop's token)")
    ap.add_argument("--gains", type=int, default=1, help="2: the heads also hold mtp.norm (streamed MTP verify)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dims = {k: (getattr(a, k) if getattr(a, k) is not None else v) for k, v in PROD.items()}
    if a.prod:
        assert all(getattr(a, k) is None for k in PROD), "--prod takes no shape arguments"
    g = Geometry(**dims)
    bdir = Path(a.out).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    p = plan(g, reserve=tuple(int(v) for v in a.reserve.split(",") if v), gains=a.gains)
    prog_dir = os.path.relpath(ROOT / "csl" / "lmhead", bdir)
    (bdir / "layout.csl").write_text(emit_layout(p, prog_dir))
    spec = spec_of(p)
    (bdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(json.dumps(dict(build=str(bdir), fabric_dims=spec["fabric_dims"], colors=spec["colors"],
                          segments=spec["segments"], model_cs3=round(spec["model"]["cs3"]["total"]))))


if __name__ == "__main__":
    main()
