"""Gated DeltaNet recurrence for one value head over P state PEs: geometry, colors,
resources, packet layout and layout emission (WSE-3, SDK 2.10.1).

Placement of one state block (layout coordinates, x grows east, y grows south):

    x = x0 - 1     feeder column: feeder (x0 - 1, y0 + r) multicasts the token packet along
                   state row r and is the out-projection row end of that row (it receives the
                   row's o_n and the head's FP8 scale and quantizes). Standalone test:
                   csl/gdn/feeder.csl; band: csl/gdn/rowend_vz.csl (gen/gdn_band.py).
    x = x0 .. x0+C-1   state PEs, R rows. State PE (x0 + c, y0 + r) owns the VB value columns
                   v = (r*C + c)*VB + j, j < VB, i.e. S[0:128, v] (column-major, f32).
    P = C * R state PEs, C * R * VB = 128.

Per token step (see csl/gdn/state.csl for the PE side):
    gdn.in          row multicast feeder -> state row:
                    [k, q, decay, beta, kq, r_k, s_q, v_row, gate_row]
    gdn.norm_row    two passes (sum of bf16(o)^2, then max |o_n|), chain along each state
                    row to the root column x0 + rc (two arms when the root is inside the row)
    gdn.norm_col    the same two passes along the root column to the norm root (x0 + rc, y0 + rr)
    gdn.norm_bcast  the root's rsqrt factor r, then the FP8 scale: comb multicast to every
                    state PE and feeder (the root column carries it north/south, rows east/west)
    gdn.gather      one-hot sum chain of a GW-vector of o_n west along each row to its feeder
    --root centre (default): (rc, rr) = (C/2, R/2); --root corner: (0, 0).

Colors come from gen.collectives.ColorRegistry. Queues, microthreads and task ids are
allocated per PE (`state_resources`) for the roles that PE has: a root-column PE of a
centre-rooted block needs six input queues, a plain state PE four, so a uniform per-program
allocation would not fit. Multicast/reduce routes come from gen.collectives, the comb
broadcast from `comb_bcast` (checked by `verify_comb`).

    python3 gen/gdn.py --P 128 --root centre --steps 8 --out-dir csl/gdn/build/p128-centre
    # writes layout.csl + spec.json (fabric dims, colors, packet layout) for tests/test_gdn_state.py
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]          # spatial/
sys.path.insert(0, str(ROOT))
from gen.collectives import (ColorRegistry, PEResources, Region, ResourceError, Route,  # noqa: E402
                             column_reduce, csl_color_configs, csl_struct, merge_routes,
                             row_multicast, row_reduce, verify)

# Model constants (Qwen3.8 GDN: linear_key_head_dim = linear_value_head_dim = 128, rms_norm_eps)
KD = 128                     # key dim of a head (rows of S)
VD = 128                     # value dim of a head (columns of S)
EPS = 1e-6                   # Qwen3_5RMSNormGated variance epsilon (also the q/k l2norm eps)
# Kernel constants
NACC = 8                     # interleaved accumulators of the dot-product accumulation (>= 6 hides the
                             # 3-cycle add latency, experiments/E9-gdn-dot)
RSQRT_MAGIC = 0x5F3759DF     # initial guess of the Newton rsqrt
NEWTON = 3                   # Newton steps (error ~1 f32 ulp)
START_DELAY = 6000           # feeder cycles before the first packet (launch skew across the block)
GAP = 3000                   # feeder cycles between a step's quantization and the next packet (> update)
N_TS = 13                    # state PE timestamps per step (csl/gdn/state.csl TS_*)
N_FTS = 7                    # feeder timestamps per step (csl/gdn/feeder.csl FTS_*)
UNUSED = 7                   # value of res fields for roles a PE does not have (never analysed)

SHAPES = {128: (16, 8, 1), 64: (8, 8, 2)}   # P -> (C, R, VB), the two measured block shapes

# Host symbols every program of the GDN layouts exports (dummies where unused).
SYMBOLS = (("S", "f32"), ("wgt", "f32"), ("o", "f32"), ("on", "f32"), ("ts", "u32"), ("pkts", "u32"),
           ("fts", "u32"), ("sums", "f32"), ("cw", "f32"), ("hist", "f32"), ("tab", "u16"), ("gtab", "f32"),
           ("par", "f32"), ("q16", "u16"), ("scl", "f32"), ("dbg", "f32"))


def packet_layout(C: int, VB: int, tag: bool = False) -> Dict[str, int]:
    """Word offsets of the token packet: k, q, then the tail (scalars, v_row, gate_row). tag (the region's
    state PEs, csl/gdn/region_state.csl): one header word first, the position's tag (docs/mtp.md §4.2)."""
    row, t = C * VB, int(tag)
    lay = dict(k=t, q=t + KD, decay=t + 2 * KD, beta=t + 2 * KD + 1, kq=t + 2 * KD + 2, rk=t + 2 * KD + 3,
               sq=t + 2 * KD + 4, v=t + 2 * KD + 5)
    if tag:
        lay = dict(tag=0, **lay)
    lay["gate"] = lay["v"] + row
    lay["n"] = lay["gate"] + row
    return lay


# ----------------------------------------------------------------------------
# Comb broadcast (one color, one rx per PE)
# ----------------------------------------------------------------------------

def comb_bcast(x0: int, y0: int, C: int, R: int, rc: int, rr: int) -> Dict[Tuple[int, int], Route]:
    """Routes of the norm broadcast from the root (x0 + rc, y0 + rr) to every state PE of the
    block and to the feeders (x0 - 1, y0 + r). The root column carries the word north and
    south; every PE of that column forwards it east and west along its row, and the west end
    on to the row's feeder. The root itself does not take its own word."""
    xr = x0 + rc
    routes: Dict[Tuple[int, int], Route] = {}
    for r in range(R):
        y = y0 + r
        vert = tuple(d for d, ok in (("NORTH", 0 < r <= rr), ("SOUTH", rr <= r < R - 1)) if ok)
        east = ("EAST",) if xr < x0 + C - 1 else ()
        if r == rr:
            routes[(xr, y)] = Route("RAMP", vert + east + ("WEST",))
        else:
            routes[(xr, y)] = Route("NORTH" if r > rr else "SOUTH", ("RAMP",) + vert + east + ("WEST",))
        for x in range(x0, xr):
            routes[(x, y)] = Route("EAST", ("RAMP", "WEST"))
        for x in range(xr + 1, x0 + C):
            routes[(x, y)] = Route("WEST", ("RAMP", "EAST") if x < x0 + C - 1 else ("RAMP",))
        routes[(x0 - 1, y)] = Route("EAST", ("RAMP",))
    return routes


_STEP = {"NORTH": (0, -1), "SOUTH": (0, 1), "EAST": (1, 0), "WEST": (-1, 0)}
_OPP = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}


def verify_comb(routes: Dict[Tuple[int, int], Route], root: Tuple[int, int]) -> int:
    """Walk the broadcast from the root; every other PE of the map must take it exactly once."""
    got: List[Tuple[int, int]] = []
    frontier = [root]
    while frontier:
        pe = frontier.pop()
        for d in routes[pe].tx:
            if d == "RAMP":
                got.append(pe)
                continue
            nxt = (pe[0] + _STEP[d][0], pe[1] + _STEP[d][1])
            if nxt not in routes or routes[nxt].rx != _OPP[d]:
                raise ResourceError(f"comb broadcast dropped at {nxt} (from {pe} going {d})")
            frontier.append(nxt)
    want = sorted(p for p in routes if p != root)
    if sorted(got) != want:
        raise ResourceError(f"comb broadcast reaches {len(got)} PEs, expected {len(want)}")
    return len(got)


# ----------------------------------------------------------------------------
# Per-PE resources
# ----------------------------------------------------------------------------

def reduce_res(res: PEResources, name: str, cfg: dict) -> Dict[str, int]:
    """res struct of one reduce instance with queues only for the inputs/outputs it has."""
    return {"iq_acc": res.iq(f"{name}.acc") if cfg["acc"] else UNUSED,
            "iq_fwd": res.iq(f"{name}.fwd") if cfg["fwd"] else UNUSED,
            "oq": res.oq(f"{name}.out") if cfg["out"] else UNUSED,
            "ut": res.ut(name), "done": res.task(f"{name}.done"), "step": res.task(f"{name}.step")}


def mcast_res(res: PEResources, name: str, cfg: dict) -> Dict[str, int]:
    return {"iq": res.iq(f"{name}.in") if cfg["recv"] else UNUSED,
            "oq": res.oq(f"{name}.out") if cfg["send"] else UNUSED,
            "ut": res.ut(name), "done": res.task(f"{name}.done")}


NOOP_REDUCE = {"is_reduce": True, "n": 1, "acc": False, "c_acc": 0, "fwd": False, "c_fwd": 0,
               "out": False, "c_out": 0}


# ----------------------------------------------------------------------------
# State block
# ----------------------------------------------------------------------------

class StateBlock:
    """One value head's state block at state columns x0.. and rows y0.. with its feeder column x0 - 1.

    Colors are allocated in `reg` under the gdn.* names; blocks in disjoint rows (the band)
    each get a copy of the same registry state, so they reuse the same colors.
    """

    def __init__(self, reg: ColorRegistry, x0: int, y0: int, P: int, root: str = "centre", steps: int = 8,
                 run_fields: Optional[List[str]] = None, tag: bool = False):
        self.run_fields = run_fields or []      # region programs: csl/lib/runctl.csl params, state versions
        self.tag = tag                          # region programs: the packet starts with the position's tag
        self.C, self.R, self.VB = C, R, VB = SHAPES[P]
        assert C * R * VB == VD and (2 * VB * KD) % NACC == 0 and NACC % (2 * VB) == 0
        self.P, self.x0, self.y0, self.steps, self.root = P, x0, y0, steps, root
        self.rc, self.rr = (0, 0) if root == "corner" else (C // 2, R // 2)
        self.xr = x0 + self.rc
        self.GW = C * VB
        self.pk = packet_layout(C, VB, tag)
        self.reg = reg
        line = Region(x0 - 1, y0, C + 1, R)          # feeder + state row
        self.mc_in = row_multicast(line, reg, self.pk["n"], "gdn.in", root=0)
        self.rd_row = row_reduce(Region(x0, y0, C, R), reg, 1, None, "gdn.norm_row", root=self.rc)
        self.rd_col = column_reduce(Region(self.xr, y0, 1, R), reg, 1, None, "gdn.norm_col", root=self.rr)
        (self.c_bc,) = reg.alloc("gdn.norm_bcast")
        self.gather = row_reduce(line, reg, self.GW, None, "gdn.gather", root=0)
        self.bc_routes = comb_bcast(x0, y0, C, R, self.rc, self.rr)
        self.checks = {c.name: verify(c) for c in (self.mc_in, self.rd_row, self.rd_col, self.gather)}
        self.checks["gdn.norm_bcast"] = {"receivers": verify_comb(self.bc_routes, (self.xr, y0 + self.rr))}
        self.resources: Dict[str, dict] = {}

    # -- state PEs
    def state_pe(self, x: int, y: int, prog: str, memcpy_x: int) -> List[str]:
        """@set_tile_code + color configs of state PE (x, y)."""
        c, r = x - self.x0, y - self.y0
        on_col = x == self.xr
        root = on_col and r == self.rr
        row_cfg = self.rd_row.pe(x, y).cfg
        col_cfg = self.rd_col.pe(x, y).cfg if on_col else NOOP_REDUCE
        bc = {"is_reduce": False, "n": 1, "send": root, "recv": not root, "c": self.c_bc}
        gat_cfg = self.gather.pe(x, y).cfg
        res = PEResources()
        in_res = {"iq": res.iq("in"), "ut": res.ut("in"), "t_k": res.task("in.k"), "t_q": res.task("in.q"),
                  "t_tail": res.task("in.tail")}
        row_res = reduce_res(res, "norm_row", row_cfg)
        col_res = reduce_res(res, "norm_col", col_cfg)
        bc_res = mcast_res(res, "norm_bcast", bc)
        gat_res = reduce_res(res, "gather", gat_cfg)
        kind = "norm_root" if root else ("root_column" if on_col else "state")
        t = res.table()
        if len(t["iq"]) >= len(self.resources.get(kind, {}).get("iq", {})):
            self.resources[kind] = t                   # keep the busiest PE of each role
        dims = dict(KD=KD, VB=self.VB, T=self.steps, NACC=NACC, N_TS=N_TS, GW=self.GW)
        role = {"col": c, "row_root": on_col, "norm_root": root}
        fields = [f".memcpy_params = memcpy.get_params({memcpy_x})", f".dims = {csl_struct(dims)}",
                  f".EPS = {EPS:.10f}", f".RSQRT_MAGIC = {RSQRT_MAGIC}", f".NEWTON = {NEWTON}",
                  f".pk = {csl_struct(self.pk)}", f".role = {csl_struct(role)}",
                  f".in_c = {self.mc_in.pe(x, y).cfg['c']}", f".in_res = {csl_struct(in_res)}",
                  f".row = {csl_struct(row_cfg)}", f".row_res = {csl_struct(row_res)}",
                  f".colr = {csl_struct(col_cfg)}", f".col_res = {csl_struct(col_res)}",
                  f".bc = {csl_struct(bc)}", f".bc_res = {csl_struct(bc_res)}",
                  f".gat = {csl_struct(gat_cfg)}", f".gat_res = {csl_struct(gat_res)}", *self.run_fields]
        routes = [self.mc_in.pe(x, y).routes, self.rd_row.pe(x, y).routes, {self.c_bc: self.bc_routes[(x, y)]},
                  self.gather.pe(x, y).routes]
        if on_col:
            routes.append(self.rd_col.pe(x, y).routes)
        return ([f'  @set_tile_code({x}, {y}, "{prog}", .{{ {", ".join(fields)} }});'] +
                csl_color_configs(x, y, merge_routes(*routes)))

    def state_pes(self, prog: str) -> List[str]:
        out = []
        for y in range(self.y0, self.y0 + self.R):
            for x in range(self.x0, self.x0 + self.C):
                out += self.state_pe(x, y, prog, x)
        return out

    # -- feeder side of a row
    def feeder_cfgs(self, y: int) -> Dict[str, dict]:
        """collectives cfg structs of the feeder of state row y: gdn.in root (mc), norm
        broadcast receiver (bc), gather root (gat)."""
        x = self.x0 - 1
        return {"mc": self.mc_in.pe(x, y).cfg,
                "bc": {"is_reduce": False, "n": 1, "send": False, "recv": True, "c": self.c_bc},
                "gat": self.gather.pe(x, y).cfg}

    def feeder_routes(self, y: int) -> Dict[int, Route]:
        x = self.x0 - 1
        return merge_routes(self.mc_in.pe(x, y).routes, {self.c_bc: self.bc_routes[(x, y)]},
                            self.gather.pe(x, y).routes)

    def feeder_iface(self, y: int, res: PEResources) -> Tuple[Dict[str, str], Dict[int, Route]]:
        """CSL params (mc, bc, gat and their res) and routes of the standalone feeder of row y."""
        cf = self.feeder_cfgs(y)
        params = {"mc": csl_struct(cf["mc"]), "mc_res": csl_struct(mcast_res(res, "in", cf["mc"])),
                  "bc": csl_struct(cf["bc"]), "bc_res": csl_struct(mcast_res(res, "norm_bcast", cf["bc"])),
                  "gat": csl_struct(cf["gat"]), "gat_res": csl_struct(reduce_res(res, "gather", cf["gat"]))}
        return params, self.feeder_routes(y)

    def spec(self) -> dict:
        return dict(P=self.P, C=self.C, R=self.R, VB=self.VB, GW=self.GW, x0=self.x0, y0=self.y0,
                    norm_root=[self.rc, self.rr], root_kind=self.root, packet=self.pk, verify=self.checks)


def emit_exports() -> List[str]:
    return ([f'  @export_name("{n}", [*]{t}, true);' for n, t in SYMBOLS] +
            ['  @export_name("f_init", fn()void);', '  @export_name("f_run", fn()void);'])


# ----------------------------------------------------------------------------
# Standalone layout: one block + test feeders
# ----------------------------------------------------------------------------

def emit_layout(P: int, steps: int, root: str, prog_dir: str) -> Tuple[str, dict]:
    reg = ColorRegistry()
    blk = StateBlock(reg, 1, 0, P, root, steps)
    W, R = blk.C + 1, blk.R
    out = [f"// Generated by gen/gdn.py — GDN state block for one value head: P = {P} state PEs",
           f"// ({blk.C} columns x {R} rows, {blk.VB} value column(s) each) + a feeder column at x = 0;"
           f" norm root at state ({blk.rc}, {blk.rr}) ({root}).",
           f"// PE programs: {prog_dir}/state.csl, {prog_dir}/feeder.csl. Colors: {reg.table()}",
           f'const memcpy = @import_module("<memcpy/get_params>", .{{ .width = {W}, .height = {R} }});',
           "", "layout {", f"  @set_rectangle({W}, {R});"]
    feeder_res = {}
    for y in range(R):
        res = PEResources()
        params, routes = blk.feeder_iface(y, res)
        feeder_res = res.table()
        fields = ", ".join(f".{k} = {v}" for k, v in params.items())
        out.append(f'  @set_tile_code(0, {y}, "{prog_dir}/feeder.csl", .{{ .memcpy_params = memcpy.get_params(0), '
                   f".T = {steps}, .N_FTS = {N_FTS}, .NPK = {blk.pk['n']}, .GW = {blk.GW}, .GAP = {GAP}, "
                   f".START_DELAY = {START_DELAY}, {fields} }});")
        out.extend(csl_color_configs(0, y, routes))
    out += blk.state_pes(f"{prog_dir}/state.csl")
    out += [""] + emit_exports() + ["}"]
    spec = dict(blk.spec(), steps=steps, KD=KD, VD=VD, EPS=EPS, NACC=NACC, RSQRT_MAGIC=RSQRT_MAGIC,
                NEWTON=NEWTON, N_TS=N_TS, N_FTS=N_FTS, GAP=GAP, START_DELAY=START_DELAY, colors=reg.table(),
                resources=dict(blk.resources, feeder=feeder_res), fabric_dims=[W + 7, R + 2])
    return "\n".join(out) + "\n", spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=128, choices=sorted(SHAPES))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--root", choices=("centre", "corner"), default="centre", help="norm reduction root")
    ap.add_argument("--out-dir", required=True, help="build directory (under spatial/csl/gdn/)")
    a = ap.parse_args()
    bdir = Path(a.out_dir).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    prog_dir = os.path.relpath(ROOT / "csl" / "gdn", bdir)
    text, spec = emit_layout(a.P, a.steps, a.root, prog_dir)
    (bdir / "layout.csl").write_text(text)
    (bdir / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(json.dumps(dict(build=str(bdir), fabric_dims=spec["fabric_dims"], colors=spec["colors"],
                          verify=spec["verify"], resources=spec["resources"])))


if __name__ == "__main__":
    main()
