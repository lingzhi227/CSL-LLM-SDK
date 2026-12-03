"""The GDN key-head band inside the region (gen/mlp.py --gdn): band row roles on the band column
XB = XR + 1 next to the region row ends, three P = 128 state blocks east of it.

Same roles, programs and band colors as gen/gdn_band.py (docs/gdn-band.md), with three changes:
  * every band PE sits at (XB + dx, Y0 + band row); Y0 = the region's first row-end row
  * the go word is gone: the step's in-projection sums come from the region row end one hop
    west (link L.down, a multicast receive of the role's sum count, csl/gdn/region_*.csl), and
    the v/z rows send [scale, 8 packed words] back (L.up) for the region row end's B packet
  * streamed verify (gen/mlp.py --mtp-k K; docs/mtp.md §4.3, §7.2-7.3; k = drafts in flight, 0 = plain decode on
    that path): the v/z and q/k rows (n_tag) receive the pass's position tag, routed from the head row
    (gen/ptag.py, color tag_c); their conv inputs live in rings of k + 3 positions (csl/gdn/conv_ring.csl), the
    state PEs keep k + 1 versions of S, indexed by the tag's position, which the v/z row ends put in front of the
    token packet (gen/gdn.packet_layout(tag=True)); the programs are csl/gdn/region_{vz,qk,state}_ver.csl.
    Without it (k None) the band is today's: csl/gdn/region_{vz,qk,state}.csl, per-layer state
  * the band registry starts with the region's link colors reserved, so they never meet
The band colors live only on x >= XB; the region's only colors there are the link's.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

from gen.collectives import (ColorRegistry, PEResources, Region, Route, column_multicast, column_reduce,
                             csl_color_configs, csl_struct, merge_routes, verify)
from gen.gdn import EPS, KD, NEWTON, RSQRT_MAGIC, UNUSED, StateBlock, mcast_res, reduce_res
from gen.gdn_band import INV_SQRT_KD, N_FTS, NH, NSEG, P as BP, SPK, Y_BA, Y_QK, scal_routes

BAND_H = Y_BA + 2            # 34 band rows: 24 v/z, 8 q/k, b/a, spare
STATE_W = 16                 # state block columns
GW = 16


def role_of(b: int) -> str:
    return "vz" if b < Y_QK else ("qk" if b < Y_BA else ("ba" if b == Y_BA else "spare"))


def n_fwd(b: int) -> int:
    """Sums the region row end of band row b sends to its band PE per GDN step."""
    return {"vz": 2 * GW, "qk": 2 * GW, "ba": 2 * NH, "spare": 0}[role_of(b)]


def n_tag(b: int) -> int:
    """1 if band row b receives the position tag (streamed verify): the v/z and q/k rows index their conv rings
    (and the state PEs their versions) by the position."""
    return 1 if role_of(b) in ("vz", "qk") else 0


# host symbols of the streamed-verify band programs beyond gen/gdn.SYMBOLS: the conv input rings (bf16 bits)
REGION_SYMBOLS = (("cring", "u16"),)


def ring_sizes(k: int) -> Tuple[int, int]:
    """(state versions, conv input ring rows) for k drafts in flight (docs/mtp.md §4.3)."""
    return k + 1, k + 3


def n_up(b: int) -> int:
    """Words the band PE of row b returns per step: [scale, 8 packed words] on v/z rows."""
    return 1 + GW // 2 if role_of(b) == "vz" else 0


class Band:
    """Identical bands starting at rows ys (BAND_H rows each); the layout emits band 0's PEs once,
    inside a loop per run of consecutive bands (every band uses the same colors, queues and
    parameters; with centre roots the head row splits the bands into two runs)."""

    def __init__(self, XB: int, ys, steps: int, c_down: int, c_up: int, reserved: Tuple[int, ...] = (),
                 k: Optional[int] = None, pg: int = 1):
        ys = [ys] if isinstance(ys, int) else list(ys)
        Y0 = ys[0]
        self.XB, self.Y0, self.ys, self.steps, self.c_down, self.c_up, self.NB = XB, Y0, ys, steps, c_down, c_up, len(ys)
        self.k = k                    # streamed verify: drafts in flight (state versions, conv ring rows); None: off
        self.ver = k is not None
        self.pg = pg                  # P-groups (streamed-verify band only): positions per pass, steps = layers x pg
        assert pg == 1 or self.ver, "P-groups: the streamed-verify band (--mtp-k)"
        self.NV, self.NC = ring_sizes(k) if self.ver else (1, 0)
        self.tag_c: Optional[int] = None   # streamed verify: the position tag's color (set once gen/ptag.py routed it)
        self.dbg = False              # gen/mlp.py --band-stress: run-time delay points in every band program (stress())
        self.foreign: set = set()     # band-area PEs whose tile another generator writes (the tag relay, gen/ptag.py)
        self.runs = []                # (first row, bands) of consecutive bands
        for y in ys:
            if self.runs and y == self.runs[-1][0] + BAND_H * self.runs[-1][1]:
                self.runs[-1] = (self.runs[-1][0], self.runs[-1][1] + 1)
            else:
                self.runs.append((y, 1))
        reg = ColorRegistry()
        reg.reserve("L.link", (c_down, c_up))
        other = tuple(sorted(set(reserved) - {c_down, c_up}))
        if other:                     # region colors routed through the band area
            reg.reserve("region.pass", other)
        self.kq = column_multicast(Region(XB, Y0, 1, Y_QK + 1), reg, 2 * KD, "band.kq", root=Y_QK)
        self.chain = column_reduce(Region(XB, Y0 + Y_QK, 1, NSEG), reg, 1, None, "band.kq_chain", root=0)
        self.red = column_reduce(Region(XB, Y0 + Y_QK, 1, NSEG + 1), reg, 3, None, "band.qk_red", root=NSEG)
        (self.c_scal,) = reg.alloc("band.scal")
        self.sroutes = scal_routes()
        run = [".NR = NR", ".R = R"] + ([f".NV = {self.NV}"] if self.ver else []) + ([f".PG = {pg}"] if pg > 1 else [])
        self.blocks = [StateBlock(copy.deepcopy(reg), XB + 1, Y0 + 8 * h, BP, "centre", steps, run_fields=run,
                                  tag=self.ver) for h in range(NH)]
        self.checks = {c.name: verify(c) for c in (self.kq, self.chain, self.red)}
        self.checks.update({f"block{h}": b.checks for h, b in enumerate(self.blocks)})
        self.colors = dict(reg.table(), **{k: v for k, v in self.blocks[0].reg.table().items()
                                            if k.startswith("gdn.")})
        self.resources: Dict[str, dict] = {}
        self.routes: Dict[Tuple[int, int], Dict[int, Route]] = {}

    def stress(self):
        """Tests (gen/mlp.py --band-stress; docs/dataflow.md §11): the v/z, q/k, b/a and state programs get their
        run-time delay points (DBG; the host symbol pkts holds the delays). Streamed-verify band only."""
        assert self.ver, "--band-stress: the streamed-verify band (--mtp-k)"
        self.dbg = True
        for b in self.blocks:
            if ".DBG = true" not in b.run_fields:
                b.run_fields.append(".DBG = true")

    def link_cfg(self, b: int) -> dict:
        return {"is_reduce": False, "n": max(n_fwd(b), 1), "send": False, "recv": True, "c": self.c_down}

    def column_pe(self, b: int, prog_dir: str) -> List[str]:
        """@set_tile_code + band color configs of the band PE of band row b (the link routes come
        from the region's link loop)."""
        XB, y = self.XB, self.Y0 + b
        res = PEResources()
        role = role_of(b)
        go = self.link_cfg(b)
        common = (f".memcpy_params = memcpy.get_params({XB}), .NR = NR, .R = R, .T = {self.steps}, "
                  f".N_FTS = {N_FTS}")
        scal_rx = {"is_reduce": False, "n": SPK["n"], "send": False, "recv": True, "c": self.c_scal}
        routes: List[Dict[int, Route]] = []
        ver = []                                                # streamed verify: rings, the tag's receive
        if self.ver and role in ("vz", "qk"):
            # the color comes from gen/ptag.PosTag.route_column after the plan's first call (routes and resources);
            # the layout's call has it (gen/mlp.py)
            tag = dict(c=self.tag_c or 0, iq=res.iq("tag"), ut=res.ut("tag"), t=res.task("tag"))
            ver = [f".NC = {self.NC}", f".tag = {csl_struct(tag)}"] + ([f".PG = {self.pg}"] if self.pg > 1 else []) \
                + ([".DBG = true"] if self.dbg else [])
        if role == "vz":
            h, blk = b // 8, self.blocks[b // 8]
            cf = blk.feeder_cfgs(y)
            go_res = mcast_res(res, "go", go)
            kq_iq = res.iq("kq")
            east = {"oq": res.oq("east"), "ut": res.ut("east"), "t_fwd": res.task("east.fwd"),
                    "t_tail": res.task("east.tail")}
            scal_res = mcast_res(res, "scal", scal_rx)
            bc_res = mcast_res(res, "norm_bcast", cf["bc"])
            gat_res = reduce_res(res, "gather", cf["gat"])
            up = {"oq": res.oq("up"), "c": self.c_up}
            fields = [common, *ver, f".KD = {KD}", f".GW = {blk.GW}", f".head = {h}", ".START = 0",
                      f".pk = {csl_struct(blk.pk)}", f".spk = {csl_struct(SPK)}", f".go = {csl_struct(go)}",
                      f".go_res = {csl_struct(go_res)}", f".kq_c = {self.kq.colors[0]}", f".kq_iq = {kq_iq}",
                      f".in_c = {cf['mc']['c']}", f".east = {csl_struct(east)}", f".scal = {csl_struct(scal_rx)}",
                      f".scal_res = {csl_struct(scal_res)}", f".bc = {csl_struct(cf['bc'])}",
                      f".bc_res = {csl_struct(bc_res)}", f".gat = {csl_struct(cf['gat'])}",
                      f".gat_res = {csl_struct(gat_res)}", f".up = {csl_struct(up)}"] \
                + ([".DSR_DIET = true"] if getattr(self, "dsr_diet", False) else [])
            prog = "../gdn/region_vz_ver.csl" if self.ver else "../gdn/region_vz.csl"
            routes += [self.kq.pe(XB, y).routes, {self.c_scal: self.sroutes[b]}, blk.feeder_routes(y)]
        elif role == "qk":
            i = b - Y_QK
            ch = self.chain.pe(XB, y).cfg
            go_res = mcast_res(res, "go", go)
            out_res = {"oq": res.oq("out"), "ut": res.ut("out"), "t_fwdk": res.task("out.fwdk"),
                       "t_fwdq": res.task("out.fwdq")}
            fin_iq = res.iq("fin") if ch["fwd"] else UNUSED
            red_cfg = self.red.pe(XB, y).cfg
            red_res = reduce_res(res, "qk_red", red_cfg)
            out_c = self.kq.colors[0] if i == 0 else ch["c_out"]
            fields = [common, *ver, f".i_seg = {i}", f".NSEG = {NSEG}", ".START = 0", f".go = {csl_struct(go)}",
                      f".go_res = {csl_struct(go_res)}", f".out_c = {out_c}", f".out_res = {csl_struct(out_res)}",
                      f".fin_c = {ch['c_fwd']}", f".fin_iq = {fin_iq}", f".red = {csl_struct(red_cfg)}",
                      f".red_res = {csl_struct(red_res)}"]
            prog = "../gdn/region_qk_ver.csl" if self.ver else "../gdn/region_qk.csl"
            routes += [self.chain.pe(XB, y).routes, self.red.pe(XB, y).routes, {self.c_scal: self.sroutes[b]}]
            if i == 0:
                routes.append(self.kq.pe(XB, y).routes)
        elif role == "ba":
            go_res = mcast_res(res, "go", go)
            red_cfg = self.red.pe(XB, y).cfg
            red_res = reduce_res(res, "qk_red", red_cfg)
            scal_tx = dict(scal_rx, send=True, recv=False)
            scal_res = mcast_res(res, "scal", scal_tx)
            fields = [common, f".NH = {NH}", ".START = 0", f".EPS = {EPS:.10f}", f".RSQRT_MAGIC = {RSQRT_MAGIC}",
                      f".NEWTON = {NEWTON}", f".INV_SQRT_KD = {INV_SQRT_KD:.17f}", f".spk = {csl_struct(SPK)}",
                      f".go = {csl_struct(go)}", f".go_res = {csl_struct(go_res)}",
                      f".red = {csl_struct(red_cfg)}", f".red_res = {csl_struct(red_res)}",
                      f".scal = {csl_struct(scal_tx)}", f".scal_res = {csl_struct(scal_res)}"]
            fields += [f".PG = {self.pg}"] if self.pg > 1 else []
            fields += [".DBG = true"] if self.dbg else []
            prog = "../gdn/region_ba.csl"
            routes += [self.red.pe(XB, y).routes, {self.c_scal: self.sroutes[b]}]
        else:
            return [f'  @set_tile_code({XB}, {y}, "{prog_dir}/idle.csl", '
                    f".{{ .memcpy_params = memcpy.get_params({XB}) }});"]
        t = res.table()
        if len(t["iq"]) >= len(self.resources.get(role, {}).get("iq", {})):
            self.resources[role] = t
        merged = merge_routes(*routes)
        for yk in self.ys:
            self.routes[(XB, y - self.Y0 + yk)] = merged
        return ([f'  @set_tile_code({XB}, {y}, "{prog_dir}/{prog}", .{{ {", ".join(fields)} }});']
                + csl_color_configs(XB, y, merged))

    def lines(self, prog_dir: str, state_prog: str, RW: int, RH: int, holder_ntab: int = 0,
              holder_nrt: int = 0) -> List[str]:
        """Every tile of the band area x >= XB: band 0's column, state blocks and idle fillers,
        repeated for the NB bands by a layout loop (y + BAND_H * kb), then idle PEs elsewhere.
        holder_ntab > 0: the idle PEs east of the band column run csl/mlp/idle_holder.csl with that many tab
        words (embedding holders, gen/embed_cells.py; the layout defines RES_EMB_IDLE) and holder_nrt route-table
        words (their embedding routes at run time, gen/mlp.EMBED_NRT)."""
        import re

        def idle(x: int, y) -> str:
            mp = f"memcpy.get_params({x})"
            if holder_ntab and x > self.XB:
                return (f'  @set_tile_code({x}, {y}, "{prog_dir}/idle_holder.csl", .{{ .memcpy_params = {mp}, '
                        f".NTAB = {holder_ntab}, .NRT = {holder_nrt}, .res = RES_EMB_IDLE }});")
            return f'  @set_tile_code({x}, {y}, "{prog_dir}/idle.csl", .{{ .memcpy_params = {mp} }});'
        one = []
        covered = set()
        for b in range(BAND_H):
            one += self.column_pe(b, prog_dir)
            covered.add((self.XB, self.Y0 + b))
        for blk in self.blocks:
            one += blk.state_pes(state_prog)
            for k, v in blk.resources.items():
                self.resources[f"state_{k}"] = v
            for y in range(blk.y0, blk.y0 + blk.R):
                for x in range(blk.x0, blk.x0 + blk.C):
                    covered.add((x, y))
        for x in range(self.XB, min(RW, self.XB + 1 + STATE_W)):
            for y in range(self.Y0, self.Y0 + BAND_H):
                if (x, y) not in covered:
                    one.append(idle(x, y))
        out = [f"  // ---------------- GDN bands: band column x = {self.XB}, state blocks x = {self.XB + 1}.."
               f"{self.XB + STATE_W}; {self.NB} band(s) of {BAND_H} rows from y = {self.Y0} (gen/region_band.py) ----"]
        if self.NB > 1:
            pat = re.compile(r"@(set_tile_code|set_color_config)\((\d+), (\d+),")
            for y_run, n in self.runs:
                d = y_run - self.Y0
                out.append(f"  for (@range(u16, {n})) |kb| {{   // bands from y = {y_run}")
                out += ["  " + pat.sub(lambda m: f"@{m.group(1)}({m.group(2)}, {int(m.group(3)) + d} + {BAND_H} * kb,",
                                       ln) for ln in one]
                out.append("  }")
        else:
            out += one
        band_rows = {yk + b for yk in self.ys for b in range(BAND_H)}
        for x in range(self.XB, min(RW, self.XB + 1 + STATE_W)):
            for y in range(RH):
                if y not in band_rows and (x, y) not in self.foreign:     # foreign: another generator's tile
                    out.append(idle(x, y))
        return out

    def spec(self) -> dict:
        ver = dict(k=self.k, NV=self.NV, NC=self.NC) if self.ver else {}
        return dict(XB=self.XB, Y0=self.Y0, NB=self.NB, steps=self.steps, **ver, NH=NH, NSEG=NSEG, P=BP, KD=KD, Y_QK=Y_QK,
                    Y_BA=Y_BA, N_FTS=N_FTS, spk=SPK, blocks=[b.spec() for b in self.blocks], colors=self.colors,
                    resources=self.resources, verify=self.checks)
