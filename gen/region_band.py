"""The GDN key-head band inside the region (gen/mlp.py --gdn): band row roles on the band column
XB = XR + 1 next to the region row ends, three P = 128 state blocks east of it.

Same roles, programs and band colors as gen/gdn_band.py (docs/gdn-band.md), with three changes:
  * every band PE sits at (XB + dx, Y0 + band row); Y0 = the region's first row-end row
  * the go word is gone: the step's in-projection sums come from the region row end one hop
    west (link L.down, a multicast receive of the role's sum count, csl/gdn/region_*.csl), and
    the v/z rows send [scale, 8 packed words] back (L.up) for the region row end's B packet
  * the band registry starts with the region's link colors reserved, so they never meet
The band colors live only on x >= XB; the region's only colors there are the link's.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Tuple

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


def n_up(b: int) -> int:
    """Words the band PE of row b returns per step: [scale, 8 packed words] on v/z rows."""
    return 1 + GW // 2 if role_of(b) == "vz" else 0


class Band:
    """Identical bands starting at rows ys (BAND_H rows each); the layout emits band 0's PEs once,
    inside a loop per run of consecutive bands (every band uses the same colors, queues and
    parameters; with centre roots the head row splits the bands into two runs)."""

    def __init__(self, XB: int, ys, steps: int, c_down: int, c_up: int, reserved: Tuple[int, ...] = ()):
        ys = [ys] if isinstance(ys, int) else list(ys)
        Y0 = ys[0]
        self.XB, self.Y0, self.ys, self.steps, self.c_down, self.c_up, self.NB = XB, Y0, ys, steps, c_down, c_up, len(ys)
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
        self.blocks = [StateBlock(copy.deepcopy(reg), XB + 1, Y0 + 8 * h, BP, "centre", steps,
                                  run_fields=[".NR = NR", ".R = R"]) for h in range(NH)]
        self.checks = {c.name: verify(c) for c in (self.kq, self.chain, self.red)}
        self.checks.update({f"block{h}": b.checks for h, b in enumerate(self.blocks)})
        self.colors = dict(reg.table(), **{k: v for k, v in self.blocks[0].reg.table().items()
                                            if k.startswith("gdn.")})
        self.resources: Dict[str, dict] = {}
        self.routes: Dict[Tuple[int, int], Dict[int, Route]] = {}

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
            fields = [common, f".KD = {KD}", f".GW = {blk.GW}", f".head = {h}", ".START = 0",
                      f".pk = {csl_struct(blk.pk)}", f".spk = {csl_struct(SPK)}", f".go = {csl_struct(go)}",
                      f".go_res = {csl_struct(go_res)}", f".kq_c = {self.kq.colors[0]}", f".kq_iq = {kq_iq}",
                      f".in_c = {cf['mc']['c']}", f".east = {csl_struct(east)}", f".scal = {csl_struct(scal_rx)}",
                      f".scal_res = {csl_struct(scal_res)}", f".bc = {csl_struct(cf['bc'])}",
                      f".bc_res = {csl_struct(bc_res)}", f".gat = {csl_struct(cf['gat'])}",
                      f".gat_res = {csl_struct(gat_res)}", f".up = {csl_struct(up)}"]
            prog = "../gdn/region_vz.csl"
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
            fields = [common, f".i_seg = {i}", f".NSEG = {NSEG}", ".START = 0", f".go = {csl_struct(go)}",
                      f".go_res = {csl_struct(go_res)}", f".out_c = {out_c}", f".out_res = {csl_struct(out_res)}",
                      f".fin_c = {ch['c_fwd']}", f".fin_iq = {fin_iq}", f".red = {csl_struct(red_cfg)}",
                      f".red_res = {csl_struct(red_res)}"]
            prog = "../gdn/region_qk.csl"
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

    def lines(self, prog_dir: str, state_prog: str, RW: int, RH: int) -> List[str]:
        """Every tile of the band area x >= XB: band 0's column, state blocks and idle fillers,
        repeated for the NB bands by a layout loop (y + BAND_H * kb), then idle PEs elsewhere."""
        import re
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
                    one.append(f'  @set_tile_code({x}, {y}, "{prog_dir}/idle.csl", '
                               f".{{ .memcpy_params = memcpy.get_params({x}) }});")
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
                    out.append(f'  @set_tile_code({x}, {y}, "{prog_dir}/idle.csl", '
                               f".{{ .memcpy_params = memcpy.get_params({x}) }});")
        return out

    def spec(self) -> dict:
        return dict(XB=self.XB, Y0=self.Y0, NB=self.NB, steps=self.steps, NH=NH, NSEG=NSEG, P=BP, KD=KD, Y_QK=Y_QK,
                    Y_BA=Y_BA, N_FTS=N_FTS, spk=SPK, blocks=[b.spec() for b in self.blocks], colors=self.colors,
                    resources=self.resources, verify=self.checks)
