"""The attention band of one KV group inside the region (analogous to gen/region_band.py for GDN):
band row roles on the band column XB = XR + 1 next to the region row ends, the group's paged KV pool
(gen/kv_pool.py, docs/kv-pages.md) east of it.

Same roles, row order and dim slices as gen/attn_band.py (docs/attn-band.md), with these changes:
  * every band PE sits at (XB, Y0 + band row); a KV group needs GROUP_ROWS = 136 region rows
    (112 band rows: 8 slice groups x [q0 g0 .. q5 g5 k v], then 24 spare rows); 4 groups = 544
  * no go word: the step's 32 A sums (the 'gate' half of the row's A tile) come from the region row
    end one hop west (L.down) and start the band PE's step (csl/attn/region_band.csl)
  * q and gate rows return [scale, 8 packed words] west (L.up): the row end sends the B packet
    [scale, 16 operands, 16 zeros]; k, v and spare rows return nothing (zeros, scale 1)
  * the cache is a KVPool whose source column is the band column: sub-pool 0 = one page (8 slice PEs +
    the softmax PE) on each of the group's R slot rows beside the band. Slice group g (slice c = 7 - g)
    sends its packet [v | k | q5 .. q0] straight east along its v row (kv.qx); the relay of every strip
    column re-multicasts it; the owner of slice c on the group's q0 row returns ob straight west (kv.done)
    into the band column, which carries it down to the gate rows. kv = 'fp8' (the default and the release's
    format: the k / v rows quantize with an E8M0 scale per 32 dims and send [8 code words | scale]) or 'f16'
    (lossless).
  * colors: the pool and band registries both reserve the region's link colors; the band registry
    also reserves the pool's kv.qx and kv.done (their routes start / end on the band column)
Streamed verify (tag_c, docs/mtp.md §7.4): the pass's position tag comes on color tag_c (gen/ptag.py routes it
to each group's band tree root); the band tree gets one more slot for it (NV + 1), every band PE reads p from
the totals, the v rows end the packet with it (kv_pool.with_tag) and the pool takes the positions from there.
Run time: ctl = [t0, l0] (host-written on every band and pool PE before f_init) gives the position and
the attention layer of the first step; every step advances the layer and, when it wraps at NL, the
position (one token = the region's NL attention layers in order). A cache PE holds the NL layers' NR
slots; position t lives on page t mod NP, slot t div NP (breadth-first), and a step sweeps only the
filled slots. Model constants host-loaded once: w1 = 1 + w per layer (q/k rows) and the 16 inverse
frequencies of the slice (RoPE rows); cos, [−sin, sin] of the position are computed on the RoPE rows
(csl/attn/rope_math.csl, ref/rope.py) off the critical path.

    python3 gen/region_attn.py --NR 72 --NL 4 --kv f16      # one group's area: capacity, pages, colors (json)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gen import attn as A  # noqa: E402
from gen import attn_band as B  # noqa: E402
from gen import kv_pool as KP  # noqa: E402
from gen.collectives import (MEMCPY_COLORS, ColorRegistry, PEResources, Region, Route,  # noqa: E402
                             column_multicast, column_reduce, csl_color_configs, csl_struct,
                             merge_routes, reduce_resources, verify)

GROUP_ROWS = 136            # region rows per KV group (4 groups in 544)
BAND_ROWS = B.NB            # 112 band rows; rows 112 .. 135 spare
LINK_WORDS_DOWN = B.SEG     # 32 A sums per step
LINK_WORDS_UP = 1 + B.SEG // 4   # [scale, 16 f16 operands as 8 words]
AREA_W = 1 + B.NG + 1       # region attention area: band column + 8 cache columns + softmax column


def l_path(src, corner, dst):
    return B.l_path(src, corner, dst)


def rope_constants() -> Dict[str, float]:
    """csl/attn/rope_math.csl constants as f32 values, computed exactly as ref/rope.py (the source)
    computes them, without numpy, so that the region generator runs under the system python3
    (tests/test_region_full.py checks them against ref/rope.py)."""
    import math
    from decimal import Decimal, localcontext
    f = A.f32
    with localcontext() as ctx:
        ctx.prec = 80
        rest = Decimal("1.570796326794896619231321691639751442098584699687552910487472296153908203143104")
        parts = []
        for _ in range(3):                              # 7 significant bits each (ref/rope.PART_BITS)
            q = Decimal(2) ** (math.floor(math.log2(abs(float(rest)))) - 7 + 1)
            pp = (rest / q).to_integral_value(rounding="ROUND_HALF_EVEN") * q
            assert f(float(pp)) == float(pp)
            parts.append(float(pp))
            rest -= pp
        parts.append(f(float(rest)))
    return dict(p1=parts[0], p2=parts[1], p3=parts[2], p4=parts[3], two_over_pi=f(2.0 / math.pi),
                magic=12582912.0, s1=f(-1.6666654611e-1), s2=f(8.3321608736e-3), s3=f(-1.9515295891e-4),
                c1=f(4.166664568298827e-2), c2=f(-1.388731625493765e-3), c3=f(2.443315711809948e-5),
                split=65537.0)


def rope_struct() -> Dict[str, str]:
    """csl/attn/rope_math.csl constants (ref/rope.py is the source; see rope_constants)."""
    return {k: f"@as(f32, {float(v)!r})" for k, v in rope_constants().items()}


def pkts_words(NL: int, steps: int) -> Dict[str, int]:
    """Word offsets of a band PE's `pkts` (csl/attn/region_band.csl)."""
    return dict(w1=0, inv=NL * 32, step=NL * 32 + 16, total=NL * 32 + 16 + steps * B.INW)


def band_packet(kv: str) -> Dict[str, int]:
    """u16 offsets of the band's column packet (the gather chain [v | k | q5 .. q0], csl/attn/region_band.csl):
    f16: 16 words per row end; fp8: the k and v rows send [8 code words | E8M0 scale] (9 words)."""
    if kv == "f16":
        return {"v": 0, "k": 32, "q0": 64 + 5 * 32, "qstep": -32, "ks": 0, "vs": 0, "vsh": 0, "halves": 256}
    return {"v": 0, "vs": 16, "k": 18, "ks": 34, "vsh": 0, "q0": 36 + 5 * 32, "qstep": -32, "halves": 228}


def gather_words(kv: str) -> List[int]:
    """Own segment words of gather stages q0 .. q5, k, v."""
    kvw = B.SEG // 2 if kv == "f16" else B.SEG // 4 + 1
    return [B.SEG // 2] * 6 + [kvw, kvw]


class AttnBand:
    """One KV group's band column XB (rows Y0 .. Y0+111) and its paged KV pool (gen/kv_pool.py) east of it:
    sub-pool 0 = the R slot rows Y0 .. Y0+R-1 beside the band (R >= 112, one page per row), the band column
    as the pool's source column: slice c's packet leaves its v row east (kv.qx, yq[c] = 14g + 13 with
    g = 7 - c), the owner of slice c sits on the q0 row (yacc[c] = 14g) and returns ob west into the band,
    which carries it down the slice group's gate rows as before. NR positions per page; kv 'f16' | 'fp8'
    (the band's k / v rows quantize with an E8M0 scale per 32 dims); c_down / c_up: the region's link
    colors; reserved: further region colors with routes inside the band area."""

    def __init__(self, XB: int, Y0: int, R: int, NR: int, T0: int, steps: int, c_down: int, c_up: int,
                 reserved: tuple = (), NL: int = 1, kv: str = "fp8", mode: str = "pass", subs=None, reserved_in=(),
                 depth0="auto", tag_c: Optional[int] = None, smx_pipe: bool = False, dsr_diet: bool = False,
                 qkt: bool = False, band_diet: bool = False, pg: int = 1):
        assert BAND_ROWS <= R <= GROUP_ROWS, f"pool rows R = {R}: the band's {BAND_ROWS} rows .. the group's {GROUP_ROWS}"
        self.XB, self.Y0, self.R, self.NR, self.T0, self.steps, self.NL, self.kv = XB, Y0, R, NR, T0, steps, NL, kv
        self.c_down, self.c_up = c_down, c_up
        self.tag_c = tag_c                                              # streamed verify: the tag's color (None: off)
        self.dsr_diet = dsr_diet                                        # gate rows: quantize_f16_dsr (region_band.csl)
        self.band_diet = band_diet                                      # k / v rows: kv_quant_p2 (region_band.csl)
        self.pg = pg                                                    # P-groups: positions per pass (region_band.csl PG)
        self.dbg = False                                                # tests (--band-stress): delay points (stress())
        self.NV = B.NV + (1 if tag_c is not None else 0)                # + the position slot
        g_of = lambda c: B.NG - 1 - c                                    # noqa: E731  slice c <- slice group 7 - c
        sub0 = KP.SubPool([XB + 1], Y0, R, yq=[Y0 + B.GROUP * g_of(c) + B.GATHER_OFFSETS[-1] for c in range(B.NG)],
                          yacc=[Y0 + B.GROUP * g_of(c) for c in range(B.NG)], yred=Y0 + R // 2)
        self.pool = KP.KVPool([sub0] + list(subs or ()), NR, NL, kv, 16, steps, T0, x_in=XB,
                              col_dims={c: list(B.slice_dims(c)) for c in range(B.NG)}, mode=mode, oret="ob",
                              reserved=(c_down, c_up) + tuple(reserved) if not reserved_in else (),
                              pk=band_packet(kv) if tag_c is None else KP.with_tag(band_packet(kv)),
                              reserved_in=reserved_in, depth0=depth0, smx_pipe=smx_pipe, qkt=qkt, pg=pg)
        self.c_q, self.c_o = self.pool.c_qx, self.pool.c_done
        col = KP.Scope("band.col", (Region(XB, Y0, 1, BAND_ROWS),))   # held colors that reach the band column
        reg = ColorRegistry(reserved=tuple(MEMCPY_COLORS) + (c_down, c_up, self.c_q, self.c_o) + tuple(reserved)
                            + tuple(sorted({c for _, cs, sc in reserved_in if sc.intersects(col) for c in cs})))
        band = Region(XB, Y0, 1, BAND_ROWS)
        self.root = Y0 + BAND_ROWS // 2
        self.tree = column_reduce(band, reg, self.NV, "auto", "band.tree", root=BAND_ROWS // 2)
        self.bc = column_multicast(band, reg, self.NV, "band.bc", root=BAND_ROWS // 2)
        self.c_ga = reg.alloc("band.gather", 2)
        (self.c_ld,) = reg.alloc("band.land")
        self.reg = reg
        self.checks = {"band.tree": verify(self.tree), "band.bc": verify(self.bc), **self.pool.checks}
        self.routes: Dict[Tuple[int, int], List[Dict[int, Route]]] = {}
        self._paths()
        bres = PEResources()
        self.tree_res = reduce_resources(bres, "tree")
        self.bc_res = {"iq": bres.iq("bc.in"), "oq": bres.oq("bc.out"), "ut": bres.ut("bc"), "t_vec": bres.task("bc.vec")}
        self.ga_res = {"iq": bres.iq("ga.in"), "oq": bres.oq("ga.out"), "ut": bres.ut("ga"),
                       "t_own": bres.task("ga.own"), "t_fwd": bres.task("ga.fwd")}
        self.o_res = {"iq": bres.iq("o.in"), "ut": bres.ut("o"), "t": bres.task("o")}
        # gate rows receive ob (o.in), q rows the landing (ld.in): never both on one PE, so they share
        # one input queue ID and the family keeps 6 (tree acc/fwd, bc, gather, o|landing, L.down)
        # (and their microthread: a gate row's ob receive is complete before its landing send)
        self.ld_res = {"iq": self.o_res["iq"], "oq": bres.oq("ld.out"), "ut": self.o_res["ut"], "t": bres.task("ld")}
        self.lk_res = {"iq": bres.iq("L.down"), "oq": bres.oq("L.up"), "ut_dn": bres.ut("L.down"),
                       "ut_up": bres.ut("L.up"), "t_in": bres.task("L.down"), "t_up": bres.task("L.up")}
        # the tag at the tree root: the bc input queue (the root receives no broadcast) and the L.down
        # microthread (its first receive is armed after the tag)
        self.tg_res = {"iq": self.bc_res["iq"], "ut": self.lk_res["ut_dn"], "t": bres.task("tag")}
        self.bres = bres

    def add(self, pe, color, route):
        self.routes.setdefault(pe, []).append({color: route})

    def _paths(self):
        """Band-column routes: the gather chains, ob from the q0 row down to the gate rows, the landings,
        the band tree / broadcast; then every route of the pool (on the band column: the packet roots
        at the v rows, rx RAMP tx EAST; at the q0 rows ob enters from the east and turns south)."""
        XB, Y0 = self.XB, self.Y0
        for g in range(B.NG):
            y0 = Y0 + B.GROUP * g
            for s in range(len(B.GATHER_OFFSETS) - 1):
                a, b = y0 + B.GATHER_OFFSETS[s], y0 + B.GATHER_OFFSETS[s + 1]
                col = self.c_ga[s % 2]
                self.add((XB, a), col, Route("RAMP", ("SOUTH",)))
                for yy in range(a + 1, b):
                    self.add((XB, yy), col, Route("NORTH", ("SOUTH",)))
                self.add((XB, b), col, Route("NORTH", ("RAMP",)))
            last_gate = y0 + 11
            for yy in range(y0 + 1, last_gate + 1):
                kind, _ = B.role_of(yy - y0)
                tx = (("RAMP",) if kind == B.KIND_G else ()) + (("SOUTH",) if yy < last_gate else ())
                self.add((XB, yy), self.c_o, Route("NORTH", tx))
            for h in range(6):
                self.add((XB, y0 + 2 * h + 1), self.c_ld, Route("RAMP", ("NORTH",)))
                self.add((XB, y0 + 2 * h), self.c_ld, Route("SOUTH", ("RAMP",)))
        for b in range(BAND_ROWS):
            y = Y0 + b
            self.routes.setdefault((XB, y), []).extend([self.tree.pe(XB, y).routes, self.bc.pe(XB, y).routes])
        sinks = {(XB, y) for y in self.pool.subs[0].yacc}       # the q0 rows (kv.qx and kv.done may share a color)
        for pe, rts in self.pool.routes().items():
            for col, rt in rts.items():
                if pe in sinks and col == self.c_o:              # ob into the band: on to the gate rows
                    rt = Route("EAST", ("SOUTH",))
                self.add(pe, col, rt)

    def role(self, b: int) -> dict:
        g, off = divmod(b, B.GROUP)
        kind, h = B.role_of(off)
        c = B.slice_of_group(g)
        slot = h if kind == B.KIND_Q else B.K_SLOT if kind == B.KIND_K else 6 * (c // 4) + h if kind == B.KIND_G else 0
        return dict(kind=kind, head=h, slot=slot, rope=(kind in (B.KIND_Q, B.KIND_K) and c in (0, 1)),
                    root=(self.Y0 + b == self.root), group=g, slice=c, offset=off,
                    up=kind in (B.KIND_Q, B.KIND_G))

    def lines(self, prog_dir: str, run: str = ".regions = 1, .region = 0") -> List[str]:
        """@set_tile_code + color configs of the band column rows Y0 .. Y0+111 and the pool (routes of the
        area merged); spare rows and fillers are the caller's (idle). run: the programs' run-control
        params (csl/lib/runctl.csl; a region passes its layout constants NR, R)."""
        XB = self.XB
        out = [f"  // ---------------- attention band: column x = {XB}, rows {self.Y0}..{self.Y0 + BAND_ROWS - 1}; "
               f"paged KV pool {self.pool.NP} pages x NR = {self.NR} ({self.kv}) east of it (gen/region_attn.py, "
               f"gen/kv_pool.py) ----------------"]
        tiles, routes = self.tile_map(prog_dir, run)
        for (x, y) in sorted(tiles, key=lambda p: (p[1], p[0])):
            out.append(tiles[(x, y)])
            if (x, y) in routes:
                out.extend(csl_color_configs(x, y, merge_routes(*routes[(x, y)])))
        self.covered = set(tiles)
        self.path_only = {pe: r for pe, r in routes.items() if pe not in tiles}
        self.merged = {pe: merge_routes(*r) for pe, r in routes.items()}     # every route of the band area
        return out

    def tile_map(self, prog_dir: str, run: str = ".regions = 1, .region = 0"):
        """({pe: @set_tile_code line} of the band column and the pool, {pe: [route dicts]} of every route)."""
        XB = self.XB
        dims = dict(STEPS=self.steps, N_BTS=B.N_BTS, RECW=B.RECW, INW=B.INW, NV=self.NV, NL=self.NL,
                    FP8KV=self.kv == "fp8")
        nrm = {"eps": f"@as(f32, {A.f32(B.EPS)!r})", "inv_hd": f"@as(f32, {1.0 / A.HD!r})",
               "magic": B.RSQRT_MAGIC, "newton": B.RSQRT_NEWTON}
        routes = {pe: list(r) for pe, r in self.routes.items()}
        tiles = {(x, y): line for x, y, line in self.pool.tiles(prog_dir, run)}
        own = gather_words(self.kv)
        for b in range(BAND_ROWS):
            y = self.Y0 + b
            r = self.role(b)
            if r["kind"] == B.KIND_G:
                ga = dict(c_in=0, c_out=0, first=True, stage=0, own=own[0], up=0)
            else:
                s = B.GATHER_OFFSETS.index(r["offset"])
                c_out = self.c_q if r["kind"] == B.KIND_V else self.c_ga[s % 2]
                ga = dict(c_in=self.c_ga[(s - 1) % 2] if s else 0, c_out=c_out, first=(r["offset"] == 0), stage=s,
                          own=own[s], up=sum(own[:s]))
            role = {k: r[k] for k in ("kind", "head", "slot", "rope", "root")}
            lk = dict(self.lk_res, c_down=self.c_down, c_up=self.c_up)
            tg = (dict(on=False, c=0, iq=0, ut=0, t=0) if self.tag_c is None else
                  dict(self.tg_res, on=True, c=self.tag_c) if r["root"] else dict(on=True, c=0, iq=0, ut=0, t=0))
            fields = [f".memcpy_params = memcpy.get_params({XB})", run, f".dims = {csl_struct(dims)}",
                      f".role = {csl_struct(role)}", f".nrm = {csl_struct(nrm)}", f".ex = {csl_struct(B.band_ex())}",
                      f".rc = {csl_struct(rope_struct())}", f".tree = {csl_struct(self.tree.pe(XB, y).cfg)}", f".tree_res = {csl_struct(self.tree_res)}",
                      f".bc_c = {self.bc.colors[0]}", f".bc_res = {csl_struct(self.bc_res)}",
                      f".ga = {csl_struct(ga)}", f".ga_res = {csl_struct(self.ga_res)}",
                      f".o_c = {self.c_o}", f".o_res = {csl_struct(self.o_res)}",
                      f".ld_c = {self.c_ld}", f".ld_res = {csl_struct(self.ld_res)}", f".lk = {csl_struct(lk)}",
                      f".tg = {csl_struct(tg)}"] + ([".DSR_DIET = true"] if self.dsr_diet else []) \
                + ([".BAND_DIET = true"] if self.band_diet and r["kind"] in (B.KIND_K, B.KIND_V) and self.kv == "fp8" else []) \
                + ([f".PG = {self.pg}"] if self.pg > 1 else []) + ([".DBG = true"] if self.dbg else [])
            tiles[(XB, y)] = f'  @set_tile_code({XB}, {y}, "{prog_dir}/region_band.csl", .{{ {", ".join(fields)} }});'
        return tiles, routes

    def path_routes(self, x: int, y: int) -> List[str]:
        """Color configs of a pass-through PE of the band area (corridors, rows of a sub-pool's gaps)."""
        return csl_color_configs(x, y, merge_routes(*self.path_only[(x, y)])) if (x, y) in self.path_only else []

    def spec(self) -> dict:
        return dict(XB=self.XB, Y0=self.Y0, R=self.R, NR=self.NR, T0=self.T0, steps=self.steps, NL=self.NL, kv=self.kv,
                    in_words=pkts_words(self.NL, self.steps), root=self.root, group_rows=GROUP_ROWS, band_rows=BAND_ROWS,
                    link=dict(c_down=self.c_down, c_up=self.c_up, words_down=LINK_WORDS_DOWN, words_up=LINK_WORDS_UP),
                    colors_band=self.reg.table(), pool=self.pool.spec(), verify=self.checks,
                    band_resources=self.bres.table(), tree_segment=self.tree.info.get("segment"), NV=self.NV,
                    tag_c=self.tag_c)


# ----------------------------------------------------------------------------
# The region's attention area (gen/mlp.py with 'a' layers)
# ----------------------------------------------------------------------------

def far_spec(bands: dict, region: int, origin: Tuple[int, int], groups: int = 4) -> dict:
    """The far sub-pools of region `region`'s KV groups from the floorplan's band data (gen/floorplan.py
    --bands-json, tools/data/v3p-*-bands.json): per group a SubPool spec in region coordinates (x0 sorted,
    k0 = the strip under the slot, parent 0 = the slot), the positions per page of a group with a band
    (nr_far) and the floorplan's reserved routes (name, colors, (x, y, w, h) in region coordinates). The
    input of AttnArea(far=...) / gen/mlp.py attn_far."""
    ox, oy = origin
    out = [[] for _ in range(groups)]
    for g in bands["groups"]:
        b = g.get("band")
        if not b or b["region"] != region:
            continue
        x0 = sorted(b["x0"])
        out[b["kv_group"]] = [dict(x0=[x - ox for x in x0], y0=b["y0"] - oy, Gy=b["Gy"], k0=x0.index(b["strip0"]), parent=0)]
    res = [(r["name"], [r["color"]], (r["rect"]["x"] - ox, r["rect"]["y"] - oy, r["rect"]["w"], r["rect"]["h"]))
           for r in bands.get("reserved_routes", ()) if r.get("color") is not None]
    return dict(bands=out, nr_far=bands.get("nr_far"), reserved=res, region=region, origin=list(origin))


def far_parts(plan, prog_dir: str = "../../../attn") -> dict:
    """For the wafer program (gen/wafer.py): the far sub-pools of a region plan with attn_far (gen/mlp.py):
    tiles {(x, y): line} and routes {(x, y): {color: Route}} of every PE outside the region rows (the bands and
    the corridors from the region edge; region coordinates: add the region's origin), and the attention area's
    region text (its slot PEs carry the corridor roles and the PageFill segments of their group's pool)."""
    area = plan.attn
    text = area.lines(prog_dir, prog_dir + "/idle.csl", plan.H + 1)
    tiles, routes = area.far_tiles()
    return dict(area_lines=text, tiles=tiles, routes=routes, capacity=area.capacity,
                pages=[ab.pool.NP for ab in area.groups], nr=[ab.pool.NR for ab in area.groups])


def _subpool(f) -> "KP.SubPool":
    """A SubPool, or one from its spec dict (x0, y0, Gy, k0, parent; yq / yacc / yred optional)."""
    if isinstance(f, KP.SubPool):
        return f
    return KP.SubPool(f["x0"], f["y0"], f["Gy"], f.get("yq"), f.get("yacc"), f.get("yred"), f.get("parent", 0),
                      f.get("k0", 0))


def n_fwd(b: int) -> int:
    """A sums the region row end of group row b (0 .. GROUP_ROWS-1) sends to its band PE per step."""
    return LINK_WORDS_DOWN if b < BAND_ROWS else 0


def n_up(b: int) -> int:
    """Words the band PE of group row b returns per step: [scale, 8 packed words] on q and gate rows."""
    return LINK_WORDS_UP if b < BAND_ROWS and B.role_of(b % B.GROUP)[0] in (B.KIND_Q, B.KIND_G) else 0


class AttnArea:
    """The attention area of a region: band column XA and, east of it, every KV group's paged KV pool
    (sub-pool 0: the group's R slot rows of the 9 columns beside the band; GROUP_ROWS region rows per group,
    first rows `ys`). All groups are the same AttnBand shifted in y (same colors, queues and parameters), so
    the layout emits group 0 once, in a loop per run of consecutive groups (with centre roots the head row
    splits the groups into two runs). The area is AREA_W columns wide; its PEs outside the band rows and the
    pools are idle fillers. steps per launch = attention layers per pass; NL = the region's attention layers
    (blocks per cache PE); NR positions per page; kv 'f16' (lossless) or 'fp8' (E8M0 per 32 dims)."""

    def __init__(self, XA: int, ys, R: int, NR: int, steps: int, NL: int, c_down: int, c_up: int,
                 reserved: tuple = (), kv: str = "fp8", far=None, RH: Optional[int] = None, far_reserved=(),
                 nr_far: Optional[int] = None, region_held=None, depth0="auto", tag_c: Optional[int] = None,
                 smx_pipe: bool = False, dsr_diet: bool = False, qkt: bool = False, band_diet: bool = False,
                 pg: int = 1):
        """far (optional): per KV group the far sub-pools (bands of the floorplan's strips: SubPool rectangles
        in region coordinates, nearest first, parent = the index in the group's pool, 0 = its slot; their
        root strip at x = XA + 1). Each group then has its own pool; the region text holds the slot side
        (tiles and corridor lanes inside the region rows), far_tiles() the rest for the wafer program.
        RH: the region's rows (the region colors are reserved there only); far_reserved: [(name, colors,
        Region)] routes other programs keep on band PEs (gen/floorplan reserved routes, region coordinates);
        nr_far: positions per page of a group with far sub-pools (docs/kv-pages.md §8; default NR);
        region_held: [(name, colors, Region)] the region's own colors where its routes cross the area (default:
        `reserved` + the links on every area PE of the region rows); tag_c: the position tag's color (streamed
        verify; gen/ptag.py routes it to every group's band tree root, `tag_roots`)."""
        R = GROUP_ROWS if R < BAND_ROWS else R          # older plans passed the grid rows (<= 24): all slot rows
        self.XA, self.ys, self.R, self.NR, self.steps, self.NL, self.kv = XA, list(ys), R, NR, steps, NL, kv
        self.far = None if far is None else [[_subpool(f) for f in fg] for fg in far]
        if self.far is None:
            self.band = AttnBand(XA, self.ys[0], R, NR, 0, steps, c_down, c_up, reserved=tuple(reserved), NL=NL, kv=kv,
                                 tag_c=tag_c, smx_pipe=smx_pipe, dsr_diet=dsr_diet, qkt=qkt, band_diet=band_diet,
                                 pg=pg)
            self.groups = None
        else:
            assert len(self.far) == len(self.ys), "far sub-pools for every KV group"
            assert RH is not None, "far sub-pools: the region's rows (RH)"
            area = KP.Scope("region", (Region(XA, 0, AREA_W, RH),))
            # build the groups whose bands lie nearest the region first: a farther band's corridor crosses them, so
            # it is planned around their colors (held on their bands) and their corridors (held on their rows)
            def dist(g):
                fg = self.far[g]
                return min((min(abs(f.y0 + f.Gy - 1), abs(f.y0 - (RH - 1))) for f in fg), default=0)
            built, taken, band_held = {}, [], {}          # taken: (rows, colors) of the corridors so far
            for g in sorted(range(len(self.ys)), key=dist):
                y, fg = self.ys[g], self.far[g]
                lo, hi = min([y] + [f.y0 for f in fg]), max([y + R] + [f.y0 + f.Gy for f in fg])
                held = ([(n, cs, rg if isinstance(rg, KP.Scope) else KP.Scope(n, (rg,))) for n, cs, rg in region_held]
                        if region_held is not None else [("region", tuple(reserved) + (c_down, c_up), area)])
                held += [(f"corridor.{k}", cs, KP.Scope(f"corridor.{k}", (Region(XA + 1, a, KP.WB, b - a),)))
                         for k, (a, b, cs) in enumerate(taken) if a < hi and lo < b]
                held += [(f"band.{h}", cs, sc) for h, (cs, sc) in band_held.items()]
                held += [(n, tuple(cs), KP.Scope(n, (rg,))) for n, cs, rg in far_reserved]
                nr = (nr_far or NR) if fg else NR
                ab = AttnBand(XA, y, R, nr, 0, steps, c_down, c_up, NL=NL, kv=kv, subs=fg, reserved_in=held,
                              depth0=depth0, tag_c=tag_c, smx_pipe=smx_pipe, dsr_diet=dsr_diet, qkt=qkt,
                              band_diet=band_diet, pg=pg)
                taken.append((lo, hi, [c for cd in ab.pool.corr.values() for c in (cd["c_out"], cd["c_in"])]))
                built[g] = ab
                if len(ab.pool.subs) > 1:                  # the colors its far sub-pools route, held on them
                    rects = tuple(r_ for sp in ab.pool.subs[1:] for r_ in sp.rects())
                    sc = KP.Scope(f"band.{g}", rects)
                    inside = lambda pe: any(r_.x0 <= pe[0] < r_.x0 + r_.width and r_.y0 <= pe[1] < r_.y0 + r_.height  # noqa: E731
                                            for r_ in rects)
                    band_held[g] = (tuple(sorted({c for pe, rt in ab.pool.routes().items() if inside(pe) for c in rt})), sc)
            self.groups = [built[g] for g in range(len(self.ys))]
            self.band = self.groups[0]
        self.pool = self.band.pool
        self.W = 1 + KP.WB
        assert self.W == AREA_W
        self.runs = []                               # (first row, groups) of consecutive groups
        for y in self.ys:
            if self.runs and y == self.runs[-1][0] + GROUP_ROWS * self.runs[-1][1]:
                self.runs[-1] = (self.runs[-1][0], self.runs[-1][1] + 1)
            else:
                self.runs.append((y, 1))
        self.routes: Dict[Tuple[int, int], Dict[int, Route]] = {}

    def stress(self):
        """Tests (gen/mlp.py --band-stress; docs/dataflow.md §11): run-time delay points in every group's band
        (region_band.csl DBG, the delays in fts) and pool PEs (cache_kv.csl / softmax_kv.csl DBG, in pkts)."""
        for ab in self.groups or [self.band]:
            ab.dbg = True
            ab.pool.dbg = True

    def lean_cache(self):
        """Every group's cache PEs without per-step timestamps (gen/mlp.py --lean-cache; cache_kv.csl STAMPS)."""
        for ab in self.groups or [self.band]:
            ab.pool.stamps = False

    @property
    def tag_roots(self) -> List[int]:
        """Rows of the band tree roots (one per KV group): where the position tag is received."""
        return [y + BAND_ROWS // 2 for y in self.ys]

    @property
    def capacity(self) -> int:
        """Positions per KV group (pages x positions per page; with far pools the smallest group's)."""
        return min(ab.pool.capacity for ab in self.groups) if self.groups else self.pool.capacity

    def group_band(self, gq: int) -> "AttnBand":
        """KV group gq's AttnBand (its pool: reduction orders, page map); without far pools every group's is
        the same (group 0's, shifted in y)."""
        return self.groups[gq] if self.groups else self.band

    # ---------------------------------------------------------------- host data layout (numpy)
    def cache_halves(self):
        """(x, page offsets) of the two cache-column rectangles of the pool's strip (left and right of the
        softmax column), relative to a group's first row; uploads / reads of `kv` skip the softmax PEs."""
        x0 = self.XA + 1
        return [(x0, list(range(0, KP.XS))), (x0 + KP.XS + 1, list(range(KP.XS + 1, KP.WB)))]

    def band_pkts(self, w1, inv):
        """Host words of the band PEs' `pkts` (csl/attn/region_band.csl): w1 (NL, 112, 32) f32 = 1 + w of
        the q/k rows per attention layer, inv (112, 16) the RoPE rows' inverse frequencies (model
        constants, the same for every layer); the step slots start empty. Returns (112, words) f32."""
        import numpy as np
        iw = pkts_words(self.NL, self.steps)
        pk = np.zeros((BAND_ROWS, iw["total"]), np.float32)
        pk[:, :32 * self.NL] = np.asarray(w1, np.float32).transpose(1, 0, 2).reshape(BAND_ROWS, -1)
        pk[:, iw["inv"]:iw["inv"] + 16] = inv
        return pk

    def cache_words(self, K, V, T, gq: int = 0):
        """`kv` of KV group gq's cache PEs, (pages, 8, NL * layer words / 2) u32 by page and slice (the slot's R
        pages first, page = its row), from K, V (NL, positions, 256) bf16 values with positions < T valid
        (ref/kv_pages.cache_words)."""
        from ref import kv_pages as RK
        pool = self.group_band(gq).pool
        w = RK.cache_words(K, V, T, pool.NP, pool.NR, self.kv, pool.col_dims, pool.pf.positions())
        return w.view("uint32")

    def page_xy(self, gq: int, b: int) -> Tuple[int, int]:
        """(x of the first PE, y) of page b of KV group gq's pool (region coordinates)."""
        pool = self.group_band(gq).pool
        i, k, r = pool.locate(b)
        sp = pool.subs[i]
        dy = self.ys[gq] - self.ys[0] if not self.groups else 0      # groups share group 0's pool when not far
        return sp.x0[k], sp.y0 + r + dy

    def far_rects(self, gq: int):
        """(x0 of a strip, y0, Gy, first page) of every strip of KV group gq's far sub-pools (region coordinates)."""
        if not self.groups:
            return []
        pool = self.groups[gq].pool
        return [(x0, sp.y0, sp.Gy, pool.base[i] + k * sp.Gy) for i, sp in enumerate(pool.subs) if i
                for k, x0 in enumerate(sp.x0)]

    def lines(self, prog_dir: str, idle_prog: str, RH: int) -> List[str]:
        """Every tile and band route of the area x = XA .. XA + W - 1 (rows 0 .. RH - 1)."""
        if self.groups:
            return self._lines_far(prog_dir, idle_prog, RH)
        import re
        ab, Y0 = self.band, self.ys[0]
        one = ab.lines(prog_dir, ".regions = NR, .region = R")      # the region's layout constants (gen/wafer.py)
        for y in range(Y0, Y0 + GROUP_ROWS):
            for x in range(self.XA, self.XA + self.W):
                if (x, y) not in ab.covered:
                    one.append(f'  @set_tile_code({x}, {y}, "{idle_prog}", .{{ .memcpy_params = memcpy.get_params({x}) }});')
                    one += ab.path_routes(x, y)
        self.routes = {(x, y - Y0 + yk): r for (x, y), r in ab.merged.items() for yk in self.ys}
        out = [f"  // ---------------- attention area: band column x = {self.XA}, KV pools x = {self.XA + 1}.."
               f"{self.XA + self.W - 1} ({self.pool.NP} pages x NR = {self.NR}, {self.kv}: {self.capacity} positions); "
               f"{len(self.ys)} KV group(s) of {GROUP_ROWS} rows from y = {Y0} (gen/region_attn.py) ----"]
        pat = re.compile(r"@(set_tile_code|set_color_config)\((\d+), (\d+),")
        for y_run, n in self.runs:
            d = y_run - Y0
            out.append(f"  for (@range(u16, {n})) |kg| {{   // KV groups from y = {y_run}")
            out += ["  " + pat.sub(lambda m: f"@{m.group(1)}({m.group(2)}, {int(m.group(3)) + d} + {GROUP_ROWS} * kg,", ln)
                    for ln in one]
            out.append("  }")
        rows = {yk + b for yk in self.ys for b in range(GROUP_ROWS)}
        for x in range(self.XA, self.XA + self.W):
            for y in range(RH):
                if y not in rows:
                    out.append(f'  @set_tile_code({x}, {y}, "{idle_prog}", .{{ .memcpy_params = memcpy.get_params({x}) }});')
        return out

    def _lines_far(self, prog_dir: str, idle_prog: str, RH: int) -> List[str]:
        """Far mode: every group's band, slot and corridor lanes with absolute rows (no group loop); PEs outside
        the region rows (the far sub-pools, the corridors beyond the region edge) go to far_tiles()."""
        run = ".regions = NR, .region = R"
        tiles: Dict[Tuple[int, int], str] = {}
        routes: Dict[Tuple[int, int], list] = {}
        for ab in self.groups:
            t, r = ab.tile_map(prog_dir, run)
            assert not set(t) & set(tiles), "KV groups' tiles overlap"
            tiles.update(t)
            for pe, rs in r.items():
                routes.setdefault(pe, []).extend(rs)
        merged = {pe: merge_routes(*rs) for pe, rs in routes.items()}        # raises on a color used twice
        self.routes = {pe: m for pe, m in merged.items() if 0 <= pe[1] < RH}
        self._far = ({pe: ln for pe, ln in tiles.items() if not 0 <= pe[1] < RH},
                     {pe: m for pe, m in merged.items() if not 0 <= pe[1] < RH})
        out = [f"  // ---------------- attention area: band column x = {self.XA}, KV pools x = {self.XA + 1}.."
               f"{self.XA + self.W - 1} and far sub-pools ({[ab.pool.NP for ab in self.groups]} pages x NR = {self.NR}, "
               f"{self.kv}: {self.capacity} positions); {len(self.ys)} KV groups (gen/region_attn.py) ----"]
        for y in range(RH):
            for x in range(self.XA, self.XA + self.W):
                pe = (x, y)
                out.append(tiles[pe] if pe in tiles else
                           f'  @set_tile_code({x}, {y}, "{idle_prog}", .{{ .memcpy_params = memcpy.get_params({x}) }});')
                if pe in merged:
                    out.extend(csl_color_configs(x, y, merged[pe]))
        stray = [pe for pe in tiles if 0 <= pe[1] < RH and not self.XA <= pe[0] < self.XA + self.W]
        assert not stray, f"far sub-pool PEs inside the region rows: {stray[:4]}"
        return out

    def far_tiles(self):
        """({pe: tile line}, {pe: routes}) of the far sub-pools and the corridors outside the region rows (region
        coordinates; gen/wafer.py places them). Filled by lines()."""
        return self._far

    def spec(self) -> dict:
        return dict(self.band.spec(), ys=self.ys, W=self.W, capacity=self.capacity, N_BTS=B.N_BTS, RECW=B.RECW,
                    INW=B.INW, N_TS=KP.N_TS, N_TSS=KP.N_TSS, NB=B.NB, NV=self.band.NV,
                    far=None if self.far is None else [[f.spec() for f in fg] for fg in self.far])


def main():
    ap = argparse.ArgumentParser(description="the attention area of one KV group: geometry, pool and colors (json)")
    ap.add_argument("--R", type=int, default=GROUP_ROWS)
    ap.add_argument("--NR", type=int, default=136)
    ap.add_argument("--NL", type=int, default=4)
    ap.add_argument("--kv", choices=KP.KV_FORMATS, default="fp8")
    a = ap.parse_args()
    reg0 = ColorRegistry()
    (c_down, c_up) = reg0.alloc("L.link", 2)
    ar = AttnArea(1, [0], a.R, a.NR, a.NL, a.NL, c_down, c_up, kv=a.kv)
    sp = ar.spec()
    print(json.dumps(dict(capacity=ar.capacity, pages=ar.pool.NP, colors_band=sp["colors_band"],
                          colors_pool=sp["pool"]["colors"], verify_ok=bool(sp["verify"])), default=list))


if __name__ == "__main__":
    main()
