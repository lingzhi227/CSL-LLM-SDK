#!/usr/bin/env python3
"""Several regions in one program: NR copies of a region layout (gen/mlp.py) on one wafer.

A region layout is position-independent: everything it places goes through
@set_tile_code(x, y, ...), @set_color_config(x, y, ...) and memcpy.get_params(x) with region
coordinates. `place` wraps the region's layout body in a loop over the regions and offsets those
coordinates by the region's origin (OX[RG], OY[RG]); the loop variable RG is the region index
(it replaces the region layout's `const RG: u16 = 0;`). PEs outside the regions are idle.

Arrangement: `cols` x `rows` regions with GAP idle columns / rows between them, in a snake:
region k in row k // cols, left to right in even rows and right to left in odd rows (2 x 2:
0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left), so consecutive regions share an edge.
Region order is the order of the layers (region k holds layers 16k .. 16k+15 in the engine).

Two run-control modes (csl/lib/runctl.csl launch turns, the region layout's NR / R):
  host-mediated (default; docs/host.md test configuration v0): no route crosses a region
    boundary; the host moves h between the regions and launches f_run once per region and
    pass, regions 0, 1, .., NR-1 in turn (NR = regions, R = RG: each launch gated to its region).
  --handoff (docs/region-handoff.md): region r's heads hand h to region r + 1's heads over the fabric
    (gen/handoff.py plans the lanes and routes, and replaces the region layout's ho_role stub);
    one f_run drives a pass through all regions (NR = 1, R = 0 on every PE: every launch is
    every PE's); the host writes h into region 0's heads and reads it from the last region's.
    --lanes K: lanes per run of heads of a horizontal hand-off (default 3); --ring (test only):
    the last region also hands h back to region 0, whose heads time the whole wafer pass.

  --floorplan NAME (gen/floorplan.py; 2 x 2 only): the regions at that floorplan's origins instead of the
    GAP = 1 snake, idle PEs on every other PE of its extent (strips, reserved rectangles), and the floorplan
    with its KV pool summary in plan.json (`wafer.floorplan`); a production placement (v3p-final, v3p-today,
    v3p-today-b: docs/context-max.md §11) lays out v3 and adds its rectangles and bands to plan.json
    (`wafer.floorplan.placement`; the components are placed by their own generators). v3 is the context-max floorplan of
    docs/context-max.md: the spare rows as strips of 20 / 40 / 20 rows around the region rows.
  --head DIR (with --handoff; docs/lmhead.md §7): the vocabulary head (final norm + lm_head + argmax, a
    gen/lmhead.py build: its spec.json) east of the regions at (regions' width, --head-y); the last region
    hands h to its heads over the fabric (gen/handoff.py HeadTarget lanes, --head-lanes units of lcm(16, K)
    values each; travel on rows near region 3's head row, then on the rows no region occupies), and one
    f_run then gives one token, at the head's corner (the host reads 1 word). Works with the snake and
    with --floorplan (the floorplans reserve the head's rectangle at (697, 0)).
  --embed DIR (with --head; the closed token loop, docs/lmhead.md §7): the on-wafer embedding table (a
    gen/embed.py build: its spec.json geometry) at (0, --embed-y; default the row below the regions); its
    lane tops feed region 0's heads over straight lanes (gen/handoff.py EmbedSource: each on the first
    color free on its column; the table sends each slice on its lane's color). The snake then runs by
    columns from the bottom-left region (region 0 just north of the table, so the lanes cross only its
    south half) to the region next to the head (whose lanes to the head cross no other region): with 2 x 2,
    0 -> 1 north, 1 -> 2 east, 2 -> 3 south. The head's corner sends every next input token (the prompt's, then its own)
    to the table's entry on --embed-tok (TOK, reserved in the head). The host then writes the prompt
    into the corner once and launches one f_run per position; the tokens come back in the corner's log.

  Memcpy-free region plans (gen/mlp.py --mcfree, docs/context-max.md §6.4): the region text goes through
    gen/mcfree.wafer_region_text (the heads' streaming memcpy params at the program size, no region idle
    column, the cells' load origin row per region); without --head one idle memcpy column is added east (the
    east-most PE of every row must keep memcpy), and --compile passes the streaming color to cslc.

    python3 gen/mlp.py --W 16 --H 34 --gdn gmgm --out debug/w/region          # one region
    python3 gen/wafer.py --region debug/w/region --cols 2 --rows 1 --out debug/w/wafer --compile [--handoff]
    python3 gen/lmhead.py --C 7 --K 40 --D 256 --R 6 --M 32 --V 180 --out debug/w/head
    python3 gen/wafer.py --region debug/w/region --cols 2 --rows 1 --out debug/w/whead --handoff --head debug/w/head
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GAP = 1                     # idle columns / rows between regions

_PLACE = re.compile(r"@(set_tile_code|set_color_config)\(")
_MEMCPY = "memcpy.get_params("


def _split_args(s: str, start: int, nargs: int) -> Tuple[List[str], int]:
    """The first `nargs` top-level comma-separated arguments of a call whose '(' ends at `start`;
    returns them and the index after the last one's comma (or the closing parenthesis)."""
    args, depth, cur, i = [], 0, start, start
    while len(args) < nargs:
        ch = s[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                args.append(s[cur:i])
                return args, i
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(s[cur:i])
            cur = i + 1
        i += 1
    return args, cur


def offset_coordinates(body: str, ox: str = "ox", oy: str = "oy") -> str:
    """x, y of every placement statement -> ox + (x), oy + (y); memcpy.get_params(x) -> (ox + (x))."""
    out, i = [], 0
    while True:
        m = _PLACE.search(body, i)
        k = body.find(_MEMCPY, i)
        if m is None and k < 0:
            out.append(body[i:])
            return "".join(out)
        if m is not None and (k < 0 or m.start() < k):
            (x, y), j = _split_args(body, m.end(), 2)
            out.append(body[i:m.end()] + f"{ox} + ({x.strip()}), {oy} + ({y.strip()}),")
            i = j
        else:
            (x,), j = _split_args(body, k + len(_MEMCPY), 1)
            out.append(body[i:k + len(_MEMCPY)] + f"{ox} + ({x.strip()})")
            i = j


def snake(cols: int, rows: int, RW: int, RH: int, by_cols: bool = False) -> Tuple[List[int], List[int]]:
    """Region origins in layer order: rows top to bottom, alternating direction; by_cols: columns west
    to east, the first bottom to top, alternating direction."""
    OX, OY = [], []
    for k in range(cols * rows):
        if by_cols:
            c, r = divmod(k, rows)
            r = rows - 1 - r if c % 2 == 0 else r
        else:
            r, c = divmod(k, cols)
            c = c if r % 2 == 0 else cols - 1 - c
        OX.append(c * (RW + GAP))
        OY.append(r * (RH + GAP))
    return OX, OY


# Lines of the region layout (gen/mlp.py emit_layout) that `place` rewrites
REGION_NR = "const NR: u16 = 1;      // launch turns of csl/lib/runctl.csl (gen/wafer.py sets them)\n"
REGION_R = "const R: u16 = 0;       // this PE's launch turn\n"
REGION_RG = "const RG: u16 = 0;      // region index (gen/wafer.py: the region loop variable)\n"
from gen.mlp import HO_ROLE_STUB  # noqa: E402
REGION_HO = HO_ROLE_STUB + "\n"


def place(region_text: str, RW: int, RH: int, cols: int, rows: int, idle_prog: str,
          handoff: Optional[Tuple[str, str, str]] = None, fp=None, head: Optional[dict] = None,
          embed: Optional[dict] = None, east_pad: int = 0) -> Tuple[str, dict]:
    """The wafer layout for cols x rows copies of a region layout of RW x RH PEs. `handoff`:
    (ho_role function, top-level route arrays, route loops) from gen/handoff.py, or None for the
    host-mediated mode. `fp`: a gen/floorplan.Floorplan (origins, extent), or None for the snake.
    `head`: the vocabulary head (gen/lmhead.emit_parts: decls, body; origin HX, HY; size W, H; exports),
    placed east of the regions; the rectangle grows to hold it. `embed`: the embedding table (gen/embed.py
    emit_parts: decls, body; origin EX, EY; size W, H; exports), likewise. `east_pad`: idle columns east of
    everything (memcpy-free cells: the east-most PE of every row must keep memcpy, gen/mcfree.py)."""
    NR = cols * rows
    if fp is None:
        FW, FH = cols * RW + (cols - 1) * GAP, rows * RH + (rows - 1) * GAP
        OX, OY = snake(cols, rows, RW, RH, by_cols=embed is not None)   # the closed loop: by columns (main)
    else:
        FW, FH = fp.extent
        OX, OY = [x for x, _ in fp.origins], [y for _, y in fp.origins]
    RFW, RFH = FW, FH                               # the regions' extent (without the head)
    if head is not None:
        assert head["HX"] >= RFW, "the head goes east of the regions"
        FW, FH = max(FW, head["HX"] + head["W"]), max(FH, head["HY"] + head["H"])
    if embed is not None:
        FW, FH = max(FW, embed["EX"] + embed["W"]), max(FH, embed["EY"] + embed["H"])
    FW += east_pad
    t = region_text
    if handoff:     # every launch is every PE's (NR = 1, R = 0 stay); the plan's head roles
        reps = ((REGION_RG, ""), (REGION_HO, handoff[0] + handoff[1]))
    else:           # launch k belongs to region k mod NR
        reps = ((REGION_NR, f"const NR: u16 = {NR};      // launch turns: one per region (csl/lib/runctl.csl)\n"),
                (REGION_R, ""), (REGION_RG, ""))
    for a, b in reps + ((".width = RW, .height = H + 1 }", ".width = FW, .height = FH }"),):
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    hdr, rest = t.split("layout {\n", 1)
    rect = "  @set_rectangle(RW, H + 1);\n"
    assert rest.startswith(rect), "region layout must start with its rectangle"
    body, tail = rest[len(rect):].split("  @export_name(", 1)
    consts = "\n".join([
        f"// ---- wafer (gen/wafer.py): {cols} x {rows} regions of {RW} x {RH} (snake), {GAP} idle PE(s) between;"
        f" {'on-fabric hand-off' if handoff else 'host-mediated hand-off'} ----",
        f"const NRG: u16 = {NR};   // regions",
        f"const FW: u16 = {FW};     // program rectangle",
        f"const FH: u16 = {FH};",
        f"const OX = [{NR}]u16 {{ {', '.join(map(str, OX))} }};   // region origins, layer order",
        f"const OY = [{NR}]u16 {{ {', '.join(map(str, OY))} }};",
        ""])
    if head is not None:
        consts += "\n" + head["decls"] + f"const LM_OX: u16 = {head['HX']};   // the vocabulary head's origin\n" \
            + f"const LM_OY: u16 = {head['HY']};\n\n"
    if embed is not None:
        consts += "\n" + embed["decls"] + f"const EM_OX: u16 = {embed['EX']};   // the embedding table's origin\n" \
            + f"const EM_OY: u16 = {embed['EY']};\n\n"
    hdr = hdr.replace("const memcpy = @import_module", consts + "const memcpy = @import_module", 1)
    gaps = []
    if embed is not None:                           # every PE outside the regions, the head and the table
        from gen.floorplan import Rect, free_rects
        occ = [Rect(f"region {k}", x, y, RW, RH) for k, (x, y) in enumerate(zip(OX, OY))]
        occ += [Rect("embed", embed["EX"], embed["EY"], embed["W"], embed["H"])]
        if head is not None:
            occ.append(Rect("lm_head", head["HX"], head["HY"], head["W"], head["H"]))
        gaps = [(g.x, g.y, g.w, g.h) for g in free_rects(FW, FH, occ)]
    elif fp is not None:                            # every PE of the rectangle outside the regions (and the head)
        from gen.floorplan import Rect
        occ = [Rect("lm_head", head["HX"], head["HY"], head["W"], head["H"])] if head is not None else []
        gaps = [(g.x, g.y, g.w, g.h) for g in fp.free_rects(FW, FH, occ)]
    snake_gaps = fp is None and embed is None
    if east_pad and snake_gaps:                     # (free_rects cover it otherwise)
        gaps.append((FW - east_pad, 0, east_pad, FH))
    for c in range(cols - 1 if snake_gaps else 0):  # idle columns between regions (the regions' height)
        gaps.append((OX[c] + RW, 0, GAP, RFH))
    for r in range(rows - 1 if snake_gaps else 0):  # idle rows between regions (between the columns)
        for c in range(cols):
            gaps.append((OX[c], OY[r * cols] + RH, RW, GAP))
    if head is not None and snake_gaps:             # around the head: below the regions, beside it
        HX, HY, HWd, HHt = head["HX"], head["HY"], head["W"], head["H"]
        for g_ in ((0, RFH, RFW, FH - RFH), (RFW, 0, HX - RFW, FH), (HX, 0, HWd, HY), (HX, HY + HHt, HWd, FH - HY - HHt)):
            if g_[2] > 0 and g_[3] > 0:
                gaps.append(g_)
    idle = [f"  for (@range(u16, {w})) |gx| {{ for (@range(u16, {h})) |gy| {{ "
            f'@set_tile_code({x0} + gx, {y0} + gy, "{idle_prog}", .{{ .memcpy_params = memcpy.get_params({x0} + gx) }}); }} }}'
            for x0, y0, w, h in gaps]
    head_body, head_exports = "", ""
    if head is not None:
        head_body = ("  // ---------------- vocabulary head (gen/lmhead.py) at (LM_OX, LM_OY) ----------------\n"
                     + offset_coordinates(head["body"], "LM_OX", "LM_OY"))
    if embed is not None:
        head_body += ("  // ---------------- token embedding (gen/embed.py) at (EM_OX, EM_OY) ----------------\n"
                      + offset_coordinates(embed["body"], "EM_OX", "EM_OY"))
    names = set(re.findall(r'@export_name\("(\w+)"', "  @export_name(" + tail))
    for part in (head, embed):                      # host symbols the region programs do not export
        for ln in (part or {}).get("exports", ()):
            nm = re.search(r'@export_name\("(\w+)"', ln).group(1)
            if nm not in names:
                names.add(nm)
                head_exports += ln + "\n"
    text = (hdr + "layout {\n  @set_rectangle(FW, FH);\n"
            + "  for (@range(u16, NRG)) |RG| {\n" + ("" if handoff else "  const R: u16 = RG;\n")
            + "  const ox = OX[RG];\n  const oy = OY[RG];\n"
            + offset_coordinates(body) + "  }\n"
            + "  // ---------------- idle PEs between the regions ----------------\n"
            + "\n".join(idle) + ("\n" if idle else "")
            + head_body                                  # tile code first: hand-off routes reach the head
            + ("  // ---------------- hand-off routes (gen/handoff.py) ----------------\n" + handoff[2]
               if handoff else "")
            + "\n" + head_exports + "  @export_name(" + tail)
    return text, dict(NR=NR, cols=cols, rows=rows, GAP=GAP, FW=FW, FH=FH, OX=OX, OY=OY, RW=RW, RH=RH,
                      RFW=RFW, RFH=RFH, order="snake", handoff=bool(handoff),
                      floorplan=fp.name if fp is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True, help="dir of a gen/mlp.py region (layout.csl + plan.json)")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--handoff", action="store_true", help="on-fabric hand-off of h (gen/handoff.py)")
    ap.add_argument("--lanes", type=int, default=3, help="hand-off lanes per run of heads (gen/handoff.py)")
    ap.add_argument("--ring", action="store_true",
                    help="test: the last region also hands h back to region 0 (same-PE hand-off timing)")
    ap.add_argument("--floorplan", help="gen/floorplan.py floorplan (2 x 2): region origins, strips, KV pools")
    ap.add_argument("--head", help="vocabulary head: a gen/lmhead.py build dir (spec.json); needs --handoff")
    ap.add_argument("--head-y", type=int, default=0, help="row of the head's origin (its x is the regions' width)")
    ap.add_argument("--head-lanes", type=int, default=1,
                    help="head hand-off lane length in units of lcm(16, K) values of h (gen/handoff.HeadTarget)")
    ap.add_argument("--embed", help="the closed token loop: a gen/embed.py build dir (spec.json); needs --head")
    ap.add_argument("--embed-y", type=int, help="row of the table's origin (default: the row below the regions)")
    ap.add_argument("--embed-tok", type=int, default=0, help="the token's color (reserved in the head)")
    ap.add_argument("--loop-ring", default="2048,2048",
                    help="the corner's prompt ring and log ring, in passes (tests: small, to wrap them)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fabric", help='fabric dims for --compile, e.g. "762,1172" (CS-3)')
    ap.add_argument("--sdk", default=str(Path.home() / "cerebras/sdk/2.10.1"))
    a = ap.parse_args()
    src, out = Path(a.region).resolve(), Path(a.out).resolve()
    from gen.mlp import plan_from_json
    plan = json.loads((src / "plan.json").read_text())
    rp = plan_from_json(plan)
    RW, RH = rp.RW, rp.H + 1
    text = (src / "layout.csl").read_text()
    if rp.mcfree:     # memcpy-free cells: the region text in place()'s form (gen/mcfree.wafer_region_text)
        from gen import mcfree as MCF
        text = MCF.wafer_region_text(text)
    # program paths are relative to the layout's directory
    rel_src = os.path.relpath(ROOT / "csl" / "mlp", src)
    rel_out = os.path.relpath(ROOT / "csl" / "mlp", out)
    text = text.replace(f'"{rel_src}/', f'"{rel_out}/')
    # the closed loop: the table sits below the regions, so the snake runs by columns from the bottom-left
    # region (region 0, just north of the table: its lanes cross only region 0's south half) and ends next to
    # the head (the last region's lanes to the head cross no other region)
    by_cols = a.embed is not None
    fp, origins = None, list(zip(*snake(a.cols, a.rows, RW, RH, by_cols)))
    if a.floorplan:
        from gen import floorplan as FPL
        assert (a.cols, a.rows) == (2, 2), "the floorplans place 2 x 2 regions"
        placement = None
        if a.floorplan.startswith("v3p"):          # a production placement: its floorplan (v3's origins) + rectangles
            placement = FPL.get_placement(a.floorplan, src / "plan.json")
            fp = placement.fp
        else:
            fp = FPL.get(a.floorplan, src / "plan.json")
        assert (fp.geom.RW, fp.geom.RH) == (RW, RH), f"floorplan {fp.name} is for {fp.geom.RW} x {fp.geom.RH} regions"
        origins = list(fp.origins)
    ho, ho_info, head, head_info, embed, embed_info = None, None, None, None, None, None
    if a.embed:
        assert a.head and fp is None, "--embed needs --head (the token comes from the head; as-built snake only)"
    if a.head:
        assert a.handoff, "--head needs --handoff (the last region hands h to the head)"
        from gen import lmhead as LM
        hspec = json.loads((Path(a.head).resolve() / "spec.json").read_text())
        # the closed loop's token leaves the corner on --embed-tok: the head must not use that color
        hplan = LM.plan(LM.geometry_of(hspec), reserve=(a.embed_tok,)) if a.embed else LM.plan_from_spec(hspec)
        RFW = fp.extent[0] if fp is not None else a.cols * RW + (a.cols - 1) * GAP
        HX, HY = RFW, a.head_y
        FH = max(fp.extent[1] if fp is not None else a.rows * RH + (a.rows - 1) * GAP, HY + hplan.g.H)
        head_info = dict(origin=[HX, HY], spec=hspec, build=os.path.relpath(Path(a.head).resolve(), ROOT),
                         corner=[HX + hplan.g.XR, HY + hplan.g.YH])
    if a.handoff:
        from gen.handoff import HeadTarget, plan_handoff, plan_json, role_function, route_text
        target = None
        if a.head:                                  # travel rows after those near region 3's head row: every
            free_rows = [y for y in range(FH) if not any(oy <= y < oy + RH for _, oy in origins)]  # free row
            target = HeadTarget((HX, HY), hplan.g, {(x, y, c) for x, y, c, _, _ in LM.applied_routes(hplan)},
                                lane_units=a.head_lanes, extra_rows=free_rows)
        esrc = None
        if a.embed:                                 # the table, re-planned with the loop's two colors
            from gen import embed as EMB
            from gen.handoff import EmbedSource
            gj = json.loads((Path(a.embed).resolve() / "spec.json").read_text())["geometry"]
            eg = EMB.Geometry(**{k: (tuple(tuple(v) if isinstance(v, list) else v for v in val)
                                     if isinstance(val, list) else val) for k, val in gj.items()})
            EY = a.embed_y if a.embed_y is not None else (a.rows * RH + (a.rows - 1) * GAP)
            eplans = {}

            def table(lane_of):                     # the table with the lanes' colors -> its routes
                ep = EMB.plan(eg, tok=a.embed_tok, lane_of=lane_of)
                eplans[tuple(lane_of)] = ep
                return {(x, y - 1, c) for (x, y), by_c in ep.routes.items() if y >= 1 for c in by_c}
            esrc = EmbedSource((0, EY), (eg.W, eg.HT), a.embed_tok, (HX + hplan.g.XR, HY + hplan.g.YH),
                               [(x, 0) for x in eg.HX], (eg.XTOK, 0), table)
        hp = plan_handoff(rp, origins, lanes_per_half=a.lanes, ring=a.ring, head=target, embed=esrc)
        ho = (role_function(hp, a.cols * a.rows, rp.RX),) + route_text(hp)
        ho_info = plan_json(hp, rp, a.cols * a.rows, hplan.g if a.head else None)
        if a.head:
            ring = tuple(int(v) for v in a.loop_ring.split(","))
            decls, body = LM.emit_parts(hplan, os.path.relpath(ROOT / "csl" / "lmhead", out), hp.head_roles,
                                        loop_tok=a.embed_tok if a.embed else None, loop_ring=ring)
            head = dict(decls=decls, body=body, HX=HX, HY=HY, W=hplan.g.W, H=hplan.g.H, exports=LM.exports())
            if a.embed:
                head_info["spec"] = LM.spec_of(hplan)            # the head as planned here (reserve)
                head_info["loop"] = dict(prompt_max=ring[0], maxp=ring[1], eos_max=LM.LOOP_EOS_MAX)
        if a.embed:
            ep = eplans[tuple(hp.embed["lane_of"])]
            edecls, ebody = EMB.emit_parts(ep, os.path.relpath(ROOT / "csl" / "embed", out))
            embed = dict(decls=edecls, body=ebody, EX=0, EY=EY, W=eg.W, H=eg.HT, exports=EMB.EXPORTS)
            embed_info = dict(origin=[0, EY], spec=EMB.spec_of(ep), build=os.path.relpath(Path(a.embed).resolve(), ROOT),
                              **hp.embed)
    wafer_text, info = place(text, RW, RH, a.cols, a.rows, f"{rel_out}/idle.csl", ho, fp, head, embed,
                             east_pad=int(rp.mcfree and head is None))   # the head is memcpy, east of every row
    if ho_info:
        info["handoff"] = ho_info
    if head_info:
        info["head"] = head_info
    if embed_info:
        info["embed"] = embed_info
    if fp is not None:
        info["floorplan"] = FPL.summary(fp, FPL.DEFAULT_NR, FPL.DEFAULT_NR_MTP)
        if placement is not None:                   # the components' rectangles and the bands, for the integration
            info["floorplan"]["placement"] = placement.summary()
    out.mkdir(parents=True, exist_ok=True)
    (out / "layout.csl").write_text(wafer_text)
    (out / "plan.json").write_text(json.dumps(dict(plan, wafer=info), indent=1) + "\n")
    res = dict(layout=str((out / "layout.csl").relative_to(ROOT)),
               **{k: v for k, v in info.items() if k not in ("handoff", "floorplan", "head", "embed")})
    if embed_info:
        res["embed"] = {k: v for k, v in embed_info.items() if k not in ("spec",)}
    if head_info:
        res["head"] = dict(origin=head_info["origin"], corner=head_info["corner"])
    if fp is not None:
        res["floorplan"] = {k: info["floorplan"][k] for k in ("name", "extent", "nr", "max_hops", "context")}
    if ho_info:
        res["handoff"] = {k: v for k, v in ho_info.items() if k != "counts"}
    if a.compile:
        fabric = a.fabric or f"{info['FW'] + 7},{info['FH'] + 2}"      # the program plus memcpy's border
        cmd = [str(Path(a.sdk) / "cslc"), str((out / "layout.csl").relative_to(ROOT)), "--arch=wse3",
               f"--fabric-dims={fabric}", "--fabric-offsets=4,1",
               "--memcpy", "--channels=1", "-o", str((out / "out").relative_to(ROOT))]
        from gen.mlp import cslc_params
        cmd += cslc_params(rp)                      # memcpy-free cells: the heads' streaming H2D color
        t = time.time()
        with open(out / "compile.log", "w") as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        res.update(compiled=rc == 0, compile_s=round(time.time() - t, 1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res.get("compiled", True) else 1)


if __name__ == "__main__":
    main()
