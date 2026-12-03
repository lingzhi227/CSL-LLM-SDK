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
  --pipeline (with --embed; docs/pipeline.md): region pipelining of the prompt. The corner sends prompt ids
    without waiting for the last pass's token, up to a run-time window W of passes in flight (wt's word 5;
    W = 1 is the unpipelined protocol on the same program), and only once region 0 has taken the last token's
    row: one region-0 head sends a credit word per pass to the corner (gen/handoff.py plans its route; the
    head's hand-off role and the corner get the credit's color). plan.json wafer.head.loop gets pipeline =
    true and the default window, wafer.handoff.credit the route. Off, the layout is unchanged.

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
from collections import defaultdict
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from gen.mlp import HO_ROLE_FIELDS as HO_ROLE_STRUCT_FIELDS, HO_ROLE_STUB  # noqa: E402
REGION_HO = HO_ROLE_STUB + "\n"


def place(region_text: str, RW: int, RH: int, cols: int, rows: int, idle_prog: str,
          handoff: Optional[Tuple[str, str, str]] = None, fp=None, head: Optional[dict] = None,
          embed: Optional[dict] = None, east_pad: int = 0, holders: Optional[Dict[Tuple[int, int], int]] = None,
          holder_prog: str = "", far: Optional[dict] = None, holder_nrt: int = 0,
          teardown: Optional[Dict[Tuple[int, int], int]] = None, mtp: Optional[dict] = None) -> Tuple[str, dict]:
    """The wafer layout for cols x rows copies of a region layout of RW x RH PEs. `handoff`:
    (ho_role function, top-level route arrays, route loops) from gen/handoff.py, or None for the
    host-mediated mode. `fp`: a gen/floorplan.Floorplan (origins, extent), or None for the snake.
    `head`: the vocabulary head (gen/lmhead.emit_parts: decls, body; origin HX, HY; size W, H; exports),
    placed east of the regions; the rectangle grows to hold it. `embed`: the embedding table (gen/embed.py
    emit_parts: decls, body; origin EX, EY; size W, H; exports), likewise. `east_pad`: idle columns east of
    everything (memcpy-free cells: the east-most PE of every row must keep memcpy, gen/mcfree.py).
    `holders`: {PE: tab words} of the idle PEs that hold embedding records (holder_prog, csl/mlp/idle_holder.csl;
    gen/wafer.py --embed-cells; holder_nrt: their route-table words, gen/mlp.EMBED_NRT); the idle fill leaves
    them out. `teardown`: {PE: color mask} the colors held in teardown at the PEs whose embedding routes come
    from their tabs (held_colors; gen/embed_cells.teardown_lines). `far` (far_regions): every region's own
    attention area text (placed after the region loop at its origin) and the far sub-pools' tiles and routes
    (wafer coordinates); the idle fill leaves their PEs out. `mtp`: the MTP region (gen/mtp.emit_parts: decls, body;
    origin MX, MY; size W, H; exports) and the e lane's relay tile if any (relay_pe, relay line); the rectangle grows
    to hold it, and the idle fill leaves them out."""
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
    if mtp is not None:
        FW, FH = max(FW, mtp["MX"] + mtp["W"]), max(FH, mtp["MY"] + mtp["H"])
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
    if mtp is not None:
        consts += "\n" + mtp["decls"] + f"const MT_OX: u16 = {mtp['MX']};   // the MTP region's origin\n" \
            + f"const MT_OY: u16 = {mtp['MY']};\n\n"
    if far:
        consts += "\n" + "\n".join(far["decls"]) + "\n"
    hdr = hdr.replace("const memcpy = @import_module", consts + "const memcpy = @import_module", 1)
    gaps = []
    mtp_rects = []                                  # the MTP region and the e relay: not idle
    if mtp is not None:
        from gen.floorplan import Rect
        mtp_rects = [Rect("mtp", mtp["MX"], mtp["MY"], mtp["W"], mtp["H"])] + \
            ([Rect("e relay", *mtp["relay_pe"], 1, 1)] if mtp["relay_pe"] else [])
        assert fp is not None or embed is not None, "the MTP region: a placement or the closed loop's snake"
    if embed is not None:                           # every PE outside the regions, the head and the table
        from gen.floorplan import Rect, free_rects
        occ = [Rect(f"region {k}", x, y, RW, RH) for k, (x, y) in enumerate(zip(OX, OY))]
        occ += [Rect("embed", embed["EX"], embed["EY"], embed["W"], embed["H"])]
        if head is not None:
            occ.append(Rect("lm_head", head["HX"], head["HY"], head["W"], head["H"]))
        occ += mtp_rects
        gaps = [(g.x, g.y, g.w, g.h) for g in free_rects(FW, FH, occ)]
    elif fp is not None:                            # every PE of the rectangle outside the regions (and the head)
        from gen.floorplan import Rect
        occ = [Rect("lm_head", head["HX"], head["HY"], head["W"], head["H"])] if head is not None else []
        occ += mtp_rects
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
    far_pes = set(far["tiles"]) if far else set()
    if holders or far_pes:                          # the gaps' PEs as holders, far sub-pools or idle, in runs
        holders = holders or {}
        from gen.embed import _run_loops
        groups: Dict[object, List[Tuple[int, int]]] = defaultdict(list)
        for x0, y0, w, h in gaps:
            for q in ((x0 + i, y0 + j) for i in range(w) for j in range(h)):
                if q in far_pes:
                    continue
                groups[("holder", holders[q]) if q in holders else ("idle",)].append(q)
        stray = far_pes - {(x0 + i, y0 + j) for x0, y0, w, h in gaps for i in range(w) for j in range(h)}
        assert not stray, f"{len(stray)} far sub-pool PEs outside the idle area, e.g. {sorted(stray)[:3]}"
        assert not far_pes & set(holders), "a far sub-pool PE is also a holder"
        missing = set(holders) - {q for pes in groups.values() for q in pes}
        assert not missing, f"{len(missing)} whole-PE holders outside the idle area, e.g. {sorted(missing)[:3]}"

        def tile(key, xy):
            mp = f"memcpy.get_params({xy.split(',')[0].strip()})"
            if key[0] == "holder":
                return (f'@set_tile_code({xy}, "{holder_prog}", .{{ .memcpy_params = {mp}, .NTAB = {key[1]}, '
                        f'.NRT = {holder_nrt}, .res = RES_EMB_IDLE }});')
            return f'@set_tile_code({xy}, "{idle_prog}", .{{ .memcpy_params = {mp} }});'
        tdecl, idle = _run_loops("WH", groups, tile)
        hdr = hdr.replace("const memcpy = @import_module", "\n".join(tdecl) + "\n" + "const memcpy = @import_module", 1)
    td_lines = []
    if teardown:                                    # the run-time routes' colors, held until the PEs set them
        from gen.embed_cells import teardown_lines
        tdecl, td_lines = teardown_lines(teardown, "TD")
        hdr = hdr.replace("const memcpy = @import_module", "\n".join(tdecl) + "\n" + "const memcpy = @import_module", 1)
        td_lines = ["  // ---------------- embedding: colors held in teardown until the PE sets its routes from its tab ----"] + td_lines
    head_body, head_exports = "", ""
    if head is not None:
        head_body = ("  // ---------------- vocabulary head (gen/lmhead.py) at (LM_OX, LM_OY) ----------------\n"
                     + offset_coordinates(head["body"], "LM_OX", "LM_OY"))
    if embed is not None:
        head_body += ("  // ---------------- token embedding (gen/embed.py) at (EM_OX, EM_OY) ----------------\n"
                      + offset_coordinates(embed["body"], "EM_OX", "EM_OY"))
    if mtp is not None:
        head_body += ("  // ---------------- MTP draft layer (gen/mtp.py) at (MT_OX, MT_OY) ----------------\n"
                      + offset_coordinates(mtp["body"], "MT_OX", "MT_OY")
                      + ("  // ---------------- the e lane's relay (csl/mlp/relay.csl) ----------------\n"
                         + mtp["relay"] + "\n" if mtp["relay"] else ""))
    names = set(re.findall(r'@export_name\("(\w+)"', "  @export_name(" + tail))
    for part in (head, embed, mtp):                 # host symbols the region programs do not export
        for ln in (part or {}).get("exports", ()):
            nm = re.search(r'@export_name\("(\w+)"', ln).group(1)
            if nm not in names:
                names.add(nm)
                head_exports += ln + "\n"
    text = (hdr + "layout {\n  @set_rectangle(FW, FH);\n"
            + (far["tile_lines"](OX, OY) if far else "")
            + "  for (@range(u16, NRG)) |RG| {\n" + ("" if handoff else "  const R: u16 = RG;\n")
            + "  const ox = OX[RG];\n  const oy = OY[RG];\n"
            + offset_coordinates(body) + "  }\n"
            + "  // ---------------- idle PEs between the regions ----------------\n"
            + "\n".join(idle) + ("\n" if idle else "")
            + (far["lines"](OX, OY) if far else "")
            + "".join(ln + "\n" for ln in td_lines)
            + head_body                                  # tile code first: hand-off routes reach the head
            + ("  // ---------------- hand-off routes (gen/handoff.py) ----------------\n" + handoff[2]
               if handoff else "")
            + "\n" + head_exports + "  @export_name(" + tail)
    return text, dict(NR=NR, cols=cols, rows=rows, GAP=GAP, FW=FW, FH=FH, OX=OX, OY=OY, RW=RW, RH=RH,
                      RFW=RFW, RFH=RFH, order="snake", handoff=bool(handoff),
                      floorplan=fp.name if fp is not None else None)





_STMT = re.compile(r"^\s*@(set_tile_code|set_color_config)\((-?\d+), (-?\d+), (.*)\);\s*$")


def shift_line(ln: str, dx: int, dy: int) -> str:
    """A placement statement with literal coordinates, moved by (dx, dy) (memcpy.get_params(x) too)."""
    m = _STMT.match(ln)
    assert m is not None, ln
    kind, x, y, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    rest = rest.replace(f"memcpy.get_params({x})", f"memcpy.get_params({x + dx})")
    return f"  @{kind}({x + dx}, {y + dy}, {rest});"


def compress_lines(lines: List[str], name: str, kind_only: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """Placement statements with literal coordinates -> run loops (gen/embed._run_loops): statements that differ
    only in x, y (memcpy.get_params(x) included) share one loop over runs of their PEs. Other lines stay. The tile
    loops come before the color loops (cslc needs a PE's tile code before its color configs). kind_only
    ('set_tile_code' / 'set_color_config'): that kind's statements only (the others are dropped).
    Returns (top-level array declarations, layout lines)."""
    from gen.embed import _run_loops
    groups: Dict[object, List[Tuple[int, int]]] = defaultdict(list)
    keep: List[str] = []
    for ln in lines:
        m = _STMT.match(ln)
        if m is None:
            if ln.strip() and kind_only != "set_color_config":     # other lines go with the tiles
                keep.append(ln)
            continue
        kind, x, y, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        if kind_only is not None and kind != kind_only:
            continue
        rest = rest.replace(f"memcpy.get_params({x})", "memcpy.get_params(@X@)")
        groups[(kind, rest)].append((x, y))

    def body(key, xy):
        kind, rest = key
        return f"@{kind}({xy}, {rest.replace('@X@', xy.split(',')[0].strip())});"
    td, tl = _run_loops(name + "T", {k: v for k, v in groups.items() if k[0] == "set_tile_code"}, body)
    cd, cl = _run_loops(name + "C", {k: v for k, v in groups.items() if k[0] == "set_color_config"}, body)
    return td + cd, tl + keep + cl

def far_regions(plan: dict, origins, bands_path: str, prog_prefix: str) -> dict:
    """Every region's own far sub-pools (gen/region_attn.far_spec of the floorplan's band data): its plan, its
    region text and its far tiles / routes in wafer coordinates. The 4 texts may differ only in the attention
    area's lines (gen/region_attn._lines_far): `common` is the text without them (placed by the region loop),
    `lines(OX, OY)` gives every region's own area lines and its far PEs. prog_prefix replaces the texts' '"../../'
    (gen/mlp.write's program paths). region_routes: the union of the four regions' route sets (region
    coordinates; the hand-off planner's), region_route_sets: each region's own."""
    from gen import mlp as M
    from gen import region_attn as RA
    from gen.collectives import csl_color_configs
    from gen.handoff import region_route_set
    bands = json.loads(Path(bands_path).read_text())
    specs, texts, tiles, routes, caps, pages, nrs, rsets, per_region = [], [], {}, {}, [], [], [], set(), []
    for r, org in enumerate(origins):
        spec = RA.far_spec(bands, r, tuple(org))
        pr = M.plan_from_json(dict(plan, attn_far=spec))
        t = M.emit_layout(pr).replace('"../../', prog_prefix)
        if pr.mcfree:                               # memcpy-free cells: place()'s form, as the --region text
            from gen import mcfree as MCF
            t = MCF.wafer_region_text(t)
        texts.append(t.split("\n"))
        fp = RA.far_parts(pr)
        for (x, y), ln in fp["tiles"].items():
            tiles[(x + org[0], y + org[1])] = shift_line(ln.replace('"../../', prog_prefix), org[0], org[1])
        for (x, y), by_c in fp["routes"].items():
            routes[(x + org[0], y + org[1])] = by_c
        per_region.append(region_route_set(pr))
        rsets |= per_region[-1]
        specs.append(spec)
        caps.append(fp["capacity"])
        pages.append(fp["pages"])
        nrs.append(fp["nr"])
    n0 = 0                                          # the lines all 4 texts share at the start and at the end
    while all(n0 < len(t) for t in texts) and len({t[n0] for t in texts}) == 1:
        n0 += 1
    n1 = 0
    while all(n1 < len(t) - n0 for t in texts) and len({t[-1 - n1] for t in texts}) == 1:
        n1 += 1
    layout_at = texts[0].index("layout {")
    assert n0 > layout_at, "the regions' texts differ above their layout block"
    middles = [t[n0:len(t) - n1] for t in texts]
    for mid in middles:
        assert not any("@set_rectangle" in ln or "layout {" in ln for ln in mid), "a region's own lines span the layout"
    common_lines = texts[0][:n0] + texts[0][len(texts[0]) - n1:]
    # cslc needs a PE's tile code before its color configs, and the regions' own lines are placed after the region
    # loop: a shared color config of a PE whose tile is a region's own goes with that region's lines
    own = set()
    for mid in middles:
        for ln in mid:
            m = _STMT.match(ln)
            if m and m.group(1) == "set_tile_code":
                own.add((int(m.group(2)), int(m.group(3))))
    moved = []
    for ln in common_lines:
        m = _STMT.match(ln)
        if m and m.group(1) == "set_color_config" and (int(m.group(2)), int(m.group(3))) in own:
            moved.append(ln)
    if moved:
        drop = set(moved)
        common_lines = [ln for ln in common_lines if ln not in drop]
        middles = [mid + moved for mid in middles]
    common = "\n".join(common_lines)

    decls: List[str] = []                           # the run arrays of every region's area and the far PEs
    mids, mid_tiles = [], []
    for r, mid in enumerate(middles):               # region coordinates: offset at the region's origin below
        d, ls = compress_lines(mid, f"FA{r}_", "set_color_config")
        decls += d
        mids.append(ls)
        d, ls = compress_lines(mid, f"FT{r}_", "set_tile_code")
        decls += d
        mid_tiles.append(ls)
    far_lines = [ln for q in sorted(tiles, key=lambda q: (q[1], q[0])) for ln in tiles[q].rstrip("\n").split("\n")]
    for (x, y) in sorted(routes, key=lambda q: (q[1], q[0])):
        far_lines += csl_color_configs(x, y, routes[(x, y)])
    d, far_tiles = compress_lines(far_lines, "FXT_", "set_tile_code")
    decls += d
    d, far_out = compress_lines(far_lines, "FX_", "set_color_config")
    decls += d

    def join(out: List[str]) -> str:
        return "".join(ln if ln.endswith("\n") else ln + "\n" for ln in out)

    def tile_lines(OX, OY) -> str:
        """The regions' own attention-area tiles and the far PEs' tiles: before the region loop, so every color
        config (the region loop's routes through the area included) follows its PE's tile code."""
        out = []
        for r, ls in enumerate(mid_tiles):
            out.append(f"  // ---------------- region {r}: its own attention area's tiles (KV groups with far sub-pools) ----")
            out.append(offset_coordinates("\n".join(ls) + "\n", str(OX[r]), str(OY[r])))
        out.append("  // ---------------- far sub-pools and corridors outside the regions: tiles (gen/region_attn.far_parts) ----")
        return join(out + far_tiles)

    def lines(OX, OY) -> str:
        out = []
        for r, ls in enumerate(mids):
            out.append(f"  // ---------------- region {r}: its own attention area's routes ----")
            out.append(offset_coordinates("\n".join(ls) + "\n", str(OX[r]), str(OY[r])))
        out.append("  // ---------------- far sub-pools and corridors outside the regions: routes ----")
        return join(out + far_out)
    return dict(common=common, lines=lines, tile_lines=tile_lines, decls=decls, tiles=tiles, routes=routes, specs=specs, capacity=caps,
                pages=pages, nr=nrs, region_routes=rsets, region_route_sets=per_region)

def add_cell_holders(hp, cells: dict, rp, origins, target, rsets: Optional[list] = None) -> None:
    """The cell-holder embedding (gen/embed_cells.wafer_parts) into a hand-off plan: region 0's heads take their
    slice's 8 words on the lane color from the north or south and decode them (role embed, csl/mlp/head.csl),
    and every holder route joins the plan's routes. A route may not share a PE and color with a hand-off,
    a region program or the vocabulary head (gen/embed_cells planned against them: this is the check). rsets: each
    region's own route set (far pools: gen/wafer.far_regions region_route_sets), else the region plan's."""
    from gen.handoff import region_route_set
    RH = rp.H + 1
    (ox0, oy0), yh = origins[0], origins[0][1] + rp.YH
    for x, c, d in cells["heads"]:
        key = (0, x - ox0)
        assert not hp.roles[key]["recv"], f"region 0's head {key} receives twice"
        hp.roles[key].update(recv=1, r_c=c, r_fc=0, probe=1, start=1, embed=1)
        if rp.P > 1:                                  # P-groups: one record per round (csl/mlp/head.csl ROWS)
            hp.roles[key]["r_rounds"] = rp.P
        hp.counts[key] = (hp.counts[key][0], 0)
    rsets = rsets or [region_route_set(rp)] * len(origins)
    head_used = set(target.routes) if target is not None else set()
    hx, hy = target.origin if target is not None else (0, 0)
    bad = []
    for x, y, c, rx, tx in cells["routes"]:
        if c in hp.routes.get((x, y), {}):
            bad.append(("hand-off", x, y, c))
            continue
        k = next((k for k, (ox, oy) in enumerate(origins) if ox <= x < ox + rp.RW and oy <= y < oy + RH), None)
        if k is not None and (x - origins[k][0], y - origins[k][1], c) in rsets[k]:
            bad.append((f"region {k}", x, y, c))
            continue
        if (x - hx, y - hy, c) in head_used:
            bad.append(("lm_head", x, y, c))
            continue
        hp.routes.setdefault((x, y), {})[c] = (rx, tx)
    assert not bad, f"{len(bad)} holder routes collide, e.g. {bad[:5]}"
    for x, c, d in cells["heads"]:                  # the lane's last hop into the head, if the parts leave it out
        hp.routes.setdefault((x, yh), {}).setdefault(c, (d, "RAMP"))
        assert hp.routes[(x, yh)][c] == (d, "RAMP"), (x, yh, c, hp.routes[(x, yh)][c])

class Occupied:
    """(x, y, color) membership for gen/handoff.plan_handoff's `occupied`: routes as a set, plus the colors of the
    cell holders' run-time route tables (one bitmask per PE): a route planned before the holders join the plan (region
    pipelining's credits) takes neither."""

    def __init__(self, routes: set, masks: Optional[Dict[Tuple[int, int], int]] = None):
        self.routes, self.masks = routes, masks or {}

    def __contains__(self, k) -> bool:
        x, y, c = k
        return k in self.routes or bool((self.masks.get((x, y), 0) >> c) & 1)


def occupied_by(far: Optional[dict], cells: Optional[dict]):
    """What hand-off routes may not use: the far sub-pools' routes and, when credits are planned before the cell
    holders join (--pipeline --embed-cells), the holders' layout routes and run-time table colors; None if nothing."""
    routes = {(x, y, c) for (x, y), by_c in far["routes"].items() for c in by_c} if far else set()
    if cells is None:
        return routes or None
    routes |= {(x, y, c) for x, y, c, _, _ in cells["routes"]}
    return Occupied(routes, cells.get("rt_routes", {}))


def _items(d, out=None):
    """(key, value) of every int leaf in nested dicts (a program's resource structs)."""
    out = [] if out is None else out
    for k, v in d.items():
        if isinstance(v, dict):
            _items(v, out)
        elif isinstance(v, int) and not isinstance(v, bool):
            out.append((k, v))
    return out


def held_colors(cells: dict, hp, rp, origins, far: Optional[dict], target) -> Dict[Tuple[int, int], int]:
    """The teardown holds of the PEs whose embedding routes come from their tabs (gen/embed_cells.wafer_parts
    'teardown': their kind's colors less the host's as planned), less every color the layout itself routes at the
    PE (a region program, a hand-off or holder route, a far pool, the vocabulary head): a color both held and
    routed would be a layout conflict. Such a color must not be in the PE's own route table ('rt_routes')."""
    from gen.handoff import region_route_set
    rsets = far["region_route_sets"] if far else [region_route_set(rp)] * len(origins)
    by_pe: List[Dict[Tuple[int, int], int]] = []
    for rs in rsets:                                 # each region's own routes (far: their attention areas differ)
        d: Dict[Tuple[int, int], int] = defaultdict(int)
        for x, y, c in rs:
            d[(x, y)] |= 1 << c
        by_pe.append(d)
    RH = rp.H + 1
    head_used: Dict[Tuple[int, int], int] = defaultdict(int)
    if target is not None:
        hx, hy = target.origin
        for x, y, c in target.routes:
            head_used[(hx + x, hy + y)] |= 1 << c
    far_routes = far["routes"] if far else {}
    own = cells.get("rt_routes", {})
    out, dropped, bad = {}, 0, []
    for (x, y), m in cells["teardown"].items():
        used = head_used.get((x, y), 0)
        for c in hp.routes.get((x, y), {}):
            used |= 1 << c
        for c in far_routes.get((x, y), {}):
            used |= 1 << c
        k = next((k for k, (ox, oy) in enumerate(origins) if ox <= x < ox + rp.RW and oy <= y < oy + RH), None)
        if k is not None:
            used |= by_pe[k].get((x - origins[k][0], y - origins[k][1]), 0)
        if m & used & own.get((x, y), 0):
            bad.append((x, y, m & used & own.get((x, y), 0)))
        dropped += bin(m & used).count("1")
        if m & ~used:
            out[(x, y)] = m & ~used
    assert not bad, f"{len(bad)} PEs route an embedding color from their tab that the layout routes too, e.g. {bad[:4]}"
    print(f"teardown holds: {len(out)} PEs, {sum(bin(m).count('1') for m in out.values())} colors "
          f"({dropped} dropped: routed by the layout there)")
    return out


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
    ap.add_argument("--far-bands", help="the KV groups' far sub-pools from the floorplan's band data "
                    "(tools/data/v3p-*-bands.json; gen/region_attn.far_spec): every region gets its own")
    ap.add_argument("--embed-cells", help="the closed loop on a production placement with the cell holders: a "
                    "tools/embed_parts.py dir (parts.pkl.gz, spec.json); needs --head, --floorplan v3p-*, a region "
                    "built with --mcfree --embed-cells N --embed-idle M")
    ap.add_argument("--embed-decode", action="store_true",
                    help="--embed: region 0's heads decode the lane words as holder records (the strip table's are raw "
                         "rows; the role --embed-cells needs)")
    ap.add_argument("--embed-layout-routes", action="store_true",
                    help="measurement only (framework/tools/elf_model.py): the holders' run-time routes as layout routes, as "
                         "before D6 (the program variety they cost); not a program to run")
    ap.add_argument("--loop-ring", default=None,
                    help="the corner's prompt ring and log ring, in passes (tests: small, to wrap them); default "
                         "2048,2048, with --verify 1024,1024 (its log entries are 4 words: the corner links at K = 3)")
    ap.add_argument("--pipeline", action="store_true",
                    help="region pipelining of the prompt (needs --embed): up to a run-time window of prompt "
                         "passes in flight (docs/pipeline.md)")
    ap.add_argument("--verify", type=int, default=0,
                    help="MTP verify, step 1 (docs/pipeline.md §7): K drafts per pass from the corner's draft ring; "
                         "needs --pipeline --embed and a gen/mlp.py --positions K + 1 region")
    ap.add_argument("--loop-drafts", type=int, default=0, help="--verify: the draft ring (default gen/lmhead.py's)")
    ap.add_argument("--self-check", action="store_true",
                    help="the closed loop's fail-stop (docs/pipeline.md §7.3): the corner stops a turn on a NaN max "
                         "logit and logs an error (off: unchanged)")
    ap.add_argument("--mtp", help="the MTP draft layer in the closed loop (docs/integrated-build.md §4): a gen/mtp.py "
                    "--wafer --loop build dir (plan.json), placed at the placement's MTP rectangle, with its y / g / e "
                    "lanes and tag route (gen/handoff.MtpTarget); needs --verify and the closed loop; a v3p placement "
                    "puts it at its MTP rectangle, with the lanes on its reserved routes, else at --mtp-origin")
    ap.add_argument("--mtp-origin", help="--mtp without a v3p placement (test wafers): X,Y of the MTP rectangle")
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
    placement = None                                # a production placement (v3p): its rectangles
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
    far = None                                      # per region: its far sub-pools (gen/region_attn.far_parts)
    if a.far_bands:
        assert placement is not None and rp.attn is not None, "--far-bands: a v3p placement and attention layers"
        far = far_regions(plan, origins, a.far_bands, f'"{rel_out}/')
        text = far["common"]
    ho, ho_info, head, head_info, embed, embed_info = None, None, None, None, None, None
    cells = None                                    # the cell-holder embedding (gen/embed_cells.wafer_parts)
    teardown = None                                 # its run-time routes' colors, held in teardown (held_colors)
    if a.embed_cells:
        import gzip
        import pickle
        assert a.head and placement is not None and not a.embed, "--embed-cells: --head and a v3p placement"
        assert rp.mcfree and rp.embed_cells and rp.embed_idle, "--embed-cells: a --mcfree --embed-cells --embed-idle region"
        with gzip.open(Path(a.embed_cells) / "parts.pkl.gz", "rb") as f:
            cells = pickle.load(f)
        assert len(cells["zone_colors"]) == 1, "the corner sends the token on one color"
        if a.embed_layout_routes:                   # the routes in the tabs back into the layout (D6 before)
            with gzip.open(Path(a.embed_cells) / "plan.pkl.gz", "rb") as f:
                built = pickle.load(f)
            hpe, rt = built["hp"], built["rt"]
            cells["routes"] = cells["routes"] + [
                (x, y, c, rx, tx) for (x, y) in rt["pos"] for c, (rx, tx) in sorted(hpe.routes.get((x, y), {}).items())
                if c not in rt["test"].get((x, y), ())]
            cells["teardown"] = {}
        caps = [n for kd, n in cells["programs"].values() if kd == "gdn_idle"]
        assert max(caps) <= rp.embed_idle, f"GDN idle holders need {max(caps)} tab words, the region gives {rp.embed_idle}"
        if cells.get("nrt") and not a.embed_layout_routes:   # route tables follow NTAB words: one NTAB per program
            from gen.mlp import EMBED_NRT
            assert rp.embed_rt, "run-time routes (the parts' route tables): a gen/mlp.py --embed-rt region"
            assert cells["nrt"] == EMBED_NRT, (cells["nrt"], EMBED_NRT)
            assert set(caps) == {rp.embed_idle}, f"GDN idle tabs {sorted(set(caps))} != the region's {rp.embed_idle}"
    if a.embed:
        assert a.head and fp is None, "--embed needs --head (the token comes from the head; as-built snake only)"
    assert not a.pipeline or a.embed or a.embed_cells, "--pipeline needs the closed loop (--embed or --embed-cells)"
    assert not a.verify or (a.pipeline and (a.embed or a.embed_cells) and rp.P in (1, a.verify + 1)), \
        "--verify K: --pipeline, the closed loop and a region of 1 (region-paced) or K + 1 positions per pass"
    assert a.verify or rp.P == 1 or not a.head, "a P-group region in the closed loop: --verify K (K = P - 1)"
    assert not (a.head and rp.mtp_k is not None) or (a.verify and rp.loop_tag), \
        "a streamed-verify region in the closed loop: --verify on a gen/mlp.py --loop-tag region (the group tags)"
    mplan, mrect = None, None                       # the MTP draft layer (gen/mtp.py)
    if a.mtp:
        from gen import mtp as MTP
        assert a.verify and a.head and (a.embed or a.embed_cells) and rp.P == 1, \
            "--mtp: --verify, --head, the closed loop and a region of 1 position per pass"
        mplan = MTP.plan_from_json(json.loads((Path(a.mtp).resolve() / "plan.json").read_text()))
        assert mplan.wafer and mplan.loop and not mplan.feeders, "--mtp: a gen/mtp.py --wafer --loop build"
        assert int(mplan.wafer_memcpy["h2d"]) == rp.load_color, \
            f"the MTP loaders stream on {mplan.wafer_memcpy['h2d']}, the wafer's H2D color is {rp.load_color}"
        from gen.floorplan import MTP_LANE_COLORS, Rect
        if placement is not None:
            assert not a.mtp_origin, "--mtp-origin: test wafers (a v3p placement has its MTP rectangle)"
            mrect = next(r for r in placement.reserved if r.name == "mtp")
        else:
            mx_, my_ = (int(v) for v in a.mtp_origin.split(","))
            mrect = Rect("mtp", mx_, my_, mplan.RW, mplan.H + 1)
        assert (mrect.w, mrect.h) == (mplan.RW, mplan.H + 1), (mrect, mplan.RW, mplan.H + 1)
        ports = dict(e=mplan.lanes["e"]["colors"][0], g=mplan.lanes["g"]["colors"][0], tag=mplan.lanes["tag"]["in_c"])
        assert placement is None or all(MTP_LANE_COLORS[k] == c for k, c in ports.items()), \
            f"the MTP plan's port / tag colors {ports}: the placement reserves {MTP_LANE_COLORS}"
    if a.head:
        assert a.handoff, "--head needs --handoff (the last region hands h to the head)"
        from gen import lmhead as LM
        hspec = json.loads((Path(a.head).resolve() / "spec.json").read_text())
        # the closed loop's token leaves the corner on --embed-tok: the head must not use that color
        loop_c = a.embed_tok if a.embed else (cells["zone_colors"][0] if cells else None)
        loop_tag = bool(a.verify and rp.loop_tag)     # the group tags' route (docs/pipeline.md §7.2)
        two = dict(gains=2, two=True) if a.mtp else {}   # MTP: the y lane's second source (§4.1)
        hplan = (LM.plan(LM.geometry_of(hspec), reserve=(loop_c,), credit=a.pipeline, tag=loop_tag, **two)
                 if loop_c is not None else LM.plan_from_spec(hspec))
        RFW = fp.extent[0] if fp is not None else a.cols * RW + (a.cols - 1) * GAP
        HX, HY = RFW, a.head_y
        FH = max(fp.extent[1] if fp is not None else a.rows * RH + (a.rows - 1) * GAP, HY + hplan.g.H)
        head_info = dict(origin=[HX, HY], spec=hspec, build=os.path.relpath(Path(a.head).resolve(), ROOT),
                         corner=[HX + hplan.g.XR, HY + hplan.g.YH])
    if a.handoff:
        from gen.handoff import HeadTarget, MtpTarget, plan_handoff, plan_json, role_function, route_text
        target, mtarget = None, None
        if mplan is not None:                       # a placement: the lanes on its reserved routes (gen/floorplan)
            mtarget = MtpTarget((mrect.x, mrect.y), (mrect.w, mrect.h), mplan.W, mplan.XR, mplan.H, MTP.occupied(mplan),
                                dict(MTP_LANE_COLORS, **ports))
            if placement is not None:
                mtarget.paths, mtarget.relay = FPL.mtp_paths(fp), FPL.MTP_E_RELAY
                mtarget.holds = {(r.x + i, r.y + j, c) for _, c, r in FPL.mtp_lanes(fp)
                                 for i in range(r.w) for j in range(r.h)}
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
                               [(x, 0) for x in eg.HX], (eg.XTOK, 0), table, decode=a.embed_decode)
        # far pools: each region's own route set with the MTP (exact); without, their union (as built so far)
        rr = (far["region_route_sets"] if mplan is not None else far["region_routes"]) if far else None
        hp = plan_handoff(rp, origins, region_routes=rr,
                          lanes_per_half=a.lanes, ring=a.ring, head=target, embed=esrc,
                          occupied=occupied_by(far, cells if a.pipeline else None),
                          credit=a.pipeline,
                          credit_corner=((HX + hplan.g.XR, HY + hplan.g.YH), loop_c) if a.pipeline and cells else None,
                          tag=bool(a.head and a.verify and rp.loop_tag), mtp=mtarget)
        if cells:
            add_cell_holders(hp, cells, rp, origins, target, far["region_route_sets"] if far else None)
        if cells and cells.get("teardown"):
            teardown = held_colors(cells, hp, rp, origins, far, target)
        if far:                                     # the far sub-pools' routes share no PE and color with the plan's
            bad = [(x, y, c) for (x, y), by_c in far["routes"].items() for c in by_c if c in hp.routes.get((x, y), {})]
            assert not bad, f"{len(bad)} far sub-pool routes collide with hand-off / holder routes, e.g. {bad[:5]}"
        ho = (role_function(hp, a.cols * a.rows, rp.RX),) + route_text(hp)
        if a.verify:                                # region 0's norm root counts the rows' allreduces
            nrg = a.cols * a.rows
            rows = [rp.P] + [0] * (nrg - 1)
            ho = (ho[0] + f"const NR_ROWS = [{nrg}]u16 {{ {', '.join(map(str, rows))} }};   "
                  "// P-groups: rows per pass (csl/mlp/normroot.csl ROWS)\n",) + ho[1:]
            if rp.loop_tag:                         # the norm roots take the group tags on the route's color
                from gen.mlp import LT_C_STUB
                assert text.count(LT_C_STUB) == 1
                sg = hp.credit["tag"]["segments"]
                ins = [s_["color"] for s_ in sg]
                fwds = [s_["color"] for s_ in sg[1:]] + [0]
                text = text.replace(LT_C_STUB, "\n".join([
                    f"const LT_IN = [{len(ins)}]u16 {{ {', '.join(map(str, ins))} }};   // the group tags into / on from "
                    "each norm root (gen/handoff.py)",
                    f"const LT_FWD = [{len(fwds)}]u16 {{ {', '.join(map(str, fwds))} }};",
                    "fn lt_in(rg: u16) u16 { return LT_IN[rg]; }",
                    "fn lt_fwd(rg: u16) u16 { return LT_FWD[rg]; }"]))
            pat = re.compile(r'(normroot\.csl", \.\{ )')
            assert len(pat.findall(text)) == 1, "one norm root program line"
            extra = ""
            if hp.credit.get("root"):               # folded norm: region 0's root sends the per-row credit
                used = {int(v) for k, v in _items(rp.corner_params) if "oq" in k}
                cr_oq = min(q for q in range(2, 8) if q not in used)
                crs = [hp.credit["color"]] + [0] * (nrg - 1)
                ho = (ho[0] + f"const NR_CR = [{nrg}]u16 {{ {', '.join(map(str, crs))} }};   "
                      "// folded rows: the norm root's per-row credit (csl/mlp/normroot.csl)\n",) + ho[1:]
                extra = f".CR_C = NR_CR[RG], .CR_OQ = {cr_oq}, "
            text = pat.sub(r"\1.ROWS = NR_ROWS[RG], " + extra, text)
        from gen.handoff import role_fields
        from gen.mlp import HO_ROLE_STRUCT, ho_role_struct
        if role_fields(hp) != tuple(HO_ROLE_STRUCT_FIELDS):    # region 0 decodes: the struct gains `embed`
            assert text.count(HO_ROLE_STRUCT) == 1
            text = text.replace(HO_ROLE_STRUCT, ho_role_struct(role_fields(hp)))
        ho_info = plan_json(hp, rp, a.cols * a.rows, hplan.g if a.head else None)
        if a.head:
            ring = tuple(int(v) for v in (a.loop_ring or ("1024,1024" if a.verify else "2048,2048")).split(","))
            decls, body = LM.emit_parts(hplan, os.path.relpath(ROOT / "csl" / "lmhead", out), hp.head_roles,
                                        loop_tok=loop_c, loop_ring=ring,
                                        loop_pipe=a.pipeline,
                                        loop_credit=hp.credit["color"] if a.pipeline else None,
                                        loop_debug=a.pipeline and bool(plan.get("stress")),
                                        loop_verify=a.verify, loop_drafts=a.loop_drafts or LM.LOOP_DRAFTS,
                                        loop_tag=hp.credit["tag"]["color"] if (a.verify and rp.loop_tag) else None,
                                        loop_selfcheck=a.self_check, loop_group=rp.P,
                                        **(dict(ho2=hp.mtp["y"]["recv"], loop_mtp_tag=hp.mtp["tag"]["color"],
                                                g_roles=hp.mtp["g"]["send"]) if a.mtp else {}))
            head = dict(decls=decls, body=body, HX=HX, HY=HY, W=hplan.g.W, H=hplan.g.H, exports=LM.exports())
            if loop_c is not None:
                head_info["spec"] = LM.spec_of(hplan)            # the head as planned here (reserve)
                head_info["loop"] = dict(prompt_max=ring[0], maxp=ring[1], eos_max=LM.LOOP_EOS_MAX)
                if a.pipeline:                                   # wt gets the window word (docs/pipeline.md)
                    head_info["loop"].update(pipeline=True, window=LM.LOOP_WINDOW, credit=hp.credit)
                if a.self_check:
                    head_info["loop"]["self_check"] = True
                if a.verify:                                     # docs/pipeline.md §7
                    head_info["loop"].update(verify=a.verify, draft_max=a.loop_drafts or LM.LOOP_DRAFTS, fq=32,
                                             group=rp.P)
        if a.embed:
            ep = eplans[tuple(hp.embed["lane_of"])]
            edecls, ebody = EMB.emit_parts(ep, os.path.relpath(ROOT / "csl" / "embed", out))
            embed = dict(decls=edecls, body=ebody, EX=0, EY=EY, W=eg.W, H=eg.HT, exports=EMB.EXPORTS)
            embed_info = dict(origin=[0, EY], spec=EMB.spec_of(ep), build=os.path.relpath(Path(a.embed).resolve(), ROOT),
                              **hp.embed)
    mtp_part, mtp_info = None, None
    if mplan is not None:                           # the MTP region's parts and the e relay tile
        m = hp.mtp
        rl = m["e"]["relay"]
        mdecls, mbody = MTP.emit_parts(mplan, os.path.relpath(ROOT / "csl", out), ho_roles=m["y"]["send"],
                                       e_port_c=m["e"]["port_c"], g_port_c=m["g"]["color"], tag_c=m["tag"]["color"],
                                       wafer_memcpy=mplan.wafer_memcpy, stream_memcpy="stream_memcpy")
        relay, rpe = "", None
        if rl:                                      # one stream move at a time, re-armed per message
            rpe = tuple(rl["pe"])
            relay = (f'  @set_tile_code({rpe[0]}, {rpe[1]}, "{rel_out}/relay.csl", .{{ .memcpy_params = '
                     f'memcpy.get_params({rpe[0]}), .c_in = {rl["c_in"]}, .c_out = {rl["c_out"]}, .N = {rl["words"]}, '
                     f'.iq = 2, .oq = 2, .ut = 2, .t_done = 8 }});')
        mtp_part = dict(decls=mdecls, body=mbody, MX=mrect.x, MY=mrect.y, W=mrect.w, H=mrect.h,
                        exports=MTP.exports(mplan), relay=relay, relay_pe=rpe)
        mtp_info = dict(origin=[mrect.x, mrect.y], build=os.path.relpath(Path(a.mtp).resolve(), ROOT), tag=mplan.tag,
                        relay=rl, colors={k: v for k, v in m.items() if k in ("tag",)},
                        lanes={k: {f: v for f, v in m[k].items() if f in ("chain", "color", "peel", "port")}
                               for k in ("y", "g", "e")})
    holders = None
    if cells:                                       # the whole-PE holders: csl/mlp/idle_holder.csl at their PEs
        holders = {q: n for q, (kd, n) in cells["programs"].items() if kd != "gdn_idle"}
        embed_info = dict(kind="cells", parts=os.path.relpath(Path(a.embed_cells).resolve(), ROOT),
                          spec=os.path.relpath((Path(a.embed_cells) / "spec.json").resolve(), ROOT),
                          zone_colors=cells["zone_colors"], heads=[list(h) for h in cells["heads"]],
                          cells=len(cells["cells"]), whole=len(holders), gdn_idle=len(cells["programs"]) - len(holders),
                          routes=len(cells["routes"]), gdn_idle_ntab=rp.embed_idle)
    wafer_text, info = place(text, RW, RH, a.cols, a.rows, f"{rel_out}/idle.csl", ho, fp, head, embed,
                             east_pad=int(rp.mcfree and head is None),   # the head is memcpy, east of every row
                             holders=holders, holder_prog=f"{rel_out}/idle_holder.csl", far=far,
                             holder_nrt=cells.get("nrt", 0) if cells else 0, teardown=teardown, mtp=mtp_part)
    if far:
        info["far"] = dict(bands=os.path.relpath(Path(a.far_bands).resolve(), ROOT), specs=far["specs"],
                           capacity=far["capacity"], pages=far["pages"], nr=far["nr"])
    if ho_info:
        info["handoff"] = ho_info
    if head_info:
        info["head"] = head_info
    if embed_info:
        info["embed"] = embed_info
    if mtp_info:
        info["mtp"] = mtp_info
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
        dims = a.fabric or f"{info['FW'] + 7},{info['FH'] + 2}"     # (no nested quotes: Python 3.10 imports this)
        cmd = [str(Path(a.sdk) / "cslc"), str((out / "layout.csl").relative_to(ROOT)), "--arch=wse3",
               f"--fabric-dims={dims}", "--fabric-offsets=4,1",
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
