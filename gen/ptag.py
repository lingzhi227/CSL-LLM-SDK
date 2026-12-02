"""The position tag's routes in a region program (streamed verify, docs/mtp.md §4.2, §7.3): one word per pass.

    gdn   (built) the head next to the corner (x = XR - 1 on the head row YH; csl/mlp/head.csl ptag.send)
          sends the pass's tag east on color A; routers carry it through the corner (XR, YH) to the band-area
          PE (XB, YH) (XB = XR + 1), which re-sends it on color A2 (csl/gdn/tag_relay.csl: no one color is free
          on both the head row and the whole band column); routers carry that north and south along the
          column (centre roots: both ways; edge roots: south) to the band PEs that index versioned state by
          it: the v/z and q/k rows of every band (csl/gdn/region_vz.csl, region_qk.csl). It ends at the last
          of them in each direction, so no wavelet leaves the region.
    attn  (color B; routed with streamed verify, mtp_k > 0, or with the position tag alone, pos_tag: `route_attn`)
          the relay also re-sends the tag on B east along the head row to the attention band column XA, and
          routers carry it north and south along that column to every KV group's band tree root
          (csl/attn/region_band.csl tg), which hands p to its band (RoPE, the packet's tag word, the KV pool's
          slots: docs/mtp.md §7.4). Otherwise B stays held and unrouted, and the attention area keeps its counters.
    pos_tag alone (no drafts; gen/mlp.py --pos-tag: a new conversation is a pass at p = 0, the host writes the
          source's ctl) the GDN band keeps its own state (no versions), so there is no band-column branch: the
          relay sends on B only (consumer_row None).

The route is part of the region plan, registered before the GDN band area and the attention area (and the
far KV pools) are built, so they and everything planned on top of the region (the hand-offs, the embedding
holders) route around it: A and B are held in the region's registry when the tag is planned. The GDN band area
has no color to spare at its registry's level (its own collectives take every color it is left), but per PE
its column has several: A2 is picked after the band is built, free on every PE of the column (`route_column`).
Colors come from PREFER_A, PREFER_A2, PREFER_B (then any), never a color the region holds for the wafer (the
hand-off) or, on A (the route starts at a head), the embedding holders' colors through the heads; `check`
asserts all three against the finished plan's routes.

    tag = PosTag(plan, reg, consumer_row)    # in gen/mlp.slice_plan, after the region's own collectives
    tag.route_column(used)                   # after the GDN band area: used = {(x, y): colors routed there}
    tag.route_attn(roots)                    # mtp_k > 0, after the attention area: its band tree roots' rows
    tag.routes                               # {(x, y): {color: Route}} (region coordinates; emitted)
    tag.holds                                # [(name, color, [(x, y, w, h)])]: the PEs each color is kept on
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Set, Tuple

from gen.collectives import MEMCPY_COLORS, N_COLORS, ColorRegistry, Region, Route, Scope, csl_color_configs

PE = Tuple[int, int]
PREFER_A = (12,)
PREFER_A2 = (9,)          # the GDN band area has, beyond its column collectives, only colors of its state-block
                          # internals (norm_row, norm_col) left on the band column
PREFER_B = (13, 17)
AVOID_HEAD = (9, 13)      # the embedding's links through the heads and its lane into every region-0 head
                          # (gen/embed_cells.py): not on the source head's hop


class PosTag:
    def __init__(self, plan, reg: ColorRegistry, consumer_row: Callable[[int], bool], held: Iterable[int] = (),
                 src_root: bool = False):
        """plan: the region plan (gen/mlp.SlicePlan with a GDN band; its own collectives allocated in reg);
        consumer_row(y): the GDN band PE at (XB, y) receives the tag (None: no band-column branch, the tag goes
        to the attention band only, pos_tag); held: colors kept free for the wafer. src_root (the closed loop's
        tag, gen/mlp.py --loop-tag): the norm root at the corner (XR, YH) sends it (csl/mlp/normroot.csl LT: each
        group's tag arrives over the wafer's tag route, docs/pipeline.md §7.2), not the head next to it."""
        XR, YH, XB, H = plan.XR, plan.YH, plan.XH, plan.H
        self.XA = plan.XA if plan.has_attn else None
        self.attn_roots: List[int] = []
        assert XR >= 1 and XB == XR + 1, "the tag route needs a head west of the corner and the band column east of it"
        self.x_src, self.y_src, self.XB = (XR if src_root else XR - 1), YH, XB
        self.src_root = src_root
        rows = [] if consumer_row is None else [y for y in range(H + 1) if y != YH and consumer_row(y)]
        north, south = [y for y in rows if y < YH], [y for y in rows if y > YH]
        assert north or south or (consumer_row is None and plan.has_attn), "no PE receives the tag"
        lo, hi = (min(north) if north else YH), (max(south) if south else YH)
        self.north, self.south, self.lo, self.hi = north, south, lo, hi
        self.no = no = set(MEMCPY_COLORS) | set(held)
        self.rects_a = [(XR, YH, XB - XR + 1, 1)] if src_root else [(XR - 1, YH, XB - XR + 2, 1)]
        self.color = self._pick(reg, PREFER_A, no | set(AVOID_HEAD), self.rects_a, "ptag")
        self.holds = [("ptag", self.color, self.rects_a)]
        self.color_a2 = None
        self.color_b = None
        if plan.has_attn:                 # the attention band's branch: held now
            XA = plan.XA
            self.rects_b = [(XB, YH, XA - XB + 1, 1), (XA, 0, 1, H + 1)]
            self.color_b = self._pick(reg, PREFER_B, no | {self.color}, self.rects_b, "ptag.attn")
            self.holds.append(("ptag.attn", self.color_b, self.rects_b))
        self.consumers: Set[PE] = {(XB, y) for y in rows}
        self.relay = (XB, YH)
        c = self.color
        self.routes: Dict[PE, Dict[int, Route]] = (
            {(XR, YH): {c: Route("RAMP", ("EAST",))}, (XB, YH): {c: Route("WEST", ("RAMP",))}} if src_root else
            {(XR - 1, YH): {c: Route("RAMP", ("EAST",))}, (XR, YH): {c: Route("WEST", ("EAST",))},
             (XB, YH): {c: Route("WEST", ("RAMP",))}})

    def route_column(self, used: Dict[PE, Set[int]]) -> int:
        """The band column's color A2 (the first of PREFER_A2, then any, free on every PE of the column after the
        GDN band area is built) and its routes from the relay: north and south to the last consumers."""
        XB, YH, lo, hi, north, south = self.XB, self.y_src, self.lo, self.hi, self.north, self.south
        pes = [(XB, y) for y in range(lo, hi + 1)]
        busy = self.no | {self.color} | ({self.color_b} if self.color_b is not None else set())
        for pe in pes:
            busy |= used.get(pe, set())
        order = list(PREFER_A2) + [col for col in range(N_COLORS) if col not in PREFER_A2]
        cands = [col for col in order if col not in busy]
        assert cands, "no color is free on every PE of the GDN band column for the position tag"
        self.color_a2 = c2 = cands[0]
        self.rects_a2 = [(XB, lo, 1, hi - lo + 1)]
        self.holds.insert(1, ("ptag.col", c2, self.rects_a2))
        self.routes[(XB, YH)][c2] = Route("RAMP", tuple(d for d, ys in (("NORTH", north), ("SOUTH", south)) if ys))
        for y in range(lo, YH):
            self.routes[(XB, y)] = {c2: Route("SOUTH", (("NORTH",) if y > lo else ()) + (("RAMP",) if y in north else ()))}
        for y in range(YH + 1, hi + 1):
            self.routes[(XB, y)] = {c2: Route("NORTH", (("SOUTH",) if y < hi else ()) + (("RAMP",) if y in south else ()))}
        return c2

    def route_attn(self, roots: Iterable[int]) -> None:
        """The attention branch on B (streamed verify): relay -> east along the head row -> the attention band
        column XA -> north and south to the band tree roots at rows `roots` (gen/region_attn.AttnArea.tag_roots),
        ending at the last root each way. Within the rectangles held for B since the region's registry."""
        assert self.color_b is not None, "no attention branch held"
        XB, YH, XA, cb = self.XB, self.y_src, self.XA, self.color_b
        roots = sorted(set(roots))
        assert roots and YH not in roots
        north, south = [y for y in roots if y < YH], [y for y in roots if y > YH]
        self.attn_roots = roots
        self.routes[(XB, YH)][cb] = Route("RAMP", ("EAST",))
        for x in range(XB + 1, XA):
            self.routes.setdefault((x, YH), {})[cb] = Route("WEST", ("EAST",))
        self.routes.setdefault((XA, YH), {})[cb] = Route("WEST", tuple(d for d, ys in (("NORTH", north),
                                                                                          ("SOUTH", south)) if ys))
        lo, hi = min(north, default=YH), max(south, default=YH)
        for y in range(lo, YH):
            self.routes.setdefault((XA, y), {})[cb] = Route("SOUTH", (("NORTH",) if y > lo else ())
                                                            + (("RAMP",) if y in north else ()))
        for y in range(YH + 1, hi + 1):
            self.routes.setdefault((XA, y), {})[cb] = Route("NORTH", (("SOUTH",) if y < hi else ())
                                                            + (("RAMP",) if y in south else ()))

    @staticmethod
    def _pick(reg: ColorRegistry, prefer, no, rects, name) -> int:
        """The first color of prefer, then the others, free on rects in reg; held there from now on."""
        scope = Scope(name, tuple(Region(*rc) for rc in rects))
        order = list(prefer) + [c for c in range(N_COLORS) if c not in prefer]
        for col in order:
            if col not in no and reg._usable(col, scope):
                reg.hold(name, (col,), scope)
                return col
        raise AssertionError(f"no color for {name} on {rects}; table {reg.table()}")

    def held_on(self, x: int, y: int) -> List[int]:
        """The tag's colors kept on PE (x, y)."""
        return [col for _, col, rects in self.holds
                if any(x0 <= x < x0 + w and y0 <= y < y0 + h for x0, y0, w, h in rects)]

    def held_set(self) -> Set[Tuple[int, int, int]]:
        """(x, y, color) of every PE and color the tag holds (routed or kept for work item 3): what the planners
        on top of the region avoid (gen/handoff.region_route_set)."""
        return {(x, y, col) for _, col, rects in self.holds
                for x0, y0, w, h in rects for x in range(x0, x0 + w) for y in range(y0, y0 + h)}

    def check(self, routes: Iterable[Tuple[int, int, int, object, str]]) -> int:
        """No route of the finished plan (gen/mlp.applied_routes) but the tag's own uses a tag color where the
        tag holds it. Returns the PEs checked."""
        for x, y, col, _, name in routes:
            if name != "ptag" and col in self.held_on(x, y):
                raise AssertionError(f"{name} routes color {col} at ({x}, {y}), held there for the position tag")
        return sum(w * h for _, _, rects in self.holds for _, _, w, h in rects)

    def layout_lines(self, prog_dir: str = "../../../gdn") -> List[str]:
        """The relay's tile and the route's color configs (region coordinates; gen/wafer.py offsets them with
        the region). prog_dir: csl/gdn as gen/mlp.py's layout addresses it."""
        x, y = self.relay
        attn = (f", the attention band roots {self.attn_roots} (x = {self.XA}) on {self.color_b}" if self.attn_roots else "")
        if self.color_a2 is None:                      # pos_tag alone: the relay sends on B only
            assert self.attn_roots, "a tag relay with nothing to send to"
            tx, tx2 = self.color_b, ""
        else:
            tx = self.color_a2
            tx2 = f", .n_tx = 2, .tx2_c = {self.color_b}, .tx2_oq = 3" if self.attn_roots else ""
        out = [f"  // ---------------- position tag (gen/ptag.py): ({self.x_src}, {self.y_src}) -> corner -> relay "
               f"({x}, {y}) on color {self.color}, the band column x = {self.XB} on {self.color_a2}{attn} ----------------",
               f'  @set_tile_code({x}, {y}, "{prog_dir}/tag_relay.csl", .{{ .memcpy_params = memcpy.get_params({x}), '
               f".rx_c = {self.color}, .rx_iq = 2, .tx_c = {tx}, .tx_oq = 2, .ut = 2, .t = 8, .t_arm = 9{tx2} }});"]
        for (x, y), rts in sorted(self.routes.items()):
            out += csl_color_configs(x, y, rts)
        return out

    def spec(self) -> dict:
        return dict(color=self.color, color_column=self.color_a2, color_attn=self.color_b, attn_roots=self.attn_roots,
                    source=[self.x_src, self.y_src], relay=list(self.relay), column=self.XB,
                    consumers=len(self.consumers), holds=[dict(name=n, color=c, rects=r) for n, c, r in self.holds])
