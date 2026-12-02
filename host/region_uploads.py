"""Everything one region needs uploaded before f_init, as host/wafer_device.Upload rectangles in
region coordinates (the region program of gen/mlp.py --gdn; the arrays in the layout of
gen/weights.region_arrays, so the same code loads real weights and test data).

    arrays: cells (H, W, WTOT + 3 L) u16    cell words then BF16 block scales (csl/mlp/cell.csl)
            head_w1 (W, 16 L) f32            the heads' RMSNorm gains, block-major
            gdn_vz_cw (NK, 24, NG, 4, 16)    v/z band rows: conv taps of their 16 v channels
            gdn_qk_cw (NK, 8, NG, 4, 32)     q/k band rows: [k 16 | q 16] conv taps
            gdn_ba_par (NK, NG, 6)           b/a band row: [A_log 3, dt_bias 3]
            gdn_w_in (NK, 24, C, NG)         state PEs: gated-norm weights
            optional gdn_vz_hist, gdn_qk_hist (conv history, shapes as the taps), gdn_S
            (NK, 24, C, NG, 128): the conversation state; zero (an empty conversation) if absent; streamed
            verify (plan.mtp_k, gen/mlp.py --mtp-k): the band keeps it as state versions and conv input rings
            (docs/mtp.md §4.3), uploaded in that layout at the first pass's position (optional gdn_t0, default
            attn_t0, else 0: ref.gdn.state_ring, conv_ring_rows; the rings as bf16 bits, symbol cring), and the
            tag source head gets ctl = that position
            attn_w1 (NA, 112, 32), attn_inv (NA, 112, 16)   attention band rows: 1 + w of the q/k
                                             norms per attention layer, RoPE inverse frequencies
            optional attn_K, attn_V (NA, NKV, T, 256) bf16 values of a cached prefix and attn_t0 (its
            length = the first pass's position); without them the grids start empty (t0 = 0)
Memcpy-free cells (plan.mcfree, gen/mlp.py --mcfree): the cell words go through the heads instead
(cell_streams: streaming H2D uploads on the load color), everything else as above.
The row ends get the wide bf16 SiLU table (ref/silu_table LO_WIDE), the v/z band PEs the SiLU and
gate tables (ref/gdn), the q/k band PEs the wide SiLU table. Hardware uploads go in row chunks (H // 16 rows) so the host copies
stay small; the simulator gets whole rectangles (every memcpy command costs simulated time
on every PE, docs/debugging.md).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from gen.mcfree import MAX_STREAM_WORDS

from host.wafer_device import HeadRow, Upload


def head_row(plan) -> HeadRow:
    W, XR, YH = plan.W, plan.XR, plan.YH
    x_runs = [(0, W, 0)] if XR == W else [(0, XR, 0), (XR + 1 + plan.SW, W - XR, XR)]
    return HeadRow(YH=YH, x_runs=x_runs)


def runs(plan):
    """(x runs of heads/cells, y runs of row ends/cells): (first coordinate, count, first index)."""
    W, H, XR, YH = plan.W, plan.H, plan.XR, plan.YH
    x_runs = [(0, W, 0)] if XR == W else [(0, XR, 0), (XR + 1 + plan.SW, W - XR, XR)]
    y_runs = [(1, H, 0)] if YH == 0 else [(0, YH, 0), (YH + 1, H - YH, YH)]
    return x_runs, y_runs


def region_uploads(plan, arrays: Dict[str, np.ndarray], mode: str = "hw",
                   holder: Optional[np.ndarray] = None) -> List[Upload]:
    """Every upload of one region's weights; holder: the cells' embedding tabs (cell_streams)."""
    from ref.silu_table import LO_WIDE, build_table

    H, L = plan.H, plan.L
    x_runs, y_runs = runs(plan)
    cells = arrays["cells"]
    nwords = cells.shape[2]
    out: List[Upload] = []
    chunk = H if mode == "sim" else max(1, H // 16)
    silu_end = build_table(LO_WIDE)                     # csl/mlp/rowend.csl: the wide table
    if plan.mcfree:
        out += cell_streams(plan, cells, holder=holder)
    for y0, ny, i0 in y_runs:
        for c0 in range(0, ny, chunk) if not plan.mcfree else ():
            c1 = min(ny, c0 + chunk)
            for x0, nx, j0 in x_runs:
                out.append(Upload("weights", cells[i0 + c0:i0 + c1, j0:j0 + nx], x0, y0 + c0, nx, c1 - c0, nwords, 16))
        out.append(Upload("weights", np.tile(silu_end, ny), plan.XR, y0, 1, ny, silu_end.size, 16))
    for x0, nx, j0 in x_runs:
        out.append(Upload("scales", arrays["head_w1"][j0:j0 + nx], x0, plan.YH, nx, 1, 16 * L))
    if not plan.gdn:
        return out
    out += gdn_uploads(plan, arrays)
    if plan.attn is not None:
        out += attention_uploads(plan, arrays)
    if getattr(plan, "ptag", None) is not None and not getattr(plan, "loop_tag", False):   # the tag's source
        t0 = first_position(arrays)                      # (gen/ptag.py): the first pass's position (--loop-tag: the
                                                         # corner sends every group's tag)
        out.append(Upload("ctl", np.full((1, 1, 1), t0, np.uint32), plan.ptag.x_src, plan.ptag.y_src, 1, 1, 1))
    return out


def first_position(arrays: Dict[str, np.ndarray]) -> int:
    """The first pass's position (its tag): gdn_t0, else attn_t0 (a cached prefix), else 0."""
    return int(arrays.get("gdn_t0", arrays.get("attn_t0", 0)))


def cell_streams(plan, cells: np.ndarray, max_words: int = MAX_STREAM_WORDS,
                 holder: Optional[np.ndarray] = None) -> List[Upload]:
    """Memcpy-free cells: their words (H, W, NW16) u16 [weights | BF16 scales] (then, with the embedding role,
    `holder` (H, W, plan.embed_cells + the route table's nrt) u32 tab words, zeros by default) as streaming H2D
    uploads to
    their column heads (gen/mcfree.py). A column's stream carries the u16 words in pairs (32-bit word k =
    u16 words 2k, 2k+1, low half first; padded to NW32 = ceil(NW16 / 2)), interleaved over the column's H
    cells: stream word w * H + i is word w of cell i (row block i), which cell i's router filter passes.
    One upload per head run (row YH) and slice of dw = max_words // H words per cell, so every call sends
    dw * H < 32,768 words to each head (an H2D call of 32,768 words or more stalls)."""
    H, W, nw16 = cells.shape
    assert (H, W) == (plan.H, plan.W) and plan.mcfree, (cells.shape, plan.H, plan.W)
    c16 = np.asarray(cells).astype(np.uint16, copy=False)
    if nw16 % 2:
        c16 = np.concatenate([c16, np.zeros((H, W, 1), np.uint16)], axis=2)
    c32 = np.ascontiguousarray(c16).view(np.uint32)                   # (H, W, NW32)
    hw = getattr(plan, "embed_cells", 0)
    if hw:            # the cells' embedding tabs: hw more rounds after the weights (csl/mlp/cell.csl embed),
        hw += plan.cell_res["embed"].get("nrt", 0)     # then the route table's
        h32 = np.zeros((H, W, hw), np.uint32) if holder is None else np.asarray(holder, np.uint32)
        assert h32.shape == (H, W, hw), (h32.shape, (H, W, hw))
        c32 = np.concatenate([c32, h32], axis=2)
    nw32, dw = c32.shape[2], max(1, max_words // H)
    x_runs, _ = runs(plan)
    out: List[Upload] = []
    for w0 in range(0, nw32, dw):
        w1 = min(nw32, w0 + dw)
        for x0, nx, j0 in x_runs:
            def chunk(j0=j0, nx=nx, w0=w0, w1=w1):
                return np.ascontiguousarray(c32[:, j0:j0 + nx, w0:w1].transpose(1, 2, 0)).reshape(nx, (w1 - w0) * H)
            out.append(Upload("load", chunk, x0, plan.YH, nx, 1, (w1 - w0) * H, color=plan.load_color))
    return out


def gdn_uploads(plan, arrays: Dict[str, np.ndarray]) -> List[Upload]:
    from ref.gdn import NH, NSEG, _gate_tab, _silu_tab
    out: List[Upload] = []

    band = plan.band
    XB, NVZ = band.XB, NH * 8
    C = band.blocks[0].C
    ng = arrays["gdn_ba_par"].shape[1]
    from ref.silu_table import LO_WIDE, build_table
    silu, gate = _silu_tab().astype(np.uint32), _gate_tab()
    silu_qk = build_table(LO_WIDE)                      # csl/gdn/region_qk.csl: the wide table
    for kb, yb in enumerate(band.ys):
        out += [Upload("cw", arrays["gdn_vz_cw"][kb], XB, yb, 1, NVZ, ng * 64),
                Upload("tab", np.tile(silu, (NVZ, 1)), XB, yb, 1, NVZ, silu.size, 16),
                Upload("gtab", np.tile(gate, (NVZ, 1)), XB, yb, 1, NVZ, gate.size),
                Upload("cw", arrays["gdn_qk_cw"][kb], XB, yb + NVZ, 1, NSEG, ng * 128),
                Upload("tab", np.tile(silu_qk, (NSEG, 1)), XB, yb + NVZ, 1, NSEG, silu_qk.size, 16),
                Upload("par", arrays["gdn_ba_par"][kb], XB, yb + NVZ + NSEG, 1, 1, ng * 2 * NH),
                Upload("wgt", arrays["gdn_w_in"][kb], XB + 1, yb, C, NVZ, ng)]
    if band.ver:                                       # streamed verify: versions and rings at the first position
        return out + gdn_ring_uploads(plan, ng, first_position(arrays), arrays.get("gdn_vz_hist"),
                                      arrays.get("gdn_qk_hist"), arrays.get("gdn_S"))
    return out + gdn_state_uploads(plan, ng, arrays.get("gdn_vz_hist"), arrays.get("gdn_qk_hist"), arrays.get("gdn_S"))


def gdn_ring_uploads(plan, ng: int, t0: int, vz_hist=None, qk_hist=None, S=None) -> List[Upload]:
    """The streamed-verify band's conversation state (csl/gdn/region_*_ver.csl, docs/mtp.md §4.3): S as NV = k + 1
    versions per layer with the given state in the slot of t0 - 1, the conv history as rings of NC = k + 3 rows
    (bf16 bits, symbol cring) with the inputs of t0 - 3 .. t0 - 1 in their slots; zero if absent (a pass at
    p = 0 zeroes them itself: a new conversation needs no upload)."""
    from ref.gdn import NH, NSEG, conv_ring_rows, state_ring
    band = plan.band
    XB, NVZ, C, NV, NC = band.XB, NH * 8, band.blocks[0].C, band.NV, band.NC
    bits = lambda v: (np.ascontiguousarray(v, np.float32).view(np.uint32) >> 16).astype(np.uint32)   # noqa: E731
    vz_hist = np.zeros((band.NB, NVZ, ng, 4, 16), np.float32) if vz_hist is None else vz_hist
    qk_hist = np.zeros((band.NB, NSEG, ng, 4, 32), np.float32) if qk_hist is None else qk_hist
    S = np.zeros((band.NB, NVZ, C, ng, 128), np.float32) if S is None else S
    vz_ring = bits(conv_ring_rows(np.asarray(vz_hist)[..., :3, :], t0, NC))   # (NK, 24, NG, NC, 16)
    qk_ring = bits(conv_ring_rows(np.asarray(qk_hist)[..., :3, :], t0, NC))   # (NK, 8, NG, NC, 32)
    Sv = state_ring(S, t0, NV)                                               # (NK, 24, C, NG, NV, 128)
    out: List[Upload] = []
    for kb, yb in enumerate(band.ys):
        out += [Upload("cring", vz_ring[kb], XB, yb, 1, NVZ, ng * NC * 16, 16),
                Upload("cring", qk_ring[kb], XB, yb + NVZ, 1, NSEG, ng * NC * 32, 16),
                Upload("S", Sv[kb], XB + 1, yb, C, NVZ, ng * NV * 128)]
    return out


def gdn_state_uploads(plan, ng: int, vz_hist=None, qk_hist=None, S=None) -> List[Upload]:
    """The GDN band's conversation state: every GDN layer's conv history on the v/z and q/k rows ("hist") and S
    on the state PEs, from the given arrays (a cached prefix, tests) or zero (an empty conversation: the load,
    and a new conversation between turns, conversation_reset_uploads). The band PEs take layer 0's state from
    these stores at a pass's first step (csl/gdn/region_vz.csl, region_qk.csl, region_state.csl), so a write
    between turns is seen by the next pass. ng: GDN layers per region."""
    from ref.gdn import NH, NSEG
    band = plan.band
    XB, NVZ, C = band.XB, NH * 8, band.blocks[0].C
    out: List[Upload] = []
    for kb, yb in enumerate(band.ys):
        vz = np.zeros((NVZ, 1, ng * 64), np.float32) if vz_hist is None else vz_hist[kb]
        qk = np.zeros((NSEG, 1, ng * 128), np.float32) if qk_hist is None else qk_hist[kb]
        st = np.zeros((NVZ, C, ng * 128), np.float32) if S is None else S[kb]
        out += [Upload("hist", vz, XB, yb, 1, NVZ, ng * 64),
                Upload("hist", qk, XB, yb + NVZ, 1, NSEG, ng * 128),
                Upload("S", st, XB + 1, yb, C, NVZ, ng * 128)]
    return out


def conversation_reset_uploads(plan, arrays: Optional[Dict[str, np.ndarray]] = None) -> List[Upload]:
    """A new conversation on a loaded program, between turns: the GDN state back to the load's (zero: an empty
    conversation; arrays: the state the load had, gdn_vz_hist / gdn_qk_hist / gdn_S, as region_uploads takes it:
    tests) and, with the position tag (plan.ptag, gen/ptag.py), the tag source's next position (0, or the
    arrays' attn_t0; the attention area and its KV pool take their positions from the tag). Plans with
    attention but no tag latch positions at f_init: they need a reload."""
    assert plan.attn is None or getattr(plan, "ptag", None) is not None, \
        "attention without the position tag: a new conversation needs a reload"
    a = arrays or {}
    if plan.band is not None and plan.band.ver:        # streamed verify: the pass at p = 0 zeroes the state itself
        out = (gdn_ring_uploads(plan, plan.band.steps, first_position(a), a.get("gdn_vz_hist"), a.get("gdn_qk_hist"),
                                a.get("gdn_S")) if arrays is not None else [])
    else:
        out = (gdn_state_uploads(plan, plan.band.steps, a.get("gdn_vz_hist"), a.get("gdn_qk_hist"), a.get("gdn_S"))
               if plan.band is not None else [])
    if getattr(plan, "ptag", None) is not None and not getattr(plan, "loop_tag", False):
        t0 = first_position(a)
        out.append(Upload("ctl", np.full((1, 1, 1), t0, np.uint32), plan.ptag.x_src, plan.ptag.y_src, 1, 1, 1))
    return out


def attention_uploads(plan, arrays: Dict[str, np.ndarray]) -> List[Upload]:
    """The attention area (gen/region_attn.AttnArea): every KV group's band PEs get `pkts` (the layers'
    w1, the inverse frequencies) and ctl = [t0, 0] (position and layer of the first pass; the PEs
    advance it per pass), its pool PEs ctl = [t0, 0, page word] (gen/kv_pool.KVPool.ctl_word: the page's
    indices in its fill segments) and, for a cached prefix, `kv` (ref/kv_pages.cache_words: f16 or FP8 codes +
    E8M0 scales, page by page)."""
    from gen.region_attn import BAND_ROWS
    from gen.kv_pool import CTL_WORDS, WB
    ar = plan.attn
    w1, inv = arrays["attn_w1"], arrays["attn_inv"]
    assert w1.shape[0] == ar.NL and all(np.array_equal(inv[0], v) for v in inv), "one inv_freq table"
    pk = ar.band_pkts(w1, inv[0])
    t0 = int(arrays.get("attn_t0", 0))
    ctl = np.array([t0, 0], np.uint32)
    XA, R = ar.XA, ar.R
    out: List[Upload] = []
    for gq, ya in enumerate(ar.ys):
        pool = ar.group_band(gq).pool

        def page_ctl(b0, n):                           # (n, WB, CTL_WORDS): pages b0 .. b0 + n - 1, one per row
            w = np.array([pool.ctl_word(b) for b in range(b0, b0 + n)], np.uint32)
            c = np.zeros((n, WB, CTL_WORDS), np.uint32)
            c[:, :, 0], c[:, :, 2] = t0, w[:, None]
            return c
        out += [Upload("pkts", pk, XA, ya, 1, BAND_ROWS, pk.shape[1]),
                Upload("ctl", np.tile(ctl, (BAND_ROWS, 1)), XA, ya, 1, BAND_ROWS, 2),
                Upload("ctl", page_ctl(0, R), XA + 1, ya, WB, R, CTL_WORDS)]      # the slot: page = row
        far = ar.far_rects(gq)                         # far sub-pools' strips (region coordinates, outside the rows)
        out += [Upload("ctl", page_ctl(b0, gy), x0, y0, WB, gy, CTL_WORDS) for x0, y0, gy, b0 in far]
        if "attn_K" in arrays and t0 > 0:
            kv = ar.cache_words(arrays["attn_K"][:, gq], arrays["attn_V"][:, gq], t0, gq)   # (pages, 8, words)
            # pages up to the last one holding a cached position (a short prefix fills a few pages; the rest stay as
            # loaded, and a slot is read only once it is filled: uploading them cost the simulator hours of f_init)
            used = np.flatnonzero(kv.reshape(kv.shape[0], -1).any(1))
            n_used = int(used[-1]) + 1 if used.size else 0
            for x0, offs in ar.cache_halves():
                cols = [o if o < WB // 2 else o - 1 for o in offs]                            # slice of each column
                r = min(R, n_used)
                if r:
                    out.append(Upload("kv", kv[:r, cols], x0, ya, len(cols), r, kv.shape[2]))  # the slot: page = row
                for xs, y0, gy, b0 in far:
                    g = min(gy, max(0, n_used - b0))
                    if g:
                        out.append(Upload("kv", kv[b0:b0 + g, cols], xs + x0 - (XA + 1), y0, len(cols), g, kv.shape[2]))
    return out
