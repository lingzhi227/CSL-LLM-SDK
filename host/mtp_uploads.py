"""Host-side data of the MTP region program (gen/mtp.py): the cells' weight words (sent as one stream per row
through the row's loader), the row ends' constants and per-step inputs, the heads' norm gains.

Cell (i, j) words (u16, gen/mtp.Row.offsets): fc [c][o] BF16 bits of fc[16j + o, f0 + c]; every A piece of
blocks 1, 2 as the tile [input c][row r] (16 x 32 E4M3 codes of tensor[rows[r], 16j + c]) and every B segment
as [input c][output o] (32 x 16 codes of tensor[16j + o, cols[c]]), each packed by gen/weights.pack_tile;
then one BF16 block scale per piece / segment (weight_scale_inv of its 128 x 128 block). The loader of row
y streams word w of cell k as stream word w * W + k (the cells' counter filters, csl/mtp/loader.csl).

    words = cell_words(plan, tensors, i)          # (W, words) u16 of row i
    stream = row_stream(plan, tensors, i)         # u32 words for the row's loader
    ups = region_uploads(plan, tensors, inv_freq) # everything, in the rectangle's coordinates (the wafer: shifted)
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from gen import mtp as M
from gen.weights import pack_tile
from ref.mtp_engine import gain

F32 = np.float32


def cell_words(plan: M.MtpPlan, t: Dict[str, np.ndarray], i: int) -> np.ndarray:
    rw, W = plan.rows[i], plan.W
    o = rw.offsets()
    out = np.zeros((W, rw.words), np.uint16)
    jb = (16 * np.arange(W)) // 128
    if rw.nf:
        cols = M.fc_order(plan.dims.D)[rw.f0:rw.f0 + rw.nf]                                # (e: its stream order)
        fc = np.asarray(t["fc"][:, cols], np.uint16)                                       # (D, nf) bf16 bits
        out[:, o["FC"]:o["FC"] + 16 * rw.nf] = fc.reshape(W, 16, rw.nf).transpose(0, 2, 1).reshape(W, -1)
    for b in (1, 2):
        for k, (name, rows) in enumerate(rw.a_pieces(b)):
            codes = np.asarray(t[name])[rows]                                               # (32, D)
            tile = codes.reshape(M.A_PIECE, W, 16).transpose(1, 2, 0).reshape(W, 16 * M.A_PIECE)
            a0 = o[f"A{b}"] + M.PIECE_WORDS * k
            out[:, a0:a0 + M.PIECE_WORDS] = pack_tile(tile)
            out[:, o[f"SA{b}"] + k] = np.asarray(t[name + ".s"])[rows[0] // 128, jb]
        name, segs = rw.b_inputs(b)
        for k, cols in enumerate(segs):
            codes = np.asarray(t[name])[:, cols]                                            # (D, 32)
            tile = codes.reshape(W, 16, M.B_SEG).transpose(0, 2, 1).reshape(W, 16 * M.B_SEG)
            b0 = o[f"B{b}"] + M.SEG_WORDS * k
            out[:, b0:b0 + M.SEG_WORDS] = pack_tile(tile)
            out[:, o[f"SB{b}"] + k] = np.asarray(t[name + ".s"])[jb, cols[0] // 128]
    return out


def row_stream(plan: M.MtpPlan, t: Dict[str, np.ndarray], i: int) -> np.ndarray:
    """The loader stream of row i: word w of cell k at w * W + k (u32 words; a cell's u16 words in pairs)."""
    w32 = np.ascontiguousarray(cell_words(plan, t, i)).view(np.uint32)                      # (W, words / 2)
    return np.ascontiguousarray(w32.T).reshape(-1)


def rowend_scales(plan: M.MtpPlan, t: Dict[str, np.ndarray], i: int, inv_freq) -> np.ndarray:
    """`scales` of row end i: [1 + w of its fc inputs (pre_fc_norm_embedding for e, pre_fc_norm_hidden for g) |
    1 + q_norm, 1 + k_norm of its packet slice | the slice's 16 inverse frequencies] (f32)."""
    rw, D = plan.rows[i], plan.dims.D
    (e0, e1), (g0, g1) = rw.fc_parts(D)
    e_at = M.fc_order(D)[e0:e1]                                    # e: its stream order (gen/mtp.fc_order)
    out = np.zeros(rw.nf + 80, F32)
    out[:e1 - e0] = gain(t["pre_e"])[e_at]
    out[e1 - e0:rw.nf] = gain(t["pre_h"])[g0:g1]
    if rw.attn:
        dims = M.slice_dims(rw.r)
        out[rw.nf:rw.nf + 32] = gain(t["q_norm"])[dims]
        out[rw.nf + 32:rw.nf + 64] = gain(t["k_norm"])[dims]
        if rw.r in M.ROPE_SLICES:
            out[rw.nf + 64:] = np.asarray(inv_freq, F32)[16 * rw.r:16 * rw.r + 16]
    return out


def rowend_inputs(plan: M.MtpPlan, e_bits, n_bits, i: int) -> np.ndarray:
    """`x` of row end i for one step: its slice of e = embed[x_{t+1}] (stream order), then of g = the normed hidden
    (f32)."""
    from ref.mtp_engine import bf16_f32
    (e0, e1), (g0, g1) = plan.rows[i].fc_parts(plan.dims.D)
    e_at = M.fc_order(plan.dims.D)[e0:e1]                          # e: its stream order (gen/mtp.fc_order)
    return np.concatenate([bf16_f32(e_bits)[e_at], bf16_f32(n_bits)[g0:g1]]).astype(F32)


def head_scales(plan: M.MtpPlan, t: Dict[str, np.ndarray]) -> np.ndarray:
    """`scales` of every head (W, 3 * 16): the norm gains of blocks 0 (unused: zeros), 1 (input_layernorm),
    2 (post_attention_layernorm)."""
    W = plan.W
    out = np.zeros((W, M.BLOCKS, 16), F32)
    out[:, 1] = gain(t["in_ln"]).reshape(W, 16)
    out[:, 2] = gain(t["post_ln"]).reshape(W, 16)
    return out.reshape(W, -1)


def silu_table() -> np.ndarray:
    from ref import silu_table as S
    return S.build_table().astype(np.uint16)


STREAM_CALL = 32000                     # words per streaming H2D call (< 32,768: docs/context-max.md §6.2)


def region_uploads(plan: M.MtpPlan, t: Dict[str, np.ndarray], inv_freq) -> List["Upload"]:
    """Every upload of the MTP region before f_init, in its rectangle's coordinates (host/wafer_device.Upload;
    the wafer program adds the rectangle's origin): each row's cell words streamed through its loader on the
    plan's H2D color (calls of STREAM_CALL words), the heads' norm gains, the row ends' scales and SiLU table,
    the pools' page words (pass mode: positions come with the packets, csl/attn/cache_kv.csl)."""
    from gen import kv_pool as KP
    from host.wafer_device import Upload
    ups = []
    for i in range(plan.H):
        s = row_stream(plan, t, i)
        for k in range(0, s.size, STREAM_CALL):
            part = np.ascontiguousarray(s[k:k + STREAM_CALL])
            ups.append(Upload("", part, 0, plan.cell_y(i), 1, 1, part.size, color=plan.h2d_color))
    hs = head_scales(plan, t)
    ups.append(Upload("scales", hs[None], 1, 0, plan.W, 1, hs.shape[1]))
    table = silu_table().view(np.uint32)
    for i, rw in enumerate(plan.rows):
        sc = rowend_scales(plan, t, i, inv_freq)
        ups.append(Upload("scales", sc[None, None], plan.XR, plan.cell_y(i), 1, 1, sc.size))
        if rw.m > 0:
            ups.append(Upload("weights", table[None, None], plan.XR, plan.cell_y(i), 1, 1, table.size))
    for pool in plan.pools:
        sp = pool.subs[0]
        pc = np.zeros((sp.Gy, KP.WB, KP.CTL_WORDS), np.uint32)          # [t, 0, page word] (KVPool.ctl_word)
        pc[:, :, 2] = np.array([pool.ctl_word(pool.page_of(0, 0, r)) for r in range(sp.Gy)], np.uint32)[:, None]
        ups.append(Upload("ctl", pc, sp.x0[0], sp.y0, KP.WB, sp.Gy, KP.CTL_WORDS))
    return ups
