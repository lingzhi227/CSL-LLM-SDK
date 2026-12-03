"""Checkpoint -> per-PE arrays of one region (numpy only: runs on ALCF's user nodes on top of
host/checkpoint.py, which returns raw bits: F8_E4M3 -> uint8 codes, BF16 -> uint16).

One source of truth for where every weight goes. The functions take raw arrays (a dict
name -> array of one layer, names relative to `model.language_model.layers.<l>.`), never read
files themselves, and are used by the references (ref/real_layer.py) and the uploaders.

Region geometry (gen/mlp.py): W = 320 heads x 16 hidden values, H = 544 row ends x 32 A-phase
outputs. A block is a mixer ('g' GDN, 'a' attention) or the MLP ('m'); a decoder layer is two
blocks (mixer, then MLP).

A side (in-projections / gate+up): row end i holds 32 output rows. Row maps (`a_rows`):
  m  row end i: gate_proj and up_proj rows 32i .. 32i+31 (the cell's [gate 32 | up 32] tile)
  g  band kb = i // 34, y = i % 34 (gen/region_band.py, docs/gdn-band.md §1; value heads 3kb..3kb+2
     share key head kb, as Transformers' repeat_interleave):
       y = 8h + r (h < 3, r < 8): v of value head 3kb+h, channels 16r .. 16r+15 (in_proj_qkv rows
                                  4096 + 128(3kb+h) + 16r + c), then z of the same (in_proj_z)
       y = 24 + i (i < 8): k channels 16i .. (qkv rows 2048 + 128kb + 16i + c), then q (128kb + 16i + c)
       y = 32: b[3kb .. 3kb+2] (in_proj_b), a[3kb .. 3kb+2] (in_proj_a)  -- BF16 weights, see below
       y = 33: unused
  a  KV group gq = i // 136, b = i % 136 (gen/attn_band.py, docs/attn-band.md): b < 112, slice
     group b // 14 holds dim slice c = 7 − b // 14 (slice_dims(c)); offset o = b % 14:
       q_h (o = 2h): q_proj rows 512(6gq+h) + d; g_h (o = 2h+1): 512(6gq+h) + 256 + d (q_proj is
       [q | gate] per head); k (12): k_proj 256gq + d; v (13): v_proj 256gq + d; b >= 112 unused
B side (out-projections / down): row end i sends 32 (m) or 16 (mixers) operands (`b_cols`):
  m  down_proj columns 32i + s
  g  v/z row (h, r): out_proj columns 128(3kb+h) + 16r + s; other rows none
  a  g_h row of slice c: o_proj columns 256(6gq+h) + slice_dims(c)[s], q_h row: slice_dims(c)[16+s]
Block scales: every A-side half tile (16 rows x 16 inputs) and every B tile lies inside one
128 x 128 block (asserted); a mixer A tile's two halves can come from different blocks (GDN:
v | z, k | q), so mixer cells carry [scale of rows 0..15, scale of rows 16..31, B scale] — the
second slot is the MLP's up scale, unused by mixers today (csl/mlp/cell.csl must apply it to
outputs 16..31: not yet).
BF16 projections: in_proj_b / in_proj_a (48 x 5120 each) are BF16 in the checkpoint
(modules_to_not_convert); the reference multiplies them with the unquantized bf16 activations.
`gdn_ba_weights` returns them per band. Engine path (ref.real_layer.gdn_ba_sums): the heads also send
the unquantized bf16 input to the cells of band row 32 (region row 32 + 34 kb), which have no FP8 A
tile; their mixer A-tile slot holds the 96 BF16 weights instead (`ba_cell_words`, input-major:
word 6c + o = W[o][16j + c], o = [b 3kb, b 3kb+1, b 3kb+2, a 3kb, a 3kb+1, a 3kb+2], words 96..255 zero).

One region (`region_arrays`): decoder layers 16r .. 16r+15 = 32 blocks (gmgmgmam x 4); cell words of
the blocks in order (768 words per MLP block, 384 per mixer block), then 3 BF16 scales per block
(csl/mlp/cell.csl weights[WTOT + 3b + k]); head gains, GDN band constants, attention band constants.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

HIDDEN, FFN = 5120, 17408
W, H = HIDDEN // 16, FFN // 32               # 320 heads, 544 row ends
# GDN
NK, NVH, KD, VD, KW = 16, 48, 128, 128, 4
BAND_H, NVZ, NSEG = 34, 24, 8
QKV_Q, QKV_K, QKV_V = 0, NK * KD, 2 * NK * KD   # in_proj_qkv / conv channel offsets of q, k, v
# attention
NQH, NKV, HD, GROUP_ROWS, BAND_ROWS, SG = 24, 4, 256, 136, 112, 14

F32 = np.float32
NAMES_A = {"m": {"gate": ["mlp.gate_proj"], "up": ["mlp.up_proj"]},
           "g": {"gate": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
                          "linear_attn.in_proj_a"]},
           "a": {"gate": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]}}
NAME_B = {"m": "mlp.down_proj", "g": "linear_attn.out_proj", "a": "self_attn.o_proj"}
BF16_A = {"linear_attn.in_proj_b", "linear_attn.in_proj_a"}       # not FP8: no cell tile
NORM = {"mixer": "input_layernorm.weight", "m": "post_attention_layernorm.weight"}


def bf16_f32(bits) -> np.ndarray:
    """BF16 bit patterns (uint16) -> f32 values."""
    return (np.asarray(bits, np.uint16).astype(np.uint32) << np.uint32(16)).view(F32)


def gains(bits) -> np.ndarray:
    """Qwen3_5RMSNorm scale f32(1 + w) of a bf16 weight (the head row's w1)."""
    return (F32(1.0) + bf16_f32(bits)).astype(F32)


# ---------------------------------------------------------------- row / column maps
def _attn_roles():
    from gen import attn_band as B
    out = []
    for b in range(BAND_ROWS):
        kind, h = B.role_of(b % SG)
        c = B.slice_of_group(b // SG)
        out.append((kind, h, c, np.array(B.slice_dims(c))))
    return out, B


def a_rows(kind: str, half: str = "gate") -> Tuple[np.ndarray, np.ndarray]:
    """(src, row), each (H, 32) int: source matrix index into NAMES_A[kind][half] (-1: unused slot)
    and the row of that matrix for every (row end, A output slot)."""
    src = np.full((H, 32), -1, np.int64)
    row = np.zeros((H, 32), np.int64)
    s = np.arange(16)
    if kind == "m":
        src[:] = 0
        row[:] = np.arange(H)[:, None] * 32 + np.arange(32)[None, :]
        return src, row
    assert half == "gate"
    if kind == "g":
        for i in range(H):
            kb, y = divmod(i, BAND_H)
            if y < NVZ:
                h, r = divmod(y, 8)
                vh = 3 * kb + h
                src[i, :16], row[i, :16] = 0, QKV_V + VD * vh + 16 * r + s
                src[i, 16:], row[i, 16:] = 1, VD * vh + 16 * r + s
            elif y < NVZ + NSEG:
                j = y - NVZ
                src[i, :16], row[i, :16] = 0, QKV_K + KD * kb + 16 * j + s
                src[i, 16:], row[i, 16:] = 0, QKV_Q + KD * kb + 16 * j + s
            elif y == NVZ + NSEG:
                src[i, :3], row[i, :3] = 2, 3 * kb + np.arange(3)
                src[i, 3:6], row[i, 3:6] = 3, 3 * kb + np.arange(3)
        return src, row
    roles, B = _attn_roles()
    for i in range(H):
        gq, b = divmod(i, GROUP_ROWS)
        if b >= BAND_ROWS:
            continue
        k, h, c, d = roles[b]
        if k == B.KIND_Q:
            src[i], row[i] = 0, 2 * HD * (6 * gq + h) + d
        elif k == B.KIND_G:
            src[i], row[i] = 0, 2 * HD * (6 * gq + h) + HD + d
        elif k == B.KIND_K:
            src[i], row[i] = 1, HD * gq + d
        else:
            src[i], row[i] = 2, HD * gq + d
    return src, row


def b_cols(kind: str) -> np.ndarray:
    """(H, n_in) int: the B matrix column of every (row end, B operand slot); -1 unused. n_in = 32
    (MLP) or 16 (mixers)."""
    s = np.arange(16)
    if kind == "m":
        return np.arange(H)[:, None] * 32 + np.arange(32)[None, :]
    col = np.full((H, 16), -1, np.int64)
    if kind == "g":
        for i in range(H):
            kb, y = divmod(i, BAND_H)
            if y < NVZ:
                h, r = divmod(y, 8)
                col[i] = VD * (3 * kb + h) + 16 * r + s
        return col
    roles, B = _attn_roles()
    for i in range(H):
        gq, b = divmod(i, GROUP_ROWS)
        if b >= BAND_ROWS:
            continue
        k, h, c, d = roles[b]
        if k == B.KIND_G:
            col[i] = HD * (6 * gq + h) + d[:16]
        elif k == B.KIND_Q:
            col[i] = HD * (6 * gq + h) + d[16:]
    return col


# ---------------------------------------------------------------- FP8 tiles
def _gather_rows(layer, names, src, row, K):
    """Codes (H*32, K) uint8 of the selected rows (0 for unused / BF16 slots) and the per-slot
    128-row block index (-1 where unused)."""
    out = np.zeros((src.size, K), np.uint8)
    blk = np.full(src.size, -1, np.int64)
    s, r = src.reshape(-1), row.reshape(-1)
    for m, name in enumerate(names):
        if name in BF16_A:
            continue
        sel = np.nonzero(s == m)[0]
        if sel.size:
            out[sel] = np.asarray(layer[name + ".weight"])[r[sel]]
            blk[sel] = m * 10 ** 6 + r[sel] // 128
    return out, blk


def _half_scales(layer, names, blk, n_slots):
    """f32 block scale (n_tiles, W) of every tile (n_slots consecutive output slots) and input
    column block: all used slots of a tile must lie in one 128-row block (asserted)."""
    hb = blk.reshape(-1, n_slots)
    valid = hb >= 0
    first = hb[np.arange(hb.shape[0]), np.argmax(valid, 1)]
    assert np.all((hb == first[:, None]) | ~valid), "tile spans two 128-row blocks"
    has = valid.any(1)
    out = np.ones((hb.shape[0], W), F32)
    colblk = (16 * np.arange(W)) // 128
    m_of, rb = np.divmod(first, 10 ** 6)
    for m, name in enumerate(names):
        sel = has & (m_of == m)
        if sel.any():
            sinv = bf16_f32(np.asarray(layer[name + ".weight_scale_inv"]))
            out[sel] = sinv[rb[sel]][:, colblk]
    return out


def repack(lo, hi):
    """Two E4M3 codes -> one u16 word: lo at bits {15, 13..7}, hi at {14, 6..0} (csl/mlp/cell.csl
    decode_tile; the decoded f16 is the E4M3 value x 2^-8)."""
    lo, hi = lo.astype(np.uint32), hi.astype(np.uint32)
    return (((lo & 0x80) << 8) | ((lo & 0x7F) << 7) | ((hi & 0x80) << 7) | (hi & 0x7F)).astype(np.uint16)


def pack_tile(tile_codes) -> np.ndarray:
    """(..., N) E4M3 codes of a decoded tile in tile order -> (..., N/2) u16 words for
    csl/mlp/cell.csl decode_tile: each 128-word chunk carries 256 entries, entry r < 128 in word
    r's even slot and entry 128 + r in its odd slot (N: a multiple of 256)."""
    *lead, n = tile_codes.shape
    t = np.asarray(tile_codes).reshape(*lead, n // 256, 2, 128)
    return repack(t[..., 0, :], t[..., 1, :]).reshape(*lead, n // 2)


def pack_words(kind: str, A_gate, A_up, Bm, H: int = H, W: int = W, chunks: int = 1) -> np.ndarray:
    """(H, W, words) u16 cell words of one block: the A tile then the B tile, each in the order the
    cell's gemv reads it (column after column) and packed by pack_tile.
      m:     A 16 columns x 64 rows (gate rows | up rows) -> 512 words, B 32 columns x 16 rows -> 256
      mixer: A 16 columns x 32 rows (gate half)           -> 256 words, B 16 columns x 16 rows -> 128
    A_gate/A_up: (32H, 16W) codes in row-end order; Bm: (16W, n_in H) codes in operand order.
    chunks > 1 (MLP, csl/mlp/cell.csl CHUNKS): the A tile as `chunks` sub-tiles, sub-tile q = 16 columns x
    64 / chunks rows [gate rows q 32/chunks .. | up rows q 32/chunks ..] (the same entries, another order)."""
    G = A_gate.reshape(H, 32, W, 16).transpose(0, 2, 3, 1)                   # [i, j, column, row]
    if kind == "m":
        U = A_up.reshape(H, 32, W, 16).transpose(0, 2, 3, 1)
        if chunks > 1:                                                    # [i, j, chunk, column, row]
            cs = lambda T: T.reshape(H, W, 16, chunks, 32 // chunks).transpose(0, 1, 3, 2, 4)   # noqa: E731
            a_tile, n_in = np.concatenate([cs(G), cs(U)], axis=4).reshape(H, W, 1024), 32
        else:
            a_tile, n_in = np.concatenate([G, U], axis=3).reshape(H, W, 1024), 32
    else:
        a_tile, n_in = G.reshape(H, W, 512), 16
    b_tile = Bm.reshape(W, 16, H, n_in).transpose(2, 0, 3, 1).reshape(H, W, 16 * n_in)
    return np.concatenate([pack_tile(a_tile), pack_tile(b_tile)], axis=2)


BA_N = 6                                      # b/a sums of a GDN b/a row: b of 3 value heads, then a


def pack_ba(w_ba) -> np.ndarray:
    """(6, 16W) BF16 values of a GDN b/a row (rows [b 3, a 3] of the band's value heads) -> (W, 256)
    u16 words of every cell's mixer A-tile slot (csl/mlp/cell.csl widen_ba): input-major,
    word c*6 + o = w[o, 16j + c], then zeros."""
    w = np.ascontiguousarray(np.asarray(w_ba, np.float32))
    bits = w.view(np.uint32)
    assert np.all(bits & 0xFFFF == 0), "b/a weights must be BF16 values"
    nw = w.shape[1] // 16
    out = np.zeros((nw, 256), np.uint16)
    out[:, :BA_N * 16] = (bits >> 16).astype(np.uint16).reshape(BA_N, nw, 16).transpose(1, 2, 0).reshape(nw, -1)
    return out


def scale_bits(scales) -> np.ndarray:
    """BF16 bits (u16) of block scales for the cells (csl/mlp/cell.csl keeps them after its weight
    words). The scales must be BF16 values (the checkpoint's weight_scale_inv is BF16)."""
    s = np.ascontiguousarray(scales, np.float32)
    bits = s.view(np.uint32)
    assert np.all(bits & 0xFFFF == 0), "block scales must be BF16 values"
    return (bits >> 16).astype(np.uint16)


def decode_cell_words(kind: str, words) -> Tuple[np.ndarray, np.ndarray]:
    """What csl/mlp/cell.csl decodes from one cell's block words: (A tile, B tile) as f16 arrays
    [column, row] — A 16 x 64 (MLP: gate rows | up rows) or 16 x 32 (mixer), B 32 x 16 or 16 x 16."""
    w = np.asarray(words, np.uint16).reshape(-1, 128)                         # 128-word chunks
    even = (w & 0xBF80).view(np.float16)
    w32 = w.astype(np.uint32)
    odd = (((w32 << 7) & 0x3F80) | ((w32 << 1) & 0x8000)).astype(np.uint16).view(np.float16)
    f16 = np.concatenate([even, odd], axis=1).reshape(-1)                     # the tiles in order
    na = 1024 if kind == "m" else 512
    return f16[:na].reshape(16, na // 16), f16[na:].reshape(-1, 16)


def block_tiles(kind: str, layer: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Codes and scales of one block in row-end order (the references' input and pack_words' input).
    Returns A_gate, A_up (32H, 16W) uint8, B (16W, n_in H) uint8, s_a (2H, W) f32 (one scale per
    16-row half tile), s_up (H, W) (m only), s_b (W, H) f32."""
    names = NAMES_A[kind]["gate"]
    src, row = a_rows(kind, "gate")
    A_gate, blk = _gather_rows(layer, names, src, row, HIDDEN)
    out = dict(A_gate=A_gate, s_a=_half_scales(layer, names, blk, 16))
    if kind == "m":
        A_up, bu = _gather_rows(layer, NAMES_A["m"]["up"], *a_rows("m", "up"), HIDDEN)
        out.update(A_up=A_up, s_up=_half_scales(layer, NAMES_A["m"]["up"], bu, 32))
    cols = b_cols(kind)
    Wb = np.asarray(layer[NAME_B[kind] + ".weight"])
    n_in = cols.shape[1]
    Bm = np.zeros((HIDDEN, H * n_in), np.uint8)
    used = cols.reshape(-1) >= 0
    Bm[:, used] = Wb[:, cols.reshape(-1)[used]]
    sb_all = bf16_f32(np.asarray(layer[NAME_B[kind] + ".weight_scale_inv"]))
    s_b = np.ones((W, H), F32)
    valid = cols >= 0
    cb = np.where(valid, cols // 128, -1)
    first = cb[np.arange(H), np.argmax(valid, 1)]
    assert np.all((cb == first[:, None]) | ~valid), "B tile spans two 128-column blocks"
    has = valid.any(1)
    s_b[:, has] = sb_all[((16 * np.arange(W)) // 128)[:, None], first[None, has]]
    out.update(B=Bm, s_b=s_b)
    return out


def as_u32(a) -> np.ndarray:
    """Upload view: two u16 (or four u8) per little-endian u32 along the last axis (zero padded), so
    the device's u16 / u8 view of the words is unchanged; 32-bit memcpy runs ~2x faster on CS-3."""
    a = np.ascontiguousarray(a)
    per = 4 // a.dtype.itemsize
    assert a.dtype.itemsize in (1, 2, 4)
    pad = (-a.shape[-1]) % per
    if pad:
        a = np.concatenate([a, np.zeros(a.shape[:-1] + (pad,), a.dtype)], axis=-1)
    return np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"))).view("<u4")


def cell_arrays(kind: str, tiles: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Per-cell upload of one block: words (H, W, n) u16 and scales (H, W, 3) f32 =
    m: [s_gate, s_up, s_down]; mixers: [s_rows 0..15, s_rows 16..31, s_out]."""
    words = pack_words(kind, tiles["A_gate"], tiles.get("A_up"), tiles["B"])
    s_a = tiles["s_a"].reshape(H, 2, W)
    if kind == "m":
        sc = np.stack([s_a[:, 0], tiles["s_up"], tiles["s_b"].T], axis=2)
    else:
        sc = np.stack([s_a[:, 0], s_a[:, 1], tiles["s_b"].T], axis=2)
    return words, sc.astype(F32)


# ---------------------------------------------------------------- GDN band parameters
def gdn_band_params(layer: Dict[str, np.ndarray]) -> List[Dict[str, np.ndarray]]:
    """Per key-head band kb (16): the parameters in ref.gdn.band_engine's format (f32 values of the
    bf16 weights): cw_q, cw_k (4, 128), cw_v (3, 4, 128) causal-conv taps (tap 3 = current token),
    A_log, dt_bias (3,), weight (128,) of Qwen3_5RMSNormGated."""
    cw = bf16_f32(np.asarray(layer["linear_attn.conv1d.weight"])).reshape(-1, KW)      # (10240, 4)
    al = bf16_f32(np.asarray(layer["linear_attn.A_log"]))
    dt = bf16_f32(np.asarray(layer["linear_attn.dt_bias"]))
    wn = bf16_f32(np.asarray(layer["linear_attn.norm.weight"]))
    out = []
    for kb in range(NK):
        q = cw[QKV_Q + KD * kb:QKV_Q + KD * (kb + 1)].T
        k = cw[QKV_K + KD * kb:QKV_K + KD * (kb + 1)].T
        v = np.stack([cw[QKV_V + VD * (3 * kb + h):QKV_V + VD * (3 * kb + h + 1)].T for h in range(3)])
        out.append(dict(cw_q=q.copy(), cw_k=k.copy(), cw_v=v, A_log=al[3 * kb:3 * kb + 3].copy(),
                        dt_bias=dt[3 * kb:3 * kb + 3].copy(), weight=wn.copy()))
    return out


def gdn_ba_weights(layer: Dict[str, np.ndarray]) -> np.ndarray:
    """(16, 6, 5120) bf16 bits: per band [b of heads 3kb..3kb+2, a of the same] (in_proj_b / in_proj_a)."""
    b, a = np.asarray(layer["linear_attn.in_proj_b.weight"]), np.asarray(layer["linear_attn.in_proj_a.weight"])
    return np.stack([np.concatenate([b[3 * kb:3 * kb + 3], a[3 * kb:3 * kb + 3]]) for kb in range(NK)])


def gdn_state_of(conv_state, S, kb):
    """Band kb's state in ref.gdn.band_engine's format from Transformers' cache (conv_states
    (C=10240, 4): the last 4 conv inputs; recurrent_states (48, 128, 128) [head, k, v]): the history
    is the last KW−1 inputs."""
    cs = np.asarray(conv_state, F32).reshape(-1, KW)[:, 1:]                             # (10240, 3)
    hq = cs[QKV_Q + KD * kb:QKV_Q + KD * (kb + 1)].T
    hk = cs[QKV_K + KD * kb:QKV_K + KD * (kb + 1)].T
    hv = np.stack([cs[QKV_V + VD * (3 * kb + h):QKV_V + VD * (3 * kb + h + 1)].T for h in range(3)])
    return dict(hq=hq.copy(), hk=hk.copy(), hv=hv, S=np.asarray(S, F32).reshape(NVH, KD, VD)[3 * kb:3 * kb + 3].copy())


def gdn_band_pe_arrays(bands, states=None):
    """Band-column uploads of one GDN layer, per band kb (as tests/test_region_gdn.py): v/z rows
    cw (24, 4, 16) and history (24, 4, 16) of their 16 v channels; q/k rows cw / history (8, 4, 32)
    = [k 16 | q 16]; b/a row [A_log 3, dt_bias 3]; state blocks S rows (24, 16, 128) (S[h]^T of row
    r: value rows 16r'..) and the norm weight tiled (24, 16)."""
    out = []
    for kb, b in enumerate(bands):
        st = states[kb] if states is not None else dict(hq=np.zeros((3, KD), F32), hk=np.zeros((3, KD), F32),
                                                       hv=np.zeros((3, 3, VD), F32), S=np.zeros((3, KD, VD), F32))
        vz_cw = np.zeros((NVZ, 4, 16), F32)
        vz_hist = np.zeros((NVZ, 4, 16), F32)
        for y in range(NVZ):
            h, r = divmod(y, 8)
            ch = slice(16 * r, 16 * (r + 1))
            vz_cw[y] = b["cw_v"][h][:, ch]
            vz_hist[y, :3] = st["hv"][h][:, ch]
        qk_cw = np.zeros((NSEG, 4, 32), F32)
        qk_hist = np.zeros((NSEG, 4, 32), F32)
        for i in range(NSEG):
            ch = slice(16 * i, 16 * (i + 1))
            qk_cw[i, :, :16], qk_cw[i, :, 16:] = b["cw_k"][:, ch], b["cw_q"][:, ch]
            qk_hist[i, :3, :16], qk_hist[i, :3, 16:] = st["hk"][:, ch], st["hq"][:, ch]
        R, C = 8, 16
        S_in = np.concatenate([st["S"][h].T.reshape(R, C, 128) for h in range(3)], 0)
        w_in = np.tile(b["weight"].reshape(R, C), (3, 1))
        out.append(dict(vz_cw=vz_cw, vz_hist=vz_hist, qk_cw=qk_cw, qk_hist=qk_hist,
                        ba_par=np.concatenate([b["A_log"], b["dt_bias"]]).astype(F32), S_in=S_in, w_in=w_in))
    return out


# ---------------------------------------------------------------- attention band parameters
def rotary_inv_freq(path=None) -> np.ndarray:
    """The model's 32 f32 inverse frequencies (Transformers' f32 computation), pinned in
    tools/data/rotary-frequencies.json (a byte-identical copy of models/qwen38-singlewse/configs/
    rotary-frequencies.json of the authors' earlier repository csl-llm-sdk-v0, so a release needs nothing outside this
    repository)."""
    import json
    from pathlib import Path
    path = path or Path(__file__).resolve().parents[1] / "tools/data/rotary-frequencies.json"
    return np.array(json.loads(Path(path).read_text())["u32"], np.uint32).view(F32)


def attn_band_params(layer: Dict[str, np.ndarray]):
    """Per KV group (4): w1 (112, 32) f32 = 1 + q_norm / k_norm weight at the row's slice dims (q/k
    rows; 0 elsewhere) and the per-row 16 inverse frequencies of the RoPE rows (slices 0, 1)."""
    roles, B = _attn_roles()
    wq, wk = gains(layer["self_attn.q_norm.weight"]), gains(layer["self_attn.k_norm.weight"])
    inv = rotary_inv_freq()
    w1 = np.zeros((BAND_ROWS, 32), F32)
    rope = np.zeros((BAND_ROWS, 16), F32)
    for b, (k, h, c, d) in enumerate(roles):
        if k == B.KIND_Q:
            w1[b] = wq[d]
        elif k == B.KIND_K:
            w1[b] = wk[d]
        if k in (B.KIND_Q, B.KIND_K) and c in (0, 1):
            rope[b] = inv[16 * c:16 * c + 16]
    return [dict(w1=w1, inv=rope) for _ in range(NKV)]


# ---------------------------------------------------------------- vocabulary head
def lmhead_f16(rows_bits) -> np.ndarray:
    """lm_head rows (bf16 bits) -> the head cells' f16 weights prescaled by 2^WSHIFT (gen/lmhead.py)."""
    from gen.lmhead import WSHIFT
    return (bf16_f32(rows_bits) * F32(2.0 ** WSHIFT)).astype(np.float16)


def lmhead_tiles(g, table_bits, r0: int = 0, r1: int = None) -> np.ndarray:
    """The vocabulary head's cell tiles for row ends r0 .. r1 (gen/lmhead.Geometry g): (r1 − r0, C, K·M)
    u16 f16 bits, cell (c, r) element j·M + i = f16(2^WSHIFT · W[r·M + i, c·K + j]) (column-major, as
    csl/lmhead/cell.csl reads it), zero past D and past V. table_bits: (V, D) bf16 bits (a memory map
    is fine: only rows r0·M .. r1·M are read). As u32 pairs (.view(np.uint32)) it is the `wt` upload."""
    r1 = g.R if r1 is None else r1
    out = np.empty((r1 - r0, g.C, g.K * g.M), np.uint16)
    for a in range(r0, r1, 64):                  # 64 row ends at a time: ~0.6 GB of temporaries
        b = min(r1, a + 64)
        lo, hi = a * g.M, min(b * g.M, g.V)
        w = np.zeros(((b - a) * g.M, g.C * g.K), np.float16)
        if hi > lo:
            w[:hi - lo, :g.D] = lmhead_f16(np.asarray(table_bits[lo:hi]))
        out[a - r0:b - r0] = w.reshape(b - a, g.M, g.C, g.K).transpose(0, 2, 3, 1).reshape(b - a, g.C, -1).view(np.uint16)
    return out


# ---------------------------------------------------------------- one region
def layer_dict(ckpt, index: int) -> Dict[str, np.ndarray]:
    """All tensors of decoder layer `index` from a host/checkpoint.py Checkpoint (memory maps)."""
    prefix = f"model.language_model.layers.{index}."
    return {n[len(prefix):]: ckpt.tensor(n) for n in ckpt.names(prefix)}


def region_blocks(layer_types, first: int, count: int):
    """Block list of a region holding decoder layers first .. first+count−1: [(layer, kind)] with a
    mixer block ('g' / 'a') and an MLP block ('m') per layer."""
    out = []
    for l in range(first, first + count):
        out += [(l, "g" if layer_types[l] == "linear_attention" else "a"), (l, "m")]
    return out


def block_arrays(ckpt_layer: Dict[str, np.ndarray], kind: str) -> Dict[str, np.ndarray]:
    """Everything one block needs: cell words / scales, the head-row gains and the band parameters."""
    tiles = block_tiles(kind, ckpt_layer)
    words, scales = cell_arrays(kind, tiles)
    out = dict(words=words, words_u32=as_u32(words), scales=scales,
               head_w1=gains(ckpt_layer[NORM["m" if kind == "m" else "mixer"]]).reshape(W, 16))
    if kind == "g":
        bands = gdn_band_params(ckpt_layer)
        out.update(gdn_bands=bands, gdn_ba=gdn_ba_weights(ckpt_layer))
    elif kind == "a":
        out.update(attn_bands=attn_band_params(ckpt_layer))
    return out


# ---------------------------------------------------------------- GDN b / a in the band-row-32 cells
BA_ROW = NVZ + NSEG                          # band row of the b / a cells (32)
MIX_A_WORDS, MIX_WORDS, MLP_WORDS = 256, 384, 768   # csl/mlp/cell.csl MIX_A, MIX_WORDS, WORDS


def ba_cell_words(ba_bits) -> np.ndarray:
    """(16, 6, 5120) BF16 bits (gdn_ba_weights) -> (NK, W, 256) u16: the mixer A-tile slot of cell
    (row 34 kb + 32, column j), pack_ba per band: word 6c + o = W[o][16j + c] (c < 16 the cell's inputs,
    o < 6 = [b 3kb, b 3kb+1, b 3kb+2, a 3kb, a 3kb+1, a 3kb+2]); words 96 .. 255 zero."""
    return np.stack([pack_ba(bf16_f32(b)) for b in np.asarray(ba_bits, np.uint16)])


def ba_from_cell_words(slot) -> np.ndarray:
    """Inverse of ba_cell_words for one band's (W, 256) slots: (6, 5120) BF16 bits."""
    return np.asarray(slot, np.uint16)[:, :96].reshape(W, 16, 6).transpose(2, 0, 1).reshape(6, HIDDEN)


# ---------------------------------------------------------------- one region's uploads
REGION_LAYERS = 16
STATE_R, STATE_C = 8, 16                     # GDN state block of one value head (gen/region_band.py)


def region_arrays(ckpt, r: int, layer_types=None) -> Dict[str, np.ndarray]:
    """Per-PE upload arrays of region r (decoder layers 16r .. 16r+15) from a host/checkpoint.py
    Checkpoint. Returns
      kinds     the 32 block kinds ('g' / 'a' mixer, 'm' MLP), e.g. 'gmgmgmam' x 4; layers: decoder layer
                of every block
      cells     (H, W, WTOT + 96) u16 per cell: the blocks' words in order (pack_words: A tile then B tile,
                768 per MLP block, 384 per mixer block; GDN band-row-32 cells: ba_cell_words in the A slot),
                then 3 BF16 scales per block (scale_bits; weights[WTOT + 3b + k], k = MLP [gate, up, down],
                mixer [A rows 0..15, A rows 16..31, B]); about 6.4 GB
      wtot      WTOT (u16 words of the 32 blocks); block_offset (32,): first word of every block
      head_w1   (W, 32 * 16) f32: head j's RMSNorm gains f32(1 + w) of every block (block-major), the norm
                of block b being input_layernorm (mixer) or post_attention_layernorm (MLP)
      gdn_*     band constants of the region's NG = 12 GDN layers in tests/test_region_gdn.py's upload
                layout (g = the GDN layer's index in the region): vz_cw (NK, 24, NG, 4, 16) conv taps of the
                v/z rows' 16 v channels, qk_cw (NK, 8, NG, 4, 32) = [k 16 | q 16], ba_par (NK, NG, 6) =
                [A_log 3, dt_bias 3] of the b/a row, w_in (NK, 24, 16, NG) the gated-norm weight on the state
                PEs (row 8h + r, column c: weight[16 r + c]); the conv history and S start at zero (f_reset)
      attn_w1, attn_inv  (NA = 4, 112, 32) / (NA, 112, 16): gen/weights.attn_band_params of the region's
                attention layers (the same for the 4 KV groups)"""
    if layer_types is None:
        import json
        layer_types = json.loads((ckpt.root / "config.json").read_text())["text_config"]["layer_types"]
    first = REGION_LAYERS * r
    blocks = region_blocks(layer_types, first, REGION_LAYERS)
    kinds = "".join(k for _, k in blocks)
    sizes = [MLP_WORDS if k == "m" else MIX_WORDS for k in kinds]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    wtot = int(sum(sizes))
    nb = len(blocks)
    cells = np.zeros((H, W, wtot + 3 * nb), np.uint16)
    head_w1 = np.zeros((W, nb, 16), F32)
    ng, na = kinds.count("g"), kinds.count("a")
    gdn = dict(vz_cw=np.zeros((NK, NVZ, ng, 4, 16), F32), qk_cw=np.zeros((NK, NSEG, ng, 4, 32), F32),
               ba_par=np.zeros((NK, ng, 6), F32), w_in=np.zeros((NK, NVZ, STATE_C, ng), F32))
    attn_w1, attn_inv = np.zeros((na, BAND_ROWS, 32), F32), np.zeros((na, BAND_ROWS, 16), F32)
    gi = ai = 0
    lay = None
    for b, (l, kind) in enumerate(blocks):
        if kind != "m":
            lay = layer_dict(ckpt, l)
        words, scales = cell_arrays(kind, block_tiles(kind, lay))
        o = offsets[b]
        cells[:, :, o:o + words.shape[2]] = words
        cells[:, :, wtot + 3 * b:wtot + 3 * b + 3] = scale_bits(scales)
        head_w1[:, b] = gains(lay[NORM["m" if kind == "m" else "mixer"]]).reshape(W, 16)
        if kind == "g":
            rows = BAND_H * np.arange(NK) + BA_ROW
            assert not cells[rows, :, o:o + MIX_A_WORDS].any(), "band-row-32 cells carry an FP8 A tile"
            cells[rows, :, o:o + MIX_A_WORDS] = ba_cell_words(gdn_ba_weights(lay))
            for kb, pe in enumerate(gdn_band_pe_arrays(gdn_band_params(lay))):
                gdn["vz_cw"][kb, :, gi], gdn["qk_cw"][kb, :, gi] = pe["vz_cw"], pe["qk_cw"]
                gdn["ba_par"][kb, gi], gdn["w_in"][kb, :, :, gi] = pe["ba_par"], pe["w_in"]
            gi += 1
        elif kind == "a":
            p = attn_band_params(lay)[0]
            attn_w1[ai], attn_inv[ai] = p["w1"], p["inv"]
            ai += 1
    return dict(kinds=kinds, layers=np.array([l for l, _ in blocks]), cells=cells, wtot=wtot, block_offset=offsets,
                head_w1=head_w1.reshape(W, nb * 16), attn_w1=attn_w1, attn_inv=attn_inv,
                **{"gdn_" + k: v for k, v in gdn.items()})
