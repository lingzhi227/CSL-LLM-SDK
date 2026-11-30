"""One real decoder layer (decode step, one position) in the engine's order, with the checkpoint's
weights mapped by gen/weights.py, compared with the CPU reference's activations
(tests/ref_activations.py dump).

Composition (the region references' building blocks at full size, W = 320, H = 544):
  a  = ref.mlp_slice.norm_order(h, 1 + input_layernorm)           head-row RMSNorm, bf16
  A  : 128-group FP8 quantization of a, cell tiles 32 x 16 with one block scale per 16-row half
       (gen/weights.block_tiles), A.reduce order (ref.region_gdn.cell_partials / line_sum)
  g  : per key-head band ref.region_gdn.band_sums -> ref.gdn.band_engine (bit-exact model of the band
       programs) with the reference's conv / recurrent state (or the band-format state of the previous
       step); b, a from the BF16 in_proj_b / in_proj_a on the unquantized bf16 input in the cells of
       band row 32 (`gdn_ba_sums`: sequential f32 cell sums, A.reduce order)
  a  : per KV group ref.region_attn.attention_block (band + core order, device RoPE) with the
       reference's K/V cache
  B  : out-projection cell tiles (16 operands per row end), B.reduce order; h1 = bf16(h + bf16(sum))
  m  : norm_order(h1, 1 + post_attention_layernorm), A gate/up, LUT SiLU·up, 128-group quantize, down
       tiles (32 operands), h2 = bf16(h1 + bf16(sum))
Folded RMSNorm (`fold=True`, docs/speed-path.md §3; a numerics experiment, not built in CSL): the heads
quantize f32(h * (1 + w)) instead of n, the norm allreduce runs beside the A phase, and the row ends scale
every A sum by r (f32; r from the exact path's norm.reduce order and Newton rsqrt) before the GDN / attention
band or the SiLU; the GDN b / a cells get bf16(h * (1 + w)) and the band rounds bf16(sum * r). Every other
order is unchanged.
Every reduction order comes from the region plan (`plan`, a gen/mlp.py SlicePlan; default
`production_plan()`, the production region program): A.reduce / B.reduce / norm.reduce and the
head / cell coordinates, the GDN band's norm root (plan.band), the attention band and core
(plan.attn.band: cache grid R x NR, tree and reduction roots).
`tiles` (optional): {"mixer": ..., "m": ...} prepared block tiles, either block_tiles dicts or
ref.cell_tiles.CellTiles (same sums, bit for bit, ~50x faster); without it every call rebuilds them.
`compare(...)` reports per value: relative L2, max |diff| / max |ref|, the fraction of bit-equal bf16
values and the largest difference in bf16 ulps of the reference value.
"""
from __future__ import annotations

import numpy as np

from gen import weights as Wt
from ref import silu_table
from ref.mlp_slice import F32, bf16, f16_operand, line_sum, norm_factor, norm_order, quantize_groups
from ref.region_gdn import b_phase, ba_rows, band_sums, cell_partials

_PLAN = None
_SILU = None
# The production region program (gen/mlp.py --W 320 --H 544 --gdn gmgmgmam*4 --centre --attn-R 16
# --attn-NR 8; its plan.json): the parameters gen.mlp.plan_from_json takes.
PRODUCTION = dict(W=Wt.W, H=Wt.H, L=32, reduce="tree", centre=True, seg_a=15, seg_b=20, seg_n=8, P=1,
                  fold=False, split=False, gdn=True, kinds="gmgmgmam" * 4, attn_R=136, attn_NR=136, attn_kv="fp8")


def _silu_table():
    global _SILU
    if _SILU is None:
        _SILU = silu_table.build_table()
    return _SILU


def production_plan():
    """The production region plan (PRODUCTION; ~4 s to build, cached)."""
    global _PLAN
    if _PLAN is None:
        from gen.mlp import plan_from_json
        _PLAN = plan_from_json(PRODUCTION)
    return _PLAN


def a_sums(a, tiles, p, which="gate"):
    """Row sums (32H,) of the normalized input a for the gate (or up) tiles; p: the region plan."""
    if hasattr(tiles, "a_sums"):                       # ref.cell_tiles.CellTiles: same sums, fast
        return tiles.a_sums(a, p, which)
    qx, sx = quantize_groups(a)
    qxf, sx_el = f16_operand(qx), np.repeat(sx, 128)
    if which == "gate":
        parts = cell_partials(tiles["A_gate"], qxf, 16, 16, tiles["s_a"], sx_el)         # (2H, W, 16)
        parts = parts.reshape(Wt.H, 2, Wt.W, 16).transpose(0, 2, 1, 3).reshape(Wt.H, Wt.W, 32)
    else:
        parts = cell_partials(tiles["A_up"], qxf, 32, 16, tiles["s_up"], sx_el)          # (H, W, 32)
    return line_sum(p.colls["A.reduce"], {p.cell_x(j): parts[:, j, :] for j in range(Wt.W)}).reshape(-1)


def b_sums(qpf, sp_el, tiles, p, per_row):
    if hasattr(tiles, "b_sums"):
        return tiles.b_sums(qpf, sp_el, p, per_row)
    return b_phase(qpf, sp_el, dict(wd=tiles["B"], sd=tiles["s_b"]), p, per_row)


def gdn_ba_sums(n, w_ba, p):
    """in_proj_b / in_proj_a of one GDN layer in the engine order (BF16 weights, no FP8):
    the heads send the unquantized bf16 normalized input n (5120,) to the cells of band row 32 of every
    key-head band kb (region row 32 + 34 kb); cell (row, j) holds w_ba[kb, o, 16j .. 16j+15] for the 6
    outputs o = [b 3kb, b 3kb+1, b 3kb+2, a 3kb, a 3kb+1, a 3kb+2] and computes each partial as
        acc = 0;  for c in 0..15:  acc = f32(acc + f32(w[o, 16j+c] * n[16j+c]))
    (bf16 x bf16 products are exact in f32); the 320 partials go through A.reduce like every A sum
    (ref.region_gdn.ba_rows, the order csl/mlp/cell.csl ba_sums implements; its slots 6..31 are zero).
    w_ba: (16, 6, 5120) f32 values of the bf16 weights (gen/weights.gdn_ba_weights). Returns (16, 6) f32
    sums, not rounded (the band rounds them to bf16, as the reference's in_proj outputs). p: the region plan."""
    return ba_rows(n, w_ba, p)[:, :6]


def scaled(sums, r):
    """Folded RMSNorm: the row end multiplies its A sums by r (f32) first; r None (exact path): unchanged."""
    return sums if r is None else (np.asarray(sums, F32) * F32(r)).astype(F32)


def gdn_block(a, layer, tiles, state, p, r=None):
    """GDN mixer of one position: returns the B operands / scales (16 per row end) and the bands
    (bands[kb]["final"]: the band's state after the step). state: the reference's cache (conv
    (10240, 4), S (48, 128, 128)) or bands = [16 band states in ref.gdn.band_engine's format].
    r: the folded RMSNorm factor (a = f32(h * (1 + w)); the b / a cells get bf16(a)); None: exact path."""
    from ref import gdn as G
    gate = scaled(a_sums(a, tiles, p), r)
    ba_in = a if r is None else bf16(a)
    ba = bf16(scaled(gdn_ba_sums(ba_in, Wt.bf16_f32(Wt.gdn_ba_weights(layer)), p), r))          # (16, 6)
    bands = Wt.gdn_band_params(layer)
    root = tuple(p.band.blocks[0].spec()["norm_root"]) if p.band is not None else (8, 4)   # state-block norm root
    qpf = np.zeros(16 * Wt.H, F32)
    sp_el = np.ones(16 * Wt.H, F32)
    es = []
    for kb in range(Wt.NK):
        y0 = Wt.BAND_H * kb
        bs = band_sums(gate[32 * y0:32 * (y0 + Wt.BAND_H)])
        bs["b"], bs["a"] = ba[kb, :3][None], ba[kb, 3:][None]
        st = state["bands"][kb] if "bands" in state else Wt.gdn_state_of(state["conv"], state["S"], kb)
        e = G.band_engine(dict(bands[kb], sums=bs, T=1, **st), root=root)
        for hh in range(3):
            q16 = np.asarray(e["heads"][hh]["q16"]).reshape(1, -1)[0]
            scale = F32(np.asarray(e["heads"][hh]["scale"]).reshape(-1)[0])
            for r in range(8):
                row = y0 + 8 * hh + r
                qpf[16 * row:16 * row + 16] = q16[16 * r:16 * (r + 1)].astype(np.uint16).view(np.float16).astype(F32)
                sp_el[16 * row:16 * (row + 1)] = scale
        es.append(e)
    return qpf, sp_el, dict(gate=gate, ba=ba, bands=es)


def attn_block(a, layer, tiles, K, V, t, p, r=None):
    """Attention mixer of one position at position t (K, V: (4, >= t, 256) bf16 values of the cache).
    The band and core orders are the plan's attention area (p.attn.band: the cache grid of every KV
    group, R x NR positions); plans without one (edge-root test plans) get a grid of ceil((t+1)/8) rows."""
    from gen.region_attn import AttnBand
    from ref.region_attn import attention_block
    gate = scaled(a_sums(a, tiles, p), r)
    params = Wt.attn_band_params(layer)
    inv = Wt.rotary_inv_freq()
    qpf = np.zeros(16 * Wt.H, F32)
    sp_el = np.ones(16 * Wt.H, F32)
    es = []
    for gq in range(Wt.NKV):
        row0 = Wt.GROUP_ROWS * gq
        ab = p.attn.group_band(gq) if p.attn is not None else AttnBand(1, row0, -(-(t + 1) // 8), 8, t, 1, 10, 11)
        cap = ab.pool.capacity
        assert t < cap, f"position {t} beyond the attention cache grid ({cap} positions)"
        Kc, Vc = np.zeros((cap, 256), F32), np.zeros((cap, 256), F32)
        Kc[:t], Vc[:t] = K[gq, :t], V[gq, :t]
        at = dict(w1=params[gq]["w1"], K=Kc, V=Vc, inv_freq=inv, t=t)
        packets, e = attention_block(gate, ab, at, 0, row0=row0)
        for row, (scale, ops) in packets.items():
            qpf[16 * row:16 * row + 16] = np.asarray(ops, np.uint16).view(np.float16).astype(F32)
            sp_el[16 * row:16 * row + 16] = scale
        es.append(e)
    return qpf, sp_el, dict(gate=gate, groups=es)


def mlp_block(a2, tiles, p, r=None):
    gate, up = scaled(a_sums(a2, tiles, p, "gate"), r), scaled(a_sums(a2, tiles, p, "up"), r)
    prod, _ = silu_table.silu_mul(gate, up, _silu_table())
    qp, sp = quantize_groups(prod)
    total = b_sums(f16_operand(qp), np.repeat(sp, 128), tiles, p, 32)
    return total, dict(gate=gate, up=up, p=prod)


def folded_input(h, w1, p):
    """Folded RMSNorm: the block's A input f32(h * w1) (quantized by the heads as is) and r (row ends)."""
    return (h * w1).astype(F32), norm_factor(h, p)


def layer_step(h, layer, kind, state, t=None, ln1_ref=None, ln2_ref=None, tiles=None, plan=None, fold=False):
    """h: (5120,) bf16 values (f32). kind 'g' (state: conv (10240, 4), S (48, 128, 128), or bands: the
    16 band states) or 'a' (state: K, V (4, >= t, 256)). ln1_ref / ln2_ref (optional): feed the
    reference's normalized inputs to the blocks instead (per-block check). tiles (optional): prepared
    {"mixer", "m"} block tiles. plan (optional): the region plan of every reduction order (default
    production_plan()). fold: the folded RMSNorm (module docstring; ln1 / ln2 stay the exact path's n, for
    comparisons; no *_ref overrides). Returns the values our blocks expose; the new state is in
    mixer.aux (bands[kb]["final"]; groups[gq]["K"][t], ["V"][t])."""
    p = plan or production_plan()
    tiles = tiles or {}
    w1 = Wt.gains(layer["input_layernorm.weight"])
    w2 = Wt.gains(layer["post_attention_layernorm.weight"])
    out = {}
    assert not (fold and (ln1_ref is not None or ln2_ref is not None)), "teacher forcing: exact path only"
    out["ln1"], _ = norm_order(h, w1, p)
    a, r = (out["ln1"] if ln1_ref is None else ln1_ref), None
    if fold:
        a, r = folded_input(h, w1, p)
    mt = tiles["mixer"] if "mixer" in tiles else Wt.block_tiles(kind, layer)
    if kind == "g":
        qpf, sp_el, aux = gdn_block(a, layer, mt, state, p, r)
    else:
        qpf, sp_el, aux = attn_block(a, layer, mt, state["K"], state["V"], t, p, r)
    out["mixer.out"] = bf16(b_sums(qpf, sp_el, mt, p, 16))
    out["mixer.aux"] = aux
    h1 = bf16((h + out["mixer.out"]).astype(F32))
    out["h1"] = h1
    out["ln2"], _ = norm_order(h1, w2, p)
    a2, r2 = (out["ln2"] if ln2_ref is None else ln2_ref), None
    if fold:
        a2, r2 = folded_input(h1, w2, p)
    mlp_t = tiles["m"] if "m" in tiles else Wt.block_tiles("m", layer)
    total, maux = mlp_block(a2, mlp_t, p, r2)
    out["mlp.out"] = bf16(total)
    out["mlp.aux"] = maux
    out["out"] = bf16((h1 + out["mlp.out"]).astype(F32))
    return out


def compare(x, ref):
    """Metrics of x against the reference values ref (same shape, f32 of bf16)."""
    x, ref = np.asarray(x, np.float64).reshape(-1), np.asarray(ref, np.float64).reshape(-1)
    d = np.abs(x - ref)
    ulp = np.spacing(np.abs(ref).astype(np.float32)).astype(np.float64) * 65536.0      # bf16 ulp of ref
    ulp = np.where(ref == 0, 2.0 ** -133, ulp)
    big = np.abs(ref) >= 0.01 * np.abs(ref).max()
    return dict(rel_l2=float(np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-30)),
                max_abs_over_max=float(d.max() / max(np.abs(ref).max(), 1e-30)),
                equal=float(np.mean(x == ref)), max_ulps_big=float((d / ulp)[big].max()) if big.any() else 0.0,
                n=int(x.size))
