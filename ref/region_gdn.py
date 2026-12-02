"""Bit-exact reference of the region program (gen/mlp.py --gdn KINDS, tests/test_region_gdn.py,
tests/test_region_full.py): Qwen3_5DecoderLayers at small scale, input_layernorm -> GDN or
attention mixer -> residual -> post_attention_layernorm -> MLP -> residual, in the engine's f32 order.

Composition (per block, the region's heads/cells as ref/mlp_slice.py, the band as ref/gdn.py):
  a = norm_order(h, w_l)                                   exact head-row RMSNorm, bf16
      (folded: a = h * (1 + w_l) in f32, the row ends multiply the A sums by r first)
  A phase: FP8 128-group quantize of a, cell tiles [gate 32 | up 32] per row, A.reduce order
  GDN block (mixer tile shape: A 16 x 32, gate half only; B 16 inputs per row end):
             the band rows' 32 sums (v/z: [v 16, z 16], q/k: [k 16, q 16], b/a: [b 3, a 3])
             -> ref.gdn.band_engine (one token step) -> per v/z row [scale, 16 FP8 operands]
             = the out-projection packet; other rows send zeros with scale 1
  attention block (same mixer tile shape): per KV group (rows 136 g ..) ref.region_attn.attention_block
             (band + core order at the run-time position, device RoPE, cache append) -> per q / gate
             band row [scale, 16 FP8 operands]; k, v and spare rows send zeros with scale 1
  MLP block: rows 0 .. mlp_rows-1 SiLU*up + 128-group quantize (ref/mlp_slice.py order),
             the remaining rows send zeros with scale 1
  B phase: cell tiles (32 inputs x 16 outputs per cell), B.reduce order; h = bf16(h + bf16(sum))
Cell block scales are per cell here ((H, W) arrays), as the test uploads them.
"""
import numpy as np

from ref import silu_table
from ref.gdn import NH, NSEG, band_engine
from ref.mlp_slice import F32, TWO16, bf16, f16_operand, line_sum, norm_factor, norm_order, quantize_groups

GW = 16
BAND_H = 34          # rows per GDN key-head band (gen/region_band.py)
BA_ROW = 32          # its b/a row (in_proj_b / in_proj_a, BF16)


def cell_partials(w_codes, q, rows_per, cols_per, cell_scales, s_in, half_scales=None):
    """ref/mlp_slice.engine_order's kernel-order partials with one block scale per cell;
    half_scales (mixer A tiles, csl/mlp/cell.csl): the cell's rows rows_per/2.. use this
    scale instead (its two 16-row halves come from different 128-row blocks)."""
    R, C = w_codes.shape
    wf = f16_operand(w_codes).reshape(R // rows_per, rows_per, C // cols_per, cols_per)
    qf = q.reshape(C // cols_per, cols_per)
    acc = np.zeros((R // rows_per, C // cols_per, rows_per), F32)
    for c in range(cols_per):
        acc = (acc + (wf[:, :, :, c].transpose(0, 2, 1) * qf[None, :, c, None]).astype(F32)).astype(F32)
    s_in_cell = s_in.reshape(C // cols_per, cols_per)[:, 0]
    factor = ((s_in_cell[None, :] * cell_scales).astype(F32) * TWO16).astype(F32)
    factor = np.repeat(factor[:, :, None], rows_per, axis=2)
    if half_scales is not None:
        factor[:, :, rows_per // 2:] = ((s_in_cell[None, :] * half_scales).astype(F32) * TWO16).astype(F32)[:, :, None]
    return (acc * factor).astype(F32)


def a_phase(x, d, plan, mixer=False):
    """Row sums (gate, up), (32H,) each, of the normalized input x; mixer layers (GDN /
    attention tile shape) have the gate half only (up = None)."""
    qx, sx = quantize_groups(x)
    qxf, sx_el = f16_operand(qx), np.repeat(sx, 128)

    def row_reduce(parts):
        return line_sum(plan.colls["A.reduce"], {plan.cell_x(j): parts[:, j, :] for j in range(plan.W)}).reshape(-1)

    if mixer:                     # gate half only; scales [rows 0..15, rows 16..31] = (sg, su)
        return row_reduce(cell_partials(d["wg"], qxf, 32, 16, d["sg"], sx_el, half_scales=d["su"])), None
    gate = row_reduce(cell_partials(d["wg"], qxf, 32, 16, d["sg"], sx_el))
    return gate, row_reduce(cell_partials(d["wu"], qxf, 32, 16, d["su"], sx_el))


def b_phase(qpf, sp_el, d, plan, per_row=32):
    """Column sums (16W,) of the row-end packets (operands qpf, per-element scales sp_el;
    per_row inputs per row end: 32 MLP, 16 mixer)."""
    parts = cell_partials(d["wd"], qpf, 16, per_row, d["sd"], sp_el)     # (W, H, 16)
    return line_sum(plan.colls["B.reduce"], {plan.cell_y(i): parts[:, i, :] for i in range(plan.H)}).reshape(-1)


def band_sums(gate):
    """The band's in-projection sums of one step from the rows' first 32 A sums (band row = row)."""
    g = gate.reshape(-1, 32)
    v = np.stack([np.concatenate([g[8 * h + r, :GW] for r in range(8)]) for h in range(NH)])[None]
    z = np.stack([np.concatenate([g[8 * h + r, GW:] for r in range(8)]) for h in range(NH)])[None]
    k = np.concatenate([g[3 * 8 + i, :GW] for i in range(NSEG)])[None]
    q = np.concatenate([g[3 * 8 + i, GW:] for i in range(NSEG)])[None]
    yb = 3 * 8 + NSEG
    return dict(v=v.astype(F32), z=z.astype(F32), k=k.astype(F32), q=q.astype(F32),
                b=g[yb, :NH][None].astype(F32), a=g[yb, NH:2 * NH][None].astype(F32))


def ba_rows(x, w_ba, plan):
    """The 32 A sums of every band's b/a row (band row 32) in a GDN layer: in_proj_b / in_proj_a are
    BF16, so these cells (csl/mlp/cell.csl ba_sums) multiply the unquantized bf16 input x:
    acc[o] = sum over c = 0..15 of w[o, 16j + c] * x[16j + c] in order (f32, products exact), no
    scaling, sums 6..31 zero; then the A.reduce order. w_ba: (bands, 6, 16W) BF16 values."""
    nb, W = w_ba.shape[0], plan.W
    xc = np.asarray(x, F32).reshape(W, 16)
    wc = np.asarray(w_ba, F32).reshape(nb, 6, W, 16)
    parts = np.zeros((nb, W, 32), F32)
    for c in range(16):
        parts[:, :, :6] = (parts[:, :, :6] + (wc[:, :, :, c].transpose(0, 2, 1) * xc[None, :, c, None]).astype(F32)).astype(F32)
    return line_sum(plan.colls["A.reduce"], {plan.cell_x(j): parts[:, j, :] for j in range(W)}).reshape(nb, 32)


def region_order(inp, plan):
    """inp: tests/test_region_gdn.make_inputs (attention layers: inp["attn"][attention layer][KV group]
    = ref.region_attn.attention_block's `at`, not modified: the appended caches are e["K_after"] /
    e["V_after"] of the block's aux["attn"]);
    plan: gen.mlp.SlicePlan with gdn. Returns the final h (16W,) and per-block intermediates."""
    H = plan.H
    h = np.asarray(inp["h0"], F32).copy()
    blocks = []
    for l, kind in enumerate(plan.kinds):
        d = inp["layers"][l]
        if plan.fold:          # folded RMSNorm: heads send h * (1 + w); row ends scale the sums by r
            a = (h * inp["w1"][l]).astype(F32)
            r = F32(norm_factor(h, plan))
        else:
            a, r = norm_order(h, inp["w1"][l], plan)[0], None
        mix = kind in "ga"                                # mixer tile shape (GDN, attention)
        gate, up = a_phase(a, d, plan, mixer=mix)
        if kind == "g":                                    # the b/a rows: BF16 weights, bf16 input
            g2 = gate.reshape(-1, BAND_H, 32).copy()          # (folded: bf16(a); their sums get x r below)
            g2[:, BA_ROW] = ba_rows(a if r is None else bf16(a), d["w_ba"], plan)
            gate = g2.reshape(-1)
        gs = gate if r is None else (gate * r).astype(F32)
        us = up if (r is None or up is None) else (up * r).astype(F32)
        per_row = 16 if mix else 32                       # B inputs per row end
        qpf = np.zeros(per_row * H, F32)
        sp_el = np.ones(per_row * H, F32)
        aux = dict(a=a, gate=gate, up=up)
        if kind == "g":
            es = []
            for kb in range(H // BAND_H):                          # band kb: rows BAND_H kb ..
                y0 = BAND_H * kb
                bs = band_sums(gs[32 * y0:32 * (y0 + BAND_H)])
                b = inp["bands"][plan.kinds[:l].count("g")][kb]   # this GDN layer's parameters and state
                e = band_engine(dict(b, sums=bs, T=1), root=tuple(plan.band.blocks[0].spec()["norm_root"]))
                for hh in range(NH):
                    q16 = np.asarray(e["heads"][hh]["q16"]).reshape(1, -1)[0]
                    scale = F32(np.asarray(e["heads"][hh]["scale"]).reshape(-1)[0])
                    for r in range(8):
                        row = y0 + 8 * hh + r
                        qpf[per_row * row:per_row * row + GW] = (q16[GW * r:GW * (r + 1)].astype(np.uint16)
                                                                 .view(np.float16).astype(F32))
                        sp_el[per_row * row:per_row * (row + 1)] = scale
                es.append(e)
            aux.update(band=es)
        elif kind == "a":
            from gen.region_attn import GROUP_ROWS
            from ref.region_attn import attention_block
            es = []
            for gq, at in enumerate(inp["attn"][plan.kinds[:l].count("a")]):   # this layer, KV group gq
                at = dict(at, K=np.array(at["K"], F32), V=np.array(at["V"], F32))   # appends to copies
                packets, e = attention_block(gs, plan.attn.group_band(gq), at, row0=GROUP_ROWS * gq)
                for row, (scale, ops) in packets.items():
                    qpf[per_row * row:per_row * row + GW] = np.asarray(ops, np.uint16).view(np.float16).astype(F32)
                    sp_el[per_row * row:per_row * (row + 1)] = scale
                e["K_after"], e["V_after"] = at["K"], at["V"]
                es.append(e)
            aux.update(attn=es)
        else:
            n = 32 * plan.mlp_rows
            p, _ = silu_table.silu_mul(gs[:n], us[:n], silu_table.build_table())
            qp, sp = quantize_groups(p)
            qpf[:n] = f16_operand(qp)
            sp_el[:n] = np.repeat(sp, 128)
            aux.update(p=p)
        total = b_phase(qpf, sp_el, d, plan, per_row)
        aux.update(down=total, qpf=qpf, sp_el=sp_el)
        h = bf16((h + bf16(total)).astype(F32))
        aux["h"] = h
        blocks.append(aux)
    return h, blocks
