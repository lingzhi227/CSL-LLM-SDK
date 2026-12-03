"""numpy reference for the MLP region (csl/mlp/), in the engine's exact operation order.

The engine computes y = down(silu(gate(x)) * up(x)) with original FP8 W8A8 block
quantization semantics, but sums partial products in the order the spatial
dataflow does: per-cell partials over 16 / 32 inputs, scaled, then summed along
each row to the row end and along each column to the head in the order of the
slice's reductions (gen/mlp.py plan: chain or two-level tree, edge or centre
roots). `engine_order()` reproduces that order bit for bit by evaluating the
generated reduction graph in f32; `ideal()` gives the same quantized product in
float64 for numerical-error reporting.

`region_order()` chains L blocks of Qwen3_5DecoderLayer's MLP half in the device order,
for each of P positions: r from the head-row allreduce (per-head halving sum of squares,
the norm.reduce graph, f32 division by D, + eps, Newton rsqrt as csl/lib/headnorm.csl);
exact path n = bf16((h * r) * (1 + w_l)) into the MLP block; folded path the MLP block on
h * (1 + w_l) (f32) with the row sums scaled by r before SiLU; h = bf16(h + bf16(down sums)).
`region_ideal()` keeps the bf16 boundaries but uses float64 sums and an exact rsqrt.
"""
import numpy as np

from gen.collectives import reduction_feeds
from ref import silu_table, vecmath  # noqa: F401  (vecmath: bf16 rounding)

F32 = np.float32
INV448 = F32(0.002232142857142857)
TWO16 = F32(65536.0)


# ---------------------------------------------------------------- FP8 E4M3FN
def e4m3_value(code):
    """Exact float32 value of E4M3FN codes (0x7F/0xFF NaN codes are excluded)."""
    c = np.asarray(code, np.int64)
    sign = np.where(c & 128, -1.0, 1.0)
    e, m = (c >> 3) & 15, c & 7
    mag = np.where(e == 0, (m / 8.0) * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    return (sign * mag).astype(F32)


_MAGS = e4m3_value(np.arange(127))          # magnitudes of codes 0..126 (ascending)


def e4m3_encode(v):
    """Original codec (fp8_codec.csl encode): saturate >= 448, binary-search, RNE."""
    v = np.asarray(v, F32)
    sign = ((v.view(np.uint32) >> 24) & 128).astype(np.int64)
    mag = np.abs(v).astype(F32)
    upper = np.searchsorted(_MAGS, mag, side="left")          # smallest code with value >= mag
    upper = np.minimum(upper, 126)
    before = np.maximum(upper - 1, 0)
    lower_d = (mag - _MAGS[before]).astype(F32)
    upper_d = (_MAGS[upper] - mag).astype(F32)
    pick_upper = (upper_d < lower_d) | ((upper_d == lower_d) & (upper % 2 == 0))
    code = np.where(pick_upper, upper, before)
    code = np.where(upper == 0, 0, code)
    code = np.where(mag >= F32(448.0), 126, code)
    return (sign | code).astype(np.int64)


def f16_operand(code):
    """Value of the kernel's f16 operand for a code: E4M3 value * 2^-8 (exact)."""
    return (e4m3_value(code) * F32(2.0 ** -8)).astype(F32)


def quantize_groups(v):
    """128-group dynamic quantization: (codes, per-element group scale)."""
    v = np.asarray(v, F32)
    g = v.reshape(-1, 128)
    amax = np.abs(g).max(axis=1).astype(F32)
    maximum = np.maximum(amax, F32(1e-10)).astype(F32)
    scale = (maximum * INV448).astype(F32)
    codes = e4m3_encode((g / scale[:, None]).astype(F32)).reshape(-1)
    return codes, scale


# ---------------------------------------------------------------- qwen_math.csl
def bf16(v):
    b = np.asarray(v, F32).view(np.uint32).astype(np.uint64)
    odd = (b >> 16) & 1
    return (((b + 0x7FFF + odd) >> 16) << 16).astype(np.uint32).view(F32)


def _exp_f32(x):
    x = F32(x)
    if x < F32(-87.3365447505531):
        return F32(0.0)
    if x > F32(88.72283905206835):
        return F32(np.inf)
    n = 0
    sel = x
    while sel < F32(-0.34657359027997265):
        sel = F32(sel + F32(0.6931471805599453)); n -= 1
    while sel > F32(0.34657359027997265):
        sel = F32(sel - F32(0.6931471805599453)); n += 1
    nf = F32(n)
    r = F32(F32(x - F32(nf * F32(0.693145751953125))) - F32(nf * F32(0.000001428606765330187)))
    p = F32(0.0000248015873015873)
    for c in (0.0001984126984126984, 0.001388888888888889, 0.008333333333333333, 0.041666666666666664,
              0.16666666666666666, 0.5, 1.0, 1.0):
        p = F32(F32(c) + F32(r * p))
    if n == 128:
        return F32(F32(p * F32(2.0)) * np.uint32(254 << 23).view(F32))
    return F32(p * np.uint32((n + 127) << 23).view(F32))


def _silu(x):
    x = F32(x)
    if x < F32(-80.0):
        return F32(F32(x * _exp_f32(F32(x + F32(44.3614195558365)))) * F32(0.00000000000000000005421010862427522))
    arg = x if x < F32(0.0) else F32(-x)
    e = _exp_f32(arg)
    sig = F32(e / F32(F32(1.0) + e)) if x < F32(0.0) else F32(F32(1.0) / F32(F32(1.0) + e))
    return F32(x * sig)


def silu_multiply(gate, up):
    g, u = bf16(gate), bf16(up)
    a = bf16(np.array([_silu(v) for v in g], F32))
    return bf16((a * u).astype(F32))


# ---------------------------------------------------------------- the slice
_SILU_TABLE = None


def _table():
    global _SILU_TABLE
    if _SILU_TABLE is None:
        _SILU_TABLE = silu_table.build_table()
    return _SILU_TABLE

def line_sum(coll, parts):
    """Sum along one reduction line in the device's f32 order (csl/lib/collectives.csl).

    coll: gen.collectives LineCollective (reduce); parts: {offset: f32 array} for every
    PE with a partial (a root with cfg own=False has none). Every PE emits
    (y + acc_in) + fwd_in; the root without a partial starts from its first input.
    Arrays may carry leading batch axes (all rows / columns share the pattern)."""
    feeds = reduction_feeds(coll)
    order = sorted(range(coll.length), key=lambda o: -abs(o - coll.root))   # inputs come from farther PEs
    val = {}
    for o in order:
        v = parts.get(o)
        for k in ("acc", "fwd"):
            if k in feeds[o]:
                w = val.pop(feeds[o][k])
                v = w if v is None else (v + w).astype(F32)
        val[o] = v
    return val[coll.root]


def engine_order(x, wg, wu, wd, sg, su, sd, W, H, plan=None, row_scale=None):
    """x: (16W,) f32; wg/wu: (32H, 16W) codes; wd: (16W, 32H) codes;
    sg/su: (32H/128, 16W/128) block scales; sd: (16W/128, 32H/128).
    plan: gen.mlp.SlicePlan of the compiled layout (default: edge roots, chains).
    row_scale: folded RMSNorm factor r; the row ends compute sums * r (f32) before SiLU.
    Returns y (16W,) and the intermediates (gate/up: the raw row sums)."""
    if plan is None:
        from gen.mlp import slice_plan
        plan = slice_plan(W, H, 1, "chain")
    qx, sx = quantize_groups(x)
    qxf = f16_operand(qx)                                   # (16W,)
    sx_el = np.repeat(sx, 128)

    def cell_partials(w_codes, q, rows_per, cols_per, blocks, s_in):
        """Per (row-block, col-block) partial sums in kernel order, scaled."""
        R, C = w_codes.shape
        wf = f16_operand(w_codes).reshape(R // rows_per, rows_per, C // cols_per, cols_per)
        qf = q.reshape(C // cols_per, cols_per)
        acc = np.zeros((R // rows_per, C // cols_per, rows_per), F32)
        for c in range(cols_per):                           # column order inside a cell
            acc = (acc + (wf[:, :, :, c].transpose(0, 2, 1) * qf[None, :, c, None]).astype(F32)).astype(F32)
        rb = (np.arange(R // rows_per) * rows_per) // 128
        cb = (np.arange(C // cols_per) * cols_per) // 128
        s_in_cell = s_in.reshape(C // cols_per, cols_per)[:, 0]
        factor = ((s_in_cell[None, :] * blocks[rb][:, cb]).astype(F32) * TWO16).astype(F32)
        return (acc * factor[:, :, None]).astype(F32)       # (row tiles, col tiles, rows)

    # gate/up: row tiles = H (32 rows each), col tiles = W (16 inputs each); every row sums
    # its W cells (column j at x = cell_x(j)) to the row end in the A.reduce order
    def row_reduce(parts):
        line = {plan.cell_x(j): parts[:, j, :] for j in range(W)}
        return line_sum(plan.colls["A.reduce"], line).reshape(-1)

    gate = row_reduce(cell_partials(wg, qxf, 32, 16, sg, sx_el))
    up = row_reduce(cell_partials(wu, qxf, 32, 16, su, sx_el))
    if row_scale is None:
        p, _ = silu_table.silu_mul(gate, up, _table())       # csl/lib/vecmath.csl silu_mul_table
    else:                                                    # csl/mlp/rowend.csl: sums *= r first
        r = F32(row_scale)
        p, _ = silu_table.silu_mul((gate * r).astype(F32), (up * r).astype(F32), _table())

    qp, sp = quantize_groups(p)
    qpf = f16_operand(qp)
    sp_el = np.repeat(sp, 128)
    # down: row tiles = W (16 outputs each, column j), col tiles = H (32 inputs each, row i);
    # every column sums its H cells (row i at y = cell_y(i)) to the head in the B.reduce order
    parts = cell_partials(wd, qpf, 16, 32, sd, sp_el)          # (W, H, 16)
    line = {plan.cell_y(i): parts[:, i, :] for i in range(H)}
    total = line_sum(plan.colls["B.reduce"], line)
    return bf16(total.reshape(-1)), dict(gate=gate, up=up, p=p, down=total.reshape(-1))


def ideal(x, wg, wu, wd, sg, su, sd):
    """Same quantized operands, float64 accumulation, original block-scale placement."""
    qx, sx = quantize_groups(x)
    def mm(codes, q, sq, blocks):
        R, C = codes.shape
        w = e4m3_value(codes).astype(np.float64) * np.repeat(np.repeat(blocks, 128, 0), 128, 1)[:R, :C]
        return w @ (e4m3_value(q).astype(np.float64) * np.repeat(sq, 128))
    gate, up = mm(wg, qx, sx, sg), mm(wu, qx, sx, su)
    p = silu_multiply(gate.astype(F32), up.astype(F32))
    qp, sp = quantize_groups(p)
    return mm(wd, qp, sp, sd)


# ---------------------------------------------------------------- multi-layer region
EPS = F32(1e-6)


def norm_factor(h, plan):
    """r = rsqrt(mean(h^2) + eps) in device order (csl/lib/headnorm.csl): per-head halving
    sum of squares, the norm.reduce graph, f32 division by D, + eps, Newton rsqrt."""
    from ref.gdn import rsqrt_newton
    from gen.mlp import NEWTON, RSQRT_MAGIC
    W = plan.W
    sq = (h * h).astype(F32).reshape(W, 16)
    for half in (8, 4, 2, 1):                               # sq[0:half] += sq[half:2 half]
        sq[:, :half] = (sq[:, :half] + sq[:, half:2 * half]).astype(F32)
    parts = {plan.cell_x(j): sq[j, 0] for j in range(W)}    # head j sits at x = cell_x(j)
    total = line_sum(plan.colls["norm.reduce"], parts)
    return rsqrt_newton(F32(F32(total / F32(16 * W)) + EPS), NEWTON, RSQRT_MAGIC)


def norm_order(h, w1, plan):
    """Exact head-row RMSNorm: returns n = bf16((h * r) * w1) (16W,) and r."""
    r = norm_factor(h, plan)
    return bf16(((h * r).astype(F32) * w1).astype(F32)), r


def region_order(inp, plan):
    """inp: tests/mlp_slice_data.make_region_inputs; plan: gen.mlp.SlicePlan (L blocks, P
    positions, exact or folded RMSNorm). Positions are independent residual streams that
    share the weights. Returns the final h (P, 16W) and, per position, block 0's
    intermediates (a: the A input, gate/up raw row sums, down sums).
      exact : a = bf16((h * r) * (1 + w)), row ends SiLU the sums
      folded: a = h * (1 + w) (f32), row ends SiLU sums * r (f32)"""
    W, H = plan.W, plan.H
    hs = np.asarray(inp["h0"], F32).reshape(plan.P, 16 * W)
    finals, firsts = [], []
    for pos in range(plan.P):
        h = hs[pos].copy()
        first = None
        for l in range(plan.L):
            d = inp["layers"][l]
            if plan.fold:
                a = (h * inp["w1"][l]).astype(F32)
                r = norm_factor(h, plan)
                _, aux = engine_order(a, d["wg"], d["wu"], d["wd"], d["sg"], d["su"], d["sd"], W, H, plan,
                                      row_scale=r)
            else:
                a, _ = norm_order(h, inp["w1"][l], plan)
                _, aux = engine_order(a, d["wg"], d["wu"], d["wd"], d["sg"], d["su"], d["sd"], W, H, plan)
            if l == 0:
                first = dict(aux, a=a)
            h = bf16((h + bf16(aux["down"])).astype(F32))
        finals.append(h)
        firsts.append(first)
    return np.stack(finals), firsts


def region_ideal(inp, L):
    """bf16 boundaries as the model (residual, norm output, MLP output); float64 inside.
    Returns (P, 16W)."""
    out = []
    for h0 in np.asarray(inp["h0"], F32).reshape(-1, inp["layers"][0]["x"].size):
        h = h0.copy()
        for l in range(L):
            d = inp["layers"][l]
            hd = h.astype(np.float64)
            n = bf16((hd / np.sqrt(np.mean(hd * hd) + 1e-6) * inp["w1"][l]).astype(F32))
            y = ideal(n, d["wg"], d["wu"], d["wd"], d["sg"], d["su"], d["sd"])
            h = bf16((h + bf16(y.astype(F32))).astype(F32))
        out.append(h)
    return np.stack(out)
