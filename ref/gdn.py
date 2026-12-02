"""Numpy references for the Gated DeltaNet recurrence of one value head (csl/gdn/state.csl).

Semantics follow Transformers `modeling_qwen3_5.py` (decode path):
`torch_recurrent_gated_delta_rule` (f32 state, q/k L2-normalized, q scaled by 1/sqrt(128),
output cast to bf16) and `Qwen3_5RMSNormGated` (variance of the bf16 output in f32,
x*rsqrt(var+eps) rounded to bf16, times the bf16 weight -> bf16, times silu(z) in f32 -> bf16).

* `make_inputs`       synthetic token inputs with the model's dtypes and value ranges, and a
                      warmed-up f32 initial state
* `engine_order`      bit-exact emulation of the kernel: the f32 operations of state.csl in
                      its order (interleaved accumulators, o from the old state, chain
                      reductions, Newton rsqrt, integer bf16 rounding)
* `transformers_f64`  the Transformers formula in float64 without roundings (the accuracy reference)
* `transformers_f32`  the Transformers formula with its dtypes (f32 state, bf16 roundings of the
                      norm), numpy summation order: the f32 baseline error
* `BandVersions`      streamed verify (docs/mtp.md §4.3): one band's state as the region programs keep it,
                      k + 1 versions of S and conv input rings of k + 3 positions, slot = position mod size
                      (csl/gdn/region_state.csl, csl/gdn/conv_ring.csl); `conv_ring_rows`, `state_ring`: the
                      host upload layout of a band state at a first position t0
"""
import numpy as np

F = np.float32
D64 = np.float64
KD = VD = 128
EPS = 1e-6
U32 = np.uint32


def round_bf16(x):
    """Round-to-nearest-even to bf16 precision on the f32 bit pattern (state.csl round_bf16)."""
    b = np.asarray(x, F).view(U32)
    r = (b + U32(0x7FFF) + ((b >> U32(16)) & U32(1))) & U32(0xFFFF0000)
    return r.astype(U32).view(F)


def silu64(x):
    x = np.asarray(x, D64)
    return x / (1.0 + np.exp(-x))


# ----------------------------------------------------------------------------- inputs

def make_inputs(T, seed=0, warmup=32, A=2.0, dt=0.05):
    """T measured token steps after `warmup` steps that only build the initial state.

    q_raw, k_raw, v, z, a, b are bf16 (projection / conv outputs); q, k are L2-normalized in
    f32 and q is scaled by 1/sqrt(128); decay = exp(g), g = -A * softplus(a + dt_bias) with
    dt_bias = softplus^-1(dt) (f32); beta = bf16(sigmoid(b)); gate = silu(z) (f32); the norm
    weight is bf16. kq = k.q is formed upstream (here: float64 dot rounded to f32).
    """
    rng = np.random.default_rng(seed)
    n = warmup + T

    def bf(x):
        return round_bf16(np.asarray(x, F))

    q_raw, k_raw = bf(rng.normal(0, 1, (n, KD))), bf(rng.normal(0, 1, (n, KD)))
    v = bf(rng.normal(0, 1, (n, VD)))
    a, b = bf(rng.normal(0, 0.5, n)), bf(rng.normal(0, 1, n))
    z = bf(rng.normal(0, 1, (n, VD)))

    def l2(x):
        return (x * (F(1) / np.sqrt((x * x).sum(-1, dtype=F) + F(EPS)))[:, None]).astype(F)

    q = (l2(q_raw) / F(KD ** 0.5)).astype(F)
    k = l2(k_raw)
    dt_bias = F(np.log(np.expm1(dt)))
    g = (-F(A) * np.log1p(np.exp((a + dt_bias).astype(F))).astype(F)).astype(F)
    decay = np.exp(g).astype(F)
    beta = bf((F(1) / (F(1) + np.exp(-b))).astype(F))
    kq = np.einsum("tk,tk->t", k.astype(D64), q.astype(D64)).astype(F)
    gate = (z / (F(1) + np.exp(-z))).astype(F)
    weight = bf(rng.normal(1.0, 0.2, VD))
    S = np.zeros((KD, VD), D64)
    for t in range(warmup):
        S, _ = _step64(S, q[t], k[t], v[t], decay[t], beta[t])
    sl = slice(warmup, n)
    return dict(S0=S.astype(F), q=q[sl], k=k[sl], v=v[sl], decay=decay[sl], beta=beta[sl], kq=kq[sl],
                z=z[sl], gate=gate[sl], weight=weight, T=T)


def _step64(S, q, k, v, decay, beta):
    S = S * D64(decay)
    kv = S.T @ k.astype(D64)
    delta = (v.astype(D64) - kv) * D64(beta)
    S = S + np.outer(k.astype(D64), delta)
    return S, S.T @ q.astype(D64)


# ----------------------------------------------------------------------------- references

def transformers_f64(inp):
    """o (T, VD), normed output o_n (T, VD) and final state, all float64, no roundings."""
    S = inp["S0"].astype(D64)
    os_, ons = [], []
    for t in range(inp["T"]):
        S, o = _step64(S, inp["q"][t], inp["k"][t], inp["v"][t], inp["decay"][t], inp["beta"][t])
        r = 1.0 / np.sqrt(np.mean(o * o) + EPS)
        os_.append(o)
        ons.append(o * r * inp["weight"].astype(D64) * silu64(inp["z"][t]))
    return np.array(os_), np.array(ons), S


def norm_f32(o, weight, gate):
    """Qwen3_5RMSNormGated with the Transformers dtypes on a bf16 input o (f32 values)."""
    var = np.mean(o * o, dtype=F)
    r = (F(1) / np.sqrt(var + F(EPS))).astype(F)
    n = round_bf16((o * r).astype(F))
    w = round_bf16((weight * n).astype(F))
    return round_bf16((w * gate).astype(F))


def transformers_f32(inp):
    """torch_recurrent_gated_delta_rule in f32 (numpy summation order) + the bf16 norm chain."""
    S = inp["S0"].copy()
    os_, ons = [], []
    for t in range(inp["T"]):
        q, k, v = inp["q"][t], inp["k"][t], inp["v"][t]
        S = (S * inp["decay"][t]).astype(F)
        kv = (S * k[:, None]).astype(F).sum(0, dtype=F)
        delta = ((v - kv).astype(F) * inp["beta"][t]).astype(F)
        S = (S + (k[:, None] * delta[None, :]).astype(F)).astype(F)
        o = (S * q[:, None]).astype(F).sum(0, dtype=F)
        os_.append(o)
        ons.append(norm_f32(round_bf16(o), inp["weight"], inp["gate"][t]))
    return np.array(os_), np.array(ons), S


def rsqrt_newton(x, newton=3, magic=0x5F3759DF):
    """state.csl rsqrt: bit-trick start, `newton` steps y <- y (1.5 - (x/2) y^2), f32 ops."""
    x = F(x)
    y = (U32(magic) - (np.array(x, F).view(U32) >> U32(1))).astype(U32).view(F)
    h = F(x * F(0.5))
    for _ in range(newton):
        yy = F(y * y)
        hyy = F(h * yy)
        c = F(F(1.5) - hyy)
        y = F(y * c)
    return F(y)


def chain_reduce(y, root):
    """Sum over the last axis in the order of the collectives.csl chain with its root at `root`:
    each arm runs from its far end toward the root (s = y_o + s); the root adds the low arm
    (offsets < root) first, then the high arm."""
    y = np.asarray(y, F)
    N = y.shape[-1]
    total = y[..., root].copy()
    for lo, hi, step in ((0, root - 1, 1), (N - 1, root + 1, -1)):
        if (hi - lo) * step < 0:
            continue
        s = y[..., lo].copy()
        for o in range(lo + step, hi + step, step):
            s = (y[..., o] + s).astype(F)
        total = (total + s).astype(F)
    return total


def engine_order(inp, C, R, VB, nacc=8, newton=3, magic=0x5F3759DF, eps=EPS, root=(0, 0)):
    """Bit-exact emulation of csl/gdn/state.csl (+ the feeders' FP8 quantization) for a C x R
    block with VB columns per PE.

    Per PE the products of key row i are laid out (k, q) x VB; NACC interleaved accumulators
    give, for each dot product, A = NACC / (2 VB) partial sums over rows i = a (mod A) in
    increasing i, combined in order a = 0..A-1 starting from 0. k and q may be un-normalized:
    inp["rk"], inp["sq"] (default 1) scale the dot products (Sk = r_k (S.k), Sq = s_q (S.q)) and
    the update (S += k (r_k delta)). The sum of squares of bf16(o) is summed per PE over its
    VB columns, then chain-reduced along each state row to the root column and along that
    column to the norm root `root` = (column, row) (`chain_reduce`). The FP8 scale is
    fp8.group_scale(max |o_n|) over the head and every feeder quantizes its row
    (E4M3FN(o_n / scale), exact vLLM semantics).
    Returns dict: o (T, VD) f32, on (T, VD) bf16 values, S (KD, VD), r (T,), scale (T,),
    q16 (T, VD) uint16 kernel operands, codes (T, VD) uint8.
    """
    from ref import fp8
    A = nacc // (2 * VB)
    S = inp["S0"].copy()
    w = inp["weight"]
    T = inp["T"]
    rk_all = inp.get("rk", np.ones(T, F))
    sq_all = inp.get("sq", np.ones(T, F))
    out = {k_: [] for k_ in ("o", "on", "r", "scale", "q16", "codes")}

    def dot(x):
        p = (S * x[:, None]).astype(F)
        acc = np.zeros((A, VD), F)
        for n in range(KD // A):
            acc = (acc + p[n * A:(n + 1) * A]).astype(F)
        s = np.zeros(VD, F)
        for a in range(A):
            s = (s + acc[a]).astype(F)
        return s

    for t in range(T):
        q, k, v = inp["q"][t], inp["k"][t], inp["v"][t]
        dec, beta, kq = F(inp["decay"][t]), F(inp["beta"][t]), F(inp["kq"][t])
        rk, sqs = F(rk_all[t]), F(sq_all[t])
        sk = (rk * dot(k)).astype(F)
        sq = (sqs * dot(q)).astype(F)
        pred = (dec * sk).astype(F)
        delta = ((v - pred).astype(F) * beta).astype(F)
        o = ((dec * sq).astype(F) + (kq * delta).astype(F)).astype(F)
        ob = round_bf16(o)
        # per-PE partials (v = (r C + c) VB + j), row chains, column chain
        pe = (ob * ob).astype(F).reshape(R, C, VB)
        part = np.zeros((R, C), F)
        for j in range(VB):
            part = (part + pe[:, :, j]).astype(F)
        total = chain_reduce(chain_reduce(part, root[0]), root[1])
        rr = rsqrt_newton(F(F(total * F(1.0 / KD)) + F(eps)), newton, magic)
        n = round_bf16((ob * rr).astype(F))
        wn = round_bf16((w * n).astype(F))
        on = round_bf16((wn * inp["gate"][t]).astype(F))
        scale = fp8.group_scale(fp8.absmax(on))
        codes = fp8.quantize(on, scale)
        for k_, v_ in (("o", o), ("on", on), ("r", rr), ("scale", scale), ("codes", codes),
                       ("q16", fp8.f16_bits(codes))):
            out[k_].append(v_)
        dk = (rk * delta).astype(F)
        S = (S * dec).astype(F)
        S = (S + (k[:, None] * dk[None, :]).astype(F)).astype(F)
    res = {k_: np.array(v_) for k_, v_ in out.items()}
    res["S"] = S
    return res


# ----------------------------------------------------------------------------- metrics

def errors(x, ref, steps=True):
    """Worst step of max |x - ref| / max |ref|, and the worst elementwise relative error over
    elements with |ref| >= 1e-3 max |ref| (tiny outputs excluded). steps=False: one array."""
    x, ref = np.asarray(x, D64), np.asarray(ref, D64)
    if not steps:
        x, ref = x[None], ref[None]
    x, ref = x.reshape(len(x), -1), ref.reshape(len(ref), -1)
    scale = np.max(np.abs(ref), axis=1, keepdims=True)
    err = np.abs(x - ref)
    big = np.abs(ref) >= 1e-3 * scale
    return dict(max_abs_over_max_ref=float(np.max(np.max(err, axis=1, keepdims=True) / scale)),
                max_rel_elem=float(np.max(err[big] / np.abs(ref)[big])))


# ============================================================================= key-head band
# Row-end preprocessing of one key head and its NH value heads (csl/gdn/rowend_*.csl) feeding
# NH state blocks (gen/gdn_band.py). Semantics: Qwen3_5GatedDeltaNet.forward (decode path):
# in-projection outputs are bf16; causal_conv1d_update + SiLU on q, k, v (bf16 out); q, k
# L2-normalized in f32 (q / sqrt(128)); beta = sigmoid(b) (bf16); g = -exp(A_log) softplus(a + dt_bias),
# decay = exp(g) (f32); the norm gate is silu(z) in f32.

NH = 3          # value heads per key head
NSEG = 8        # q/k row ends (16 channels each)
SEG = 16
KW = 4          # conv kernel
INV_SQRT_KD = F(1.0 / np.sqrt(KD))
TINY = F(2.0 ** -126)


def _ftz(x):
    x = np.asarray(x, F)
    return np.where(np.abs(x) < TINY, F(0.0) * np.sign(x), x).astype(F)


def gate_table():
    """f32 silu(z) for every bf16 z with |z| in [2^-9, 96) (rowend_vz.csl gtab), correctly rounded
    from float64, values below the normal range flushed to signed zero (as the PE would)."""
    from ref import silu_table as st
    t = np.zeros(st.SIZE, F)
    for sign in (0, 1):
        m = np.arange(st.LO, st.HI, dtype=np.uint32)
        z = (((sign << 15) | m) << 16).astype(np.uint32).view(F)
        t[sign * st.SPAN:(sign + 1) * st.SPAN] = _ftz(silu64(z).astype(F))
    return t


def gate_f32(zb, table):
    """rowend_vz.csl gate_of for bf16 values zb (f32 array): table inside [2^-9, 96), z (1/2 + z/4)
    below (signed zero under 2^-125), z for z >= 96, -0 for z <= -96."""
    from ref import silu_table as st
    zb = np.asarray(zb, F)
    h = (zb.view(U32) >> U32(16)).astype(np.int64)
    m, neg = h & 0x7FFF, (h >> 15) & 1
    inside = (m >= st.LO) & (m < st.HI)
    tab = table[np.where(inside, (m - st.LO) + neg * st.SPAN, 0)]
    s = _ftz(F(0.25) * zb)
    small = _ftz(zb * _ftz(F(0.5) + s))
    small = np.where(m < 0x0100, (np.uint32(0) | ((h & 0x8000) << 16).astype(U32)).view(F), small)
    big = np.where(neg == 1, F(-0.0), zb)
    return np.where(inside, tab, np.where(m < st.LO, small, big)).astype(F)


def qm_exp(x):
    from ref.mlp_slice import _exp_f32
    return _exp_f32(F(x))


def qm_sigmoid(x):
    """csl/mlp/qwen_math.csl sigmoid in f32."""
    x = F(x)
    e = qm_exp(x if x < F(0) else F(-x))
    return F(e / F(F(1) + e)) if x < F(0) else F(F(1) / F(F(1) + e))


def qm_softplus(x):
    """csl/mlp/qwen_math.csl softplus in f32 (2 atanh(e / (2 + e)) series)."""
    x = F(x)
    if x > F(20):
        return x
    neg, pos = (x, F(0)) if x < F(0) else (F(-x), x)
    e = qm_exp(neg)
    ratio = F(e / F(F(2) + e))
    square = F(ratio * ratio)
    term, total = ratio, ratio
    for i in range(6):
        term = F(term * square)
        total = F(total + F(term / F(2 * i + 3)))
    return F(pos + F(F(2) * total))


# csl/gdn/gates.csl (division-free scalar beta / decay), bit for bit
_G_LOG2E, _G_RND = F(1.4426950408889634), F(12582912.0)
_G_E = [F(c) for c in (1.0, 0.5, 0.16666666666666666, 0.041666666666666664, 0.008333333333333333,
                       0.001388888888888889, 0.0001984126984126984)]
_G_LN2 = (F(0.693145751953125), F(0.000001428606765330187))
_G_S = [F(c) for c in (0.3333333333333333, 0.2, 0.14285714285714285, 0.1111111111111111, 0.09090909090909091,
                       0.07692307692307693)]


def exp_neg(v):
    """gates.csl exp_neg: exp(v) for v <= 0 (v clamped at -86.64), Cody-Waite + degree-7 Taylor."""
    v = max(F(v), F(-86.64))
    t = F(F(v * _G_LOG2E) + _G_RND)
    nf = F(t - _G_RND)
    r = F(F(v - F(nf * _G_LN2[0])) - F(nf * _G_LN2[1]))
    p = _G_E[6]
    for c in (_G_E[5], _G_E[4], _G_E[3], _G_E[2], _G_E[1], _G_E[0], F(1.0)):
        p = F(F(p * r) + c)
    n = int(np.array(t, F).view(np.int32)) - int(np.array(_G_RND, F).view(np.int32))
    scale = np.array((n + 127) << 23, np.uint32).view(F)
    return F(p * scale)


def recip12(d):
    d = F(d)
    y = F(F(F(-0.47058823529411764) * d) + F(1.411764705882353))
    for _ in range(3):
        y = F(y * F(F(2.0) - F(d * y)))
    return y


def sigmoid_f(b):
    b = F(b)
    e = exp_neg(F(-abs(b)))
    r = recip12(F(F(1.0) + e))
    return F(e * r) if b < F(0) else r


def softplus_f(x):
    x = F(x)
    e = exp_neg(F(-abs(x)))
    h = F(F(0.5) * e)
    s = F(h * recip12(F(F(1.0) + h)))
    t = F(s * s)
    p = _G_S[5]
    for c in (_G_S[4], _G_S[3], _G_S[2], _G_S[1], _G_S[0], F(1.0)):
        p = F(F(p * t) + c)
    l_ = F(F(s * p) * F(2.0))
    m = x if x > F(0) else F(0)
    return F(m + l_)


def make_band_inputs(T, seed=0, warmup=8):
    """In-projection f32 sums of one key head band for T measured steps, its parameters (bf16 conv
    weights, A_log, dt_bias, norm weight) and the state after `warmup` steps of the engine order
    (conv history and the three heads' S)."""
    rng = np.random.default_rng(seed)
    n = warmup + T

    def bf(x):
        return round_bf16(np.asarray(x, F))

    p = dict(cw_q=bf(rng.normal(0, 0.35, (KW, KD))), cw_k=bf(rng.normal(0, 0.35, (KW, KD))),
             cw_v=bf(rng.normal(0, 0.35, (NH, KW, VD))),
             A_log=bf(np.log(rng.uniform(1.0, 8.0, NH))), dt_bias=bf(np.log(np.expm1(rng.uniform(0.02, 0.1, NH)))),
             weight=bf(rng.normal(1.0, 0.2, VD)))
    sums = dict(q=rng.normal(0, 1, (n, KD)).astype(F), k=rng.normal(0, 1, (n, KD)).astype(F),
                v=rng.normal(0, 1, (n, NH, VD)).astype(F), z=rng.normal(0, 1, (n, NH, VD)).astype(F),
                b=rng.normal(0, 1, (n, NH)).astype(F), a=rng.normal(0, 0.5, (n, NH)).astype(F))
    state = dict(hq=np.zeros((KW - 1, KD), F), hk=np.zeros((KW - 1, KD), F), hv=np.zeros((NH, KW - 1, VD), F),
                 S=np.zeros((NH, KD, VD), F))
    if warmup:
        w = band_engine(dict(p, sums={k_: v_[:warmup] for k_, v_ in sums.items()}, T=warmup, **state))
        state = w["final"]
    return dict(p, sums={k_: v_[warmup:] for k_, v_ in sums.items()}, T=T, **state)


def _conv_engine(hist, x, cw):
    """bf16( sum_j window[j] * cw[j] ) with f32 products and sums in tap order from 0."""
    win = np.concatenate([hist, x[None]], 0)
    acc = np.zeros(x.shape, F)
    for j in range(KW):
        acc = (acc + (win[j] * cw[j]).astype(F)).astype(F)
    return round_bf16(acc), win[1:]


def _silu_bf16(x):
    from ref import silu_table as st
    table = _silu_tab()
    return ((st.lookup(np.asarray(x, F).view(U32) >> U32(16), table).astype(U32)) << U32(16)).astype(U32).view(F)


_SILU_TAB, _GATE_TAB = None, None


def _silu_tab():
    global _SILU_TAB
    if _SILU_TAB is None:
        from ref import silu_table as st
        _SILU_TAB = st.build_table()
    return _SILU_TAB


def _gate_tab():
    global _GATE_TAB
    if _GATE_TAB is None:
        _GATE_TAB = gate_table()
    return _GATE_TAB


def band_engine(inp, root=(8, 4)):
    """Bit-exact emulation of the band: row ends (rowend_qk/vz/ba.csl) + 3 state blocks (engine_order).
    Returns per-step intermediates and per-head engine outputs; "final" holds the conv history and S."""
    T, s = inp["T"], inp["sums"]
    hq, hk, hv = inp["hq"].copy(), inp["hk"].copy(), inp["hv"].copy()
    rec = {k_: [] for k_ in ("ks", "qs", "vs", "gate", "parts", "spk")}
    neg_a = np.array([F(-qm_exp(a)) for a in inp["A_log"]], F)
    for t in range(T):
        ck, hk = _conv_engine(hk, round_bf16(s["k"][t]), inp["cw_k"])
        cq, hq = _conv_engine(hq, round_bf16(s["q"][t]), inp["cw_q"])
        ks, qs = _silu_bf16(ck), _silu_bf16(cq)
        vs, hv_new = [], []
        for h in range(NH):
            cv, hh = _conv_engine(hv[h], round_bf16(s["v"][t, h]), inp["cw_v"][h])
            vs.append(_silu_bf16(cv))
            hv_new.append(hh)
        hv = np.array(hv_new)
        gate = gate_f32(round_bf16(s["z"][t]), _gate_tab())
        # q/k row ends: partial [sum k^2, sum q^2, sum k q] over 16 channels, chain to the b/a row end
        parts = np.zeros((NSEG, 3), F)
        for i in range(NSEG):
            kk, qq = ks[SEG * i:SEG * (i + 1)], qs[SEG * i:SEG * (i + 1)]
            pr = np.stack([(kk * kk).astype(F), (qq * qq).astype(F), (kk * qq).astype(F)], 1)
            for c in range(SEG):
                parts[i] = (parts[i] + pr[c]).astype(F)
        tot = chain_reduce(np.concatenate([parts.T, np.zeros((3, 1), F)], 1), NSEG)
        rk = rsqrt_newton(F(tot[0] + F(EPS)))
        rq = rsqrt_newton(F(tot[1] + F(EPS)))
        sq = F(rq * INV_SQRT_KD)
        kq = F(F(tot[2] * sq) * rk)
        beta = np.zeros(NH, F)
        decay = np.zeros(NH, F)
        for h in range(NH):
            beta[h] = round_bf16(sigmoid_f(round_bf16(s["b"][t, h])))
            sp = softplus_f(F(round_bf16(s["a"][t, h]) + inp["dt_bias"][h]))
            decay[h] = exp_neg(F(neg_a[h] * sp))
        spk = np.concatenate([[rk, sq, kq], beta, decay]).astype(F)
        for k_, v_ in (("ks", ks), ("qs", qs), ("vs", np.array(vs)), ("gate", gate), ("parts", parts), ("spk", spk)):
            rec[k_].append(v_)
    rec = {k_: np.array(v_) for k_, v_ in rec.items()}
    heads, S_out = [], []
    for h in range(NH):
        e = engine_order(dict(S0=inp["S"][h], q=rec["qs"], k=rec["ks"], v=rec["vs"][:, h], decay=rec["spk"][:, 3 + NH + h],
                              beta=rec["spk"][:, 3 + h], kq=rec["spk"][:, 2], rk=rec["spk"][:, 0], sq=rec["spk"][:, 1],
                              gate=rec["gate"][:, h], weight=inp["weight"], T=T), 16, 8, 1, root=root)
        heads.append(e)
        S_out.append(e["S"])
    rec["heads"] = heads
    rec["final"] = dict(hq=hq, hk=hk, hv=hv, S=np.array(S_out))
    return rec


def band_transformers(inp):
    """The Transformers chain with its dtypes (numpy order; conv summed in float64 then bf16, f32 SiLU,
    sigmoid, softplus, exp correctly rounded from float64), plus vLLM FP8 quantization of o_n."""
    from ref import fp8
    T, s = inp["T"], inp["sums"]
    hq, hk, hv = inp["hq"].copy(), inp["hk"].copy(), inp["hv"].copy()

    def conv(hist, x, cw):
        win = np.concatenate([hist, x[None]], 0)
        return round_bf16((win.astype(D64) * cw.astype(D64)).sum(0).astype(F)), win[1:]

    def silu_bf(x):
        return round_bf16(silu64(x).astype(F))

    def l2(x):
        return (x * (F(1) / np.sqrt(F(np.sum(x * x, dtype=F)) + F(EPS)))).astype(F)

    rec = {k_: [] for k_ in ("ks", "qs", "vs", "k", "q", "beta", "decay", "gate")}
    A = np.exp(inp["A_log"].astype(D64)).astype(F)
    for t in range(T):
        ck, hk = conv(hk, round_bf16(s["k"][t]), inp["cw_k"])
        cq, hq = conv(hq, round_bf16(s["q"][t]), inp["cw_q"])
        ks, qs = silu_bf(ck), silu_bf(cq)
        vs, hv_new = [], []
        for h in range(NH):
            cv, hh = conv(hv[h], round_bf16(s["v"][t, h]), inp["cw_v"][h])
            vs.append(silu_bf(cv))
            hv_new.append(hh)
        hv = np.array(hv_new)
        b, a = round_bf16(s["b"][t]), round_bf16(s["a"][t])
        x = (a + inp["dt_bias"]).astype(F)
        sp = np.where(x > 20, x, np.log1p(np.exp(x.astype(D64)))).astype(F)
        g = (-A * sp).astype(F)
        for k_, v_ in (("ks", ks), ("qs", qs), ("vs", np.array(vs)), ("k", l2(ks)),
                       ("q", (l2(qs) / F(np.sqrt(KD))).astype(F)),
                       ("beta", round_bf16((1.0 / (1.0 + np.exp(-b.astype(D64)))).astype(F))),
                       ("decay", np.exp(g.astype(D64)).astype(F)),
                       ("gate", silu64(round_bf16(s["z"][t])).astype(F))):
            rec[k_].append(v_)
    rec = {k_: np.array(v_) for k_, v_ in rec.items()}
    heads = []
    for h in range(NH):
        hin = dict(S0=inp["S"][h], q=rec["q"], k=rec["k"], v=rec["vs"][:, h], decay=rec["decay"][:, h],
                   beta=rec["beta"][:, h], gate=rec["gate"][:, h], weight=inp["weight"], T=T,
                   z=round_bf16(s["z"][:, h]))
        o32, on32, S32 = transformers_f32(hin)
        o64, on64, S64 = transformers_f64(hin)
        scale = np.array([fp8.group_scale(fp8.absmax(x)) for x in on32])
        codes = np.array([fp8.quantize(x, sc_) for x, sc_ in zip(on32, scale)])
        heads.append(dict(o=o32, on=on32, S=S32, o64=o64, on64=on64, S64=S64, scale=scale, codes=codes))
    rec["heads"] = heads
    return rec


# ---------------------------------------------------------------- state versions (streamed verify)
def ring_sizes(k):
    """(state versions, conv input ring rows) for k drafts in flight (= gen/region_band.ring_sizes)."""
    return k + 1, k + 3


def conv_ring_rows(hist, t0, NC):
    """A conv history (..., KW - 1, ch) of the inputs of t0 - 3 .. t0 - 1 (oldest first) as ring rows
    (..., NC, ch): the input of position q in row q mod NC (negative q: rows NC - 3 .. NC - 1)."""
    hist = np.asarray(hist, F)
    out = np.zeros(hist.shape[:-2] + (NC, hist.shape[-1]), F)
    for j in range(KW - 1):
        out[..., (t0 - (KW - 1) + j) % NC, :] = hist[..., j, :]
    return out


def state_ring(S, t0, NV):
    """A state (..., n), the one after position t0 - 1, as NV versions (..., NV, n): slot (t0 - 1) mod NV,
    zeros elsewhere (the host upload layout of csl/gdn/region_state.csl's S per layer)."""
    S = np.asarray(S, F)
    out = np.zeros(S.shape[:-1] + (NV, S.shape[-1]), F)
    out[..., (t0 - 1) % NV, :] = S
    return out


class BandVersions:
    """One GDN band's state over positions as the region programs keep it (bit-exact contents):

      S       (NV, NH, KD, VD)  slot p mod NV = the state after position p (region_state.csl)
      cq, ck  (NC, KD), cv (NH, NC, VD)   slot p mod NC = the bf16 conv input of position p (conv_ring.csl)

    `band_state(p)` is band_engine's state for a step at p: S of p - 1, the inputs of p - 3 .. p - 1; at
    p = 0 the device zeroes the read version and the conv rings first (a new conversation), and so does
    this model. `store(p, final)` keeps band_engine's final state of the step at p. Stale positions after a
    rejected draft are stored like any other: the next pass at q + 1 reads only slots of q - 2 .. q."""

    def __init__(self, k, state=None, t0=0):
        self.NV, self.NC = ring_sizes(k)
        self.S = np.zeros((self.NV, NH, KD, VD), F)
        self.cq, self.ck = np.zeros((self.NC, KD), F), np.zeros((self.NC, KD), F)
        self.cv = np.zeros((NH, self.NC, VD), F)
        if state is not None:
            self.S[(t0 - 1) % self.NV] = state["S"]
            self.cq, self.ck = conv_ring_rows(state["hq"], t0, self.NC), conv_ring_rows(state["hk"], t0, self.NC)
            self.cv = conv_ring_rows(state["hv"], t0, self.NC)

    def band_state(self, p):
        if p == 0:
            self.S[(p - 1) % self.NV] = 0
            self.cq[:], self.ck[:], self.cv[:] = 0, 0, 0
        rows = [(p - (KW - 1) + j) % self.NC for j in range(KW - 1)]
        return dict(S=self.S[(p - 1) % self.NV].copy(), hq=self.cq[rows].copy(), hk=self.ck[rows].copy(),
                    hv=self.cv[:, rows].copy())

    def store(self, p, final):
        self.S[p % self.NV] = final["S"]
        self.cq[p % self.NC], self.ck[p % self.NC] = final["hq"][-1], final["hk"][-1]
        self.cv[:, p % self.NC] = final["hv"][:, -1]
