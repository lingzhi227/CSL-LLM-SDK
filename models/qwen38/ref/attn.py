"""Decode-step attention core of one KV group: numpy references.

* `engine_order`  bit-exact emulation of csl/attn/*.csl: the f16 cache and q, @fmachs order of
                  the partial scores, the generated row/column reduction orders
                  (gen/collectives.py routes), the halving trees, exp_shift, and the eager dtype
                  chain: bf16 scores, r = 1/l (Newton at the l root) broadcast before PV, bf16
                  probabilities p = bf16(e·r) carried as f16 2^PSHIFT·p, o = bf16(acc·2^-PSHIFT).
* `transformers_f64`   softmax(q·K^T·scale)·V of the same bf16 inputs in float64 (no rounding).
* `eager_bf16`         the Transformers eager dtype chain (bf16 model): s = bf16(q·k) · scale,
                       softmax in f32, p = bf16(p), o = bf16(p·V) (f32 accumulation).
* `make_inputs`        bf16 q (6 heads), k, v with a realistic score spread.

Every f32 op of the engine is one numpy float32 op (round to nearest even); `_ftz` flushes f32
denormals like the PE. Block layouts: scores s[j][h] flat (position-major), K^T[i][j], V[j][i],
acc[h][i]. The f16 semantics (conversion, @fmachs on f16 subnormals) follow the probe
tests/attn/run_probe.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen import attn as G  # noqa: E402
from gen.collectives import trace  # noqa: E402

F32, F16, F64 = np.float32, np.float16, np.float64
TINY = F32(2.0 ** -126)
NH = G.NH


def _ftz(x):
    x = np.asarray(x, F32)
    return np.where(np.abs(x) < TINY, F32(0.0) * np.sign(x), x).astype(F32)


def bf16(x):
    """Round f32 to bf16 (RNE on the bit pattern), returned as f32."""
    b = np.asarray(x, F32).view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return (r & 0xFFFFFFFF).astype(np.uint32).view(F32)


def bf16_split(x, ftz=True):
    """Veltkamp split as on the PE (csl/lib/vecmath.csl round_bf16). ftz=False keeps f32 subnormals, as the
    PE's @fmuls / @fsubs do (CS-3: the gate rows' y = bf16(ob * s) when ob * s is subnormal, runs/rfar3-hw-003)."""
    f = _ftz if ftz else (lambda v: np.asarray(v, F32))
    x = f(x)
    p = f(x * F32(G.SPLIT))
    t = f(p - x)
    return f(p - t)


def to_f16(x):
    """f32 -> f16 as @fs2h (probe: RNE, f16 subnormals kept)."""
    return np.asarray(x, F32).astype(F16)


# ----------------------------------------------------------------------------
# Block kernels (one PE)
# ----------------------------------------------------------------------------

def qk_block(q16, kt16, s0):
    """s[j][h] = s0 + Σ_i kt[i][j]·q[h][i], one @fmachs per (h, i) in order of i (f16 x f16 exact in f32)."""
    nh, d = q16.shape
    nr = kt16.shape[1]
    s = np.asarray(s0, F32).reshape(nr, nh).copy()
    k32 = kt16.astype(F32)
    q32 = q16.astype(F32)
    for h in range(nh):
        col = s[:, h].copy()
        for i in range(d):
            col = _ftz(col + k32[i] * q32[h, i])
        s[:, h] = col
    return s.reshape(-1)


def pv_block(p16, v16, acc0):
    """acc[h][i] = acc0 + Σ_j p[j][h]·v[j][i], one @fmachs per (h, j) in order of j."""
    nr, d = v16.shape
    nh = p16.size // nr
    acc = np.asarray(acc0, F32).reshape(nh, d).copy()
    p32 = p16.astype(F32).reshape(nr, nh)
    v32 = v16.astype(F32)
    for h in range(nh):
        a = acc[h].copy()
        for j in range(nr):
            a = _ftz(a + v32[j] * p32[j, h])
        acc[h] = a
    return acc.reshape(-1)


def _tree(x, nr, op):
    a = np.asarray(x, F32).reshape(nr, -1)
    while a.shape[0] > 1:
        h = a.shape[0] // 2
        a = op(a[:h], a[h:])
    return a.reshape(-1).astype(F32)


def block_max(s, nr):
    return _tree(s, nr, np.maximum)


def block_sum(e, nr):
    return _tree(e, nr, lambda a, b: _ftz(a + b))


def exp_shift(s, m, nr):
    """csl/attn/softmax_math.csl exp_shift: 2^PSHIFT · exp2((s − m)·CEXP), op by op."""
    c = [F32(v) for v in G.POLY_SCALED]
    y = _ftz(np.asarray(s, F32) - np.tile(np.asarray(m, F32), nr))
    y = _ftz(y * F32(G.CEXP))
    y = np.maximum(y, F32(G.YMIN)).astype(F32)
    n = np.clip(np.rint(y), -32768, 32767).astype(np.int64)       # @fs2xp16: RNE, saturate
    f = _ftz(y - n.astype(F32))
    e = _ftz(f * c[4])
    for k in (3, 2, 1):
        e = _ftz(_ftz(e + c[k]) * f)
    e = _ftz(e + c[0])
    bits = e.view(np.uint32).astype(np.int64)
    hi = ((bits >> 16) + ((n << 7) & 0xFFFF)) & 0xFFFF
    return ((hi << 16) | (bits & 0xFFFF)).astype(np.uint32).view(F32)


def recip(l):
    """Owner's 1/l: high-half magic start (low half 0), NEWTON steps r <- r(2 − l r)."""
    l = np.asarray(l, F32)
    hi = (l.view(np.uint32) >> 16).astype(np.int64)
    rh = ((hi ^ 0xFFFF) + G.RCP_MAGIC_HI + 1) & 0xFFFF
    r = (rh << 16).astype(np.uint32).view(F32)
    for _ in range(G.NEWTON):
        w = _ftz(l * r)
        w = _ftz(F32(2.0) - w)
        r = _ftz(r * w)
    return r


# ----------------------------------------------------------------------------
# Reductions in the order of the generated routes
# ----------------------------------------------------------------------------

def _feeds(coll):
    """receiver offset -> {"acc": sender, "fwd": sender} for a reduce LineCollective."""
    out = {o: {} for o in range(coll.length)}
    for o, p in enumerate(coll.positions):
        if not p.cfg["out"]:
            continue
        (dst,) = trace(coll, o, p.cfg["c_out"])
        dc = coll.positions[dst].cfg
        kind = "acc" if dc["acc"] and dc["c_acc"] == p.cfg["c_out"] else "fwd"
        out[dst][kind] = o
    return out


def reduce_line(coll, vals, op=None):
    """Value at the root of `coll` when offset o contributes vals[o] (collectives.csl op order:
    y += acc input (phase 1), then out = y + fwd input (phase 2))."""
    op = op or (lambda a, b: _ftz(a + b))
    feeds = _feeds(coll)

    def emit(o):
        y = np.asarray(vals[o], F32)
        f = feeds[o]
        if "acc" in f:
            y = op(y, emit(f["acc"]))
        if "fwd" in f:
            y = op(y, emit(f["fwd"]))
        return y
    return emit(coll.root)


# ----------------------------------------------------------------------------
# Whole group
# ----------------------------------------------------------------------------

def softmax_p16(e, rc, nr):
    """Softmax PE, after the l reduce and the r broadcast: p' = f16(2^PSHIFT · bf16(e·r)), the
    normalized eager probabilities bf16(softmax) carried in f16 (2^PSHIFT · p is exact in f16 down to
    p = 2^-39). e: exp_shift output of the block (position-major), rc: r = 1/l per query row."""
    p = bf16_split(_ftz(np.asarray(e, F32) * np.tile(np.asarray(rc, F32), nr)))
    return to_f16(_ftz(p * F32(2.0 ** G.PSHIFT)))


def owner_output(acc):
    """Owner: o = acc · 2^-PSHIFT (p was normalized before PV: no 1/l here), ob = bf16(o)."""
    o = _ftz(np.asarray(acc, F32) * F32(2.0 ** -G.PSHIFT))
    return o, bf16_split(o)


def engine_order(inp, p, col_dims=None):
    """Per step s (position t = T0 + s): o (f32), ob (bf16), m, l_r, p16 at every row, l total, r.
    p = gen.attn.plan(...) (geometry and reduction routes). col_dims: cache column x -> the head
    dims it holds, in its order (default: column of slice c holds dims [c·D, (c+1)·D)).

    Numerics (the eager dtype chain in the kernel's dataflow and summation orders; equal to
    tests/emu_variant.eager_kernel): the reduced scores are rounded to bf16 (Veltkamp) before the
    max and the exp; e = 2^PSHIFT·exp(s − m) in f32; l = the lsum tree, r = 1/l (Newton at the l
    root) broadcast to every softmax PE before PV; p = bf16(e·r); PV with p' = 2^PSHIFT·p in f16;
    o = acc·2^-PSHIFT at the owner, ob = bf16(o)."""
    C, R, NR, D, T0, S = p["C"], p["R"], p["NR"], p["D"], p["T0"], p["steps"]
    K16, V16 = to_f16(inp["K"]), to_f16(inp["V"])
    out = dict(o=np.zeros((S, NH, G.HD), F32), ob=np.zeros((S, NH, G.HD), F32), m=np.zeros((S, NH), F32),
               l=np.zeros((S, R, NH), F32), p16=np.zeros((S, R, NR * NH), F16), lt=np.zeros((S, NH), F32),
               r=np.zeros((S, NH), F32))
    xs = p["xs"]
    cols = [x for x in range(C + 1) if x != xs]
    if col_dims is None:
        col_dims = {x: np.arange(c * D, (c + 1) * D) for c, x in enumerate(cols)}
    for s in range(S):
        t = T0 + s
        q16 = to_f16(inp["q"][s])
        Srow, mloc = [], []
        for r in range(R):
            pos = r * NR + np.arange(NR)
            bias = np.repeat(np.where(pos <= t, F32(0.0), F32(G.MASK)), NH).astype(F32)
            vals = {}
            for x in range(C + 1):
                if x == xs:
                    vals[x] = bias
                else:
                    sl = col_dims[x]
                    kt = K16[pos][:, sl].T.copy()
                    vals[x] = qk_block(q16[:, sl], kt, np.zeros(NR * NH, F32))
            Srow.append(bf16_split(reduce_line(p["srow"], vals)))          # s rounded to bf16
            mloc.append(block_max(Srow[-1], NR))
        m = reduce_line(p["mx"], mloc, op=np.maximum)
        out["m"][s] = m
        es = [exp_shift(Srow[r], m, NR) for r in range(R)]
        out["l"][s] = [block_sum(e, NR) for e in es]
        lt = reduce_line(p["lsum"], list(out["l"][s]))
        rc = recip(lt)                                                     # r = 1/l, before PV
        out["lt"][s], out["r"][s] = lt, rc
        red = {x: [] for x in cols}
        for r in range(R):
            pos = r * NR + np.arange(NR)
            p16 = softmax_p16(es[r], rc, NR)
            out["p16"][s, r] = p16
            for x in cols:
                red[x].append(pv_block(p16, V16[pos][:, col_dims[x]], np.zeros(NH * D, F32)))
        for x in cols:
            out["o"][s][:, col_dims[x]], out["ob"][s][:, col_dims[x]] = owner_output(
                reduce_line(p["acc"], red[x]).reshape(NH, D))
    return out

def transformers_f64(inp, T0, S):
    o = np.zeros((S, NH, G.HD))
    K, V = inp["K"].astype(F64), inp["V"].astype(F64)
    for s in range(S):
        t = T0 + s
        sc = inp["q"][s].astype(F64) @ K[:t + 1].T * G.SCALE
        sc -= sc.max(-1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(-1, keepdims=True)
        o[s] = p @ V[:t + 1]
    return o


def eager_bf16(inp, T0, S):
    """Transformers eager path of a bf16 model: matmul outputs rounded to bf16, softmax in f32
    (then .to(bf16)), PV accumulated in f32 and rounded to bf16 (CPU/GPU accumulation order
    approximated by numpy float32 matmul)."""
    o = np.zeros((S, NH, G.HD), F32)
    K, V = inp["K"].astype(F32), inp["V"].astype(F32)
    for s in range(S):
        t = T0 + s
        sc = bf16(inp["q"][s].astype(F32) @ K[:t + 1].T)
        sc = (sc * F32(G.SCALE)).astype(F32)                 # power of two: exact in bf16
        m = sc.max(-1, keepdims=True)
        e = np.exp(sc - m).astype(F32)
        p = bf16(e / e.sum(-1, keepdims=True, dtype=F32))
        o[s] = bf16(p @ V[:t + 1])
    return o


def make_inputs(T_total, S, seed=1, tiny=True):
    """bf16 q (S, 6, 256), K, V (T_total, 256). q and k are RMS-normalized (|v| = 16) with
    gains ~ 1 + N(0, 0.1), and share a direction u with random strength, so scores q·k/16 span
    about −10 .. 14 (position 0 is a strong 'sink'). A few elements are set below the f16
    normal range (2^-14) to exercise the f16 conversion."""
    rng = np.random.default_rng(seed)
    hd = G.HD
    u = rng.normal(0, 1, hd)
    u /= np.linalg.norm(u)

    def rms(x, g):
        return x / np.sqrt(np.mean(x ** 2, -1, keepdims=True) + 1e-6) * g

    gk = 1 + rng.normal(0, 0.1, hd)
    gq = 1 + rng.normal(0, 0.1, hd)
    a = rng.normal(0, 0.35, T_total)
    a[0] = 1.2
    K = rms(a[:, None] * 16 * u + rng.normal(0, 1, (T_total, hd)), gk)
    b = rng.uniform(0.3, 1.0, (S, NH))
    Q = rms(b[..., None] * 16 * u + rng.normal(0, 1, (S, NH, hd)), gq)
    V = rng.normal(0, 1, (T_total, hd)) * (1 + 3 * (rng.random(hd) < 0.05))
    if tiny:
        K[1, 3], K[5, 100], Q[0, 2, 7], V[2, 9] = 3e-6, -2e-7, 1e-5, 4e-6
    return dict(q=bf16(Q.astype(F32)), K=bf16(K.astype(F32)), V=bf16(V.astype(F32)))


def errors(o, o64):
    """max abs error / max |o64| over all steps, and max elementwise relative error where
    |o64| >= 1e-3 · max."""
    o = np.asarray(o, F64)
    scale = np.abs(o64).max()
    big = np.abs(o64) >= 1e-3 * scale
    return dict(max_abs_over_max=float(np.abs(o - o64).max() / scale),
                max_rel_elementwise=float((np.abs(o - o64)[big] / np.abs(o64)[big]).max()))


# ----------------------------------------------------------------------------
# Row-end band (csl/attn/band.csl, csl/attn/band_math.csl)
# ----------------------------------------------------------------------------

def _exp2_poly(y, coeffs):
    """2^y for y <= 0 clamped at YMIN: rne range reduction, polynomial (coeffs c0..c4), exponent add."""
    c = [F32(v) for v in coeffs]
    y = np.maximum(np.asarray(y, F32), F32(G.YMIN)).astype(F32)
    n = np.clip(np.rint(y), -32768, 32767).astype(np.int64)
    f = _ftz(y - n.astype(F32))
    e = _ftz(f * c[4])
    for k in (3, 2, 1):
        e = _ftz(_ftz(e + c[k]) * f)
    e = _ftz(e + c[0])
    bits = e.view(np.uint32).astype(np.int64)
    hi = ((bits >> 16) + ((n << 7) & 0xFFFF)) & 0xFFFF
    return ((hi << 16) | (bits & 0xFFFF)).astype(np.uint32).view(F32)


def band_sumsq(x):
    a = _ftz(np.asarray(x, F32) * np.asarray(x, F32))
    while a.shape[-1] > 1:
        h = a.shape[-1] // 2
        a = _ftz(a[..., :h] + a[..., h:])
    return a[..., 0]


def band_rsqrt(v):
    """Scalar 1/sqrt(v) of band.csl: magic start, Newton r <- r (1.5 − (v/2) r²)."""
    from gen import attn_band as B
    v = F32(v)
    r = np.array([np.uint32(B.RSQRT_MAGIC) - (np.array(v, F32).view(np.uint32) >> np.uint32(1))],
                 np.uint32).view(F32)[0]
    h = F32(v * F32(0.5))
    for _ in range(B.RSQRT_NEWTON):
        rr = F32(r * r)
        hrr = F32(h * rr)
        c = F32(F32(1.5) - hrr)
        r = F32(r * c)
    return r


def band_normalize(x, r, w1):
    y = _ftz(np.asarray(x, F32) * F32(r))
    y = _ftz(y * np.asarray(w1, F32))
    return bf16_split(y)


def band_rope(y, cs, sn):
    y = np.asarray(y, F32)
    t1 = bf16_split(_ftz(y * cs))
    yrot = np.concatenate([y[16:], y[:16]])
    t2 = bf16_split(_ftz(yrot * sn))
    return bf16_split(_ftz(t1 + t2))


def band_sigmoid(g):
    """bf16(sigmoid(g)) as band_math.sigmoid: e = exp(-|g|), r = 1/(1+e) (Newton), s = r · (g<0 ? e : 1)."""
    from gen import attn_band as B
    g = np.asarray(g, F32)
    y = _ftz(np.abs(g) * F32(B.LOG2E * -1.0))
    e = _exp2_poly(y, G.POLY)
    d = _ftz(e + F32(1.0))
    r = _ftz(_ftz(d * F32(-0.47058823529411764)) + F32(1.411764705882353))
    for _ in range(3):
        w = _ftz(d * r)
        w = _ftz(F32(2.0) - w)
        r = _ftz(r * w)
    neg = (g.view(np.uint32) >> 31).astype(bool)
    w = np.where(neg, e, F32(1.0)).astype(F32)
    return bf16_split(_ftz(r * w))


def band_engine_order(bp, A_sums, w1, cos, sin_s, K_pre, V_pre):
    """Bit-exact emulation of the band + core for every step.
    bp = gen.attn_band.plan(...); A_sums (S, NB, 32) f32 row-end sums; w1 (NB, 32) f32 (1 + w) of the
    q/k rows; cos, sin_s (S, NB, 32) f32 (bf16 values) for the RoPE rows; K_pre, V_pre (T0 .. , 256)
    bf16 cache rows (positions < T0). Returns the per-row-end values and the core outputs."""
    from gen import attn_band as B
    from ref import fp8
    S, T0, NB = bp["steps"], bp["T0"], B.NB
    roles = [B.band_role(bp, y) for y in range(NB)]
    core, pool = bp.get("core"), bp.get("pool")          # pool: the paged KV cache (gen/kv_pool.KVPool)
    T = pool.capacity if pool is not None else core["R"] * core["NR"]
    fp8kv = pool is not None and pool.kv == "fp8"
    q = np.zeros((S, NH, G.HD), F32)
    K = np.zeros((T, G.HD), F32)
    V = np.zeros((T, G.HD), F32)
    K[:T0], V[:T0] = K_pre[:T0], V_pre[:T0]
    out = dict(xr=np.zeros((S, NB, 32), F32), seg=np.zeros((S, NB, 32), F16), totals=np.zeros((S, B.NV), F32),
               sig=np.zeros((S, NB, 32), F32), y=np.zeros((S, NB, 32), F32), maxima=np.zeros((S, B.NV), F32),
               scale=np.zeros((S, NB), F32), ops=np.zeros((S, NB, 32), np.uint16))
    # 1. pre-attention, step by step (the cache grows by the band's k, v)
    xb = bf16_split(A_sums)                           # every row end: bf16(sums)
    for s in range(S):
        vec = {}
        for y, r in enumerate(roles):
            v1 = np.zeros(B.NV, F32)
            if r["kind"] in (B.KIND_Q, B.KIND_K):
                v1[r["slot"]] = band_sumsq(xb[s, y])
            vec[y] = v1
        tot = reduce_line(bp["tree"], vec)
        out["totals"][s] = tot
        t = T0 + s
        for y, r in enumerate(roles):
            dims = B.slice_dims(r["slice"])
            if r["kind"] in (B.KIND_Q, B.KIND_K):
                v = _ftz(F32(tot[r["slot"]] * F32(1.0 / G.HD)) + F32(B.EPS))
                xn = band_normalize(xb[s, y], band_rsqrt(v), w1[y])
                xr = band_rope(xn, cos[s, y], sin_s[s, y]) if r["rope"] else xn
                if r["kind"] == B.KIND_Q:
                    q[s, r["head"], dims] = xr
                else:
                    K[t, dims] = xr
            elif r["kind"] == B.KIND_V:
                xr = xb[s, y]
                V[t, dims] = xr
            else:
                xr = band_sigmoid(xb[s, y])
                out["sig"][s, y] = xr
                continue
            out["xr"][s, y] = xr
            out["seg"][s, y] = kv_segment(xr) if fp8kv and r["kind"] != B.KIND_Q else to_f16(xr)
    # 2. the core: the paged pool (orders from its plan, ref/kv_pages.py) or the grid (slice group g in column XG[g])
    if pool is not None:
        from ref import kv_pages as KVR
        e = KVR.engine_order(dict(q=q, K=K[None], V=V[None]), dict(pool.ref_plan(), NL=1), S, T0, 0)
        core_out = {k: e[k] for k in ("o", "ob", "m", "lt", "r")}
    else:
        col_dims = {bp["XG"][g]: np.array(B.slice_dims(B.slice_of_group(g))) for g in range(B.NG)}
        core_out = engine_order(dict(q=q, K=K, V=V), dict(core, T0=T0, steps=S), col_dims)
    out["core"] = core_out
    # 3. gate, group absmax, FP8 operands
    for s in range(S):
        mx = np.zeros(B.NV, F32)
        for y, r in enumerate(roles):
            if r["kind"] != B.KIND_G:
                continue
            dims = B.slice_dims(r["slice"])
            yv = bf16_split(core_out["ob"][s, r["head"], dims] * out["sig"][s, y], ftz=False)   # subnormals kept
            out["y"][s, y] = yv
            mx[r["slot"]] = max(mx[r["slot"]], fp8.absmax(yv))
        out["maxima"][s] = mx
        for y, r in enumerate(roles):
            if r["kind"] != B.KIND_G:
                continue
            sc = fp8.group_scale(mx[r["slot"]])
            out["scale"][s, y] = sc
            out["ops"][s, y] = fp8.f16_bits(fp8.quantize(out["y"][s, y], sc))
    out["q"], out["K"], out["V"] = q, K, V
    return out


def kv_segment(x):
    """The FP8 k / v row end's gather segment as 32 f16-typed halves: [16 words of E4M3 codes (two per word,
    dim order) | E8M0 byte, 0 | zeros] (csl/attn/region_band.csl kv_quant, ref/kv_pages.kv_encode)."""
    from ref import kv_pages as KVR
    codes, sc = KVR.kv_encode(np.asarray(x, F32))
    seg = np.zeros(32, np.uint16)
    seg[:16] = KVR.pack_codes(codes)
    seg[16] = sc
    return seg.view(F16)


def band_host_inputs(bp, ez):
    """Row-end host data from the eager-chain file (tests/attn_band_eager.py): A sums (S, NB, 32) for
    the decode steps, w1 = f32(1 + w) (NB, 32), cos and [−sin, sin] (S, NB, 32) for the RoPE rows
    (zeros elsewhere), and the prefill cache K_pre, V_pre (bf16 values; positions < T0)."""
    from gen import attn_band as B
    S, T0, NB = bp["steps"], bp["T0"], B.NB
    A_s = np.zeros((S, NB, 32), F32)
    w1 = np.zeros((NB, 32), F32)
    cs = np.zeros((S, NB, 32), F32)
    sn = np.zeros((S, NB, 32), F32)
    for y in range(NB):
        r = B.band_role(bp, y)
        d = np.array(B.slice_dims(r["slice"]))
        for s in range(S):
            t = T0 + s
            if r["kind"] == B.KIND_Q:
                A_s[s, y] = ez["A_q"][t, r["head"], :G.HD][d]
            elif r["kind"] == B.KIND_G:
                A_s[s, y] = ez["A_q"][t, r["head"], G.HD:][d]
            elif r["kind"] == B.KIND_K:
                A_s[s, y] = ez["A_k"][t][d]
            else:
                A_s[s, y] = ez["A_v"][t][d]
            if r["rope"]:
                cs[s, y] = ez["cos"][t][d]
                sn[s, y] = np.concatenate([-ez["sin"][t][d[:16]], ez["sin"][t][d[16:]]])
        if r["kind"] in (B.KIND_Q, B.KIND_K):
            w = R_bf16_vals(ez["w_q"] if r["kind"] == B.KIND_Q else ez["w_k"])
            w1[y] = (F32(1.0) + w[d]).astype(F32)
    return A_s, w1, cs, sn, ez["k_rope"].astype(F32), ez["v"].astype(F32)


def R_bf16_vals(x):
    return bf16(np.asarray(x, F32))


# ----------------------------------------------------------------------------
# P query positions per pass (csl/attn/cache_mp.csl, softmax_mp.csl)
# ----------------------------------------------------------------------------

def engine_order_mp(inp, p):
    """Bit-exact emulation of the batched kernels. Pass s carries positions t = T0 + s·P + q
    (q = 0 .. P−1); query row k = q·6 + h. Every output element is the same sum in the same order as
    in engine_order (i within the slice, then the row reduce; j within the block, then the column
    reduce), with the same numerics (bf16 scores, r = 1/l before PV, p = bf16(e·r)); only the causal
    mask is per query: slot position u is visible to query q iff u <= t_q.
    inp: q (S·P, 6, 256), K, V (positions, 256) as bf16 values. Returns o, ob (S·P, 6, 256) and the
    softmax-PE values per pass (m, l, p16 at every row, l total, r)."""
    C, R, NR, D, T0, S, P = p["C"], p["R"], p["NR"], p["D"], p["T0"], p["steps"], p["P"]
    NQ = NH * P
    K16, V16 = to_f16(inp["K"]), to_f16(inp["V"])
    out = dict(o=np.zeros((S * P, NH, G.HD), F32), ob=np.zeros((S * P, NH, G.HD), F32),
               m=np.zeros((S, NQ), F32), l=np.zeros((S, R, NQ), F32), p16=np.zeros((S, R, NR * NQ), F16),
               lt=np.zeros((S, NQ), F32), r=np.zeros((S, NQ), F32))
    xs = p["xs"]
    cols = [x for x in range(C + 1) if x != xs]
    col_dims = {x: np.arange(c * D, (c + 1) * D) for c, x in enumerate(cols)}
    for s in range(S):
        tq = T0 + s * P + np.arange(P)                                # positions of the queries
        q16 = to_f16(inp["q"][s * P:(s + 1) * P].reshape(NQ, G.HD))
        Srow, mloc = [], []
        for r in range(R):
            pos = r * NR + np.arange(NR)
            vis = pos[:, None] <= tq[None, :]                         # (NR, P)
            bias = np.repeat(np.where(vis, F32(0.0), F32(G.MASK)), NH, axis=1).reshape(-1).astype(F32)
            vals = {}
            for x in range(C + 1):
                if x == xs:
                    vals[x] = bias
                else:
                    sl = col_dims[x]
                    vals[x] = qk_block(q16[:, sl], K16[pos][:, sl].T.copy(), np.zeros(NR * NQ, F32))
            Srow.append(bf16_split(reduce_line(p["srow"], vals)))
            mloc.append(block_max(Srow[-1], NR))
        m = reduce_line(p["mx"], mloc, op=np.maximum)
        out["m"][s] = m
        es = [exp_shift(Srow[r], m, NR) for r in range(R)]
        out["l"][s] = [block_sum(e, NR) for e in es]
        lt = reduce_line(p["lsum"], list(out["l"][s]))
        rc = recip(lt)
        out["lt"][s], out["r"][s] = lt, rc
        red = {x: [] for x in cols}
        for r in range(R):
            pos = r * NR + np.arange(NR)
            p16 = softmax_p16(es[r], rc, NR)
            out["p16"][s, r] = p16
            for x in cols:
                red[x].append(pv_block(p16, V16[pos][:, col_dims[x]], np.zeros(NQ * D, F32)))
        for x in cols:
            o, ob = owner_output(reduce_line(p["acc"], red[x]).reshape(NQ, D))
            for q in range(P):
                out["o"][s * P + q][:, col_dims[x]] = o[q * NH:(q + 1) * NH]
                out["ob"][s * P + q][:, col_dims[x]] = ob[q * NH:(q + 1) * NH]
    return out
