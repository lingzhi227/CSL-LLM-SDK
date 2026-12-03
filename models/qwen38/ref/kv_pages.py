"""Paged KV cache of the attention core: numpy reference, bit-exact model of csl/attn/cache_kv.csl and
softmax_kv.csl as planned by gen/kv_pool.py (docs/kv-pages.md).

Same numerics as ref.attn.engine_order (the eager dtype chain in the kernel's dataflow): f16 q and
cache values, exact f16 x f16 products in f32 sums, bf16 scores, e = 2^PSHIFT exp(s - m), r = 1/l
broadcast before PV, p' = f16(2^PSHIFT bf16(e r)), o = acc 2^-PSHIFT, ob = bf16(o). Every reduction
order comes from the plan (the routes of the generated collectives), as in ref.attn:

* page b holds positions j*NP + b, j < s_b(t) (breadth-first map); only those slots are swept;
* partial scores: sum over the 32 dims of a cache PE in dim order, then the page's row reduce (the
  softmax PE as a root without own data: y = first arm, then + second arm);
* per page: max and sum over its s_b slots by the pairwise fold (`fold`; the halving tree of
  ref.attn.block_max / block_sum when s_b is a power of two); an empty page contributes m = MASK
  and l = 0;
* across pages: the strip's column reduce, then the chain across strips (gen/kv_pool.py red_col,
  red_x for m and l; acc_col, acc_x for acc); PV sums over a page's slots in slot order.

KV formats (gen/kv_pool.KV_FORMATS):
* 'f16': K, V as f16 (the bf16 values, exact: as ref.attn.engine_order; lossless);
* 'fp8': per (position, KV head, 32-dim slice of a cache column): E = the smallest exponent in
  [EMIN, EMAX] with absmax <= 448 * 2^E, codes = E4M3FN(x * 2^-E) (RNE, signed zero; exact scaling, no
  saturation inside the range), stored value = code * 2^E (exact in f16 and bf16 for every code).
  The scale byte is E8M0 (E + 127). The device decodes code -> f16 (code * 2^-8) by bit operations,
  folds 2^(E+8) of K into the scores after QK (exact: a power of two) and multiplies V by 2^(E+8) in
  f16 (exact), so QK/PV see exactly the stored values (`check` below verifies the identities).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen import attn as G  # noqa: E402
from gen import kv_pool as KP  # noqa: E402
from gen.collectives import trace  # noqa: E402
from ref import fp8  # noqa: E402
from ref.attn import (_ftz, bf16_split, exp_shift, owner_output, recip, softmax_p16,  # noqa: E402
                      to_f16)

F32, F16 = np.float32, np.float16
NH, HD, D = G.NH, G.HD, KP.D
EMIN, EMAX = KP.EMIN, KP.EMAX


# ----------------------------------------------------------------------------
# FP8 KV codec (E4M3FN codes + one E8M0 scale per 32 dims)
# ----------------------------------------------------------------------------

def kv_exponent(absmax):
    """Smallest E in [EMIN, EMAX] with absmax <= 448 * 2^E (exact: frexp, 448 = 0.875 * 2^9)."""
    a = np.asarray(absmax, np.float64)
    m, ex = np.frexp(a)
    e = ex - 9 + (m > 0.875)
    return np.where(a == 0, EMIN, np.clip(e, EMIN, EMAX)).astype(np.int64)


def kv_encode(x):
    """x (..., 32) bf16 values -> (codes uint8 (..., 32), E8M0 bytes uint8 (...))."""
    x = np.asarray(x, F32)
    e = kv_exponent(np.abs(x).max(axis=-1))
    q = (x * np.ldexp(F32(1.0), -e)[..., None].astype(F32)).astype(F32)       # exact
    return fp8.e4m3_encode(q), (e + 127).astype(np.uint8)


def kv_decode(codes, scales):
    """Stored values code * 2^E (f32, exact)."""
    e = np.asarray(scales, np.int64) - 127
    return (fp8.e4m3_decode(codes) * np.ldexp(F32(1.0), e)[..., None].astype(F32)).astype(F32)


def stored_values(X, kv, col_dims):
    """The cache values QK/PV use for K or V (..., 256) of bf16 values: f16 as is, or the FP8 round trip
    per cache column's dims."""
    X = np.asarray(X, F32)
    if kv == "f16":
        return X
    out = np.zeros_like(X)
    for c, dims in col_dims.items():
        codes, sc = kv_encode(X[..., dims])
        out[..., dims] = kv_decode(codes, sc)
    return out


# ----------------------------------------------------------------------------
# Device data layout (csl/attn/cache_kv.csl `kv`, kv_feeder.csl `pkts`)
# ----------------------------------------------------------------------------

def pack_codes(codes):
    """(..., 32) uint8 -> (..., 16) uint16 words: word i = code[2i] | code[2i+1] << 8."""
    c = np.asarray(codes, np.uint16)
    return (c[..., 0::2] | (c[..., 1::2] << 8)).astype(np.uint16)


def slot_words(k, v, kv):
    """u16 words of one slot (k, v: (..., 32) bf16 values of one cache column) per layer block part:
    fp8 -> (kc (...,16), vc (...,16), sc (...)), f16 -> (k (...,32), v (...,32)) as f16 bits."""
    if kv == "f16":
        return to_f16(k).view(np.uint16), to_f16(v).view(np.uint16)
    kc, ks = kv_encode(k)
    vc, vs = kv_encode(v)
    return pack_codes(kc), pack_codes(vc), (ks.astype(np.uint16) | (vs.astype(np.uint16) << 8))


def slot_positions(NP, NR, pos=None):
    """(NP, NR) position of every page's slots: `pos` (gen/kv_pool.PageFill.positions(), the pool's map), by
    default one sub-pool breadth-first (page t mod NP, slot t div NP)."""
    if pos is not None:
        return np.asarray(pos, np.int64).reshape(NP, NR)
    return np.arange(NR, dtype=np.int64)[None, :] * NP + np.arange(NP, dtype=np.int64)[:, None]


def cache_words(K, V, T, NP, NR, kv, col_dims, pos=None):
    """`kv` array of every cache PE, (NP, 8, NL * layer_words) uint16, positions < T filled (slot_positions:
    the page map `pos`, gen/kv_pool.PageFill.positions()); K, V (NL, >= T, 256) bf16 values."""
    K, V = np.asarray(K, F32), np.asarray(V, F32)
    NL = K.shape[0]
    LW = KP.layer_words(kv, NR)
    out = np.zeros((NP, KP.NC, NL, LW), np.uint16)
    pos = slot_positions(NP, NR, pos)
    valid = pos < T
    pc = np.minimum(pos, T - 1) if T > 0 else np.zeros_like(pos)
    for c, dims in col_dims.items():
        for l in range(NL):
            if T == 0:
                continue
            parts = slot_words(K[l][pc][..., dims], V[l][pc][..., dims], kv)
            parts = [np.where(valid[..., None] if p.ndim == 3 else valid, p, 0) for p in parts]
            if kv == "fp8":
                kc, vc, sc = parts
                out[:, c, l, :16 * NR] = kc.reshape(NP, -1)
                out[:, c, l, 16 * NR:32 * NR] = vc.reshape(NP, -1)
                out[:, c, l, 32 * NR:] = sc
            else:
                k16, v16 = parts
                out[:, c, l, :32 * NR] = k16.reshape(NP, -1)
                out[:, c, l, 32 * NR:] = v16.reshape(NP, -1)
    return out.reshape(NP, KP.NC, -1)


def step_positions(steps, t0, l0, NL, schedule=None, pg=1):
    """(position, layer) of every step: consecutive positions from (t0, l0), or `schedule` = the position of
    every pass of NL steps from layer 0 (streamed verify: a rollback repeats positions). pg > 1 (P-groups,
    docs/dataflow.md §11): a pass holds pg consecutive positions, its steps layer by layer, positions inner."""
    if pg > 1:
        sched = list(schedule) if schedule is not None else [t0 + i for i in range(steps // NL)]
        assert l0 == 0 and steps == NL * len(sched) and len(sched) % pg == 0
        assert all(sched[g + i] == sched[g] + i for g in range(0, len(sched), pg) for i in range(pg)), "groups"
        return [(int(sched[g + i]), l) for g in range(0, len(sched), pg) for l in range(NL) for i in range(pg)]
    if schedule is None:
        return [(t0 + (l0 + s) // NL, (l0 + s) % NL) for s in range(steps)]
    assert l0 == 0 and steps == NL * len(schedule)
    return [(int(t), l) for t in schedule for l in range(NL)]


def packets(q, K, V, steps, t0, l0, NL, kv, col_dims, pk, schedule=None, appended=None, pg=1):
    """Column packet of every step for every slice, (8, steps, QW) uint32 words (pk: gen.kv_pool.packet_layout,
    with_tag: the step's position in word `tag`). schedule: step_positions; appended (optional): the K, V rows
    each step appends, (steps, 256) each (default K[l][t], V[l][t])."""
    halves = pk["halves"]
    QW = -(-halves // 2)
    out = np.zeros((KP.NC, steps, 2 * QW), np.uint16)
    tl = step_positions(steps, t0, l0, NL, schedule, pg)
    for s in range(steps):
        t, l = tl[s]
        k_row, v_row = (K[l][t], V[l][t]) if appended is None else (appended[0][s], appended[1][s])
        if "tag" in pk:
            out[:, s, pk["tag"]], out[:, s, pk["tag"] + 1] = t & 0xFFFF, t >> 16
        for c, dims in col_dims.items():
            q16 = to_f16(np.asarray(q[s], F32)[:, dims]).view(np.uint16)
            for h in range(NH):
                out[c, s, pk["q0"] + h * pk["qstep"]:pk["q0"] + h * pk["qstep"] + D] = q16[h]
            parts = slot_words(np.asarray(k_row, F32)[dims], np.asarray(v_row, F32)[dims], kv)
            if kv == "fp8":
                out[c, s, pk["k"]:pk["k"] + D // 2] = parts[0]
                out[c, s, pk["v"]:pk["v"] + D // 2] = parts[1]
                out[c, s, pk["ks"]] |= parts[2] & 0xFF                 # E8M0 k, low byte
                out[c, s, pk["vs"]] |= (parts[2] >> 8) << pk["vsh"]     # E8M0 v (same half if vsh = 8)
            else:
                out[c, s, pk["k"]:pk["k"] + D] = parts[0]
                out[c, s, pk["v"]:pk["v"] + D] = parts[1]
    w = out.astype(np.uint32)
    return (w[..., 0::2] | (w[..., 1::2] << 16)).astype(np.uint32)


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------

def fold(x, op):
    """Pairwise fold over the slot axis 0 of x (n, ...): while n > 1: h = n // 2, r = n - h,
    x[0:h] = op(x[0:h], x[r:n]) (the middle slot x[h] stays when n is odd), n = r."""
    a = np.asarray(x, F32).copy()
    n = a.shape[0]
    assert n >= 1
    while n > 1:
        h = n // 2
        r = n - h
        a[:h] = op(a[:h], a[r:n])
        n = r
    return a[0].astype(F32)


def reduce_line(coll, vals, op=None):
    """Value at the root of a reduce LineCollective when offset o contributes vals[o]; vals[root] is None
    for a root without own data (collectives.csl own = false: its first input is moved into y)."""
    op = op or (lambda a, b: _ftz(a + b))
    feeds = {o: {} for o in range(coll.length)}
    for o, p in enumerate(coll.positions):
        if not p.cfg["out"]:
            continue
        (dst,) = trace(coll, o, p.cfg["c_out"])
        dc = coll.positions[dst].cfg
        feeds[dst]["acc" if dc["acc"] and dc["c_acc"] == p.cfg["c_out"] else "fwd"] = o

    def emit(o):
        y = None if vals.get(o) is None else np.asarray(vals[o], F32)
        for kind in ("acc", "fwd"):
            if kind in feeds[o]:
                v = emit(feeds[o][kind])
                y = v if y is None else op(y, v)
        return y
    return emit(coll.root)


def pool_reduce(plan, per_page, op=None, kind="red", c=None, t=0):
    """op over all pages of per_page[b] in the plan's order: per sub-pool the strip's column reduce
    (offset = row), then the chain across its strips, then (corridor) + the child sub-pool's total once
    position t has reached it (an unreached sub-pool takes no part in the step).
    kind 'red' (m, l: red_col / red_x) or 'acc' (slice c: acc_col / acc_x)."""
    subs = plan["subs"]

    def total(i):
        sp = subs[i]
        col = sp["red_col"] if kind == "red" else sp["acc_col"][c]
        xc = sp["red_x"] if kind == "red" else (sp["acc_x"].get(c) if sp["acc_x"] else None)
        Gy, base = sp["Gy"], sp["base"]
        strip = [reduce_line(col, {r: per_page[base + k * Gy + r] for r in range(Gy)}, op) for k in range(sp["Gx"])]
        if sp["Gx"] == 1:
            y = strip[0]
        else:                                          # the chain over its members (west to east), then with
            k0 = sp.get("k0", 0)                       # strips on both sides of the root strip the fin link
            members = [k for k in range(sp["Gx"]) if not (sp.get("mid") and k == k0)]
            parts = [o for o, p in enumerate(xc.positions) if p.role != "pass"]
            y = reduce_line(xc, {o: strip[k] for k, o in zip(members, parts)}, op)
            if sp.get("mid"):                          # the root strip's owner adds the chain total to its own
                y = (op or (lambda a, b: _ftz(a + b)))(strip[k0], y)
        ch = sp["child"]
        if ch is not None and t >= subs[ch]["first"]:      # a child sub-pool once t has reached it
            y = (op or (lambda a, b: _ftz(a + b)))(y, total(ch))
        return y
    return total(0)


def engine_order(inp, plan, steps, t0, l0=0, schedule=None, caches=None, pg=1, slots=None):
    """Every step's outputs: o, ob (steps, 6, 256), m, l total, r (steps, 6), and per page l_r (steps, NP, 6)
    and p16 (steps, NP, s, 6) as lists. inp: q (steps, 6, 256), K, V (NL, positions, 256) bf16 values
    (the prefill and every appended position). plan: gen.kv_pool.KVPool.ref_plan(). Streamed verify:
    schedule (step_positions) and caches[step] = (K, V) as the step sees them (rollback_caches).
    A window (plan["positions_at"]; docs/mtp.md §7.8): each slot holds the last position written to it, in the
    order of the steps (after a rejection a slot may hold a rejected draft's later position); slots (NP, NR): that
    map for a one-step call whose caller keeps it (ref/mtp_engine), else it starts from the prefill's."""
    NP, NL, kv, cd = plan["NP"], plan["NL"], plan["kv"], plan["col_dims"]
    tl = step_positions(steps, t0, l0, NL, schedule, pg)
    tn = max(t for t, _ in tl) + 1                                        # positions any step can see
    if slots is not None:                  # a window's slots may hold a later position (a rejected draft's write)
        tn = max(tn, int(np.asarray(slots).max()) + 1)
    if caches is None:
        Ks = to_f16(stored_values(np.asarray(inp["K"])[:, :tn], kv, cd))
        Vs = to_f16(stored_values(np.asarray(inp["V"])[:, :tn], kv, cd))
    out = dict(o=np.zeros((steps, NH, HD), F32), ob=np.zeros((steps, NH, HD), F32), m=np.zeros((steps, NH), F32),
               lt=np.zeros((steps, NH), F32), r=np.zeros((steps, NH), F32), l=np.zeros((steps, NP, NH), F32),
               p16=[], fill=[], tl=[])
    srow = plan["srow"]
    xs = KP.XS
    P = slot_positions(NP, plan["NR"], plan["positions"])                # the pool's page map
    window = "positions_at" in plan
    if window and slots is None:                                         # the prefill's slots, per layer
        phys = [slot_positions(NP, plan["NR"], plan["positions_at"](t0 - 1)).copy() for _ in range(NL)]
    for st in range(steps):
        t, l = tl[st]
        if window:                                                       # a window: the slots as written
            if slots is None:
                b, j = plan["where"](t)
                phys[l][b, j] = t
                P = phys[l]
            else:
                P = np.asarray(slots, np.int64)
        if caches is not None:
            Ks = to_f16(stored_values(np.asarray(caches[st][0])[:, :tn], kv, cd))
            Vs = to_f16(stored_values(np.asarray(caches[st][1])[:, :tn], kv, cd))
        sb = np.array(plan["fill"](t))                                   # gen/kv_pool.PageFill
        smax = int(sb.max())
        pos = P[:, :smax]                                                  # position of every page's slots
        valid = np.arange(smax)[None, :] < sb[:, None]
        pc = np.where(valid, pos, 0)
        q16 = to_f16(np.asarray(inp["q"][st], F32)).astype(F32)
        vals = {}
        for c, dims in cd.items():
            Kc = Ks[l][pc][..., dims].astype(F32)                          # (NP, smax, 32)
            S = np.zeros((NP, smax, NH), F32)
            for i in range(D):
                S = _ftz(S + Kc[..., i, None] * q16[None, None, :, dims[i]])
            vals[KP.COLS[c]] = S
        vals[xs] = None
        s = bf16_split(reduce_line(srow, vals))                            # (NP, smax, 6) bf16 scores
        mloc = np.full((NP, NH), F32(G.MASK), F32)
        for b in range(NP):
            if sb[b]:
                mloc[b] = fold(s[b, :sb[b]], np.maximum)
        m = pool_reduce(plan, mloc, np.maximum, t=t)
        e = exp_shift(s.reshape(-1), m, NP * smax).reshape(NP, smax, NH) if smax else s
        lr = np.zeros((NP, NH), F32)
        for b in range(NP):
            if sb[b]:
                lr[b] = fold(e[b, :sb[b]], lambda a, b_: _ftz(a + b_))
        lt = pool_reduce(plan, lr, t=t)
        rc = recip(lt)
        p16 = softmax_p16(e.reshape(-1), rc, NP * smax).reshape(NP, smax, NH) if smax else e.astype(F16)
        for c, dims in cd.items():
            Vc = Vs[l][pc][..., dims].astype(F32)                          # (NP, smax, 32)
            acc = np.zeros((NP, NH, D), F32)
            for j in range(smax):
                upd = _ftz(acc + Vc[:, j, None, :] * p16[:, j, :, None].astype(F32))
                acc = np.where(valid[:, j, None, None], upd, acc)
            tot = pool_reduce(plan, acc, kind="acc", c=c, t=t)
            o, ob = owner_output(tot)
            out["o"][st][:, dims], out["ob"][st][:, dims] = o, ob
        out["m"][st], out["lt"][st], out["r"][st], out["l"][st] = m, lt, rc, lr
        out["p16"].append(p16)
        out["fill"].append(sb)
        out["tl"].append((t, l))
    return out


def transformers_f64(inp, plan, steps, t0, l0=0, schedule=None, caches=None, pg=1):
    """softmax(q K^T / 16) V over positions <= t in float64, on the stored cache values (the same FP8
    round trip as the device), per step (schedule, caches: as engine_order)."""
    NL, kv, cd = plan["NL"], plan["kv"], plan["col_dims"]
    Ks = stored_values(inp["K"], kv, cd).astype(np.float64)
    Vs = stored_values(inp["V"], kv, cd).astype(np.float64)
    o = np.zeros((steps, NH, HD))
    tl = step_positions(steps, t0, l0, NL, schedule, pg)
    for st in range(steps):
        t, l = tl[st]
        if caches is not None:
            Ks = stored_values(caches[st][0], kv, cd).astype(np.float64)
            Vs = stored_values(caches[st][1], kv, cd).astype(np.float64)
        lo = max(0, t + 1 - plan["NP"] * plan["NR"]) if "positions_at" in plan else 0    # a window: the last NP NR
        sc = np.asarray(inp["q"][st], np.float64) @ Ks[l][lo:t + 1].T * G.SCALE
        sc -= sc.max(-1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(-1, keepdims=True)
        o[st] = p @ Vs[l][lo:t + 1]
    return o


def rollback_inputs(inp, alt, T0, NL, schedule, pg=1):
    """Streamed verify inputs of a position schedule (one pass of NL steps per entry, from layer 0): a pass
    whose position or an earlier one comes again later is stale (a rejected draft's) and takes q, K, V from `alt`, the others
    (verified) from `inp` (inputs by position: q step (t - T0)·NL + l, K / V row t). Returns the steps' q
    (steps, 6, 256), the appended rows (K, V: (steps, 256) each), every step's cache as it sees it (the
    prefill < T0, then the appends in order), and which steps are verified."""
    sched = [int(t) for t in schedule]
    # stale: a later pass rolls back to this position or before it (the positions after a rollback point were
    # computed on the rejected drafts, whether or not the schedule reaches them again)
    stale = [any(sched[j] <= t for j in range(i + 1, len(sched))) for i, t in enumerate(sched)]
    K, V = np.array(inp["K"], F32), np.array(inp["V"], F32)
    q, ka, va, caches, verified = [], [], [], [], []
    order = [(i, l) for i in range(len(sched)) for l in range(NL)] if pg == 1 else \
        [(g + j, l) for g in range(0, len(sched), pg) for l in range(NL) for j in range(pg)]   # the steps' order
    for i, l in order:
        t = sched[i]
        src = alt if stale[i] else inp
        q.append(np.asarray(src["q"][(t - T0) * NL + l], F32))
        ka.append(np.asarray(src["K"][l][t], F32))
        va.append(np.asarray(src["V"][l][t], F32))
        K[l][t], V[l][t] = ka[-1], va[-1]
        caches.append((K.copy(), V.copy()))
        verified.append(not stale[i])
    return dict(q=np.stack(q), appended=(np.stack(ka), np.stack(va)), caches=caches, verified=verified)


def make_inputs(T_total, steps, NL, seed=1):
    """q (steps, 6, 256), K, V (NL, T_total, 256) bf16 values (ref.attn.make_inputs per layer, with a
    few V elements spread over 2^-12 .. 2^-24 to exercise FP8 subnormal codes and f16 subnormals)."""
    from ref.attn import make_inputs as mk
    qs, Ks, Vs = [], [], []
    for l in range(NL):
        d = mk(T_total, steps, seed + 17 * l)
        qs.append(d["q"])
        Ks.append(d["K"])
        Vs.append(d["V"])
    rng = np.random.default_rng(seed)
    V = np.stack(Vs)
    idx = rng.integers(0, V.size, 64)
    V.reshape(-1)[idx] = (rng.choice([-1, 1], 64) * 2.0 ** -rng.integers(12, 25, 64)).astype(F32)
    from ref.attn import bf16
    return dict(q=np.stack(qs)[0], K=np.stack(Ks), V=bf16(V.astype(F32)))


# ----------------------------------------------------------------------------
# Self-check of the device identities (python3 ref/kv_pages.py check)
# ----------------------------------------------------------------------------

def _check():
    from ref.attn import block_max, block_sum
    res = {}
    # 1. f16 bits of a code from a packed word: high byte (w >>a 1) & 0xBF80, low byte ((w << 8) >>a 1) & 0xBF80
    w = np.arange(65536, dtype=np.uint32)
    sar = lambda x: ((x.astype(np.int64) - ((x & 0x8000) << 1)) >> 1) & 0xFFFF   # 16-bit arithmetic shift right
    hi = sar(w) & 0xBF80
    lo = sar((w << 8) & 0xFFFF) & 0xBF80
    want_hi = fp8.f16_bits(w >> 8).astype(np.int64)
    want_lo = fp8.f16_bits(w & 0xFF).astype(np.int64)
    nan = np.isin(w >> 8, [0x7F, 0xFF]) | np.isin(w & 0xFF, [0x7F, 0xFF])
    res["decode_bit_trick"] = bool(np.all((hi == want_hi) | nan) and np.all((lo == want_lo) | nan))
    # 2. V: f16(code * 2^-8) * f16(2^(E+8)) is exact = code * 2^E for every non-NaN code and E in range
    codes = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], np.uint8)
    d16 = fp8.f16_bits(codes).view(F16)
    ok = True
    for E in range(EMIN, EMAX + 1):
        s16 = F16(2.0 ** (E + 8))
        prod = (d16.astype(F32) * F32(s16)).astype(F16)                     # RNE to f16 of the exact product
        ok &= np.array_equal(prod.astype(np.float64), fp8.e4m3_decode(codes).astype(np.float64) * 2.0 ** E)
    res["v_scale_exact_f16"] = bool(ok)
    # 3. K: sum_i q_i (code_i 2^-8), then * 2^(E+8), equals sum_i q_i (code_i 2^E) in the same f32 order
    rng = np.random.default_rng(3)
    ok = True
    for _ in range(200):
        x = (rng.normal(0, 1, 32) * 2.0 ** rng.integers(-8, 6)).astype(F32)
        cds, sc = kv_encode(x)
        E = int(sc) - 127
        q = to_f16(rng.normal(0, 4, 32).astype(F32)).astype(F32)
        a = F32(0.0)
        b = F32(0.0)
        dv = fp8.f16_bits(cds).view(F16).astype(F32)
        sv = kv_decode(cds, sc)
        for i in range(32):
            a = _ftz(a + dv[i] * q[i])
            b = _ftz(b + sv[i] * q[i])
        ok &= bool(_ftz(a * F32(2.0 ** (E + 8))) == b)
    res["k_scale_fold_exact"] = bool(ok)
    # 4. stored values are exact in f16 (no rounding by the cache)
    x = (rng.normal(0, 1, (500, 32)) * 2.0 ** rng.integers(-20, 12, (500, 1))).astype(F32)
    sv = kv_decode(*kv_encode(x))
    res["stored_exact_in_f16"] = bool(np.array_equal(to_f16(sv).astype(F32), sv))
    # 5. fold == halving tree for powers of two
    ok = True
    for nr in (2, 4, 8, 16, 32):
        y = rng.normal(0, 3, (nr, NH)).astype(F32)
        ok &= np.array_equal(fold(y, np.maximum), block_max(y.reshape(-1), nr))
        ok &= np.array_equal(fold(y, lambda a, b: _ftz(a + b)), block_sum(y.reshape(-1), nr))
    res["fold_is_halving_tree"] = bool(ok)
    res["passed"] = all(res.values())
    return res


if __name__ == "__main__":
    import json
    print(json.dumps(_check(), indent=1))
