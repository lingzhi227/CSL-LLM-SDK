"""Engine-order emulator of a region's blocks: every f32 / f16 operation of csl/{stream,router,cell,mid}.csl, in their order.

Works on the layers as gen/pack.py loads them (codes, scales, fused matrices), not on the packed cell words, so a packing error shows up as a
mismatch with the device. numpy; f32 + f16 arithmetic rounds to nearest even as the PE's does (f16 sums and products computed in f32 and rounded
once more are exact double roundings: 24 >= 2 * 11 + 2).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import reduction_feeds                                                                  # noqa: E402
from models.deepseek_v2_lite.config import DSV2LITE as CFG                                                             # noqa: E402
from models.deepseek_v2_lite.gen.pack import (C, EXPERTS, F16, F32, KA, PRE, SHARED, TOP_K, X, AttnLayer, MoeLayer,    # noqa: E402
                                              attn_roles, band_consts, mid_table, sigma_table, to_f16, two, vocab_f16)
from models.deepseek_v2_lite.gen.shape import D, GU, NH, QU                                                            # noqa: E402
from models.deepseek_v2_lite.ref import pool_engine, rope                                                              # noqa: E402

U32 = np.uint32
LOG2E = F32(1.4426950408889634)
EXP2 = (0.009582843631505966, 0.055906426161527634, 0.24024099111557007, 0.6931241750717163, 1.0)                      # csl/router.csl


def line_sum(coll, parts, offsets):
    """Root's f32 sum of a reduce line. parts [participants, ...]; offsets[p] = offset of participant p on the line."""
    feeds = reduction_feeds(coll)
    own = {o: parts[p] for p, o in enumerate(offsets)}

    def value(o):
        f = feeds[o]
        y = own.get(o)
        for k in ("acc", "fwd"):
            if k in f:
                y = value(f[k]) if y is None else y + value(f[k])
        return y
    sys.setrecursionlimit(10000)                                   # (as deep as a segment chain plus the leader chain)
    return value(coll.root)


def rsqrt(x):
    y = np.array(0x5F3759DF - (int(np.array(x, F32).view(U32)) >> 1), U32).view(F32)[()]
    half = F32(x * F32(0.5))
    for _ in range(4):
        yy = F32(y * y); hyy = F32(half * yy); c = F32(F32(1.5) - hyy); y = F32(y * c)
    return y


def norm_factor(ss, n):
    return rsqrt(F32(F32(ss * F32(1.0 / n)) + F32(CFG.norm_eps)))


def square_sum(h5):
    """[H, 5] f32 -> [H]: the stream PE's order."""
    s = h5 * h5
    return ((s[:, 0] + s[:, 1]) + (s[:, 2] + s[:, 3])) + s[:, 4]


def fold(v):
    """Sum of a power-of-two number of f32 by halving."""
    v = v.copy()
    while v.size > 1:
        v = v[:v.size // 2] + v[v.size // 2:]
    return v[0]


def choose(raw, r, kz, bias):
    """The router PE's choice from the 64 products: ids in rank order and their weights (softmax over all 64 logits raw r kz)."""
    key = raw + bias if bias != 0 else raw
    key = ((key.view(U32) & U32(0xFFFFFFC0)) | (EXPERTS - 1 - np.arange(EXPERTS)).astype(U32)).view(F32)
    ids = np.argsort(-key, kind="stable")[:TOP_K]
    y = raw * F32(F32(r * kz) * LOG2E)
    y = np.maximum(y - y[ids[0]], F32(-100.0))
    n = np.rint(y)
    f = y - n
    q = f * F32(EXP2[0])
    q = q + F32(EXP2[1])
    for c in EXP2[2:]:
        q = q * f
        q = q + F32(c)
    e = (q.view(U32) + (n.astype(np.int32).astype(U32) << U32(23))).view(F32)
    inv = F32(F32(1.0) / fold(e))
    return ids, e[ids] * inv


def activations(sums, r, p, L, ids):
    """Mid PEs: sums [W, 8 slices, gate / up, 4 channels] f32 -> a s_down 2^down_k [W, 8, 4] f16."""
    sl = np.r_[np.arange(SHARED), SHARED + ids]
    tab = mid_table(L)[:, sl].reshape(L.W, KA, 2, C)                 # [W, e, n, q]
    rp = np.r_[np.full(SHARED, r, F32), p * r].astype(F32)
    g = sums[:, :, 0] * (tab[:, :, 0] * r)                           # g 2^11
    t = sums[:, :, 1] * (tab[:, :, 1] * rp[None, :, None])
    q = np.clip(np.rint(g), -32768, 32767).astype(np.int32)          # @fs2xp16: round to nearest even, saturate
    w = sigma_table()[(q >> 6) + 512]
    t0 = (w & 0xFFFF).astype(np.uint16).view(F16)
    t1 = (w >> 16).astype(np.uint16).view(F16)
    s = t1 * (q & 63).astype(F16)
    s = s + t0
    t = t * g
    t = t * s.astype(F32)
    return t.astype(F16)


def norm_and_x(h5, norm):
    return (h5 * np.ldexp(norm, -PRE).reshape(h5.shape)).astype(F16)


def moe_block(plan, L, h):
    """One MLP block on h [hidden] f32. Returns the new h and the values the device records."""
    H, W = L.H, L.W
    ln, oy, ox = plan.lines, plan.off_y, plan.off_x
    h5 = h.reshape(H, X)
    # ---- stream PEs ----
    x = norm_and_x(h5, L.norm)
    x32 = x.astype(F32)
    rw = to_f16(L.router, L.router_k).astype(F32).reshape(EXPERTS, H, X)
    z = np.zeros((H, EXPERTS), F32)
    for c in range(X):
        z = z + rw[:, :, c].T * x32[:, c:c + 1]
    part = line_sum(ln["nrd"].coll, np.concatenate([square_sum(h5)[:, None], z], 1), oy)
    # ---- router PE ----
    r = norm_factor(part[0], plan.hidden)
    ids, p = choose(part[1:], r, two(PRE - L.router_k), F32(L.dense))
    sl = np.r_[np.arange(SHARED), SHARED + ids]
    # ---- A phase ----
    acc = np.empty((H, W, KA, 2, C), F32)
    for e, s in enumerate(sl):
        for n, which in enumerate(("gate", "up")):
            t = getattr(L, which)[s].astype(F32).reshape(W, C, H, X) * F32(256.0) * L.factor(which, s).reshape(W, C, H, 1)     # f16 code 2^8 2^-k, exact
            a = np.zeros((H, W, C), F32)
            for c in range(X):
                a = a + t[:, :, :, c].transpose(2, 0, 1) * x32[:, c][:, None, None]
            acc[:, :, e, n] = a
    sums = line_sum(ln["ard"].coll, acc, oy)                         # [W, e, n, q]
    # ---- mid PEs ----
    act = activations(sums, r, p, L, ids)                            # [W, e, q = 2 p + n]
    pkt = act.reshape(W, KA, C // 2, 2).transpose(0, 3, 2, 1)        # [W, n, p, e]
    # ---- B phase ----
    acc = np.zeros((W, H, X), F32)
    d = L.down[sl].astype(F32).reshape(KA, W, C // 2, 2, H, X) * F32(256.0) * np.stack([L.factor("down", s) for s in sl]).reshape(KA, W, C // 2, 2, H, 1)
    for n in range(2):
        for q in range(C // 2):
            for e in range(KA):
                acc = acc + d[e, :, q, n] * pkt[:, n, q, e].astype(F32)[:, None, None]
    total = line_sum(ln["brd"].coll, acc, ox)                        # [H, 5]
    out = (h5 + total * L.cb).reshape(-1)
    return out, dict(x=x, r=r, ids=ids, p=p, raw=part[1:], sums=sums.reshape(W, -1), packet=pkt.reshape(W, -1), total=total)


def attn_block(plan, L, h, band):
    """One attention block. band(sums [W, 32] f32, r) -> B packets [W, 32] f16: the band row and the pool (ref/pool_engine.py), or a test's stand-in."""
    H, W = plan.H, plan.W
    ln, oy, ox = plan.lines, plan.off_y, plan.off_x
    h5 = h.reshape(H, X)
    x = norm_and_x(h5, L.norm)
    r = norm_factor(line_sum(ln["nrd"].coll, square_sum(h5)[:, None], oy)[0], plan.hidden)
    roles = attn_roles(L, W, plan.shape)
    A = np.stack([a for a, _ in roles]).astype(F32).reshape(W, -1, H, X)                                               # [W, 32, H, c]
    acc = np.zeros((H, W, A.shape[1]), F32)
    for c in range(X):
        acc = acc + A[:, :, :, c].transpose(2, 0, 1) * x[:, c].astype(F32)[:, None, None]
    sums = line_sum(ln["ard"].coll, acc, oy)                         # [W, 32]
    pkt = band(sums, r)
    B = np.stack([b for _, b in roles]).astype(F32).reshape(W, -1, H, X)
    acc = np.zeros((W, H, X), F32)
    for c in range(B.shape[1]):
        acc = acc + B[:, c] * pkt[:, c].astype(F32)[:, None, None]
    total = line_sum(ln["brd"].coll, acc, ox)
    return (h5 + total * L.cb).reshape(-1), dict(x=x, r=r, sums=sums, packet=pkt, total=total)


class Cache:
    """What the pool keeps of one attention layer: normalised latents [positions, 14 nl], rotary keys [positions, nr, 14], f16."""

    def __init__(self, plan, T, N=None, K=None):
        s = plan.shape
        self.N, self.K = np.zeros((T, D * s.nl), F16), np.zeros((T, s.nr, D), F16)
        if N is not None:
            self.N[:len(N)], self.K[:len(K)] = N, K

    def band(self, plan, consts, t):
        """Band function (attn_block) at position t: the band row and the pool. consts [W]: the band PEs' factors of this layer."""
        s, p = plan.shape, plan.pool

        def step(sums, r):
            q, raw = np.zeros((s.slices, D, NH), F16), np.zeros(D * s.nl, F16)
            for g in range(s.slices):
                for u in range(GU):
                    v = pool_engine.band_in(p, g, u, sums[GU * g + u], r, consts[GU * g + u], t)
                    if u < QU: q[g, 2 * u:2 * u + 2] = v.reshape(2, NH)
                    elif g < s.nl: raw[D * g:D * g + D] = v
                    else: self.K[t, g - s.nl] = v
            o = pool_engine.step(p, t, q, self.N, self.K, raw)[0]            # [nl, 14, 16]
            out = np.zeros((plan.W, 2 * NH), F16)
            for g in range(s.nl):
                for u in range(QU):
                    out[GU * g + u] = o[g, 2 * u:2 * u + 2].reshape(-1)
            return out
        return step


def bands(plan, attn, caches, t):
    """The band functions of a region's attention blocks at position t."""
    c = band_consts(attn, plan.W, plan.shape, rope.INV_FREQ)
    return [ca.band(plan, c[:, 8 + n], t) for n, ca in enumerate(caches)]


def emb_block(plan, L, token):
    """The token's row as the B phase delivers it."""
    H, W = plan.H, plan.W
    acc = np.zeros((W, H, X), F32)
    acc[token // plan.vc] = vocab_f16(L, slice(token, token + 1)).astype(F32).reshape(H, X)
    total = line_sum(plan.lines["brd"].coll, acc, plan.off_x)
    return (F32(0.0) + total * two(-L.k)).reshape(-1)


def head_block(plan, L, h):
    """Argmax token and all logits (in the device's scale)."""
    H, W, VC = plan.H, plan.W, plan.vc
    x = norm_and_x(h.reshape(H, X), L.norm).astype(F32)
    V = L.w.shape[0]
    logits = np.full(W * VC, -3.0e38, F32)
    step = max(1, 4096 // VC)                                        # columns at a time
    for j in range(0, W, step):
        n = min(step, W - j)
        w = np.zeros((n * VC, X * H), F32)
        v = max(0, min(V, (j + n) * VC) - j * VC)
        w[:v] = vocab_f16(L, slice(j * VC, j * VC + v))
        w = w.reshape(n * VC, H, X)
        acc = np.zeros((H, n * VC), F32)
        for c in range(X):
            acc = acc + w[:, :, c].T * x[:, c:c + 1]
        s = line_sum(plan.lines["ard"].coll, acc, plan.off_y)
        logits[j * VC:j * VC + v] = s[:v]
    return int(np.argmax(logits)), logits                            # (the first, lowest id of equal maxima)


def run_region(plan, blocks, h, bands=()):
    """All MLP and attention blocks of a region for one position. bands[n]: band function of the n-th attention block. Returns h and the records."""
    out, n = [], 0
    for b in blocks:
        if isinstance(b, MoeLayer):
            h, rec = moe_block(plan, b, h)
        else:
            assert isinstance(b, AttnLayer)
            h, rec = attn_block(plan, b, h, bands[n])
            n += 1
        out.append(rec)
    return h, out


def generate(plans, blocks, prompt, max_new, stops=()):
    """The closed loop over one region or the regions of a wafer, from position 0: plans[r], blocks[r]; the embedding is the first block of the first
    region, the head the last of the last one. Returns the tokens and, per token, the relative gap to the runner-up."""
    out, gaps = [], []
    last = len(plans) - 1
    T = len(prompt) + max_new - 1
    attn = [[b for b in bl if isinstance(b, AttnLayer)] for bl in blocks]
    caches = [[Cache(p, T) for _ in a] for p, a in zip(plans, attn)]
    for t in range(T):
        h = emb_block(plans[0], blocks[0][0], prompt[t] if t < len(prompt) else out[-1])
        for r, (p, bl) in enumerate(zip(plans, blocks)):
            h, _ = run_region(p, bl[1 if r == 0 else 0:-1 if r == last else None], h, bands(p, attn[r], caches[r], t) if attn[r] else ())
        if t < len(prompt) - 1:
            continue
        nxt, logits = head_block(plans[last], blocks[last][-1], h)
        out.append(nxt)
        top = np.sort(logits)[-2:]
        gaps.append(float((top[1] - top[0]) / abs(top[1])))
        if nxt in stops or len(out) == max_new:
            break
    return out, gaps
