"""Engine-order emulator of a MoE block: every f32 / f16 operation of csl/{stream,router,cell,mid}.csl, in their order.

Works on the checkpoint's own tensors (gen/pack.MoeLayer), not on the packed cell words, so a packing error shows up
as a mismatch with the device. numpy; f32 + f16 arithmetic rounds to nearest even as the PE's does (f16 sums and
products computed in f32 and rounded once more are exact double roundings: 24 >= 2 * 11 + 2).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import reduction_feeds                      # noqa: E402
from models.gptoss20b.gen.pack import E, K, PRE, S, X, ROUTER_K, glu_table, gu_rows, mid_factor   # noqa: E402
from models.gptoss20b.ref.checkpoint import FP4                            # noqa: E402

F32, F16, U32 = np.float32, np.float16, np.uint32


def line_sum(coll, parts, offsets):
    """Root's f32 sum of a reduce line. parts [participants, ...]; offsets[p] = offset of participant p on the line."""
    feeds = reduction_feeds(coll)
    own = {o: parts[p] for p, o in enumerate(offsets)}
    root = coll.root

    def value(o):
        f = feeds[o]
        y = own.get(o)
        for k in ("acc", "fwd"):
            if k in f:
                y = value(f[k]) if y is None else y + value(f[k])
        return y
    # iterative evaluation (the recursion is as deep as a segment chain plus the leader chain: fine for <= 400 PEs)
    sys.setrecursionlimit(10000)
    return value(root)


def rsqrt(x):
    y = np.array(0x5F3759DF - (int(np.array(x, F32).view(U32)) >> 1), U32).view(F32)[()]
    half = F32(x * F32(0.5))
    for _ in range(4):
        yy = F32(y * y); hyy = F32(half * yy); c = F32(F32(1.5) - hyy); y = F32(y * c)
    return y


def exp(x):
    y = max(F32(x * F32(1.4426950408889634)), F32(-126.0))
    n = int(np.rint(y))
    f = F32(y - F32(n))
    q = F32(0.0013333558146428443)
    for c in (0.009618129107628477, 0.05550410866482158, 0.2402265069591007, 0.6931471805599453, 1.0):
        q = F32(F32(q * f) + F32(c))
    return F32(q * np.array((n + 127) << 23, U32).view(F32)[()])


def route(z):
    """ids (rank order) and p of the router PE for f32 logits z [32]."""
    key = ((z.view(U32) & U32(0xFFFFFFE0)) | (31 - np.arange(E)).astype(U32)).view(F32)
    ids = np.argsort(-key, kind="stable")[:K]
    p = [F32(1.0)] + [exp(F32(z[i] - z[ids[0]])) for i in ids[1:]]
    s = p[0]
    for v in p[1:]:
        s = F32(s + v)
    inv = F32(F32(1.0) / s)
    return ids, np.array([F32(v * inv) for v in p], F32)


def activations(sums, r, L, ids):
    """Mid PEs: sums [W, 64] in fabric order -> packet f16 [W, 32] before the weighting (order of the gates)."""
    W = L.W
    rows = gu_rows(W)
    bsel = np.empty((W, 4, K, 4), F32)                            # [n][e][q]
    for e, x in enumerate(ids):
        bsel[:, :, e, :] = (L.gu_b[x][rows] * S).astype(F32).reshape(W, 4, 4)
    v = sums * F32(r * mid_factor(L))
    v = v + bsel.reshape(W, 64)
    q = np.clip(np.rint(v), -32768, 32767).astype(np.int32)       # @fs2xp16: round to nearest even, saturate
    qg, qu = q[:, :32], q[:, 32:]
    t = glu_table()[(qg >> 6) + 512]
    t0 = (t & 0xFFFF).astype(np.uint16).view(F16)
    t1 = (t >> 16).astype(np.uint16).view(F16)
    y = t1 * (qg & 63).astype(F16)
    y = y + t0
    u = qu.astype(np.int16).astype(F16) * F16(7.0 / 32768.0)
    u = u + F16(1.0)
    return y * u


def packet_order(act, p):
    """act [W, n 2, e 4, q 4] * p_e -> [W, k 4, e 4, c' 2]."""
    W = act.shape[0]
    a = act.reshape(W, 2, K, 2, 2) * p.astype(F16)[None, None, :, None, None]     # [n][e][j][c']
    return a.transpose(0, 1, 3, 2, 4).reshape(W, 32)                               # k = 2n + j


def moe_block(plan, L, h):
    """One MoE block on h [hidden] f32. Returns the new h and the values the device records."""
    H, W = L.H, L.W
    ln = plan.lines
    oy, ox = plan.cell_y, plan.cell_x
    h8 = h.reshape(H, 8)
    # ---- stream PEs ----
    x = (h8 * np.ldexp(L.norm, -PRE).reshape(H, 8)).astype(F16)
    s = h8 * h8
    s = s[:, :4] + s[:, 4:]
    s = s[:, :2] + s[:, 2:]
    ss = s[:, 0] + s[:, 1]
    rw = np.ldexp(L.router, ROUTER_K).astype(F16).astype(F32).reshape(E, H, 8)
    z = np.zeros((H, E), F32)
    for c in range(8):
        z = z + rw[:, :, c].T * x[:, c:c + 1].astype(F32)
    part = line_sum(ln["nrd"].coll, np.concatenate([ss[:, None], z], 1), oy)
    # ---- router PE ----
    r = rsqrt(F32(F32(part[0] * F32(1.0 / (8 * H))) + F32(1e-5)))
    logits = part[1:] * F32(r * F32(2.0) ** (PRE - ROUTER_K)) + L.router_b
    ids, p = route(logits)
    # ---- A phase ----
    gu = (FP4[L.gu[ids]] * F32(2.0 ** -14)).astype(F32)            # [4, 2 inter, hidden]
    rows = gu_rows(W)
    acc = np.zeros((H, W, 4, K, 4), F32)                          # [n][e][q]
    for e in range(K):
        t = gu[e][rows].reshape(W, 4, 4, H, 8)                     # [W, n, q, H, c]
        a = np.zeros((H, W, 4, 4), F32)
        for c in range(8):
            a = a + t[:, :, :, :, c].transpose(3, 0, 1, 2) * x[:, c].astype(F32)[:, None, None, None]
        k = (L.gu_s[ids[e]][rows].astype(np.int64) - L.gu_s0)[:, :, np.arange(H) // 4].reshape(W, 4, 4, H).transpose(3, 0, 1, 2)
        acc[:, :, :, e, :] = (a.view(U32) + (k.astype(U32) << U32(23))).view(F32)
    sums = line_sum(ln["ard"].coll, acc.reshape(H, W, 64), oy)     # [W, 64]
    # ---- mid PEs ----
    act = activations(sums, r, L, ids)
    pkt = packet_order(act, p)
    # ---- B phase ----
    mult = np.ldexp(F32(1), L.down_s[ids].astype(np.int32) - L.down_s0)          # [4, hidden, blocks]
    d = FP4[L.down[ids]] * F32(2.0 ** -14)
    a = pkt.reshape(W, 4, K, 2).astype(F32)
    acc = np.zeros((W, H, 8), F32)
    for k in range(4):
        for e in range(K):
            m = mult[e][:, np.arange(W) // 4].reshape(H, 8, W).transpose(2, 0, 1)
            t = d[e].reshape(H, 8, W, 8).transpose(2, 0, 1, 3)
            for c in range(2):
                w = (t[:, :, :, 2 * k + c] * m).astype(F16).astype(F32)            # exact
                acc = acc + w * a[:, k, e, c][:, None, None]
    total = line_sum(ln["brd"].coll, acc, ox)                      # [H, 8]
    # ---- residual ----
    bias = np.zeros((H, 8), F32)
    for e in range(K):                                             # @fmacs: the product is not rounded before the add
        bias = (bias.astype(np.float64) + L.down_b[ids[e]].reshape(H, 8).astype(np.float64) * np.float64(p[e])).astype(F32)
    t = total * F32(F32(2.0) ** (L.down_s0 - 113))
    t = t + bias
    out = (h8 + t).reshape(-1)
    return out, dict(x=x, r=r, ids=ids, p=p, logits=logits, sums=sums, packet=pkt, total=total)


def attn_block(plan, L, h, t, K, V):
    """One attention block at position t. K, V [positions, groups, 64] f16: the cache, row t is written here.
    Returns the new h and the recorded values."""
    from models.gptoss20b.gen.pack import GW, NH, dims, f16_exponent, to_f16
    from models.gptoss20b.ref import pool_engine as pe
    H, W = plan.H, plan.W
    ln, oy, ox = plan.lines, plan.cell_y, plan.cell_x
    h8 = h.reshape(H, 8)
    x = (h8 * np.ldexp(L.norm, -PRE).reshape(H, 8)).astype(F16)
    s = h8 * h8
    s = s[:, :4] + s[:, 4:]
    s = s[:, :2] + s[:, 2:]
    ss = line_sum(ln["nrd"].coll, (s[:, 0] + s[:, 1])[:, None], oy)
    r = rsqrt(F32(F32(ss[0] * F32(1.0 / (8 * H))) + F32(1e-5)))
    # A phase: q, k, v sums of every mid PE
    roles = L.roles(W)
    ks = [f16_exponent(w) for w in (L.q, L.k, L.v)]
    ws = [to_f16(w, k).astype(F32) for w, k in zip((L.q, L.k, L.v), ks)]
    wa = np.zeros((W, 16, H, 8), F32)
    for j, (kind, rows) in enumerate(roles):
        if kind < 3:
            wa[j] = ws[kind][rows].reshape(16, H, 8)
    acc = np.zeros((H, W, 16), F32)
    for c in range(8):
        acc = acc + wa[:, :, :, c].transpose(2, 0, 1) * x[:, c].astype(F32)[:, None, None]
    sums = line_sum(ln["ard"].coll, acc, oy)                       # [W, 16]
    # band and pool
    G = L.groups
    q = np.zeros((G, NH, 64), F16)
    for j, (kind, rows) in enumerate(roles):
        if kind == 3:
            continue
        g, u = divmod(j, GW)
        c, i = divmod(u, 10)
        b = (L.q_b, L.k_b, L.v_b)[kind][rows]
        y = pe.band_in(sums[j], r, F32(2.0) ** (PRE - ks[kind]), b, t, kind, c)
        if kind == 0: q[g, i, dims(c)] = y
        if kind == 1: K[t, g, dims(c)] = y
        if kind == 2: V[t, g, dims(c)] = y
    o = np.stack([pe.step(plan.pool, t, L.full, q[g], K[:, g], V[:, g], L.sinks[NH * g:NH * g + NH])[0] for g in range(G)])
    pkt = np.zeros((W, 16), F16)
    for j, (kind, rows) in enumerate(roles):
        if kind == 0:
            g, u = divmod(j, GW)
            pkt[j] = o[g, u % 10, dims(u // 10)]
    # B phase
    ko = f16_exponent(L.o)
    wo = to_f16(L.o, ko).astype(F32)
    acc = np.zeros((W, H, 8), F32)
    wb = np.zeros((W, 16, H, 8), F32)
    for j, (kind, rows) in enumerate(roles):
        if kind == 0:
            wb[j] = wo[:, rows].reshape(H, 8, 16).transpose(2, 0, 1)
    for c in range(16):
        acc = acc + wb[:, c] * pkt[:, c].astype(F32)[:, None, None]
    total = line_sum(ln["brd"].coll, acc, ox)
    t32 = total * F32(F32(2.0) ** -ko)
    t32 = t32 + L.o_b.reshape(H, 8)
    return (h8 + t32).reshape(-1), dict(x=x, r=r, sums=sums, o=o, total=total)


def emb_block(plan, L, token):
    """The token's row as the B phase delivers it."""
    from models.gptoss20b.gen.pack import vocab_f16
    H, W = plan.H, plan.W
    acc = np.zeros((W, H, 8), F32)
    acc[token // plan.vc] = vocab_f16(L, slice(token, token + 1)).astype(F32).reshape(H, 8)
    total = line_sum(plan.lines["brd"].coll, acc, plan.cell_x)
    return (F32(0.0) + total * F32(F32(2.0) ** -L.k)).reshape(-1)


def head_block(plan, L, h):
    """Argmax token and its logit (in the device's scale)."""
    from models.gptoss20b.gen.pack import vocab_f16
    H, W, VC = plan.H, plan.W, plan.vc
    x = (h.reshape(H, 8) * np.ldexp(L.norm, -PRE).reshape(H, 8)).astype(F16).astype(F32)
    V = L.w.shape[0]
    logits = np.full(W * VC, -3.0e38, F32)
    step = max(1, 4096 // VC)                                     # columns at a time
    for j in range(0, W, step):
        n = min(step, W - j)
        w = np.zeros((n * VC, 8 * H), F32)
        v = max(0, min(V, (j + n) * VC) - j * VC)
        w[:v] = vocab_f16(L, slice(j * VC, j * VC + v))
        w = w.reshape(n * VC, H, 8)
        acc = np.zeros((H, n * VC), F32)
        for c in range(8):
            acc = acc + w[:, :, c].T * x[:, c:c + 1]
        s = line_sum(plan.lines["ard"].coll, acc, plan.cell_y)
        logits[j * VC:j * VC + v] = s[:v]
    t = int(np.argmax(logits))                                     # the first (lowest id) of equal maxima
    return t, logits


def generate(plan, blocks, prompt, max_new, stops=()):
    """The closed loop of a region that holds the whole model: tokens, and per generated token the gap to the runner-up."""
    from models.gptoss20b.gen.pack import AttnLayer
    attn = [b for b in blocks if isinstance(b, AttnLayer)]
    T = len(prompt) + max_new
    cache = [(np.zeros((T, b.groups, 64), F16), np.zeros((T, b.groups, 64), F16)) for b in attn]
    out, gaps = [], []
    for t in range(T - 1):
        tok = prompt[t] if t < len(prompt) else out[-1]
        h = emb_block(plan, blocks[0], tok)
        h, _ = run_region(plan, blocks[1:-1], h, t, cache)
        nxt, logits = head_block(plan, blocks[-1], h)
        if t >= len(prompt) - 1:
            out.append(nxt)
            top = np.sort(logits)[-2:]
            gaps.append(float((top[1] - top[0]) / abs(top[1])))
            if nxt in stops or len(out) == max_new:
                break
    return out, gaps


def generate_wafer(wafer, blocks, prompt, max_new, stops=()):
    """The same for a four-region wafer: blocks[r] = the region's blocks, the embedding first in region 0, the head last in region 3."""
    from models.gptoss20b.gen.pack import AttnLayer
    T = len(prompt) + max_new
    caches = [[(np.zeros((T, b.groups, 64), F16), np.zeros((T, b.groups, 64), F16)) for b in bl if isinstance(b, AttnLayer)] for bl in blocks]
    out, gaps = [], []
    for t in range(T - 1):
        tok = prompt[t] if t < len(prompt) else out[-1]
        h = emb_block(wafer.regions[0], blocks[0][0], tok)
        for r, (p, bl) in enumerate(zip(wafer.regions, blocks)):
            h, _ = run_region(p, bl[1 if r == 0 else 0:-1 if r == 3 else None], h, t, caches[r])
        nxt, logits = head_block(wafer.regions[3], blocks[3][-1], h)
        if t >= len(prompt) - 1:
            out.append(nxt)
            top = np.sort(logits)[-2:]
            gaps.append(float((top[1] - top[0]) / abs(top[1])))
            if nxt in stops or len(out) == max_new:
                break
    return out, gaps


def run_region(plan, blocks, h, t, cache):
    """All MoE and attention blocks of a region at position t. cache[n] = (K, V) of the n-th attention block. Returns h and the
    blocks' records."""
    out, n = [], 0
    for b in blocks:
        if hasattr(b, "gu"):
            h, rec = moe_block(plan, b, h)
        else:
            h, rec = attn_block(plan, b, h, t, *cache[n])
            n += 1
        out.append(rec)
    return h, out
