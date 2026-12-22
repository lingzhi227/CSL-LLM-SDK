"""The twin of the sparse attention's wafer part (ref/qsa_engine.py: band, pool with K, V and index keys in E4M3 with a
power of two per 32 values, norms, f16, interpolated threshold) against the exact reference (ref/model.py qsa, f32)
on real inputs and weights of a layer:

    python -m models.qwen4.tests.check_qsa --model DIR --x x3.npy --layer 3 --T 8192 --n 60          (x: the
      attention block's inputs [T, 2048], captured from the exact model)

Prints the relative error of the attention output (16 heads x 256, before the output gate) at n positions from 2,052
on and some below, with one and with two histograms, and how many blocks were chosen.
"""
import argparse, time
import numpy as np
import torch
import torch.nn.functional as F

from ..gen.qsa import UP_SCALE, QsaPlan
from ..ref import model as M
from ..ref import qsa_engine as E

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--x", required=True)
ap.add_argument("--layer", type=int, default=3)
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--detail", default="", help="positions to explain: the twin's choice of blocks against the exact one")
ap.add_argument("--width", type=float, help="of a histogram bin (default: host/pool.production_constants)")
a = ap.parse_args()
if a.width is None:
    from ..host.pool import production_constants
    a.width = float(production_constants(a.layer)[0])
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
T, C, t_ = a.T, M.C, time.time()
w = M.Weights(a.model)
P = f"layers.{a.layer}.self_attn."
x = torch.from_numpy(np.load(a.x, mmap_mode="r")[:T].copy())
q = F.linear(x, w(P + "q_proj.weight")).view(T, 16, 512)[..., :256]
k = F.linear(x, w(P + "k_proj.weight")).view(T, 2, 256)
v = F.linear(x, w(P + "v_proj.weight")).view(T, 2, 256)
iq, ik = F.linear(x, w(P + "indexer.index_qk_proj.weight")).split([512, 128], -1)
p = QsaPlan(N=128, SF=-(-T // (4 * 129)), bud=C.index_budget, front="band", model="CS3")
b = E.Band(p, {n: 1 + w(P + s).float().numpy() for n, s in (("q", "q_norm.weight"), ("k", "k_norm.weight"),
    ("iq", "indexer.q_layernorm.weight"), ("ik", "indexer.k_layernorm.weight"))}, M.INV.numpy(), 0, 1 / a.width)
from ..ref.formats import e4m3
# the reference's choice like the pool's (ref/model.py with select, tests/gate_long.py) against the twin's
B8 = None
same = []
def chosen_like_pool(t, info):
    """twin: blocks with S >= th, at most LM per page; reference: E.pool_choice on its own scores (index keys in E4M3
      per 32 values, f32 sums); also Pool.threshold == E.pool_threshold on the twin's scores"""
    S, NE, th = info["S"], info["NE"], info["th"]
    flat = np.concatenate([S[j][x, :NE[j][x]] for j in range(E.GROUPS) for x in range(p.W)])
    twin = sorted(p.W * sl + x for x in range(p.W) for sl in sorted(E.GROUPS * e_ + j for j in range(E.GROUPS)
        for e_ in range(NE[j][x]) if S[j][x, e_] >= th)[:E.LM])
    s8 = (B8[:(t + 1) // 4] @ IQ[t].T).relu().sum(-1).numpy()
    ref = E.pool_choice(s8, a.width, 1e9)
    same.append((float(E.pool_threshold(flat, p.bud, a.width, 1e9)) == float(th), len(np.setdiff1d(twin, ref))
        + len(np.setdiff1d(ref, twin))))
DET = [int(v) for v in a.detail.split(",") if v]
ts = sorted({int(t) for t in np.linspace(2052, T - 1, a.n)} | {5, 700, 2050} | set(DET))
ts = [t for t in ts if t < T]
pool = E.Pool(p, 1e9, a.width)
raw = [z.numpy() for z in (q, k, v, iq.view(T, 4, 128), ik)]
packets = {}
need = {u for t in ts for u in range(t & ~3, t + 1)}
big = np.zeros(3)
for t in range(T):  # all positions into the pool, as the steps leave them (blocks in E4M3 after their 4th position)
    g = b.down(t, *(z[t] for z in raw))
    if t in need: packets[t] = g
    pool.store(t, *g[1:2], *g[3:])
    pool.settle(t)
    big = np.maximum(big, [np.abs(g[3].astype(np.float32) * g[5]["r_k"][:, None, None]).max(), np.abs(g[4]).max(),
        np.abs(g[1]).max()])
print(f"layer {a.layer}: {T} positions stored in {p.SF} slots of 129 pages, {time.time() - t_:.0f} s; largest f16 values: K {big[0]:.1f}, V {big[1]:.2f}, index keys {big[2]:.1f}",
    flush=True)
pos = torch.arange(T)
Q = M.rope(M.rms(q, w(P + "q_norm.weight")), pos)
K = M.rope(M.rms(k, w(P + "k_norm.weight")), pos)
IQ = M.rope(M.rms(iq.view(T, 4, 128), w(P + "indexer.q_layernorm.weight")), pos)
nb = T // 4
B = M.rope(M.rms(ik[:nb * 4].view(nb, 4, 128).mean(1), w(P + "indexer.k_layernorm.weight")), 4 * torch.arange(nb))
res = {}
B8 = e4m3(B)
for t in ts:
    n = t + 1
    full = n // 4
    o = torch.empty(16, 256)
    if full > C.index_budget:
        s = (B[:full] @ IQ[t].T).relu().sum(-1)
        sel = s.sort(descending=True, stable=True).indices[:C.index_budget].sort().values
    else: sel = torch.arange(full)
    i = torch.cat([(sel[:, None] * 4 + torch.arange(4)).flatten(), torch.arange(full * 4, n)])
    for g in range(2): o[8 * g:8 * g + 8] = torch.softmax(Q[t, 8 * g:8 * g + 8] @ K[i, g].T / 16, -1) @ v[i, g]
    o = o.numpy()
    e = []
    # the newest block of t's page (f16) is t's own again, not the last one stored there
    for u in range(t & ~3, t): pool.store(u, *packets[u][1:2], *packets[u][3:])
    for lim in (1e9, 0):
        pool.limit = np.float32(lim)
        A, L = pool.step(t, *packets[t])
        if lim == 1e9 and full > C.index_budget: chosen_like_pool(t, pool.info)
        assert np.isfinite(A).all()
        got = b.up(A, L).astype(np.float32) / UP_SCALE
        d = np.linalg.norm(got - o) / np.linalg.norm(o)
        e.append((d, pool.info.get("chosen", full), pool.info["fullest"] if pool.info["sel"] else 0,
            pool.info.get("boundary", 0)))
    res[t] = e
    if t in DET and full > C.index_budget:  # the twin's blocks: slot GROUPS e + j of page x is block W slot + x
        pool.limit = np.float32(1e9)
        pool.step(t, *packets[t])
        S, NE, th = pool.info["S"], pool.info["NE"], pool.info["th"]
        mine = np.array(sorted(p.W * (E.GROUPS * e_ + j) + x for j in range(E.GROUPS) for x in range(p.W)
            for e_ in range(NE[j][x]) if S[j][x, e_] >= th))
        ex = sel.numpy()
        def att(blocks):
            j = torch.cat([(torch.as_tensor(blocks)[:, None] * 4 + torch.arange(4)).flatten(),
                torch.arange(full * 4, n)])
            y = torch.empty(16, 256)
            m = {}
            for g in range(2):
                pr = torch.softmax(Q[t, 8 * g:8 * g + 8] @ K[j, g].T / 16, -1)
                y[8 * g:8 * g + 8] = pr @ v[j, g]
                m[g] = pr[:, :4 * len(blocks)].reshape(8, -1, 4).sum(-1).mean(0)
            return y.numpy(), m
        _, m = att(ex)
        miss, extra = np.setdiff1d(ex, mine), np.setdiff1d(mine, ex)
        idx = {b: i for i, b in enumerate(ex)}
        wt = lambda b: max(float(m[0][idx[b]]), float(m[1][idx[b]]))
        miss = sorted(miss, key=lambda b: -wt(b))
        rank = {int(b): i for i, b in enumerate(s.sort(descending=True, stable=True).indices.tolist())}
        tw = lambda b: float(S[(b // p.W) % E.GROUPS][b % p.W, (b // p.W) // E.GROUPS])
        print(f"   position {t}: exact 512th score {float(s.sort(descending=True).values[C.index_budget - 1]):.4g}, the twin's threshold {th:.4g}; the twin chose {len(mine)} blocks, {len(miss)} of the exact 512 not: "
            + ", ".join(f"{b} (weight {wt(b):.1e}, exact score {float(s[b]):.4g} rank {rank[int(b)]}, twin's {tw(b):.4g})"
            for b in miss[:4]) + f"; {len(extra)} others; "
            f"exact model with the twin's blocks: error {np.linalg.norm(att(mine)[0] - o) / np.linalg.norm(o):.1e}; twin {e[0][0]:.1e}; largest weight of a block {max(float(m[0].max()), float(m[1].max())):.2f}",
            flush=True)
        y2, m2 = att(mine)
        i2 = {b: i for i, b in enumerate(mine)}
        w2 = lambda b: max(float(m2[0][i2[b]]), float(m2[1][i2[b]]))
        extra = sorted(extra, key=lambda b: -w2(b))
        top = s.sort(descending=True, stable=True).indices[:len(mine)].sort().values.numpy()
        print(f"   position {t}: blocks the twin chose beyond the exact 512: "
            + ", ".join(f"{b} (weight {w2(b):.1e}, exact rank {rank[int(b)]})" for b in extra[:4])
            + f"; the exact model with its own best {len(mine)} blocks instead of 512: error {np.linalg.norm(att(top)[0] - o) / np.linalg.norm(o):.1e}",
            flush=True)
    if t < 2052 or len(res) % 20 == 0:
        print(f"   position {t}: error {e[0][0]:.1e} / {e[1][0]:.1e}, blocks {e[0][1]} / {e[1][1]}, fullest page {e[0][2]}, {time.time() - t_:.0f} s",
            flush=True)
z = np.array([res[t] for t in ts if t >= 2052])
far = [t for t in ts if t >= 2052]
worst = sorted(far, key=lambda t: -res[t][0][0])[:3]
print(f"layer {a.layer}, largest errors (one histogram): "
    + ", ".join(f"position {t} {res[t][0][0]:.1e} ({res[t][0][1]} blocks)" for t in worst))
for r, name in ((0, "one histogram"), (1, "two")):
    d, c = z[:, r, 0], np.abs(z[:, r, 1] - C.index_budget)
    print(f"layer {a.layer}, {len(z)} positions beyond 2,051, {name}: error of the attention output median {np.median(d):.1e}, 95 % {np.quantile(d, .95):.1e}, worst {d.max():.1e}; blocks off median {np.median(c):.0f}, worst {c.max():.0f}; fullest page median {np.median(z[:, r, 2]):.0f}, worst {z[:, r, 2].max():.0f}; boundary bin median {np.median(z[:, r, 3]):.0f}, worst {z[:, r, 3].max():.0f}")
if same:
    print(f"layer {a.layer}, the reference choosing like the pool (width {a.width:.4g}, one histogram) against the twin's choice, {len(same)} positions: the twin's threshold = pool_threshold on its scores in {sum(x for x, _ in same)}; "
        f"the same blocks in {sum(d == 0 for _, d in same)}, blocks that differ: median {np.median([d for _, d in same]):.0f}, largest {max(d for _, d in same)}")
