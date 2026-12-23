#!/usr/bin/env python3
"""Random attention layers of one KV head and what the mid PEs would send at every step, for tests/test_pool.py (numpy only).

    python3 -m models.inkling2_mini.tests.make_pool [--n 1300]          the twin against ref/model.py's attention, no device. Once as the device computes, once with f32 in the place of its 16-bit numbers and 8-bit codes:
                                                                          the first error is the formats' (keys, values, queries, weights), the second the arithmetic's (the polynomial of 2^x)
"""
import argparse
import sys

import numpy as np

from ..gen import pack
from ..gen.pool import GROUP, role

F32 = np.float32
D = 48


def layer(rng, full, ext=1024):
    m = lambda n, s: rng.normal(0, s / np.sqrt(D), (n, D)).astype(F32)
    conv = lambda: rng.normal(0, .4, (4, 128) if full else (128, 4)).astype(F32)
    return pack.Attention(q=m(384, 2.4), k=m(128, 2.4), v=m(128, 1.5), gate=m(384, 1.5), o=np.zeros((D, 384), F32), rel=m(48, 2.), sink=m(3, 3.), norm=None, query=None, conv=None, full=full,
                          kdyn=m(4, .4) if full else None, vdyn=m(4, .4) if full else None, kconv=conv(), vconv=conv(), table=(rng.normal(0, .4, (16, ext)) * np.linspace(1.5, .5, ext)).astype(F32))


class Inputs:
    """the inputs x of q, k, v of any step of an application, and the sums the mid PE would have: true sums / (r KA)"""

    def __init__(self, layers, seed=7):
        self.rng, self.layers = np.random.default_rng(seed), layers
        self.out = [pack.attention_columns(L, GROUP)[0].astype(np.float64) for L in layers]           # [column][32][D]
        self.ka = [1 / 16., 1 / 8., 1 / 4., 1.][:len(layers)]
        self.base = self.rng.normal(0, 1, (6, D))                                                      # (positions share directions: some attend to each other)

    def step(self, layer):
        """-> x [3][D], r [3], sums [36][32]"""
        g = self.rng
        x = g.normal(0, .8, (3, D)) + g.normal(0, 1, (3, 1)) * self.base[g.integers(0, 6)] * g.choice([.3, 1., 2.])
        r = np.exp(g.uniform(-1, 1, 3)).astype(F32)
        x = x.astype(F32)
        t = self.out[layer] @ x.astype(np.float64).T                                                   # [column][32][input]
        s = np.concatenate([t[:, :24, 0] / r[0], t[:, 24:28, 1] / r[1], t[:, 28:, 2] / r[2]], 1) / self.ka[layer]
        return x, r, s.astype(F32)


def schedule(passes, LA, start, count, wave, back):
    """steps (position, pass, layer) as a region sees them: waves of positions, all of one pass, then all of the next. back: {wave number: positions to go back before it}"""
    o, t, n = [], start, 0
    while n < count:
        t -= back.get(n, 0)
        o += [(t + i, p, l) for p in range(passes) for i in range(wave) for l in range(LA)]
        t += wave; n += 1
    return o


def main():
    import torch
    from ..config import Config
    from ..gen.pool import Pool
    from ..ref.model import Model
    from ..ref.pool_engine import Head
    from framework.gen.collectives import ColorRegistry, Region, Scope
    a = argparse.ArgumentParser(); a.add_argument("--n", type=int, default=1300)
    n = a.parse_args().n
    c = Config(D=D, QH=3, KVH=1)
    ok = True
    for full, bits in ((False, 16), (True, 16), (True, 8)):
        rng = np.random.default_rng(5)
        L = layer(rng, full)
        l = 5 if full else 4
        assert (l in c.GLOBAL) == full
        pre, T = f"layers.{l}.attn.", lambda v: torch.from_numpy(np.ascontiguousarray(v, F32))
        w = {"wq_du.weight": L.q, "wk_dv.weight": L.k, "wv_dv.weight": L.v, "gate_attn.weight": L.gate, "wr_du.weight": L.rel, "attn_sink_proj.weight": L.sink, "wo_ud.weight": np.eye(384), "q_l2_clip.scale": np.ones((3, 128)),
             "rel_l2_clip.scale": np.ones((3, 16)), "rel_logits_proj.proj": L.table}
        for s, t, d in (("k", L.kconv, L.kdyn), ("v", L.vconv, L.vdyn)): w.update({f"{s}_sconv.static_w": t, f"{s}_sconv.weight_proj": d} if full else {f"{s}_sconv.weight": t[:, None]})

        class W:
            cfg = c
            def __call__(self, name): return T(w[name[len(pre):]])
        reg = ColorRegistry()
        pool = Pool(list(range(GROUP)), 1, reg, reg.alloc("link", 2, scope=Scope("link", (Region(0, 0, GROUP, 2),))), (full,), old=(8, 64, 16, bits) if full else ())
        inp = Inputs([L])
        m, twins = Model(W(), "golden"), [Head(pool, [L], inp.ka, half=t) for t in (np.float16, F32)]
        n_, err, clips, peak = n, [], 0, 0.0                                                             # (a full layer: from EXT on the old pool has the older positions)
        for t in range(n_):
            x, r, s = inp.step(0)
            m.t = t
            with torch.inference_mode(): g = m.attention(*(T(v[None]) for v in x), 0, l)[0].numpy()
            e = []
            for h in twins:
                o, rec = h.step(0, 0, t, r, s)
                mine = np.zeros((3, 128))
                for u in range(GROUP):
                    sl, k = role(u)
                    if sl is not None: mine[:, 16 * sl + 4 * k:][:, :4] = o[u].reshape(3, 4)
                e.append(np.abs(mine.reshape(-1) - g).max() / np.abs(g).max())
            err.append(e); clips += int(rec["n5"][0] > 512) + int(rec["n5"][3] > 512); peak = max(peak, float(np.abs(rec["y"][np.broadcast_to(rec["seen"][:, None], rec["y"].shape)]).max()))
        err = np.array(err)
        print(f"{f'full, old pool with {bits} bits' if full else 'window'}: {n_} positions, relative error median {np.median(err[:, 0]):.1e}, largest {err[:, 0].max():.1e}; with f32 instead of f16 largest {err[:, 1].max():.1e}; {clips} clipped q0 or k; largest |score log2 e| {peak:.1f}")
        ok &= err[:, 0].max() < (1e-2 if bits == 16 else 2e-2) and err[:, 1].max() < 3e-4
    print("OK" if ok else "WRONG")
    return not ok


if __name__ == "__main__": sys.exit(main())
