"""Largest values inside the drafter on real text, which fix the powers of two in gen/draft_pack.Scales (docs/drafter.md section 5), and the ranges of its steps and mins.

    python models/muse/experiments/draft_ranges.py GGUF_DIR TRANSCRIPTS [--texts chat,json --anchors 12]
The inputs and outputs of every product, hidden vectors before the norms, in f32 (ref/dflash.py), block of 6, over the whole context (position 0 included)."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent / "A1-acceptance")]
from accept import context, texts                                                        # noqa: E402
from models.muse.gen import draft_pack as dp                                              # noqa: E402
from models.muse.ref.dflash import Drafter                                                # noqa: E402
from models.muse.ref.model import GGUFWeights                                             # noqa: E402

BLOCK = 6


class Seen:
    """a drafter's weights that note what goes in and out"""

    def __init__(self, w): self.w, self.r = w, {}
    def scale(self, name): return self.w.scale(name)

    def note(self, name, x):
        x = np.abs(x.reshape(-1, x.shape[-1]))
        m, rms = float(x.max()), np.sqrt((x ** 2).mean(-1))
        a = self.r.setdefault(name, [0.0, 1e9, 0.0, []])
        a[0] = max(a[0], m); a[1] = min(a[1], float(rms.min())); a[2] = max(a[2], float(rms.max())); a[3].append(float(np.median(x)))

    def product(self, name, x):
        y = self.w.product(name, x)
        n = name.replace(".weight", "")
        self.note(n + " in", x); self.note(n + " out", y)
        return y


class Watched(Drafter):
    def norm(self, x, name):
        if "q_norm" not in name and "k_norm" not in name: self.w.note("before " + name.replace(".weight", ""), x)
        return super().norm(x, name)


def steps(g):
    """per kind of tensor: log2 of the largest and of nearly the smallest step, of the largest |M'|"""
    out = {}
    for k, (sh, t, _) in g.tensors.items():
        if t == 0 or len(sh) != 2: continue
        from models.muse.gen import pack
        lo, hi, mm = [], 0.0, 0.0
        m = pack.mat(g, k)
        S = np.abs(m.S[m.S != 0])
        out.setdefault((k.split(".")[2] if k.startswith("blk") else k, m.bits), []).append((np.log2(S.max()), np.log2(np.quantile(S[::max(1, S.size // 10 ** 6)], 1e-4)), 0 if m.M is None else np.log2(np.abs(m.M).max())))
        del m
    for k, v in sorted(out.items()):
        v = np.array(v)
        print(f"{k[0]:22} {k[1]} bits: log2 S at most {v[:, 0].max():6.1f}, 99.99 % above {v[:, 1].min():6.1f}; log2 |M'| at most {v[:, 2].max():6.1f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gguf"); p.add_argument("transcripts"); p.add_argument("--texts", default="chat,json"); p.add_argument("--anchors", type=int, default=12); p.add_argument("--no-steps", action="store_true")
    a = p.parse_args()
    gguf = Path(a.gguf)
    target, w = GGUFWeights(gguf / "KQuant-Dynamic-Q4_K_XL.gguf"), GGUFWeights(gguf / "dflash-Q4_K_M.gguf", drafter=True)
    if not a.no_steps: steps(w.g)
    d = Watched(Seen(w), target)
    for name, (ids, p0, n) in texts(a.transcripts, a.texts).items():
        ctx = context(d, a.transcripts, name, len(ids) - 1)
        at = np.linspace(p0, p0 + n - 1, a.anchors).astype(int)
        h = d.hidden([(ctx, P, ids[P]) for P in at], BLOCK)
        z = target.product("lm_head.weight", h[:, 1:].reshape(-1, h.shape[-1]))
        print(f"{name}: {len(ids)} positions, {len(at)} blocks; scores: largest {z.max():.1f}, of the winners {z.max(-1).min():.1f} .. {z.max():.1f}", flush=True)
        d.w.note("lm_head in", h)
    e = target.g.f32("token_embd.weight", 0, 8192)
    r = np.sqrt((e ** 2).mean(1))
    print(f"embedding rows: RMS {r.min():.3f} .. {r.max():.3f}, mean {r.mean():.4f}; mask {np.sqrt((target.embedding([d.c.mask_token_id]) ** 2).mean()):.3f}")
    for k, (m, lo, hi, med) in d.w.r.items(): print(f"{k:45} largest {m:9.2f}   RMS {lo:8.3f} .. {hi:8.3f}   median {np.median(med):8.4f}")


if __name__ == "__main__": main()
