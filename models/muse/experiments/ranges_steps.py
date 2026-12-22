"""Ranges of the K-quant steps and mins per tensor, which decide their f16 scaling (docs/design.md section 4).   python models/muse/experiments/ranges_steps.py GGUF"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.ref.gguf import GGUF                                  # noqa: E402
g = GGUF(sys.argv[1]); out = {}
for k, (sh, t, o) in g.tensors.items():
    if t == 0 or len(sh) != 2: continue
    bits = {12: 4, 13: 5, 14: 6}[t]; smax = mmax = 0.0; hist = np.zeros(40, np.int64); rat = 0.0; neg = zero = 0
    for r in range(0, sh[0], 4096):
        c = g.codes(k, r, min(r + 4096, sh[0])); per = 256 // c.blocks
        S = np.repeat(c.d.astype(np.float64), per, 1) * c.ls
        neg += int((S < 0).sum()); zero += int((S == 0).sum()); a = np.abs(S)
        smax = max(smax, a.max()); nz = a[a > 0]; hist += np.bincount(np.clip(-np.floor(np.log2(nz)).astype(int), 0, 39), minlength=40)
        if c.lm is not None:
            M = np.repeat(c.dmin.astype(np.float64), per, 1) * c.lm - S * 2 ** (bits - 1); mmax = max(mmax, np.abs(M).max()); rat = max(rat, (np.abs(M)[S > 0] / S[S > 0]).max())
    cum = np.cumsum(hist) / hist.sum(); lo = int(np.argmax(cum > 0.9999))
    out.setdefault((k.split(".")[2] if k.startswith("blk") else k, bits), []).append((np.log2(smax), lo, np.log2(mmax) if mmax else 0, rat, neg, zero))
for k, v in sorted(out.items()):
    a = np.array(v); print(f"{k[0]:20} {k[1]} bits, {len(v):2} tensors: log2 max S {a[:, 0].min():6.1f} .. {a[:, 0].max():6.1f};  99.99 % of S above 2^-{a[:, 1].max():.0f};  log2 max |M'| {a[:, 2].max():6.1f};  max |M'| / S {a[:, 3].max():9.1f};  negative {int(a[:, 4].sum())} zero {int(a[:, 5].sum())}")
