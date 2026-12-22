"""The quantizers on synthetic matrices (no checkpoint): python models/qwen4/tests/check_quant.py"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref.formats import LIB, expand, sym               # noqa: E402
from models.qwen4.tools.quantize import factor, gptq                # noqa: E402
torch.manual_seed(1)
torch.set_grad_enabled(False)
bad = 0
def check(n, ok, t=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {n} {t}")
# 1. a tile's scale and codes: on the grid, within range, no worse than a fine search over scales
w = torch.randn(64, 128) * .02
q = sym(w, 4, 16, 4)
worst = 0
for g in range(16):
    for t in range(8):
        a, b = w[4 * g:4 * g + 4, 16 * t:16 * t + 16].flatten(), q[4 * g:4 * g + 4, 16 * t:16 * t + 16].flatten()
        e = float((a - b).pow(2).sum())
        s = torch.linspace(.3, 1.3, 400) * a.abs().max() / 7.5
        s = torch.cat([s, -s])[:, None]
        best = float((a - s * torch.round(a / s).clamp(-8, 7)).pow(2).sum(1).min())
        worst = max(worst, e / best)
check("tile rounding against a search over 800 scales", worst < 1.10,
    f"(squared error at most {worst:.3f} times the best)")
# 2. error-compensated rounding: codes * scales = the rounded weights, and less output error than plain rounding on
#   correlated inputs
M, N = 3, 256
A = torch.randn(N, 24) @ torch.randn(24, N) * .3 + torch.eye(N) * .5
x = torch.randn(6000, N) @ A
xt = torch.randn(3000, N) @ A
H = x.T @ x / len(x)
W = torch.randn(M, 1024, N) * .02
r, c, s = gptq(W, factor(H), H.diagonal(), 4, 4, 16)
back = torch.from_numpy(c.astype(np.float32) * np.repeat(np.repeat(s, 4, 1), 16, 2))
check("codes times scales give the rounded weights", bool((back - r).abs().max() < 1e-6),
    f"(codes {c.min()} .. {c.max()})")
err = lambda Q: float(((W - Q) @ xt.T).pow(2).sum() / (W @ xt.T).pow(2).sum()) ** .5
p = torch.stack([sym(m, 4, 16, 4) for m in W])
check("held-out output error, compensated against plain", err(r) < .7 * err(p), f"({err(r):.4f} against {err(p):.4f})")
one = torch.cat([gptq(W[i:i + 1], factor(H), H.diagonal(), 4, 4, 16)[0] for i in range(M)])
check("several matrices in one call equal one by one", bool((one == r).all()))
# 3. own second moments per matrix
Hs = torch.stack([H, H * 2, H])
r3, _, _ = gptq(W, factor(Hs), Hs.diagonal(dim1=-2, dim2=-1), 4, 4, 16)
check("own moments per matrix (scaled ones change nothing)", bool((r3[0] == r[0]).all())
    and float((r3[1] - r[1]).norm() / r[1].norm()) < 2e-2)
# 4. the packed file format
E, C, D = 2, 512, 2048
W1 = torch.randn(E, 2 * C, D) * .02
W2 = torch.randn(E, D, C) * .02
I1, I2 = torch.eye(D), torch.eye(C)
a, ca, sa = gptq(W1, I1, I1.diagonal(), 4, 4, 16)
b, cb, sb = gptq(W2, I2, I2.diagonal(), 4, 16, 4)
pk = lambda k: ((k[..., 0::2] & 15) | ((k[..., 1::2] & 15) << 4)).astype(np.uint8)
z = dict(a=pk(ca), b=pk(cb), sa=sa, sb=sb)
for e in range(E):
    g, u, d = expand(z, e)
    check(f"packed file, expert {e}", bool((torch.cat([g, u]) - a[e]).abs().max() < 1e-6
        and (d - b[e]).abs().max() < 1e-6))
print("ALL OK" if not bad else f"{bad} FAILED")
sys.exit(bad > 0)
