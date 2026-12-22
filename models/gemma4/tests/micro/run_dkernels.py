"""The drafter's kernels (csl/dweights.csl, csl/dsoft.csl) on one PE against numpy; cycles.    python3 framework/tools/sim.py micro dkernels --node NODE --model models/gemma4"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.host.device import Device                         # noqa: E402
hw = "--artifact" in sys.argv
F32, F16, U32 = np.float32, np.float16, np.uint32
from models.gemma4.host.drafter import indices, words                    # noqa: E402
dev = Device(sys.argv[sys.argv.index("--artifact") + 1] if hw else Path(sys.argv[sys.argv.index("--dir") + 1]) / "out", "hw" if hw else "sim", 1)
rng = np.random.default_rng(3)
bits = lambda v: np.ascontiguousarray(v).view(U32)
put = lambda s, v: dev.put(s, bits(v), 0, 0, 1, 1)
get = lambda s, n, t=F32: dev.get(s, 0, 0, 1, 1, n, t)[0, 0]
bad = 0
rel = lambda u, v: float(np.sqrt(np.mean((u - v) ** 2) / np.mean(v ** 2)))
try:
    dev.launch("f_init")
    names = ["D64", "D32", "U32", "U128"]
    for w, (I, H, O) in enumerate([(64, 1, 16), (32, 1, 16), (16, 1, 32), (16, 1, 128)]):
        m, x = rng.normal(0, .3, 2048).astype(F16), rng.normal(0, 2, 128).astype(F16)
        put("m", m); put("x", x); put("c", np.array([w, 0, 0, 0], U32))
        dev.launch("f_run")
        y, tm = get("y", 64, F16).astype(float), get("tm", 2, U32).astype(int)
        want = np.einsum("io,hi->ho", m[:I * O].reshape(I, O).astype(float), x[:H * I].reshape(H, I).astype(float)).ravel()
        e = rel(y[:H * O], want); bad += e > 2e-3
        print(f"{names[w]:20s} {tm[1] - tm[0]:5d} cycles, error {e:.5f}", flush=True)
    for w, NH, D in ((4, 2, 256), (5, 8, 512), (5, 8, 512), (4, 2, 256), (5, 8, 512)):
        ss, hide, n, scale = rng.uniform(.3, 3, NH), int(rng.integers(0, 16)), 1, 1.5
        if NH == 8: n = min(16 - hide, 5)
        t = rng.normal(0, 8, (NH, 16)) + rng.normal(-5, 10, (NH, 1))                                     # log2 of the weights
        T = np.r_[(t / scale * np.sqrt(ss)[:, None]).T.ravel(), ss * D]
        put("T", np.r_[T, np.zeros(138 - len(T))].astype(F32)); put("c", np.array([w, F32(scale).view(U32), hide, n], U32))
        dev.launch("f_run")
        p, tm = get("p", 76, U32), get("tm", 2, U32).astype(int)
        k, l, wts = (p[:NH // 2].view(np.uint16) >> 7).astype(int), p[NH // 2:NH // 2 + NH].view(F32).astype(float), p[NH // 2 + NH:NH // 2 + NH + 8 * NH].view(F16).reshape(16, NH).T.astype(float)
        see = np.ones(16, bool); see[hide:hide + n] = False
        e = np.exp2(t) * see
        got = wts * np.exp2(k.astype(float))[:, None] / l[:, None]                                        # what the relay makes of it
        err = np.abs(got - e / e.sum(1, keepdims=True)).max(); el = np.abs(l / np.exp2(k.astype(float)) / wts.sum(1) - 1).max()
        c = l / e.sum(1)                                                                                  # the same factor for all columns and heads
        bad += err > 2e-3 or el > 2e-3 or np.ptp(np.log2(c)) > 5e-3
        print(f"softmax {NH} x 16     {tm[1] - tm[0]:5d} cycles, weights off by {err:.5f}, l {el:.5f}, factor 2^{np.log2(c).mean():.4f} +- {np.ptp(np.log2(c)):.4f}", flush=True)
    codes, st, c = rng.integers(-8, 8, (4, 64)), rng.uniform(.01, .1, 32).astype(F32), 3                     # unpacking to numbers: one chunk
    m = np.zeros(2048, np.uint16); m[64 * c:64 * c + 64] = words(codes); m[256 + 32 * c:288 + 32 * c] = st.astype(F16).view(np.uint16)
    put("m", m); put("c", np.array([6, c, 0, 0], U32)); dev.launch("f_run")
    e = rel(get("z", 1024, F16).astype(float)[256 * c:256 * c + 256].reshape(4, 64), codes * np.repeat(st.reshape(2, 16), 8, 0).reshape(4, 64)); bad += e > 1e-3
    print(f"D64 a chunk          {np.ptp(get('tm', 2, U32).astype(int)):5d} cycles, error {e:.5f}", flush=True)
    for w, n in ((7, 64), (8, 128)):                                                                         # to masked codes: all chunks, and the product
        codes, x, st = rng.integers(-8, 8, (16, n)), rng.normal(0, .8, 16), rng.uniform(.01, .3, n)
        m = np.concatenate([words((codes + 8)[indices(16, n)]).ravel(), (st * 2 ** 14).astype(F16).view(np.uint16)]); put("m", np.r_[m, np.zeros(2048 - len(m), np.uint16)])
        for c in range(n // 16): put("c", np.array([w, c, 0, 0], U32)); dev.launch("f_run")
        one = np.ptp(get("tm", 2, U32).astype(int))
        put("x", np.r_[x, np.zeros(112)].astype(F16)); put("c", np.array([w + 2, 0, 0, 0], U32)); dev.launch("f_run")
        e = rel(get("y", 64, F16).astype(float)[:n], (x[:, None] * codes * st).sum(0)); bad += e > 3e-3
        print(f"U{n} a chunk {one:5d} cycles, product {np.ptp(get('tm', 2, U32).astype(int)):5d}, error {e:.5f}", flush=True)
finally: dev.stop()
print("PASS" if not bad else "WRONG")
