"""The experts' 4-bit (or 5-bit) codes: error-compensated rounding (GPTQ, ref/gptq.c) with the activations of the exact
model on calibration text.

    python models/qwen4/tools/quantize.py --model MODEL --calib calib.json --out Q4 [--layers 0 40] [--trial 3 20
      --held texts.json]

Per layer: the calibration text runs through the exact layer; second moments of the experts' inputs (the same for all
experts, mixed with an expert's own) and of every expert's activations; then gate, up, down.
Also the shared expert of every layer (rounded with its own inputs, weighted by its gate) and, behind layer 39, the
drafting layer's experts (inputs: the model's last streams and the following tokens of the same text).
A layer whose file exists is not made again, so a run that was stopped can be started again with the same command.
Output: <out>/L<l>.npz (drafting layer: mtp.npz) = codes a [256, 1024, 2048 / 2] and b [256, 2048, 512 / 2] (u8, the
  even index in the low nibble, two's complement), scales sa [256, 256, 128], sb [256, 128, 128] (f32);
  <out>/shared.npz = the same for the shared experts, first index = layer, 40 = drafting layer.
--trial: no output; for these layers, the error of the experts' output on held-out text for several methods.
"""
import argparse, ctypes, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.config import C                                  # noqa: E402
from models.qwen4.ref.formats import LIB as QLIB, sym                           # noqa: E402
from models.qwen4.ref.model import Model, Weights, _limit, kernel          # noqa: E402

GPTQ = kernel("gptq")
LIB = GPTQ.gptq
LIB.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
E, CH, D = C.experts, C.expert_inter, C.hidden


def factor(H, damp=0.01):
    """upper Cholesky factor U of inverse(H): inverse(H) = U^T U is the usual form; torch gives L L^T, so U = L^T"""
    H = H + damp * H.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(H.shape[-1])
    L = torch.linalg.cholesky(H)
    return torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)


def gptq(W, U, d, bits, ro, ci):
    """W [M, R, N] -> rounded copy, codes, scales"""
    M, R, N = W.shape
    w = W.contiguous().clone()
    U = U.contiguous()
    d = d.contiguous()
    one = U.dim() == 2
    codes = np.empty((M, R, N), np.int8)
    sc = np.empty((M, R // ro, N // ci), np.float32)
    LIB(M, w.numpy().ctypes.data, R, N, U.numpy().ctypes.data, d.numpy().ctypes.data, int(one), bits, ro, ci,
        codes.ctypes.data, sc.ctypes.data)
    return w, codes, sc


class Layer:
    """what quantizing the experts of one layer needs: the inputs x of the calibration text and who reads them"""

    def __init__(self, m, l, x, blend=0):
        self.m, self.l, self.x, self.p = m, l, x, (f"layers.{l}." if l >= 0 else "mtp.layers.0.") + "mlp."
        p = torch.softmax(F.linear(x, m.w(self.p + "gate.weight")), -1)
        pr, self.ids = p.topk(C.top_k, -1)
        self.pr = pr / pr.sum(-1, keepdim=True)
        self.H = (x.T @ x) / len(x)
        self.U, self.blend = factor(self.H), blend

    def members(self, e):
        if e < 0: return self.x, torch.sigmoid(F.linear(self.x, self.m.w(self.p + "shared_expert_gate.weight")))[:, 0]
        t, r = torch.where(self.ids == e)
        return self.x[t], self.pr[t, r]

    def experts(self, es, bits=(4, 4), tile=(16, 4), own=0):
        """rounded gate + up [M, 1024, 2048] and down [M, 2048, 512] of the experts es, their codes and scales; the C
        kernel works on one expert per thread. own > 0: second moment of each expert's own inputs, with `own`
        pseudo-samples of the common one"""
        w = [self.m.w.expert(self.l, e) if e >= 0 else tuple(self.m.w(f"{self.p}shared_expert.{k}_proj.weight")
            for k in ("gate", "up", "down")) for e in es]
        gu = torch.stack([torch.cat([g, u]) for g, u, _ in w])
        dn = torch.stack([d for _, _, d in w])
        U, Hd, Ha = self.U, self.H.diagonal(), []
        if own: U, Hd = [], []
        for (g, u, _), e in zip(w, es):
            xs, pr = self.members(e)
            n = len(xs)
            if own:
                H = ((xs * pr[:, None] ** 2).T @ xs / max(float((pr ** 2).mean()) if n else 1., 1e-9)
                    + own * self.H) / (n + own)
                U.append(factor(H))
                Hd.append(H.diagonal().clone())
            a = F.silu(F.linear(xs, g)) * F.linear(xs, u) * pr[:, None]
            h = a.T @ a / max(1, n)
            d = h.diagonal().clone()
            d = d if float(d.sum()) > 0 else torch.ones(CH)
            # 256 pseudo-samples of independent channels
            Ha.append((n * h + 256 * torch.diag(.5 * d + .5 * d.mean())) / (n + 256))
        if own: U, Hd = torch.stack(U), torch.stack(Hd)
        Ha = torch.stack(Ha)
        wa, ca, sa = gptq(gu, U, Hd, bits[0], tile[1], tile[0])
        wb, cb, sb = gptq(dn, factor(Ha), Ha.diagonal(dim1=-2, dim2=-1), bits[1], tile[0], tile[1])
        return (wa, wb), (ca, sa, cb, sb)


def packed(c): return (c[..., 0::2] & 15).astype(np.uint8) | ((c[..., 1::2] & 15) << 4).astype(np.uint8)


def write_layer(L, a, name, log):
    """codes of all 256 experts of one layer"""
    out = dict(a=np.empty((E, 2 * CH, D // 2), np.uint8), b=np.empty((E, D, CH // 2), np.uint8),
        sa=np.empty((E, 2 * CH // 4, D // 16), np.float32), sb=np.empty((E, D // 16, CH // 4), np.float32))
    few = 0
    for e0 in range(0, E, a.threads):
        es = list(range(e0, min(E, e0 + a.threads)))
        k = slice(e0, e0 + len(es))
        _, (ca, sa, cb, sb) = L.experts(es, bits=tuple(a.bits), own=a.own)
        out["a"][k], out["b"][k], out["sa"][k], out["sb"][k] = packed(ca), packed(cb), sa, sb
        few += sum(int((L.ids == e).sum()) < 64 for e in es)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tmp = Path(a.out) / f".{name}.npz"
    np.savez(tmp, **out)
    tmp.rename(Path(a.out) / f"{name}.npz")
    log(f"{name}: written; {few} experts had fewer than 64 calibration tokens")


def shared_error(L, gu, dn):
    """relative error of the shared expert's output on the calibration text: plain rounding, these matrices"""
    g, u, d = (L.m.w(f"{L.p}shared_expert.{k}_proj.weight") for k in ("gate", "up", "down"))
    x, pr = L.members(-1)
    x, pr = x[::4], pr[::4, None]
    f = lambda g, u, d: F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d) * pr
    y = f(g, u, d)
    r = lambda z: float(((z - y).pow(2).sum() / y.pow(2).sum()) ** .5)
    return r(f(sym(g, 4, 16, 4), sym(u, 4, 16, 4), sym(d, 4, 4, 16))), r(f(gu[:CH], gu[CH:], dn))


def trial(m, l, cal, held, log):
    L = Layer(m, l, cal)
    p = torch.softmax(F.linear(held, m.w(f"layers.{l}.mlp.gate.weight")), -1)
    pr, ids = p.topk(C.top_k, -1)
    pr = pr / pr.sum(-1, keepdim=True)
    some = ids.unique()[::8].tolist()
    err, ref = {}, 0.
    q = {n: L.experts(some, **k)[0] for n, k in dict(g4=dict(), g4own=dict(own=2048), g5=dict(bits=(5, 5))).items()}
    for i, e in enumerate(some):
        t, r = torch.where(ids == e)
        xs, pw = held[t], pr[t, r][:, None]
        g, u, d = m.w.expert(l, e)
        y = F.linear(F.silu(F.linear(xs, g)) * F.linear(xs, u), d) * pw
        ref += float(y.pow(2).sum())
        f = lambda n, gu, dn: err.__setitem__(n, err.get(n, 0)
            + float((F.linear(F.silu(F.linear(xs, gu[:CH])) * F.linear(xs, gu[CH:]), dn) * pw - y).pow(2).sum()))
        gu = torch.cat([g, u])
        f("plain 4", sym(gu, 4, 16, 4), sym(d, 4, 4, 16))
        f("plain 5", sym(gu, 5, 16, 4), sym(d, 5, 4, 16))
        f("plain 6", sym(gu, 6, 16, 4), sym(d, 6, 4, 16))
        a4, b4 = q["g4"][0][i], q["g4"][1][i]
        f("gptq 4", a4, b4)
        f("gptq 4, down exact", a4, d)
        f("gptq 4, gate and up exact", gu, b4)
        f("gptq 4 own", q["g4own"][0][i], q["g4own"][1][i])
        f("gptq 5", q["g5"][0][i], q["g5"][1][i])
        f("gptq gate up 4, down 5", a4, q["g5"][1][i])
    log(f"layer {l}: error of the experts' output on held-out text, relative (rms), {len(some)} experts: "
        + ", ".join(f"{n} {(v / ref) ** .5:.3f}" for n, v in err.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out")
    ap.add_argument("--layers", type=int, nargs=2, default=(0, C.layers))
    ap.add_argument("--bits", type=int, nargs=2, default=(4, 4))
    ap.add_argument("--own", type=int, default=0)
    ap.add_argument("--trial", type=int, nargs="*")
    ap.add_argument("--held")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    _limit(GPTQ)
    _limit(QLIB)
    m = Model(Weights(a.model))
    t0 = time.time()
    log = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True)
    assert a.trial or tuple(a.bits) == (4, 4), "the packed files hold 4-bit codes"
    seqs = json.loads(Path(a.calib).read_text())
    held = [v["ids"] for k, v in json.loads(Path(a.held).read_text()).items()
        if k != "long_document"] if a.trial else []
    runs = [dict(ids=s, h=m.embed(s), st=m.new_state()) for s in seqs + held]
    for r in runs: r["st"]["ids"] = list(r["ids"])
    log(f"{len(seqs)} calibration sequences, {sum(map(len, seqs))} tokens; {len(held)} held-out")
    last = max(a.trial) if a.trial else a.layers[1] - 1
    sh = {k: [None] * (C.layers + 1) for k in ("a", "b", "sa", "sb")}

    def extra(L, l):
        # (its own inputs are all inputs: the common moment is only the damping)
        (wa, wb), (ca, sa, cb, sb) = L.experts([-1], own=1)
        for k, v in zip(("a", "b", "sa", "sb"), (packed(ca[0]), packed(cb[0]), sa[0], sb[0])): sh[k][l] = v
        log(f"layer {l}: shared expert, error of its output: plain {shared_error(L, wa[0], wb[0])[0]:.3f}, compensated {shared_error(L, wa[0], wb[0])[1]:.3f}")

    for l in range(last + 1):
        for r in runs:
            r["h"] = m.first(l, r["h"], r["st"]["layers"][l], r["ids"], r["st"], 0)
            r["st"]["layers"][l].clear()
        lens = [len(r["ids"]) for r in runs]
        h = torch.cat([r["h"] for r in runs])
        p = f"layers.{l}."
        x, j = m.mix(p + "mlp_hyper_connection.", h)
        nc = sum(map(len, seqs))
        if a.trial is None or l in a.trial:
            if a.trial: trial(m, l, x[:nc], x[nc:], log)
            elif l >= a.layers[0]:
                L = Layer(m, l, x[:nc])
                extra(L, l)
                if not (Path(a.out) / f"L{l}.npz").exists(): write_layer(L, a, f"L{l}", log)
        y = torch.cat([m.moe(l, p + "mlp.", q) for q in x.split(8192)])
        h = h + y[:, None] * j[..., None]
        for r, q in zip(runs, h.split(lens)): r["h"] = q.clone()
        m.w._c = {k: v for k, v in m.w._c.items() if not k.startswith(p)}
        if a.trial: log(f"layer {l} done")
    if not a.trial and tuple(a.layers) == (0, C.layers):
        xs = []
        for r in runs:
            x = m.draft_in(r["h"][:-1], r["ids"][1:])
            y = m.block("mtp.layers.0.", True, x, {}, 0)
            xs.append(m.mix("mtp.layers.0.mlp_hyper_connection.", y)[0])
        L = Layer(m, -1, torch.cat(xs))
        extra(L, -1)
        write_layer(L, a, "mtp", log)
        np.savez(Path(a.out) / "shared.npz", **{k: np.stack(v) for k, v in sh.items()})
        log("shared.npz written")
