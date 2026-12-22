"""The twin of a region (GDN or sparse layer; layer 1 without its n-gram block: check_ngram_block.py) at full size, with
the weights of real layers, against ref/model.py (the exact arithmetic) on the hidden states of a real text. Needs
torch and the model.

    python models/qwen4/tests/check_region.py --model MODEL --texts texts2.json [--layers 0 2] [--positions 8]

Layer 39 also with its final mixer (the vector x for the head); --draft: then the drafting layer on the streams
behind layer 39 and the next tokens (its streams and its final mixer's x).
Both sides use the same 4-bit codes for the experts (gen/pack.quantize, only the ones the text chooses), so what
differs is the arithmetic of the wires, the folded norms and the f16 kernels.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.gen import pack                                  # noqa: E402
from models.qwen4.ref.model import Model, Weights                  # noqa: E402
from models.qwen4.tests import real                                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--texts", required=True)
ap.add_argument("--text", default="chat_lisbon")
ap.add_argument("--layers", type=int, nargs="+", default=[0, 2])
ap.add_argument("--positions", type=int, default=8)
ap.add_argument("--draft", action="store_true")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
rel = lambda x, y: float(np.linalg.norm(np.asarray(x, float) - np.asarray(y, float)) / np.linalg.norm(np.asarray(y,
    float)))
t0 = time.time()
log = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True)
w = Weights(a.model)
m = Model(w)
nxt = json.loads(Path(a.texts).read_text())[a.text]["ids"][1:a.positions + 1]
ids = json.loads(Path(a.texts).read_text())[a.text]["ids"][:a.positions]
st = m.new_state()
st["ids"] = list(ids)
h = m.embed(ids)


class Coded(Weights):
    """the checkpoint with the experts of one layer (and the shared one) replaced by codes times scales"""
    def __init__(self, base, l, codes):
        super().__init__(base.ck)
        self.l, self.codes = l, codes

    def whole(self, s):
        gu, gs, dn, ds = self.codes
        up = lambda x, p, q: np.repeat(np.repeat(x, p, -2), q, -1)
        return torch.from_numpy((gu[s] * up(gs[s], 4, 16)).astype(np.float32)), torch.from_numpy((dn[s] * up(ds[s], 16,
            4)).astype(np.float32))

    def __call__(self, n):
        p = f"layers.{self.l}.mlp.shared_expert." if self.l >= 0 else "mtp.layers.0.mlp.shared_expert."
        if n.startswith(p):
            g, d = self.whole(0)
            return {"gate_proj": g[0], "up_proj": g[1], "down_proj": d}[n[len(p):].split(".")[0]]
        return super().__call__(n)

    def expert_out(self, l, e, x):
        g, d = self.whole(1 + e)
        return F.linear(F.silu(F.linear(x, g[0])) * F.linear(x, g[1]), d)


def gap(p, r):
    """how near the router's choice was a tie: logits of the experts' input as the twin has it (f32)"""
    z = F.linear(torch.from_numpy(np.asarray(r["x1"], np.float32).reshape(-1)),
        w(p + "mlp.gate.weight")).sort(descending=True).values
    return f"logits 8th - 9th {float(z[7] - z[8]):.3f}, 7th - 8th {float(z[6] - z[7]):.3f}, 9th - 10th {float(z[8] - z[9]):.3f}"


def coded(l, x):
    """codes of the shared expert and of the experts that x chooses (and two more), as gen/pack.quantize makes them"""
    # two more than needed: near ties
    p = f"layers.{l}." if l >= 0 else "mtp.layers.0."
    use = F.linear(x, w(p + "mlp.gate.weight")).topk(10, -1).indices.unique().tolist()
    codes = (np.zeros((257, 2, 512, 2048), np.int8), np.ones((257, 2, 128, 128), np.float32) * 1e-3,
        np.zeros((257, 2048, 512), np.int8), np.ones((257, 128, 128), np.float32) * 1e-3)
    for e in [-1] + use:
        if e < 0: g, u, d = (w(p + f"mlp.shared_expert.{k}_proj.weight") for k in ("gate", "up", "down"))
        else: g, u, d = w.expert(l, e)
        codes[0][1 + e], codes[1][1 + e] = pack.quantize(np.stack([g.numpy(), u.numpy()]), 4, 16)
        codes[2][1 + e], codes[3][1 + e] = pack.quantize(d.numpy(), 16, 4)
    log(f"layer {l}: codes of {len(use)} experts and the shared one")
    return codes


worst = 0.
assert 1 not in a.layers
for l in range(max(a.layers + ([39] if a.draft else [])) + 1):
    if l in a.layers:
        p = f"layers.{l}."
        ho = m.first(l, h, {}, ids, st, 0)
        x, _ = m.mix(p + "mlp_hyper_connection.", ho)
        codes = coded(l, x)
        P = real.numbers(w, l, codes)
        twin = real.twin(w, l, P)
        ref = Model(Coded(w, l, codes), trace={})
        want = ref.layer(l, h, {}, ids, st, 0)
        fin = ref.mix("hyper_connection_mixer.", want, inject=False).numpy() if l == 39 else None
        want = want.numpy()
        ids_ref = ref.trace["experts"][l].numpy()
        hn = h.numpy()
        big = [0., 0.]
        for t in range(a.positions):
            got, r = twin.step(hn[t], t)
            e = rel(got - hn[t], want[t] - hn[t])
            worst = max(worst, e if np.isfinite(e) else np.inf)
            if fin is not None:
                e2 = rel(r["head"].reshape(-1), fin[t])
                worst = max(worst, e2)
                log(f"layer {l} position {t}: the final mixer's x differs by {e2:.1e}")
            if sorted(r['ids'].tolist()) != sorted(ids_ref[t].tolist()):
                log(f"layer {l} position {t}: other experts; {gap(p, r)}")
            log(f"layer {l} position {t}: the layer's contribution differs by {e:.1e}, the streams by {rel(got, want[t]):.1e}; same experts {sorted(r['ids'].tolist()) == sorted(ids_ref[t].tolist())}; largest |h| {np.abs(hn[t]).max():.1f}, "
                f"|x| {max(np.abs(r['x0']).max(), np.abs(r['x1']).max()):.2f}, |q k v| past the convolution {np.abs(twin.hist[t % 16]).max():.1f} (before its 2^-k), |o| {np.abs(r['o']).max():.2f}, |activation| {np.abs(r['act']).max():.2f}")
        log(f"layer {l}: powers of two: hidden streams {P.rs}, x to the experts 2^{int(np.log2(P.cx[1] * 4))}, down scale 2^{int(np.log2(P.co[1] / 2))}")
    h = m.layer(l, h, st["layers"][l], ids, st, 0)
if a.draft:                                                              # h: the streams behind layer 39
    x0 = m.draft_in(h, nxt)
    x, _ = m.mix("mtp.layers.0.mlp_hyper_connection.", m.block("mtp.layers.0.", True, x0, {}, 0))
    codes = coded(-1, x)
    P = real.numbers(w, -1, codes)
    twin = real.twin(w, -1, P)
    ref = Model(Coded(w, -1, codes), trace={})
    x0 = ref.draft_in(h, nxt).numpy()
    y, _ = ref.draft(h, nxt, {}, 0)
    fin = ref.mix("mtp.hyper_connection_mixer.", y, inject=False).numpy()
    y = y.numpy()
    twin.ring, twin.kept = np.zeros((8, 4, 2048), np.float32), np.zeros((4, 2048), np.float32)
    hn = h.numpy()
    emb = w.embed_rows(np.asarray(nxt)).numpy()
    for t in range(a.positions):
        twin.ring[t % 8] = hn[t]
        got, r = twin.draft(emb[t].reshape(128, 16), 0x80000000 | 0x20000000 | t)
        e = rel(got - x0[t], y[t] - x0[t])
        e2 = rel(r["head"].reshape(-1), fin[t])
        e0 = rel(r["x0in"].reshape(4, -1), x0[t])
        worst = max(worst, e, e2)
        if sorted(r['ids'].tolist()) != sorted(ref.trace['experts'][-1][t].tolist()):
            log(f"drafting layer position {t}: other experts; {gap('mtp.layers.0.', r)}")
        log(f"drafting layer position {t}: its input differs by {e0:.1e}, its contribution by {e:.1e}, the final mixer's x by {e2:.1e}; same experts {sorted(r['ids'].tolist()) == sorted(ref.trace['experts'][-1][t].tolist())}; |x0| {np.abs(x0[t]).max():.2f}")
    log(f"drafting layer: powers of two: hidden streams {P.rs}, Fe 2^{-int(np.log2(P.dr.ce))}, Fh 2^{-int(np.log2(P.dr.ch))}")
print(f"worst contribution difference {worst:.1e}")
