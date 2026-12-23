"""The golden chain of whole texts on a GPU (torch; Apple: "mps"), one layer after the other.

ref/model.py reads a text piece by piece through all layers, as an engine does, and needs the 31 GB of weights again for every piece. The gate knows
its texts to the last token (the prompt and the wafer's own answer), so a layer can take whole texts: its weights are read once (1.1 GB), used
for every text and dropped. Memory for 130,000 tokens: about 4 GB on the GPU, nothing that grows with the number of layers. The GPU may be in a
machine that has to keep its processor, memory and disk for others: a layer is read as it is stored (BF16, also from a network share), its matrices go to
the GPU one at a time and are widened or rounded to 8 bits there.

Apple's library compiles a program for every matrix size it meets and keeps it, with its memory: 7 GB after two layers of 31 texts. So there are only a few
sizes: texts, blocks of keys and the tokens of an expert are filled up to fixed steps. What is filled in has no effect: attention looks back only, and the
extra tokens of an expert have weight 0.

The formulas are those of Model(numerics="golden"), every intermediate in f32; only the order of the additions differs. What the GPU returns is
checked where it is used: per layer and text one full block of queries of one head, at the text's end, and the last few tokens' MLP are computed on the CPU
from the same inputs (`worst`: the largest difference relative to the largest value; `Reader` stops above `TOL`).
"""
import time

import torch
import torch.nn.functional as F

from . import formats
from .checkpoint import Checkpoint
from .model import C, LAT, ND, NH, RD, Weights, rope_tables, rotate

BLOCK = 512                                           # queries of one head per matrix product
KEYS = 4096                                           # their keys come in steps of so many
TOKENS = 4096                                         # tokens per matrix product of an expert, and about as many may be queued on the GPU
CHECK = 4                                             # tokens whose MLP the CPU computes too
TOL = 2e-4
READERS = 4                                           # files opened at once while a layer is read


def settle(dev):
    """Wait for the GPU and give its free buffers back: until then every buffer of the queued work stays allocated."""
    if dev.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def norm(h, scale, piece=8192):
    out = torch.empty_like(h)
    for a in range(0, len(h), piece):                                    # in pieces: the steps in between are as large as the text
        x = h[a:a + piece]
        out[a:a + piece] = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + C.norm_eps) * scale
        if len(h) > piece:
            settle(h.device)
    return out


def filled(n):
    """Length a text of n tokens is filled up to."""
    step = BLOCK if n <= KEYS else KEYS // 2
    return -(-n // step) * step


def scan(q, k, v, first, room=None):
    """Weighted values of the queries at positions first .. first + t over all positions up to their own. q [t, 192], k [n, 192], v [n, 128], n >= first + t.
    room [2, at least t n]: memory for the scores and the weights, used again by every block."""
    t, n = q.shape[0], k.shape[0]
    s, w = (None, None) if room is None else (r[:t * n].view(t, n) for r in room)
    s = torch.matmul(q * C.score_scale, k.T, out=s)
    tail = min(n, KEYS + BLOCK)                                          # columns that some query may not see are among the last ones; always as many
    pos = torch.arange(n - tail, n, device=q.device)
    late = pos[None] > torch.arange(first, first + t, device=q.device)[:, None]
    s[:, n - tail:] = s[:, n - tail:].masked_fill(late, -float("inf"))
    return torch.softmax(s, -1, out=w) @ v


def route(L, x):
    """(slices that take part [T, 8], their weights [T, 8]), both in the CPU's memory, for x [T, 2048], the normed input."""
    T = x.shape[0]
    if L.router is None:
        return torch.arange(C.active)[None].expand(T, -1), torch.ones(T, C.active)
    z = (x @ L.router.to(x.device).T).cpu()
    sel = torch.sort(z, dim=-1, descending=True, stable=True).indices[:, :C.top_k]
    return (torch.cat((sel, torch.arange(C.experts, C.slices)[None].expand(T, -1)), 1),
            torch.cat((torch.softmax(z, -1).gather(1, sel), torch.ones(T, C.shared)), 1))


def mlp(l, L, x, ids, p, quant):
    """Output of a layer's experts (layer 0: of its MLP)."""
    dev, fq = x.device, formats.QUANT[quant]

    def matrix(which, e):
        w = getattr(L, which)[e].to(dev)
        always = L.router is None or e >= C.experts                       # slices every token uses: the shared experts, the dense layer 0
        return (fq(w, hidden_axis=0 if which == "down" else 1, layer=l, which=which, always=always) if fq else w).float()

    out = torch.zeros_like(x)
    queued = 0
    for e in ids.unique().tolist():
        t, k = (ids == e).nonzero(as_tuple=True)
        gate, up, down = (matrix(which, e) for which in ("gate", "up", "down"))
        for a in range(0, len(t), TOKENS):
            at, pe = t[a:a + TOKENS], p[t[a:a + TOKENS], k[a:a + TOKENS]]
            fill = (1 << max(6, (len(at) - 1).bit_length())) - len(at)       # up to 64, 128 .. 4,096 tokens
            at, pe = torch.cat((at, at[:1].expand(fill))).to(dev), torch.cat((pe, torch.zeros(fill))).to(dev)
            xe = x[at]
            y = (F.silu(xe @ gate.T) * (xe @ up.T)) @ down.T
            out.index_add_(0, at, y * pe[:, None])
            del xe, y
            queued += len(at)
            if queued >= TOKENS:
                settle(dev)
                queued = 0
    return out


class Reader:
    def __init__(self, root, dev, quant="none", log=print):
        self.root, self.dev, self.quant, self.log = root, torch.device(dev), quant, log
        self.worst = {"attention": 0.0, "mlp": 0.0}
        if dev == "mps":
            torch.mps.set_per_process_memory_fraction(0.45)               # the machine belongs to others too: fail instead of swapping

    def _compare(self, what, gpu, cpu, where):
        d = float((gpu.cpu() - cpu).abs().max() / cpu.abs().max())
        self.worst[what] = max(self.worst[what], d)
        assert d < TOL, f"{what} {where}: GPU and CPU differ by {d:.1e} of the largest value"

    def attention(self, l, L, h, last):
        """h [T, 2048] + the attention block. Also returns the latents [T, 512] and the rotary keys [T, 64] (what a cache holds). last: the text's last position,
        whose block is checked."""
        dev, T = self.dev, h.shape[0]
        x = norm(h, L.norm1.to(dev))
        cp = x @ L.kva.to(dev).float().T
        c = norm(cp[:, :LAT], L.c_norm.to(dev))
        cos, sin = (t.to(dev) for t in rope_tables(torch.arange(T)))
        kp = rotate(cp[:, None, LAT:], cos, sin, lambda t: t)[:, 0]
        q, o = L.q.to(dev).float().view(NH, ND + RD, -1), L.o.to(dev).float().view(-1, NH, C.v_dim)
        out, room = torch.zeros_like(h), torch.empty(2, min(T, BLOCK) * T, device=dev)
        for n in range(NH):
            k, v = torch.cat((c @ L.kb[n].to(dev).T, kp), 1), c @ L.vb[n].to(dev).T
            qs = x @ q[n].T
            qs = torch.cat((qs[:, :ND], rotate(qs[:, None, ND:], cos, sin, lambda t: t)[:, 0]), 1)
            z = torch.empty(T, C.v_dim, device=dev)
            for a in range(0, T, BLOCK):
                b, e = a + BLOCK, min(T, -(-(a + BLOCK) // KEYS) * KEYS)
                z[a:b] = scan(qs[a:b], k[:e], v[:e], a, room)
            if n == l % NH:
                a = last // BLOCK * BLOCK
                b = min(a + BLOCK, T)
                self._compare("attention", z[a:b], scan(qs[a:b].cpu(), k[:b].cpu(), v[:b].cpu(), a), f"layer {l} head {n}, {T} tokens")
            out.addmm_(z, o[:, n].T)
            settle(self.dev)
        return out.add_(h), c, kp

    @torch.inference_mode()
    def read(self, texts, first, on_cache=None):
        """texts: lists of ids. Yields per text the logits [len - first, vocab] f32 (CPU) of its positions first[i] .. end. on_cache(l, i, c, kp) sees what a
        cache would hold of layer l and text i."""
        t0 = time.time()
        ck = Checkpoint(self.root)
        W = Weights(ck, layers=())
        hs = [W.embed[torch.as_tensor(list(t) + [C.eos[0]] * (filled(len(t)) - len(t)))].float() for t in texts]       # hidden states wait in the CPU's memory
        for l in range(C.layers):
            L = Weights(ck, layers=[l], readers=READERS).layers[l]
            for i, n in enumerate(map(len, texts)):
                h, hs[i] = hs[i].to(self.dev), None
                h, c, kp = self.attention(l, L, h, n - 1)
                if on_cache:
                    on_cache(l, i, c[:n], kp[:n])
                del c, kp
                x = norm(h, L.norm2.to(self.dev))
                ids, p = route(L, x)
                y = mlp(l, L, x, ids, p, self.quant)
                m = slice(max(0, n - CHECK), n)
                self._compare("mlp", y[m], mlp(l, L, x[m].cpu(), ids[m], p[m], self.quant), f"layer {l}, {n} tokens")
                hs[i] = y.add_(h).cpu()
                del h, x, y
                settle(self.dev)
            del L
            self.log(f"  layer {l}, {time.time() - t0:.0f} s; GPU against CPU: attention {self.worst['attention']:.1e}, mlp {self.worst['mlp']:.1e}", flush=True)
        head = W.head.to(self.dev).float()
        for h, f, n in zip(hs, first, map(len, texts)):
            yield (norm(h[f:n], W.norm).to(self.dev) @ head.T).cpu()
