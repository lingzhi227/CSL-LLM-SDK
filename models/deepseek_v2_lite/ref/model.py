"""CPU reference of DeepSeek-V2-Lite with a KV cache and three selectable numerics (torch). The weights stay in the checkpoint's files (31 GB of disk cache); memory of its own: a few GB,
about 13 GB at 130,000 positions. With an 8-bit format the experts are copies: 20 GB more.

    official   the checkpoint's own code (modeling_deepseek.py, eager attention) in BF16: BF16 tensors between operations, f32
               accumulation inside a matrix product, router and softmax in f32.
    golden     the same formulas with every intermediate in f32. The yardstick: how far a chain is from golden is its own numerical error.
    engine     the rounding points planned for the wafer (docs/design.md section 4).

`Weights(quant=...)` replaces the experts' matrices by an 8-bit version (ref/formats.py), everything else stays as it is in the checkpoint.

The cache holds the latent keys / values (512 per position) and the rotated shared key (64): that is all a position needs. The expanded keys and
values are formed from it when many queries need them, otherwise the projection goes to the query's side (the same formula).
"""
import math
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v2_lite.config import DSV2LITE as C              # noqa: E402
from models.deepseek_v2_lite.ref import formats                        # noqa: E402
from models.deepseek_v2_lite.ref.checkpoint import Checkpoint          # noqa: E402

BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32
NH, LAT, ND, RD = C.heads, C.latent, C.nope_dim, C.rope_dim
INTER = C.intermediate
LOG2E = math.log2(math.e)


def bf16(x): return x.to(BF16).to(F32)
def f16(x): return x.to(F16).to(F32)


def _param(ck, name) -> torch.Tensor:
    """The file's own pages, read-only: the kernel may drop them when memory is short and read them again, so a long job does not hold 31 GB for itself."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                     # (torch warns that the array is not writable; nobody writes)
        return torch.from_numpy(ck.tensor(name).view(np.int16)).view(BF16)


@dataclass
class Layer:
    norm1: torch.Tensor
    q: torch.Tensor            # [3072, 2048] BF16: per head 128 without, 64 with rotary embedding
    kva: torch.Tensor          # [576, 2048]: latent 512, rotary key 64
    c_norm: torch.Tensor       # [512] scale of the latent's RMSNorm
    kb: torch.Tensor           # [16, 128, 512] f32: latent -> key of a head
    vb: torch.Tensor           # [16, 128, 512] f32: latent -> value
    o: torch.Tensor            # [2048, 2048] BF16
    norm2: torch.Tensor
    router: Optional[torch.Tensor]        # [64, 2048] f32; None: layer 0
    gate: List[torch.Tensor]   # per slice [1408, 2048] BF16: routed experts, then the shared ones; layer 0: its 8 slices (zero padded)
    up: List[torch.Tensor]
    down: List[torch.Tensor]   # per slice [2048, 1408]
    fused: Optional[dict] = None          # engine: the matrices the cells hold


def _slices(t, axis, n):
    """Split along axis into n slices of 1,408, zero padded (layer 0: 10,944 of 11,264)."""
    out = []
    for i in range(n):
        s = t.narrow(axis, i * INTER, min(INTER, t.shape[axis] - i * INTER))
        if s.shape[axis] < INTER:
            pad = torch.zeros((INTER - s.shape[axis], t.shape[1]) if axis == 0 else (t.shape[0], INTER - s.shape[axis]), dtype=t.dtype)
            s = torch.cat((s, pad), axis)
        out.append(s.clone())
    return out


class Weights:
    def __init__(self, root, layers=range(C.layers), quant="none", verbose=False, readers=0):
        ck = root if isinstance(root, Checkpoint) else Checkpoint(root)
        self.quant = quant
        fq = formats.QUANT[quant]
        self.layers: Dict[int, Layer] = {}
        t0 = time.time()
        for l in layers:
            p = f"model.layers.{l}."
            if readers:
                ck.read(p, readers)
            a, m = p + "self_attn.", p + "mlp."
            kvb = _param(ck, a + "kv_b_proj.weight").float().view(NH, ND + C.v_dim, LAT)
            mats = {}
            for which, axis in (("gate", 0), ("up", 0), ("down", 1)):
                if l < C.first_moe:
                    s = _slices(_param(ck, m + f"{which}_proj.weight"), axis, C.active)
                else:
                    s = [_param(ck, m + f"experts.{e}.{which}_proj.weight") for e in range(C.experts)]
                    s += _slices(_param(ck, m + f"shared_experts.{which}_proj.weight"), axis, C.shared)
                mats[which] = [fq(w, hidden_axis=1 - axis, layer=l, which=which, always=l < C.first_moe or e >= C.experts) for e, w in enumerate(s)] if fq else s
            self.layers[l] = Layer(
                norm1=_param(ck, p + "input_layernorm.weight").float(), q=_param(ck, a + "q_proj.weight"),
                kva=_param(ck, a + "kv_a_proj_with_mqa.weight"), c_norm=_param(ck, a + "kv_a_layernorm.weight").float(),
                kb=kvb[:, :ND].clone(), vb=kvb[:, ND:].clone(), o=_param(ck, a + "o_proj.weight"),
                norm2=_param(ck, p + "post_attention_layernorm.weight").float(),
                router=_param(ck, m + "gate.weight").float() if l >= C.first_moe else None, **mats)
            if verbose:
                print(f"layer {l} loaded, {time.time() - t0:.0f}s", flush=True)
        self.norm = _param(ck, "model.norm.weight").float()
        self.embed = _param(ck, "model.embed_tokens.weight")
        self.head = _param(ck, "lm_head.weight")


def inv_freq() -> torch.Tensor:
    """YaRN frequencies [32] as DeepseekV2YarnRotaryEmbedding computes them (torch f32)."""
    d, base = RD, C.rope_theta
    extra = 1.0 / (base ** (torch.arange(0, d, 2, dtype=F32) / d))
    inter = 1.0 / (C.rope_factor * base ** (torch.arange(0, d, 2, dtype=F32) / d))
    corr = lambda rot: (d * math.log(C.rope_original / (rot * 2 * math.pi))) / (2 * math.log(base))
    low, high = max(math.floor(corr(C.rope_beta_fast)), 0), min(math.ceil(corr(C.rope_beta_slow)), d - 1)
    if low == high:
        high += 0.001
    mask = 1.0 - torch.clamp((torch.arange(d // 2, dtype=F32) - low) / (high - low), 0, 1)
    return inter * (1 - mask) + extra * mask


_INV = inv_freq()


def rope_tables(pos):
    """cos, sin [T, 32] f32. mscale / mscale_all_dim is 1 for this model, so there is no further factor."""
    ang = pos.to(F32)[:, None] * _INV[None]
    return ang.cos(), ang.sin()


def rotate(x, cos, sin, rnd):
    """x [T, n, 64], pairs (2 i, 2 i + 1) -> the permuted order [first of every pair 32 | second 32], as the original code leaves it."""
    c, s = rnd(cos)[:, None], rnd(sin)[:, None]
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.cat((rnd(rnd(a * c) - rnd(b * s)), rnd(rnd(b * c) + rnd(a * s))), -1)


@dataclass
class Trace:
    """What a forward records."""
    experts: List[torch.Tensor] = field(default_factory=list)      # per MoE layer [T, 6] ids in rank order
    router: List[torch.Tensor] = field(default_factory=list)       # [T, 64] logits
    hidden: List[torch.Tensor] = field(default_factory=list)       # per layer output [T, 2048] f32 (keep_hidden)
    attn_out: List[torch.Tensor] = field(default_factory=list)     # hidden after the attention block (keep_hidden)
    stats: Dict[str, List[float]] = field(default_factory=dict)
    keep_hidden: bool = False
    energy: Optional[Dict[int, torch.Tensor]] = None               # if a dict: per layer the sum of squares of the MLP input per hidden dim

    def stat(self, key, value):
        self.stats.setdefault(key, []).append(float(value))


class Model:
    def __init__(self, weights: Weights, numerics: str = "golden", **opt):
        """opt (engine): acc = "f16" | "f32" (accumulators of the scan), D = latent dims per cache PE, wbits: f16 or f32 products of the cells."""
        assert numerics in ("official", "golden", "engine")
        self.w, self.numerics = weights, numerics
        self.opt = dict(acc="f16", D=14, PRE=6, chunk=32, poly=True)
        self.opt.update(opt)
        self.reset()

    def reset(self):
        self.c: List[Optional[torch.Tensor]] = [None] * C.layers     # [P, 512] f32 storage, rounded as the chain does
        self.kp: List[Optional[torch.Tensor]] = [None] * C.layers    # [P, 64]
        self.n = 0

    def state(self):
        return dict(numerics=self.numerics, n=self.n, c=self.c, kp=self.kp)

    def restore(self, s):
        assert s["numerics"] == self.numerics
        self.n, self.c, self.kp = s["n"], list(s["c"]), list(s["kp"])

    # ---- pieces ----
    def _factor(self, h):
        return torch.rsqrt((h * h).mean(-1, keepdim=True) + C.norm_eps)

    def _norm(self, h, scale):
        """(activation sent to the matrix product, factor applied to its result)."""
        r = self._factor(h)
        if self.numerics == "engine":                                # folded norm
            p = 2.0 ** -self.opt["PRE"]
            return f16(h * (scale * p)), r / p
        if self.numerics == "official":
            return bf16(bf16(h * r) * scale), None
        return (h * r) * scale, None

    def _lin(self, w, x):
        y = x @ w.float().T
        return bf16(y) if self.numerics == "official" else y

    # ---- attention ----
    def attention(self, l, h, trace):
        L, T, num = self.w.layers[l], h.shape[0], self.numerics
        x, r = self._norm(h, L.norm1)
        pos = torch.arange(self.n, self.n + T)
        cos, sin = rope_tables(pos)
        if trace is not None:
            trace.stat("h_absmax", h.abs().max()); trace.stat("attn_in_absmax", x.abs().max())
        if num == "engine":
            return h + self._attention_engine(l, L, x, r, cos, sin, trace)
        rnd = bf16 if num == "official" else (lambda t: t)
        q = self._lin(L.q, x).view(T, NH, ND + RD)
        cp = self._lin(L.kva, x)
        c, kp = cp[:, :LAT], cp[:, LAT:]
        rc = self._factor(c)
        if trace is not None:
            trace.stat("c_raw_absmax", c.abs().max()); trace.stat("c_factor_min", rc.min()); trace.stat("c_factor_max", rc.max())
        c = rnd(rnd(c * rc) * L.c_norm)
        qn, qp = q[..., :ND], rotate(q[..., ND:], cos, sin, rnd)
        kp = rotate(kp[:, None], cos, sin, rnd)[:, 0]
        self.c[l] = c if self.c[l] is None else torch.cat((self.c[l], c))
        self.kp[l] = kp if self.kp[l] is None else torch.cat((self.kp[l], kp))
        Cc, Kp = self.c[l], self.kp[l]
        P = Cc.shape[0]
        expand = num == "official" or T >= 170
        if expand:
            KN = rnd(torch.einsum("hdl,pl->hpd", L.kb, Cc))          # [16, P, 128]
            VV = rnd(torch.einsum("hdl,pl->hpd", L.vb, Cc))
        o = torch.empty(T, NH, C.v_dim)
        smax, smin = [], []
        for a in range(0, T, 128):
            b = min(a + 128, T)
            Pb = P - (T - b)
            ban = (torch.arange(Pb)[None] > pos[a:b, None])
            qa, qr = qn[a:b].transpose(0, 1), qp[a:b].transpose(0, 1)            # [16, t, 128], [16, t, 64]
            if expand:
                if num == "official":                                # one matrix product over 192 dims, one rounding
                    s = bf16(bf16(torch.matmul(qa, KN[:, :Pb].transpose(1, 2)) + torch.matmul(qr, Kp[:Pb].T)) * C.score_scale)
                else:
                    s = (torch.matmul(qa, KN[:, :Pb].transpose(1, 2)) + torch.matmul(qr, Kp[:Pb].T)).mul_(C.score_scale)
            else:
                s = (torch.matmul(torch.matmul(qa, L.kb), Cc[:Pb].T) + torch.matmul(qr, Kp[:Pb].T)).mul_(C.score_scale)
            s.masked_fill_(ban[None], -float("inf"))
            if trace is not None:
                top = s.amax(-1)                                     # [16, t]
                smax.append(top.amax(-1)); smin.append(top.amin(-1))
            p = torch.softmax(s, -1)
            if num == "official":
                p = bf16(p)
            z = torch.matmul(p, VV[:, :Pb]) if expand else torch.matmul(torch.matmul(p, Cc[:Pb]), L.vb.transpose(1, 2))
            o[a:b] = z.transpose(0, 1)
        if num == "official":
            o = bf16(o)
        if trace is not None:
            hi, lo = torch.stack(smax).amax(0), torch.stack(smin).amin(0)        # per head
            trace.stats.setdefault("top_score_max", []).append([round(float(v), 2) for v in hi])
            trace.stats.setdefault("top_score_min", []).append([round(float(v), 2) for v in lo])
        y = self._lin(L.o, o.reshape(T, -1))
        return bf16(h + y) if num == "official" else h + y

    def _fuse(self, L):
        """The cells' attention matrices: A [outputs, 2048] for q~ (16 x 512, latent scale and key projection folded in), rotary q, latent, rotary
        key; B [16, 2048, 512] from the weighted latents to the hidden vector. f16 2^k each."""
        q = L.q.float().view(NH, ND + RD, -1)
        qt = torch.einsum("hdl,hdi->hli", L.kb * L.c_norm, q[:, :ND]).reshape(NH * LAT, -1)     # [8192, 2048]
        o = L.o.float().view(-1, NH, C.v_dim)                        # [2048, 16, 128]
        B = torch.einsum("ohd,hdl->hol", o, L.vb * L.c_norm)         # [16, 2048, 512]
        f = {}
        for k, w in (("qt", qt), ("qp", q[:, ND:].reshape(NH * RD, -1)), ("c", L.kva.float()[:LAT]), ("kp", L.kva.float()[LAT:]), ("B", B)):
            e = 15 - math.floor(math.log2(float(w.abs().max())))
            f[k] = torch.ldexp(torch.ldexp(w, torch.tensor(e)).to(F16).float(), torch.tensor(-e))
        return f

    def _attention_engine(self, l, L, x, r, cos, sin, trace):
        T, opt = x.shape[0], self.opt
        if L.fused is None:
            L.fused = {k: v.to(F16) for k, v in self._fuse(L).items()} if opt.get("half", True) else self._fuse(L)
        fu = {k: v for k, v in L.fused.items()}
        mul = lambda w: (x @ w.float().T) * r
        craw = f16(mul(fu["c"]))                                     # sent raw; the page works out its RMSNorm factor and keeps f16(raw * factor)
        rc = torch.rsqrt((craw * craw).mean(-1, keepdim=True) + C.norm_eps)
        c = f16(craw * rc)
        kp = f16(rotate(mul(fu["kp"])[:, None], cos, sin, lambda t: t)[:, 0])
        ys = C.score_scale * LOG2E                                   # the scores come out as log2 of the weights
        qt = f16(mul(fu["qt"]).view(T, NH, LAT) * ys)
        qp = f16(rotate(mul(fu["qp"]).view(T, NH, RD), cos, sin, lambda t: t) * ys)
        self.c[l] = c if self.c[l] is None else torch.cat((self.c[l], c))
        self.kp[l] = kp if self.kp[l] is None else torch.cat((self.kp[l], kp))
        Cc, Kp = self.c[l], self.kp[l]
        P = Cc.shape[0]
        if trace is not None:
            trace.stat("c_raw_absmax", craw.abs().max()); trace.stat("c_absmax", c.abs().max()); trace.stat("qt_absmax", qt.abs().max()); trace.stat("qp_absmax", qp.abs().max())
            trace.stat("kp_absmax", kp.abs().max()); trace.stat("rc_min", rc.min()); trace.stat("rc_max", rc.max())
        D, f16acc = opt["D"], opt["acc"] == "f16"
        out = torch.empty(T, NH, LAT)
        smx = 0.0
        for a in range(0, T, 64):
            b = min(a + 64, T)
            Pb = P - (T - b)
            qa, qr = qt[a:b].transpose(0, 1), qp[a:b].transpose(0, 1)            # [16, t, 512]
            if f16acc:                                               # a cache PE adds its D dims one after the other in f16
                sc = torch.zeros(NH, b - a, Pb); sp = torch.zeros(NH, b - a, Pb)
                for d0 in range(0, LAT, D):
                    acc = torch.zeros(NH, b - a, Pb)
                    for i in range(d0, min(d0 + D, LAT)):
                        acc = f16(acc + qa[:, :, i:i + 1] * Cc[None, None, :Pb, i])
                    smx = max(smx, float(acc.abs().max()))
                    sc += acc
                for d0 in range(0, RD // 2, D // 2):
                    acc = torch.zeros(NH, b - a, Pb)
                    for i in range(d0, min(d0 + D // 2, RD // 2)):
                        for j in (i, i + RD // 2):
                            acc = f16(acc + qr[:, :, j:j + 1] * Kp[None, None, :Pb, j])
                    sp += acc
            else:
                sc, sp = torch.matmul(qa, Cc[:Pb].T), torch.matmul(qr, Kp[:Pb].T)
            y = sc + sp
            if trace is not None:
                ok = y.masked_fill(torch.arange(Pb)[None, None] > torch.arange(self.n + a, self.n + b)[None, :, None], -1e4).amax(-1)
                trace.stat("y_top_max", ok.max()); trace.stat("y_top_min", ok.min())
            y.masked_fill_(torch.arange(Pb)[None, None] > torch.arange(self.n + a, self.n + b)[None, :, None], -1e4)
            # pages: position u is on page u mod NPAGE, slot order = position order; here one page per chunk is close enough for the statistics
            k = torch.round(y.amax(-1, keepdim=True))                # (the device: per page and chunk)
            z = torch.clamp(y - k, min=-60.0)
            n = torch.round(z)
            g = z - n
            if opt["poly"]:
                g = f16(g)
                e = f16(f16(f16(f16(f16(f16(g * 0.009570102) + 0.05591786) * g) + 0.24024744) * g) + 0.6931218)
                e = f16(f16(e * g) + 1.0)
            else:
                e = f16(torch.exp2(g))
            p = f16(e * torch.exp2(n))
            lsum = p.sum(-1, keepdim=True)
            w = p
            if f16acc:
                s = torch.zeros(NH, b - a, LAT)
                ch = opt["chunk"]
                for j0 in range(0, Pb, ch):                          # f16 sums over a chunk, f32 from there on
                    acc = torch.zeros(NH, b - a, LAT)
                    for j in range(j0, min(j0 + ch, Pb)):
                        acc = f16(acc + w[:, :, j:j + 1] * Cc[None, None, j])
                    s += acc
            else:
                s = torch.matmul(w, Cc[:Pb])
            out[a:b] = f16(s / lsum).transpose(0, 1)
        if trace is not None:
            trace.stat("s_out_absmax", out.abs().max()); trace.stat("partial_score_absmax", smx)
        yy = torch.zeros(T, C.hidden)
        for hd in range(NH):
            yy += out[:, hd] @ fu["B"][hd].float().T
        return yy

    # ---- mixture of experts ----
    def moe(self, l, h, trace, force=None):
        L, T, num = self.w.layers[l], h.shape[0], self.numerics
        x, r = self._norm(h, L.norm2)
        if L.router is None:
            ids, p = torch.arange(C.active)[None].expand(T, -1), torch.ones(T, C.active)
        else:
            z = x @ L.router.T
            if r is not None:
                z = z * r
            order = torch.sort(z, dim=-1, descending=True, stable=True).indices[:, :C.top_k]
            sel = order if force is None else force
            p = torch.softmax(z, -1).gather(1, sel)
            ids = torch.cat((sel, torch.arange(C.experts, C.slices)[None].expand(T, -1)), 1)
            p = torch.cat((p, torch.ones(T, C.shared)), 1)
            if trace is not None:
                trace.experts.append(order.clone()); trace.router.append(z.clone())
        if trace is not None:
            trace.stat("moe_in_absmax", x.abs().max())
            if trace.energy is not None:
                trace.energy[l] = trace.energy.get(l, 0) + (x[1:] * x[1:]).sum(0)          # (the first token's activations are in a class of their own)
        out = torch.zeros(T, C.hidden)
        sh = torch.zeros(T, C.hidden)
        gmax = amax = 0.0
        for e in ids.unique().tolist():
            t, k = (ids == e).nonzero(as_tuple=True)
            xe = x[t]
            g, u = self._lin(L.gate[e], xe), self._lin(L.up[e], xe)
            if r is not None:
                g, u = g * r[t], u * r[t]
            gmax = max(gmax, float(g.abs().max()), float(u.abs().max()))
            pe = p[t, k][:, None]
            if num == "official":
                a = bf16(bf16(F.silu(g)) * u)
                y = self._lin(L.down[e], a)
                if L.router is not None and e < C.experts:
                    out.index_add_(0, t, y * pe)
                else:                                                # shared experts are one matrix: its halves are added before the rounding
                    sh.index_add_(0, t, (a @ L.down[e].float().T))
            elif num == "golden":
                a = F.silu(g) * u
                out.index_add_(0, t, self._lin(L.down[e], a) * pe)
            else:
                a = formats.engine_silu(g, u, pe)
                out.index_add_(0, t, a @ L.down[e].float().T)
            amax = max(amax, float(a.abs().max()))
        if num == "official":
            out = bf16(bf16(out) + bf16(sh)) if L.router is not None else bf16(sh)
        if trace is not None:
            trace.stat("act_absmax", amax); trace.stat("gate_up_absmax", gmax)
        return bf16(h + out) if num == "official" else h + out

    # ---- the stack ----
    @torch.inference_mode()
    def forward(self, tokens, trace: Optional[Trace] = None, last_only=False, force=None, on_layer=None):
        """tokens: T ids after the cached ones. Returns logits [T, vocab] f32 (or the last position's only)."""
        h = self.w.embed[torch.as_tensor(tokens, dtype=torch.long)].float()
        for l in sorted(self.w.layers):
            h = self.attention(l, h, trace)
            if trace is not None and trace.keep_hidden:
                trace.attn_out.append(h.clone())
            h = self.moe(l, h, trace, None if force is None or l < C.first_moe else force[l - C.first_moe])
            if trace is not None and trace.keep_hidden:
                trace.hidden.append(h.clone())
            if on_layer:
                on_layer(l, h)
        self.n += len(tokens)
        if last_only:
            h = h[-1:]
        x, r = self._norm(h, self.w.norm)
        if trace is not None:
            trace.stat("head_in_absmax", x.abs().max())
        out = []
        head = self.w.head.float()
        for i in range(0, x.shape[0], 256):
            y = x[i:i + 256] @ head.T
            out.append(bf16(y) if self.numerics == "official" else (y if r is None else y * r[i:i + 256]))
        return torch.cat(out)

    @torch.inference_mode()
    def generate(self, prompt, max_new, stop=C.eos, on_token=None):
        logits = self.forward(prompt, last_only=True)
        out = []
        while True:
            t = int(logits[-1].argmax())
            out.append(t)
            if on_token:
                on_token(t)
            if t in stop or len(out) >= max_new:
                return out
            logits = self.forward([t], last_only=True)
