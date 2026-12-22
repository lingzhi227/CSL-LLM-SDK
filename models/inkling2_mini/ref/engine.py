"""The arithmetic planned for the wafer as a third chain of ref/model.py: Model(weights, "engine", trace, **options). Every place where a number becomes f16 and every table and polynomial of docs/design.md (4 to 7),
docs/pool.md and csl/{mixing,scores,act,stream}.csl is here; sums are f32, in any order. It follows the wafer's errors, not its bits (ref/region_engine.py does that for a region's core).

What is rounded:
    embedding rows    f16(w rms(e))
    matrix inputs     f16(w u), u the mixture before its norm factor; the factor (f32) multiplies the sums.   (Written here as x = f16(w u) r: the product with r first or last differs by 1e-7.)
    router, gates     in an ungated expert block the router sees sum C_j f16(w S_j); a gate's number z is made from sum C_j f16(S_j) and the messages' f16(S_j), and is an f16 itself
    softmax, sigmoid  2^x by the degree-3 polynomial (1e-4 relative);  both functions of the activation: nearest table entries, products in f16
    gates             tanh of csl/lib/tanh16.csl: rational, every operation in f16, from f16(64 y)
    experts           act = f16(a f16(p f2 2^k)),   2^k: option act, gen/pack.py exp_act (one exponent for NVFP4 layers, one for MXFP8 layers)
    q, k, v           f16 after the convolution, before clip / norm factors (f32); the matrices of q and of the relative state contain the clip's scale and are f16(W scale)
    scores            f32 sums, weights f16(e fv 2^(ps - exponent of the page's sum)), values f32 sums, o = f16(acc / l), then f16(o f16(sigmoid))          (ref/enginekern.c)
Options:
    score = "f16"     the sums of a score inside a slice of 16 dims in f16                                              (f32)
    acc = "f16"       the sums of the values over the slots of a page in f16                                             (f32)
    hist = "f16"      the raw k and v that the convolutions remember                                                     (f32)
    old = "int8"      the old pool (full-attention layers, distance >= 1,024): codes with one scale per position, head and slice of 16 dims;  "e4m3": with a power of two per slice          (f16)
    group = 2, 4 ..   the gate and up products of 2, 4, .. neighbouring inputs added up in f16 before they join the f32 sum; xs: exponent of the power of two that x carries on top (the tiles are code 2^-14 or E4M3 2^-8)   (0: every product by itself)
    act = (k4, k8)    exponents of 2^k, beside what the formats' tiles lack (B_EXP)
    ps = 5            exponent of a page's weights: fv 2^(ps + 1) must stay below 65,504, and fv = 1 / sqrt(mean v^2 + 1e-6) can be 1,000 (layer 23 really has 280)
    tanh = "table"    the gates' tanh from a table of 4,096 nearest entries, 9e-4 instead of 2e-3                          (f16)
    skip = (..)       rounding points left exact, to see what each costs: embedding x packet z matrix q k v hist rel weights o sigma act p (f16), poly (2^x everywhere; or poly_mix, poly_router,
                      poly_sigma, poly_att), tanh, table (the activation's functions)
    plain = True      none at all: the golden formulas in this file's order (a check of this file)
"""
import ctypes
import math

import numpy as np
import torch

from ..gen import pack
from ..gen.formats import Mxfp8, Nvfp4
from ..gen.region import FG
from .checkpoint import E2M1, E4M3, library
from .model import BF, Model, rms      # noqa: F401

LOG2E = math.log2(math.e)
P0, P1, Q1, Q2 = (float(np.float16(v)) for v in (0.99878349, 0.08132155, -0.41148709, -0.00634682)); M = 0xF775 - 0x10000         # csl/lib/tanh16.csl
SLOTS, PAGES = 17, 64                                # slots per page, pages of the ring


def f16(x): return x.to(torch.float16).float()


def exp2(x):
    """2^x by the wafer's polynomial"""
    x = x.clamp(-126, 126); n = x.round(); f = x - n
    return torch.ldexp(((f * 0.0551716610789299 + 0.2426111251115799) * f + 0.6932609677314758) * f + 0.9999280571937561, n.int())


def slices(x): return x.unflatten(-1, (-1, min(16, x.shape[-1])))


def int8(x):
    """[.., dims] -> the values of int8 codes with one scale per slice"""
    y = slices(x)
    s = (y.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-30)
    return ((y / s).round().clamp(-127, 127) * s).reshape(x.shape)


def e4m3(x):
    """the same with E4M3 codes and a power of two per slice, the smallest one with which the slice's largest value does not leave the format (448)"""
    y = slices(x)
    s = torch.exp2(torch.ceil(torch.log2(y.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 464)))
    y = y / s
    m = torch.exp2(torch.floor(torch.log2(y.abs().clamp(min=2. ** -6))) - 3)                                   # the last place: 3 bits behind the leading one, 2^-9 below 2^-6
    return ((y / m).round() * m * s).reshape(x.shape)


_lib = None


def _kernel():
    global _lib
    if _lib is None:
        _lib = library("enginekern", ("-fno-math-errno", "-fno-trapping-math"))
        _lib.attend.restype = ctypes.c_float
        V, L = ctypes.c_void_p, ctypes.c_long
        _lib.attend.argtypes = [V] * 6 + [L] + [V] * 7
        _lib.experts.argtypes = [L, L, V, V, V, L, L, V]
    return _lib


class Engine(Model):
    DEFAULTS = dict(score="f32", acc="f32", hist="f32", old="f16", group=0, xs=6, act=(8, 12), ps=5, tanh="f16", skip=(), plain=False)

    def __init__(self, w, num="engine", trace=None, **options):
        super().__init__(w, num, trace)
        assert set(options) <= set(self.DEFAULTS), options
        self.opt = {**self.DEFAULTS, **options}
        self.plain = self.opt["plain"]
        self.skip = set(self.opt["skip"]) | ({"poly", "tanh", "table", "weights"} if self.plain else set())
        if "poly" in self.skip: self.skip |= {"poly_mix", "poly_router", "poly_sigma", "poly_att"}
        x = (np.arange(4096) + .5) / 512
        self.tanh_tab = torch.from_numpy((-np.tanh(x) / x).astype(np.float16).astype(np.float32)); self.act_tab = torch.from_numpy(pack.act_tables().astype(np.float32))
        self.most = 0.0                                         # largest |sum| of a score inside a slice, before any factor

    # ---- small parts ----
    def h(self, x, name="?"):
        if self.plain or name in self.skip: return x
        y = f16(x)
        if not torch.isfinite(y).all(): raise OverflowError(f"application {len(self.chosen)}: {name} leaves f16, |x| up to {x.abs().max():.4g}")
        return y

    def softmax(self, x, dim):
        if "poly_mix" in self.skip: return torch.softmax(x, dim)
        y = exp2((x - x.amax(dim, keepdim=True)) * LOG2E)
        return y / y.sum(dim, keepdim=True)

    def sigmoid(self, z, where="poly_router"): return torch.sigmoid(z) if where in self.skip else 1 / (1 + exp2(z * -LOG2E))

    def factor(self, u, eps): return torch.rsqrt(u.square().mean(-1, keepdim=True) + eps)

    def norm(self, u, name):
        self.x16, self.xr = self.h(self.w(name) * u, "x"), self.factor(u, self.cfg.EPS)
        return self.x16 * self.xr

    def embed(self, ids): return self.h(self.w("embed_norm.weight") * rms(self.w.rows("embed.weight", ids), self.cfg.EPS), "embedding")

    # ---- the residual states ----
    def mix(self, states, h, query):
        S = torch.stack([*states, h], 1)                                                                      # the sum as it is; its factor is part of the coefficients
        rx = self.factor(h, 1e-6)
        e = (S @ query.reshape(-1, self.cfg.D).T) / math.sqrt(self.cfg.D)                                     # [position, state, query]
        e[:, -1] *= rx
        p = self.softmax(e, 1)
        C = p.clone(); C[:, -1] *= rx
        self.S, self.C = S, C
        self.packet = torch.einsum("tsd,tsq->tqd", self.h(S, "packet"), C) if self.looped else None
        return torch.einsum("tsd,tsq->tqd", S, C), p

    def message_source(self, blocks):
        c, s = self.cfg, torch.stack(blocks, 1)
        qs, kv, s16 = self.w("middle_cycle_cross_pass_queries"), self.w("middle_cycle_cross_pass_kv_queries"), self.h(s, "packet")

        def f(l):
            i = l - c.LOOP0
            q = torch.stack([qs[2 * i], kv[2 * i], kv[2 * i + 1], qs[2 * i + 1]])
            p = self.softmax((s @ q.T) / math.sqrt(c.D), 1)
            self.m_packet = torch.einsum("tsd,tsq->tqd", s16, p)
            return torch.einsum("tsd,tsq->tqd", s, p)
        return f

    def tanh(self, y):
        if "tanh" in self.skip: return torch.tanh(y)
        if self.opt["tanh"] == "table":
            c = (-y).clamp(-8, 8)
            return c * self.tanh_tab[(c.abs() * 4096).round().clamp(max=32767).int() >> 3]
        x = f16(self.h(y * FG, "fg") / FG).clamp(-4, 4)                                                       # csl/lib/tanh16.csl (there with the signs turned round)
        z = f16(x * x)
        p = f16(f16(z * P1) + P0); q = f16(f16(f16(f16(z * Q2) + Q1) * z) - 1)
        i = (~q.half().view(torch.int16) + M).view(torch.float16).float()
        for _ in range(2): i = f16(i * f16(f16(i * q) + 2))
        return f16(x * f16(p * i))

    def gate(self, u, m, a, name, k, i):
        u, m = u[:, k], m[:, i]
        z = torch.cat([self.packet[:, k] * self.factor(u, 1e-6), self.m_packet[:, i] * self.factor(m, 1e-6)], -1) @ self.w(name + ".down_weight").T
        z = self.h(z, "z")
        f, g = self.tanh(z @ self.w(name + ".forget_weight").T), self.tanh(z @ self.w(name + ".gain_weight").T)
        return (u - f * u) + g * m

    # ---- attention ----
    def scaled(self, l, which):
        """the matrix of q or of the relative state with the clip's scale in it, f16 times a power of two"""
        n = f"layers.{l}.attn."
        key = n + which + "+scale"
        if self.plain or "matrix" in self.skip or key not in self.w._t:
            x = self.w(n + f"w{which}_du.weight") * self.w(n + {"q": "q_l2_clip", "r": "rel_l2_clip"}[which] + ".scale").reshape(-1, 1)
            if self.plain or "matrix" in self.skip: return x
            self.w._t[key] = self.h(x * 4096, "matrix") / 4096
        return self.w._t[key]

    def keys(self, x, a, l, which, full):
        """the chunk's k or v as the pool stores them: before clip or norm. [KVH, T, HD]"""
        c, n = self.cfg, f"layers.{l}.attn."
        y = x @ self.w(n + f"w{which}_dv.weight").T
        if self.opt["hist"] == "f16": y = self.h(y, "hist")
        if not full:
            w = self.w(n + f"{which}_sconv.weight").squeeze(1).flip(1).T.clone(); w[0] += 1                   # [lag, dim]
            y = (self.taps(y, a, which) * (w / math.sqrt(c.KCONV + 1))).sum(1)
        else:
            dyn = (x @ self.w(n + f"{which}_sconv.weight_proj").T).view(-1, c.KVH, c.KCONV)
            w = self.w(n + f"{which}_sconv.static_w").view(1, c.KCONV, c.KVH, c.HD) + dyn.permute(0, 2, 1)[..., None]
            y = ((self.taps(y, a, which).view(-1, c.KCONV, c.KVH, c.HD) * w).sum(1).flatten(1) + y) / math.sqrt(2 * c.KCONV + 1)
        return self.h(y, which).view(-1, c.KVH, c.HD).transpose(0, 1)

    def attention(self, xq, xk, xv, a, l):
        c, n, T, o = self.cfg, f"layers.{l}.attn.", xq.shape[0], self.opt
        full = l in c.GLOBAL
        pos = torch.arange(self.t, self.t + T)
        tau = 1 + c.LOG_ALPHA * torch.log(((pos + 1).float() / c.LOG_FLOOR).clamp(min=1)) if full else torch.ones(T)
        q = self.h(xq @ self.scaled(l, "q").T, "q").view(T, c.QH, c.HD)
        fq = (c.CLIP / (q.norm(dim=-1) + 1e-6)).clamp(max=1) * tau[:, None] * (LOG2E / math.sqrt(c.HD))
        rel = (xq @ self.scaled(l, "r").T).view(T, c.QH, c.DR)
        rel = self.h(rel * ((c.RCLIP / (rel.norm(dim=-1) + 1e-6)).clamp(max=1) * tau[:, None])[..., None], "rel")
        bias = (rel @ self.w(n + "rel_logits_proj.proj")) * LOG2E
        sink = (xq @ self.w(n + "attn_sink_proj.weight").T) * LOG2E
        k, v = self.keys(xk, a, l, "k", full), self.keys(xv, a, l, "v", full)
        if self.k[a] is not None: k, v = torch.cat([self.k[a], k], 1), torch.cat([self.v[a], v], 1)
        keep = k.shape[1] if full else min(k.shape[1], c.EXT - 1 + self.margin)
        first = self.first[a]
        self.k[a], self.v[a], self.first[a] = k[:, -keep:], v[:, -keep:], first + k.shape[1] - keep
        fk, fv = (c.CLIP / (k.norm(dim=-1) + 1e-6)).clamp(max=1), self.factor(v, c.EPS)[..., 0]
        # the pools
        U = k.shape[1]; old = max(0, U - c.EXT) if full else 0
        form = {"f16": lambda x: x, "int8": int8, "e4m3": e4m3}[o["old"]]
        kt = k.transpose(1, 2).contiguous(); ko = form(k[:, :old]).transpose(1, 2).contiguous(); vo = form(v[:, :old]).contiguous(); v = v.contiguous()
        shape = np.array([T, c.KVH, c.QH // c.KVH, c.HD, min(16, c.HD), U, first, self.t, c.EXT, full, SLOTS, PAGES, o["ps"], (o["score"] == "f16") + 2 * (o["acc"] == "f16") + 4 * ("poly_att" in self.skip) + 8 * ("weights" in self.skip)], np.int64)
        y, l2 = torch.empty(T, c.QH, c.HD), torch.empty(T, c.QH)
        args = [x.contiguous() for x in (q, kt, v, ko, vo, fq, fk, fv, bias, sink, y, l2)]                     # (kept alive here)
        p = [x.numpy().ctypes.data for x in args]
        self.most = max(self.most, _kernel().attend(shape.ctypes.data, *p[:5], old, *p[5:]))
        self.tr.log("l", a, l2)
        s = self.h(self.sigmoid(xq @ self.w(n + "gate_attn.weight").T, "poly_sigma"), "sigma")
        return self.h(self.h(y.reshape(T, -1), "o") * s, "o") @ self.w(n + "wo_ud.weight").T

    # ---- experts ----
    def choose(self, z, bias):
        """csl/lib/top8.csl: the 8 largest of s + bias; the low 7 mantissa bits do not count, the lower index wins"""
        s = self.sigmoid(z) + bias
        if self.plain: return torch.topk(s, self.cfg.TOPK, -1).indices, s
        key = (s.view(torch.int32) & -128) | (127 - torch.arange(z.shape[-1], dtype=torch.int32))
        return torch.topk(key.view(torch.float32), self.cfg.TOPK, -1).indices, s

    def activation(self, g, u):
        """csl/act.csl, without p"""
        if "table" in self.skip: c = self.cfg; return torch.tanh(g / c.GCAP) * c.GCAP * torch.sigmoid(g) * torch.tanh(u / c.UCAP) * c.UCAP
        g, u = (-g).clamp(-16, 16), (-u).clamp(-128, 128)
        at = lambda y: y.round().clamp(-32768, 32767).int() >> 3
        tg, tu = self.act_tab[4096 + at(g * 2048)], self.act_tab[8192 + at(u.abs() * 256)]
        return self.h(self.h(self.h(g, "act") * tg, "act") * self.h(self.h(u, "act") * tu, "act"), "act")

    def grouped(self, l, e, at):
        """gate and up sums of expert e for the positions at, with the products of `group` neighbouring inputs added up in f16"""
        ck, n = self.w.ck, f"layers.{l}.mlp.experts.w13_weight"
        w, s = ck.raw(n)[e], ck.raw(n + "_scale")[e]
        if ck.is_nvfp4(l):
            c = np.stack((E2M1[w & 15], E2M1[w >> 4]), -1).reshape(len(w), -1) * np.float32(2. ** -14)
            f = E4M3[s] * np.float32(ck.raw(n + "_amax")[e] / ck.raw(n + "_outer_scale_denominator")[0] * 2. ** 14)
        else: c, f = E4M3[w] * np.float32(2. ** -8), np.exp2(s.astype(np.float32) - 119).repeat(2, -1)
        k = self.opt["xs"]
        x = (self.x16[at] * 2. ** k).contiguous().numpy(); out = np.empty((len(x), len(w)), np.float32); c, f = np.ascontiguousarray(c, np.float32), np.ascontiguousarray(f, np.float32)
        _kernel().experts(len(w), c.shape[1], c.ctypes.data, f.ctypes.data, x.ctypes.data, len(x), self.opt["group"], out.ctypes.data)
        return torch.from_numpy(out) * (self.xr[at] * 2. ** -k)

    def experts(self, x, l, a):
        c, n, ck = self.cfg, f"layers.{l}.mlp.", self.w.ck
        xr = x
        if not self.looped:                                     # the router works on the states beside the mixing, all of them, and combines its sums
            u = torch.einsum("tsd,ts->td", self.S, self.C[..., 0])
            xr = torch.einsum("tsd,ts->td", self.h(self.S * self.w(f"layers.{l}.mlp_norm.weight"), "packet"), self.C[..., 0]) * self.factor(u, c.EPS)
        z = xr @ self.w(n + "gate.weight").T
        bias = self.w(n + "gate.bias")
        ids, score = self.choose(z, bias)
        p = score.gather(1, ids) - bias[ids]
        p = p * (c.ROUTE / p.sum(-1, keepdim=True))
        self.chosen.append(ids)
        four = hasattr(ck, "is_nvfp4") and ck.is_nvfp4(l)
        f2 = torch.from_numpy(np.float32(ck.raw(n + "experts.w2_weight_amax") / ck.raw(n + "experts.w2_weight_outer_scale_denominator")[0])) if four else torch.ones(c.EXPERTS)
        f2 = f2 * 2.0 ** (Nvfp4.B_EXP + self.opt["act"][0] if four else Mxfp8.B_EXP + self.opt["act"][1])
        out = torch.zeros_like(x)
        used = [(e, *(ids == e).nonzero(as_tuple=True)) for e in ids.unique().tolist()]
        sums = [self.grouped(l, e, at) for e, at, _ in used] if self.opt["group"] else self._times([(e, x[at]) for e, at, _ in used], l, "w13")
        acts = []
        for (e, at, rank), gu in zip(used, sums):
            act = self.h(self.activation(gu[:, 0::2], gu[:, 1::2]) * self.h(p[at, rank, None] * f2[e], "p"), "act")
            self.tr.log("act_f16", a, act)
            acts.append((e, act / f2[e]))
        for (_, at, _), y in zip(used, self._times(acts, l, "w2")): out.index_add_(0, at, y)
        return out
