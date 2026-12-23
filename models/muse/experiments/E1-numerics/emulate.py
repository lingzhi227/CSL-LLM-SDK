"""E1: does the wafer's arithmetic change tokens? The rounding points of docs/design.md section 4 switched on and off in the golden model, teacher-forced on real texts.

    python models/muse/experiments/E1-numerics/emulate.py selftest GGUF                                   # wafer.c against gen/pack.py and ref/pool_engine.py, and everything off against golden
    python models/muse/experiments/E1-numerics/emulate.py golden GGUF TRANSCRIPTS OUT --only chat,code    # golden hidden states, once
    python models/muse/experiments/E1-numerics/emulate.py run GGUF TRANSCRIPTS OUT --config all --only chat,code
    python models/muse/experiments/E1-numerics/emulate.py table OUT

Switches (--config: `all`, `none`, one of them alone, or `all-x`: everything but x):
    x       inputs of the A products f16(h (1 + w_pre) 2^-XS), norm factor applied to the sums
    steps   f16 steps and centred mins, f16 mean of a packet, in every product of layers, embedding and head
    qkv     q, k, v in f16 after the rotation, K normalised and rounded again, o in f16
    score   f16 partial sums of the scores over 16 dims
    weight  softmax weights in f16 (csl/weights.csl polynomial, weights below 2^-14 of the chunk's largest are 0)
    value   f16 sums of the weighted values over the slots of a chunk
    act     sigma from the table of 1,024 bins, gated attention output and MLP activations in f16 (times 2^CV, 2^CA)
    tile    (an option, not in `all`: all+tile) the cell's SUM16 variant (csl/qtile.csl, gen/qtile.py): f16 sums inside a tile's blocks, a = f16(a + t x'), t = c 2^(6 - b), inputs in order, one sum per
            block of 32 inputs (6 bits: 16; o tiles: 8), s = f16(S 2^(b - 6 + 13)), with that variant's scales XS = 3, CA = 2. Needs x. The largest partial sums and those that leave f16 are recorded.
    split   (an option, not in `all`) a block's input in two parts, sent and multiplied apart: f16(h (1 + w_pre)) of h before the last sub-block, and f16(o w_post (1 + w_pre)) of that sub-block's raw output o; the sums are
            W x1 + r_post W x2. On the wafer the first part can go out while the last sub-block is under way and the second as soon as o is there, so nothing waits for r_post's round trip to the norm PE. Needs x.
The order of sums is not the device's. Scores are folded like the device's: raw q, K normalised, the query's norm factor on the sum.
"""
import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from models.muse.gen import pack, qtile                                                                 # noqa: E402
from models.muse.gen.shape import REGIONS                                                              # noqa: E402
from models.muse.ref import rope as device_rope                                                        # noqa: E402
from models.muse.ref.model import F32, GGUFWeights, Model, cap, rms, rotate, silu                      # noqa: E402

SWITCHES = ("x", "steps", "qkv", "score", "weight", "value", "act")
LOG2E = float(np.log2(np.e))


def kernel():
    src = HERE / "wafer.c"
    both = src.read_bytes() + (HERE.parents[1] / "ref" / "qkern.c").read_bytes()
    so = Path.home() / ".cache" / f"muse-wafer-{hashlib.sha256(both).hexdigest()[:12]}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}")
        subprocess.run(["gcc", "-O3", "-march=native", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mfma", "-mf16c", "-fopenmp", "-shared", "-fPIC", "-o", str(tmp), str(src), "-lm"], check=True)
        tmp.rename(so)
    lib = ctypes.CDLL(str(so))
    P, L, I = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
    lib.w_f16.argtypes = [P, P, L]; lib.w_f16.restype = L
    lib.w_mins.argtypes = [I, L, L, P, I, I, P]
    lib.w_product.argtypes = [I, L, L, P, P, L, I, P]
    lib.w_tile16.argtypes = [I, L, L, P, P, L, L, I, I, I, P, P]; lib.w_tile16.restype = ctypes.c_float
    lib.w_attend.argtypes = [L, P, P, P, P, P, P, P, L, L, L, I, P]; lib.w_attend.restype = ctypes.c_float
    return lib


def parse(config):
    """`none`, `all`, `all-x-steps`, `all+tile`, `x`, `x+steps`"""
    if config == "none": return frozenset()
    plus, *minus = config.split("-")
    on = frozenset(s for p in plus.split("+") for s in (SWITCHES if p == "all" else (p,)))
    assert on | set(minus) <= frozenset(SWITCHES) | {"tile", "split"}, config
    return on - frozenset(minus)


@contextlib.contextmanager
def sum16(on):
    """gen/qtile.py and what gen/pack.py derives from it (steps, default scales) for this variant of the cell"""
    old, qtile.SUM16 = qtile.SUM16, on
    try: yield
    finally: qtile.SUM16 = old


class Wafer(Model):
    def __init__(self, w: GGUFWeights, config="all", z=None):
        """z: gen/pack.Scales, the powers of two of what is sent (None: the wafer's defaults)"""
        super().__init__(w)
        self.on, self.lib, self.peak = parse(config), kernel(), {}
        with sum16("tile" in self.on): self.z = z or pack.Scales()
        self.XS = self.z.XS
        self.over, self.score_max, self.mins = {}, 0.0, {}
        from models.muse.ref.region_engine import sigma
        self.sig = sigma(np.arange(-32768, 32768).astype(F32)) * F32(2.0 ** -pack.SIG)          # every value of the i16 the table is entered with
        self.pages = {l: 377 * n for a, b, n in REGIONS for l in range(a, b)}
        self.last = None                                                                        # split: (h before the last sub-block, its raw output, w_post, r_post)

    def f16(self, x, what, on=True):
        if not on: return x
        x = np.ascontiguousarray(x, F32)
        y = np.empty_like(x)
        n = self.lib.w_f16(x.ctypes.data, y.ctypes.data, x.size)
        if n: self.over[what] = self.over.get(what, 0) + n
        return y

    def mean(self, x, what, group=32):
        """means (sum / 16) of packets of `group` inputs -> per block of 32; every packet's mean is rounded"""
        m = self.f16(x.reshape(len(x), -1, group).sum(-1) * F32(0.0625), "mean")
        return m if group == 32 else m.reshape(len(x), -1, 32 // group).sum(-1)

    def product(self, name, x, group=32):
        """sums in true units of x. The head has a scale of its own (gen/pack.EH): its mins would leave f16 with the layers' one"""
        steps, tile = "steps" in self.on, "tile" in self.on
        if not steps and not tile: return self.w.product(name, x)
        e = pack.EH if name == "lm_head.weight" else pack.E
        gn = self.w.names[name]
        a, rows, cols, t = self.w.g.raw(gn)
        x = np.ascontiguousarray(x, F32)
        y = np.empty((len(x), rows), F32)
        if tile:
            for i in range(0, len(x), 64):                                                          # x holds f16 values at this variant's scale
                part = x[i:i + 64]
                pad = -len(part) % 16
                xt = np.ascontiguousarray(np.pad(part, ((0, pad), (0, 0))).T)
                yy = np.empty((len(part), rows), F32)
                over = ctypes.c_long()
                top = self.lib.w_tile16(t, rows, cols, a.ctypes.data, xt.ctypes.data, xt.shape[1], len(part), group, not steps, e, yy.ctypes.data, ctypes.byref(over))
                y[i:i + 64] = yy
                k = name.split(".")[-2]
                self.peak[k] = max(self.peak.get(k, 0.0), top)
                if over.value: self.over["partial sums"] = self.over.get("partial sums", 0) + over.value
        else: self.lib.w_product(t, rows, cols, a.ctypes.data, x.ctypes.data, len(x), e, y.ctypes.data)
        if t != 14:
            if gn not in self.mins:
                m = np.empty((rows, cols // 32), F32)
                self.lib.w_mins(t, rows, cols, a.ctypes.data, e, not steps, m.ctypes.data)
                assert np.isfinite(m).all(), gn
                self.mins[gn] = m
            mean = self.mean(x, name, group) if steps else x.reshape(len(x), -1, 32).sum(-1) * F32(0.0625)
            with np.errstate(all="raise"): y += mean @ self.mins[gn].T
        y *= F32(2.0 ** -e)
        for kind in "qk" if self.w.interleaved else "":                                     # (the drafter's are not)
            if name.endswith(f"self_attn.{kind}_proj.weight"): y = y[:, self.w._order(kind, rows)]
        return y

    def sums(self, name, x):
        """a product of what send() gave: x, or x1, x2 and the factor of the second"""
        if not isinstance(x, tuple): return self.product(name, x)
        return self.product(name, x[0]) + x[2] * self.product(name, x[1])

    def add(self, h, o, eps, post):
        """h + rms(o) w_post, the end of a sub-block"""
        if "split" in self.on: self.last = h, o, post, 1 / np.sqrt((o * o).mean(-1, keepdims=True) + F32(eps))
        return h + rms(o, eps) * post

    def send(self, h, pre, what):
        """(what the cells get, factor for the sums). x off: the golden order, the norm factor first"""
        r = 1 / np.sqrt((h * h).mean(-1, keepdims=True) + F32(self.c.rms_norm_eps))
        if "x" not in self.on: return h * r * pre, F32(1)
        s = F32(2.0 ** -self.XS)
        if self.last is not None:
            h0, o, post, rp = self.last
            t = s * F32(4)                                                                      # o has an RMS of 0.005 to 3, h one of 0.35 to 21
            return (self.f16(h0 * (pre * s), what), self.f16(o * (post * pre * t), what + ", second part"), rp * (s / t)), r / s
        return self.f16(h * (pre * s), what), r / s

    def gate(self, g):
        if "act" not in self.on: return 1 / (1 + np.exp(-g))
        return self.sig[np.clip(np.rint(g * F32(2.0 ** pack.GATE)), -32768, 32767).astype(np.int32) + 32768]

    def attention(self, l, spans, q, k, v, rot):
        c, on = self.c, self.on
        local = c.layer_types[l] == "sliding_attention"
        (s, _, _), = spans
        T, n = len(q), s.n
        HD = c.head_dim
        ss = lambda t: (t * t).sum(-1)
        rq, rk = (1 / np.sqrt(ss(t) + F32(c.rms_norm_eps * HD)) for t in (q, k))
        fq, rk = rq * F32(c.qk_scale_factor * LOG2E), rk * F32(HD ** 0.5)
        if c.layer_rope_theta[l]: q, k = rotate(q, *rot), rotate(k, *rot)
        q, k, v = (self.f16(t, n_, "qkv" in on) for t, n_ in ((q, "q"), (k, "k"), (v, "v")))
        if not hasattr(s, "kr"):
            shape = (c.num_hidden_layers, c.num_key_value_heads)
            s.kr = [[None] * shape[1] for _ in range(shape[0])]; s.kt, s.vt, s.rk = ([[None] * shape[1] for _ in range(shape[0])] for _ in range(3))
        o = np.empty_like(q)
        per = c.num_attention_heads // c.num_key_value_heads
        for g in range(c.num_key_value_heads):
            if s.kr[l][g] is None: s.kr[l][g], s.kt[l][g], s.vt[l][g], s.rk[l][g] = np.zeros((s.cap, HD), F32), np.zeros((HD, s.cap), F32), np.zeros((HD, s.cap), F32), np.zeros(s.cap, F32)
            kr, kt, vt, r = s.kr[l][g], s.kt[l][g], s.vt[l][g], s.rk[l][g]
            kr[n:n + T], r[n:n + T], vt[:, n:n + T] = k[:, g], rk[:, g], v[:, g].T
            kt[:, n:n + T] = self.f16(k[:, g] * rk[:, g, None], "k normalised", "qkv" in on).T
            Q, F = np.ascontiguousarray(q[:, per * g:per * (g + 1)].reshape(-1, HD)), np.ascontiguousarray(fq[:, per * g:per * (g + 1)].reshape(-1), F32)
            newest = np.repeat(np.arange(n, n + T), per).astype(np.int32)
            out = np.empty_like(Q)
            flags = ("score" in on) | ("weight" in on) << 1 | ("value" in on) << 2
            m = self.lib.w_attend(len(Q), Q.ctypes.data, F.ctypes.data, newest.ctypes.data, kt.ctypes.data, vt.ctypes.data, kr.ctypes.data, r.ctypes.data, s.cap, self.pages[l],
                                  c.sliding_window if local else 0, flags, out.ctypes.data)
            self.score_max = max(self.score_max, m)
            o[:, per * g:per * (g + 1)] = out.reshape(T, per, HD)
        return self.f16(o.reshape(T, -1), "o", "qkv" in on)

    def layer(self, l, h, spans, rot):
        c, w, on, p = self.c, self.w, self.on, f"layers.{l}."
        a, R = p + "self_attn.", len(h)
        x, r = self.send(h, w.scale(p + "input_layernorm.weight"), "x attention")
        q, k, v = ((self.sums(a + f"{n}_proj.weight", x) * r).reshape(R, -1, c.head_dim) for n in "qkv")
        o = self.attention(l, spans, q, k, v, rot)
        cv, ca = (F32(2.0 ** v) if "act" in on else F32(1) for v in (self.z.CV, self.z.CA))
        o = self.f16(o * self.gate(self.sums(a + "gate_proj.weight", x) * r) * cv, "o gated", "act" in on)
        h = self.add(h, self.product(a + "o_proj.weight", o, 8) / cv, c.post_norm_eps, w.scale(p + "post_attention_layernorm.weight"))
        x, r = self.send(h, w.scale(p + "pre_feedforward_layernorm.weight"), "x mlp")
        g, u = self.sums(p + "mlp.gate_proj.weight", x) * r, self.sums(p + "mlp.up_proj.weight", x) * r
        act = self.f16(g * self.gate(g) * u * ca, "activation", "act" in on)
        return self.add(h, self.product(p + "mlp.down_proj.weight", act) / ca, c.post_norm_eps, w.scale(p + "post_feedforward_layernorm.weight"))

    def step(self, batch, features, on_layer=None):
        (s, ids), = batch
        h, self.last = self.embed(ids), None
        f = np.empty((len(ids), len(features), h.shape[1]), F32) if len(features) else None
        pos = np.arange(s.n, s.n + len(ids))
        rot = device_rope.cos_sin(pos, device_rope.INV_FREQ)
        for l in self.layers:
            h = self.layer(l, h, [(s, 0, len(ids))], rot)
            if l in features: f[:, list(features).index(l)] = h
        s.n += len(ids)
        return h, f

    def embed(self, ids):
        """steps: the strip's form, f16(S r) and f16(M' r) with the row's norm factor folded in (gen/pack.embedding_words)"""
        if "steps" not in self.on: return super().embed(ids)
        g, out = self.w.g, []
        for t in ids:
            c = g.codes("token_embd.weight", int(t), int(t) + 1)
            S = np.repeat(c.d.astype(np.float64), 8, 1) * c.ls
            M = np.repeat(c.dmin.astype(np.float64), 8, 1) * c.lm - S * 8
            u = c.code.astype(np.float64) - 8
            w = np.repeat(S, 32, 1) * u - np.repeat(M, 32, 1)
            r = 1 / np.sqrt((w * w).mean() + 1e-5)
            st, mn = np.ldexp(S * r, -4).astype(np.float16), (-M * r).astype(np.float16)
            out.append(((u * 4096).astype(F32) * np.repeat(st.astype(F32) * F32(2.0 ** -8), 32, 1) + np.repeat(mn.astype(F32), 32, 1))[0])
        return np.stack(out)

    def logits(self, h):
        self.last = None                                                                        # (h of any positions, not those of the last step)
        x, r = self.send(h, self.w.scale("norm.weight"), "x head")
        return self.product("lm_head.weight", x) * r * F32(self.c.output_multiplier)


def softmax_log(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def compare(gold, test, c):
    """logits [positions, vocabulary] before the cap -> first choices, golden gap of its best two after the cap, the gap of golden's values between the two first choices, KL(golden | test)"""
    a, b = gold.argmax(-1), test.argmax(-1)
    g, t = cap(gold, c).astype(np.float32), cap(test, c).astype(np.float32)
    two = np.partition(g, -2, -1)[:, -2:]
    lg, lt = softmax_log(g), softmax_log(t)
    n = np.arange(len(g))
    return a, b, two[:, 1] - two[:, 0], g[n, a] - g[n, b], (np.exp(lg) * (lg - lt)).sum(-1)


def ids_of(folder, name):
    z = np.load(Path(folder) / f"{name}.npz")
    return np.concatenate((z["prompt"], z["generated"][:-1])).tolist(), len(z["prompt"])


def golden(a):
    m = Model(GGUFWeights(a.gguf))
    for name in a.only.split(","):
        out = Path(a.out) / "golden" / f"{name}.npy"
        if out.exists(): continue
        out.parent.mkdir(parents=True, exist_ok=True)
        t, (ids, _) = time.time(), ids_of(a.transcripts, name)
        np.save(out, m.forward([(m.new(len(ids)), ids)], logits=None, chunk=a.chunk).hidden)
        print(f"golden {name}: {len(ids)} positions, {time.time() - t:.0f} s", flush=True)


def run(a):
    w = GGUFWeights(a.gguf)
    gm = Model(w)
    for config in a.config.split(","):
        for name in a.only.split(","):
            out = Path(a.out) / config / f"{name}.npz"
            if out.exists(): continue
            out.parent.mkdir(parents=True, exist_ok=True)
            m = Wafer(w, config)
            t, (ids, p) = time.time(), ids_of(a.transcripts, name)
            s = m.new(1)                                                                  # K and V are kept in the emulation's own layout
            s.cap = len(ids)
            h = m.forward([(s, ids)], logits=None, chunk=a.chunk).hidden
            hg = np.load(Path(a.out) / "golden" / f"{name}.npy")
            r = [compare(gm.logits(hg[i:i + 32]), m.logits(h[i:i + 32]), m.c.final_logit_softcapping) for i in range(0, len(ids), 32)]
            first, test, gap, loss, kl = (np.concatenate(x) for x in zip(*r))
            np.savez(out, golden=first, test=test, gap=gap, loss=loss, kl=kl, prompt=p, hidden_error=np.sqrt(((h - hg) ** 2).mean(-1) / (hg ** 2).mean(-1)), overflow=json.dumps(m.over), score_max=m.score_max, scales=str(m.z), peak=json.dumps(m.peak))
            d = first != test
            print(f"{config} {name}: {len(ids)} positions, {time.time() - t:.0f} s; other first choice at {d.sum()} ({d[p - 1:].sum()} of {len(ids) - p + 1} generated), KL {kl.mean():.2e}, "
                  f"hidden error {np.median(np.load(out)['hidden_error']):.1e}, overflow {m.over}, largest score {m.score_max:.1f}" + (f", largest partial sum {max(m.peak.values()):.0f}" if m.peak else ""), flush=True)


def table(a):
    line = lambda c: print("| " + " | ".join(c) + " |")
    rows = {}
    for d in sorted(Path(a.out).iterdir()):
        if d.is_dir() and d.name != "golden": rows[d.name] = {f.stem: dict(np.load(f)) for f in sorted(d.glob("*.npz"))}
    order = [c for c in ["none", "all"] + list(SWITCHES) if c in rows] + [c for c in rows if c not in ("none", "all", *SWITCHES)]
    for part, sel in (("generated positions", lambda r: slice(int(r["prompt"]) - 1, None)), ("all positions (prompt text included)", lambda r: slice(None))):
        print(f"\n### {part}\n")
        line(["configuration", "texts", "positions", "other first choice", "share", "of them golden gap < 0.5", "largest golden gap among them", "mean KL", "99 % KL", "median relative error of h", "overflows", "largest score (log2)"])
        line(["---"] * 12)
        for c in order:
            R = [(r, sel(r)) for r in rows[c].values()]
            cat = lambda k: np.concatenate([r[k][s] for r, s in R])
            d, gap, kl = cat("golden") != cat("test"), cat("gap"), cat("kl")
            over = {}
            for r, _ in R:
                for k, v in json.loads(str(r["overflow"])).items(): over[k] = over.get(k, 0) + v
            line([c, str(len(R)), str(len(d)), str(d.sum()), f"{d.mean():.2%}", str((gap[d] < 0.5).sum()), f"{gap[d].max():.2f}" if d.any() else "-", f"{kl.mean():.2e}", f"{np.quantile(kl, .99):.2e}", f"{np.median(cat('hidden_error')):.1e}",
                  str(over or 0), f"{max(float(r['score_max']) for r, _ in R):.1f}"])


def head_part(g, name, rows=4096):
    """the first rows of the head as gen/pack.head_mat scales them"""
    c = g.codes(name, 0, rows)
    S = np.repeat(c.d.astype(F32), 8, 1) * c.ls.astype(F32)
    M = (np.repeat(c.dmin.astype(np.float64), 8, 1) * c.lm - S.astype(np.float64) * 16).astype(F32)
    return pack.Mat(5, (c.code.astype(np.int16) - 16).astype(np.int8), np.ldexp(S, pack.EH - pack.E), np.ldexp(M, pack.EH - pack.E))


def selftest(a):
    w = GGUFWeights(a.gguf)
    m, mt = Wafer(w, "all"), Wafer(w, "all+tile")
    rng = np.random.default_rng(0)
    print("products: wafer.c against gen/pack.Mat (f16 steps, centred mins, means)")
    for name, group in (("layers.0.mlp.up_proj.weight", 32), ("layers.0.self_attn.q_proj.weight", 32), ("layers.0.self_attn.k_proj.weight", 32), ("layers.0.self_attn.o_proj.weight", 8), ("layers.3.mlp.down_proj.weight", 32), ("lm_head.weight", 32)):
        gn, e = w.names[name], pack.EH if name == "lm_head.weight" else pack.E
        x = m.f16(rng.standard_normal((7, w.g.shape(gn)[1])).astype(F32) * 3, "")
        M = head_part(w.g, gn) if name == "lm_head.weight" else pack.mat(w.g, gn)
        kind = next((k for k in "qk" if f"{k}_proj" in name), None)

        def stored(y):
            """rows in the file's order, those that M has"""
            if kind: y = y[:, np.argsort(w._order(kind, y.shape[1]))]
            return y[:, :len(M.c)].astype(np.float64)
        rel = lambda y, z: np.abs(y - z).max() / np.abs(z).max()
        mins = m.mean(x, "", group).astype(np.float64) @ M.min16().astype(np.float64).T if M.M is not None else 0.0
        z = (x.astype(np.float64) @ (np.repeat(M.step16().astype(np.float64), M.block, 1) * M.c * 2.0 ** (16 - M.bits)).T + mins) * 2.0 ** -e
        y = stored(m.product(name, x, group))
        print(f"  {name} {w.g.type(gn)}: {rel(y, z):.1e}; against the exact weights {rel(stored(w.product(name, x)), z):.1e}", end="")
        assert rel(y, z) < 2e-6
        # SUM16 against the twin, gen/qtile.sums, tile by tile: 48 rows, this variant's steps and scale of x
        n, gr = 48, group
        with sum16(True):
            x3 = m.f16(x * F32(2.0 ** -3), "")
            c, st, acc = M.c[:n].T, M.step16()[:n], np.zeros((len(x), n))
            for i0 in range(0, c.shape[0], gr):
                blocks = [st[:, (i0 + k) // M.block] for k in range(0, gr, M.block)]
                mean = (x3[:, i0:i0 + gr].sum(-1) * F32(0.0625)).astype(np.float16)
                for r in range(len(x)):
                    acc[r] += qtile.sums(c[i0:i0 + gr], M.bits, np.stack(blocks), None if M.M is None else M.min16()[:n, i0 // 32], x3[r, i0:i0 + gr].astype(np.float16), mean[r])
        acc *= 2.0 ** (3 - e)
        t = stored(mt.product(name, x3, group))[:, :n] * 8
        print(f"; f16 sums in the tile against gen/qtile.py {rel(t, acc):.1e}, their distance from f32 sums {rel(t, z[:, :n]):.1e}")
        assert rel(t, acc) < 2e-6
    print("attention: wafer.c against ref/pool_engine.py (scores, weigh, values) on pages of one, two and several slots")
    from models.muse.ref import pool_engine as pe
    for P, pages, window in ((300, 754, 0), (1500, 754, 0), (40, 4, 0), (90, 12, 24)):
        HD, f16 = 128, np.float16
        q, kr, v = (m.f16(rng.standard_normal(s).astype(F32) * 1.5, "") for s in ((5, HD), (P, HD), (P, HD)))
        rk = (1 / np.sqrt((kr * kr).mean(-1))).astype(F32)
        kn = m.f16(kr * rk[:, None], "")
        q[:] = m.f16(q + 0.6 * kn[rng.integers(0, P, 5)] * 3, "")                                        # some large scores
        fq = (3.87 * LOG2E / np.sqrt((q * q).sum(-1))).astype(F32)
        t = P - 1
        o = np.empty_like(q)
        newest = np.full(5, t, np.int32)
        kt, vt = np.ascontiguousarray(kn.T), np.ascontiguousarray(v.T)
        m.lib.w_attend(5, q.ctypes.data, fq.ctypes.data, newest.ctypes.data, kt.ctypes.data, vt.ctypes.data, kr.ctypes.data, rk.ctypes.data, P, pages, window, 7, o.ctypes.data)
        first = 0 if not window else max(0, t - window + 1)
        acc, l = np.zeros((HD, 5), F32), np.zeros(5, F32)
        sl = [[8 * c + i for i in range(8)] + [64 + 8 * c + i for i in range(8)] for c in range(8)]
        J = (P - first // pages * pages + pages - 1) // pages
        C = J if window else pe.chunk_len(J)
        for pg in range(pages):
            pos = [p for p in range(first // pages * pages + pg, P, pages)]
            for j in range(0, len(pos), C):
                ps = [p for p in pos[j:j + C] if p >= first]
                if not ps: continue
                K = kn[ps].copy()
                new = ps.index(t) if t in ps else None
                if new is not None: K[new] = kr[t]
                S = sum(pe.scores(K[:, d].astype(f16), q[:, d].T.astype(f16)) for d in sl)
                p, k, lc = pe.weigh(S.astype(F32), fq, rk[t], new)
                a = np.zeros((HD, 5), f16)
                for i in range(len(ps)): a = pe.fma16(a, v[ps[i]].astype(f16)[:, None], p[i][None])
                acc += a.astype(F32) * np.exp2(k.astype(F32)); l += lc
        e = np.abs(o - (acc / l).T).max() / np.abs(o).max()
        z = kn[first:].astype(np.float64) @ q.T.astype(np.float64) * fq * np.log(2)
        pr = np.exp(z - z.max(0)); pr /= pr.sum(0)
        print(f"  {P} positions, {pages} pages, window {window}: {e:.1e}; against the exact formula {np.abs(o - (v[first:].astype(np.float64).T @ pr).T).max() / np.abs(o).max():.1e}")
        assert e < 2e-3
    print("everything off against golden, 4 layers, 70 positions")
    ids = rng.integers(0, 200000, 70).tolist()
    res = {}
    for config in ("none", "all", "x+tile", "all+tile"):
        t = Wafer(w, config); t.layers = range(4)
        s = t.new(1); s.cap = 70
        res[config] = t.forward([(s, ids)], logits=None, chunk=33).hidden
    g = Model(w, layers=range(4))
    h = g.forward([(g.new(70), ids)], logits=None).hidden
    for c, y in res.items(): print(f"  {c}: relative rms error of h {np.sqrt(((y - h) ** 2).mean() / (h ** 2).mean()):.1e}")
    assert np.sqrt(((res["none"] - h) ** 2).mean() / (h ** 2).mean()) < 1e-5


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what")
    for what in ("selftest", "golden", "run"):
        s = sub.add_parser(what)
        s.add_argument("gguf")
        if what == "selftest": continue
        s.add_argument("transcripts"); s.add_argument("out"); s.add_argument("--only", required=True); s.add_argument("--chunk", type=int, default=256)
        if what == "run": s.add_argument("--config", default="all")
    s = sub.add_parser("table"); s.add_argument("out")
    a = ap.parse_args()
    globals()[a.what](a)
