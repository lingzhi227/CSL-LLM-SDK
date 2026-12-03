"""The MTP draft layer in the engine's order: a bit-exact model of the gen/mtp.py region program
(csl/mtp/cell.csl, csl/mtp/rowend.csl, the main region's head program and the paged KV pool).

host/mtp.py `MtpLayer` is the reference numerics (the pinned torch reference's op order); this module is
what the wafer computes. Every reduction order comes from the plan (gen/mtp.MtpPlan: the collectives'
routes), as ref/real_layer.py does for the main layers. Per step (position t; e = embed[x_{t+1}], n = the
main model's normed hidden at t, both bf16):

block 0 (fc)
  row end of row i holds [e | g][f0 .. f0 + nf): s_e, s_g = pairwise-fold sums of squares of its e and g values
  (ref.kv_pages.fold), allreduced along the row-end column (XC.red, every row end owns a vector);
  r = band_rsqrt(f32(total * f32(1/D)) + eps); e' = bf16(bf16(x r) w1) as ref.attn.band_normalize
  cell (i, j): acc = 0; for c in range(nf): acc = f32(acc + w_fc[16j .. 16j+16, f0 + c] * x[c]) (bf16 values:
  exact products); B.reduce (column chain) -> heads: x = bf16(0 + bf16(sum))
block 1 (attention)
  heads: a = ref.mlp_slice.norm_order(x, 1 + input_layernorm) (norm.reduce tree), 128-group FP8 codes
  cell: per 32-row piece (one 128-row block) the kernel sum over its 16 inputs in order, x f32(f32(s_x s_w) 2^16)
  (ref.region_gdn.cell_partials); chunks of two pieces through A.reduce (row tree to the row end)
  row end (g, r): xb = bf16(sums); q of the group's 6 heads, k, v of slice r, gate of slice co = (r - 1) % 8;
  q/k sums of squares (band_sumsq) in slots 12 g + h / 12 g + 6 of the XC vector (allreduce, zeros elsewhere);
  band_normalize with band_rsqrt(f32(tot / 256) + eps); RoPE on slices 0, 1 with the device cos/sin of t
  (ref.rope); the pool: ref.kv_pages.engine_order (FP8 KV, e8m0 per 32 dims, the pool's reduction orders);
  y_h = bf16(ob_h sigmoid(gate_h)) (band_sigmoid); FP8 scale per (head, half) from the max allreduce of
  absmax(y_h) (slots 12 g + 6 half + h); B segment = 32 inputs x 16 outputs with one scale; a cell sums its
  segments in order: acc = 0; acc = acc + seg_sum * f32(f32(s_x s_w) 2^16)
  heads: h1 = bf16(x + bf16(sum))
block 2 (MLP)
  heads: norm_order(h1, 1 + post_attention_layernorm); A pieces [gate 32 | up 32] per chunk; row end: per chunk
  ref.silu_table.silu_mul; per 128-group ref.mlp_slice.quantize_groups; B (down) segments as above;
  heads: y = bf16(h1 + bf16(sum))
y is the layer output (bf16); m = mtp.norm(y) is the head's (host/mtp.py keeps the host order for it).

    eng = MtpEngine(plan, tensors_from_checkpoint(ckpt))      # or synthetic_tensors(plan.dims, seed)
    kv = eng.new_cache()
    out = eng.step(e_bits, n_bits, t, kv)                     # writes KV slot t; out["y_bits"]
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, Optional

import numpy as np

from gen import mtp as M
from ref import fp8, kv_pages, rope, silu_table
from ref.attn import (_ftz, band_normalize, band_rope, band_rsqrt, band_sigmoid, band_sumsq,  # noqa: F401
                      bf16_split)
from ref.mlp_slice import F32, bf16, f16_operand, line_sum, norm_order, quantize_groups

TWO16 = F32(65536.0)
LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
NORMS = ("pre_e", "pre_h", "in_ln", "post_ln", "q_norm", "k_norm", "norm")
CKPT = {"pre_e": "mtp.pre_fc_norm_embedding.weight", "pre_h": "mtp.pre_fc_norm_hidden.weight",
        "in_ln": "mtp.layers.0.input_layernorm.weight", "post_ln": "mtp.layers.0.post_attention_layernorm.weight",
        "q_norm": "mtp.layers.0.self_attn.q_norm.weight", "k_norm": "mtp.layers.0.self_attn.k_norm.weight",
        "norm": "mtp.norm.weight", "fc": "mtp.fc.weight"}
for _n in LINEAR:
    _part = "mlp" if _n in ("gate_proj", "up_proj", "down_proj") else "self_attn"
    CKPT[_n] = f"mtp.layers.0.{_part}.{_n}.weight"
    CKPT[_n + ".s"] = f"mtp.layers.0.{_part}.{_n}.weight_scale_inv"
EPS = F32(1e-6)


def rotary_inv_freq():
    """The model's 32 f32 inverse frequencies (gen/weights.rotary_inv_freq; the repo copy
    tools/data/rotary-frequencies.json where the csl-llm-sdk tree is not mounted, e.g. under cs_python)."""
    from pathlib import Path
    from gen import weights as Wt
    try:
        return Wt.rotary_inv_freq()
    except FileNotFoundError:
        return Wt.rotary_inv_freq(Path(__file__).resolve().parents[1] / "tools/data/rotary-frequencies.json")


def bf16_f32(bits):
    return (np.asarray(bits, np.uint16).astype(np.uint32) << np.uint32(16)).view(F32)


def gain(bits):
    return (F32(1.0) + bf16_f32(bits)).astype(F32)


# ---------------------------------------------------------------- tensors
def tensors_from_checkpoint(ckpt) -> Dict[str, np.ndarray]:
    """The 22 mtp.* tensors under short names (codes uint8, BF16 bits uint16)."""
    return {k: np.asarray(ckpt.tensor(v)) for k, v in CKPT.items()}


def synthetic_tensors(d: M.Dims, seed: int = 1) -> Dict[str, np.ndarray]:
    """Random tensors of the MTP layer's shapes for d (simulator tests): E4M3 codes with realistic spread
    (no NaN codes), BF16 scales ~2^-9, norm weights ~N(0, 0.1), fc ~N(0, 0.02)."""
    rng = np.random.default_rng(seed)

    def codes(o, i):
        c = rng.integers(0, 0x7F, (o, i), dtype=np.int64)           # 0x7F (NaN) excluded
        c = np.where(rng.random((o, i)) < 0.5, c, c & 0x3F)          # more small codes
        return (c | (rng.integers(0, 2, (o, i)) << 7)).astype(np.uint8)

    def bits(x):
        return (np.asarray(x, F32).view(np.uint32) >> 16).astype(np.uint16)

    def scales(o, i):
        return bits(np.ldexp(1.0 + rng.random((-(-o // 128), i // 128)), -9 - rng.integers(0, 3, (-(-o // 128), i // 128))))

    D, G, I = d.D, d.G, d.I
    shapes = dict(q_proj=(512 * M.NH * G, D), k_proj=(M.HD * G, D), v_proj=(M.HD * G, D), o_proj=(D, M.HD * M.NH * G),
                  gate_proj=(I, D), up_proj=(I, D), down_proj=(D, I))
    t = {}
    for n, (o, i) in shapes.items():
        t[n], t[n + ".s"] = codes(o, i), scales(o, i)
    t["fc"] = bits(rng.normal(0, 0.02, (D, 2 * D)))
    for n in NORMS:
        t[n] = bits(rng.normal(0, 0.1, M.HD if n in ("q_norm", "k_norm") else D))
    return t


# ---------------------------------------------------------------- the device's tiles (decoded values)
class MtpTiles:
    """Per row: the f16-operand values (f32) of the A pieces and B segments, their block scales per cell
    column, and the fc weights (f32 of bf16), in the order the cells read them (gen/mtp.Row index maps)."""

    def __init__(self, plan: M.MtpPlan, t: Dict[str, np.ndarray]):
        self.plan, W = plan, plan.W
        sw = {n: bf16_f32(t[n + ".s"]) for n in LINEAR}
        self.A, self.B = {1: [], 2: []}, {1: [], 2: []}
        self.fc = []
        order = np.asarray(M.fc_order(plan.dims.D))         # the row ends' input positions -> fc inputs
        jb = (16 * np.arange(W)) // 128                   # 128-input block of cell column j (A) / output block (B)
        for rw in plan.rows:
            for b in (1, 2):
                pcs = rw.a_pieces(b)
                if pcs:                                          # (16, np, W, 32): input c first (the kernel's order)
                    vals = np.stack([f16_operand(t[n][rows]) for n, rows in pcs]).reshape(len(pcs), M.A_PIECE, W, 16)
                    vals = np.ascontiguousarray(vals.transpose(3, 0, 2, 1))
                    sc = np.stack([sw[n][rows[0] // 128][jb] for n, rows in pcs])          # (np, W)
                else:
                    vals, sc = np.zeros((16, 0, W, M.A_PIECE), F32), np.zeros((0, W), F32)
                self.A[b].append((vals, sc))
                name, segs = rw.b_inputs(b)
                if segs:
                    vals = np.stack([f16_operand(t[name][:, cols].T) for cols in segs])    # (ns, 32, D)
                    sc = np.stack([sw[name][jb, cols[0] // 128] for cols in segs])         # (ns, W)
                else:
                    vals, sc = np.zeros((0, M.B_SEG, plan.dims.D), F32), np.zeros((0, W), F32)
                self.B[b].append((vals, sc))
            self.fc.append(bf16_f32(t["fc"][:, order[rw.f0:rw.f0 + rw.nf]]).T.copy())       # (nf, D)


def a_partials(vals, sc, qxf, sx_el, W):
    """Kernel order of one row's A pieces: (np, W, 32) partials. vals (16, np, W, 32) operands (input c of the
    cell first), sc (np, W) block scales, qxf (D,) operands of the quantized input, sx_el (D,) its group scale
    per element."""
    npc = vals.shape[1]
    q = qxf.reshape(W, 16)
    acc = np.zeros((npc, W, M.A_PIECE), F32)
    tmp = np.empty_like(acc)
    for c in range(16):
        np.multiply(vals[c], q[None, :, c, None], out=tmp)
        np.add(acc, tmp, out=acc)
    factor = ((sx_el.reshape(W, 16)[:, 0][None, :] * sc).astype(F32) * TWO16).astype(F32)       # (np, W)
    return (acc * factor[:, :, None]).astype(F32)


def b_partials(vals, sc, ops, s_seg, W):
    """One row's B tile: (W, 16) partials of the cells. vals (ns, 32, D), sc (ns, W) block scales, ops (ns, 32)
    the packet's operands, s_seg (ns,) their scales. Per cell: acc = 0; per segment acc += sum(seg) * factor."""
    ns = vals.shape[0]
    v = vals.reshape(ns, M.B_SEG, W, 16)
    t = np.zeros((ns, W, 16), F32)
    for c in range(M.B_SEG):
        t = (t + (v[:, c] * ops[:, c, None, None]).astype(F32)).astype(F32)
    factor = ((np.asarray(s_seg, F32)[:, None] * sc).astype(F32) * TWO16).astype(F32)           # (ns, W)
    t = (t * factor[:, :, None]).astype(F32)
    acc = np.zeros((W, 16), F32)
    for s in range(ns):
        acc = (acc + t[s]).astype(F32)
    return acc


def fc_partials(wfc, xs):
    """The cells' fc sums of every row: (H, D). wfc[i] (nf_i, D) f32 weights, xs[i] (nf_i,) the row's inputs;
    per cell acc = 0, then acc = f32(acc + w[c] * x[c]) for c in order (exact products). Rows shorter than the
    longest are padded with zero weights (acc + 0 = acc)."""
    H, D, n = len(wfc), wfc[0].shape[1], max(len(x) for x in xs)
    w = np.zeros((n, H, D), F32)
    x = np.zeros((n, H), F32)
    for i, (wi, xi) in enumerate(zip(wfc, xs)):
        w[:len(xi), i], x[:len(xi), i] = wi, xi
    acc = np.zeros((H, D), F32)
    tmp = np.empty_like(acc)
    for c in range(n):
        np.multiply(w[c], x[c][:, None], out=tmp)
        np.add(acc, tmp, out=acc)
    return acc


# ---------------------------------------------------------------- the engine
class MtpEngine:
    """One MTP step in the engine's order. The KV cache (K after k_norm and RoPE, V; bf16 values) is kept
    here per group, slot = position; the pool's FP8 codec is applied by ref.kv_pages.engine_order."""

    def __init__(self, plan: M.MtpPlan, tensors: Dict[str, np.ndarray]):
        self.plan, self.t = plan, tensors
        self.tiles = MtpTiles(plan, tensors)
        self.g = {n: gain(tensors[n]) for n in NORMS}
        self.inv_freq = None
        self.capacity = plan.pools[0].capacity if not plan.pools[0].window else 1 << 16   # a window: any position
        self.head_plan = SimpleNamespace(W=plan.W, cell_x=lambda j: j, colls=plan.colls)   # head j = offset j
        self.pool_plans = [pl.ref_plan() for pl in plan.pools]
        self.window = plan.pools[0].window
        self.table = silu_table.build_table()

    def new_cache(self, capacity: Optional[int] = None):
        """KV slots of the layer: K (after k_norm and RoPE), V as bf16 values (G, capacity, 256), slot = position."""
        G, n = self.plan.dims.G, capacity or self.capacity
        # a window (gen/mtp.py --kv-window): the position each pool slot holds, as written (docs/mtp.md §7.8)
        phys = [np.asarray(pp["positions_at"](-1), np.int64) for pp in self.pool_plans] if self.window else None
        return SimpleNamespace(K=np.zeros((G, n, M.HD), F32), V=np.zeros((G, n, M.HD), F32), phys=phys)

    def rope_inv(self):
        if self.inv_freq is None:
            self.inv_freq = rotary_inv_freq()
        return self.inv_freq

    # ---- helpers along the plan's lines
    def xc_allreduce(self, vecs, op=None):
        """The row-end column allreduce (XC.red then XC.bc): vecs[i] (NV G,) per row -> the total."""
        return kv_pages.reduce_line(self.plan.colls["XC.red"], dict(enumerate(vecs)), op)

    def a_sums(self, b, a):
        """Row-end A sums of block b for the normalized head input a (D,): per row (chunks * 64,)."""
        W = self.plan.W
        qx, sx = quantize_groups(a)
        qxf, sx_el = f16_operand(qx), np.repeat(sx, 128)
        out = []
        for vals, sc in self.tiles.A[b]:
            if not vals.shape[1]:
                out.append(np.zeros(0, F32))
                continue
            part = a_partials(vals, sc, qxf, sx_el, W)                                 # (np, W, 32)
            ch = part.reshape(-1, 2, W, M.A_PIECE).transpose(2, 0, 1, 3).reshape(W, -1, M.A_CHUNK)
            out.append(fast_line_sum(self.plan.colls["A.reduce"], {j: ch[j] for j in range(W)}).reshape(-1))
        return out

    def b_total(self, parts):
        """Column sums at the heads: parts[i] (W, 16) per row (zeros for a row without a packet)."""
        p = self.plan
        return fast_line_sum(p.colls["B.reduce"], {p.cell_y(i): parts[i] for i in range(p.H)}).reshape(-1)

    # ---- one step
    def step(self, e_bits, n_bits, t: int, kv) -> Dict[str, np.ndarray]:
        """One step at position t: e_bits = embed[x_{t+1}], n_bits = the normed hidden (bf16 bits); kv: new_cache()
        (slot t written). Returns the layer output y (bf16 bits in "y_bits") and the stage values."""
        p, d, rec = self.plan, self.plan.dims, {}
        D, W, NVG = d.D, p.W, M.NV * d.G
        assert 0 <= t < min(self.capacity, kv.K.shape[1])
        # block 0: pre-fc norms at the row ends, fc in the cells
        e, g = bf16_f32(e_bits), bf16_f32(n_bits)
        order = np.asarray(M.fc_order(D))           # the row ends' input positions (e in its stream order)
        vecs = []
        parts_e = []
        for rw in p.rows:
            (e0, e1), (g0, g1) = rw.fc_parts(D)
            v = np.zeros(NVG, F32)
            v[0] = sumsq_fold(e[order[e0:e1]])
            v[1] = sumsq_fold(g[g0:g1])
            vecs.append(v)
            parts_e.append(((e0, e1), (g0, g1)))
        tot = self.xc_allreduce(vecs)
        r_e = band_rsqrt(_ftz(F32(tot[0] * F32(1.0 / D)) + EPS))
        r_g = band_rsqrt(_ftz(F32(tot[1] * F32(1.0 / D)) + EPS))
        en = band_normalize(e, r_e, self.g["pre_e"])
        gn = band_normalize(g, r_g, self.g["pre_h"])
        fcx = np.concatenate([en, gn])[order]      # by position: the row ends' f0 .. f0 + nf
        rec["fc_in"], rec["fc_tot"] = fcx, tot[:2]
        s0 = self.b_total(list(fc_partials(self.tiles.fc, [fcx[rw.f0:rw.f0 + rw.nf] for rw in p.rows]).reshape(p.H, W, 16)))
        rec["fc_sums"] = s0
        x = bf16(s0)
        rec["x"] = x
        # block 1: attention
        a = norm_order(x, self.g["in_ln"], self.head_plan)[0]
        sums = self.a_sums(1, a)
        xb = [bf16_split(s) for s in sums]
        rec["xb1"] = xb
        vecs = []
        for rw, v8 in zip(p.rows, xb):
            v = np.zeros(NVG, F32)
            if rw.attn:
                for h in range(M.NH):
                    v[M.NV * rw.g + h] = band_sumsq(v8[32 * h:32 * h + 32])
                v[M.NV * rw.g + 6] = band_sumsq(v8[192:224])
            vecs.append(v)
        tot = self.xc_allreduce(vecs)
        q = np.zeros((d.G, M.NH, M.HD), F32)
        k = np.zeros((d.G, M.HD), F32)
        v_ = np.zeros((d.G, M.HD), F32)
        sig = {}
        w1q, w1k = self.g["q_norm"], self.g["k_norm"]
        for rw, v8 in zip(p.rows, xb):
            if not rw.attn:
                continue
            dims = M.slice_dims(rw.r)
            if rw.r in (0, 1):
                cs, sn = rope.band_vectors(*rope.device_cos_sin(t, self.rope_inv()[16 * rw.r:16 * rw.r + 16]))
            for h in range(M.NH + 1):
                vals = v8[32 * h:32 * h + 32] if h < M.NH else v8[192:224]
                rr = band_rsqrt(_ftz(F32(tot[M.NV * rw.g + min(h, 6)] * F32(1.0 / M.HD)) + EPS))
                xn = band_normalize(vals, rr, (w1q if h < M.NH else w1k)[dims])
                if rw.r in (0, 1):
                    xn = band_rope(xn, cs, sn)
                if h < M.NH:
                    q[rw.g, h, dims] = xn
                else:
                    k[rw.g, dims] = xn
            v_[rw.g, dims] = v8[224:256]
            sig[rw.i] = np.stack([band_sigmoid(v8[256 + 32 * h:288 + 32 * h]) for h in range(M.NH)])
        kv.K[:, t], kv.V[:, t] = k, v_
        ob = np.zeros((d.G, M.NH, M.HD), F32)
        for gq in range(d.G):
            hi, slots = t + 1, None
            if self.window:                  # the slot of t now holds t; others what was last written there
                pp = self.pool_plans[gq]
                b, j = pp["where"](t)
                kv.phys[gq][b, j] = t
                slots, hi = kv.phys[gq], max(t, int(kv.phys[gq].max())) + 1
            o = kv_pages.engine_order(dict(q=q[gq][None], K=kv.K[gq][None, :hi], V=kv.V[gq][None, :hi]),
                                      self.pool_plans[gq], 1, t, slots=slots)
            ob[gq] = o["ob"][0]
        rec.update(q=q, k=k, v=v_, ob=ob, sig=sig)
        ys, vecs = {}, []
        for rw in p.rows:
            v = np.zeros(NVG, F32)
            if rw.attn:
                dims = M.slice_dims(rw.co)
                yv = np.stack([bf16_split(ob[rw.g, h, dims] * sig[rw.i][h], ftz=False)   # subnormals kept, as the PE
                               for h in range(M.NH)])
                ys[rw.i] = yv
                for h in range(M.NH):
                    v[M.NV * rw.g + 6 * (rw.co // 4) + h] = fp8.absmax(yv[h])
            vecs.append(v)
        mx = self.xc_allreduce(vecs, np.maximum)
        rec["yo"], rec["max"] = ys, mx
        parts = []
        for rw, (vals, sc) in zip(p.rows, self.tiles.B[1]):
            if not rw.attn:
                parts.append(np.zeros((W, 16), F32))
                continue
            s_seg = np.array([fp8.group_scale(mx[M.NV * rw.g + 6 * (rw.co // 4) + h]) for h in range(M.NH)], F32)
            ops = np.stack([fp8.f16_bits(fp8.quantize(ys[rw.i][h], s_seg[h])).view(np.float16).astype(F32)
                            for h in range(M.NH)])
            parts.append(b_partials(vals, sc, ops, s_seg, W))
        s1 = self.b_total(parts)
        h1 = bf16((x + bf16(s1)).astype(F32))
        rec["o_sums"], rec["h1"] = s1, h1
        # block 2: MLP
        a2 = norm_order(h1, self.g["post_ln"], self.head_plan)[0]
        sums = self.a_sums(2, a2)
        parts, rec["prod"] = [], {}
        for rw, sv, (vals, sc) in zip(p.rows, sums, self.tiles.B[2]):
            if rw.m == 0:
                parts.append(np.zeros((W, 16), F32))
                continue
            ch = sv.reshape(-1, 2, 32)
            prod = np.concatenate([silu_table.silu_mul(ch[k, 0], ch[k, 1], self.table)[0] for k in range(len(ch))])
            rec["prod"][rw.i] = prod
            codes, s = quantize_groups(prod)
            ops = f16_operand(codes).reshape(-1, M.B_SEG)
            parts.append(b_partials(vals, sc, ops, np.repeat(s, 4), W))
        s2 = self.b_total(parts)
        y = bf16((h1 + bf16(s2)).astype(F32))
        rec["mlp_sums"], rec["y"] = s2, y
        rec["y_bits"] = (y.view(np.uint32) >> 16).astype(np.uint16)
        return rec


_FEEDS = {}


def fast_line_sum(coll, parts):
    """ref.mlp_slice.line_sum with the line's feeds computed once per collective (the same order)."""
    from gen.collectives import reduction_feeds
    key = id(coll)
    if key not in _FEEDS:
        _FEEDS[key] = (coll, reduction_feeds(coll), sorted(range(coll.length), key=lambda o: -abs(o - coll.root)))
    _, feeds, order = _FEEDS[key]
    val = {}
    for o in order:
        v = parts.get(o)
        for k in ("acc", "fwd"):
            if k in feeds[o]:
                w = val.pop(feeds[o][k])
                v = w if v is None else (v + w).astype(F32)
        val[o] = v
    return val[coll.root]


def sumsq_fold(x):
    """Sum of squares of bf16 values as the row end computes it: exact squares (f32), then the pairwise fold
    (ref.kv_pages.fold: h = n // 2, r = n - h, a[0:h] += a[r:n]); 0 for no values."""
    x = np.asarray(x, F32)
    if x.size == 0:
        return F32(0.0)
    return kv_pages.fold(_ftz(x * x), lambda a, b: _ftz(a + b))
