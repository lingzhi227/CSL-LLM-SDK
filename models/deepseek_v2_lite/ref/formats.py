"""8-bit weight formats for the experts' matrices, and the mid PE's activation (torch).

A format is a function (w BF16 [rows, cols], hidden_axis) -> the values the engine computes with, BF16 or f32. The hidden axis is the one that
is cut into the cells' rows (5 values each): a cell sees one block of 5 hidden dimensions per intermediate channel, so a scale per
(channel, block of 5) costs nothing at run time that a coarser one would not.

  int8c     signed 8-bit integers with one f32 scale per intermediate channel (row of gate / up, column of down): the scale is applied by the mid PE,
            once, to the finished sum or to the activation, so the cells hold codes only. The engine's format up to 22 December 2026.
  bfp8      signed 8-bit integer times a power of two, one exponent per (channel, 5 hidden dims), 4 bits of exponent
            range per matrix. Decoding is one shift or mask and one integer-to-f16 conversion.
  bfp8f     the same with a free f32 scale (upper bound of what a better scale could give)
  e4m3      FP8 E4M3 with one scale per 128 x 128 block, the format of the Qwen engine
  e4m3b     E4M3 with a scale per (channel, 5 hidden dims)
  int8cb    int8c's f32 scale per channel times a power of two 2^-k per (channel, 5 hidden dims), k = 0 .. 15 (4 bits): the cell multiplies its
            decoded codes by 2^-k, exactly. k = 0 everywhere is int8c. The engine's format (gen/pack.int8cb is the same in numpy).
  int8m     int8c with the scale per channel that gives the smallest squared error (the largest values may be clipped): the same cells, only another pack.
  <f>16     format f for the routed experts; the slices every token uses (the two shared experts, the dense MLP of layer 0) in f16 2^k as the attention
            matrices (16 bits: twice their memory).
"""
import torch

BF16, F16 = torch.bfloat16, torch.float16


def pow2(k):
    """2^k as f32 from its bits, exact on every device (k int tensor, -126 .. 127)."""
    return ((k.int() + 127) << 23).view(torch.float32)


def divide(a, d):
    """a / d rounded as on the CPU: CUDA divides by a number from the CPU with a reciprocal and a product, which moves some codes by one."""
    return a / torch.full_like(a, d)
BLOCK = 5
EXP_SPAN = 15                                          # exponents above the matrix' smallest one that 4 bits can hold


def int8c_codes(w, hidden_axis):
    """(codes int8 [channels, hidden], scale f32 [channels]): w ~ code * scale, scale = largest magnitude of the channel / 127."""
    x = w.float() if hidden_axis == 1 else w.float().T
    s = divide(x.abs().amax(1), 127.0)
    q = torch.round(x / s.clamp(min=1e-30)[:, None])   # half to even
    assert float(q.abs().max()) <= 127
    return q.to(torch.int8), s


class Coded:
    """A matrix kept as codes (or as the original) and widened when it is used: f32 copies of all experts would take 63 GB."""

    def __init__(self, widen):
        self.float = widen


def int8c(w, hidden_axis, **_):
    q, s = int8c_codes(w, hidden_axis)

    def widen():
        x = q.float() * s[:, None]
        return x if hidden_axis == 1 else x.T
    return Coded(widen)


ENERGY = {}                                            # layer -> mean square of the MLP input per hidden dim (experiments/E1-numerics/energy.py)


def hidden_scale(layer, alpha=0.5):
    """d [hidden], powers of two: gate / up are quantised as w d, the input is sent as x / d. The output error is sum_i x_i^2 e_i^2 and e_i ~ 1 / d_i, so a dim that
    carries large activations gets finer steps; the optimum for Gaussian weights is d_i ~ rms(x_i)^(1/2). Powers of two keep f16 and f32 scalings exact."""
    rms = ENERGY[layer].clamp(min=1e-12).sqrt()
    d = (rms / rms.log().mean().exp()) ** alpha
    return torch.exp2(torch.round(torch.log2(d) * 2) / 2)      # (steps of sqrt 2 for the study)


def int8a(w, hidden_axis, layer=None, which=None, **_):
    """int8c with the input dims weighed by their activations (gate, up); down as int8c."""
    if which == "down" or layer not in ENERGY:
        return int8c(w, hidden_axis)
    d = hidden_scale(layer)
    q, s = int8c_codes(w.float() * d, hidden_axis)
    return Coded(lambda: q.float() * s[:, None] / d)


def lazy(f):
    return lambda w, hidden_axis, **_: Coded(lambda: f(w, hidden_axis).float())


def _blocks(w, hidden_axis, n=BLOCK):
    """[channels, blocks, n] f32, zero padded; hidden last."""
    x = w.float()
    x = x if hidden_axis == 1 else x.T
    pad = -x.shape[1] % n
    if pad:
        x = torch.cat((x, torch.zeros(x.shape[0], pad, device=x.device)), 1)
    return x.reshape(x.shape[0], -1, n), pad


def _unblocks(x, pad, hidden_axis):
    x = x.reshape(x.shape[0], -1)
    x = x[:, :x.shape[1] - pad] if pad else x
    return (x if hidden_axis == 1 else x.T).contiguous()


def bfp8_codes(w, hidden_axis):
    """(codes int8 [channels, blocks, 5], exponents int [channels, blocks], pad): w ~ code 2^exponent. An exponent is the smallest with
    |code| <= 127, but not below the matrix' largest exponent - 15."""
    x, pad = _blocks(w, hidden_axis)
    m = x.abs().amax(-1)
    e = torch.where(m > 0, torch.ceil(torch.log2(m.double().clamp(min=1e-30) / 127.49)), torch.tensor(-100.0, dtype=torch.double)).int()
    e = torch.where(torch.round(torch.ldexp(m.double(), -e)) > 127, e + 1, e)
    e = e.clamp(min=int(e.max()) - EXP_SPAN)
    q = torch.round(torch.ldexp(x, -e[..., None]))     # round half to even; exact scaling
    assert float(q.abs().max()) <= 127
    return q.to(torch.int8), e, pad


def bfp8(w, hidden_axis, **_):
    q, e, pad = bfp8_codes(w, hidden_axis)
    return _unblocks(torch.ldexp(q.float(), e[..., None]), pad, hidden_axis).to(BF16)


def bfp8f(w, hidden_axis):
    x, pad = _blocks(w, hidden_axis)
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127.0
    return _unblocks(torch.round(x / s) * s, pad, hidden_axis)


def _e4m3(v):
    """Nearest E4M3 value of v (|v| <= 448), subnormals included."""
    a = v.abs().clamp(min=1e-30)
    e = torch.floor(torch.log2(a)).clamp(min=-6)
    q = torch.round(torch.ldexp(v, (3 - e).int()))
    return torch.ldexp(q, (e - 3).int()).clamp(-448, 448)


def e4m3(w, hidden_axis):
    x = w.float()
    out = torch.empty_like(x)
    for i in range(0, x.shape[0], 128):
        for j in range(0, x.shape[1], 128):
            b = x[i:i + 128, j:j + 128]
            s = (b.abs().max().clamp(min=1e-30) / 448.0).to(BF16).float()
            out[i:i + 128, j:j + 128] = _e4m3(b / s) * s
    return out


def e4m3b(w, hidden_axis):
    x, pad = _blocks(w, hidden_axis)
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 448.0
    return _unblocks(_e4m3(x / s) * s, pad, hidden_axis)


def int8cb_codes(w, hidden_axis):
    """(codes int8 [channels, blocks, 5], scale f32 [channels], k int [channels, blocks], pad): w ~ code 2^-k scale, scale as int8c, k the largest
    in 0 .. 15 with |code| <= 127."""
    x, pad = _blocks(w, hidden_axis)
    s = divide(x.abs().amax((1, 2)), 127.0)
    y = x / s.clamp(min=1e-30)[:, None, None]                   # int8c's codes before the rounding
    m = y.abs().amax(-1)
    k = sum((torch.round(m * 2.0 ** j) <= 127).int() for j in range(1, EXP_SPAN + 1))      # exact: products by powers of two
    q = torch.round(y * pow2(k)[..., None])
    assert float(q.abs().max()) <= 127
    return q.to(torch.int8), s, k, pad


def int8cb(w, hidden_axis, **_):
    q, s, k, pad = int8cb_codes(w, hidden_axis)
    return Coded(lambda: _unblocks(q.float() * pow2(-k)[..., None] * s[:, None, None], pad, hidden_axis))


MSE_STEPS = torch.arange(0.70, 1.0001, 0.005)                  # scales tried, as fractions of int8c's


def int8m(w, hidden_axis, **_):
    x = w.float() if hidden_axis == 1 else w.float().T
    s0 = divide(x.abs().amax(1).clamp(min=1e-30), 127.0)
    best, err = s0.clone(), torch.full_like(s0, float("inf"))
    for f in MSE_STEPS.tolist():
        s = s0 * f
        e = ((torch.round(x / s[:, None]).clamp(-127, 127) * s[:, None] - x) ** 2).sum(1)
        better = e < err
        best, err = torch.where(better, s, best), torch.where(better, e, err)
    q = torch.round(x / best[:, None]).clamp(-127, 127)

    def widen():
        y = q * best[:, None]
        return y if hidden_axis == 1 else y.T
    return Coded(widen)


def f16k(w):
    """f16 times a power of two per matrix, as the cells' attention matrices (ref/model.py _fuse)."""
    x = w.float()
    e = 15 - int(torch.floor(torch.log2(x.abs().max().cpu())))
    return (x * 2.0 ** e).to(F16).float() * 2.0 ** -e


def keep16(f):
    def g(w, hidden_axis, always=False, **kw):
        return Coded(lambda: f16k(w)) if always else f(w, hidden_axis, **kw)
    return g


QUANT = dict(none=None, int8c=int8c, int8a=int8a, bfp8=bfp8, bfp8f=lazy(bfp8f), e4m3=lazy(e4m3), e4m3b=lazy(e4m3b), int8cb=int8cb, int8m=int8m)
QUANT.update({k + "16": keep16(QUANT[k]) for k in ("int8c", "int8cb", "int8m", "bfp8")})


def f16(x): return x.to(F16).float()


def engine_silu(g, u, p):
    """Placeholder for the mid PE's arithmetic (docs/design.md section 5): f32 silu, f16 factors, f16 product."""
    s = f16(torch.nn.functional.silu(g))
    return f16(f16(s * f16(u)) * f16(p))
