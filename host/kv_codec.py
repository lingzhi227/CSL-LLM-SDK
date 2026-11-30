"""The device's FP8 KV cache codec in torch, for the CPU reference (host/ref_device.py --kv fp8).

Same rule as ref/kv_pages.py (KV format 'fp8', the numpy model of csl/attn/cache_kv.csl), bit for bit
(tests/check_kv_codec.py). Per (position, KV head, cache column c), over the 32 head dims COL_DIMS[c]:

    E      = the smallest exponent in [EMIN, EMAX] with absmax <= 448 * 2^E (EMIN for an all-zero slice)
    codes  = E4M3FN(x * 2^-E)   round to nearest even, subnormals, signed zero, saturating at +-448
                                (only reachable when E = EMAX)
    stored = code * 2^E         exact in bf16; this is what attention reads

The scale byte is E8M0 (E + 127). COL_DIMS is the attention band's slice layout (gen/attn_band.slice_dims):
cache column c holds the dims of band slice c, which is how the pool is wired into the region
(gen/region_attn.py builds KVPool(col_dims={c: slice_dims(c)}), and ref/attn.py wires the core the same
way). Slices 0 and 1 interleave (dims 0-15 + 32-47, 16-31 + 48-63) so that each RoPE pair (i, i + 32) of
the 64 rotary dims stays on one PE; slices 2-7 are dims 32c .. 32c + 31.

Only K and V of the 16 full-attention layers go through the codec; the queries and the GDN state do not.
"""
import torch

from gen.attn_band import NG, slice_dims
from gen.kv_pool import EMAX, EMIN, HD

E4M3_MAX = 448.0
COL_DIMS = {c: list(slice_dims(c)) for c in range(NG)}
_PERM = torch.tensor([d for c in range(NG) for d in COL_DIMS[c]])     # column-major order of the head dims
_INV = torch.argsort(_PERM)
assert sorted(_PERM.tolist()) == list(range(HD)), "COL_DIMS must partition the head dims"


def _pow2(e):
    """2^e as f32, exact, from its bits (e: integer tensor with -126 <= e <= 127)."""
    return ((e.to(torch.int32) + 127) << 23).view(torch.float32)


def encode(x):
    """x [..., 256] (bf16 values) -> (codes float8_e4m3fn [..., 256] in head-dim order,
    E int32 [..., NG] per cache column, 2^E f32 [..., 256] per element)."""
    xs = x.float()[..., _PERM].unflatten(-1, (NG, -1))                  # [..., NG, 32]
    a = xs.abs().amax(-1)
    m, ex = torch.frexp(a)                                                # a = m 2^ex, m in [0.5, 1)
    e = (ex - 9 + (m > 0.875).to(ex.dtype)).clamp(EMIN, EMAX)           # 448 = 0.875 * 2^9
    e = torch.where(a == 0, torch.full_like(e, EMIN), e).to(torch.int32)
    y = (xs * _pow2(-e)[..., None]).flatten(-2)[..., _INV]               # exact (power-of-two scaling)
    scale = _pow2(e)[..., None].expand(xs.shape).flatten(-2)[..., _INV]
    return y.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn), e, scale


def stored(x):
    """The cache's values for K or V x [..., 256]: code * 2^E as bf16 (exact)."""
    codes, _, scale = encode(x)
    return (codes.float() * scale).to(torch.bfloat16)
