"""Small random layers in the checkpoint's formats, with values in the ranges real ones have: the region's tests need no weights."""
import numpy as np

from ..gen.pack import Attention, Experts, Gate, Scales
from ..gen.region import RegionPlan

F32 = np.float32


def bf16(x): return (np.asarray(x, F32).view(np.uint32) & 0xFFFF0000).view(F32)


def gate(rng, D, R): return Gate(bf16(rng.normal(0, .3 / np.sqrt(R), (R, 2 * D))), bf16(rng.normal(0, .5, (D, R))), bf16(rng.normal(0, .5, (D, R))))


def experts(rng, plan: RegionPlan, n):
    D, FF = plan.D, 4 * plan.W
    assert plan.fmt == 4
    w13 = dict(c=rng.integers(0, 16, (n, 2 * FF, D)).astype(np.uint8), s=rng.integers(0x20, 0x60, (n, 2 * FF, D // 16)).astype(np.uint8))
    w2 = dict(c=rng.integers(0, 16, (n, D, FF)).astype(np.uint8), s=rng.integers(0x20, 0x60, (n, D, (FF + 15) // 16)).astype(np.uint8))
    f = lambda t: (rng.uniform(.5, 2, n) * t).astype(F32)
    return Experts(4, w13, w2, f(.01 / np.sqrt(D)), f(.005 / np.sqrt(FF)), bf16(rng.normal(0, 1.5 / np.sqrt(D), (128, D))), rng.normal(0, .02, 128).astype(F32), bf16(rng.normal(1, .2, D)),
                   rng.normal(0, 1 / np.sqrt(D), D).astype(F32) * 6, bf16(rng.normal(0, .3, (D, 4))), rng.normal(0, 6 / np.sqrt(D), D).astype(F32), gate(rng, D, plan.rank_count()))


def attention(rng, plan: RegionPlan, full=False):
    D, KVH = plan.D, plan.W // 36
    m = lambda n, s=1.0: bf16(rng.normal(0, s / np.sqrt(D), (n, D)))
    q = rng.normal(0, 6 / np.sqrt(D), (3 if full else 1, D)).astype(F32)
    norm = bf16(rng.normal(1, .2, (3 if full else 1, D)))
    three = lambda a: a if full else np.repeat(a, 3, 0)
    return Attention(m(384 * KVH), m(128 * KVH), m(128 * KVH), m(384 * KVH), bf16(rng.normal(0, 1 / np.sqrt(384 * KVH), (D, 384 * KVH))), m(48 * KVH), m(3 * KVH), three(norm), three(q), bf16(rng.normal(0, .3, (D, 4))), full,
                     m(4 * KVH, .3), m(4 * KVH, .3), bf16(rng.normal(0, .3, (4, 128 * KVH) if full else (128 * KVH, 4))), bf16(rng.normal(0, .3, (4, 128 * KVH) if full else (128 * KVH, 4))), bf16(rng.normal(0, .3, (16, 1024))),
                     rng.normal(0, 6 / np.sqrt(D), (3, D)).astype(F32), tuple(gate(rng, D, plan.rank_count()) for _ in range(3)))


def make(plan: RegionPlan, seed=3):
    """blocks, scales"""
    rng = np.random.default_rng(seed)
    full = iter(plan.full or (False,) * plan.LA)
    blocks = [experts(rng, plan, plan.experts) if b == "m" else attention(rng, plan, next(full)) for b in plan.blocks]
    return blocks, [Scales(att=16., o=16., down=16., fg=2., router=16., exp_act=64.) for _ in blocks]


def bundle(plan, rng, J, pass_, pos):
    """states of a visit: J finished ones, the sum, in a later pass the messages; slots 3 and 4 raw or not as at the loop's start"""
    D = plan.D
    S = np.zeros((6, D), F32)
    rms = lambda x: (x / np.sqrt((x ** 2).mean() + 1e-6)).astype(F32)
    for j in range(J): S[j] = rms(rng.normal(0, 1, D))
    if pass_: S[3], S[4] = rms(rng.normal(0, 1, D)), rms(rng.normal(0, 1, D))
    S[5] = rng.normal(0, 2, D).astype(F32)
    G = np.zeros((6, 8), F32)
    G[:, :6] = S @ S.T
    return S, G, pos | pass_ << 20 | 1 << 22
