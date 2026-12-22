"""Layers of any shape for the simulator: random codes, steps and norms with the ranges of the real file. Nothing is read from a checkpoint."""
import numpy as np

from models.muse.gen.pack import Layer, Mat

F32 = np.float32


def random_mat(rng, outs, ins, bits) -> Mat:
    blk = 16 if bits == 6 else 32
    c = np.clip(np.rint(rng.normal(0, 2 ** (bits - 1) / 2.8, (outs, ins))), -2 ** (bits - 1), 2 ** (bits - 1) - 1).astype(np.int8)
    S = np.exp2(rng.uniform(-11, -7.5, (outs, ins // blk))).astype(F32)
    if bits == 6: return Mat(bits, c, S * np.where(rng.random(S.shape) < .5, -1, 1).astype(F32), None)
    return Mat(bits, c, S, (S * rng.normal(0, 1.0, S.shape)).astype(F32))


def random_layers(shape, n, seed=1):
    rng = np.random.default_rng(seed)
    D, F, hd = 32 * shape.H, 32 * shape.W, 16 * shape.ns
    nq, nk = shape.groups * shape.nh * hd, shape.groups * hd
    out = []
    for l in range(n):
        b = lambda: int(rng.integers(4, 7))
        norm = lambda: np.exp(rng.normal(0.3, 0.5, D)).astype(F32)
        out.append(Layer(l % 4 == 3, random_mat(rng, F, D, b()), random_mat(rng, F, D, b()), random_mat(rng, D, F, b()), random_mat(rng, nq, D, b()), random_mat(rng, nq, D, b()),
                         random_mat(rng, nk, D, 6), random_mat(rng, nk, D, 6), random_mat(rng, D, nq, b()), norm(), norm(), norm(), norm()))
    return out
