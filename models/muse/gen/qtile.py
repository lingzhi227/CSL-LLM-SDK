"""The packed form of a K-quant tile (csl/qtile.csl) and its numpy twin. Codes are signed here: ggml's code minus 2^(b-1)."""
import numpy as np

F16, F32, F64, U16 = np.float16, np.float32, np.float64, np.uint16
SUM16 = False                              # f16 sums inside a block (csl/qtile.csl). Set by the generator's --sum16 and, from its plan, by the tests and the loader; the packed steps depend on it


def lsb(b): return (6 if SUM16 else 16) - b        # a decoded element is c 2^lsb


def words(n, b, o, nin):
    """(words of codes, of steps and mins) of a tile of n elements of b bits, o outputs, nin inputs"""
    return n * b // 16, o * (1 if b == 6 and nin <= 16 else 2)


def pack_codes(c, b):
    """c [.., inputs, outputs] signed codes -> [.., words] u16"""
    sh, n = c.shape[:-2], c.shape[-2] * c.shape[-1]
    u = (c.reshape(*sh, n).astype(np.int32) & (2 ** b - 1)).astype(np.uint32)
    W = n * b // 16
    run = lambda k: u[..., k * W:(k + 1) * W]
    if b == 4: w = run(0) << 12 | run(1) << 8 | run(2) << 4 | run(3)
    elif b == 5:
        last = u[..., 3 * W:]
        w = run(0) << 11 | run(1) << 6 | run(2) << 1 | np.concatenate([last >> (4 - j) & 1 for j in range(5)], -1)
    else:
        last, h = u[..., 2 * W:], n // 8
        w = run(0) << 10 | run(1) << 4 | np.concatenate([last >> 2, (last[..., :h] & 3) << 2 | (last[..., h:] & 3)], -1)
    return w.astype(U16)


def decoded(c, b):
    """the f16 tile"""
    return (c.astype(F32) * F32(2 ** lsb(b))).astype(F16)


def sums(c, b, s, m, xs, mean):
    """The kernel's sums, operation by operation. c [P.., I, O] codes, s [P.., blocks, O] f16, m [P.., O] f16 (negated; b = 6: unused), xs [P.., I] f16, mean [P..] f16 -> [P.., O] f32"""
    t = decoded(c, b).astype(F32)
    ni = c.shape[-2]

    def products(a, e):
        if SUM16:                          # multiply-add with one rounding
            y = np.zeros((*c.shape[:-2], c.shape[-1]), F16)
            for i in range(a, e): y = (y.astype(F64) + t[..., i, :].astype(F64) * xs[..., i, None].astype(F64)).astype(F16)
            return y.astype(F32)
        y = np.zeros((*c.shape[:-2], c.shape[-1]), F32)
        for i in range(a, e): y = y + t[..., i, :] * xs[..., i, None].astype(F32)
        return y
    s = s.astype(F32)
    if b == 6 and ni > 16:
        y = products(0, 16) * s[..., 0, :]
        return y + products(16, ni) * s[..., 1, :]
    y = products(0, ni) * s[..., 0, :]
    if b < 6: y = y + m.astype(F32) * mean[..., None].astype(F32)
    return y
