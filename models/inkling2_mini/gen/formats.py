"""The two expert formats: codes as the checkpoint has them, as a cell holds them (csl/nvfp4.csl, csl/mxfp8.csl), and the f16 tiles the PEs make of them.

A slice is the part of one expert's matrix that a cell works with: A: [output 8][input 16] (gate of 4 channels, up of the same 4), B: [output 16][channel 4]. Slices are dicts of arrays with any leading axes.
"""
import numpy as np

F32, F16, U16, U8 = np.float32, np.float16, np.uint16, np.uint8


def products(tile, xs):
    """csl/lib/products.csl: tile [input][row] f16, xs [input] f16 -> [row] f32, one rounding per addition. Leading axes of both broadcast."""
    tile, xs = np.asarray(tile, F32), np.asarray(xs, F32)
    out = np.zeros(np.broadcast_shapes(tile.shape[:-2], xs.shape[:-1]) + tile.shape[-1:], F32)
    for i in range(tile.shape[-2]): out = out + tile[..., i, :] * xs[..., i, None]
    return out


def products16(tile, xs):
    """the same with f16 sums (run16): the product is exact, every addition rounds once, to f16"""
    tile, xs = np.asarray(tile, np.float64), np.asarray(xs, np.float64)
    out = np.zeros(np.broadcast_shapes(tile.shape[:-2], xs.shape[:-1]) + tile.shape[-1:], F16)
    for i in range(tile.shape[-2]): out = (out + tile[..., i, :] * xs[..., i, None]).astype(F16)
    return out


def e4m3_f16(b):
    """an E4M3 byte as f16: the number times 2^-8, exact"""
    b = np.asarray(b, U16)
    return (((b & 0x80) << 8) | ((b & 0x7F) << 7)).astype(U16).view(F16)


class Nvfp4:
    """codes c (4 bit, u8) [.., output][input], scales s (E4M3 byte) [.., output]; the inputs of a slice lie in one block of 16"""
    AS, BS = 36, 24
    A_EXP, B_EXP = 22, 8                                              # the tiles' products are the true ones times 2^-A_EXP (after the scale), 2^-B_EXP

    @staticmethod
    def random(rng, lead, outs, ins):
        return dict(c=rng.integers(0, 16, (*lead, outs, ins)).astype(U8), s=rng.integers(8, 0x7F, (*lead, outs)).astype(U8))

    @staticmethod
    def f16(c):
        """a code as f16: its number times 2^-14"""
        c = np.asarray(c, U16)
        return (((c & 8) << 12) | ((c & 7) << 9)).astype(U16).view(F16)

    @staticmethod
    def pack_a(q):
        c, s = q["c"].astype(U16), q["s"].astype(U16)
        g = c.reshape(*c.shape[:-1], 4, 4)                            # [o][nibble][g]: input 4 nibble + g
        w = g[..., 0, :] << 12 | g[..., 1, :] << 8 | g[..., 2, :] << 4 | g[..., 3, :]                     # [o][g]
        return np.concatenate([np.swapaxes(w, -1, -2).reshape(*c.shape[:-2], 32), s[..., 4:] << 8 | s[..., :4]], -1).astype(U16)

    @staticmethod
    def pack_b(q):
        c, s = q["c"].astype(U16), q["s"].astype(U16)
        return np.concatenate([c[..., 0] << 12 | c[..., 1] << 8 | c[..., 2] << 4 | c[..., 3], s[..., 8:] << 8 | s[..., :8]], -1).astype(U16)

    @staticmethod
    def slices_a(w, W, H):
        """the cells' parts of w13: c [E][2 FF][D], s [E][2 FF][D / 16] -> [E][H][W][o 8][i 16]: gates of the column's channels, then ups"""
        E, R, D = w["c"].shape
        c = w["c"].reshape(E, W, 4, 2, H, 16).transpose(0, 4, 1, 3, 2, 5).reshape(E, H, W, 8, 16)
        return dict(c=c, s=w["s"].reshape(E, W, 4, 2, H).transpose(0, 4, 1, 3, 2).reshape(E, H, W, 8))

    @staticmethod
    def slices_b(w, W, H):
        """of w2: c [E][D][FF], s [E][D][FF / 16] -> [E][H][W][o 16][i 4]"""
        E, D, FF = w["c"].shape
        return dict(c=w["c"].reshape(E, H, 16, W, 4).transpose(0, 1, 3, 2, 4), s=w["s"].repeat(4, -1).reshape(E, H, 16, W).transpose(0, 1, 3, 2))

    @classmethod
    def tile_a(cls, q):
        """[.., e][o][i] slices -> tile [.., i][e][o] f16, scales [.., e][o] f32 (times 2^-8)"""
        return np.moveaxis(cls.f16(q["c"]), -1, -3), e4m3_f16(q["s"]).astype(F32)

    @staticmethod
    def scaled_a(acc, s):
        """csl/nvfp4.csl scale_a: in f16"""
        return (acc * s.astype(F16)).astype(F32)

    @classmethod
    def tile_b(cls, q):
        s = (e4m3_f16(q["s"]) * F16(16384)).astype(F16)
        return (np.moveaxis(cls.f16(q["c"]), -1, -3) * s[..., None, :, :]).astype(F16)


class Mxfp8:
    """codes c (E4M3 byte) [.., output][input], powers of two s (exponent byte, bias 127) [.., output]; the inputs of a slice lie in one block of 32"""
    AS, BS = 66, 36
    A_EXP, B_EXP = -7, -7
    BASE = 112                                                        # exponent byte - BASE = n, 0 .. 15: 2^(n - 15)

    @staticmethod
    def random(rng, lead, outs, ins):
        c = rng.integers(0, 256, (*lead, outs, ins)).astype(U8)
        return dict(c=np.where((c & 0x7F) == 0x7F, 0, c).astype(U8), s=rng.integers(113, 119, (*lead, outs)).astype(U8))

    @staticmethod
    def slices_a(w, W, H):
        """c [E][2 FF][D], s [E][2 FF][D / 32] -> [E][H][W][o 8][i 16]"""
        E, R, D = w["c"].shape
        c = w["c"].reshape(E, W, 4, 2, H, 16).transpose(0, 4, 1, 3, 2, 5).reshape(E, H, W, 8, 16)
        return dict(c=c, s=w["s"].repeat(2, -1)[..., :H].reshape(E, W, 4, 2, H).transpose(0, 4, 1, 3, 2).reshape(E, H, W, 8))

    @staticmethod
    def slices_b(w, W, H):
        """c [E][D][FF], s [E][D][FF / 32] -> [E][H][W][o 16][i 4]"""
        E, D, FF = w["c"].shape
        return dict(c=w["c"].reshape(E, H, 16, W, 4).transpose(0, 1, 3, 2, 4), s=w["s"].repeat(8, -1)[..., :W].reshape(E, H, 16, W).transpose(0, 1, 3, 2))

    @staticmethod
    def _pair(a, b):
        a, b = a.astype(U16), b.astype(U16)
        return ((a & 0x80) << 8 | (a & 0x7F) << 7 | (b & 0x80) << 7 | (b & 0x7F)).astype(U16)

    @classmethod
    def _n(cls, s):
        n = s.astype(int) - cls.BASE
        assert n.min() >= 0 and n.max() <= 15, "an exponent outside 2^-15 .. 2^0"
        return n.astype(U16)

    @classmethod
    def _nib(cls, s):
        n = cls._n(s).reshape(*s.shape[:-1], -1, 4)
        return (n[..., 0] << 12 | n[..., 1] << 8 | n[..., 2] << 4 | n[..., 3]).astype(U16)

    @classmethod
    def pack_a(cls, q):
        c = np.swapaxes(q["c"], -1, -2)                               # [i 16][o 8]
        return np.concatenate([cls._pair(c[..., :8, :], c[..., 8:, :]).reshape(*c.shape[:-2], 64), cls._nib(q["s"])], -1)

    @classmethod
    def pack_b(cls, q):
        c = np.swapaxes(q["c"], -1, -2)                               # [c 4][o 16]
        return np.concatenate([cls._pair(c[..., :2, :], c[..., 2:, :]).reshape(*c.shape[:-2], 32), cls._nib(q["s"])], -1)

    @classmethod
    def tile_a(cls, q):
        return np.moveaxis(e4m3_f16(q["c"]), -1, -3), np.ldexp(F32(1), cls._n(q["s"]).astype(int))

    @staticmethod
    def scaled_a(acc, s):
        """csl/mxfp8.csl scale_a: in the f32's exponent"""
        return acc.astype(F32) * s

    @classmethod
    def tile_b(cls, q): return (np.moveaxis(e4m3_f16(q["c"]), -1, -3) * np.ldexp(F16(1), cls._n(q["s"]).astype(int))[..., None, :, :]).astype(F16)
