"""The checkpoint as it is on disk (safetensors, memory-mapped), by its own tensor names. numpy only.

Expert matrices, w13 (gate and up, interleaved rows: gate of channel c is row 2 c) and w2 (down):
  layers 0 .. 19   NVFP4: 4-bit E2M1 codes, the even element in the low nibble; one E4M3 scale per 16 inputs of a row; one f32 factor per expert, amax / denominator
  layers 20 .. 23  MXFP8: E4M3 codes; one power of two per 32 inputs of a row
Everything else is BF16, but the mixing queries and the router's biases (F32)."""
import copy
import json
import struct
from pathlib import Path

import numpy as np

P = "model.llm."
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_table():
    """value of every E4M3FN code"""
    c = np.arange(256); s = np.where(c & 0x80, -1., 1.); e = (c >> 3) & 15; m = c & 7
    v = np.where(e == 0, m / 8 * 2. ** -6, (1 + m / 8) * 2. ** (e - 7.))
    v[(c & 0x7F) == 0x7F] = np.nan
    return (s * v).astype(np.float32)


E4M3 = e4m3_table()


class Checkpoint:
    def __init__(self, root, file="model-00001-of-00001.safetensors", prefix=P):
        path = Path(root) / file
        with open(path, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            self.hdr = json.loads(h.read(n))
        self.hdr.pop("__metadata__", None)
        self.base, self.mm, self.p = 8 + n, np.memmap(path, np.uint8, "r"), prefix

    def part(self, prefix):
        """the same file, tensors of another prefix"""
        c = copy.copy(self); c.p = prefix
        return c

    def has(self, name): return self.p + name in self.hdr

    def raw(self, name) -> np.ndarray:
        """the stored words: BF16 as u16, E4M3 and packed codes as u8, F32 as f32"""
        t = self.hdr[self.p + name]
        a, b = t["data_offsets"]
        return self.mm[self.base + a:self.base + b].view({"BF16": np.uint16, "F8_E4M3": np.uint8, "U8": np.uint8, "F32": np.float32}[t["dtype"]]).reshape(t["shape"])

    def f32(self, name) -> np.ndarray:
        x = self.raw(name)
        return (x.astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else np.array(x, np.float32)

    # ---- experts ----
    def is_nvfp4(self, l): return self.has(f"layers.{l}.mlp.experts.w2_weight_amax")

    def expert(self, l, e, which) -> np.ndarray:
        """w13 (2 FF, D) or w2 (D, FF) of one expert: exact values in f32 (a code has 2 significant bits, a scale 4; the product with the expert's factor is rounded once)"""
        n = f"layers.{l}.mlp.experts.{which}_weight"
        w, s = self.raw(n)[e], self.raw(n + "_scale")[e]
        if not self.is_nvfp4(l):
            return (E4M3[w].reshape(*s.shape, 32) * np.exp2(s.astype(np.float32) - 127)[..., None]).reshape(w.shape)
        v = np.stack((E2M1[w & 15], E2M1[w >> 4]), -1).reshape(*s.shape, 16) * E4M3[s][..., None]
        return (v * np.float32(self.raw(n + "_amax")[e] / self.raw(n + "_outer_scale_denominator")[0])).reshape(w.shape[0], -1)

    def product(self, l, e, which, x, bf16=False) -> np.ndarray:
        """x [n][columns] f32 times one expert's matrix, in C from the codes: [n][rows] f32. bf16: with the weights rounded to BF16"""
        k, n = _kernel(), f"layers.{l}.mlp.experts.{which}_weight"
        w, s = self.raw(n)[e], self.raw(n + "_scale")[e]
        x = np.ascontiguousarray(x, np.float32)
        rows, cols = w.shape[0], x.shape[1]
        out = np.empty((x.shape[0], rows), np.float32)
        p = lambda a: a.ctypes.data
        if self.is_nvfp4(l): k.nvfp4(rows, cols, p(w), p(s), float(np.float32(self.raw(n + "_amax")[e] / self.raw(n + "_outer_scale_denominator")[0])), p(x), len(x), p(out), int(bf16))
        else: k.mxfp8(rows, cols, p(w), p(s), p(x), len(x), p(out))
        return out


    def products(self, l, which, jobs, bf16=False):
        """[(expert, x)] -> the products, one thread per expert (a product's own threads would have to meet every few milliseconds, which a machine with other work does not allow)"""
        return _workers().map(lambda j: self.product(l, j[0], which, j[1], bf16), jobs, 1) if len(jobs) > 1 else [self.product(l, e, which, x, bf16) for e, x in jobs]


_lib = _pool = None


def _workers():
    global _pool
    if _pool is None:
        import os
        from multiprocessing.pool import ThreadPool
        k = _kernel()
        _pool = ThreadPool(int(os.environ.get("OMP_NUM_THREADS", 8)), lambda: k.threads(1))
    return _pool


def library(name, flags=("-ffast-math", "-fno-finite-math-only")):
    """name.c beside this file as a library, built on first use (one per machine and source)"""
    import ctypes, hashlib, os, platform, subprocess
    src = Path(__file__).with_name(name + ".c")
    so = Path.home() / ".cache" / f"inkling-{name}-{platform.node()}-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"
    if not so.exists():
        so.parent.mkdir(exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}")
        omp = ["-fopenmp"] if platform.system() != "Darwin" else []                  # (Apple's compiler has no OpenMP: one thread, for tests)
        subprocess.run(["gcc", "-O3", "-march=native", *flags, *omp, "-shared", "-fPIC", "-o", str(tmp), str(src), "-lm"], check=True)
        tmp.rename(so)
    return ctypes.CDLL(str(so))


def _kernel():
    global _lib
    if _lib: return _lib
    import ctypes
    k = library("expkern")
    V, L = ctypes.c_void_p, ctypes.c_long
    k.nvfp4.argtypes = [L, L, V, V, ctypes.c_float, V, L, V, ctypes.c_int]
    k.mxfp8.argtypes = [L, L, V, V, V, L, V]
    k.init()
    _lib = k
    return k
