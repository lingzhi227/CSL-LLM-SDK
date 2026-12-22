"""Access to the checkpoint (BF16, memory-mapped) and to its exact 4-bit form (tools/convert.py). torch is needed for Checkpoint.tensor and Q4.product only."""
import json
import struct
from pathlib import Path

import numpy as np

P = "model.language_model."


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self._file = {}

    def has(self, name): return P + name in self.map

    def raw(self, name) -> np.ndarray:
        """BF16 bits (u16), pages read on use"""
        f = self.map[P + name]
        if f not in self._file:
            with open(self.root / f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                hdr = json.loads(h.read(n))
            self._file[f] = (8 + n, hdr, np.memmap(self.root / f, np.uint8, "r"))
        base, hdr, mm = self._file[f]
        t = hdr[P + name]
        assert t["dtype"] == "BF16", (name, t["dtype"])
        a, b = t["data_offsets"]
        return mm[base + a:base + b].view(np.uint16).reshape(t["shape"])

    def f32(self, name) -> np.ndarray: return (self.raw(name).astype(np.uint32) << 16).view(np.float32)

    def tensor(self, name):
        """BF16 torch tensor"""
        import warnings
        import torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                 # a read-only map: never written
            return torch.from_numpy(self.raw(name).view(np.int16)).view(torch.bfloat16)


MODES = dict(golden=0, official=0, grid=1, engine=2, engine_b=3)        # how a weight is rounded (q4kern.c)


def _kernel():
    """q4kern.so, built next to the source on first use (one per machine)"""
    import ctypes, hashlib, os, subprocess
    src = Path(__file__).with_name("q4kern.c")
    so = Path.home() / ".cache" / f"gemma4-q4kern-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"
    if not so.exists():
        so.parent.mkdir(exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}")
        subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", str(tmp), str(src)], check=True)
        tmp.rename(so)
    lib = ctypes.CDLL(str(so))
    P, L, I = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
    lib.q4_product.argtypes = [L, L, P, P, P, L, P, I]
    lib.q4_weight.argtypes = [L, L, P, P, P, I]
    return lib


class Q4:
    """Codes and steps of the quantized tensors: weight = round(code * step), rounded as `mode` says."""

    def __init__(self, root):
        self.root = Path(root)
        self._lib = None
        self._m = {}

    @property
    def lib(self):
        if self._lib is None: self._lib = _kernel()
        return self._lib

    def _open(self, name, r0, r1):
        if name not in self._m:
            self._m[name] = (np.load(self.root / f"{name}.codes.npy", mmap_mode="r"), np.load(self.root / f"{name}.step.npy", mmap_mode="r"))
        c, s = self._m[name]
        return c[r0:r1], s[r0:r1]

    def codes(self, name, r0=0, r1=None):
        """i8 integers [rows, inputs]"""
        c = self._open(name, r0, r1)[0]
        out = np.empty((c.shape[0], c.shape[1] * 2), np.int8)
        out[:, 0::2], out[:, 1::2] = ((c & 15) ^ 8).astype(np.int8) - 8, ((c >> 4) ^ 8).astype(np.int8) - 8
        return out

    def step(self, name, r0=0, r1=None): return np.array(self._open(name, r0, r1)[1])

    def weight(self, name, mode, r0=0, r1=None):
        c, s = self._open(name, r0, r1)
        w = np.empty((c.shape[0], c.shape[1] * 2), np.float32)
        self.lib.q4_weight(*w.shape, c.ctypes.data, s.ctypes.data, w.ctypes.data, MODES[mode])
        return w

    def product(self, name, x, mode, r0=0, r1=None):
        """x [T, inputs] (torch) -> [T, rows], f32 sums"""
        import torch
        c, s = self._open(name, r0, r1)
        x = np.ascontiguousarray(x.numpy(), np.float32)
        assert x.shape[1] == 2 * c.shape[1], (name, x.shape, c.shape)
        y = np.empty((x.shape[0], c.shape[0]), np.float32)
        self.lib.q4_product(c.shape[0], x.shape[1], c.ctypes.data, s.ctypes.data, x.ctypes.data, x.shape[0], y.ctypes.data, MODES[mode])
        return torch.from_numpy(y)


class Q4Gpu(Q4):
    """Products on a GPU: the weights are unpacked there and multiplied in f32. golden: rounded to BF16, as in the checkpoint; grid: code * step.
    A GPU works behind the program: without waiting for every product the temporaries of a layer's 128 experts (20 GB) exist at once. So at most `most` weights at a time, then wait and free."""

    def __init__(self, root, dev, most=1 << 25): super().__init__(root); self.dev, self.most = dev, most

    def unpack(self, name, mode, r0=0, r1=None):
        import torch
        c, s = (torch.from_numpy(np.array(v)).to(self.dev) for v in self._open(name, r0, r1))
        v = torch.stack((c & 15, c >> 4), -1).reshape(c.shape[0], -1, 32).to(torch.int8)
        w = ((v ^ 8) - 8).float().mul_(s.float()[..., None])
        if mode == "golden":
            u = w.view(torch.int32)
            u += 0x7FFF + ((u >> 16) & 1)
            u &= -0x10000
        return w.reshape(c.shape[0], -1)

    def weight(self, name, mode, r0=0, r1=None): return self.unpack(name, mode, r0, r1).cpu().numpy()

    def product(self, name, x, mode, r0=0, r1=None):
        import torch
        rows, cols = self._open(name, 0, None)[0].shape
        r1, n, out = rows if r1 is None else r1, max(1, self.most // (2 * cols)), []
        for a in range(r0, r1, n):
            out.append(x @ self.unpack(name, mode, a, min(a + n, r1)).T)
            (torch.mps if self.dev == "mps" else torch.cuda).synchronize()
        return out[0] if len(out) == 1 else torch.cat(out, -1)
