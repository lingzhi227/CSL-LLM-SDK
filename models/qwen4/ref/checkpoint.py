"""Read-only access to the safetensors files of the checkpoint (BF16, and the official FP8 release), memory-mapped."""
import json
import struct
from pathlib import Path

import numpy as np

P = "model.language_model."
TYPES = {"BF16": np.uint16, "F8_E4M3": np.uint8, "F32": np.float32, "I64": np.int64}


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self._file = {}

    def _name(self, name): return name if name in self.map else P + name

    def raw(self, name) -> np.ndarray:
        """the stored bits"""
        name = self._name(name)
        f = self.map[name]
        if f not in self._file:
            with open(self.root / f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                hdr = json.loads(h.read(n))
            self._file[f] = (8 + n, hdr, np.memmap(self.root / f, np.uint8, "r"))
        base, hdr, mm = self._file[f]
        t = hdr[name]
        a, b = t["data_offsets"]
        return mm[base + a:base + b].view(TYPES[t["dtype"]]).reshape(t["shape"])

    def f32(self, name, rows=None) -> np.ndarray:
        """BF16 tensor (or its rows) as f32"""
        r = self.raw(name)
        assert r.dtype == np.uint16, name
        if rows is not None: r = r[rows]
        return (r.astype(np.uint32) << 16).view(np.float32)


def e4m3_table() -> np.ndarray:
    """f32 value of each of the 256 E4M3FN codes"""
    c = np.arange(256)
    s, e, m = c >> 7, (c >> 3) & 15, c & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    v = np.where((c & 127) == 127, np.nan, v)
    return np.where(s == 1, -v, v).astype(np.float32)
