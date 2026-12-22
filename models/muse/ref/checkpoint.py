"""The official BF16 checkpoint by memory map, as f32 (a comparison only: the wafer runs the GGUF's weights)."""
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

    @staticmethod
    def full(name): return name if name.startswith("lm_head") else P + name

    def raw(self, name) -> np.ndarray:
        """BF16 bits (u16), pages read on use"""
        name = self.full(name)
        f = self.map[name]
        if f not in self._file:
            with open(self.root / f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                hdr = json.loads(h.read(n))
            self._file[f] = (8 + n, hdr, np.memmap(self.root / f, np.uint8, "r"))
        base, hdr, mm = self._file[f]
        t = hdr[name]
        assert t["dtype"] == "BF16", (name, t["dtype"])
        a, b = t["data_offsets"]
        return mm[base + a:base + b].view(np.uint16).reshape(t["shape"])

    def f32(self, name, r0=0, r1=None) -> np.ndarray: return (self.raw(name)[r0:r1].astype(np.uint32) << 16).view(np.float32)
