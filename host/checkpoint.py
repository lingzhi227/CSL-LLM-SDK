"""Numpy-only reader for the Qwen3.8-27B-FP8 safetensors shards.

ALCF's user nodes (where the engine's host side and the weight packing run) have
numpy but neither torch nor the safetensors module, so the format is read
directly. A safetensors file is

    u64 N (little endian) | N bytes of JSON {name: {dtype, shape, data_offsets}} | data

with `data_offsets` relative to the end of the header. Tensors come back as
read-only memory maps of their raw bits:

    BF16 -> uint16 (bf16 bit patterns; see host.numerics.bf16_to_f32)
    F8_E4M3 -> uint8 (E4M3 codes)
    F32 -> float32
"""
import json
import struct
from pathlib import Path

import numpy as np

RAW = {"BF16": np.uint16, "F8_E4M3": np.uint8, "F32": np.float32, "F16": np.float16}


class Checkpoint:
    def __init__(self, model_dir):
        self.root = Path(model_dir)
        self.entries = {}          # name -> (shard path, byte offset, dtype name, shape)
        self._maps = {}            # shard path -> np.memmap of the whole file (uint8)
        shards = sorted(self.root.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no .safetensors files in {self.root}")
        for shard in shards:
            with shard.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            for name, e in header.items():
                assert name not in self.entries, f"{name} appears in two shards"
                self.entries[name] = (shard, 8 + n + e["data_offsets"][0], e["dtype"], tuple(e["shape"]))

    def names(self, prefix=""):
        return sorted(n for n in self.entries if n.startswith(prefix))

    def info(self, name):
        _, _, dtype, shape = self.entries[name]
        return dtype, shape

    def _bytes(self, shard):
        if shard not in self._maps:
            self._maps[shard] = np.memmap(shard, dtype=np.uint8, mode="r")
        return self._maps[shard]

    def tensor(self, name):
        """The whole tensor (raw bits, read-only memory map)."""
        shard, offset, dtype, shape = self.entries[name]
        raw = RAW[dtype]
        size = int(np.prod(shape, dtype=np.int64)) * np.dtype(raw).itemsize
        return self._bytes(shard)[offset:offset + size].view(raw).reshape(shape)

    def rows(self, name, first, count):
        """Rows [first, first + count) of a 2-D tensor (raw bits, read-only memory map)."""
        shard, offset, dtype, shape = self.entries[name]
        assert len(shape) == 2 and 0 <= first and first + count <= shape[0], (name, shape, first, count)
        raw = RAW[dtype]
        row = shape[1] * np.dtype(raw).itemsize
        start = offset + first * row
        return self._bytes(shard)[start:start + count * row].view(raw).reshape(count, shape[1])
