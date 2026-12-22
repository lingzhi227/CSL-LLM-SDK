"""Read-only access to the original safetensors shards (BF16). numpy only: the SDK's python has no torch."""
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self._headers, self._maps, self._read, self._room = {}, {}, {}, None

    def _header(self, shard):
        if shard not in self._headers:
            with (self.root / shard).open("rb") as f:
                n, = struct.unpack("<Q", f.read(8))
                self._headers[shard] = (8 + n, json.loads(f.read(n)))
        return self._headers[shard]

    def _place(self, name):
        """(file, first byte, bytes, shape)"""
        shard = self.index[name]
        base, header = self._header(shard)
        spec = header[name]
        assert spec["dtype"] == "BF16", (name, spec["dtype"])
        a, b = spec["data_offsets"]
        assert b - a == 2 * int(np.prod(spec["shape"])), name
        return shard, base + a, b - a, spec["shape"]

    def read(self, prefix, threads):
        """Copy the tensors whose names start with prefix into memory, several at once: from a network share that is 2 to 3 times as fast as touching mapped
        pages. tensor() then hands each of them out once. They lie in one piece of memory that the next read() uses again."""
        def one(x):
            name, (shard, at, n, shape), to = x
            buf = self._room[to:to + n]
            with (self.root / shard).open("rb", buffering=0) as f:
                f.seek(at)
                got = 0
                while got < n:
                    k = f.readinto(memoryview(buf)[got:])
                    assert k, (name, "file too short")
                    got += k
            self._read[name] = buf.view("<u2").reshape(shape)
        self._read.clear()
        todo, size = [], 0
        for name, place in sorted(((n, self._place(n)) for n in self.index if n.startswith(prefix)), key=lambda x: x[1][:2]):
            todo.append((name, place, size))
            size += -(-place[2] // 64) * 64
        if self._room is None or len(self._room) < size:
            self._room = np.empty(size, dtype=np.uint8)
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(one, todo))

    def tensor(self, name) -> np.ndarray:
        """BF16 bits (uint16), memory-mapped unless read() has them."""
        if name in self._read:
            return self._read.pop(name)
        shard, at, n, shape = self._place(name)
        if shard not in self._maps:                                      # one mapping per file: there are 5,000 tensors, and every mapping holds an open file
            self._maps[shard] = np.memmap(self.root / shard, mode="r", dtype=np.uint8)
        return self._maps[shard][at:at + n].view("<u2").reshape(shape)

    def f32(self, name, rows=slice(None), cols=slice(None)) -> np.ndarray:
        t = self.tensor(name)
        return bf16_to_f32(t[rows] if t.ndim == 1 else t[rows, cols])


def bf16_to_f32(bits) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def f32_to_bf16(x) -> np.ndarray:
    """Round to nearest even; returns uint16 bits."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> 16) & 1)) >> 16).astype(np.uint16)
