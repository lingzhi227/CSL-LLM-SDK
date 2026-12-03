"""Read-only access to the original safetensors shards of GPT-OSS-20B, and the MXFP4 format.

numpy only (the SDK's python has no torch). BF16 tensors are returned as uint16 bit patterns.

MXFP4 expert weights (`*_blocks`, `*_scales`): for expert e, output row i and block b of 32 consecutive inputs,
blocks[e, i, b] holds 16 bytes of 4-bit codes (low nibble first) and scales[e, i, b] one E8M0 exponent byte:

    weight[e, i, 32 b + k] = E2M1(code_k) * 2^(scale - 127)
"""
import json
import struct
from pathlib import Path

import numpy as np

# E2M1: sign | 2-bit exponent | 1-bit mantissa
FP4 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.], dtype=np.float32)


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self._headers = {}

    def _header(self, shard):
        if shard not in self._headers:
            with (self.root / shard).open("rb") as f:
                n, = struct.unpack("<Q", f.read(8))
                self._headers[shard] = (8 + n, json.loads(f.read(n)))
        return self._headers[shard]

    def tensor(self, name) -> np.ndarray:
        """Memory-mapped tensor: uint16 bits for BF16, uint8 for U8."""
        shard = self.index[name]
        base, header = self._header(shard)
        spec = header[name]
        dtype = {"U8": np.dtype("u1"), "BF16": np.dtype("<u2")}[spec["dtype"]]
        a, b = spec["data_offsets"]
        assert b - a == int(np.prod(spec["shape"])) * dtype.itemsize, name
        return np.memmap(self.root / shard, mode="r", dtype=dtype, offset=base + a, shape=tuple(spec["shape"]))


def bf16_to_f32(bits) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def f32_to_bf16(x) -> np.ndarray:
    """Round to nearest even; returns uint16 bits."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def unpack_codes(blocks) -> np.ndarray:
    """[..., 16] bytes -> [..., 32] 4-bit codes."""
    blocks = np.asarray(blocks)
    out = np.empty((*blocks.shape[:-1], 32), dtype=np.uint8)
    out[..., 0::2] = blocks & 15
    out[..., 1::2] = blocks >> 4
    return out


def decode_mxfp4(blocks, scales) -> np.ndarray:
    """f32 weights, last axis = 32 values per block. Exact (every value also fits BF16 exactly)."""
    return np.ldexp(FP4[unpack_codes(blocks)], np.asarray(scales).astype(np.int32)[..., None] - 127)


def expert_matrix(ck: Checkpoint, layer: int, which: str, expert: int) -> np.ndarray:
    """which = 'gate_up_proj' (5760 x 2880, rows interleaved gate, up) or 'down_proj' (2880 x 2880); f32."""
    p = f"model.layers.{layer}.mlp.experts.{which}"
    w = decode_mxfp4(ck.tensor(p + "_blocks")[expert], ck.tensor(p + "_scales")[expert])
    return w.reshape(w.shape[0], -1)
