"""GGUF files by memory map: header, exact Q4_K / Q5_K / Q6_K to f32, raw integers, products. `python -m models.muse.ref.gguf FILE` lists the tensors.

Axis order. GGUF writes dimension 0 first and it is the contiguous one. A matrix `blk.l.ffn_up.weight (6656, 19968)` is 19,968 rows (outputs) of 6,656 inputs; here it is
[rows, inputs] = [outputs, inputs], the same as the checkpoint's nn.Linear weight. A super-block is 256 consecutive INPUTS of ONE output, a block 32 (Q6_K: 16) consecutive inputs.
The embedding is [tokens, 6656]: its blocks run along the hidden size of one token. The head is [tokens, 6656] too: 6,656 inputs per output token.

Values (`codes` returns all of these as integers):
    Q4_K, Q5_K   w = (d ls) code - (dmin lm)      code 0..15 / 0..31, ls and lm 0..63 per 32 inputs, d and dmin f16 per 256 inputs
    Q6_K         w = (d ls) (code - 32)           code 0..63, ls -128..127 per 16 inputs, d f16 per 256 inputs
"""
import ctypes
import hashlib
import mmap
import os
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

TYPE = {0: "F32", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
BYTES = {0: 1024, 12: 144, 13: 176, 14: 210}                          # per 256 values
BLOCK = {12: 32, 13: 32, 14: 16}                                      # inputs per (ls, lm)
_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def kernel():
    """qkern.so, built from the source next to this file on first use (one per machine)"""
    src = Path(__file__).with_name("qkern.c")
    so = Path.home() / ".cache" / f"muse-qkern-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"
    if not so.exists():
        so.parent.mkdir(exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}")
        subprocess.run(["gcc", "-O3", "-march=native", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mfma", "-mf16c", "-fopenmp", "-shared", "-fPIC", "-o", str(tmp), str(src)], check=True)
        tmp.rename(so)
    lib = ctypes.CDLL(str(so))
    P, L, I = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
    lib.qk_dequant.argtypes = [I, L, L, P, P]
    lib.qk_product.argtypes = [I, L, L, P, P, L, P]
    lib.qk_codes.argtypes = [I, L, L, P, P, P, P, P, P]
    return lib


@dataclass
class Codes:
    """Raw integers of some rows of a tensor. `blocks` = inputs per (ls, lm) pair."""
    type: str
    blocks: int
    code: np.ndarray                    # u8 [rows, inputs]
    ls: np.ndarray                      # i8 [rows, inputs / blocks]
    lm: Optional[np.ndarray]            # i8 [rows, inputs / blocks], None for Q6_K
    d: np.ndarray                       # f16 [rows, inputs / 256]
    dmin: Optional[np.ndarray]          # f16 [rows, inputs / 256], None for Q6_K

    def f32(self):
        """the values again, by ggml's formulas in numpy: the test of both"""
        n = self.blocks
        per = 256 // n
        s = np.repeat(self.d.astype(np.float32), per, 1) * self.ls.astype(np.float32)
        if self.lm is None: return np.repeat(s, n, 1) * (self.code.astype(np.float32) - np.float32(32))
        m = np.repeat(self.dmin.astype(np.float32), per, 1) * self.lm.astype(np.float32)
        return np.repeat(s, n, 1) * self.code.astype(np.float32) - np.repeat(m, n, 1)


class GGUF:
    _lib = None

    @property
    def lib(self):
        """the C kernel, built when it is first needed (it needs AVX-512; reading a file does not)"""
        if GGUF._lib is None: GGUF._lib = kernel()
        return GGUF._lib

    def __init__(self, path):
        self.path = Path(path)
        with open(path, "rb") as f: self.mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        b, p = self.mm, 4
        assert b[:4] == b"GGUF", path
        _, nt, nk = struct.unpack_from("<IQQ", b, p)
        p += 20

        def text():
            nonlocal p
            n = struct.unpack_from("<Q", b, p)[0]
            s = b[p + 8:p + 8 + n]
            p += 8 + n
            return s.decode("utf8", "replace")

        def value(t):
            nonlocal p
            if t == 8: return text()
            if t == 9:
                et, n = struct.unpack_from("<IQ", b, p)
                p += 12
                if et == 8: return [text() for _ in range(n)]
                v = list(struct.unpack_from(f"<{n}{_FMT[et]}", b, p))
                p += n * struct.calcsize(_FMT[et])
                return v
            v = struct.unpack_from("<" + _FMT[t], b, p)[0]
            p += struct.calcsize(_FMT[t])
            return v

        self.meta = {}
        for _ in range(nk):
            k = text()
            t = struct.unpack_from("<I", b, p)[0]
            p += 4
            self.meta[k] = value(t)
        self.tensors = {}                                             # name -> (shape [rows, inputs] or [n], type id, offset)
        for _ in range(nt):
            n = text()
            nd = struct.unpack_from("<I", b, p)[0]
            dims = struct.unpack_from(f"<{nd}Q", b, p + 4)
            t, o = struct.unpack_from("<IQ", b, p + 4 + 8 * nd)
            p += 4 + 8 * nd + 12
            assert t in TYPE, (n, t)
            self.tensors[n] = (tuple(reversed(dims)), t, o)
        align = self.meta.get("general.alignment", 32)
        self.base = (p + align - 1) // align * align
        self.bytes = np.frombuffer(self.mm, np.uint8)

    def shape(self, name) -> Tuple[int, ...]: return self.tensors[name][0]
    def type(self, name) -> str: return TYPE[self.tensors[name][1]]

    def vector(self, name) -> np.ndarray:
        """an F32 tensor (norm weights)"""
        shape, t, o = self.tensors[name]
        assert t == 0, (name, TYPE[t])
        return self.bytes[self.base + o:self.base + o + 4 * int(np.prod(shape))].view(np.float32).reshape(shape)

    def raw(self, name, r0=0, r1=None):
        """bytes of rows r0..r1: (array, rows, inputs, type id)"""
        (rows, cols), t, o = self.tensors[name]
        assert cols % 256 == 0, name
        r1 = rows if r1 is None else r1
        n = cols // 256 * BYTES[t]
        return self.bytes[self.base + o + r0 * n:self.base + o + r1 * n], r1 - r0, cols, t

    def f32(self, name, r0=0, r1=None) -> np.ndarray:
        """dequantised [rows, inputs]"""
        a, rows, cols, t = self.raw(name, r0, r1)
        w = np.empty((rows, cols), np.float32)
        self.lib.qk_dequant(t, rows, cols, a.ctypes.data, w.ctypes.data)
        return w

    def codes(self, name, r0=0, r1=None) -> Codes:
        a, rows, cols, t = self.raw(name, r0, r1)
        n = BLOCK[t]
        code, ls, lm = np.empty((rows, cols), np.uint8), np.empty((rows, cols // n), np.int8), np.empty((rows, cols // n), np.int8)
        d, dmin = np.empty((rows, cols // 256), np.float16), np.empty((rows, cols // 256), np.float16)
        self.lib.qk_codes(t, rows, cols, a.ctypes.data, code.ctypes.data, ls.ctypes.data, lm.ctypes.data, d.ctypes.data, dmin.ctypes.data)
        return Codes(TYPE[t], n, code, ls, None if t == 14 else lm, d, None if t == 14 else dmin)

    def product(self, name, x, r0=0, r1=None) -> np.ndarray:
        """x [T, inputs] f32 -> [T, rows], f32 sums"""
        a, rows, cols, t = self.raw(name, r0, r1)
        x = np.ascontiguousarray(x, np.float32)
        assert x.shape[1] == cols, (name, x.shape, cols)
        T = x.shape[0]
        y = np.empty((T, rows), np.float32)
        assert rows % 64 == 0, (name, rows)
        self.lib.qk_product(t, rows, cols, a.ctypes.data, x.ctypes.data, T, y.ctypes.data)
        return y


def rope_pairs(rows, heads):
    """Where the GGUF's rows of q and k come from: row i of the GGUF is row rope_pairs(...)[i] of the official matrix.

    The official code rotates entries (i, i + 64) of a head's 128, llama.cpp (2 i, 2 i + 1), so the converter interleaved the two halves of every head of attn_q and attn_k
    (global layers too, where nothing is rotated). attn_v, attn_gate and attn_output keep the official order.
    """
    d = rows // heads
    return (np.arange(heads)[:, None, None] * d + np.arange(d // 2)[:, None] + np.array([0, d // 2])).reshape(-1)


# GGUF name -> name in the BF16 checkpoint (model.language_model. in front, except lm_head)
LAYER = {"attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_gate": "self_attn.gate_proj",
         "attn_output": "self_attn.o_proj", "post_attention_norm": "post_attention_layernorm", "ffn_norm": "pre_feedforward_layernorm", "ffn_gate": "mlp.gate_proj",
         "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj", "post_ffw_norm": "post_feedforward_layernorm"}
TOP = {"token_embd.weight": "embed_tokens.weight", "output_norm.weight": "norm.weight", "output.weight": "lm_head.weight"}
# the drafter's GGUF -> names of modeling_muse_glimmer_assistant.py (its ffn_norm is the assistant's post_attention_layernorm)
DFLASH_LAYER = {"attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_q_norm": "self_attn.q_norm",
                "attn_k_norm": "self_attn.k_norm", "attn_output": "self_attn.o_proj", "ffn_norm": "post_attention_layernorm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
                "ffn_down": "mlp.down_proj"}
DFLASH_TOP = {"fc.weight": "encoder.fc.weight", "enc.output_norm.weight": "encoder.output_norm_enc.weight", "output_norm.weight": "norm.weight"}


def hf_name(name, drafter=False) -> Optional[str]:
    """the official module name; None for the target's attn_q_norm / attn_k_norm, which are constants of the config there"""
    top, layer = (DFLASH_TOP, DFLASH_LAYER) if drafter else (TOP, LAYER)
    if name in top: return top[name]
    _, l, part, _ = name.split(".")
    return f"layers.{l}.{layer[part]}.weight" if part in layer else None


def gguf_names(drafter, layers):
    """official name -> GGUF name"""
    top, layer = (DFLASH_TOP, DFLASH_LAYER) if drafter else (TOP, LAYER)
    d = {v: k for k, v in top.items()}
    for l in range(layers): d.update({f"layers.{l}.{v}.weight": f"blk.{l}.{k}.weight" for k, v in layer.items()})
    return d


if __name__ == "__main__":
    g = GGUF(sys.argv[1])
    for k, v in g.meta.items(): print(f"{k} = {str(v)[:150] if not isinstance(v, list) or len(v) < 100 else f'[{len(v)}]'}")
    for k, (s, t, o) in g.tensors.items(): print(f"{k:36s} {str(s):18s} {TYPE[t]:5s} at {g.base + o}")
