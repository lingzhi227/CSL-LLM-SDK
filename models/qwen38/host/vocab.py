"""The two vocabulary-sized tables on the host (engine v0): token embedding and the head.

Embedding: one bf16 row of `model.language_model.embed_tokens.weight` per token, sent to the wafer as
bits by the host-driven loop (host/loop.py). The closed token loop keeps the table on the wafer, in the
regions' cells (gen/embed_cells.py, host/embed_pack12.py).

Head: final RMSNorm (`model.language_model.norm`, Qwen3_5RMSNorm: f32 math, scale
1 + w, one bf16 rounding), then the BF16 `lm_head` (248,320 x 5120) as an f32
matrix-vector product with bf16-rounded logits and the first index of the maximum,
like the reference's `torch.argmax` over bf16 logits. The f32 accumulation order
differs from torch's bf16 GEMM, so a logit within one bf16 step of the runner-up can
round the other way; `Head.step` reports the top-2 gap so such near-ties are visible.

`norm_bits` (logits / step): another RMSNorm gain instead of model.norm, so the same head serves the
MTP layer's drafts (lm_head(mtp.norm(y)), ref/mtp_engine.py), as the on-wafer head does (docs/mtp.md).

Two orders (`Head(order=...)`):
  "host"    numpy's: the norm with np.mean, the GEMV as one f32 matrix product (default);
  "engine"  the on-wafer head's (gen/lmhead.py production geometry, ref.lmhead.engine_order): the
            head-row norm order, f16 operands with the weights x 2^WSHIFT, one @fmachs per input
            column per cell, the generated row-reduce tree. Its tokens and logits are the device's bit
            for bit, so emulator runs and the wafer agree on every near-tie. Builds the cells' tiles
            once (2.55 GB, gen.weights.lmhead_tiles); ~4 s per position.
"""
import time

import numpy as np

from host.numerics import bf16_to_f32, f32_to_bf16, round_bf16

EMBED = "model.language_model.embed_tokens.weight"
NORM = "model.language_model.norm.weight"
LM_HEAD = "lm_head.weight"


class Embedding:
    def __init__(self, ckpt):
        self.table = ckpt.tensor(EMBED)                 # [vocab, hidden] bf16 bits, memory map

    def row(self, token):
        return np.array(self.table[int(token)], np.uint16)


def rms_norm(h_bits, w_plus_one, eps):
    """Qwen3_5RMSNorm over the last axis (one position, or one row per head): bf16 bits in and out."""
    x = bf16_to_f32(h_bits)
    var = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    r = np.float32(1.0) / np.sqrt(var + np.float32(eps), dtype=np.float32)
    return f32_to_bf16((x * r).astype(np.float32) * w_plus_one)


class Head:
    def __init__(self, ckpt, cfg, resident=True, tile_rows=8192, order="host"):
        """resident: keep an f32 copy of lm_head (5.1 GB, one GEMV per token); otherwise
        convert bf16 row tiles on every call (same logits, ~0.5 GB peak, slower).
        order: "host" or "engine" (module docstring)."""
        assert order in ("host", "engine"), order
        self.order = order
        self.eps = cfg.rms_eps
        self.norm_bits = ckpt.tensor(NORM)
        self.w_plus_one = (np.float32(1.0) + bf16_to_f32(self.norm_bits)).astype(np.float32)
        self.table = ckpt.tensor(LM_HEAD)
        self.tile_rows = tile_rows
        self.weight = None
        begin = time.monotonic()
        if order == "engine":
            from gen import lmhead as lm
            from gen.weights import lmhead_tiles
            assert abs(self.eps - lm.EPS) < 1e-12, (self.eps, lm.EPS)
            self.plan = lm.plan(lm.Geometry(**lm.PROD))
            assert self.table.shape == (self.plan.g.V, self.plan.g.D), self.table.shape
            self.tiles = lmhead_tiles(self.plan.g, self.table)
        elif resident:
            self.weight = np.empty(self.table.shape, np.float32)
            for s in range(0, self.table.shape[0], tile_rows):
                self.weight[s:s + tile_rows] = bf16_to_f32(self.table[s:s + tile_rows])
        self.load_seconds = time.monotonic() - begin

    def normed(self, h_bits, norm_bits=None):
        """The head's normalized input (bf16 bits, hidden size): the vector the MTP layer takes as the main
        model's hidden state (model.norm(h)), in this head's order."""
        if self.order == "engine":
            return self.logits_normed(h_bits, norm_bits)[1]
        w = self.norm_bits if norm_bits is None else norm_bits
        return rms_norm(h_bits, (np.float32(1.0) + bf16_to_f32(w)).astype(np.float32), self.eps)

    def logits(self, h_bits, norm_bits=None):
        """bf16-rounded logits (as f32) for the hidden state after the last layer.
        norm_bits: the RMSNorm weight (bf16 bits) to use instead of model.norm (the MTP's mtp.norm)."""
        return self.logits_normed(h_bits, norm_bits)[0]

    def logits_normed(self, h_bits, norm_bits=None):
        """(logits, normalized input bits) from one pass of the head: what the on-wafer head has after one
        position (docs/mtp.md §4.6: a draft's token and its m_j for the next MTP depth come from one head
        pass with mtp.norm as the gain)."""
        w = self.norm_bits if norm_bits is None else norm_bits
        if self.order == "engine":
            from ref.lmhead import engine_order
            lg, _, n = engine_order(self.plan, self.tiles, np.asarray(h_bits, np.uint16)[None], w)
            return lg[0], f32_to_bf16(n[0][:self.table.shape[1]])
        w1 = self.w_plus_one if norm_bits is None else (np.float32(1.0) + bf16_to_f32(norm_bits)).astype(np.float32)
        n_bits = rms_norm(h_bits, w1, self.eps)
        n = bf16_to_f32(n_bits)
        if self.weight is not None:
            return round_bf16(self.weight @ n), n_bits
        out = np.empty(self.table.shape[0], np.float32)
        for s in range(0, self.table.shape[0], self.tile_rows):
            out[s:s + self.tile_rows] = bf16_to_f32(self.table[s:s + self.tile_rows]) @ n
        return round_bf16(out), n_bits

    def step(self, h_bits, forced=None, norm_bits=None):
        """Greedy next token plus the top-2 record.

        `ties` lists every id whose bf16 logit equals the maximum. Exact ties are not
        rare (3 of the 39 sunny_morning steps, e.g. 1814 vs 64190 at step 15), and
        any rounding difference may pick another member, so gates accept the set.
        forced (oracle mode): also record that id's logit (`forced_logit`)."""
        logits = self.logits(h_bits, norm_bits)
        token = int(np.argmax(logits))                   # first index of the maximum
        top = sorted(np.argpartition(logits, -2)[-2:], key=lambda i: (-logits[i], i))
        ties = np.nonzero(logits == logits[token])[0]
        rec = dict(top2_ids=[int(i) for i in top], top2_logits=[float(logits[i]) for i in top],
                   gap=float(logits[top[0]] - logits[top[1]]), ties=[int(i) for i in ties])
        if forced is not None:
            rec["forced_logit"] = float(logits[int(forced)])
        return token, rec
