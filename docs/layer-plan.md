# Layer plan: how every Qwen3.8 block maps onto one region

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the far KV pools (its context was 18,496 positions). rc3 builds them: 44,352 positions: see [architecture](architecture.md#7-the-paged-fp8-kv-cache).

This is the plan the region program was built from. Where the build differs, a short
note says so and points to the note or page that describes the design as built.

Model facts (checkpoint `config.json`, Transformers `modeling_qwen3_5.py`):
hidden 5120, 64 layers = 48 Gated DeltaNet (GDN) + 16 full attention
(every 4th), MLP 17408 (SiLU·mul), RMSNorm eps 1e-6, FP8 W8A8 (128-groups),
BF16 boundaries. A region (320 columns × 544 rows of cells, plus a head row
and row-end columns) holds 16 consecutive layers: 12 GDN + 4 attention + 16 MLP.

Every matrix product is one phase in one of two orientations
([architecture, section 2](architecture.md#a-block-in-two-phases)):
A = input along columns from the column heads, output reduced along rows to
the row ends; B = input along rows from the row ends, output reduced along
columns to the column heads. A block is A then B, so the hidden vector always
returns to the column heads (16 values per head).

## MLP (built first as a vertical slice: `csl/mlp/`)

A: gate/up stacked, 32 intermediate rows per row end. Row ends: SiLU·mul,
128-group quantize over 4 row ends. B: down, 16 outputs per column head.

## GDN layer

**A — in-projections** (5120 → 16480 = q 2048, k 2048, v 6144, z 6144, b 48, a 48).
Rows are grouped by key head: 16 bands of 34 rows, band g owning key head g and
its 3 value heads 3g..3g+2 (value head h uses key head h // 3):

| rows in band | outputs (32 per row end) |
|---|---|
| 0–3 | q of key head g (128) |
| 4–7 | k of key head g (128) |
| 8–19 | v of value heads 3g..3g+2 (384) |
| 20–31 | z of the same value heads (384) |
| 32 | b, a of the 3 value heads (6) |
| 33 | unused |

The in-projection tile of a cell is 16 inputs × (32 or 6) outputs.

**Row ends (elementwise, per channel):** causal conv1d of q/k/v (kernel 4,
depthwise; each row end keeps the last 3 inputs and 4 weights per channel),
SiLU; q/k L2-norm over 128 (sum of squares over 4 row ends, rsqrt), q ×
1/√128; beta = sigmoid(b), g = −exp(A_log)·softplus(a + dt_bias), decay = exp(g);
silu(z) for the output gate (off the critical path, overlaps the recurrence).
As built, this work runs on a band column next to the row ends
([gdn-band.md](gdn-band.md)).

**Recurrence:** state S_h is 128 (k) × 128 (v) f32 per value head, 48 heads per
layer. f32 multiply streams 1 element/cycle, so a head needs ~64 PEs to update in
a few hundred cycles. State PEs: a block of extra columns beside the row ends
(~9 × 544 PEs per region); each holds S[0:128, 2 v-columns] of one value head for
each of the region's 12 GDN layers (12 × 1 KB). Per token and head: q, k (256),
the PE's v slice, beta and decay arrive; everything else is local:

    S *= decay;  pred = S^T k;  delta = (v - pred)·beta;  S += k ⊗ delta;  o = S^T q

The gated RMSNorm of o (128 per head: sum of squares across the head's 64 PEs,
then · weight · silu(z)) finishes at the state PEs, which then quantize o and
deliver it to the out-projection row ends.

As built, a region has 6,144 state PEs in 16 columns beside the GDN band column,
with 516 B of state per layer and PE ([collectives.md](collectives.md) §13,
[gdn-state.md](gdn-state.md)).

**B — out-projection** (6144 → 5120): 512 rows × 12 inputs (the last 32 rows idle
in this phase); residual add at the column heads. As built, the out-projection
uses the mixer tile shape (16 × 16): the v/z rows of each band carry 16 inputs each
([collectives.md](collectives.md) §12, §14).

## Attention layer

**A — q (with gate), k, v projections** (5120 → 12288 + 1024 + 1024): rows grouped
by KV head (4 bands of 136 rows: 6 query heads × (256 q + 256 gate) = 3072 →
96 rows; k 256 → 8 rows; v 256 → 8 rows; 24 spare).

**Row ends:** q_norm / k_norm (RMSNorm over 256 per head, across 8 row ends),
partial RoPE (first 64 of 256 dims, theta 1e7; text-only, so the three mrope
sections share one position), sigmoid(gate) for the output gate.

**Scores and values:** the KV cache of a layer is spread over many PEs (cells have
~10 KB left after weights; at 8k tokens a layer's cache is 32 MB ≈ 3,200 PEs at
10 KB each). q is multicast to the cache PEs of its KV head; each computes its
keys' scores, then one combined reduction carries (running max, sum of exp,
exp-weighted V) back to the head owners (online softmax). Output · sigmoid(gate)
→ quantize → B (o-projection 6144 → 5120) → residual.

As built, the cache sits in dedicated pages (9 columns east of the attention band),
stored in FP8 with 18,496 positions per KV group
([architecture, section 7](architecture.md#7-the-paged-fp8-kv-cache),
[kv-pages.md](kv-pages.md), [attn-band.md](attn-band.md)).

## Norms and quantization of the hidden vector

The plan folds the input RMSNorm before A: the column heads need the 5120-wide sum
of squares, a reduction along the head row that runs while x is being quantized
(the quantization group scale is invariant to the 1/rms factor, so codes can be
formed from x·gain directly; 1/rms scales the reduced A outputs at the row ends).
This changes rounding relative to the original BF16 normalized input and is
covered by the tolerance gate.

The release (rc2) computes the exact norm at the heads instead. The folded norm is
a generator option (`--fold`) and [future work](future-work.md#dataflow-speed);
see [region.md](region.md), "Folded variant".

## Items the plan left open

* Attention cache placement and the online-softmax reduction: built as the paged
  KV cache with its own reductions ([kv-pages.md](kv-pages.md)). Prefill runs one
  position per pass, at the decode rate.
* The vocabulary head (248,320 × 5120 BF16) with a distributed argmax: built as a
  dedicated strip east of the regions
  ([architecture, section 4](architecture.md#4-the-vocabulary-head), [lmhead.md](lmhead.md)).
* The MTP layer (one full-attention decoder layer + fc 10240 → 5120):
  [future work](future-work.md#speculative-decoding-with-the-mtp-layer) ([mtp.md](mtp.md)).
