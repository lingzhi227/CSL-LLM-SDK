# Region program: 16 layers on one region

A region (320 × 544 cells, a head row, a row-end column, plus GDN state and
attention cache columns beside the row ends) runs 16 consecutive layers per token.
Every PE runs one program for all of them; this note fixes what each role does per
layer, how the hidden vector moves between blocks, and the resource budget. The
published overview is [architecture, section 2](architecture.md#2-a-region-16-layers).

## Roles

| Role | Where | Per block |
|---|---|---|
| head (j) | head row, one per column | owns h[16j..16j+16) of the residual stream (bf16); RMSNorm, quantize, A multicast source; B reduce root; residual add |
| cell (i, j) | 320 × 544 | A tile GEMV (x from the column) + A reduce stage; B tile GEMV (from the row) + B reduce stage |
| row end (i) | row-end column | A reduce root; block-specific elementwise work; B multicast source |
| GDN band PE | band column XB = XR + 1 | GDN row-end work of its band row ([gdn-band.md](gdn-band.md)) |
| GDN state PE | state columns | recurrence for one value column ([gdn-state.md](gdn-state.md)) |
| attention band PE | band column XA = XB + 17 | q/k/v/gate row-end work of its KV-group row ([attn-band.md](attn-band.md) §10) |
| cache / softmax PE | cache grids east of XA | attention scores / softmax partials for its cached positions ([kv-pages.md](kv-pages.md)) |

Cells never branch on the layer type: a layer is "A tile, then B tile" twice
(mixer block, MLP block), with per-layer tile shapes from a comptime table. Only
packet and reduce lengths change between phases; the routes are the same for all
16 layers.

## Per layer (reference semantics: `Qwen3_5DecoderLayer`)

```
h (bf16, at heads)
  n = bf16( h * rsqrt(mean(h^2) + eps) * (1 + w_in) )        input_layernorm (f32 math)
  mixer: A phase on quantize(n) -> row ends: GDN or attention work -> B phase
  h = bf16( h + bf16(mixer_out) )
  n = bf16( h * rsqrt(mean(h^2) + eps) * (1 + w_post) )      post_attention_layernorm
  MLP: A (gate/up) -> row ends: SiLU*mul, quantize -> B (down)
  h = bf16( h + bf16(mlp_out) )
```

**RMSNorm at the heads.** mean(h²) needs all 5120 values: an allreduce along the
head row (tree reduce of each head's 16-value sum of squares to the row's centre,
broadcast of rsqrt back). The release (rc2) uses this exact order, with the
allreduce on the critical path (~1–1.5k cycles per block on 320 heads, measured in
the head-row test).

**Folded variant** (generator option `--fold`; not used by the release). Quantize
h·(1 + w) directly — the group scale is invariant to the 1/rms factor, so the codes
are the same up to bf16 rounding of the normalized value — and apply 1/rms to the A
outputs at the row ends; the allreduce then runs in parallel with the multicast and
the A phase. A CPU study found that 2.3% of FP8 codes change, but the error vs
float64 is unchanged (1.77% folded vs 1.78% exact); the two paths differ by 0.9%,
half the quantization noise itself. On CS-3 it would remove the head norm (1,449
cycles) and most of the norm→quantize step (558) from every block's critical path
(both measured in run `region-full-hw-001`). The folded path was built and checked
bit-exact in the simulator ([collectives.md](collectives.md) §10, §13). With the
attention link, it needs one more row-end input queue than the row end has
([collectives.md](collectives.md) §14). Using it in the whole model is
[future work](future-work.md#dataflow-speed).

**Hand-off between regions.** After a region's 16th layer the heads send h (5120 bf16,
packed two per word) to the next region's heads over the fabric: merge chains along the head
row, one travel route per lane, peel chains at the receiver ([region-handoff.md](region-handoff.md)).

## Weight memory per cell

Per layer: [mixer A tile | mixer B tile | MLP A tile | MLP B tile | block scales],
FP8 repacked words, ~2.2 KB per layer (MLP 1,536 B, GDN 666 B, attention 603 B);
16 layers ≈ 35 KB. Decoded tiles reuse one buffer per orientation sized for the
largest tile.

## Colors and queues (user colors 0–19, input queues 2–7 per PE)

| Use | Colors | Notes |
|---|---:|---|
| A multicast (heads → columns) | 1 | all layers |
| A reduce, two-level tree (cells → row ends) | 4 | |
| B multicast (row ends → rows) | 1 | |
| B reduce, two-level tree (cells → heads) | 4 | |
| head-row RMSNorm allreduce | 3 | reduce (2) + broadcast (1), head row only |
| head quantization group (8 heads) | 3 | max chain (2) + scale multicast (1) |
| row-end quantization group (4 row ends) | 3 | same, row-end column only |
| **subtotal** | **19** | of 20 |

Scoped colors ([collectives.md](collectives.md) §3) let the head row and the row-end
column reuse the cell colors; with them the MLP region needs 13 colors with trees.

GDN and attention need more (row ends ↔ state / cache PEs). As built: the row ends' links
to the GDN band (L.down / L.up) and to the attention band (LA.down / LA.up, through the GDN
area) are scoped to the link rows and reuse cell-column / head-row colors; the band areas have
their own registries that reserve every region color routed through them ([attn-band.md](attn-band.md) §10).
Ways to fit, in general: the
head-row and row-end-column colors are confined to one row / one column, so the
GDN/attention links (row ends → state/cache columns, east of the row ends) can reuse
those colors on PEs where the head-row or row-end routes do not exist (a color is
per-router state); the quantization-group chains can move onto the norm allreduce
colors (same row, different phases). Cells use 6 input queues with trees (A mcast,
A reduce ×2, B mcast, B reduce ×2): the cell program must not need any other.

## Build order

The region was built in this order:

1. The head row: RMSNorm allreduce and residual (exact), as a standalone test.
2. The multi-layer MLP region at simulator scale: L MLP blocks with norms and
   residuals, per-layer weights, on the tree version of `csl/mlp`.
3. GDN layers ([gdn-state.md](gdn-state.md), [gdn-band.md](gdn-band.md)), then
   attention, in the same program (`gen/mlp.py --gdn gmgmgmam`, [attn-band.md](attn-band.md) §10).
4. The region hand-off, the vocabulary head with its argmax, and the closed token loop
   ([architecture](architecture.md)). Pipelining with the MTP layer is
   [future work](future-work.md#speculative-decoding-with-the-mtp-layer).
