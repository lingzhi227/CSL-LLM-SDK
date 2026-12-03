# Speed path: what 1,800-2,000 tok/s per stream would take (analysis)

**Status.** Analysis and future work; nothing here is part of the rc2 release. The release decodes one position per
pass at 530 tok/s at short context (1,414,886 cycles per token;
[results §1](results.md#1-speed-against-context)). This note asks how far speculative decoding with the
checkpoint's MTP layer ([mtp.md](mtp.md)) and the remaining block levers could take one stream. The measurements were
made on the CS-3 with test programs of the development tree; the tok/s figures are the output of a budget model
(also in the development tree) at 749 MHz, with the measured acceptance E[k = 3] of 3.17 pooled and 2.56 on chat
([mtp.md](mtp.md) §2). [Future work](future-work.md#dataflow-speed) summarizes the levers.

## 0. Answer

**Not with this design, the checkpoint's MTP layer and gate-exact numerics.** Modelled at 749 MHz, pooled / chat:

* With the specified streamed verify (region-paced, k = 3) and the block costs of that time (T1 = 1.40M cycles per
  position): 1,104 / 988 tok/s.
* **Verifying several positions per block costs more than it should** (§1): a second position adds 1,283 cycles to
  an MLP block, although no PE does more work.
* The best buildable schedule (§3, positions verified in groups streamed across the regions) with every exact block
  lever (§4, T1 1.30M) gives **1,376 / 1,118**; with the folded RMSNorm and the gate-checked levers as well (T1
  1.12M), 1,534 / 1,264.
* Even with ideal overlap (drafts never wait, not buildable on shared routes), chat at 1,800 tok/s needs
  T1 ≤ 1.00M, an average block of at most 7.6k cycles, because chat's E is 2.56-2.67 and no draft scheme measured
  raises it (§4).

## 1. Several positions per block (CS-3, MLP blocks, full size, real weights)

An MLP-only region (`gen/mlp.py --W 320 --H 544 --layers 16 --centre --positions P`, with `--fold` or `--split`)
with the checkpoint's MLP weights of layers 0-15 ran P positions per pass; every position was bit-exact against
the engine's numerics. Cycles per block, the median over heads and blocks:

| P | Numerics | Cycles per block | Per position | Against P = 1 |
|---:|---|---:|---:|---:|
| 1 | exact | **8,753** | 8,753 | |
| 2 | exact | **10,036** | 5,018 | +1,283 |
| 4 | exact | **10,980** | 2,745 | +2,227 |
| 1 | folded norm | **7,537** | 7,537 | −1,216 |
| 4 | folded norm | 11,344 | 2,836 | +3,807 against folded P = 1 |
| 1 | exact, row ends split over a helper column | 8,582 | 8,582 | −171 |
| 4 | exact, split row ends | 10,952 | 2,738 | +2,199 |

The MLP-only region's block is about 300 cycles shorter than the production region's MLP block, because its row arm
is 160 hops instead of 187; the increments carry over.

**What the second position costs.** In the simulator (16 x 8) every PE's stage times are the same at P = 1 and
P = 2, while the block period grows by 1,038 cycles. No PE set is saturated at P = 2 (the busiest, the MLP row end,
works 2.1k of a 9k block per position), so the increment is a dependency, not work: some in-order stage makes
position 0 of block b + 1 wait for position 1 of block b. The likely mechanism, not verified: the collectives' tree
stages are tasks on PEs that also do the other position's vector work, and a task cannot start while its PE is
busy. Finding it (with a trace of the small simulation, [debugging.md](debugging.md)) comes before any overlap work:
at 300 instead of 1,283 cycles per extra position the overlap schedules of §3 gain 8-9 %.

GDN and attention blocks cannot take P > 1 in the built programs: their band programs step one layer and one
position at a time. A pipelined form (positions of a group in order through the band) is modelled with the MLP's
measured increments plus the band's busiest PE per position, which does not bind at P ≤ 4.

## 2. Folded RMSNorm: numerics under the gate

**What changes.** As built, the heads compute r = rsqrt(mean h² + eps) by the head-row allreduce (1,668 cycles of
a block wait for it), then n = bf16((h · r) · (1 + w)), and quantize n. **Folded**: the heads quantize
a = f32(h · (1 + w)) at once; the allreduce runs beside the A phase, and the root sends r down the row-end column,
where the row ends scale every A sum by r (f32) before the band or the SiLU. Same r, same reduction orders; the FP8
activation codes now come from f32 h · (1 + w) instead of bf16 n (one rounding instead of two), and r multiplies
f32 sums instead of entering the scale. It is built for MLP-only regions (`gen/mlp.py --fold`, bit-exact on the
CS-3 against its numerics, §1) and in the engine emulator (`ref/real_layer.py` with `fold=True`,
`host/generate.py --emu-fold`); it is not in the release program.

**How far it moves the numbers.** After 4 layers the folded h differs from the exact one by 0.23-0.33 % (rel. L2),
the size of the engine-against-reference difference itself; after layer 63 the folded and the exact engines are
equally far from the CPU reference (3.8 % and 4.0 % on `sunny_morning`).

**Against the reference** (the folded emulator forced on the exact engine's tokens):

| Workload (steps checked) | Exact engine | Folded norm |
|---|---|---|
| `sunny_morning` (39) | passes the tie-aware rule | differs at steps 16 and 23, where the reference leads by 0.375 and by one bf16 step |
| `chat_lisbon` (29) | differs at step 15, where the reference leads by 0.25 | every choice among the reference's ties |
| `code_palindrome` (first 30) | passes | passes |

Under the strict tie-aware rule neither numerics passes both chat workloads: near-ties fall on either side, a coin
flip for any numerics that are not bit-identical to the reference. The reference's leads at the three differing
steps (0.375, 0.125 and 0.25 logits) are smaller than the 0.5-logit runner-up margin of the gate the release uses
([numerics and quality §3](numerics-and-quality.md#3-the-cpu-reference-gate)).

## 3. Finer-grained position overlap

A region holds one position at a time, because its 32 blocks share the heads, cells, row ends and routes, and every
stream is FIFO ([mtp.md](mtp.md) §3). The options, on the measured stage table:

1. **The folded RMSNorm (§2).** For one position, only the norm can move off the path: block b + 1's input is
   h + Δ_b, and Δ_b is block b's B-reduce result, so everything else of block b + 1 needs it. The norm's allreduce
   is the one stage whose result is needed later than its inputs exist. After it, a block's path is residual ->
   absmax and group maximum -> quantize -> A multicast -> A gemv -> A reduce -> row end (x r, SiLU or band) -> B
   multicast -> B gemv -> B reduce: four arm traversals (about 2.1k cycles of wire) plus trees and PE work.
2. **Splitting a region's cells between two positions**: not possible; a cell holds its slice of all 16 layers.
3. **Streamed groups**: the certain token enters region 0 alone; the drafts that are ready when region 0 frees
   enter together as one group of P ≤ 4 positions, and so on. It reuses the P-position heads, cells and row ends
   that exist, and needs P-position bands and a group size carried in the position tag ([mtp.md](mtp.md) §4.2).
   This is the scheme to build.
4. **Slots**: n positions per region in different blocks, in a skewed job order. Each co-resident position costs
   the P-group increment; the model gives about the same as streamed groups, with more control logic.
5. **Ideal overlap**: positions d apart, none waits, none slows another. Not buildable on shared routes; it bounds
   every overlap scheme.

Modelled tok/s, pooled / chat (k = 4 unless noted):

| Schedule | Exact levers (T1 1.30M) | + folded norm (T1 1.12M) | + P-group overhead 300 per position |
|---|---|---|---|
| region-paced, k = 3 | 1,189 / 1,064 | 1,388 / 1,241 | same |
| batched P = 4 (all drafts first) | 1,301 / 1,053 | 1,289 / 1,044 | 1,419 / 1,150 |
| streamed groups | 1,376 / 1,118 | 1,534 / 1,264 | 1,659 / 1,362 |
| slots (n = 2) | 1,380 / 1,149 | 1,585 / 1,318 | 1,723 / 1,442 |
| ideal overlap (bound) | 1,756 / 1,415 | 2,010 / 1,628 | 2,010 / 1,628 |

k = 4 (5 GDN state versions, the state PEs' limit) adds 5-8 % pooled over k = 3, about 2 % on chat. T1 needed for
1,800 tok/s: 0.93M pooled / 0.75M chat with streamed groups, 1.27M / 1.00M with ideal overlap.

## 4. Other levers

| Lever | Cycles per block | Numerics | Source |
|---|---|---|---|
| folded RMSNorm | −1,216 | §2 | measured on the CS-3 (MLP blocks) |
| heads: residual first, norm partial after the A send | −150 | with the folded norm only | estimate |
| an FP8 quantizer with about 1/3 fewer operations | about −400 per block | exact | estimate |
| GDN band: q SiLU interleaved with the k stream | −300 (GDN) | exact | estimate |
| attention core at short contexts | −1,500 (attention) | exact if the grid order is kept | estimate |
| MLP row ends over a helper column | −171 (MLP); −28 at P = 4 | exact | measured on the CS-3 (§1) |
| balanced row arms | −80 | new reduction orders: gate-checked | estimate |
| deeper drafting, k = 4 | E 3.17 -> 3.43 pooled, 2.56 -> 2.67 chat | exact | measured acceptance |

Measured or modelled and not worth building:

* **Tree drafts** (the MTP's second-best token as a sibling): nothing at depth 1, +0.04 tokens per pass on chat at
  depth 2.
* **Prompt-lookup (n-gram) drafts** beside the MTP chain: +0 on all five workloads.
* **Other region shapes**: the 348 x 545 region is within about 170 cycles of the hop-balanced shape for its area,
  and the tiling fixes W = 320, H = 544; eight regions of 8 layers save wire but add more cell and row-end work.

## 5. Lever ladder (model)

Cumulative, 749 MHz, pooled / chat; streamed groups at k = 4 with the measured P-group increments:

| # | Step | Numerics | T1 | tok/s |
|---|---|---|---:|---|
| 0 | the on-wafer loop with streamed verify as specified, region-paced, k = 3 ([mtp.md](mtp.md)) | exact | 1.40M | 1,104 / 988 |
| 1 | P-position GDN and attention bands | exact | 1.40M | 1,286 / 1,050 |
| 2 | find and remove the P-group overhead (§1) | exact | | (the last column of §3) |
| 3 | the exact FP8 quantizer with fewer operations | exact | 1.35M | 1,319 / 1,086 |
| 4 | GDN q SiLU interleave; attention core at short contexts | exact | 1.31M | 1,346 / 1,114 |
| 5 | split MLP row ends; the MTP step on region-sized blocks | exact | 1.30M | 1,376 / 1,118 |
| 6 | the folded RMSNorm and residual-first heads | §2 | 1.13M | 1,521 / 1,253 |
| 7 | balanced row arms | gate-checked | 1.12M | 1,534 / 1,264 |

The exact steps reach about 1,380-1,500 pooled. Nothing identified brings chat to 1,800, and pooled 1,800 needs the
ideal-overlap regime on top of every step. The block costs behind T1 were measured before the release (T1 = 1.40M;
the release's pass is 1,414,886 cycles).
