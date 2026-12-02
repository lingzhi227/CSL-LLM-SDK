# Wafer memory budget (analysis)

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have streamed MTP verify. rc3 builds it: see [architecture](architecture.md#11-the-mtp-region-and-its-lanes).

**Status.** This is an analysis made before the release program was built: what the wafer's 43.42 GB can hold,
which contexts fit, and which levers would raise them. Its numbers come from a budget model in the development tree
(not in this release), with every constant labelled measured, plan, estimate or assumption; the speeds below are
the model's, at an assumed 875 MHz (the CS-3 runs at 749 MHz) and with block costs measured before the release.
The release's **18,496 positions** per conversation is the budget's "everything on the wafer" point: the vocabulary
head, the embedding table and all weights on the wafer, and every KV page next to its attention band. Larger
contexts are [future work](future-work.md#longer-context-about-44k-positions); the later, explicit placement study
is [context-max.md](context-max.md).

## 1. Answer

* **128K positions of FP8 KV do not fit on one wafer next to an on-wafer lm_head, in any placement.** The 128K KV
  cache is 4.43 GB (33,792 B per position), plus 0.28 GB for the MTP layer's KV. On cache PEs that is 181,584 whole
  PEs at 104 positions per PE (157,392 at 120), while the program area had **152,786 free whole PEs**, and the lm_head
  needs 62,936 of them with dense tiles (the built head takes 67,686). Even with the lm_head and the embedding on the
  host and no MTP layer, 128K misses by 28,798 PEs.
* **With everything on the wafer**, the budget gave about 18.4K positions by memory (scenario A of §4). The
  release reaches 18,496 with the lean FP8 cache PE (136 positions per cache PE,
  [context-max.md](context-max.md) §4) and without the MTP layer.
* **With all four memory levers** (§4) and the spare rows moved between the region rows (§5), the wafer would hold
  about **40-59K positions** with everything on it: 59K by memory, 42-52K by reach. The explicit placement of
  [context-max.md](context-max.md) §11 gives 44,352.

## 2. Supply

The program area is 755 x 1,170 = 883,350 PEs (762 x 1,172 minus memcpy's 7 columns and 2 rows), 43.42 GB. In the
layout of that time (four 348 x 545 regions, the spare rows below them):

| Area | PEs | Free GB | Kind |
|---|---:|---:|---|
| cells | 696,320 | 0.00 (784 B of stack room) | - |
| idle PEs inside the regions | 28,076 | 1.22 | whole PEs |
| GDN state PEs | 24,576 | 0.75 | spare words |
| row ends, heads, attention band, cache and softmax PEs | 7,556 | 0.23 | spare words |
| GDN band PEs | 2,112 | 0.01 | spare words |
| gap between the regions | 1,787 | 0.08 | whole PEs |
| east strip 58 x 1,170 | 67,860 | 2.95 | whole PEs |
| south strip 697 x 79 | 55,063 | 2.39 | whole PEs |
| **total** | 883,350 | **7.63** | |

So there were 152,786 free whole PEs (6.64 GB), plus 0.99 GB of spare words on PEs that run a region program.

## 3. Demand outside the regions

| Component | Size | Note |
|---|---:|---|
| final norm + lm_head + argmax | 2.54 GB | built as 58 x 1,167 PEs in the east strip ([architecture §4](architecture.md#4-the-vocabulary-head)) |
| embedding, one row per token | 2.54 GB in BF16 | no compute: spare words would do. The release packs it losslessly into 1.77 GB ([architecture §5](architecture.md#5-the-embedding-table)) |
| MTP layer | 0.48 GB | a small region, 14,080 PEs estimated; built as 13,240 ([mtp.md](mtp.md) §6) |
| KV cache, FP8 + an E8M0 scale per 32 dimensions | 33,792 B per position | needs compute where it is stored, so whole PEs next to the attention band |
| MTP layer's KV | 2,112 B per position | |
| one GDN state version per speculative position | 6,144 B per state PE | fits the state PEs' spare words for 3 drafts |

## 4. Placements

| Scenario | Largest context | Binding item at 128K |
|---|---:|---|
| A: everything on the wafer (head, embedding, MTP, 3 GDN state versions) | **18,432** | KV pages; the embedding |
| A2: A + all memory levers | 59,392 | KV pages |
| B: KV in the regions' spare words (cache code on every PE) | 7,168 | KV, and no free colors in the GDN area for the attention routes |
| C: the embedding on the host | 51,200 | KV pages |
| D: lm_head and embedding on the host, no MTP | 109,568 | KV pages (−28,798 PEs) |

The memory levers, and what became of them:

1. **Memcpy-free cells**: built, and used by the release (2,896 B more per cell;
   [context-max.md](context-max.md) §6).
2. **A 12-bit lossless embedding**: in 1,500 sampled rows all but 0.012 % of the values have an exponent within 15
   of their row's maximum, so sign, exponent offset and mantissa with an escape list are exact. The release's table
   uses a lossless packing of 11.0 bits per value.
3. **Chunked score scratch on the cache PEs**: part of the release's cache PE (136 positions per PE instead of 104).
4. **Dense head tiles**: fewer head PEs, but only once the embedding no longer needs the head cells' spare bytes.
   The built head uses 90 x 213 tiles in one rectangle ([lmhead.md](lmhead.md)).

## 5. Geometry: which free PEs the KV pages can reach

The KV cache needs whole PEs near its attention band, and in the layout of that time the top regions' attention
columns touched no spare strip. Moving the 79 spare rows between the two region rows (floorplan v3) gives every
region's attention columns 39-40 free rows, about 13.6k PEs per region, for a vertical hand-off 79 hops longer.
This became floorplan v3 ([context-max.md](context-max.md) §2). The budget's statement that the GDN area routes all
20 user colors (so none of its idle PEs could be used) took the union over the area; per PE and per route there
are free colors there ([context-max.md](context-max.md) §5).

## 6. 128K: the options considered

| Option | Context | Speed | Cost |
|---|---:|---|---|
| a. cap the context on one CS-3 | ~40-60K with v3 and the levers | the full on-wafer speed | none beyond §4-§5 |
| b. a second program with the lm_head and embedding on the host, MTP off, every free PE a cache PE | 110-127K | a host round trip and host GEMV per token: far below 300 tok/s | a program reload to switch |
| c. positions beyond the on-wafer window on the host, merged into the online softmax | 128K | about 3 GB of KV read on the host per token | a host attention kernel and merge protocol |
| d. a second CS-3 for the KV cache | 128K+ | near short-context speed plus wafer-to-wafer latency | a second system |

The release takes option a in its simplest form: everything on one wafer, 18,496 positions.

## 7. Latency per pass

The model: cycles per pass = 48 GDN + 16 attention + 64 MLP blocks + 3 hand-offs + final norm and lm_head +
embedding lookup (+ MTP drafts). With block costs measured at reduced size plus a measured full-size increment, it
gave about 1.31M cycles per pass with the token loop on the wafer, the blocks being 98 % of it. The release
measures 1,414,886 cycles per token at 749 MHz, 530 tok/s ([results §1](results.md#1-speed-against-context)).

**Streamed verify** was proposed here: send each MTP draft into region 0 as soon as it exists instead of
verifying all drafts together, with a ring of GDN state versions, a pass id on every position, and nothing extra
for attention (rejected slots are overwritten, later slots masked). The model's first estimate assumed that drafts
never queue. They do: a region holds one position at a time, so positions enter region 0 one region pass apart.
[mtp.md](mtp.md) §3 has the corrected model (region pacing) and the measured acceptance.

## 8. What 1,800-2,000 tok/s would need

With the measured acceptance and today's blocks, streamed verify falls short of 1,800 tok/s on chat even with free
drafts; the average block would have to be well below today's. [speed-path.md](speed-path.md) works this out with
later measurements.

## 9. Speed items, ranked by gain per unit of work

Model figures at 4K context and 875 MHz, pooled / chat acceptance, cumulative from a token loop on the wafer
(670 tok/s modelled):

| # | Item | tok/s, pooled / chat | State |
|---|---|---|---|
| 1 | streamed MTP verify, 3 drafts | 1,886 / 1,597 | not in the release ([mtp.md](mtp.md); the region-paced model gives less, §3 there) |
| 2 | KV pages filled breadth first, sweeping only the filled slots | protects 24-26 % at short context | in the release ([architecture §7](architecture.md#7-the-paged-fp8-kv-cache)) |
| 3 | the folded RMSNorm in every block | 2,116 / 1,799 | not in the release ([speed-path.md](speed-path.md) §2) |
| 4 | a chunked MLP row pipeline | 2,338 / 1,997 | not built ([future work](future-work.md#dataflow-speed)) |
| 5 | a cheaper MTP draft | 2,487 / 2,093 | not built; the built MTP region takes 160k cycles per draft, which region pacing hides ([mtp.md](mtp.md) §6.6) |

At 749 MHz items 1-4 give 2,001 / 1,709 in this model. The hand-offs and the lm_head were small parts of a pass and
not worth optimizing first.
