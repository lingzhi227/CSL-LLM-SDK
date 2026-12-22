# Qwen4-35B-A3B on one WSE-3: design of record

Interfaces, budgets and numerics. Numbers are marked **measured** (with the run), **model** (`plan/cost_model.py`) or **open** (to be decided by a running study).
`framework/` is the SDK's, shared with the other models. "Gemma", "DeepSeek", "GPT-OSS" are the engines of `models/gemma4`, `models/deepseek_v2_lite` and `models/gptoss20b`, whose proven parts are taken over.

## 0. The model in wafer terms

40 layers, [GDN, GDN, GDN, sparse] x 10, hidden 2,048. The residual is four streams of 2,048 (f32). Before each of a layer's two blocks a *mix* turns the four streams into the block's input, through a gate of rank 256, and
gives four injection weights; the block's output is added to every stream with its weight. Blocks: Gated DeltaNet (GDN, 30 layers), sparse attention over at most 512 selected groups of 4 positions (QSA, 10 layers),
mixture of 8 of 256 experts of width 512 plus a shared one. A hashed n-gram embedding (20.5 G values, 16 rows of 128 per token) is added before layer index 1. Reference: `ref/model.py`, equal to the published code
(transformers, checked; llama.cpp and MLX read: same formulas) to 5e-7.

What is special for a wafer: GDN state does not grow with the context; a sparse layer reads at most 2,051 positions however long the context is; but the weights (35 G without the n-gram table) fill the wafer.

## 1. Rules (each answers a problem that really happened: `models/deepseek_v2_lite/docs/lessons.md`, Gemma, GPT-OSS, [lessons](lessons.md))

1. Every queue is bound once, at load. No run-time rebinding or route changes (exception: switch positions of one gather chain, as in Gemma).
2. Expert, row, page, position: run-time data. A compile parameter may depend only on a PE's role (ELF count = load time).
3. No vector operation whose destination overlaps its own source except elementwise in place; no zero-stride destination. Sums and maxima over a vector are halving folds.
4. One task per asynchronous operation, an explicit `ut_id` each. Counters that live across tokens are reset per token or compared by wrap-safe difference.
5. 16-bit values travel as 32-bit words; every f32 operand is 32-bit aligned.
6. Bytes come from a link, cycles from a run, context from a floorplan. An unexplained simulator FATAL blocks the hardware run.
7. Strides of memory descriptors (measured on one PE in the simulator, `tests/micro/run_stride.py`; first found by the Gemma engine, whose full attention read the wrong keys at long context while short tests passed):
   `.base_address` + `.stride` is silently wrong from 256 on (255 is right); `tensor_access` on a mem1d is refused by the compiler above 127; mem4d is right at 200, 256 and 511. So no run-time stride may depend on the
   number of slots, pages or tokens: choose the storage order so that the long dimension is contiguous, or use mem4d. Every kernel is tested at its production size, not only at the small test size.
8. Host side: a launch or a first token may overtake uploads to other PEs on the CS-3. Read something back from every PE that was written before anything starts (run ngram-hw-001 failed for this, 002 passed).
9. Weights and constants have one source (`ref/`, `gen/pack.py`), none is typed from memory.

## 2. A region: one layer on N x N cells (N = 128)

Stream column x = N / 2 and mid row y = N / 2 run through the cells' centre; the router PE sits where they cross. 40 regions are a 40-stage pipeline: a later token enters when the previous one has left a stage, so drafts are
verified behind each other.

* cell row i: hidden values 16 i .. 16 i + 15 of each of the 4 streams. For a GDN layer also key dimension i of every head.
* cell column j: channels 4 j .. 4 j + 3 of every expert, ranks 2 j, 2 j + 1 of the mix, value dimension j of the 32 GDN heads (the 16 heads' q and k, dimension j).

Everything in the generators is written in N, so a region of 16 x 16 cells is a complete small model (hidden 256, GDN heads of 16 dims, experts of 64 channels) and tests the same programs.

### Cell memory, words of 16 bits (one layer)

| What | Words | Format |
|---|---:|---|
| experts: 257 x (A slice 32 + B slice 16 + scales 3) | 13,107 | 4-bit codes; f16 scale per tile and matrix (tiles.csl) |
| mix, twice: down 2 ranks x 4 x 16, up 2 ranks x 4 x 16 | 512 | BF16 values as f16 (exact after a power of two per tile) |
| GDN: in 16 x 98 (q 16, k 16, v 32, z 32, one of the head gates a and b; in general 96 + 64 / N, rounded up to even), out 32 x 16 | 2,080 | same |
| router columns: 16 x 8 | 128 | same |
| GDN state, 32 f32 per version | 64 per version | f32 |

Linked at N = 128, 256 experts, V = 8 (the first programs, before any region of 128 x 128 cells had run; `tools/cell_size.sh`; the release programs: [results](results.md) section 3):

| Program | low end, bytes | room to 48 KB |
|---|---:|---:|
| cell (fullest of 182 classes) | 46,800 | 2,352 |
| mid | 27,120 | 22,032 |
| router | 17,872 | 31,280 |
| stream | 17,184 | 31,968 |

So a cell has nothing left for anything else: no table rows, no vocabulary, no wider expert codes. V = 4 would free 512 bytes.

### A GDN layer's dataflow, block by block

Packets on each lane, in the order they are sent:
* row multicast (stream -> cells): MA 32 words (4 streams x 16 f16 = h (1 + g) 2^-s) | GX x 16 f16 and a tag (9 words) | KQ q, k for this row (16 words) | MB 32 | EX x 16 f16 (8) | ID 8 expert ids (2)
* column reduce (cells -> mid): MA 8 f32 (2 ranks x 4 streams) | GX 98 | SS 64 (S k, S q of the 32 heads) | MB 8 | RT 8 (router columns) | EX 72
* column multicast (mid -> cells): MA 2 f16 | KQ 16 words | O 32 f16 (normalised, gated) | UP 64 words (decay 32, delta 32 f32) | MB 2 f16 | EX 36 f16
* row reduce (cells -> stream): MA 64 | KQ 32 (identity) | O 16 | MB 64 | EX 16
* stream column <-> router PE, mid row <-> router PE: norm sums and factors, injection weights, expert ids and weights

**Mix.** Norm factors r_s (4, from sums of squares over 2,048) are folded: the down products are formed per stream and multiplied by r_s at the mid PE, u_k = 1/4 sum_s r_s P_sk 2^s, gate = silu(u); the up products come back to
the stream PE: x_d = 1/4 sum_s sigma(U g)_sd r_s h'_sd.

**GDN.** S^T k and S^T q run through the cells: S[h][k-dim = row][v-dim = column] means 32 values per cell (f32). The transposition that brings q and k to the rows is an identity through the column multicast and the row reduce to
the row's stream PE, which multicasts them along its row (`KQ`): no colour and no queue of its own. delta, o, the norms (32 heads, 128 dims over the mid row) and the gate z are made at the mid PEs; the state update is off the critical path: S' = decay S + k (r_k delta).

### Speculation

Positions in flight behind each other, each in its own stage. The GDN state keeps `V` versions per cell (ring, position mod V), so a wrong draft is undone by reading an older version; the convolution rings likewise.

**Position.** The router PE gets it as a fifth f32 in the stream column's norm sum (exact below 2^24), the mid row with the record of r. There is no colour for a tag: the router PE uses all six input queues. The stream PEs carry it in
the hand-off payload (64 f32 and the tag per row). The convolution rings hold max(8, 2 V) positions; position 0 clears them and state version V - 1.

### What a stage costs (measured on the CS-3)

A full-size region (N = 128, 256 experts, V = 8) with real weights is **exact on the CS-3 for layers 0, 2 and 37**: 20 positions each with a rollback of two over `<|im_end|>`, 34,081 values per position and all 4,194,304 state values
equal to the twin (runs region-hw-001 .. 006, the first programs). It takes **23,540 cycles per position** (28,175 in the first version). Median cycles, stream column: mix A to its up sums 3,031,
to x 1,025, to K Q 3,169, to the GDN's y 4,525, mix B 3,247 + 1,002, to the expert numbers 2,521, to the experts' y 4,762, end 259.
With a sparse layer at about 34,000 (region's mixes and experts 16,000, pool 17,000 to 19,000, **model**, docs/qsa.md): a token is about 30 x 23.5 k + 10 x 34 k + hand-offs and head 40 k = 1.09 M cycles, 690 tokens per second without
drafts (model). The first estimate in this file, 970, had too low kernel costs.

What made it faster, and rules that follow for every program: operands of vector operations are constants of the module (a descriptor returned by a function is built at run time, 12 to 18 cycles per operation); a leader of a
segmented sum needs its processor free for the second step, so no long task there; numbers travel inside the logits from the mid PEs on. `sig16` costs 297, 378, 550 cycles for 16, 32, 64 numbers.

**Ranges.** The exponents that keep f16 from overflowing are data: they are folded into the packed weights, so a change needs `tools/pack_wafer.py` and no compile. They come from
`gen/ranges.json` (`tools/region_ranges.py`: 41,424 tokens in 33 texts, namely what the wafer read and said, of long prompts the beginning and the end, chats, and first words behind one and three end-of-text tokens); layers are packed with `pack.prepare(L, **pack.ranges(layer))`, never with the defaults: without them layers 6 and 37 gave
NaN. A mix sends h (1 + w) 2^shift as f16. `shift` is the lowest power of two that keeps the smallest rms of a stream at 2^-8, so an f16's error stays below 2^-17 of that rms; all the
rest of f16 is room above, at least 16 times the largest stream seen. In the experts silu(gate) up and its product with p have 16 times the largest seen as well (`up`, `act`). The first rule was the other way round, 16 times room over the largest stream
of six chat texts, and too little: behind several `<|endoftext|>` and a new word the model itself makes streams up to a hundred times larger than in any chat (layer 29: 31,000 against
157), and the wafer gave NaN there (wafer-hw-017). Behind `<|im_end|>` the GDN's output gate is nearly shut (z to -17.7), `sig16` therefore goes down to 2^-24. The router PE counts
streams that are not finite or too small for f16; it does not see every saturation. A logit that is not a number ends the turn (`vcnt[8]` = 4), and the service then starts the next
request at position 0.

## 3. Weight formats (measurements in `experiments/E1-precision`)

| What | Format | Loss alone (KL against the exact model; official FP8 release: 0.031) |
|---|---|---|
| experts | 4-bit codes, one f16 scale per tile of 16 hidden values x 4 channels, error-compensated rounding (`tools/quantize.py`, data/q4) | 0.075 |
| shared expert | the same 4-bit tiles (slice 0 of the cells) | 0.038 (8 bits: 0.013, not built) |
| n-gram table | 2 bits per value, on the wafer (`docs/ngram.md`: no host in the token loop) | 0.083 |
| all other matrices of the layers, norms, router | the checkpoint's BF16 values as f16 | 0 |
| vocabulary head | 8 bits, a scale per token and 64 values | 0.00004 |
| embedding | 4 bits, a scale per token and 16 values (`embed16`) | 0.023 |
| K, V, index keys | FP8 E4M3 with a power of two per 32 values | 0.019 (and a selection at the threshold now and then: docs/qsa.md section 2) |
| GDN state | f32 | 0 |
| **all together** | | **0.135, 11.6 % other first choices** (official FP8 release 0.031, 6.0 %) |

Why not better: FP8 experts alone need 32 GB; a linked cell has 2,352 bytes left, so wider codes do not fit; the table at 4 bits needs 233 k PEs of the 180 k that are left for table, vocabulary and caches.
A later lever for quality, if the cells get room: GDN and mix matrices in 8 bits (no measurable loss) would pay for a fifth bit in the experts' down matrices (output error 0.132 to 0.101 in layer 12).

## 4. Numerics of the wires (to be checked by ranges on real text)

| Value | Format |
|---|---|
| h | f32 |
| x', x, q, k, o, activations, gate | f16 |
| sums, v, delta, decay | f32 |
| S | f32 |

## 5. Floorplan (found by `plan/slots.py`, kept in `plan/slots.json`)

A grid of 5 x 9 slots of 129 x 129 PEs at the west (645 x 1161) and a strip of 110 columns at the east. 40 layers and the drafting layer M fill 41 slots, 4 free slots hold the pools of the 11 sparse layers, up to three of
129 x 36 in a slot:

```
16    17    15*   14    13
20    18    19*   11*   12          * sparse attention
21     9    [P]   10     0          [P] pool slot: (2,2) layers 7 15 19; (3,3) 3 11; (0,5) 23 27 31; (4,7) 35 39 M   (column, row)
22     8     7*   [P]    1
23*   24     6     3*    2
[P]   25     5     4     M*
27*   26    28    38    39*
31*   30    29    37    [P]
32    33    34    36    35*
```

* Hand-offs: 21 east-west (straight along the rows, 5 of them over one slot in between), 19 north-south (one of the two regions is mirrored north-south, the ways nest around the seam, half of the rows to each side).
* A pool is in its region's column, next to it or one slot farther; the links then run straight through that slot. A region's link leaves to the north or to the south, independent of its mirroring.
* So every region and pool PE keeps colours free for passing traffic: one on the rows (hand-off over a slot), two or four on the columns (links). Routers only.
* The strip: the n-gram table (109 table columns and the collector, 16 bands of 67 rows = 1,072 rows at 1,376 rows per PE, which is the most that links) and about 98 rows below it. 9 rows are free under or between the slots.
* **Vocabulary:** 8 bits for embedding and head need 26 k PEs. There are about 20 k: the rest of the strip and the empty place in pool slot (3,3) with the 9 spare rows. So the embedding has 4 bits and the head 8: 0.76 GB, about 19 k PEs (E1).
* Context: **109,392 positions** (212 slots per page in FP8, docs/qsa.md section 3: the production build leaves 854 bytes in the fullest slice, whose stack goes at most 96 deep).
  The first estimates were 131,072 and 115,000; 131,072 would need about 5,700 PEs per layer.

## 6. The token loop with the drafting layer M

Input of M for position p: the streams h_p behind layer 39 and the embedding of token p + 1. `ref/model.py`, `draft`: the norm of h_p is **one for all 4 x 2,048 values**, with its own weight per value (E2: second draft right 104 of 196
times, against 82 of 195 with a norm per stream). Its cache place is p.

**Messages of the driver**, [token, tag] on the id colour, seen by the embedding PEs, the hash PEs and through the embedding lanes ([16 f32, tag], 17 words) by the stream PEs of layer 0 and of M:

| Bits of the tag | Meaning |
|---|---|
| 19 .. 0 | a position; what the regions hand on holds nothing else |
| 31 | the message is for M only (layer 0 and the hash PEs drop it); without it: for layer 0 and the hash PEs (M drops it) |
| 30 | M takes its own streams of the last pass with an answer, not those of layer 39 (a longer chain of drafts) |
| 29 | an answer is wanted: M's final mixer and the head run, the result comes back to the driver. Without it the pass only fills M's cache |

* **After every certain result of position p** (of the prompt's positions too; stale results excluded) the driver sends M [token p + 1, bit 31, p]. With bit 29 if no proposal stands behind that token. M so sees every certain position
  once, in order, with the exact streams, and what a chain of drafts had written into its cache is overwritten.
* **After an answer** (a draft for the end of the chain): `propose`, and if there is room for another one: [draft, bits 31, 30, 29, position of the chain's end]. Room comes back with every certain token, so the chain goes on while
  its first tokens are being checked. An answer for an old end is dropped (the driver knows the ends of the questions under way, in order).
* **The streams wait in M, not on the fabric.** M's stream PEs take h_p whenever it comes into place p mod 8 of a ring. A position that was fed twice comes twice: the second one overwrites the first one before the driver asks for it.
  If M is more than 8 positions behind, layer 39 waits until the place is free ([vocab.md](vocab.md) section 5). The streams that M makes are kept only by a pass with bit 29.
* **Head.** Vectors x (8 words per stream PE) come from layer 39 (every pass) and from M (bit 29). They use different roots: those of layer 39 the first block, M's the block that has no lanes yet. The gate takes whole vectors, whichever
  began first, and tells the driver the order (one word per vector: 0 main, 1 draft), in which the results come back.
* **Final mixers.** Behind layer 39 `hyper_connection_mixer`, behind M `mtp.hyper_connection_mixer`: a third mix of the region, without injection, its x goes to the head.

## 7. Parts and files

| Part | Files |
|---|---|
| a region (GDN, sparse, n-gram block, final mixer, drafting layer): cell, stream, mid and router programs, generator, packer, twin | `csl/{cell,experts,stream,mid,router,topk,rsq,smath,sig16}.csl`, `gen/region.py`, `gen/pack.py`, `ref/region_engine.py`, `tests/test_region.py`, `check_region.py`, `tests/micro/*prod*`, `tools/cell_size.sh` |
| chains of regions: hand-offs, links to the pools | `gen/wafer.py`, `tests/test_chain.py`, `test_tail.py`, `check_wafer.py`, `check_colors.py`, `export_chain.py`, `export_tail.py` |
| the pool of a sparse layer | `csl/qsa/*`, `gen/qsa.py`, `gen/qsa_cost.py`, `ref/qsa_engine.py`, `host/pool.py`, `tests/test_qsa.py`, `test_region_pool.py`, `check_qsa.py`, [qsa.md](qsa.md) |
| the n-gram table | `csl/ngram/*`, `csl/ngram_hash.csl`, `gen/ngram.py`, `ref/ngram.py`, `host/table.py`, `tools/table.py`, `tests/test_ngram.py`, `check_ngram_block.py`, [ngram.md](ngram.md) |
| the vocabulary and the token loop | `csl/vocab/*`, `gen/strip.py`, `ref/strip_engine.py`, `tools/pack_vocab.py`, `tools/strip_size.sh`, `tests/test_strip.py`, `tests/micro/run_vocab*.py`, [vocab.md](vocab.md) |
| the whole wafer | `gen/engine.py`, `gen/order.py`, `plan/slots.json`, `host/{device,region,wafer,service,diag}.py`, `tests/check_layout.py`, `run_wafer.py`, `tools/pack_wafer.py`, `tools/build.sh`, [wafer.md](wafer.md) |
| the model on the CPU, weight formats, gates | `ref/model.py`, `ref/formats.py`, `ref/checkpoint.py`, `tools/quantize.py`, `experiments/E1-precision`, `experiments/E2-drafts`, `tests/check_reference.py`, `gate.py`, `gate_long.py` |
| the service | `serve/`, `host/service.py`, `tests/check_chat.py`, `check_serve.py`, `accept_service.py` |

Shared pieces: `csl/experts.csl` (the experts' tiles; it replaced `csl/tiles.csl`: the same formats, 2.2 KB less memory), `csl/sig16.csl` (sigmoid, bit-exact), the one-PE tests of
`tests/micro` (`framework/tools/sim.py micro`), `framework/`. A new general kernel goes to `csl/`, one file, with a numpy twin in `ref/` and a micro test.
