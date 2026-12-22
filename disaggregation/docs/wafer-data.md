# Wafer data: the CS-3 numbers used here

The wafer's side of every composition comes from runs of the released engines on ALCF's CS-3 (WSE-3), most of them made before this study. Small extracts of
those records are in `data/raw/` (cluster addresses removed, token ids left out); `analysis/extract_wafer.py` turns them into `data/derived/wafer_blocks.json`.

| Label | Meaning |
|---|---|
| **[M]** | measured on a CS-3, read from a run record |
| **[D]** | derived from measured numbers by the rule next to it |
| **[S]** | SDK simulator, not hardware |
| **[P]** | plan or link report (bytes, PE counts), not a time |

Clock: 749 MHz, the wafer's cycle counter against the host clock [M, `data/raw/probe_routing-001_result-hw.json`]. 1,000 cycles = 1.335 µs.

## 1. Time per block

### 1.1 GPT-OSS-20B (24 layers: 12 sliding-window, 12 full attention; experts in every layer)

Whole wafer, real weights, run `wafer-hw-003` (version 2, first build, time stamps on). Read from the PEs' own stamps of the last step of each prompt, region 3,
median over 360 PEs [M, `data/raw/gptoss20b_wafer-hw-003_stamps.npz`; the reduction is `analysis/extract_wafer.py`]:

| Context at the stamped step | Full-attention block | of this: KV pool round trip | Window block | Expert block |
|---:|---:|---:|---:|---:|
| 896 | 8,164 (10.9 µs) | 4,980 (6.6 µs) | 7,582 (10.1 µs) | 7,130 (9.5 µs) |
| 8,257 | 10,096 | 6,916 (9.2 µs) | 7,578 | 7,131 |
| 32,260 | 13,950 | 10,760 (14.4 µs) | 7,578 | 7,132 |
| 64,377 | 18,429 | 15,240 (20.3 µs) | 7,578 | 7,131 |
| 130,429 | 25,914 (34.6 µs) | 22,710 (30.3 µs) | 7,578 | 7,134 |

"KV pool round trip" is the time at a middle PE from sending q, k and v towards the pool until the attended value is back. It is exactly what a GPU would
replace in split e, so it is the most useful number here.

Cycles per token without an accepted guess [M]: version 2 final build (`wafer-hw-005`, the program of `models/gptoss20b/program.json`; the first interval of each
turn): 361,128 short, 391,755 at 8K, 440,445 at 32K, 493,681 at 64K, 589,004 at 130K. Version 1, which had no guesses: about 363,000 short, 389,876 at 8K,
445,488 at 32K, 518,997 at 64K, 672,109 at 130K. Source `data/raw/gptoss20b_cycles-per-token.json`; the records are in `models/gptoss20b/evidence/`.

Check: 12 x 8,164 + 12 x 7,582 + 24 x 7,130 = 360,072, against 361,128 to 368,000 measured for the whole token.

Inside an expert block [M, run `moe-region-hw-001`, `data/raw/gptoss20b_moe-region-hw-001_job.out`]: router to expert ids 767 cycles, cell phase A 1,010, cell
phase B 302, middle PE 655; the rest is communication. The block takes 7,130 cycles in all; 1,318 cycles, a number seen elsewhere, is the compute kernel of one
weight cell (one PE), not the block.

### 1.2 Qwen3.8-27B (64 layers: 48 Gated DeltaNet, 16 full attention; dense MLP)

Full-size region, 32 blocks, real weights, near KV pool of 136 pages per group (release rc2) [M, runs `kvr-*`; also
[models/qwen38/docs/kv-pages.md](../../models/qwen38/docs/kv-pages.md) section 7.1]:

| Position | Attention block | Gated DeltaNet block | MLP block |
|---:|---:|---:|---:|
| 0 .. 31 | 18,491 (24.7 µs) | 10,719 (14.3 µs) | 9,061 (12.1 µs) |
| 1,025 | 22,247 | 10,719 | 9,059 |
| 4,097 | 34,514 | 10,721 | 9,056 |
| 9,217 | 55,143 | 10,724 | 9,061 |
| 18,433 | 91,581 (122 µs) | 10,734 | 9,069 |

The Gated DeltaNet and MLP blocks do not depend on the context. That is the property split e relies on, and here it is measured.

The 44,352-position program (rc3 placement, 336 or more pages per group) without drafts, one conversation from position 0 to the limit, medians per 1,024
positions [M, run `b16-session-hw-003`, `data/raw/qwen38_b16-session-hw-003_by-position.json`]:

| Positions | Cycles per token | Attention block [D] |
|---|---:|---:|
| 1 to 63 (short chat) | 1,421,634 | 18,491 (measured on rc2) |
| 1,024 to 2,047 | 1,526,573 | 25,050 |
| 8,192 to 9,215 | 1,727,772 | 37,625 |
| 16,384 to 17,407 | 1,945,367 | 51,224 |
| 32,768 to 33,791 | 2,368,975 | 77,700 |
| 44,032 to 44,351 | 2,652,978 | 95,450 (127 µs) |

Rule for [D]: (cycles(c) - 1,421,634) / 16 + 18,491. A direct measurement exists at one depth with the far pool in use: 26,980 cycles at position 1,500 for
region 3 [M, run `rfar3-hw-004`], 7 % above the derived average over all four regions. The far-pool attention block was not measured directly at depth.

Inside the block: the KV scan is the block minus about 12,100 cycles (q/k/v projections, norms, rotation, gate, output projection). The 12,100 is the measured
18,491 minus a modelled core of 6.4k cycles ([kv-pages.md](../../models/qwen38/docs/kv-pages.md) section 7.1); a stand-alone pool measured 6,064 at two
positions [M, same document, section 5]. [D]

Speculative decoding with the checkpoint's MTP layer [M, run `int-run-001`]: 2.67 tokens per verify pass over 1,152 passes, three drafts per pass, 2.59 on the long
conversation. One draft takes about 160,000 cycles (214 µs) but runs beside the main model. Prompt reading in the same run: 40,417 tokens in 25.9 s
[M, `data/raw/qwen38_int-run-001_prefill.json`].

### 1.3 DeepSeek-V2-Lite (27 layers, all full attention with latent KV; 64 + 2 experts)

One full region, layers 7 to 13, real weights [M, run `region1-hw-001`, `data/raw/dsv2lite_region1-hw-001.json`]. The pool kernels were rewritten afterwards,
so the production build is faster at depth:

| Position | Attention block, region test | MLP block | Attention block, production build [D] |
|---:|---:|---:|---:|
| 0 | 9,543 (12.7 µs) | 6,209 (8.3 µs) | |
| 8,000 | 14,679 | 6,210 | 11,883 |
| 32,000 | 19,704 | 6,211 | 16,528 |
| 64,000 | 24,144 | 6,213 | 21,954 |
| about 130,000 | 34,673 | 6,210 | 32,095 (42.9 µs) |

Rule for [D]: 9,543 + (token cycles(c) - 419,968) / 27 with the whole-model run `wafer-hw-005` (plain decoding: 419,968 cycles short, 483,144 at 8K, 608,550 at
32K, 755,070 at 64K, 1,028,861 at 130K) [M, `data/raw/dsv2lite_wafer-hw-005.json`]. The engine is `models/deepseek_v2_lite`.

KV scan = block minus 6,413 cycles (= 9,543 - 3,130; the 3,130 is the band-to-band step at one or two slots, **simulator only** [S]). A hardware value is missing.

### 1.4 What one token costs outside the blocks

| Model | Item | Cycles | |
|---|---|---:|---|
| Qwen3.8 | vocabulary head | about 22,000 | [M] [models/qwen38/docs/results.md](../../models/qwen38/docs/results.md) section 1 |
| Qwen3.8 | hand-offs, embedding, loop | about 12,000 | [M] same |
| GPT-OSS | embedding + vocabulary head | 2.0k + 7.5k | [P] cost model |
| DeepSeek | hand-offs, router, head | 11,100 | [D] the engine's design notes |

## 2. SRAM

Application area: 755 x 1,170 = 883,350 PEs x 48 KB = 43.4 GB [P].

| | Qwen3.8-27B, rc3 | GPT-OSS-20B, version 2 | DeepSeek-V2-Lite |
|---|---|---|---|
| Weights on the wafer | 25.8 GB layers + 2.54 head + 0.6 MTP + 1.95 embedding | about 14 GB | 15.7 G weights at 8 bit, plus tables |
| Compute-cell area | 4 regions of 348 x 545 | 4 x 361 x 361 | 4 x 352 x 410 cells |
| KV area (PEs) | 16 groups x (136 near + 200 or more far) pages x 9 = 48,400 or more, **5.5 %** | 4 pools x 361 x 221 = 319,124, **36 %** | 4 x 377 x 172 = 259,376, **29 %** |
| KV stored at the context limit | 44,352 x 33,792 B = 1.50 GB (FP8) | 131,072 x 24,576 B = 3.22 GB (f16) | 163,840 x 31,104 B = 5.10 GB (f16 latents) |
| State that does not grow, per conversation | Gated DeltaNet 151 MB + convolution 8 MB | window rings 3.3 MB | none |
| Context limit | 44,352, set by the wafer | 131,072, the model's own | 163,840, the model's own |
| Conversations at a time | 1 | 1 | 1 |

PE counts and shares are [D] from the placements in [models/qwen38/docs/architecture.md](../../models/qwen38/docs/architecture.md) section 7,
[models/gptoss20b/docs/design.md](../../models/gptoss20b/docs/design.md) section 2 and the DeepSeek-V2-Lite design; state sizes from architecture.md section 8.

Two consequences, both [D]:

* **The KV scan speed on the wafer follows the SRAM area given to the KV cache.** At 130K tokens GPT-OSS scans 266 MB of KV in 22,710 cycles (30 µs), 8.8 TB/s
  for one region's pool. Qwen3.8 at 44K scans 93 MB (FP8) in about 83,000 cycles (111 µs), 0.84 TB/s. The wafers are the same; the pools are not.
* Taking the KV cache off the wafer frees **very different amounts of wafer**: about 5.5 % for Qwen3.8 and 36 % for GPT-OSS. For Qwen3.8 the fixed recurrent
  state (159 MB) then becomes the cost per conversation: the freed 2.4 GB would hold at most 15 such states before any code or buffers. The recurrent-state PEs
  themselves have about 31 KB free each [P, link report: 18,000 of 49,152 B used], room for up to 5 more conversations' states.

## 3. Host to wafer, and the fabric

All through the SDK's public host path (`memcpy`), from the cluster's user node.

| Path | Value | |
|---|---|---|
| Streaming echo, host -> one PE -> host, 1 to 16 words | **median 1.25 to 1.35 ms**, minimum 1.12 to 1.21 ms; the same for a PE at either end of a row | [M] run `stream-bench-hw-001`, `data/raw/host-io_stream-bench-hw-001_run.log` |
| Small copy to 320 PEs, 16 words each / back | 0.75 ms / 1.18 ms | [M] run `io-bench-c1-hw-001` |
| `launch` of an empty function | 0.48 to 0.56 ms | [M] same, and `probe_routing-001` |
| Read 8 words from 1 PE | 0.67 ms | [M] `probe_routing-001` |
| Host to wafer, bulk, 32-bit copy | 173 MB/s (1 channel), 202 MB/s (8 channels) | [M] `io-bench-c1-hw-001`, `io-bench-c8-hw-001` |
| Wafer to host, bulk | 118 MB/s, 141 MB/s | [M] same |
| Streaming into many PEs (the weights load) | 213 to 235 MB/s | [M] [models/qwen38/docs/results.md](../../models/qwen38/docs/results.md) |
| On the wafer: one hop | 2.0 cycles (short), 2.33 (long rows) | [M] `probe_routing-001` |
| On the wafer: streamed word (32 bit) | 1.125 cycles | [M] routing probe |

**Round trip with the messages a per-layer split would send** [M, run `w2-001`, `cs3/host_roundtrip.py` on the program `cs3/bench/`,
`data/cs3/w2-001_host-roundtrip.json`; read the wafer's message, write the answer, blocking copies, 200 repetitions, data checked]:

| Message from / to the wafer | Round trip, median | with one launch of an empty function | 99th percentile |
|---|---:|---:|---:|
| 4 / 4 bytes | 1.45 ms | 1.92 ms | 13.6 ms |
| 10,240 / 8,192 (GPT-OSS, split e) | 1.60 to 1.71 ms | 2.1 to 2.2 ms | 8.6 to 15.8 ms |
| 16,384 / 12,288 (Qwen3.8, split e) | 1.72 to 1.73 ms | 2.1 to 2.5 ms | 9.3 to 10.4 ms |
| 19,584 / 16,384 (DeepSeek, split e) | 1.82 to 1.97 ms | 2.4 ms | 5.0 to 9.3 ms |
| 262,144 / 262,144 | 6.3 to 7.8 ms | 6.7 to 8.5 ms | |

Up to 20 KB the time hardly depends on the size or on the number of PEs (1, 32 or 320): the cost is a fixed software path, not bandwidth.

* The host path is the **SDK's**, with a Python client. Cerebras' own products use other paths; RDMA is announced without published latency or bandwidth. These
  numbers are no statement about the CS-3's own links.
* MeshRT (arXiv 2611.08508) reports about 7,000 cycles per host round trip on a CS-3. At 749 MHz that is 9 µs, two orders of magnitude below our 1.2 ms. The paper
  does not say which path it measured. Neither number should be cited alone.
* Moving a whole Qwen3.8 conversation through this path would take 1.50 GB + 159 MB at 118 to 202 MB/s = 8 to 14 s [D]. The wafer's own reading of 40,417 tokens
  took 25.9 s [M].

Pipelined rates, the closest measured thing to a loaded wafer: prompt reading at short context 8,315 positions/s (GPT-OSS, `data/raw/gptoss20b_wafer-hw-005_prefill.json`),
about 6,424 to 6,954 (DeepSeek), and for Qwen3.8 1,559 over a 40K prompt [M].

## 4. Not measured on the wafer

| Id | What | Why it matters |
|---|---|---|
| W1 | the Qwen3.8 attention block and its pool round trip with the far pool at 2K to 44K; the DeepSeek pool round trip on hardware | replaces the two derived columns above |
| W3 | the wafer's side of a crossing: the region's q/k/v owners -> a column of edge PEs -> back, 10 to 36 KB, 1 to 16 lanes | the part of the round trip no network can remove. Covered for now by the Qwen3.8 hand-off, which moves 10,240 bytes between two rows of 320 PEs, about 250 hops apart, on 3 lanes in 2,066 cycles one way (2.8 µs) [M, [models/qwen38/docs/region-handoff.md](../../models/qwen38/docs/region-handoff.md)]; two of those are about 5.5 µs per round trip [D] |
| W4 | one region with the KV pool replaced by a delay stub: edge PEs return recorded attended values after a programmed delay | checks the composition on the wafer's side, with real tokens |
| W6 | two or more conversations interleaved in the region pipeline | whether link latency can be hidden |

A KV pool with more pages than today's was measured before this study: 516 pages (a 136-page strip and a 380-page sub-pool behind a 400-row corridor),
bit-exact, 34,600 cycles at 18,432 positions [M, [kv-pages.md](../../models/qwen38/docs/kv-pages.md) section 8, run `kv-v3-hyb134-hw-001`].
