# Results

All measurements were made on 4 December 2026: GPUs on NERSC Perlmutter (A100 SXM4, 40 and 80 GB), the wafer on ALCF's CS-3. Labels as in the
[README](../README.md#labels). The run behind every number is named; its record is `data/gpu/<run>*.json` or `data/cs3/<run>*.json`, the wafer's block times
are in [wafer-data.md](wafer-data.md), and the tables are in `data/derived/`. Section 6 is the prefill-decode split; its details are in
[state-transfer.md](state-transfer.md). The estimate made before these measurements is kept in [first-estimate.md](first-estimate.md): it took memory bandwidth as
the GPU's time and was 1.5 to 8 times too optimistic at 8,000 tokens and more.

## 1. One KV scan: wafer against GPU, one conversation

![One KV scan, wafer and A100](../figures/scan.png)

**GPU:** the KV scan of one full-attention layer for one new token. Four implementations: PyTorch eager, PyTorch recorded as a CUDA graph, PyTorch's
`scaled_dot_product_attention`, and our fused CUDA kernel (`gpu/scan_kernel.cu`, checked against double precision at 58 sizes). The best one per context counts.
"With handshake" is the launch, the kernel and the CPU seeing it finish. A plain read of the memory reached 1,449 GB/s on the 40 GB card (93 % of the data sheet)
and 1,754 GB/s on the 80 GB card (86 %). Runs `g2-scan-40-001/002`, `g2-cuda-40-002/003`, `g2-scan-80-001/002`, `g2-cuda-80-001`; table
`data/derived/gpu_scan.csv` (`analysis/gpu_scan.py`). **Wafer:** the KV pool round trip from the engines' own time stamps ([wafer-data.md](wafer-data.md) section 1).

| Model | Context | Wafer | A100 40 GB, best, with handshake | A100 80 GB, best, with handshake | 40 GB, memory bound | 40 GB, PyTorch eager, kernel time |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 8.7K | 34 µs | 77 µs | 75 µs | 23 µs | 117 µs |
| | 16.9K | 52 | 115 | 111 | 45 | 124 |
| | 44.2K | **111** | **197** | **178** | 116 | 286 |
| GPT-OSS-20B | 8.3K | 9 | 51 | 48 | 11 | 142 |
| | 32K | 14 | 109 | 107 | 43 | 344 |
| | 130K | **30** | **300** | **285** | 172 | 1,381 |
| DeepSeek-V2-Lite | 8K | 7 | 53 | 53 | 6 | 138 |
| | 130K | **34** | **441** | **398** | 96 | 446 |

All measured except the memory bound (derived: bytes over the measured plain read). The last column is at 8,192, 16,384, 44,352, 32,768 and 131,072 tokens.
The memory bound for DeepSeek counts the latents once; a scan reads them twice. DeepSeek at 2,048 tokens takes longer than at 4,096 (71 against 41 µs) on both
cards and only in PyTorch's graph; this is not explained, and it makes the four-card value at 8K too high.

1. **One A100, 40 or 80 GB, leaves no room at all against the wafer alone.** The GPU's scan is slower than the wafer's at every context and for every model, so
   moving a whole scan loses even with a link that takes no time (sharing one scan between the two is another matter, section 2). The 80 GB card has 31 % more
   bandwidth on the data sheet and is only 1 to 12 % faster for one conversation: a scan for one conversation is limited by the kernels around it, not by the memory.
2. **Better GPU code would not change this** for GPT-OSS and DeepSeek at 32K tokens and more: reading the cache once at the plain speed of the 80 GB card takes
   152 µs (GPT-OSS, 130K) against 30 µs for the whole scan on the wafer [derived]. For Qwen3.8 at 44K a perfect kernel would need 103 µs against 111 µs, which
   leaves 8 µs to start the GPU and cross the link twice. A smaller cache format does not open a window either: with the wafer's FP8 codes (`gpu/scan_fp8.cu`, run
   `g2-fp8-40-001`) the A100 reads half the bytes and is only 8 to 20 % faster from 28K tokens on, 187 against 207 µs at 45K, because for one conversation the
   arithmetic and not the memory limits it. What FP8 buys on the GPU is room for twice as many conversations.
3. **Four cards help Qwen3.8, if they divide the heads.** With the positions divided and the partial answers merged over NVLink (`gpu/scan_nvlink.cu`, runs
   `g2-nvlink-4x40-001/002`) the scan at 44K takes 141 µs against 111 on the wafer. With the **heads** divided, which needs no exchange between the cards
   (`gpu/users_run.cu`, run `x1-dev-004`, `data/gpu/x1-dev-004_sweep.json`), it takes **91 µs, and 103 with the messages of the network: at Qwen3.8's longest
   context four A100 are as fast as the wafer.** At 33K tokens they are slower again (81 + 12 against 88 µs). At 131K tokens four cards need 167 µs by head and
   212 by position, one card 451 [all measured]. GPT-OSS and DeepSeek stay far behind the wafer.
4. A large part of the GPU's time at short contexts is fixed: about 25 to 30 µs for the kernels of a scan of 1,000 tokens, and 5 to 8 µs more for a CPU to start it
   and see it end. A GPU that serves 16 conversations at once reaches 1,100 GB/s of KV, 76 % of a plain read: it is good at many conversations, the wafer at one.

**Against the GPU alone the room is wide.** GPU-only decoding with vLLM 0.19, one conversation, no speculation (runs `g1-qwen-2x40-001`, `g1-qwen-80-001`,
`g1-oss-40-001`, `g1-dsv2-40-001`); wafer-only from the CS-3 records:

| Model, cards | Context | GPU only, per token | Wafer only, per token | Room per round trip, R_gpu [derived] |
|---|---:|---:|---:|---:|
| Qwen3.8-27B (BF16), 2 x A100 40 GB | 1K | 23.5 ms | 2.0 ms | 1,320 µs |
| | 44K | 24.9 ms | 3.5 ms | 1,250 µs |
| | 130K | 26.8 ms | does not fit | 1,040 µs |
| Qwen3.8-27B (BF16), 1 x A100 80 GB | 1K | 34.9 ms | 2.0 ms | 2,030 µs |
| | 44K | 36.8 ms | 3.5 ms | 2,010 µs |
| | 130K | 40.1 ms | does not fit | 1,920 µs |
| GPT-OSS-20B (MXFP4), 1 x A100 40 GB | 1K | 5.0 ms | 0.48 ms | 350 µs |
| | 32K | 7.2 ms | 0.59 ms | 455 µs |
| | 130K | 13.8 ms | 0.79 ms | 816 µs |
| DeepSeek-V2-Lite (BF16), 1 x A100 40 GB | 1K | 12.5 ms | 0.56 ms | 408 µs |
| | 16K | 19.6 ms | 0.71 ms | 622 µs |

R_gpu is the round trip at which the split is as fast as the GPU alone; it uses our CUDA kernel for the split and vLLM for the baseline, so part of it is better
GPU code and not the wafer. Speculation on the GPU side (Qwen3.8's own draft layer, runs `g1-qwen-2x40-spec0..3-001`) shrinks it. DeepSeek-V2-Lite does not fit
beyond 16K tokens on one 40 GB card in vLLM.

5. **So the split buys room, not speed.** Where the context fits on the wafer, the wafer alone is fastest. Where it does not (Qwen3.8 beyond 44K), a split over a
   link with a 100 µs round trip would take about 11.7 ms per token at 130K tokens, against 26.8 ms on two A100 [composed: 1.76 ms wafer + 16 x (0.52 ms scan
   + 0.1 ms link)].
6. **The public SDK host path is too slow even for that.** It takes 1.7 ms per round trip with Qwen3.8's messages, 2.1 to 2.5 ms with the launch that a waiting
   program needs [measured, `w2-001`]: 38 to 46 ms per token at 130K, slower than two A100 40 GB (26.8 ms) and no better than one A100 80 GB (40.1 ms).

Tables: `data/derived/gpu_scan.csv`, `data/derived/breakeven_measured.csv` (`analysis/breakeven_measured.py`).

## 2. Where should the KV cache sit?

![Placement of the KV cache](../figures/placement.png)

Section 1 asked whether the whole scan can move to a GPU. That leaves the wafer's SRAM empty. The better question is how to fill the SRAM first and give the GPU
only what does not fit. Two ways, and their mix:

* **By position.** Every full-attention layer keeps some positions on the wafer and the rest on the GPU. Both scan at the same time; one partial answer per side
  is merged. The number of crossings stays (16 for Qwen3.8), but the GPU scans less and the wafer's own scan hides part of the round trip.
* **Whole layers first.** Some layers keep all their KV on the wafer and need no crossing at all. Fewer crossings, each with a longer GPU scan.

ms per token, Qwen3.8-27B at 130,000 tokens, which do not fit on one wafer [composed from measured parts, `analysis/placement.py`, `data/derived/placement.csv`]:

| Round trip of the link | All KV on the GPU | By position | Whole layers, rest on the GPU | Best mix | Best mix, four A100 |
|---:|---:|---:|---:|---:|---:|
| 10 µs | 9.2 | 7.4 | 7.5 | **7.3** | 4.0 |
| 50 µs | 9.9 | 8.1 | 8.0 | **7.8** | 4.6 |
| 100 µs | 10.7 | 8.9 | 8.5 | **8.4** | 5.3 |
| 300 µs | 13.9 | 12.1 | 10.7 | **10.6** | 7.5 |
| 1,000 µs | 25.1 | 23.3 | 18.4 | **18.3** | 15.2 |

Four A100: one node, every card holds a quarter of the heads, no exchange between the cards (`gpu/users_run.cu`); dividing by position over NVLink made the
column 0.2 to 0.7 ms longer. Two A100 40 GB alone need 26.8 ms, one A100 80 GB 40.1 ms [measured]. Two wafers would need about 3.8 ms plus two round trips
[modelled]. The GPU's part is the KV server of section 3: query in host memory, scan, answer in host memory, measured at 34 sizes (runs `g2-sweep-40-001/002`).
The round trip is therefore only the way between the machines: two Perlmutter nodes need **11 µs** for it, the SDK path to the CS-3 1,700 µs [both measured;
dotted lines in the figure].

1. **The link decides how to divide, and the rule is one line.** If the SRAM is full in both cases, the GPUs scan N (n - C) positions per token, whatever the number
   k of whole layers is. With the GPU's scan written as g(x) = f + s x the token times differ by k (R + f - w). **So a whole layer on the wafer pays as soon as one
   crossing with the start of the GPU's scan (R + f) takes longer than the wafer's own scan of that layer (w). The GPU's bandwidth cancels.** With our curves w is
   119 to 127 µs, and f is 35 to 126 µs with one A100, 47 to 71 µs with four that divide the heads (100 to 130 µs when they divide the positions over NVLink).
   A full search over k and c with the measured, not quite straight curves puts the border between 0 and 73 µs with one A100 and between 43 and 66 µs with four
   (`analysis/border.py`, `data/derived/border.csv`) [derived from measured parts].
   What "share every layer" loses against the best mix: at 10 µs at most 0.2 ms per token, at 100 µs 0.1 to 1.3 ms, at 1,000 µs 5 to 12 ms. With 57K to 130K
   tokens of context the border lies between below 0 and about 100 µs with one A100, and between 22 and about 100 µs with four A100 that divide the heads; it has
   to be computed for the case at hand.
2. **The coupled runs of section 3 agree with the rule:** the border between "by position" and "mix" lies within 3 µs of w - f with the clock as the wafer (65K:
   106 and 110 µs, formula 107; 130K: whole layers win at every delay, formula below 0), and within 7 µs with a real A100 as the front (286 to 344 µs, formula 293
   to 349) [measured, `analysis/border_coupled.py`, `data/derived/border_coupled.csv`]. Those step times were predicted before the runs; the rule was written after
   them. Section 4 tests the rule with predictions first.
3. **The same rule on other people's numbers.** Meta divided Llama-3 405B by position over two nodes (arXiv 2411.01783, Tables 7 and 8). A shared layer costs
   22 + 113 = 135 µs, a whole one 38.9 µs, so the rule says "do not share", with a loss of 12 ms per token; they measured 14 ms [derived from published numbers].
4. w contains what a layer pays for a pool with more pages than today's: one more far sub-pool of 380 pages costs about 6,000 cycles, 8 µs, per scan (516 pages
   in all; [models/qwen38/docs/kv-pages.md](../../models/qwen38/docs/kv-pages.md) section 8, run `kv-v3-hyb134-hw-001`), measured for pools alone.
5. **Below 44K tokens, where everything fits, sharing can still help** if the link is fast: at 44K tokens 8 % with one A100 and 13 % with four at 10 µs, 1 % with
   four at 50 µs, nothing beyond. Below 32K tokens nothing at all [composed].
6. **Filling the SRAM first widens the link that still beats GPUs alone** from 1.1 to 1.8 ms at 130K tokens, against two A100 40 GB [composed]. The SDK path
   (1.7 ms, 2.1 to 2.5 with a launch) is at or beyond that limit.
7. **The unknown part of the link covers the whole map.** MeshRT reports a host round trip of about 9 µs on a CS-3; we measure 1,700 µs through the SDK's copy calls.
   Which of them a real system would see is the most valuable number we do not have.
8. **A second wafer is faster than one added A100** at 65K tokens and more, whatever the link. **Four added A100 are on a par with it** at 10 µs: 3.2 against 3.7 ms
   at 65K, 4.0 against 3.8 at 130K (two wafers modelled with today's pools; with larger pools 2.9 and 3.4, [strategies.md](strategies.md)). So the argument for the
   GPU is not speed against a second wafer; it is that cards are small steps and a wafer-scale machine is a large one.

Assumed or left out: one conversation, no speculation; bigger KV pools were measured alone, and a whole wafer program with such a division does not exist; the
wafer's side of the merge. That one crossing per shared layer is enough is tested in `vdd/merge.py` and in the coupled runs below. The message is 12.3 KB each
way, or 16.4 KB out if the new token's key and value also live on the GPU.

## 3. The composition predicts coupled runs (G3, G4a, G4b)

`gpu/split_run.cu` has two processes. The *front* makes each layer's query, scans its own positions and merges; the *KV server* waits for a query on another GPU,
scans and answers. 16 layers of Qwen3.8's shape, each query depends on the answer before it, real messages. An added delay plays the link. Four placements, two
contexts (65,536 and 130,048 tokens), seven delays from 0 to 1,000 µs. First the parts alone were measured (runs `g3-local-001`, `g3-net-001`), then
`analysis/g4a_predict.py` made the predictions from them (`data/derived/g4a_prediction_*.csv`, `g4b_prediction_*.csv`), then the coupled runs started
(`g4a-001`, `g4b-001`). No number was fitted.

| Coupled run | Runs | Largest error | Median error | Best placement predicted | Whole order predicted |
|---|---:|---:|---:|---:|---:|
| two GPUs in one node | 56 | 1.5 % | 0.2 % | 14 of 14 | 14 of 14 |
| the clock as the CS-3 front, a GPU as the server, one node | 56 | 0.5 % | 0.2 % | 14 of 14 | 14 of 14 |
| two GPUs in two nodes, over Slingshot | 56 | 1.1 % | 0.3 % | 14 of 14 | 14 of 14 |
| the clock and the server in two nodes | 56 | 0.8 % | 0.2 % | 14 of 14 | 14 of 14 |

Merged answers differ from an undivided scan by at most 1.1e-3 of the largest value after 120 tokens of 16 dependent layers, which is the rounding of 16-bit
messages.

**What it shows and what not.** The formula has no hidden cost on the GPU, host and network side: starting, waiting, merging and two messages per layer add up as
in [design.md](design.md) section 4, and the rule picks the right placement. It does *not* show that a real wafer waits and continues without extra cost (W4).
The keys and values are random numbers of the right size, not a language model.

**The hops**, round trip with the message of one shared layer (12,288 B out, 12,384 B back), median of 3,000, runs `g3-local-001` and `g3-net-001`:

| | One node | Two nodes (Slingshot) |
|---|---:|---:|
| CPU to CPU | 7.2 µs | 10.7 µs |
| and one empty kernel is started and seen to end | 14.4 | 17.3 |
| and the GPU reads the message and writes an answer (two kernels) | 23.3 | 25.6 |
| the same by a kernel that stays on the GPU and polls | 22.6 | 24.7 |
| GPU memory to GPU memory, the CPU answers | 20.2 | 12.0 |
| GPU memory to GPU memory, the GPU writes the answer (one kernel) | 28.2 | **19.7** |
| 8 B, CPU to CPU | 0.9 | 6.9 |

Sending straight from GPU memory saves about 6 µs between nodes and costs 5 µs inside one (Cray MPICH, device chosen after start-up). The polling kernel is
faster for small messages only: it reads host memory four bytes at a time. Plain MPI messages; RDMA writes without MPI were not tried.

**A better GPU kernel.** The scan ran in rounds: 108 multiprocessors hold 13,824 positions per block-per-warp at once, and one position more costs a whole round.
Seven more sizes of the kernel (`g2-sweep-40-002`) made the curve smooth: about 13 % faster at 28K to 41K, 14 to 18 % at 57K to 65K and 13 to 18 % above 115K
tokens, checked against double precision. The Qwen3.8 rows of section 1 (8.7K, 16.9K, 44.2K) do not change. GPT-OSS and DeepSeek were not given the same
treatment; their margins in section 1 are factors of 5 to 13.

## 4. The border itself (X4, X4b)

![The border](../figures/border.png)

Section 3 tested step times and was made before the rule R + f > w existed. X4 tests the rule: `gpu/border_run.cu`, the clock as the wafer in front, one or four
real A100 behind (four: positions divided, partial answers over NVLink), six contexts from 57K to 130K, up to four values of k, ten added delays from 0 to
130 µs close to the predicted borders. First the parts alone (run `x4-parts-001`), then 480 step times and 36 borders were predicted
(`analysis/x4_predict.py predict`, `data/derived/x4_prediction.csv`, `x4_borders.csv`), then the runs (`x4-run-001`). Nothing was fitted.
[measured, clock as the wafer]

| | Result |
|---|---|
| 480 step times | median error 0.5 %, largest 2.0 % |
| 12 borders that lie inside the delays that were run (all with one card, 21 to 99 µs) | largest distance to the rule 5.4 µs |
| the other 24 (the border is below 0 or above 130 µs) | 21 as predicted; three with four cards were predicted at 0.1, 2.1 and 12.4 µs, and whole layers won at once |
| best k among those that were run, 120 cases | 114 predicted exactly; where the prediction took another k, the step was at most 1.7 % slower than the best |

What it is worth: step time lost against the best k, mean over the six contexts, the largest in brackets:

| Added delay | One card: share every layer | One card: as many whole layers as fit | Four cards: share every layer | Four cards: as many whole layers as fit |
|---:|---|---|---|---|
| 0 µs | 0.3 % (1.7) | 10 % (16) | 5 % (9) | 1.1 % (3) |
| 30 µs | 0.6 % (3) | 5 % (9) | 9 % (18) | 0.2 % (1) |
| 60 µs | 1.4 % (5) | 0.9 % (2.5) | 13 % (26) | 0 |
| 100 µs | 6 % (11) | 0 | 19 % (36) | 0 |
| 130 µs | 10 % (18) | 0 | 23 % (43) | 0 |

**X4b: four cards by head.** The four-card columns above belong to a server that divides the positions and merges over NVLink; its start is as long as the
wafer's scan. When the heads are divided instead (`gpu/users_run.cu`, over two nodes, requests as CUDA graphs) the start falls to 47 to 70 µs, and the border moves
to where one card has it. Again predicted first (`analysis/x4b_heads.py predict`, parts from `x1-dev-004`), runs in `x1-run-001`: 240 step times, median error
0.2 %, largest 0.6 %; 17 of 18 borders inside the delays, 30 to 97 µs, largest distance to the rule 7.9 µs, the 18th above 130 µs as predicted; the best k
predicted in 57 of 60 cases, otherwise within 0.2 %. [measured, clock as the wafer]

| Added delay (12 µs of messages come on top) | Four cards by head: share every layer | as many whole layers as fit |
|---:|---|---|
| 0 µs | 0 | 6.7 % (12) |
| 30 µs | 0 | 4.9 % (7) |
| 60 µs | 1.6 % (5) | 0.4 % (1) |
| 100 µs | 8 % (16) | 0 |
| 130 µs | 13 % (25) | 0 |

So neither habit is right everywhere, and the wrong one costs up to 16 % at a fast link (whole layers) or 18 to 25 % at 130 µs (share everything), with one card
and with four by head. The messages alone add 7 µs to every delay. For a single whole layer (k = 1) the border jumps between below 0 and above 300 µs with the
context, because the A100's scan time has steps; the rule follows if f is taken from the two sizes that really occur. Not shown: a real wafer in front (W4), and
pools with more pages, whose price is in the clock as measured for pools alone.

## 5. Several users at the same time (X2, X1)

![Users](../figures/users.png)

Until here everything was one conversation. This section asks what happens with 1 to 64 users, and compares two ways to take KV off the wafer: **only the scan**
moves (shared KV), or **whole attention layers** with a growing cache move with their projection weights (the attention-FFN split for long-context layers, AFDL;
as in SQD and NVIDIA's description of LPX). For GPT-OSS also every attention layer (AFD). `gpu/users_run.cu`, `analysis/x2_users.py`.

* **Front:** a clock that replays one wafer with its four regions. The users are divided into M groups; while a group waits for its answers, a region serves
  another group. **That a wafer works like this is assumed; none of our engines does it (W6).**
* **Behind:** one or four real A100 that answer requests in the order of arrival; messages over the network between two nodes, with 0 or 100 µs added.
  Projections are real matrix products (cuBLAS, 16 bit).
* **Both ways get everything that helps them:** as many whole layers on the wafer as fit (the rule of X4); the best M; and on four cards either a user per card,
  or the **heads of every user divided over the cards**, with the projections in four parts (tensor parallel). Heads need no exchange between the cards; the
  front adds up the four parts of the last projection, which is counted as free.
* 64K tokens per user. Program and model were tried first on a list at 32K tokens (runs `x2-dev-001..003`, `x1-dev-001..005`). What had to change there:
  groups start evenly spaced, since groups that start together lock by chance into patterns that differ by up to 34 %; requests are recorded as CUDA graphs and
  messages carried by kernels, since the copy engine let some requests wait for 1 ms; the CPU of the server is in the model.

**Two rounds, both predicted first, both passed.** X2 (`x2-run-001`): 436 runs, users over the cards only, requests started kernel by kernel: median error 0.3 %,
largest 9.0 %. X1 (`x1-run-001`): 706 runs with all of the above, median error 0.5 %, 90 % below 1.8 %, largest 6.4 %; the choice of M, k and division that the
prediction makes is at most 0.8 % slower than the best measured one. Repeated answers were bit-equal in every run. The limits fixed before were a median error
of 3 % and a largest error of 10 %. Tables: `data/derived/x2_*.csv`, `x1_*.csv`.

**The result of X1** [measured, clock as the wafer], ms per token of each user, one wafer and four A100, real network:

| Users | Qwen3.8: only the scan | whole long layers | ratio | 4 A100 alone | GPT-OSS: only the scan | whole long layers | ratio | all attention layers | 4 A100 alone |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **3.5** | 4.0 | 1.12 | 14.8 | fits on the wafer | | | | |
| 2 | **3.4** | 4.6 | 1.36 | 16.5 | fits on the wafer | | | | |
| 4 | **5.4** | 6.6 | 1.21 | 18.0 | **1.6** | 1.9 | 1.16 | 4.3 | 9.4 |
| 8 | 7.9 * | 11.5 * | 1.46 | 21.8 | **2.9** | 4.2 | 1.43 | 6.3 | 11.1 |
| 16 | 16.2 * | 20.1 * | 1.24 | 29.2 | **6.9** | 7.6 | 1.11 | 9.7 | 12.9 |
| 32 | | | | | 13.0 | 13.1 | 1.01 | 16.2 | about 19 |
| 64 | | | | | 25.1 | 24.9 | 0.99 | 29.2 | does not fit (48 users: 27) |

\* More than about 6 users of Qwen3.8 do not fit on one wafer, because of 159 MB of recurrent state each; these rows show the trend only.
"4 A100 alone": vLLM at 64K tokens per user, no wafer. Qwen3.8 on four cards (run `s1-qwen-4x40-001`); GPT-OSS measured on one card with a quarter of the users (run `s1-oss-40-003`).

1. **Against the strongest form of the whole-layer cut, moving only the scan is 1.1 to 1.4 times faster up to 16 users (1.1 to 1.5 with the rows that need more
   than one wafer), and equal from 32 users on.** With 100 µs more on the link: 1.06 to 1.5 up to 8 users, 1.05 at 16 for GPT-OSS, equal from 32 on. HELIX
   predicted equality at 32 to 64 users by simulation; FastAFD measured the other cut ahead with dozens of users per card. Both fit.
   The weaker opponent of X2 had given 1.2 to 1.6; a bound made between the two rounds (`analysis/x1_bound.py`, `data/derived/x1_bound.csv`) had put the
   strongest one at 1.0 to 1.2. The measurement lies in between.
2. **Why:** a request with projections costs about 170 µs more for Qwen3.8 on one card and about 55 µs with the projections in four parts; for GPT-OSS 55 and
   30 µs. Requests that carry only a query have no such part.
3. **Against GPUs alone** one wafer with the same four cards is 4.2 times faster for one user of Qwen3.8, 3.3 times for four, 5.7 times for four users of GPT-OSS,
   1.9 times for sixteen and about 1.4 times for 32. Beyond that the HBM decides for everybody.
4. Two users of Qwen3.8 are as fast as one: while one waits for the cards, the wafer serves the other.

Not in it: a real wafer (W4, W6), speculation, agent traffic with pauses, contexts other than 32K and 64K, contexts of different lengths, newer GPUs.

## 6. Prefill on a GPU, decoding on the wafer (V1, V2), GPT-OSS-20B

An A100 at NERSC read the prompt, the state went over the network into a CS-3 at ALCF, and the wafer answered: all 200 tokens equal to the wafer's own answers for
prompts of 85, 8,000 and 32,000 tokens [measured on a CS-3, run `v2-001`]. Details, the self transfer V1 and every stage time: [state-transfer.md](state-transfer.md).

| Prompt | The wafer reads it itself | Wall clock of every stage, as run | vLLM prefill, one A100 40 GB | Virtual: 100 Gb/s, then the SDK path | Virtual: 100 Gb/s into the wafer's memory |
|---:|---:|---:|---:|---:|---:|
| 8,000 | 0.98 s | 65 s | 0.53 s | 22 s | **0.53 s** |
| 32,000 | 4.2 s | 190 s | 4.2 s | 21 s | 4.2 s |
| 130,000 | 20.6 s | | 48.5 s | 50 s | 48.5 s |

Wall clock [measured]: Hugging Face prefill, files, relay through a laptop logged in to both sites, conversion, SDK copies; nothing was tuned. Virtual [composed]:
vLLM's measured time to the first token (`g1-oss-40-001`), an assumed link, and for the SDK path the measured 21 to 24.5 s of loading.
`data/derived/virtual_system.csv` (`analysis/virtual_system.py`).

* The state transfer is correct. The time is dominated by things that are not the link: the SDK load sends the whole KV pool, 3.36 GB, whatever the context.
* **For GPT-OSS on our engine one A100 is not a useful prefill partner even with a perfect link.** It is faster than the wafer's own reading at 8K tokens, equal at
  32K, and 2.4 times slower at 130K. The same holds for agents: 9.7K new tokens after 58K old ones take 3.5 s on the A100 and 1.6 s on the wafer
  ([sizing.md](sizing.md)). A reason for GPU prefill that this does not measure: it frees the wafer for decoding, which needs several conversations at once to show.
* Qwen3.8 is the better case: vLLM on two A100 40 GB reads 8K tokens in 1.1 s and 44K in 7.1 s; the wafer needs 4.2 s for 8K and 25.9 s for 40K [measured]. The
  state transfer for Qwen3.8 (V4) is not built.
