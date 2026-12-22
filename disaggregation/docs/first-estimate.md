# The first estimate (before any GPU measurement)

This estimate was made on the morning of 4 December 2026, before the GPU measurements of [results.md](results.md). It is kept as it was made, because the difference
is a result: it took memory bandwidth as the GPU's time, and the real scans turned out 1.5 to 8 times slower at 8,000 tokens and more, which turned the sign of the
Qwen3.8 result on one card. Reproduce with `python3 analysis/extract_wafer.py && python3 analysis/breakeven.py && python3 analysis/plot_breakeven.py`; all values
are in `data/derived/breakeven.csv`.

**Status of the numbers.** Wafer times: measured on a CS-3, or derived from such measurements ([wafer-data.md](wafer-data.md)). GPU times: **not measured**; lower
bounds, the bytes that have to be read divided by the peak memory bandwidth. Link: one unknown, the round trip R. Nothing here is a measurement of a coupled system.

![Round-trip allowance against context](../figures/breakeven.png)

## 1. The question as two break-even values

A split decode step replaces some work on the wafer by "send, let the GPU work, receive". With N round trips per step:

    T_split = T_wafer - (wafer time of the moved work) + (GPU time of the moved work) + N R

It can be compared with two things, and the answers are very different.

* **R_wafer**, equal speed with everything on the wafer: `R_wafer = (wafer time - GPU time of the moved work) / N`. This counts when the context fits on the wafer.
* **R_gpu**, equal speed with everything on the GPU: `R_gpu = (T_gpu - T_split without the link) / N`. This is the only one that counts when the context does not
  fit on the wafer, or when many long conversations have to be held.

R includes everything between the PE that owns the vector and the PE that needs the answer, except the GPU's memory read: hops to the wafer's edge, the network
card, the network, waking the GPU, and the way back.

Two ways to cut split e:

* **scan**: only the KV scan moves. The wafer computes q, k and v and sends them; the GPU returns the attended value. The GPU reads no weights. FastAFD calls the
  same cut on GPUs "core attention disaggregation"; Lamina uses it too.
* **block**: the whole attention block moves, only the hidden vector crosses. With one conversation per step the GPU must also read the projection weights.

## 2. Results for one conversation, no speculation

Microseconds per round trip. "1 A100" is one 80 GB card (2,039 GB/s). "4 A100" is one Perlmutter node with the scan spread ideally and free traffic between the
cards, which no real node reaches.

**Split e, cut "scan"**

| Model (N) | Context | Wafer scan replaced | R_wafer, 1 A100 | R_wafer, 4 A100 | R_gpu, 1 A100 | R_gpu, 4 A100 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B (16) | 1.5K | 17.3 | 14 | 17 | 714 | 96 |
| | 16.9K | 52.2 | 18 | 44 | 714 | 96 |
| | 44.2K | 111.3 | **23** | **89** | **714** | **96** |
| GPT-OSS-20B (12) | 0.9K | 6.7 | 6 | 6 | 118 | 4 |
| | 8.3K | 9.2 | 1 | 7 | 117 | 4 |
| | 32K | 14.4 | **-18** | 6 | 117 | 3 |
| | 130K | 30.3 | **-101** | -2 | 116 | 3 |
| DeepSeek-V2-Lite (27) | 0.5K | 4.2 | 4 | 4 | 72 | 6 |
| | 16K | 9.5 | 1 | 7 | 72 | 6 |
| | 130K | 34.3 | **-39** | 16 | 72 | 6 |

Negative: even a link without any latency makes the step slower than the wafer alone, because reading the KV from HBM already takes longer than the wafer's own
scan. On one A100 this starts at about 9,400 tokens for GPT-OSS and 17,500 for DeepSeek.

**Split e, cut "block"** is worse with one conversation per step: reading the projection weights costs the A100 at least 51 / 26 / 14 µs per layer (Qwen / GPT-OSS
/ DeepSeek), so R_wafer on one A100 is negative at every context and for every model. It only becomes reasonable when many conversations share the weight read.

**Split d, attention on the GPU, FFN or experts on the wafer** (cut "block", N = number of layers):

| Model (N) | Context | R_wafer, 1 A100 | R_wafer if the GPU were infinitely fast | R_gpu, 1 A100 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B (64) | 44K | -37 | 43 | 136 |
| GPT-OSS-20B (24) | 130K | -69 | 22 | 39 |
| DeepSeek-V2-Lite (27) | 130K | -44 | 43 | 68 |

The middle column is the hard limit: **with any GPU, a per-layer attention-FFN split of these three models has at most 10 to 43 µs per round trip** before it is
slower than the wafer alone.

## 3. The same on 40 GB cards

Perlmutter's 40 GB A100s read memory at 1,555 GB/s instead of 2,039. Split e, cut "scan", µs per round trip:

| Model | Context | R_wafer, 1 card: 40 / 80 GB | R_wafer, 4 cards: 40 / 80 GB | R_gpu, 1 card: 40 / 80 GB | R_gpu, 4 cards: 40 / 80 GB |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B | 1.5K | 13 / 14 | 16 / 17 | 971 / 714 | 160 / 96 |
| | 16.9K | 8 / 18 | 41 / 44 | 971 / 714 | 160 / 96 |
| | 44.2K | **-5 / 23** | 82 / 89 | 971 / 714 | 160 / 96 |
| GPT-OSS-20B | 8.3K | -2 / 1 | 7 / 7 | 164 / 117 | 15 / 4 |
| | 130K | -141 / -101 | -13 / -2 | 163 / 116 | 14 / 3 |
| DeepSeek-V2-Lite | 130K | -62 / -39 | 10 / 16 | 100 / 72 | 13 / 6 |

A slower GPU makes the split look worse against the wafer and better against the GPU. On one 40 GB card even Qwen3.8 loses its gain from about 33,000 tokens on.
(R_gpu on one 40 GB card assumes the Qwen weights fit at one byte each, 29 GB; in BF16 they do not.)

## 4. What the real links offer

| Link | Round trip | Source |
|---|---:|---|
| The SDK host path to the CS-3 | 1,250 to 1,350 µs | measured, ours ([wafer-data.md](wafer-data.md) section 3) |
| B200 to B200, one-sided put and doorbell, inside a serving step | 65 to 131 µs | SQD, arXiv 2609.13134 |
| GPU to GPU over 400 Gb/s RoCE, small message | 33 µs (NCCL: 67) | Lamina, arXiv 2405.01814 |
| CS-3 to CS-3, two-layer switched network, one way | about 5 µs | an analyst's report, secondary source |
| GPU to CS-3 | **nothing published** | |
| On the wafer alone: hops to the edge and back, plus serialising the message | 3 to 18 µs | derived: 2 x 400 to 2 x 1,170 hops = 2.5 to 7.3 µs; message 11 µs (Qwen), 7 µs (GPT-OSS), 14 µs (DeepSeek) on one lane, an eighth on eight lanes |

## 5. What followed from it

1. **Against the wafer alone, the split is a speed gain only where the wafer is short of KV area.** Qwen3.8 gives 5.5 % of the wafer to the KV cache, so its scan is
   slow enough that four A100 would leave up to 89 µs per crossing at 44K. GPT-OSS and DeepSeek give 36 % and 29 %; their scans beat one A100's memory beyond 9K and
   18K tokens, where no link helps, and four ideal A100 leave at most 7 and 16 µs. This is a property of the *placement* as much as of the model.
2. **Against the GPU alone, the room does not depend on the context.** In the model the KV scan is on the GPU in both cases and cancels, leaving
   `R_gpu = (time to read the weights from HBM - wafer time without the scan) / N`. For Qwen3.8 on one A100 this is 714 µs, for GPT-OSS 117 µs and for DeepSeek
   72 µs. Four ideal A100 bring it to 96, 4 and 6 µs. (The measurements later showed that this holds for Qwen3.8 but not for GPT-OSS, whose GPU-only time grows
   with the context in vLLM.)
3. **The real reason for the split is room, not speed.** Qwen3.8 at 131,072 tokens does not fit on the wafer at all. The model gives 6.5 ms per token with one A100
   and R = 33 µs (1.76 ms wafer + 4.2 ms HBM read + 0.5 ms link), against at least 17.4 ms on one A100 alone. With four ideal A100: 3.3 ms against 4.4 ms.
4. **The SDK path cannot couple the two per layer.** At 1.3 ms per round trip, 16 crossings add about 21 ms per token.
5. **Cooperation per block of tokens can live with such a link.** If GPT-OSS-20B drafts on the wafer (482 µs per token, measured) and a larger model checks on GPUs,
   then compared with the same drafter on one A100 (at least 1,817 µs per token) the room per check is 5.3 ms for 4 drafts and 10.7 ms for 8. This says only that
   the link is not the obstacle; acceptance is in [bigmodel.md](bigmodel.md).
6. **Throughput needs bandwidth, not only latency.** At its pipelined rate (measured while reading prompts) the GPT-OSS wafer would need 26.6 TB/s of KV reading at
   130K tokens, 13 A100; DeepSeek 12.7; Qwen3.8 at 44K 2.2. One wafer needs a rack of GPUs behind it to stay busy at long context.

## 6. Speculation inside the split

Qwen3.8 verifies 2.67 tokens per pass [measured]. Positions enter the four regions one after the other, so the wafer part of a pass grows by
1 + (2.67 - 1) / 4 = 1.42, while a GPU verifies all positions in one pass. If a region waits for the link (as the present engine would):

* R_wafer does not change; both sides of the comparison grow by the same factor;
* R_gpu shrinks: 714 -> 466 to 445 µs on one A100, 96 -> 34 to 29 µs on four. The GPU-only side is not charged for drafting here.

If a region could work on another position while one waits for the GPU, the room would be up to 1.42 times larger. That needs a new region protocol.

## 7. Every assumption, and which way it pushes

| # | Assumption | Effect |
|---|---|---|
| A1 | GPU time = bytes / peak HBM bandwidth; no compute, no launch, 100 % efficiency | R_wafer too large. R_gpu too small, as long as the scan is not slower in the split than on the GPU alone |
| A2 | Four A100 shard ideally, traffic between them is free | R_wafer too large, R_gpu too small |
| A3 | Qwen3.8 KV on the GPU is BF16 (4,096 B per position and layer); the wafer stores FP8 (2,112 B) | with FP8 on the GPU, R_wafer at 44K on one A100 would be 66 instead of 23 µs |
| A4 | Qwen3.8 weights are read once per token at one byte each (the FP8 checkpoint). The A100 has no FP8 arithmetic; BF16 would double it | R_gpu too small |
| A5 | Mixture-of-experts models read only the active experts | R_gpu too small |
| A6 | Wafer blocks that stay keep their measured time, and removing the KV pool changes nothing else | unknown; freed area could also shorten paths |
| A7 | KV scan share of the Qwen block (block - 12,100) and of the DeepSeek block (block - 6,413) | a few µs; the DeepSeek value rests on a simulator number |
| A8 | Qwen attention block in the 44K program derived from whole-token times | up to 7 % at the one depth that was measured directly |
| A9 | One crossing at a time per conversation, nothing hidden behind other work | R too small for throughput with several conversations |
| A10 | The batch is one conversation | says nothing about cost or energy |
