# No split, prefill-decode, attention-FFN, or a shared KV cache?

An attention-FFN split may be slower than a pure prefill-decode split, but it may need fewer wafers, or serve more users and longer contexts. This page puts the
ways to use wafers and GPUs side by side for decoding: speed per user, number of machines, users and contexts. Script `analysis/strategies.py`, table
`data/derived/strategies.csv` (links of 10, 30 and 100 µs, 1 to 64 users, 32K to 130K tokens), figure `figures/strategies`.

**Labels.** GPU parts, link and wafer parts are measured; putting them together is **composed**. The composition was checked against coupled runs
([results.md](results.md) sections 3 to 5, with a clock as the wafer). Several users on one wafer, and layers divided over several wafers, are **not built** in
our engines: **modelled**.

![The ways side by side](../figures/strategies.png)

## 1. What each one is

| | On the wafers | On the GPUs | What crosses, how often | Who does it |
|---|---|---|---|---|
| **No split** | nothing, or everything | everything, or nothing | nothing | everybody |
| **Prefill-decode (PD), full copies** | weights and all KV; every wafer is a whole model | reading of prompts | the KV of a prompt, once per call (0.2 to 4 GB) | named by Cerebras with GPU partners; Groq LPX; Trainium3SR |
| **PD, layers divided** | the same, but the layers lie on several wafers, so each layer has more room for KV | reading of prompts | the same, and one hidden vector per wafer border and token | MeshRT (two to eight wafers) |
| **All attention on GPUs (AFD)** | FFN layers | every attention layer: weights, all KV, recurrent states | a hidden vector there and back in every layer: 64 or 24 times per token | MegaScale-Infer, Step-3, FastAFD (GPU to GPU) |
| **Long-context attention on GPUs (AFDL)** | FFN, window and recurrent layers | attention layers with a growing cache, with their weights | the same, 16 or 12 times per token | SQD; NVIDIA's description of LPX |
| **Shared KV** (the placement of [design.md](design.md)) | all weights, as much KV as fits | the rest of the KV, only the scan | a query and a partial answer, at most 16 or 12 times per token | scan only, between GPUs: FastDecode, Lamina, KernelFlume; with a wafer: none found |

PD goes together with each of the others: if GPUs read the prompt, the last three save most of the transfer, because the KV cache already lies on GPUs.

## 2. Numbers, 64K tokens of context per user, link 10 µs

ms per token of each user, and the machines it takes. A range reaches from "everything overlaps" to "nothing overlaps". [M] measured; the rest composed or
modelled as above.

| | Qwen3.8-27B, 1 user | 4 users | 16 users | 64 users |
|---|---|---|---|---|
| GPUs alone | 4 A100: 14.8 [M] | 4 A100: 18.0 [M] | 4 A100: 29.2 [M] | not measured |
| PD, layers divided | **2 wafers: 2.9** | **2 wafers: 2.9 to 4.0** | **3 wafers: 4.3 to 7.3** | 7 wafers: 8.1 to 11.5 |
| Shared KV | 1 wafer + 1 A100: 3.9 | 1 wafer + 4 A100: 3.9 to 7.0 | 3 wafers + 12 A100: 7.7 to 11.7 | 11 wafers + 44 A100: 7.7 to 11.7 |
| AFDL | 1 wafer + 1 A100: 8.8 | 1 wafer + 4 A100: 7.3 to 10.0 | 3 wafers + 12 A100: 11.2 to 14.5 | 11 wafers + 44 A100: 11.2 to 14.5 |
| AFD | 1 wafer + 1 A100: 19.9 | 1 wafer + 4 A100: 18 to 22 | 1 wafer + 4 A100: 32 to 45 | does not fit |

| | GPT-OSS-20B, 1 user | 4 users | 16 users | 64 users |
|---|---|---|---|---|
| GPUs alone | 1 A100: 9.4 [M] | 1 A100: 12.9 [M] | 12 users on 1 A100: 25 to 27 [M] | |
| PD, full copies | 1 wafer: 0.6 [M] | 2 wafers: 0.6 [M] | 8 wafers: 0.6 [M] | 32 wafers: 0.6 [M] |
| PD, layers divided | not needed | 2 wafers: 0.7 to 0.9 | **4 wafers: 0.7 to 1.3** | 13 wafers: 1.0 to 1.7 |
| Shared KV | not needed | **1 wafer + 4 A100: 1.4 to 2.1** | **1 wafer + 4 A100: 5.8 to 7.7** | 1 wafer + 4 A100: 23 to 30 |
| AFDL | not needed | 1 wafer + 4 A100: 3.0 to 3.6 | 1 wafer + 4 A100: 7.4 to 9.0 | 1 wafer + 4 A100: 25 to 31 |
| AFD | 1 wafer + 1 A100: 4.3 | 1 wafer + 4 A100: 3.8 to 5.0 | 1 wafer + 4 A100: 8.1 to 12.0 | 1 wafer + 4 A100: 26 to 40 |

**Measured since, for one wafer and four A100** (X1, real cards and network, a clock as the wafer; [results.md](results.md) section 5). Shared KV lies in the
ranges above: Qwen3.8 3.5 ms with one user and 5.4 with four; GPT-OSS 1.6, 6.9 and 25.1 with 4, 16 and 64. **AFDL is better than this table says for few users**,
because it may also keep whole layers on the wafer and divide its projections over the four cards: 4.0 ms instead of 6.4 (four cards) for one user of Qwen3.8,
6.6 instead of 7.3 to 10.0 for four, 1.9 instead of 3.0 to 3.6 for four users of GPT-OSS. Where the two disagree, the measured numbers count.

**The link.** From 10 to 100 µs, shared KV and AFDL lose 1.1 to 1.5 ms per token, AFD 2.2 to 5.8, PD with divided layers 0.2 to 0.7 (up to 2.6 for 13 wafers).
Published crossings inside a serving system take 30 to 190 µs, so the 100 µs rows of `data/derived/strategies.csv` are not a worst case.

## 3. What it says

1. **Taking KV off the wafer saves wafers, and it costs speed.** GPT-OSS-20B, 16 users at 64K: 4 to 8 wafers with all KV on them and about 1 ms per token, or 1
   wafer and 4 A100 with 6 to 9 ms.
2. **PD is the fastest wherever wafers are allowed to grow.** With divided layers two wafers hold Qwen3.8 even at 130K tokens and write in 3.4 ms [modelled]. Our
   one-wafer program stops at 44K; that is a limit of the program, not of PD.
3. **Shared KV has a band, not a whole field.** It pays when the KV of all users is larger than one wafer holds, but the HBM bandwidth per user is still enough:
   * one to about four users per wafer with Qwen3.8 (it saves the second wafer; above that the 159 MB of recurrent state per user fill the wafers, and three
     wafers alone beat three wafers with twelve cards);
   * about four to sixteen users per wafer with GPT-OSS (it saves one to three wafers of the divided layout).
   At 64 users the HBM decides everything: 23 to 30 ms, and the measured 12 users per card at 25 to 27 ms need no wafer at all.
4. **Moving only the scan beats moving whole long-context attention layers for few users, and the gain ends at about 32** [measured, clock as the wafer, X1,
   `figures/users`]. The opponent got everything we could think of: whole layers on the wafer, projections divided over the four cards, the best number of groups.
   One wafer, four A100: Qwen3.8 1.1, 1.4 and 1.2 times with 1, 2 and 4 users; GPT-OSS 1.2, 1.4, 1.1, 1.0 and 1.0 times with 4, 8, 16, 32 and 64.
   The reason is measured: the projections cost a card the same for 1 and for 64 users, about 170 µs for a full-attention layer of Qwen3.8 on one card and 55 µs
   in four parts, 55 and 30 µs for one of GPT-OSS. FastAFD measured the other end of the same curve: with dozens of users per GPU the scan-only cut reaches 0.68 to
   0.78 of the throughput of the whole-layer cut. HELIX predicted equality at 32 to 64 users by simulation.
5. **Moving every attention layer (AFD) is the weakest choice for a hybrid model**: 14 ms per token of projections and recurrent states before any KV is scanned.
   For Qwen3.8 it loses against four A100 alone. For GPT-OSS it is 1.1 to 2.6 times slower than shared KV.
6. **Four cards are worth more than two, if they divide the heads.** The scan of one Qwen3.8 layer at 131K tokens takes 451 µs on one A100 and 167 µs on four
   with a quarter of the heads each: 2.7 times, without any exchange between the cards. Divided by position, with the partial answers merged over NVLink, it was
   212 µs. At 33K tokens 81 against 153 µs [measured, `gpu/users_run.cu`, `gpu/scan_nvlink.cu`].
7. **When the SRAM holds only a part, one comparison says how to fill it.** A whole layer on the wafer pays as soon as one crossing with the start of the GPU's
   scan (R + f) takes longer than the wafer's scan of the layer (w); the GPU's bandwidth cancels ([results.md](results.md) section 2). With 57K to 130K tokens the
   border lies between below 0 and about 100 µs with one A100, and between 22 and about 100 µs with four A100 that divide the heads.
8. **Shared KV is the smallest installation for long conversations above GPU speed, not the most efficient one.** With rated power (23 kW per CS-3 as an
   analyst reports it, 0.81 kW per A100 with its share of a DGX; readers of prompts not counted) and 64K tokens: Qwen3.8, 16 users: GPUs alone 169 tokens/s per
   kW, three wafers with divided layers 32 to 54, shared KV 17 to 26. GPT-OSS, 16 users: four wafers 130 to 250, shared KV 79 to 105 [derived: `tokens_per_s_all`
   of `data/derived/strategies.csv` over 23 kW per wafer plus 0.81 kW per A100]. So the result is the rule and its limits, not a winner.

| | Strong when | Weak when |
|---|---|---|
| GPUs alone | many users, if 20 to 70 tokens/s each is enough; the cheapest way to hold KV; one kind of machine that can change its role | the speed of one user. On A100 at most about 70 tokens/s (Qwen3.8) or 140 (GPT-OSS); newer GPUs are faster |
| PD | speed per user above everything | wafers grow with users times context; readers and writers cannot swap roles, and the ratio of reading to writing moves within a day; the KV of a waiting request must wait on the GPU, not hold SRAM |
| AFDL, AFD | many users per machine; models with little attention weight | projections and states are read from HBM for every token; AFD has one crossing per layer, so it needs a link of a few µs |
| Shared KV | contexts or users beyond the SRAM, 100 to 500 tokens/s each, few wafers | many users with a large recurrent state; many users at all, since GPU bandwidth bounds users times context times speed |

## 4. What is assumed, and what would remove it

| Assumption | Experiment | State |
|---|---|---|
| Attention layers without the scan: BF16 matrices in PyTorch graphs, one card; users divided over the cards | run `g2-mixer-40-001`; X1 for the projections divided over four cards | measured; the tables of section 2 use the first, the measured lines below them the second |
| Four cards, heads divided | `x1-dev-004` (sweep) | measured for both models |
| Several users at once lie between "nothing overlaps" and "everything overlaps" | X2: coupled runs with 1 to 64 users, a clock that replays the wafer's four regions, real cards, real network | done: 436 runs, median error 0.3 % |
| A wafer interleaves users at all | W6 on the CS-3; MeshRT shows that it can be done | not built |
| Layers divided over wafers: our scan and token times, one crossing per border | none; MeshRT's published numbers on four wafers are the closest check | modelled |
| Newer GPUs | X3: a start term and a byte term, not a scaling with memory bandwidth (FastAFD's profiles on GB200 show 59 to 120 µs per layer for projections, norms and routing, nearly the same for every batch) | not done |

The A100 SXM4 is three generations old. NVLink connects GPUs to each other; no public product connects it to a WSE-3.
