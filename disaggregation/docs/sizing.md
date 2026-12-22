# When to add a GPU, when to add a WSE-3

People who build clusters for many users and long contexts ask when to add a GPU and when to add a wafer, and how GPU servers, wafers, CPU sandboxes for
tool-using agents and the networks between them fit together. Sections 1 to 5 give a first-order answer, **modelled** from our measured parts and the published
averages of a real agent trace (`analysis/sizing.py`, `data/derived/sizing.csv`): no queueing, no price, no energy, no speculation. They show which resource runs
out first; they do not size a product. Section 6 is the simulation S1, whose GPU part was validated against real vLLM runs. Labels as in the
[README](../README.md#labels).

## 1. Five things can run out, and each has its own remedy

| What runs out | How you see it | Add | Do not add |
|---|---|---|---|
| **SRAM for the weights** | the model does not fit on the wafers you have | a wafer. The weights are read for every token, so they must sit in SRAM to be fast | a GPU: every token would cross the link with it |
| **Room for the KV of conversations that are being written** | a conversation is longer than the wafer's KV area (44K tokens for Qwen3.8 on our engine) | a GPU on the same network, round trip below about 100 µs, if about 100 to 250 tokens/s per user are enough; a wafer if more is wanted | CPU memory: too slow to be scanned for every token |
| **Time to read new input** (prompts, files, tool output) | the wafer is busy but writes little | GPUs that read and hand over the new KV (split c), **if they read faster than the wafer with a long cache**; that depends on the model (section 3) | GPUs without measuring that first |
| **Time to write tokens** | conversations wait for their turn | a wafer, if each must be fast; GPUs with large batches, if 20 to 40 tokens/s per user are enough | |
| **Room for conversations that wait** (the user thinks, a tool runs) | memory full, machines idle | CPU memory or disks | GPU or wafer memory |

CPU sandboxes for tools are a sixth resource. They exchange only text with the model, so any network is good enough, and they are sized by the number of running
tools and their memory, independently of everything above.

## 2. One number per memory: how often can it be read completely?

Writing one token means reading the whole KV cache of that conversation once. A conversation that wants r tokens/s needs its KV read r times per second. A memory
that can be read completely only ρ times per second can be filled with active conversations only while r < ρ.

| Memory | Complete reads per second | Source |
|---|---:|---|
| A100 40 GB | about 32 | our scan for several conversations, 1,107 GB/s over 35 GB [measured rate, assumed share for KV] |
| A100 80 GB | about 19 | 1,398 GB/s over 74 GB |
| WSE-3, KV pool of Qwen3.8 | about 500 | 16 scans at full depth [measured], larger pool assumed |
| WSE-3, KV pool of GPT-OSS | about 2,700 | 12 scans of 30 µs [measured] |

**Rule of thumb:** up to about 20 to 30 tokens/s per active conversation, GPU memory is limited by its size and is the natural place. Above that, part of every
GPU has to stay empty, and the number of cards grows with the speed users want. One wafer used only for KV, filled as densely as our Qwen3.8 pool (810K positions,
about 12 conversations of the trace's average length), would replace [modelled]:

| Tokens/s per active conversation | A100 40 GB | A100 80 GB |
|---:|---:|---:|
| 10 to 20 | 1.5 | 0.7 to 0.8 |
| 50 | 2.4 | 1.9 |
| 100 | 4.8 | 3.8 |
| 200 | 9.6 | 7.6 |
| 400 | 19 | 15 |

Put the price of a wafer and of a card beside this table and it answers the question for one's own case. There is no public price of a CS-3, and none is guessed
here. This is the old "five-minute rule" of databases (how often must data be used to deserve the faster memory), with tokens per second instead of minutes; it
has been applied to KV caches between GPU memory and slower tiers (arXiv 2411.07447, 2511.03944). We found no version with on-chip SRAM.

## 3. Agents read much more than they write

GitHub Copilot sessions, June 2026, 9.3 million model calls (Azure Public Dataset, CC BY 4.0; arXiv 2608.00101). Average call: prompt 67.9K tokens, of which
9.7K are not in the cache, and 528 tokens written. Median prompt 61K.

* **The median call is already longer than what our Qwen3.8 engine keeps on one wafer** (44K). The placement question is the normal case for agents, not a corner.
* Reading to writing is 18 to 1. One call of average size, one conversation at a time. GPU numbers measured with vLLM at the right lengths: 9,728 new tokens after
  58,112 old ones, then writing at 64K tokens (`gpu/vllm_serve.py`, runs `s1-oss-40-002..004`, `s1-qwen-4x40-001/002`).

| | Wafer reads | Wafer writes | Reading's share of the wafer's time | GPUs read | GPUs write | Call: wafer reads and writes | Call: GPUs read, wafer writes | Call: GPUs alone |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B, wafer with one A100 for the KV that does not fit (10 µs link); GPUs: four A100 40 GB | 6.5 s | 2.1 s | 76 % | **1.1 s** | 7.8 s | 8.6 s | **3.2 s** | 9.0 s |
| GPT-OSS-20B, wafer alone; GPU: one A100 40 GB | **1.6 s** | 0.3 s | 82 % | 3.5 s | 5.0 s | **2.0 s** | 3.9 s | 8.5 s |

**Whether a GPU should read depends on the model.** For Qwen3.8 four A100 read 5.8 times faster than our wafer engine and free three quarters of its time. For
GPT-OSS one A100 is 2.2 times *slower* than the wafer, because every new token still attends to 58K old ones; with an 8K prompt from empty it had looked 2 times
faster. Four A100 for GPT-OSS were not measured. Not counted: moving the new KV to the wafer (9.7K tokens of Qwen3.8 are about 0.33 GB: 26 ms at 100 Gb/s,
1.6 s through the SDK path).

**What GPUs do with many conversations** (64K tokens each, all writing, vLLM, no speculation) [measured]:

| Conversations | Qwen3.8-27B, four A100 40 GB: ms per token of each / tokens/s together | GPT-OSS-20B, one A100 40 GB |
|---:|---:|---:|
| 1 | 14.8 / 67 | 9.4 / 106 |
| 4 | 18.0 / 222 | 13.2 / 303 |
| 8 | 21.7 / 368 | 21.4 / 374 |
| 12 | | 25.3 / 474 (16 do not fit) |
| 16 | 29.2 / 548 | |

So a node of four A100 serves 16 long Qwen3.8 conversations at 34 tokens/s each. The wafer with one A100 writes for one conversation at about 250 tokens/s.

## 4. One hundred sessions, a first look (Qwen3.8)

Average load only, no queues and no bursts, so real machines need more [modelled]. Between two calls of a session 46 s pass on average: 11 s after a tool (median
1.3 s, 91 % of the calls) and 385 s after the user (median 150 s), computed over 1.77 million calls of the trace with pauses over an hour cut off.

| | GPUs read, wafers write | GPU nodes alone |
|---|---:|---:|
| A call takes | 3.2 s | 16.5 s |
| Sessions in a call at one time | 6 | 26 |
| Busy wafers (each with one A100 for the overflow) | 4.2 with one conversation at a time; 1.0 with four [not built] | 0 |
| Busy nodes of four A100, reading | 2.3 | 1.8 |
| Busy nodes of four A100, writing | 0 | 1.5 |

* **What the wafers buy is the speed of the agent's loop**, five times here, not cheaper tokens: three to four GPU nodes carry the same 100 sessions. A turn of 8
  calls takes half a minute instead of more than two.
* **How many conversations one wafer can interleave decides its side of the comparison.** Our engines serve one. The wafer reads prompts four times as fast as it
  writes (GPT-OSS at short context: 8,315 positions/s against 2,080 tokens/s), because four regions work on four positions at once, so about 4 is the upper bound
  for interleaving on the present floorplan [derived]. Whether it can be reached needs W6.
* The KV of all 100 sessions: 445 GB in 16 bit. Most of them wait at any time, so it belongs in CPU memory and comes back for a call.

## 5. Which network for which job

| Job | What counts | What is needed | Measured |
|---|---|---|---|
| A layer's scan on another machine, 16 times per token | round trip | below about 100 µs, better 10 | 11 µs between two Perlmutter nodes; 1.7 ms on the SDK path to the CS-3 |
| Handing over the KV of what a GPU has read, once per call | bandwidth | 0.3 GB per call: 100 Gb/s are enough | 21 to 24.5 s through the SDK for the whole GPT-OSS pool |
| Waking a parked session | bandwidth | 4 GB from CPU memory: about 0.2 s over PCIe 4 [not measured] | |
| Tools, users | nothing special | milliseconds are fine | |

## 6. S1: a simulation for "what to add next"

**Question.** Up to which load does a given set of machines keep its promises to agents, and which machine should be added next?

**Workloads: three public traces** (lengths, cache hits and times; no text). `data/get_traces.sh` fetches them at pinned versions with checksums;
`sim/traces.py` turns them into a small format.

| Trace | What | Calls | Licence |
|---|---|---:|---|
| TraceLab v0.0.2 (arXiv 2606.30560) | coding agents, 43 developers, 4,265 sessions; about 119K tokens of history per call (median) | 357K | CC BY 4.0 |
| GitHub Copilot, one weekday (arXiv 2608.00101) | production sample, 301K sessions; 61K tokens (median) | 9.3M (whole data set) | CC BY 4.0 |
| ToolAgent (Mooncake, FAST '25) | general agents with tools, one hour; 8.6K tokens (mean) | 23.6K | Apache 2.0 (repository) |

Calls longer than the model allows (131K for GPT-OSS-20B, 262K for Qwen3.8-27B) are left out. `sim/loads*/` hold the loads that were run: sequences of call
lengths and gaps sampled from these traces (derived data; the traces' licences and attributions apply).

**Load.** A session keeps the order of its calls and the gaps that tools and the user left; the next call is sent only after the last one has ended. Only the starts
of sessions vary. ToolAgent has no session numbers; its calls come at their recorded times, scaled.

**Promises.** The form is SMetric's (arXiv 2607.08565): a limit on the time to the first token that grows with the prompt, and a limit on the time per output
token; `sim/cluster.py` uses TTFT ≤ 2 s + 1 s per 1,000 new tokens and TPOT ≤ 5, 10, 20 or 50 ms, because the choice between GPU and wafer turns on that number.
A load is carried if 90 % of the calls meet both.

| Configuration | Wafers | GPUs |
|---|---|---|
| G | none | read and write in batches (vLLM-like); caches that no longer fit are read again |
| G+ | none | as G, but such caches come back from the node's CPU memory |
| W | read and write; for Qwen3.8 each with one A100 for the KV that does not fit | |
| R | write | one node reads the prompts and hands over the new KV |

**Simulation.** Discrete events, a few hundred lines of Python (`sim/engine.py`, `sim/cluster.py`). Service times are tables of our measurements, interpolated and
never extrapolated: reading and writing on the wafer by context; reading and writing on GPUs by context and number of conversations; the placement rule; a link
model for the KV that moves [assumed: 100 Gb/s between machines, 20 GB/s per GPU from CPU memory]. Several conversations on a wafer: 1 (what our engines do) or
4 (the derived upper bound, not built).

**Validation of the GPU part.** Configuration G was run for real with vLLM on Perlmutter (`gpu/replay_vllm.py`), loads predicted by the simulation and written
down before each run (`sim/validate.py`). Accepted if the median over the loads of the absolute error of mean TTFT, mean TPOT and mean time of a call is at most
10 %; P99 reported whatever it is.

| Version of the server model | Loads | Median error over the loads: TTFT, TPOT, time of a call (means) | Largest | Verdict |
|---|---|---|---|---|
| 1 | 20 (`sim/loads/`, runs `s1-replay-*-001`) | about 13 % for the time of a call | 70 % | failed: the cache was modelled as "room for so many tokens". These loads became development data |
| 2, with vLLM's block pool and measured steps that read and write | 15 new (`sim/loads2/`, runs `s1-replay2-*-001`) | 4.9 %, 13.6 %, 3.2 % | 34 %, 36 %, 35 % | failed by one of three: TPOT above 10 % (`data/derived/s1_validation2_result.csv`) |
| **3**, with measured steps for conversations of different lengths (one of 120K with three of 8K needs 17.6 ms where the table of equal lengths said 10.8; runs `s1-uneven-*`) | 15 new again (`sim/loads3/`, runs `s1-replay3-*-001`) | **1.8 %, 2.1 %, 1.3 %** | 11 %, 16 %, 11 % | **accepted** (`data/derived/s1_validation3_result.csv`) |

A second claim, fixed before the third run: where the predicted cache hit is at least 0.97 (10 of the 15 loads), the mean time of a call is within 10 % in every
load; the largest error there is 1.8 %. P99: median errors 2.5, 2.6 and 1.5 %, largest 32, 46 and 4 %. All 50 loads are reported; 15 of them decide. Near the limit
of the cache no prediction is safe (an error of 5 % in time decides whether a pause is used for writing and whether an old conversation is still there), so the
capacity question keeps a distance from it.

**Cluster capacity.** `sim/cluster.py` runs all three configurations for both models and traces (`--quick`: `data/derived/s1_capacity_quick.csv`). Its GPU part is
the validated model; its wafer part rests on the measured service times and on the assumptions above, and is **modelled**. It needs the traces
(`data/get_traces.sh`).

**Not in it.** A scheduler, autoscaling, cluster software, prices, CPU sandboxes beyond their share of the gaps. Power is rated, not measured.

## 7. Still missing

1. Several conversations at once on the wafer, at least a measured bound (W6). The largest unknown.
2. The GPU side with speculation, and GPT-OSS on four cards.
3. Bringing a parked session's KV back from CPU memory.
