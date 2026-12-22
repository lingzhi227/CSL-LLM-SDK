# Disaggregated decoding: a CS-3 and GPUs together

A wafer holds a model's weights and its KV cache in SRAM next to every core. That makes it fast for one conversation, and it makes SRAM scarce: weights, KV
cache and compute share one area. GPUs hold much more memory (HBM), further from the compute. This part of the repository studies decoding that uses both:
which part of the work and of the KV cache should stay on the wafer, which part should go to GPUs, and what the link between them must offer.

Two kinds of split were built and measured:

* **Prefill on a GPU, decoding on the wafer.** A GPU reads the prompt, the decode state moves over the network into a CS-3, and the wafer continues from it
  (`vdd/`). This ran for real: an A100 at NERSC, a CS-3 at ALCF, with GPT-OSS-20B (`models/gptoss20b`, unchanged).
* **Attention and FFN apart, with the KV cache shared.** The wafer keeps all weights and as much KV as fits; GPUs scan the rest of the KV cache, or run whole
  attention layers with their weights (the attention-FFN split). This was tested on up to three Perlmutter nodes, with real GPUs and a real network, and with the
  wafer's side replaced by a clock that replays measured CS-3 times (`gpu/`). It gives a rule for how to fill the SRAM, and a hint of how a cluster of wafers and
  GPUs would behave.

Models: GPT-OSS-20B, Qwen3.8-27B and DeepSeek-V2-Lite, three of the engines in this repository. GPUs: A100 40 GB and 80 GB (SXM4).

## Labels

Every number in these documents carries one of these labels.

| Label | Meaning |
|---|---|
| **measured** | read from one run on real hardware; the run is named (`data/gpu/<run>*.json`, `data/cs3/<run>*.json`, `data/raw/`) |
| **measured, clock as the wafer** | real A100s and a real network on Perlmutter; the wafer's side is a process that waits for measured CS-3 times and sends messages of the right size. **No wafer took part.** The coupled runs G4a, G4b, X2, X1, X4 and X4b are of this kind (G4a and G4b also ran with a second A100 in the wafer's place) |
| **derived** | computed from measured numbers by a rule that is stated next to it |
| **composed** | a step time put together from separately measured parts with the step model of [docs/design.md](docs/design.md) |
| **modelled** | needs assumptions beyond measured parts (several users on one wafer, layers divided over several wafers, a whole cluster) |
| **assumed** | a value we chose, stated as such |

**What ran on a real CS-3:** the self transfer V1 (runs `v1-001`, `v2-001`), the transfer of GPU states V2 (`v2-001`), and the host round trips W2 (`w2-001`),
all on 4 December 2026, plus the earlier engine runs whose records give the wafer's block times ([docs/wafer-data.md](docs/wafer-data.md)).
**What did not:** no CS-3 and GPU were ever coupled per layer. The two machines are in different buildings, 46 ms apart.

## Main findings

| | Finding | Label, run |
|---|---|---|
| 1 | A state that a GPU computed continues on the wafer. Self transfer: 85, 8,000, 32,000 and 130,000 tokens; every loaded bit read back equal; 200 of 200 tokens equal to the wafer's own run. From an A100: 85, 8,000 and 32,000 tokens; 200 of 200 tokens equal to the wafer's answer after its own prefill | measured on a CS-3: `v1-001`, `v2-001`; GPU export `g6-export-80-001` |
| 2 | Loading a state through the SDK's host path takes 21 to 24.5 s at every context, because the released program's loader sends the whole 3.36 GB KV pool. So for GPT-OSS-20B on this engine, prefill on one A100 does not pay even with a perfect network | measured: `v2-001`; [docs/state-transfer.md](docs/state-transfer.md) |
| 3 | Moving a whole KV scan to one A100 never beats the wafer: GPT-OSS-20B at 130K tokens, 300 µs on the A100 against 30 µs on the wafer; Qwen3.8 at 44K, 197 against 111 µs | measured: `g2-*`, CS-3 records |
| 4 | Four A100 that divide the heads scan Qwen3.8's 44K positions in 91 µs plus 12 µs of messages, as fast as the wafer (111 µs). For GPT-OSS the wafer stays far ahead | measured: `x1-dev-004` |
| 5 | **Placement rule.** A layer's whole KV cache belongs on the wafer as soon as one crossing with the start of the GPU's scan (R + f) takes longer than the wafer's own scan of that layer (w). The GPU's bandwidth cancels. With 57K to 130K tokens the border lies between below 0 and about 100 µs | derived (`analysis/border.py`); checked in X4: 480 runs, 12 borders within 5.4 µs; X4b: 240 runs, 17 borders within 7.9 µs — measured, clock as the wafer |
| 6 | Step times composed from separately measured parts predict coupled runs. Predictions were written before every run; nothing was fitted | measured, clock as the wafer: G4a/G4b 224 runs, median error 0.2 to 0.3 %, largest 1.5 %; X2 436 runs, 0.3 %; X1 706 runs, 0.5 %; X4 480 runs, 0.5 % |
| 7 | Moving only the KV scan to GPUs beats moving whole long-context attention layers with their projections (the strongest attention-FFN form we could build) by 1.1 to 1.4 times up to 16 users; from 32 users on they are equal | measured, clock as the wafer: X1, `x1-run-001` (one wafer, four A100, two nodes) |
| 8 | One wafer with four A100 against the same four A100 alone: 4.2 times faster for one user of Qwen3.8, 5.7 times for four users of GPT-OSS-20B, about 1.4 times for 32 | measured, clock as the wafer (X1), against vLLM on the cards (`s1-*`) |
| 9 | Qwen3.8 at 130,000 tokens, which does not fit on one wafer: 8.4 ms per token with one A100 and a 100 µs link, 5.3 ms with four A100; two A100 alone 26.8 ms | composed (`analysis/placement.py`); GPUs alone measured (`g1-qwen-2x40-001`) |
| 10 | The SDK's host path takes 1.6 to 2.0 ms per round trip with the messages of a per-layer split (1.45 ms for 4 bytes); two Perlmutter nodes need 11 µs. Per-layer coupling through the public SDK path is ruled out | measured: `w2-001`, `g3-net-001` |
| 11 | A model of one GPU server (vLLM) predicts 15 new loads of real agent traces: median errors 1.8 % (time to first token), 2.1 % (time per output token), 1.3 % (time of a call) | measured against vLLM on A100: `s1-replay3-*`. The cluster built on it is modelled ([docs/sizing.md](docs/sizing.md)) |
| 12 | First results for a model too big for one wafer (GPT-OSS-120B): GPT-OSS-20B guesses 80 % of its tokens, the 120B with only its 32 most used experts per layer 69 %, with 64 experts 85 %. The 120B on four A100 writes 4.4 ms per token, 2.9 ms with an EAGLE-3 head | measured on A100 (`b1-*`, `b2-*`); the wafer as a drafter is not built yet ([docs/bigmodel.md](docs/bigmodel.md)) |

**Modelled only:** several conversations interleaved on one wafer (none of our engines does it), layers divided over several wafers, newer GPUs, the capacity of a
whole cluster for agent traffic, power. **Where it does not pay:** whole scans on one GPU; links in the range of the public SDK host path; contexts that fit on the wafer.

## Documents

| | |
|---|---|
| [docs/design.md](docs/design.md) | the placements, the model of a decode step, the hops of the path, how the composition is validated |
| [docs/results.md](docs/results.md) | the measurements and what they show: scans, placement, the border, coupled runs, several users |
| [docs/state-transfer.md](docs/state-transfer.md) | prefill on a GPU, decoding on the wafer: format, transport, V1 and V2, times, limits |
| [docs/strategies.md](docs/strategies.md) | no split, prefill-decode, attention-FFN, shared KV: speed, wafers, cards, users |
| [docs/sizing.md](docs/sizing.md) | when to add a GPU and when a WSE-3; the server model S1 and its validation |
| [docs/bigmodel.md](docs/bigmodel.md) | a model too big for one wafer: first drafter results, plan |
| [docs/wafer-data.md](docs/wafer-data.md) | the CS-3 numbers used everywhere, with their runs |
| [docs/first-estimate.md](docs/first-estimate.md) | the estimate made before any GPU measurement; kept, because how far it was off is a result |
| [docs/reproducing.md](docs/reproducing.md) | every run: machines, commands, time; the tables and figures; tests |

## Where things are

| Path | What |
|---|---|
| `vdd/` | the decode state, its transport and its loading into the GPT-OSS engine; `python3 -m vdd` (send, recv, push, relay, info); V1 and V2 drivers; tests |
| `gpu/` | GPU programs: CUDA scan kernels, the coupled runs (`split_run.cu`, `border_run.cu`, `users_run.cu`), vLLM baselines and replay, the state export, the token gate on a GPU, the drafter study; Slurm scripts for Perlmutter |
| `cs3/` | the host round-trip probe and its small CSL program (`cs3/bench/`) |
| `sim/` | S1: the server model (`engine.py`), loads from public traces, validation, the cluster model |
| `analysis/` | tables (`data/derived/`) and figures (`figures/`) from the run records; predictions of the coupled runs |
| `data/gpu`, `data/cs3` | one record per run; `data/raw/` small extracts of earlier CS-3 records; `data/derived/` the tables |
| `tools/make_prompts.py` | the prompt files of the measurements, from `models/gptoss20b/evidence/wafer-hw-005/tokens.json` |

## Use

```sh
cd disaggregation
python3 -m unittest discover -s vdd/tests -t .     # 39 tests: numpy; 4 also need torch and transformers; no GPU, no CS-3
sh analysis/make_tables.sh                         # every table in data/derived again from the records (numpy)
sh analysis/make_figures.sh                        # the figures (matplotlib)
```

Python packages: `requirements.txt`. The GPU runs need a Slurm cluster with A100 nodes (written for NERSC Perlmutter; account and directory are variables, see
`gpu/env.sh`). The CS-3 runs need ALCF CS-3 access, the Cerebras SDK client (2.10) and the compiled GPT-OSS-20B program of this repository
(`models/gptoss20b/program.json`). Commands, times and costs: [docs/reproducing.md](docs/reproducing.md).

## Known limits

* The CS-3 and the GPUs were never coupled per layer. The coupled runs replace the wafer by a clock; a real wafer that waits for GPU answers (W4) is not built.
* None of our wafer engines serves several conversations at once. Everything about users per wafer rests on that assumption and is labelled.
* The state transfer exists for GPT-OSS-20B only. Qwen3.8 needs its recurrent state, convolution history and FP8 KV cache moved as well.
* The A100 is three generations old. Newer GPUs are not measured.
* The host path is the public SDK's, through a Python client. Cerebras' products use other paths; our numbers are no statement about the CS-3's own links.

## Related work cited

Placement and transport of the KV cache between machines: MeshRT (arXiv 2611.08508), SQD (2609.13134), Lamina (2405.01814), FastAFD (2611.07149),
HELIX (2611.06513), Medha (2409.17264), Helix (2507.07120), KernelFlume (2606.29207), Adrenaline (2503.20552), InplaceKVCache (2609.14507),
SplitVerify (2611.39543), HeadInfer (2502.12574), MegaScale-Infer (2504.02263), Step-3 (2507.19427), context parallelism at Meta (2411.01783),
a CS-3 and GPUs measured apart (2610.39222). Evaluation: SMetric (2607.08565). Traces: TraceLab (2606.30560), GitHub Copilot (2608.00101),
Mooncake's ToolAgent trace (FAST '25). Drafting: SpecMoE (2604.10152), S2-MoE (2608.15018), DraftExpert (2607.24434), Exstill (2611.18859), EAGLE-3.

Author: Lingzhi Yang.
