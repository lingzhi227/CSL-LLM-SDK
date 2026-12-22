# A model too big for one wafer: what should the wafer hold?

**First results; the study is ongoing.** The question is the one of the rest of this work, for weights instead of KV: SRAM is scarce, so what belongs in it when
the model does not fit on one wafer? The target is GPT-OSS-120B (65 GB, 1.5 times the SRAM of a wafer) with GPUs doing the rest. Two experiments have results
(B1, B2, measured on A100s). The wafer as a drafter is not built; every speed-up with a wafer below is **modelled**. Labels as in the [README](../README.md#labels).

## 1. Four uses of one wafer, first estimate [modelled]

Target: GPT-OSS-120B on four A100, one user, 10 ms per token **assumed** at the time (B2 later measured 4.4 ms). `analysis/bigmodel.py`.

| What the wafer holds | What crosses | 1 wafer | 2 wafers | 3 wafers | Why |
|---|---|---|---|---|---|
| **Whole layers** of the big model (6 to 11 of 36 fit) | a hidden vector, twice per token and wafer | 1.2 to 1.4 times | 1.4 to 2.3 | 1.8 to 6.2 | the GPUs still do the rest; it pays only when the last layer is on a wafer |
| **KV or scan** of the big model | a query per layer | little at short context; shared KV at long context | | | its time is in the layers, not in the scan |
| **A complete smaller model that drafts**: GPT-OSS-20B | a few token ids per block | 2.3 to 4.7 times if 72 to 85 % of the drafts are right | not needed | | the GPUs check k tokens in one pass; the wafer writes a draft in 0.49 ms [measured] |
| **The big model with only its most used experts, as a drafter** (32 of 128 per layer) | the same | more, if its drafts are right more often | 64 of 128 | | the same cell program and memory per cell as today's engine: 36 layers in six regions instead of 24 in four |

**Whole layers need many wafers before anything happens; a drafter needs one, whatever the size of the big model.** A drafter also tolerates a slow link: at
1.7 ms per round (the public SDK path) the estimate falls only from 2.3 to 2.0 (waiting) or 2.9 to 2.5 (writing ahead). With drafts that are right 90 % of the
time even the 46 to 50 ms between NERSC and ALCF would leave a gain of 1.2 to 1.5 times. So this split can run as a real coupled system with the machines at hand,
unlike the splits inside a layer.

Why GPT-OSS-120B: each layer has the shape of GPT-OSS-20B's, for which the engine runs on one CS-3 with checked tokens (hidden size 2,880, 64 heads, 8 KV heads,
window and full layers in turn, experts of 13 MB, 4 active); it has 36 layers instead of 24 and 128 experts per layer instead of 32. It shares the tokenizer, so
GPT-OSS-20B drafts for it without translation. Others report on it (EAGLE-3 heads, DFlash), so there is something to compare with. It fits on one Perlmutter
node of four 40 GB cards. The engine can already go back over wrong guesses ([models/gptoss20b/docs/design.md](../../models/gptoss20b/docs/design.md) section 6d);
a drafter needs that for longer blocks: today seven positions, about 40 needed.

## 2. B1: how often are the drafts right? [measured]

GPT-OSS-120B wrote greedy answers, reasoning included, to the first turns of SPEED-Bench's qualitative split: 246 prompts, up to 40 per category; the odd ones
chose the experts, the even ones were judged, so that no prompt does both (`gpu/draft_prompts.py`, `gpu/draft_answers.py`, run `b1-answers-001`, vLLM on four A100
40 GB). Then every drafter read every judged answer once (teacher forcing, `gpu/draft_score.py`, runs `b1-score-20b-001` and `b1-score-120b-001`, one A100 40 GB,
formulas and checkpoint as in `models/gptoss20b/ref/model.py`, f32 sums, matrix products with TF32 inputs). Under greedy decoding this gives the exact accepted
lengths for every block size from one pass: inside a block the drafter continues the big model's tokens as long as they are right.

Drafters: GPT-OSS-20B; the 120B itself with only its 16 to 64 most used experts per layer (chosen by the sum of their routing weights on the choosing half; `hot32cat`
chooses 32 per category; `hot32skip` keeps the model's own four and drops those that are not there); `full` is the 120B with all experts against its own vLLM answers,
the ceiling; `text` guesses from the conversation itself, as the wafer engine does today.

123 judged answers, 147,578 tokens (`analysis/draft_lengths.py`, `data/derived/b1_lengths.csv`):

| Drafter | First choice right | Tokens per pass, blocks of 6 | blocks of 16 | blocks of 32 |
|---|---:|---:|---:|---:|
| full (ceiling) | 98.2 % | 6.60 | 14.59 | 24.49 |
| GPT-OSS-20B | **80.3 %** | **3.85** | 4.79 | 5.00 |
| 120B, 16 experts | 51.6 % | 2.00 | 2.05 | 2.06 |
| 120B, 24 experts | 62.2 % | 2.47 | 2.62 | 2.63 |
| 120B, 32 experts | 69.1 % | 2.90 | 3.19 | 3.22 |
| 120B, 48 experts | 79.2 % | 3.75 | 4.59 | 4.75 |
| 120B, 64 experts | **85.4 %** | **4.47** | 6.16 | 6.68 |
| 120B, 32 experts per category | 77.1 % | 3.52 | 4.18 | 4.31 |
| 120B, 32 experts, own four only | 58.7 % | 2.29 | 2.40 | 2.41 |
| text | | 1.31 | 1.32 | 1.33 |

Tokens per pass include the big model's own token. By category, GPT-OSS-20B is right most often for mathematics (91.6 %), coding and multilingual text (86 to 87 %),
least for role play (72.8 %).

## 3. B2: the GPUs' own best [measured]

GPT-OSS-120B on four A100 40 GB with vLLM 0.19, one user, the judged prompts of B1 (`gpu/spec_120b.py`, runs `b2-none-001`, `b2-eagle3-k3/k5/k7-001`):

| | ms per token, one user (mean) | Tokens per pass, as vLLM counts them |
|---|---:|---:|
| no drafts | 4.42 | 1 |
| EAGLE-3 head (`nvidia/gpt-oss-120b-Eagle3-v3`), 3 drafts | **2.94** | 2.49 |
| 5 drafts | 3.06 | 2.76 |
| 7 drafts | 3.36 | 2.82 |

## 4. What this says so far

* **By tokens per pass, GPT-OSS-20B passes the stop rule of B1** ("the 20B or the 32-expert version must beat EAGLE-3 clearly"): 3.85 tokens per pass with blocks of
  6 against 2.76 for EAGLE-3 with 5 drafts [both measured, different methods: teacher forcing against vLLM's counters]. The 32-expert version (2.90) does not beat it
  clearly; 64 experts (4.47) would need two wafers.
* **Whether this becomes speed is not known yet.** A draft of GPT-OSS-20B takes 0.49 ms on the wafer [measured] where an EAGLE-3 head is nearly free on the GPUs,
  and a check of more drafts costs the 120B more than a check of few. The composition (B3, `analysis/draft_speed.py`) needs the time of a check of n drafts
  (`gpu/verify_time.py`, `gpu/chain-b2v.sh`), which was not measured when this was written; the script exists, its result does not.
* On newer GPUs the picture moves: on GB200 GPT-OSS-120B is reported at 1.9 ms per token for one user, so 0.49 ms per draft is no longer small against a check.

## 5. The plan from here

| Id | What | Machine | Decides |
|---|---|---|---|
| B2, rest | the time of a check of k = 4, 8, 16, 24 drafts at 1K, 32K and 100K tokens and 1 to 8 users (`gpu/chain-b2v.sh`, through the plugin `gpu/wafer_draft/`, which feeds drafts from outside into vLLM); GPT-OSS-120B serving tables (`gpu/chain-b2.sh`, run `b2-serve-001`) | one node of four A100 | the baseline of B3 |
| B3 | the speed for one and several users from B1, B2 and the wafer's draft time, written before B5 and B6 (`analysis/draft_speed.py`) | none | |
| B4 | the 20B engine as a drafter: the host sends "the first j were right, the next token is t", the wafer goes back and writes k more; a ring of the window layers with 40 spare positions; writing ahead while the GPUs check. Tokens equal to the plain engine's | CS-3 | a real wafer in the loop |
| B5 | wafer operators for the 120B with 32 experts per layer: six regions of 361 x 361, 36 layers, a map from the 32 places to the real expert numbers, a packer for the 120B weights, a KV pool for about 28K tokens [derived]. Only if B1 says that it beats the 20B; it did not clearly | CS-3 | the strongest use of the SRAM |
| B6 | together, for real: GPUs check at NERSC, the CS-3 drafts at ALCF, real tokens and real time 46 ms apart; the time with a faster link composed and labelled so | GPUs and CS-3 | the claim |
| B7 | one wafer for several users, and two wafers (64 experts, or two drafters) | coupled runs with a clock, then composed | "one wafer per N GPUs" |

What could go wrong: the drafts of a 20B model may differ from a 120B's more often than a head trained to copy the target (B1 says they do not, by tokens per pass);
a check of k + 1 tokens uses up to four times k + 1 experts per layer; the A100 is old.

## 6. Data to fetch for B1 and B2

| Name | Source | Size | Licence |
|---|---|---:|---|
| `openai/gpt-oss-120b` (safetensors and tokenizer) | Hugging Face | 65 GB | Apache 2.0 |
| `openai/gpt-oss-20b`, revision `6cee5e81ee83917806bbde320786a8fb61efebee` | Hugging Face | 14 GB | Apache 2.0 |
| `nvidia/gpt-oss-120b-Eagle3-v3` | Hugging Face | 1.6 GB | NVIDIA's licence |
| `nvidia/SPEED-Bench`, qualitative split | Hugging Face | small | NVIDIA's licence; its prompts come from other data sets with their own licences, and some are hidden ("full benchmark data should be fetched") |

The published `data/gpu/b1-answers-001.json.gz` holds the 120B's answers without the prompt token ids. `gpu/draft_prompts.py` makes those again from SPEED-Bench;
`analysis/draft_lengths.py PROMPTS.json` then also recomputes the `text` rows (without it, they are taken over from the published table).
