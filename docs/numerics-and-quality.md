# Numerics and quality

The engine computes Qwen3.8-27B-FP8 with the checkpoint's own FP8 weights and quantization recipe, but it is not
bit-identical to the official PyTorch implementation. This page says where it differs, how its tokens are checked
against a CPU reference, what those checks found, and what is still open.

In short: the wafer's tokens agree with the reference at 98-100 % of the generated positions, and every position
where they disagree in a way the gate counts is a near-tie of two or three candidates within one logit. That is the
normal numeric variation between two correct implementations. One post-EOS position is not yet explained.

**rc3** adds speculative decoding, which must not change any token. Two checks come with it: every token of a run
with drafts must equal the plain greedy run's, and every draft the wafer issued is compared with a CPU reference of
the MTP layer in the engine's order (`ref/mtp_engine.py`, `tools/mtp_draft_check.py`), which may differ only at a
near-tie of the reference. The CPU-reference gate below applies to rc3's tokens as to rc2's. rc3's results (runs
`int-run-001` and `int-run-002`): every generated token equals the build's without drafts on every input both ran;
the gate passes the 5-turn chat (619 tokens) and four single prompts with no failure, and the 2,041-token answer of
the long conversation with 2 near-tie failures, the same two as without drafts (at 40,494 the runner-up, 0.625
below the top; at 42,034 the third, 0.125 below a two-way tie). Drafts: over the chat and the four single prompts, 1,041 of 1,095 equal a CPU reference of the MTP layer's, 44
more are within 0.5 logits of its top and 10 differ by more, numerical differences at uncertain draft steps (a
draft never changes the output). Details in
[results](results.md). The results in sections 4 and 5 are rc2's.

## 1. The model's numerics on the wafer

The checkpoint (`Qwen/Qwen3.8-27B-FP8`, revision `017b9c7a`) stores the linear layers' weights as FP8 E4M3 with one
scale per 128 x 128 block, and the official inference quantizes the activations dynamically to FP8 in groups of 128
values (vLLM's W8A8 block FP8). The engine does the same:

| Part | On the wafer |
|---|---|
| weights | the checkpoint's FP8 codes and block scales, unchanged; repacked at load time and decoded without loss into f16 operands |
| activations | quantized to FP8 E4M3 per group of 128 values, scale = max\|x\| / 448, round to nearest even (`csl/lib/fp8.csl`, bit-exact with `ref/fp8.py`) |
| matrix products | products of FP8 values are exact; sums in f32 in the engine's order (along a cell's tile, then a reduction tree), then the block scales |
| layer boundaries | bf16, as in the official model: the residual stream, the normalized inputs, every block's output |
| RMSNorm | f32 math, scale 1 + w, one bf16 rounding, as `Qwen3_5RMSNorm` |
| MLP | SiLU(gate) x up with an exact bf16 lookup table for SiLU |
| Gated DeltaNet | the recurrence on a 128 x 128 f32 state per value head (`csl/gdn/`, bit-exact with `ref/gdn.py`) |
| attention | the reference's eager bf16 attention: q/k RMSNorm and partial RoPE (64 of 256 dimensions) in f32, scores rounded to bf16, normalized probabilities rounded to bf16, the output rounded to bf16 |
| KV cache | FP8 (section 2): the one deliberate change to the model |
| vocabulary head | final RMSNorm, the BF16 lm_head as an f32 product, bf16 logits, the first index of the maximum (as `torch.argmax`) |

So the engine rounds at the same places as the official model, but it sums in a different order than torch's bf16
GEMMs. Different summation orders round differently, and a logit within a bf16 step or two of the runner-up can
come out on the other side. Exact bf16 ties do occur: in `sunny_morning` two candidates tie exactly at one step, and
the first index wins.

Every device program was checked bit for bit against a numpy model of the engine's own operation order (`ref/`,
and the emulator `host/emu_device.py` for the 64 layers), first in the simulator and then at full size on the CS-3.
Those checks show that the wafer computes exactly what the engine's order defines; the gate below measures how far
that order lands from the official one.

## 2. The FP8 KV cache

The official model keeps K and V in bf16. The engine stores them as **FP8 E4M3 codes with one E8M0 (power-of-two)
scale per position, KV head and 32-dimension slice** (`ref/kv_pages.py`):

* the scale E is the smallest integer in [-15, 7] with max\|x\| <= 448 x 2^E, and the codes are E4M3(x x 2^-E),
  rounded to nearest even;
* the stored values code x 2^E are exact in f16 and bf16, and the wafer decodes them without loss: QK runs on the
  codes and multiplies the scores by the power of two afterwards, PV scales the decoded values exactly in f16;
* a position takes 2 x (32 + 1) bytes per layer and slice, against 128 bytes in bf16.

**Why.** On-chip memory sets the context. At 264 B per position a cache PE holds 136 positions; in bf16 it would
hold 72. FP8 KV nearly doubles the context that fits on the wafer.

**What it costs.** A CPU experiment compared the FP8 cache with the bf16 cache on the full model, same weights and
same reference otherwise. On short tasks (593 generated steps) the top-1 token agreed at 583 of 593 steps, and every
disagreement was an exact tie or a gap of at most 0.25 logits; the mean KL divergence between the two next-token
distributions was 0.0017. For scale: changing only the reference's batch size moved the bf16 cache's own argmax at
3 of the same 593 steps. A copy task came out exact. The difference is of the size of the model's own bf16 noise.

Because the cache format is part of the engine's model, the CPU reference used for the gate applies the same codec
(`host/kv_codec.py`, `host/ref_device.py --kv fp8`). The plans keep an exact f16 cache as an option
(`gen/mlp.py --attn-kv f16`, 72 positions per cache PE).

## 3. The CPU-reference gate

**The reference.** The pinned Transformers implementation of the model on the CPU, with the checkpoint's FP8
weights (W8A8 block FP8) and the FP8 KV codec: [`models/qwen38-singlewse/reference`](https://github.com/lingzhi227/csl-llm-sdk/tree/main/models/qwen38-singlewse/reference) of the csl-llm-sdk repository,
driven by `tests/long_oracle.py` and `host/ref_device.py`. It needs torch and about 30 GB of RAM.

**Teacher forcing.** The wafer's own sequence (the prompt, then every token the wafer made) is fed through the
reference. At every position where the wafer generated a token, the reference gives its own logits for the same
prefix, so each position is judged on its own and one early difference cannot cascade.

**Two rules** (`host.loop`):

* **strict (tie-aware):** the wafer's token is one of the reference's exactly tied maxima;
* **the gate:** the strict rule, or the wafer's token is the reference's runner-up within **0.5 logits** of its
  maximum (`GATE_DELTA`). The device-vs-reference margin noise is about 0.2 logits, while a real bug moves a token
  by whole logits or far down the ranking.

**The setting.** The reference processes the sequence in chunks, and its rounding depends on the chunk size and
the thread count (repeats at one setting are bit-identical). A gate result is reproducible only at its own setting,
which every result file records. The release setting is chunks of 256 positions and 14 threads.

## 4. Results

The gate files are in [`evidence/gates/`](../evidence/gates). rc2 runs rc1's layer programs plus the position tag;
up to the model's EOS its tokens on the long prompt equal rc1's bit for bit.

| Run | Reference setting | Generated | Wafer token = reference's top | Strict: off the ties | Gate |
|---|---|---:|---:|---:|---|
| `sunny_morning`, 28-token prompt (rc2's 37 ids; the gate record is of an earlier build with the same ids) | chunks of 32 | 37 | 36 | 0 | **pass** |
| 5-turn chat, one conversation (rc2, `result-oracle-session-rc2.json`) | 256 / 14 | 142 | 138 | 3 | **pass** |
| 5-turn chat (rc1, `result-oracle-session-rc1.json`) | 512 / 24 | 143 | 141 | 1 | **pass** |
| 16K-token prompt, the answer to the model's EOS (rc2, `result-oracle-long-rc2.json`) | 256 / 14 | 1,980 | 1,956 | 20 | 3 fail: positions 17,265, 17,388, 17,548 |
| acceptance conversation: a 13K-token document and replies to the context limit (rc2, `result-oracle-accept-rc2.json`) | 256 / 14 | 6,472 | 6,382 (98.6 %) | 68 | 3 fail: positions 13,228, 16,340, 17,897 |
| 16K-token prompt, run on past EOS to 18,400 positions (rc1, `result-oracle-rc1-long.json`) | 512 / 24 | 2,419 | 2,396 | 19 | 4 fail: 16,209 and 17,388 in the answer; 17,964 and 17,976 after the EOS |
| the same run (rc1, `result-oracle-rc1-long-c256.json`) | 256 / 24 | 2,419 | 2,389 | 23 | 4 fail: 17,168 and 17,249 in the answer; 17,964 and 17,976 after the EOS |

**The failing positions before EOS are near-ties.** In each, the wafer's token is the reference's runner-up or its
third choice, among two or three candidates within about one logit:

* long prompt, rc2: the wafer's token is the third of a near-tie, 0.125, 1.0 and 0.25 logits below the top;
* acceptance conversation: at 13,228 the wafer's token is the runner-up 0.625 below the top; at 16,340 and 17,897
  it is the third token, 0.125 and 0.25 below a two-way tie at the top.

**They move with the reference's own blocking.** The two rc1 records are the same wafer tokens judged by the same
reference at two chunk sizes (512 and 256, both with 24 threads). Between the two settings:

* the reference's top-1 logit moves by a median of 0.125 and a 99th percentile of 3.125 logits;
* its margins (its top minus the wafer token's logit) hardly move: median 0, 99th percentile 0.125;
* its own top-1 choice changes at 26 of the 2,419 positions.

The failures in the answer move too. Position 16,209 fails with chunks of 512, where the reference has an exact
two-way tie at 19.375 and the wafer's token is third at 19.25; with chunks of 256 the wafer's token is the
reference's top. Positions 17,168 and 17,249 fail only with chunks of 256, and 17,388 only with chunks of 512
(at 256 / 24 the wafer's token is the runner-up 0.125 below the top; at the release setting, 256 / 14, it fails
again).

**Verdict.** These differences were reviewed and accepted for the release as normal numeric variation: the same
kind of disagreement that any two LLM inference stacks with different hardware and summation orders show. The
recorded verdicts stay as measured: the long runs do not pass the gate at every position.

## 5. The open item: position 17,964

In the rc1 run that was forced past the model's EOS (`--ignore-eos`), position 17,964 is the first input after the
EOS. The wafer's token there (`<|im_end|>`) is the reference's runner-up, **2.75 to 3.375 logits** below the top
(`<|im_start|>`), under all three reference variants that were tried: chunks of 512, chunks of 256, and one position
at a time. Unlike the near-ties above, this one does not move with the reference's blocking, so it is not the
reference's rounding. Its cause is not determined.

It sits in the stretch of chat-control tokens that the model produces once it is forced past its EOS, and the
service never gets there: the wafer stops at a generated EOS. The planned check is to replay those positions in the
engine emulator from a dump of the wafer's state (GDN states, convolution histories and KV pages at position
17,954), which would show whether the engine's order itself produces that token.

The other post-EOS failure, 17,976, is the reference's: computed one position at a time, the reference's top is the
wafer's token.

## 6. Other checks

* **Tokenizer.** `serve/bpe.py` is a pure-Python implementation of the checkpoint's byte-level BPE. It gives the
  same ids as Hugging Face `tokenizers` on 4.0 million test tokens (the repository's text, the workloads, random
  Unicode; `tests/result-tokenizer.json`), so the prompts the wafer sees are the reference's.
* **Chat template.** The server renders the checkpoint's own `chat_template.jinja` the way the CPU reference does;
  `tests/test_serve.py` checks that the `sunny_morning` prompt comes out as the reference's ids.
* **Conversation reset.** A conversation run again after an on-chip reset gives the same tokens, bit for bit, as
  its first run on a fresh load (`evidence/session-rc2-hw-001`).
