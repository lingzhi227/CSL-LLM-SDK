# CSL-LLM-SDK

LLM inference on the Cerebras WSE-3, written by hand in CSL: the tools and shared modules to program a model for the wafer, and seven models from six families
programmed with them. Each runs entirely on one CS-3: layers, KV cache, embedding, vocabulary head and the token loop are on the chip, and the host is not in the loop.
A second part, [disaggregated decoding](#disaggregated-decoding), measures what a wafer and GPUs can do together.

## Models

| Model | Architecture | Weights on the wafer | Context | Decode, short prompts | Decode after 130,000 tokens | Cerebras API¹ | State |
|---|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B](models/qwen4/README.md) | mixture of experts (256 + 1, 8 per token), Gated DeltaNet and sparse attention, a hashed n-gram embedding, drafting layer (MTP) | from the BF16 checkpoint: experts and embedding 4-bit, n-gram table 2-bit, head 8-bit, the rest f16, 26.1 GiB; FP8 KV cache | 109,392 | 1,231–2,005 with MTP (718 plain) | 1,538 after 109,000 tokens, its limit (649 plain) | not offered | runs, gate in its own formats; open points |
| [Inkling 2 Mini](models/inkling2_mini/README.md) | mixture of experts (128, 8 per token), layers 6 to 17 run three times, with its image encoder on the same wafer | NVFP4 and MXFP8 experts, BF16 exact as f16, unchanged, 19.6 GB | 217,000 | 849–1,031 (770 plain) | 942 (650 plain) | not offered | verified, 9 failed tokens; images: 19 in 98,833 |
| [Qwen3.8-27B](models/qwen38/README.md) | dense, Gated DeltaNet and full attention, drafting layer (MTP) | FP8, unchanged, 29 GB; FP8 KV cache | 44,352 | 810–1,227 with MTP | 568 at 40,000–44,352 (its limit) | **about 1,850**, up to 128K | verified |
| [Muse Glimmer 30B](models/muse/README.md) | dense, window and full attention, with Meta's DFlash drafter on the same wafer | Meta's 4-bit GGUF (Q4_K, Q5_K, Q6_K), unchanged, 19.7 + 1.6 GB | 131,072 | 1,412–2,406, mean 1,909 (872 plain) | 1,517 (543 plain) | not offered | verified |
| [Gemma 4 26B-A4B](models/gemma4/README.md) | mixture of experts (128, 8 per token) and a dense MLP, window and full attention, with Google's drafter on the same wafer | Google's 4-bit QAT checkpoint and its drafter, exact as 4-bit codes and steps, 15 + 0.3 GB | 131,508 | 2,906–6,253 (1,390 plain) | 2,116 (828 plain) | not offered | verified, 1 failed token |
| [GPT-OSS-20B](models/gptoss20b/README.md) | mixture of experts (32, 4 per token), window and full attention | MXFP4 and BF16, unchanged, 14 GB | 131,072 | 2,199–3,192 (2,053–2,077 plain) | 1,632 | dedicated only, no speed published | verified |
| [DeepSeek-V2-Lite-Chat](models/deepseek_v2_lite/README.md) | mixture of experts (64 + 2, 6 per token), multi-head latent attention | experts int8 with a scale per channel and a power of two per cell, the rest f16, from the BF16 checkpoint, 21 GB | 163,840 | 1,859–2,446 (1,757–1,789 plain) | 802 (726 plain) | not offered | verified, 9 failed tokens |

Newest model first, by the release of its weights. Tokens per second, greedy decoding, one conversation, measured on CS-3 systems of the Argonne Leadership Computing Facility (ALCF); each model's README names the run.
The first number uses the model's speculative decoding (guesses looked up in the conversation, or a drafter); its output is the same as plain decoding, token for
token. Every model serves an OpenAI-compatible API with the conversation kept on the wafer between turns.

**Verified** means: the whole model runs on one CS-3, and a token gate judged the wafer's own tokens against an exact reference (the published formulas in f32 with
the checkpoint's weights). At every step the wafer's token must be the reference's first choice, or its second choice at most 0.5 logits below. The open points:

* **Gemma 4:** one failed token in 5,512, 0.532 logits below the reference's choice; it comes from the rounding the wafer was designed with. The drafter
  does not change a token. The answer after a 130,000-token
  prompt exchanges two room names, and so does the reference.
* **DeepSeek-V2-Lite:** 9 of 6,188 tokens fail the gate, at most 1.02 logits below the reference's choice (with one scale per channel and no power of two per cell, the
  weights of the release before, 20 of 5,721). Against the reference with the same 8-bit weights 7 fail; the two largest come from the rounding the wafer was designed with.
* **Inkling 2 Mini:** 9 of 14,092 tokens fail the gate, in texts of up to 200,000 tokens: eight are 0.52 to 0.78 logits below the reference's choice, one is 6.2 below, at a place where the
  reference itself changes its choice when a few tokens are put in front of the text. It is the first model here that also takes images: 200 questions of MMStar, 150 right on the wafer and 150 by the exact model; 19 of the 98,833 tokens of its answers about them fail the gate (0.51 to 0.83 below, one 1.80).
  In its chat service the first token after an image comes after 0.08 to 0.45 s, but 0.7 to 1.3 s when the user node is busy with other work; images above 963 tokens (1.5 million pixels) need the encoder on the CPU, which is slow; no video.
* **Qwen4-35B-A3B** is not verified in this sense: its weights are rounded (experts 4-bit, the n-gram table 2-bit; KL 0.135 against the exact model, Qwen's FP8
  release 0.031), and its gate's reference is the model in the wafer's formats. Against it 3 of 3,280 judged tokens fail (0.73 to 1.66 logits), all
  in two chats, by the engine's own arithmetic. Its chat service passed its acceptance on the CS-3, and every token it recorded passed the gate.

GPT-OSS-20B has one failed token in 5,315 (the number of spaces in a table header after 130,000 tokens, the reference's third choice, 0.07 logits below
the first); it was accepted with it. Details in each model's results.

¹ Cerebras' own inference service, as its public documentation lists it ([models](https://inference-docs.cerebras.ai/models/overview),
[dedicated](https://inference-docs.cerebras.ai/dedicated/overview), read on 4 December 2026; for Qwen4 on 12 December). Of these seven checkpoints only Qwen3.8-27B
is on the public API, at about 1,850 tokens/s. GPT-OSS-20B is offered on dedicated deployments without a published speed (the public API has the larger GPT-OSS-120B, at about 3,000 tokens/s);
Cerebras offers a different Gemma 4 (31B) and a different Inkling, on dedicated deployments only. The conditions differ: Cerebras' service samples, serves many
users, keeps the KV cache in full precision and does not say how many systems serve a model; the numbers here are one CS-3, greedy decoding, one conversation.

## Disaggregated decoding

[`disaggregation/`](disaggregation/README.md) uses a CS-3 and GPUs together, so that long contexts can live between the wafer's SRAM and the GPUs' HBM. Two splits were built:

* **Prefill on a GPU, decoding on the wafer, ran for real.** An A100 at NERSC read the prompt, the decode state went over the network into a CS-3 at ALCF, and the
  GPT-OSS-20B program of this repository continued with the same 200 tokens as after its own prefill.
* **Attention and FFN apart, with the KV cache shared,** was tested on up to three Perlmutter nodes: the wafer keeps all weights and as much KV cache as fits, GPUs scan
  the rest or run whole attention layers. These runs used real A100s and a real network, with a clock that replays measured CS-3 times in place of the wafer.

| Finding | Label |
|---|---|
| A state computed on an A100 continues on the wafer: 200 of 200 tokens equal at 85, 8,000 and 32,000 tokens; self transfer up to 130,000 tokens is bit-exact | measured on a CS-3 |
| Loading it through the SDK's host path takes 21 to 24.5 s at every context (the whole 3.36 GB pool is sent), so one A100 is no useful prefill partner for GPT-OSS-20B on this engine | measured |
| A layer's whole KV cache belongs on the wafer when one crossing plus the start of the GPU's scan takes longer than the wafer's own scan of that layer; measured borders are within 8 µs of this rule | derived, checked with real A100s and the clock |
| Step times composed from separately measured parts predict 2,086 coupled runs, each predicted before it ran: median errors 0.2 to 0.5 % | measured, clock as the wafer |
| One wafer with four A100 against the same four A100 alone: 4.2 times faster for one user of Qwen3.8, 5.7 times for four users of GPT-OSS-20B, 1.4 times for 32 | measured, clock as the wafer |

No CS-3 and GPU were ever coupled per layer; several conversations per wafer, layers over several wafers and newer GPUs are modelled only.

## Use a model

You need an ALCF account with CS-3 access. Set up once (clone, weights, the Cerebras SDK 2.10 client environment, one compile on the cluster), then start, chat, stop:

```sh
bin/csl-llm gptoss20b start      # takes a CS-3 through the queue, loads the model, serves an OpenAI-compatible API
bin/csl-llm gptoss20b chat
bin/csl-llm gptoss20b stop       # releases the CS-3 (it also does so after 30 minutes without use)
```

Each model's guide: [GPT-OSS-20B](models/gptoss20b/docs/running-on-alcf.md), [Qwen3.8-27B](models/qwen38/docs/running-on-alcf.md),
[Gemma 4](models/gemma4/docs/running-on-alcf.md), [DeepSeek-V2-Lite](models/deepseek_v2_lite/docs/running-on-alcf.md), [Muse](models/muse/docs/running-on-alcf.md),
[Inkling 2 Mini](models/inkling2_mini/docs/running-on-alcf.md), [Qwen4-35B-A3B](models/qwen4/docs/running-on-alcf.md). `bin/csl-llm models` lists the models
and their programs.

Try it without hardware (Python 3 only, a minute): `sh models/gptoss20b/tools/build.sh` generates the program of 840,000 PEs for GPT-OSS-20B, checks its routes, and
compares it with the one that was measured. Every model has such a script (`program.json` names it).

## Program a model

* [How the SDK is organized](docs/overview.md): the way from a checkpoint to a chat, what is shared, what belongs to a model, how a result is proven.
* [Adding a model](docs/adding-a-model.md): the method, the limits of the wafer that decide a design, and the tests every engine needs.
* [Lessons](docs/lessons.md): what went wrong, by subject, and the rule that prevents it.

| Path | |
|---|---|
| `framework/` | shared by the models: CSL modules (collectives, reductions, run control), the collectives' generator and cost model, link, stride and route checks, program identity, cluster jobs, small simulations, acceptance check and token gate, tokenizer, chat service |
| `models/` | one directory per model: PE programs, generators, host, references, service, tests, documents, evidence |
| `disaggregation/` | decoding with GPUs and a wafer: state transfer, GPU programs, server and cluster models, results |
| `bin/csl-llm` | the models' services under one name |
| `docs/` | overview, method, lessons, [roadmap](docs/roadmap.md) |

## What's next

Images for the other models, sampling, several users at once, KV cache offload, several wafers over RDMA, larger models, and the
parts that the engines now share moving into the framework: [roadmap](docs/roadmap.md).

## License

MIT ([LICENSE](LICENSE)). Model weights, compiled programs and the Cerebras SDK are not included. See [third-party material](THIRD-PARTY.md) for the checkpoints and
their licences, and for the few files of others that are included.

This research used resources of the Argonne Leadership Computing Facility, a U.S. Department of Energy (DOE) Office of Science user facility at Argonne National
Laboratory, and of the National Energy Research Scientific Computing Center (NERSC), a DOE Office of Science user facility.

Author: Lingzhi Yang.
