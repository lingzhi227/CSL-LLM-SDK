# CSL-LLM-SDK

LLM inference on the Cerebras WSE-3, written by hand in CSL: the tools and shared modules to program a model for the wafer, and the models programmed with them so far. Each
runs entirely on one CS-3: layers, KV cache, embedding, vocabulary head and the token loop are on the chip, and the host is not in the loop.

## Supported models

| | [GPT-OSS-20B](models/gptoss20b/README.md) | [Qwen3.8-27B](models/qwen38/README.md) |
|---|---|---|
| Architecture | mixture of experts (32 experts, 4 per token), window and full attention | dense, Gated DeltaNet and full attention |
| Weights, unchanged | MXFP4 and BF16, 14 GB | FP8, 29 GB |
| Context on the wafer | 131,072 tokens, f16 KV cache | 44,352 tokens, FP8 KV cache |
| Decode, short context | 2,199-3,192 tokens/s | 810-1,227 tokens/s |
| Decode, long context | 1,902 tokens/s after 64,000 tokens, 1,632 after 130,000 | 568 tokens/s from 40,000 tokens to the limit |
| Reading a prompt | 6,312-8,413 tokens/s | 1,559 tokens/s |
| Speculative decoding | guesses looked up in the conversation | the checkpoint's own drafting layer (MTP) |
| Service | OpenAI-compatible, resident conversation, function calls | OpenAI-compatible, resident conversation |

Measured on CS-3 systems of the Argonne Leadership Computing Facility (ALCF); records are in each model's `evidence/` (of the Qwen3.8 release, the tokens). The output of speculative decoding is the same as without
it. Quality is judged token by token against a CPU reference: [GPT-OSS](models/gptoss20b/docs/results.md#quality), [Qwen3.8](models/qwen38/docs/numerics-and-quality.md).

This is a research prototype: greedy decoding, one conversation at a time, text only.

## Use a model

You need an ALCF account with CS-3 access. Set up once (clone, weights, the Cerebras SDK 2.10 client environment, one compile on the cluster), then start, chat, stop:

* [GPT-OSS-20B on ALCF](models/gptoss20b/docs/running-on-alcf.md)
* [Qwen3.8-27B on ALCF](models/qwen38/docs/running-on-alcf.md)

```sh
bin/csl-llm gptoss20b start      # takes a CS-3 through the queue, loads the model, serves an OpenAI-compatible API
bin/csl-llm gptoss20b chat
bin/csl-llm gptoss20b stop       # releases the CS-3 (it also does so after 30 minutes without use)
```

## Program a model

* [How the SDK is organized](docs/overview.md): the way from a checkpoint to a chat, what is shared, what belongs to a model, how a result is proven.
* [Adding a model](docs/adding-a-model.md): the method, the limits of the wafer that decide a design, and what the first two models taught us.

| Path | |
|---|---|
| `framework/` | shared by the models: CSL modules (collectives, reductions, run control, vector math), the collectives' generator and cost model, link and route checks, program identity, cluster jobs, tokenizer, chat service |
| `models/` | one directory per model: PE programs, generators, host, references, service, tests, documents, evidence |
| `bin/csl-llm` | the models' services under one name |
| `docs/` | overview, method, [roadmap](docs/roadmap.md) |

Try it without hardware (Python 3 only, a minute): `sh models/gptoss20b/tools/build.sh` generates the program of 840,000 PEs for GPT-OSS-20B, verifies its routes, and compares it with
the one that was measured.

## What's next

Sampling, several users at once, KV cache offload to the host, agentic use, several wafers over RDMA, larger models, reinforcement learning rollouts, and more model families:
[roadmap](docs/roadmap.md).

## License

MIT ([LICENSE](LICENSE)). Model weights, compiled programs and the Cerebras SDK are not included. The checkpoints are `openai/gpt-oss-20b` and `Qwen/Qwen3.8-27B-FP8` on Hugging Face, under
their publishers' licenses. `models/qwen38/reference/sources` is Hugging Face Transformers code under Apache-2.0.
