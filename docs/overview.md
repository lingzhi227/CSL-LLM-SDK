# Overview: Qwen3.8-27B-FP8 on one Cerebras CS-3 (release rc3)

This repository is an inference engine for **Qwen3.8-27B-FP8**, written by hand in CSL, that runs the whole model
on **one WSE-3 wafer** of a Cerebras CS-3 at ALCF: all 64 decoder layers (48 Gated DeltaNet and 16 full-attention
layers) with their FP8 weights, the final norm, the vocabulary head (248,320 x 5,120) with a greedy argmax, the
token embedding table, and the checkpoint's MTP layer, which drafts tokens for speculative decoding.

The token loop is closed on the wafer. The host writes a turn's prompt once and launches the program once; the
wafer feeds every token it makes back into its own embedding table, verifies 3 drafts per pass, and the host only
reads the tokens from a log. The KV cache is paged and stored in FP8, with room for **44,352 positions** per
conversation. Around the engine there is a small service: a multi-turn session that stays on the wafer between
turns, a new conversation reset on the chip, an OpenAI-compatible HTTP server with SSE streaming, terminal chat
clients for the ALCF user node and for a Mac, and a launcher that releases the CS-3 after 30 minutes without use.

It is a research prototype: greedy decoding only, one conversation at a time, text only, no tool calls.

* What it does and how to use it: the [README](../README.md) and [running on ALCF](running-on-alcf.md), with the
  known limits in its section 8.
* Speed, start-up and the service as measured: [results](results.md).
* Quality: [numerics and quality](numerics-and-quality.md).
* How it works: [architecture](architecture.md).

The previous release, rc2 (18,496 positions, no speculative decoding), is this repository's first commit.

## Documentation

Start with these:

| Document | What it covers |
|---|---|
| [architecture](architecture.md) | the wafer map, a region's 16 layers, hand-offs, the vocabulary head, the embedding table, the closed token loop, the paged FP8 KV cache, the conversation reset, the host side |
| [numerics and quality](numerics-and-quality.md) | where the numerics differ from the official model, the FP8 KV cache, the CPU-reference gate and its results, the open post-EOS item |
| [results](results.md) | speed against context, start-up, sessions and the service, the gates |
| [running on ALCF](running-on-alcf.md) | the packaged release, the launcher, the Mac scripts, the API, the hold policy, limits |
| [developer guide](developer-guide.md) | the source map, generating, link-checking, compiling and running the program, the tests, compile-cost lessons |
| [future work](future-work.md) | the ~44K-position build, speculative decoding with the MTP layer, dataflow speed, serving |
| [evidence](../evidence/README.md) | the CS-3 run records and gate results behind the numbers |

**Design notes.** The source comments cite these notes by name and section (`docs/lmhead.md §7`). They are the
development notes, edited for outside readers; they go deeper than the documents above and record how each part
was measured and verified.

| Note | Topic |
|---|---|
| [region](region.md), [layer-plan](layer-plan.md) | one region's 16 layers: roles, the two phase orientations, how every block maps onto it |
| [collectives](collectives.md) | multicasts, chain and tree reductions, the color registry, the cost model |
| [fp8-quantizer](fp8-quantizer.md) | the FP8 activation quantizer and the weight decode |
| [gdn-band](gdn-band.md), [gdn-state](gdn-state.md) | the Gated DeltaNet band and state PEs |
| [attn-band](attn-band.md), [attn-core](attn-core.md), [kv-pages](kv-pages.md) | the attention band, the attention kernels, the paged FP8 KV cache |
| [region-handoff](region-handoff.md) | the hand-off of h between regions and to the head |
| [lmhead](lmhead.md) | the vocabulary head, the closed token loop and its CS-3 runs |
| [embedding](embedding.md) | the on-wafer embedding table and its packing |
| [host](host.md), [emulator](emulator.md) | the host device contract, the engine emulator, the gate |
| [session](session.md), [serve](serve.md), [serving](serving.md) | the resident session, the HTTP service, the host-wafer protocol |
| [debugging](debugging.md) | diagnosing simulator stalls and wrong values with the SDK tools |
| [context-max](context-max.md), [memory-budget](memory-budget.md), [floorplan](floorplan.md) | memcpy-free cells (used by the release), the memory budget and the larger-context floorplans (not built into the release) |
| [mtp](mtp.md), [speed-path](speed-path.md) | speculative decoding with the MTP layer and the speed plan (future work; the position tag the release uses is described in mtp.md §7.3-7.4) |

## Layout of the repository

| Path | Contents |
|---|---|
| `csl/` | the device programs (PE code) that the release program compiles, and nothing else: `mlp/` the region's heads, cells and row ends; `gdn/` the Gated DeltaNet band and state PEs; `attn/` the attention band and the paged KV cache; `lmhead/` the vocabulary head and the loop corner; `mtp/` the MTP region's cells, loaders and row ends; `lib/` shared modules (FP8, vector math, collectives, run control, hand-off, the embedding holders and decoder) |
| `gen/` | Python generators: geometry, colors, routes and parameters of every program, emitted as a CSL layout plus a `plan.json` (no SDK needed) |
| `host/` | the host side: checkpoint reader, weight packing and uploads, the wafer device, the closed-loop protocol, the resident session, the emulator and the CPU-reference device |
| `ref/` | numpy references of the device programs in the engine's exact operation order (bit-exact models) |
| `serve/` | the OpenAI-compatible server, the scheduler, the tokenizer, the terminal client, the launcher (`serve/bin/qwen38`) and the Mac scripts (`serve/mac/`) |
| `tests/` | tests without hardware (session, serving, service, tokenizer, dry load), the region simulator test, the CS-3 session test and the CPU-reference gate |
| `tools/` | the release build and its checks (`build_rc3.sh`), the compile from a checkout, the link check, the ALCF job tool (compile, run, artifact cache) and the release packager |
| `evidence/` | the CS-3 run records, the gate results and the demo transcript of this release |
| `docs/` | the documentation and the design notes (above) |

## What is and is not published

The source here is the code of the release `rc3` with comments edited for outside readers. The CSL programs are
byte-identical to the ones the release's artifact was compiled from; `SOURCE_EXPORT.json` lists every file with
its source path, both hashes and what changed. Model weights, the tokenizer files, compiled artifacts, ELF files
and the Cerebras SDK are not included. The checkpoint is Hugging Face `Qwen/Qwen3.8-27B-FP8` at revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, under its publisher's license. The code is under the
[MIT license](../LICENSE). The CPU reference that the quality gate uses is published separately in
[`models/qwen38-singlewse/reference`](https://github.com/lingzhi227/csl-llm-sdk/tree/main/models/qwen38-singlewse/reference) of the csl-llm-sdk repository.
