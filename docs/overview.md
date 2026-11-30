# Overview: Qwen3.8-27B-FP8 on one Cerebras CS-3 (release rc2)

This repository is an inference engine for **Qwen3.8-27B-FP8**, written by hand in CSL, that runs the whole model
on **one WSE-3 wafer** of a Cerebras CS-3 at ALCF:

* all 64 decoder layers (48 Gated DeltaNet and 16 full-attention layers), with the FP8 weights resident on the
  wafer;
* the final norm, the vocabulary head (248,320 x 5,120) and a greedy argmax;
* the token embedding table.

The token loop is closed on the wafer. The host writes a turn's prompt once and launches the program once; the
wafer feeds every token it makes back into its own embedding table, and the host only reads the tokens from a log.
The KV cache is paged and stored in FP8, with room for **18,496 positions** per conversation.

Around the engine there is a small service: a multi-turn session whose KV cache and recurrent state stay on the
wafer between turns, a new conversation reset on the chip without reloading, an OpenAI-compatible HTTP server with
SSE streaming, terminal chat clients for the ALCF user node and for a Mac, and a launcher that releases the CS-3
after 30 minutes without use.

It is a research prototype: greedy decoding only, one conversation at a time, text only, no tool calls.

## Measured on the CS-3

| | |
|---|---|
| Decode speed, one stream | **530 tok/s** at short context (1,414,886 wafer cycles per token at 749 MHz); 519 tok/s at 1K positions, 438 at 5K, 368 at 10K, 309 at 16K, 293 at 18K |
| Prefill | one position per pass, at the same rate as decode: 390 positions/s on average over a 15,982-token prompt (41 s) |
| Context | 18,496 positions per conversation (prompts and replies of all turns together) |
| New conversation | reset on the chip in 1.23-1.32 s, with no reload |
| Start-up | the cluster queue, then 13-16 min to load the program and 29 GB of weights (rc2: 800 s and 918 s) |
| Host work per token | none: the host launches once per turn and polls the wafer's token log every 2 ms |

The per-context numbers come from one run of 18,400 positions on one program load. The acceptance of this release
was driven from a Mac through the same server and scripts that are published here: a 13K-token document followed
by replies up to the context limit (decoded at 341, 338, 325 and 301 tok/s), the limit enforced exactly, a new
conversation on the chip, and four short turns at 512-529 tok/s. See [results](results.md) and
[the demo transcript](../evidence/demo.md).

## Quality

The engine is not bit-identical to the official PyTorch implementation, and it is not meant to be: it keeps the KV
cache in FP8 (the official model keeps it in bf16) and sums in a different order. Its tokens are checked against a
CPU reference fed with the wafer's own tokens, at every generated position:

| Test | Generated | Wafer token = reference's top | Gate (tie, or runner-up within 0.5 logits) |
|---|---:|---:|---|
| `sunny_morning` (28-token prompt) | 37 | 36, and the other is an exact tie | pass |
| 5-turn chat, one conversation | 142 | 138 | pass |
| 16K-token prompt, answer to the model's EOS | 1,980 | 1,956 | 3 positions fail, all near-ties within 1.0 logit |
| acceptance conversation, 13K document to the context limit | 6,472 | 6,382 (98.6 %) | 3 positions fail, all near-ties within 0.625 logits |

The failing positions are near-ties among two or three candidates, and most of them move when only the CPU
reference's own blocking changes. One item is open: a token past the model's EOS (position 17,964 of a run forced past EOS) where
the wafer picked the reference's runner-up, about 3 logits below the top. The service stops at EOS and never
reaches such a position. Everything about the numerics, the gate and these results is in
[numerics and quality](numerics-and-quality.md).

## Quick start

**On ALCF.** Set up your own release once (the weights, the SDK client environment, one cluster compile of
about 2.5 hours, and `tools/make_release.py`; the commands are in [running on ALCF](running-on-alcf.md#1-set-up-once)).
Then, on the user node, with `QWEN38` your release directory:

```sh
$QWEN38/bin/qwen38 start      # takes a CS-3 through the cluster queue and loads it (13-16 min)
$QWEN38/bin/qwen38 status     # queued / loading / ready, and the idle countdown
$QWEN38/bin/qwen38 chat       # a terminal chat; after every reply: wafer tok/s, first token, tokens, context
$QWEN38/bin/qwen38 stop       # releases the CS-3 (also after 30 min without use)
```

From a Mac, three scripts (`serve/mac/`) wrap the same steps, and any OpenAI client can use the API. See
[running on ALCF](running-on-alcf.md).

**Without hardware.** The stub session runs the real host-side protocol on a model of the wafer's corner with the
measured timing, so the server, the clients and the API can be tried anywhere (Python 3 with numpy and jinja2, and
the checkpoint's `tokenizer.json` and `chat_template.jinja`):

```sh
python3 serve/server.py --device stub --model MODEL_DIR --port 8000 &
python3 serve/client.py --url http://127.0.0.1:8000
python3 tests/test_service.py --model MODEL_DIR     # the service checks, on the stub
```

**Rebuild the program.** `sh tools/build_rc2.sh` regenerates the release's wafer program with Python 3.12 in
about a minute and checks it byte for byte against the program the release's artifact was compiled from. The
[developer guide](developer-guide.md) covers the link check, the cluster compile and the tests.

## Limits

* Greedy decoding only: the wafer's head takes the argmax. Sampling parameters are accepted and ignored, and every
  response says so.
* One conversation at a time; requests queue. A request from another conversation replaces the one on the chip.
* 18,496 positions per conversation. A reply that reaches the limit is clipped (`finish_reason: "length"`), and
  later requests are refused with `context_length_exceeded` until a new conversation starts.
* Prefill runs one position per pass: a 16K-token prompt takes about 41 s.
* Text only; no tool calls; thinking (`enable_thinking`) streams inline.
* The CS-3 cluster's appliance service occasionally answers `UNAVAILABLE` (503) during a program load; the server
  then stops and says so, and a retry a few minutes later works.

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
| `csl/` | the device programs (PE code) that the release program compiles, and nothing else: `mlp/` the region's heads, cells and row ends; `gdn/` the Gated DeltaNet band and state PEs; `attn/` the attention band and the paged KV cache; `lmhead/` the vocabulary head and the loop corner; `embed/` the embedding table; `lib/` shared modules (FP8, vector math, collectives, run control, hand-off) |
| `gen/` | Python generators: geometry, colors, routes and parameters of every program, emitted as a CSL layout plus a `plan.json` (no SDK needed) |
| `host/` | the host side: checkpoint reader, weight packing and uploads, the wafer device, the closed-loop protocol, the resident session, the emulator and the CPU-reference device |
| `ref/` | numpy references of the device programs in the engine's exact operation order (bit-exact models) |
| `serve/` | the OpenAI-compatible server, the scheduler, the tokenizer, the terminal client, the launcher (`serve/bin/qwen38`) and the Mac scripts (`serve/mac/`) |
| `tests/` | tests without hardware (session, serving, service, tokenizer, dry load), the region simulator test, the CS-3 session test and the CPU-reference gate |
| `tools/` | the release build check, the link check, the ALCF job tool (compile, run, artifact cache) and the release packager |
| `evidence/` | the CS-3 run records, the gate results and the demo transcript of this release |
| `docs/` | the documentation and the design notes (above) |

## What is and is not published

The source here is the code of the release `rc2` with comments edited for outside readers. The CSL programs are
byte-identical to the ones the release's artifact was compiled from; `SOURCE_EXPORT.json` lists every file with
its source path, both hashes and what changed. Model weights, the tokenizer files, compiled artifacts, ELF files
and the Cerebras SDK are not included. The checkpoint is Hugging Face `Qwen/Qwen3.8-27B-FP8` at revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, under its publisher's license. The code is under the
[MIT license](../LICENSE). The CPU reference that the quality gate uses is published separately in
[`models/qwen38-singlewse/reference`](https://github.com/lingzhi227/csl-llm-sdk/tree/main/models/qwen38-singlewse/reference) of the csl-llm-sdk repository.
