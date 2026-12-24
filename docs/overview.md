# How the SDK is organized

CSL-LLM-SDK is a way to write LLM inference for the Cerebras WSE-3 in CSL, and seven models written that way. It is not a compiler: every model has its own
PE programs and its own layout on the wafer. What the models share is the material underneath them and the way they are built and proven.

## From a checkpoint to a chat

```
 checkpoint (unchanged weights)
      |                                   models/<model>/gen      Python, no SDK needed: places the model on the wafer, gives every PE its role,
      |                                                           allocates colors, queues, microthreads; writes layout.csl and plan.json
      |                                   models/<model>/csl      the PE programs, one per role; shared modules from framework/csl/lib
      |                                   framework/tools         link check without a full compile, route checks, program identity
      v
 cluster compile (once) ---> artifact
      |                                   models/<model>/ref      numpy models of the PE programs in the same order of operations (bit for bit),
      |                                                           and a CPU reference of the model itself
      v                                   models/<model>/tests    simulator tests against ref/, CS-3 runs, the token gate
 models/<model>/host: reads plan.json, uploads the weights, starts turns, reads tokens
      |
      v
 service: OpenAI-compatible API on the cluster's user node, one conversation resident on the wafer, terminal chat, released after 30 minutes without use
```

Everything that happens once per token happens on the wafer: embedding, layers, KV cache, vocabulary head, the choice of the next token and its way back to the
first layer. The host does what happens once per request.

## `framework/`: what does not depend on the model

| | | used by |
|---|---|---|
| `csl/lib/collectives.csl` | multicast, chain and two-level tree reductions along a line of PEs, with run-time lengths | all seven, every block |
| `csl/lib/reduce_op.csl` | reductions with a sum or a maximum chosen per call | all but Gemma and Qwen4 |
| `csl/lib/runctl.csl` | launches and passes | all seven |
| `csl/lib/vecmath.csl`, `prof.csl` | vector math, stage time stamps | Qwen3.8 |
| `csl/lib/rope_math.csl` | rotary angles at a position, f32 | all but Inkling |
| `gen/collectives.py` | the color registry, line collectives with their routes, and a cost model fitted to CS-3 measurements | all seven |
| `gen/emit.py` | layout text of O(width + height), a route map that traces a stream through every router and rejects a PE that uses a color twice | all but Qwen3.8 |
| `gen/tiles.py` | a block of PEs given one by one as layout loops over the equal ones | DeepSeek, Muse |
| `gen/simulator.py` | cslc flags of a small program; refuses host channels that kill the simulator | GPT-OSS, Qwen3.8, Gemma |
| `tools/mini_link.py` | links one PE of every program class in minutes and reports the stack room: what a full compile would find at its end | all seven |
| `tools/stride_check.py` | descriptor strides that do not fit, computed with the parameter values of the real layout; part of `mini_link.py` | all seven |
| `tools/elf_model.py`, `route_check.py`, `sram_classes.py`, `elf_inventory.py` | number of PE programs before compiling; routes of a layout (switched routers included); memory per program | the six before Qwen4; Qwen4 `route_check.py` on small layouts, its own `tests/check_layout.py` on the whole wafer |
| `tools/compile_key.py`, `compile.py` | a program's identity; its compile on the cluster from a checkout | all seven |
| `tools/compare_artifacts.py` | whether two compiled programs load the same bytes into every PE | the six before Qwen4 (it has its own `tools/elfcmp.py`) |
| `tools/alcf_job.py` | jobs on ALCF's CS-3 cluster from a development machine: compile with an artifact cache, run, fetch; simulations of the committed tree | all seven, `disaggregation/` |
| `tools/run_guard.py` | the part of a job that runs on the cluster's node: starts the test and stops it if it hangs, by the run's own state | through `alcf_job.py` |
| `tools/sim.py` | small simulations and one-PE kernel tests of the working tree, on any machine with the SDK | Gemma, Inkling, Qwen4; while writing programs |
| `accept/long_prompts.py`, `check.py`, `results.py` | long prompts with hidden codes; what is wrong with a run's output, in seconds; one form of result file | Gemma, DeepSeek, Qwen4 (long prompts); `check.py` also reads GPT-OSS's results and service records |
| `accept/gate.py` | the token gate without the model: kept states, verdicts that survive a restart, a mark only for a finished judgement | new models (the seven have their own `tests/gate.py`) |
| `tests/` | `test_*.py` run anywhere (`python3 framework/tests/run_all.py`); `check_bpe.py` needs `tokenizers`, `probe_channels.py` the SDK, `smoke/` a CS-3 for a minute | |
| `serve/bpe.py` | a checkpoint's `tokenizer.json` (byte-level BPE) in plain Python, with the characters of Unicode 16 whatever the interpreter knows (the cluster's user node has Python 3.11 and no `tokenizers`) | GPT-OSS, DeepSeek, Muse, Inkling, Qwen4; its `Stream` also Gemma |
| `serve/session.py`, `server.py`, `client.py` | the resident conversation, the OpenAI-compatible server, the terminal client | all but Qwen3.8; Muse extends them |
| `serve/images.py` | images in a service: files out of requests, ids of their tokens, the store with their vectors, an encoder as a process | Inkling |
| `serve/cs3-tunnel` | the SSH port forward from a laptop | all seven |

Qwen3.8 has its own service in `models/qwen38/serve`, written and accepted before the framework's; Gemma keeps its own tokenizer (not byte-level BPE), and Muse's
service adds stop strings, structured output and replay to the framework's. All are kept as they were tested; one service for all models is on the
[roadmap](roadmap.md).

## `models/<model>/`

| Directory | Holds |
|---|---|
| `program.json` | the model's program: how to generate it, its compile flags, and its recorded identity (`framework/tools/compile_key.py models/<model>` checks it) |
| `csl/`, `gen/`, `host/`, `ref/`, `serve/`, `tests/`, `tools/` | as above |
| `docs/`, `evidence/` | design, results, how to run it; records of the CS-3 runs and the gate |

Generated programs (`hw/<model>/`, `models/qwen38/debug/`), compiled artifacts (`artifacts/`), weights and the Cerebras SDK are not in the repository.

`disaggregation/` is not a model: it holds the split-decoding study (GPU programs, the transfer of a decode state into the GPT-OSS engine, server and cluster
models, results), and uses `models/gptoss20b` and `framework/tools/alcf_job.py` for its CS-3 runs.

## How a result is proven

1. **Every PE program has a numpy twin** that does the same operations in the same order. The simulator, and on the CS-3 a whole region, must agree with it bit for bit.
2. **The twin is compared with the model.** A CPU reference runs the checkpoint; experiments show how far the wafer's arithmetic is from it before any kernel is written.
3. **The gate judges the wafer's own tokens.** The reference reads the prompt and what the wafer wrote; at every step the wafer's token must be the reference's first
   choice, or a near-tie (its second choice, at most 0.5 logits below). The rule and the counts are in each model's results.
4. **A program has an identity.** A layout and its sources hash to a key, so a claim is always about one exact program. The key contains the files' paths, the
   content does not: when a model moved into this repository its key changed and its content stayed that of the program measured on the CS-3.
