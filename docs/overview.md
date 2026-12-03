# How the SDK is organized

CSL-LLM-SDK is a way to write LLM inference for the Cerebras WSE-3 in CSL, and two models written that way. It is not a compiler: every model has its own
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
| `csl/lib/collectives.csl` | multicast, chain and two-level tree reductions along a line of PEs, with run-time lengths | both models, every block |
| `csl/lib/reduce_op.csl` | reductions with a sum or a maximum chosen per call | both |
| `csl/lib/runctl.csl` | launches and passes | both |
| `csl/lib/vecmath.csl`, `prof.csl` | vector math, stage time stamps | Qwen3.8 |
| `csl/lib/rope_math.csl` | rotary angles at a position, f32 | GPT-OSS |
| `gen/collectives.py` | the color registry, line collectives with their routes, and a cost model fitted to CS-3 measurements | both |
| `gen/emit.py` | layout text of O(width + height), a route map that traces a stream through every router and rejects a PE that uses a color twice | GPT-OSS |
| `tools/mini_link.py` | links one PE of every program class in minutes and reports the stack room: what a full compile would find at its end | both |
| `tools/elf_model.py`, `route_check.py`, `sram_classes.py`, `elf_inventory.py` | number of PE programs before compiling; routes of a layout; memory per program | both |
| `tools/compile_key.py`, `compile.py` | a program's identity; its compile on the cluster from a checkout | both |
| `tools/compare_artifacts.py` | whether two compiled programs load the same bytes into every PE | both |
| `tools/alcf_job.py` | jobs on ALCF's CS-3 cluster from a development machine: compile with an artifact cache, run, watchdog, fetch; simulations | both |
| `serve/bpe.py` | a checkpoint's `tokenizer.json` in plain Python (the cluster's user node has no `tokenizers`) | GPT-OSS |
| `serve/session.py`, `server.py`, `client.py` | the resident conversation, the OpenAI-compatible server, the terminal client | GPT-OSS |
| `serve/cs3-tunnel` | the SSH port forward from a laptop | both |

Qwen3.8 has its own service in `models/qwen38/serve`, written and accepted before the framework's. Both are kept as they were tested; one service for all models
is on the [roadmap](roadmap.md).

## `models/<model>/`

| Directory | Holds |
|---|---|
| `program.json` | the model's program: how to generate it, its compile flags, and its recorded identity (`framework/tools/compile_key.py models/<model>` checks it) |
| `csl/`, `gen/`, `host/`, `ref/`, `serve/`, `tests/`, `tools/` | as above |
| `docs/`, `evidence/` | design, results, how to run it; records of the CS-3 runs and the gate |

Generated programs (`hw/`, `models/qwen38/debug/`), compiled artifacts (`artifacts/`), weights and the Cerebras SDK are not in the repository.

## How a result is proven

1. **Every PE program has a numpy twin** that does the same operations in the same order. The simulator, and on the CS-3 a whole region, must agree with it bit for bit.
2. **The twin is compared with the model.** A CPU reference runs the checkpoint; experiments show how far the wafer's arithmetic is from it before any kernel is written.
3. **The gate judges the wafer's own tokens.** The reference reads the prompt and what the wafer wrote; at every step the wafer's token must be the reference's first
   choice, or a near-tie (its second choice, at most 0.5 logits below). The rule and the counts are in each model's results.
4. **A program has an identity.** A layout and its sources hash to a key, so a claim is always about one exact program.
