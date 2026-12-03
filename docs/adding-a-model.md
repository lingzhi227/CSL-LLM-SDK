# Adding a model

This is how the two models in this repository were built, with the problems that shaped the method. Qwen3.8-27B came first and paid for most of the lessons;
GPT-OSS-20B was planned with them and reached its first tokens on the CS-3 with the first full-wafer compile.

## What limits you

Not the arithmetic. A block of either model spends most of its time on the wires and in fixed per-operation costs, and most rework came from four budgets:

| Budget (WSE-3) | Why it bites |
|---|---|
| 48 KB of memory per PE, code included | every KB in a cell program costs 0.5 to 0.7 GB of the wafer; a feature is often decided by a few hundred bytes of stack room |
| 6 input queues and 8 microthreads per PE, about 20 usable colors | the PEs where streams meet run out of queues first. Sharing a queue at run time needed a hand-written protocol every time, and caused the bugs that only showed on hardware |
| number of distinct PE programs | every different parameter value makes another program; the load takes about a minute per thousand. Give PEs their identity as data, not as parameters |
| a full compile takes 20 minutes to 2 hours, and a stall on the wafer shows you nothing | find everything you can before that: generators that verify, the link check, the simulator at small size, one region on the CS-3 before the whole wafer |

Rules that came out of it, and that the GPT-OSS program follows:

1. Bind every queue once, at load. No run-time rebinding, no run-time route changes.
2. Routes do not depend on data. An expert of a mixture-of-experts model is an index into a cell's memory, not a place on the wafer.
3. Layer, row and expert numbers are run-time data. A compile parameter may depend only on a PE's role.
4. One program per role, one version of it. No feature switches that exclude each other.
5. Counters that live across tokens are reset per token or compared by wrap-safe difference (a 16-bit counter that wrapped after 2,048 passes once cost four long runs).
6. Flow control is back-pressure on dedicated queues along a linear pipeline.
7. Bytes come from a link, cycles from a run, context from a floorplan. Estimates of all three were wrong by up to a factor of two.
8. Leave room at the busiest PEs for what comes later: the token loop, the end of a turn, going back in a conversation.

## The steps

**1. Settle the numerics on the CPU, before any kernel.** Write the model as a small CPU reference with three arithmetics: the official one, an exact one (f32
everywhere), and the one you plan for the wafer. Run them on real text and compare tokens, routing decisions and value ranges
(`models/gptoss20b/experiments/E1-numerics`). This is where you learn that a tensor overflows a 16-bit format, or that the official chain itself is further from the
exact model than yours is.

**2. Check that the formats fit exactly** (`models/gptoss20b/experiments/E2-formats`): which tensors are exact in which format, what every weight decodes to.

**3. Place the model.** Pencil first: which values live where, what moves along rows and columns, which PEs meet how many streams. A cost model with measured
collective costs (`framework/gen/collectives.py`, `models/gptoss20b/plan/cost_model.py`) compares tilings; memory and KV decide more often than time does.

**4. Write one block at a time:** the PE programs, the generator that places them, and the numpy twin. The generator verifies its own routes. Run it in the simulator
at 16 x 16 cells; the twin must match bit for bit. Simulations slow down with the number of PEs, and uploading weights dominates them: use the smallest shape that
still has every role.

**5. Link-check the production size** (`framework/tools/mini_link.py`): minutes instead of a failed compile.

**6. One region on the CS-3** with real weights and a real text, against the twin, before the whole wafer. It also gives the real cycles of every block.

**7. Close the loop:** hand-offs between regions, embedding, head, the token back to the first layer. A small ring of regions in the simulator.

**8. The whole wafer, once.** Generate, compare the identity, link, compile, run. Then the gate on the wafer's own tokens.

**9. Long contexts with real text.** Prompts of every length up to the limit, with facts hidden at several depths, so that the answer shows at a glance whether
attention reaches them (`models/gptoss20b/tests/make_long.py`); the gate on the same runs. Random or repeated caches measure time, not correctness.

**10. The service.** One conversation stays on the wafer; a request feeds only what is new. Chat formats drop the model's reasoning from the history, so a position to
return to is worth building into the cache.

## What to reuse, what to write

| Reuse as it is | Write new |
|---|---|
| collectives and their generator, run control, reductions | the PE programs of your blocks |
| link check, route checks, program identity, the job tool | the placement and the generator of your layout |
| tokenizer, session, server, client | the chat format (`models/gptoss20b/serve/harmony.py` is an example) and the model's `main.py` |
| the method: numpy twin, gate, long prompts | the CPU reference of the model |

`cslc` resolves a relative import against the directory of the tile program, not of the file that contains it. A module in `framework/csl/lib` therefore imports no
other module by path; `framework/tools/compile_key.py` stops on an import that the compiler would not find.

Start from the model closer to yours: GPT-OSS for mixtures of experts, MXFP4 weights and window attention; Qwen3.8 for FP8 weights with W8A8 arithmetic, linear
attention (Gated DeltaNet) and a trained drafting layer (MTP).
