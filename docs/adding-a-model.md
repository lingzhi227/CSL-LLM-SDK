# Adding a model

This is how the models in this repository were built, with the problems that shaped the method. Qwen3.8-27B came first and paid for most of the lessons;
GPT-OSS-20B was planned with them and reached its first tokens on the CS-3 with the first full-wafer compile. Gemma 4, DeepSeek-V2-Lite, Muse and Inkling 2 Mini
were then built with the same method, in parallel, and Qwen4-35B-A3B after them; what they added is in the tests below and in the [lessons](lessons.md).

## What limits you

Not the arithmetic. A block of either model spends most of its time on the wires and in fixed per-operation costs, and most rework came from four budgets:

| Budget (WSE-3) | Why it bites |
|---|---|
| 48 KB of memory per PE, code included | every KB in a cell program costs 0.5 to 0.7 GB of the wafer; a feature is often decided by a few hundred bytes of stack room |
| 6 input queues and 8 microthreads per PE, about 20 usable colors | the PEs where streams meet run out of queues first. Sharing a queue at run time needed a hand-written protocol every time, and caused the bugs that only showed on hardware |
| number of distinct PE programs | every different parameter value makes another program; the load takes about a minute per thousand. Give PEs their identity as data, not as parameters |
| a full compile takes 20 minutes to 2 hours, and a stall on the wafer shows you nothing | find everything you can before that: generators that verify, the link check, the simulator at small size, one region on the CS-3 before the whole wafer |

Rules that came out of it, and that the later programs follow:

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

While you write, `framework/tools/sim.py` builds and runs small programs on any machine with the SDK, and tests one kernel on one PE in seconds.

**5. Link-check the production size** (`framework/tools/mini_link.py`): minutes instead of a failed compile. It also computes every descriptor stride, which the compiler
cuts off without a word. `framework/tools/elf_model.py` counts the program images, which
decide how long the load takes.

**6. One region on the CS-3** with real weights and a real text, against the twin, before the whole wafer. It also gives the real cycles of every block.

**7. Close the loop:** hand-offs between regions, embedding, head, the token back to the first layer. A small ring of regions in the simulator.

**8. The whole wafer, once.** Generate, compare the identity, link, compile, run. Then the gate on the wafer's own tokens.

**9. Long contexts with real text.** Prompts of every length up to the limit, with codes hidden at several depths (`framework/accept/long_prompts.py`), so that the answer shows
at a glance whether attention reaches them. Right after the run `framework/accept/check.py` says whether anything is wrong with the output, in seconds; then the gate judges the
same runs (below). Random or repeated caches measure time, not correctness.

**10. The service.** One conversation stays on the wafer; a request feeds only what is new. Chat formats drop the model's reasoning from the history, so a position to
return to is worth building into the cache.

**11. Images**, if the model takes them, come last: their vectors are spare rows of the embedding table, so the engine changes in one place. [How Inkling 2 Mini does it, and what the other models need](../models/inkling2_mini/docs/images.md).

## Tests every engine needs

Most lines are here because a fault reached the CS-3 without them, in at least one engine; the others because no other test looks there. The twin must match bit for bit.

| Test | Where | What it catches (**seen** in an engine) |
|---|---|---|
| Every kernel on one PE against its twin, **at the production page and tile size** | simulator, seconds | **seen:** a descriptor stride that fits the small page of the test and not the real one |
| **Several layers and several consecutive positions in one simulation** | simulator | **seen:** a task left over from one step that ran in the next: every test had started from a fresh state |
| **Every border of a chunk, slot, page and window**: across it in consecutive positions, and back over it, after junk was written | simulator | **seen:** a page that waited for ever after going back from 7 slots to 6; wrong scores in every step with a second chunk |
| A small ring of all regions: a prompt in parts, going back, guesses right and wrong, guesses switched off | simulator | hand-offs, which no test of one region sees |
| More positions under way than regions, for more than 20 positions; delays injected at a late stage | simulator | **seen:** packets that overtook each other from the 19th pass on |
| Link and strides at the production size with the real parameters; routes of the finished wafer against the planned paths | no simulator | **seen:** too little memory, an address of more than 16 bits, 404 sends without a receiver; each cost a full compile |
| One region with real weights and real text against the twin, at positions near 0 **and near the limit of the context** | CS-3 | what the simulator orders and the hardware does not |
| The whole model on short texts, then on prompts of 8,000 tokens up to **the longest context**; every prompt decoded plainly and with guesses from the same state | CS-3, minutes | **seen:** number ranges checked at 8,000 tokens and exceeded at 130,000; full attention that saw an eighth of every key, with short texts all right |
| Thousands of passes from position 0 in one load | CS-3 | **seen:** a 16-bit counter that wrapped after 2,048 passes |
| Turns of a conversation through the service, and the gate on every turn's whole prompt | CS-3 | memory that is not that of the whole prompt after going back |
| `framework/accept/check.py` with `--context` set to the limit, then the gate on **all** of these outputs | any machine | **seen:** an output of one token 700 times; number ranges left long before the tokens were wrong |

The gate of a new model is its exact reference and one call; states of long prompts, verdicts and the mark at the end are taken care of:

```python
# models/<model>/tests/gate.py
class Exact:
    name, where = "golden", f"cpu, torch {torch.__version__}"         # arithmetic and weights; what judges
    def __init__(self, root): self.m = Model(Weights(root), "golden")
    def reset(self): self.m.reset()
    def read(self, ids): self.m.forward(ids, last_only=True)
    def logits(self, ids): return self.m.forward(ids)                 # [tokens, vocabulary]
    def save(self, file): torch.save(self.m.state(), file)
    def load(self, file): self.m.restore(torch.load(file))

framework.accept.gate.main(lambda p: p.add_argument("--model", required=True), lambda a: Exact(a.model))
```

The run script writes its results with `framework/accept/results.py`, with the increase of the wafer's range counter per prompt.

More of what went wrong, sorted by subject: [lessons](lessons.md).

## What to reuse, what to write

| Reuse as it is | Write new |
|---|---|
| collectives and their generator, run control, reductions | the PE programs of your blocks |
| link check, route checks, program identity, the job tool, small simulations, the channel check | the placement and the generator of your layout |
| tokenizer, session, server, client | the chat format (`models/gptoss20b/serve/harmony.py` is an example) and the model's `main.py` |
| acceptance check, long prompts, the gate's driver; the method of the numpy twin | the CPU reference of the model, the twins of your kernels |

`cslc` resolves a relative import against the directory of the tile program, not of the file that contains it. A module in `framework/csl/lib` therefore imports no
other module by path; `framework/tools/compile_key.py` stops on an import that the compiler would not find.

Start from the model closer to yours: GPT-OSS for mixtures of experts, MXFP4 weights and window attention; Qwen3.8 for FP8 weights with W8A8 arithmetic, linear
attention (Gated DeltaNet) and a trained drafting layer (MTP); Gemma 4 for 4-bit integer weights with steps, many small regions and full-attention caches of their
own; DeepSeek-V2-Lite for multi-head latent attention and 8-bit weights with scales; Muse for GGUF K-quant weights and a drafter model on the same wafer; Inkling 2 Mini
for layers that run several times and a residual stream of several mixed states; Qwen4 for one region per layer as a pipeline, sparse-attention pools beside the
regions, a hashed n-gram table on the wafer and a drafting layer that keeps up with the main model.
