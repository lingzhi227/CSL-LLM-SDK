# Inkling 2 Mini on one Cerebras CS-3, in CSL

**Verified at 1,024 positions.** The whole text model of Thinking Machines' Inkling 2 Mini runs on one CS-3 wafer (WSE-3): 24 layers, of which layers 6 to 17 run three times
(48 layer applications per token), 128 experts per layer with 8 chosen per token, the embedding, the vocabulary head, the choice of the next token and the token loop. The host
gives a prompt and reads the tokens; it is not in the loop. The checkpoint's weights are used in their own formats (NVFP4 and MXFP8 experts, the BF16 matrices exact as f16); the
hidden states are f32, keys and values f16.

This release keeps the newest 1,024 positions of every layer application on the wafer: a conversation can be up to 1,024 tokens long. Longer contexts and the checkpoint's
draft model are on the [roadmap](#not-in-this-release), not in this release.

## Performance (measured on an ALCF CS-3, run `model-hw-002`)

| | |
|---|---|
| Decode, plain | 751 tokens/s (751.3 to 751.5 on five texts) |
| Decode with guesses from the conversation | 864 to 997 tokens/s, depending on how much the answer repeats the conversation |
| Reading a prompt | 4,223 to 4,864 tokens/s (prompts of 34 to 84 tokens) |
| Context | 1,024 positions per conversation (the service keeps 1,000), f16 keys and values; measured up to 484 positions |
| Load | about 24 minutes after the queue: the program (17,583 PE images, about 20 minutes), then weights and vocabulary (about 4 minutes) |
| Compile | 16 minutes on the cluster, once |

Speeds are the wafer's own: the PE that drives the token loop stamps every token with its cycle counter (749 MHz).

**Quality.** An exact model (the published formulas in f32, the checkpoint's weights) reads every prompt with the wafer's own answer. At every step the wafer's token must be the
exact model's first choice, or within 0.5 logits of it. On the five texts of the measured run: of 1,865 tokens, 1,851 are its first choice, 14 are within 0.5, **none fails**.
On a three-turn conversation through the chat service: of 482 tokens, 474 are the first choice, 7 within 0.5, and **one fails** (0.71 below, in the model's thinking).
Details: [results](docs/results.md).

## How it works, in short

Fourteen regions of 144 x 288 cells hold the 24 layers (two NVFP4 layers or one MXFP8 layer each); six of them form the loop of layers 6 to 17, which every position goes
around three times. Every cell keeps its slice of all 128 experts of its layers, so an expert is an index into the cell's memory and no route depends on the choice. The
residual stream of this model is a set of up to five states mixed by a learned softmax before every sublayer; one PE per region (the root) keeps their dot products and does
the mixing in one round trip. At one end of each region the band and the ring keep the keys and values of the newest 1,024 + 64 positions of every application. A strip at
the wafer's edge holds both vocabulary tables, picks the next token and runs the loop; while a position travels, the driver sends guesses behind it, the continuation of the last
place in the conversation where the same words occurred. Wrong guesses are taken back, so the output never changes. [Design](docs/design.md).

## Use

[Running on ALCF](docs/running-on-alcf.md): set up once (clone, weights, SDK environment, convert the weights, one compile), then

```sh
models/inkling2_mini/serve/bin/inkling start
models/inkling2_mini/serve/bin/inkling chat
models/inkling2_mini/serve/bin/inkling stop
```

The server speaks OpenAI's chat completions, with `reasoning_effort` and function calls. A conversation stays on the wafer between turns; a request feeds only what is new.

## Known limits

* **Context 1,024 positions.** The service is set to 1,000 (`INKLING_POSITIONS`): a longer prompt is refused, an answer stops at the limit (finish reason `context`),
  and the conversation has to start again.
* Speeds were measured up to 484 positions. The ring's work per position does not depend on how full it is (every slot of a page is computed, hidden ones are masked), so
  the same speed is expected up to 1,024, but it has not been measured.
* One token of the service's conversation fails the gate (above): the wafer's arithmetic (f32 sums, f16 activations and keys and values) is closer to the exact model than
  the official BF16 arithmetic is (`experiments/E1-numerics`), but not equal to it.
* Greedy decoding only; one conversation at a time; text only (the checkpoint also takes images).

## Not in this release

On the [roadmap](../../docs/roadmap.md):

* **Long contexts.** The floorplan keeps room behind the regions with a full-attention layer for an *old pool* of all earlier positions of those layers. The code has a
  first version of it (`csl/ocache.csl`, `oscan.csl`, `osoftmax.csl`, `oweights.csl`, the `old` option of `gen/pool.py`), tested in the simulator only; it is not part of the
  production program and is not verified.
* **The checkpoint's draft model** (`mtp.safetensors`, a block of 8 positions through 3 dense layers): room for it is kept on the wafer; nothing of it is built.

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md); [the model as it has to be computed](docs/model.md), [band and ring](docs/pool.md), [vocabulary strip and token loop](docs/vocab.md), [lessons](docs/lessons.md) |
| `csl/` | one program per kind of PE, each with its data flow in the header comment; `csl/lib/`: modules (two-level reduce, f16 products, the 8 largest, tanh in f16, 2^x and the logistic function, rsqrt and 1 / x by Newton steps) |
| `gen/` | generators of the layout (`region.py`, `pool.py`, `vocab.py`, `wafer.py`; `place.py`: blocks moved, mirrored and turned) and the packers of the weights |
| `ref/` | `model.py` (torch: exact, official BF16 and the wafer's arithmetic), checked against the official code in `ref/official`; numpy twins of the PE programs, bit for bit |
| `host/`, `serve/` | loading, turns, the device; chat format, server, launcher |
| `tests/` | one-PE kernel tests (`micro/`), simulator tests of regions, pools, strip and small wafers, CS-3 runs (`run_model.py`), the gate (`gate.py`), the five prompts (`texts/`), checks without hardware |
| `tools/` | `build.sh` (the production program), `fetch.sh` (the checkpoint), `convert.py` (its weights in the wafer's layout) |
| `experiments/`, `plan/` | formats (E0) and numerics (E1) on the CPU; the cost model |
| `evidence/` | records of the CS-3 runs |
