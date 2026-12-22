# Gemma 4 26B A4B on one Cerebras CS-3, in CSL

Google's Gemma 4 26B A4B, a mixture-of-experts model, running entirely on one CS-3 wafer (WSE-3): all 30 layers with all 128 experts of each, the embedding, the vocabulary head, the token
loop, and a KV cache for 131,508 positions. The host writes a prompt and reads the tokens; it is not in the loop. The weights are those of Google's checkpoint trained for 4 bits
(`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`), taken exactly: every weight of that checkpoint is a 4-bit integer times a step, and the wafer holds the integers and the steps.
Hidden vectors and sums are f32, the KV cache is f16.

**State: verified, with one failed token** (below): the whole model runs, its chat service was accepted on the CS-3, and all its recorded tokens were judged against an exact model. The
program was built again from a clone of this repository and gave the same tokens on the CS-3 ([evidence](evidence/README.md)).

## Performance (measured on an ALCF CS-3, run `wafer-hw-004`)

Tokens per second, from the time stamps of the PE that drives the token loop (749 MHz). Greedy decoding. Every prompt was decoded twice from the same state, without and with guesses;
the tokens are the same.

| Prompt | Prompt tokens | Decode without guesses | Decode with guesses | Reading the prompt |
|---|---:|---:|---:|---:|
| JSON | 42 | 1,393 | **2,388** | 15,500 |
| mathematics | 89 | 1,387 | **2,140** | 18,100 |
| code with explanation | 37 | 1,389 | **1,915** | 15,000 |
| Chinese text | 33 | 1,389 | **1,586** | 14,500 |
| chat (travel question) | 31 | 1,389 | **1,546** | 14,200 |
| questions about a text | 8,000 | 1,319 | **1,846** | 19,200 |
| questions about a text | 32,000 | 1,175 | **1,548** | 16,100 |
| questions about a text | 64,000 | 1,035 | **1,558** | 13,500 |
| questions about a text | 130,000 | 830 | **1,117** | 10,200 |

| | |
|---|---|
| Context | 131,508 positions per conversation, f16 KV cache |
| Load | about 28 minutes after the queue: 24 for the program, 4 for the weights |
| Compile | 17 minutes on the cluster, once |

## Quality

`tests/gate.py`: an exact model (the published formulas, f32 everywhere, the checkpoint's weights) reads the prompt and the wafer's own tokens. At every step the wafer's token must be the
exact model's first choice, or its second choice at most 0.5 logits below (a near-tie).

**5,512 tokens judged: 5,503 equal, 8 near-ties, 1 failure.** By text: [results](docs/results.md#quality).

**The failed token.** In the chat service's acceptance, the answer to `request10` (a question about a text of 28,659 tokens), token 71: the wafer wrote " controlled", the exact model's first
choice is " the", and " controlled" is its second choice, 0.535 logits below (0.532 in f64; the limit is 0.5). It comes from the rounding the wafer was designed with, not from a fault: the
wafer's hidden vectors around this token are as far from the exact model as the planned arithmetic is ([results](docs/results.md#the-failed-token)).

**A mistake of the model.** After a 130,000-token prompt with three hidden access codes, the answer names all three codes but exchanges two of the rooms. The exact model chooses the same token
at all 220 positions of this answer. After 8,000, 32,000 and 64,000 tokens the answers are right.

## How it works, in short

Fifteen regions of 176 x 176 cells hold two layers each and pass the hidden vector on, neighbour to neighbour. A cell keeps its slice of all 128 experts; an expert is an index into the cell's
memory, so no route depends on which experts a token uses. Below each region lies the KV cache of its window layers; the five full-attention layers have caches of their own, 234 x 176 PEs
each. The vocabulary lies in a strip at the edge of the wafer, with the driver of the token loop. While one token travels through the 15 regions, the driver feeds up to 13 guesses behind it:
the continuation of the last place in the conversation where the same words occurred. They use regions that would be idle, and wrong ones are taken back, so the output never changes.
[Design](docs/design.md).

## Use

[Running on ALCF](docs/running-on-alcf.md): set up once (clone, weights, their exact 4-bit form, packed weights, SDK environment, one compile), then

```sh
bin/csl-llm gemma4 start
bin/csl-llm gemma4 chat
bin/csl-llm gemma4 stop
```

The server speaks OpenAI's chat completions: streaming, function calls, thinking on request. A conversation stays on the wafer between turns.

## Known limits

* Greedy decoding only, one conversation at a time, text only (the model also takes images).
* 131,508 positions; the model is made for 262,144. The KV cache of the full-attention layers is the limit.
* Loading takes about 28 minutes after the queue, most of it for about 22,000 program images, 18,601 of them cells ([why](docs/design.md#7-hand-offs)).

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md), [lessons](docs/lessons.md) |
| `csl/` | the PE programs: cell, stream, mid, router; band and the two pools; table, pick, merge, driver, lookup |
| `gen/` | generators of the layout, packers of the weights |
| `ref/` | `model.py` (torch: exact, official BF16 and the wafer's arithmetic; CPU or GPU), `*_engine.py` (numpy, bit for bit the PE programs) |
| `host/`, `serve/` | loading, turns; tokenizer, chat format, server, launcher |
| `tests/` | one-PE kernel tests (`micro/`), simulator tests, CS-3 runs, the gate, long prompts, acceptance of the service |
| `tools/` | `build.sh` (the production program), `convert.py` (the exact 4-bit form), `pack_wafer.py` (packed weights), `sim_build.sh`, `cell_size.sh` |
| `experiments/`, `plan/` | the checkpoint's grid and the numerics; cost model and floorplan search |
| `evidence/` | records of the CS-3 runs and the gate |
