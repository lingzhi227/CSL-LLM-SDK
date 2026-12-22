# Gemma 4 26B A4B on one Cerebras CS-3, in CSL

Google's Gemma 4 26B A4B, a mixture-of-experts model, running entirely on one CS-3 wafer (WSE-3): all 30 layers with all 128 experts of each, the embedding, the vocabulary head, the token
loop, Google's drafter, and a KV cache for 131,508 positions. The host writes a prompt and reads the tokens; it is not in the loop. The weights are those of Google's checkpoint trained for 4 bits
(`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`), taken exactly: every weight of that checkpoint is a 4-bit integer times a step, and the wafer holds the integers and the steps.
Hidden vectors and sums are f32, the KV cache is f16.

**State: verified, with one failed token** (below): the whole model runs, its chat service was accepted on the CS-3, and all its recorded tokens were judged against an exact model.

**Version 2** puts Google's own drafter for this checkpoint on the same wafer. It gives the same tokens as version 1, 1.8 to 3.9 times as fast.

## Performance (measured on an ALCF CS-3, from a clone of this repository, run `walk-version-2`)

Tokens per second, from the time stamps of the PE that drives the token loop (749 MHz). Greedy decoding. Every prompt was decoded twice from the same state, without and with the drafter;
the tokens are the same.

| Prompt | Prompt tokens | Decode without guesses | Decode with the drafter | Version 1, with looked-up guesses | Reading the prompt |
|---|---:|---:|---:|---:|---:|
| JSON | 42 | 1,388 | **6,253** | 2,388 | 15,500 |
| mathematics | 89 | 1,382 | **6,022** | 2,140 | 18,100 |
| code with explanation | 37 | 1,384 | **5,343** | 1,915 | 15,000 |
| chat (travel question) | 31 | 1,384 | **3,359** | 1,546 | 14,200 |
| Chinese text | 33 | 1,384 | **2,906** | 1,586 | 14,500 |
| questions about a text | 8,000 | 1,314 | **3,476** | 1,846 | 19,200 |
| questions about a text | 32,000 | 1,171 | **2,938** | 1,548 | 16,100 |
| questions about a text | 64,000 | 1,032 | **2,836** | 1,558 | 13,500 |
| questions about a text | 130,000 | 828 | **2,116** | 1,117 | 10,200 |

In a conversation of five turns: 5,000 to 7,100 tokens per second.

| | |
|---|---|
| Context | 131,508 positions per conversation, f16 KV cache |
| Load | about half an hour after the queue: 24 to 28 minutes for the program, 3 to 5 for the weights |
| Compile | 17 to 26 minutes on the cluster, once |

## Quality

`tests/gate.py`: an exact model (the published formulas, f32 everywhere, the checkpoint's weights) reads the prompt and the wafer's own tokens. At every step the wafer's token must be the
exact model's first choice, or its second choice at most 0.5 logits below (a near-tie).

**5,512 tokens judged: 5,503 equal, 8 near-ties, 1 failure.** By text: [results](docs/results.md#quality).
These are version 1's tokens. Version 2 gives the same ones, in its 23 runs and in the 15 answers of its chat service, the failed one included: the model's arithmetic has not changed.

**The failed token.** In the chat service's acceptance, the answer to `request10` (a question about a text of 28,659 tokens), token 71: the wafer wrote " controlled", the exact model's first
choice is " the", and " controlled" is its second choice, 0.535 logits below (0.532 in f64; the limit is 0.5). It comes from the rounding the wafer was designed with, not from a fault: the
wafer's hidden vectors around this token are as far from the exact model as the planned arithmetic is ([results](docs/results.md#the-failed-token)).

**A mistake of the model.** After a 130,000-token prompt with three hidden access codes, the answer names all three codes but exchanges two of the rooms. The exact model chooses the same token
at all 220 positions of this answer. After 8,000, 32,000 and 64,000 tokens the answers are right.

## How it works, in short

Fifteen regions of 176 x 176 cells hold two layers each and pass the hidden vector on, neighbour to neighbour. A cell keeps its slice of all 128 experts; an expert is an index into the cell's
memory, so no route depends on which experts a token uses. Below each region lies the KV cache of its window layers; the five full-attention layers have caches of their own, 234 x 176 PEs
each. The vocabulary lies in a strip at the edge of the wafer, with the driver of the token loop. While one token travels through the 15 regions, 14 of them would be idle. Google's drafter, a
small model of four layers, lies in an array of 64 x 128 cells beside the last region, whose keys and values it reads. It guesses the tokens that follow, and the driver feeds them behind the
token; wrong ones are taken back, so the output never changes. How much this helps depends on how predictable an answer is.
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
* Loading takes about half an hour after the queue, most of it for about 23,000 program images, 18,601 of them cells ([why](docs/design.md#7-hand-offs)).

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md), [lessons](docs/lessons.md) |
| `csl/` | the PE programs: cell, stream, mid, router; band and the two pools; table, pick, merge, driver; the drafter's array (`d*.csl`) |
| `gen/` | generators of the layout, packers of the weights |
| `ref/` | `model.py` (torch: exact, official BF16 and the wafer's arithmetic; CPU or GPU), `*_engine.py` (numpy, bit for bit the PE programs) |
| `host/`, `serve/` | loading, turns; tokenizer, chat format, server, launcher |
| `tests/` | one-PE kernel tests (`micro/`), simulator tests, CS-3 runs, the gate, long prompts, acceptance of the service |
| `tools/` | `build.sh` (the production program), `convert.py` (the exact 4-bit form), `pack_wafer.py`, `pack_drafter.py` (packed weights), `sim_build.sh`, `cell_size.sh` |
| `experiments/`, `plan/` | the checkpoint's grid, the numerics, the drafter's guesses; cost models and floorplan search |
| `evidence/` | records of the CS-3 runs and the gate |
