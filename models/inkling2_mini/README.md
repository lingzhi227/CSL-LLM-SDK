# Inkling 2 Mini on one Cerebras CS-3, in CSL

The whole text model of Thinking Machines' Inkling 2 Mini runs on one CS-3 wafer (WSE-3) with a context of 217,000 tokens: 24 layers, of which layers 6 to 17 run three times
(48 layer applications per token), 128 experts per layer with 8 chosen per token, the embedding, the vocabulary head, the choice of the next token and the token loop. The host
gives a prompt and reads the tokens; it is not in the loop. The checkpoint's weights are used in their own formats (NVFP4 and MXFP8 experts, the BF16 matrices exact as f16); the
hidden states are f32. Keys and values are f16 for the newest 1,024 positions, and 8-bit codes behind them.

## Performance (measured on an ALCF CS-3, run `walk-release-r1`)

| | |
|---|---|
| Decode, plain | 770 tokens/s at the start of a conversation, 650 after 130,000 tokens, 605 after 200,000 |
| Decode with guesses from the conversation | 849 to 1,031 tokens/s on five short chats, 942 to 1,113 on texts of 8,000 to 130,000 tokens, 823 after 200,000 |
| Reading a prompt | 4,356 to 5,461 tokens/s |
| Context | 217,000 tokens per conversation |
| Finding facts again | five notes hidden in texts of 8,000, 32,000, 64,000, 130,000 and 200,000 tokens: all five found every time |
| Load | 40 minutes from the start of the job on its CS-3: the program 21, the weights and the vocabulary 19 (4 in a development run that loaded alone, [results](docs/results.md)) |
| Compile | about 20 minutes on the cluster, once |

Speeds are the wafer's own: the PE that drives the token loop stamps every token with its cycle counter (749 MHz). Guesses never change the answer.

**Quality.** An exact model (the published formulas in f32, the checkpoint's weights) reads every prompt with the wafer's own answer. At every step the wafer's token must be the
exact model's first choice, or within 0.5 logits of it. Of 14,092 tokens, in texts of up to 200,000 tokens and in 35 requests of the chat service, 13,908 are its first choice (98.7 %), 175 are
within 0.5 and **9 fail**. Eight of them are 0.52 to 0.78 below the first choice. The ninth is 6.2 below, at a place where the exact model itself changes its choice when a few tokens
are put in front of the text; the answer is right either way. The wafer's logits are nearer to the exact model's than those of the official BF16 arithmetic. Details: [results](docs/results.md).

## How it works, in short

Fourteen regions of 144 x 288 cells hold the 24 layers (two NVFP4 layers or one MXFP8 layer each); six of them form the loop of layers 6 to 17, which every position goes
around three times. Every cell keeps its slice of all 128 experts of its layers, so an expert is an index into the cell's memory and no route depends on the choice. The
residual stream of this model is a set of up to five states mixed by a learned softmax before every sublayer; one PE per region (the root) keeps their dot products and does
the mixing in one round trip. At one end of each region the band and the ring keep the keys and values of the newest 1,024 + 64 positions of every application; behind the ring, the
old pools keep all positions of the four full-attention layers. A strip at the wafer's edge holds both vocabulary tables, picks the next token and runs the loop; while a position travels,
the driver sends guesses behind it, the continuation of the last place in the conversation where the same words occurred. Wrong guesses are taken back, so the output never changes.

When a chat goes on, the format drops the model's reasoning, so the wafer has to go back over a whole answer. It takes a snapshot of what that answer will overwrite and returns to it:
the next answer has the same tokens and logits, bit for bit, as if the conversation had been read anew. [Design](docs/design.md).

## Use

[Running on ALCF](docs/running-on-alcf.md): set up once (clone, weights, SDK environment, convert the weights, one compile), then

```sh
models/inkling2_mini/serve/bin/inkling start
models/inkling2_mini/serve/bin/inkling chat
models/inkling2_mini/serve/bin/inkling stop
```

The server speaks OpenAI's chat completions, with `reasoning_effort` and function calls. A conversation stays on the wafer between turns; a request feeds only what is new.

## Known limits

* Nine of 14,092 tokens fail the gate (above).
* A conversation can be up to 217,000 tokens long (`INKLING_POSITIONS`): a longer prompt is refused, and an answer stops at the limit (finish reason `context`).
* The wafer keeps one snapshot: the next request can go back to the last prompt's end. A request that parts from the conversation earlier is read from the start.
* Greedy decoding only; one conversation at a time; text only (the checkpoint also takes images).
* The checkpoint's draft model (`mtp.safetensors`, a block of 8 positions through 3 dense layers) is not used. Room for it is kept on the wafer ([roadmap](../../docs/roadmap.md)).

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md); [the model as it has to be computed](docs/model.md), [band, ring and old pool](docs/pool.md), [vocabulary strip and token loop](docs/vocab.md), [lessons](docs/lessons.md) |
| `csl/` | one program per kind of PE, each with its data flow in the header comment; `csl/lib/`: modules (two-level reduce, f16 products, the 8 largest, tanh in f16, 2^x and the logistic function, rsqrt and 1 / x by Newton steps) |
| `gen/` | generators of the layout (`region.py`, `pool.py`, `vocab.py`, `wafer.py`; `place.py`: blocks moved, mirrored and turned) and the packers of the weights |
| `ref/` | `model.py` (torch: exact, official BF16 and the wafer's arithmetic), checked against the official code in `ref/official`; `far.py`: the exact model layer by layer over whole texts, for long ones; numpy twins of the PE programs, bit for bit |
| `host/`, `serve/` | loading, turns, the device; chat format, server, launcher |
| `tests/` | one-PE kernel tests (`micro/`), simulator tests of regions, pools, strip and small wafers, CS-3 runs (`run_model.py`), the gate (`gate.py`), the service's acceptance (`accept_service.py`), checks without hardware; `texts/` and `long/`: the ten prompts with the wafer's answers |
| `tools/` | `build.sh` (the production program), `fetch.sh` (the checkpoint), `convert.py` (its weights in the wafer's layout) |
| `experiments/`, `plan/` | formats (E0) and numerics (E1) on the CPU; the cost model |
| `evidence/` | records of the CS-3 runs |
