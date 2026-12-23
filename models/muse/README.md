# Muse Glimmer 30B on one Cerebras CS-3, in CSL, with the DFlash drafter

Meta's Muse Glimmer 30B (the text model) running entirely on one CS-3 wafer (WSE-3), together with Meta's own DFlash drafter: all 52 layers, the embedding, the vocabulary
head, the token loop, a KV cache for 131,072 positions, and the drafter, which proposes up to five tokens at a time beside the model. The host starts a turn and reads the tokens;
it is not in the loop. The weights are Meta's own 4-bit release (`KQuant-Dynamic-Q4_K_XL.gguf`, a mix of Q4_K, Q5_K and Q6_K) and the drafter's GGUF, used unchanged. The hidden
vector is f32, the KV cache f16, decoding greedy.

**State: verified.** The final build (run wafer-hw-010) is right on the CS-3 in all 60 runs. It was compiled, packed and run from a clean checkout of this directory by its own
[guide](docs/running-on-alcf.md), and its chat service passed the acceptance on the CS-3 (serve-hw-004, [results](docs/results.md#the-service)).

## Performance (measured on an ALCF CS-3, run wafer-hw-010)

| | |
|---|---|
| Decode, six short texts (104 to 744 prompt tokens, 256 new) | **1,909 tokens/s** on average: 1,412 (Chinese) to 2,406 (JSON), with drafts and lookup guesses; 872 without guesses |
| Decode after a prompt of 8,000 / 32,000 / 64,000 / 130,000 tokens | 2,083 / 1,991 / 1,893 / **1,517** tokens/s with guesses; 800 / 725 / 660 / 543 without |
| Reading a prompt | about 4,000 tokens/s up to 8,000 tokens, 3,200 on average over 130,583 (derived from the run's times, host included) |
| Context | 131,072 positions per conversation, f16 KV cache |
| Load | about 9.5 minutes for the program after the queue, then 4 to 10 minutes for the weights, depending on how busy the user node is |
| Compile | about 27 minutes on the cluster, once (8 GB, 4 CPUs) |

Guesses never change the output: in every run the tokens and their logits are the same bits with and without them.

**Quality.** The yardstick is "golden": the GGUF's exact weights with the published formulas, every intermediate value f32, on the CPU. In wafer-hw-010 the six short texts equal
golden's own greedy transcripts in all 256 tokens, two documents of 2,475 and 7,913 tokens in all 50, and in prompts of 8,000 to 130,583 tokens the answer names all four codes hidden
at 3, 31, 64 and 93 % of the text. The token gate (golden reads the wafer's own tokens and must agree at every step, or the wafer's token must be its second choice at most 0.5 logits
behind) has judged 2,455 tokens of these answers, at every length: 2,453 equal, 2 near ties, 0 failures; and all 49 replies of the service's acceptance (11,002 tokens): 3 near ties, 0 failures. Details: [results](docs/results.md).

## How it works, in short

Five regions of 208 x 624 cells lie above each other at the west edge of the wafer and hold 11, 11, 11, 11 and 8 layers; the vocabulary head is in the last. Every cell keeps its slice
of the K-quant weights in their own 4, 5 and 6 bits and decodes them while the fabric works on the block before. The KV pools lie between the regions over the full width; the window
layers use a ring of the nearest pages. A strip of 130 columns east of the regions holds the embedding and the drafter, which works as one tall block of 832 rows and makes a block
of six tokens in about the time a region needs for one position. While a token passes the five regions, the driver feeds the drafts behind it and, behind them, the continuation of
the last place where the same words occurred in the conversation. The first result that differs ends a round; positions behind it are gone back over. [Design](docs/design.md),
[drafter](docs/drafter.md).

## Use

[Running on ALCF](docs/running-on-alcf.md): set up once (clone, weights, SDK environment, packed weights, one compile), then

```sh
models/muse/serve/bin/muse start
models/muse/serve/bin/muse chat
models/muse/serve/bin/muse stop
```

The server speaks OpenAI's chat completions: streaming, tool calls, `reasoning_effort`, stop strings. A conversation stays on the wafer between turns.

## Known limits

* Greedy decoding only; text only (the model's image encoder is not on the wafer, an image is refused).
* One conversation at a time; requests run one after the other.
* The drafter's context is the last 1,032 positions (the official one has 2,048), and its vocabulary a list of 95,232 tokens. Both cost a few accepted drafts, never a wrong token.

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [drafter](docs/drafter.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md), [lessons](docs/lessons.md) |
| `csl/` | the PE programs: cell, qtile, stream, norm, mid, band, cache, softmax, driver, lookup, the drafter's `d*.csl`; `csl/lib/` the tree reduces with FIFOs |
| `gen/` | generators of the layout (`wafer.py`, `region.py`, `pool.py`, `draft.py`) and packing of the weights |
| `plan/` | the cost model, the fill plan of the KV pools (`fill.json`, read by the host), the GGUF formats |
| `ref/` | golden (`model.py`, `dflash.py`, `gguf.py`), the numpy twins of the PE programs (`region_engine.py`, `pool_engine.py`, `draft_engine.py`), the official code (`official/`) |
| `host/`, `serve/` | loading and turns; chat format, server, client, launcher |
| `tests/` | simulator tests, checks of the twins, the CS-3 runs, the gate (`gate.py`), the service checks |
| `tools/` | `build.sh` (the production program), `pack_wafer.py`, `pack_draft.py`, `sim_build.sh`, `stack_used.py` |
| `experiments/` | numerics (E1) and the drafter's acceptance (A1) on the CPU |
| `evidence/` | records of the CS-3 runs |
