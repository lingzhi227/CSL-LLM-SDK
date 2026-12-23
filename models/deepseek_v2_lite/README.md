# DeepSeek-V2-Lite-Chat on one Cerebras CS-3, in CSL

DeepSeek's DeepSeek-V2-Lite-Chat (15.7 billion weights, 2.4 billion per token) running entirely on one CS-3 wafer (WSE-3): 27 layers with multi-head latent attention and
64 + 2 experts per layer, the embedding, the vocabulary head, the token loop, and a cache for 163,840 positions per conversation, the model's full context. The host starts a
turn and reads the tokens; it is not in the loop.

**State: verified, with 9 failed tokens.** The whole model runs on one CS-3, and its chat service passed its acceptance. The token gate does not pass without exception: 9 of
6,188 judged tokens fail it, at most 1.02 logits below the exact model's choice. The experts' weights are 8-bit codes with a scale per channel and a power of two per cell (int8cb);
the release before, with a scale per channel alone, had 20 failures in 5,721 tokens (below).

## Performance (measured on an ALCF CS-3)

Run `wafer-hw-006`, program [`program.json`](program.json), one load, greedy decoding (the walk of this release, `walk-int8cb`, gave the same tokens on another CS-3):

| | |
|---|---|
| Decode, short prompts | 1,757 to 1,789 tokens/s plainly; 1,859 to 2,446 with guesses from the conversation |
| Decode after a 32,000 / 64,000 / 130,000-token prompt | 1,225 / 988 / 726 tokens/s plainly; 1,624 / 1,198 / 802 with guesses |
| Reading a prompt | 6,386 to 6,912 tokens/s for short prompts, 5,609 over 32,000 tokens, 3,871 over 130,000 |
| Context | 163,840 positions per conversation: per layer and position the normalised latent (512 values) and the rotated shared key (64), f16 |
| Load | about 13 minutes after the queue (program about 8, weights 4 to 6; `wafer-hw-006`, `service-hw-002`) |
| Compile | 12 to 14 minutes on the cluster, once (`wafer-hw-006`, `walk-int8cb`) |

**Quality.** Judged token by token against an exact model (the published formulas, f32 everywhere, the checkpoint's weights) on the wafer's own answers. A step passes if the wafer's
token is the exact model's first choice, or its second choice at most 0.5 logits below (a near-tie). Of 6,188 tokens (ten prompts up to 130,000 tokens and the 22 answers of the
service's acceptance), 6,118 are the first choice, 61 near-ties, and **9 fail** (0.15 %); the answer after 130,000 tokens has 136 tokens with two failures, 0.02 and 0.03 logits below.

Most of the distance is the 8-bit weights. Judged by the exact model *with the same 8-bit weights* the wafer has 7 failures; the two largest come from the 16-bit rounding the wafer
was designed with (the reference with that rounding chooses as the wafer does). With a scale per channel alone (`walk-5d19299`, the release before) the gate had 20 failures in 5,721
tokens. Details: [results](docs/results.md#quality).

## How it works, in short

Four regions of 352 x 410 cells hold 7, 7, 7 and 6 layers and pass the hidden vector on in a ring around the middle of the wafer. Every cell holds up to 38 KB of weights: its
slice of all 66 experts of its layers as 8-bit codes with a power-of-two factor per channel and cell, and of the attention matrices in f16. An expert is an index into the cell's memory, so no route depends on which six experts a
token uses. The attention projections are folded into the cells' matrices, so the cache keeps only the latent and the rotary key of every position, in one pool of 1,508 pages per
region at the outer edges of the wafer. While a token travels through the four regions, the
driver feeds up to three guesses behind it: the continuation of the last place in the conversation where the same words occurred. Wrong guesses are taken back, so the output
never changes. [Design](docs/design.md).

## Use

[Running on ALCF](docs/running-on-alcf.md): set up once (clone, weights, SDK environment, packing the weights, one compile), then

```sh
bin/csl-llm deepseek_v2_lite start         # or the model's own launcher, models/deepseek_v2_lite/serve/bin/deepseek
bin/csl-llm deepseek_v2_lite chat
bin/csl-llm deepseek_v2_lite stop
```

The server speaks OpenAI's chat completions (streaming included). A conversation stays on the wafer between turns. To check the measurements yourself (the tokens of
`wafer-hw-006`, the service acceptance, the gate): [running on ALCF, section 5](docs/running-on-alcf.md#5-measure-it-yourself).

## Known limits

* The 9 failures of the gate above, at most 1.02 logits below the exact model's choice: the price of 8-bit expert weights and 16-bit arithmetic ([design](docs/design.md#3-numerics)).
* The model card gives a context of 32,000 tokens. The wafer reads up to 163,840, but the model's answers get weaker: the long test prompts hide three codes, and the model names
  them only in the 32,000-token answer. At 16,000 tokens, where every step of the answer is the exact model's first choice or a near-tie, it does not name them either.
* Greedy decoding only; one conversation at a time.
* No function calls: the model has no format for them, and the service refuses `tools`. Text only.

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md), [lessons](docs/lessons.md) |
| `csl/` | the PE programs: cell, stream, mid, router, band, cache, softmax, lookup, fill |
| `gen/` | generators of the layout (`wafer.py`, `region.py`, `pool.py`), packers of the weights (`pack.py`) |
| `host/` | loading, turns (`device.py`); the weights in the wafer's layout (`packed.py`); the softmax biases (`score_bias.py`) |
| `data/` | `score_bias.json`: a bias per layer and head that keeps the attention sums inside f32, chosen from the score ranges measured on the wafer in `wafer-hw-005` (a quarter of the room below, three quarters above); loaded with the model |
| `ref/` | `model.py` (torch: exact, official BF16 and the wafer's arithmetic), `reader.py` (the same layer by layer on a GPU), `region_engine.py`, `pool_engine.py` (numpy, bit for bit the PE programs) |
| `serve/` | chat format, server, launchers `deepseek` (on the ALCF user node) and `deepseek-mac` |
| `tests/` | simulator tests, CS-3 runs, the gate (`gate.py`), long prompts (`make_long.py`), service checks; [tests/README.md](tests/README.md) |
| `tools/` | `build.sh` (the production program), `sim_build.sh` (small programs for the simulator) |
| `experiments/`, `probes/`, `plan/` | numerics and weight formats (E1); cycle probes of the scan kernels; the cost model and the fill order of the pool |
| `evidence/` | records of the CS-3 runs and the gate |

## License

The code is under the repository's MIT license. The weights are not included: they are Hugging Face `deepseek-ai/DeepSeek-V2-Lite-Chat`, under the DeepSeek License Agreement
(the "Model License", version 1.0), which allows commercial use and sets use-based restrictions that apply to anything made from the weights, the 8-bit form packed by
`host/packed.py` included. No DeepSeek code is copied here: `ref/model.py` writes the published formulas anew, and `experiments/E1-numerics/check_official.py` loads the
checkpoint's own `modeling_deepseek.py` (Apache-2.0) from the checkpoint's directory at run time.
