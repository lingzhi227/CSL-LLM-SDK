# GPT-OSS-20B on one Cerebras CS-3, in CSL

OpenAI's GPT-OSS-20B, a mixture-of-experts model, running entirely on one CS-3 wafer (WSE-3): 24 layers with all 32 experts of each, the embedding, the vocabulary head, the token
loop, and a KV cache for the model's full context of 131,072 tokens. The host starts a turn and reads the tokens; it is not in the loop. The checkpoint's weights are used
unchanged (MXFP4 experts, the rest exact in f16); the hidden vector is f32, the KV cache f16.

## Performance (version 2, measured on an ALCF CS-3)

| | |
|---|---|
| Decode, short prompts | 2,199 to 3,192 tokens/s, depending on how much the answer repeats the conversation (2,053 to 2,077 without guesses, version 1) |
| Decode after a 32,000 / 64,000 / 130,000-token prompt | 1,961 / 1,902 / 1,632 tokens/s |
| Reading a prompt | 8,315 tokens/s at the start, 6,312 on average over 130,000 tokens |
| Context | 131,072 tokens per conversation, f16 KV cache |
| Load | about 13 minutes after the queue |
| Compile | 23 minutes on the cluster, once |

**Quality.** Judged token by token against an exact (f32) model on the wafer's own answers. Of 5,315 tokens, 5,304 are its first choice, 10 are near-ties (its second choice, at
most 0.5 logits below), and one fails that rule: the number of spaces in a table header after a 130,000-token prompt, 0.07 logits below the first choice. Details and the comparison
with OpenAI's own BF16 arithmetic: [results](docs/results.md#quality).

## How it works, in short

Four regions of 360 x 360 cells hold six layers each and pass the hidden vector on in a ring around the middle of the wafer. Every cell keeps its slice of all 32 experts; an
expert is an index into the cell's memory, so no route depends on which experts a token uses. The KV cache lies in pools at the outer edges. While a token travels through the
four regions, the driver feeds up to three guesses behind it: the continuation of the last place in the conversation where the same words occurred. They only use regions that
would be idle, and wrong ones are taken back, so the output never changes. [Design](docs/design.md).

## Use

[Running on ALCF](docs/running-on-alcf.md): set up once (clone, weights, SDK environment, one compile), then

```sh
bin/csl-llm gptoss20b start
bin/csl-llm gptoss20b chat
bin/csl-llm gptoss20b stop
```

The server speaks OpenAI's chat completions: streaming, function calls, `reasoning_effort`. A conversation stays on the wafer between turns.

## Known limits

* Greedy decoding only. With high reasoning effort the model can repeat itself until the token limit, as it does with greedy decoding elsewhere; a sampling temperature is on the
  [roadmap](../../docs/roadmap.md).
* One conversation at a time; requests run one after the other.
* Text only (as the model).

## Where things are

| | |
|---|---|
| `docs/` | [design](docs/design.md), [results](docs/results.md), [running on ALCF](docs/running-on-alcf.md) |
| `csl/` | the PE programs: cell, stream, mid, router, band, cache, softmax, lookup |
| `gen/` | generators of the layout, packers of the weights |
| `ref/` | `model.py` (torch: exact, official BF16 and the wafer's arithmetic), `region_engine.py`, `pool_engine.py` (numpy, bit for bit the PE programs) |
| `host/`, `serve/` | loading, turns; chat format, server, launcher |
| `tests/` | simulator tests, CS-3 runs, the gate (`gate.py`), long prompts (`make_long.py`) |
| `tools/` | `build.sh` (the production program), `sim_build.sh` (small programs for the simulator) |
| `experiments/`, `probes/`, `plan/` | numerics, formats and early exit; cycle probes; the cost model |
| `evidence/` | records of the CS-3 runs |
