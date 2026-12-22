# Results

Measured on ALCF's CS-3 systems, one WSE-3 each, clock 749 MHz. Speeds are the wafer's own: the driver PE stamps every token with its cycle counter. Decode is the rate
from the first to the last generated token. Greedy decoding. The records are in [`evidence/`](../evidence/README.md).

Everything here was measured with one program: the one that `tools/build.sh` generates and `program.json` records (content `9a30bee1...`). It is the program of run
`model-hw-002`; the chat service ran the same compiled artifact.

## Speed

Run `model-hw-002` (2026-12-04): the five prompts of `tests/texts`, each answered plainly and then with guesses from the conversation (at most 7 per wave), up to 400 new
tokens, all after one load.

| Prompt | Prompt tokens | Generated | Decode, plain, tokens/s | Decode with guesses, tokens/s | Guesses right / fed | Prompt, tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| chat (an afternoon in Lisbon) | 34 | 400 | 751.5 | **863.9** | 57 / 231 | 4,257 |
| Chinese text (the Silk Road) | 38 | 299 | 751.3 | **888.1** | 50 / 149 | 4,223 |
| code with explanation (LRU cache) | 39 | 400 | 751.4 | **940.6** | 87 / 277 | 4,302 |
| JSON (three countries) | 43 | 366 | 751.4 | **996.9** | 97 / 272 | 4,598 |
| mathematics (two trains and a bird) | 84 | 400 | 751.4 | **952.7** | 92 / 302 | 4,864 |

The answers with guesses are the plain ones, token for token, in all five texts (a guess stays only if the model itself chose that token). The longest context in this run is
484 positions (84 + 400).

Start-up (run log of `model-hw-002` and the service's log): the program is up about 19 minutes after the job has its CS-3 (artifact of 309 MB, 17,583 PE images), the
weights of the 14 regions take about 3.5 minutes and the vocabulary half a minute. Compile: 16 minutes on the cluster (`model-hw-002`'s compile job).

## Quality

`tests/gate.py`: an exact model (`ref/model.py`, golden chain: the published formulas with f32 everywhere, the checkpoint's weights with the exact values of their codes)
reads every prompt with the wafer's answer. At every step the wafer's token must be the exact model's first choice, or within 0.5 of the first choice's logit (after the soft
cap). The gate reads the text as it stands, so a near-tie early in an answer does not make the rest fail.

| Prompt | Tokens | First choice | Within 0.5 | Failed |
|---|---:|---:|---:|---:|
| chat | 400 | 399 | 1 | 0 |
| Chinese text | 299 | 296 | 3 | 0 |
| code | 400 | 397 | 3 | 0 |
| JSON | 366 | 365 | 1 | 0 |
| mathematics | 400 | 394 | 6 | 0 |
| **all** | **1,865** | **1,851** (99.2 %) | **14** | **0** |

The gate ran on the tokens of the run before (`model-hw-001`, an earlier version of the stream, root, mid and cell programs with the same arithmetic). Its `tokens.json` is byte
for byte the one of `model-hw-002` (sha256 `6fd65374...`), so the verdict is that of `model-hw-002`'s tokens. Record: `evidence/model-hw-002/gate.json`.

The wafer's arithmetic on the CPU (`experiments/E1-numerics`, teacher-forced on golden's own transcripts): it chooses another first choice than golden in 0.72 % of 2,225
positions, the official BF16 arithmetic in 1.39 %.

## Twins

`ref/region_engine.py`, `ref/pool_engine.py` and `ref/vocab_engine.py` repeat the PE programs in numpy, in the device's order of operations. The tests in `tests/` compare
them with the device bit for bit: kernels on one PE, regions with and without band and ring, the strip with the token loop, small wafers of six regions with the loop of four
and waves of 1 to 8 positions, in the simulator; on the CS-3, one full-size region with real layers and small wafers, during development (on earlier versions of these
programs, so their records are not part of this release). The twins themselves are checked against the reference model (`tests/check_twin.py`, `tests/make_pool.py`,
`tests/check_engine.py`), and the reference model against Hugging Face's code (`tests/check_official.py`: 4e-12 relative in f64, 48 applications).

## The chat service

2026-12-04, the artifact of `model-hw-002`, `serve/bin/inkling start` on the ALCF user node, positions 1,000: three turns of one conversation over the OpenAI-compatible
API, thinking effort low (two questions in English, then a request for a Chinese summary of both answers).

| Turn | Prompt tokens | On the wafer already | Generated | Decode with guesses, tokens/s | Guesses right / fed |
|---|---:|---:|---:|---:|---:|
| 1 | 25 | 0 | 174 | 1,056 | 54 / 112 |
| 2 | 83 | 24 | 85 | 887 | 14 / 57 |
| 3 | 137 | 82 | 223 | 933 | 47 / 132 |

The chat format drops the model's thinking from the history, so the wafer went back to the position before each answer and read only the final answer and the new message.
The wafer's time per turn, prompt and answer, was 0.17, 0.10 and 0.24 s (`prefill_s` + `decode_s` of the record). Record: `evidence/service/`.

**The gate on the conversation** (each turn's whole prompt with its answer, judged on the CPU after the run; `evidence/service/gate.json`): 482 tokens, 474 first choices, 7 within
0.5, **1 failed**. The failure is in the third turn's thinking, the 64th token of the answer: after "...Previous answers: sky blue because sunlight" the wafer chose " has", which
the exact model puts 0.71 below its own first choice. The answer itself is not affected. By the rule the conversation does not pass without exception.

| Turn | Tokens | First choice | Within 0.5 | Failed |
|---|---:|---:|---:|---:|
| 1 | 174 | 174 | 0 | 0 |
| 2 | 85 | 84 | 1 | 0 |
| 3 | 223 | 216 | 6 | **1** (0.71 below) |

## What has not been measured

* Speeds at contexts between 484 and 1,024 positions.
* Contexts beyond 1,024 positions: not supported by this program (see the README, "Not in this release").
