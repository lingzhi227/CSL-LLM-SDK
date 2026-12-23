# Results

Measured on ALCF's CS-3 systems, one WSE-3 each, clock 749 MHz. Speeds are the wafer's own: the driver PE stamps every token with its cycle counter. Decode is the rate
from the first to the last generated token. Greedy decoding. The records are in [`evidence/`](../evidence/README.md).

Everything here was measured with one program: the one that `tools/build.sh` generates and `program.json` records (content `aef8eca5...`). The run of record, `walk-release-r1` (2026-12-23), is
a fresh clone of this repository, built by [its guide](running-on-alcf.md). The program had run before, during development; those runs have the same tokens and logits, bit for bit.

## Speed

Five short chats (`tests/texts`) and five long texts (`tests/long`: source files as one user message, with five notes hidden between them, "the code word for Oslo is ..", and the question for all
five; made by `tests/make_prompts.py`). Each is answered plainly and then with guesses from the conversation (at most 7 per wave), up to 1,500 new tokens, prompts in waves of 8 positions, all after one load.

| Text | Prompt, tokens | Answer, tokens | Plain, tokens/s | With guesses, tokens/s | Guesses fed, right | Prompt, tokens/s | Hidden words |
|---|---:|---:|---:|---:|---:|---:|---|
| `chat_lisbon` | 34 | 413 | 770 | 849 | 220, 43 | 4,356 |  |
| `chinese_history` | 38 | 276 | 770 | 902 | 142, 44 | 4,714 |  |
| `code_lru` | 39 | 811 | 770 | 967 | 597, 179 | 4,784 |  |
| `json_tool` | 43 | 367 | 770 | 1,031 | 271, 100 | 4,631 |  |
| `math_trains` | 84 | 1,500 | 766 | 1,008 | 1,250, 391 | 5,113 |  |
| 8,000 tokens | 7,638 | 486 | 752 | 1,113 | 421, 170 | 5,461 | 5 of 5 |
| 32,000 tokens | 31,738 | 472 | 726 | 1,105 | 430, 175 | 5,281 | 5 of 5 |
| 64,000 tokens | 63,908 | 360 | 700 | 1,027 | 328, 126 | 5,069 | 5 of 5 |
| 130,000 tokens | 129,772 | 454 | 650 | 942 | 419, 159 | 4,750 | 5 of 5 |
| 200,000 tokens | 199,687 | 389 | 605 | 823 | 353, 119 | 4,462 | 5 of 5 |

The answers with guesses are the plain ones, token for token and logit for logit, in all ten texts (a guess stays only if the model itself chose that token). Plain, a token takes 1.30 ms at the start and
1.65 ms after 200,000 positions: the old pools of the full-attention layers have more to read. All other work does not depend on the position.

Start-up in this run: the program (19,413 different PE images) was up 21 minutes after the job had its CS-3; the weights of the 14 regions and the vocabulary took 19 minutes more, because
the chat service was loaded at the same time from the same user node, which was busy with other work. In the development run that loaded alone they took 4 minutes. Compile: 20 minutes on the cluster.

## Going back in a conversation

A chat's next request drops the model's reasoning, so the wafer goes back over a whole answer, to a snapshot ([the way back](pool.md#the-way-back)). `run_model.py --talks` feeds the 35 requests of a recorded session of the
chat service (`evidence/service/requests.jsonl`) in their order, as the service does, and then each one again as a new conversation: **all 35 have the same tokens and logits, bit for bit**.
The same with a text of 199,687 tokens and a dropped answer of 1,500 tokens (`--far 1500`): the same, bit for bit.

## Quality

`tests/gate.py`: an exact model (`ref/model.py`, golden chain: the published formulas with f32 everywhere, the checkpoint's weights with the exact values of their codes; for long texts
layer by layer, `ref/far.py`) reads every prompt with the wafer's answer. At every step the wafer's token must be the exact model's first choice, or within 0.5 of the first choice's logit
(after the soft cap). The gate reads the text as it stands, so a near-tie early in an answer does not make the rest fail.

| Texts | Tokens | First choice | Within 0.5 | Failed (how far below the first choice) |
|---|---:|---:|---:|---|
| five chats | 3,367 | 3,335 | 31 | 1 (0.78) |
| 8,000 tokens | 486 | 476 | 9 | 1 (0.68) |
| 32,000 tokens | 472 | 462 | 9 | 1 (6.24) |
| 64,000 tokens | 360 | 354 | 6 | 0 |
| 130,000 tokens | 454 | 451 | 3 | 0 |
| 200,000 tokens | 389 | 385 | 4 | 0 |
| the chat service, 35 requests | 4,152 | 4,114 | 37 | 1 (0.70) |
| 12 more texts of 32,000 tokens | 4,412 | 4,331 | 76 | 5 (0.52, 0.53, 0.63, 0.67, 0.78) |
| **all** | **14,092** | **13,908** (98.7 %) | **175** | **9** |

The gate ran on the tokens of the development runs. The run of record gave the same tokens for the ten texts and for the 33 requests of the service's two tests
(two of them stop where the client goes away, a few tokens earlier or later in each run), so the verdict is theirs too. The 12 more texts and the service's last two requests, a chat in the
terminal client, were run during development only. The exact model's own sums depend a little on the number of CPU threads: the failure at 8,000 tokens is 0.68 or 0.50 below, the one at 32,000 tokens 6.24 or 5.91.
In the 12 more texts all five hidden words were found every time.

**How far the wafer's numbers are from the exact model's.** The lead of a token is its distance to the runner-up in the exact model's raw logits; the wafer's own is
(1 - runner-up / own) times the token's raw logit, because the wafer's logits carry a scale that varies with the position. The distance between the two leads, median and 99th percentile over the
tokens of a text; beside it the checkpoint's official BF16 arithmetic (`gate.py --chain official`) against the same exact model:

| Text | Wafer, median / p99 | Official BF16, median / p99 |
|---|---|---|
| `chat_lisbon` | 0.18 / 1.17 | 0.43 / 2.44 |
| `chinese_history` | 0.15 / 1.27 | 0.28 / 2.79 |
| `code_lru` | 0.28 / 2.96 | 0.50 / 4.81 |
| `json_tool` | 0.21 / 1.83 | 0.44 / 4.14 |
| `math_trains` | 0.27 / 2.46 | 0.51 / 4.69 |
| 8,000 tokens | 0.64 / 4.14 | 0.96 / 7.42 |
| 32,000 tokens | 0.70 / 6.83 | 1.09 / 9.37 |
| the 12 more texts together | 0.58 / 4.45 | |

The wafer is nearer to the exact model than the official arithmetic is, in all seven texts.

**The five failures of the 12 more texts** are at places where the wafer is close to a tie itself (its own lead is 0.0 to 2.1 in raw logits; 0.5 after the soft cap is about 2). Its lead is off by 3.6 to 4.5
there, which is where the 99th percentile of all tokens lies, and the tokens right before and after are off by 0.0 to 3.2: the tail of the ordinary spread, no fault at one place.

### One token far off

The failure at 32,000 tokens (position 31,804, 6.24 below) decides which note the model lists next in its reasoning: the one on Quito, as in the file, or the one on Hanoi. The answer is right either way.
Is a number wrong at some place of the caches? The wafer and the exact model read the same text again with some filler tokens put in near its beginning, which moves everything behind them to other
places. Lead of Hanoi over Quito in the raw logits (`evidence/shifted-text.json`):

| filler tokens | 0 | 1 | 2 | 3 | 5 | 8 | 13 | 16 | 24 | 40 | 64 | 100 | 162 | 200 | 324 | 400 | 500 | 648 | 720 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact model | -23.1 | -12.3 | -20.4 | -21.4 | -12.9 | -7.2 | -15.6 | -18.9 | -20.7 | -22.4 | -26.0 | -16.0 | -15.1 | -12.1 | -17.9 | -9.5 | +18.3 | +14.7 | +23.6 |
| wafer | +8.3 | -14.9 | -14.9 | -19.3 | -18.1 | -17.4 | -17.1 | -15.3 | -9.8 | -15.5 | -20.5 | -11.6 | -13.7 | -14.9 | -7.9 | -3.5 | +12.6 | -13.7 | +18.9 |

The exact model itself changes its choice (at 500, 648 and 720), the wafer does at 0, 500 and 720; they choose the same in 17 of 19 texts, and the wafer's lead is off in both directions. The model is
undecided at this place, and nothing points to a wrong place of the wafer. The token counts as failed all the same.

## Twins

`ref/region_engine.py`, `ref/pool_engine.py` and `ref/vocab_engine.py` repeat the PE programs in numpy, in the device's order of operations. The tests in `tests/` compare
them with the device bit for bit: kernels on one PE, regions with and without band, ring and old pool, the strip with the token loop, small wafers of six regions with the loop of four
and waves of 1 to 8 positions, in the simulator. On the CS-3, with the programs of this release: one full-size region with layers 10 and 11 (24 visits, some of them back to a snapshot) and a small closed loop of ten turns, both exact;
the same loop without the tag bit that goes back differs from the first turn after it, as it must. On the whole wafer, 31 texts fed in waves of 1, 5 and 8 positions gave the same tokens and logits, bit for bit. The twins themselves are
checked against the reference model (`tests/check_twin.py`, `tests/make_pool.py`, `tests/check_engine.py`), and the reference model against Hugging Face's code (`tests/check_official.py`: 4e-12 relative in f64, 48 applications).

## The chat service

`serve/bin/inkling start --record ..` from the same clone, with the artifact of the run of record and `INKLING_POSITIONS=217000`. `tests/accept_service.py` (standard library only): **OK**, all 22 checks.
`tests/check_service.py --url` against the running service: 30 checks, 0 wrong (its other checks need the numpy twin and run without a wafer).

| Part | What was checked | Result |
|---|---|---|
| talk-plain, 5 turns | from the second turn on only the last answer and the new question are read (35, 32, 69 and 56 tokens) | right answers; 894 to 1,055 tokens/s |
| talk-think, 3 turns | the same with thinking (34 and 94 tokens read) | right answers; 962 to 1,003 tokens/s |
| long, 3 turns | 30,836 tokens with three hidden codes, then two more questions | all three codes; the follow-ups read 60 and 26 tokens, not the text again; 917 to 1,117 tokens/s |
| tool | a call of `get_weather` for Zurich, then the answer from its result | right call, the answer uses the result |
| leave | a client goes away in the middle of an answer | the next request answers |
