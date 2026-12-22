# Results

Measured on an ALCF CS-3. Speeds are the wafer's own: the PE that drives the token loop stamps every token with its cycle counter (749 MHz). Decode is the rate from the first to the last
generated token. Greedy decoding. The records are in [`evidence/`](../evidence/README.md).

**State: verified, with one failed token.** The whole model runs on one CS-3, its chat service was accepted there, and all 5,512 tokens on record were judged against an exact model, with one
failure, which comes from the planned rounding ([below](#the-failed-token)).

## Speed

Run `wafer-hw-004` (program `models/gemma4/program.json`), one load: nine prompts, each decoded without guesses and then with up to 13 guesses from the same state, then a conversation of five
turns.

| Prompt | Prompt tokens | Generated | Decode, tokens/s, without guesses | with guesses | Guesses right / fed | Prompt, tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| JSON | 42 | 153 | 1,393 | **2,388** | 68 / 584 | 15,576 |
| mathematics | 89 | 400 | 1,387 | **2,140** | 151 / 2,131 | 18,099 |
| code with explanation | 37 | 400 | 1,389 | **1,915** | 118 / 2,002 | 15,040 |
| Chinese text | 33 | 344 | 1,389 | **1,586** | 46 / 1,546 | 14,434 |
| chat (travel question) | 31 | 400 | 1,389 | **1,546** | 44 / 2,012 | 14,241 |
| questions about a text | 8,000 | 166 | 1,319 | **1,846** | 51 / 1,074 | 19,243 |
| questions about a text | 32,000 | 171 | 1,175 | **1,548** | 45 / 1,017 | 16,135 |
| questions about a text | 64,000 | 186 | 1,035 | **1,558** | 69 / 925 | 13,541 |
| questions about a text | 130,000 | 220 | 830 | **1,117** | 64 / 940 | 10,210 |

Every answer is the same token for token with and without guesses (`framework/accept/check.py` on `evidence/wafer-hw-004/tokens.json`: 23 runs, 0 failures). The five turns of the
conversation, with guesses, decoded at 1,841 to 2,383 tokens/s.

**Where the time goes.** A token takes about 539,000 cycles at short contexts: 15 regions of about 32,600 cycles each (36,300 for the five regions with a full-attention layer), and the
vocabulary strip. With a long context only the full-attention regions slow down: 42,000 cycles after 8,000 tokens, 55,900 after 32,000, 73,100 after 64,000 and 108,900 after 130,000
(`evidence/wafer-hw-004/speed.txt`, the cycles of every region at the last position). Guesses help as much as an answer repeats the conversation: 1.11 times on the travel question, 1.71
times on JSON.

**Start-up.** In `wafer-hw-004` the program was up 23.6 minutes after the job got its CS-3, and the weights took 4.0 minutes more. `framework/tools/elf_model.py` counts 21,944 PE images
in the layout, 18,601 of them cells (the SDK adds a few of its own); the artifact is 370 MB. Compile: 17 minutes on the cluster (the run's own compile through `framework/tools/alcf_job.py`;
`framework/tools/compile.py` does the same compile from a checkout).

## Quality

`tests/gate.py`: an exact model (the published formulas, f32 everywhere, the checkpoint's BF16 weights) reads the prompt and the wafer's own tokens. At every step the wafer's token must be the
exact model's first choice, or its second choice at most 0.5 logits below (a near-tie). Everything else is a failure.

| What was judged | Tokens | Equal | Near-ties | Failures | Record |
|---|---:|---:|---:|---:|---|
| `wafer-hw-004`: five short prompts and a conversation of five turns | 2,580 | 2,577 | 3 | 0 | `wafer-hw-004/gate-short.json` |
| `wafer-hw-004`: answer after 8,000 tokens | 166 | 165 | 1 | 0 | `wafer-hw-004/gate-8000.json` |
| `wafer-hw-004`: answer after 32,000 tokens | 171 | 169 | 2 | 0 | `wafer-hw-004/gate-32000.json` |
| `wafer-hw-004`: answer after 64,000 tokens | 186 | 185 | 1 | 0 | `wafer-hw-004/gate-64000.json` |
| `wafer-hw-004`: answer after 130,000 tokens | 220 | 220 | 0 | 0 | `wafer-hw-004/gate-130000.json` |
| chat service: 12 requests (conversations, a function call) | 2,043 | 2,042 | 1 | 0 | `service-acceptance/gate-short.json` |
| chat service: 3 answers about a text of 28,540 tokens | 146 | 145 | 0 | **1** | `service-acceptance/gate-long.json`, `gate-gpu.json` |
| **all** | **5,512** | **5,503** | **8** | **1** | |

The near-ties are 0.0 to 0.27 logits apart.

All tokens were judged a second time on a GPU (NVIDIA A100, 2026-12-22, `gate-gpu.json`): by the exact model in f32, by the arithmetic planned for the wafer, and the long answers also in f64.
The verdicts are the same except in two places where the exact model's own f32 rounding decides: the near-tie after 64,000 tokens (0.054 on the CPU) is equal on the GPU, and the failed token
is 0.500 below there and would pass as a near-tie. In f64 it is 0.532 below, so it is counted as a failure. Against the planned arithmetic the wafer's tokens are 5,506 equal, 6 near-ties,
no failure.

### The answer after 130,000 tokens

The long prompts are real text (the Python language reference and standard-library sources) with three notes hidden at 10 %, 50 % and 90 % of it: a room and its access code each
(North laboratory 7319-KESTREL, Archive room 2846-JUNIPER, Observatory 9053-MARLIN). The question asks for the codes and a summary of one section.

After 8,000, 32,000 and 64,000 tokens the answers name all three rooms with their codes. After 130,000 tokens all three codes are there, but two rooms are exchanged:

```
*   North laboratory: 7319-KESTREL
*   Observatory: 2846-JUNIPER
*   Archive room: 9053-MARLIN
```

The model itself makes this exchange. The exact model reads the text to its end and chooses the wafer's token at all 220 positions, in f32 and in f64. One token decides
the exchange, the first digit after "Observatory:": the model prefers 2 to the right 9 by 1.8 logits (1.7 in f64). (The run does not count values that leave their number range.)

### The failed token

In the service's acceptance, the answer to `request10` ("Summarise in two sentences what the text says about the `with` statement.", after the text of 28,540 tokens and one more
question), at token 71 (counted from 0). The wafer wrote "allowing for controlled resource management"; the exact model would have gone on with "allowing for the". The wafer's token
(12725, " controlled") is the exact model's second choice, 0.535 logits below its first (506, " the"), just outside the 0.5 of a near-tie. So the run does not pass the gate without
exception.

It is rounding, not a fault. The wafer's hidden vectors were read out after every region at 19 positions of this answer and compared with the exact model in f64
(`service-acceptance/probe-request10.json`). The wafer is as far away as the arithmetic planned for it: 0.0012 and 0.0011 (relative distance, median) after the first region, 0.016 and 0.015
after the last. At this token the lead of " the" is 0.532 logits in f64, 0.32 with the planned arithmetic and -0.01 with the wafer's vector. At other positions of the answer the lead moves
as much or more (0.05 to 0.66, 4.15 to 2.73) without changing the token. The wafer chooses the same token again when it reads the text instead of writing it.

### The wafer's arithmetic

`experiments/E1-numerics` compares the arithmetic planned for the wafer with the exact f32 model and with the official BF16 chain on 3,576 positions of five texts: 9 tokens differ from the
exact model (0.25 %), the official BF16 chain differs in 22 (0.62 %). The planned arithmetic is the one in [design, section 4](design.md#4-numbers).

## Against the twins

`ref/region_engine.py`, `ref/pool_engine.py`, `ref/fpool_engine.py` and `ref/strip_engine.py` repeat the PE programs in numpy in the same order of operations. In the simulator every kernel on
one PE (`tests/micro`), the window pool and the full pool at their production page sizes, a region, and a small wafer with the closed token loop (three regions and the strip, with right
and wrong guesses) agree with them bit for bit. On the CS-3 the cell's kernels compute with subnormal f16 codes exactly as the simulator does (`tests/micro/run_cell.py`). The records of
these simulator and kernel runs are not part of `evidence/`.

## The chat service

`tests/accept_service.py` against the service started with its launcher from a clean export of the code, on the same program (2026-12-04, `evidence/service-acceptance/acceptance.txt`
ends with OK):

* five turns without thinking and three with it: from the second turn on the wafer had kept the conversation (33 to 288 tokens cached per request), also where the model's thoughts were
  dropped from the history;
* a text of 28,540 tokens read once (1.73 s, 16,500 tokens/s), then two more questions about it that fed only 95 and 32 new tokens;
* a function call and the answer from its result;
* a client that leaves in the middle of an answer, and a request after it.
