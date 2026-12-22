# Results

Measured on an ALCF CS-3 unless a line says otherwise. Speeds are the wafer's own: the PE that drives the token loop stamps every token with its cycle counter (749 MHz). Decode is
the rate from the first to the last generated token. Greedy decoding. The records are in [`evidence/`](../evidence/README.md).

**State: verified, with open points.** The whole model runs on one CS-3 and its service passed its acceptance; 21 of 5,572 judged tokens fail the gate, because of the 8-bit weights
(section [Quality](#quality)). Whether they are accepted, or the experts get weights with a scale per cell, is not decided.

## Speed

Run `wafer-hw-005`: the program of [`program.json`](../program.json) (compiled in run `wafer-hw-004`), ten prompts after one load. Every prompt is read once, then decoded twice
from the same state: plainly, and with up to three guesses under way. Both give the same tokens for every prompt.

| Prompt | Prompt tokens | Generated | Decode, tokens/s | cycles per token | with guesses, tokens/s | Guesses right / fed | Reading, tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat (travel in Lisbon) | 25 | 619 | **1,773** | 422,800 | 1,980 | 105 / 646 | 6,424 |
| Chinese history | 25 | 180 | **1,800** | 416,103 | 1,897 | 17 / 139 | 6,425 |
| code (an LRU cache) | 31 | 700 | **1,768** | 423,146 | 2,351 | 273 / 997 | 6,577 |
| JSON | 36 | 166 | **1,798** | 416,241 | 2,435 | 66 / 193 | 6,666 |
| mathematics | 80 | 174 | **1,789** | 419,968 | 2,394 | 67 / 228 | 6,954 |
| questions about a text | 8,000 | 190 | **1,550** | 483,144 | 1,866 | 51 / 314 | 6,513 |
| questions about a text | 16,000 | 279 | **1,419** | 528,016 | 1,672 | 71 / 476 | 6,139 |
| questions about a text | 32,000 | 342 | **1,231** | 608,550 | 1,704 | 144 / 538 | 5,640 |
| questions about a text | 64,000 | 200 | **991** | 755,070 | 1,129 | 41 / 347 | 4,842 |
| questions about a text | 130,000 | 149 | **728** | 1,028,861 | 808 | 25 / 264 | 3,887 |

The code answer stops at the limit of 700 tokens; all others end with the model's end token. The long prompts are real text (`tests/make_long.py`: the Python language reference
and standard library sources) with three access codes hidden at 10 %, 50 % and 90 % of the text; the question asks for the codes and for a summary of one section.

A prompt token costs less than a generated one, because four tokens are under way in the ring of regions while a prompt is read. Attention takes the larger part of a token at
long contexts: from 64,000 to 130,000 tokens each further 1,508 positions cost about 218 cycles per layer (design, section 10).

Start-up: about 12 minutes after the job has its CS-3, the program about 8 of them and the weights of four regions about 4 (`service-hw-001`). Compile: 21 minutes on the
cluster with 64 GB, once (`wafer-hw-004`).

## The chat service

Run `service-hw-001` on the same program: `tests/accept_on_cs3.py` started the service, ran `tests/accept_service.sh` (a chat of five turns with code, one in Chinese, questions
about a document of 16,063 tokens, then `tests/check_service.py` against the running server) and stopped it. **26 checks, 0 wrong.**

* 22 requests; every later turn of a conversation read only its new tokens (1 to 8 ms of reading).
* The document of 16,063 tokens was read in 2.6 s (6,135 tokens/s).
* Decode 1,597 to 2,744 tokens/s with guesses.
* The server was up 820 s after the start, the cluster queue included.

## Quality

`tests/gate.py`: an exact model ("golden": the published formulas with f32 everywhere, the checkpoint's weights unchanged) reads the prompt and the wafer's own tokens. At every step
the wafer's token must be golden's first choice, or its second choice at most 0.5 logits below (a near-tie). The verdicts were taken layer by layer on a GPU (`ref/reader.py`,
`--dev mps`), which checks itself against the CPU while it runs.

| What was judged | Tokens | Equal | Near-ties | Failures |
|---|---:|---:|---:|---:|
| `wafer-hw-005`, five short prompts | 1,839 | 1,805 | 27 | 7 |
| `wafer-hw-005`, 8,000 to 64,000 tokens | 1,011 | 974 | 31 | 6 |
| `wafer-hw-005`, 130,000 tokens | 149 | 142 | 6 | 1 |
| `service-hw-001`, all 22 answers | 2,573 | 2,527 | 39 | 7 |
| **all** | **5,572** | **5,448** | **103** | **21** (0.38 %) |

One service conversation is the Chinese prompt again; its 180 tokens and 2 failures are counted in both groups, so 19 different steps fail. In 14 of the 21 the wafer's token is
golden's second choice, 0.50 to 1.32 logits below; in 7 it is a third or later choice, 0.24 to 1.52 logits below. Every failing step is listed in `evidence/gate.json`.

**The cause is the weights.** The experts' weights on the wafer are 8-bit codes with one scale per channel (design, section 3). Judged by golden with the same 8-bit weights:

| Nine prompts up to 64,000 tokens | Tokens | Equal | Near-ties | Failures |
|---|---:|---:|---:|---:|
| against golden with the checkpoint's weights | 2,850 | 2,779 | 58 | 13 |
| against golden with the wafer's 8-bit weights | 2,850 | 2,838 | 11 | **1** |

The one step that fails both ways is token 328 of the code answer (0.77 logits below golden's first choice with 8-bit weights, its second choice). The 12 other failures are gone with
the 8-bit weights, and none is new. So the wafer computes the model with 8-bit weights as closely as the exact arithmetic would; the failures against the checkpoint are the
price of the rounding. The 130,000-token answer and the service's answers were judged only against the checkpoint's weights.

Experiment E1 (`experiments/E1-numerics`, teacher forcing on five texts, not a wafer run) measured the same before any kernel was written: the first choice differs from golden's at
1.55 % of the positions with the wafer's arithmetic and 8-bit weights, 1.50 % with f32 arithmetic and the same weights, 1.21 % for the official BF16 arithmetic with the checkpoint's
weights, and 1.04 % with f32 arithmetic and 8-bit weights that have a power-of-two scale per cell and channel. That last format is the open alternative: about 10 % more weight memory and about
200 cycles more per block (estimate), and a new pack, build and gate.

**Open point.** The gate rule is that no step fails; this build has 21 failures in 5,572 tokens, all traced to the 8-bit weights. Accepting them, or building weights with a scale
per cell, is not decided.

**The hidden codes.** `framework/accept/check.py` on the tokens of `wafer-hw-005`: 0 failures; 4 warnings, because the answers to the 8,000, 16,000, 64,000 and 130,000-token
prompts do not name the three hidden codes. The answer to the 32,000-token prompt names all three. At 8,000 tokens the answer has no failing step, so the exact model does not name
them either: the model summarises the text instead. The model card gives a context of 32,000 tokens; the 130,000-token answer takes the `with` statement for a part of the
`argparse` module, one of the sources in that text.

## Against the emulator

`ref/region_engine.py` and `ref/pool_engine.py` repeat every PE program in numpy in the same order of operations.

* **One region on the CS-3** (`region1-hw-001`): 352 x 410 cells with their pool, layers 7 to 13 with the checkpoint's weights, a real text. Bit for bit equal to the emulator at
  positions 0, 1, 2, 1,000, 1,001 and 1,002: the hidden vector, the router's choices and weights, the sums, the packets, and the latents and keys stored in the pages. The pool
  programs of that run were the version before the scan kernels were rewritten; the cycles per block it measured at up to 163,000 positions are in the design, section 6b.
* **In the simulator**, small shapes with every role: the pool alone over several chunks, going back over the border of a chunk, after junk was written; a region with its pool; one
  region in the closed token loop; four regions in a ring with prompts in parts, going back, right and wrong guesses ([tests/README.md](../tests/README.md)).

## Earlier builds

Their records are in `evidence/`; none of their numbers is used above.

* `wafer-hw-002`, the first run of the whole model: five short prompts right, then a stall at the 8,000-token prompt. A cache PE ran a task left over from the step before
  ([lessons](lessons.md)); its tokens above 8,088 positions are invalid.
* `wafer-hw-003`, one softmax bias of 48 for all heads: right up to 64,000 tokens (gate 0, 1, 3 and 2 failures from 8,000 to 64,000, the same as `wafer-hw-005`), but at
  130,000 tokens the attention sums passed the end of f32 and the tokens are garbage. That led to a bias per layer and head (`data/score_bias.json`), measured on the wafer.

## Checks without hardware

* `sh models/deepseek_v2_lite/tools/build.sh`: the layout and its plan regenerate byte for byte; 523,695 hand-off routes, 0 differ; key and content as recorded.
* `tools/build.sh --link`: 505 program classes linked, at least 4,512 bytes of room for the stack (the router PE), every descriptor stride computed, 0 problems.
* `tests/check_engine.py --layers 3` (torch, the checkpoint): the emulator's blocks against golden on the first three layers of a real text. Largest relative distance of an
  attention block 0.0034; of an MLP block 0.00037 against golden with the same 8-bit weights, while those weights alone are 0.015 from golden; the router chose the same experts
  everywhere.
* `ref/rope.py --torch`: the frequency table is torch's bit for bit; the device's cos and sin are within 1.2e-7 of torch's at every position up to 163,840.
* `tests/check_service.py --stub` (recorded replies instead of a CS-3): 30 checks, 0 wrong.
* `framework/tests/check_bpe.py` with the checkpoint's `tokenizer.json`: 25,250 texts, 0 differ from the `tokenizers` module.
* `tests/check_chat.py`: the chat format equals the checkpoint's template under transformers 4.57.6 (0 of 7 wrong). transformers 5.6.2 reads this checkpoint's tokenizer as another
  one (it splits "Hello world" into three tokens instead of two), so the check fails there for every prompt; the `tokenizers` module and the service agree with 4.57.6.
