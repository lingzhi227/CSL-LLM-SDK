# Results

Measured on an ALCF CS-3 unless a line says otherwise. Speeds are the wafer's own: the PE that drives the token loop stamps every token with its cycle counter (749 MHz). Decode is
the rate from the first to the last generated token. Greedy decoding. The records are in [`evidence/`](../evidence/README.md).

**State: verified, with 9 failed tokens.** The whole model runs on one CS-3 and its service passed its acceptance; 9 of 6,188 judged tokens fail the gate, at most 1.02 logits
below the exact model's choice (section [Quality](#quality)). The experts' weights are 8-bit codes with a scale per channel and a power of two per cell and channel (int8cb); the
program before, with a scale per channel alone, had 20 failures in 5,721 tokens.

## Speed

Run `wafer-hw-006`: the program of [`program.json`](../program.json) (compiled in that run), the ten prompts of `walk-5d19299` after one load. Every prompt is read once, then
decoded twice from the same state: plainly, and with up to three guesses under way. Both give the same tokens for every prompt. The walk of this release (`walk-int8cb`: cloned, built, packed and compiled
as [running on ALCF](running-on-alcf.md) says, on another CS-3) gave the same tokens in all ten prompts, plain and with guesses; its own compile loads the same bytes into all
6,091 PE programs, and its plain speeds are within 0.2 % of these. Its service acceptance passed as well (26 checks, 0 wrong), with the same token ids as `service-hw-002`
in 20 of 22 requests; the other two follow the moment at which the client of the cancel check leaves.

| Prompt | Prompt tokens | Generated | Decode, tokens/s | cycles per token | with guesses, tokens/s | Guesses right / fed | Reading, tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat (travel in Lisbon) | 25 | 533 | **1,766** | 424,921 | 1,893 | 63 / 553 | 6,386 |
| Chinese history | 25 | 177 | **1,789** | 418,614 | 1,859 | 13 / 139 | 6,387 |
| code (an LRU cache) | 31 | 700 | **1,757** | 425,756 | 2,250 | 246 / 1,013 | 6,537 |
| JSON | 36 | 166 | **1,787** | 418,831 | 2,444 | 68 / 194 | 6,625 |
| mathematics | 80 | 301 | **1,771** | 423,264 | 2,446 | 126 / 423 | 6,912 |
| questions about a text | 8,000 | 395 | **1,541** | 486,041 | 1,983 | 139 / 645 | 6,475 |
| questions about a text | 16,000 | 320 | **1,412** | 530,682 | 1,858 | 121 / 523 | 6,106 |
| questions about a text | 32,000 | 300 | **1,225** | 611,625 | 1,624 | 114 / 490 | 5,609 |
| questions about a text | 64,000 | 344 | **988** | 757,851 | 1,198 | 98 / 600 | 4,818 |
| questions about a text | 130,000 | 136 | **726** | 1,031,749 | 802 | 21 / 239 | 3,871 |

The code answer stops at the limit of 700 tokens; all others end with the model's end token. The long prompts are real text (`tests/make_long.py`: the Python language reference
and standard library sources) with three access codes hidden at 10 %, 50 % and 90 % of the text; the question asks for the codes and for a summary of one section.

Against `walk-5d19299` (the same program with int8c weights: 1,773 / 1,800 / 1,768 / 1,798 / 1,789 / 1,550 / 1,419 / 1,231 / 992 / 728 tokens/s plain) a token takes 0.28 to
0.79 % more cycles: the cells multiply every tile by its powers of two. The answers differ from the walk's (other weights), so the speeds with guesses differ more.

A prompt token costs less than a generated one, because four tokens are under way in the ring of regions while a prompt is read. Attention takes the larger part of a token at
long contexts: from 64,000 to 130,000 tokens each further 1,508 positions cost about 218 cycles per layer (design, section 10).

Start-up: about 13 minutes after the job has its CS-3: the program about 8 of them, the weights of four regions 4 to 6 (`wafer-hw-006`: 490 s and 262 s; `service-hw-002`: weights
343 s). Compile: 12 to 14 minutes on the cluster with 64 GB, once (`wafer-hw-006`, `walk-int8cb`).

## The chat service

Run `service-hw-002` on the same program: `tests/accept_on_cs3.py` started the service, ran `tests/accept_service.sh` (a chat of five turns with code, one in Chinese, questions
about a document of 16,063 tokens, then `tests/check_service.py` against the running server) and stopped it. **26 checks, 0 wrong.**

* 22 requests; every later turn of a conversation read only its new tokens (1 to 7 ms of reading).
* The document of 16,063 tokens was read in 2.6 s (6,103 tokens/s).
* Decode 1,543 to 2,805 tokens/s with guesses.
* The server was up 3,609 s after the start, the cluster queue (about 45 minutes) included.

## Quality

`tests/gate.py`: an exact model ("golden": the published formulas with f32 everywhere, the checkpoint's weights unchanged) reads the prompt and the wafer's own tokens. At every step
the wafer's token must be golden's first choice, or its second choice at most 0.5 logits below (a near-tie). The verdicts were taken layer by layer on an NVIDIA A100 (`ref/reader.py`,
`--dev cuda`, through `experiments/E1-numerics/topk.py`), which checks itself against the CPU while it runs.

| What was judged | Tokens | Equal | Near-ties | Failures |
|---|---:|---:|---:|---:|
| `wafer-hw-006`, five short prompts | 1,877 | 1,859 | 16 | 2 |
| `wafer-hw-006`, 8,000 to 64,000 tokens | 1,359 | 1,336 | 21 | 2 |
| `wafer-hw-006`, 130,000 tokens | 136 | 131 | 3 | 2 |
| `service-hw-002`, all 22 answers | 2,816 | 2,792 | 21 | 3 |
| **all** | **6,188** | **6,118** | **61** | **9** (0.15 %) |

One service conversation is the Chinese prompt again (the same 177 tokens, no failure); it is counted in both groups. In 5 of the 9 failures the wafer's token is golden's second
choice, 0.58 to 1.02 logits below; in 4 it is a third or later choice, 0.02 to 0.25 logits below. Every failing step is listed in `evidence/gate.json`. The program before
(`walk-5d19299` and `service-hw-001`, int8c weights) had 20 failures in 5,721 tokens, up to 1.52 logits below (`evidence/walk-5d19299/gate.json`).

**The weights and the wafer's arithmetic.** The same tokens judged by the exact formulas with the wafer's own int8cb weights:

| All 6,188 tokens | Equal | Near-ties | Failures |
|---|---:|---:|---:|
| against golden with the checkpoint's weights | 6,118 | 61 | 9 |
| against golden with the wafer's int8cb weights | 6,149 | 32 | **7** |

Of the 7, four are third choices within 0.27 logits (three tokens nearly tied), three are the runner-up 0.53 to 0.78 logits below. The two largest were judged again on the CPU with the
rounding the wafer was designed with (`ref/model.py`, numerics="engine": f16 inputs, attention matrices and cache, the folded norm; `experiments/E1-numerics/at_step.py`): there the
wafer's token is the first choice at one and 0.36 below at the other. The int8c program had 0 failures against its own weights' exact formulas; an f32 chain models neither
program's 16-bit rounding, and both differ from it at about 0.7 % of the steps.

Experiment E1 (`experiments/E1-numerics`, teacher forcing on five texts, not a wafer run) measured the formats before any kernel was written: the first choice differs from golden's
at 1.55 % of the positions with the wafer's arithmetic and int8 weights with a scale per channel, 1.50 % with f32 arithmetic and the same weights, 1.21 % for the official BF16
arithmetic with the checkpoint's weights, and 1.04 % with f32 arithmetic and 8-bit weights that have a power-of-two scale per cell and channel. On the gate's yardstick (all 5,721
steps of the program before) the scale per channel with a power of two per cell on top did best: 4 failures, against 24 for the scale per channel alone and 7 for the power-of-two scale
alone (design, section 3). It is the format of this program.

**Open point.** The gate rule is that no step fails; this program has 9 failures in 6,188 tokens, at most 1.02 logits below golden's choice. Whether they are accepted is not decided.

**The hidden codes.** `framework/accept/check.py` on the tokens of `wafer-hw-006`: 0 failures; 4 warnings, because the answers to the 8,000, 16,000, 64,000 and 130,000-token prompts do not name
the three hidden codes. The answer to the 32,000-token prompt names all three. At 16,000 tokens the answer has no failing step, so the exact model does not name them either: the
model summarises the text instead. The model card gives a context of 32,000 tokens; the 130,000-token answer summarises the text's `with` statement correctly but names no code.

## Against the emulator

`ref/region_engine.py` and `ref/pool_engine.py` repeat every PE program in numpy in the same order of operations.

* **One region on the CS-3** (`region1-hw-001`, int8c weights): 352 x 410 cells with their pool, layers 7 to 13 with the checkpoint's weights, a real text. Bit for bit equal to the
  emulator at positions 0, 1, 2, 1,000, 1,001 and 1,002: the hidden vector, the router's choices and weights, the sums, the packets, and the latents and keys stored in the pages.
  The pool programs of that run were the version before the scan kernels were rewritten; the cycles per block it measured at up to 163,000 positions are in the design, section 6b.
* **On a large simulator of our own** (CS-3 times; not part of this repository), with this program's int8cb weights: the whole region 1 (layers 7 to 13, 352 x 410 cells, the
  production pool, a real text) bit-exact at positions 0, 1, 1,000 and 1,001, and region 0's seven layers (the dense MLP of layer 0 first) in 4 passes.
* **In the SDK's simulator**, small shapes with every role: the pool alone over several chunks, going back over the border of a chunk, after junk was written; a region with its pool; one
  region in the closed token loop; four regions in a ring with prompts in parts, going back, right and wrong guesses ([tests/README.md](../tests/README.md)).

## Earlier builds

Their records are in `evidence/`; none of their numbers is used above except as a comparison.

* `walk-5d19299`, this repository at 5d19299 cloned, built, packed and compiled as its guide said: the program before this one, int8c weights (a scale per channel alone). 1,768 to
  1,800 tokens/s plain at short prompts, 728 at 130,000; gate 20 failures in 5,721 tokens with `service-hw-001` (26 checks, 0 wrong), 0 against its own weights' exact formulas
  in the nine prompts up to 64,000 tokens (`evidence/walk-5d19299`).
* `wafer-hw-002`, the first run of the whole model: five short prompts right, then a stall at the 8,000-token prompt. A cache PE ran a task left over from the step before
  ([lessons](lessons.md)); its tokens above 8,088 positions are invalid.
* `wafer-hw-005`, the int8c program with the softmax biases of its own calibration at the start of the run: the same plain speeds as `walk-5d19299`; four answers
  differ from it (first at steps 33, 62, 119 and 295 of the 64,000, 130,000, 16,000-token and code answers); its gate: 21 failures in 5,572 tokens, 1 in 2,850 with the 8-bit weights
  (`evidence/wafer-hw-005/gate.json`).
* `wafer-hw-003`, one softmax bias of 48 for all heads: right up to 64,000 tokens (gate 0, 1, 3 and 2 failures from 8,000 to 64,000, the same counts as `wafer-hw-005` and
  `walk-5d19299`), but at 130,000 tokens the attention sums passed the end of f32 and the tokens are garbage. That
  led to a bias per layer and head (`data/score_bias.json`), measured on the wafer.

## Checks without hardware

* `sh models/deepseek_v2_lite/tools/build.sh`: the layout and its plan regenerate byte for byte; 523,695 hand-off routes, 0 differ; key and content as recorded.
* `tools/build.sh --link`: 505 program classes linked, at least 2,656 bytes of room for the stack (the cell, with up to 37,744 B of weights), every descriptor stride computed,
  0 problems.
* `tests/check_pack.py` (torch, the checkpoint): in the 69 matrices of layers 0, 1, 13 and 26 the packer's int8cb codes, scales and powers of two equal `ref/formats.int8cb`, and the
  cells' words decoded as `csl/cell.csl` decodes them give code 2^8 2^-k exactly; k = 15 only in all-zero blocks (the padding of 2,048 to 2,050).
* `tests/check_engine.py --layers 3` (torch, the checkpoint): the emulator's blocks against golden on the first three layers of a real text. Largest relative distance of an
  attention block 0.0034; of an MLP block 0.00035 against golden with the same int8cb weights, while those weights alone are 0.0063 from golden (int8c: 0.015); the router chose
  the same experts everywhere.
* `ref/rope.py --torch`: the frequency table is torch's bit for bit; the device's cos and sin are within 1.2e-7 of torch's at every position up to 163,840.
* `tests/check_service.py --stub` (recorded replies instead of a CS-3): 30 checks, 0 wrong.
* `framework/tests/check_bpe.py` with the checkpoint's `tokenizer.json`: 25,250 texts, 0 differ from the `tokenizers` module.
* `tests/check_chat.py`: the chat format equals the checkpoint's template under transformers 4.57.6 (0 of 7 wrong). transformers 5.6.2 reads this checkpoint's tokenizer as another
  one (it splits "Hello world" into three tokens instead of two), so the check fails there for every prompt; the `tokenizers` module and the service agree with 4.57.6.
