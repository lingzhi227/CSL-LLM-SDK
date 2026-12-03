# Results

Measured on an ALCF CS-3. Speeds are the wafer's own: the PE that drives the token loop stamps every token with its cycle counter (749 MHz). Decode is the rate from the
first to the last generated token. Greedy decoding. The records are in [`evidence/`](../evidence/README.md).

## Speed of version 2

Run `wafer-hw-005` (program `models/gptoss20b/program.json`), nine prompts after one load:

| Prompt | Prompt tokens | Generated | Decode, tokens/s | without guesses (version 1) | Guesses right / fed | Prompt, tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| chat (travel question) | 85 | 811 | **2,199** | 2,063 | 101 / 896 | 8,315 |
| Chinese text | 89 | 356 | **2,247** | 2,077 | 50 / 309 | 8,329 |
| code with explanation | 91 | 1,200 | **2,424** | 2,055 | 308 / 1,564 | 8,334 |
| JSON | 96 | 444 | **3,192** | 2,074 | 237 / 542 | 8,347 |
| mathematics | 131 | 1,200 | **2,788** | 2,053 | 507 / 1,788 | 8,413 |
| questions about a text | 8,000 | 257 | **2,195** | 1,922 | 57 / 386 | 8,187 |
| questions about a text | 32,000 | 260 | **1,961** | 1,682 | 58 / 426 | 7,589 |
| questions about a text | 64,000 | 366 | **1,902** | 1,443 | 117 / 600 | 7,066 |
| questions about a text | 130,000 | 421 | **1,632** | 1,114 | 145 / 699 | 6,312 |

The long prompts are real text (the Python language reference and standard library sources) with three access codes hidden at 10 %, 50 % and 90 % of the text; the question
asks for the codes and a summary of one section. All four answers name all three codes.

How much the guesses help depends on how much an answer repeats what is already in the conversation: 1.07 times on a travel question, 1.5 times on JSON. They do
not change the output: a token stays only if the model itself chose it. Version 1 is the same model without guesses and with a slower attention step at long contexts.

Start-up: the program is up about 9 minutes after the job has its CS-3 (110 MB artifact), the weights take 4 more. Compile: 23 minutes on the cluster, once.

## Quality

`tests/gate.py`: an exact model (the published formulas with f32 everywhere, the checkpoint's weights unchanged) reads the prompt and the wafer's own tokens. At every step the
wafer's token must be the exact model's first choice, or its second choice at most 0.5 logits below (a near-tie).

| What was judged | Tokens | Equal | Near-ties | Failures |
|---|---:|---:|---:|---:|
| version 2, run `wafer-hw-005`, all nine prompts | 5,315 | 5,304 | 10 | **1** |
| version 2, first build, run `wafer-hw-003`, all nine prompts | 5,334 | 5,320 | 13 | **1** |
| version 2, everything the chat service said in its acceptance (11 requests, one answer 6,000 tokens long) | 7,570 | 7,567 | 3 | 0 |
| version 1, runs `wafer-hw-001` and `002`, all nine prompts | 5,371 | 5,356 | 15 | 0 |
| for comparison: OpenAI's reference arithmetic (BF16) on its own answers | 3,624 | 3,583 | 38 | 3 |

**The one failure of version 2** is in the answer to the 130,000-token prompt, at token 200 (counted from 0): how many spaces pad the header of a table, `| Room              | Access code |`.
The wafer's token is 13 spaces. The exact model's first choice is 15 spaces, 0.07 logits ahead, with at least one more token between the two; a near-tie allows the second choice only.
So by the rule this step fails, and the run does not pass the gate without exception. The first build fails at the same place with the same token (0.13 logits below; there the first
choice closes the cell). The contents are not affected: the answers of both builds and of version 1 have the same table with all three hidden codes, and differ in the wording of
the summary below it.

The wafer's arithmetic (f32 hidden vector and sums, f16 activations, KV cache and attention weights) is about five times closer to the exact model than the BF16 chain is
(`experiments/E1-numerics`, which recomputes the BF16 chain over the finished texts and so counts 40 differences, not the 41 of the tokens it generated).

## Against the emulator

`ref/region_engine.py` and `ref/pool_engine.py` repeat every PE program in numpy in the same order of operations. Bit for bit equal: the attention pool at many cache depths
(also after going back), one region of six real layers on the CS-3, and small four-region wafers in the simulator with the whole token loop (right guesses, wrong guesses, going
back in a conversation, prompts in parts).
