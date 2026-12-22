# Evidence

Records of the CS-3 runs behind [the results](../docs/results.md). Greedy decoding; token ids as the wafer made them. Times are the wafer's cycle counter at 749 MHz.

| File | Run | What |
|---|---|---|
| `walk-5d19299/tokens.json` | this repository at 5d19299, cloned, built, packed and compiled as [running on ALCF](../docs/running-on-alcf.md) says (22 December 2026) | **the record to compare with**: the same ten prompts and fields as below, made with the score biases that ship (`data/score_bias.json`) |
| `walk-5d19299/result.json` | the same | speeds in short; for each prompt the first step that differs from `wafer-hw-005`; and a check: the same tree with `wafer-hw-005`'s own biases gives that run's tokens exactly |
| `wafer-hw-005/tokens.json` | the program of `program.json` (compiled in `wafer-hw-004`) | ten prompts with their ids; per prompt the generated ids decoded plainly (`plain`) and with guesses (`guesses`), cycles per token, guesses fed and right, reading speed per part of the prompt, the count of steps whose attention sums left their window (`overflows`, cumulative since the load, with the calibration of the softmax biases at the start of the run). Its biases are that calibration's, not the table that ships: four of its prompts differ from `walk-5d19299` (see there) |
| `wafer-hw-005/result.json` | the same | the speeds of `tokens.json` in short |
| `wafer-hw-005/gate.json` | `wafer-hw-005` and `service-hw-001` | the gate of that run's tokens (4 December): 21 failures in 5,572 tokens; with the 8-bit weights 1 in 2,850 |
| `service-hw-001/record.jsonl` | the chat service on the same program | the token ids of all 22 requests: prompt, generated, the part of the prompt that was on the wafer already, guesses, wafer times |
| `service-hw-001/result.json` | the same | 26 checks, 0 wrong; per request the sizes, speed and how it ended; loading time |
| `gate.json` | `walk-5d19299` and `service-hw-001` | the gate (the six answers equal to `wafer-hw-005` keep that run's verdicts, the four others were judged on 22 December): per prompt and per service answer the tokens, equal, near-ties and failures, every failing step with the wafer's and the exact model's token and the distance; and the nine prompts up to 64,000 tokens judged again with the wafer's 8-bit weights in the exact model |
| `region1-hw-001.json` | one region (layers 7 to 13) with its pool, an earlier version of the pool programs | per position the cycles of the region and its blocks, whether it was compared with the emulator, the mismatches (0) |
| `wafer-hw-003.json` | an earlier build of the whole model, one softmax bias for all heads | speeds and gate up to 64,000 tokens; at 130,000 tokens the attention sums overflowed and the tokens are garbage |
| `wafer-hw-002.json` | the first build of the whole model | five short prompts and their gate; stopped by hand at 8,000 tokens (a task left over from the step before; tokens above 8,088 positions are invalid) |

A `commit` in a record names the tree of the development repository the run was made from; the program of `wafer-hw-005`, `service-hw-001` and `walk-5d19299` is the one in `program.json`
(same content hash). The file names of the source (`results/gate-hw-005.json` and so on) were changed to the ones above; the records themselves are unchanged. `gate.json` was made again on 22 December for `walk-5d19299`; the one of
`wafer-hw-005` is kept beside that run.

The prompts: five short chats (travel, Chinese, code, JSON, mathematics) and five long ones made by `tests/make_long.py` (the Python language reference and standard library
sources, with three access codes hidden at 10 %, 50 % and 90 %). The service's requests come from `tests/accept_service.sh` and `tests/check_service.py`; its long document is
the user message of `b_32000` (`tests/user_text.py`).

To run the prompts again and compare the tokens: [running on ALCF, section 5](../docs/running-on-alcf.md#5-measure-it-yourself). To judge a run:
`python models/deepseek_v2_lite/tests/gate.py --model MODEL --tokens models/deepseek_v2_lite/evidence/walk-5d19299/tokens.json --dev mps --out gate.json` (torch).
