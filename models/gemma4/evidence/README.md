# Evidence

Records of the CS-3 runs behind [the results](../docs/results.md). Greedy decoding; token ids as the wafer made them.

| Directory | Run | What |
|---|---|---|
| `walk-version-2/` | version 2, the program of `program.json`: built from a clone of this repository by [its guide](../docs/running-on-alcf.md) and run on the CS-3 (2026-12-22); checkpoint, 4-bit form, drafter file and SDK environment were already there | `tokens.json`: the prompts of `wafer-hw-004` again, without guesses and with the drafter, and the conversation; all 23 runs have the same tokens. `speed.txt`: the run's log lines with the speeds and the cycles of every region. `service/`: the chat service on the same program, files as in `service-acceptance/`; its answers have version 1's tokens |
| `drafter-hw-006/` | the drafter's array alone, on the CS-3 (2026-12-22) | `drafter.json`: three chains of five steps with the drafter's weights and real inputs: the words, the error of the hidden values, the time line of a step |
| `wafer-hw-004/` | version 1, compiled and run on 2026-12-04 | `tokens.json`: nine prompts with their ids (five short, four of 8,000 to 130,000 tokens), each without and with guesses, and a conversation of five turns; the generated ids, speeds, guesses. `speed.txt`: the run's log lines with the speeds and the cycles of every region. `gate-short.json`, `gate-8000.json`, `gate-32000.json`, `gate-64000.json`, `gate-130000.json`: the gate |
| `service-acceptance/` | the chat service of version 1, generated, compiled and started with its launcher from a clean export of the code (2026-12-04) | `acceptance.txt`: the output of `tests/accept_service.py`; `talk-plain.json`, `talk-think.json`, `long.json`, `tool.json`: what was said; `requests.jsonl`: the ids of every request (the server's `--record`); `gate-short.json`, `gate-long.json`: the gate on 14 of the 15 requests (all 15: `gate-gpu.json`); `probe-request10.json`: the wafer's hidden vectors at 19 positions around the failed token against the exact model in f64, region by region, and the five best tokens each would give (2026-12-22) |
| `gate-gpu.json` | the tokens of both runs above | all 5,512 judged once more on an NVIDIA A100 (2026-12-22): `golden` is the exact model in f32, `engine` the arithmetic planned for the wafer, `double` the exact model in f64 (three long answers) |
| `walk-5d19299/` | version 1 built from a clone of this repository at 5d19299 by [its guide](../docs/running-on-alcf.md) and run on the CS-3 (2026-12-22); checkpoint, 4-bit form and SDK environment were already there | `runs.json`: the 23 runs of `wafer-hw-004/tokens.json` again, all with the same tokens, speeds within 0.3 %; `acceptance.txt`: the output of `tests/accept_service.py` |

The gate's files give, per text, the number of tokens that are the exact model's first choice (`equal`), its second choice at most 0.5 logits below (`near_ties`, with the gaps), and the
failures (`failed`: position, the wafer's token, the exact model's, the gap and the rank of the wafer's token). The one failure is in `service-acceptance/gate-long.json`, `request10`.

Earlier runs (`wafer-hw-001` to `003`) had a fault in the full-attention cache that only long prompts showed ([lessons](../docs/lessons.md)); their tokens are not kept.

To judge a run: `python models/gemma4/tests/gate.py --model MODEL --q4 Q4 --tokens models/gemma4/evidence/wafer-hw-004/tokens.json --chains golden --out gate.json`
([running on ALCF, section 5](../docs/running-on-alcf.md#5-measure-and-judge)). `requests.jsonl` is read the same way, with `--tokens`.
