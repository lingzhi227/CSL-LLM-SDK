# Evidence

Records of the CS-3 runs behind [the results](../docs/results.md). Greedy decoding; token ids as the wafer made them.

| Directory | Run | What |
|---|---|---|
| `wafer-hw-004/` | the program of `program.json`, compiled and run on 2026-12-04 | `tokens.json`: nine prompts with their ids (five short, four of 8,000 to 130,000 tokens), each without and with guesses, and a conversation of five turns; the generated ids, speeds, guesses. `speed.txt`: the run's log lines with the speeds and the cycles of every region. `gate-short.json`, `gate-8000.json`, `gate-32000.json`, `gate-64000.json`: the gate. The answer after 130,000 tokens has not been judged |
| `service-acceptance/` | the chat service on the same program, generated, compiled and started with its launcher from a clean export of the code (2026-12-04) | `acceptance.txt`: the output of `tests/accept_service.py`; `talk-plain.json`, `talk-think.json`, `long.json`, `tool.json`: what was said; `requests.jsonl`: the ids of every request (the server's `--record`); `gate-short.json`, `gate-long.json`: the gate on 14 of the 15 requests |

The gate's files give, per text, the number of tokens that are the exact model's first choice (`equal`), its second choice at most 0.5 logits below (`near_ties`, with the gaps), and the
failures (`failed`: position, the wafer's token, the exact model's, the gap and the rank of the wafer's token). The one failure is in `service-acceptance/gate-long.json`, `request10`.

Earlier runs (`wafer-hw-001` to `003`) had a fault in the full-attention cache that only long prompts showed ([lessons](../docs/lessons.md)); their tokens are not kept.

To judge a run: `python models/gemma4/tests/gate.py --model MODEL --q4 Q4 --tokens models/gemma4/evidence/wafer-hw-004/tokens.json --chains golden --out gate.json`
([running on ALCF, section 5](../docs/running-on-alcf.md#5-measure-and-judge)). `requests.jsonl` is read the same way, with `--tokens`.
