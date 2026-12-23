# Evidence

Records of the CS-3 runs behind [the results](../docs/results.md). Greedy decoding; token ids and logits as the wafer made them. One program: the one `program.json` records.

| File | What |
|---|---|
| [`tests/texts/`](../tests/texts), [`tests/long/`](../tests/long) | the ten prompts with their ids, the wafer's answers (`generated`) and per token its logit and the runner-up's (`logits`). `tests/run_model.py --recorded` compares a new run with them, bit for bit |
| `walk-release-r1/speeds.json` | the run of record, 2026-12-23: every answer's speeds, guesses fed and right, hidden words found, equality with the recorded answers; the conversations that go back, against new ones |
| `gate.json` | the gate on the ten texts |
| `gate-more-texts.json` | the gate on 12 more texts of 32,000 tokens (`tests/make_prompts.py`, seeds 11 to 22), with the distance of the leads. The texts themselves are not in the repository |
| `shifted-text.json` | the text of 32,000 tokens with 0 to 720 filler tokens near its beginning: the lead at the token that failed, on the wafer and in the exact model |
| `service/requests.jsonl` | 35 requests of the chat service as the server recorded them (`--record`): ids of prompt and answer, what was on the wafer already, the wafer's times. The first 15 are `tests/accept_service.py`, the next 18 `tests/check_service.py --url`, the last two a chat in the terminal client. The run of record gave the same answers for the first 33 (two of them stop where the client goes away, so their length differs from run to run) |
| `service/gate.json` | the gate on them |
| `service/acceptance.txt`, `service/check.txt` | what the two tests printed in the run of record |

To judge a run (torch and the weights; a CPU does it, 20 minutes for 32,000 tokens and 4.4 hours for 200,000 on 24 cores; `--dev cuda` or `--dev mps` on a GPU):

```sh
python models/inkling2_mini/tests/gate.py MODEL models/inkling2_mini/tests/texts/*.json --dev cpu --out gate.json
python models/inkling2_mini/tests/gate.py MODEL models/inkling2_mini/tests/long/needles32k.json --dev cpu
python models/inkling2_mini/tests/gate.py MODEL models/inkling2_mini/evidence/service/requests.jsonl --dev cpu
```
