# Evidence

Records of the CS-3 runs behind [the results](../docs/results.md). Greedy decoding; token ids as the wafer made them. One program: the one `program.json` records.

| Directory | Run | What |
|---|---|---|
| `model-hw-002/` | the production program, 2026-12-04 | `tokens.json`: the five prompts of `tests/texts` with their ids and the generated ids (`tests/run_model.py --new 400 --guesses 0,7`; the answers with guesses are the same); `speeds.json`: every answer's speeds, guesses fed and right; `gate.json`: the gate |
| `service/` | the chat service on the same compiled program, 2026-12-04 | `requests.jsonl`: ids of the three requests of one conversation as the server recorded them (`--record`), with the part that was on the wafer already and the wafer's times; `turns.json`: the same prompts and answers in the gate's format; `conversation.txt`: decoded; `gate.json`: the gate |

`gate.json` names its texts `model-hw-001/...`: the gate judged the `tokens.json` of the run before, `model-hw-001`, whose program had earlier versions of the stream, root,
mid and cell programs with the same arithmetic. That file and `model-hw-002/tokens.json` are byte for byte the same (sha256 `6fd6537458cea02e11f39589e9241afaca7fa5d209e86aeca02b4d778b24ed17`).

To judge a run (torch and the weights, on a CPU; the service's 482 tokens took 76 s on 6 cores):

```sh
python models/inkling2_mini/tests/gate.py MODEL models/inkling2_mini/evidence/model-hw-002/tokens.json --out gate.json
python models/inkling2_mini/tests/gate.py MODEL models/inkling2_mini/evidence/service/turns.json --out gate-service.json
```

`service/gate.json`: the gate on the service's conversation, run after it on the CPU: 482 tokens, 474 first choices, 7 within 0.5, 1 failed (turn 3, 0.71 below,
in the model's thinking; [results](../docs/results.md#the-chat-service)).
