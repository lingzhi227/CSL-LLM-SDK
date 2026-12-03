# Evidence

Records of the CS-3 runs behind [the results](../docs/results.md). Greedy decoding; token ids as the wafer made them.

| Directory | Run | What |
|---|---|---|
| `wafer-hw-005/` | version 2 (`program.json`) | `tokens.json`: nine prompts with their ids, the generated ids, speeds, guesses, prompt speed per part of 4,096 tokens; `gate.json`: the gate |
| `wafer-hw-003/` | version 2, first build (the attention step and the guessing rule differ slightly) | the same, prompts as in `wafer-hw-005` |
| `wafer-hw-001/`, `wafer-hw-002/` | version 1, without guesses | short prompts / long prompts, and their gates |
| `service-acceptance/` | the chat service on version 2, generated, compiled and started from a clone of this repository (2026-12-03) | `chat1.txt`: five turns; `chat2.txt`: a 32,000-token text and two questions about it; `tool.json`, `tool2.json`: a function call and its answer; `math.json`; `requests.jsonl`: ids of every request; `gate.json` |
| `bf16-reference/` | not a wafer run: OpenAI's reference arithmetic (BF16) on the CPU, on five prompts | `gate.json`: the same gate on the tokens it generated |

`math.json` ends at its token limit: the model finds the answer (114) and then repeats itself. The gate shows that the exact model does the same with greedy decoding (5,999 of the
6,000 tokens equal, one near-tie).

To judge a run: `python models/gptoss20b/tests/gate.py --model MODEL --tokens models/gptoss20b/evidence/wafer-hw-005/tokens.json --out gate.json` (torch, about 45 GB of RAM, hours for the longest prompt).
