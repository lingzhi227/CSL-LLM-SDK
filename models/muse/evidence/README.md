# Evidence

Records of the CS-3 runs behind [the results](../docs/results.md). Greedy decoding; token ids as the wafer made them. Paths of the cluster's run directories are written as
`runs/<name>`.

| Directory | Run | What |
|---|---|---|
| `wafer-hw-010/` | the final build (`program.json`), 2026-12-22, from a clean checkout of this directory | `prompts.json`: the twelve prompts with their ids, golden's continuations of the short texts and documents (`golden`) and the hidden codes of the long logs (`facts`); `out.json`: the 60 runs (`tests/run_wafer.py`: tokens, logits, speed, guesses fed and right, `same` against the first run of the text, `golden`: tokens equal to golden before the first other one); `job.txt`: the job's log; `gate-*.txt`: the token gate on these answers. It read them from the record of an earlier build, wafer-hw-008, whose tokens are the same; its logit differences are that build's |
| `serve-hw-004/` | the chat service from start to stop on the final build (`tests/accept_on_cs3.py`) | `checks.txt`: `tests/check_service.py` against the running server; `chat.txt`, `chinese.txt`, `document.txt`: three conversations with the terminal client (`*-turns.txt`: their scripts); `golden.json`: golden's prompts through the API; `runs.json`, `prompts.json`: every request for the gate; `gate.txt`, `gate.json`: golden on all 49 replies; `status.txt`, `job.txt` |
| `golden/` | not a wafer run: golden's transcripts of the eight prompts of the service acceptance (`ref/make_transcripts.py`, numpy on a CPU, hours) | `<name>.npz`: the prompt's ids, the generated ids, the two best ids and logits at every step and their margin; `tests/accept_on_cs3.py --transcripts models/muse/evidence/golden` reads them |

To compare a new run with the final build: `python3 models/muse/tests/compare_out.py out.json models/muse/evidence/wafer-hw-010/out.json` (tokens and logit bits of every run).

To judge a run: `python models/muse/tests/gate.py models/muse/evidence/wafer-hw-010/out.json --gguf KQuant-Dynamic-Q4_K_XL.gguf --prompts models/muse/evidence/wafer-hw-010/prompts.json --out gate.json`
(numpy, 20 GB of page cache for the GGUF; about 15 minutes per 8,000 positions with 12 threads, `--only chat,code` for a part).
