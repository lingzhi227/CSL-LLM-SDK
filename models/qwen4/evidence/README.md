# Evidence

Records of the CS-3 runs behind [the README's numbers](../README.md). Greedy decoding; token ids as the wafer made them. Times are the PEs' cycle counter at 749 MHz.

| File | Run | What |
|---|---|---|
| `wafer-hw-019/result.json` | the program of [`program.json`](../program.json), compiled in `wafer-hw-018`, on `cer-anl-wse001-cs-sy01`, 22 December 2026 (UTC) | five chat prompts and five long prompts (8,000 to 109,000 tokens), each without drafts (`NAME@0`) and with up to 7 (`NAME@7`), 200 tokens, at the driver's pace of 26,000 cycles: the prompt's ids, the generated ids, the cycles between tokens, the driver's counters (drafts fed and right), the first token's time, tokens per second, the drafting layer's lag |
| `wafer-hw-019/paces.json` | the same | every reply at the paces 36,000, 26,000 and 0 (`NAME@drafts@pace`): whether its tokens are those in `result.json` (all 60 are), speed, the first token's time, drafts |
| `wafer-hw-019/run.txt` | the same | the run's log: program load, the weights part by part, every reply |
| `soak.json` | `soak-hw-004`: the same program on `cer-anl-wse002-cs-sy02`, 22 December 2026 | `tests/soak.py`: replies and tokens per way and prompt, how the conversations before a reply ended, wrong replies (none) |
| `gate-chat-maths.json` | `wafer-hw-019`: the chat and the mathematics prompt | the gate (`tests/gate.py --expert-ties 0.01`), 22 December 2026: per reply the steps, how many are the reference's first choice (`strict`) or within 0.5 logits (`near`), every near tie, expert near tie and failure with the wafer's token, the gap and its rank: 400 tokens, 3 failed |
| `gate-short.json` | `wafer-hw-004`: the five chat prompts | the same gate, 12 December 2026. The code, Chinese and JSON replies are those of `wafer-hw-019` (556 tokens, 0 failed); the chat and the mathematics reply are the earlier releases' |
| `gate-8000.json`, `gate-64000.json` | `wafer-hw-019`: the answers after 8,000 and 64,000 tokens | the gate with a reference that chooses each position's blocks as the pool does (`tests/gate_long.py`), 22 December 2026: 400 tokens, 0 failed |
| `gate-long.json` | `wafer-hw-005`: the long prompts, up to 300 tokens | the same gate, 12 December 2026: 1,004 tokens, 0 failed. The answers after 32,000 and 100,000 tokens are `wafer-hw-019`'s over its 200 tokens; the other two are the earlier releases' |
| `gate-109000.json` | `wafer-hw-019`: the answer after 109,000 tokens | the same gate, 22 December 2026: 200 tokens, 0 failed |
| `check-reply-chat.json`, `check-reply-maths.json` | `wafer-hw-019`: the two replies with failed steps | `tests/check_reply.py`, 22 December 2026: the wafer's arithmetic bit for bit on the CPU; per step the wafer's token, this model's first and second choice: 130 of 130 and 150 of 150 the same |
| `service-acceptance/acceptance.txt` | `service-hw-003`: the chat service of a clean export of commit 706ec56, on `cer-anl-wse001-cs-sy02`, 22 December 2026 | the output of `tests/accept_service.py`: every request with its tokens in, on the wafer, out, speed and the start of the answer; every check; OK |
| `service-acceptance/talk-plain.json`, `talk-think.json`, `efforts.json`, `long.json`, `tool.json` | the same | what was said: questions, answers, reasoning, the server's usage and timings |
| `service-acceptance/requests.jsonl` | the same | the server's record (`--record`): per request the ids the wafer was given and the ids it answered, what was cached, drafts fed and right, times; the input of the gate |
| `service-acceptance/gate-short.json`, `gate-long-13.json` | the same | the gate of the 14 short requests (`tests/gate.py`) and of the third on the text of 27,897 tokens (`tests/gate_long.py`), 22 December 2026: 1,253 tokens, 0 failed |
| `service-acceptance/gate-long.json` | `service-hw-001` | the gate of the three requests on the long text, 21 December 2026; `request11` and `request12` (71 tokens, 0 failed) have the prompts and tokens of `service-hw-003`, `request13` not |
| `service-acceptance/server.txt` | `service-hw-003` | the server's log: loading, every request, the release of the CS-3 |

How the records hang together (checked when they were copied here): the 20 replies of `wafer-hw-019` are the beginnings of `wafer-hw-018`'s (6,000 tokens each, not in this directory).
Over their 200 tokens the code, Chinese and JSON replies equal `wafer-hw-004`'s and the answers after 32,000 and 100,000 tokens `wafer-hw-005`'s, so those gates hold for them too. The
records of the releases before (`wafer-hw-016`, `wafer-hw-011`) are in this directory's history. `spec` in the gate files names the codes, table and vocabulary on ALCF that
the reference used (the measured build's, [running on ALCF](../docs/running-on-alcf.md#1-set-up-once), section 1c).

The development repository's names of these files: `runs/wafer-hw-019/evidence.json`, `paces.json`, `run.log`; `runs/soak-hw-004/soak.json`; `cpu/gate-dec22/` (`short`, `l8`, `l64`, `l109`, `svc-short`,
`svc-long`); `cpu/twin22/`; `cpu/e1/gate-hw-004.json`; `cpu/qsa/gate_long.json`. The records themselves are unchanged, but for the cluster server's address in the two logs.

To run the prompts again: [running on ALCF, section 5](../docs/running-on-alcf.md#5-measure-and-judge). The service's acceptance: [running on ALCF, sections 2 and 5](../docs/running-on-alcf.md#5-measure-and-judge).
