# Evidence

**rc3:** its numbers come from the CS-3 runs `int-run-001` (the session test with the long conversation) and
`int-run-002` (the conversation to the KV limit) and their gates, on the development tree's build of this program
(`int-build-002`, the same program). Those records are not included here, except their tokens: `rc3-tokens.json` holds
the prompts' ids and every generated token of `int-run-001`'s first four chat turns and single prompts, and the 2,041
tokens of its answer to a 40,417-token prompt. `tests/accept_service.py` compares a running service with them.

**This repository's layout, checked on a CS-3 (2026-12-03):** `sdk-check/accept.json` is that comparison for a release
assembled from this repository after the move into `models/qwen38/` and `framework/`, served by the released program:
all nine answers, 3,055 tokens, are the recorded ones, at the released speeds. This repository's own compile finished
after that run; `framework/tools/compare_artifacts.py` finds it equal to the released program: 16,057 PE programs, all
with the same loaded bytes.

The records below are rc1's and rc2's.

The CS-3 run records and CPU-reference gate results behind the numbers in [results](../docs/results.md) and
[numerics and quality](../docs/numerics-and-quality.md). All runs were on ALCF CS-3 systems with the release's
artifact (compile key `449cf37f82b5187dc957e102bbd439e2`), except the rc1 runs, which used the previous build
(compile key `834f8f71bb60e6ad861a1b631e7a71f5`; the same layer programs without the position tag).

## Runs

| Directory | What it is | Files |
|---|---|---|
| `hwafer4l-rc2-sunny-hw-001/` | the compile of the release program and its first run: load, then `sunny_morning` in the closed loop (37 tokens, 64 passes, 1,414,886 cycles per token) | `artifact.json` (artifact, flags, compile key), `job.out` (the job's log), `result-hwafer4l-rc2-sunny.json` (tokens, the cycle counter of every pass, load times) |
| `session-rc2-hw-001/` | the session test on one load: 5 chat turns, an idle hold, a stop, on-chip resets and the same turns again, then the 16K-token prompt as a new conversation | `artifact.json`, `job.out`, `result-session-rc2-hw.json` (every turn's fed and generated ids and cycles; the conversation for the gate) |
| `session-rc2-hw-002/` | the same session with the 16K-token conversation forced past EOS to the context limit, the refused turn and a new conversation | `artifact.json`, `job.out`, `result-session-rc2-hw-002.json` |
| `hwafer4l-rc1-long-hw-001/` | rc1: 18,400 positions in one closed-loop turn (a 15,982-token prompt, the answer and a tail past EOS); the speed-against-context table | `artifact.json`, `job.out`, `result-hwafer4l-rc1-long.json` (every token and its cycle counter, medians per 1,024 positions) |
| `svc-accept-rc2-hw-002/` | the release's acceptance: the server, launcher and client from a Mac over the SSH tunnel; a long conversation to the context limit, then a new conversation | `transcript.md` and `terminal.txt` (what the client showed), `server-log.txt` (the server's log), `job.out`, `conversation-1.json` (the second conversation's recorded turns) |
| `mac-scripts-cycle/` | `qwen38-start`, `qwen38-chat` and `qwen38-stop` from a Mac on the CS-3 | `qwen38-start.txt`, `terminal.txt`, `transcript.md`, `server-log.txt` |
| `demo.md` | the acceptance run as a short transcript | |

**Two verdict lines that say FAIL, and why they are not failures:**

* `hwafer4l-rc2-sunny-hw-001/job.out` ends with "differs from expected at generated index 15": the workload's
  expected ids come from the CPU reference with a bf16 KV cache, and at index 15 two tokens tie exactly. The release
  uses the FP8 KV cache; its tokens pass both gates against the FP8 reference (`gates/`), and they are bit-equal to
  rc1's.
* `session-rc2-hw-001/job.out` ends with FAIL because its check "the long conversation reaches the context limit"
  was false: the model ended its answer with EOS at position 17,961, before the limit. The second run forced the
  conversation past EOS and passed every check.

## Gates

`gates/` holds the CPU-reference gate results (`tests/long_oracle.py`). Each file records its reference setting
(`chunk`, and `threads` where it was set; the rc1 gates ran with 24 threads), the strict and the gate verdicts,
every failing and near-tie position, and one record per generated position (the wafer's token, the reference's top
two or three ids and logits, and the reference's logit for the wafer's token).

| File | Run | Setting |
|---|---|---|
| `result-oracle-chunk-wafer4lkvmcf-sunny.json` | `sunny_morning` on an earlier build of the same program whose 37 tokens equal rc2's bit for bit | chunks of 32 |
| `result-oracle-session-rc2.json` | the 5-turn conversation of `session-rc2-hw-001` | 256 / 14 |
| `result-oracle-session-rc1.json` | the same conversation on rc1 | 512 / 24 |
| `result-oracle-long-rc2.json` | the 16K-token conversation of `session-rc2-hw-001`, to the model's EOS | 256 / 14 |
| `result-oracle-accept-rc2.json` | the acceptance conversation of `svc-accept-rc2-hw-002` | 256 / 14 |
| `result-oracle-rc1-long.json` | `hwafer4l-rc1-long-hw-001`, all 2,419 generated positions | 512 / 24 |
| `result-oracle-rc1-long-c256.json` | the same, with a second reference setting and 26 positions also computed one at a time | 256 / 24 |

The records keep the paths of the runs as they were made, for example `/projects/AgenticCSL/...`: those are the
authors' own ALCF project directories. Nothing in the code depends on them; your own runs use your directories
([running on ALCF, section 1](../docs/running-on-alcf.md#1-set-up-once)).

## What was changed for publication

The records are as the runs wrote them, except: paths into a home directory are replaced by `~` (the gate files'
`run` and prefix-cache fields, one line of `qwen38-start.txt`); the server logs (`server-log.txt`, written as
`run.log` and `server.log`) leave out the clients' `/health` polls and the SDK's two cluster-connection notices
(one of them names an internal address). Left out: the acceptance run's first
conversation record and its input files, because the 13K-token document used as its prompt is an internal design
note (its gate result is here, and the transcript shows the document's first lines).
