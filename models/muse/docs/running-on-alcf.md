# Running Muse Glimmer 30B on ALCF

For researchers with access to the CS-3 cluster of the Argonne Leadership Computing Facility (ALCF). You build your own copy in a directory of yours; nothing depends on
another project's files. Text only, greedy decoding, 131,072 positions. Commands run on the user node `cer-usn-01`, from the repository root.

## 1. Set up once

**a. The code.**

```sh
P=/projects/<your-project>/csl-llm          # a directory of yours
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128     # the user node reaches GitHub and PyPI only through this proxy. For downloads only: step e unsets it
mkdir -p $P && cd $P && git clone https://github.com/lingzhi227/CSL-LLM-SDK && cd CSL-LLM-SDK
```

**b. The weights**, from Hugging Face, unchanged (Apache 2.0, the licence of `meta-models/Muse-Glimmer-30B`). Download them on a machine with direct internet access and copy them to `$P/muse`
(the commands are huggingface_hub 0.x's). The programs expect the two GGUF files under the short names below.

| Repository | Revision | Files | Size |
|---|---|---|---|
| `meta-models/Muse-Glimmer-30B-GGUF` | `b44f1072cf75e918a1b82a3a17b45c4389b076e7` | `Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf` (the model: Q4_K, Q5_K and Q6_K, "K-Quant Dynamic") | 19,653,960,832 bytes |
| | | `dflash-Muse-Glimmer-30B-Q4_K_M.gguf` (the DFlash drafter) | 1,631,208,128 bytes |
| `meta-models/Muse-Glimmer-30B` | `1297fd7dfeac4598948a5d15886968435c81c2b7` | `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`, `config.json`, `README.md`, `LICENSE` (no weights) | 28 MB |

```sh
huggingface-cli download meta-models/Muse-Glimmer-30B-GGUF Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf dflash-Muse-Glimmer-30B-Q4_K_M.gguf \
  --revision b44f1072cf75e918a1b82a3a17b45c4389b076e7 --local-dir muse/gguf
mv muse/gguf/Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf muse/gguf/KQuant-Dynamic-Q4_K_XL.gguf
mv muse/gguf/dflash-Muse-Glimmer-30B-Q4_K_M.gguf muse/gguf/dflash-Q4_K_M.gguf
huggingface-cli download meta-models/Muse-Glimmer-30B tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json config.json README.md LICENSE \
  --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --local-dir muse/model
```

sha256 of the two GGUF files: `ac7023d6a4c704eb9af54ab53e476a66b7f5b6c0ef2fc4a8dde5253c291a6c38` (model), `b2e808bf656086fe86bd0d0bd990f01d33e377537a07c02d45371517c8b264ef` (drafter).
The service needs only `muse/model` (tokenizer and chat template; other versions of the template are refused). The BF16 weights of the same repository (59.6 GB) serve only the
checks of `ref/` against the official code.

**c. The SDK client environment**, as [ALCF's documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes for the CSL SDK (through ALCF's proxy). The service
needs no transformers and no jinja2: tokenizer and chat format are plain Python (`framework/serve/bpe.py`, `models/muse/serve/chat.py`).

```sh
/usr/bin/python3.11 -m venv $P/venv-sdk
$P/venv-sdk/bin/pip install --upgrade pip
$P/venv-sdk/bin/pip install cerebras_appliance==2.10.0
$P/venv-sdk/bin/pip install cerebras_sdk==2.10.0
```

**d. The weights in the wafer's layout** (numpy; on the user node with the environment above).

```sh
$P/venv-sdk/bin/python models/muse/tools/pack_wafer.py --gguf $P/muse/gguf/KQuant-Dynamic-Q4_K_XL.gguf --out $P/muse/data --procs 6
$P/venv-sdk/bin/python models/muse/tools/pack_draft.py --gguf $P/muse/gguf --out $P/muse/data --procs 6
```

`pack_wafer.py` took 10 to 14 minutes with 6 processes on the user node (measured, two packings) and writes 22.3 GB: `r0.npy` .. `r4.npy` (the cells of the five regions),
`emb.npy`, `meta.npz`. `pack_draft.py` writes `draft.npy` and `draft.npz`, 2.8 GB, in a few minutes. Both read the GGUF by memory map: the page cache holds up to 20 GB of it; their own
memory was not recorded. 25.1 GB of disk in all.

**e. Generate and compile the program.**

```sh
unset HTTPS_PROXY https_proxy                                                                     # the downloads are done: a program that opens the CS-3 must not go through the web proxy
sh models/muse/tools/build.sh                                                                     # 2 to 3 minutes; ends with "as recorded" twice
nohup $P/venv-sdk/bin/python framework/tools/compile.py models/muse > compile.log 2>&1 &          # about 27 minutes on the cluster, no CS-3
tail -1 compile.log                                                                               # "ARTIFACT .../artifacts/muse/cs_<hash>.tar.gz"
```

`build.sh` writes the layout (755 x 1,170 PEs) and its plan to `hw/muse`, checks the drafter's routes and every router of the layout, and compares the program with the one that
was measured (`models/muse/program.json`). `sh models/muse/tools/build.sh --link` also links one PE of every program class (needs `cslc` of SDK 2.10.1, a few minutes).

**f. Settings**, in a file `serve.env` in the repository root:

```sh
MUSE_MODEL=/projects/<your-project>/csl-llm/muse/model
MUSE_DATA=/projects/<your-project>/csl-llm/muse/data
MUSE_ARTIFACT=/projects/<your-project>/csl-llm/CSL-LLM-SDK/artifacts/muse/cs_<hash>.tar.gz
MUSE_PYTHON=/projects/<your-project>/csl-llm/venv-sdk/bin/python
```

`MUSE_WAFER` (default `hw/muse`) is the directory with the program's `plan.json`; `MUSE_STATE` (default `~/.muse`) holds log, key and pid; `MUSE_PORT` the port.
The fill plan of the KV pools, `models/muse/plan/fill.json`, is run-time data that the host gives the program at load; `host/pool.py` refuses one that does not fit what the
program was compiled for.

## 2. Start, chat, stop

```sh
models/muse/serve/bin/muse start      # takes a CS-3 through the cluster's queue, loads, serves; returns at once
models/muse/serve/bin/muse status     # loading (with the step) or ready; its cluster job; the last log lines
models/muse/serve/bin/muse chat       # /new, /effort low|medium|high|xhigh, /system TEXT, /max N, /quit
models/muse/serve/bin/muse stop       # releases the CS-3 and waits until the job has ended
```

After the queue, loading takes 14 to 20 minutes: the program (9.5 minutes in wafer-hw-010), then the weights (4 to 10 minutes, depending on how busy the user node is). The server releases the CS-3 after 30 minutes without
use (`--idle-release SECONDS`), at `--max-hold SECONDS` if you set it, on `stop` and on an error. If the program has the drafter, the service uses it; `muse start --draft 0:0`
leaves it aside (guesses from a lookup in the conversation alone). The answers are the same.

**A load that stands still.** Look whether `https_proxy` is set in the shell that started the server: a load through the web proxy can hang (one did, 47 minutes without a line). `stop` it; if the program does not end
by itself, `csctl cancel job ID` with the job that `status` shows frees the CS-3, and `kill -9 PID` ends the program. Then `unset HTTPS_PROXY https_proxy` and `start` again.

**Without a CS-3:** `muse start --fake` serves invented answers at the wafer's pace (`serve/fake.py`), to try the API and clients. `muse start --fake 10`: ten times faster.
`CALL [{"name": "f", "arguments": {"a": 1}}]` at the end of a message makes it call a tool, `COUNT 500` gives a long answer.

**A quiet node.** The host fetches the tokens from a log of 1,024 entries on the wafer: 1.2 s at 870 tokens per second, 0.33 s at the fastest answers (3,100). On a node where other heavy jobs of the same user run, a
process may stand still long enough to miss entries; a reply whose tokens were lost is repeated from the position before it, after four tries it is an error of that request.
Simulations and golden runs belong on another node while the service runs.

## 3. From your laptop

The server listens on `127.0.0.1` of the user node and needs its API key (`muse key`; `muse port` prints the port).

```sh
ssh -t -L PORT:127.0.0.1:PORT USER@cerebras.alcf.anl.gov ssh -N -L PORT:127.0.0.1:PORT cer-usn-01        # or framework/serve/cs3-tunnel PORT USER
python3 models/muse/serve/client.py --url http://127.0.0.1:PORT --key-file KEYFILE                        # one file, standard library only
```

`models/muse/serve/bin/muse-mac start | status | chat | stop | tunnel` does all of it from a Mac with an open SSH ControlMaster to ALCF. It needs a small session helper of your
own (`ALCF_SESSION`, default `~/bin/alcf-session.sh`) as [Qwen3.8's guide, section 5](../../qwen38/docs/running-on-alcf.md#5-from-a-mac-three-commands) describes, and
`MUSE_HOME`, the repository's directory on ALCF.

## 4. The API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `POST /v1/conversation/reset`, on `127.0.0.1` of the user node, with the API key. Any OpenAI client works with base
URL `http://127.0.0.1:PORT/v1`.

* `messages` with text, tool calls and tool results; an image is an error. `tools`, `tool_choice` (`auto`, `none`; a call cannot be enforced), `max_tokens` or `max_completion_tokens`
  (default 16,384, reasoning included), `stop` (ends the answer, not the reasoning), `stream`, `stream_options.include_usage`.
* `reasoning_effort`: `low`, `medium`, `high`, `xhigh`; without it `high`, as in the official template. A system prompt that says "Reasoning strength: low" wins.
* `response_format` of type `json_schema` is written into the prompt as the official template does; nothing enforces it.
* `chat_template_kwargs`: `current_date`, `knowledge_cutoff`, `tool_namespace_descriptions`. Without a system message the official template writes today's date into the prompt.
* Decoding is greedy. Sampling parameters are accepted and ignored; every response says `"sampling": "greedy"` and lists them in `ignored_params`.
* The reasoning comes in `reasoning` of the message or delta, the answer in `content`.
* Extensions on the last chunk and on plain completions: `timings` (wafer clock) and `context` (`used`, `max`, `left`).
* Requests run one after the other. A client that leaves ends its turn at the next token; while a long prompt is read, at the end of the part of 4,096 tokens.

**The conversation on the wafer.** A request carries the whole conversation; what the wafer already holds is not read again. The official template keeps the reasoning of all
replies if the messages contain it (`reasoning` or `reasoning_content`), so a client that sends it back goes on exactly where the wafer is: `muse chat` does. Most clients drop it.
For them the wafer remembers the position before each answer, goes back to it, and reads the answer without the reasoning and the new message. A change further back, or another
conversation, is read from the start.

**Control tokens in messages** (`<|eot|>`, `<|start|>` ...) are plain text here. The official tokenizer makes control tokens of them.

**Measured** (serve-hw-004, 2026-12-22, 48 replies of at least 24 tokens): 1,258 to 3,098 tokens per second, median 1,814; prompts are read at about 3,900 tokens per second; a request takes 0.03 to
0.26 s longer than the wafer's own time, median 0.05 s; no reply was lost.

## 5. Checks

| Where | Command | Shows |
|---|---|---|
| anywhere with python3 | `python3 models/muse/tests/check_draft_routes.py` | the drafter's layout text against its plan, every stream followed |
| anywhere with numpy | `python models/muse/tests/check_twin.py`, `check_pack.py`, `check_chain.py`, `check_draft.py`, `check_range.py` | the numpy twins against simple versions and float64; the pool at 131,072 positions |
| anywhere with numpy | `python3 models/muse/gen/wafer.py --out hw/muse-plain`, then `python models/muse/tests/check_engine.py --model $P/muse/model` | `host/engine.py` and the session on an emulated wafer: long prompts, cancelling, going back |
| Linux with numpy | `python models/muse/tests/check_service.py --model $P/muse/model` | the whole service on the emulated wafer, 86 checks |
| torch, transformers 5.6.2 | `python -m models.muse.tests.check_official`, `python -m models.muse.tests.check_pool_official`, `python models/muse/tests/check_chat.py --model $P/muse/model` | golden and the pool's twin against the official code; the chat format against the official template and tokenizer |
| a machine with `tokenizers` | `python framework/tests/check_bpe.py --tokenizer $P/muse/model/tokenizer.json` | the tokenizer against the official one |
| the SDK's simulator | `sh models/muse/tools/sim_build.sh ...` and the `tests/test_*.py` named in their docstrings | the PE programs against their twins, bit for bit |
| CS-3 | `tests/run_wafer.py` (below) | the 60 runs of wafer-hw-010 |
| CS-3 | `tests/accept_on_cs3.py` (below) | the service from start to stop: golden's prompts through the API, three conversations, `check_service.py` against the running server |

**The whole model on the CS-3**, the runs of wafer-hw-010 (about 16 minutes of loading after the queue, then 6 minutes):

```sh
nohup $P/venv-sdk/bin/python models/muse/tests/run_wafer.py --artifact $ART --dir hw/muse --data $P/muse/data --prompts models/muse/evidence/wafer-hw-010/prompts.json \
  --draft 6:1032 --leads 40000 --sweep-below 200000 --out out.json > run.log 2>&1 &
python3 models/muse/tests/compare_out.py out.json models/muse/evidence/wafer-hw-010/out.json        # tokens and logit bits against the recorded run
```

`run.log` ends with `DONE 60 runs;  48 compared with an earlier run of the same text, 0 wrong`; every short text and document reports `"golden"` equal to its number of new tokens.

**The service on the CS-3** is checked against golden's transcripts of eight prompts, which are in `models/muse/evidence/golden` (to make them again:
`python -m models.muse.ref.make_transcripts run GGUF prompts.json DIR --new 512`, numpy on a CPU, hours, with the prompts of `ref/make_transcripts.py prompts`):

```sh
nohup $P/venv-sdk/bin/python models/muse/tests/accept_on_cs3.py --model $P/muse/model --data $P/muse/data --artifact $ART --transcripts models/muse/evidence/golden --out accept > accept.log 2>&1 &
python models/muse/tests/gate.py accept/runs.json --gguf $P/muse/gguf/KQuant-Dynamic-Q4_K_XL.gguf --prompts accept/prompts.json --out gate.json     # golden judges every reply (CPU, hours)
```
