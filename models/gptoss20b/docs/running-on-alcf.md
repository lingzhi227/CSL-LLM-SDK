# Running GPT-OSS-20B on ALCF

For researchers with access to the CS-3 cluster of the Argonne Leadership Computing Facility (ALCF). You build your own copy in a directory of yours; nothing depends on
another project's files. Commands run on the user node `cer-usn-01`, from the repository root.

## 1. Set up once

**a. The code and the weights.**

```sh
P=/projects/<your-project>/csl-llm          # a directory of yours
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128     # the user node reaches GitHub and PyPI only through this proxy. For downloads only: step c unsets it
mkdir -p $P && cd $P && git clone https://github.com/lingzhi227/CSL-LLM-SDK && cd CSL-LLM-SDK
```

Git asks for your GitHub user name and a personal access token while the repository is private.

The weights are Hugging Face `openai/gpt-oss-20b` at revision `6cee5e81ee83917806bbde320786a8fb61efebee`, about 14 GB, unchanged. Download them on
a machine with direct internet access and copy the directory to `$P/gpt-oss-20b` (the command is huggingface_hub 0.x's).

```sh
huggingface-cli download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee --exclude "original/*" "metal/*" --local-dir gpt-oss-20b
```

**b. The SDK client environment**, as [ALCF's documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes for the CSL SDK (through ALCF's proxy):

```sh
/usr/bin/python3.11 -m venv $P/venv-sdk
$P/venv-sdk/bin/pip install --upgrade pip
$P/venv-sdk/bin/pip install cerebras_appliance==2.10.0
$P/venv-sdk/bin/pip install cerebras_sdk==2.10.0 jinja2
```

**c. Generate and compile the program.**

```sh
unset HTTPS_PROXY https_proxy                                                                        # the downloads are done: a program that opens the CS-3 must not go through the web proxy
sh models/gptoss20b/tools/build.sh                                                                   # a minute; ends with "as recorded" twice
nohup $P/venv-sdk/bin/python framework/tools/compile.py models/gptoss20b > compile.log 2>&1 &         # about 25 minutes on the cluster, no CS-3
tail -1 compile.log                                                                                  # "ARTIFACT .../artifacts/gptoss20b/cs_<hash>.tar.gz"
```

`build.sh` writes the layout (722 x 1,164 PEs) and its plan to `hw/gptoss20b`, checks every hand-off route, and compares the program with the one that was measured
(`models/gptoss20b/program.json`).

**d. Settings**, in a file `serve.env` in the repository root:

```sh
GPTOSS_MODEL=/projects/<your-project>/csl-llm/gpt-oss-20b
GPTOSS_ARTIFACT=/projects/<your-project>/csl-llm/CSL-LLM-SDK/artifacts/gptoss20b/cs_<hash>.tar.gz
GPTOSS_PYTHON=/projects/<your-project>/csl-llm/venv-sdk/bin/python
```

## 2. Start, chat, stop

```sh
bin/csl-llm gptoss20b start      # takes a CS-3 through the cluster's queue, loads, serves; returns at once
bin/csl-llm gptoss20b status     # loading (with the step), ready; its cluster job; the last log lines
bin/csl-llm gptoss20b chat       # /new, /effort low|medium|high, /system TEXT, /max N, /quit
bin/csl-llm gptoss20b stop       # releases the CS-3 and waits until the job has ended
```

After the queue, loading takes about 13 minutes: the program (7 to 9 minutes), then the weights (about 4 minutes). The server releases the CS-3 after
30 minutes without use (`--idle-release SECONDS`), at `--max-hold SECONDS` if you set it, on `stop` and on an error.

**A load that stands still.** Look whether `https_proxy` is set in the shell that started the server: a load through the web proxy can hang (one did, 47 minutes without a line). `stop` it; if the program does not end
by itself, `csctl cancel job ID` with the job that `status` shows frees the CS-3, and `kill -9 PID` ends the program. Then `unset HTTPS_PROXY https_proxy` and `start` again.

To try the clients and the API without a CS-3: `bin/csl-llm gptoss20b start --stub $PWD/models/gptoss20b/experiments/E1-numerics/results/transcripts` (recorded replies).

After every reply a table shows the tokens in and out with the part of the input that was on the wafer already, the wafer's own times and speeds (its cycle counter at 749 MHz),
the round trip, and the context left. The model's reasoning is dimmed.

## 3. From your laptop

The server listens on `127.0.0.1` of the user node and needs its API key (`bin/csl-llm gptoss20b key`; `port` prints the port).

```sh
ssh -t -L PORT:127.0.0.1:PORT USER@cerebras.alcf.anl.gov ssh -N -L PORT:127.0.0.1:PORT cer-usn-01        # or framework/serve/cs3-tunnel PORT USER
python3 framework/serve/client.py --url http://127.0.0.1:PORT --key-file KEYFILE                          # one file, standard library only
```

`models/gptoss20b/serve/bin/gptoss-mac start | status | chat | stop` does all of it from a Mac with an open SSH ControlMaster to ALCF. It needs a small session helper of your
own (`ALCF_SESSION`, default `~/bin/alcf-session.sh`) as [Qwen3.8's guide, section 5](../../qwen38/docs/running-on-alcf.md#5-from-a-mac-three-commands) describes, and
`GPTOSS_HOME`, the repository's directory on ALCF.

## 4. The API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `POST /v1/conversation/reset`. Any OpenAI client works with base URL `http://127.0.0.1:PORT/v1`.

* `messages` (text), `tools` (function calls), `max_tokens` or `max_completion_tokens`, `reasoning_effort` (`low`, `medium`, `high`), `stream`, `stream_options.include_usage`.
* The reasoning comes in the field `reasoning` of the message or delta, the answer in `content`.
* Decoding is greedy. Sampling parameters are accepted and ignored; every response says `"sampling": "greedy"` and lists them in `ignored_params`.
* Extensions on the last chunk and on plain completions: `timings` (wafer clock: `prefill_s`, `decode_s`, `decode_tok_s`; `cached_tokens`) and `context` (`used`, `max`, `left`).
* A client that leaves during a stream ends the reply at the next token.

**The resident conversation.** A request carries the whole conversation; the wafer keeps what it has read and only the new part is fed. The chat format drops the model's reasoning from
the history, so the wafer remembers the position before each answer, goes back to it, and reads the final answer and the new message. A different conversation starts at position 0
without a reload. Requests run one after the other.
