# Running Inkling 2 Mini on ALCF

For researchers with access to the CS-3 cluster of the Argonne Leadership Computing Facility (ALCF). You build your own copy in a directory of yours; nothing depends on
another project's files. Commands run on the user node `cer-usn-01`, from the repository root.

This release holds 1,024 positions per conversation ([README](../README.md#known-limits)).

## 1. Set up once

**a. The code and the weights.**

```sh
P=/projects/<your-project>/csl-llm          # a directory of yours
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128     # the user node reaches GitHub and PyPI only through this proxy
mkdir -p $P && cd $P && git clone https://github.com/lingzhi227/CSL-LLM-SDK && cd CSL-LLM-SDK
```

Git asks for your GitHub user name and a personal access token while the repository is private.

The weights are Hugging Face `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, Apache 2.0 (with Thinking Machines' acceptable use
policy, linked from the model card). This release needs 19.6 GB of the 20.2 GB: everything but the draft model `mtp.safetensors`. On a machine with direct internet access,
either of

```sh
bash models/inkling2_mini/tools/fetch.sh inkling-2-mini            # curl, with sizes and checksums; ends with ALLDONE
huggingface-cli download thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --exclude mtp.safetensors --local-dir inkling-2-mini
```

and copy the directory to `$P/inkling-2-mini`.

**b. The SDK client environment**, as [ALCF's documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes for the CSL SDK (through ALCF's proxy):

```sh
/usr/bin/python3.11 -m venv $P/venv-sdk
$P/venv-sdk/bin/pip install --upgrade pip
$P/venv-sdk/bin/pip install cerebras_appliance==2.10.0
$P/venv-sdk/bin/pip install cerebras_sdk==2.10.0 jinja2
```

**c. The weights in the wafer's layout.** One directory per region, memory-mapped by the host when it loads the wafer:

```sh
$P/venv-sdk/bin/python -m models.inkling2_mini.tools.convert $P/inkling-2-mini $P/inkling-packed --jobs 4      # about 5 minutes, 19 GB
```

**d. Generate and compile the program.**

```sh
sh models/inkling2_mini/tools/build.sh                                                                  # seconds; ends with "as recorded" twice
nohup $P/venv-sdk/bin/python framework/tools/compile.py models/inkling2_mini > compile.log 2>&1 &       # about 16 minutes on the cluster, no CS-3
tail -1 compile.log                                                                                     # "ARTIFACT .../artifacts/inkling2_mini/cs_<hash>.tar.gz"
```

`build.sh` writes the layout (755 x 1,170 PEs) and its plan to `hw/inkling2_mini`; the generator checks that the hand-off ways between the regions do not meet and that each
has a free colour on every PE it crosses. Then it compares the program with the one that was measured (`models/inkling2_mini/program.json`). `sh models/inkling2_mini/tools/build.sh --link`
also links one PE of every program class (cslc of SDK 2.10.1 on the `PATH` or in `~/cerebras/sdk/2.10.1`; minutes): every program fits, the least stack room is 1,472 bytes.

**e. Settings**, in a file `serve.env` in the repository root:

```sh
INKLING_MODEL=/projects/<your-project>/csl-llm/inkling-2-mini
INKLING_PACKED=/projects/<your-project>/csl-llm/inkling-packed
INKLING_ARTIFACT=/projects/<your-project>/csl-llm/CSL-LLM-SDK/artifacts/inkling2_mini/cs_<hash>.tar.gz
INKLING_POSITIONS=1000
INKLING_PYTHON=/projects/<your-project>/csl-llm/venv-sdk/bin/python
```

Optional: `INKLING_WAFER` (the directory with the program's `plan.json`, default `hw/inkling2_mini`), `INKLING_STATE` (log, key, pid; default `~/.inkling`), `INKLING_PORT`.
`INKLING_POSITIONS` is what a conversation may use of the 1,024 positions; 1,000 is the value the service was run with.

## 2. Start, chat, stop

```sh
models/inkling2_mini/serve/bin/inkling start      # takes a CS-3 through the cluster's queue, loads, serves; returns at once
models/inkling2_mini/serve/bin/inkling status     # loading (with the step), ready; its cluster jobs; the last log lines
models/inkling2_mini/serve/bin/inkling chat       # the terminal client (framework/serve/client.py)
models/inkling2_mini/serve/bin/inkling stop       # releases the CS-3 and waits until the job has ended
```

After the queue, loading takes about 24 minutes: the program (about 20 minutes: 17,583 PE images), then the regions' weights (about 3.5 minutes) and the vocabulary. The
server releases the CS-3 after 30 minutes without use (`--idle-release SECONDS`), at `--max-hold SECONDS` if you set it, on `stop` and on an error. `--record FILE` appends
the token ids of every request to a file that `tests/gate.py` can judge.

To try the clients and the API without a CS-3: `models/inkling2_mini/serve/bin/inkling start --stub $PWD/models/inkling2_mini/tests/texts` (it replays the five recorded answers).

## 3. From your laptop

The server listens on `127.0.0.1` of the user node and needs its API key (`models/inkling2_mini/serve/bin/inkling key`; `port` prints the port).

```sh
ssh -t -L PORT:127.0.0.1:PORT USER@cerebras.alcf.anl.gov ssh -N -L PORT:127.0.0.1:PORT cer-usn-01        # or framework/serve/cs3-tunnel PORT USER
python3 framework/serve/client.py --url http://127.0.0.1:PORT --key-file KEYFILE                          # one file, standard library only
```

`models/inkling2_mini/serve/bin/inkling-mac start | status | chat | stop` does all of it from a Mac with an open SSH ControlMaster to ALCF. It needs a small session helper
of your own (`ALCF_SESSION`, default `~/bin/alcf-session.sh`) as [Qwen3.8's guide, section 5](../../qwen38/docs/running-on-alcf.md#5-from-a-mac-three-commands) describes,
and `INKLING_HOME`, the repository's directory on ALCF.

## 4. The API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `POST /v1/conversation/reset`. Any OpenAI client works with base URL `http://127.0.0.1:PORT/v1`; the model's
name is `inkling-2-mini`.

* `messages` (text), `tools` (function calls), `max_tokens` or `max_completion_tokens`, `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a
  number from 0 to 0.99, as the chat template writes it; without it the template's default), `stream`, `stream_options.include_usage`.
* The reasoning comes in the field `reasoning` of the message or delta, the answer in `content`. Images are refused (text only).
* Decoding is greedy. Sampling parameters are accepted and ignored.
* Extensions on the last chunk and on plain completions: `timings` (wafer clock: `prefill_s`, `decode_s`, `decode_tok_s`; `cached_tokens`) and `context` (`used`, `max`, `left`).
* A prompt longer than `INKLING_POSITIONS` is refused (`context_length_exceeded`); an answer that reaches it ends with finish reason `context`.

**The resident conversation.** A request carries the whole conversation; the wafer keeps what it has read and only the new part is fed. The chat format drops the model's
reasoning from the history, so the wafer remembers the position before each answer, goes back to it, and reads the final answer and the new message. A different conversation
starts at position 0 without a reload. Requests run one after the other.

## 5. Reproduce the measured run

The run `model-hw-002` (its records are in [`evidence/`](../evidence/README.md)), with your own artifact, on the user node:

```sh
$P/venv-sdk/bin/python models/inkling2_mini/tests/run_model.py --dir hw/inkling2_mini --packed $P/inkling-packed --model $P/inkling-2-mini \
    --texts models/inkling2_mini/tests/texts --new 400 --guesses 0,7 --out tokens.json --mode hw --artifact $P/CSL-LLM-SDK/artifacts/inkling2_mini/cs_<hash>.tar.gz
cmp tokens.json models/inkling2_mini/evidence/model-hw-002/tokens.json && echo "the same tokens"
```

About 25 minutes after the queue (load, then a few seconds for the ten answers). The speeds are in `tokens.speeds.json`. To run it as a job from your own machine instead,
with a watchdog and an artifact cache, see `framework/tools/alcf_job.py` (`submit --layout hw/inkling2_mini/layout.csl --channels 16 --compile-mem 64`).

The gate needs torch and the weights on any machine (`--chunk` limits the positions read at once):

```sh
python models/inkling2_mini/tests/gate.py $P/inkling-2-mini tokens.json --out gate.json            # minutes on a CPU: the service's 482 tokens took 76 s on 6 cores
```
