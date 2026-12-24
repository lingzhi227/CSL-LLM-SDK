# Running DeepSeek-V2-Lite-Chat on ALCF

For researchers with access to the CS-3 cluster of the Argonne Leadership Computing Facility (ALCF). You build your own copy in a directory of yours; nothing depends on
another project's files. Commands run on the user node `cer-usn-01`, from the repository root.

## 1. Set up once

**a. The code and the weights.**

```sh
P=/projects/<your-project>/csl-llm          # a directory of yours
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128     # the user node reaches GitHub and PyPI only through this proxy. For downloads only: step e unsets it
mkdir -p $P && cd $P && git clone https://github.com/lingzhi227/CSL-LLM-SDK && cd CSL-LLM-SDK
```

Git asks for your GitHub user name and a personal access token while the repository is private.

The weights are Hugging Face `deepseek-ai/DeepSeek-V2-Lite-Chat` at revision `85864749cd611b4353ce1decdb286193298f64c7`: four safetensors files of 31.4 GB in all (BF16),
with the tokenizer and the configuration. They are under the DeepSeek License Agreement; read it before you download. Download them on a machine with direct internet access and
copy the directory to `$P/DeepSeek-V2-Lite-Chat` (the command is huggingface_hub 0.x's).

```sh
huggingface-cli download deepseek-ai/DeepSeek-V2-Lite-Chat --revision 85864749cd611b4353ce1decdb286193298f64c7 --local-dir DeepSeek-V2-Lite-Chat
```

Their SHA-256 sums, if you want to check the copy:

```
a314b79a30810b1038f9db08345178e16fb5742aa266c4a3dc05054c59800082  model-00001-of-000004.safetensors
b0bd088feada0af954614da3a5b179c4d4d5d8bb2482ec83194d101f3fe91796  model-00002-of-000004.safetensors
d31b192e488f0b3a04e007d842c3c9ba5783d944cb1cc27402fe8b8bb837c490  model-00003-of-000004.safetensors
304499be0ea06bf8a3937d7a3cc515bc3738dbd288bdd0bbc1b2d3560fce4930  model-00004-of-000004.safetensors
41f3bf64213da8c012d8bd0871a58a1fdf70463e8f08f110ddbb1082f529f669  tokenizer.json
f346286b0f1c8b044252fd54cb4fa78b9fab6472a6e8bebb9edfe03d414ea03d  config.json
```

**b. The SDK client environment**, as [ALCF's documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes for the CSL SDK (through ALCF's proxy). It is the same
environment as GPT-OSS's; if you have that one, use it.

```sh
/usr/bin/python3.11 -m venv $P/venv-sdk
$P/venv-sdk/bin/pip install --upgrade pip
$P/venv-sdk/bin/pip install cerebras_appliance==2.10.0
$P/venv-sdk/bin/pip install cerebras_sdk==2.10.0 jinja2
```

**c. Generate the program.**

```sh
sh models/deepseek_v2_lite/tools/build.sh             # under a minute; ends with "as recorded" twice
```

`build.sh` writes the layout (754 x 1,168 PEs) and its plan to `hw/deepseek_v2_lite`, checks every hand-off route (523,695), and compares the program with the one that was
measured (`models/deepseek_v2_lite/program.json`).

**d. Pack the weights** into the wafer's layout (numpy only, no CS-3):

```sh
$P/venv-sdk/bin/python models/deepseek_v2_lite/host/packed.py --dir hw/deepseek_v2_lite --model $P/DeepSeek-V2-Lite-Chat --out $P/deepseek-packed
```

This is where the experts become 8-bit (int8cb, `gen/pack.py`): every row of the gate and up matrices and every column of the down matrix gets one scale, the largest magnitude
over its 2,048 inputs divided by 127; every block of 5 of those inputs (one cell's share) gets a power of two 2^-k on top, the smallest that keeps the block's codes within 127
(k = 0 .. 15); every weight becomes the integer nearest to weight / (scale 2^-k). The attention matrices are folded with each other in f32 and stored in f16; embedding, head
and router are stored in f16. The result is 21 GB in four regions. One region took 91 to 104 s and up to 19.6 GB of memory (the mapped checkpoint included) on the user node
`cer-usn-02` (64 cores, shared), so expect 6 to 7 minutes; `--regions 0`, `--regions 1` and so on pack the regions in separate processes. The program refuses weights packed for another layout (`key.json`).

**e. Compile** on the cluster (no CS-3):

```sh
unset HTTPS_PROXY https_proxy                                                                            # the downloads are done: a program that opens the CS-3 must not go through the web proxy
nohup $P/venv-sdk/bin/python framework/tools/compile.py models/deepseek_v2_lite > compile.log 2>&1 &      # about 14 minutes
tail -1 compile.log                                                                                      # "ARTIFACT .../artifacts/deepseek_v2_lite/cs_<hash>.tar.gz"
```

**f. Settings**, in a file `serve.env` in the repository root:

```sh
DEEPSEEK_MODEL=/projects/<your-project>/csl-llm/DeepSeek-V2-Lite-Chat          # only tokenizer.json and tokenizer_config.json are read
DEEPSEEK_PACKED=/projects/<your-project>/csl-llm/deepseek-packed
DEEPSEEK_ARTIFACT=/projects/<your-project>/csl-llm/CSL-LLM-SDK/artifacts/deepseek_v2_lite/cs_<hash>.tar.gz
DEEPSEEK_PYTHON=/projects/<your-project>/csl-llm/venv-sdk/bin/python
```

Optional: `DEEPSEEK_WAFER` (the directory of `plan.json`, default `hw/deepseek_v2_lite`), `DEEPSEEK_STATE` (log, key, pid; default `~/.deepseek`), `DEEPSEEK_PORT`.

## 2. Start, chat, stop

```sh
bin/csl-llm deepseek_v2_lite start      # takes a CS-3 through the cluster's queue, loads, serves; returns at once
bin/csl-llm deepseek_v2_lite status     # loading (with the step), ready; its cluster job; the last log lines
bin/csl-llm deepseek_v2_lite chat       # /new, /system TEXT, /max N, /quit
bin/csl-llm deepseek_v2_lite stop       # releases the CS-3 and waits until the job has ended
```

`bin/csl-llm deepseek_v2_lite` runs the model's launcher, `models/deepseek_v2_lite/serve/bin/deepseek`, which takes the same commands. After the queue, loading takes about
12 minutes: the program (about 8), then the weights (about 4). The server releases the CS-3 after 30 minutes without use (`--idle-release SECONDS`), at `--max-hold SECONDS`
if you set it, on `stop` and on an error.

**A load that stands still.** Look whether `https_proxy` is set in the shell that started the server: a load through the web proxy can hang (one did, 47 minutes without a line). `stop` it; if the program does not end
by itself, `csctl cancel job ID` with the job that `status` shows frees the CS-3, and `kill -9 PID` ends the program. Then `unset HTTPS_PROXY https_proxy` and `start` again.

To try the clients and the API without a CS-3: `start --stub DIR`, where DIR holds `*.json` files with a list `generated` of token ids (recorded replies, for example the
transcripts of `experiments/E1-numerics/make_transcripts.py`).

After every reply a table shows the tokens in and out with the part of the input that was on the wafer already, the wafer's own times and speeds (its cycle counter at 749 MHz),
the round trip, and the context left.

## 3. From your laptop

The server listens on `127.0.0.1` of the user node and needs its API key (`deepseek key`; `port` prints the port).

```sh
ssh -t -L PORT:127.0.0.1:PORT USER@cerebras.alcf.anl.gov ssh -N -L PORT:127.0.0.1:PORT cer-usn-01        # or framework/serve/cs3-tunnel PORT USER
python3 framework/serve/client.py --url http://127.0.0.1:PORT --key-file KEYFILE                          # one file, standard library only
```

`models/deepseek_v2_lite/serve/bin/deepseek-mac start | status | chat | tunnel | stop` does all of it from a Mac with an open SSH ControlMaster to ALCF. It needs a small session
helper of your own (`ALCF_SESSION`, default `~/bin/alcf-session.sh`) as [Qwen3.8's guide, section 5](../../qwen38/docs/running-on-alcf.md#5-from-a-mac-three-commands) describes,
and `DEEPSEEK_HOME`, the repository's directory on ALCF.

## 4. The API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `POST /v1/conversation/reset`. Any OpenAI client works with base URL `http://127.0.0.1:PORT/v1`.

* `messages` (text; roles `system`, `user`, `assistant`), `max_tokens` or `max_completion_tokens`, `stream`, `stream_options.include_usage`.
* The model has no format for function calls: a request with `tools` or tool messages is refused (400). It has no reasoning channel either.
* Decoding is greedy. Sampling parameters are accepted and ignored; every response says `"sampling": "greedy"` and lists them in `ignored_params`.
* Extensions on the last chunk and on plain completions: `timings` (wafer clock: `prefill_s`, `decode_s`, `decode_tok_s`; `cached_tokens`) and `context` (`used`, `max`, `left`).
* A client that leaves during a stream ends the reply at the next token.

**The resident conversation.** A request carries the whole conversation; the wafer keeps what it has read and only the new part is fed. The service remembers the token ids of its
replies and puts them back where a message has exactly their text, so the next prompt continues what is on the wafer. A reply that the client cut or changed is encoded anew; the
wafer goes back to the position before it and reads only that again. A different conversation starts at position 0 without a reload. Requests run one after the other.

## 5. Measure it yourself

Run them in a directory of their own: the SDK writes its job files into the working directory.

```sh
R=$P/CSL-LLM-SDK; A=$(ls $R/artifacts/deepseek_v2_lite/cs_*.tar.gz); E=$R/models/deepseek_v2_lite/evidence
mkdir -p $P/runs/tokens && cd $P/runs/tokens
```

**The recorded tokens** (`evidence/wafer-hw-006`, the program of `program.json`). The same ten prompts, read and decoded plainly and with guesses (about 15 minutes after the queue, the load included):

```sh
$P/venv-sdk/bin/python $R/models/deepseek_v2_lite/tests/run_wafer.py --dir $R/hw/deepseek_v2_lite --packed $P/deepseek-packed \
    --prompts $E/wafer-hw-006/tokens.json --new 700 --out tokens.json --mode hw --artifact $A > run.log 2>&1
python3 -c 'import json, sys; a, b = (json.load(open(f)) for f in sys.argv[1:]); print([k for k in b if (a[k]["plain"]["generated"], a[k]["guesses"]["generated"]) != (b[k]["plain"]["generated"], b[k]["guesses"]["generated"])] or "all tokens equal")' \
    tokens.json $E/wafer-hw-006/tokens.json
(cd $R && python3 -m framework.accept.check $P/runs/tokens/tokens.json --tokenizer $P/DeepSeek-V2-Lite-Chat/tokenizer.json --context 130000)
```

The wafer is deterministic: the tokens must be those of the record. The speeds vary by a few tokens per second.

**The service acceptance** of `service-hw-002` (about 15 minutes after the queue):

```sh
mkdir -p $P/runs/service && cd $P/runs/service
python3 $R/models/deepseek_v2_lite/tests/user_text.py --model $P/DeepSeek-V2-Lite-Chat --tokens $E/wafer-hw-006/tokens.json > user_32000.txt
$P/venv-sdk/bin/python $R/models/deepseek_v2_lite/tests/accept_on_cs3.py --model $P/DeepSeek-V2-Lite-Chat --packed $P/deepseek-packed --text user_32000.txt \
    --artifact $A --out accept > accept.log 2>&1                      # ends with "26 checks, 0 wrong"; the server is stopped whatever happens
```

**The gate**, on a machine with torch, the checkpoint and preferably a GPU (`--dev mps` on an Apple M4 took 73 minutes for the 130,000-token prompt and up to 8.2 GB of memory;
without `--dev` the CPU takes hours for the longest prompt). The recorded verdicts were taken on an NVIDIA A100 with the same reader (`ref/reader.py`, `--dev cuda`), through
`experiments/E1-numerics/topk.py` (one chain per weight format and token file), `judge.py` and `gate_file.py`:

```sh
python models/deepseek_v2_lite/tests/gate.py --model DeepSeek-V2-Lite-Chat --tokens tokens.json --dev mps --out gate.json                    # the checkpoint's weights
python models/deepseek_v2_lite/tests/gate.py --model DeepSeek-V2-Lite-Chat --tokens tokens.json --dev mps --quant int8cb --out gate-int8.json  # the wafer's 8-bit weights
python models/deepseek_v2_lite/tests/gate.py --model DeepSeek-V2-Lite-Chat --tokens accept/record.jsonl --dev mps --out gate-service.json
```

The recorded verdicts are in `models/deepseek_v2_lite/evidence/gate.json`.
