# Running Qwen4-35B-A3B on ALCF

For researchers with access to the CS-3 cluster of the Argonne Leadership Computing Facility (ALCF). You build your own copy in a directory of yours; nothing depends on
another project's files. Commands run on a user node (`cer-usn-01`, or `cer-usn-02` for the long CPU steps), from the repository root, unless another machine is named.

Disk: about 160 GB in all (checkpoint 114 GB, the experts' 4-bit codes 18 GB, packed weights 20 GB, the n-gram table 4.8 GB, the vocabulary 1.1 GB, the compiled program
0.5 GB). Setting up takes about three hours after the download, most of it the experts' codes.

## 1. Set up once

**a. The code and the weights.**

```sh
P=/projects/<your-project>/csl-llm          # a directory of yours
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128     # the user node reaches GitHub and PyPI only through this proxy. For downloads only: step e unsets it
mkdir -p $P && cd $P && git clone https://github.com/lingzhi227/CSL-LLM-SDK && cd CSL-LLM-SDK
```

The weights are the BF16 checkpoint, Hugging Face `Qwen/Qwen4-35B-A3B` at the commit whose id begins with `c06f0c19` (the model's history page gives the whole id), 33 files of
safetensors, 113.7 GB (Apache 2.0). Download it on a machine with direct internet access and copy the directory to `$P/qwen4-model` (the command is huggingface_hub 0.x's);
`docs/checkpoint.sha256` has the checksums of the weights and the tokenizer:

```sh
huggingface-cli download Qwen/Qwen4-35B-A3B --revision <the commit id> --local-dir qwen4-model
cd qwen4-model && sha256sum -c ../CSL-LLM-SDK/models/qwen4/docs/checkpoint.sha256          # 35 lines "OK": the 33 weight files and the tokenizer
```

**b. Two Python environments.** The service and the CS-3 runs need only the Cerebras SDK client and numpy, as [ALCF's documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/)
describes it for the CSL SDK; making the weights' codes needs torch (CPU) and `tokenizers`, and gcc with OpenMP (the C kernels of `ref/` are built on first use).

```sh
/usr/bin/python3.11 -m venv $P/venv-sdk
$P/venv-sdk/bin/pip install --upgrade pip
$P/venv-sdk/bin/pip install cerebras_appliance==2.10.0
$P/venv-sdk/bin/pip install cerebras_sdk==2.10.0
PY=$P/venv-sdk/bin/python

/usr/bin/python3.11 -m venv $P/venv-cpu
$P/venv-cpu/bin/pip install numpy tokenizers
$P/venv-cpu/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
CPU="nice $P/venv-cpu/bin/python"
```

**c. The weights in the wafer's formats** ([formats and what they cost](../README.md#number-formats-and-what-they-cost)). Run these on `cer-usn-02` in the background (`nohup ... &`):
the node is shared, so keep to the thread counts below. Times are those of the measured build.

```sh
M=$P/qwen4-model
$CPU models/qwen4/tools/make_calib.py --model $M --out $P/calib.json --n 48 TEXT_FILES..         # calibration text: 48 pieces of 1,024 tokens
$CPU models/qwen4/tools/quantize.py --model $M --calib $P/calib.json --out $P/qwen4-q4 --threads 12  # the experts' 4-bit codes: 1.6 hours, 18 GB
$CPU models/qwen4/tools/table.py --model $M --out $P/qwen4-table --threads 8                     # the n-gram table at 2 bits: 20 minutes, 4.8 GB (reads 41 GB)
$CPU models/qwen4/tools/pack_vocab.py --model $M --out $P/qwen4-vocab --processes 8 --embed-piece 16   # embedding and head: 1.1 GB
$CPU models/qwen4/tools/pack_wafer.py --model $M --q4 $P/qwen4-q4 --table $P/qwen4-table --out $P/qwen4-packed --procs 4   # 41 layers of 0.5 GB and pools.npz
```

The calibration text of the measured build was the development's own (texts that are not in this repository and are not evaluation texts); take a few texts of your own,
in English, Chinese and code, none of them a prompt you will judge. With another calibration text the experts' codes, and so the wafer's tokens, differ slightly from the
records in `evidence/`; the gate judges the wafer against the reference with your own codes (section 5). A tool whose output exists keeps it, so a stopped run can be started
again with the same command.

**d. Generate the program.**

```sh
PYTHON=$PY sh models/qwen4/tools/build.sh           # two minutes; ends with "as recorded" twice
```

`build.sh` writes the layout (755 x 1,170 PEs) and its plan to `hw/qwen4`, checks every wire (both ends, the routes the cells set at run time included), and compares the program
with the one in `models/qwen4/program.json`.

**e. Compile**, on the cluster, no CS-3:

```sh
unset HTTPS_PROXY https_proxy                                                # the downloads are done: a program that opens the CS-3 must not go through the web proxy
nohup $PY framework/tools/compile.py models/qwen4 > compile.log 2>&1 &       # 15 minutes, 96 GB requested
tail -1 compile.log                                                          # "ARTIFACT .../artifacts/qwen4/cs_<hash>.tar.gz"
```

**f. Settings**, in a file `serve.env` in the repository root:

```sh
QWEN4_MODEL=/projects/<your-project>/csl-llm/qwen4-model
QWEN4_PACKED=/projects/<your-project>/csl-llm/qwen4-packed
QWEN4_TABLE=/projects/<your-project>/csl-llm/qwen4-table
QWEN4_VOCAB=/projects/<your-project>/csl-llm/qwen4-vocab
QWEN4_ARTIFACT=/projects/<your-project>/csl-llm/CSL-LLM-SDK/artifacts/qwen4/cs_<hash>.tar.gz
QWEN4_PYTHON=/projects/<your-project>/csl-llm/venv-sdk/bin/python
```

Of the checkpoint the service reads only the tokenizer (`tokenizer-compat/tokenizer.json`).

## 2. Start, chat, stop

```sh
bin/csl-llm qwen4 start      # takes a CS-3 through the cluster's queue, loads, serves; returns at once
bin/csl-llm qwen4 status     # loading (with the step) or ready; its cluster job; the last log lines
bin/csl-llm qwen4 chat       # /new, /effort low|medium|high (a new effort is a new conversation), /system TEXT, /max N, /quit
bin/csl-llm qwen4 stop       # releases the CS-3 and waits until the job has ended
```

(`bin/csl-llm qwen4` runs `models/qwen4/serve/bin/qwen4`.) After the queue, loading takes about 33 minutes: the program (29 minutes, 24,911 PE programs), then the weights
(26.1 GiB, 3.5 minutes), then every part is read back before the first launch. The server releases the CS-3 after 30 minutes without use (`--idle-release SECONDS`), at
`--max-hold SECONDS` if you set it, on `stop` and on an error. More server options: `--effort` (the default reasoning effort, `high`), `--drafts N` (up to 7, 0: none), `--record FILE`
(every request's token ids, for the gate).

**A load that stands still.** Look whether `https_proxy` is set in the shell that started the server: a load through the web proxy can hang (one did, 47 minutes without a line). `stop` it; if the program does not end
by itself, `csctl cancel job ID` with the job that `status` shows frees the CS-3, and `kill -9 PID` ends the program. Then `unset HTTPS_PROXY https_proxy` and `start` again.

To try the clients and the API without a CS-3: `bin/csl-llm qwen4 start --stub $PWD/models/qwen4/evidence/wafer-hw-019` (recorded replies, answered in turn whatever the question;
only `QWEN4_MODEL` and `QWEN4_PYTHON` are needed).

## 3. From your laptop

The server listens on `127.0.0.1` of the user node and needs its API key (`bin/csl-llm qwen4 key`; `port` prints the port).

```sh
ssh -t -L PORT:127.0.0.1:PORT USER@cerebras.alcf.anl.gov ssh -N -L PORT:127.0.0.1:PORT cer-usn-01        # or framework/serve/cs3-tunnel PORT USER
python3 framework/serve/client.py --url http://127.0.0.1:PORT --key-file KEYFILE                          # one file, standard library only
```

## 4. The API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `POST /v1/conversation/reset`. Any OpenAI client works with base URL `http://127.0.0.1:PORT/v1`.

* `messages` (text), `tools` (function calls), `max_tokens` or `max_completion_tokens`, `stream`, `stream_options.include_usage`.
* `reasoning_effort`: Qwen4's `xhigh`, `high`, `low` and `off`; OpenAI's `none` and `minimal` are `off`, `medium` and no value the server's default (`high`, or `--effort`).
  `chat_template_kwargs.enable_thinking` works as in the checkpoint's encoder. Thoughts come in the field `reasoning`.
* Decoding is greedy. Sampling parameters are accepted, ignored, and listed in `ignored_params`.
* Extensions on the last chunk and on plain completions: `timings` (wafer clock: `prefill_s`, `decode_s`, `decode_tok_s`; `cached_tokens`) and `context` (`used`, `max`, `left`).

**The resident conversation.** A request carries the whole conversation; the wafer keeps what it has read and only the new part is fed. Qwen4's format keeps earlier reasoning in
the conversation, so send each answer back with its `reasoning` (or `reasoning_content`). The engine has no checkpoint of a conversation: a request whose history is not the text the
wafer holds (another reasoning effort, reasoning left out or dropped with `chat_template_kwargs.preserve_thinking: false`, an edited turn) starts at position 0 and the whole prompt is
read again, at 17,000 to 19,000 tokens a second. Where the wafer holds the same text in other tokens (the model does not always write the canonical BPE), its own tokens stay. Requests run
one after the other.

## 5. Measure and judge

The recorded run, from the repository root (the SDK writes its job files into the working directory). The prompts are those of `evidence/wafer-hw-019/result.json`:

```sh
python3 -c 'import json; r = json.load(open("models/qwen4/evidence/wafer-hw-019/result.json")); json.dump({k.split("@")[0]: v["prompt"] for k, v in r.items()}, open("prompts.json", "w"))'
$PY models/qwen4/tests/run_wafer.py --mode hw --artifact $QWEN4_ARTIFACT --packed $QWEN4_PACKED --table $QWEN4_TABLE --vocab $QWEN4_VOCAB \
    --prompts prompts.json --out result.json --new 200 --drafts 0,7
```

About 33 minutes of loading after the queue, then about 45 seconds for the ten prompts, each without and with drafts. With the codes of the measured build the tokens are those
of `evidence/wafer-hw-019/result.json`; with your own codes compare the runs with and without drafts (the run says for each prompt whether they are the same).

The gate needs the CPU environment of section 1b, the checkpoint and your codes, table and vocabulary; a short answer takes 1 to 25 minutes on 12 threads, an answer after 8,000
tokens half an hour, after 32,000 tokens about 80 minutes, after 64,000 tokens about two hours (`gate_long.py` reads each long prompt anew):

```sh
S="e=dir:$P/qwen4-q4,s=dir:$P/qwen4-q4,t=dir:$P/qwen4-table,k=e4m3,b=dir:$P/qwen4-vocab:embed16,h=dir:$P/qwen4-vocab:head"
$CPU models/qwen4/tests/gate.py --model $P/qwen4-model --spec "$S" --runs result.json --out gate.json --expert-ties 0.01 --threads 12 --longest 2048
$CPU -m models.qwen4.tests.gate_long --model $P/qwen4-model --spec "$S" --runs result.json --names long_8000@0,long_32000@0,long_64000@0 --out gate_long.json --threads 12
```

`--longest 2048`: up to 2,048 positions the pool reads every block, so the plain reference is the right one; `gate.py` lists the longer texts for `gate_long.py`, whose
reference chooses each position's blocks as the pool does.

The service's acceptance, with the server started with `--record $P/requests.jsonl`, and the gate of everything the wafer was given and answered (the record's requests are
named `request01`, `request02`, ..; the long ones go to `gate_long.py` as above):

```sh
python3 models/qwen4/tests/accept_service.py --port $(bin/csl-llm qwen4 port) --key-file ~/.qwen4/key --out $P/accept      # ends with OK or WRONG
$CPU models/qwen4/tests/gate.py --model $P/qwen4-model --spec "$S" --runs $P/requests.jsonl --out gate-service.json --expert-ties 0.01 --threads 12 --longest 2048
```

## 6. Without a CS-3

* `sh models/qwen4/tools/build.sh` (Python 3 with numpy): the program, its wires and its identity.
* `python3 framework/tools/mini_link.py hw/qwen4/layout.csl --min-stack 512` (SDK 2.10.1's `cslc` in `~/cerebras/sdk/2.10.1` or `$CSLC`; about 12 minutes): one PE of each of the
  1,709 program classes linked; the least room for a stack is 592 bytes, in the n-gram region's cells (the deepest stack measured in the simulator: 96 bytes). Its stride check
  cannot follow the modules that `csl/vocab/pick.csl` chooses with `if (on[i])`, and reports these three imports as problems; the strides of all other descriptors are computed.
* `python models/qwen4/tests/check_chat.py --model MODEL --data DIR` (needs `tiktoken`; DIR holds recorded replies, `*.json` with `prompt` and `generated`): the tokenizer
  (`framework/serve/bpe.py`) against the checkpoint's tiktoken tokenizer on every code point, the chat format against the checkpoint's `encoding_qwen4.py`, the reply parser against its
  `parse_assistant_response_ids`.
* `python models/qwen4/tests/check_serve.py --model MODEL --data DIR` (DIR with `cpu/own/chinese_history.json`, a recorded reply): the server over HTTP with recorded replies, and the
  wafer's engine under the session with a stand-in for the driver.
* The service with recorded replies (section 2) and `tests/accept_service.py --stub` against it.
* Small programs in the simulator: `framework/tools/sim.py` (its docstring says how to name a node of your own); the commands are in the docstrings of `tests/test_*.py` and
  `tests/micro/run_*.py`, and in [vocab.md](vocab.md) and [qsa.md](qsa.md); what they showed: [results](results.md).
* Room left in the programs of a production region and of the vocabulary: `sh models/qwen4/tools/cell_size.sh` (`--ngram`, `--sparse --final`, `--draft`, `--rtr`) and `sh models/qwen4/tools/strip_size.sh
  --nt 616 --nt2 616 --nb 4 --bits 8 --ent 4160 --ebits 4` (cslc of SDK 2.10.1, minutes each).
