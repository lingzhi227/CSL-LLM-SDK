# Running Gemma 4 26B A4B on ALCF

For researchers with access to the CS-3 cluster of the Argonne Leadership Computing Facility (ALCF). You build your own copy in a directory of yours; nothing depends on
another project's files. Commands run on the user node `cer-usn-01`, from the repository root, unless another machine is named.

Disk: about 88 GB in all (checkpoint 51.6 GB, its drafter 0.8 GB, the 4-bit form 15 GB, packed weights 19.9 GB, the compiled program 0.4 GB). Setting up takes about an hour and a half, most of it the
download and the conversion.

## 1. Set up once

**a. The code and the weights.**

```sh
P=/projects/<your-project>/csl-llm          # a directory of yours
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128     # the user node reaches GitHub and PyPI only through this proxy. For downloads only: step e unsets it
mkdir -p $P && cd $P && git clone https://github.com/lingzhi227/CSL-LLM-SDK && cd CSL-LLM-SDK
```

The weights are Google's checkpoint trained for 4-bit weights, Hugging Face `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` at revision
`f1e06dc520982d9b9edd76859fdb7ab209449949`, 51.6 GB (Apache 2.0). Download them on a machine with direct internet access and copy the directory to `$P/gemma-4-26b-a4b-qat`
(the command is huggingface_hub 0.x's):

```sh
huggingface-cli download google/gemma-4-26B-A4B-it-qat-q4_0-unquantized --revision f1e06dc520982d9b9edd76859fdb7ab209449949 \
    --include "*.safetensors" "*.json" "chat_template.jinja" --local-dir gemma-4-26b-a4b-qat
sha256sum gemma-4-26b-a4b-qat/*.safetensors
# d57e8bde0feda8b0ebf51a81d04b5d988f82fead7f9242d9231625929421453e  model-00001-of-00002.safetensors   (49,907,246,508 bytes)
# e5e6e258f562a77be81b0f5136eb2ca71e0d973cf30c4291e4d2c7b1fd712f99  model-00002-of-00002.safetensors   (1,704,763,408 bytes)
```

And Google's drafter for this checkpoint, `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant` at revision `9537141506fe8875b3ed45b264af13580cb29166` (Apache 2.0); only its weights
are needed, in `$P/gemma-4-26b-a4b-qat-assistant`:

```sh
huggingface-cli download google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant model.safetensors --revision 9537141506fe8875b3ed45b264af13580cb29166 \
    --local-dir gemma-4-26b-a4b-qat-assistant
sha256sum gemma-4-26b-a4b-qat-assistant/model.safetensors
# c082cc581c3ec90d70285c1a41c81544ff56cbc96650f16c900a280940655801  model.safetensors   (839,427,840 bytes)
```

**b. The SDK client environment**, as [ALCF's documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes for the CSL SDK (through ALCF's proxy):

```sh
/usr/bin/python3.11 -m venv $P/venv-sdk
$P/venv-sdk/bin/pip install --upgrade pip
$P/venv-sdk/bin/pip install cerebras_appliance==2.10.0
$P/venv-sdk/bin/pip install cerebras_sdk==2.10.0 jinja2
PY=$P/venv-sdk/bin/python
```

**c. The exact 4-bit form.** Every weight of this checkpoint is a 4-bit integer times a step, one step for 32 neighbouring inputs; the checkpoint stores the products, rounded to BF16.
The converter finds the integers and the steps, checks for every weight that the product gives the stored value, and stops if one does not.

```sh
nohup $PY models/gemma4/tools/convert.py $P/gemma-4-26b-a4b-qat $P/gemma4-q4 --procs 8 > convert.log 2>&1 &
tail -1 convert.log            # "DONE blocks 788175872, all exact; steps that need 12 bits 8799228 (1.12%)"
```

It reads the 51.6 GB and writes 15 GB (533 files). Measured once: 16 minutes on a 28-core machine; with 8 processes on the shared user node expect it to take longer. Memory: about
0.5 GB per process (derived from the size of its blocks), and the checkpoint in the page cache.

**d. Generate the program and pack the weights.**

```sh
PYTHON=$PY sh models/gemma4/tools/build.sh          # half a minute; ends with "as recorded" twice
$PY models/gemma4/tools/pack_wafer.py --plan hw/gemma4/plan.json --model $P/gemma-4-26b-a4b-qat --q4 $P/gemma4-q4 --out $P/gemma4-data --procs 4
$PY models/gemma4/tools/pack_drafter.py --drafter $P/gemma-4-26b-a4b-qat-assistant/model.safetensors --out $P/gemma4-data/drafter.npz --procs 4
```

`build.sh` writes the layout (755 x 1,170 PEs) and its plan to `hw/gemma4`, checks every hand-off route, and compares the program with the one that was measured
(`models/gemma4/program.json`). `pack_wafer.py` packs what the PEs of every region hold: 15 files of 1.3 GB, about 20 seconds each, so about a minute and a half with 4 processes
(measured), and about 4 GB of memory per process (measured on one region). `pack_drafter.py` finds the drafter's 4-bit integers and steps, stops if a weight does not match, and packs them for
the drafter's PEs (0.3 GB).

**e. Compile**, on the cluster, no CS-3:

```sh
unset HTTPS_PROXY https_proxy                                                 # the downloads are done: a program that opens the CS-3 must not go through the web proxy
nohup $PY framework/tools/compile.py models/gemma4 > compile.log 2>&1 &       # 17 to 26 minutes, 64 GB requested
tail -1 compile.log                                                           # "ARTIFACT .../artifacts/gemma4/cs_<hash>.tar.gz"
```

**f. Settings**, in a file `serve.env` in the repository root:

```sh
GEMMA4_MODEL=/projects/<your-project>/csl-llm/gemma-4-26b-a4b-qat
GEMMA4_Q4=/projects/<your-project>/csl-llm/gemma4-q4
GEMMA4_DATA=/projects/<your-project>/csl-llm/gemma4-data
GEMMA4_ARTIFACT=/projects/<your-project>/csl-llm/CSL-LLM-SDK/artifacts/gemma4/cs_<hash>.tar.gz
GEMMA4_PYTHON=/projects/<your-project>/csl-llm/venv-sdk/bin/python
```

## 2. Start, chat, stop

```sh
bin/csl-llm gemma4 start      # takes a CS-3 through the cluster's queue, loads, serves; returns at once
bin/csl-llm gemma4 status     # loading (with the step) or ready; its cluster job; the last log lines
bin/csl-llm gemma4 chat       # /new, /effort high (the model thinks first) or low, /system TEXT, /max N, /quit
bin/csl-llm gemma4 stop       # releases the CS-3 and waits until the job has ended
```

(`bin/csl-llm gemma4` runs `models/gemma4/serve/bin/gemma4`.) After the queue, loading takes about half an hour: the program (24 to 28 minutes, [why](design.md#7-hand-offs)), then the weights
(3 to 5 minutes). The server releases the CS-3 after 30 minutes without use (`--idle-release SECONDS`), at `--max-hold SECONDS` if you set it, on `stop` and on an error.

**A load that stands still.** Look whether `https_proxy` is set in the shell that started the server: a load through the web proxy can hang (one did, 47 minutes without a line). `stop` it; if the program does not end
by itself, `csctl cancel job ID` with the job that `status` shows frees the CS-3, and `kill -9 PID` ends the program. Then `unset HTTPS_PROXY https_proxy` and `start` again.

To try the clients and the API without a CS-3: `bin/csl-llm gemma4 start --stub $PWD/models/gemma4/experiments/E1-numerics/results/transcripts` (recorded replies; only
`GEMMA4_MODEL` and `GEMMA4_PYTHON` are needed).

## 3. From your laptop

The server listens on `127.0.0.1` of the user node and needs its API key (`bin/csl-llm gemma4 key`; `port` prints the port).

```sh
ssh -t -L PORT:127.0.0.1:PORT USER@cerebras.alcf.anl.gov ssh -N -L PORT:127.0.0.1:PORT cer-usn-01        # or framework/serve/cs3-tunnel PORT USER
python3 framework/serve/client.py --url http://127.0.0.1:PORT --key-file KEYFILE                          # one file, standard library only
```

## 4. The API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `POST /v1/conversation/reset`. Any OpenAI client works with base URL `http://127.0.0.1:PORT/v1`.

* `messages` (text), `tools` (function calls), `max_tokens` or `max_completion_tokens`, `stream`, `stream_options.include_usage`.
* `reasoning_effort`: with `high` the model thinks before it answers, with `low` and `none` it does not. Any other value, or no value, means the server's default: not thinking, unless it was
  started with `--think`. Thoughts come in the field `reasoning`.
* Decoding is greedy. Sampling parameters are accepted, ignored, and listed in `ignored_params`.
* Extensions on the last chunk and on plain completions: `timings` (wafer clock: `prefill_s`, `decode_s`, `decode_tok_s`; `cached_tokens`) and `context` (`used`, `max`, `left`).

**The resident conversation.** A request carries the whole conversation; the wafer keeps what it has read and only the new part is fed. Thoughts are not part of the history, so the wafer
remembers the position before each answer, goes back to it, and reads the answer and the new message. A different conversation starts at position 0 without a reload. Requests run one after
the other.

## 5. Measure and judge

The prompts of the recorded run, and the run itself (from the repository root; the SDK writes its job files into the working directory):

```sh
$PY models/gemma4/tests/recorded_prompts.py models/gemma4/evidence/walk-version-2/tokens.json $P/gemma4-prompts --min 2000
$PY models/gemma4/tests/run_wafer.py --mode hw --artifact $GEMMA4_ARTIFACT --dir hw/gemma4 --data $P/gemma4-data --model $P/gemma-4-26b-a4b-qat --q4 $P/gemma4-q4 \
    --prompts models/gemma4/experiments/E1-numerics/results/transcripts,$P/gemma4-prompts --max-new 400 --guesses 0,13 --chat --out tokens.json
```

About half an hour of loading after the queue, then about a minute for the nine prompts (each without and with guesses) and the five turns of the conversation. Every prompt's ids must be
those of `evidence/walk-version-2/tokens.json`:

```sh
python3 -c 'import json; r = lambda f: {(x["text"], x["guesses"]): x["tokens"] for x in json.load(open(f))["runs"]}; a, b = r("tokens.json"), r("models/gemma4/evidence/walk-version-2/tokens.json"); print(sum(a.get(k) == v for k, v in b.items()), "of", len(b), "the same")'
python3 -m framework.accept.check tokens.json --context 130000              # repeated output, plain against guesses; with --tokenizer (needs `tokenizers`) also the hidden codes
```

The gate needs torch and a C compiler with OpenMP on a machine with AVX-512 (`ref/q4kern.c`), about 2 GB of memory and the 4-bit form in the page cache; short answers take a minute,
a long prompt hours on a CPU (`--prompts DIR` keeps the exact model's state after it; `--dev cuda` runs the chain `golden` on a GPU):

```sh
python models/gemma4/tests/gate.py --model MODEL --q4 Q4 --tokens tokens.json --chains golden --out gate.json
```

`tests/small_checkpoint.py MODEL OUT` makes a checkpoint of a few MB with the tensors that are not quantized; with the 4-bit form it is all that the gate reads.

## 6. Without a CS-3

* `sh models/gemma4/tools/build.sh` (Python 3 with numpy): the program, its routes and its identity. `--link` also links one PE of every program class and checks every descriptor stride (SDK 2.10.1's
  `cslc` in `~/cerebras/sdk/2.10.1` or `$CSLC`; a few minutes): the least room for a stack is 560 bytes, in the cells.
* `python models/gemma4/tests/check_chat.py --model MODEL` (needs `transformers`): the tokenizer (`serve/bpe.py`) and the chat format against Hugging Face's.
* The service with recorded replies (section 2), and the gate on a short answer of the record (section 5, `--texts json_tool`).
* Small programs in the simulator: `framework/tools/sim.py`; the commands are in the docstrings of `tests/test_*.py` and `tests/micro/run_*.py`.
