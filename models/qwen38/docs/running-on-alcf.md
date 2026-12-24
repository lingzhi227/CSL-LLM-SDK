# Running the service on ALCF

This page is for researchers who want to chat with the model or call its API on the CS-3 cluster of the Argonne
Leadership Computing Facility (ALCF). The service loads the release program onto one CS-3 system, keeps it loaded
while it is in use, and serves an OpenAI-compatible API on the user node. It releases the system after 30 minutes
without use.

## 1. Set up once

You build your own copy of the release in a directory of yours on ALCF; nothing here depends on another project's
files. Steps a-c run on the ALCF user node `cer-usn-01`; step d runs on your own machine (a laptop or a workstation)
and reaches the user node through an SSH connection that you open and authenticate yourself (the tools never log
in). The host names `cerebras.alcf.anl.gov` and `cer-usn-01` are ALCF's. Below, `Q` stands for a directory of yours
on ALCF, for example `/projects/<your-project>/qwen38`. Commands that start with `models/` or `framework/` run from the repository root.

**a. The code and the weights.** On `cer-usn-01`:

```sh
Q=/projects/<your-project>/qwen38
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128     # the user node reaches GitHub and PyPI only through this proxy. For downloads only: step c unsets it
mkdir -p $Q && cd $Q && git clone https://github.com/lingzhi227/CSL-LLM-SDK && cd CSL-LLM-SDK
```

Git asks for your GitHub user name and a personal access token while the repository is private.

Keep `Q`, and with it the clone and its build, under your project directory, not in your home directory: the
release must be readable by your project's group, and `models/qwen38/tools/make_release.py check` rejects any path into a home
directory (the release's `MANIFEST.json` records where the artifact, the plan and the host inputs came from).

The weights are Hugging Face `Qwen/Qwen3.8-27B-FP8` at revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, about
29 GB, with the MTP layer (`mtp.safetensors`). Download them on a machine with direct internet access, and copy the directory to `$Q/model` (the command is huggingface_hub 0.x's):

```sh
huggingface-cli download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
    --local-dir qwen38-model
```

The server reads the safetensors as they are; there is no conversion step.

**b. The SDK client environment**, at `$Q/venv-sdk`, as
[ALCF's Cerebras documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/csl/) describes for the CSL SDK
(through ALCF's proxy, a minute):

```sh
/usr/bin/python3.11 -m venv $Q/venv-sdk
$Q/venv-sdk/bin/pip install --upgrade pip
$Q/venv-sdk/bin/pip install cerebras_appliance==2.10.0
$Q/venv-sdk/bin/pip install cerebras_sdk==2.10.0
```

The SDK brings numpy. Besides it the server needs only jinja2, which it takes from the node's system Python when
the environment lacks it; the tokenizer is pure Python.

**c. Generate and compile the program**, once, in the clone on `cer-usn-01`:

```sh
unset HTTPS_PROXY https_proxy            # the downloads are done: a program that opens the CS-3 must not go through the web proxy
sh models/qwen38/tools/build_rc3.sh      # about 25 minutes, the node's python3; ends with "rc3 program: ... identical"
nohup $Q/venv-sdk/bin/python framework/tools/compile.py models/qwen38 > compile.log 2>&1 &     # 1.5 to 2.5 hours on the cluster, no CS-3
tail -1 compile.log                      # "ARTIFACT .../artifacts/qwen38/cs_<hash>.tar.gz" when it is done
```

`models/qwen38/tools/build_rc3.sh` generates the program (the four regions, the vocabulary head, the MTP region and the whole
wafer) and checks it against the release: the layout byte for byte, its plan, its identity
(`models/qwen38/program.json`), and the two files the host reads at load (the embedding plan's `spec.json` and
the MTP region's `plan.json`). `framework/tools/compile.py` compiles it with the SDK's `SdkCompiler` (a cluster job; the
checkout is its source directory) and writes `artifacts/qwen38/artifact.json` with the artifact's path, the flags and the key.

**d. Assemble the release** in `$Q/release/rc3`. On your machine, in a clone of the same commit:

```sh
export QWEN38_ALCF_SESSION=~/bin/alcf-session.sh                  # your session helper (section 5): status, host CMD
export QWEN38_ALCF="sh $QWEN38_ALCF_SESSION host"                  # how the release tool runs commands on cer-usn-01
export QWEN38_MODEL=/projects/<your-project>/qwen38/model          # step a
export QWEN38_RELEASE_BASE=/projects/<your-project>/qwen38/release
C=/projects/<your-project>/qwen38/CSL-LLM-SDK                      # the clone of step c, on ALCF
python3 models/qwen38/tools/make_release.py build rc3 --commit HEAD --plan $C/models/qwen38/debug/ib/wafer/plan.json \
    --artifact $C/artifacts/qwen38/cs_XXXX.tar.gz --venv-from /projects/<your-project>/qwen38/venv-sdk \
    --host-input-ref $C/models/qwen38 --prepare "sh tools/build_rc3.sh"
python3 models/qwen38/tools/make_release.py check rc3   # permissions, no reads outside the release, the host inputs, a dry load, a stub server
```

`--prepare` runs `tools/build_rc3.sh` in the release's `code/models/qwen38/` after every code install (about 25 minutes, in an
empty environment): it writes the two files the host reads at load there, and the release tool checks them against
your clone's (`--host-input-ref`).

`--group GROUP` (or `QWEN38_GROUP`) also gives the release to a Unix group, for example your project's, so that its
members can run it. The release (called `$QWEN38` below, `$QWEN38_RELEASE_BASE/rc3`) holds:

| Path | What |
|---|---|
| `bin/qwen38` | the launcher (`serve/bin/qwen38`): `start`, `status`, `chat`, `stop`, `serve`, `stub`, `logs`, `tunnel`, `key` |
| `client.py`, `cs3-tunnel`, `mac/` | for your laptop: the chat client (Python 3.8+, standard library only), the SSH tunnel, the Mac scripts |
| `build/` | the compiled program, its `plan.json`, and `MANIFEST.json` (the source commit, both sha256, the compile key and flags) |
| `code/`, `venv`, `model` | `framework/` and `models/qwen38/` of the commit with the two load inputs of step c, your SDK environment, your checkpoint |

## 2. Requirements

* **An ALCF account with CS-3 access.** The launcher submits jobs from `cer-usn-01`.
* **About 31 GB in your project directory** for the checkpoint (with its MTP layer), about 0.5 GB for the clone's
  build and the compiled program, and about 0.5 GB for the release and the environment.
* **Disk in your home directory:** `~/.qwen38/` holds the API key, the PID, the server's working directory and its
  log (a few MB).
* **One CS-3 system** while you use it. The cluster has four, shared by all users.
* **On your laptop:** `ssh` and Python 3.8 or newer.

## 3. Start, chat, stop

On `cer-usn-01`:

```sh
QWEN38=/projects/<your-project>/qwen38/release/rc3
$QWEN38/bin/qwen38 start      # submits the job and returns; the log is ~/.qwen38/server.log
$QWEN38/bin/qwen38 status     # queued / loading (with the step) / ready, and the idle countdown
$QWEN38/bin/qwen38 chat       # chat here, once it is ready
$QWEN38/bin/qwen38 stop       # releases the CS-3
```

After `start`:

1. **The cluster queue.** The job waits for a free system, from seconds to an hour depending on other users.
   `status` shows `loading` meanwhile.
2. **The load, about 34 minutes.** First the program: 16,057 PE programs, 1,115 s in the run `int-run-001`. Then
   32 GB of weights: the four regions' layers with the embedding table packed into their cells (6.87 GB each,
   about 55 s each at about 140 MB/s through their heads), the vocabulary head (39.5 s), the embedding's 18,051
   holder tables (36.8 s) and the MTP layer (11.5 s). `int-run-001` was ready 2,045 s after it started.
3. **Ready.** `status` says `ok`, and the log says `ready in N s: ... context 44352 positions`.

**Holding the system.** The server keeps the CS-3 while it is in use, with no fixed time limit; a request that is
queued or running counts as use, so a long reply is never cut off. After **30 minutes without use** it releases
the system by itself, and `status` shows the countdown. `--idle-release 1h` changes the timeout; `--max-hold 3h`
adds a hard limit counted from ready (off by default). The server also releases the system on `stop`, on an error
and on exit.

`qwen38 serve` does the same in the foreground (Ctrl-C releases the system). `qwen38 stub` starts the same server on
a stub session that needs no CS-3: it replies with canned text at the measured speed, which is useful to try the
clients and the API.

Launcher settings (environment; the defaults come from the release directory the launcher sits in): `QWEN38_HOME`
(the release directory), `QWEN38_PYTHON` (Python with the SDK client), `QWEN38_MODEL` (the checkpoint), `QWEN38_STATE` (default `~/.qwen38`), `QWEN38_PORT` (default
20000 + uid mod 10000).

## 4. Chat from your laptop

The server listens only on `127.0.0.1` of the user node and requires an API key (`~/.qwen38/api_key`, made by
`start`; `qwen38 key` prints it, `qwen38 tunnel` prints the port and the tunnel command). Keep a tunnel open in one
terminal; it needs one MFA login at the gateway, and the second hop uses ALCF's internal keys:

```sh
ssh -t -L PORT:127.0.0.1:PORT USER@cerebras.alcf.anl.gov ssh -N -L PORT:127.0.0.1:PORT cer-usn-01
```

`cs3-tunnel PORT USER` does the same. With `CS3_SSH_SOCKET=<socket>` it rides on an SSH ControlMaster you
already have open to the gateway, with no new login. Then, in a second terminal:

```sh
cp models/qwen38/serve/client.py .     # from your clone; the release's client.py is the same file
export QWEN38_API_KEY=...                                                           # from 'qwen38 key'
python3 client.py --url http://127.0.0.1:PORT
```

The tokens stream as the wafer makes them. After every reply a table sums it up:

```
                     INPUT                  OUTPUT   TOTAL
Tokens               1,234 (1,203 cached)      120   1,354
Inference time (s)    0.08                    0.09    0.17
Speed (t/s)         15,425                   1,389   8,171
Round trip time: 0.41 s
MTP: E 2.67 tokens per verify pass
Context: 1,354 of 44,352 positions used, 42,998 left
```

* **Tokens:** input is the whole conversation the request sent; "cached" of them were already on the chip (resident)
  and so not prefilled again. Output is the reply; total is their sum.
* **Inference time** is by the wafer's own clock, the cycle counter of the corner PE that makes the tokens, at
  749 MHz: input is this turn's prefill of its new tokens, output the decode of tokens 2 to n, total their sum.
* **Speed:** input is input tokens (cached ones included) over the prefill time; output is the wafer's decode
  speed; total is total tokens over total time.
* **Round trip time** is this client's wall clock, from sending the message to the reply's last chunk.
* **MTP: E** is the mean number of tokens each verify pass emitted (speculative decoding).
* **Context** shows the positions the conversation now uses on the chip, of the build's maximum.

Against a server without the wafer's numbers, times and speeds come from the server host's clock and say
"host clock". `--compact` prints one line instead (wafer decode tok/s, the first token as this client saw it with
the wafer's prefill in brackets, tokens generated, context).

Client commands: `/new` (a new conversation), `/system TEXT`, `/max N`, `/think on|off`, `/history`, `/save FILE`,
`/health` and `/quit`. Every chat starts a fresh conversation on the chip. Ctrl-C (during a reply or at the prompt),
`/quit` and Ctrl-D end the chat the same way: the reply finishes (in MTP mode to its token limit), then the
conversation is cleared on the chip, and the service keeps running with the weights loaded (`qwen38 stop` or
`qwen38-stop` releases the CS-3). A second Ctrl-C while that waits exits at once; the next chat clears the
conversation when it starts. `--script FILE` runs one user turn per line, and `--transcript FILE` writes the session
as Markdown.

## 5. From a Mac: three commands

If you reach ALCF through an SSH ControlMaster, the scripts in `models/qwen38/serve/mac/` (installed in `$QWEN38/mac/`) wrap all of the
above. They need a small **session helper** script of your own (`QWEN38_ALCF_SESSION`, default
`~/bin/alcf-session.sh`) with this interface:

* `sh HELPER status`: exits 0 if the SSH master to the gateway is open;
* `sh HELPER host CMD`: runs CMD on `cer-usn-01` over that master, with stdin and stdout passed through;
* the variables `alcf_gateway=USER@cerebras.alcf.anl.gov` and `alcf_socket=PATH` (the master's socket) defined
  in the helper as plain `name=value` lines, or `QWEN38_GATEWAY_LOGIN` and `QWEN38_SSH_SOCKET` in the environment.

The scripts never log in themselves: if the master is not open, they say so and stop. Copy `models/qwen38/serve/mac/*` and
`framework/serve/cs3-tunnel` into a directory on your PATH, open the master (with your MFA login) in its own terminal, and:

```sh
qwen38-start      # takes a CS-3 and waits: queued -> loading (with progress) -> ready
qwen38-chat       # tunnel + API key + client: type right away; /quit closes the tunnel
qwen38-stop       # stops the service and confirms in the account's job list that its CS-3 job ended
```

Ctrl-C in `qwen38-start` stops only the waiting; run it again to watch. `qwen38-start --stub` tries the scripts
without a CS-3. The service stays up between chats until `qwen38-stop` or 30 minutes without use. Set
`QWEN38_REL` to your release directory (`$QWEN38` on the node); the scripts stop with a message if it is not set.

## 6. The API

Use any OpenAI client:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:PORT/v1", api_key=KEY)
stream = client.chat.completions.create(model="Qwen3.8-27B-FP8", stream=True,
                                        messages=[{"role": "user", "content": "Hello!"}])
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True) if chunk.choices else None
```

```sh
curl -s http://127.0.0.1:PORT/v1/chat/completions -H "Authorization: Bearer $QWEN38_API_KEY" \
     -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | `messages` (text), `max_tokens` / `max_completion_tokens`, `stream`, `stream_options.include_usage`, `stop`, `chat_template_kwargs` (`enable_thinking`, ...) |
| `POST /v1/responses` | `input` (a string or messages), `instructions`, `previous_response_id` (the server keeps the last 256 responses), `max_output_tokens`, `stream` (the Responses event stream) |
| `GET /v1/models`, `GET /health` | the model and its context length; the server's state, idle time, release countdown and counters |
| `POST /v1/conversation/reset` | an extension (no body): clears the conversation on the chip after the replies queued or running before it, and answers with the empty context; the service keeps the CS-3. The client calls it when a chat starts and when it ends |

* **Greedy decoding only.** `temperature`, `top_p`, `seed` and the other sampling fields are accepted, so that
  stock clients work, and ignored. Every response says `"sampling": "greedy"`, lists the ignored fields in
  `"ignored_params"` and adds a `"warning"`; there is also an `X-Sampling: greedy` header. `n > 1`, `tools` and
  images are rejected with 400.
* **The model's own chat template and tokenizer** (`chat_template.jinja`, `tokenizer.json` of the checkpoint).
  Thinking is off by default, as in the template with `enable_thinking: false`.
* **Extensions** (OpenAI clients ignore them) on the last chunk of a stream, on the usage chunk and on non-streamed
  responses: `"timings"` (`ttft_s`, `queue_s`, `total_s` by the host; `prompt_positions`, `prefill_s`,
  `prefill_tok_s`, `generated`, `decode_s`, `decode_tok_s`, `prompt_cached` by the wafer's clock, and
  `mtp_tokens_per_pass`, the tokens per verify pass of the turn), `"context"`
  (`used`, `max`, `left`) and `"server"` (`idle_release_s`, and `hold_left_s` if `--max-hold` is set).
* **Status lines** in a stream are SSE comments, which OpenAI clients skip: `: status ...` for server notes,
  `: prefill 4096/16000` during a long prompt.
* **Errors** use OpenAI's format: 401 `invalid_api_key`, 400 `context_length_exceeded`, 503 `loading` (with
  `Retry-After`) while the model loads, 503 `closing` while the server shuts down.

**The resident conversation.** Each request carries the whole conversation, as OpenAI's API requires. When the
rendered prompt extends what is on the chip token for token, only the new tokens are prefilled, and
`prompt_tokens_details.cached_tokens` says how many were reused. Anything else (another conversation, an edited
history, a reply that was cut short) starts a new conversation on the chip, which takes about 1.2-1.3 s.

## 7. The context limit

The release holds **44,352 positions per conversation**: every turn's prompt and reply together. A reply is clipped
when the cache is full; it then ends with `finish_reason: "length"` and `context.left` 0, and the client says so.
The next request is refused with `context_length_exceeded` until a new conversation starts (`/new` in the client,
or a request with a fresh message list). On the CS-3 (`int-run-002`), a conversation ran to exactly 44,352
positions on one load, the turn after it was refused, and a new conversation started without a reload.

## 8. Known limits

* **FP8 KV cache** (E4M3 codes with a power-of-two scale per 32 values), as in the CPU reference the wafer is checked
  against ([numerics](numerics-and-quality.md#2-the-fp8-kv-cache)).
* **The MTP layer sees the last 1,664 positions** (its own KV window, 8 pages of 208 positions). On long
  conversations its drafts are right less often: the output does not change, only the tokens per verify pass.
* **A reply cannot be stopped mid-way.** With speculative decoding the wafer runs each reply to its end (an EOS or
  the token limit). A stop string or a cancelled request ends what the client receives, not the wafer's turn; the
  chat's Ctrl-C ends the chat after the reply.
* **Greedy only**, and **one conversation at a time**: requests queue (FIFO), and a request from another
  conversation replaces the one on the chip, so the replaced conversation's next turn starts over from its full
  history.
* **No tool calls** (`tools` is rejected) and text only. Thinking streams `<think>...</think>` inline; there is no
  `reasoning_content`.
* **Reuse misses:** a stop string or a cancelled request leaves tokens on the chip that the client does not have, so
  the next message starts the conversation over; a reply that ends in white space misses as well, because the
  template trims replies. The client's Ctrl-C avoids this by letting the reply finish.
* **Long prompts** prefill several positions per pass (the regions work on different positions at once):
  1,559 positions/s (40,417 positions in 25.9 s), with a `: prefill` progress line every 1,024 positions.
* **`max_tokens`** defaults to 2,048 per reply.
* **Cluster-side failures.** The cluster's appliance service sometimes answers with gRPC `UNAVAILABLE` (HTTP 503),
  most often during the program load. The server then stops with "the CS-3 service returned UNAVAILABLE (503); this
  is a cluster-side error, not the engine; retry in a few minutes". Its job may stay listed for about 2 minutes
  before the cluster ends it; `qwen38 stop` and `qwen38-stop` wait for that and confirm it in the account's job
  list.

## 9. Troubleshooting

* `status` shows `loading` for a long time: the job may be waiting in the cluster queue (`csctl get jobs`), or the
  program load is slow on that system; the log shows each step.
* The load stands still: look whether `https_proxy` is set in the shell that started the server. A load through the web
  proxy can hang (one did, 47 minutes without a line). `stop` it; if the program does not end by itself,
  `csctl cancel job ID` with the job from `csctl get jobs` frees the CS-3, and `kill -9 PID` ends the program. Then
  `unset HTTPS_PROXY https_proxy` and `start` again.
* `port ... is in use`: set `QWEN38_PORT`.
* The artifact does not load (for instance after a cluster software upgrade): compile it again (section 1, step
  c) and rebuild the release.

## 10. Your own tests

* `qwen38 stub`: the whole server and the clients without a CS-3.
* The service on the CS-3, against the tokens of the released program: start it with `qwen38 start --record DIR` (an absolute path), wait for
  `ready`, then `python3 $QWEN38/code/models/qwen38/tests/accept_service.py --record DIR`. It sends eight recorded prompts
  and compares every token. Decoding is greedy, so a correct installation gives exactly the same ones.
* From the release's `code/models/qwen38/` (or this repository's `models/qwen38/`): `tests/test_service.py`, `tests/test_serve.py`,
  `tests/test_session.py` and `tests/check_tokenizer.py` (needs `tokenizers`), e.g.
  `$QWEN38/venv/bin/python tests/test_service.py --model $QWEN38/model`.
* On the CS-3: `python -m host.generate --device wafer --plan $QWEN38/build/plan.json --artifact
  $QWEN38/build/cs_*.tar.gz --model $QWEN38/model --workload host/workloads/sunny_morning.json --out result.json` runs one workload in the closed
  loop and records the tokens and the cycles per position; `tests/session_hw.py` runs a multi-turn session.
