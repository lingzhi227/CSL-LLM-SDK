# Running the service on ALCF

This page is for researchers who want to chat with the model or call its API on the CS-3 cluster of the Argonne
Leadership Computing Facility (ALCF). The service loads the release program onto one CS-3 system, keeps it loaded
while it is in use, and serves an OpenAI-compatible API on the user node. It releases the system after 30 minutes
without use.

## 1. Set up once

You build your own copy of the release in a directory of yours on ALCF; nothing here depends on another project's
files. The tools run on your own machine (a laptop or a workstation) and reach the ALCF user node `cer-usn-01`
through an SSH connection that you open and authenticate yourself; they never log in. The host names
`cerebras.alcf.anl.gov` and `cer-usn-01` are ALCF's.

**Settings.** On your machine (`/projects/<your-project>/qwen38` stands for a directory of yours on ALCF):

```sh
export QWEN38_ALCF_SESSION=~/bin/alcf-session.sh                  # your session helper (section 5): status, host CMD
export QWEN38_ALCF="sh $QWEN38_ALCF_SESSION host"                  # how the release tool runs commands on cer-usn-01
export QWEN38_ALCF_PROJECT=/projects/<your-project>/qwen38        # runs and the artifact cache go here
export QWEN38_ALCF_PYTHON=$QWEN38_ALCF_PROJECT/venv-sdk/bin/python # step b
export QWEN38_MODEL=$QWEN38_ALCF_PROJECT/model                     # step a
export QWEN38_RELEASE_BASE=$QWEN38_ALCF_PROJECT/release            # step d puts the release here
```

**a. The code and the weights.** Clone this repository on your machine. The weights are Hugging Face
`Qwen/Qwen3.8-27B-FP8` at revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, about 29 GB. If the user node has no
internet access, download them on any machine that has, and copy the directory to `$QWEN38_MODEL` on ALCF:

```sh
huggingface-cli download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
    --local-dir qwen38-model
```

The server reads the safetensors as they are; there is no conversion step.

**b. The SDK client environment.** On the user node, create a Python environment with the Cerebras SDK 2.10
client (`cerebras_sdk` and `cerebras_appliance` 2.10.0) and numpy, at `$QWEN38_ALCF_PROJECT/venv-sdk`, as
[ALCF's Cerebras documentation](https://docs.alcf.anl.gov/ai-testbed/cerebras/) describes for the CSL SDK. Besides
the SDK the server needs only numpy and jinja2 (it also takes jinja2 from the node's system Python); the tokenizer
is pure Python.

**c. Compile the program**, once: about 2.5 hours on the cluster, no CS-3 needed. From your clone:

```sh
sh tools/build_rc2.sh               # generates the layout and checks it against the release's hashes (a minute)
python3 tools/alcf_job.py submit rc2-build --layout debug/real/hwafer4l-rc2/layout.csl \
    --flags=--params=MEMCPYH2D_DATA_1_ID:10 --compile-mem 48 --compile-only
python3 tools/alcf_job.py status rc2-build      # "DONE compile only" when the artifact is built
```

The run directory is `$QWEN38_ALCF_PROJECT/qwen38-perf/spatial-runs/rc2-build`; its `artifact.json` names the
compiled program (`cs_*.tar.gz`). The artifact is also entered in the artifact cache under its compile key, so a
later submit of the same `.csl` sources reuses it instead of compiling ([developer guide, section
5](developer-guide.md#5-compiling-on-the-cluster)).

**d. Assemble the release** in `$QWEN38_RELEASE_BASE/rc2`:

```sh
RUN=$QWEN38_ALCF_PROJECT/qwen38-perf/spatial-runs/rc2-build
sh $QWEN38_ALCF_SESSION host "cat $RUN/artifact.json"         # the "artifact" path, used below
python3 tools/make_release.py build rc2 --commit HEAD --plan $RUN/debug/real/hwafer4l-rc2/plan.json \
    --artifact $RUN/cs_XXXX.tar.gz --venv-from $QWEN38_ALCF_PROJECT/venv-sdk
python3 tools/make_release.py check rc2   # permissions, no reads outside the release, a dry load, a stub server
```

`--group GROUP` (or `QWEN38_GROUP`) also gives the release to a Unix group, for example your project's, so that its
members can run it. The release (called `$QWEN38` below, `$QWEN38_RELEASE_BASE/rc2`) holds:

| Path | What |
|---|---|
| `bin/qwen38` | the launcher (`serve/bin/qwen38`): `start`, `status`, `chat`, `stop`, `serve`, `stub`, `logs`, `tunnel`, `key` |
| `client.py`, `cs3-tunnel`, `mac/` | for your laptop: the chat client (Python 3.8+, standard library only), the SSH tunnel, the Mac scripts |
| `build/` | the compiled program, its `plan.json`, and `MANIFEST.json` (the source commit, both sha256, the compile key and flags) |
| `code/`, `venv`, `model` | the source tree of the commit, your SDK environment, your checkpoint |

## 2. Requirements

* **An ALCF account with CS-3 access.** The launcher submits jobs from `cer-usn-01`.
* **About 30 GB in your ALCF directory** for the checkpoint, plus about 0.5 GB for the release and the environment.
* **Disk in your home directory:** `~/.qwen38/` holds the API key, the PID, the server's working directory and its
  log (a few MB).
* **One CS-3 system** while you use it. The cluster has four, shared by all users.
* **On your laptop:** `ssh` and Python 3.8 or newer.

## 3. Start, chat, stop

On `cer-usn-01`:

```sh
QWEN38=/projects/<your-project>/qwen38/release/rc2
$QWEN38/bin/qwen38 start      # submits the job and returns; the log is ~/.qwen38/server.log
$QWEN38/bin/qwen38 status     # queued / loading (with the step) / ready, and the idle countdown
$QWEN38/bin/qwen38 chat       # chat here, once it is ready
$QWEN38/bin/qwen38 stop       # releases the CS-3
```

After `start`:

1. **The cluster queue.** The job waits for a free system, from seconds to an hour depending on other users.
   `status` shows `loading` meanwhile.
2. **The load, 13-16 minutes.** First the program (a few minutes, varying between systems), then the weights:
   4 x 6.45 GB of layer weights at about 230 MB/s, the vocabulary head and the embedding table, about 7 minutes in
   all. Two rc2 runs measured 800 s and 918 s from submit to ready, with queue waits under a minute.
3. **Ready.** `status` says `ok`, and the log says `ready in N s: ... context 18496 positions`.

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

`cs3-tunnel PORT USER` does the same. With `QWEN38_SSH_SOCKET=<socket>` it rides on an SSH ControlMaster you
already have open to the gateway, with no new login. Then, in a second terminal:

```sh
cp serve/client.py .          # from your clone; the release's client.py is the same file
export QWEN38_API_KEY=...                                                           # from 'qwen38 key'
python3 client.py --url http://127.0.0.1:PORT
```

The tokens stream as the wafer makes them. After every reply one line sums it up:

```
[wafer 519.3 tok/s | first token 0.31 s (prefill 31 tok, 0.08 s, 1,203 resident) | 120 tokens | context 1,354 / 18,496, 17,142 left]
```

* **wafer tok/s:** the decode speed by the wafer's own clock (the cycle counter of the PE that makes the tokens,
  749 MHz), over tokens 2 to n;
* **first token:** how long this client waited from sending the message to the first token; in brackets, the
  wafer's prefill of this turn's new tokens and how many positions of the conversation were already on the chip;
* **tokens:** the tokens generated in this reply;
* **context:** the positions the conversation uses on the chip, of the build's maximum.

Client commands: `/new` (a new conversation), `/system TEXT`, `/max N`, `/think on|off`, `/history`, `/save FILE`,
`/health` and `/quit`. Ctrl-C during a reply hides the rest of it; the wafer finishes the reply anyway and the
conversation stays resident (a second Ctrl-C drops the reply). `--script FILE` runs one user turn per line, and
`--transcript FILE` writes the session as Markdown.

## 5. From a Mac: three commands

If you reach ALCF through an SSH ControlMaster, the scripts in `serve/mac/` (installed in `$QWEN38/mac/`) wrap all of the
above. They need a small **session helper** script of your own (`QWEN38_ALCF_SESSION`, default
`~/bin/alcf-session.sh`) with this interface:

* `sh HELPER status`: exits 0 if the SSH master to the gateway is open;
* `sh HELPER host CMD`: runs CMD on `cer-usn-01` over that master, with stdin and stdout passed through;
* the variables `alcf_gateway=USER@cerebras.alcf.anl.gov` and `alcf_socket=PATH` (the master's socket) defined
  in the helper as plain `name=value` lines, or `QWEN38_GATEWAY_LOGIN` and `QWEN38_SSH_SOCKET` in the environment.

The scripts never log in themselves: if the master is not open, they say so and stop. Copy `serve/mac/*` and
`serve/bin/cs3-tunnel` into a directory on your PATH, open the master (with your MFA login) in its own terminal, and:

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

* **Greedy decoding only.** `temperature`, `top_p`, `seed` and the other sampling fields are accepted, so that
  stock clients work, and ignored. Every response says `"sampling": "greedy"`, lists the ignored fields in
  `"ignored_params"` and adds a `"warning"`; there is also an `X-Sampling: greedy` header. `n > 1`, `tools` and
  images are rejected with 400.
* **The model's own chat template and tokenizer** (`chat_template.jinja`, `tokenizer.json` of the checkpoint).
  Thinking is off by default, as in the template with `enable_thinking: false`.
* **Extensions** (OpenAI clients ignore them) on the last chunk of a stream, on the usage chunk and on non-streamed
  responses: `"timings"` (`ttft_s`, `queue_s`, `total_s` by the host; `prompt_positions`, `prefill_s`,
  `prefill_tok_s`, `generated`, `decode_s`, `decode_tok_s`, `prompt_cached` by the wafer's clock), `"context"`
  (`used`, `max`, `left`) and `"server"` (`idle_release_s`, and `hold_left_s` if `--max-hold` is set).
* **Status lines** in a stream are SSE comments, which OpenAI clients skip: `: status ...` for server notes,
  `: prefill 4096/16000` during a long prompt.
* **Errors** use OpenAI's format: 401 `invalid_api_key`, 400 `context_length_exceeded`, 503 `loading` (with
  `Retry-After`) while the model loads, 503 `closing` while the server shuts down.

**The resident conversation.** Each request carries the whole conversation, as OpenAI's API requires. When the
rendered prompt extends what is on the chip token for token, only the new tokens are prefilled, and
`prompt_tokens_details.cached_tokens` says how many were reused. Anything else (another conversation, an edited
history, a reply that was cut short) starts a new conversation on the chip, which takes about 1.3 s.

## 7. The context limit

The release holds **18,496 positions per conversation**: every turn's prompt and reply together. A reply is clipped
when the cache is full; it then ends with `finish_reason: "length"` and `context.left` 0, and the client says so.
The next request is refused with `context_length_exceeded` until a new conversation starts (`/new` in the client,
or a request with a fresh message list). The acceptance run checked this on the CS-3: a reply was clipped at
exactly 18,496 positions and the two turns after it were refused.

## 8. Known limits

* **Greedy only**, and **one conversation at a time**: requests queue (FIFO), and a request from another
  conversation replaces the one on the chip, so the replaced conversation's next turn starts over from its full
  history.
* **No tool calls** (`tools` is rejected) and text only. Thinking streams `<think>...</think>` inline; there is no
  `reasoning_content`.
* **Reuse misses:** a stop string or a cancelled request leaves tokens on the chip that the client does not have, so
  the next message starts the conversation over; a reply that ends in white space misses as well, because the
  template trims replies. The client's Ctrl-C avoids this by letting the reply finish.
* **Long prompts** prefill one position per pass: 41 s for 16K tokens, with a `: prefill` progress line every 1,024
  positions.
* **`max_tokens`** defaults to 2,048 per reply.
* **Cluster-side failures.** The cluster's appliance service sometimes answers with gRPC `UNAVAILABLE` (HTTP 503),
  most often during the program load. The server then stops with "the CS-3 service returned UNAVAILABLE (503); this
  is a cluster-side error, not the engine; retry in a few minutes". Its job may stay listed for about 2 minutes
  before the cluster ends it; `qwen38 stop` and `qwen38-stop` wait for that and confirm it in the account's job
  list.

## 9. Troubleshooting

* `status` shows `loading` for a long time: the job may be waiting in the cluster queue (`csctl get jobs`), or the
  program load is slow on that system; the log shows each step.
* `port ... is in use`: set `QWEN38_PORT`.
* The artifact does not load (for instance after a cluster software upgrade): compile it again (section 1, step
  c, with `--no-reuse`) and rebuild the release.

## 10. Your own tests

* `qwen38 stub`: the whole server and the clients without a CS-3.
* From the release's `code/` (or this repository): `tests/test_service.py`, `tests/test_serve.py`,
  `tests/test_session.py` and `tests/check_tokenizer.py` (needs `tokenizers`), e.g.
  `$QWEN38/venv/bin/python tests/test_service.py --model $QWEN38/model`.
* On the CS-3: `python -m host.generate --device wafer --plan $QWEN38/build/plan.json --artifact
  $QWEN38/build/cs_*.tar.gz --model $QWEN38/model --workload host/workloads/sunny_morning.json --out result.json` runs one workload in the closed
  loop and records the tokens and the cycles per position; `tests/session_hw.py` runs a multi-turn session.
