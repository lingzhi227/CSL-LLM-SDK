# Serving stack (`serve/`): HTTP → scheduler → slot device

The host side of the serving design ([serving.md](serving.md)): chat requests come in and tokens stream out,
against a slot-based device interface. Behind it are:

* the CS-3 itself: a resident session (host/session.py, [session.md](session.md)) that keeps one conversation
  on the wafer, through `SessionDevice`;
* the same session on a stub (`--device stub`: the host's corner protocol on a model of the wafer);
* `MockDevice` (many slots, canned replies);
* `ReferenceSlotDevice` (the CPU reference).

Dependencies: the stdlib, numpy and jinja2. The tokenizer is pure Python (`serve/bpe.py`), because the ALCF
user nodes have no `tokenizers`, no `regex` and no PyPI access. Researchers start from
[running on ALCF](running-on-alcf.md); this file is the developer's view.

| File | Does |
|---|---|
| `serve/protocol.py` | command and result records as 16-word u32 arrays (layout in the docstring), with encode/decode, PROMPT chunking (12 ids per record) and packing of a pass's entries into records; `Result.info` / `.note` are host-side extras |
| `serve/device.py` | the device interface; `ThreadedSlotDevice` (command application at pass boundaries, pass policy, stop rules, PARK/RESUME); `MockDevice`; `ReferenceSlotDevice` (one slot over `host.ref_device` + `host.vocab`) |
| `serve/session_device.py` | a resident session (`host.session`: WaferSession or StubSession) as a 1-slot device; its `run()` loop makes every session call in the main thread |
| `serve/record.py` | `--record DIR`: every conversation's turns (ids, timings) in the oracle's format (`tests/long_oracle.py --run`) |
| `serve/chat.py` | chat template rendering exactly like the reference, the tokenizer, and a UTF-8-safe incremental detokenizer; jinja2 from the base interpreter if the venv lacks it |
| `serve/bpe.py` | tokenizer.json's byte-level BPE in pure Python: the same ids as `tokenizers` (tests/check_tokenizer.py) |
| `serve/scheduler.py` | request queue, slot choice (resident-prefix reuse, then empty, then LRU eviction), windowed or whole prefill, stop strings, events per request (deltas, status, progress, done with the wafer's timings) |
| `serve/server.py` | OpenAI-compatible HTTP on `ThreadingHTTPServer`: `/v1/chat/completions` (SSE or JSON), `/v1/responses`, `/v1/models`, `/health`; the API key; the launcher of a resident session (`serve_session`) |
| `serve/responses.py` | the Responses API on the chat path (input / instructions / previous_response_id, the event stream) |
| `serve/client.py` | the terminal chat client (one stdlib file; per-reply wafer tok/s, first token, tokens, context) |
| `serve/bin/qwen38`, `framework/serve/cs3-tunnel` | the ALCF launcher (start / status / chat / stop / tunnel / key / stub) and the laptop's two-hop port forward |
| `tests/test_serve.py` | protocol, chat, detokenizer, scheduler, device, reference-adapter (stub) and HTTP checks → `tests/result-serve.json` |
| `tests/test_service.py` | the session device, scheduler, HTTP and launcher on the stub session → `tests/result-service.json` |
| `tools/make_release.py` | the researcher release on ALCF: code, artifact, plan, venv, model link, permissions, a clean-environment check |

## Run

```
python -m serve.server --model MODEL_DIR --device wafer --plan PLAN --artifact ARTIFACT --max-hold 2h \
    --api-key-file KEY_FILE [--record DIR] [--allow-reload] [--idle-release 30m]
python -m serve.server --model MODEL_DIR --device stub [--stub-reply echo] [--stub-speed 0]
python -m serve.server --model MODEL_DIR --device mock --slots 4 --port 8000
python -m serve.server --model MODEL_DIR --device reference --slots 1 --port 8000 \
    --reference .../reference --tensors .../tensors.json     # torch, ~25 GB, 10-35 s per token
python3 tests/test_serve.py --model MODEL_DIR                 # ~2 s, no torch
python3 tests/test_service.py --model MODEL_DIR               # ~20 s, the stub session, no torch, no SDK
```

## The resident CS-3 session (`--device wafer` / `stub`)

`serve_session` in serve/server.py is the launcher. It goes through these steps:

1. The HTTP server starts first; requests get 503 `loading` with the latest load step until the session is ready.
2. `host.session.open_session` takes a CS-3 through the cluster queue and loads the program and the weights, in
   the main thread.
3. `SessionDevice.run()` serves. Idle time is unbounded, and a heartbeat goes to the log every `--heartbeat`
   seconds, so a log watchdog (framework/tools/alcf_job.py) sees progress.
4. It stops at `--max-hold` (counted from ready, checked between requests), after `--idle-release`, on
   SIGTERM / SIGINT / SIGHUP, or on a device error. Then the scheduler fails what is pending and `session.close()`
   releases the system.

A repeat of a signal within 5 s is ignored (`timeout` and job runners deliver one twice). A later one exits at
once, and the cluster frees the job in a few minutes.

SessionDevice maps the protocol onto turns:

* ADMIT starts a new conversation: `session.new_conversation()`. On rc1 that is a reload, which happens only
  with `--allow-reload`; without it the request fails with an explaining ERROR.
* PROMPT ids queue up. The first must be `session.pending_token`, which the session feeds itself.
* DECODE runs `session.turn()`. Tokens become entries the moment they are logged; progress Tokens become count-0
  entries.
* STOP calls `session.stop_turn()` from the scheduler's thread. The wafer stops after the current pass, and
  every token it made is still reported, so the scheduler's history mirror stays exact.

The scheduler sends the whole prompt at once (`prefill_window = None`). A history is reused only if the new
prompt continues with the token the last turn ended on (`continues_from_last_token`). The done event waits for
the device's final record, which carries the wafer's timings (`reports_turn_info`):

* prefill: the corner's pass-to-pass TSC differences from pass 1 to the first token, scaled by n / (n - 1),
  since pass 0 has no earlier TSC;
* decode: tokens 2..n over their passes;
* the context used and left.

The server adds them to the last chunk, the usage chunk and non-streamed responses as `timings`, `context` and
`server` (hold left). Status notes (a reload) and prefill progress (every 1,024 positions) go to streams as SSE
comments.

On the stub (`tests/test_service.py`): three resident turns prefill only their new tokens. A
different conversation resets on chip. A clipped reply leaves 0 context left, and the next request gets 400
`context_length_exceeded`. A stop string and a cancel stop the wafer within a few passes. A reload build fails
or reloads as configured. `/v1/responses` with `previous_response_id` reuses the resident conversation (cached
tokens > 0). The launcher answers 503 while loading, idles with heartbeats, and exits cleanly on SIGTERM (idle
and mid-reply), at `--max-hold` and at `--idle-release`.

`MODEL_DIR` needs `tokenizer.json`, `chat_template.jinja`, `generation_config.json`
(and the shards for `reference`). The server binds 127.0.0.1 by default; a website
reaches it through a tunnel. CORS is open. Mock options: `--pass-ms` (1.5),
`--mock-reply canned|echo|seeded`.

Requests: `messages` (text only), `max_tokens` / `max_completion_tokens`, `stream`,
`stream_options.include_usage`, `stop` (a string or a list), and
`chat_template_kwargs` (`enable_thinking`, `preserve_thinking`, `reasoning_effort`).
Decoding is greedy. `temperature`, `top_p` and the other sampling fields are
accepted and ignored, and responses say so in `"sampling": "greedy"`,
`"ignored_params"` and the `X-Sampling` header. `usage.prompt_tokens_details.cached_tokens`
is the reused resident history. `n > 1`, `tools` and images are rejected with 400.

## Device interface

In the release, `SessionDevice` implements this interface with one slot, and the mock and reference devices
implement it for the tests. A multi-slot wafer driver behind it is the design of [serving.md](serving.md) and
is not part of the release.

```
slots, eos_ids, max_context
submit(commands)          list of protocol.Command; nonblocking; applied in order at pass boundaries
poll(timeout) -> [Result] decoded result records in pass order; [] on timeout
stats() -> dict, close()
```

The scheduler calls `submit` and `poll` from a single thread, so the driver can do
its memcpy stream I/O inside them (send queued commands, then read result records).
Commands: `ADMIT`, `PROMPT slot pos ids`, `DECODE slot max_new max_ctx`, `STOP`,
`PARK handle`, `RESUME handle`. The semantics are in the `protocol.py` docstring.
The scheduler relies on four things:

1. Every slot in a pass gets an entry, including prefill-only slots (count 0), and
   the entry carries the slot's cache length. The host's prefill window (512 ids
   outstanding per slot) advances on these entries.
2. Every DECODE ends with exactly one entry with a nonzero stop code (EOS, LENGTH,
   STOPPED, CONTEXT, ERROR), also after a STOP.
3. The cache convention: the last emitted token is never fed back. So after the
   final entry the cache holds prompt + emitted[:-1], and the reported cache length
   says how much. The host mirrors the resident history as
   `(prompt + emitted)[:position]`.
4. The device holds the last prompt id until DECODE arrives, because its output is
   the first token.

A PROMPT whose `pos` disagrees with the slot's length is an ERROR, which is never a
silent desync. After an ERROR the slot ignores PROMPT and DECODE until the next
ADMIT.

Pass policy of the mock (and the multi-slot wafer policy of [serving.md](serving.md)):
* A pass has at most 4 positions.
* Each decoding slot gets 1 position, round robin.
* Prompt positions fill the rest.
* A lone decoding slot with nothing to prefill gets 3 tokens per pass (the MTP
  stand-in).

## Results (a 28-core Linux node, `taskset -c 0-3`)

`tests/test_serve.py`: 11 checks passed and 1 skipped (the real reference, because
only 10 GB of RAM was free). Highlights:
* `sunny_morning` renders to its 28 `prompt_ids` exactly.
* A second turn carrying the reference reply re-tokenizes as turn 1 + reply ids. A
  resident slot would prefill 20 of 86 tokens.
* Five concurrent requests on two slots: right texts, 3 evictions, overlapping
  streams.
* Multi-turn on the mock: turn 2 prefilled 18 of 42 prompt tokens (counted on the
  device). After LRU eviction the next turn re-prefilled all 62.
* The reference adapter over a stub layer device prefilled one position per call.
  Its second turn ran 18 forward calls (17 suffix positions + 1 decode step), not 48.

HTTP throughput with the mock at 1.5 ms per pass (a one-off benchmark, 2161-token
replies):

| Streams | Per stream | Aggregate | Ideal |
|---|---|---|---|
| 1 | 1878 tok/s | 1820 tok/s | 2000 tok/s |
| 4 | 629 tok/s | 2490 tok/s | 2667 tok/s |

The gap from ideal is the mock's own thread pacing under the GIL (1.6 ms passes),
not the HTTP path. Time to first token over HTTP is about 7.5 ms for a 15-token
prompt: about 5.5 ms of mock prefill plus about 2 ms of HTTP. TCP_NODELAY matters
here: with Nagle on, SSE events stall behind delayed ACKs.

## Open issues

* **Parking is not used.** Eviction is drop-and-re-prefill. PARK/RESUME exist
  in the protocol and the devices (tested on the mock) but the scheduler does not
  use them. Re-prefill costs about 0.4 s per 1K tokens on the wafer, against about
  1 s per parked conversation (GDN state + KV pages) by copy mode. So parking pays
  off only beyond a few K tokens, and a host-memory budget for parked states is
  needed.
* **No preemption.** A long generation holds its slot until it finishes, and the
  queue is FIFO behind it. `max_tokens` (default 2048) is the only bound.
* **Stop strings lose the cache.** The device has already fed tokens past a stop
  string, and GDN state cannot be rewound. The next turn's prompt (with the
  truncated reply) then does not extend the resident history, and the slot
  re-prefills. EOS and max_tokens finishes keep it. This needs a wafer-side
  rollback or a snapshot, or matching stop strings on the wafer.
* **Re-tokenization drift.** Reuse needs the re-rendered reply to tokenize to the
  same ids. That holds for the reference reply and the mock, but it is not
  guaranteed: a mismatch only costs a full prefill. Assistant content is `|trim`med
  by the template, so a reply ending in whitespace always misses.
* **Thinking mode** (`enable_thinking: true`) streams `<think>…</think>` inline:
  there is no `reasoning_content` split and no tool-call parser.
* **Blocking device call.** The scheduler thread blocks in `device.poll` for up to
  5 ms when busy, which is also the admission latency for new requests under load.
  A wafer driver whose poll blocks longer should wake on `submit`.
* **Threads, not asyncio.** One thread per HTTP connection is fine for tens of
  clients. Thousands of idle connections would need asyncio streams; the scheduler
  interface stays the same.
* **The real reference device is tested only through a stub.** The adapter's run
  with the real reference is `tests/test_serve.py --reference DIR --tensors FILE`.
  It needs ≥ 30 GB of free RAM and checks the first 3 sunny_morning ids; the
  recorded result skipped it.
