"""OpenAI-compatible HTTP server, and the launcher of the resident CS-3 session (the CS-3 user node has
no pypi, so this is the stdlib's ThreadingHTTPServer).

    python -m serve.server --model MODEL_DIR --device wafer --plan PLAN --artifact ARTIFACT --max-hold 2h
    python -m serve.server --model MODEL_DIR --device stub     # the same session API, no hardware
    python -m serve.server --model MODEL_DIR --device mock --slots 4
    python -m serve.server --model MODEL_DIR --device reference --slots 1 --reference ... --tensors ...

Endpoints (all need `Authorization: Bearer KEY` when an API key is set):
    POST /v1/chat/completions   messages, max_tokens (or max_completion_tokens), stream,
                                stream_options.include_usage, stop, chat_template_kwargs
    POST /v1/responses          the Responses API on the same path (serve/responses.py)
    GET  /v1/models
    GET  /health                state (loading / ready / closing), hold time, scheduler and device counters
    POST /v1/conversation/reset (an extension; no body needed) clear the conversation on the chip: the reset
                                queues behind any reply running or queued, then the wafer's conversation is
                                cleared (session.new_conversation; the weights stay loaded, the CS-3 stays held)
                                and it answers {"object": "conversation.reset", "status": "cleared",
                                "context": {used, max, left}, "waited_s", "server"}; 503 while loading or closing
                                (code "loading" / "closing"), 500 "reset_failed" if the wafer cannot reset

Greedy decoding only (the wafer's head is an argmax): temperature, top_p and the other sampling
fields are accepted so stock clients work, and ignored; every response says so in "sampling":
"greedy", "ignored_params" and "warning" (and an X-Sampling header). Streaming uses SSE
`chat.completion.chunk` events in OpenAI's format, ending with `data: [DONE]`; status lines (a program
reload, prefill progress of a long prompt) come as SSE comments (": status ...", ": prefill a/b"),
which OpenAI clients skip. The last chunk (the one with finish_reason), the usage chunk and a
non-streamed completion carry two extensions:
    "timings":  ttft_s / queue_s / total_s (host), prompt_cached, and from the wafer's corner TSC (749 MHz):
                prompt_positions, prefill_s, prefill_tok_s, generated, decode_s, decode_tok_s; a verify
                (MTP) turn adds mtp_tokens_per_pass (its acceptance E)
    "context":  used / max / left positions of the resident conversation
and "server": the CS-3 hold time left.

The wafer and stub devices are resident sessions (host/session.py) behind serve/session_device.py:
one conversation stays on the chip between requests, and a request whose messages extend it prefills
only the new tokens. The launcher (serve_session) runs every session call in the main thread:
  1. the HTTP server starts first (requests get 503 "loading" with the load's progress until ready);
  2. the session opens: a CS-3 through the cluster's queue, the program and the weights (10-40 min);
  3. the device loop serves requests and heartbeats to the log while idle; while it is in use it stays up;
  4. it ends after --idle-release without use (default 30 min; use = a request queued or running, so the
     clock restarts when the last one finishes), on SIGTERM / SIGINT / SIGHUP (`qwen38 stop`, Ctrl-C), on a
     device error, or at --max-hold if one is set (off by default; counted from ready, a reply in progress
     finishes first); the session is then closed, which releases the system. A second signal more than 5 s
     later exits at once (the cluster then frees the job by itself in a few minutes).
Bind 127.0.0.1 (the default) and reach the server through an SSH port forward.
"""
import argparse
import hmac
import json
import os
import re
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                    # python serve/server.py works like python -m serve.server
    sys.path.insert(0, str(ROOT))

from serve.chat import ChatFormatter  # noqa: E402
from serve.responses import EventStream, ResponsesAdapter, ResponsesError, new_ids, response_object  # noqa: E402
from serve.scheduler import ContextLengthExceeded, QueueFull, Scheduler  # noqa: E402

IGNORED = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
           "repetition_penalty", "seed", "logit_bias")
SAMPLING_WARNING = "this server decodes greedily (argmax on the wafer); sampling parameters are ignored"
TEMPLATE_OPTIONS = ("enable_thinking", "preserve_thinking", "reasoning_effort")
ROLES = ("system", "user", "assistant", "tool")
DEFAULT_MODEL_NAME = "Qwen3.8-27B-FP8"
MOCK_TEXT = ("Hello from the mock wafer. This reply is canned and streamed token by token, "
             "so the website and the scheduler can be tested without the CS-3.")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def seconds(text):
    """'2h', '90m', '45s' or a number of seconds -> seconds."""
    m = re.fullmatch(r"\s*([0-9.]+)\s*([hms]?)\s*", str(text))
    if not m:
        raise argparse.ArgumentTypeError(f"not a duration: {text!r} (e.g. 2h, 90m, 3600)")
    return float(m.group(1)) * {"h": 3600, "m": 60, "s": 1, "": 1}[m.group(2)]


def duration(s):
    """'45 s', '30 min', '2.5 h'."""
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min" if s < 7200 else f"{s / 3600:.1f} h"


CLUSTER_ERROR = ("the CS-3 service returned UNAVAILABLE (503); this is a cluster-side error, not the engine; "
                 "retry in a few minutes")


def explain(exc):
    """A failure in plain words: the cluster's appliance service being unavailable (gRPC UNAVAILABLE, HTTP 503)
    is not the engine's fault and usually passes; anything else is reported as it is."""
    text = f"{type(exc).__name__}: {exc}"
    if "UNAVAILABLE" in text or "status: 503" in text:
        return CLUSTER_ERROR
    return text


def _round(v, nd=3):
    return round(v, nd) if isinstance(v, float) else v


class ApiError(Exception):
    def __init__(self, status, message, kind="invalid_request_error", code=None, headers=None):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind
        self.code, self.headers = code, headers or {}

    def body(self):
        return dict(error=dict(message=self.message, type=self.kind, code=self.code or self.status))


class ServerState:
    """Where the server is in its life: loading -> ready -> closing -> closed, the idle release and the
    optional maximum hold. Thread-safe enough for its readers (single writer: the main thread).
    `busy()` says whether a request is queued or running: that is use, so the idle clock restarts when the
    last request finishes."""

    def __init__(self, max_hold_s=None, idle_release_s=0.0, busy=None):
        self.phase, self.message = "ready", ""
        self.t_start = time.monotonic()
        self.t_ready = None
        self.max_hold_s, self.idle_release_s = max_hold_s, idle_release_s
        self.busy = busy or (lambda: False)
        self.t_last_use = time.monotonic()
        self.stop_reason = None
        self.info = {}

    def note(self, msg):
        """A load / session log line: logged, and the latest is shown by /health and 503 answers."""
        self.message = str(msg)
        log(msg)

    def set_phase(self, phase, message=None):
        self.phase = phase
        if message is not None:
            self.note(message)
        if phase == "ready":
            self.t_ready = self.t_last_use = time.monotonic()

    def hold_left(self):
        if self.max_hold_s is None or self.t_ready is None:
            return None
        return self.max_hold_s - (time.monotonic() - self.t_ready)

    def touch(self):
        self.t_last_use = time.monotonic()

    def idle_s(self):
        """Seconds without use (no request queued or running) since ready, or None before ready."""
        if self.t_ready is None:
            return None
        if self.busy():
            self.touch()
        return time.monotonic() - self.t_last_use

    def should_stop(self):
        """The device loop's exit test (checked between requests)."""
        left, idle = self.hold_left(), self.idle_s()
        if left is not None and left <= 0:
            self.stop_reason = f"the maximum hold time ({duration(self.max_hold_s)}) is over"
        elif self.idle_release_s and idle is not None and idle > self.idle_release_s:
            self.stop_reason = f"not used for {duration(self.idle_release_s)} (--idle-release)"
        return self.stop_reason is not None

    def snapshot(self):
        left, idle = self.hold_left(), self.idle_s()
        release_in = (max(0.0, self.idle_release_s - idle) if self.idle_release_s and idle is not None else None)
        return dict(phase=self.phase, message=self.message, uptime_s=round(time.monotonic() - self.t_start, 1),
                    ready_s=round(time.monotonic() - self.t_ready, 1) if self.t_ready else None,
                    idle_s=None if idle is None else round(idle, 1), idle_release_s=self.idle_release_s or None,
                    idle_release_in_s=None if release_in is None else round(release_in, 1),
                    max_hold_s=self.max_hold_s, hold_left_s=None if left is None else round(max(0.0, left), 1),
                    stop_reason=self.stop_reason, **self.info)


class ChatService:
    """OpenAI request validation and response objects, independent of the HTTP plumbing."""

    def __init__(self, scheduler, formatter, model_name=DEFAULT_MODEL_NAME, default_max_tokens=2048,
                 device_kind="mock", request_timeout=600.0, state=None):
        self.scheduler = scheduler
        self.formatter = formatter
        self.model_name = model_name
        self.default_max_tokens = default_max_tokens
        self.device_kind = device_kind
        self.request_timeout = request_timeout
        self.state = state or ServerState()
        self.responses = ResponsesAdapter()
        self.started = int(time.time())

    def attach(self, scheduler):
        self.scheduler = scheduler

    def _available(self):
        st = self.state
        if st.phase == "loading":
            raise ApiError(503, f"the model is loading onto the CS-3 ({st.message}); try again in a few minutes",
                           "server_loading", "loading", headers={"Retry-After": "30"})
        if st.phase != "ready" or self.scheduler is None or (st.hold_left() is not None and st.hold_left() <= 0):
            raise ApiError(503, f"the server is shutting down ({st.stop_reason or st.phase}); the CS-3 is being "
                           "released", "server_closing", "closing")
        st.touch()

    @staticmethod
    def _messages(raw):
        """Keep the fields the template reads; text-only content (no vision tower here)."""
        if not isinstance(raw, list) or not raw:
            raise ApiError(400, "messages must be a non-empty list")
        out = []
        for m in raw:
            if not isinstance(m, dict) or m.get("role") not in ROLES:
                raise ApiError(400, f"each message needs a role in {ROLES}")
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if not isinstance(part, dict) or part.get("type", "text") != "text" or not isinstance(part.get("text"), str):
                        raise ApiError(400, "only text content parts are supported")
                    parts.append(dict(type="text", text=part["text"]))
                content = parts
            elif content is not None and not isinstance(content, str):
                raise ApiError(400, "content must be a string or a list of text parts")
            msg = dict(role=m["role"], content=content)
            if isinstance(m.get("reasoning_content"), str):
                msg["reasoning_content"] = m["reasoning_content"]
            out.append(msg)
        return out

    def prepare(self, body):
        """Validate a /v1/chat/completions body; returns (Request, options)."""
        if not isinstance(body, dict):
            raise ApiError(400, "body must be a JSON object")
        self._available()
        messages = self._messages(body.get("messages"))
        if body.get("n", 1) != 1:
            raise ApiError(400, "n must be 1")
        if body.get("tools"):
            raise ApiError(400, "tools are not supported yet (no tool-call parser)")
        max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
        if max_tokens is None:
            max_tokens = self.default_max_tokens
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ApiError(400, "max_tokens must be a positive integer")
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        if not isinstance(stop, list) or len(stop) > 16 or not all(isinstance(s, str) for s in stop):
            raise ApiError(400, "stop must be a string or a list of up to 16 strings")
        kwargs = body.get("chat_template_kwargs") or {}
        if not isinstance(kwargs, dict) or set(kwargs) - set(TEMPLATE_OPTIONS):
            raise ApiError(400, f"chat_template_kwargs may only set {TEMPLATE_OPTIONS}")
        try:
            prompt_ids = self.formatter.prompt_ids(messages, **kwargs)
        except ValueError as exc:                  # the template's raise_exception
            raise ApiError(400, f"chat template: {exc}")
        stream_options = body.get("stream_options") or {}
        options = dict(stream=bool(body.get("stream", False)),
                       include_usage=bool(isinstance(stream_options, dict) and stream_options.get("include_usage")),
                       ignored=[k for k in IGNORED if k in body],
                       id="chatcmpl-" + uuid.uuid4().hex[:24], created=int(time.time()), messages=messages)
        try:
            req = self.scheduler.submit(prompt_ids, max_tokens, stop)
        except QueueFull as exc:
            raise ApiError(429, f"server busy: {exc}", "rate_limit_error")
        except ContextLengthExceeded as exc:
            raise ApiError(400, str(exc), code="context_length_exceeded")
        except ValueError as exc:
            raise ApiError(400, str(exc))
        return req, options

    # ---- response objects -----------------------------------------------------------------
    def _base(self, options, kind):
        return dict(id=options["id"], object=kind, created=options["created"], model=self.model_name)

    def _note(self, obj, options):
        obj["sampling"] = "greedy"
        if options["ignored"]:
            obj["ignored_params"] = options["ignored"]
            obj["warning"] = SAMPLING_WARNING
        return obj

    def metrics(self, info):
        """The "timings", "context" and "server" extensions of a finished request."""
        t, w, u = info.get("timing") or {}, info.get("wafer"), info["usage"]
        timings = dict(ttft_s=t.get("ttft_s"), queue_s=t.get("queue_s"), total_s=t.get("total_s"),
                       host_decode_tok_s=t.get("decode_tok_s"),
                       prompt_cached=u["prompt_tokens_details"]["cached_tokens"])
        if w:
            timings.update(clock=f"{w['clock']} ({w['clock_hz'] / 1e6:.0f} MHz)", prompt_positions=w["prompt_positions"],
                           prefill_s=w["prefill_s"], prefill_tok_s=w["prefill_tok_s"], generated=w["generated"],
                           decode_s=w["decode_s"], decode_tok_s=w["decode_tok_s"], finish=w["finish"])
            if w.get("mtp_tokens_per_pass") is not None:        # a verify (MTP) turn only
                timings["mtp_tokens_per_pass"] = w["mtp_tokens_per_pass"]
            context = dict(used=w["context_used"], max=w["context_max"], left=w["context_left"])
        else:
            mx = self.scheduler.max_context
            used = u["prompt_tokens"] + u["completion_tokens"] - 1
            context = dict(used=used, max=mx, left=mx - used)
        left = self.state.hold_left()
        return dict(timings={k: _round(v) for k, v in timings.items()}, context=context,
                    server=dict(device=self.device_kind, idle_release_s=self.state.idle_release_s or None,
                                hold_left_s=None if left is None else round(max(0.0, left))))

    def completion(self, options, text, info):
        obj = self._base(options, "chat.completion")
        obj["choices"] = [dict(index=0, message=dict(role="assistant", content=text),
                               logprobs=None, finish_reason=info["finish_reason"])]
        obj["usage"] = info["usage"]
        obj.update(self.metrics(info))
        return self._note(obj, options)

    def chunk(self, options, delta=None, finish_reason=None, first=False, info=None):
        obj = self._base(options, "chat.completion.chunk")
        obj["choices"] = [dict(index=0, delta=delta or {}, logprobs=None, finish_reason=finish_reason)]
        if info is not None:
            obj.update(self.metrics(info))
        return self._note(obj, options) if first else obj

    def usage_chunk(self, options, info):
        obj = self._base(options, "chat.completion.chunk")
        obj["choices"], obj["usage"] = [], info["usage"]
        obj.update(self.metrics(info))
        return obj

    def reset(self):
        """POST /v1/conversation/reset (module docstring)."""
        self._available()
        t0 = time.monotonic()
        try:
            r = self.scheduler.reset()
        except RuntimeError as exc:
            raise ApiError(500, str(exc), "server_error", "reset_failed")
        if not r.wait(self.request_timeout):
            raise ApiError(504, "the conversation reset timed out (a reply ahead of it is still running)",
                           "timeout_error")
        self.state.touch()
        if r.error:
            raise ApiError(500, f"the conversation could not be reset: {r.error}", "server_error", "reset_failed")
        left = self.state.hold_left()
        return dict(object="conversation.reset", status="cleared", context=r.result["context"],
                    waited_s=round((r.t_start or t0) - t0, 3),
                    server=dict(device=self.device_kind, idle_release_s=self.state.idle_release_s or None,
                                hold_left_s=None if left is None else round(max(0.0, left))))

    def models(self):
        mx = self.scheduler.max_context if self.scheduler else self.state.info.get("capacity")
        return dict(object="list", data=[dict(id=self.model_name, object="model", created=self.started,
                                              owned_by="cerebras-qwen38-perf", max_model_len=mx)])

    def health(self):
        snap = self.scheduler.snapshot() if self.scheduler else None
        failed = bool(snap and snap["failed"])
        status = "error" if failed else {"ready": "ok"}.get(self.state.phase, self.state.phase)
        return dict(status=status, model=self.model_name, device=self.device_kind, server=self.state.snapshot(),
                    scheduler=snap)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "qwen38-serve/1"
    # TCP_NODELAY: each SSE event is a small write; with Nagle on, the second one waits
    # for the client's delayed ACK (~40 ms on Linux) and the stream stutters.
    disable_nagle_algorithm = True
    MAX_BODY = 16 << 20

    @property
    def service(self):
        return self.server.service

    def log_message(self, fmt, *args):
        if not getattr(self.server, "quiet", False):
            log(f"{self.address_string()} {fmt % args}")

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, status, obj, headers=None):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Sampling", "greedy")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _error(self, exc):
        self._json(exc.status, exc.body(), exc.headers)

    def _authorized(self):
        key = getattr(self.server, "api_key", None)
        if not key:
            return True
        auth = self.headers.get("Authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("X-API-Key", "")
        if hmac.compare_digest(given.encode(), key.encode()):
            return True
        self._error(ApiError(401, "missing or wrong API key (Authorization: Bearer KEY)", "authentication_error",
                             "invalid_api_key"))
        return False

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self._authorized():
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            self._json(200, self.service.health())
        elif path == "/v1/models":
            self._json(200, self.service.models())
        else:
            self._error(ApiError(404, f"no route {self.path}", "not_found_error"))

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= self.MAX_BODY:
            raise ApiError(400 if n <= 0 else 413, "a JSON body with Content-Length is required")
        try:
            return json.loads(self.rfile.read(n))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, f"invalid JSON: {exc}")

    def do_POST(self):
        if not self._authorized():
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/v1/conversation/reset":
            try:
                if int(self.headers.get("Content-Length") or 0):
                    self._body()                     # read and ignored: the reset has no fields
                answer = self.service.reset()
            except ApiError as exc:
                answer = exc
            except Exception as exc:                 # a bug: answer anyway
                log(f"reset failed: {exc!r}")
                answer = ApiError(500, f"internal error: {exc!r}", "server_error")
            try:
                if isinstance(answer, ApiError):
                    self._error(answer)
                else:
                    self._json(200, answer)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True         # the client left (a second Ctrl-C): the reset ran anyway
            return
        if path not in ("/v1/chat/completions", "/v1/responses"):
            self._error(ApiError(404, f"no route {self.path}", "not_found_error"))
            return
        responses = path == "/v1/responses"
        try:
            body = self._body()
            if responses:
                try:
                    chat, messages = self.service.responses.chat_body(body)
                except ResponsesError as exc:
                    raise ApiError(400, str(exc))
                req, options = self.service.prepare(chat)
                options.update(messages=messages, store=body.get("store", True) is not False)
            else:
                req, options = self.service.prepare(body)
        except ApiError as exc:
            self._error(exc)
            return
        except Exception as exc:                     # a bug, not the client's fault: answer anyway
            log(f"prepare failed: {exc!r}")
            self._error(ApiError(500, f"internal error: {exc!r}", "server_error"))
            return
        try:
            if responses:
                self._responses(req, options)
            elif options["stream"]:
                self._stream(req, options)
            else:
                self._complete(req, options)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            req.cancel()
            self.close_connection = True

    def _collect(self, req):
        """Wait for a request's whole text: (text, done info), or None on timeout (cancelled)."""
        parts, deadline = [], time.monotonic() + self.service.request_timeout
        while True:
            event = req.next_event(timeout=max(0.0, deadline - time.monotonic()))
            if event is None:
                req.cancel()
                return None
            if event[0] == "delta":
                parts.append(event[1])
            elif event[0] == "done":
                return "".join(parts), event[1]

    def _complete(self, req, options):
        got = self._collect(req)
        if got is None:
            self._error(ApiError(504, "generation timed out", "timeout_error"))
            return
        text, info = got
        if info["finish_reason"] == "error":
            self._error(ApiError(500, info.get("error", "device error"), "server_error"))
        else:
            self._json(200, self.service.completion(options, text, info))
        self._log_done(req, info)

    def _chunk(self, data):
        self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _sse(self, obj, event=None):
        head = f"event: {event}\n".encode() if event else b""
        self._chunk(head + b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def _comment(self, text):
        self._chunk(b": " + " ".join(str(text).split()).encode() + b"\n\n")

    def _start_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Sampling", "greedy")
        self._cors()
        self.end_headers()

    def _events(self, req):
        """A request's events for a stream. Status and progress become SSE comments here, and a keepalive
        comment goes out every 15 s of silence; yields ("delta", text) and finally ("done", info), or
        ("timeout", None) after request_timeout."""
        deadline = time.monotonic() + self.service.request_timeout
        while True:
            event = req.next_event(timeout=15.0)
            if event is None:                        # keep tunnels and proxies from timing out
                if time.monotonic() > deadline:
                    req.cancel()
                    yield "timeout", None
                    return
                self._chunk(b": keepalive\n\n")
                continue
            kind, value = event
            if kind == "status":
                self._comment(f"status {value}")
            elif kind == "progress":
                self._comment(f"prefill {value['done']}/{value['total']}")
            else:
                yield kind, value
                if kind == "done":
                    return

    def _stream(self, req, options):
        svc = self.service
        self._start_stream()
        self._sse(svc.chunk(options, dict(role="assistant", content=""), first=True))
        for kind, value in self._events(req):
            if kind == "timeout":
                self._sse(ApiError(504, "generation timed out", "timeout_error").body())
            elif kind == "delta":
                self._sse(svc.chunk(options, dict(content=value)))
            else:
                info = value
                if info["finish_reason"] == "error":
                    self._sse(ApiError(500, info.get("error", "device error"), "server_error").body())
                else:
                    self._sse(svc.chunk(options, finish_reason=info["finish_reason"], info=info))
                    if options["include_usage"]:
                        self._sse(svc.usage_chunk(options, info))
                self._log_done(req, info)
        self._chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _responses(self, req, options):
        svc = self.service
        rid, iid = new_ids()
        extra = svc._note({}, options)
        if not options["stream"]:
            got = self._collect(req)
            if got is None:
                self._error(ApiError(504, "generation timed out", "timeout_error"))
                return
            text, info = got
            if options["store"] and info["finish_reason"] != "error":
                svc.responses.remember(rid, options["messages"], text)
            extra.update(svc.metrics(info))
            self._json(200, response_object(rid, iid, svc.model_name, options["created"], text, info, extra=extra))
            self._log_done(req, info)
            return
        events = EventStream(rid, iid, svc.model_name)
        self._start_stream()
        for kind, obj in events.start(extra):
            self._sse(obj, kind)
        for kind, value in self._events(req):
            if kind == "timeout":
                self._sse(dict(type="error", code="timeout", message="generation timed out"), "error")
            elif kind == "delta":
                for k, obj in events.delta(value):
                    self._sse(obj, k)
            else:
                info = value
                if options["store"] and info["finish_reason"] != "error":
                    svc.responses.remember(rid, options["messages"], "".join(events.text))
                extra.update(svc.metrics(info))
                for k, obj in events.finish(info, extra):
                    self._sse(obj, k)
                self._log_done(req, info)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _log_done(self, req, info):
        if getattr(self.server, "quiet", False):
            return
        t, u, w = info.get("timing", {}), info["usage"], info.get("wafer") or {}
        wafer = ""
        if w.get("decode_tok_s"):
            wafer = (f", wafer {w['decode_tok_s']:.1f} tok/s decode, prefill {w['prompt_positions']} in "
                     f"{w['prefill_s'] or 0:.3f} s, context {w['context_used']}/{w['context_max']}")
            if w.get("mtp_tokens_per_pass") is not None:
                wafer += f", MTP E {w['mtp_tokens_per_pass']:.2f}"
        log(f"request {req.id}: {info['finish_reason']}, prompt {u['prompt_tokens']} "
            f"(cached {u['prompt_tokens_details']['cached_tokens']}), completion {u['completion_tokens']}, "
            f"ttft {t.get('ttft_s', float('nan')):.3f} s{wafer}")


def make_server(service, host="127.0.0.1", port=8000, quiet=False, api_key=None):
    """A ThreadingHTTPServer bound to (host, port); port 0 picks a free one (tests)."""
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.service = service
    server.quiet = quiet
    server.api_key = api_key or None
    return server


def build_device(args, formatter):
    from serve import device
    if args.device == "reference":
        if args.slots != 1:
            raise SystemExit("--device reference has exactly one slot (--slots 1)")
        if not (args.reference and args.tensors):
            raise SystemExit("--device reference needs --reference and --tensors")
        log("loading the CPU reference (torch, ~25 GB RAM)...")
        return device.ReferenceSlotDevice.load(args.model, args.reference, args.tensors, threads=args.threads)
    if args.mock_reply == "echo":
        reply = device.echo_reply(formatter.encode("<|im_start|>user\n"), formatter.eos_ids[0])
    elif args.mock_reply == "seeded":
        reply = device.seeded_reply()
    else:
        reply = device.canned_reply(formatter.encode(args.mock_text))
    return device.MockDevice(slots=args.slots, reply=reply, pass_ms=args.pass_ms, eos_ids=formatter.eos_ids)


def api_key_of(a):
    """--api-key-file, else the QWEN38_API_KEY environment variable, else none (open server)."""
    if a.api_key_file:
        key = Path(a.api_key_file).expanduser().read_text().strip()
        if not key:
            raise SystemExit(f"{a.api_key_file} is empty")
        return key
    return os.environ.get("QWEN38_API_KEY") or None


class Signals:
    """SIGTERM / SIGINT / SIGHUP -> KeyboardInterrupt in the main thread (the session is closed in the
    launcher's finally). Another signal more than REPEAT_S later exits at once without a clean release;
    repeats within REPEAT_S are ignored (`timeout` and job runners often deliver one signal twice: to the
    process and to its group)."""

    REPEAT_S = 5.0

    def __init__(self):
        self.count, self.t_first = 0, None
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, self._handle)

    def _handle(self, signum, frame):
        name = signal.Signals(signum).name
        self.count += 1
        if self.count == 1:
            self.t_first = time.monotonic()
            raise KeyboardInterrupt(name)
        if time.monotonic() - self.t_first < self.REPEAT_S:
            log(f"{name} again: already releasing the CS-3 (send it again after {self.REPEAT_S:.0f} s to exit at once)")
            return
        log(f"{name} again: exiting now without a clean release (the cluster frees the job in a few minutes)")
        os._exit(130)


def open_backend(a, formatter, note):
    """The resident session of --device wafer or stub (host/session.py), opened in this (main) thread."""
    from host.session import open_session
    if a.device == "wafer":
        if not (a.plan and a.artifact):
            raise SystemExit("--device wafer needs --plan and --artifact")
        note(f"taking a CS-3 through the cluster queue and loading {Path(a.artifact).name} "
             "(the queue wait, then 10-40 min of program and weight load)")
        return open_session("wafer", plan=a.plan, artifact=a.artifact, model=a.model, log=note,
                            max_hold_s=a.max_hold, install_signals=False)
    from serve.device import echo_reply
    reply = (echo_reply(formatter.encode("<|im_start|>user\n"), formatter.eos_ids[0]) if a.stub_reply == "echo"
             else None)
    note("opening the stub session (no hardware; the rc1 wafer's timing)")
    return open_session("stub", reply=reply, speed=a.stub_speed, load_s=a.stub_load_s, reload_s=a.stub_reload_s,
                        capacity=a.stub_capacity, eos_ids=formatter.eos_ids, log=note, max_hold_s=a.max_hold)


def serve_session(a, formatter, key):
    """The launcher of a resident session (module docstring): HTTP first, then the load, then requests."""
    from serve.session_device import SessionDevice
    state = ServerState(max_hold_s=a.max_hold, idle_release_s=a.idle_release)
    sched_ref = []
    state.busy = lambda: bool(sched_ref) and sched_ref[0].busy()
    state.set_phase("loading")
    service = ChatService(None, formatter, a.model_name, a.max_tokens_default, device_kind=a.device, state=state,
                          request_timeout=a.request_timeout)
    server = make_server(service, a.host, a.port, quiet=a.quiet, api_key=key)
    http = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.5), name="http", daemon=True)
    http.start()
    log(f"listening on http://{a.host}:{server.server_address[1]} ({'API key required' if key else 'no API key'}); "
        f"releases the CS-3 after {duration(a.idle_release) if a.idle_release else 'never (--idle-release 0)'}"
        f" without use{f', or {duration(a.max_hold)} after ready' if a.max_hold else ''}")
    signals = Signals()
    session = scheduler = None
    code = 0
    try:
        t0 = time.monotonic()
        session = open_backend(a, formatter, state.note)
        device = SessionDevice(session, log=log, allow_reload=a.allow_reload, heartbeat_s=a.heartbeat,
                               record_dir=a.record)
        scheduler = Scheduler(device, formatter.detokenizer, eos_ids=formatter.eos_ids, log=log)
        sched_ref.append(scheduler)
        service.attach(scheduler)
        state.info = dict(capacity=session.capacity, backend=session.info.get("backend"),
                          reset=session.info.get("reset"), load_s=round(time.monotonic() - t0, 1))
        state.set_phase("ready", f"ready in {time.monotonic() - t0:.0f} s: {a.model_name} on {a.device}, "
                                 f"context {session.capacity} positions, new conversation "
                                 f"{'by reload' if session.info.get('reset') == 'reload' else 'on chip'}")
        device.run(should_stop=state.should_stop)
        log(f"stopping: {state.stop_reason or 'device loop ended'}")
    except KeyboardInterrupt as exc:
        state.stop_reason = f"signal {exc}" if str(exc) else "Ctrl-C"
        log(f"stopping: {state.stop_reason}")
    except Exception as exc:                          # a device or cluster error: report it, then release below
        state.stop_reason = explain(exc)
        log(f"stopping after an error: {state.stop_reason}")
        if state.stop_reason == CLUSTER_ERROR:
            log(f"(the error as raised: {type(exc).__name__}: {str(exc)[:300]})")
        code = 1
    finally:
        state.set_phase("closing")
        guard = threading.Timer(600.0, lambda: (log("release took over 10 min: exiting"), os._exit(3)))
        guard.daemon = True
        guard.start()
        if scheduler is not None:
            scheduler.close()
        if session is not None:
            session.close()                           # releases the CS-3
            log("CS-3 released" if a.device == "wafer" else "session closed")
        server.shutdown()
        server.server_close()
        state.set_phase("closed")
        guard.cancel()
        signals.count = 0
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, required=True, help="dir with tokenizer.json, chat_template.jinja, ...")
    p.add_argument("--device", choices=["wafer", "stub", "mock", "reference"], default="mock")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--api-key-file", help="file holding the API key clients must send (else $QWEN38_API_KEY)")
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    p.add_argument("--max-tokens-default", type=int, default=2048, help="a request's max_tokens when it sets none")
    p.add_argument("--request-timeout", type=seconds, default=3600.0,
                   help="give up on a request after this long (a reload on rc1 takes 15+ min)")
    p.add_argument("--quiet", action="store_true")
    g = p.add_argument_group("wafer / stub (a resident session)")
    g.add_argument("--plan", type=Path, help="wafer: plan.json of the closed-loop program")
    g.add_argument("--artifact", help="wafer: the compiled artifact (cs_*.tar.gz)")
    g.add_argument("--idle-release", type=seconds, default=1800.0,
                   help="release the CS-3 after this long without use, i.e. no request queued or running "
                        "(default 30m; 0: never, not for the shared cluster)")
    g.add_argument("--max-hold", type=seconds, default=None,
                   help="also release it this long after the server is ready, in use or not (default: no limit)")
    g.add_argument("--allow-reload", action="store_true",
                   help="rc1 only: a new conversation reloads the program (10-40 min) instead of failing")
    g.add_argument("--heartbeat", type=seconds, default=60.0, help="status line to the log while idle")
    g.add_argument("--record", type=Path, help="write every conversation's turns (ids, timings) to this directory: "
                                               "the input of tests/long_oracle.py --run (serve/record.py)")
    g.add_argument("--stub-reply", choices=["canned", "echo"], default="canned")
    g.add_argument("--stub-speed", type=float, default=1.0, help="stub: 1 = the rc1 wafer's pace, 0 = instant")
    g.add_argument("--stub-load-s", type=float, default=1.0)
    g.add_argument("--stub-reload-s", type=float, default=0.0, help="stub: > 0 behaves like rc1 (reset by reload)")
    g.add_argument("--stub-capacity", type=int, default=18496)
    g.add_argument("--mode", help=argparse.SUPPRESS)           # tools/alcf_job.py appends --mode hw
    g = p.add_argument_group("mock / reference")
    g.add_argument("--slots", type=int, default=4)
    g.add_argument("--max-context", type=int, default=131072)
    g.add_argument("--pass-ms", type=float, default=1.5, help="mock: simulated pass time")
    g.add_argument("--mock-reply", choices=["canned", "echo", "seeded"], default="canned")
    g.add_argument("--mock-text", default=MOCK_TEXT)
    g.add_argument("--reference", type=Path, help="reference: models/qwen38-singlewse/reference of github.com/lingzhi227/csl-llm-sdk")
    g.add_argument("--tensors", type=Path, help="reference: configs/tensors.json")
    g.add_argument("--threads", type=int, default=4, help="reference: torch threads")
    a = p.parse_args()
    if a.max_hold is not None and a.max_hold <= 0:
        p.error("--max-hold must be positive")
    if a.device in ("wafer", "stub") and not a.idle_release:
        log("warning: --idle-release 0: the CS-3 stays held until you stop the server (the systems are shared)")

    formatter = ChatFormatter(a.model)
    key = api_key_of(a)
    if a.device in ("wafer", "stub"):
        return serve_session(a, formatter, key)

    dev = build_device(a, formatter)
    scheduler = Scheduler(dev, formatter.detokenizer, eos_ids=formatter.eos_ids, max_context=a.max_context, log=log)
    service = ChatService(scheduler, formatter, a.model_name, a.max_tokens_default, device_kind=a.device)
    server = make_server(service, a.host, a.port, quiet=a.quiet, api_key=key)
    log(f"serving {a.model_name} ({a.device} device, {dev.slots} slots) on http://{a.host}:{server.server_address[1]}")

    def terminate(signum, frame):                # SIGTERM (kill, job runners) shuts down like Ctrl-C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        log("shutting down")
    finally:
        server.server_close()
        scheduler.close()
        dev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
