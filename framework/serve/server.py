"""OpenAI-compatible HTTP server in front of one resident conversation on a CS-3 (standard library only, model independent).

    POST /v1/chat/completions     messages, tools, max_tokens | max_completion_tokens, reasoning_effort, stream, stream_options.include_usage
    GET  /v1/models
    GET  /health                  state (loading, ready, closing), queue, context, idle time
    POST /v1/conversation/reset   clear the conversation on the wafer

Requests run one at a time, in order. Decoding is greedy (the argmax is on the wafer): sampling parameters are accepted and ignored, and
every response says so ("sampling": "greedy"). The model's reasoning comes in the field `reasoning` of the message or delta. The last
chunk and the plain completion carry two extensions:
    timings   prompt_tokens, cached_tokens, prefill_s, decode_s, decode_tok_s (all from the wafer's clock), first_token_s, total_s (host, from the request on)
    context   used, max, left

Threads: HTTP threads parse and wait; the thread that called `serve` owns the device and runs every call to it. The server starts before
the device is loaded (requests get 503 until then). It ends after --idle-release without use, at --max-hold, on SIGTERM, SIGINT or SIGHUP,
or on a device error, and always closes the device, which releases the CS-3.
"""
import hmac
import json
import queue
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from framework.serve.session import ContextFull, Session

IGNORED = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed", "logit_bias")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", file=sys.stderr, flush=True)


class ApiError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.code = status, code or {400: "invalid_request", 401: "unauthorized", 404: "not_found", 503: "unavailable"}.get(status)


class Job:
    """One request for the device thread. Its events: ("delta", channel, text), ("done", info), ("error", ApiError)."""

    def __init__(self, kind, ids=(), max_new=0, reply=None):
        self.kind, self.ids, self.max_new, self.reply = kind, ids, max_new, reply
        self.events, self.t0, self.gone = queue.Queue(), time.monotonic(), False
        self.timings = {}                              # what a service adds to the reply's `timings`; the time of the first token goes there too


class Service:
    """chat: prompt(messages, tools, reasoning_effort) -> ids; reply() -> parser with push(ids) -> [(channel, text)], text(channel),
    tool_calls(), finish; channels "final" and others (reasoning)."""

    def __init__(self, chat, name, default_max=4096, record=None):
        self.chat, self.name, self.default_max, self.record = chat, name, default_max, record
        self.state, self.note = "loading", "starting"
        self.jobs, self.busy = queue.Queue(), False
        self.session = None
        self.last_use = self.started = time.monotonic()
        self.served = 0

    # ---- HTTP side ----
    def check_ready(self):
        if self.state != "ready":
            raise ApiError(503, f"the server is {self.state}: {self.note}", self.state)

    def job(self, body) -> Job:
        self.check_ready()
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ApiError(400, "messages must be a non-empty list")
        n = body.get("max_completion_tokens") or body.get("max_tokens") or self.default_max
        if not isinstance(n, int) or n < 1:
            raise ApiError(400, "max_tokens must be a positive integer")
        try:
            ids = self.chat.prompt([clean(m) for m in msgs], body.get("tools"), body.get("reasoning_effort") or "medium")
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ApiError(400, f"cannot render the messages: {e}") from e
        if len(ids) >= self.session.e.max_positions:
            raise ApiError(400, f"the prompt has {len(ids)} tokens, the wafer holds {self.session.e.max_positions}", "context_length_exceeded")
        j = Job("chat", ids, n, self.chat.reply())
        self.jobs.put(j)
        return j

    def health(self):
        s = self.session
        ctx = dict(used=len(s.resident), max=s.e.max_positions, left=s.e.max_positions - len(s.resident)) if s else None
        return dict(status=self.state, message=self.note, model=self.name, busy=self.busy, queued=self.jobs.qsize(), served=self.served,
                    context=ctx, idle_s=round(0 if self.busy else time.monotonic() - self.last_use, 1), up_s=round(time.monotonic() - self.started, 1))

    # ---- device side ----
    def run(self, job: Job):
        if job.gone:                                   # the client left while the request was queued
            return
        if job.kind == "reset":
            self.session.reset()
            job.events.put(("done", self.health()["context"]))
            return
        r = job.reply

        def push(ids):
            job.timings.setdefault("first_token_s", round(time.monotonic() - job.t0, 4))
            for channel, text in r.push(ids):
                job.events.put(("delta", channel, text))

        try:
            info = self.session.generate(job.ids, job.max_new, push, lambda: job.gone)
        except ContextFull as e:
            job.events.put(("error", ApiError(400, str(e), "context_length_exceeded")))
            return
        self.served += 1
        if self.record:                                # for the gate: what the wafer was given and what it answered
            with open(self.record, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(prompt=list(job.ids), generated=info.tokens, cached=info.cached, guesses=info.guesses, decode_s=info.decode_s,
                                        prefill_s=info.prefill_s)) + "\n")
        job.events.put(("done", info))
        log(f"request: {info.prompt} prompt tokens ({info.cached} cached), {info.generated} generated, prefill {info.prefill_s:.3f} s, "
            f"{info.decode_tok_s or 0:.0f} tok/s, {info.guesses[1]} of {info.guesses[0]} guesses right, {info.finish}, {info.positions} resident")

    def loop(self, stop, idle_release, max_hold):
        while not stop.is_set():
            now = time.monotonic()
            if idle_release and now - self.last_use > idle_release:
                return f"no use for {idle_release:.0f} s"
            if max_hold and now - self.started > max_hold:
                return f"held for {max_hold:.0f} s"
            try:
                job = self.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            self.busy = True
            try:
                self.run(job)
            except Exception as e:
                job.events.put(("error", ApiError(500, f"device error: {type(e).__name__}: {e}", "device_error")))
                raise
            finally:
                self.busy, self.last_use = False, time.monotonic()
        return "stopped by a signal"


def clean(m):
    """A message as the chat template expects it."""
    if not isinstance(m, dict) or "role" not in m:
        raise ApiError(400, "every message needs a role")
    c = m.get("content")
    if isinstance(c, list):
        if any(p.get("type") not in ("text", "input_text", "output_text") for p in c):
            raise ApiError(400, "only text content is supported")
        c = "".join(p["text"] for p in c)
    out = dict(role=m["role"], content=c or "")
    if m.get("tool_calls"):
        calls = []
        for t in m["tool_calls"]:
            f = t["function"]
            calls.append(dict(type="function", function=dict(name=f["name"], arguments=json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"])))
        out = dict(role=m["role"], tool_calls=calls)
        if m.get("reasoning") or c:
            out["thinking"] = m.get("reasoning") or c
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    service: Service = None
    key = None

    def log_message(self, fmt, *args): pass

    def send(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def fail(self, e: ApiError):
        self.send(e.status, dict(error=dict(message=str(e), type="invalid_request_error" if e.status < 500 else "server_error", code=e.code)))

    def allowed(self):
        if self.key and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), b"Bearer " + self.key.encode()):
            raise ApiError(401, "wrong or missing API key")

    def do_GET(self):
        try:
            self.allowed()
            if self.path == "/health":
                self.send(200, self.service.health())
            elif self.path == "/v1/models":
                self.send(200, dict(object="list", data=[dict(id=self.service.name, object="model", owned_by="local")]))
            else:
                raise ApiError(404, f"no such path: {self.path}")
        except ApiError as e:
            self.fail(e)

    def do_POST(self):
        streaming = False
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.allowed()
            if self.path == "/v1/conversation/reset":
                self.service.check_ready()
                job = Job("reset")
                self.service.jobs.put(job)
                kind, *v = job.events.get()
                if kind == "error":
                    raise v[0]
                return self.send(200, dict(object="conversation.reset", status="cleared", context=v[0]))
            if self.path != "/v1/chat/completions":
                raise ApiError(404, f"no such path: {self.path}")
            try:
                body = json.loads(raw)
            except ValueError as e:
                raise ApiError(400, f"not JSON: {e}") from e
            job = self.service.job(body)
            streaming = bool(body.get("stream"))
            try:
                (self.stream if streaming else self.complete)(job, body)
            finally:
                job.gone = True                        # answered, or the client left: then the turn ends at its next token
        except ApiError as e:
            if not streaming:
                self.fail(e)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---- responses ----
    def base(self, job, body, kind):
        out = dict(id=f"chatcmpl-{id(job):x}{uuid.uuid4().hex[:8]}", object=kind, created=int(time.time()), model=self.service.name, sampling="greedy")
        ignored = [k for k in IGNORED if body.get(k) is not None]
        if ignored:
            out["ignored_params"] = ignored
        return out

    def summary(self, job, info):
        calls = job.reply.tool_calls()
        reason = "tool_calls" if calls else "stop" if info.finish == "stop" else "length"
        usage = dict(prompt_tokens=info.prompt, completion_tokens=info.generated, total_tokens=info.prompt + info.generated,
                     prompt_tokens_details=dict(cached_tokens=info.cached))
        top = self.service.session.e.max_positions
        ext = dict(timings=dict(prompt_tokens=info.prompt, cached_tokens=info.cached, prefill_s=round(info.prefill_s, 5), decode_s=round(info.decode_s, 5),
                                decode_tok_s=round(info.decode_tok_s, 1) if info.decode_tok_s else None, total_s=round(time.monotonic() - job.t0, 4), **job.timings),
                   context=dict(used=info.positions, max=top, left=top - info.positions))
        calls = [dict(index=i, id=f"call_{uuid.uuid4().hex[:16]}", type="function", function=dict(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
        return reason, usage, ext, calls

    def complete(self, job, body):
        while True:
            kind, *v = job.events.get()
            if kind == "error":
                raise v[0]
            if kind == "done":
                break
        reason, usage, ext, calls = self.summary(job, v[0])
        msg = dict(role="assistant", content=job.reply.text("final"), reasoning=job.reply.text("analysis"))
        if calls:
            msg["tool_calls"] = [{k: x for k, x in c.items() if k != "index"} for c in calls]
        self.send(200, dict(self.base(job, body, "chat.completion"), choices=[dict(index=0, message=msg, finish_reason=reason)], usage=usage, **ext))

    def stream(self, job, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        base = self.base(job, body, "chat.completion.chunk")

        def event(obj):
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

        def chunk(delta, reason=None, **more):
            event(dict(base, choices=[dict(index=0, delta=delta, finish_reason=reason)], **more))

        chunk(dict(role="assistant", content=""))
        while True:
            try:
                kind, *v = job.events.get(timeout=10)
            except queue.Empty:
                self.wfile.write(b": keepalive\n\n")
                continue
            if kind == "delta":
                chunk({"content" if v[0] == "final" else "reasoning": v[1]} if v[0] in ("final", "analysis") else {})
            elif kind == "error":
                event(dict(error=dict(message=str(v[0]), code=v[0].code)))
                break
            else:
                reason, usage, ext, calls = self.summary(job, v[0])
                if calls:
                    chunk(dict(tool_calls=calls))
                chunk({}, reason, **ext)
                if (body.get("stream_options") or {}).get("include_usage"):
                    event(dict(base, choices=[], usage=usage))
                break
        self.wfile.write(b"data: [DONE]\n\n")


def serve(service: Service, open_session, host="127.0.0.1", port=8000, key=None, idle_release=1800.0, max_hold=0.0) -> int:
    """open_session(note) -> (Session, close function); note(text) reports the loading's progress. Returns the exit status."""
    stop = threading.Event()
    asked = [0.0]

    def on_signal(sig, _):
        if asked[0] and time.monotonic() - asked[0] > 5:
            log("second signal: leaving at once")
            raise SystemExit(1)
        asked[0] = asked[0] or time.monotonic()
        log(f"signal {signal.Signals(sig).name}: stopping")
        stop.set()
        if service.state == "loading":
            raise KeyboardInterrupt

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)
    handler = type("H", (Handler,), dict(service=service, key=key))
    http = ThreadingHTTPServer((host, port), handler)
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    log(f"listening on {host}:{port}; loading")

    def note(m):
        service.note = m
        log(m)

    close, why, status = None, "", 0
    try:
        service.session, close = open_session(note)
        service.session.reset()
        service.state, service.note = "ready", "ready"
        service.last_use = service.started = time.monotonic()
        log("ready")
        why = service.loop(stop, idle_release, max_hold)
    except KeyboardInterrupt:
        why = "stopped while loading"
    except Exception as e:                             # pylint: disable=broad-except
        why, status = f"{type(e).__name__}: {e}", 1
        import traceback
        traceback.print_exc()
    finally:
        service.state, service.note = "closing", why
        log(f"closing: {why}")
        while not service.jobs.empty():
            service.jobs.get().events.put(("error", ApiError(503, "the server is closing", "closing")))
        if close:
            close()
        log("device closed, the CS-3 is released" if close else "stopped before the device was up")
        http.shutdown()
    return status


__all__ = ["Service", "Session", "serve", "log"]
