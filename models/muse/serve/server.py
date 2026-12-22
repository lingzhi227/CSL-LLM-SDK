"""framework/serve/server.py with what its version leaves out:
    stop strings, response_format, tool_choice, chat_template_kwargs; messages go to the chat format as they came (the framework drops tool_call_id, name and the reasoning that a client sends back)
    a client that leaves is noticed while it waits: in the queue, during a long prompt, and without streaming
    an error in reading a reply, or a host that was too slow to fetch it, ends that request, not the server
chat: prompt(messages, tools, reasoning_effort, **options) -> ids; reply(tools, stop) -> parser with push(ids), close(), text(channel), tool_calls(), stopped; remember(reply)
"""
import json
import queue
import select
import socket
import time
import traceback
from itertools import groupby

from framework.serve import server as base
from framework.serve.server import ApiError, Job, log
from models.muse.serve.session import ContextFull, TurnLost

OPTIONS = ("current_date", "knowledge_cutoff", "reasoning_strength", "tool_namespace_descriptions")          # chat_template_kwargs, as in vLLM


class Service(base.Service):
    def job(self, body):
        self.check_ready()
        if not isinstance(body, dict): raise ApiError(400, "the request must be a JSON object")
        if not isinstance(body.get("messages"), list) or not body["messages"]: raise ApiError(400, "messages must be a non-empty list")
        n = next((body[k] for k in ("max_completion_tokens", "max_tokens") if body.get(k) is not None), self.default_max)
        if not isinstance(n, int) or isinstance(n, bool) or n < 1: raise ApiError(400, "max_tokens must be a positive integer")
        if body.get("n") not in (None, 1): raise ApiError(400, "n must be 1: decoding is greedy")
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop): raise ApiError(400, "stop must be a string or a list of strings")
        choice, tools = body.get("tool_choice") or "auto", body.get("tools") or None
        if choice not in ("auto", "none"): raise ApiError(400, "tool_choice must be auto or none: a call cannot be enforced")
        more, shape = body.get("chat_template_kwargs") or {}, body.get("response_format") or {}
        if not isinstance(more, dict) or set(more) - set(OPTIONS): raise ApiError(400, f"chat_template_kwargs can have {', '.join(OPTIONS)}")
        if not isinstance(shape, dict) or shape.get("type", "text") not in ("text", "json_object", "json_schema"): raise ApiError(400, "response_format must be of type text, json_object or json_schema")
        effort = body.get("reasoning_effort") or more.get("reasoning_strength")
        tools = tools if choice == "auto" else None
        try:
            ids = self.chat.prompt(body["messages"], tools, effort, response_format=shape, **{k: v for k, v in more.items() if k != "reasoning_strength"})
            reply = self.chat.reply(tools, stop)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
            raise ApiError(400, f"cannot render the messages: {str(e) or type(e).__name__}") from e
        top = self.session.e.max_positions
        if len(ids) >= top: raise ApiError(400, f"the prompt has {len(ids)} tokens, the wafer holds {top}", "context_length_exceeded")
        j = Job("chat", ids, n, reply)
        self.jobs.put(j)
        return j

    def run(self, job):
        if job.kind != "chat" or job.gone: return super().run(job)
        r, broken = job.reply, []

        def read(step, *x):
            """A step of the reply's parser; what it gives for one channel is one event. The wafer's turn goes on until its next token whatever happens here."""
            try:
                for channel, parts in groupby((step(*x) if not broken else ()) or (), lambda p: p[0]): job.events.put(("delta", channel, "".join(t for _, t in parts)))
            except Exception as e:                         # pylint: disable=broad-except
                broken.append(e)
                traceback.print_exc()

        try: info = self.session.generate(job.ids, job.max_new, lambda ids: read(r.push, ids), lambda: job.gone or r.stopped or bool(broken))
        except ContextFull as e:
            job.events.put(("error", ApiError(400, str(e), "context_length_exceeded")))
            return
        except TurnLost as e:
            log(f"a turn was lost: {e}")
            job.events.put(("error", ApiError(500, f"this reply was lost, please ask again: {e}", "reply_lost")))
            return
        self.served += 1
        read(r.close)
        read(self.chat.remember, r)
        if r.stopped: info.finish = "stop"
        if self.record:                                    # for the gate: what the wafer was given and what it answered
            with open(self.record, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(prompt=list(job.ids), generated=info.tokens, cached=info.cached, guesses=info.guesses, decode_s=info.decode_s, prefill_s=info.prefill_s, finish=info.finish)) + "\n")
        job.events.put(("error", ApiError(500, f"the reply could not be read: {type(broken[0]).__name__}", "reply_error")) if broken else ("done", info))
        log(f"request: {info.prompt} prompt tokens ({info.cached} cached), {info.generated} generated, prefill {info.prefill_s:.3f} s, {info.decode_tok_s or 0:.0f} tok/s, "
            f"{info.guesses[1]} of {info.guesses[0]} guesses right, {info.finish}, {info.positions} resident, {time.monotonic() - job.t0:.3f} s since it came" + (f"; {self.session.lost} turns repeated so far" if self.session.lost else ""))


class Watched:
    """A job's events, for the thread that answers: every 0.3 s of getting them it looks whether the client has closed the connection"""

    def __init__(self, q, left): self.q, self.left, self.put, self.looked = q, left, q.put, time.monotonic()

    def get(self, timeout=None):
        end = time.monotonic() + (1e9 if timeout is None else timeout)
        while True:
            if time.monotonic() - self.looked > 0.3:
                self.looked = time.monotonic()
                if self.left(): raise ConnectionResetError("the client has left")
            try: return self.q.get(timeout=max(0.0, min(0.3, end - time.monotonic())))
            except queue.Empty:
                if time.monotonic() >= end: raise


class Handler(base.Handler):
    def left(self):
        try: return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError: return True

    def complete(self, job, body):
        job.events = Watched(job.events, self.left)
        super().complete(job, body)

    def stream(self, job, body):
        job.events = Watched(job.events, self.left)
        super().stream(job, body)

    def summary(self, job, info):
        reason, *rest = super().summary(job, info)
        return ("length" if info.finish in ("length", "context") else reason, *rest)          # (also if the cut reply has complete calls)

    def do_POST(self):
        try: super().do_POST()
        except RecursionError: self.fail(ApiError(400, "not JSON: nested too deeply"))


def serve(service, open_session, **kw):
    base.Handler = Handler                                 # (base.serve makes its handler from this name; the rest of it is right as it is)
    return base.serve(service, open_session, **kw)
