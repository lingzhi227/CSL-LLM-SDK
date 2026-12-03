#!/usr/bin/env python3
"""Terminal chat with the CS-3 server over its OpenAI-compatible API (one file, standard library only).

Copy this file anywhere (a Mac, the ALCF user node) and run it with Python 3.8+:

    python3 client.py                                   # http://127.0.0.1:8000, key from $QWEN38_API_KEY
    python3 client.py --url http://127.0.0.1:29846 --api-key-file ~/.qwen38/api_key
    python3 client.py --script turns.txt --transcript demo.md     # non-interactive: one user turn per line
                                                                  # (a line "@FILE" sends that file's text)

The reply streams as the wafer makes it. After every reply a table shows what the wafer did:

                         INPUT                  OUTPUT   TOTAL
    Tokens               1,234 (1,203 cached)      120   1,354
    Inference time (s)    0.08                    0.23    0.31
    Speed (t/s)         15,425                     519   4,382
    Round trip time: 0.55 s
    Context: 1,354 of 18,496 positions used, 17,142 left

Input tokens are the whole conversation sent (of them, "cached" were already resident on the chip, so
only the rest was prefilled); output tokens are the reply's. Inference times come from the wafer's own
clock (the corner's TSC at 749 MHz): input = this turn's prefill, output = the decode after the first
token, total = their sum. Speed: input = input tokens / prefill time (cached ones included), output =
the wafer's decode rate, total = total tokens / total time. Round trip time is this client's wall clock
from sending the request to the last chunk. A line "MTP: E 2.67 tokens per verify pass" (an MTP build in
verify mode only) gives the mean number of tokens each verify pass emitted. Context is the resident
conversation's positions on the chip. Against an older server without the wafer's numbers the times and
speeds are the server host's ("host clock"), or this client's ("client clock"). --compact shows one line
instead (wafer decode tok/s, first token as this client saw it with the wafer's prefill, tokens, context):

    [wafer 519.3 tok/s | first token 0.31 s (prefill 31 tok, 0.08 s, 1,203 resident) | 120 tokens | context 1,354 / 18,496, 17,142 left]

The conversation stays on the chip between turns: each request carries the whole history, and the
server prefills only what is new. A chat starts by clearing the conversation on the chip (POST
/v1/conversation/reset), so nothing of an earlier chat leaks into it. Commands:
    /new            start a new conversation (the next message resets the wafer's state)
    /system TEXT    set the system prompt (applies from the next /new)
    /max N          max tokens per reply (default: the server's)
    /think on|off   the model's thinking mode (off by default)
    /history        show the conversation      /save FILE   write it as Markdown
    /health         the server's state          /quit        end the chat (also Ctrl-D or Ctrl-C)
Ending the chat: Ctrl-C (during a reply or at the prompt), /quit, Ctrl-D and the end of a --script all end it
the same way. The reply finishes (in MTP mode to its token limit; this client closes its stream, which stops a
plain turn at its next pass), then the server clears the conversation on the chip; the service keeps running
with the weights loaded until qwen38-stop or its idle release. A second Ctrl-C while that waits exits at once (status
130); the next chat clears the conversation when it starts. If the service has been released (no use for its
idle time) or stopped, the client says so and exits.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8000"
KEY_FILE = Path.home() / ".qwen38" / "api_key"


class Style:
    def __init__(self, on):
        self.on = on

    def __call__(self, code, text):
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def dim(self, text):
        return self("2", text)

    def bold(self, text):
        return self("1", text)

    def warn(self, text):
        return self("33", text)


class ServerError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


class Client:
    def __init__(self, url, api_key=None, timeout=900.0):
        self.url = url.rstrip("/")
        self.key = api_key
        self.timeout = timeout

    def _request(self, path, body=None, stream=False):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        if stream:
            headers["Accept"] = "text/event-stream"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers=headers)
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            try:
                err = json.loads(exc.read()).get("error", {})
            except (ValueError, AttributeError):
                err = {}
            raise ServerError(exc.code, err.get("message", str(exc)), err.get("code"))

    def get(self, path):
        with self._request(path) as resp:
            return json.loads(resp.read())

    def post(self, path, body=None):
        with self._request(path, {} if body is None else body) as resp:
            return json.loads(resp.read())

    def chat_stream(self, body):
        """Yields ("delta", text), ("status", text), ("chunk", final chunk dict) from an SSE stream."""
        resp = self._request("/v1/chat/completions", dict(body, stream=True,
                                                          stream_options=dict(include_usage=True)), stream=True)
        try:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith(": "):
                    text = line[2:]
                    if text != "keepalive":
                        yield "status", text
                    continue
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    return
                obj = json.loads(payload)
                if "error" in obj:
                    err = obj["error"]
                    raise ServerError(err.get("code", 500), err.get("message", "server error"), err.get("code"))
                for choice in obj.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield "delta", text
                if obj.get("usage") or any((c.get("finish_reason") for c in obj.get("choices") or [])):
                    yield "chunk", obj
        finally:
            resp.close()


def released_message(reason):
    """The plain words for a service that has ended, from its stop reason (/health's server.stop_reason, or a 503
    "closing" message, which contains it)."""
    reason = reason or ""
    m = re.search(r"not used for ([0-9.]+ (?:s|min|h))", reason)
    if m:
        return f"The service was released after {m.group(1)} without use. Run qwen38-start to load it again."
    return f"The service has stopped ({reason or 'closed'}). Run qwen38-start to load it again."


def _fmt(v, spec):
    return "-" if v is None else format(v, spec)


def reply_numbers(final, usage, t_first, t_end, t_start, n_chunks):
    """The table's numbers (module docstring): tokens, times and speeds by input / output / total, and the
    clock they come from ("" = the wafer's; "host clock" or "client clock" against an older server)."""
    tm = final.get("timings") or {}
    n_in = usage.get("prompt_tokens")
    n_out = usage.get("completion_tokens", tm.get("generated", n_chunks))
    cached = tm.get("prompt_cached", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    if "prefill_s" in tm or "decode_s" in tm:                  # the wafer's clock (present, maybe None)
        clock, t_in, t_out, out_speed = "", tm.get("prefill_s"), tm.get("decode_s"), tm.get("decode_tok_s")
    elif tm.get("ttft_s") is not None:                           # the server host's clock
        clock = "host clock"
        t_in = tm["ttft_s"] - (tm.get("queue_s") or 0.0)
        t_out = tm["total_s"] - tm["ttft_s"] if tm.get("total_s") is not None else None
        out_speed = tm.get("host_decode_tok_s")
    else:                                                        # no timings at all: this client's clock
        clock = "client clock"
        t_in = t_first - t_start if t_first else None
        t_out = t_end - t_first if t_first else None
        out_speed = (n_out - 1) / t_out if t_out and n_out and n_out > 1 else None
    n_all = n_in + n_out if n_in is not None and n_out is not None else None
    t_all = None if t_in is None and t_out is None else (t_in or 0.0) + (t_out or 0.0)
    return dict(clock=clock, tokens=(n_in, n_out, n_all), cached=cached, seconds=(t_in, t_out, t_all),
                speed=(n_in / t_in if n_in is not None and t_in else None, out_speed,
                       n_all / t_all if n_all is not None and t_all else None),
                round_trip_s=t_end - t_start, mtp_tokens_per_pass=tm.get("mtp_tokens_per_pass"))


def stats_table(final, usage, t_first, t_end, t_start, n_chunks):
    """The per-reply table (module docstring) as lines; final = the merged extensions of the last chunks."""
    r = reply_numbers(final, usage, t_first, t_end, t_start, n_chunks)
    on = f", {r['clock']}" if r["clock"] else ""
    rows = [("", "INPUT", "", "OUTPUT", "TOTAL"),
            ("Tokens", _fmt(r["tokens"][0], ","), f" ({r['cached']:,} cached)" if r["cached"] else "",
             *(_fmt(v, ",") for v in r["tokens"][1:])),
            (f"Inference time (s{on})", _fmt(r["seconds"][0], ",.2f"), "", *(_fmt(v, ",.2f") for v in r["seconds"][1:])),
            (f"Speed (t/s{on})", _fmt(r["speed"][0], ",.0f"), "", *(_fmt(v, ",.0f") for v in r["speed"][1:]))]
    w = [max(len(row[i]) for row in rows) for i in range(5)]
    lines = [(row[0].ljust(w[0]) + "  " + row[1].rjust(w[1]) + row[2].ljust(w[2]) + "   " + row[3].rjust(w[3])
              + "   " + row[4].rjust(w[4])).rstrip() for row in rows]
    lines.append(f"Round trip time: {r['round_trip_s']:.2f} s")
    if r["mtp_tokens_per_pass"] is not None:
        lines.append(f"MTP: E {r['mtp_tokens_per_pass']:.2f} tokens per verify pass")
    ctx = final.get("context") or {}
    if ctx:
        lines.append(f"Context: {ctx['used']:,} of {ctx['max']:,} positions used, {ctx['left']:,} left")
    hold = (final.get("server") or {}).get("hold_left_s")
    if hold is not None and hold < 1800:
        lines.append(f"CS-3 hold: {hold / 60:.0f} min left")
    return lines


def stats_line(final, usage, t_first, t_end, t_start, n_chunks):
    """The per-reply line of --compact (module docstring); final = the merged extensions of the last chunks."""
    tm, ctx = final.get("timings") or {}, final.get("context") or {}
    parts = []
    if tm.get("decode_tok_s"):
        parts.append(f"wafer {tm['decode_tok_s']:.1f} tok/s")
    elif t_first and t_end > t_first and n_chunks > 1:
        parts.append(f"{(usage.get('completion_tokens', n_chunks) - 1) / (t_end - t_first):.1f} tok/s (client clock)")
    if t_first:
        first = f"first token {t_first - t_start:.2f} s"
        if tm.get("prefill_s") is not None:
            first += f" (prefill {tm.get('prompt_positions')} tok, {tm['prefill_s']:.2f} s"
            if tm.get("prompt_cached"):
                first += f", {tm['prompt_cached']:,} resident"
            first += ")"
        parts.append(first)
    parts.append(f"{usage.get('completion_tokens', tm.get('generated', '?'))} tokens")
    if ctx:
        parts.append(f"context {ctx['used']:,} / {ctx['max']:,}, {ctx['left']:,} left")
    hold = (final.get("server") or {}).get("hold_left_s")
    if hold is not None and hold < 1800:
        parts.append(f"CS-3 hold {hold / 60:.0f} min left")
    return "[" + " | ".join(parts) + "]"


class Chat:
    def __init__(self, client, args, style, out=sys.stdout):
        self.client, self.args, self.s, self.out = client, args, style, out
        self.system = args.system
        self.max_tokens = args.max_tokens
        self.thinking = args.think
        self.messages = []
        self.transcript = []            # (role, text, stats) for /save
        self.idle_release_s = None      # the service's idle release (from /health), for the messages
        self.new()

    def say(self, text="", end="\n"):
        self.out.write(text + end)
        self.out.flush()

    def new(self):
        self.messages = [dict(role="system", content=self.system)] if self.system else []
        self.transcript.append(("note", "new conversation", None))

    def wait_ready(self):
        """Wait while the server loads the model (it answers /health during the load)."""
        shown = None
        while True:
            try:
                h = self.client.get("/health")
            except ServerError as exc:
                if exc.status == 401:
                    raise SystemExit("the server wants an API key: --api-key-file FILE or $QWEN38_API_KEY")
                raise
            except (urllib.error.URLError, ConnectionError, OSError) as exc:
                raise SystemExit(f"cannot reach {self.client.url} ({exc}); is the server running and the SSH "
                                 "tunnel up?")
            srv = h.get("server") or {}
            if h.get("status") == "ok":
                cap = srv.get("capacity") or "?"
                hold, idle = srv.get("hold_left_s"), srv.get("idle_release_s")
                self.idle_release_s = idle
                self.say(self.s.dim(f"{h.get('model')} on {h.get('device')}: context {cap} positions"
                                    + (f"; the CS-3 is released after {idle / 60:.0f} min without use" if idle else "")
                                    + (f" (and in {hold / 60:.0f} min in any case)" if hold else "")
                                    + ". Greedy decoding. /help for commands."))
                return h
            if h.get("status") in ("closing", "closed"):
                raise SystemExit(released_message(srv.get("stop_reason")))
            if h.get("status") == "error":
                raise SystemExit(f"the server is in error: {srv.get('stop_reason') or srv.get('message')}")
            msg = srv.get("message", "")
            if msg != shown:
                self.say(self.s.dim(f"server {h.get('status')}: {msg}"))
                shown = msg
            time.sleep(10)

    def body(self):
        b = dict(model=self.args.model, messages=self.messages)
        if self.max_tokens:
            b["max_tokens"] = self.max_tokens
        if self.thinking:
            b["chat_template_kwargs"] = dict(enable_thinking=True)
        return b

    def reset(self):
        """Clear the conversation on the chip (POST /v1/conversation/reset). Returns its context, or None when it
        was not done (an older server without it: nothing is said; a failure: a warning). SystemExit when the
        service has ended."""
        try:
            r = self.client.post("/v1/conversation/reset")
        except ServerError as exc:
            if exc.status == 404:
                return None
            if exc.status == 503 and exc.code == "closing":
                raise SystemExit(released_message(exc.message))
            self.say(self.s.warn(f"[the conversation could not be cleared: {exc.message}]"))
            return None
        except (urllib.error.URLError, ConnectionError, OSError):
            raise SystemExit(self.gone())
        return r.get("context") or {}

    def gone(self):
        """The message when the server stopped answering: released or stopped, as its /health says if it still can."""
        try:
            h = self.client.get("/health")
            if h.get("status") in ("closing", "closed"):
                return released_message((h.get("server") or {}).get("stop_reason"))
        except Exception:
            pass
        idle = f"{self.idle_release_s / 60:.0f} min" if self.idle_release_s else "its idle time"
        return (f"The service is gone: it was released after {idle} without use, or stopped (qwen38-stop). "
                "Run qwen38-start to load it again.")

    def end(self, reply_running=False):
        """End the chat (module docstring): the reply running finishes, the conversation is cleared on the chip,
        the service keeps running. A second Ctrl-C while this waits exits at once (SystemExit 130)."""
        if reply_running:
            self.say(self.s.dim("[ending the chat: the reply finishes, then the conversation is cleared]"))
        try:
            ctx = self.reset()
        except KeyboardInterrupt:
            self.say()
            self.say(self.s.warn("[exited without waiting; the next chat clears the conversation when it starts]"))
            raise SystemExit(130)
        if ctx is not None:
            self.say(self.s.dim("[conversation cleared; the service keeps running \u2014 qwen38-stop releases the CS-3]"))
            self.transcript.append(("note", "chat ended: conversation cleared on the chip", None))

    def turn(self, text):
        """One user turn. False when Ctrl-C interrupted it (the caller then ends the chat)."""
        self.messages.append(dict(role="user", content=text))
        self.transcript.append(("user", text, None))
        parts, final, usage = [], {}, {}
        n_chunks, progress = 0, False
        t_start, t_first = time.monotonic(), None
        stream = self.client.chat_stream(self.body())
        try:
            for kind, value in stream:
                if kind == "delta":
                    if t_first is None:
                        t_first = time.monotonic()
                        if progress:
                            self.say()
                    n_chunks += 1
                    parts.append(value)
                    self.say(value, end="")
                elif kind == "status":
                    if value.startswith("prefill "):
                        self.out.write("\r" + self.s.dim(f"[{value}]"))
                        self.out.flush()
                        progress = True
                    else:
                        self.say(self.s.dim(f"[{value[7:] if value.startswith('status ') else value}]"))
                else:
                    for k in ("timings", "context", "server"):
                        if value.get(k):
                            final[k] = value[k]
                    if value.get("usage"):
                        usage = value["usage"]
                    for c in value.get("choices") or []:
                        if c.get("finish_reason"):
                            final["finish_reason"] = c["finish_reason"]
        except KeyboardInterrupt:
            stream.close()                          # the server sees the stream close and stops the reply early
            self.say()
            self.transcript.append(("assistant", "".join(parts), "[Ctrl-C: the chat ended]"))
            return False
        except ServerError as exc:
            self.messages.pop()
            if exc.status == 503 and exc.code == "closing":
                raise SystemExit(released_message(exc.message))
            self.say(self.s.warn(f"[server: {exc.message}]"))
            if exc.code == "context_length_exceeded":
                self.say(self.s.warn("[the context is full: /new starts a new conversation]"))
            self.transcript.append(("error", exc.message, None))
            return True
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            self.messages.pop()
            try:
                self.client.get("/health")
            except Exception:
                raise SystemExit(self.gone())
            self.say(self.s.warn(f"[connection lost: {exc}]"))
            return True
        finally:
            stream.close()
        t_end = time.monotonic()
        reply = "".join(parts)
        self.messages.append(dict(role="assistant", content=reply))
        self.say()
        received = None
        if self.args.verbose and t_first and n_chunks > 1:        # the stream as this client received it
            received = (f"client: first token {t_first - t_start:.2f} s, {n_chunks} chunks in {t_end - t_first:.2f} s "
                        f"after it, {(usage.get('completion_tokens', n_chunks) - 1) / max(t_end - t_first, 1e-9):.0f} "
                        "tok/s received")
        if self.args.compact:
            lines = [stats_line(final, usage, t_first, t_end, t_start, n_chunks) + (f" [{received}]" if received else "")]
        else:
            lines = [""] + stats_table(final, usage, t_first, t_end, t_start, n_chunks)
            if received:
                lines.append(received[0].upper() + received[1:])
        for line in lines:
            self.say(self.s.dim(line))
        ctx = final.get("context") or {}
        if final.get("finish_reason") == "length":
            if ctx and ctx.get("left", 1) <= 1:
                self.say(self.s.warn("[the context is full: /new starts a new conversation]"))
            else:
                self.say(self.s.dim("[reply cut at max_tokens: /max N to allow longer replies]"))
        self.transcript.append(("assistant", reply, "\n".join(lines).strip("\n")))
        return True

    def command(self, line):
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        if cmd in ("quit", "exit", "q"):
            return False
        if cmd == "new":
            self.new()
            self.say(self.s.dim("[new conversation]"))
        elif cmd == "system":
            self.system = arg or None
            self.say(self.s.dim(f"[system prompt {'set' if arg else 'cleared'}; it applies from the next /new]"))
        elif cmd == "max":
            self.max_tokens = int(arg) if arg.isdigit() else None
            self.say(self.s.dim(f"[max tokens per reply: {self.max_tokens or 'server default'}]"))
        elif cmd == "think":
            self.thinking = arg.lower() in ("on", "1", "yes", "true")
            self.say(self.s.dim(f"[thinking {'on' if self.thinking else 'off'}]"))
        elif cmd == "history":
            for m in self.messages:
                self.say(self.s.bold(m["role"] + ":") + " " + (m["content"] or ""))
        elif cmd == "save":
            path = Path(arg or "chat.md").expanduser()
            path.write_text(self.markdown())
            self.say(self.s.dim(f"[saved {path}]"))
        elif cmd == "health":
            self.say(json.dumps(self.client.get("/health"), indent=1))
        else:
            self.say(__doc__[__doc__.index("Commands:"):__doc__.index("Ending the chat")].rstrip())
        return True

    def markdown(self):
        out = ["# Chat transcript", ""]
        for role, text, stats in self.transcript:
            if role == "note":
                out += [f"*{text}*", ""]
            elif role == "user":
                if len(text) > 1500:                         # a pasted document: its start and its size
                    text = text[:300].rstrip() + f" ... *[{len(text):,} characters in all]*"
                out += ["**You:** " + text, ""]
            elif role == "assistant":
                out += ["**Qwen3.8 (CS-3):** " + text, ""]
                out += ["```", stats, "```", ""] if "\n" in stats else [f"`{stats}`", ""]
            else:
                out += [f"*error: {text}*", ""]
        return "\n".join(out) + "\n"

    def run(self, lines=None):
        """Interactive (lines None) or scripted: each line is a user turn or a /command. It begins by clearing the
        conversation on the chip and ends with end() (module docstring)."""
        if lines is None:
            try:
                import readline  # noqa: F401  (line editing and history for input())
            except ImportError:
                pass
        try:
            try:
                self.reset()                       # nothing of an earlier chat (e.g. a client that died) leaks in
            except KeyboardInterrupt:
                self.say()
                raise SystemExit(130)
            interrupted = False
            while True:
                try:
                    if lines is None:
                        try:
                            line = input(self.s.bold("you> "))
                            while line.endswith("\\"):              # a trailing backslash continues the line
                                line = line[:-1] + "\n" + input("...  ")
                        except EOFError:
                            self.say()
                            break
                    else:
                        if not lines:
                            break
                        line = lines.pop(0)
                        self.say(self.s.bold("you> ") + line)
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("/"):
                        if not self.command(line):
                            break
                        continue
                    if lines is not None and line.startswith("@"):         # a script line "@FILE": that file's text
                        path = Path(line[1:].strip()).expanduser()
                        if not path.is_absolute() and self.args.script:
                            path = self.args.script.parent / path
                        line = path.read_text()
                        self.say(self.s.dim(f"[{len(line):,} characters from {path.name}]"))
                    elif lines is not None:
                        line = line.replace("\\n", "\n")                  # a script line: "\n" is a line break
                    if not self.turn(line):
                        interrupted = True
                        break
                except KeyboardInterrupt:                  # at the prompt, or between a reply and the prompt
                    self.say()
                    break
            self.end(reply_running=interrupted)
        finally:
            if self.args.transcript:
                Path(self.args.transcript).write_text(self.markdown())


def main():
    p = argparse.ArgumentParser(description="Terminal chat with the Qwen3.8 CS-3 server (OpenAI API).")
    p.add_argument("--url", default=os.environ.get("QWEN38_URL", DEFAULT_URL))
    p.add_argument("--api-key", help="the server's API key (prefer --api-key-file or $QWEN38_API_KEY)")
    p.add_argument("--api-key-file", type=Path, help=f"file with the API key (default {KEY_FILE} if it exists)")
    p.add_argument("--model", default="Qwen3.8-27B-FP8")
    p.add_argument("--system", help="system prompt")
    p.add_argument("--max-tokens", type=int, help="max tokens per reply (default: the server's)")
    p.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    p.add_argument("--script", type=Path, help="run these user turns (one per line; /new etc. allowed), then exit")
    p.add_argument("--transcript", type=Path, help="write the conversation as Markdown at the end")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--compact", action="store_true", help="one summary line after each reply instead of the table")
    p.add_argument("--verbose", action="store_true", help="also show how the stream arrived here (client clock)")
    a = p.parse_args()
    key = a.api_key or os.environ.get("QWEN38_API_KEY")
    key_file = a.api_key_file or (KEY_FILE if KEY_FILE.exists() else None)
    if not key and key_file:
        key = Path(key_file).expanduser().read_text().strip()
    style = Style(sys.stdout.isatty() and not a.no_color and os.environ.get("TERM") != "dumb")
    chat = Chat(Client(a.url, key), a, style)
    try:
        chat.wait_ready()
    except KeyboardInterrupt:
        print()
        return 130
    lines = None
    if a.script:
        lines = [l.rstrip("\n") for l in a.script.read_text().splitlines() if l.strip() and not l.startswith("#")]
    chat.run(lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
