#!/usr/bin/env python3
"""Terminal chat with the CS-3 server over its OpenAI-compatible API (one file, standard library only).

Copy this file anywhere (a Mac, the ALCF user node) and run it with Python 3.8+:

    python3 client.py                                   # http://127.0.0.1:8000, key from $QWEN38_API_KEY
    python3 client.py --url http://127.0.0.1:29846 --api-key-file ~/.qwen38/api_key
    python3 client.py --script turns.txt --transcript demo.md     # non-interactive: one user turn per line
                                                                  # (a line "@FILE" sends that file's text)

The reply streams as the wafer makes it. After every reply one line shows what the wafer did:

    [wafer 519.3 tok/s | first token 0.12 s (prefill 31 tok, 0.08 s) | 120 tokens | context 1,354 / 18,496, 17,142 left]

decode speed from the wafer's own clock (the corner's TSC at 749 MHz), time to the first token as this
client saw it plus the wafer's prefill of this turn's new tokens, tokens generated, and the resident
conversation's context used / left. Against a server without these extensions it shows the client's own
timing instead.

The conversation stays on the chip between turns: each request carries the whole history, and the
server prefills only what is new. Commands:
    /new            start a new conversation (the next message resets the wafer's state)
    /system TEXT    set the system prompt (applies from the next /new)
    /max N          max tokens per reply (default: the server's)
    /think on|off   the model's thinking mode (off by default)
    /history        show the conversation      /save FILE   write it as Markdown
    /health         the server's state          /quit        (or Ctrl-D)
Ctrl-C during a reply hides the rest of it: the wafer finishes the reply anyway (it is kept, so the
conversation stays resident). A second Ctrl-C drops the connection: the server then stops the wafer, and
the next message starts over from the full history.
"""
import argparse
import json
import os
import signal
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


def stats_line(final, usage, t_first, t_end, t_start, n_chunks):
    """The per-reply line (module docstring); final = the merged extensions of the last chunks."""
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
                self.say(self.s.dim(f"{h.get('model')} on {h.get('device')}: context {cap} positions"
                                    + (f"; the CS-3 is released after {idle / 60:.0f} min without use" if idle else "")
                                    + (f" (and in {hold / 60:.0f} min in any case)" if hold else "")
                                    + ". Greedy decoding. /help for commands."))
                return h
            if h.get("status") in ("closing", "closed", "error"):
                raise SystemExit(f"the server is {h.get('status')}: {srv.get('stop_reason') or srv.get('message')}")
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

    def turn(self, text):
        self.messages.append(dict(role="user", content=text))
        self.transcript.append(("user", text, None))
        parts, final, usage = [], {}, {}
        aborted, n_chunks, progress = False, 0, False
        t_start, t_first = time.monotonic(), None
        presses = [0]

        def on_sigint(signum, frame):              # 1st Ctrl-C: hide the rest; 2nd: drop the connection
            presses[0] += 1
            if presses[0] > 1:
                raise KeyboardInterrupt
            self.say(self.s.dim(" [rest of the reply hidden; the wafer finishes it. Ctrl-C again to drop it]"))
        previous = signal.signal(signal.SIGINT, on_sigint)
        try:
            for kind, value in self.client.chat_stream(self.body()):
                if kind == "delta":
                    if t_first is None:
                        t_first = time.monotonic()
                        if progress:
                            self.say()
                    n_chunks += 1
                    parts.append(value)
                    if not presses[0]:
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
            aborted = True
        except ServerError as exc:
            self.messages.pop()
            self.say(self.s.warn(f"[server: {exc.message}]"))
            if exc.code == "context_length_exceeded":
                self.say(self.s.warn("[the context is full: /new starts a new conversation]"))
            self.transcript.append(("error", exc.message, None))
            return
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            self.messages.pop()
            self.say(self.s.warn(f"[connection lost: {exc}]"))
            return
        finally:
            signal.signal(signal.SIGINT, previous)
        t_end = time.monotonic()
        reply = "".join(parts)
        self.messages.append(dict(role="assistant", content=reply))
        self.say()
        line = stats_line(final, usage, t_first, t_end, t_start, n_chunks)
        if self.args.verbose and t_first and n_chunks > 1:        # the stream as this client received it
            line += (f" [client: {n_chunks} chunks in {t_end - t_first:.2f} s after the first, "
                     f"{(usage.get('completion_tokens', n_chunks) - 1) / max(t_end - t_first, 1e-9):.0f} tok/s received]")
        if aborted:
            line = "[reply dropped by Ctrl-C: the next message starts over from the full history]"
        self.say(self.s.dim(line))
        ctx = final.get("context") or {}
        if final.get("finish_reason") == "length":
            if ctx and ctx.get("left", 1) <= 1:
                self.say(self.s.warn("[the context is full: /new starts a new conversation]"))
            else:
                self.say(self.s.dim("[reply cut at max_tokens: /max N to allow longer replies]"))
        self.transcript.append(("assistant", reply, line))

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
            self.say(__doc__[__doc__.index("Commands:"):__doc__.index("Ctrl-C during")].rstrip())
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
                out += ["**Qwen3.8 (CS-3):** " + text, "", f"`{stats}`", ""]
            else:
                out += [f"*error: {text}*", ""]
        return "\n".join(out) + "\n"

    def run(self, lines=None):
        """Interactive (lines None) or scripted: each line is a user turn or a /command."""
        if lines is None:
            try:
                import readline  # noqa: F401  (line editing and history for input())
            except ImportError:
                pass
        while True:
            if lines is None:
                try:
                    line = input(self.s.bold("you> "))
                    while line.endswith("\\"):                  # a trailing backslash continues the line
                        line = line[:-1] + "\n" + input("...  ")
                except EOFError:
                    self.say()
                    break
                except KeyboardInterrupt:
                    self.say()
                    continue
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
            if lines is not None and line.startswith("@"):         # a script line "@FILE": that file's text, as is
                path = Path(line[1:].strip()).expanduser()
                if not path.is_absolute() and self.args.script:
                    path = self.args.script.parent / path
                line = path.read_text()
                self.say(self.s.dim(f"[{len(line):,} characters from {path.name}]"))
            elif lines is not None:
                line = line.replace("\\n", "\n")                  # a script line: "\n" is a line break
            self.turn(line)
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
    p.add_argument("--verbose", action="store_true", help="also show how the stream arrived here (client clock)")
    a = p.parse_args()
    key = a.api_key or os.environ.get("QWEN38_API_KEY")
    key_file = a.api_key_file or (KEY_FILE if KEY_FILE.exists() else None)
    if not key and key_file:
        key = Path(key_file).expanduser().read_text().strip()
    style = Style(sys.stdout.isatty() and not a.no_color and os.environ.get("TERM") != "dumb")
    chat = Chat(Client(a.url, key), a, style)
    chat.wait_ready()
    lines = None
    if a.script:
        lines = [l.rstrip("\n") for l in a.script.read_text().splitlines() if l.strip() and not l.startswith("#")]
    chat.run(lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
