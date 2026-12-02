"""The CS-3 service without a CS-3: the resident session device, the launcher and the client, on the stub session.

    python3 tests/test_service.py --model MODEL_DIR [--out tests/result-service.json]

host/session.StubSession runs the real host-side corner protocol on a corner model with the rc1 wafer's
timing, so everything above it (serve/session_device.py, the scheduler, HTTP, the launcher in
serve/server.py and serve/client.py) runs exactly as on the CS-3. Needs numpy and jinja2; no torch, no SDK.

Checks:
  resident_turns      3 turns of one conversation: each prefills only its new tokens, the wafer timings arrive
                      with each reply; a conversation that does not extend it resets on chip
  context_limit       a small KV: a reply clipped by the context ("length", 0 left), then the next request
                      is refused with context_length_exceeded
  stop_and_cancel     a stop string and a cancelled stream stop the wafer (stop_turn); the cache stays exact
  reload_policy       a reload build (rc1): a new conversation fails clearly without --allow-reload, and
                      reloads after a status note with it
  http_session        streaming and non-streaming chat with timings/context, /v1/responses with
                      previous_response_id reusing the resident conversation, the API key
  launcher            python -m serve.server --device stub as a process: 503 while loading, ready, the client
                      script, SIGTERM during a reply and while idle (clean close), --max-hold, --idle-release, and
                      a turn longer than the idle release (in use: the CS-3 is kept, released after it)
  conversation_reset  POST /v1/conversation/reset: the key, position 0 and a fresh prefill after it, queued behind a
                      running reply (which finishes), the service stays ready
  chat_end            the client clears the conversation at its start and its end; Ctrl-C at the prompt, Ctrl-D,
                      /quit and a script's end all end the chat the same way
  chat_ctrl_c         Ctrl-C during a streamed reply (the reply ends, then the reset), and a second Ctrl-C while the
                      end waits (exit 130 at once; the next chat clears at its start)
  released_message    "The service was released after 30 min without use. ..." from the client and the Mac helper;
                      loading / ready / stopped told apart
"""
import argparse
import json
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host.session import open_session  # noqa: E402
from serve.chat import ChatFormatter  # noqa: E402
from serve.device import echo_reply  # noqa: E402
from serve.scheduler import ContextLengthExceeded, Scheduler  # noqa: E402
from serve.server import ChatService, ServerState, make_server  # noqa: E402
from serve.session_device import SessionDevice  # noqa: E402

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


def user(text):
    return [dict(role="user", content=text)]


class Rig:
    """A stub session + SessionDevice (its loop in a thread) + Scheduler; optionally HTTP."""

    def __init__(self, fmt, http=False, api_key=None, allow_reload=False, record_dir=None, **stub):
        stub.setdefault("reply", echo_reply(fmt.encode("<|im_start|>user\n"), fmt.eos_ids[0]))
        stub.setdefault("speed", 0.0)
        stub.setdefault("load_s", 0.0)
        self.session = open_session("stub", eos_ids=fmt.eos_ids, **stub)
        self.device = SessionDevice(self.session, allow_reload=allow_reload, heartbeat_s=0, record_dir=record_dir)
        self.sched = Scheduler(self.device, fmt.detokenizer, eos_ids=fmt.eos_ids)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self.device.run, kwargs=dict(should_stop=self._stop.is_set, poll_s=0.01),
                                       daemon=True)
        self.thread.start()
        self.server = None
        if http:
            st = ServerState(max_hold_s=3600)
            st.set_phase("ready")
            self.service = ChatService(self.sched, fmt, device_kind="stub", state=st)
            self.server = make_server(self.service, "127.0.0.1", 0, quiet=True, api_key=api_key)
            threading.Thread(target=self.server.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True).start()
            self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        self.sched.close()
        self._stop.set()
        self.thread.join(timeout=10)
        self.session.close()


def collect(req, timeout=30.0):
    events = []
    while True:
        ev = req.next_event(timeout=timeout)
        assert ev is not None, f"request {req.id}: no event within {timeout} s"
        events.append(ev)
        if ev[0] == "done":
            break
    text = "".join(v for k, v in events if k == "delta")
    return text, events[-1][1], [e for e in events if e[0] in ("status", "progress")]


@check
def resident_turns(fmt, a):
    import tempfile
    rec_dir = Path(tempfile.mkdtemp(prefix="qwen38-test-record-"))
    rig = Rig(fmt, record_dir=rec_dir)
    try:
        conv, rows = [], []
        for i, msg in enumerate(["Hello, wafer.", "Is the conversation still on the chip?", "Third turn."]):
            conv = conv + user(msg)
            before = rig.device.counters["prefill_positions"]
            req = rig.sched.submit(fmt.prompt_ids(conv), max_tokens=64)
            text, info, _ = collect(req)
            fed = rig.device.counters["prefill_positions"] - before
            assert text == msg and info["finish_reason"] == "stop", (text, info)
            cached = info["usage"]["prompt_tokens_details"]["cached_tokens"]
            w = info["wafer"]
            assert fed == len(req.prompt_ids) - cached and (i == 0) == (cached == 0), (fed, cached)
            assert w["context_used"] == len(req.prompt_ids) + len(req.emitted) - 1 == rig.session.position
            assert 500 < w["decode_tok_s"] < 560 and w["prefill_s"] > 0, w        # the rc1 curve: ~529 tok/s
            rows.append(dict(prompt=len(req.prompt_ids), cached=cached, fed=fed, decode_tok_s=round(w["decode_tok_s"], 1),
                             context_used=w["context_used"]))
            conv = conv + [dict(role="assistant", content=text)]
        assert rig.device.counters["resets"] == 0
        rec = json.loads((rec_dir / "conversation-0.json").read_text())     # the oracle's input (serve/record.py)
        known = req.prompt_ids + req.emitted
        assert rec["conversation"]["inputs"] == known[:rig.session.position], "recorded inputs differ"
        assert [t for _, t in rec["conversation"]["judged"]][-len(req.emitted):] == req.emitted
        assert len(rec["turns"]) == 3
        req = rig.sched.submit(fmt.prompt_ids(user("A different conversation.")), max_tokens=64)
        text, info, _ = collect(req)
        assert info["usage"]["prompt_tokens_details"]["cached_tokens"] == 0 and rig.device.counters["resets"] == 1
        assert rig.session.position == info["wafer"]["context_used"] < rows[-1]["context_used"]
        assert json.loads((rec_dir / "conversation-1.json").read_text())["turns"][0]["first_position"] == 0
        return dict(turns=rows, resets=rig.device.counters["resets"], recorded=sorted(p.name for p in rec_dir.iterdir()))
    finally:
        rig.close()


@check
def context_limit(fmt, a):
    long_reply = fmt.encode("word " * 400)
    rig = Rig(fmt, capacity=160, reply=list(long_reply))
    try:
        req = rig.sched.submit(fmt.prompt_ids(user("Fill the context.")), max_tokens=1000)
        text, info, _ = collect(req)
        w = info["wafer"]
        assert info["finish_reason"] == "length" and w["context_left"] == 0 and w["finish"] in ("context", "length"), info
        assert rig.session.position == 160
        conv = user("Fill the context.") + [dict(role="assistant", content=text), dict(role="user", content="More?")]
        try:
            rig.sched.submit(fmt.prompt_ids(conv), max_tokens=10)
            raise AssertionError("a prompt past the context was accepted")
        except ContextLengthExceeded as exc:
            refused = str(exc)
        return dict(generated=w["generated"], context_left=w["context_left"], refused=refused)
    finally:
        rig.close()


@check
def stop_and_cancel(fmt, a):
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa " * 30
    rig = Rig(fmt, reply=list(fmt.encode(words)), speed=1.0)
    try:
        req = rig.sched.submit(fmt.prompt_ids(user("Greek letters, please.")), max_tokens=500, stop=["theta"])
        text, info, _ = collect(req)
        assert text == "alpha beta gamma delta epsilon zeta eta " and info["finish_reason"] == "stop", (text, info)
        assert info["wafer"]["finish"] == "stopped", info["wafer"]
        made = len(req.emitted)
        assert made < 40, f"stop_turn did not stop the wafer early ({made} tokens)"
        assert rig.session.position == len(req.prompt_ids) + made - 1
        req2 = rig.sched.submit(fmt.prompt_ids(user("Again, then cancel.")), max_tokens=500)
        first = req2.next_event(timeout=10)
        assert first and first[0] == "delta"
        req2.cancel()
        text2, info2, _ = collect(req2)
        assert info2["finish_reason"] == "cancelled"
        for _ in range(500):
            if rig.sched.snapshot()["active"] == 0:
                break
            time.sleep(0.01)
        snap = rig.sched.snapshot()
        assert snap["active"] == 0 and snap["history_mismatch"] == 0, snap
        assert rig.session.position == len(req2.prompt_ids) + len(req2.emitted) - 1
        assert rig.session.last_turn["finish"] == "stopped" and len(req2.emitted) < 100
        return dict(stop_string_tokens=made, cancelled_after=len(req2.emitted))
    finally:
        rig.close()


@check
def reload_policy(fmt, a):
    out = {}
    for allow in (False, True):
        rig = Rig(fmt, reload_s=0.2, allow_reload=allow)
        try:
            assert rig.session.info["reset"] == "reload"
            _, info, _ = collect(rig.sched.submit(fmt.prompt_ids(user("First conversation.")), max_tokens=16))
            assert info["finish_reason"] == "stop"
            req = rig.sched.submit(fmt.prompt_ids(user("Second conversation.")), max_tokens=16)
            text, info, notes = collect(req)
            if allow:
                assert info["finish_reason"] == "stop" and text == "Second conversation.", info
                assert any(k == "status" and "reload" in v for k, v in notes), notes
                assert rig.device.counters["reloads"] == 1
                out["with_allow_reload"] = notes[0][1]
            else:
                assert info["finish_reason"] == "error" and "reload" in info["error"], info
                assert rig.device.counters["resets"] == 0 and rig.device.counters["errors"] == 0, "refused up front"
                out["without"] = info["error"]
                conv = user("First conversation.") + [dict(role="assistant", content="First conversation."),
                                                      dict(role="user", content="It goes on.")]
                _, info3, _ = collect(rig.sched.submit(fmt.prompt_ids(conv), max_tokens=16))
                assert info3["finish_reason"] == "stop" and info3["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, \
                    "the resident conversation must survive a refused new one"
        finally:
            rig.close()
    return out


def http(base, path, body=None, key=None, timeout=30):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def sse(base, path, body, key=None, timeout=30):
    """(events as (event name or None, parsed data or '[DONE]'), comments)."""
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"} if key else \
        {"Content-Type": "application/json"}
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers)
    events, comments, name = [], [], None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().rstrip("\n")
            if line.startswith(": "):
                comments.append(line[2:])
            elif line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                p = line[6:]
                events.append((name, p if p == "[DONE]" else json.loads(p)))
                name = None
    return events, comments


@check
def http_session(fmt, a):
    key = "test-key-123"
    rig = Rig(fmt, http=True, api_key=key)
    try:
        status, err = http(rig.base, "/health")
        assert status == 401 and err["error"]["code"] == "invalid_api_key", (status, err)
        status, health = http(rig.base, "/health", key=key)
        assert status == 200 and health["status"] == "ok"
        events, _ = sse(rig.base, "/v1/chat/completions", dict(messages=user("Streamed over SSE."), stream=True,
                                                               temperature=0.8, stream_options=dict(include_usage=True)), key)
        chunks = [e for _, e in events if e != "[DONE]"]
        final = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        assert len(final) == 1 and final[0]["timings"]["decode_tok_s"] > 500 and final[0]["context"]["left"] > 0
        assert chunks[0]["warning"] and chunks[0]["ignored_params"] == ["temperature"]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert text == "Streamed over SSE.", text
        conv = user("Streamed over SSE.") + [dict(role="assistant", content=text), dict(role="user", content="Next.")]
        status, body = http(rig.base, "/v1/chat/completions", dict(messages=conv), key=key)
        assert status == 200 and body["timings"]["prompt_cached"] > 0 and body["choices"][0]["message"]["content"] == "Next."
        # Responses API: a new conversation, then previous_response_id continues it on the chip
        status, r1 = http(rig.base, "/v1/responses", dict(input="Responses API, turn one.", instructions="Be brief."), key=key)
        assert status == 200 and r1["status"] == "completed" and r1["output"][0]["content"][0]["text"] == "Responses API, turn one."
        # instructions are not carried over by previous_response_id (as in OpenAI's API): send them again
        events, _ = sse(rig.base, "/v1/responses", dict(input="Turn two.", previous_response_id=r1["id"], stream=True,
                                                        instructions="Be brief."), key)
        kinds = [k for k, _ in events]
        assert kinds[0] == "response.created" and kinds[-1] == "response.completed", kinds
        done = events[-1][1]["response"]
        assert done["output"][0]["content"][0]["text"] == "Turn two." and done["usage"]["input_tokens_details"]["cached_tokens"] > 0
        status, bad = http(rig.base, "/v1/responses", dict(input="x", previous_response_id="resp_nope"), key=key)
        assert status == 400
        return dict(stream_chunks=len(chunks), final_timings=final[0]["timings"], context=final[0]["context"],
                    responses_events=sorted(set(kinds)), responses_cached=done["usage"]["input_tokens_details"]["cached_tokens"])
    finally:
        rig.close()


def wait_health(base, key, want, timeout=60):
    end, last = time.monotonic() + timeout, None
    while time.monotonic() < end:
        try:
            status, h = http(base, "/health", key=key, timeout=5)
            last = h
            if h.get("status") == want:
                return h
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.2)
    raise AssertionError(f"health never became {want!r}: {last}")


def launch(fmt, a, port, key_file, *extra):
    cmd = [sys.executable, "-m", "serve.server", "--model", str(a.model), "--device", "stub", "--stub-reply", "echo",
           "--port", str(port), "--api-key-file", str(key_file), "--heartbeat", "1"] + list(extra)
    return subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


@check
def launcher(fmt, a):
    import socket
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="qwen38-test-launcher-"))
    key_file = tmp / "key"
    key_file.write_text("launcher-key\n")
    key = "launcher-key"

    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    out = {}
    # 1. loading -> 503, ready, the client's script, SIGTERM while idle
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = launch(fmt, a, port, key_file, "--stub-load-s", "3")
    try:
        h = wait_health(base, key, "loading", 20)
        status, body = http(base, "/v1/chat/completions", dict(messages=user("too early")), key=key)
        assert status == 503 and body["error"]["code"] == "loading", (status, body)
        wait_health(base, key, "ok", 30)
        script = tmp / "turns.txt"
        script.write_text("Turn one from the client.\nTurn two, resident.\n/new\nA new conversation.\n")
        r = subprocess.run([sys.executable, str(ROOT / "serve/client.py"), "--url", base, "--api-key-file", str(key_file),
                            "--script", str(script), "--transcript", str(tmp / "t.md"), "--no-color"],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        lines = [l for l in r.stdout.splitlines() if l.startswith("Tokens ")]         # the tables' token rows
        assert len(lines) == 3 and "cached)" in lines[1] and "cached" not in lines[2], r.stdout
        assert r.stdout.count("Inference time (s) ") == 3 and r.stdout.count("Round trip time: ") == 3, r.stdout
        out["client_lines"] = lines
        time.sleep(2.5)                                   # idle: heartbeats, nothing kills it
        assert proc.poll() is None
        proc.send_signal(signal.SIGTERM)
        log_text = proc.communicate(timeout=30)[0]
        assert proc.returncode == 0 and "session closed" in log_text and "session idle" in log_text, log_text[-2000:]
        out["idle_sigterm"] = "clean"
    finally:
        if proc.poll() is None:
            proc.kill()
    # 2. SIGTERM during a long reply; then 3. --max-hold; 4. --idle-release
    for name, extra, action in (("sigterm_during_reply", ["--stub-speed", "1"], "reply"),
                                ("max_hold", ["--max-hold", "2s"], "wait"),
                                ("idle_release", ["--idle-release", "2s"], "wait"),
                                ("in_use_longer_than_idle", ["--idle-release", "2s", "--stub-speed", "1"], "use")):
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        proc = launch(fmt, a, port, key_file, "--stub-load-s", "0", *extra)
        try:
            wait_health(base, key, "ok", 30)
            if action == "use":                       # a ~7 s turn with a 2 s idle release: it must finish
                status, body = http(base, "/v1/chat/completions", dict(messages=user("many words " * 1600),
                                                                       max_tokens=4000), key=key, timeout=60)
                assert status == 200 and body["choices"][0]["finish_reason"] == "stop", (status, body)
                out["in_use_reply_tokens"] = body["usage"]["completion_tokens"]
            if action == "reply":
                long_msg = "many words " * 600

                def reply_cut_by_sigterm():         # its answer is a 500 or a cut connection, by timing: either is fine
                    try:
                        http(base, "/v1/chat/completions", dict(messages=user(long_msg), max_tokens=2000), key=key,
                             timeout=60)
                    except Exception:
                        pass
                t = threading.Thread(target=reply_cut_by_sigterm, daemon=True)
                t.start()
                time.sleep(1.5)
                proc.send_signal(signal.SIGTERM)
            log_text = proc.communicate(timeout=40)[0]
            assert "session closed" in log_text, log_text[-2000:]
            assert proc.returncode == 0, (proc.returncode, log_text[-2000:])
            reason = [l for l in log_text.splitlines() if "stopping" in l]
            assert reason, log_text[-1500:]
            out[name] = reason[-1].split("] ", 1)[-1]
        finally:
            if proc.poll() is None:
                proc.kill()
    assert "maximum hold" in out["max_hold"] and "idle-release" in out["idle_release"], out
    assert "idle-release" in out["in_use_longer_than_idle"], out
    return out


# ---- ending a chat: POST /v1/conversation/reset and the client's Ctrl-C / quit / Ctrl-D ------------------------

GREEK = "alpha beta gamma delta epsilon zeta eta theta iota kappa " * 60       # a ~1 s reply at the rc1 pace


def chat_client(base, key, compact=True):
    """serve/client.py's Chat on an in-memory output (the interactive path reads serve.client.input)."""
    import io
    from serve.client import Chat, Client, Style
    out = io.StringIO()
    args = argparse.Namespace(model="x", system=None, max_tokens=None, think=False, script=None, transcript=None,
                              compact=compact, verbose=False)
    return Chat(Client(base, key), args, Style(False), out=out), out


class Typed:
    """serve.client's input() for an interactive run: each item is a line, or an exception to raise."""

    def __init__(self, *items):
        self.items, self.calls = list(items), 0

    def __enter__(self):
        import serve.client
        serve.client.input = self
        return self

    def __exit__(self, *exc):
        import serve.client
        del serve.client.input

    def __call__(self, prompt=""):
        self.calls += 1
        item = self.items.pop(0) if self.items else EOFError()
        if callable(item):                            # a step to take at that moment (it may raise)
            item = item()
        if isinstance(item, BaseException):
            raise item
        return item


def ctrl_c_later(cond, timeout=20.0):
    """A real SIGINT to the main thread (as the terminal sends Ctrl-C) once cond() holds."""
    main = threading.main_thread().ident

    def go():
        end = time.monotonic() + timeout
        while time.monotonic() < end and not cond():
            time.sleep(0.01)
        signal.pthread_kill(main, signal.SIGINT)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


ENDED = "[conversation cleared; the service keeps running \u2014 qwen38-stop releases the CS-3]"
ENDING = "[ending the chat: the reply finishes, then the conversation is cleared]"


@check
def conversation_reset(fmt, a):
    """POST /v1/conversation/reset: the API key; position 0 afterwards and the next request prefills from 0; an
    empty session is not reset again; a reset behind a running reply waits for it, and the reply is complete; the
    service stays ready."""
    key = "reset-key"
    rig = Rig(fmt, http=True, api_key=key, reply=list(fmt.encode(GREEK)), speed=1.0)
    out = {}
    try:
        status, err = http(rig.base, "/v1/conversation/reset", {})
        assert status == 401 and err["error"]["code"] == "invalid_api_key", (status, err)
        status, body = http(rig.base, "/v1/chat/completions", dict(messages=user("Letters."), max_tokens=20), key=key)
        assert status == 200 and rig.session.position > 0
        status, r = http(rig.base, "/v1/conversation/reset", {}, key=key)
        assert status == 200 and r["status"] == "cleared" and r["context"]["used"] == 0, (status, r)
        assert rig.session.position == 0 and rig.session.pending_token is None
        assert rig.device.counters["resets"] == 1 and rig.sched.snapshot()["resets"] == 1
        status, r2 = http(rig.base, "/v1/conversation/reset", {}, key=key)      # nothing on the chip: no new reset
        assert status == 200 and rig.device.counters["resets"] == 1, r2
        status, body = http(rig.base, "/v1/chat/completions", dict(messages=user("Letters."), max_tokens=20), key=key)
        assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, body["usage"]
        # behind a running reply: it finishes (all of it), then the reset. The order is read on the device side:
        # what the session device saw when the reset reached it (its main thread runs turns and resets in order)
        got, at_reset = {}, []
        reset_on_device = rig.device._reset

        def spy(done):
            at_reset.append(dict(turns=rig.device.counters["turns"], position=rig.session.position,
                                 running=rig.device._running.is_set()))
            reset_on_device(done)
        rig.device._reset = spy
        turns_before = rig.device.counters["turns"]

        def stream():
            events, _ = sse(rig.base, "/v1/chat/completions", dict(messages=user("All the letters."), stream=True,
                                                                   max_tokens=2000), key, timeout=60)
            got["events"] = events
        t = threading.Thread(target=stream, daemon=True)
        t.start()
        end = time.monotonic() + 20
        while not rig.device._running.is_set() and time.monotonic() < end:     # the reply is on the wafer
            time.sleep(0.005)
        status, r3 = http(rig.base, "/v1/conversation/reset", {}, key=key, timeout=60)
        t.join(timeout=30)
        chunks = [e for _, e in got["events"] if e != "[DONE]"]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        finish = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        # the reset waited, and reached the device after the reply's turn had ended, with that conversation on the chip
        assert status == 200 and r3["waited_s"] > 0, r3
        assert len(at_reset) == 1 and at_reset[0]["turns"] == turns_before + 1 and not at_reset[0]["running"] \
            and at_reset[0]["position"] > 0, (at_reset, turns_before)
        assert finish == ["stop"] and text.strip() == GREEK.strip(), (finish, len(text))
        assert rig.session.position == 0 and rig.device.counters["resets"] == 3
        status, h = http(rig.base, "/health", key=key)
        assert status == 200 and h["status"] == "ok", h
        out.update(reset=r, reset_behind_reply=dict(waited_s=r3["waited_s"], reply_chars=len(text),
                                                    device_at_reset=at_reset[0]))
        return out
    finally:
        rig.close()


@check
def chat_end(fmt, a):
    """serve/client.py: a chat clears the conversation at its start (one left by a client that died) and at its end;
    Ctrl-C at the prompt, Ctrl-D, /quit and the end of a script end it the same way; the service stays ready."""
    key = "chat-key"
    rig = Rig(fmt, http=True, api_key=key)
    out = {}
    try:
        # a conversation left on the chip (a client that died): the next chat starts from position 0
        collect(rig.sched.submit(fmt.prompt_ids(user("Left behind by a dead client.")), max_tokens=16))
        assert rig.session.position > 0
        for name, typed in (("ctrl_c_at_prompt", ["First message.", KeyboardInterrupt()]),
                            ("ctrl_d", ["First message.", EOFError()]),
                            ("quit", ["First message.", "/quit"])):
            resets = rig.device.counters["resets"]
            chat, buf = chat_client(rig.base, key)
            with Typed(*typed) as inp:
                chat.run()
            text = buf.getvalue()
            assert "First message." in text and "resident" not in text, text          # fresh: nothing cached
            assert text.rstrip().endswith(ENDED) and ENDING not in text, text
            assert rig.session.position == 0 and rig.device.counters["resets"] == resets + 1 + (name == "ctrl_c_at_prompt"), \
                (name, rig.device.counters)
            assert inp.calls == 2, inp.calls
            out[name] = text.strip().splitlines()
            # the next chat's first message starts a new conversation on the chip (cached 0)
        chat, buf = chat_client(rig.base, key)
        chat.run(["Scripted, then the script ends."])
        assert buf.getvalue().rstrip().endswith(ENDED) and rig.session.position == 0, buf.getvalue()
        status, h = http(rig.base, "/health", key=key)
        assert h["status"] == "ok", h
        return out
    finally:
        rig.close()


@check
def chat_ctrl_c(fmt, a):
    """serve/client.py: Ctrl-C during a streamed reply ends the chat (the reply ends first, then the reset); a second
    Ctrl-C while the end waits exits at once (130), and the next chat clears the conversation at its start; the
    service stays ready."""
    key = "ctrl-c-key"
    rig = Rig(fmt, http=True, api_key=key, reply=list(fmt.encode(GREEK)), speed=1.0)
    out = {}
    try:
        # 1. Ctrl-C during the stream (once the reply is on the screen)
        chat, buf = chat_client(rig.base, key)
        ctrl_c_later(lambda: "alpha beta gamma" in buf.getvalue())
        with Typed("All the Greek letters, please.") as inp:
            chat.run()
        text = buf.getvalue()
        lines = text.strip().splitlines()
        assert inp.calls == 1 and lines[-2:] == [ENDING, ENDED], lines[-4:]
        assert rig.session.position == 0 and rig.sched.snapshot()["active"] == 0
        assert rig.device.counters["turns"] == 1 and len(text) < len(GREEK), "the reply ended early (the stream closed)"
        out["during_stream"] = lines[-3:]
        # 2. a second Ctrl-C while the end waits (behind another client's long reply): exit 130 at once
        held = {}

        def first_ctrl_c():                           # at the prompt: another client's reply starts, then Ctrl-C
            held["other"] = rig.sched.submit(fmt.prompt_ids(user("Another client's long reply.")), max_tokens=2000)
            assert held["other"].next_event(timeout=20) is not None       # it is on the wafer
            held["t0"] = time.monotonic()
            ctrl_c_later(lambda: time.monotonic() - held["t0"] > 0.3)     # the second Ctrl-C, while the end waits
            return KeyboardInterrupt()
        chat, buf = chat_client(rig.base, key)
        try:
            with Typed(first_ctrl_c):
                chat.run()
            raise AssertionError("no exit")
        except SystemExit as exc:
            assert exc.code == 130, exc.code
        other = held["other"]
        waited = time.monotonic() - held["t0"]
        text = buf.getvalue()
        assert "[exited without waiting; the next chat clears the conversation when it starts]" in text, text
        assert ENDED not in text and waited < 1.0 and not other.finished, (text, waited)
        collect(other, timeout=60)                    # the other reply finishes; the queued reset then runs
        end = time.monotonic() + 10
        while rig.session.position != 0 and time.monotonic() < end:
            time.sleep(0.01)
        chat, buf = chat_client(rig.base, key)
        chat.run(["Hi."])                              # the next chat: cleared at its start, a fresh conversation
        assert "resident" not in buf.getvalue() and buf.getvalue().rstrip().endswith(ENDED), buf.getvalue()
        out["double_ctrl_c"] = dict(exit=130, seconds=round(waited, 2), text=text.strip().splitlines())
        status, h = http(rig.base, "/health", key=key)
        assert h["status"] == "ok" and rig.session.position == 0, h
        return out
    finally:
        rig.close()


@check
def released_message(fmt, a):
    """A released service, said plainly: by the client (/health closing, a 503 closing answer) and by the Mac
    scripts' status helper (exit 5); loading, ready and stopped are told apart."""
    sys.path.insert(0, str(ROOT / "serve/mac"))
    import qwen38_mac
    plain = "The service was released after 30 min without use. Run qwen38-start to load it again."
    key = "rel-key"
    rig = Rig(fmt, http=True, api_key=key)
    out = {}
    try:
        st = rig.service.state
        st.idle_release_s, st.stop_reason = 1800.0, "not used for 30 min (--idle-release)"
        st.phase = "closing"
        chat, buf = chat_client(rig.base, key)
        for call in (chat.wait_ready, chat.reset):
            try:
                call()
                raise AssertionError(f"{call.__name__}: no exit")
            except SystemExit as exc:
                assert str(exc) == plain, str(exc)
        out["client"] = plain
    finally:
        rig.close()
    tail = ["[10:00:00] session idle 29 min", "[10:00:01] stopping: not used for 30 min (--idle-release)",
            "[10:00:05] CS-3 released"]
    cases = dict(released=(dict(running=False, log_tail=tail), 5, plain),
                 stopped=(dict(running=False, log_tail=["[10:00:01] stopping: signal SIGTERM"]), 4, "not running"),
                 loading=(dict(running=True, health=dict(status="loading", server=dict(message="loading", uptime_s=60))),
                          3, "loading"),
                 ready=(dict(running=True, health=dict(status="ok", server=dict(capacity=44032, uptime_s=900))), 0,
                        "ready"),
                 closing=(dict(running=True, health=dict(status="closing", server=dict(
                     stop_reason="not used for 30 min (--idle-release)"))), 5, plain))
    for name, (status, code, words) in cases.items():
        got = qwen38_mac.phase(status)
        assert got[0] == code and words in got[1], (name, got)
        out[name] = list(got)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--out", type=Path, default=ROOT / "tests/result-service.json")
    a = p.parse_args()
    fmt = ChatFormatter(a.model)
    records = []
    for fn in CHECKS:
        if a.only and fn.__name__ not in a.only:
            continue
        t0 = time.monotonic()
        try:
            details, status = fn(fmt, a), "passed"
        except Exception as exc:
            details, status = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=5)), "failed"
        records.append(dict(check=fn.__name__, status=status, seconds=round(time.monotonic() - t0, 2), **details))
        print(f"{status:7s} {fn.__name__:20s} {records[-1]['seconds']:7.2f} s  {details.get('error', '')}", flush=True)
    passed = all(r["status"] == "passed" for r in records)
    a.out.write_text(json.dumps(dict(passed=passed, python=sys.version.split()[0], checks=records), indent=1,
                                ensure_ascii=False) + "\n")
    print(json.dumps(dict(all_passed=passed, n=len(records))))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
