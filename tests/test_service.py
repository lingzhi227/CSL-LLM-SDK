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
        lines = [l for l in r.stdout.splitlines() if l.startswith("[wafer")]
        assert len(lines) == 3 and "resident" in lines[1] and "resident" not in lines[2], r.stdout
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
                t = threading.Thread(target=lambda: http(base, "/v1/chat/completions",
                                                         dict(messages=user(long_msg), max_tokens=2000), key=key, timeout=60),
                                     daemon=True)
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
