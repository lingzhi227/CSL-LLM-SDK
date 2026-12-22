#!/usr/bin/env python3
"""The chat service on a CS-3 from start to stop, as one job: framework/tools/alcf_job.py submit NAME --test "models/deepseek_v2_lite/tests/accept_on_cs3.py --model M --packed P --text user_32000.txt"
(it adds --mode hw --artifact FILE). Starts `deepseek`, waits until the model is loaded, runs accept_service.sh, stops the server. The server's CS-3 is given back whatever happens.
Writes OUT/: record.jsonl (token ids of every request, for tests/gate.py), the chats, checks.txt. Exit code 0 only if all checks are right.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEEPSEEK = ROOT / "models/deepseek_v2_lite/serve/bin/deepseek"
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--packed", required=True)
p.add_argument("--text", required=True, help="user message of a 32,000-token prompt (accept_service.sh)")
p.add_argument("--wafer", default="hw/deepseek_v2_lite")
p.add_argument("--out", default="accept")
p.add_argument("--wait", type=int, default=14400, help="seconds for the queue and the loading")
p.add_argument("--artifact", default="none")
p.add_argument("--stub", help="transcripts to replay instead of a CS-3: to try this script")
p.add_argument("--mode", default="hw")
a = p.parse_args()
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, DEEPSEEK_MODEL=a.model, DEEPSEEK_PACKED=a.packed, DEEPSEEK_ARTIFACT=a.artifact, DEEPSEEK_WAFER=str((ROOT / a.wafer).resolve()), DEEPSEEK_PYTHON=sys.executable, DEEPSEEK_STATE=str(out / "state"))
T0 = time.monotonic()
say = lambda m: print(f"[{time.monotonic() - T0:7.1f} s] {m}", flush=True)


def deepseek(*args):
    return subprocess.run([str(DEEPSEEK), *args], env=env, capture_output=True, text=True, timeout=900)


def stop(*_):
    raise SystemExit("stopped by a signal")


def status():
    """The server's own words; None while it does not answer."""
    s = deepseek("status").stdout
    try:
        return json.loads(s[:s.index("\n")])
    except ValueError:
        return None


signal.signal(signal.SIGTERM, stop)
code = 1
try:
    r = deepseek("start", "--record", str(out / "record.jsonl"), "--idle-release", "1800", *(["--stub", a.stub] if a.stub else []))
    say(r.stdout.strip() or r.stderr.strip())
    if r.returncode:
        raise SystemExit("the server did not start")
    last, t0 = None, time.monotonic()
    while True:
        s = status()
        now = s and (s.get("status"), s.get("message"))
        if now != last:
            say(f"server: {now}")
            last = now
        if now and now[0] == "ready":
            break
        if now and now[0] != "loading":
            raise SystemExit("the server has given up")
        if time.monotonic() - t0 > a.wait:
            raise SystemExit(f"not ready after {a.wait} s")
        print(".", end="", flush=True)                                  # (keeps the job's watchdog quiet while the cluster queue decides)
        time.sleep(20)
    say("the model is loaded")
    code = subprocess.run(["sh", str(ROOT / "models/deepseek_v2_lite/tests/accept_service.sh"), str(out), a.text], env=env).returncode
    say(f"accept_service.sh ended with {code}")
finally:
    r = deepseek("stop")
    say((r.stdout + r.stderr).strip())
sys.exit(code)
