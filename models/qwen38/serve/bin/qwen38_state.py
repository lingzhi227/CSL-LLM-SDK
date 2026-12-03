"""The launcher's view of a running server (serve/bin/qwen38): its /health, and its own CS-3 jobs. Standard library only.

    python3 qwen38_state.py json PIDFILE PORT KEYFILE LOGFILE        # one JSON object (qwen38 status --json)
    python3 qwen38_state.py text PIDFILE PORT KEYFILE LOGFILE        # the same for people (qwen38 status)
    python3 qwen38_state.py released LOGFILE [--wait S]             # wait until the server's jobs have ended

The server's cluster jobs are named in run/run_meta.json beside its log, which the SDK writes when it creates one, and
in the log (one job per load; a reload on an rc1 build makes another). A job still in the queue does not end with the
server: `released` cancels it. Their state comes from `csctl get jobs --my-jobs -ojson`, so other jobs of
the same account (another server, a compile) are never mistaken for this server's.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

ACTIVE = ("QUEUED", "INITIALIZING", "RUNNING", "PENDING", "CREATED", "SCHEDULED", "TERMINATING")


def server_pid(pidfile):
    """The recorded PID if that process is still our server, else None."""
    try:
        pid = int(open(pidfile).read().strip())
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return pid if b"serve/server.py" in f.read() else None
    except (OSError, ValueError):
        return None


def health(port, keyfile):
    try:
        key = open(keyfile).read().strip()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/health", headers={"Authorization": "Bearer " + key})
        return json.loads(urllib.request.urlopen(req, timeout=10).read())
    except Exception:
        return None


def job_ids(logfile):
    ids = []
    for path, pattern in ((os.path.join(os.path.dirname(logfile), "run", "run_meta.json"), r'"(wsjob-[a-z0-9]+)"'),
                          (logfile, r"wsjob=(wsjob-[a-z0-9]+)")):
        try:
            with open(path, errors="replace") as f:
                ids += re.findall(pattern, f.read())
        except OSError:
            pass
    return list(dict.fromkeys(ids))


def jobs(ids):
    """[{id, phase}] of the given jobs; phase "ended" once the cluster no longer lists the job."""
    if not ids:
        return []
    try:
        out = subprocess.run(["csctl", "get", "jobs", "--my-jobs", "-ojson"], capture_output=True, text=True,
                             timeout=60).stdout
        listed = {it["meta"]["name"]: (it.get("status") or {}).get("phase") or "?"
                  for it in json.loads(out).get("items", [])}
    except Exception as exc:
        return [dict(id=i, phase=f"unknown ({type(exc).__name__})") for i in ids]
    return [dict(id=i, phase=listed.get(i, "ended")) for i in ids]


def log_tail(logfile, n=8):
    try:
        with open(logfile, errors="replace") as f:
            return [line.rstrip("\n") for line in f.readlines()[-n:]]
    except OSError:
        return []


def state(pidfile, port, keyfile, logfile):
    pid = server_pid(pidfile)
    h = health(port, keyfile) if pid else None
    return dict(running=pid is not None, pid=pid, port=int(port), health=h, jobs=jobs(job_ids(logfile)),
                log_tail=log_tail(logfile), time=time.time())


def describe(st):
    """Lines for people: the server, its phase, the idle countdown, the conversation, the CS-3 jobs."""
    h = st["health"] or {}
    s = h.get("server") or {}
    out = [f"server running: pid {st['pid']}, port {st['port']}" if st["running"] else "no server running"]
    if h:
        out.append(f"  state {h['status']}: {s.get('message', '')}")
        if s.get("capacity"):
            reset = "by reload" if s.get("reset") == "reload" else "on chip"
            out.append(f"  context {s['capacity']} positions; new conversation {reset}")
        if s.get("idle_s") is not None:
            rel = s.get("idle_release_in_s")
            out.append(f"  idle {s['idle_s'] / 60:.1f} min; " + (f"the CS-3 is released in {rel / 60:.1f} min unless it is used"
                                                              if rel is not None else "no idle release"))
        d = ((h.get("scheduler") or {}).get("device") or {}).get("session") or {}
        if d:
            out.append(f"  conversation: {d.get('position')} / {d.get('capacity')} positions, {d.get('turns')} turns")
    out += [f"  CS-3 job {j['id']}: {j['phase']}" for j in st["jobs"]]
    return out


def released(logfile, wait_s):
    """Wait (bounded) until none of the server's jobs is active; print each job's final phase."""
    ids = job_ids(logfile)
    if not ids:
        print("  no CS-3 job was created by this server (it never reached the cluster)")
        return True
    end = time.monotonic() + wait_s
    while True:
        js = jobs(ids)
        for j in js:
            if j["phase"] == "QUEUED":
                subprocess.run(["csctl", "cancel", "job", j["id"]], capture_output=True, timeout=60)
        if all(j["phase"] not in ACTIVE for j in js) or time.monotonic() > end:
            break
        time.sleep(5)
    ok = all(j["phase"] not in ACTIVE for j in js)
    for j in js:
        print(f"  {j['id']}: {j['phase']}" + ("" if j["phase"] not in ACTIVE else " (still active)"))
    print("  the CS-3 is released" if ok else "  the job is still active: check again with csctl get jobs --my-jobs")
    return ok


def main():
    if len(sys.argv) >= 6 and sys.argv[1] in ("json", "text"):
        st = state(*sys.argv[2:6])
        print(json.dumps(st) if sys.argv[1] == "json" else "\n".join(describe(st)))
        return 0
    if len(sys.argv) >= 3 and sys.argv[1] == "released":
        wait = float(sys.argv[sys.argv.index("--wait") + 1]) if "--wait" in sys.argv else 120.0
        return 0 if released(sys.argv[2], wait) else 1
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
