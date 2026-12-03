"""Helper of the Mac scripts: reads the launcher's `qwen38 status --json` (from stdin) and checks the local tunnel.

    python3 qwen38_mac.py phase < status.json      # one line; exit 0 ready, 3 starting, 4 not running,
                                                   # 5 released after its idle time (the line says so plainly)
    python3 qwen38_mac.py port < status.json       # the server's port
    python3 qwen38_mac.py wait-local PORT KEYFILE SECONDS   # until /health answers through the tunnel

Standard library only (macOS's /usr/bin/python3 will do).
"""
import json
import re
import sys
import time
import urllib.request

READY, STARTING, DOWN, RELEASED = 0, 3, 4, 5
CLUSTER = ("UNAVAILABLE", "status: 503", "cluster-side error")


def minutes(s):
    return f"{s / 60:.0f} min" if s >= 120 else f"{s:.0f} s"


def reason(log_tail):
    """Why a server stopped, from its log's last lines."""
    for line in reversed(log_tail):
        if "stopping" in line:
            text = line.split("stopping", 1)[1].lstrip(" :").replace("after an error: ", "")
            if any(c in line for c in CLUSTER):
                return ("the CS-3 service returned UNAVAILABLE (503); this is a cluster-side error, not the engine; "
                        "retry in a few minutes")
            return text
    if any(any(c in line for c in CLUSTER) for line in log_tail):
        return "the CS-3 service returned UNAVAILABLE (503); this is a cluster-side error, not the engine; retry in a few minutes"
    return log_tail[-1] if log_tail else "no log"


def released(why):
    """The plain line for a service released after its idle time (the server's stop reason "not used for 30 min
    (--idle-release)"), else None."""
    m = re.search(r"not used for ([0-9.]+ (?:s|min|h))", why or "")
    if m:
        return f"The service was released after {m.group(1)} without use. Run qwen38-start to load it again."
    return None


def phase(st):
    """(exit code, one line) for a status JSON."""
    h, jobs = st.get("health"), st.get("jobs") or []
    if not st.get("running"):
        why = reason(st.get("log_tail") or [])
        return (RELEASED, released(why)) if released(why) else (DOWN, "not running: " + why)
    if not h:
        return STARTING, "starting the server"
    srv = h.get("server") or {}
    up = minutes(srv.get("uptime_s") or 0)
    if h.get("status") == "ok":
        idle = srv.get("idle_release_s")
        return READY, (f"ready: context {srv.get('capacity')} positions, new conversation "
                       f"{'by reload' if srv.get('reset') == 'reload' else 'on chip'}, loaded in {minutes(srv.get('load_s') or 0)}"
                       + (f"; the CS-3 is released after {minutes(idle)} without use, or by qwen38-stop" if idle else ""))
    if h.get("status") == "loading":
        job = jobs[-1]["phase"] if jobs else None
        msg = srv.get("message", "")
        if job == "QUEUED":
            return STARTING, f"queued for a CS-3 (the cluster's queue), {up}"
        if not job or "taking a CS-3" in msg:
            return STARTING, f"loading the program onto the CS-3, {up}"
        return STARTING, f"loading, {up}: {msg[:110]}"
    if released(srv.get("stop_reason")):
        return RELEASED, released(srv.get("stop_reason"))
    return DOWN, f"{h.get('status')}: {srv.get('stop_reason') or srv.get('message', '')}"


def wait_local(port, keyfile, seconds):
    key = open(keyfile).read().strip()
    end = time.monotonic() + float(seconds)
    while time.monotonic() < end:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/health", headers={"Authorization": "Bearer " + key})
            if json.loads(urllib.request.urlopen(req, timeout=5).read()).get("status") == "ok":
                return 0
        except Exception:
            pass
        time.sleep(1)
    return 1


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("phase", "port"):
        try:
            st = json.load(sys.stdin)
        except ValueError:
            print("no status from cer-usn-01 (is the release there?)")
            return DOWN
        if cmd == "port":
            print(st["port"])
            return 0
        code, text = phase(st)
        print(text)
        return code
    if cmd == "wait-local" and len(sys.argv) == 5:
        return wait_local(*sys.argv[2:5])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
