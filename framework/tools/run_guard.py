#!/usr/bin/env python3
"""Run a CS-3 client and stop it when it hangs. framework/tools/alcf_job.py ships this file with every job and starts the test through it.

    python3 run_guard.py --silence 420 --load 2700 --deadline 1200 -- PYTHON test.py --mode hw --artifact FILE       # output in run.log
    python3 run_guard.py --check "test.py --dir hw/x --prompts /data/long --out tokens.json"                         # inputs that do not exist

A run goes through three phases, and only the run's own state decides in which one it is (other jobs of the account do not count):

    queue    until the SDK client has written wsjob-<id>-cluster-details.json into its working directory (here or below), which it does when the cluster has
             given the job a system. Time with a job of the account QUEUED is waiting, neither silence nor running time.
    load     until the log says that the runtime is up (--up). The load prints nothing, for 2 minutes (a region) to 25 (18,600 PE programs): limit --load. The minute in
             which the cluster sets the job up, queued no more and without a details file yet, is silent, too, and has this limit.
    run      once the program is loaded, and only then, a client that prints nothing for --silence seconds hangs.

--deadline is the longest time the run may hold a system, load included. A client over a limit gets SIGTERM, on which the SDK releases the system. If the cluster job is
still there afterwards, the command that ends it is printed. Exit status: the client's, or 1 if it was stopped.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

DETAILS = re.compile(r"wsjob-(\w+)-cluster-details\.json")
DEPTH = 5                        # directories below the run's that are searched for it (a service has a working directory of its own)
QUEUE_LIMIT = 24 * 3600


class Phases:
    """The decision, without clocks or processes: `step` gets what is seen at a time and returns None, or why the run has to be stopped."""

    def __init__(self, start, silence, load, deadline, queue_limit=QUEUE_LIMIT):
        self.start = self.last = self.fresh = start              # fresh: silence is counted from here at the earliest
        self.silence, self.load, self.deadline, self.queue_limit = silence, max(load, silence), deadline, queue_limit
        self.queued, self.system_at, self.up_at = 0, None, None

    def step(self, now, system, waiting, log_time, up):
        """system: a system has been given to the run; waiting: a job of the account is queued; log_time: the last output; up: the log says so."""
        if self.system_at is None:
            if system:
                self.system_at = self.fresh = now
            elif waiting:
                self.queued += now - self.last
                self.fresh = now
        if up and self.up_at is None:
            self.up_at = now
        self.last = now
        quiet, held = now - max(log_time, self.fresh), now - self.start - self.queued
        loading = self.up_at is None
        if self.queued > self.queue_limit:
            return f"waited {self.queued:.0f} s for a system"
        if quiet > (self.load if loading else self.silence):
            return f"stall {quiet:.0f} s{' before the program was loaded' if loading else ''} / running {held:.0f} s (queued {self.queued:.0f} s)"
        if held > self.deadline:
            return f"running {held:.0f} s, the deadline is {self.deadline} s (queued {self.queued:.0f} s)"
        return None


def own_job(root, since):
    """The id of the cluster job whose details file was written below `root` at or after `since` (a file's time), or None."""
    found, top = [], str(root).count(os.sep)
    for d, dirs, names in os.walk(root):
        if d.count(os.sep) - top >= DEPTH:
            dirs.clear()
        for n in names:
            m = DETAILS.fullmatch(n)
            if m and os.path.getmtime(os.path.join(d, n)) >= since:
                found.append((os.path.getmtime(os.path.join(d, n)), "wsjob-" + m[1]))
    return max(found)[1] if found else None


def csctl(*args):
    """csctl's output, or None if it does not answer."""
    try:
        r = subprocess.run(["csctl", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60, check=False)
        return r.stdout.decode() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def waiting_now(before):
    """Is an execute job of the account queued? `before` if the cluster does not answer."""
    out = csctl("get", "jobs", "--my-jobs")
    return before if out is None else any("QUEUED" in x and " execute " in x for x in out.splitlines())


def missing_inputs(test, creates=(), cwd="."):
    """Arguments of a test that name a path which does not exist (or an empty directory). A path is an argument with a slash, or several with commas between them;
    what the test writes (--out.., and `creates`) is not looked for."""
    out, option = [], ""
    for k, word in enumerate(shlex.split(test)):
        if word.startswith("--"):
            option, eq, word = word.partition("=")
            if not eq:
                continue
        for p in word.split(","):
            if (k and "/" not in p) or option.startswith("--out") or p in creates or re.search(r"[*?$\s]", p) or not p:
                continue
            f = Path(cwd, p)
            if not f.exists():
                out.append(p)
            elif f.is_dir() and not any(f.iterdir()):
                out.append(p + " (an empty directory)")
    return out


def say(text):
    print(f"{text} {time.strftime('%FT%TZ', time.gmtime())}", flush=True)


def stop(client, job):
    """SIGTERM, again every minute; KILL after ten. Then: does the cluster job still hold a system?"""
    for _ in range(10):
        client.terminate()
        try:
            client.wait(60)
            break
        except subprocess.TimeoutExpired:
            pass
    else:
        client.kill()
        client.wait()
    if job is None:
        return
    state = ""
    for _ in range(12):
        state = csctl("get", "job", job, "-ojson") or ""
        m = re.search(r'"phase":\s*"(\w+)"', state)
        if not m or m[1] not in ("RUNNING", "QUEUED"):
            return
        time.sleep(15)
    say(f"WARNING the client has ended, its cluster job has not and holds a system. To end it: csctl cancel job {job}")


def guard(cmd, a):
    root = Path.cwd()
    mark = root / ".run-started"
    mark.touch()
    since, log = mark.stat().st_mtime, root / a.log                      # (file times are compared with file times: the server's clock)
    with open(log, "wb") as f:
        client = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, close_fds=False)      # close_fds: the client keeps the job's slot, too
    p = Phases(time.time(), a.silence, a.load, a.deadline)
    job, waiting, up, read, tail, why = None, False, False, 0, b"", None
    while why is None:
        try:
            client.wait(a.poll)
            break
        except subprocess.TimeoutExpired:
            pass
        if job is None:
            waiting = waiting_now(waiting)
            job = own_job(root, since)
            if job:
                say(f"{job} has a system (queued {p.queued:.0f} s)")
        if not up:
            with open(log, "rb") as f:                                   # only what is new, and the end of what came before
                f.seek(read)
                new = f.read()
            up = bool(re.search(a.up.encode(), tail + new))
            read, tail = read + len(new), (tail + new)[-200:]
        now = time.time()
        age = max(0.0, now - log.stat().st_mtime)
        first = p.up_at is None
        why = p.step(now, job is not None, waiting, now - age, up)
        if first and p.up_at is not None and p.system_at is not None:
            say(f"program loaded ({p.up_at - p.system_at:.0f} s)")
    if why:
        say(f"WATCHDOG {why}, stopping the client")
        stop(client, job)
    print(f"queued for a system: {p.queued:.0f} s", flush=True)
    return 1 if why else client.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--silence", type=float, default=420, help="seconds without output that a running client may take")
    ap.add_argument("--load", type=float, default=2700, help="seconds that the program load may take")
    ap.add_argument("--deadline", type=float, default=1200, help="seconds that the run may hold a system")
    ap.add_argument("--up", default="runtime up|SdkRuntime up", help="regular expression: the program is loaded")
    ap.add_argument("--log", default="run.log")
    ap.add_argument("--poll", type=float, default=15, help="seconds between two looks")
    ap.add_argument("--check", metavar="TEST", help="only look for the inputs of this test")
    ap.add_argument("--creates", action="append", default=[], help="with --check: a path that the test itself writes")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command")
    a = ap.parse_args()
    if a.check is not None:
        missing = missing_inputs(a.check, a.creates)
        for p in missing:
            print(f"input of the test not found: {p}", file=sys.stderr)
        return 3 if missing else 0
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command")
    return guard(cmd, a)


if __name__ == "__main__":
    sys.exit(main())
