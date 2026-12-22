#!/usr/bin/env python3
"""framework/tools/run_guard.py and the job scripts of alcf_job.py, without a cluster:  python3 framework/tests/test_run_guard.py

The decision is replayed on the timelines of real runs (start, scheduled, details file, "runtime up", last output; seconds). Then a stub client runs under the guard with
a stub csctl, with limits of seconds.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import alcf_job                                       # noqa: E402
from run_guard import Phases, missing_inputs          # noqa: E402

alcf_job.PY = "/venv/bin/python"
LIMITS = dict(silence=420, load=2700, deadline=7200)


def replay(system, up, output, end, queued_by_others=(), poll=15, scheduled=None, **limits):
    """When and why the guard stops a run with these times, or (None, ..): outputs are the times of its log lines; the run's own job is queued until `scheduled` (None: until
    it has its system), and others of the account are in the intervals `queued_by_others`."""
    p = Phases(0, **dict(LIMITS, **limits))
    for t in range(poll, end, poll):
        waiting = 8 <= t < (system if scheduled is None else scheduled) or any(a <= t < b for a, b in queued_by_others)
        why = p.step(t, t >= system, waiting, max((x for x in output if x <= t), default=0), up is not None and t >= up)
        if why:
            return t, why, p
    return None, None, p


# a wafer of 15 regions: no word for 1,468 s of load, while other sessions of the account wait for a system
t, why, p = replay(20, 1488, [7, 13, *range(1488, 1860, 5)], 1860, [(300, 600)])
assert t is None and p.up_at == 1500 and p.queued <= 30, (t, why, p.queued)
# 890 s in the queue, then 1,396 s of load, then output
t, why, p = replay(930, 2286, [7, *range(2286, 2740, 10)], 2740, [(1000, 1900)])
assert t is None and 900 <= p.queued <= 945, (t, why, p.queued)
# the client hangs at 2,000 s while another job of the account is queued all the time: found after the silence limit, not never
t, why, p = replay(440, 932, [8, *range(932, 2000, 5)], 20000, [(0, 20000)])
assert 2000 + 420 <= t <= 2000 + 420 + 30 and "stall" in why, (t, why)
# 59 s without a word while the cluster sets the job up (no longer queued, no system yet), with a silence limit of 20 s: smoke-001 on the CS-3
t, why, p = replay(61, 76, [2, 61, *range(73, 85, 2)], 85, poll=5, scheduled=0, silence=20, load=900)
assert t is None and p.system_at == 65 and p.up_at == 80, (t, why)
# the load hangs: its own limit, also for a client that never reaches the cluster; a run that goes on too long: the deadline; hours in the queue are no silence
assert replay(440, None, [8], 20000)[0] in range(440 + 2700, 440 + 2700 + 45) and "before the program was loaded" in replay(440, None, [8], 20000)[1]
assert replay(10 ** 9, None, [3], 20000, queued_by_others=())[2].queued > 10000
p = Phases(0, **LIMITS)
assert [p.step(t, False, False, 3, False) for t in (15, 435, 2700)] == [None] * 3 and "stall" in p.step(2715, False, False, 3, False)
t, why, _ = replay(20, 500, range(0, 90000, 10), 90000)
assert 7200 < t < 7260 and "deadline" in why
assert replay(20, None, range(0, 7000, 100), 7000)[0] is None                # a client that never says "runtime up", but goes on writing

# the job scripts: limits can be read back (requeue), also from scripts written before the guard existed
a = type("A", (), dict(priority=1, name="x-001", lock_wait=60, test="t/run.py --dir hw/x --out o.json", watchdog=300, load_limit=1800, deadline=5400))
script = alcf_job.job_script(a, "touch .started\n")
assert alcf_job.limits_of(script) == (a.test, 300, 1800, 5400)
assert subprocess.run(["sh", "-n"], input=script.encode(), check=False).returncode == 0
old = ('/venv/bin/python models/a/run.py --dir hw/b --new 5 --mode hw --artifact "$ART" > run.log 2>&1 &\n'
       '  if [ "$AGE" -gt 900 ] || [ "$RUN" -gt 5400 ]; then\n')
assert alcf_job.limits_of(old) == ("models/a/run.py --dir hw/b --new 5", 900, None, 5400)

CLIENT = '''import pathlib, sys, time
print("starting", flush=True)
for step in sys.argv[1:]:
    what, _, s = step.partition(":")
    if what == "system": pathlib.Path("state").mkdir(exist_ok=True); pathlib.Path("state/wsjob-abc123-cluster-details.json").write_text("{}")
    elif what == "up": print("[   1.0 s] runtime up", flush=True)
    elif what == "say": print("working", flush=True)
    elif what == "fail": sys.exit(5)
    time.sleep(float(s or 0))
'''
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d / "client.py").write_text(CLIENT)
    (d / "data").mkdir()
    (d / "data/in.npz").write_text("x")
    (d / "empty").mkdir()
    # arguments of real tests: files, directories, several with commas, outputs, numbers
    line = "client.py --dir data --prompts data/in.npz,{} --t0 0,1000 --modes 3:1 --max-new 400 --out new/tokens.json --stamps stamps.npz"
    assert missing_inputs(line.format("data"), cwd=d) == []
    assert missing_inputs(line.format("/no/such/dir"), cwd=d) == ["/no/such/dir"]
    assert missing_inputs(line.format("/no/such/dir"), ["/no/such/dir"], d) == []
    assert missing_inputs("gone.py --dir empty/ --data=data/out.npz", cwd=d) == ["gone.py", "empty/ (an empty directory)", "data/out.npz"]

    (d / "csctl").write_text('#!/bin/sh\necho "NS NAME TYPE"\necho "job-operator wsjob-other execute P2 (299) 22m 3m39s QUEUED (1)"\n')      # somebody else's job waits all the time
    (d / "csctl").chmod(0o755)
    (d / "wsjob-old-cluster-details.json").write_text("{}")                  # the compile's
    os.utime(d / "wsjob-old-cluster-details.json", (1, 1))

    def run(*steps, silence=1.2, load=3.0, deadline=30.0):
        t0 = time.time()
        r = subprocess.run([sys.executable, str(TOOLS / "run_guard.py"), "--poll", "0.2", "--silence", str(silence), "--load", str(load), "--deadline", str(deadline), "--",
                            sys.executable, "client.py", *steps], cwd=d, capture_output=True, text=True, env=dict(os.environ, PATH=f"{d}:{os.environ['PATH']}"), check=False)
        for f in d.glob("state/*"): f.unlink()
        return r.returncode, r.stdout, time.time() - t0

    rc, out, _ = run("say:2.5", "system:2", "up:0.3", "say:0.3")             # longer in the queue and in the load than the silence limit
    assert rc == 0 and "WATCHDOG" not in out and "wsjob-abc123 has a system" in out and "program loaded" in out, out
    assert (d / "run.log").read_text().count("working") == 2
    rc, out, dt = run("system:0.5", "up:0.1", "say:60")                      # hangs while the other job waits
    assert rc == 1 and "WATCHDOG stall" in out and dt < 10, (out, dt)
    rc, out, dt = run("system:60")                                           # hangs in the load
    assert rc == 1 and "before the program was loaded" in out and 3 < dt < 12, (out, dt)
    rc, out, _ = run("system:0.3", "fail")
    assert rc == 5 and "WATCHDOG" not in out, out
print("run_guard: all as expected")
