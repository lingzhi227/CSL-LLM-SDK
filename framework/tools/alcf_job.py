"""Run one experiment on ALCF CS-3: compile on the cluster, then run the test.

    python3 framework/tools/alcf_job.py submit gptoss-001 --layout hw/gptoss20b/layout.csl --channels 16 --compile-mem 64 \
        --test "models/gptoss20b/tests/run_wafer.py --dir hw/gptoss20b --model MODEL --prompts DIR --out tokens.json"
    python3 framework/tools/alcf_job.py status gptoss-001
    python3 framework/tools/alcf_job.py rerun  gptoss-001 --test "..."   # same artifact, run again
    python3 framework/tools/alcf_job.py fetch  gptoss-001      # -> runs/<name>/
    python3 framework/tools/alcf_job.py register older-run      # put a run compiled before keys into the cache

(--flags takes its value after "=", since the value itself starts with "--".)

Compiles are the bottleneck (a full-wafer build is 80-150 min of cluster compile plus a ~20 min load), so:
  * every submit computes a compile key: a hash of what cslc reads (the layout and the .csl files it reaches,
    the flags, the SDK). When an artifact with that key exists in ARTIFACT_CACHE, the run reuses it and
    does not compile; a submit whose key is being compiled by another run waits for that build.
    A host-side or test-only change therefore costs no compile: submit it under a new name (the new tree's
    tests run on the cached artifact) or `rerun` the old run (same tree, same artifact).
    --reuse-only fails instead of compiling (use it for test-only changes); --no-reuse forces a build.
  * --compile-only builds (or finds) the artifact and stops, without a CS-3 slot: build a release
    candidate ahead of its run.
  * --compile-cpu sets the SdkCompiler CPU request (millicores, default 4000); the management node is
    shared, so raise it only where it has been shown to help.

The committed tree (git archive HEAD of the repository) plus the layout's
directory and any --include paths from the working tree are copied to a fresh remote dir
<CSL_ALCF_PROJECT>/runs/<name>/. A detached job script then:
  1. compiles with SdkCompiler (full 762x1172 fabric, offset 4,1) without the lock, so a long
     compile never holds up other hardware runs,
  2. takes one of the account's CS-3 slots (CSL_CS3_SLOTS, one per system of the cluster) in priority
     order (--priority 0 first .. 3 last; FIFO within a priority; waits up to --lock-wait s),
  3. refuses to start if that many execute jobs of this account are already active (compile jobs of
     other runs may be),
  4. runs the test with --mode hw --artifact <artifact> through framework/tools/run_guard.py, which stops the
     client (SIGTERM, the SDK then releases the system) if the program load takes longer than --load-limit, if
     run.log does not grow for --watchdog s after it, or if the run holds a system longer than --deadline. The time
     in the cluster queue does not count (submit as soon as a run is defined; the queue orders us fairly with other
     users), and other jobs of the account make no difference.
Before anything starts, the test's arguments that name a path are looked up on the node: a missing input stops the
submit at once instead of after the queue and the load.
SdkRuntime/SdkCompiler context managers release every cluster job they create.
Runs on your own machine. Every remote command goes through a session helper (CSL_ALCF_SESSION):
`sh HELPER host CMD` runs CMD on the user node cer-usn-01 (`host2`: cer-usn-02) over an SSH connection that
you opened and authenticated yourself. The tool never logs in.

Simulator and SDK debugging runs (no CS-3, no hardware lock) can go to the ALCF user node too: it has
SDK 2.10.1 at /software/cerebras/cs_sdk-2.10 (cslc, cs_python, csdb). The node is shared (64 cores, many
users): runs are niced, and keep --threads modest (<= 8) and at most a few runs at a time.

    python3 framework/tools/alcf_job.py sim NAME --include DIR \
        --cmd "cslc DIR/layout.csl --arch=wse3 --fabric-dims=FW,FH --fabric-offsets=4,1 --memcpy --channels=1 \
               -o DIR/out && cs_python tests/test_region_gdn.py --plan DIR/plan.json"
    python3 framework/tools/alcf_job.py status NAME; python3 framework/tools/alcf_job.py fetch NAME

(DIR: a layout generated locally, e.g. by gen/mlp.py; FW, FH: its program size plus 7 columns and 2 rows.)

A sim job stops itself on a simulator FATAL (`FATAL:` or `Stopping due to fatal` in a sim.log of its run dir, checked
every 30 s): job.out gets `FAIL sim FATAL <line>` and the job's process group is killed, as at the deadline.

Waiting: one call, not a hand-written loop:

    python3 framework/tools/alcf_job.py wait NAME [NAME ...] --timeout 14400 [--quiet-max 30]

returns as soon as one of the jobs ends (DONE / FAIL in job.out), shows a failure signature (a FATAL in sim.log;
`stalled`, `RuntimeError` or `Traceback` in run.log), or the timeout passes; with --quiet-max M also when a running
CS-3 job's run.log has not grown for M minutes (not for sims: their f_init is silent for hours). It prints each job's
state and its last relevant lines and exits 0 only if every job is DONE. One ssh per node per minute.

`--node auto` (the default) sends a sim run to the least-loaded node (load per core; the shared ALCF user
nodes count 1.5x): alcf = cer-usn-01 and alcf2 = cer-usn-02 (CS-3 jobs are always submitted from
cer-usn-01), plus any machines of your own that CSL_SIM_NODES lists. `--node NAME` names one;
status/fetch find the run again (runs/.sim-nodes.json) and take the same --node.

Configuration (environment variables):
  CSL_ALCF_SESSION   the session helper [~/bin/alcf-session.sh]
  CSL_ALCF_PROJECT   required (except for simulations on nodes of your own): a directory of yours on ALCF's file system, e.g. /projects/<your-project>/csl-llm-sdk.
                        Runs go to runs/ under it, the hardware slots' lock files to
                        hardware/
  CSL_ARTIFACT_CACHE the artifact cache (<compile key>.json -> a compiled artifact)
                        [<CSL_ALCF_PROJECT>/artifact-cache]
  CSL_ALCF_PYTHON    required for submit / rerun / register / requeue: the python of your Cerebras SDK 2.10
                        client environment on the user node
  CSL_CS3_SLOTS      CS-3 systems this account may hold at once [4, the cluster's systems]
  CSL_SIM_NODES      a JSON file of extra simulation nodes, {name: {"ssh": HOST, "root": RUN_DIR,
                        "sdk": SDK_DIR}}, SDK_DIR holding cslc and cs_python of SDK 2.10.1; HOST "local":
                        this machine. Simulations there need no other variable [none]
  CSL_PACK_VIA       LOCAL_PREFIX=HOST:REMOTE_PREFIX: pack a tree under LOCAL_PREFIX on HOST (over ssh, at
                        REMOTE_PREFIX) instead of here (see `packed`) [none]
"""
import argparse
import io
import json
import os
import re
import sys
import shlex
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SESSION = ["sh", os.environ.get("CSL_ALCF_SESSION", str(Path.home() / "bin/alcf-session.sh")), "host"]
PROJECT = os.environ.get("CSL_ALCF_PROJECT", "")    # required (require_site): a directory of the researcher's
REMOTE = f"{PROJECT}/runs"
PY = os.environ.get("CSL_ALCF_PYTHON", "")           # required for the commands that run python on the node
LOCK = f"{PROJECT}/hardware/hardware.lock"
ARTIFACT_CACHE = os.environ.get("CSL_ARTIFACT_CACHE", f"{PROJECT}/artifact-cache")   # <key>.json
QUEUE = f"{PROJECT}/hardware/queue"     # priority tickets: <prio>.<ns>.<pid>.<name>
PRIORITIES = {0: "first", 1: "high", 2: "normal", 3: "low"}   # order for the CS-3 slots
NICE = {0: 5, 1: 8, 2: 12, 3: 19}     # simulation runs on the shared nodes


SLOTS = int(os.environ.get("CSL_CS3_SLOTS", "4"))   # CS-3 systems this account may hold at once


def acquire_sh(prio, name, wait):
    """Shell that takes one of SLOTS hardware slots (fd 9) in priority order. Slot 0 is LOCK (what older
    job scripts flock), slot k > 0 is LOCK.k. A waiting run tries a slot only when no live waiting ticket
    of a higher priority (lower number), or an earlier one of the same priority, is ahead of it; tickets
    move from queue/wait to queue/run when a slot is taken and vanish when the run exits; dead runs'
    tickets are dropped (all runs live on one user node)."""
    # priorities 2 and 3 never take the last slot, so a priority 0 / 1 run always has a system within one run
    slots = " ".join(str(k) for k in range(SLOTS if prio <= 1 else SLOTS - 1))
    return f"""mkdir -p {QUEUE}/wait {QUEUE}/run
MYTS=$(date +%s%N)
B={prio}.$MYTS.$$.{name}
T={QUEUE}/wait/$B
: > "$T"
trap 'rm -f "{QUEUE}/wait/$B" "{QUEUE}/run/$B"' EXIT
echo "waiting for a CS-3 slot (priority {prio}, {SLOTS} slots) $(date -u +%FT%TZ)"
START=$(date +%s)
GOT=""
while :; do
  AHEAD=""
  for f in {QUEUE}/wait/* {QUEUE}/run/*; do
    [ -e "$f" ] && [ "$f" != "$T" ] || continue
    b=${{f##*/}}; tp=${{b%%.*}}; r=${{b#*.}}; ts=${{r%%.*}}; r=${{r#*.}}; tpid=${{r%%.*}}
    kill -0 "$tpid" 2>/dev/null || {{ rm -f "$f"; continue; }}
    case "$f" in {QUEUE}/run/*) continue;; esac
    if [ "$tp" -lt {prio} ] || {{ [ "$tp" -eq {prio} ] && [ "$ts" -lt "$MYTS" ]; }}; then AHEAD="$b"; break; fi
  done
  if [ -z "$AHEAD" ]; then
    for k in {slots}; do
      if [ "$k" = 0 ]; then L={LOCK}; else L={LOCK}.$k; fi
      exec 9>>"$L"
      if flock -n 9; then GOT=$k; break; fi
      exec 9>&-
    done
    [ -n "$GOT" ] && break
  fi
  [ $(( $(date +%s) - START )) -gt {wait} ] && {{ echo "FAIL hardware lock busy (ahead: $AHEAD)"; exit 75; }}
  sleep 10
done
mv "$T" "{QUEUE}/run/$B"
echo "slot $GOT taken (priority {prio}) $(date -u +%FT%TZ)"
"""
# A network mount's client (SMB, for one) can serve stale bytes of a file just rewritten on the server, so a
# tree on such a mount is packed on the file server, which reads its disk directly:
# CSL_PACK_VIA="LOCAL_PREFIX=HOST:REMOTE_PREFIX" (see `packed`).
PACK_VIA = os.environ.get("CSL_PACK_VIA", "")
FABRIC = "--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1 --memcpy"

COMPILE_PY = '''import json, sys
from pathlib import Path
from cerebras.sdk.client import SdkCompiler
layout, flags, mem_gb, cpu = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
# the whole model tree is the app, so relative module imports (../lib/*.csl) resolve
with SdkCompiler(disable_version_check=True, resource_cpu=cpu, resource_mem=mem_gb << 30) as c:
    art = c.compile(str(Path.cwd()), layout, flags + " -o out", str(Path.cwd()))
Path("artifact.json").write_text(json.dumps({"artifact": str(art), "flags": flags}) + "\\n")
print("ARTIFACT", art)
'''

# The compile key: everything cslc reads. CSL programs import only .csl files and SDK modules (<memcpy/...>,
# <layout>, ...), and parameters come from the flags, so the key hashes the layout and the .csl files it reaches
# (its @set_tile_code programs and, recursively, their @import_module files, resolved like cslc: relative to the
# importing file, the shipped tree as root; path and bytes), the layout path, the flags (whitespace normalized) and
# the SDK. Adding or changing a .csl file the layout does not reach (e.g. a flag-gated program) keeps the key; any
# change to a reached file makes a new one. If the scan cannot resolve the imports (a computed path, a file outside
# the tree), the key hashes every shipped .csl file as before ("keyall", printed on stderr). Keys of this scheme
# ("closure") differ from the earlier ones once: `register NAME` re-keys an older run into the cache.
KEY_FN = r"""import hashlib, os, re, sys
from pathlib import Path
SDK = "cs_sdk-2.10 SdkCompiler (venv-2.10.1)"
_STR = re.compile(r'"([^"\n]*)"')
_COMMENT = re.compile(r'//[^\n]*')


def _refs(text, call):
    # string literals of the first argument of every `call(` ... (an `if (c) "a" else "b"` gives both; a name stands for the
    # file's string constant of that name, `const F = "lib/x.csl";`); None if a path is neither (a computed path)
    consts = dict(re.findall(r'const\s+(\w+)\s*(?::\s*\w+\s*)?=\s*"([^"\n]*\.csl)"', text))
    out, i = [], 0
    while True:
        i = text.find(call + "(", i)
        if i < 0:
            return out
        j, depth, k = i + len(call) + 1, 1, i + len(call) + 1
        while k < len(text) and depth > 0:
            depth += {"(": 1, ")": -1}.get(text[k], 0)
            k += 1
        arg = text[j:k - 1]
        if call == "@set_tile_code":                     # (x, y, "prog", ...): the third argument
            lits = _STR.findall(arg)
            if not lits:
                return None
            out.append(lits[0])
        else:
            head = arg.split(",")[0] if not arg.lstrip().startswith("if") else arg.split(" else ")[0] + " else " \
                + arg.split(" else ")[1].split(",")[0]
            lits = _STR.findall(head) or [consts[n] for n in re.findall(r"\b\w+\b", head) if n in consts]
            if not lits:
                return None
            out += lits
        i = k


def closure(root, layout):
    # the .csl files (relative to root) the layout reaches, or None if a reference cannot be resolved. A path is looked up beside
    # the file that names it, else in the directory of the tile program it belongs to (where cslc resolves a module's imports)
    root = os.path.realpath(root)
    todo, seen = [(os.path.normpath(layout), None)], set()
    while todo:
        f, prog = todo.pop()
        if (f, prog) in seen:
            continue
        seen.add((f, prog))
        text = _COMMENT.sub("", Path(root, f).read_text())
        for call in ("@import_module", "@set_tile_code"):
            refs = _refs(text, call)
            if refs is None:
                return None
            for r in refs:
                if r.startswith("<"):                    # an SDK module (the SDK is in the key)
                    continue
                g = os.path.normpath(os.path.join(os.path.dirname(f), r))
                if prog and not os.path.isfile(os.path.join(root, g)):
                    g = os.path.normpath(os.path.join(prog, r))
                if g.startswith("..") or not os.path.isfile(os.path.join(root, g)):
                    return None
                todo.append((g, os.path.dirname(g) if call == "@set_tile_code" else prog))
    return sorted({f for f, _ in seen})


def key(root, layout, flags):
    files = None
    try:
        files = closure(root, layout)
    except (OSError, UnicodeDecodeError, IndexError):
        files = None
    scheme = "closure"
    if files is None:                                    # the earlier scheme: every shipped .csl file
        scheme = "keyall"
        print("compile key: the import scan did not resolve, hashing every .csl file", file=sys.stderr)
        files = []
        for d, dirs, names in os.walk(root):
            rel = os.path.relpath(d, root)
            if rel == ".":
                dirs[:] = [x for x in dirs if x != "out" and not x.startswith("wio_flows_tmpdir")]
            files += [os.path.normpath(os.path.join(rel, n)) for n in names if n.endswith(".csl") and not n.startswith("._")]
        files.sort()
    h = hashlib.sha256(f"{SDK}\nlayout {layout}\nflags {' '.join(flags.split())}\n".encode())
    if scheme == "closure":
        h.update(b"scheme closure\n")
    for f in files:
        data = Path(root, f).read_bytes()
        h.update(f"{f}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()[:32]
"""
KEY_PY = KEY_FN + """

if __name__ == "__main__":
    print(key(".", sys.argv[1], sys.argv[2]))
"""
REGISTER_PY = KEY_FN + """
import datetime, json, shlex
name, cache = sys.argv[1], sys.argv[2]
line = next(l for l in open("job.sh") if "compile_job.py" in l and not l.lstrip().startswith("#"))
args = shlex.split(line)
layout = args[args.index("compile_job.py") + 1]
e = json.load(open("artifact.json"))
if not os.path.isfile(e["artifact"]) or not os.path.getsize(e["artifact"]):
    sys.exit(f"{name}: artifact {e['artifact']} missing")
k = key(".", layout, e["flags"])
p = Path(cache, k + ".json")
if p.exists():
    print("already in the cache:", k, "built by", json.load(open(p)).get("run"))
else:
    t = datetime.datetime.fromtimestamp(os.path.getmtime(e["artifact"]), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    e.update(key=k, run=name, compiled=t)
    Path(cache).mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(e) + "\\n")
    tmp.rename(p)
    print("registered", k, e["artifact"])
"""

# Build step of a job: reuse the cached artifact of this compile key, wait for a run building the same key,
# or compile and add the result to the cache. The build lock is a directory holding the builder's PID
# (same node: every job runs on cer-usn-01), so a killed build never blocks the key.
BUILD_SH = """CACHE={cache}
KEY=$({py} compile_key.py {layout} {flags}) || {{ echo "FAIL compile key"; exit 1; }}
echo "compile key $KEY"
cached() {{ [ {noreuse} -eq 0 ] && [ -s "$CACHE/$KEY.json" ] && A=$({py} -c 'import json,sys;print(json.load(open(sys.argv[1]))["artifact"])' "$CACHE/$KEY.json") && [ -s "$A" ]; }}
mkdir -p "$CACHE"; HAVE=0; W=0
while :; do
  cached && break
  [ {reuse_only} -eq 1 ] && {{ echo "FAIL no cached artifact with key $KEY (--reuse-only)"; exit 1; }}
  if mkdir "$CACHE/$KEY.lock" 2>/dev/null; then echo $$ > "$CACHE/$KEY.lock/pid"; echo {name} > "$CACHE/$KEY.lock/run"; HAVE=1; break; fi
  P=$(cat "$CACHE/$KEY.lock/pid" 2>/dev/null || true)
  if [ -n "$P" ] && ! kill -0 "$P" 2>/dev/null; then rm -rf "$CACHE/$KEY.lock"; continue; fi
  [ $W -eq 0 ] && echo "waiting for the same build (run $(cat "$CACHE/$KEY.lock/run" 2>/dev/null)) $(date -u +%FT%TZ)"
  W=$((W + 30)); [ $W -gt 14400 ] && {{ echo "FAIL waited 4 h for the same build"; exit 1; }}
  sleep 30
done
if [ $HAVE -eq 0 ]; then
  {py} -c 'import json,sys;e=json.load(open(sys.argv[1]));json.dump(dict(artifact=e["artifact"],flags=e["flags"],key=e["key"],reused_from=e["run"]),open("artifact.json","w"))' "$CACHE/$KEY.json"
  echo "compile reused $A (built by $({py} -c 'import json,sys;print(json.load(open(sys.argv[1]))["run"])' "$CACHE/$KEY.json")) $(date -u +%FT%TZ)"
else
  echo "compile start $(date -u +%FT%TZ) (cpu {cpu})"
  if ! {py} compile_job.py {layout} {flags} {mem} {cpu} > compile.log 2>&1; then rm -rf "$CACHE/$KEY.lock"; echo "FAIL compile"; tail -30 compile.log; exit 1; fi
  {py} -c 'import json,sys,datetime;e=json.load(open("artifact.json"));e.update(key=sys.argv[1],run=sys.argv[2],compiled=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"));json.dump(e,open("artifact.json","w"));json.dump(e,open(sys.argv[3],"w"))' "$KEY" {name} "$CACHE/$KEY.json.tmp$$" && mv "$CACHE/$KEY.json.tmp$$" "$CACHE/$KEY.json"
  rm -rf "$CACHE/$KEY.lock"
  echo "compile done $(date -u +%FT%TZ)"
fi
"""

# The part of a job that needs a system: take a slot, run the test through framework/tools/run_guard.py (queue, load and silence limits).
JOB_SH = '''#!/bin/sh
set -u
cd "$(dirname "$0")"
{first}{acquire}if [ "$({own_exec})" -ge {slots} ]; then echo "FAIL {slots} own execute jobs already active"; exit 76; fi
ART=$({py} -c 'import json;print(json.load(open("artifact.json"))["artifact"])')
echo "run start $(date -u +%FT%TZ)"
{py} run_guard.py --silence {watchdog} --load {load} --deadline {deadline} -- {py} {test} --mode hw --artifact "$ART" || {{ echo "FAIL run"; tail -40 run.log; exit 1; }}
echo "DONE $(date -u +%FT%TZ)"
tail -30 run.log
'''
GUARD = Path(__file__).resolve().parent / "run_guard.py"


def job_script(a, first):
    """job.sh / rerun.sh: `first` (the build, or nothing), then the run with the limits of the command line."""
    return JOB_SH.format(first=first, py=PY, own_exec=OWN_EXEC, slots=SLOTS, acquire=acquire_sh(a.priority, a.name, a.lock_wait), test=a.test or "",
                         watchdog=a.watchdog, load=a.load_limit, deadline=a.deadline)


def limits_of(script):
    """(test, silence, load, deadline) of a job.sh or rerun.sh, also of those written before run_guard.py (load: None)."""
    run = next(x for x in script.splitlines() if "--mode hw --artifact" in x)
    m = re.search(r"run_guard\.py --silence (\d+) --load (\d+) --deadline (\d+) -- \S+ (.*) --mode hw --artifact", run)
    if m:
        return m[4], int(m[1]), int(m[2]), int(m[3])
    return (re.match(r"\S+ (.*) --mode hw --artifact", run)[1], int(re.search(r'"\$AGE" -gt (\d+)', script)[1]), None,
            int(re.search(r'"\$RUN" -gt (\d+)', script)[1]))


def check_inputs(a, dest, remove=False):
    """Stop now if an input of the test does not exist on the node, instead of after the queue and the load. remove: the directory was made by this submit."""
    cmd = f"{PY} run_guard.py --check {shlex.quote(a.test)}" + "".join(f" --creates {shlex.quote(c)}" for c in a.creates)
    r = subprocess.run(SESSION + [f"cd {shlex.quote(dest)} && {cmd}"], capture_output=True, timeout=120)
    if r.returncode == 3:
        if remove:
            remote(f"rm -r {shlex.quote(dest)}")
        raise SystemExit(f"{a.name}: not started\n{r.stderr.decode().strip()[-1500:]}\n(a path that the test itself writes: --creates PATH)")
    if r.returncode:
        raise SystemExit(f"{a.name}: not started, the look for its inputs failed ({r.returncode}): {r.stderr.decode().strip()[-1500:]}")


# own execute jobs (a system held by this account); compile jobs hold no system
OWN_EXEC = "csctl get jobs --my-jobs 2>/dev/null | awk 'NR > 1 && $3 == \"execute\"' | wc -l"


def remote(cmd, data=None, timeout=120, session=None):
    r = subprocess.run((session or SESSION) + [cmd], input=data, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise SystemExit(f"remote failed ({r.returncode}): {r.stderr.decode()[-1500:]}")
    return r.stdout.decode()


def _skip(rel):
    return (rel.name.startswith("._") or any(q.startswith("out") for q in rel.parts) or "__pycache__" in rel.parts
            or "build" in rel.parts or rel.suffix == ".npz" or rel.parts[0].startswith("wio_flows_tmpdir")
            or rel.name in ("sim.log", "sim_stats.json"))


def tar_of(files):
    """A tar of {name: text}."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        add_texts(t, files)
    return buf.getvalue()


def add_texts(t, files):
    for name, text in files.items():
        data = text.encode()
        info = tarfile.TarInfo(name); info.size = len(data); info.mode = 0o755
        t.addfile(info, io.BytesIO(data))


def pack_tree(extra, worktree_paths=()):
    """The committed tree (git archive HEAD), so other people's work in progress never
    reaches a hardware build, plus `worktree_paths` (untracked generated layout
    directories, extra test files) taken from the working tree, plus `extra` files."""
    base = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"], capture_output=True, check=True).stdout
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        print("note: uncommitted changes are NOT in this build:\n" + dirty, file=sys.stderr)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        names = set()
        with tarfile.open(fileobj=io.BytesIO(base)) as b:
            for m in b.getmembers():
                if m.isfile():
                    t.addfile(m, b.extractfile(m)); names.add(m.name)
        for wp in worktree_paths:
            src = (ROOT / wp)
            explicit = src.is_file()                 # an explicitly named file is shipped as is
            files = [src] if explicit else sorted(src.rglob("*"))
            for f in files:
                rel = f.relative_to(ROOT)
                if not f.is_file() or (not explicit and _skip(rel)) or str(rel) in names:
                    continue
                try:
                    data = f.read_bytes()
                except FileNotFoundError:
                    continue
                info = tarfile.TarInfo(str(rel)); info.size = len(data)
                t.addfile(info, io.BytesIO(data)); names.add(str(rel))
        add_texts(t, extra)
    return buf.getvalue()


def packed(extra, worktree_paths):
    """pack_tree, run where the files live: with CSL_PACK_VIA = LOCAL_PREFIX=HOST:REMOTE_PREFIX and this
    tree under LOCAL_PREFIX, on HOST (over ssh) in the same tree under REMOTE_PREFIX; here otherwise."""
    local, _, server = PACK_VIA.partition("=")
    local = local.rstrip("/")
    if not PACK_VIA or not str(ROOT).startswith(local + "/"):
        return pack_tree(extra, worktree_paths)
    pack_host, _, remote_prefix = server.partition(":")
    wroot = remote_prefix.rstrip("/") + str(ROOT)[len(local):]
    r = subprocess.run(["ssh", pack_host, f"cd {shlex.quote(wroot)} && python3 framework/tools/alcf_job.py pack"],
                       input=json.dumps(dict(extra=extra, paths=list(worktree_paths))).encode(),
                       capture_output=True, timeout=300)
    if r.returncode != 0:
        raise SystemExit(f"pack on {pack_host} failed: {r.stderr.decode()[-1500:]}")
    sys.stderr.write(r.stderr.decode())
    return r.stdout


def pack_cmd(a):
    """stdin: {"extra": {name: text}, "paths": [...]} -> stdout: the tar (submit's packing step)."""
    spec = json.loads(sys.stdin.read())
    sys.stdout.buffer.write(pack_tree(spec["extra"], spec["paths"]))


def submit(a):
    if a.no_reuse and a.reuse_only:
        raise SystemExit("--no-reuse and --reuse-only exclude each other")
    if not a.compile_only and not a.test:
        raise SystemExit("--test is required (unless --compile-only)")
    dest = f"{REMOTE}/{a.name}"
    layout, flags = shlex.quote(a.layout), shlex.quote(f"{FABRIC} --channels={a.channels} {a.flags}")
    build = BUILD_SH.format(cache=ARTIFACT_CACHE, py=PY, layout=layout, flags=flags, mem=a.compile_mem, cpu=a.compile_cpu,
                            name=shlex.quote(a.name), noreuse=int(a.no_reuse), reuse_only=int(a.reuse_only))
    if a.compile_only:
        build += 'echo "DONE compile only $(date -u +%FT%TZ)"; exit 0\n'
    remote(f"mkdir -p {REMOTE} && mkdir {shlex.quote(dest)} && tar -xf - -C {shlex.quote(dest)}",
           packed({"compile_job.py": COMPILE_PY, "compile_key.py": KEY_PY, "run_guard.py": GUARD.read_text(), "job.sh": job_script(a, "touch .started\n" + build)},
                  [str(Path(a.layout).parent)] + list(a.include)), timeout=300)
    if a.test and not a.compile_only:
        check_inputs(a, dest, remove=True)
    remote(f"cd {shlex.quote(dest)} && setsid -f sh job.sh > job.out 2>&1 < /dev/null")
    print(remote(f"sleep 3; cat {dest}/job.out"))


def register(a):
    """Add a run compiled before compile keys existed (or by hand) to the artifact cache, so later submits
    with the same CSL sources and flags reuse its artifact."""
    print(remote(f"cd {shlex.quote(REMOTE + '/' + a.name)} && {PY} - {shlex.quote(a.name)} {ARTIFACT_CACHE}",
                 REGISTER_PY.encode()).strip())


def rerun(a):
    """Run the test again on the already compiled artifact (e.g. after a transient cluster error)."""
    dest = f"{REMOTE}/{a.name}"
    remote(f"tar -xf - -C {shlex.quote(dest)}", tar_of({"run_guard.py": GUARD.read_text(), "rerun.sh": job_script(a, 'echo "rerun"\n')}))
    check_inputs(a, dest)
    remote(f"cd {dest} && setsid -f sh rerun.sh > job.out 2>&1 < /dev/null")
    print(remote(f"sleep 3; cat {dest}/job.out"))


SIM = "/software/cerebras/cs_sdk-2.10"
# simulation worker nodes: how to reach them, where runs live, where SDK 2.10.1 is (same SIF build everywhere)
NODES = {
    "alcf": dict(session=SESSION, root=REMOTE, sdk=SIM),          # cer-usn-01, shared user node: <= 8 threads
    "alcf2": dict(session=SESSION[:-1] + ["host2"], root=REMOTE, sdk=SIM),   # cer-usn-02: same SDK, same /projects
} if PROJECT else {}
if os.environ.get("CSL_SIM_NODES"):           # machines of your own with SDK 2.10.1, reached over ssh ("local": this one)
    for _name, _node in json.loads(Path(os.environ["CSL_SIM_NODES"]).read_text()).items():
        NODES[_name] = dict(session=["sh", "-c"] if _node["ssh"] == "local" else ["ssh", "-o", "BatchMode=yes", _node["ssh"]], root=_node["root"], sdk=_node["sdk"])
SHARED_PENALTY = {"alcf": 1.5, "alcf2": 1.5}     # the ALCF user node is shared with other researchers
REGISTRY = ROOT / "runs" / ".sim-nodes.json"   # sim run name -> node


def node_load(name):
    """Load average (1 min) per core of a sim node, or None if it cannot be reached."""
    try:
        out = remote("cat /proc/loadavg; nproc", timeout=60, session=NODES[name]["session"]).split()
        return float(out[0]) / int(out[-1]) * SHARED_PENALTY.get(name, 1.0)
    except (SystemExit, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def pick_node():
    loads = {n: node_load(n) for n in NODES}
    up = {n: v for n, v in loads.items() if v is not None}
    if not up:
        raise SystemExit(f"no sim node reachable: {loads}")
    best = min(up, key=up.get)
    print("sim nodes (load per core): " + ", ".join(f"{n} {v:.2f}" for n, v in sorted(up.items())) + f" -> {best}")
    return best


def remember_node(name, node):
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
    reg[name] = node
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=1, sort_keys=True) + "\n")


def node_of(a):
    """--node if given, else the node a sim run was sent to, else alcf (hardware runs)."""
    if getattr(a, "node", None):
        return a.node
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
    return reg.get(a.name, "alcf")
# A simulator that passes its deadline must really stop. cs_python runs the test in a Singularity container whose
# python can survive the TERM (runs have outlived their timeouts by hours, holding cores).
# Two ways it survived, both handled here:
#   * the container's runtime stays up waiting for the python, so timeout waits forever: -k sends KILL to
#     timeout's process group KILL_AFTER seconds after the TERM;
#   * the runtime exits on TERM, so timeout returns, but the python lives on, orphaned in timeout's group:
#     after timeout returns, the job KILLs that group (timeout leads it, so its pgid is timeout's PID).
# Ad-hoc runs outside this tool need the same: `timeout -k 60 N cs_python ... & T=$!; wait $T; kill -9 -$T`.
KILL_AFTER = 60
SIM_SH = """#!/bin/sh
set -u
cd "$(dirname "$0")"
touch .started
export PATH={sdk}:$PATH
echo "sim start $(date -u +%FT%TZ) on $(hostname)"
nice -n {nice} timeout -k {kill_after} {deadline} sh -c {cmd} > run.log 2>&1 &
T=$!
# a simulator FATAL stops the job (cs_python may keep running after the simulator died): every 30 s, the end of
# each sim.log of this run (written since the start) is searched for the FATAL signatures
(
  while kill -0 $T 2>/dev/null; do
    sleep 30
    F=$(find . -maxdepth 4 -name sim.log -newer .started 2>/dev/null | while read -r L; do
          tail -c 2000000 "$L" | grep -m 1 -E "FATAL:|Stopping due to fatal"; done | head -n 1)
    if [ -n "$F" ]; then
      echo "FAIL sim FATAL $F"
      kill -TERM -$T 2>/dev/null
      sleep 5
      kill -9 -$T 2>/dev/null
      break
    fi
  done
) &
W=$!
wait $T
rc=$?
kill $W 2>/dev/null
# timeout leads its own process group (pgid = its PID): KILL whatever is left in it, also after a normal exit
kill -9 -$T 2>/dev/null     # dash: no -- before a negative pgid
case $rc in 124|137) echo "DEADLINE {deadline} s reached (rc $rc: 124 stopped by TERM, 137 KILLed {kill_after} s later)";; esac
echo "DONE rc=$rc $(date -u +%FT%TZ)"
tail -30 run.log
"""


def sim(a):
    """A simulator / SDK debugging run on the ALCF user node: the committed tree + --include paths, `cmd`
    run in it with the node's SDK 2.10.1 on PATH (cslc, cs_python, csdb), niced, detached."""
    a.node = pick_node() if a.node == "auto" else a.node
    node = NODES[a.node]
    root, sess = node["root"], node["session"]
    dest = f"{root}/{a.name}"
    job = SIM_SH.format(sdk=node["sdk"], deadline=a.deadline, kill_after=KILL_AFTER, cmd=shlex.quote(a.command),
                        nice=NICE[a.priority])
    remote(f"mkdir -p {root} && mkdir {shlex.quote(dest)} && tar -xf - -C {shlex.quote(dest)}",
           packed({"job.sh": job}, list(a.include)), timeout=300, session=sess)
    remote(f"cd {shlex.quote(dest)} && setsid -f sh job.sh > job.out 2>&1 < /dev/null", session=sess)
    remember_node(a.name, a.node)
    print(remote(f"sleep 3; cat {dest}/job.out", session=sess))

# ---------------------------------------------------------------- wait
WAIT_SH = r"""for n in {names}; do
  d={root}/$n
  echo "@@JOB $n"
  if [ ! -d "$d" ]; then echo "@@MISSING"; continue; fi
  grep -E '^(DONE|FAIL)' "$d/job.out" 2>/dev/null | tail -n 3 | sed 's/^/@@END /'
  find "$d" -maxdepth 4 -name sim.log 2>/dev/null | while read -r L; do
    tail -c 2000000 "$L" | grep -m 2 -E 'FATAL:|Stopping due to fatal'; done | head -n 2 | sed 's/^/@@FATAL /'
  tail -c 300000 "$d/run.log" 2>/dev/null | grep -E 'stalled|RuntimeError|Traceback' | tail -n 2 | sed 's/^/@@SIG /'
  if [ -f "$d/run.log" ]; then echo "@@AGE $(( $(date +%s) - $(stat -c %Y "$d/run.log") ))"; fi
  tail -n 3 "$d/run.log" 2>/dev/null | cut -c1-200 | sed 's/^/@@LAST /'
done"""


def _wait_poll(node, names):
    """{name: dict(state, lines, age)} of jobs on one node, from one ssh."""
    out = remote(WAIT_SH.format(names=" ".join(shlex.quote(n) for n in names), root=NODES[node]["root"]),
                 timeout=120, session=NODES[node]["session"])
    res, cur = {}, None
    for line in out.splitlines():
        if line.startswith("@@JOB "):
            cur = res.setdefault(line[6:], dict(end=[], fatal=[], sig=[], last=[], age=None, missing=False))
        elif cur is None:
            continue
        elif line == "@@MISSING":
            cur["missing"] = True
        elif line.startswith("@@AGE "):
            cur["age"] = int(line[6:])
        else:
            for tag, key in (("@@END ", "end"), ("@@FATAL ", "fatal"), ("@@SIG ", "sig"), ("@@LAST ", "last")):
                if line.startswith(tag):
                    cur[key].append(line[len(tag):])
    return res


def _wait_state(r, hw, quiet_max):
    """DONE / FAIL / FATAL / SIGNATURE / QUIET / RUNNING / MISSING of one polled job."""
    if r["missing"]:
        return "MISSING"
    fails = [l for l in r["end"] if "FAIL" in l]
    done = [l for l in r["end"] if l.startswith("DONE")]
    if fails:
        return "FAIL"
    if done:
        m = re.search(r"rc=(\d+)", done[-1])
        return "DONE" if m is None or m.group(1) == "0" else "FAIL"
    if r["fatal"]:
        return "FATAL"
    if r["sig"]:
        return "SIGNATURE"
    if hw and quiet_max and r["age"] is not None and r["age"] > 60 * quiet_max:
        return "QUIET"
    return "RUNNING"


def wait(a):
    """Wait for runs (sims on any node, CS-3 runs) until one ends or shows a failure signature, or the timeout."""
    import time
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
    where = {n: (a.node or reg.get(n, "alcf")) for n in a.names}
    unknown = [n for n, node in where.items() if node not in NODES]
    if unknown:
        raise SystemExit(f"unknown runs (not started from here): {unknown}; name their --node")
    hw = {n: a.node is None and n not in reg for n in a.names}          # CS-3 runs: not sent by `sim`
    t_end = time.monotonic() + a.timeout
    while True:
        states, info = {}, {}
        for node in sorted(set(where.values())):
            names = [n for n in a.names if where[n] == node]
            try:
                polled = _wait_poll(node, names)
            except (SystemExit, subprocess.TimeoutExpired) as e:  # a node not reachable: try again next minute
                polled = {n: None for n in names}
                print(f"wait: {node} not reachable ({str(e)[:120]})", file=sys.stderr)
            for n in names:
                r = polled.get(n)
                info[n] = r
                states[n] = "UNREACHABLE" if r is None else _wait_state(r, hw[n], a.quiet_max)
        finished = [n for n, st in states.items() if st not in ("RUNNING", "UNREACHABLE")]
        if finished or time.monotonic() >= t_end:
            break
        time.sleep(60)
    for n in a.names:
        r, st = info[n], states[n]
        if st == "RUNNING" and time.monotonic() >= t_end:
            st = "TIMEOUT"
        print(f"{n} ({where[n]}{', CS-3' if hw[n] else ''}): {st}")
        if r:
            for key in ("end", "fatal", "sig", "last"):
                for line in r[key]:
                    print(f"  {key}: {line}")
    sys.exit(0 if all(st == "DONE" for st in states.values()) else 1)


def requeue(a):
    """Stop a run that waits for the hardware lock under an older job script (no cluster job held yet)
    and queue it again as a rerun under the current script: same artifact, test, watchdog, deadline and
    priority (read from its scripts and job.out)."""
    dest = f"{REMOTE}/{a.name}"
    info, _, script = remote(f"""cd {dest} && tail -1 job.out; test -s artifact.json && echo ARTIFACT_OK
for p in $(ps -u $(id -un) -o pid=); do [ "$(readlink /proc/$p/cwd 2>/dev/null)" = "{dest}" ] && echo PID $p; done
S=rerun.sh; [ -f rerun.sh ] || S=job.sh; echo @@SCRIPT; cat $S""").partition("@@SCRIPT\n")
    lines = info.splitlines()
    waiting = lines and ("waiting for lock" in lines[0] or ("waiting for a CS-3 slot" in lines[0] and f"{SLOTS} slots" not in lines[0]))
    if not waiting or "ARTIFACT_OK" not in info:
        raise SystemExit(f"{a.name}: not waiting for the lock with a compiled artifact:\n{info}")
    m = re.search(r"priority (\d+)", lines[0])
    a.priority = int(m.group(1)) if m else a.priority
    a.test, a.watchdog, load, a.deadline = limits_of(script)
    a.load_limit, a.creates = load or a.load_limit, []
    pids = [l.split()[1] for l in lines if l.startswith("PID ")]
    remote(f"kill {' '.join(pids)} 2>/dev/null; sleep 1; echo 'requeued under the current job script' >> {dest}/job.out")
    print(f"{a.name}: priority {a.priority}, watchdog {a.watchdog}, deadline {a.deadline}; test: {a.test}")
    rerun(a)

def status(a):
    a.node = node_of(a)
    node = NODES[a.node]
    jobs = "; csctl get jobs --my-jobs | tail -n +2 | awk '{print $2,$3,$7,$8}'" if a.node == "alcf" else ""
    print(remote(f"cd {node['root']}/{a.name} && cat job.out; tail -3 compile.log 2>/dev/null | cut -c1-200; "
                 f"tail -5 run.log 2>/dev/null | cut -c1-300" + jobs, session=node["session"]))


def fetch(a):
    local = ROOT / "runs" / a.name
    local.mkdir(parents=True, exist_ok=True)
    node = NODES[node_of(a)]
    data = subprocess.run(node["session"] + [f"cd {node['root']}/{a.name} && tar -cf - --exclude='*.tar.gz' --exclude=out "
                                     f"job.out compile.log run.log artifact.json "
                                     f"$(M=.started; [ -e $M ] || M=artifact.json; find . -newer $M -name \x27result-*\x27 "
                                     f"-not -path \x27*/out/*\x27 2>/dev/null)"],
                          capture_output=True, timeout=600).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(local, filter="data")
    print("fetched ->", local)


def require_site(cmd):
    """The site settings a command needs, with an error that names the variable to set."""
    if cmd == "pack" or (not PROJECT and NODES and cmd in ("sim", "wait", "status", "fetch")):
        return
    if not PROJECT:
        raise SystemExit("set CSL_ALCF_PROJECT to a directory of yours on ALCF's file system, e.g. "
                         "/projects/<your-project>/csl-llm-sdk (runs, the artifact cache and the hardware-slot locks go "
                         "there)")
    if cmd in ("submit", "rerun", "register", "requeue") and not PY:
        raise SystemExit("set CSL_ALCF_PYTHON to the python of your Cerebras SDK 2.10 client environment on the "
                         "ALCF user node (docs/running-on-alcf.md, section 1)")


def run_limits(p):
    """The options of a run on a CS-3 (framework/tools/run_guard.py)."""
    p.add_argument("--watchdog", type=int, default=420, help="stop the client after this many seconds without a log line, once the program is loaded")
    p.add_argument("--load-limit", type=int, default=2700, help="stop the client if the program load takes longer (it prints nothing; about a minute per thousand PE programs)")
    p.add_argument("--deadline", type=int, default=1200, help="stop the client after this many seconds on a system, load included")
    p.add_argument("--creates", action="append", default=[], metavar="PATH", help="an argument of the test that the test itself writes (inputs that do not exist stop the submit)")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit"); s.add_argument("name"); s.add_argument("--layout", required=True)
    s.add_argument("--flags", default=""); s.add_argument("--test", help="the hardware test (not with --compile-only)")
    s.add_argument("--channels", type=int, default=1, help="memcpy I/O channels (cslc --channels)")
    s.add_argument("--lock-wait", type=int, default=3600, help="seconds to wait for the hardware lock")
    s.add_argument("--priority", type=int, choices=sorted(PRIORITIES), default=2, help="0 first .. 3 last: the order for the CS-3 slots (2 and 3 never take the last free one) and the nice level of simulations")
    s.add_argument("--compile-mem", type=int, default=8, help="SdkCompiler memory request in GB (multi-region programs need more)")
    s.add_argument("--compile-cpu", type=int, default=4000, help="SdkCompiler CPU request in millicores (shared node: keep 4000 unless shown to help)")
    s.add_argument("--compile-only", action="store_true", help="build (or find) the artifact and stop; no CS-3 slot")
    s.add_argument("--reuse-only", action="store_true", help="fail instead of compiling when no cached artifact matches (test-only changes)")
    s.add_argument("--no-reuse", action="store_true", help="compile even if a cached artifact matches (and replace the cache entry)")
    s.add_argument("--include", action="append", default=[],
                   help="extra working-tree path to ship (the layout's directory always is); the rest comes from HEAD")
    run_limits(s)
    r = sub.add_parser("rerun"); r.add_argument("name"); r.add_argument("--test", required=True)
    run_limits(r)
    r.add_argument("--lock-wait", type=int, default=3600)
    r.add_argument("--priority", type=int, choices=sorted(PRIORITIES), default=2, help="0 first .. 3 last: the order for the CS-3 slots (2 and 3 never take the last free one) and the nice level of simulations")
    m = sub.add_parser("sim", help="simulator / SDK run on a worker node (no CS-3)"); m.add_argument("name")
    m.add_argument("--node", choices=sorted(NODES) + ["auto"], default="auto",
                   help="auto: the least-loaded node (alcf = cer-usn-01, alcf2 = cer-usn-02, CSL_SIM_NODES); or name one")
    m.add_argument("--cmd", dest="command", required=True, help="shell command run in the shipped tree (cslc, cs_python on PATH)")
    m.add_argument("--include", action="append", default=[], help="extra working-tree path to ship")
    m.add_argument("--deadline", type=int, default=21600, help="stop the run after this many seconds")
    m.add_argument("--priority", type=int, choices=sorted(PRIORITIES), default=2, help="0 first .. 3 last: the order for the CS-3 slots (2 and 3 never take the last free one) and the nice level of simulations")
    q = sub.add_parser("requeue", help="re-queue a run waiting under an older job script"); q.add_argument("name")
    q.add_argument("--priority", type=int, choices=sorted(PRIORITIES), default=2, help="if its job.out does not say")
    q.add_argument("--lock-wait", type=int, default=3600)
    q.add_argument("--load-limit", type=int, default=2700, help="if its script has none")
    for c in ("status", "fetch"):
        q = sub.add_parser(c); q.add_argument("name")
        q.add_argument("--node", choices=sorted(NODES), default=None, help="where the run lives (default: where sim sent it, else alcf)")
    w = sub.add_parser("wait", help="wait until a run ends or shows a failure signature (FATAL, stalled, Traceback)")
    w.add_argument("names", nargs="+")
    w.add_argument("--timeout", type=int, required=True, help="seconds")
    w.add_argument("--quiet-max", type=int, default=0, help="CS-3 runs: return if run.log has not grown for M minutes")
    w.add_argument("--node", choices=sorted(NODES), default=None, help="where the runs live (default: where sim sent them, else alcf)")
    g = sub.add_parser("register", help="add an already compiled run to the artifact cache"); g.add_argument("name")
    sub.add_parser("pack", help="internal: submit's packing step, run on the host that holds the tree")
    a = p.parse_args()
    require_site(a.cmd)
    {"submit": submit, "rerun": rerun, "sim": sim, "requeue": requeue, "status": status, "fetch": fetch, "pack": pack_cmd,
     "register": register, "wait": wait}[a.cmd](a)


if __name__ == "__main__":
    main()
