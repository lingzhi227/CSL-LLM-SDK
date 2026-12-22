#!/usr/bin/env python3
"""Small simulations from the working tree: build a program and run its test on a machine with the SDK, or test one kernel on one PE in seconds.

    python3 framework/tools/sim.py run pool --node big --build "models.gptoss20b.gen.pool --R 2 --kinds wf .." --test "models/gptoss20b/tests/test_pool.py .." --seconds 3600
    python3 framework/tools/alcf_job.py wait sim/pool --timeout 3600            # until it ends, or shows a simulator FATAL; status and fetch take sim/pool, too
    python3 framework/tools/sim.py micro top8 --node big --model models/gptoss20b [--params K:0] [-- arguments of run_top8.py]
    python3 framework/tools/sim.py put --node big weights.npz                   # a run sees it as in/weights.npz
    python3 framework/tools/sim.py stop pool

run      the generator module is run on the node as `python3 -m MODULE ARGS --out build/p --compile`, then `cs_python TEST ARGS --dir build/p`. Without --build the program of
         the last run with this name is used again. The job is detached, bounded and stops on a simulator FATAL.
micro    MODEL/tests/micro/{layout_NAME.csl, run_NAME.py}: compiled for one PE (or --size WxH) and run while you wait.

The difference to `alcf_job.py sim`: this ships the files as they are now, committed or not, and a name can be used again. So it is for the hours in which a program
is written; a result that counts comes from a committed tree.

Every NAME has its own directory on the node: the simulator writes sim.log and more into the working directory, so two runs in one directory overwrite each other, and
cs_python sees nothing outside it. Nodes: those of alcf_job.py, i.e. ALCF's user nodes (shared: at most 8 threads and a few runs) and CSL_SIM_NODES; "ssh": "local" is this machine.
"""
import argparse
import io
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alcf_job as J                                                                           # noqa: E402

TREES = ("framework", "ext", "models")                                                          # what a simulation can need
SKIP = {"__pycache__", "build", "runs", "experiments", "debug", "evidence", "artifacts", "out"}
BUILD = """export PATH={sdk}:$PATH; cd {d} && rm -rf build && python3 -m {build} --out build/p --compile > build.log 2>&1
n=$(ls build/p/out/bin 2>/dev/null | wc -l); if [ "$n" -eq 0 ]; then grep -vE '\\[INFO\\]' build.log | tail -n 25 | cut -c1-330; echo "FAIL build"; exit 1; fi; echo "built: $n files in out/bin" """
MICRO = """export PATH={sdk}:$PATH; cd {d} && rm -rf build && mkdir -p build/p && cslc {m}/tests/micro/layout_{n}.csl --arch=wse3 --fabric-dims={w},{h} --fabric-offsets=4,1 --memcpy \\
 --channels=1 {params} -o build/p/out > build.log 2>&1
[ -d build/p/out/bin ] || {{ grep -vE '\\[INFO\\]' build.log | tail -n 30; echo "FAIL compile"; exit 1; }}
timeout -k 20 {seconds} cs_python {m}/tests/micro/run_{n}.py --dir build/p {args} > run.log 2>&1; rc=$?; grep -avE 'INFO' run.log; exit $rc"""


def tree(root=J.ROOT):
    """The working tree's sources as a tar."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for top in TREES:
            for f in sorted((root / top).rglob("*")) if (root / top).is_dir() else ():
                rel = f.relative_to(root)
                if f.is_file() and not f.name.startswith("._") and f.suffix not in (".log", ".pyc") and SKIP.isdisjoint(rel.parts):
                    data = f.read_bytes()
                    info = tarfile.TarInfo(str(rel)); info.size = len(data); info.mode = 0o755
                    t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def place(node, name):
    return f"{node['root']}/sim/{name}"


def ship(node, d):
    """The sources into the run's directory: old ones away, the program that was built last stays."""
    J.remote(f"mkdir -p {d} {node['root']}/sim/in && cd {d} && rm -rf {' '.join(TREES)} in && tar -xf - && cp -rl ../in in", tree(), timeout=300, session=node["session"])


def show(node, cmd, timeout):
    """A command on the node, its output as it comes."""
    return subprocess.run(node["session"] + [cmd], timeout=timeout, stdin=subprocess.DEVNULL, check=False).returncode


def run(a):
    name = J.pick_node() if a.node == "auto" else a.node
    node, d = J.NODES[name], place(J.NODES[name], a.name)
    alive = J.remote(f"P=$(cat {d}/pid 2>/dev/null) && kill -0 $P 2>/dev/null && echo $P; true", session=node["session"]).strip()
    if alive:
        raise SystemExit(f"{a.name} is still running on {name} (pid {alive}): framework/tools/sim.py stop {a.name}, or take another name")
    ship(node, d)
    if a.build and show(node, BUILD.format(sdk=node["sdk"], d=d, build=a.build), 3600):
        sys.exit(1)
    job = J.SIM_SH.format(sdk=node["sdk"], deadline=a.seconds, kill_after=J.KILL_AFTER, cmd=shlex.quote(f"cs_python {a.test} --dir build/p"), nice=J.NICE[a.priority])
    J.remote(f"cd {d} && [ -d build/p/out/bin ] || {{ echo 'no program in build/p: --build' >&2; exit 1; }}; rm -f run.log sim.log job.out; tar -xf - && (setsid -f sh -c 'echo $$ > pid; exec sh job.sh' "
             "> job.out 2>&1 < /dev/null)", J.tar_of({"job.sh": job}), session=node["session"])
    J.remember_node(f"sim/{a.name}", name)
    print(f"started on {name}: framework/tools/alcf_job.py wait sim/{a.name} --timeout {a.seconds}")


def micro(a):
    node, d = J.NODES[a.node], place(J.NODES[a.node], f"micro-{a.name}")
    ship(node, d)
    w, h = (int(v) for v in a.size.split("x"))
    params = f"--params={shlex.quote(a.params)}" if a.params else ""
    sys.exit(show(node, MICRO.format(sdk=node["sdk"], d=d, m=a.model.rstrip("/"), n=a.name, w=w + 7, h=h + 2, params=params, seconds=a.seconds, args=shlex.join(a.args)), a.seconds + 600))


def put(a):
    node, buf = J.NODES[a.node], io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for f in a.files:
            t.add(f, arcname=Path(f).name, filter=lambda i: None if Path(i.name).name.startswith("._") else i)
    J.remote(f"mkdir -p {node['root']}/sim/in && tar -xf - -C {node['root']}/sim/in", buf.getvalue(), timeout=1800, session=node["session"])


def stop(a):
    """By the recorded PID: the job, and the process group of the simulator below it (`timeout` leads one of its own)."""
    name = J.node_of(argparse.Namespace(name=f"sim/{a.name}", node=a.node))
    d = place(J.NODES[name], a.name)
    print(J.remote(f"P=$(cat {d}/pid) && for c in $(pgrep -P $P); do kill -9 -$c 2>/dev/null; kill -9 $c 2>/dev/null; done; kill -9 $P 2>/dev/null && echo stopped || echo 'was not running'; "
                   f"echo 'FAIL stopped by sim.py stop' >> {d}/job.out", session=J.NODES[name]["session"]).strip())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    nodes = sorted(J.NODES)
    s = sub.add_parser("run", help="build a program and simulate its test, detached"); s.add_argument("name")
    s.add_argument("--node", choices=nodes + ["auto"], default="auto"); s.add_argument("--build", help='"MODULE ARGS", the generator; without it the last program is used again')
    s.add_argument("--test", required=True, help='"SCRIPT ARGS", run by cs_python with --dir build/p'); s.add_argument("--seconds", type=int, default=3600, help="stop it after this time")
    s.add_argument("--priority", type=int, choices=sorted(J.PRIORITIES), default=2, help="nice level, 0 first .. 3 last")
    s = sub.add_parser("micro", help="one kernel on one PE, while you wait"); s.add_argument("name")
    s.add_argument("--node", choices=nodes, required=True); s.add_argument("--model", required=True, help="directory with tests/micro"); s.add_argument("--params", help="NAME:VALUE,.. for cslc")
    s.add_argument("--size", default="1x1", help="columns x rows of the program"); s.add_argument("--seconds", type=int, default=120); s.add_argument("args", nargs="*", help="after --: for run_NAME.py")
    s = sub.add_parser("put", help="test inputs for later runs"); s.add_argument("--node", choices=nodes, required=True); s.add_argument("files", nargs="+")
    s = sub.add_parser("stop", help="stop a run"); s.add_argument("name"); s.add_argument("--node", choices=nodes)
    a = p.parse_args()
    if "/" in a.__dict__.get("name", ""):
        p.error("a name without slashes")
    dict(run=run, micro=micro, put=put, stop=stop)[a.what](a)


if __name__ == "__main__":
    main()
