"""Commands.

  python3 -m vdd recv DIR                          receive one connection on standard input and output (run by ssh)
  python3 -m vdd send DIR --to 'ssh HOST python3 -m vdd recv OUT' [--streams N] [--log F]
  python3 -m vdd push DIR [--part K/N] [--no-commit]        speak the sender's side on standard input and output (run by ssh, for relay)
  python3 -m vdd relay --from 'ssh GPUHOST python3 -m vdd push DIR {part}' --to 'ssh WAFERHOST python3 -m vdd recv OUT' [--streams N]
  python3 -m vdd info DIR                          header and checks of a state on disk

relay runs on a machine that is logged in to both sides (for example a laptop): no side needs credentials for the other, nothing listens, nothing stays open.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time

from .clock import Log
from .send import Source, send, send_one
from .state import CHUNK, State
from .wire import Conn, serve


def stdio() -> Conn:
    r, w = os.fdopen(os.dup(0), "rb", 1 << 20), os.fdopen(os.dup(1), "wb", 1 << 20)
    os.dup2(2, 1)                                      # a stray print must not end up in the stream
    return Conn(r, w)


def _copy(src, dst, count, k):
    """Bytes from one process to the other until it ends."""
    try:
        while True:
            b = os.read(src.fileno(), 1 << 20)
            if not b:
                break
            count[k] += len(b)
            at = 0
            while at < len(b):
                at += os.write(dst.fileno(), b[at:])
    except OSError:
        pass
    finally:
        try:
            dst.close()
        except OSError:
            pass


def relay_one(a: str, b: str) -> dict:
    pa = subprocess.Popen(shlex.split(a), stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    pb = subprocess.Popen(shlex.split(b), stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    n, t0 = [0, 0], time.monotonic()
    ts = [threading.Thread(target=_copy, args=(pa.stdout, pb.stdin, n, 0)), threading.Thread(target=_copy, args=(pb.stdout, pa.stdin, n, 1))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for q in (pa.stdout, pb.stdout):
        q.close()
    return dict(codes=[pa.wait(), pb.wait()], forward=n[0], back=n[1], seconds=time.monotonic() - t0)


def relay(a: str, b: str, streams: int) -> dict:
    """a contains {part}.  All parts at once, then one more pass that sends what is missing and commits."""
    out = [None] * streams
    t0 = time.monotonic()
    if streams > 1:
        ts = [threading.Thread(target=lambda k=k: out.__setitem__(k, relay_one(a.replace("{part}", f"--part {k}/{streams} --no-commit"), b)))
              for k in range(streams)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    last = relay_one(a.replace("{part}", ""), b)
    return dict(ok=last["codes"] == [0, 0], seconds=time.monotonic() - t0, parts=out if streams > 1 else [], final=last)


def main() -> int:
    p = argparse.ArgumentParser(prog="vdd", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("recv"); q.add_argument("dir")
    q = s.add_parser("send"); q.add_argument("dir"); q.add_argument("--to", required=True)
    q = s.add_parser("push"); q.add_argument("dir"); q.add_argument("--part", default="0/1"); q.add_argument("--no-commit", action="store_true")
    q = s.add_parser("relay"); q.add_argument("--from", dest="src", required=True); q.add_argument("--to", required=True)
    for n in ("send", "relay"):
        s.choices[n].add_argument("--streams", type=int, default=1)
    for n in ("send", "push"):
        s.choices[n].add_argument("--chunk", type=int, default=CHUNK)
        s.choices[n].add_argument("--log")
    q = s.add_parser("info"); q.add_argument("dir")
    a = p.parse_args()
    if a.cmd == "recv":
        serve(stdio(), a.dir)
    elif a.cmd == "send":
        print(json.dumps(send(Source(State.load(a.dir)), lambda: Conn.command(shlex.split(a.to)), a.streams, a.chunk, log=Log(a.log))))
    elif a.cmd == "push":
        c = stdio()
        k, n = map(int, a.part.split("/"))
        print(json.dumps(send_one(Source(State.load(a.dir)), c, a.chunk, log=Log(a.log), commit=not a.no_commit, part=(k, n))), file=sys.stderr)
        c.w.close()
    elif a.cmd == "relay":
        r = relay(a.src, a.to, a.streams)
        print(json.dumps(r))
        return 0 if r["ok"] else 1
    else:
        st = State.load(a.dir)
        h = st.header
        kinds = {}
        for x in h.specs:
            kinds[x.kind] = kinds.get(x.kind, 0) + x.nbytes
        print(json.dumps(dict(model=h.model, revision=h.revision, numerics=h.numerics, position=h.position, base=h.base, bytes=st.nbytes,
                              bytes_by_kind=kinds, arrays=len(h.specs), digest=json.load(open(os.path.join(a.dir, "manifest.json")))["digest"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
