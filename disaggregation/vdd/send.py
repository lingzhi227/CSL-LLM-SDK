"""The sending side: where the bytes come from, and how several streams share the work."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .clock import Log
from .state import CHUNK, DTYPES, Header, State, StateError, crc, file_of
from .wire import ACK, COMMIT, DATA, DONE, END, HAVE, HELLO, Conn, WireError


class Source:
    """A finished state, in memory or on disk (State.load maps the files)."""

    def __init__(self, state: State):
        state.check()
        self.state, self.header = state, state.header

    def wait(self, i: int):
        pass

    def read(self, i: int, off: int, n: int) -> memoryview:
        a = self.state.arrays[self.header.specs[i].name]
        return memoryview(np.ascontiguousarray(a).reshape(-1).view("u1"))[off:off + n]

    def sha(self, i: int) -> str:
        self.wait(i)
        return hashlib.sha256(self.read(i, 0, self.header.specs[i].nbytes)).hexdigest()


class LiveSource(Source):
    """A state that is still being produced, announced by its header.  put() makes one array available; layers may follow each other."""

    def __init__(self, header: Header):
        header.validate()
        self.header, self.state = header, State(header)
        self.ready = [threading.Event() for _ in header.specs]
        self.failed: Optional[str] = None

    def put(self, name: str, a: np.ndarray):
        i = next(i for i, s in enumerate(self.header.specs) if s.name == name)
        s = self.header.specs[i]
        if a.shape != s.shape or a.dtype != DTYPES[s.dtype] or self.ready[i].is_set():
            raise StateError(f"{name}: {a.dtype} {a.shape} does not fit the announcement, or was given twice")
        self.state.arrays[name] = np.ascontiguousarray(a)
        self.ready[i].set()

    def fail(self, why: str):
        self.failed = why
        for e in self.ready:
            e.set()

    def wait(self, i: int):
        self.ready[i].wait()
        if self.failed:
            raise StateError(f"the producer failed: {self.failed}")


class _Work:
    """Chunks in order, handed out to the streams; a broken stream gives back what was not acknowledged."""

    def __init__(self, header: Header, chunk: int, part: Tuple[int, int] = (0, 1)):
        self.todo: List[Tuple[int, int, int, int]] = []
        n = 0
        for i, s in enumerate(header.specs):
            for c, (off, ln) in enumerate(s.chunks(chunk)):
                if n % part[1] == part[0]:
                    self.todo.append((i, c, off, ln))
                n += 1
        self.todo.reverse()
        self.lock = threading.Lock()

    def take(self):
        with self.lock:
            return self.todo.pop() if self.todo else None

    def give_back(self, items):
        with self.lock:
            self.todo.extend(items)
            self.todo.sort(reverse=True)


def _stream(conn: Conn, src: Source, work: _Work, chunk: int, window: int, log: Log, k: int) -> int:
    """One connection: greet, send chunks while at most `window` bytes wait for an ACK."""
    conn.send(HELLO, dict(header=src.header.to_json(), chunk=chunk))
    kind, meta, _ = conn.recv()
    if kind != HAVE:
        raise WireError("expected HAVE")
    if meta["complete"]:
        return 0
    have: Dict[Tuple[int, int], int] = {(i, c): v for i, c, v in meta["have"]}
    out: Dict[Tuple[int, int], Tuple[Tuple[int, int, int, int], float]] = {}
    waiting = sent = 0

    def ack():
        nonlocal waiting
        kind, m, _ = conn.recv()
        if kind != ACK:
            raise WireError("expected ACK")
        item, t0 = out.pop((m["i"], m["c"]))
        waiting -= item[3]
        log.add("network", src.header.specs[item[0]].name, t0, time.monotonic(), item[3], stream=k)
    item = None
    try:
        while True:
            item = work.take()
            if item is None:
                break
            i, c, off, n = item
            src.wait(i)
            data = src.read(i, off, n)
            if (i, c) in have and have[i, c] == crc(data):
                item = None
                continue
            while waiting and waiting + n > window:
                ack()
            out[i, c] = (item, time.monotonic())
            item = None
            waiting += n
            conn.send(DATA, dict(i=i, c=c), data)
            sent += n
        while out:
            ack()
    except (WireError, OSError):
        work.give_back([v[0] for v in out.values()] + ([item] if item else []))
        raise
    return sent


def send(src: Source, connect: Callable[[], Conn], streams: int = 1, chunk: int = CHUNK, window: int = 16 << 20, retries: int = 5,
         pause: float = 0.2, log: Optional[Log] = None, commit: bool = True, part: Tuple[int, int] = (0, 1)) -> dict:
    """Move a state.  connect() opens one more connection to the receiver.  Returns what was sent and the digest both sides agreed on.
    part = (k, n): only every n-th chunk, for n independent senders; the one that comes last finishes with commit."""
    log = log if log is not None else Log()
    work, errors, totals, again = _Work(src.header, chunk, part), [], [0] * streams, [0] * streams
    t0 = time.monotonic()

    def worker(k):
        tries = 0
        while True:
            conn = None
            try:
                conn = connect()
                totals[k] += _stream(conn, src, work, chunk, window, log, k)
                conn.send(END)
                return
            except (WireError, OSError) as e:
                tries += 1
                again[k] += 1
                if tries > retries or "the other side says" in str(e):
                    errors.append(e)
                    return
                time.sleep(pause * tries)
            except Exception as e:                     # pylint: disable=broad-except  (the producer's failure, for one)
                errors.append(e)
                return
            finally:
                if conn:
                    conn.close()
    ts = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(streams)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errors:
        raise errors[0]
    digest = None
    if commit:
        conn = connect()
        try:
            conn.send(HELLO, dict(header=src.header.to_json(), chunk=chunk))
            conn.recv()
            t1 = time.monotonic()
            conn.send(COMMIT, dict(sha256=[src.sha(i) for i in range(len(src.header.specs))]))
            kind, meta, _ = conn.recv()
            if kind != DONE:
                raise WireError("expected DONE")
            digest = meta["digest"]
            conn.send(END)
            log.add("verify", "state", t1, time.monotonic(), src.state.nbytes)
        finally:
            conn.close()
    return dict(digest=digest, payload_bytes=sum(totals), seconds=time.monotonic() - t0, reconnects=sum(again), streams=streams)


def send_one(src: Source, conn: Conn, chunk: int = CHUNK, window: int = 16 << 20, log: Optional[Log] = None, commit: bool = True,
             part: Tuple[int, int] = (0, 1)) -> dict:
    """The same over a single connection that exists already (standard input and output of a relayed sender)."""
    log = log if log is not None else Log()
    t0 = time.monotonic()
    n = _stream(conn, src, _Work(src.header, chunk, part), chunk, window, log, part[0])
    digest = None
    if commit:
        conn.send(COMMIT, dict(sha256=[src.sha(i) for i in range(len(src.header.specs))]))
        kind, meta, _ = conn.recv()
        if kind != DONE:
            raise WireError("expected DONE")
        digest = meta["digest"]
    conn.send(END)
    return dict(digest=digest, payload_bytes=n, seconds=time.monotonic() - t0)


def digest_on_disk(path) -> str:
    return json.loads((Path(path) / "manifest.json").read_text())["digest"]


__all__ = ["LiveSource", "Source", "digest_on_disk", "file_of", "send", "send_one"]
