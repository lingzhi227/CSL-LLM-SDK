"""Frames and the receiving side of a state transfer.

Any two-way byte stream will do: the standard input and output of `ssh HOST python3 -m vdd recv DIR`, or a loopback socket in tests.
Nothing here listens on a network.  Every connection speaks for itself, so several of them (processes, even) can feed one state:

    client                                     server
    HELLO  header, chunk size              ->
                                           <-  HAVE   chunks already on disk with their checksums (resume), or complete
    DATA   array i, chunk c + bytes        ->
                                           <-  ACK    i, c           after the checksum was right and the bytes were written
    COMMIT sha256 of every array           ->
                                           <-  DONE   digest         after every array was read back and hashed
    END

A frame is: magic, type, length of a small JSON part, length of the payload, CRC32 over both.
The receiving side keeps everything on disk: `NAME.partial/` with the arrays at full size and journals of verified chunks; COMMIT
checks them, writes the manifest and renames the directory.  A reader therefore never sees half a state.
"""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import threading
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .state import CHUNK, Header, StateError, crc, file_of, sha256_file, state_digest, write_manifest

MAGIC = b"VDF1"
HEAD = struct.Struct(">4sBIQI")
HELLO, HAVE, DATA, ACK, COMMIT, DONE, ERR, END = range(1, 9)
MAX_JSON, MAX_PAYLOAD, MAX_NOISE = 16 << 20, 64 << 20, 64 << 10


class WireError(Exception):
    pass


class Conn:
    """Frames over a pair of file objects."""

    def __init__(self, r, w, close: Optional[Callable] = None, name: str = ""):
        self.r, self.w, self._close, self.name = r, w, close, name
        self.sent = self.received = 0
        self.fresh = True                              # nothing read yet: skip what a login shell may print before us

    @staticmethod
    def socket(s: socket.socket) -> "Conn":
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        f = s.makefile("rwb", buffering=1 << 20)

        def close():
            for x in (f, s):
                try:
                    x.close()
                except OSError:
                    pass
        return Conn(f, f, close)

    @staticmethod
    def command(argv: List[str]) -> "Conn":
        """Talk to a process, normally ['ssh', '-o', 'BatchMode=yes', host, 'python3 -m vdd recv DIR']."""
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1 << 20)

        def close():
            for f in (p.stdin, p.stdout):
                try:
                    f.close()
                except OSError:
                    pass
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        return Conn(p.stdout, p.stdin, close, " ".join(argv))

    def close(self):
        if self._close:
            self._close()
            self._close = None

    def send(self, kind: int, meta: Optional[dict] = None, payload=b"", flush: bool = True):
        j = json.dumps(meta or {}).encode()
        view = memoryview(payload).cast("B") if len(payload) else memoryview(b"")
        c = crc(j) if not len(view) else zlib.crc32(view, crc(j)) & 0xFFFFFFFF
        self.w.write(HEAD.pack(MAGIC, kind, len(j), len(view), c))
        self.w.write(j)
        if len(view):
            self.w.write(view)
        if flush:
            self.w.flush()
        self.sent += HEAD.size + len(j) + len(view)

    def _read(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            b = self.r.read(n - len(out))
            if not b:
                raise WireError(f"the other side closed the connection{' (' + self.name + ')' if self.name else ''}")
            out += b
        self.received += n
        return bytes(out)

    def recv(self) -> Tuple[int, dict, bytes]:
        head = self._read(HEAD.size)
        noise = 0
        while self.fresh and head[:4] != MAGIC:
            noise += 1
            if noise > MAX_NOISE:
                raise WireError("no frame in the first bytes: is this the vdd receiver?")
            head = head[1:] + self._read(1)
        self.fresh = False
        magic, kind, nj, np_, want = HEAD.unpack(head)
        if magic != MAGIC or nj > MAX_JSON or np_ > MAX_PAYLOAD:
            raise WireError("broken frame")
        j, payload = self._read(nj), self._read(np_)
        if (zlib.crc32(payload, crc(j)) & 0xFFFFFFFF) != want:
            raise WireError("checksum of a frame is wrong")
        meta = json.loads(j)
        if kind == ERR:
            raise WireError(f"the other side says: {meta.get('error')}")
        return kind, meta, payload


class Sink:
    """A state being received, on disk.  Several processes may write to the same one."""

    def __init__(self, path, header: Header, chunk: int):
        header.validate()
        if not 1 <= chunk <= MAX_PAYLOAD:
            raise StateError(f"chunk size {chunk}")
        self.final, self.header, self.chunk = Path(path), header, chunk
        self.part = self.final.with_name(self.final.name + ".partial")
        self.complete = None
        if (self.final / "manifest.json").exists():
            man = json.loads((self.final / "manifest.json").read_text())
            if man["header"] != header.digest:
                raise StateError(f"{self.final} holds another state")
            self.complete = man["digest"]
            return
        self.part.mkdir(parents=True, exist_ok=True)
        self._same_header()
        self.files = [os.open(self.part / file_of(i), os.O_RDWR | os.O_CREAT, 0o600) for i in range(len(header.specs))]
        for fd, s in zip(self.files, header.specs):
            if os.fstat(fd).st_size != s.nbytes:
                os.ftruncate(fd, s.nbytes)             # idempotent: every process that opens the sink may do it
        self.journal = open(self.part / f"journal.{os.getpid()}.{id(self):x}", "a")

    def _same_header(self):
        f, text = self.part / "header.json", json.dumps(self.header.to_json())
        tmp = self.part / f"header.{os.getpid()}.{id(self):x}"
        tmp.write_text(text)
        try:
            os.link(tmp, f)                            # exactly one creator wins
        except FileExistsError:
            if Header.from_json(json.loads(f.read_text())).digest != self.header.digest:
                raise StateError(f"{self.part} is the unfinished transfer of another state") from None
        finally:
            tmp.unlink()

    def claims(self) -> Dict[Tuple[int, int], int]:
        """Chunks the journals say were written, with their checksums."""
        out = {}
        for j in sorted(self.part.glob("journal.*")):
            for line in j.read_text().splitlines():
                f = line.split()
                if len(f) == 4 and f[3] == ".":        # a torn last line has no end mark
                    out[int(f[0]), int(f[1])] = int(f[2])
        return out

    def have(self) -> Dict[Tuple[int, int], int]:
        """Claims that are true: the bytes on disk have that checksum (a crash may have lost writes)."""
        n = lambda i, c: min(self.chunk, self.header.specs[i].nbytes - c * self.chunk)
        return {(i, c): v for (i, c), v in self.claims().items() if crc(os.pread(self.files[i], n(i, c), c * self.chunk)) == v}

    def write(self, i: int, c: int, data: bytes):
        s = self.header.specs[i]
        off = c * self.chunk
        if i < 0 or c < 0 or len(data) != min(self.chunk, s.nbytes - off) or not data:
            raise StateError(f"chunk {c} of array {i} has {len(data)} bytes")
        at = 0
        while at < len(data):
            at += os.pwrite(self.files[i], data[at:], off + at)
        self.journal.write(f"{i} {c} {crc(data)} .\n")
        self.journal.flush()

    def commit(self, hashes: List[str]) -> str:
        got = self.claims()                            # the hashes below decide about the contents
        missing = [(i, c) for i, s in enumerate(self.header.specs) for c in range(len(s.chunks(self.chunk))) if (i, c) not in got]
        if missing:
            raise StateError(f"{len(missing)} chunks are missing, first {missing[0]}")
        for i, s in enumerate(self.header.specs):
            os.fsync(self.files[i])
            if sha256_file(self.part / file_of(i)) != hashes[i]:
                raise StateError(f"{s.name}: contents differ from what the sender hashed")
        man = write_manifest(self.part, self.header, self.chunk)
        assert man["digest"] == state_digest(self.header, hashes)
        self.close()
        for j in self.part.glob("journal.*"):
            j.unlink()
        os.replace(self.part, self.final)
        return man["digest"]

    def close(self):
        if not self.complete and not self.journal.closed:
            self.journal.close()
            for fd in self.files:
                os.close(fd)


def serve(conn: Conn, path):
    """Answer one connection.  Errors of this state are told to the sender; a vanished sender leaves the partial state for a resume."""
    sink = None
    try:
        kind, meta, _ = conn.recv()
        if kind != HELLO:
            raise StateError("the first frame must be HELLO")
        sink = Sink(path, Header.from_json(meta["header"]), meta["chunk"])
        conn.send(HAVE, dict(complete=sink.complete, have=[] if sink.complete else [[i, c, v] for (i, c), v in sink.have().items()]))
        while True:
            kind, meta, data = conn.recv()
            if kind == DATA and not sink.complete:
                sink.write(meta["i"], meta["c"], data)
                conn.send(ACK, dict(i=meta["i"], c=meta["c"]))
            elif kind == COMMIT:
                if not sink.complete:
                    sink.complete = sink.commit(meta["sha256"])
                conn.send(DONE, dict(digest=sink.complete))
            elif kind == END:
                return
            else:
                raise StateError(f"unexpected frame {kind}")
    except WireError:
        return
    except (StateError, KeyError, IndexError, ValueError, OSError) as e:
        try:
            conn.send(ERR, dict(error=f"{type(e).__name__}: {e}"))
        except OSError:
            pass
    finally:
        if sink:
            sink.close()


class LoopbackServer:
    """For tests and demonstrations on one machine.  Binds to 127.0.0.1 only."""

    def __init__(self, path, wrap: Callable[[Conn], Conn] = lambda c: c):
        self.path, self.wrap = path, wrap
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.threads: List[threading.Thread] = []
        self.conns: List[Conn] = []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                s, _ = self.sock.accept()
            except OSError:
                return
            c = self.wrap(Conn.socket(s))
            self.conns.append(c)
            t = threading.Thread(target=self._one, args=(c,), daemon=True)
            t.start()
            self.threads.append(t)

    def _one(self, c):
        try:
            serve(c, self.path)
        finally:
            c.close()

    def connect(self) -> Conn:
        return Conn.socket(socket.create_connection(self.sock.getsockname()))

    def close(self):
        self.sock.close()
        for t in self.threads:
            t.join(10)


__all__ = ["CHUNK", "Conn", "LoopbackServer", "Sink", "WireError", "serve"]
