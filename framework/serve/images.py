"""Pictures in a service, for every model (docs/images.md): their files out of requests, ids of their tokens, the pictures of the conversations with their vectors, an encoder as a process of its own. No torch; Pillow only in read().

In a list of token ids an image token stands as (picture's number + 1) 2^20 + its place in the picture: above every id of a vocabulary, the same for the same picture whenever it is sent again, so framework/serve/session.py
finds out by itself how much of a conversation the wafer holds already. The engine gives the wafer the vectors when such ids are fed. What a model does with a picture before its encoder is the model's own (models/*/images.py).
"""
import base64
import binascii
import hashlib
import io
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict

import numpy as np

FIRST = 1 << 20                                                         # the lowest id of an image token


def ids(number, n): return list(range((number + 1) * FIRST, (number + 1) * FIRST + n))
def place(t): return t // FIRST - 1, t % FIRST                          # (picture's number, tile)


# ---- from a request to the picture ----
def of_part(p) -> bytes:
    """the picture file in a part of a message, as OpenAI's APIs have it: {"type": "image_url", "image_url": {"url": "data:image/png;base64,.."}} or {"type": "input_image", "image_url": "data:.."}"""
    u = p.get("image_url", p.get("image"))
    u = u.get("url") if isinstance(u, dict) else u
    if not isinstance(u, str) or not u: raise ValueError("an image part needs image_url with a url")
    if not u.startswith("data:"): raise ValueError("this service does not fetch images from the network: send the image itself, as a data: URL")
    head, comma, body = u.partition(",")
    if not comma or not head.endswith(";base64"): raise ValueError("an image's data: URL must be base64")
    try: return base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError) as e: raise ValueError(f"an image's data: URL is not base64: {e}") from e


def read(data: bytes, largest: int):
    """a picture file as a PIL picture, upright. ValueError with a message for the user if it is none, or has more than `largest` pixels on a side"""
    from PIL import Image, ImageOps
    try:
        p = Image.open(io.BytesIO(data))
        if max(p.size) > largest: raise ValueError(f"the image has {p.width} x {p.height} pixels, more than {largest} on a side: send it smaller")
        p.load()
        return ImageOps.exif_transpose(p)
    except ValueError: raise
    except Exception as e: raise ValueError(f"cannot read the image: {e}" if data else "the image is empty") from e


# ---- pictures and their vectors ----
class Images:
    """The pictures that were sent, by content, with their vectors. encode(file) -> [tiles][hidden]; keep: tokens whose vectors stay (of the pictures used last)"""

    def __init__(self, encode, keep=1 << 20, seen=None):
        """seen(number, file): called with every new picture"""
        self.seen = seen
        self.encode, self.keep, self.numbers, self.got, self.lock = encode, keep, {}, OrderedDict(), threading.Lock()
        self.made = threading.local()                                  # of this thread, since clear(): pictures, their tokens, seconds in the encoder

    def clear(self): self.made.pictures = self.made.tokens = 0; self.made.seconds = 0.0

    def add(self, data: bytes):
        """-> ids of the picture's tokens"""
        with self.lock: n = len(self.numbers); k = self.numbers.setdefault(hashlib.sha256(data).digest(), n)
        if k == n and self.seen: self.seen(k, data)
        v, t = self.got.get(k), time.monotonic()
        if v is None: v = self.encode(data)
        with self.lock:
            self.got[k] = v; self.got.move_to_end(k)
            while len(self.got) > 1 and sum(map(len, self.got.values())) > self.keep: self.got.popitem(last=False)
        if hasattr(self.made, "pictures"): self.made.pictures += 1; self.made.tokens += len(v); self.made.seconds += time.monotonic() - t
        return ids(k, len(v))

    def vector(self, t):
        k, i = place(t)
        return self.got[k][i]


class Files:
    """pictures as files that have their numbers as names (tests): vector() as Images has it. Beside a file may lie its vectors, NUMBER.npy; encode is for the others.
    ready=False: encode comes first, and the file with vectors is for those that it does not take (it gives None)"""

    def __init__(self, directory, encode=None, ready=True): self.dir, self.encode, self.ready, self.got = directory, encode, ready, {}

    def vector(self, t):
        k, i = place(t)
        if k not in self.got:
            f = self.dir / f"{k}.npy"
            v = None if f.exists() and self.ready else self.encode((self.dir / str(k)).read_bytes())
            self.got[k] = np.load(f) if v is None else v
        return self.got[k][i]


class Worker:
    """An encoder in a process of its own (serve/encoder.py), wherever the command puts it: a file in, [tiles][hidden] f32 out. It starts with the first picture or start(), and again if it has died.
    Frames: u32 length, bytes. Back: u32 tiles, u32 hidden, the values; or u32 0, u32 length, a message."""

    def __init__(self, command): self.command, self.p, self.lock = command, None, threading.Lock()

    def start(self):
        if self.p is None or self.p.poll() is not None: self.p = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def _get(self, n):
        b = self.p.stdout.read(n)
        if len(b) < n: self.p.kill(); self.p.wait(); raise RuntimeError("the image encoder has ended")
        return b

    def __call__(self, data: bytes) -> np.ndarray:
        with self.lock:
            self.start()
            try: self.p.stdin.write(struct.pack("<I", len(data)) + data); self.p.stdin.flush()
            except BrokenPipeError as e: self.p.kill(); self.p.wait(); raise RuntimeError("the image encoder has ended") from e
            n, m = struct.unpack("<II", self._get(8))
            if not n: raise ValueError(self._get(m).decode())
            return np.frombuffer(self._get(4 * n * m), np.float32).reshape(n, m)

    def stop(self):
        if self.p is not None and self.p.poll() is None: self.p.stdin.close(); self.p.wait(10)


def answer(encode):
    """the other side of Worker, the loop of that process: encode(file) -> [tokens][hidden] f32; its ValueErrors are messages for the user"""
    get, put = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                                            # (whatever a library prints must not get between the frames)
    print("image encoder ready", flush=True)
    while len(head := get.read(4)) == 4:
        try: v = encode(get.read(struct.unpack("<I", head)[0])); put.write(struct.pack("<II", *v.shape) + v.tobytes())
        except ValueError as x: m = str(x).encode(); put.write(struct.pack("<II", 0, len(m)) + m)
        put.flush()
