"""Two clocks for one transfer: what happened, and what would have happened over another link.

Measured: every stage writes (stage, item, start, end, bytes) with its own host's monotonic clock.  Hosts are not synchronised, so
only durations are used across hosts, never differences between their times.

Virtual: the same items run through the same stages again on paper.  Each stage serves one item at a time, in order; an item enters a
stage when it has left the one before and the stage is free:

    start[s][i] = max(end[s-1][i] + latency of s-1, end[s][i-1])        end[s][i] = start[s][i] + service time

A stage's service time is either the measured duration of that item or a model: bytes / bandwidth + a fixed cost per item.  A stage
marked `barrier` waits for all items of the stage before it (store and forward).  Every result says which stages were measured and
which were modelled.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


class Log:
    def __init__(self, path=None, host: Optional[str] = None):
        self.events: List[dict] = []
        self.host = host or f"{socket.gethostname()}:{os.getpid()}"
        self.file = open(path, "a") if path else None
        self.lock = threading.Lock()

    def add(self, stage: str, item: str, t0: float, t1: float, nbytes: int = 0, **more):
        e = dict(stage=stage, item=item, t0=t0, t1=t1, bytes=nbytes, host=self.host, **more)
        with self.lock:
            self.events.append(e)
            if self.file:
                self.file.write(json.dumps(e) + "\n")
                self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None

    @contextmanager
    def stage(self, stage: str, item: str, nbytes: int = 0, **more):
        t = time.monotonic()
        yield
        self.add(stage, item, t, time.monotonic(), nbytes, **more)

    def durations(self, stage: str) -> Dict[str, float]:
        """Seconds a stage was busy with each item.  Overlapping events of one item (chunks on several streams) count once."""
        by: Dict[str, List] = {}
        for e in self.events:
            if e["stage"] == stage:
                by.setdefault(e["item"], []).append((e["t0"], e["t1"]))
        return {k: union(v) for k, v in by.items()}


def union(spans) -> float:
    total, end = 0.0, -1e300
    for a, b in sorted(spans):
        if b > end:
            total += b - max(a, end)
            end = b
    return total


def read_log(path) -> Log:
    g = Log()
    with open(path) as f:
        g.events = [json.loads(x) for x in f]
    return g


@dataclass(frozen=True)
class Item:
    name: str
    nbytes: int


@dataclass(frozen=True)
class Stage:
    """seconds: measured per item.  Without it the stage is modelled with the other fields."""
    name: str
    seconds: Optional[Dict[str, float]] = None
    bandwidth: float = float("inf")                    # bytes/s
    latency: float = 0.0                               # one way; does not occupy the stage
    per_item: float = 0.0                              # fixed cost that does
    barrier: bool = False

    @property
    def kind(self) -> str:
        return "measured" if self.seconds is not None else "modelled"

    def service(self, it: Item) -> float:
        return self.seconds[it.name] if self.seconds is not None else it.nbytes / self.bandwidth + self.per_item


def replay(stages: Sequence[Stage], items: Sequence[Item]) -> dict:
    """The virtual timeline, starting at 0."""
    ready = {it.name: 0.0 for it in items}
    rows = []
    for s in stages:
        if s.barrier:
            t = max(ready.values(), default=0.0)
            ready = {k: t for k in ready}
        free = 0.0
        for it in items:
            a = max(ready[it.name], free)
            free = a + s.service(it)
            ready[it.name] = free + s.latency
            rows.append(dict(stage=s.name, kind=s.kind, item=it.name, t0=a, t1=free))
    return dict(seconds=max(ready.values(), default=0.0), stages={s.name: s.kind for s in stages},
                busy={s.name: sum(s.service(it) for it in items) for s in stages}, timeline=rows)


# Links to compare with.  ASSUMPTIONS for "what if": nominal wire rates, none of them measured here.  No GPU-to-CS-3 number is published.
LINKS = {
    "10 GbE": dict(bandwidth=1.25e9, latency=50e-6),
    "100 GbE RoCE": dict(bandwidth=12.5e9, latency=10e-6),
    "12 x 100 GbE (a CS-3's stated I/O)": dict(bandwidth=150e9, latency=10e-6),
}
