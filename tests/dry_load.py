"""The host side of a CS-3 load, without a CS-3: WaferSession.open against a stand-in for the SDK runtime.

    python3 tests/dry_load.py --plan build/plan.json --model MODEL_DIR [--out result.json]

The server's load does two things: it packs every weight array from the checkpoint (host/region_uploads.py,
host/lmhead_uploads.py, host/embed_pack.py) and it sends them with memcpy. This test does all the packing,
and checks every memcpy call against its own arguments: the array holds w * h * n words and the rectangle is
inside the fabric. Nothing is sent. After the open it runs new_conversation() if the build resets on the
chip, then closes the session. So a release is shown to load before it takes a CS-3: missing files, wrong
paths and packing errors show up here.

It takes a few minutes and up to about 15 GB of memory, as the real load does on the user node. It needs only
the release's venv (numpy) and the checkpoint. The SDK modules are replaced for this process only.
"""
import argparse
import json
import sys
import time
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FABRIC = (762, 1172)          # --fabric-dims of the full-wafer programs


class FakeRuntime:
    """The SdkRuntime calls host/wafer_device.py makes, recorded and checked."""

    def __init__(self, artifact, **kw):
        self.artifact = artifact
        self.h2d = Counter()          # symbol or color -> calls
        self.bytes = Counter()        # symbol or color -> bytes
        self.launches = Counter()
        self.d2h = 0
        self.recorded = None          # a list while recording: (symbol or color, x0, y0, w, h, n) of each h2d

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_id(self, sym):
        return sym

    def _check(self, what, arr, x0, y0, w, h, n):
        assert arr.size == w * h * n, f"{what}: {arr.size} words for a {w} x {h} x {n} rectangle"
        assert 0 <= x0 and x0 + w <= FABRIC[0] and 0 <= y0 and y0 + h <= FABRIC[1], \
            f"{what}: rectangle ({x0}, {y0}) {w} x {h} outside the fabric"

    def memcpy_h2d(self, dest, arr, x0, y0, w, h, n, streaming=False, **kw):
        key = f"color {dest}" if streaming else str(dest)
        self._check(key, arr, x0, y0, w, h, n)
        self.h2d[key] += 1
        self.bytes[key] += arr.nbytes
        if self.recorded is not None:
            self.recorded.append((key, int(x0), int(y0), int(w), int(h), int(n)))

    def memcpy_d2h(self, buf, src, x0, y0, w, h, n, **kw):
        self._check(str(src), buf, x0, y0, w, h, n)
        buf[:] = 0
        self.d2h += 1

    def launch(self, name, nonblock=False):
        self.launches[name] += 1

    def task_wait(self, task):
        pass


def install_fake_sdk():
    """cerebras.sdk.client.SdkRuntime and the memcpy enums, for this process only; the last runtime is kept."""
    made = []

    def runtime(artifact, **kw):
        made.append(FakeRuntime(artifact, **kw))
        return made[-1]
    enums = types.SimpleNamespace(MEMCPY_32BIT=32, MEMCPY_16BIT=16, ROW_MAJOR="row-major")
    mods = {"cerebras": {}, "cerebras.sdk": {}, "cerebras.sdk.client": dict(SdkRuntime=runtime),
            "cerebras.appliance": {}, "cerebras.appliance.pb": {}, "cerebras.appliance.pb.sdk": {},
            "cerebras.appliance.pb.sdk.sdk_common_pb2": dict(MemcpyDataType=enums, MemcpyOrder=enums)}
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    return made


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--artifact", default="(dry run)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    made = install_fake_sdk()
    from host.session import WaferSession

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    t0 = time.monotonic()
    s = WaferSession.open(a.plan, a.artifact, a.model, log=log)
    load_s = time.monotonic() - t0
    rt = made[-1]
    reset_s, reset_uploads = None, None
    if s.info.get("reset") == "onchip":                 # what an on-chip new conversation sends
        rt.recorded, t = [], time.monotonic()
        s.new_conversation()
        reset_s = time.monotonic() - t
        words = Counter()
        for k, x, y, w, h, n in rt.recorded:
            words[k] += w * h * n
        reset_uploads = dict(calls=dict(Counter(k for k, *_ in rt.recorded)), words=dict(words),
                             small=[r for r in rt.recorded if r[3] * r[4] * r[5] <= 4])   # e.g. a tag's ctl word
        rt.recorded = None
    s.close()
    out = dict(ok=True, plan=str(a.plan), model=str(a.model), pack_s=round(load_s, 1), capacity=s.capacity,
               reset=s.info.get("reset"), reset_s=None if reset_s is None else round(reset_s, 2),
               reset_uploads=reset_uploads,
               h2d_calls=dict(rt.h2d), h2d_GB={k: round(v / 1e9, 3) for k, v in rt.bytes.items()},
               total_GB=round(sum(rt.bytes.values()) / 1e9, 2), launches=dict(rt.launches), d2h_calls=rt.d2h)
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("DRY LOAD PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
