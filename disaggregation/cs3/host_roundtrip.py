"""W2: the SDK host path as a link.  How long does a message host -> PEs -> host take, as a function of its size and of how many PEs share it?

Runs on the I/O benchmark program cs3/bench/layout.csl (320 x 545 PEs, 1,024 words each, 8 memcpy channels; the run used the artifact of io-bench-c8-hw-001).
A round trip as a per-layer split would need it (the wafer side does nothing in between, so this is the link alone):
    copy        d2h (the wafer's queries) then h2d (the answer), blocking calls, data spread over one row of `w` PEs
    + launch    the same with one launch of an empty function, which a program that waits for the host needs to go on
Sizes include the messages of docs/design.md section 2 (split e): Qwen 16,384 / 12,288 bytes, GPT-OSS 10,240 / 8,192, DeepSeek 19,584 / 16,384.

    python3 cs3/host_roundtrip.py --artifact ART --out w2.json            (on the cluster's user node, with the SDK client's Python)
    or as a job of framework/tools/alcf_job.py (it adds --mode hw --artifact ART): docs/reproducing.md section 3"""
import argparse
import json
import sys
import time

import numpy as np

W, N = 320, 1024
UP_DOWN = [(4, 4), (64, 64), (1024, 1024), (4096, 4096), (10240, 8192), (16384, 12288), (19584, 16384), (65536, 65536), (262144, 262144), (1048576, 1048576)]


def stats(v):
    v = np.array(v) * 1e6
    return dict(median_us=round(float(np.median(v)), 1), min_us=round(float(v.min()), 1), p90_us=round(float(np.percentile(v, 90)), 1),
                p99_us=round(float(np.percentile(v, 99)), 1), n=len(v))


def bench(r, DT, ORD, reps, say):
    buf = r.get_id("buf")
    kw = dict(streaming=False, data_type=DT.MEMCPY_32BIT, order=ORD.ROW_MAJOR, nonblock=False)
    rng, rows = np.random.default_rng(0), []

    def shape(nbytes, w):
        """(PEs, rows, words per PE): at most N words per PE; more bytes than one row holds go to further rows."""
        words = -(-nbytes // 4)
        per = -(-words // w)
        h = -(-per // N)
        return w, h, min(per, N)
    t = []
    for _ in range(reps):
        a = time.perf_counter(); r.launch("f_noop", nonblock=False); t.append(time.perf_counter() - a)
    rows.append(dict(case="launch", **stats(t)))
    say(rows[-1])
    for up, down in UP_DOWN:
        for w in (1, 32, W):
            if up // 4 // w > N * 4 or (w > 1 and up // 4 < w):
                continue
            (w1, h1, n1), (w2, h2, n2) = shape(up, w), shape(down, w)
            back = rng.integers(0, 2 ** 32, w2 * h2 * n2, np.uint64).astype(np.uint32)
            out = np.zeros(w1 * h1 * n1, np.uint32)
            td, th, tr, tl = [], [], [], []
            for i in range(reps):
                a = time.perf_counter()
                r.memcpy_d2h(out, buf, 0, 0, w1, h1, n1, **kw)
                b = time.perf_counter()
                r.memcpy_h2d(buf, back, 0, 0, w2, h2, n2, **kw)
                c = time.perf_counter()
                td.append(b - a); th.append(c - b); tr.append(c - a)
            for i in range(reps // 2):
                a = time.perf_counter()
                r.memcpy_d2h(out, buf, 0, 0, w1, h1, n1, **kw)
                r.memcpy_h2d(buf, back, 0, 0, w2, h2, n2, **kw)
                r.launch("f_noop", nonblock=False)
                tl.append(time.perf_counter() - a)
            chk = np.zeros_like(back)
            r.memcpy_d2h(chk, buf, 0, 0, w2, h2, n2, **kw)
            rows.append(dict(case="round trip", bytes_from_wafer=up, bytes_to_wafer=down, PEs=w, rows=h1, data_ok=bool((chk == back).all()), d2h=stats(td), h2d=stats(th),
                             both=stats(tr), both_and_launch=stats(tl)))
            say(dict(up=up, down=down, PEs=w, both=rows[-1]["both"]["median_us"], with_launch=rows[-1]["both_and_launch"]["median_us"], ok=rows[-1]["data_ok"]))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", required=True)
    p.add_argument("--mode", default="hw", choices=["hw"], help="only hardware; accepted because framework/tools/alcf_job.py passes it")
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--out", default="w2.json")
    a = p.parse_args()
    from cerebras.sdk.client import SdkRuntime
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder
    t0 = time.monotonic()
    say = lambda m: print(f"[{time.monotonic() - t0:7.1f} s]", m if isinstance(m, str) else json.dumps(m), file=sys.stderr, flush=True)
    say("starting")
    with SdkRuntime(a.artifact, simulator=False, disable_version_check=True) as r:
        say("runtime up")
        rows = bench(r, MemcpyDataType, MemcpyOrder, a.reps, say)
    json.dump(dict(what="SDK host path as a link, CS-3 at ALCF, client on cer-usn-01", artifact=a.artifact.split("/")[-2], rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
