#!/usr/bin/env cs_python
"""A region in the simulator (GDN, sparse with a tester as pool, n-gram block, final mixer, embedding lane:
gen/region.py): bit-exact against ref/region_engine.py, cycles per stage.

    cs_python models/qwen4/tests/test_region.py --dir build/p --positions 0 1 2 3 2 3 4          (repository root,
      after gen/region.py ... --out build/p --compile)

Built and run in the simulator of a node (the runs of docs/results.md):
    python3 framework/tools/sim.py run sp --node NODE --seconds 20000 --build "models.qwen4.gen.region --N 16 --ex 2
      --channels 8 --sparse --link S"
        --test "models/qwen4/tests/test_region.py --positions 0 1 2 3 2 3 4 --threads 4 --overflow"           a
          sparse region, a row of testers as pool south of it (--link N: north)
    the n-gram region: --build "models.qwen4.gen.region --N 16 --ex 2 --channels 8 --ngram" --test "... --positions 0
    1 2 3 4 5 3 4 5 6 7 8 9 10 11 12 13 14 12 13 14 --threads 4" the drafting layer: --build "models.qwen4.gen.region
    --N 16 --ex 2 --V 4 --draft --channels 8" --test "... --positions 0 1 2 3 4 5 3 4 5 6 7 8 9 10 --threads 8"

A random small model (gen/pack.random_layer). --positions: the order in which positions are run; going back repeats a
position with another input, as after a wrong draft: the twin does the same, and a second twin that never saw the
wrong positions must agree with it at the end (the rollback itself is checked, not only its repetition).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen import pack                                  # noqa: E402
from models.qwen4.gen.region import plan_from_json                 # noqa: E402
from models.qwen4.ref import region_engine as ref                  # noqa: E402
from framework.gen.emit import HERE, runs                          # noqa: E402

U32, F32 = np.uint32, np.float32
T0 = time.monotonic()
def log(m): print(f"[{time.monotonic() - T0:7.1f} s] {m}", file=sys.stderr, flush=True)


class Device:
    """out = compiled directory (simulator) or artifact (CS-3). 32-bit transfers; data is (height, width, words)"""

    def __init__(self, out, threads=8, mode="sim"):
        if mode == "hw":
            from cerebras.sdk.client import SdkRuntime  # pylint: disable=import-error
            # pylint: disable=import-error
            from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as DT, MemcpyOrder as ORD
            log("starting SdkRuntime (artifact upload, program load)")
            self.rt = SdkRuntime(str(out), simulator=False, disable_version_check=True)
            self.rt.__enter__()
            self.stop = lambda: self.rt.__exit__(None, None, None)
        else:
            # pylint: disable=import-error,no-name-in-module
            from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform
            self.rt = SdkRuntime(str(out), get_platform(None,
                SimfabConfig(num_threads=threads, suppress_trace=True, dump_core=False), SdkTarget.WSE3))
            self.rt.load()
            self.rt.run()
            self.stop = self.rt.stop
        self.kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)

    def launch(self, f, *a): self.rt.launch(f, *(np.int16(x) for x in a), nonblock=False)
    def put(self, sym, data, x, y):
        v = np.ascontiguousarray(data)
        v = v.view(U32).reshape(v.shape[0], v.shape[1], -1)
        self.rt.memcpy_h2d(self.rt.get_id(sym), v.reshape(-1), x, y, v.shape[1], v.shape[0], v.shape[2], **self.kw)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        self.rt.memcpy_d2h(b, self.rt.get_id(sym), x, y, w, h, n, **self.kw)
        return b.view(dtype).reshape(h, w, n)


class At:
    """a Device whose local coordinates are those of a placed region (mirrored: the rows upside down)"""
    def __init__(self, dev, at): self.dev, self.at, self.launch, self.stop = dev, at, dev.launch, dev.stop
    def _y(self, y, h): return self.at.xy(0, y + h - 1 if self.at.flip else y)[1]
    def put(self, sym, d, x, y):
        d = np.asarray(d)
        self.dev.put(sym, d[::-1] if self.at.flip else d, self.at.x0 + x, self._y(y, d.shape[0]))

    def get(self, sym, x, y, w, h, n, dtype=F32):
        v = self.dev.get(sym, self.at.x0 + x, self._y(y, h), w, h, n, dtype)
        return v[::-1] if self.at.flip else v


class Stub:
    """the row of testers in the place of a pool (tests/pool_stub.csl): answers for the questions 0 .. n - 1 since
    f_init, and the questions that came"""
    def __init__(self, dev, plan, y, x0=0):
        self.dev, self.half, self.y = dev, [(x0 + x, n, j)
            for x, n, j in ((0, plan.XC, 0), (plan.XC + 1, plan.N - plan.XC, plan.XC))], y

    def put(self, sym, d):
        for x, n, j in self.half: self.dev.put(sym, d[None, j:j + n], x, self.y)

    def get(self, sym, n):
        return np.concatenate([self.dev.get(sym, x, self.y, w, 1, n, U32)[0] for x, w, _ in self.half])

    def load(self, ans, delay):
        """ans [n][column][32] f16: 2^-5 times the attention's outputs"""
        n, N, _ = ans.shape
        d = np.zeros((N, n, 68), U32)
        d[:, :, 52:] = np.ascontiguousarray(ans.transpose(1, 0, 2)).view(U32)
        self.put("lk", d.reshape(N, -1))
        self.put("ctl", np.tile(np.array([delay, 0], U32), (N, 1)))
        assert (self.get("lk", 68 * n) == d.reshape(N, -1)).all() and (self.get("ctl", 2)[:, 0] == delay).all()

    # [n][column][52]
    def questions(self, n): return self.get("lk", 68 * n).reshape(-1, n, 68)[:, :, :52].transpose(1, 0, 2)


def words(t, link):
    """the link down as the twin has it: position, 50 values, a spare word"""
    d = np.zeros((len(link), 52), F32)
    d[:, 1:51] = link
    d = d.view(U32)
    d[:, 0] = t
    return d


class OnDevice:
    """a region of `plan` on the device; cells are addressed by (row, column)"""

    def __init__(self, dev, plan):
        self.dev, self.plan = dev, plan
        # (first coordinate, count, first index)
        self.half = [(0, plan.XC, 0), (plan.XC + 1, plan.N - plan.XC, plan.XC)]

    def put_cells(self, sym, d, cols=None):
        for y, n, i in self.half:
            for x, w, j in self.half:
                js = [k for k in range(j, j + w) if cols is None or k in cols]
                if js:
                    assert js == list(range(js[0], js[-1] + 1))
                    self.dev.put(sym, d[i:i + n, js[0]:js[-1] + 1], x + js[0] - j, y)

    def get_cells(self, sym, n, dtype=F32):
        return np.concatenate([np.concatenate([self.dev.get(sym, x, y, w, h, n, dtype) for x, w, _ in self.half], 1)
            for y, h, _ in self.half], 0)

    def put_stream(self, sym, d):
        for y, n, i in self.half: self.dev.put(sym, d[i:i + n, None], self.plan.XC, y)

    def get_stream(self, sym, n, dtype=F32):
        return np.concatenate([self.dev.get(sym, self.plan.XC, y, 1, h, n, dtype)[:, 0] for y, h, _ in self.half])

    def put_mid(self, sym, d):
        for x, n, j in self.half: self.dev.put(sym, d[None, j:j + n], x, self.plan.YC)

    def get_mid(self, sym, n, dtype=F32):
        return np.concatenate([self.dev.get(sym, x, self.plan.YC, w, 1, n, dtype)[0] for x, w, _ in self.half])

    def get_router(self, sym, n, dtype=F32): return self.dev.get(sym, self.plan.XC, self.plan.YC, 1, 1, n, dtype)[0, 0]

    def load(self, P):
        self.load_packed(dict(cells=pack.cells(P), stream=pack.stream(P), mid=pack.mid(P), router=pack.router(P)))

    def load_packed(self, d, bands=1):
        """the arrays of gen/pack.py; the large ones in `bands` pieces per half, with a line in the log for each"""
        c = d["cells"]
        k = c["wm"].shape[-1] - int(c["rt_words"])
        self.put_cells("hd", c["hd"])
        self.put_cells("wm", c["wm"][..., :k])
        self.put_cells("wm", c["wm"], list(c["rt_cols"]))
        if self.plan.rtr: self.put_cells("rtw", self.rtw())
        for y, n, i in self.half:
            m = max(1, -(-n // bands))
            for r in range(0, n, m):
                for x, w, j in self.half: self.dev.put("wx", c["wx"][i + r:i + min(n, r + m), j:j + w], x, y + r)
                if bands > 1: log(f"experts of rows {i + r} .. {i + min(n, r + m) - 1} sent")
        for k, put in (("stream", self.put_stream), ("mid", self.put_mid)):
            for n, v in d[k].items(): put(n, v)
        self.dev.put("c32", d["router"]["c32"][None, None], self.plan.XC, self.plan.YC)
        assert (self.get_cells("hd", 2, U32) == c["hd"]).all()
        self.settle()
        if self.plan.rtr: assert (self.get_cells("rtw", self.plan.NRT, U32) == self.rtw()).all(), "cells' route words"

    def rtw(self): return self.plan.route_words(getattr(self.dev, "at", HERE))  # (an At knows where the region lies)

    def settle(self):
        """Uploads return before they are done, and on a CS-3 a launch may overtake them: read a word back from every PE
        (docs/design.md, rule 8). In a test this takes most of the time."""
        self.get_cells("stats", 2, U32)
        self.get_stream("stats", 2, U32)
        self.get_mid("stats", 2, U32)
        self.get_router("stats", 2, U32)

    def put_h(self, h, t):
        N = self.plan.N
        d = np.zeros((N, 66), F32)
        d[:, :64] = h.reshape(4, N, 16).transpose(1, 0, 2).reshape(N, 64)
        d[:, 64] = np.array([t], U32).view(F32)[0]
        self.put_stream("h", d)
        assert (self.get_stream("h", 66).view(U32) == d.view(U32)).all()  # (it has arrived before the launch: rule 8)

    def get_h(self):
        N = self.plan.N
        return self.get_stream("h", 66)[:, :64].reshape(N, 4, 16).transpose(1, 0, 2).reshape(4, -1)


def bits(a): return np.ascontiguousarray(a).astype(F32).view(U32)
def differ(a, b):
    assert a.shape == b.shape, (a.shape, b.shape)
    return int((bits(a) != bits(b)).sum())


# What is compared after a position, in the order of the dataflow: the first difference names the stage that went wrong.
# Axis 0 is the PE: row of the stream column, column of the mid row, 0 for the router PE.
ORDER = ("r0", "g0", "inj0", "x0", "d", "o", "out", "y0", "r1", "g1", "inj1", "x1", "z", "ids", "p", "act", "y1", "h")
WHERE = dict(r0="router PE, norm factors of mix A", g0="mid, gates of mix A", inj0="router PE, injection weights A",
    x0="stream, GDN input", d="mid, delta of the GDN", o="mid, GDN output before the norm",
    out="mid, GDN output normalised and gated", y0="stream, GDN sums", r1="router PE, norm factors of mix B",
    g1="mid, gates of mix B", inj1="router PE, injection weights B", x1="stream, experts' input", z="router PE, logits",
    ids="router PE, chosen experts", p="router PE, experts' weights", act="mid, activations",
    y1="stream, experts' sums", h="stream, new hidden state")

def of_twin(r, h):
    """the twin's records (ref/region_engine.Region.step) in the shapes of `of_device`"""
    N = r["x0"].shape[0]
    one = lambda a: np.asarray(a)[None]
    q = {k: r[k] for k in ("g0", "x0", "d", "o", "out", "y0", "g1", "x1", "y1")}
    q.update({k: one(r[k]) for k in ("r0", "inj0", "r1", "inj1", "z", "p")},
        act=r["act"].transpose(0, 2, 1).reshape(N, 36), ids=one(r["ids"]),
        h=h.reshape(4, N, 16).transpose(1, 0, 2).reshape(N, 64))
    return {k: np.asarray(q[k], F32) for k in ORDER}

def of_device(dev):
    S, M, R = dev.get_stream("dbg", 64), dev.get_mid("dbg", 136), dev.get_router("dbg", 28)
    q = dict(r0=R[None, 0:4], inj0=R[None, 4:8], r1=R[None, 8:12], inj1=R[None, 12:16], p=R[None, 16:25],
        ids=R[25:27].view(np.uint8)[None], z=dev.get_router("z", dev.plan.E)[None], g0=M[:, 96:98], g1=M[:, 98:100],
        o=M[:, 32:64], d=M[:, 64:96], out=M[:, :32], act=M[:, 100:136], x0=S[:, :16], y0=S[:, 16:32], x1=S[:, 32:48],
        y1=S[:, 48:64], h=dev.get_stream("h", 66)[:, :64])
    return {k: np.asarray(q[k], F32) for k in ORDER}

def compare(got, want):
    """{quantity: wrong values}, and a text about the first one that differs (None: all equal)"""
    n = {k: differ(got[k], want[k]) for k in ORDER}
    k = next((k for k in ORDER if n[k]), None)
    if k is None: return n, None
    w = bits(got[k]) != bits(want[k])
    pe = np.flatnonzero(w.any(1))
    i = np.flatnonzero(w[pe[0]])
    return n, f"first difference in the order of the dataflow: {k} ({WHERE[k]}), {n[k]} of {want[k].size} values on {len(pe)} PEs, first PE {pe[0]} (last {pe[-1]}), values {i[:6].tolist()}: device {got[k][pe[0]][i[:3]].tolist()}, twin {want[k][pe[0]][i[:3]].tolist()}"


def stages(dev):
    """cycles between the stamps one PE took in its last pass (csl/*.csl), [median, largest] over the PEs of a role"""
    c, st, m, ro = dev.get_cells("stats", 8, U32).astype(np.int64), dev.get_stream("stats", 10,
        U32).astype(np.int64), dev.get_mid("stats", 10, U32).astype(np.int64), dev.get_router("stats", 10,
        U32).astype(np.int64)
    df = lambda x, b, a_: [int(f((x[..., b] - x[..., a_]) & 0xFFFFFFFF)) for f in (np.median, np.max)]
    return dict(stream=dict(zip(("mixA_to_up_sums", "up_sums_to_x", "x_to_KQ", "KQ_to_yA", "yA_to_up_sums_B",
        "up_sums_to_xB", "xB_to_ids", "ids_to_yB", "yB_to_end"), [df(st, i + 1, i) for i in range(9)])),
        mid=dict(zip(("P_to_gate", "gate_to_GX", "GX_to_qk_out", "qk_out_to_scalars_out", "scalars_to_SS",
        "SS_to_squares", "squares_to_o_out", "o_out_to_expert_sums", "expert_sums_to_acts"),
        [df(m, i + 1, i) for i in range(9)])), router=dict(rA=df(ro, 1, 0), scalars=df(ro, 3, 2), r_o=df(ro, 5, 4),
        logits_to_ids=df(ro, 7, 6), ids_to_p=df(ro, 8, 7)),
        cell=dict(zip(("MA_to_GX", "GX_to_KQ", "KQ_to_O", "O_to_MB", "MB_to_EX", "EX_to_ids", "ids_to_acts"),
        [df(c, i + 1, i) for i in range(7)])))


def counters(dev):
    """since the start: streams whose f16 form gets too small, streams that are not finite (csl/router.csl)"""
    s = dev.get_router("stats", 16, U32)
    return [int(s[9]), int(s[15])]


def alive(dev, what):
    """one word from every role: a PE that does not answer stops the log at its name"""
    dev.get_router("stats", 2, U32)
    log(f"{what}: router")
    dev.get_mid("stats", 2, U32)
    log(f"{what}: mid")
    dev.get_stream("stats", 2, U32)
    log(f"{what}: stream")
    for y, h, _ in dev.half:
        for x, w, _ in dev.half:
            dev.dev.get("stats", x, y, w, h, 2, U32)
            log(f"{what}: cells at ({x}, {y})")


def probe(dev, rng, N):
    """packets and sums every role has seen, after a pass that does not end"""
    alive(dev, "f_init(0)")
    dev.dev.launch("f_init", 1)
    alive(dev, "f_init(1)")
    dev.put_h(rng.normal(0, .7, (4, 16 * N)).astype(F32), 0)
    alive(dev, "h")
    dev.dev.launch("f_run")
    alive(dev, "f_run")
    u = lambda x: {str(tuple(int(q) for q in v)): int(n)
        for v, n in zip(*np.unique(x.reshape(-1, x.shape[-1]), axis=0, return_counts=True))}
    for k in range(3):
        print(f"--- look {k}", flush=True)
        r = dev.get_router("stats", 16, U32)
        print("router (column sums, row sums, records out, mid records out, sides)", r[10:15].tolist(), flush=True)
        print("mid    (sums, records, sent, reduces)", u(dev.get_mid("stats", 16, U32)[:, 10:14]), flush=True)
        print("stream (records, totals, sent, reduces)", u(dev.get_stream("stats", 16, U32)[:, 10:14]), flush=True)
        for y, h, _ in dev.half:
            for x, w, _ in dev.half:
                print(f"cells at ({x}, {y}) (row packets, column packets, row reduces, column reduces)",
                    u(dev.dev.get("stats", x, y, w, h, 12, U32)[..., 8:]), flush=True)
    dev.dev.stop()


def drafts(a, d, plan, raw, dev, at, rng, twin, stub, run, asked):
    """the drafting layer: pass i takes message i of the embedding lane for position a.positions[i] (before it one for
    layer 0, which it has to drop); an answer is wanted from every second pass and the last one; every fourth pass
    after an answer takes the kept streams (bit 30). The others take layer 39's h, which the ring tester sends in the
    same launch."""
    N = plan.N
    ys = [at.xy(0, y)[1] for y in plan.cell_y]
    XE, XR, XH = 0, 1, at.x0 + plan.RW
    n = len(a.positions)
    twin.ring, twin.kept = np.zeros((8, 4, 16 * N), F32), np.zeros((4, 16 * N), F32)
    def put_col(x, sym, v):
        k = 0
        for y0, y1 in runs(ys):
            raw.put(sym, v[k:k + y1 - y0, None], x, y0)
            k += y1 - y0
        assert (col(x, sym, v.shape[1]) == v).all()

    def col(x, sym, m): return np.concatenate([raw.get(sym, x, y0, 1, y1 - y0, m, U32)[:, 0] for y0, y1 in runs(ys)])
    rows = lambda h: h.reshape(4, N, 16).transpose(1, 0, 2).reshape(N, 64)
    tags, kept = [], False
    for i, p in enumerate(a.positions):
        ans = i % 2 == 1 or i == n - 1
        keep = kept and i % 4 == 3
        tags.append(0x80000000 | (0x40000000 if keep else 0) | (0x20000000 if ans else 0) | p)
        kept = kept or ans
    ring = [k for k, g in enumerate(tags) if not g & 0x40000000]
    h39 = rng.normal(0, .7, (n, 4, 16 * N)).astype(F32)
    e = rng.normal(0, .7, (n, N, 16)).astype(F32)
    rg = np.zeros((N, len(ring), 66), U32)
    rg[:, :, :64] = np.stack([rows(h39[k]) for k in ring], 1).view(U32)
    rg[:, :, 64] = [a.positions[k] for k in ring]
    put_col(XR, "hs", rg.reshape(N, -1))
    em = np.zeros((N, 2 * n, 18), U32)
    em[:, 0::2, :16] = rng.normal(0, 9, (N, n, 16)).astype(F32).view(U32)
    em[:, 0::2, 16] = [(0x20000000 if i % 3 else 0) | p for i, p in enumerate(a.positions)]
    em[:, 1::2, :16] = e.transpose(1, 0, 2).view(U32)
    em[:, 1::2, 16] = tags
    put_col(XE, "hs", em.reshape(N, -1))
    answers = [k for k, g in enumerate(tags) if g & 0x20000000]
    res = dict(N=N, positions=a.positions, tags=[hex(g) for g in tags], passes=[])
    bad = 0
    for i, (p, g) in enumerate(zip(a.positions, tags)):
        run[0] = i
        r_in = i in ring
        ans = bool(g & 0x20000000)
        for x, c in ((XR, [int(r_in), 0, ring.index(i) if r_in else 0, 0]), (XE, [2, 3000, 2 * i, 0]),
                (XH, [int(ans), 0, answers.index(i) if ans else 0, 0])):
            put_col(x, "ctl", np.tile(np.array(c, U32), (N, 1)))
        if r_in: twin.ring[p % 8] = h39[i]
        dev.dev.launch("f_run")
        st = dev.get_stream("stats", 10, U32).astype(np.int64)
        rec = dict(t=p, tag=hex(g), cycles=int(np.median((st[:, 9] - st[:, 0]) & 0xFFFFFFFF)))
        h, r = twin.draft(e[i], g)
        k, first_ = compare(of_device(dev), of_twin(r, h))
        rec["wrong"] = sum(k.values())
        rec["norm_wrong"] = differ(dev.get_router("dbg", 34)[None, 32:34], r["rn"][None])
        if ans:
            x = col(XH, "hs", 8 * len(answers)).reshape(N, -1, 8)[:, answers.index(i)]
            rec["head_words_wrong"] = int((x != np.ascontiguousarray(r["head"]).view(U32)).sum())
        bad += rec["wrong"] + rec["norm_wrong"] + rec.get("head_words_wrong", 0)
        if first_: rec["first"] = first_
        res["passes"].append(rec)
        log(json.dumps(rec))
    q = stub.questions(len(asked))
    res["link_words_wrong"] = int((q != np.stack(asked)).sum())
    bad += res["link_words_wrong"]
    log(f"link down: {res['link_words_wrong']} of {q.size} words wrong")
    res["counters"] = counters(dev)
    bad += sum(res["counters"])
    res["exact"] = bad == 0
    dev.dev.stop()
    (d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    sys.exit(0 if bad == 0 else 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--positions", type=int, nargs="+", default=[0, 1])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--delay", type=int, default=2000, help="sparse attention: cycles the stand-in for the pool takes")
    p.add_argument("--no-ref", action="store_true")
    p.add_argument("--overflow", action="store_true",
        help="at the end a position whose streams do not fit f16: the router PE has to count it")
    p.add_argument("--probe", action="store_true",
        help="one position whose launch does not wait: where every PE is after a while")
    a = p.parse_args()
    d = Path(a.dir)
    plan = plan_from_json(json.loads((d / "plan.json").read_text()))
    N = plan.N
    rng = np.random.default_rng(a.seed + 100)
    south = json.loads((d / "plan.json").read_text()).get("link") != "N"
    run, asked = [0], []
    ans = rng.normal(0, .3, (len(a.positions), N, 32)).astype(np.float16)
    def pool(t, link):
        asked.append(words(t, link))
        return ans[run[0]]
    idx = rng.integers(0, 256, (len(a.positions), N, 4)).astype(np.uint8)
    L = pack.random_layer(N, a.seed, plan.ex, plan.sparse, plan.final, plan.draft)
    P = pack.prepare(L, (4, 2))
    P.ng = pack.prepare_ngram(pack.random_ngram(N, a.seed)) if plan.ngram else None
    twin, clean = ref.Region(plan, P, pool), ref.Region(plan, P, lambda t, link: ans[run[0]])
    last = {t: i for i, t in enumerate(a.positions)}             # the final run of every position is the accepted one
    raw = Device(d / "out", a.threads)
    dev = OnDevice(At(raw, plan.place(south)), plan)
    log("runtime up")
    # position after position, a word per column
    if plan.ngram: raw.put("hs", np.ascontiguousarray(idx).view(U32).reshape(1, 1, -1), plan.RW, plan.YC)
    stub = None
    if plan.sparse:
        stub = Stub(raw, plan, plan.RH if south else 0, plan.place(south).x0)
        stub.load(ans, a.delay)
    # the head lane's end, the embedding lane's start
    at = plan.place(south)
    ys = [at.xy(0, y)[1] for y in plan.cell_y]
    tester = at.x0 + plan.RW if plan.final else 0
    col = lambda sym, n: np.concatenate([raw.get(sym, tester, y0, 1, y1 - y0, n, U32)[:, 0] for y0, y1 in runs(ys)])
    def put_col(sym, d):
        k = 0
        for y0, y1 in runs(ys):
            raw.put(sym, d[k:k + y1 - y0, None], tester, y0)
            k += y1 - y0
    # messages of the embedding lane: [16 f32 | tag] per row; before every second position one for the drafting layer
    # (bit 31), which the region has to drop
    if plan.embed:
        hs = [rng.normal(0, .7, (len(a.positions), N, 16)).astype(F32)]
        msg = []
        for i, t in enumerate(a.positions):
            if i % 2: msg.append((rng.normal(0, 9, (N, 16)).astype(F32), 0x80000000 | 0x60000000 | t))
            # (bits 30 .. 20 of a message for layer 0 do not count)
            msg.append((hs[0][i], (0x20000000 if i % 3 == 0 else 0) | t))
        m = np.zeros((N, len(msg), 18), U32)
        m[:, :, :16] = np.stack([x for x, _ in msg], 1).view(U32)
        m[:, :, 16] = [g for _, g in msg]
        put_col("hs", m.reshape(N, -1))
        assert (col("hs", m.shape[1] * 18) == m.reshape(N, -1)).all()
        first = [k for k, (_, g) in enumerate(msg) if not g & 0x80000000]
    if a.probe: alive(dev, "start")
    dev.load(P)
    log("weights uploaded")
    if a.probe: alive(dev, "weights")
    dev.dev.launch("f_init", 0)
    dev.settle()
    log("ready")
    if plan.draft: return drafts(a, d, plan, raw, dev, at, rng, twin, stub, run, asked)
    if a.probe:
        probe(dev, rng, N)
        return
    res = dict(N=N, V=plan.V, positions=a.positions, passes=[])
    bad = 0
    for i, t in enumerate(a.positions):
        if plan.ngram:
            c = np.array([[[1, 0, i, 0]]], U32)
            raw.put("ctl", c, plan.RW, plan.YC)
            assert (raw.get("ctl", plan.RW, plan.YC, 1, 1, 4, U32) == c).all()
        run[0] = i
        if plan.embed:
            e0 = first[i - 1] + 1 if i else 0
            c = np.tile(np.array([first[i] - e0 + 1, 0, e0, 0], U32), (N, 1))
            put_col("ctl", c)
            assert (col("ctl", 4) == c).all()
            h = np.tile(hs[0][i].reshape(N, 1, 16), (1, 4, 1)).transpose(1, 0, 2).reshape(4, -1)
        else:
            h = rng.normal(0, .7, (4, 16 * N)).astype(F32)
            dev.put_h(h, t)
        if plan.final:
            c = np.tile(np.array([1, 0, i, 0], U32), (N, 1))
            put_col("ctl", c)
            assert (col("ctl", 4) == c).all()
        dev.dev.launch("f_run")
        st = dev.get_stream("stats", 10, U32).astype(np.int64)
        rec = dict(t=t, cycles=int(np.median((st[:, 9] - st[:, 0]) & 0xFFFFFFFF)))
        if not a.no_ref:
            e, r = twin.step(h, t, idx[i])
            if last[t] == i: clean.step(h, t, idx[i])
            n, first_ = compare(of_device(dev), of_twin(r, e))
            rec["wrong"] = sum(n.values())
            bad += rec["wrong"]
            if plan.final:
                g = col("hs", 8 * (i + 1))[:, 8 * i:]
                rec["head_words_wrong"] = int((g != np.ascontiguousarray(r["head"]).view(U32)).sum())
                bad += rec["head_words_wrong"]
            if first_: rec["first"] = first_
        res["passes"].append(rec)
        log(json.dumps(rec))
    if plan.sparse and not a.no_ref:
        q = stub.questions(len(asked))
        res["link_words_wrong"] = int((q != np.stack(asked)).sum())
        bad += res["link_words_wrong"]
        log(f"link down: {res['link_words_wrong']} of {q.size} words wrong")
    if not a.no_ref and not plan.sparse:
        s = dev.get_cells("s", 32 * plan.V).reshape(N, N, plan.V, 32).transpose(2, 3, 0, 1)
        t = a.positions[-1]
        res["state"] = dict(all_versions=differ(s, twin.S),
            last_version_against_a_twin_without_the_wrong_positions=differ(s[t % plan.V], clean.S[t % plan.V]))
        bad += sum(res["state"].values())
    res["stages"] = stages(dev)
    res["counters"] = counters(dev)
    bad += sum(res["counters"])
    if a.overflow:
        dev.put_h(h * F32(1e5), 0)
        dev.dev.launch("f_run")
        res["counters_after_an_overflow"] = counters(dev)
        bad += res["counters_after_an_overflow"][1] == 0
    if not a.no_ref: res["exact"] = bad == 0
    dev.dev.stop()
    (d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    sys.exit(0 if a.no_ref or bad == 0 else 1)


if __name__ == "__main__":
    main()
