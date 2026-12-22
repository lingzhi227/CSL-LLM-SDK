#!/usr/bin/env cs_python
"""The pool of a sparse-attention layer in the simulator, bit for bit against ref/qsa_engine.py.

    cs_python models/qwen4/tests/test_qsa.py --dir build/p --t0 0,130,1200 --steps 2 --burst 20 [--limit 0] [--every
      7 --back 3] [--state]          (from the repo root)

For every start position all slots of all pages get contents that differ from element to element, slot to slot and PE
to PE (fill.csl, twin: Pool.fill); then positions follow one another, the packets made by csl/qsa/feed.csl (twin:
Feed): first `steps` of them one by one, every word of the results compared and the times printed, then `burst` in
one go, as fast as the pool takes them: the hashes of all results.
--every n --back m: after every n steps the last m positions are taken back (a wrong draft) and others come in their
  place.
--limit: largest boundary bin that is not counted a second time (0: always two rounds).   --state: compare the whole
  storage of the last position's page as well (many words through the host).
--expect FILE: what the twin says is read from FILE instead of computed; --twin --save FILE writes it. On the CS-3:
  --mode hw --artifact A --expect FILE (framework/tools/alcf_job.py adds the first two).
--then N: after every start position a new conversation of N steps from position 0 on follows in the same caches.
  --no-drop: negative test: the PEs keep a pending write over the change of contents or of conversation.
--spoil: before that conversation all slots get what a conversation leaves behind that ran into numbers that are not
  finite (the largest powers of two, infinities and NaN in the newest block's f16), and one step is made with them, its
  results not looked at: nothing of it may reach the new conversation (soak-hw-002 found that it did).
--core S: the first step is started, the core dumped after S seconds (read it with csdb), end.   --twin: no
  simulator, what the steps would do.
"""
import argparse, copy, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen import qsa as G                              # noqa: E402
from models.qwen4.ref import qsa_engine as E                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--t0", default="0,130")
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--burst", type=int, default=0)
ap.add_argument("--limit", type=float, default=1e9)
ap.add_argument("--every", type=int, default=0)
ap.add_argument("--back", type=int, default=0)
ap.add_argument("--state", action="store_true")
ap.add_argument("--core", type=float)
ap.add_argument("--twin", action="store_true")
ap.add_argument("--then", type=int, default=0)
ap.add_argument("--no-drop", action="store_true")
ap.add_argument("--spoil", action="store_true")
ap.add_argument("--stack", action="store_true", help="how deep the slices' stacks went")
ap.add_argument("--dump", action="store_true",
    help="core dump after the last step (simulator): the stacks' deepest use, tools of the SDK read it")
ap.add_argument("--save")
ap.add_argument("--expect")
ap.add_argument("--mode", default="sim")
ap.add_argument("--artifact")
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
d = Path(a.dir)
p = G.plan_from_json(json.loads((d / "plan.json").read_text()))
W, HR, GR, SF, SG, XC = p.W, p.HR, p.GR, p.SF, p.SG, p.XC
F16, F32, U32 = np.float16, np.float32, np.uint32
T0 = time.monotonic()
log = lambda m: print(f"[{time.monotonic() - T0:6.0f} s] {m}", file=sys.stderr, flush=True)
if not a.twin:
    if a.mode == "hw":
        from cerebras.sdk.client import SdkRuntime                 # pylint: disable=import-error,no-name-in-module
        # pylint: disable=import-error,no-name-in-module
        from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as DT, MemcpyOrder as ORD
        rt = SdkRuntime(a.artifact, simulator=False, disable_version_check=True)
        rt.__enter__()
        stop = lambda: rt.__exit__(None, None, None)
    else:
        # pylint: disable=import-error,no-name-in-module
        from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform
        rt = SdkRuntime(str(d / "out"), get_platform(None,
            SimfabConfig(num_threads=a.threads, suppress_trace=True, dump_core=a.core is not None or a.dump),
            SdkTarget.WSE3))
        rt.load()
        rt.run()
        stop = rt.stop
    kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)


# rows are the pool's (row 0: the testers' or band A); a mirrored pool has them from the bottom up. A layout may hold
# several pools (gen/qsa.py --two): all of them get the same contents and words, and all are compared
J = json.loads((d / "plan.json").read_text())
HT = p.H + (p.front == "band")
HOST = J.get("host", True)  # (False: the production build; its slices start empty)
POOLS = J.get("pools") or [dict(base=HT - 1 if J.get("flip") else 0, flip=J.get("flip", False))]
CUR = 0
def wy(y, h):
    b = POOLS[CUR]
    return b["base"] - y - h + 1 if b["flip"] else b["base"] + y

def put(sym, v, x, y, w, h):
    v = np.ascontiguousarray(v).reshape(h, w, -1)
    v = np.ascontiguousarray(v[::-1] if POOLS[CUR]["flip"] else v).view(U32)
    rt.memcpy_h2d(rt.get_id(sym), v.reshape(-1), x, wy(y, h), w, h, v.shape[2], **kw)

def get(sym, x, y, w, h, n, dt=F32):
    b = np.zeros(w * h * n, U32)
    rt.memcpy_d2h(b, rt.get_id(sym), x, wy(y, h), w, h, n, **kw)
    b = b.view(dt).reshape(h, w, -1)
    return b[::-1] if POOLS[CUR]["flip"] else b

class Dev:
    """host/device.py's interface on this runtime, for host/pool.py"""
    def put(self, sym, d, x, y, w, h):
        v = np.ascontiguousarray(np.ascontiguousarray(d).reshape(h, w, -1).view(U32))
        rt.memcpy_h2d(rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **kw)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        rt.memcpy_d2h(b, rt.get_id(sym), x, y, w, h, n, **kw)
        return b.view(dtype).reshape(h, w, n)

    def launch(self, f, *i): rt.launch(f, *(np.int16(v) for v in i), nonblock=False)

def pools():
    """for k in pools(): the pool k is the one put and get address"""
    global CUR
    for k in range(len(POOLS)):
        CUR = k
        yield k
    CUR = 0


class Feed:
    """the packets of csl/qsa/feed.csl"""
    # seeds [tap 0 .. HR - 1, norm]
    def __init__(self, seeds, first):
        self.seeds, self.i, self.first = seeds, 0, first
        self.lo, self.inv = F32(0), F32(1)

    def step(self):
        t = self.first + self.i - (a.back * (self.i // a.every) if a.every else 0)
        s0 = (self.seeds + self.i * 7919) & 0xFFFF
        self.i += 1
        def raw(x, n):
            o = np.empty((n, len(x)), np.int64)
            for k in range(n):
                x = (x * 25173 + 13849) & 0xFFFF
                o[k] = x
            return o.T
        v = ((np.concatenate([raw(s0[:HR], 80), raw(s0[:HR] ^ 0x5A5A, 320)],
            1) & 0x87FF) | 0x3800).astype(np.uint16).view(F16)
        o = raw(s0[HR:], 27)[0]
        kv = v[:, 80:].reshape(HR, 2, 8, 20).transpose(1, 0, 2, 3)
        f = (0x3F000000 + (o << 8)).astype(U32)
        f[9:25] -= U32(0x01000000)
        f = f.view(F32)
        n = dict(r_b=f[2], lo=self.lo, inv=self.inv, r_iq=f[5:9], r_q=f[9:25].reshape(2, 8), r_k=f[25:27])
        ix = v[:, :80].reshape(HR, 8, 10)
        return t, (ix[..., :8].reshape(HR, 16, 4), ix[..., 8:].reshape(HR, 16), kv[..., :16].reshape(2, HR, 16, 8),
            kv[..., 16:18].reshape(2, HR, 16), kv[..., 18:].reshape(2, HR, 16), n)


class Link:
    """the 52 words a mid PE sends per column and step, as csl/qsa/link.csl makes them"""
    def __init__(self, seeds, first): self.seeds, self.i, self.first = seeds, 0, first
    def step(self):
        t = self.first + self.i - (a.back * (self.i // a.every) if a.every else 0)
        x = (self.seeds + self.i * 7919) & 0xFFFF
        self.i += 1
        o = np.empty((51, p.N), np.int64)
        for k in range(51):
            x = (x * 25173 + 13849) & 0xFFFF
            o[k] = x
        w = (((o & 0x8000) << 16) | (0x3F000000 + ((o & 0x7FFF) << 9))).astype(U32).view(F32).T
        N = p.N
        q, k, v, iq, ik = np.zeros((16, 2 * N), F32), np.zeros((2, 2 * N), F32), np.zeros((2, 2 * N),
            F32), np.zeros((4, N), F32), np.zeros(N, F32)
        iq[:, band.xd] = w[band.ev, :8].reshape(-1, 4, 2).transpose(1, 0, 2)
        ik[band.xd] = w[band.ev, 8:10]
        q[:, band.kd] = w[:, 10:42].reshape(N, 16, 2).transpose(1, 0, 2)
        k[:, band.kd] = w[:, 42:46].reshape(N, 2, 2).transpose(1, 0, 2)
        v[:, band.kd] = w[:, 46:50].reshape(N, 2, 2).transpose(1, 0, 2)
        return t, (q, k, v, iq, ik)


# a row of testers above the band
S = p.y_s
BAND = p.front == "band"
oy = int(BAND)
if BAND:
    r0 = np.random.default_rng(99)
    band = E.Band(p, {k: 1 + r0.normal(0, .2, n) for k, n in (("q", 2 * p.N), ("k", 2 * p.N), ("iq", p.N),
        ("ik", p.N))}, 1e7 ** (-np.arange(p.N // 4) / (p.N // 4)), 0, 1)


def advance(P, f):
    """the twin's next step: position, the words of every column that answers"""
    t, v = f.step()
    if not BAND: return t, columns(*P.step(t, *v))
    return t, band.up(*P.step(t, *band.down(t, *v)))[:, band.kd].transpose(1, 0, 2).reshape(p.N, 32).copy().view(U32)


def seeds_of(salt):
    n = p.N if BAND else HR + 1
    return (np.arange(2 * HR * W).reshape(2, HR, W) * 40503 + 7919 * (salt + a.seed)
        + 1) & 0xFFFF, (np.arange(n) * 30011 + 4637 * (salt + a.seed)) & 0xFFFF


def told(P, t):
    return dict(t=t, **{k: (float(v) if isinstance(v, np.floating) else v) for k, v in P.info.items()
        if k not in ("S", "NE")})


def twin(salt, t0):
    """what the steps from t0 on give: dict(lo, inv, width, steps [(words of every column that answers, told)], burst
    (hashes, last words, text))"""
    P = E.Pool(p, a.limit)
    seed, fs = seeds_of(salt)
    P.fill(seed)
    f = (Link if BAND else Feed)(fs, t0)
    w = band if BAND else f
    w.lo, w.inv = F32(0), F32(1)
    assert not BAND or t0 % 4 == 0, "the band's rings have no history: start with a block"
    if ((t0 + a.steps + a.burst) >> 2) > p.bud:  # the histogram covers 0 .. 1.3 thresholds of this history
        c = copy.deepcopy(P)
        _, v = copy.deepcopy(f).step()
        v = copy.deepcopy(band).down(t0 | 3, *v) if BAND else v
        c.step(t0 | 3, *v)
        if "th" in c.info:
            s = np.sort(np.concatenate([c.info["S"][j][np.arange(SG)[None] < c.info["NE"][j][:, None]]
                for j in range(G.GROUPS)]))
            P.width = F32(1.3 * max(s[-p.bud], .1 * s[-1]) / 64)
            w.inv = F32(1 / P.width)
    o = dict(lo=w.lo, inv=w.inv, width=F32(P.width), steps=[], P=P)
    h = np.full(len(cols), 2166136261, np.uint64)
    for _ in range(a.steps):
        t, want = advance(P, f)
        h = hashed(h, want)
        o["steps"].append((want, told(P, t)))
    if a.burst:
        n = dict(sel=0, two=0, most=0)
        seen = []
        for _ in range(a.burst):
            t, want = advance(P, f)
            h = hashed(h, want)
            seen.append(t)
            n["sel"] += bool(P.info["sel"])
            n["two"] += P.info.get("rounds", 0) == 2
            n["most"] = max(n["most"], P.info["chunks"])
        o["burst"] = (h, want,
            f"{a.burst} steps, positions {min(seen)} .. {max(seen)}, {n['sel']} with a selection, {n['two']} of them with two histograms, at most {n['most']} chunks on a page")
        o["last"] = seen[-1]
    if a.then:
        f = (Link if BAND else Feed)((fs + 12345) & 0xFFFF, 0)
        h = np.full(len(cols), 2166136261, np.uint64)
        for _ in range(a.then):
            t, want = advance(P, f)
            h = hashed(h, want)
        o["then"] = (h, want)
    return o


def contents(P, first):
    """the twin's contents into the PEs: what slice.csl makes itself if it is compiled with FILL"""
    w32 = lambda v: np.ascontiguousarray(v).reshape(W, -1).view(U32).reshape(W, -1)
    for half in (0, 1):
        for h in range(HR):
            g, i = h // GR + 2 * half, h % GR
            e = np.arange(i * p.RS, (i + 1) * p.RS)
            rb = np.zeros((W, p.RS), F32)
            k = e < SG
            rb[:, k] = P.rb[g][:, e[k]]
            x = dict(kv=P.kv[half, h], ex=P.ex[half, h], ix=P.ix[g, i], part=P.part[g, i],
                raw=np.concatenate([P.rk[half, h].reshape(W, 64),
                P.rv[half, h].reshape(W, 4, 2, 8).transpose(0, 2, 1, 3).reshape(W, 64)], 1), rb=rb)
            z_ = np.zeros((W, SG + SG % 2), np.float16)
            z_[:, :SG] = P.isc[g, i]
            x["is"] = z_
            for n, v in x.items():
                v = w32(v)
                put(n, v, 0, oy + p.y(half, h), W, 1)
                if first or n != "kv":
                    assert (get(n, 0, oy + p.y(half, h), W, 1, v.shape[1],
                        U32)[0] == v).all(), f"{n} read back differs, row {p.y(half, h)}"


VIN = {}
def prepare(salt, t0, o):
    """contents for all slots in the PEs of every pool, and the packets' sequence. Everything that was written is read
    back before anything starts (design.md rule 8)"""
    seed, fs = seeds_of(salt)
    wrote = []
    def up(sym, v, x, y, w, h):
        put(sym, v, x, y, w, h)
        wrote.append((CUR, sym, np.ascontiguousarray(v).view(U32).reshape(h, w, -1), x, y, w, h))
    for k in pools():
        for half in (0, 1):
            if not HOST: break                                          # (the production build: host/pool.py below)
            for h in range(HR):
                up("ctl", np.stack([np.arange(W), np.full(W, h // GR + 2 * half), seed[half, h]], 1).astype(U32), 0, oy
                    + p.y(half, h), W, 1)
            up("ctl", np.arange(W).astype(U32)[:, None], 0, oy + S[half], W, 1)
        v = np.zeros((W, 8), U32)
        v[:, 1:4] = t0, a.every, a.back
        v[:, 4:6] = np.array([o["lo"], o["inv"]], F32).view(U32)
        v[[p.x_of(j) for j in range(p.N)] if BAND else [p.tap_col(s) for s in range(HR)] + [XC], 0] = fs
        up("vin", v, 0, 0, W, 1)
        VIN[k] = v
        if not BAND: up("vin", v, 0, 1, W, 1)  # (the sinks take the number of steps from there)
        if BAND:
            band.lo, band.inv = F32(o["lo"]), F32(o["inv"])
            c = band.constants()
        if BAND and HOST:
            up("c32", c[0], 0, 1, W, 1)
            up("c32", c[1, :XC], 0, 2, XC, 1)
            up("c32", c[1, XC + 1:], XC + 1, 2, W - XC - 1, 1)
        if HOST: up("lim", np.array([a.limit, o["width"]], F32), XC, oy + S[0], 1, 1)
    if not HOST:  # the production build: what the wafer's loader writes (host/pool.py), from it
        from models.qwen4.host.pool import Pools
        q = Pools(Dev(), [(p, tuple(b["at"]), b["flip"]) for b in POOLS],
            [dict(c32=band.constants(), lim=np.array([a.limit, o["width"]], F32))] * len(POOLS))
        q.load()
        q.barrier()
    for k, sym, v, x, y, w, h in wrote:
        for _ in pools():
            if CUR == k: assert (get(sym, x, y, w, h, v.shape[2], U32) == v).all(), f"{sym} read back differs, pool {k}"
    rt.launch("f_init", np.int16((4 if a.no_drop else 3) if HOST else 0), nonblock=False)
    for _ in pools():
        if a.core is None: get("ctl", 0, oy + 2, W, p.H - 2, 1, U32)   # (waits until every PE has its contents)
        if not J.get("fill", True) and HOST:
            P = E.Pool(p, a.limit)
            P.fill(seed)
            contents(P, salt == 0)


def spoil():
    """what is left of numbers that are not finite, in all slices: exponents 29, the most the encoder writes, everywhere;
    infinities, NaN and the largest f16 in the arrays that hold f16"""
    odd = lambda n: np.resize(np.array([np.inf, -np.inf, np.nan, 65504, -65504], F16), (W, n))
    for half in (0, 1):
        for h in range(HR):
            put("ex", np.full((W, 2 * SF), 29 << 8 | 29, np.uint16), 0, oy + p.y(half, h), W, 1)
            put("is", np.full((W, SG + SG % 2), 2.0 ** 14, F16), 0, oy + p.y(half, h), W, 1)
            for n, k in (("raw", 128), ("part", 64)): put(n, odd(k), 0, oy + p.y(half, h), W, 1)
    get("ctl", 0, oy + 2, W, p.H - 2, 1, U32)                        # (a launch overtakes uploads on the CS-3)


def run(n, first=None):
    """f_run of n steps in every pool (the testers take n from vin); first: the testers' first position from now on (a
    new conversation)"""
    for k in pools():
        VIN[k][:, 6] = n
        if first is not None: VIN[k][:, 1] = first
        put("vin", VIN[k], 0, 0, W, 1)
        if not BAND: put("vin", VIN[k], 0, 1, W, 1)
    rt.launch("f_run", nonblock=a.core is not None)


def state(P, pg):
    """K and V of all slots of a page: wrong words"""
    bad = 0
    for half in (0, 1):
        y0 = min(p.y(half, 0), p.y(half, HR - 1))
        z = get("kv", pg, oy + y0, 1, HR, SF * 32, np.uint16)[:, 0].reshape(HR, SF, 2, 32)
        for h in range(HR): bad += int((z[p.y(half, h) - y0] != P.kv[half, h, pg]).sum())
    return bad


def columns(A, L):
    o = np.zeros((2 * HR + 1, 128), F32)
    o[:2 * HR] = A.reshape(2 * HR, 128)
    o[-1, :16] = L.ravel()
    return o.view(U32)
# words, row of the results
cols, lens = ([p.x_of(j) for j in range(p.N)], np.full(p.N, 16)) if BAND else ([p.root_col(g, s) for g in (0, 1)
    for s in range(HR)] + [XC], np.array([128] * (2 * HR) + [16]))
nw, oyr = (16, 0) if BAND else (128, 1)
def hashed(h, o):
    for k in range(nw):
        m = k < lens
        h = np.where(m, ((h ^ o[:, k].astype(np.uint64)) * np.uint64(16777619)) & np.uint64(0xFFFFFFFF), h)
    return h

def stack():
    """bytes below the top of the memory (48 KB) down to the lowest word of the slices that is not what f_init(2) and
    paint() left there"""
    d = 0
    for half in (0, 1):
        z = get("top", 0, oy + min(p.y(half, 0), p.y(half, HR - 1)), W, HR, 64, np.uint16).reshape(W * HR, 128)
        n = z != 0x5AA5
        d = max(d, int((256 - 2 * n.argmax(1))[n.any(1)].max(initial=0)))
    return d


def paint():
    """the words 0xBF00 .. 0xBF9F of all slices: the program must end below (gen/qsa.py: so many slots that 256 bytes
    are left for the stack)"""
    for half in (0, 1):
        put("top", np.full((HR, W, 80), 0x5AA5, np.uint16), 0, oy + min(p.y(half, 0), p.y(half, HR - 1)), W, HR)


T0S = [int(v) for v in a.t0.split(",")]
assert not a.spoil or a.then, "--spoil is for the conversation of --then"
assert HOST or (T0S == [0] and not a.stack and not a.state and not a.spoil
    and BAND), "the production build has no contents but its own: start at 0, no --stack, --state, --spoil"
if a.expect:
    z = np.load(a.expect, allow_pickle=True)
    m = json.loads(str(z["meta"]))
    assert (m["steps"], m["burst"], m["every"], m["back"], m["seed"], m["limit"], m["plan"],
        m.get("then", 0)) == (a.steps, a.burst, a.every, a.back, a.seed, a.limit,
        p.to_json()["check"] | dict(SF=SF, bud=p.bud), a.then), "the file belongs to another test"
    T0S = m["t0"]
    made = [dict(zip(("lo", "inv", "width"), (F32(v) for v in z[f"{i}/range"])),
        steps=[(z[f"{i}/{j}"], r) for j, r in enumerate(m["told"][i])],
        burst=(z[f"{i}/hash"], z[f"{i}/last"], m["text"][i]),
        last=m["last"][i]) | ({"then": (z[f"{i}/then_hash"], z[f"{i}/then_last"])} if a.then else {})
        for i in range(len(T0S))]
else: made = None
if a.twin:
    out, m = {}, dict(t0=T0S, steps=a.steps, burst=a.burst, every=a.every, back=a.back, seed=a.seed, limit=a.limit,
        then=a.then, plan=p.to_json()["check"] | dict(SF=SF, bud=p.bud), told=[], text=[], last=[])
    for i, t0 in enumerate(T0S):
        o = twin(i, t0)
        out[f"{i}/range"] = np.array([o["lo"], o["inv"], o["width"]], F32)
        m["told"].append([r for _, r in o["steps"]])
        for j, (w, r) in enumerate(o["steps"]):
            out[f"{i}/{j}"] = w
            log(json.dumps(r))
        if a.burst:
            out[f"{i}/hash"], out[f"{i}/last"] = o["burst"][:2]
            m["text"].append(o["burst"][2])
            m["last"].append(o["last"])
            log(o["burst"][2])
        if a.then: out[f"{i}/then_hash"], out[f"{i}/then_last"] = o["then"]
    if a.save: np.savez(a.save, meta=json.dumps(m), **out)
    print("twin only")
    sys.exit(0)
bad, runs, res = 0, 0, []
try:
    if a.stack:
        rt.launch("f_init", np.int16(0), nonblock=False)
        rt.launch("f_init", np.int16(2), nonblock=False)
        for _ in pools(): paint()
    for salt, t0 in enumerate(T0S):
        o = made[salt] if made else twin(salt, t0)
        prepare(salt, t0, o)
        log(f"t0 = {t0}: contents ready")
        for want, info in o["steps"]:
            t = info["t"]
            runs += 1
            pg, u = p.place(t)
            run(1)
            if a.core is not None:
                time.sleep(a.core)
                rt.dump_core("corefile.cs1")
                log("core dumped")
                sys.stdout.flush()
                os._exit(1)
            w = 0
            for _ in pools():
                got = get("vout", 0, oyr, W, 1, nw, U32)[0][cols]
                got[-1, 16:] = 0
                w = w + (got != want).sum(1)
            bad += int(w.sum())
            CUR = 0
            got = get("vout", 0, oyr, W, 1, nw, U32)[0][cols]
            got[-1, 16:] = 0
            if J.get("loop"):
                out = get("stats", 0, oyr, W, 1, 5, U32)[0].astype(np.int64)[cols]
                e = (out[:, 0] - out[:, 3]) & 0xFFFFFFFF
                rec = dict(info, wrong=int(w.sum()), cycles=[int(e.min()), int(e.max())])
                res.append(rec)
                log(json.dumps(rec))
                continue
            # a page with the most blocks (the newest position's page in files of an older twin)
            pg = info.get("fp", pg)
            # times since the launch, in every PE of that page
            col = get("stats", pg, oy + 2, 1, p.H - 2, 28, U32)[:, 0].astype(np.int64)
            col = (col - col[:, 7:8]).tolist()
            row = lambda y: col[y - 2]
            mid = get("stats", XC, oy + S[0], 1, 1, 28, U32)[0, 0].astype(np.int64)
            out = get("stats", 0, oyr, W, 1, 5, U32)[0].astype(np.int64)[cols]
            rec = dict(info, wrong=int(w.sum()))
            if BAND:
                # from a column's first link word to its last result word
                e = (out[:, 0] - out[:, 3]) & 0xFFFFFFFF
                rec["cycles"] = [int(e.min()), int(e.max())]
                z = get("stats", 0, 1, W, 1, 8, U32)[0].astype(np.int64)
                z = z - z[:, 7:]
                tc = [p.tap_col(s) for s in range(HR)]
                y = get("stats", 0, 2, XC, 1, 8, U32)[0].astype(np.int64)
                y = y - y[:, 7:]
                rec["band"] = dict(first_word=int((out[:, 3] - out[:, 2]).max()),
                    index_words=int(np.delete(z[:, 0], XC).max()), index_packet_leaves=int(z[tc, 2].min()),
                    kv_words=int(np.delete(z[:, 1], XC).max()), norm_sums=int(z[XC, 0]), norm_packet=int(z[XC, 1]),
                    l=int(y[:, 0].max()), a=int(y[:, 1].max()), out=int(y[:, 2].max()))
            else:
                end = out[:, 0] - out[:, 2]
                rec["cycles"] = [int(end.min()), int(end.max())]
            rec.update(page=pg, slice=row(p.y(0, HR - 1)), outer=row(p.y(0, 0)), soft=row(S[0]),
                middle=(mid - mid[7]).tolist())
            if w.any():
                g, q = got.view(F32).astype(float), want.view(F32).astype(float)
                log(f"t = {t}: wrong words per column {w.tolist()}, largest difference {np.abs(g - q).max():.3g} of {np.abs(q).max():.3g}")
            res.append(rec)
            log(json.dumps(rec))
        if a.burst:
            h, want, text = o["burst"]
            runs += a.burst
            run(a.burst)
            w = [0, 0]
            for _ in pools():
                got = get("vout", 0, oyr, W, 1, nw, U32)[0][cols]
                got[-1, 16:] = 0
                z = get("stats", 0, oyr, W, 1, 5, U32)[0][cols]
                w = [w[0] + int((got != want).sum()), w[1] + int((z[:, 1] != h).sum())]
            bad += sum(w)
            rec = dict(burst=text, wrong_words_of_the_last_step=w[0], wrong_hashes=w[1], columns=len(cols))
            if BAND:
                e = (z[:, 0].astype(np.int64) - z[:, 4]) & 0xFFFFFFFF
                rec["cycles_per_step"] = int(np.median(e) / a.burst)
            res.append(rec)
            log(json.dumps(rec))
        if a.then:
            if a.spoil:
                for _ in pools(): spoil()
                log("slots spoiled")
                run(1)
                got = get("vout", 0, oyr, W, 1, nw, U32)[0][cols].view(F32)
                log(f"a step with them: {int((~np.isfinite(got)).sum())} of {got.size} results are not finite")
            fs = seeds_of(salt)[1]
            for k in pools():
                VIN[k][[p.x_of(j) for j in range(p.N)] if BAND else [p.tap_col(s) for s in range(HR)] + [XC], 0] = (fs
                    + 12345) & 0xFFFF
            rt.launch("f_init", np.int16(5 if a.no_drop else 1), nonblock=False)
            run(a.then, first=0)
            h, want = o["then"]
            w = [0, 0]
            for _ in pools():
                got = get("vout", 0, oyr, W, 1, nw, U32)[0][cols]
                got[-1, 16:] = 0
                w = [w[0] + int((got != want).sum()), w[1] + int((get("stats", 0, oyr, W, 1, 5, U32)[0][cols][:,
                    1] != h).sum())]
            bad += sum(w)
            runs += a.then
            rec = dict(new_conversation=f"{a.then} steps from position 0" + " in spoiled slots" * a.spoil, wrong_words_of_the_last_step=w[0],
                wrong_hashes=w[1])
            res.append(rec)
            log(json.dumps(rec))
        if a.stack:
            depth = max(stack() for _ in pools())
            log(f"deepest use of the stack so far, of the slices: {depth} bytes")
            res.append(dict(stack=depth))
        if a.state:
            w = sum(state(o["P"], p.place(o["last"])[0]) for _ in pools())
            bad += w
            log(f"storage of page {p.place(o['last'])[0]}: {w} wrong")
    if a.dump:
        rt.dump_core("corefile.cs1")
        log("core dumped")
finally: stop()
(d / "result.json").write_text(json.dumps(dict(exact=not bad, steps=runs, positions=[int(t) for t in T0S], runs=res),
    indent=1) + "\n")
print("EXACT" if not bad else f"{bad} WRONG", runs, "steps")
sys.exit(bad > 0)
