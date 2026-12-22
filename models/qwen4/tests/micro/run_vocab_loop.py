"""The token loop (csl/vocab/driver.csl and its sources of proposals) with a one-PE model
(tests/micro/vocab_loop_pe.csl), against the plain sequence.
    SRC 1, the lookup PEs:      python3 framework/tools/sim.py micro vocab_loop --node NODE --model models/qwen4
    --size 3x4 --seconds 6000 --params NL:4,N:128,GMAX:7,LIMIT:512,STAGE:300,DELAY:2600,MDELAY:0,SRC:1 SRC 2, the
    drafting layer:  python3 framework/tools/sim.py micro vocab_loop --node NODE --model models/qwen4 --size 3x1
    --seconds 6000 --params NL:1,N:64,GMAX:7,LIMIT:400,STAGE:300,DELAY:6000,MDELAY:1500,SRC:2
Every turn: the tokens are those of the plain sequence, the ending, the positions. With SRC 1 also the lookup PEs'
memory. With SRC 2 (docs/design.md section 6): M got a message for every certain position, once, in order, with its
token ([token q, q - 1], from the conversation's start on); at the pace of production M never found the streams it
needed overwritten (without a pace it may: counted); no message was lost; with one proposal at most the chain goes on
from a draft when a certain token comes (two: with room for one the draft is certain before it can be asked about);
some turn ends with questions under way. Turns with and without drafts, drafts wrong where `wrong` says so, a prompt
of one token and one longer than the pipeline, a stop with questions under way and the next turn right behind it,
pace, no valid logit, a full context, a new conversation."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--new", type=int, default=150)
a = ap.parse_args()
P = {k: int(v) for k, v in json.loads((Path(a.dir) / "out/out.json").read_text())["params"].items()}
NL, N, G, LIMIT, SRC = P["NL"], P["N"], P["GMAX"], P["LIMIT"], P.get("SRC", 1)
U32 = np.uint32
rng = np.random.default_rng(2)
table = rng.integers(0, 32, 1024)
r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
kw = dict(streaming=False, order=O.ROW_MAJOR, nonblock=False, data_type=T.MEMCPY_32BIT)
def put(n, v, x, y=0, h=1):
    v = np.ascontiguousarray(v).astype(U32).reshape(-1)
    r.memcpy_h2d(sym(n), v, x, y, 1, h, len(v) // h, **kw)

def get(n, k, x, y=0):
    o = np.zeros(k, U32)
    r.memcpy_d2h(o, sym(n), x, y, 1, 1, k, **kw)
    return o


class Model:
    def __init__(self): self.s = self.p = 0
    def feed(self, x):
        s = (self.s << 2) ^ x
        if self.p % 13 == 5: s ^= self.p >> 2
        self.s = s & 1023
        self.p += 1
        return int(table[self.s])

    def turn(self, prompt, new, stops, nan):
        out = []
        for x in prompt: n = self.feed(x)
        while True:
            out.append(n)
            if self.p - 1 == nan: return out, 4
            if n in stops: return out, 1
            if len(out) >= new: return out, 2
            if self.p >= LIMIT: return out, 3
            n = self.feed(n)


t0 = time.time()
bad = 0
wrong = (np.arange(64) % 7 == 3).astype(U32)                                       # every 7th draft is wrong
put("t", table, 0)
put("mp", [0xFFFFFFFF], 0)
put("wrong", wrong, 0)
if SRC == 1: put("vctl", np.arange(NL) * N, 2, 0, NL)
r.launch("f_init", np.int16(0), nonblock=False)
m, conv, done, mseen, certain = Model(), [], 0, 0, []
R = lambda k: [int(v) for v in rng.integers(0, 32, k)]
if SRC == 1:
    turns = (dict(prompt=R(5), new=40), dict(prompt=R(30), new=a.new, g=G), dict(prompt=R(3), new=40, g=2),
        dict(prompt=R(1), new=60, g=G, gap=700), dict(prompt=R(4), new=10 ** 6, g=G, stop=31),
        dict(prompt=R(2), new=1, g=G), dict(prompt=R(2), new=10 ** 6, g=G),
        dict(fresh=1, prompt=R(40), new=a.new, g=20), dict(prompt=R(6), new=50, g=G, nan=20))
else:
    P_ = P["STAGE"] + 100  # the pace of production: the slowest stage's time (docs/vocab.md section 5)
    turns = (dict(prompt=R(1), new=30), dict(prompt=R(1), new=30, g=G), dict(prompt=R(60), new=40, g=G, gap=P_),
        dict(prompt=R(60), new=20, g=G, flood=1), dict(prompt=R(3), new=10 ** 6, g=G, stop=31, slow=1),
        dict(prompt=R(2), new=25, g=G), dict(prompt=R(4), new=40, g=2, gap=P_), dict(prompt=R(4), new=40, g=3, gap=700),
        dict(prompt=R(2), new=1, g=G), dict(fresh=1, prompt=R(8), new=60, g=G), dict(prompt=R(6), new=50, g=G, nan=20),
        dict(fresh=1, prompt=R(3), new=10 ** 6, g=G))
under_way, flooded, ended_with, over, went_on, chained = [], [], [], 0, 0, 0
for c in turns:
    if c.get("fresh"):
        r.launch("f_init", np.int16(1), nonblock=False)
        m, conv, certain = Model(), [], []
    nan = m.p + len(c["prompt"]) - 1 + c["nan"] if "nan" in c else -1
    put("mp", [nan & 0xFFFFFFFF], 0)
    base, stops = m.p, (c["stop"],) if "stop" in c else ()
    want, why = m.turn(c["prompt"], c["new"], stops, nan)
    conv = conv[:base] + c["prompt"] + want
    # slow: M answers later than the results come, so questions are under way when the turn ends
    if SRC == 2: put("mdelay", [P["MDELAY"] if not c.get("slow") else 3 * P["DELAY"]], 0)
    put("vprompt", c["prompt"], 1)
    put("vctl", [len(c["prompt"]), c["new"], *(stops or (0xFFFFFFFF,)), 0xFFFFFFFF, 0xFFFFFFFF, c.get("g", 0),
        c.get("gap", 0), 0], 1)
    r.launch("f_run", nonblock=False)
    while not get("vcnt", 16, 1)[2]:
        time.sleep(.3)
        if time.time() - t0 > 6000:
            print("no end", get("vcnt", 16, 1).tolist(), get("seen", 6, 0).tolist(), flush=True)
            import os
            os._exit(1)
    k = get("vcnt", 16, 1).astype(np.int64)
    got = get("vlog", 2 * k[1], 1).reshape(-1, 2)
    seen = get("seen", 6, 0)
    n = min(m.p, NL * N)
    m_ = len(want) - (why == 4)
    ok = dict(tokens=got[:m_, 0].tolist() == want[:m_] and len(got) == len(want), end=k[8] == why and k[6] == base
        and k[7] == m.p, results=k[0] == len(c["prompt"]) + len(want) - 1, fed=seen[0] - done == m.p - base + k[9],
        depth=seen[1] < 64 and seen[2] < G)
    if SRC == 1:
        look = np.concatenate([get("vlook", N + 3, 2, y)[2:-1] for y in range(NL)])[:n].tolist()
        ok["lookup"] = look[:n - (why == 4)] == conv[:n - (why == 4)]
    else:
        new_msgs = int(seen[3]) - mseen
        assert new_msgs <= 1024, "the test reads the ring of M's messages too seldom"
        ml = get("mlog", 2048, 0).reshape(-1, 2)
        idx = [(mseen + i) % 1024 for i in range(new_msgs)]
        mseen = int(seen[3])
        msgs = [(int(ml[i, 0]), int(ml[i, 1])) for i in idx]
        certain += [(x, t & 0xFFFFF) for x, t in msgs if not t & 0x40000000]
        chain = [(x, t) for x, t in msgs if t & 0x40000000]
        last = m.p - 1 if why != 4 else m.p - 1  # the last token of the turn is told with the next turn's first one
        ok["M told every certain position once, in order"] = certain == [(conv[q], q - 1)
            for q in range(1, len(certain) + 1)] and len(certain) == last
        lost_streams = int(seen[4]) - over
        over = int(seen[4])
        # no pace: tokens wait in front of the first stage, M's messages behind them (reported, see docs/vocab.md)
        if c.get("flood"): flooded.append(lost_streams)
        else: ok["M had its streams"] = lost_streams == 0
        went_on += int(k[14]) - chained
        chained = int(k[14])
        # (room for two: it fills before the first result comes)
        if c.get("g") == 2: ok["a chain went on from a draft when a certain token came"] = went_on > 0
        ended_with.append(int(k[15]))
        ok["no message lost"] = k[13] == 0
        under_way.append(int(k[10] - k[11]))
    good = all(ok.values())
    bad += not good
    done = int(seen[0])
    dt = np.diff(got[:, 1].astype(np.int64))
    msg = f"; questions {k[10]}, answers {k[11]} ({k[12]} for an old end), went on over a certain token {k[14]}, under way when the turn ended {k[15]}, chain messages {len(chain)}, streams M found overwritten {lost_streams}" if SRC == 2 else ""
    print(f"[{time.time() - t0:5.0f} s] {'ok   ' if good else 'WRONG'} positions {base} .. {m.p - 1}, prompt {len(c['prompt'])}, {len(want)} tokens, why {k[8]}, proposals at most {c.get('g', 0)}: fed {k[4]}, right {k[5]}, taken back {k[9]}; "
        f"most under way {seen[1]}, largest step back {seen[2]}, cycles per token {dt.mean() if len(dt) else 0:.0f}{msg}",
        flush=True)
    if not good:
        print({k_: v for k_, v in ok.items() if not v}, want, got[:, 0].tolist(), k.tolist(), why, m.p,
            (certain[-5:], [(conv[q], q - 1) for q in range(max(1, len(certain) - 4), len(certain) + 1)]) if SRC == 2
            else "")
if SRC == 2 and not any(ended_with):
    print("no turn ended with questions to M under way")
    bad += 1
r.stop()
print("ALL EQUAL" if not bad else f"{bad} WRONG", json.dumps(dict(src=SRC,
    questions_under_way_when_turns_ended=ended_with, streams_overwritten_without_pace=flooded) if SRC == 2
    else dict(src=SRC)))
