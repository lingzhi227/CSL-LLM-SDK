"""The drafter alone (gen/draft.py Alone) as its tests drive it, simulator or CS-3: packets into the feeders, commands, comparison with the twin's record, time stamps. Used by test_draft.py and run_draft.py."""
import numpy as np

from models.muse.host.draft import DraftOnDevice

F32, F16, U32 = np.float32, np.float16, np.uint32
PHASES = ("command", "sources", "features", "attention", "o", "mlp", "down", "vocabulary")


def differ(u, v): return int((np.ascontiguousarray(u).astype(F32).view(U32) != np.ascontiguousarray(v).astype(F32).view(U32)).sum())


def record(s, rec) -> dict:
    """what the device's debug arrays are compared with, of an Engine.rec"""
    out = dict(features=rec["x", 0])
    for l in range(s.NL):
        for k, n in enumerate("am"):
            if ("h", l, k) in rec: out[f"h{l}{n}"] = rec["h", l, k]
        out[f"qkv{l}"] = rec["qkv", l]
        if ("mlp", l) in rec: out[f"mlp{l}"] = rec["mlp", l]
    return out


class Drive:
    def __init__(self, dev, plan, top):
        self.dev, self.p, self.top, self.s = dev, plan, top, plan.s
        self.on = DraftOnDevice(dev, plan, top.at)
        self.fed = 0

    def lanes(self, new, h, rows=None):
        """the lanes' packets of the tokens `new` into the feeders of `rows` (default: all)"""
        s, p, top = self.s, self.p, self.top
        rows = range(s.rows) if rows is None else rows
        lane = np.zeros((top.H - 1, 1 + 16 * len(new)), U32)
        lane[[p.row_y[R] for R in rows], 0] = len(new)
        for R in rows: lane[p.row_y[R], 1:] = h[new, s.sources_of(R)[-1], 32 * (R % s.H):32 * (R % s.H) + 32].reshape(-1).view(U32)
        self.dev.put("pk", lane, 0, 1, 1, top.H - 1)

    def feed(self, upto, E, h, rows=None):
        """the packets of the tokens .. upto - 1 (E [tokens, D], h [tokens, sources, D] f16) into the feeders, as many per launch as they hold; the last launch comes with the pass's command"""
        top = self.top
        while self.fed < upto:
            new = list(range(self.fed, min(self.fed + top.tokens, upto)))
            self.lanes(new, h, rows)
            self.dev.put("pk", np.r_[U32(2 * len(new)), np.stack([E[new], h[new, 0]], 1).reshape(-1).view(U32)], 1, 0, 1, 1)
            self.fed = new[-1] + 1
            if self.fed < upto: self.dev.launch("f_run")

    def send(self, C, P, P0, wait=True):
        """a command; a token's number is its position. wait: the launch ends with the answer"""
        self.dev.put("cmds", np.array([C | P << 4, P0, (P0 - C & 0xFFFF) | (P0 & 0xFFFF) << 16, not wait], U32), self.top.W - 1, self.p.YM + 1, 1, 1)
        self.dev.launch("f_run")

    def answers(self): return int(self.dev.get("out", self.top.W - 1, self.p.YM + 1, 1, 1, 7, U32)[0, 0, 6])

    def command(self, C, P, P0):
        """a pass. Returns the drafts and the centre PE's time stamps since the command (None for P = 0)"""
        self.send(C, P, P0)
        return self.result(P) if P else (None, None)

    def result(self, P):
        top = self.top
        got = self.dev.get("out", top.W - 1, self.p.YM + 1, 1, 1, 6, U32)[0, 0]
        n = 2 * self.s.NL + 4
        st = self.dev.get("stats", *top.at.xy(self.s.XR, self.p.YM), 1, 1, n, U32)[0, 0].astype(np.int64)
        return got[:P - 1].astype(int), ((st - st[0]) & 0xFFFFFFFF).tolist()

    @staticmethod
    def steps(t):
        """total; features; the first layer's x; every sub-block; vocabulary"""
        d = np.diff(t).tolist()
        return dict(total=t[-1], features=d[0], first_x=d[1], attention=d[2:-1:2], mlp=d[3:-1:2], vocabulary=d[-1])

    def compare(self, C, P, want) -> dict:
        """mismatching values of the debug arrays of the pass that has just ended (P > 0) against record()"""
        s, PM = self.s, self.s.PM
        N, bad = 64 * PM, {}
        m = self.on.get_mid("dbg", 2 * s.NL * N + 66 * PM)
        for l in range(s.NL):
            for k, n in enumerate("am"): bad[f"h{l}{n}"] = differ(m[:, (2 * l + k) * N:(2 * l + k + 1) * N].reshape(s.W, PM, 64)[:, :P], want[f"h{l}{n}"])
        f = m[:, 2 * s.NL * N:2 * s.NL * N + 33 * PM].copy().view(F16).reshape(s.W, PM, 66)
        bad["features"] = differ(f[:, :C, :64], want["features"])
        r = self.on.get_rows("dbg", s.XR, 96 * PM * s.NL).reshape(s.rows, s.NL, 96 * PM)
        act = [R for R in range(s.rows) if s.head(R)]
        for l in range(s.NL):
            bad[f"qkv{l}"] = differ(r[act, l, :24 * (C + P)].reshape(-1, C + P, 24), want[f"qkv{l}"])
            bad[f"mlp{l}"] = differ(r[:, l, 48 * PM:48 * (PM + P)].reshape(-1, P, 48), want[f"mlp{l}"])
        return bad

    def where(self):
        """For a pass that does not end (debug builds): which time stamps every PE has reached, last first"""
        s, on, log = self.s, self.on, {}
        n = 2 * s.NL + 4
        log["centre"] = self.dev.get("stats", *self.top.at.xy(s.XR, self.p.YM), 1, 1, n, U32)[0, 0].tolist()
        log["mid PEs"] = on.get_mid("stats", 3 * (2 * s.NL + 2), U32).tolist()
        log["row PEs"] = on.get_rows("stats", s.XR, 16, U32).tolist()
        for y, rs in on.rows:
            for x, j, w in on.cols: log[f"cells of rows {rs[0]} .. {rs[-1]}, columns {j} .. {j + w - 1}"] = self.dev.get("stats", *self.top.at.xy(x, y), w, len(rs), 24, U32).tolist()
        return log

    def profile(self) -> dict:
        """where the time of the last pass went: its last layer, [least, median, most] over PEs (cells: the first rectangle of them), cycles"""
        s, on = self.s, self.on
        q = lambda a: np.percentile((a + 2 ** 31) % 2 ** 32 - 2 ** 31, (0, 50, 100)).astype(int).tolist()
        (y, rs), (x, _, w) = on.rows[0], on.cols[0]
        c = self.dev.get("stats", *self.top.at.xy(x, y), w, len(rs), 24, U32).astype(np.int64).reshape(len(rs), w, 8, 3)
        out = {}
        for name, has in (("cells with attention", True), ("cells without", False)):
            k = [i for i, R in enumerate(rs) if (s.head(R) is not None) == has]
            if k: out[name] = {ph: dict(wait_for_tile=q(c[k, :, i, 1] - c[k, :, i, 0]), products=q(c[k, :, i, 2] - c[k, :, i, 1])) for i, ph in enumerate(PHASES) if ph not in ("command", "features") and (has or ph != "o")}
        r = on.get_rows("stats", s.XR, 16, U32).astype(np.int64).reshape(s.rows, 4, 4)
        A = [R for R in range(s.rows) if s.head(R)]
        out["row PEs"] = dict(features=q(r[:, 0, 1] - r[:, 0, 0]), attention_packet=q(r[A, 1, 1] - r[A, 1, 0]), attention_PEs=q(r[A, 1, 2] - r[A, 1, 1]), answer=q(r[A, 1, 3] - r[A, 1, 2]), mlp=q(r[:, 2, 1] - r[:, 2, 0]),
                              vocabulary_part=q(r[:, 3, 1] - r[:, 3, 0]))
        m = on.get_mid("stats", 3 * (2 * s.NL + 2), U32).astype(np.int64).reshape(s.W, -1, 3)
        out["mid PEs"] = dict(sums_to_packet=q(m[:, 2:, 1] - m[:, 2:, 0]), packet_to_squares=q(m[:, 2:, 2] - m[:, 2:, 1]), packet_to_sums=q(m[:, 3:, 0] - m[:, 2:-1, 1]))
        return out
