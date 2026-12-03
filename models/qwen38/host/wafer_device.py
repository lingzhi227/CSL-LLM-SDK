"""The wafer as a host/loop.py device: NR regions of one program (gen/wafer.py), 16 layers each,
in one of the program's two run-control modes (plan.json wafer.handoff):

  host-mediated (test configuration v0, docs/host.md): the host moves h between the regions
    forward(h_bits, position):  for r in 0..NR-1:   region_pass(r, h)
        memcpy_h2d  h -> region r's heads (16 values each, as f32 words)
        launch      f_run            (csl/lib/runctl.csl: launch k belongs to region k mod NR)
        memcpy_d2h  h <- region r's heads (the region's final h; waits for the region's pass)
  on-fabric hand-off (gen/wafer.py --handoff, docs/region-handoff.md): the heads hand h on themselves
    forward(h_bits, position):  wafer_pass(h)
        memcpy_h2d  h -> region 0's heads
        launch      f_run            (every PE's: one pass through all regions)
        memcpy_d2h  h <- the last region's heads (waits for the last region's pass)
    arm() first uploads the heads' hand-off counts (the heads' symbol "weights", 16-bit;
    csl/lib/handoff.csl).
  with the vocabulary head (gen/wafer.py --handoff --head, docs/lmhead.md §7): the last region hands h
    to the head, which makes the token
    step(h_bits, position):  wafer_pass(h, read_h=False)
        memcpy_h2d  h -> region 0's heads
        launch      f_run            (one pass through all regions and the head)
        memcpy_d2h  1 word <- the head's corner (the token; waits for the head's pass)
    upload_head() loads the head's weights, norm gain and hand-off counts (host/lmhead_uploads.py).
  the MTP draft layer (gen/wafer.py --mtp, docs/integrated-build.md §4.4): upload_mtp() loads its region at its
    origin (host/mtp_uploads.region_uploads), upload_head(norm2_bits = mtp.norm) the head's second gain, and arm()
    its heads' y counts (plan.json wafer.handoff.mtp.counts, "weights"[0]); the drafts then come from it.
  the closed token loop (gen/wafer.py --embed, docs/lmhead.md §7): the embedding table on the wafer feeds
    region 0 and the head's corner sends every next input token to it, so the host only launches
    generate_closed(prompt, max_new, eos):
        memcpy_h2d  [n_prompt, n_pass, prompt ids] -> the head's corner (once per conversation)
        launch      f_run, n_pass times   (the passes run on their own; a launch only paces the fence)
        memcpy_d2h  the corner's token log (one [token, TSC] per pass)
    upload_embed() loads the packed table (host/embed_pack.table_blocks).

Positions must come in order 0, 1, 2, .. (the band and cache PEs keep the conversation's state
and advance their own position counter per pass). Uploads are given per region as Upload
rectangles in region coordinates, so the same lists serve tests and the real-weight loader.
A program with memcpy-free cells (gen/mlp.py --mcfree) loads the cells' words through their column
heads: streaming H2D uploads (Upload.color = the load color; host/region_uploads.cell_streams), timed per
region in `loads`.

Runs wherever the SDK runtime runs (the ALCF user node for CS-3, cs_python for the simulator).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from host.closed_loop import ClosedLoop, cycles_by_position  # noqa: F401  (re-exported)


@dataclass
class Upload:
    """One memcpy_h2d of a region: `data` (h, w, n) to symbol `sym` at region (x0, y0). With `color`, a
    streaming H2D of 32-bit words on that color instead (sym unused); `data` may then be a function
    that returns the array, built when it is sent (the cells' load: its chunks are transposed copies)."""
    sym: str
    data: Union[np.ndarray, Callable[[], np.ndarray]]
    x0: int
    y0: int
    w: int
    h: int
    n: int
    bits: int = 32
    color: Optional[int] = None


@dataclass
class HeadRow:
    """Where a region keeps h: head runs (first x, count, first block) on row YH; 16 values each."""
    YH: int
    x_runs: Sequence[Tuple[int, int, int]]
    per_head: int = 16


class WaferDevice(ClosedLoop):
    def __init__(self, runtime, dtypes, order, origins: Sequence[Tuple[int, int]], heads: HeadRow, log=None,
                 handoff: Optional[dict] = None, head: Optional[dict] = None, embed: Optional[dict] = None,
                 mtp: Optional[dict] = None):
        """handoff: plan.json wafer.handoff (gen/handoff.plan_json) for an on-fabric hand-off
        program, None for a host-mediated one. head: plan.json wafer.head (gen/wafer.py --head). mtp: plan.json
        wafer.mtp (gen/wafer.py --mtp: origin, build)."""
        self.rt, self.DT, self.ORD = runtime, dtypes, order
        self.origins, self.heads = list(origins), heads
        self.handoff = handoff or None
        self.head = head or None
        self.embed = embed or None
        self.mtp = mtp or None
        if self.mtp:                                    # the MTP region's plan (its build dir, relative to the repo)
            import json
            from pathlib import Path

            from gen.mtp import plan_from_json
            root = Path(__file__).resolve().parents[1]
            self.mtp_plan = plan_from_json(json.loads((root / self.mtp["build"] / "plan.json").read_text()))
            self.mtp_origin = tuple(self.mtp["origin"])
        if self.head:
            from gen.lmhead import geometry_of
            self.head_g = geometry_of(self.head["spec"])
            self.head_origin = tuple(self.head["origin"])
        self.log = log or (lambda m: None)
        self.next_position = 0
        self.used = False
        self.turn = 0                                   # closed loop: turns run (csl/lmhead/corner.csl)
        self.kv_capacity: Optional[int] = None          # positions the regions' KV cache holds (open_wafer)
        self.ring_override: Optional[Tuple[int, int]] = None   # tests: smaller run-time rings (loop_sizes)
        self.window_override: Optional[int] = None      # region pipelining: the run-time window (loop_window)
        self.region_L = 0                               # blocks per region (open_wafer; stall_report)
        self.loads = {}              # region -> (seconds, bytes) of its streaming (cell) uploads
        self.upload_s = {}           # region (or "head") -> seconds of its whole upload (open_wafer)
        self.plans: list = []        # per region its plan (open_wafer): what a new conversation resets

    # ---------------------------------------------------------------- memcpy helpers
    def h2d(self, sym, data, x0, y0, w, h, n, bits=32):
        arr = np.ascontiguousarray(data)
        if arr.dtype == np.float32:
            arr = arr.view(np.uint32)
        self.rt.memcpy_h2d(self.rt.get_id(sym), arr.astype(np.uint32).reshape(-1), x0, y0, w, h, n,
                           streaming=False, order=self.ORD.ROW_MAJOR, nonblock=False,
                           data_type=self.DT.MEMCPY_32BIT if bits == 32 else self.DT.MEMCPY_16BIT)

    def h2d_stream(self, color, data, x0, y0, w, h, n):
        """Streaming H2D of 32-bit words on `color` (each PE of the ROI gets its n words, row-major)."""
        arr = np.ascontiguousarray(data).reshape(-1)
        assert arr.dtype == np.uint32 and arr.size == w * h * n, (arr.dtype, arr.size, w, h, n)
        self.rt.memcpy_h2d(color, arr, x0, y0, w, h, n, streaming=True, order=self.ORD.ROW_MAJOR,
                           nonblock=False, data_type=self.DT.MEMCPY_32BIT)

    def d2h(self, sym, x0, y0, w, h, n, bits=32):
        buf = np.zeros(w * h * n, np.uint32)
        self.rt.memcpy_d2h(buf, self.rt.get_id(sym), x0, y0, w, h, n, streaming=False,
                           order=self.ORD.ROW_MAJOR, nonblock=False,
                           data_type=self.DT.MEMCPY_32BIT if bits == 32 else self.DT.MEMCPY_16BIT)
        return buf.reshape(h, w, n) if bits == 32 else (buf & 0xFFFF).reshape(h, w, n)

    # ---------------------------------------------------------------- setup
    def upload(self, region: int, uploads: List[Upload]):
        ox, oy = self.origins[region]
        t_load, b_load, n_load = 0.0, 0, 0
        for u in uploads:
            data = u.data() if callable(u.data) else u.data
            if u.color is None:
                self.h2d(u.sym, data, ox + u.x0, oy + u.y0, u.w, u.h, u.n, u.bits)
                continue
            t = time.monotonic()
            self.h2d_stream(u.color, data, ox + u.x0, oy + u.y0, u.w, u.h, u.n)
            t_load += time.monotonic() - t
            b_load += data.nbytes
            n_load += 1
            if n_load % 64 == 0:
                self.log(f"region {region}: {n_load} cell-load calls, {b_load / 1e9:.3f} GB in {t_load:.1f} s")
        if b_load:
            self.loads[region] = (t_load, b_load)
            self.log(f"region {region}: cells loaded through the heads, {b_load / 1e9:.3f} GB in {t_load:.1f} s "
                     f"({b_load / max(t_load, 1e-9) / 1e6:.1f} MB/s)")

    def upload_at(self, origin: Tuple[int, int], uploads: List[Upload]):
        ox, oy = origin
        for u in uploads:
            self.h2d(u.sym, u.data, ox + u.x0, oy + u.y0, u.w, u.h, u.n, u.bits)

    def upload_mtp(self, tensors):
        """The MTP region (gen/wafer.py --mtp) at its origin: the cells' weights through its loaders, the heads' and
        row ends' constants, the pools' page words (host/mtp_uploads.region_uploads; tensors: the mtp.* tensors
        under ref/mtp_engine's short names)."""
        from host import mtp_uploads as MU
        from ref.mtp_engine import rotary_inv_freq
        (mx, my), t0 = self.mtp_origin, time.monotonic()
        for u in MU.region_uploads(self.mtp_plan, tensors, rotary_inv_freq()):
            if u.color is None:
                self.h2d(u.sym, u.data, mx + u.x0, my + u.y0, u.w, u.h, u.n, u.bits)
            else:
                self.h2d_stream(u.color, u.data, mx + u.x0, my + u.y0, u.w, u.h, u.n)
        self.log(f"MTP region uploaded at ({mx}, {my}) in {time.monotonic() - t0:.1f} s")

    def upload_head(self, table_bits, norm_bits, chunk: Optional[int] = 32, norm2_bits=None):
        """The vocabulary head's cell tiles (from lm_head bf16 bits, `chunk` row ends per transfer; None:
        whole quadrants), its heads' norm gain with their hand-off counts, its row ends' first indices.
        norm2_bits: the MTP's final norm (mtp.norm), the second gain of a two-source head (gen/wafer.py --mtp),
        whose y-lane and g-chain counts come from the plan too."""
        from gen.weights import lmhead_tiles
        from host import lmhead_uploads as U
        g = self.head_g
        for i, u in enumerate(U.cell_uploads(g, lambda r0, r1: lmhead_tiles(g, table_bits, r0, r1), chunk)):
            self.upload_at(self.head_origin, [u])
            if i % 16 == 15:
                self.log(f"head weights: {i + 1} transfers")
        hh = self.handoff["head"]
        assert (norm2_bits is not None) == ("counts2" in hh), "a two-source head (--mtp) takes the MTP's norm gain"
        self.upload_at(self.head_origin, U.small_uploads(g, norm_bits, hh["counts"], norm2_bits,
                                                         counts2=hh.get("counts2"), gcounts=hh.get("gcounts")))

    # ---------------------------------------------------------------- the closed token loop
    def upload_embed(self, table_bits):
        """The embedding table's packed rows (host/embed_pack.table_blocks), one table row per transfer."""
        from host import embed_pack as EP
        sp, (ex, ey) = self.embed["spec"], self.embed["origin"]
        g = sp["geometry"]
        for y, blk in EP.table_blocks(sp, table_bits, self.log):
            self.h2d("etab", blk[None], ex, ey + y - 1, g["XT"], 1, g["NTAB"])

    def corner(self) -> Tuple[int, int]:
        ox, oy = self.head_origin
        return ox + self.head_g.XR, oy + self.head_g.YH

    @property
    def can_reset(self) -> bool:
        """A new conversation without reloading (reset_conversation): every region's attention takes its
        positions from the position tag (gen/ptag.py) or it has none. Without the tag the attention PEs latch
        their position at f_init."""
        return bool(self.plans) and all(p.attn is None or getattr(p, "ptag", None) is not None for p in self.plans)

    def reset_conversation(self, arrays=None):
        """An empty conversation on the loaded program, between turns (no pass in flight: the closed loop's
        turns drain first): every region's GDN state zeroed and, with the tag, its source's next position 0
        (host/region_uploads.conversation_reset_uploads); the next turn starts with a new turn id anyway.
        arrays (tests): the state the load had (one dict for every region, or a list per region)."""
        import time
        from host.region_uploads import conversation_reset_uploads
        assert self.can_reset, "this program latches positions at f_init: a new conversation needs a reload"
        t = time.monotonic()
        for r, p in enumerate(self.plans):
            a = arrays[r] if isinstance(arrays, (list, tuple)) else arrays
            self.upload(r, conversation_reset_uploads(p, a))
        self.next_position = 0
        self.log(f"new conversation: {len(self.plans)} regions reset in {time.monotonic() - t:.2f} s")

    def stall_report(self) -> dict:
        """Where a stalled pass is (32-bit TSCs, every PE's own clock, so compare within a part): per region its
        heads' last 'h in' (pass start of a receiving head), last block end and last send start
        (csl/mlp/head.csl ST_HO), each as [min, max] over the heads; the corner's records (token, M*, r, the
        phases' TSCs); the last logged token's TSC."""
        out = {}
        try:
            L = self.region_L
            hr, ST = self.heads, 8 + L
            nst = ST + 5 + int(bool(getattr(self, "stress", False)))   # stress builds: + the passes started (DBG)
            for r, (ox, oy) in enumerate(self.origins):
                st = np.concatenate([self.d2h("stats", ox + x0, oy + hr.YH, nx, 1, nst)[0] for x0, nx, _ in hr.x_runs])
                st = st.astype(np.int64)
                out[f"region {r}"] = {k: [int(st[:, i].min()), int(st[:, i].max())] for k, i in
                                      (("h_in", ST + 2), ("last_block_end", 8 + L - 1), ("send_start", ST + 3),
                                       ("send_done", ST + 4), ("stats0", 0)) + ((("passes", ST + 5),) if nst > ST + 5 else ())}
                start = int(st[:, 0].max())          # this pass's start (heads' own clocks; stamps wrap at 2^32)
                ends = [int(((st[:, 8 + b] - st[:, 0]) % (1 << 32) < (1 << 31)).sum()) for b in range(L)]
                kinds = getattr(self, "region_kinds", "") or "?" * L
                out[f"region {r}"]["blocks_done_by_heads"] = "".join(
                    f"{kinds[b]}{n}," for b, n in enumerate(ends))   # heads whose block b ended after their start
                del start
            cx, cy = self.corner()
            out["corner_rec"] = [int(v) for v in self.d2h("rec", cx, cy, 1, 1, 6)[0, 0]]
            log = self.d2h("lrec", cx, cy, 1, 1, 1 + 2 * self.loop_sizes()[1])[0, 0]
            made, M = int(log[0]), self.loop_sizes()[1]
            if made:
                out["last_token"] = [int(log[1 + 2 * ((made - 1) % M)]), int(log[2 + 2 * ((made - 1) % M)])]
        except Exception as e:                      # a report, never a second failure
            out["error"] = f"{type(e).__name__}: {e}"
        return out

    def token(self) -> int:
        """The last pass's token: the head corner's rec[0] (1 word)."""
        from host import lmhead_uploads as U
        ox, oy = self.head_origin
        return U.token(self.head_g, lambda sym, x0, y0, w, h, n: self.d2h(sym, ox + x0, oy + y0, w, h, n))

    def head_logits(self) -> np.ndarray:
        """The last pass's bf16 logits (V,) from the head's row ends (tests; ~V words)."""
        from host import lmhead_uploads as U
        g, (ox, oy) = self.head_g, self.head_origin
        lr = U.read_rowends(g, lambda sym, x0, y0, w, h, n: self.d2h(sym, ox + x0, oy + y0, w, h, n), "lrec", g.M)
        return lr.reshape(-1)[:g.V].view(np.float32)

    def arm(self):
        """f_init on every PE (arms the first pass), then a host barrier is the caller's choice.
        Hand-off programs: the heads' counts go first (f_init arms the receives with them)."""
        if self.handoff:
            hr = self.heads
            e_cnt = (self.handoff.get("mtp") or {}).get("e_counts")   # --mtp: region 0's e chain (head.csl E_CNT)
            for r, (ox, oy) in enumerate(self.origins):
                cnt = np.asarray(self.handoff["counts"][r], np.uint32).reshape(-1, 2)
                if r == 0 and e_cnt:                  # [s, r, (stress: 3 debug words), e]
                    e_at = 5 if getattr(self, "stress", False) else 2
                    words = np.zeros((len(cnt), e_at + 1), np.uint32)
                    words[:, :2], words[:, e_at] = cnt, np.asarray(e_cnt, np.uint32)
                    cnt = words
                for x0, nx, j0 in hr.x_runs:
                    self.h2d("weights", cnt[j0:j0 + nx], ox + x0, oy + hr.YH, nx, 1, cnt.shape[1], bits=16)
            if self.mtp:                              # the MTP heads x = 1 .. W: [y words forwarded, 0]
                p, (mx, my) = self.mtp_plan, self.mtp_origin
                ycnt = np.zeros((p.W, 2), np.uint32)
                ycnt[:, 0] = np.asarray(self.handoff["mtp"]["counts"], np.uint32)
                self.h2d("weights", ycnt[None], mx + 1, my, p.W, 1, 2, bits=16)
        self.rt.launch("f_init", nonblock=False)

    # ---------------------------------------------------------------- the device contract
    @property
    def emits_tokens(self) -> bool:
        """The head is on the wafer: host/loop.py calls step() and skips the host head."""
        return bool(self.head)

    def reset(self):
        # v0: one conversation per program load (the uploaded state is the empty conversation)
        assert not self.used, "v0 wafer device: reload the program for a new conversation"
        self.next_position = 0

    def region_pass(self, region: int, h: np.ndarray, P: int = 1) -> np.ndarray:
        """One pass of one region: h (f32, bf16 values) in, the region's final h (f32) out. P positions per pass
        (P-groups): h and the result are (P, hidden), position-major; a head holds its P x 16 values in order."""
        ox, oy = self.origins[region]
        hr, k = self.heads, self.heads.per_head
        hh = np.asarray(h, np.float32).reshape(P, -1, k).transpose(1, 0, 2).reshape(-1, P * k)
        for x0, nx, j0 in hr.x_runs:
            self.h2d("x", hh[j0:j0 + nx], ox + x0, oy + hr.YH, nx, 1, P * k)
        self.rt.launch("f_run", nonblock=False)
        out = np.concatenate([self.d2h("y", ox + x0, oy + hr.YH, nx, 1, P * k)[0] for x0, nx, _ in hr.x_runs])
        return out.reshape(-1, P, k).transpose(1, 0, 2).reshape(-1).view(np.float32)

    def heads_y(self, region: int) -> np.ndarray:
        """A region's final h of the last pass (f32), from its heads' y."""
        ox, oy = self.origins[region]
        hr, k = self.heads, self.heads.per_head
        out = [self.d2h("y", ox + x0, oy + hr.YH, nx, 1, k)[0] for x0, nx, _ in hr.x_runs]
        return np.concatenate(out).reshape(-1).view(np.float32)

    def wafer_pass(self, h: np.ndarray, read_h: bool = True) -> Optional[np.ndarray]:
        """One pass through all regions (hand-off program): h (f32, bf16 values) into region 0,
        the last region's final h (f32) out (read_h; with a head the token is the pass's result)."""
        assert self.handoff, "wafer_pass needs a gen/wafer.py --handoff program"
        ox, oy = self.origins[0]
        hr, k = self.heads, self.heads.per_head
        hh = np.asarray(h, np.float32).reshape(-1, k)
        for x0, nx, j0 in hr.x_runs:
            self.h2d("x", hh[j0:j0 + nx], ox + x0, oy + hr.YH, nx, 1, k)
        self.rt.launch("f_run", nonblock=False)
        return self.heads_y(len(self.origins) - 1) if read_h else None

    def step(self, h_bits, position: int) -> int:
        """One position through the regions and the head: embedding row (bf16 bits) in, token out."""
        assert self.head, "step needs a gen/wafer.py --head program"
        assert position == self.next_position, f"positions in order: got {position}, expected {self.next_position}"
        self.used = True
        self.wafer_pass((np.asarray(h_bits, np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32),
                        read_h=False)
        self.next_position += 1
        return self.token()

    def pass_cycles(self, L: int) -> dict:
        """Cycles of the last pass from the heads' TSCs (hand-off programs; L = blocks per region, the
        region heads' stats are [8 + L + 5]: csl/mlp/head.csl ST_HO). Same-PE: region passes, the head's
        lane-entry streams. Cross-PE (biased by the launch's arrival skew, docs/region-handoff.md
        §Measurements): hand-off sync tails (last sink in - last source send start), the head's pass
        (first head start -> token at the corner) and the whole pass (region 0's f_run -> token)."""
        assert self.handoff
        hr, ST = self.heads, 8 + L
        hs = []
        for ox, oy in self.origins:
            hs.append(np.concatenate([self.d2h("stats", ox + x0, oy + hr.YH, nx, 1, ST + 5)[0] for x0, nx, _ in hr.x_runs])
                      .astype(np.int64))
        med = lambda v: float(np.median(v))                           # noqa: E731
        out = dict(region_pass=[med(hs[0][:, ST + 3] - hs[0][:, ST])] +
                   [med(s[:, ST + 3] - s[:, ST + 2]) for s in hs[1:]], handoffs=[])
        for h in self.handoff["handoffs"]:
            if h["dst"] == "head" or h["src"] == "embed":   # below; the table keeps no TSC
                continue
            src, dst = hs[h["src"]], hs[h["dst"]]
            out["handoffs"].append(dict(src=h["src"], dst=h["dst"], sync_tail=int(dst[:, ST + 2].max() - src[:, ST + 3].max())))
        if self.head:
            from host import lmhead_uploads as U
            from gen.lmhead import N_FTS, N_KTS
            g, (ox, oy) = self.head_g, self.head_origin
            hd = lambda sym, x0, y0, w, h_, n: self.d2h(sym, ox + x0, oy + y0, w, h_, n)   # noqa: E731
            fts = U.read_heads(g, hd, "rec", N_FTS).astype(np.int64)        # run start first factor send
            kts = hd("rec", g.XR, g.YH, 1, 1, N_KTS)[0, 0].astype(np.int64)  # token M* r norm p1 p2
            ent = self.handoff["head"]["entries"]
            out["handoffs"].append(dict(src=len(self.origins) - 1, dst="head",
                                        sync_tail=int(fts[:, 1].max() - hs[-1][:, ST + 3].max())))
            out.update(head_entry_stream=[int(fts[c, 1] - fts[c, 2]) for c in ent],
                       head_norm_at_heads=med(fts[:, 4] - fts[:, 1]),
                       head_pass=int(kts[5] - fts[:, 1].min()), head_argmax_phase2=int(kts[5] - kts[4]),
                       wafer_pass=int(kts[5] - hs[0][:, ST].min()))
        return out

    def load_summary(self) -> dict:
        """The weight load (open_wafer): seconds of every region's (and the head's) whole upload, and of the
        memcpy-free cells' streaming load through the heads with its size."""
        return dict(upload_s={str(k): round(v, 1) for k, v in self.upload_s.items()},
                    cell_load={str(r): dict(seconds=round(s, 1), GB=round(b / 1e9, 3), MB_s=round(b / s / 1e6, 1))
                               for r, (s, b) in self.loads.items()})

    def last_h(self) -> np.ndarray:
        """bf16 bits of the last region's final h of the last pass (5120 values: ~1 ms; diagnostics)."""
        return (self.heads_y(len(self.origins) - 1).view(np.uint32) >> np.uint32(16)).astype(np.uint16)

    def forward(self, h_bits, position: int):
        assert position == self.next_position, f"positions in order: got {position}, expected {self.next_position}"
        self.used = True
        h = (np.asarray(h_bits, np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
        if self.handoff:
            h = self.wafer_pass(h)
        else:
            for r in range(len(self.origins)):
                h = self.region_pass(r, h)
        self.next_position += 1
        return (h.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def open_wafer(plan_path, artifact, ckpt, log=None, mode="hw"):
    """Load the program (gen/wafer.py plan + compiled artifact), upload every region's real weights
    (gen/weights.region_arrays -> host/region_uploads.py) and arm it. Returns (device, close);
    close() releases the system (always call it)."""
    import json
    from pathlib import Path

    from gen.mlp import plan_from_json
    from gen.weights import region_arrays
    from host.region_uploads import head_row, region_uploads

    log = log or (lambda m: None)
    plan_json = json.loads(Path(plan_path).read_text())
    plan, w = plan_from_json(plan_json), plan_json["wafer"]
    from cerebras.sdk.client import SdkRuntime  # pylint: disable=import-error
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder  # pylint: disable=import-error
    t_load = time.monotonic()
    ctx = SdkRuntime(artifact, simulator=False, disable_version_check=True)
    rt = ctx.__enter__()
    program_s = time.monotonic() - t_load           # the program load: the artifact's ELFs onto the system
    log(f"program loaded in {program_s:.1f} s (SdkRuntime up; the ELF count sets it)")
    try:
        dev = WaferDevice(rt, MemcpyDataType, MemcpyOrder, origins=list(zip(w["OX"], w["OY"])), heads=head_row(plan),
                          log=log, handoff=w.get("handoff") or None, head=w.get("head") or None,
                          embed=w.get("embed") or None, mtp=w.get("mtp") or None)
        plans = [plan] * w["NR"]                    # per region: its plan (the far sub-pools differ by region)
        if w.get("far"):
            plans = [plan_from_json(dict(plan_json, attn_far=spec)) for spec in w["far"]["specs"]]
        dev.upload_s["program"] = program_s
        dev.region_L = plan.L
        dev.plans = plans
        dev.region_kinds = plan.kinds
        if getattr(plan, "attn", None) is not None:  # a closed-loop turn must stay inside the KV cache
            dev.kv_capacity = min(pr.attn.capacity for pr in plans)
        holder, other_tabs = {}, []
        einfo = w.get("embed") or {}
        if einfo.get("kind") == "cells":            # the cell holders' tabs (gen/embed_cells.tab_uploads)
            from gen import embed_cells as EC
            from host.vocab import EMBED
            ROOT = Path(__file__).resolve().parents[1]
            t0 = time.monotonic()
            spec = json.loads((ROOT / einfo["spec"]).read_text())
            holder, other_tabs = EC.tab_uploads(spec, ckpt.tensor(EMBED), dev.origins, plan)
            log(f"embedding tabs packed in {time.monotonic() - t0:.1f} s: {len(holder)} regions' cells, "
                f"{len(other_tabs)} other holders")
        for r in range(w["NR"]):
            arrays = region_arrays(ckpt, r)
            assert arrays["kinds"] == plan.kinds, (arrays["kinds"], plan.kinds)
            ups = region_uploads(plans[r], arrays, mode, holder=holder.get(r))
            del arrays
            t = time.monotonic()
            dev.upload(r, ups)
            dev.upload_s[r] = time.monotonic() - t
            log(f"region {r}: {len(ups)} uploads done in {dev.upload_s[r]:.1f} s")
        mtp_t = None
        if dev.mtp:                                   # the MTP draft layer: its region, the head's second gain
            from ref.mtp_engine import tensors_from_checkpoint
            t = time.monotonic()
            mtp_t = tensors_from_checkpoint(ckpt)
            dev.upload_mtp(mtp_t)
            dev.upload_s["mtp"] = time.monotonic() - t
        if dev.head:                                  # the vocabulary head: lm_head, model.norm (and mtp.norm)
            from host.vocab import LM_HEAD, NORM
            t = time.monotonic()
            dev.upload_head(ckpt.tensor(LM_HEAD), np.asarray(ckpt.tensor(NORM)), None if mode == "sim" else 32,
                            norm2_bits=None if mtp_t is None else mtp_t["norm"])
            dev.upload_s["head"] = time.monotonic() - t
            log(f"vocabulary head uploaded in {dev.upload_s['head']:.1f} s")
        if other_tabs:                                # the other holders' tabs, one PE each
            t0 = time.monotonic()
            for x, y, words in other_tabs:
                dev.h2d("etab", np.asarray(words, np.uint32)[None, None], x, y, 1, 1, len(words))
            log(f"{len(other_tabs)} holder tabs uploaded in {time.monotonic() - t0:.1f} s")
        if dev.embed and einfo.get("kind") != "cells":   # the token loop's strip table
            from host.vocab import EMBED
            t = time.monotonic()
            dev.upload_embed(ckpt.tensor(EMBED))
            dev.upload_s["embed"] = time.monotonic() - t
            log(f"embedding table uploaded in {dev.upload_s['embed']:.1f} s")
        dev.arm()
    except BaseException:
        ctx.__exit__(None, None, None)
        raise
    return dev, lambda: ctx.__exit__(None, None, None)
