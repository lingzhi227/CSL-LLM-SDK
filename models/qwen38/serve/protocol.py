"""Host <-> wafer records: fixed-size u32 word arrays (docs/serving.md, "Host <-> wafer protocol").

In this release the records are the interface between the scheduler and its slot device:
serve/session_device.py maps them onto the resident session (one slot), and the mock and reference
devices of serve/device.py implement them for the tests. The streamed form below is the design for a
multi-slot wafer driver, which is not part of this release.

The wafer driver streams these words through two memcpy streams: commands
host -> controller PE, results I/O PE -> host. Records have a fixed size so the
PEs can read them without parsing lengths, and each starts with a 16-bit magic so
a misaligned stream is caught at the first record instead of being decoded as
garbage. All words are little-endian uint32.

Command record (CMD_WORDS = 16):

    w0      magic 0x51C0 (bits 16-31) | op (bits 8-15) | slot (bits 0-7)
    w1      seq: host command counter; results echo the last one applied
    w2      arg0: PROMPT position of ids[0] in the conversation (the slot's cache
            length + ids already queued; the controller checks it, so host and
            wafer cannot silently disagree on the history)
            DECODE max_new_tokens; PARK / RESUME park handle
    w3      arg1: PROMPT number of ids in this record (1..12); DECODE context limit
            (the slot stops with CONTEXT when its cache holds that many positions)
    w4-w15  PROMPT ids (unused words are 0)

    ADMIT   slot            new conversation: zero GDN state, cache length 0
    PROMPT  slot, pos, ids  append prompt ids to the slot's pending input
    DECODE  slot, max, ctx  after the pending input, generate greedily until EOS,
                            max new tokens or the context limit; exactly one
                            result entry with a nonzero stop code ends it
    STOP    slot            end generation now (and drop pending input); no-op
                            on an idle slot
    PARK    slot, handle    move an idle slot's state to the host (copy mode) and
                            free the slot
    RESUME  slot, handle    bring a parked state back into a slot

The controller applies commands in order, only at pass boundaries.

Result record (RES_WORDS = 16), one per device pass that did work (a pass whose
entries do not fit sets MORE and continues in a record with the same pass id):

    w0      magic 0x51D0 (bits 16-31) | flags (bits 8-15; bit 0 MORE) | n entries (0..4)
    w1      pass id
    w2      seq of the last command applied before this pass
    w3      device clock, microseconds (wraps; host-side pass timing only)
    w4-w7   entry i: slot (bits 0-7) | count of accepted tokens (bits 8-15, 0..4)
                    | stop code (bits 16-23, 0 = still running)
    w8-w11  entry i: the slot's cache length after this pass
    w12-w15 token pool: the entries' tokens concatenated in entry order (at most
            4 in all, since a pass carries at most 4 positions)

Cache convention: the last token a slot emits is not fed back (there is no next
pass for it), so after the final entry the slot's cache holds the prompt plus
every emitted token except the last; the reported cache length says exactly how
much, which is how the host mirrors the resident history for multi-turn reuse.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

CMD_WORDS = 16
RES_WORDS = 16
PROMPT_IDS = 12              # ids per PROMPT record
MAX_ENTRIES = 4              # slot entries per result record
MAX_TOKENS = 4               # tokens per result record (= positions per pass)

CMD_MAGIC = 0x51C0
RES_MAGIC = 0x51D0
MORE = 1                     # result flag: the pass continues in the next record

ADMIT, PROMPT, DECODE, STOP, PARK, RESUME = 1, 2, 3, 4, 5, 6
OP_NAMES = {ADMIT: "ADMIT", PROMPT: "PROMPT", DECODE: "DECODE", STOP: "STOP", PARK: "PARK", RESUME: "RESUME"}

# Stop codes in a result entry (0 = the slot is still generating or prefilling).
RUNNING, EOS, LENGTH, STOPPED, CONTEXT, ERROR = 0, 1, 2, 3, 4, 5
STOP_NAMES = {RUNNING: "running", EOS: "eos", LENGTH: "length", STOPPED: "stopped",
              CONTEXT: "context", ERROR: "error"}

U32 = 0xFFFFFFFF


class ProtocolError(ValueError):
    pass


def _check(cond, msg):
    if not cond:
        raise ProtocolError(msg)


@dataclass
class Command:
    op: int
    slot: int
    arg0: int = 0
    arg1: int = 0
    ids: tuple = ()
    seq: int = 0                 # assigned by the sender (Scheduler._send)

    def __repr__(self):
        extra = f" ids={list(self.ids)}" if self.ids else ""
        return f"{OP_NAMES.get(self.op, self.op)}(slot={self.slot}, seq={self.seq}, {self.arg0}, {self.arg1}{extra})"


def admit(slot):
    return Command(ADMIT, slot)


def prompt(slot, position, ids):
    """PROMPT records for `ids`, which start at cache position `position` (chunked)."""
    ids = [int(t) for t in ids]
    return [Command(PROMPT, slot, position + i, len(ids[i:i + PROMPT_IDS]), tuple(ids[i:i + PROMPT_IDS]))
            for i in range(0, len(ids), PROMPT_IDS)]


def decode(slot, max_new_tokens, max_context):
    return Command(DECODE, slot, max_new_tokens, max_context)


def stop(slot):
    return Command(STOP, slot)


def park(slot, handle):
    return Command(PARK, slot, handle)


def resume(slot, handle):
    return Command(RESUME, slot, handle)


def encode_command(cmd):
    _check(cmd.op in OP_NAMES, f"unknown op {cmd.op}")
    _check(0 <= cmd.slot < 256, f"slot {cmd.slot} out of range")
    _check(0 <= cmd.arg0 <= U32 and 0 <= cmd.arg1 <= U32 and 0 <= cmd.seq <= U32, f"argument out of range: {cmd}")
    if cmd.op == PROMPT:
        _check(1 <= len(cmd.ids) <= PROMPT_IDS and cmd.arg1 == len(cmd.ids), f"bad PROMPT record {cmd}")
    else:
        _check(not cmd.ids, f"{OP_NAMES[cmd.op]} carries no ids")
    w = np.zeros(CMD_WORDS, np.uint32)
    w[0] = (CMD_MAGIC << 16) | (cmd.op << 8) | cmd.slot
    w[1], w[2], w[3] = cmd.seq, cmd.arg0, cmd.arg1
    w[4:4 + len(cmd.ids)] = cmd.ids
    return w


def decode_command(words):
    w = np.asarray(words, np.uint32)
    _check(w.shape == (CMD_WORDS,), f"command record must be {CMD_WORDS} words, got {w.shape}")
    _check(int(w[0]) >> 16 == CMD_MAGIC, f"bad command magic {int(w[0]):#010x} (stream misaligned?)")
    op, slot = (int(w[0]) >> 8) & 0xFF, int(w[0]) & 0xFF
    _check(op in OP_NAMES, f"unknown op {op}")
    seq, arg0, arg1 = int(w[1]), int(w[2]), int(w[3])
    ids = ()
    if op == PROMPT:
        _check(1 <= arg1 <= PROMPT_IDS, f"PROMPT count {arg1} out of range")
        ids = tuple(int(t) for t in w[4:4 + arg1])
    return Command(op, slot, arg0, arg1, ids, seq)


def encode_commands(cmds):
    """[n, CMD_WORDS] uint32: what the driver writes to the command stream."""
    if not cmds:
        return np.zeros((0, CMD_WORDS), np.uint32)
    return np.stack([encode_command(c) for c in cmds])


@dataclass
class Entry:
    slot: int
    tokens: list = field(default_factory=list)
    stop: int = RUNNING
    position: int = 0            # the slot's cache length after the pass


@dataclass
class Result:
    pass_id: int
    seq: int = 0
    time_us: int = 0
    entries: list = field(default_factory=list)
    more: bool = False
    # Host-side extras, never on the wire (encode_result drops them): a session device
    # (serve/session_device.py) attaches its turn's wafer timings to the record with the final
    # entry (`info`) and a status line for the client to the slot's request (`note`).
    info: Optional[dict] = field(default=None, compare=False)
    note: Optional[str] = field(default=None, compare=False)


def encode_result(res):
    _check(len(res.entries) <= MAX_ENTRIES, f"{len(res.entries)} entries > {MAX_ENTRIES}")
    pool = [t for e in res.entries for t in e.tokens]
    _check(len(pool) <= MAX_TOKENS, f"{len(pool)} tokens > {MAX_TOKENS} in one record")
    w = np.zeros(RES_WORDS, np.uint32)
    w[0] = (RES_MAGIC << 16) | ((MORE if res.more else 0) << 8) | len(res.entries)
    w[1], w[2], w[3] = res.pass_id & U32, res.seq & U32, res.time_us & U32
    for i, e in enumerate(res.entries):
        _check(0 <= e.slot < 256 and e.stop in STOP_NAMES and 0 <= e.position <= U32, f"bad entry {e}")
        w[4 + i] = e.slot | (len(e.tokens) << 8) | (e.stop << 16)
        w[8 + i] = e.position
    w[12:12 + len(pool)] = pool
    return w


def decode_result(words):
    w = np.asarray(words, np.uint32)
    _check(w.shape == (RES_WORDS,), f"result record must be {RES_WORDS} words, got {w.shape}")
    _check(int(w[0]) >> 16 == RES_MAGIC, f"bad result magic {int(w[0]):#010x} (stream misaligned?)")
    n, flags = int(w[0]) & 0xFF, (int(w[0]) >> 8) & 0xFF
    _check(n <= MAX_ENTRIES, f"{n} entries > {MAX_ENTRIES}")
    entries, k = [], 0
    for i in range(n):
        e = int(w[4 + i])
        count, code = (e >> 8) & 0xFF, (e >> 16) & 0xFF
        _check(count <= MAX_TOKENS and k + count <= MAX_TOKENS and code in STOP_NAMES, f"bad entry word {e:#010x}")
        entries.append(Entry(e & 0xFF, [int(t) for t in w[12 + k:12 + k + count]], code, int(w[8 + i])))
        k += count
    return Result(int(w[1]), int(w[2]), int(w[3]), entries, bool(flags & MORE))


def pack_results(pass_id, seq, time_us, entries):
    """One pass's entries as result records: as many as needed, MORE on all but the last."""
    records, cur, ntok = [], [], 0
    for e in entries:
        _check(len(e.tokens) <= MAX_TOKENS, f"entry with {len(e.tokens)} tokens")
        if len(cur) == MAX_ENTRIES or ntok + len(e.tokens) > MAX_TOKENS:
            records.append(Result(pass_id, seq, time_us, cur, True))
            cur, ntok = [], 0
        cur.append(e)
        ntok += len(e.tokens)
    records.append(Result(pass_id, seq, time_us, cur, False))
    return records
