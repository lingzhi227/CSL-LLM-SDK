# The resident session (host/session.py): one program load, many turns

The device side of the server ([serve.md](serve.md)): a `Session` holds one loaded program and one
conversation whose KV cache and GDN state stay on the wafer between turns. Everything is token ids; the
chat template and the tokenizer are the server's.

```python
from host.session import open_session
s = open_session("wafer", plan=PLAN, artifact=ARTIFACT, model=MODEL_DIR, log=print)  # or "stub"
for tok in s.turn(new_ids, max_new=512):      # Token(id, index, position, q, tsc, cycles); id None = progress
    ...
s.last_turn      # n_prompt, n_generated, passes, prefill_cycles, decode_cycles, host_s, finish, position
s.stop_turn()    # any thread: end the running turn after the current pass
s.new_conversation()
s.close()
```

## 1. Layers

| file | what |
|---|---|
| host/closed_loop.py | the corner's host protocol (csl/lmhead/corner.csl LOOP): a turn as a stream of (q, token, TSC) per pass, prompt streaming through the 2,048-id ring, the budget, the stop |
| host/wafer_device.py | the CS-3 / simulator device (`ClosedLoop` + uploads + `reset_conversation`) |
| host/corner_model.py | a host model of the corner with the rc1 wafer's pass times: the stub device, so the stub runs the same protocol code |
| host/session.py | `Session` (turns, the pending token, the KV limit, stop, reset, hold, heartbeat, release), `WaferSession`, `StubSession` |

## 2. A turn

* The session feeds the token the last turn ended on (`pending_token`: its EOS or its last token, made by the
  wafer but not taken as an input), then the turn's new ids, then the wafer's own tokens, up to `max_new`
  generated or a generated EOS. Position after = position before + passes.
* The corner gets the turn's counts, EOS ids and the first 2,048 prompt ids in `wt`, then one f_run; every
  later pass runs on its data. The host reads the corner's log (`lrec`) every 2 ms and yields each generated
  token as it is logged (prompt passes yield a progress Token every 1,024 positions). A longer prompt is
  written ahead and the budget raised (an f_run resumes a held send): prompts have no length limit but the
  context.
* `last_turn`: prefill_cycles = the pass-to-pass TSC differences up to the first token; decode_cycles = those
  of the later tokens (32-bit TSC differences: the TSC wraps every 5.7 s at 749 MHz).

## 3. The KV limit and the stop

* A turn whose fed ids do not fit in what is left of the KV cache raises `ContextFull` before it runs;
  `max_new` is clipped to what fits, and the turn then ends with finish "context". rc1 / rc2: 18,496 positions.
* `stop_turn()` lowers the corner's budget to the current pass + 1 once the first token is out (`wt` words 0-1,
  read at every send), then drains: the passes already started finish and are yielded, so the conversation
  stays exact (finish "stopped"). Closing the turn's generator early does the same.

## 4. A new conversation on the loaded program (rc2)

What a conversation leaves on the wafer, and how the reset clears it (`WaferDevice.reset_conversation`,
`host/region_uploads.conversation_reset_uploads`, about a second, between turns):

| state | where | reset |
|---|---|---|
| attention positions, the KV fill, RoPE | band, cache and softmax PEs of every KV group | the **position tag** (`gen/mlp.py --pos-tag`, gen/ptag.py; the tag of [mtp.md §4.2](mtp.md), used without drafts): the head next to each region's corner PE (XR, YH) sends its `ctl` word, advanced by one per pass, through the relay (XB, YH) to every band tree root; the band takes p from the tag, the pool sets its fill from p (no counters). The host writes that head's `ctl` = 0: the next pass is position 0 |
| stale K / V slots | cache PEs | none needed: slots past the fill are never read, the new conversation's appends overwrite them |
| GDN S and conv histories | region_state, region_vz, region_qk | zero uploads of the stores ("S", "hist"); the band PEs take layer 0's state from the stores at a pass's first step (not at the pass end), so the uploads are seen |
| the turn | corner | the next turn's new turn id (as for every turn) |

Without the tag (rc1) the attention PEs latch their position at f_init, so a new conversation is a reload
(`new_conversation(allow_reload=True)`, ~15 min). The epoch re-latch that was considered instead fails on the
softmax PEs, whose receives for the following step are already sized by the old fill. `info["reset"]` says which:
"onchip" or "reload".

Verified:

* in the simulator, the small closed loop: a conversation, the reset and the same conversation again,
  bit-equal with every check against the chained reference (`tests/test_region_gdn.py --loop-reset`);
* the KV pool with the tag at p = 0 after another conversation, bit-equal to a fresh run (a pool simulation of
  the development tree);
* on CS-3: `tests/session_hw.py` ([lmhead.md §7](lmhead.md#7-in-the-4-region-program),
  [results §3](results.md#3-sessions-and-the-service)): the reset takes 1.23-1.32 s, and a conversation run
  again after it gives the same tokens, bit for bit, as its first run.

## 5. Holding and releasing the system

* No timers in the session: every SDK call is made in the calling thread (the server's main thread).
* The server releases the system on an explicit stop, after 30 minutes without a request (its idle timeout,
  from `status()["idle_s"]`), or on error / exit. `max_hold_s` (default None: no limit) only bounds tests.
* A device error inside a turn closes the session (the system is released) and re-raises; `close()` also
  runs at exit. `install_signals=True` turns SIGTERM into KeyboardInterrupt (the server keeps its own handlers).
* `heartbeat()` returns (and logs) a status line, for watchdogs while idle.

## 6. Tests

* tests/test_session.py: the stub (the corner model): turns, the KV limit, a streamed prompt with progress
  Tokens, stop (also from another thread, and by closing the generator), hold, reset and reload, timing. Every
  check compares the model's KV, one input per position, with the conversation the session fed.
* tests/session_hw.py: CS-3, a 5-turn chat (`host/workloads/chat_turns.json`), an idle hold, stop_turn, turn 1
  against a fresh-load run, a new conversation and the first turns again (bit-equal), `--long`: a 16K prompt
  to the KV limit, ContextFull, a new conversation. The conversation is written for the CPU-reference gate
  (`tests/long_oracle.py --run`: inputs per position and the judged generated tokens).
