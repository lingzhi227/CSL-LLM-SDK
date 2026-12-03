# Serving: resident weights, batched requests, streamed tokens

This note is the serving design the engine was planned around: one engine with the weights resident on the
wafer, contexts up to 128K tokens, **1800–2000 tok/s per stream at small contexts** (slower near 128K is fine),
and a host side that takes concurrent prompts and streams the tokens back, so that a chat website can be built
on top of it.

The release implements part of it. The weights are resident and the token loop runs on the wafer with no host
round trip per pass ([architecture §6](architecture.md#6-the-closed-token-loop)); it serves one conversation at a
time, greedily, with 18,496 positions of context, at 530 tok/s at short context. The serving stack
([serve.md](serve.md)) drives the resident session ([session.md](session.md)) as a one-slot device through the
record format of the protocol below. The streamed multi-slot protocol on the wafer and the MTP drafts are not
part of the release ([future work](future-work.md)).

## Measured host I/O (CS-3, 1 memcpy channel)

Measured with a component benchmark of the development tree (run io-bench-c1-hw-001).

| Path | Measured |
|---|---|
| copy-mode H2D, 32-bit words, whole region (320 × 545 PEs × 4 KB) | 173 MB/s (8 row chunks nonblock: 194 MB/s) |
| copy-mode H2D, 16-bit words (same bytes) | 81 MB/s |
| copy-mode H2D, column-major order | 114 MB/s |
| copy-mode D2H, whole region | 118 MB/s |
| small H2D (16 words to each of 320 PEs in a row) | 0.75 ms |
| small D2H (same) | 1.18 ms |
| `launch` of an empty function | 0.48 ms |
| 8 memcpy channels instead of 1 | H2D 202 MB/s, D2H 141 MB/s, same small-transfer latency: the limit is host side, not channels |
| streaming echo round trip (1–16 words; PE at x = 0 or x = 699) | 1.2–1.3 ms median, same for size and distance: host-side cost |
| streaming H2D into one PE | 146 MB/s |
| streaming D2H out of one PE, started by `launch(f, u32 arg)` | hung (stopped by the watchdog); the cause (the launch-argument path or one 16 MB read) was not isolated |

Consequences:
1. **Weights load once per program load** as packed 32-bit words: 25 GB in ~2.2 min
   at 190 MB/s (16-bit words would take twice as long), plus ~2–3 min program load
   (design-time estimates; the release's measured start-up is in
   [results §2](results.md#2-start-up)). Conversations then come and go without
   reloading anything.
2. **No host round trip per pass.** A copy-mode round trip (read result, write input,
   launch) is ~2.4 ms and even a streaming round trip is ~1.25 ms; a pass at the target
   is 1.3–1.6 ms (2000 tok/s with 2.7–3.3 accepted tokens per 4-position MTP pass). The decode loop runs on
   the wafer — argmax → embedding → MTP drafts → next pass — and the host talks to
   it through memcpy streams, off the critical path. (The release's loop is argmax → embedding → next pass,
   without drafts: [lmhead.md §7](lmhead.md#7-in-the-4-region-program) item 5.)

## Host <-> wafer protocol

Two memcpy streams to two dedicated PEs at the west edge (near the memcpy entry):

* **Command stream** (host → controller PE, streaming H2D): fixed-size records:
  `ADMIT slot`, `PROMPT slot, n, ids…` (chunks), `DECODE slot, limits`, `STOP slot`,
  `PARK slot` / `RESUME slot`. The controller picks up commands only at pass
  boundaries, so the stream never interrupts a pass.
* **Result stream** (I/O PE → host, streaming D2H): one record per pass: pass id and,
  per slot, the number of accepted tokens (0–4), their ids and a stop flag. About
  16 words per pass, ~40 KB/s at the target: trivial.
* The memcpy path serializes H2D and D2H, so the host driver alternates: send the
  queued commands (nonblock), then read the next result records. The wafer never
  waits on the host: the I/O PE keeps result records in a ring buffer in its memory
  and sends them as the host reads, so a slow host only delays its own reads.
* **Measured on CS-3** (io-proto-hw-001, a component test of the development tree: a pass-engine PE with
  streamed command intake and fake tokens, an I/O PE with a 256-record ring): at 1.5 ms passes (the 2000 tok/s
  budget), 3,000 passes per run, every record arrived once and in order and every slot's tokens were complete
  (4 conversations admitted at different times, one STOP). The host kept up exactly (668 records/s for 667
  passes/s) even reading one record per call. The engine never waited on the host (worst lateness 29 cycles),
  including through a deliberate 100 ms host stall, which the ring absorbed. Command → first token at the host:
  ~1 ms reading 1 record per call, ~5 ms at 4, ~23 ms at 16.
* **Bulk copy-mode transfers** only for state that moves rarely: weights at load,
  and parking/resuming a conversation (GDN state + its KV pages, ~1 s per
  conversation at 120–190 MB/s) while that slot is not in a pass.

The record format (16 u32 words per command and per result record) is in the docstring of `serve/protocol.py`;
the serving stack uses it between the scheduler and its devices.

## Conversation slots on the wafer

A pass carries P ≤ 4 positions; each position belongs to a conversation slot. The
controller fills a pass according to the host's policy:

| Pass | Use |
|---|---|
| 1 slot: last token + 3 MTP drafts | one conversation, maximum speed (2.7–3.3 tokens per pass) |
| up to 4 slots × 1 token | several conversations decoding at once (same tokens per pass in total) |
| mixed (1 slot + drafts, other slots 1 token each) | latency for one, progress for the rest |
| 4 prompt positions of one slot | prefill (a 1K-token prompt ≈ 250 passes ≈ 0.4 s) |

Per-slot state on the wafer: the GDN recurrent + conv state (48 layers × 48 heads ×
128 × 128 f32 ≈ 151 MB per slot) and a page table into the shared, paged FP8 KV pool.
Cells hold only weights and do not care about slots; GDN state PEs and attention
cache PEs select their state by the slot id that travels with each position. A new
turn of a resident conversation prefills only the new tokens (the cache already
holds the history).

The mock device of the serving stack follows this pass policy, with 3 tokens per pass for a lone decoding slot
as the stand-in for MTP drafts ([serve.md](serve.md)). The release's wafer program holds one conversation.

## Memory is the central constraint

> Quantified in [memory-budget.md](memory-budget.md): with everything on the wafer, the KV pool holds ~18K tokens
> (12.8K as the built floorplan reaches it), and ~40–59K with floorplan v3 and the memory levers. 128K
> does not fit next to an on-wafer lm_head. The numbers below are the earlier estimate.

Spare memory outside the cells ≈ 7.3 GB ([floorplan.md](floorplan.md), placement v2). Wanted:
vocabulary head 2.54 + embedding 2.54 + MTP layer 0.6 + 128K FP8 KV 4.2 + GDN state
0.15 per extra slot ≥ 10 GB — about **2.7 GB short**. The fast path needs the
embedding on the wafer: MTP drafting looks up the embedding of each draft token inside
the pass, and host lookups would add round trips to every pass. Options:

1. **Dynamic split.** The embedding's 2.54 GB doubles as KV pages. With the embedding
   resident, the KV pool holds ~75K tokens in total; past that the embedding moves to
   the host, and the engine switches to host lookups (streamed rows, MTP depth 1).
   That is slower, which is acceptable at long context.
2. **Smaller vocabulary tables.** Block-scaled 8-bit or lossless-packed head and/or
   embedding (an accuracy experiment like the one for the FP8 KV cache).
3. Further cell diet (code and buffers).

The release keeps everything on the wafer: the KV cache in FP8
([numerics §2](numerics-and-quality.md#2-the-fp8-kv-cache)), the embedding table losslessly packed to 11 bits
per value ([architecture §5](architecture.md#5-the-embedding-table)), and 18,496 positions per conversation.
