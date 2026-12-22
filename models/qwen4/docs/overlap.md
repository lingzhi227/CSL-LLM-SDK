# Two positions in a region at once: what it would take

A study of 12 December 2026. **Not built**: 0 .. 5 % for decode with drafts (section 2); batching is separate work. The speed of prompt reading is set by the drafting
layer M, the slowest stage while a prompt is read (38,800 cycles a position at 8 K, 43,200 at 100 K, wafer-hw-013, [results](results.md) section 1). So two positions in a region would make prompts faster only together with a faster M.

## 1. What overlaps

Today a region works on one position at a time. The next position enters when the pass of the one before has ended (CS-3, chain-hw-003: a GDN region's pass is 23,293 cycles; a new position every 23,315).

With two positions, a region would take position t + 1 while t is still in it, staggered by about half a pass:

- **GDN region.** t + 1's mix A and its GDN input (GX, the convolution, q k) run while t is in its mix B and experts. t + 1's state part (KQ, the state sums, delta, the update) has to wait for t's state update; that is the recurrence, and it cannot be overlapped. t + 1's experts follow t's.
- **Sparse region.** t + 1's mix A and its question to the pool go out while the pool works on t. The pool itself still does one step after the other.
- **n-gram region.** As the GDN region; its block comes before mix A.

Every line of a region (row and column multicasts, the reduces, stream column, mid row) would carry packets of both positions. A fixed schedule decides where t + 1's phases may enter t's pass, so that every PE knows from the order alone which position a packet belongs to.

## 2. Expected gains (estimates, not measured)

The service sees two numbers.

### Reading a prompt

Measured on the whole wafer (wafer-hw-013, the first token's time divided by the prompt): 38,800 cycles a token at 8 K, 41,200 at 32 K, 43,200 at 100 K.

**That time is not a GDN region's**, which gives a new position every 23,315 cycles. It is the drafting layer M's, one position at a time with its pool, whose step grows from 12,200
cycles at 2 K to 23,000 at 107 K (qsa-hw-004). A sparse layer's region and pool in series are estimated at about 27,000 .. 40,000 cycles from 1 K to 109 K.

With a faster M, two positions in a region would bring reading to about the larger of:
- the pool's step: 12..23 K;
- an overlapped GDN or n-gram region: about 13..17 K.

That is **about 2x**: 16,500 -> about 30,000 tokens/s, and the first token after 100 K tokens 6.1 s -> about 3.2 s (estimates). Without a faster M it gives nothing for prompts.

### Decode with drafts

One token is 41 passes in series: 1.06 M cycles without drafts, 707 tokens/s. With up to 7 drafts: 1.98..2.90 tokens per pass of the main model, mean 1,634 tokens/s.

- Overlap does not make a pass shorter. Two positions share the lines and cells, so it may make a pass a few per cent longer.
- What overlap shortens is the gap between the positions that follow the first one through a region. In the measured runs most drafts fed are taken back anyway.
- **Expected: 0 to 5 %, possibly slightly negative.**

Several conversations in one pipeline (a batch) would gain like prompts, up to about 2x in tokens per second summed over the conversations. That belongs to the serving work (batching), not to one conversation's speed.

## 3. What changes

### Hand-off

- A region must take t + 1's streams (65 words) while t is still in it. h is updated in place by t's blocks, so the stream PEs need a second receive buffer, and the hand-off receive must be armed earlier: at t's mix B instead of at the end of t's pass.
- The outputs still leave in order (t, then t + 1), so the next region and the lanes do not change.

### Pool link

- The region sends t + 1's question (52 words) before t's answer has come back.
- The pool writes t's keys and values in t's own step, so taking questions in order keeps causality. The answers must come back in order.
- To check in the pool's programs (qsa): room for a second question in its input queue, and nothing in its protocol that assumes one outstanding question. If its queue cannot hold one, the region holds t + 1's question until t's answer and loses part of the gain.

### Inside the region

- Every PE's per-pass state becomes per position: the counters, the have_* flags, and the buffers xp, acc_a, acc_b, kqh, gx, mp and the like.
- The GDN state versions (V = 8 per position) already exist.
- A position that comes again (a wrong draft) must drain the second position first. Positions that reach the sink are not affected.
- **Memory.** Second buffers cost a cell about 0.6..1 KB. The n-gram cell has about 700 bytes of room (linked, the release programs) and the sparse and GDN cells a few KB. So the n-gram region may need its own form (no overlap, or overlap only in mixes and experts).

### Tests and twin

- The twin (ref/region_engine.py) works position by position. Its arithmetic does not change.
- The region and chain tests need a mode with two positions in flight and the rollback cases.

## 4. Risk to exactness

- The arithmetic of a position does not change: the same operations in the same order.
- The risk is in the protocol: a packet taken by the wrong position, a buffer overwritten before it is used. Such faults give wrong words, not small differences, and the bit-exact chain tests find them.
- What is harder to cover:
  - a rollback with two positions in flight;
  - the pool's keys and values at a rollback;
  - timing-dependent races, which can stay hidden in the simulator and show only on the CS-3.
- Effort: every program of a region changes (cell, stream, mid, router), plus the pool stub and the tests: the largest change to the regions since they were built.

## 5. Order, if it is built

1. The stage that sets the pace of reading is the drafting layer M (wafer-hw-013). M first, or prompts gain nothing.
2. If the sparse layer (region and pool in series) is next: first only the sparse region's overlap with its pool. Its question for t + 1 goes out while the pool answers t. That changes the sparse region and the pool's queue only.
3. Then the GDN and n-gram regions, when the GDN pass becomes the bound.
