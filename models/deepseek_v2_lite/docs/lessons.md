# Lessons from DeepSeek-V2-Lite

What building this engine taught, beyond what the two earlier engines had taught already (the SDK's [lessons](../../../docs/lessons.md), which this engine followed from the
start). Each point is a fact with the rule that follows from it. Where nothing else is said, it was seen on the CS-3.

## The state a step leaves behind

1. **A task that activates itself for the rest of a step can run in the next step.** A cache PE works through its slots chunk by chunk with the local task `work`. The rotary PEs'
   step ended when their last scores had left, and that task had just activated `work` once more. It ran after the state had been reset for the next step, computed scores from the
   old packet and sent them. With up to 6 slots on a page (the first 8,088 positions) nothing showed. Above that, every step with a second chunk had wrong scores, and after going back
   from 7 slots to 6 a page believed its scores were sent already and waited for ever (`wafer-hw-002`). Cure: a unit runs only if the step's packet is there, and nothing is activated
   when nothing is left. Rule: whatever can still be pending when the state is reset must find nothing to do.
2. **Why no test saw it: every simulation with several chunks ran one layer and one step.** A step that starts from a fresh `f_init` cannot show what the step before left behind.
   The pool tests now run at least two layers and consecutive positions at every border where the state machine takes another way, and back over it after junk was written
   ([tests/README.md](../tests/README.md), "Required when a pool program changes").
3. **A blocking `launch()` returns before every PE has run the function, and the data path does not wait for memcpy commands.** A band PE needs 10,000 cycles in `f_init`; the next
   pass's data overtook it, and the wrong position was remembered (3 % error in every output); a pool PE that still had the old position stalled its page. The host now reads one word
   back from every band and pool PE after every `f_init`. The CS-3 hid this most of the time (a launch takes 0.5 ms there); the simulator, where the host is faster, did not.

## Numbers

4. **A range measured at a short context is no bound for a long one** (`wafer-hw-003`). The largest attention score of a head over the context was 37.7 nats at 8,000 tokens, 39.8 at
   16,000, 44.4 at 32,000 and 45.8 at 64,000: an extreme value that grows with the number of positions. One exponent bias chosen at 8,000 tokens let the sums pass the end of f32 at
   130,000; one NaN went into the cache, and every token after it was the same. The design now has a bias per layer and head, measured on the wafer at the longest context
   (`host/score_bias.py`, `data/score_bias.json`); an exponent that leaves its window saturates instead of overflowing; and the band PEs count and record what they see (`stats[4]`,
   `seen`), which the run prints. The count had said 259 at 64,000 tokens, where the tokens were still right.
5. **The 8-bit weights, not the arithmetic, decide the distance to the exact model.** Experiment E1 showed it before any kernel existed, and the gate confirmed it on the wafer's own
   tokens: 12 failures against the checkpoint's weights, none against the same 8-bit weights ([results](results.md#quality)). Judge an engine against the exact model with its own weights
   as well; it separates the two causes at once.
6. **A full-size run is the fastest way to calibrate.** Reading 130,000 tokens takes 35 s on the CS-3 and about 3.5 hours with the CPU reference.

## Kernels and the compiler

7. **`@map` over a register** (`dsr_src1`) never ends with `save_address = true`, and runs off the end of the memory with `false` (`Invalid address 0x6000 for SRC1` in the
   simulator). `@map` over a descriptor works, and is the fastest way to drive `@fmach` / `@fmachs` with scalars from memory: 99 cycles per 14 operations of 16 elements; the same
   14 operations written out take 161, because each waits for its scalar's load (`probes/p3-unroll`).
8. **An operation costs about 3 cycles beyond its elements, whatever the operands.** Interleaving two independent accumulations gains 4 %. Longer vectors are the only cure: with
   32 elements a slot costs 77 cycles instead of 99 (`probes/p3-unroll`; design, section 10).
9. **A PE can relay a stream and hear its own copy**: an asynchronous `@mov32(fabout, fabin)` from color V to color H, with H routed rx RAMP, tx {WEST, EAST, RAMP}. Exact in the
   simulator and on the CS-3 (`probes/hw1`). It gives any number of trees with two colors, where trees of routers alone need one color each.
10. **Scan kernels on the CS-3 against the simulator** (`probes/hw1`): f16 multiply-add kernels 3 to 7 % slower, f32 ones equal, `@fh2s` of 512 elements 216 cycles instead of 174.
11. **Descriptor strides of 256 or more are cut off without a message** (found in another engine). Every descriptor of `csl/` and of the framework modules it uses was read: the
    `mem1d_dsd` strides are 0, 1 or 2, the largest factor in a `mem4d_dsd` is 20 (`AS` in `cell.csl`), a constant that does not depend on the page or the context.
    `framework/tools/mini_link.py` now computes every stride with the real parameters. A cache layout that stores latents by dimension would walk with the slots per page as its
    stride (up to 109 today): check it again if that number grows.
12. **The link check must not count preloaded registers as memory.** Programs that load data-structure registers at compile time (`@load_to_dsr`) carry initializer sections
    (`.dds`, `.s0ds`, `.s1ds`) above the 48 KB of memory; counting them reported a 41 KB program as 65 KB. `framework/tools/elf_inventory.py` knows them now.

## Host, simulator and cluster

13. **Several memcpy channels crash the simulator** (signal 11, no message) in the pass after a second start, at 37 x 10 PEs with 4 channels, for every version of the programs.
    Below about 50 rows use one channel; slow uploads are the price.
14. **Look at a stall before ending the run.** The host polls a wafer that still answers, so its state can be read: `stats` of all PEs (the time stamps of the last step) and the
    stored latents, in seconds. Which pages had how many slots, and which PEs had no new stamp, named the cause of item 1 in minutes. `Engine.save_state()` does it by itself when
    no result arrives for 120 s (`Stall`). Time stamps are 32 bits (5.7 s at 749 MHz): compare with the start of the turn, not with each other.
15. **Ending the client does not always end the cluster job.** 70 s after a SIGTERM the job still ran on the CS-3. Take its name from the run's log (`run_meta.json`) and
    `csctl cancel job NAME`; the service's `stop` does this for a job that is still queued.

## The reference

16. **A reference for finished answers goes layer by layer, not token by token** (`ref/reader.py`). The gate knows prompt and answer, so a layer takes all texts at once and its
    weights are read once. The 130,000-token answer was judged in 73 minutes on an Apple M4 GPU; a CPU reference token by token needs hours. What the GPU needed:
    * fixed sizes: the GPU library compiles and keeps one program per matrix size (7 GB after two layers of 31 texts), so texts, blocks of keys and the tokens of an expert are
      filled up to a few sizes;
    * a wait after every block of work, and one buffer for the scores and weights that every block uses again: queued work keeps its buffers until the GPU is waited for;
    * every layer checks itself: one block of queries of one head and the last tokens' MLP are computed on the CPU too (largest difference at 130,000 tokens: 1.0e-4 of the largest
      value), and the first answers judged must agree with earlier CPU verdicts, or the series stops;
    * tests at the production size: both memory failures came in the real run, after small tests had passed.
17. **Hours of CPU reference need a saved state and no private copy of the weights.** The weights are mapped read-only from the checkpoint's files (1.7 GB of private memory instead
    of 33; one mapping per file, since one per tensor runs out of file descriptors), the state is saved every 16,000 tokens under its final name only when complete, and a verdict is
    marked as done only by a job that ended with one.

## Records

18. **A record must come from the data files that ship** (walk of this repository, 22 December). `data/score_bias.json` was recomputed from the ranges measured in `wafer-hw-005`
    with another rule (a quarter of the room below the measured range, three quarters above, for longer texts), while that run's tokens had been made with the biases of its own
    calibration (about 10 higher). The bias cancels in exact arithmetic, but it moves the window in which a page's weights stay exact, so 4 of 10 prompts took another token (first at
    step 33, 62, 119 and 295). Only the walk found it: a clean clone, built, packed, compiled and run as the guide says, compared token by token. The same tree with the run's own
    biases gave that run's tokens exactly, on another CS-3. The record is now the walk (`evidence/walk-5d19299`), judged again. Rule: after any change of a data file the program
    reads, the record is made again.

## Measuring and judging

19. **The PEs' clocks are not aligned: compare stamps of two PEs only after adding 2.38 cycles per hop of x + y** (pool stamps on the CS-3, 22 December). Read raw, the stamps
    said that the band's left groups get their sums 835 cycles after the right ones and that a packet reaches every page right of its tap at the same cycle, whatever the distance,
    and that all four page rows get it at once. All three are the clocks: a PE's counter starts with a wave from the low corner (x = 0, y = 0) that travels as fast as the data,
    2.38 cycles per hop, so data moving right or down seems to take no time and data moving left seems to take twice its time. Corrected, the band's inputs form the V that the row
    multicast from the centre column makes (0 at the centre, 407 at the edges) and the packets travel 2.38 cycles per column. Differences within one PE need no correction.
20. **A test with nothing to do must stop before it asks for a CS-3** (23 December). The first run of the int8cb program was given an earlier run's `tokens.json` as `--prompts`,
    which the runner of the development tree did not read (it took only a directory of transcripts). It found no prompt, waited for its CS-3, loaded the model (2,299 s), printed
    `{}` and ended without a complaint. `tests/run_wafer.py` now exits with "no prompts" before the device is opened, and the inputs of a waiting run are checked on the login node
    first (the prompts against the record's, the packed weights against the plan).
21. **A whole production region runs on a large simulator** (our own, not part of this repository; 23 December): region 1 (layers 7 to 13, 145,083 PEs of program, 220,000
    simulated) with the checkpoint's weights and a real text in 38 minutes, bit-exact against the emulator, and the cost of a format change measured on the same simulator for both
    builds (int8cb: +85 cycles per MLP block). The 32 x 8 region of the SDK's simulator had shown +1: in a small region the selected experts' slices hide the extra work.
22. **Judge the wafer on its own weights too, and settle its outliers with the planned rounding, not with guesses** (`evidence/gate.json`, 23 December). Against the exact model
    int8cb more than halved the failures (9 of 6,188 against 20 of 5,721), but against the exact formulas on its own weights the wafer had 7 failures where the int8c wafer had
    none: an f32 chain on a GPU models neither the wafer's f16 cache nor its f16 activations and attention matrices. The two largest cases (0.78 and 0.58 logits) were settled by
    one pass of the CPU reference up to those steps only (`experiments/E1-numerics/at_step.py`, numerics="engine": the wafer's token first, and 0.36 below), instead of a full
    check of the packed weights or a CS-3 region test. An expectation of "0 differences" between an f32 chain and the wafer is wrong: both 8-bit builds differ at about 0.7 % of the steps.
