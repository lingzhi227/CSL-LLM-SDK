# What really broke or surprised while building Muse (for the next model)

The earlier engines' list is `models/deepseek_v2_lite/docs/lessons.md` (and the repository's `docs/lessons.md`); only new things stand here.

1. **A decode step got between the products and their sums.** The cell queued the next tiles' decoding right after its products, before the mins were added and the sums sent. The word with the mean had arrived long before, but its task had
   to wait for a running task (tasks are not preempted), and the decode task came first: up to 1,088 cycles between products and send in every phase, invisible in correctness and in the one-PE kernel test. Found by five time stamps per phase
   (values in, mean in, products begun, made, sums sent). Rule: work that is done ahead is queued only after the critical send, and its task stands back while a phase has everything it needs.
2. **The kernels were right at once, the memory was not.** The first full cell was 4.4 KB over the 48 KB although the weights alone had been budgeted. A table-driven cell (one list of six tiles, one routine for every phase, A and B phases sharing
   buffers because one is the answer to the other) took 4.6 KB out. Rule: link the fullest cell at the production word count on the first day, before writing anything that depends on it.
3. **A host read of a symbol that a PE does not have halts that PE** (simulator: `FATAL hcf (halt and catch fire)`; on the CS-3 it would stall the whole command stream). A fence that read a rectangle touched idle PEs. Read only from PEs that export the symbol.
4. **The simulator's ERROR `XDSn is invalid while decoding DDSm 0x1eaddeaddead5ead`** comes from decoding an instruction behind a branch before its vector register was ever loaded; results were bit-exact, also on the CS-3. Registers that are used in more than one place are
   loaded at compile time now, so that a real ERROR is not lost among these.
5. **The simulator needs about 1,300 cycles per second whatever the thread count** at 100 to 600 PEs on a busy node (60 to 130 k PE-cycles per second); a run that looks stuck usually is not. `No data movement` ends a real deadlock by itself. A run was killed at two minutes although it was right.
6. **`--reuse-only` uses the committed .csl of HEAD**, so a commit of another program file between compile and run makes the artifact unusable for `submit`; `rerun` keeps the old tree, with its old host scripts. Commit program changes in one go, then compile and run from that commit.
7. **The expected values of a run must not be needed at its start.** A hardware job that reads a file of the offline twin at start-up fails if the twin is slower than the queue. Read it when comparing.
8. **K-quant files store q and k rows interleaved** (llama.cpp's rope layout) for the target but not for the drafter. Compare every tensor with the BF16 original before packing: the wrong order gives a relative error of 1.4 instead of 0.02 to 0.08.
9. **An assumption about speculation was wrong by a factor of two**: 3 to 5 accepted drafts were assumed, 1.8 to 2.3 measured. Measure the acceptance on the real drafter before deciding how much wafer it gets.
10. **Data for a compiled program needs a check against what the program was compiled for.** The fill order of the pools is run-time data; one that asked for a fourth ring slot was paired with programs that had memory for three, and the cache PEs would
   have written over their own variables without any message. Found by a review of both, minutes before the host read the file. `host/pool.py check()` refuses such a pair now.
11. **A small simulation can spend most of its time on the upload.** A megaword through one host channel is a million cycles, a quarter of an hour on a busy node, after the host script has printed "uploaded" (the calls return earlier). Two healthy runs were taken for stalls.
12. **The FATAL of a small test was real.** `MEM[46DB] is not 32-bit aligned` looked like the simulator's habit of decoding behind a branch (4), and the CS-3 was right with the same program. It came from the test shape: one query head per
    group, where the programs need an even number, and every result of that shape had been wrong before. A FATAL is explained, not excused; the generator refuses such shapes now.
13. **What looks like lost wire time can be work in hiding.** A block took 2,500 cycles more than its parts. The stamp "values in" was made by a task that itself waited behind a decode, so the waiting showed up as fabric time. Differences of
    stamps on one PE (`tests/wires.py`) separated the two: the wires cost what the model says, and the decode of one tile was the rest. A new packing (the same bits, whole codes in words) halved it.
14. **Two runs that differ only in rounding are the best probe for a suspicious logit.** One position was 6 % off and looked like a device fault after the emulation had come 10 times closer. Three runs with other sums and other fill orders
    scattered by 10 % around golden there: the model amplifies noise at such positions, golden's own answer included.
15. **Explicit extended registers and FIFOs can get the same register without a message.** `@allocate_fifo` and the 4D descriptors that the compiler places take extended registers from the low end; an explicit `@get_xdsr(2)` was the third FIFO's
    in the root columns of a pool. The compiler said nothing; that FIFO sent garbage before anything had been pushed into it, or the simulator ended with `Caught signal 11` and no FATAL. The other 60 programs of the same source, with one or two
    FIFOs, were right. Use 8 to 11 for explicit ones (stride registers from the high end too).
16. **A queue of tasks hid the real limit of a line.** In a two-level tree reduce the segments' and the leaders' streams run over the same links in the same direction: two words per value and link. As long as leaders waited for their kernels that did not
    show. With FIFOs between the streams the waiting was gone and the sums of 256 values still needed 512 cycles; of 650 cycles expected from a trace 300 came. Count the words per link before estimating from gaps in one PE's time line.
17. **The fixed cost of a vector operation decides, not its rate.** In the second round on the cells and the stream, norm and mid PEs no operation got faster. What went away: descriptors built at run time (about ten instructions each; 20 cycles
    an operation, against 5 to 7 with a descriptor the compiler knows and 2 to 3 with a loaded register), loads of registers inside a phase (they can be loaded while the fabric works), `bool` flags (they share a word: five instructions to set one,
    a `u16` takes one), a task between "the packet is there" and "the products begin". A region's layer went from 16.0 k to 12.0 k cycles with the same bits. `tools/pe_trace.py` shows it: one PE's instructions as source lines.
18. **x times x runs at half speed.** Two vector operands are read in one cycle only from different banks: they have to start 2 or 4 sixteen-bit words apart modulo 8. A square has both at the same place: copy first, or keep a twin at an offset.
19. **What a phase waits for changes when the work around it gets faster.** The down tile's decode could begin only when its place was free, and took longer than the packet's way. Halving the decode helped less than cutting it: the costly quarter is
    expanded much earlier into a place of its own (512 bytes), the rest on the way. And a test without the KV pool measured the wrong thing: there the decodes that the pool hides are the limit. It waits now as long as a pool takes.
20. **Equal segments are not the best tree.** All segments of a two-level reduce are ready at the same time, but the chain of the leaders reaches the ones near the root last. Segments that grow toward the root cost nothing and take half the adders off
    the longest way. Only where all PEs of the line work: in a pool, where the pages near the root are the last ones, short equal segments are as good.
21. **A kernel measured alone is not the kernel in its program.** Scores of the KV pool in vectors of 48 slots instead of 16: 25 % fewer cycles in the micro test, 12 % of a step expected, 1 % came. The scores leave through a FIFO that a thread
    empties, one word every two cycles. Behind a long vector operation that thread costs almost nothing; beside scalar instructions each of the two slows the other down to half. Fewer, longer products left it nothing to hide behind. Sending a
    chunk in one operation with a 4D descriptor instead of 16 short ones brought 5.6 %. Trace the whole program (old and new, same data) before believing a kernel's number.
22. **Tune what waits for a measured time again after every speed-up.** The driver feeds a guess a fixed `lead` before region 0 is free. With regions 20 % faster the old value cost 2.7 % at short texts and 6 % at 130 K; a value 16 % below the best
    one costs 40 %. It is a word the host writes, so finding that out needed no build: keep such constants out of the program.
23. **A test that interrupts must make sure that there is something to interrupt.** "The client leaves after a second" failed twice on the CS-3 because the reply was over in 0.3 s; on the emulated wafer the same request runs for minutes.

(24 to 31: from the two-part input of the MLP, an option that was built, measured and left out: design.md section 4)

24. **What is linear can be begun before it is complete, if there is time to begin.** An MLP's input is the old state plus the attention block's output times a factor. The products with the old state are made while the KV pool works; only those
    with the output are left on the critical path, and the factor need not be known for them, as it multiplies the sums. On the CS-3 740 cycles less per layer of 18,400, if the pool takes 7,000 cycles; nothing if it takes 4,350. The same for attention's input won nothing: between an MLP and the next attention block the
    cells have no idle time to put the products into. Simulated in a small region both looked right; only the real region has the real distances. Look for the idle time first, then for work to put into it.
25. **A list of jobs instead of flags.** The cell had a queue of tiles, bit masks of what is decoded and what may be overwritten. The order never changes, so two counters are enough: jobs done, and how far the phase allows. That gave back the memory
    lesson 24 needs, and the program reads like its time table.
26. **The first source gives the length of a vector operation**, not the destination, and not the second source. A register that is never the first source can be loaded once at compile time with the longest length. The other way round it bites: a source
    descriptor longer than its destination writes on behind it.
27. **A fatal error of the simulator stands in `sim.log` only;** the test waits for ever. What waits for a run has to look at that file, too. (The error: a tile's part decoded behind its buffer, over the table of tasks.)
28. **Resources shared because two things never overlap have to be looked at again when the order changes.** The mid PE's sums and its packet used one microthread, as the sums came first. With the first part of the next sums under way while a packet
    waits, the sums of a whole column stood still until the packet had left: up to 1,200 cycles in which the cells waited, all results right. Only the time line of one cell showed it.
29. **A mean over texts hides single positions.** The rounding of the two-part inputs had the same mean error on five of six texts, and the generated tokens did not show it. One prompt position of the sixth was ten times worse. The test that told
    chance from weakness: the same run three times with the input disturbed by one rounding's worth of noise, for the old arithmetic, the new one and f32.
30. **Measure with the waits of the real machine.** The region was timed with a stand-in of 7,000 cycles for the pool; the real one takes 4,500 to 5,000 at short contexts, and there most of the gain is gone. A stand-in needs the whole range, and
    the first question to a change that hides work behind a wait is how long that wait is at its shortest.
31. **Compare totals before parts.** Two time stamps had moved to other events between two versions: the MLP block looked 800 cycles faster and the attention block 800 slower, and the sum was the same.
32. **The simulator can lose the wake-up of a microthread that waits at an empty FIFO; the CS-3 does not.** A long-page pool test stood still, always at the same place, with one, two or three threads: the last words had been pushed, the reader
    never took them. The instruction log showed when: the last push lands while the main thread is half way through writing a destination descriptor register (`@load_to_dsr`). Every stop had it (nine of nine) and none of 2,259 transfers that went on.
    A program of nothing but such reduces stops in the simulator once in some 450 rounds; on the CS-3 120,000 roots made 2.6 x 10^12 rounds in 14 seconds, none stopped, no sum wrong. So a stall in the simulator alone is not yet the program's: find
    the instruction, make it small, ask the machine. For a test in the simulator another starting point is enough.
33. **Seconds are the wrong unit for "it hangs".** Two loop tests were taken for stalled: the host gave up after 300 and 600 seconds without a result, and a busy machine simulated 274 cycles per second. With an hour's patience the same program gave
    the right tokens. A real stop ends by itself with `No data movement`; before calling anything a stall look whether the cycle counter still runs.
34. **A limit on the time of a hardware job counts its queue.** `timeout 1500` killed the client twice before it had a machine, and the job stayed in the queue without it. Start the clock when the runtime is up, and cancel by the id in `run_meta.json`.
