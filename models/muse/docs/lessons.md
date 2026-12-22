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
