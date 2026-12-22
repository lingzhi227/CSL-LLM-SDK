# The n-gram table on the wafer

16 rows of 128 values per token, one from each of 16 tables of about 10^7 rows (heads 0 .. 7 hash the bigram, 8 .. 15 the trigram). The table lives in a rectangle of PEs that do nothing else (no arithmetic).
A row is BW 32-bit words: 8 at 2 bits per value (4 x 8-bit indices of a codebook of 256 shapes of 4 values = 16 values in a word), 12 at 3 bits. Which one: experiments/E1-precision.

| Part | Program | What |
|---|---|---|
| hash PEs (4) | `csl/ngram/hash.csl` with `csl/ngram_hash.csl` | the token's row numbers, 4 heads each, from the driver's [token, tag] and a ring of the last 16 tokens by position; 16.5 k cycles for all 16 heads on one PE (**measured**) |
| table PE | `csl/ngram/table.csl` | holds ROWS rows; sees every request, answers those with its number |
| root PE of a band | `csl/ngram/root.csl` | takes its band's answers at once and keeps them (a ring of 40 tokens), joins the answers of the heads in order |

**Placement.** The table's PE rows are cut into 16 bands, one per head; a head's rows fill its band row by row, west to east. So a token has exactly one answer per band.
**Request** (one word per head): `pe << 15 | slot << 4 | head`, pe = number of the table PE (17 bits), slot = row inside it (11 bits). All 16 go to all table PEs: down a trunk column and along every row (routers only).
**Answer.** The PE sends its BW words west on one colour, along the collector column (x = 0) down to the band's root. A WSE-3 router takes a colour from one side only, so the ways must be set per token: every PE of the band sees the
band's request and sets its own router's switch position for this colour: the answering PE to its ramp, the others of the rows to the east; the collector PE of the answering row to its row, the others to the north. Words that
arrive before a router is set wait there (back-pressure), so the order in which the PEs get to it does not matter. (Exception to rule 1 of design.md.)

**The token before must have left** when the next one's request turns the routers. Two things see to that. The requests of two tokens are at least 4.5 k cycles apart: the last hash PE needs that long for its heads, and an answer
needs under 1.5 k. And an answer never waits on its way: the band's root takes the words as they come and keeps those of up to 40 tokens, one more than are ever under way (`gen/strip.py` FLIGHT). What waits because region 1 is
busy waits in the roots and on the lanes between them, whose routes never change.

Until 21 December 2026 a root took the next token's words only after it had sent the last ones on. With region 1 held up, two tokens' rows filled the lanes and the third's stood in the switched routers when the fourth's request
turned them. The driver's pace alone kept that from happening. Without a pace (wafer-hw-013) two of the first four prompts got other tokens and the fifth stopped the wafer: one root had a token less than the others.

**On the CS-3** (run ngram-hw-002, 4 Dec 2026; 110 x 64 table PEs, 4 PE rows per band, 1,376 rows of 8 words per PE, nearest and farthest PE of a band in turn): 40 of 40 tokens right one by one; back to back at 4,500 cycles all 40
came out and the last one was right (the contents of the others are not checked there); 1,280 of 1,280 requests answered. The run before it (ngram-hw-001, same compiled program) lost two answers of the first tokens: the test sent the
first request right after its uploads, and a launch on one PE overtakes uploads to others on the CS-3 (not in the simulator). With every upload read back first it passes. `tests/test_ngram.py --no-barrier` is the old order. The same holds
for the engine: no token before the uploads have been read back.

**With the hash PEs** (simulator, 21 December 2026; `tests/test_ngram.py`, the commands in its docstring; tables of 6 PE columns and 32 or 48 PE rows): the driver's [token, tag] in, the 16 rows' words out, every token's words compared
with `ref/ngram.py` for the test's head sizes. The text has end-of-text tokens, places fed again with other tokens (back by 1 to 3), messages for the drafting layer (bit 31, dropped) and a new text at position 0 in the middle.

| Pass | Right | Most tokens waiting in a root |
|---|---|---|
| one by one | 36 of 36 | |
| back to back, 6,000 cycles apart | 36 of 36, 22 of 22 with the requests from the north (`--top`) | 1 |
| piled up: the receiver takes nothing after the first token until all the others wait | 36 of 36, 22 of 22 with `--top` | 14 (first root) to 34 (last) |

The root of before passes back to back and fails piled up: a table PE next to its band's root begins an answer while its last one still stands in front of it (the simulator stops there). A hash PE takes 4,807 to 4,850 cycles per
token for its 4 heads. Not run alone: the production size (16 bands of 67 x 109 PEs) and the CS-3 with hash PEs; both run in the whole model.

**Chain.** Root h receives the words of heads 0 .. h - 1 from root h - 1, adds its band's BW words behind them and sends all on. Root 15 sends 16 BW words to the mid row of region 1, where column j takes the words of its 16 dims.

## Where the table lives: on the wafer, 2 bits per value

The choice was between this and exact rows from the host's memory (KL of the table 0 instead of 0.088, about 500 k instead of 130 k positions, but a 1.25 ms round trip per round: about 45 % slower; `plan/table_options.py`, quality in E1).
The wafer was chosen: no host in the token loop. Consequences:
* 8 words per row: 32 indices of 8 bits, each for 4 values; codebooks of 256 x 4 f16 values in the mid PEs of region 1. Everything that improves the table without changing this form is data and may come later: codebooks per
  head, training weighted by use, a gain folded into the codebook.
* 116 k table PEs; the caches of the sparse layers are FP8 and get about 41 k PEs for all 10 layers: 131,072 positions (**model**, `plan/budget.py`; built: 109,392, [qsa.md](qsa.md) section 3).
* Not built: exact rows for the prompt (it recovers a fifth of the loss), and the second, exact pass behind the fast one. Both could be added later.
