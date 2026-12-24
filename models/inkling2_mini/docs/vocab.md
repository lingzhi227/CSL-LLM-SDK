# Vocabulary blocks and token loop: specification

Two blocks of PEs, the *embedding* and the *head*, a *driver* PE that holds the prompt and runs the loop, and a *lookup* line that proposes guesses. Background: `design.md` sections 3 and 8. The last section says what was built (colours, queues, cycles, bytes, host side). This file fixes shapes and protocol; colours, queues, tasks and buffers are the implementer's.

## Shapes

One *strip* of PEs at the wafer's right edge, x = 701 .. 754, all 1,170 rows (`design.md` section 2), in the manner of Gemma 4's: 48 columns of *table PEs*, a pick column, a lookup column, up to 4 columns to spare. One row, `yd`, is special: the driver in the lookup column, 48
*edge PEs* below the tables; the pick column's PE there only passes the winners on to the driver. Every other row r holds the tokens T r .. T r + T - 1 (T = 172; 1,169 rows are enough for 201,024 tokens), a table PE in column c the hidden values 48 c .. 48 c + 47 of these tokens **of both tables**: 48 x 172 x 2 x f16 = 33 KB.
Tests: H = 48 hidden values x few columns, a few rows, T = 4 .. 16.

Both tables have 201,024 rows x 2,304 values, BF16, stored as f16 2^k (exact, `experiments/E0-formats`). The embedding rows are stored after their norm, `norm_weight * row / rms(row)`, rounded to f16 2^k.

The regions' stream lines (145 PEs: 144 times 16 hidden values and the root PE in the middle) lie along the wafer's x, far from the strip. Between them and the strip the hidden vector goes as *one serial stream* of 1,152 words (2,304 f16, hidden order 0 .. 2303) behind a tag word, on one
color along one row between the bands of regions. 1,200 cycles more per token, out of 950,000: not worth 145 parallel ways.

* *Entry line*: 145 PEs in that row, under the first region's stream line (local index i = 0 .. 144 as `cell_y` / YC of `gen/region.py`, along x in one or the other direction: a parameter). All of them receive the whole stream (a multicast along the line) into memory.
  PE i makes the bundle `[tag | S[6][16] f32]`, 97 words, with slot 5 = its 16 values x 2^-k, all other slots 0, and sends it to its stream PE. The PE at the root's place sends `[tag | 96 zeros]`. (Slot 5 is the current sum: the first attention block normalises it and makes it state 0.)
* *Exit line*: 145 PEs under the last region's stream line. PE i receives the bundle of its stream PE (97 words; the root's PE receives the root's, `[tag | G 48]` in 97 words), makes its 16 values of the head's input, and the line sends them one after the other into one stream `[tag | 1,152 words]` to the edge PEs of the strip. Hop by hop (`csl/relay.csl`): every PE sends its own 8 words first and then
  passes on what comes from behind, so the words of the PE next to the strip are the first in the stream: hidden order if the line goes away from the strip, groups of 8 words in the opposite order if it goes towards it (as on the wafer). The edge PEs put the groups right. A position whose tag says "no result" (bit 26) ends here: nothing is sent.
  The head's input: x = f16(w * u), u = sum over the slots of p_j S_j, p the softmax of the last mixing. **The last region's stream PEs make u** (a run-time kind of block in `csl/stream.csl`, mine) and put it in slot 5 of the bundle; the exit PE multiplies by `norm.weight` (16 constants from the host) and rounds. The factor of the norm and the soft cap do not change which logit is the largest.

## Embedding

1. The driver sends `[token | tag]` (2 words) to all table PEs.
2. The row that owns the token puts its 48 values into a reduce along the column (the other rows zeros, or they only pass on), root: the edge PE in row `yd`.
3. The 48 edge PEs send the 2,304 values one after the other, behind the tag, to the entry line.
4. Back-pressure only: the next token may come at any time; a wave of 8 tokens must flow. A position every 10,000 cycles is enough.

**Slots for pictures** ([images](images.md)). Behind its tables every table PE has 32 slots of 48 values (`NI`; 3,072 bytes): 32 x 1,169 = 37,408 vectors that are no token's. Their ids follow the vocabulary's: row y's first one is `Vocab.slot(y)`. In step 2 the row
that owns the slot answers like the row that owns a token. The host fills slots (`Strip.put_vectors`) before the prompt that names them goes to the driver; the vector is stored as f16 x 2^-k like the embedding's rows, so the entry line needs nothing new. The slots are a ring: a prompt's vectors must go in with one call.

## Head

1. The 48 edge PEs receive the stream `[tag | 1,152 words]`; each takes its 24 words and sends them up and down its column.
2. Table PE: T partial logits, f16 x f16 + f32 (`csl/lib/products.csl`).
3. Reduce along the row, 48 columns: T sums at the row's pick PE, which folds them to the largest (lower token id wins a tie; tokens >= 200,058 do not count).
4. The rows' winners are reduced along the pick column to one `[value, token]` at the driver.

The sums' partial order must be a fixed function of the layout, so that a numpy twin can repeat it bit for bit. The driver also logs the winner's logit and the runner-up's, if that is cheap (wanted for the token gate: a step's margin); a first version may log the winner's value only.

## Waves and tags

Tag bits: 0 - 19 position, 20 - 21 pass (0 here), 22 - 25 positions of the wave minus 1, 26 no result wanted. Every position of a wave carries the same n. The regions behind take a wave of at most 8 positions (6 for prompts).
A position is identified by its number: if a position is fed again (after a wrong guess), caches and histories overwrite what was there. Nothing else has to be taken back. Waves are worked on strictly in the order they were sent.

## Driver

As the Gemma 4 engine's driver, but with waves. The host writes a prompt, starts a turn, and reads a log; it is not in the loop.

* Prompt: tokens in waves of `WP` (run-time, 1 .. 8), all but the last token of the prompt without a result.
* Decoding: a wave is the next token and `g` guesses behind it. Result k belongs to the k-th position that wanted a result. Let the wave be w0 = the known token, g1 .. gm. r0 is the next token of the text. If g1 = r0, r1 counts too, and so on. After the first difference the following results of the wave are
  discarded when they come, and the next wave, starting at the position behind the last right one, is sent *at once*, without waiting for them. With a full match it starts when the last result is in.
* Guesses: m = what the lookup offers, at most `GM` (run-time, 0: plain decoding, the output must not depend on it); doubles after a hit, falls to 1 after a miss.
* Ends: stop tokens (a short run-time list), the turn's largest number of new tokens, the host's stop word; the last token of a turn is not fed. Prompts longer than the buffer are split by the host into turns without output.
* Log: per result token id, logit, time stamp; counters (waves, guesses fed, guesses right). Reading must be safe while the loop runs (a count that is written last; the host reads again after `done`).
* A conversation goes on: the host gives every turn the position of its first token and the two tokens before it (for the guesses); the driver says where the next turn starts. To go back to an earlier position is to give that one.

## Lookup

A column of P = 256 PEs keeps the conversation's tokens, 262,144 of them (a few hundred in tests), and answers where the last 3 (2, 1) tokens occurred before: the longest match, of those the latest place. Then the driver asks what followed there, up to 7 tokens. If fewer are known behind that place, the text between it and the
end is taken to repeat (this is what finds runs and short circles). The text is dealt out in blocks of 64 tokens, block b to PE b mod P: so a question costs known / P steps at every length of the text, not a PE's whole memory. Answers are a maximum over the column (`framework/csl/lib/reduce_op.csl`), not a chain of comparisons.

## Tests (simulator, bit for bit)

* Embedding alone, head alone, small shapes, against a numpy twin; ties, the last tokens, tokens >= the number that counts.
* The loop closed with a stand-in for the regions (`csl/echo.csl`): a row of PEs between the entry line and the exit line that takes the bundles and gives them back, in order and a while later, with the 16 values of slot 5 turned by a number of places that depends on the position. Turn by turn: prompts of several lengths, plain decoding and guesses
  give the same text; guesses right, wrong at every place, none; stop token; largest length; a second turn; going back.

## As built

| | |
|---|---|
| `csl/table.csl` | 48 values of T tokens, both tables |
| `csl/edge.csl` | special row: root of the embedding's column reduce, part of the stream out; the head's input up and down the column |
| `csl/entry.csl`, `csl/exit.csl` | the two lines under the stream lines |
| `csl/relay.csl` | module: a line strings its PEs' words together |
| `csl/pick.csl` | a row's best [logit, token, runner-up], and the tournament along the column |
| `csl/driver.csl`, `csl/lookup.csl` | the loop; the text |
| `csl/echo.csl` | test only |
| `gen/vocab.py` | `Vocab`, `Line`; alone for the simulator; `--production` for the link check |
| `ref/vocab_engine.py` | twins: `Strip` (bundles, logits, pick), `find`, `Driver` (turns: tokens, waves, counters) |
| `host/engine.py` | `Tables` (from the checkpoint), `Strip` (load, turns, counters, log, `state()`), `Engine` (serving layer) |
| `tests/` | `test_vocab.py`, `test_loop.py`, `time_vocab.py`, `make_vocab.py` |

**Placing it.** `Vocab(H, x0, height, yd, nt, entry, exit_, look, xt, hold)`. `Line(x, step, y, region, c)`: column of local index 0, direction, row, the side on which the region lies, the bundles' colour (chosen by the wafer generator's ways). `production()` is the place on the wafer: strip from x = 701, yd = 876, entry line x = 539 .. 683 in
row 875 (region to the NORTH), exit line x = 486 .. 630 in row 878 (region to the SOUTH). A stream whose line is not in row yd turns in column xt (default: the last one before the strip). `header()` goes above the layout, `tiles(dir)` into it; `passes()` are the PEs left of the strip that streams only pass: they need (idle) code before
`routes()`. The lines' own routers send and take the bundles; the way from there to the stream line is the wafer generator's. `busy()` gives the colours left of the strip, `hold` takes those that others use there. Nothing is turned or mirrored except the lines' direction.

**Colours** (production; 0 - 19, reused where PEs differ): token 10, head's input down the column 11, embedding's column tree 14, 15, 0, 1 (segments of 34), row chain 2, 3, edge PEs' line 4, 5, exit line 10, 11, pick column 0, 11, 14, 15, 18, 19, questions 1, answers 2, 3; the streams take what the bundles' colours leave (entry 19, exit 18 when
the bundles have 18 and 19). At most 6 colours on a PE.

**Queues** (input / output / microthreads, each bound once): table 5 / 2 / 4, edge 5 / 2 / 5, pick 4 / 1 / 5, driver 4 / 2 / 4, lookup 3 / 1 / 2, entry 1 / 1 / 2, exit 2 / 1 / 2. One task per asynchronous operation.

**Orders that the twin repeats.** Logits: 48 products in the order of the values, one rounding per addition, then along the row from the west (the PE's own sum plus what comes). A token's embedding: f16 exact through the reduce (-0 becomes 0), times 2^-k in the entry PE. Maximum: the lowest token of equal logits; the runner-up is the second largest
logit of all tokens that count, so equal to the first after a tie.

**What the logged logits are.** Sums of stored head rows (2^kh, kh = 15 for this checkpoint) times x = f16(w u): the model's logit before its cap is that times 2^-kh times the last norm's factor 1 / rms(u), which nobody sends to the driver. So the margin (logit less runner-up) is right up to a factor of the position that the host does not know.
If the token gate wants it in the model's units, the last region's root PE has the factor (r_u of the last mixing): it would travel in the root's bundle and needs a word in the stream.

**Host protocol.** `Strip.load`: `w` of the table PEs, `ctl` (first token, column, number of the lookup PE, offsets in the streams: what the PEs of one program differ in), `c32` of both lines. Then `f_init`. A turn: `prompt`, then `ctl` = [halt 0, tokens, max_new, position, token before, the one before that, positions of a prompt's wave, most guesses,
4 stop tokens or 0xFFFFFFFF, tag bits of the first position: make a snapshot or go back to it ([the way back](pool.md#the-way-back)), number of the turn], then `f_run` (the driver starts only at a new number: the image encoder has the same launch function). Poll `cnt` = [results that came, tokens generated, done, TSC at the start, waves, guesses fed, guesses right, position of the next turn, TSC at the end]; `log`, 4 words per token [token, logit, runner-up's logit, TSC], a ring of 1,024, is written before the count. Writing 1 to `ctl[0]` ends the turn
with its next token. max_new = 0: nothing comes back, the turn is over when the last token has left the driver. `Strip.state()` says who has done how much, when a turn does not end;
`Engine` gives a turn up after 120 s without a new token. A host that was away for more than a log's length fetches the overwritten tokens from the lookup column (`Strip.read_text`); only their time stamps are lost.

**Service**: `serve/` (chat format, server, launcher `serve/bin/inkling`); tests without a wafer `tests/check_chat.py`, `tests/check_service.py`.

**Bytes** (link check of the production program, `tools/build.sh --link`, T = 172; of 49,152, the rest is stack): table 39,440 (33,024 of them tables), driver 40,928 (prompt 4,096 tokens, log 1,024 entries), edge 10,384, lookup 10,112, entry 9,600, pick 7,824, exit 5,264. The fullest PE keeps 8,224 for its stack.

**Cycles, measured in the simulator** (`tests/time_vocab.py`; `test_loop.py --turns halt --trace` for the last two lines)

| | |
|---|---|
| table PE: head's input in to its 172 sums made (48 products each) | 4,593 |
| table PE: token in to its 48 values on the way | 120 |
| pick PE: 172 sums in to its best | 775 |
| pick column, per step of the tournament | about 115 (30 rows: 1,275) |
| full width (48 table columns, lines of 145), 7 rows of 8 tokens, stand-in without delay: token to next token, embedding and head | 7,240 without guesses; 2,500 - 3,400 from result to result inside a wave |
| the same with two columns, 59 rows of 172 tokens | 9,140; 5,000 inside a wave |
| driver: result in to the next wave or question | about 250 |
| lookup PE: per token it holds, and per block | 12, 30 |

**One token in production, estimated** with the CS-3's costs of `framework/gen/collectives.py` (about half of it are the 876 rows above yd): the full-width figure above 8,000 (7,240 x 1.1), token up the column 2,000, embedding's tree 2,700, head's input up the column 2,000, 164 more tokens per row 4,500, tournament of 876 rows 5,000 (26 steps
and the way): **about 24,000 cycles** from the driver's token to its next decision without the regions, 2.5 % of a token's 950,000. A question to the lookup column adds 2,000, the second one 2,000, and 12 cycles per 256 tokens of text (1,000 at 20,000 tokens, 12,300 when it is full).
The slowest stage takes about 6,000 cycles per result (table PE) and about 4,000 per fed token (embedding's tree and the streams), so waves flow faster than the regions can follow.

**Where they go, and what would cut them (not built).** CS-3 cycles, part by part, from the cost model and the measured parts (so a second estimate, a little below the one above):

| on the way of one token | now | could be | how |
|---|---|---|---|
| token up the column (50 + 876 hops) | 2,280 | 1,600 | special row in the middle of the strip (yd = 585), streams along one of its spare columns |
| embedding's tree, 876 rows | 2,770 | 2,000 | the same |
| edge PEs' stream (1,153 words), way, entry PE | 1,930 | 1,640 | four streams of 288 words (-970); the way to the middle row costs 680 more |
| exit line (145 PEs, latency-bound), way | 2,060 | 1,410 | the same: -1,330, +680 |
| head's input up the column | 2,110 | 1,430 | middle row |
| 48 products for 172 tokens | 4,600 | 4,600 | nothing without more PEs: 4,128 is what 2 products per cycle take |
| sums along the row | 830 | 830 | |
| largest of 172 | 775 | 350 | a fixed descriptor per level, loaded before the start |
| tournament: 26 steps of 120, and the way | 5,160 | 2,900 | no time stamps in the step (28 of its 88 cycles between the last word in and the first one out), four levels of 6 instead of three of 9 (17 - 19 steps), middle row |
| driver | 250 | 250 | |
| **sum** | **22,800** | **17,000** | products and ways alone are 12,000 |
| with guesses: one or two questions | 2,000 each | 950 | the tree that the framework has instead of the chain along the lookup column |

Smaller pieces of the 172 sums do not pay: every piece starts its 48 columns anew (about 10 cycles each), four pieces cost 1,400 and save 900 in the row and the fold. Sending the head's input on while it comes (instead of storing the stream in the edge PEs) saves about 100: the column that gets the last words has the same
products to make. Asking for guesses earlier: after a wave that was right to its end the next question is known but for the token that the last result brings; if that is the one the text had there, the answer could be ready (saves both questions); after a miss it cannot, and a wave without a guess would lose more than the 2,000 - 4,000
cycles that the question takes.
Worth its lines: the tournament and the fold (`csl/pick.csl`, a constant in `gen/vocab.py`: -1,800) and the lookup's tree (one argument: -1,050 per question): together 0.2 - 0.4 % of a token. The middle row and the four streams bring another 4,000 (0.4 %) for a change of geometry.

**Verified** (simulator, SDK 2.10.1, all bit for bit, exit 0): `test_vocab.py` with variant A (2 columns, 8 tokens per row, 10 rows), variant B (4 columns, 5 tokens, 14 rows) and a tall strip (`--nt 4 --height 100 --yd 10`: the embedding's two-level tree, all three levels of the tournament; small strips have neither); `test_loop.py` with variants A and B. The loop test's text was chosen so that waves of 7 guesses fail at every place once and succeed once, and a stop token comes with 6
results under way; tokens, logits, runner-ups and the counters of waves, guesses and right guesses equal the twin's. `Tables` was run on the real checkpoint for 688 tokens: the head's rows are exact, the embedding's largest value is 48. Since then the strip has run on the CS-3 as part of the whole model at its full height ([results](results.md)).

