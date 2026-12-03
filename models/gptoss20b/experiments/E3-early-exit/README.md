# E3: how early is the next token decided?

Question: could a vocabulary head at the end of region 1 or 2 hand the driver a guess before the result is there?

Method (`exit.py`): the exact (f32) model reads the wafer's own answers (wafer-hw-001, 4,054 tokens); after each layer the checkpoint's final norm and
head are applied to the hidden vector. Share of tokens where that argmax is the token finally chosen:

| After layer | 11 (end of region 1) | 17 (end of region 2) | 19 | 21 | 22 |
|---|---|---|---|---|---|
| chat_lisbon | 0.7 % | 17 % | 37 % | 69 % | 80 % |
| chinese_history | 1.7 % | 12 % | 23 % | 68 % | 78 % |
| code_lru | 1.3 % | 20 % | 44 % | 85 % | 93 % |
| json_tool | 0.2 % | 13 % | 40 % | 85 % | 93 % |
| math_trains | 0.3 % | 30 % | 53 % | 82 % | 86 % |

Result: no. At the end of region 2 the guess is right for 12-30 % of the tokens and saves a quarter of a token time, at most 8 % on mathematics; after layer 21 it
is often right but only two layers are left. The lookup in the conversation itself (docs/design.md section 6d) needs no extra weights: where the last three tokens
occurred before, its guess is right for 42-82 %, where two did 27-59 %, where one did 16-37 %.
