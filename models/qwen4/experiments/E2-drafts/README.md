# E2: how many tokens per round does the official drafting layer bring?

On the model's own greedy replies (`ref/generate.py`), exact weights: `python accept.py --model MODEL --own OWN --out result.json --depth 4 --most 300`. `accept.py`: from every position of a reply a chain of drafts, each from the one before; `E(k)` = mean tokens per round with k drafts.

**The norm of the input streams.** Published engines differ: llama.cpp normalises each of the four streams by itself, SGLang and vLLM all 4 x 2,048 values together. `norms.py`, two replies (chat_lisbon, code_lru; 242 positions;
4 December 2026):

| Norm | 1st draft right | 2nd, if the 1st was | 3rd | 4th | tokens per round, 4 drafts | negative log-likelihood of the 1st draft (chat, code) |
|---|---|---|---|---|---|---|
| per stream | 195 / 242 | 82 / 195 = 0.42 | 20 / 82 = 0.24 | 2 / 20 | 2.24 | 1.317, 0.245 |
| **all together** | 196 / 242 | 104 / 196 = 0.53 | 32 / 104 = 0.31 | 6 / 32 | 2.40 | 1.443, 0.263 |

The first draft is as good either way (its likelihood even a little better per stream), the longer chains are better with one norm. It is also what the weight's shape (8,192) and two of three engines say. `ref/model.py` has it since
then. Two texts are few; `accept.py` on all five replies follows (the first run of it, with the norm per stream, gave 2.0 chat, 2.2 Chinese, 2.8 code, 2.96 JSON).
