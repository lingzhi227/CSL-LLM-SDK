#!/usr/bin/env python3
"""B1, step 1 (login node, seconds): the prompts of SPEED-Bench's qualitative split as GPT-OSS tokens.      python gpu/draft_prompts.py SPEED-BENCH-DIR MODEL-DIR out.json [per category]

Only the first turn of a conversation.  Prompts that the data set hides ("FULL BENCHMARK DATA SHOULD BE FETCHED ...") are left out and counted.  From every category the first `per category` that are left; the odd ones choose the experts
(`use: choose`), the even ones are judged (`use: judge`), so that no prompt does both."""
import collections
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

src, model, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 40
tok = AutoTokenizer.from_pretrained(model)
rows, hidden, have = [], collections.Counter(), collections.Counter()
for r in pq.read_table(next(Path(src).glob("qualitative/*.parquet"))).to_pylist():
    text = r["turns"][0]
    if "FULL BENCHMARK DATA SHOULD BE FETCHED" in text:
        hidden[r["category"]] += 1
        continue
    if have[r["category"]] >= n:
        continue
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True, return_dict=False)
    rows.append(dict(id=r["question_id"], category=r["category"], source=r["source"], use="judge" if have[r["category"]] % 2 == 0 else "choose", prompt=[int(x) for x in ids]))
    have[r["category"]] += 1
json.dump(dict(what="SPEED-Bench qualitative, first turns, GPT-OSS chat format, reasoning effort medium (the template's default)", prompts=rows), open(out, "w"))
print("prompts", dict(have), "hidden and left out", dict(hidden), "longest", max(len(r["prompt"]) for r in rows), "tokens, all", sum(len(r["prompt"]) for r in rows))
