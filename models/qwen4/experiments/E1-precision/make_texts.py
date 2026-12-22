"""Token sequences for compare.py. python make_texts.py --model MODEL --transcripts TRANSCRIPTS --docs FILE --zh FILE
--out texts.json

Replies of another model to the prompts of the Gemma study, in Qwen4's exact chat format (ref/chat.py: nothing
between `</think>` and the reply), and plain text. They must be text the exact model finds
normal: compare.py prints its negative log-likelihood per token, about 1 is healthy. The first version of these texts
had a blank line after `</think>`; the exact model itself was lost on them (3 to 4 nats per token) and every
comparison measured chaos, not rounding.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.ref.chat import Chat, PROMPTS                    # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "transcripts", "docs", "zh", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--tokens", type=int, default=330)
a = ap.parse_args()
c = Chat(a.model)
out = {}
for n in ("chat_lisbon", "code_lru", "chinese_history", "json_tool"):
    head = c.prompt(PROMPTS[n][1], "off")
    text = json.loads((Path(a.transcripts) / f"{n}.json").read_text())["text"].split("<turn|>")[0].strip()
    out[n] = {"ids": (head + c.enc(text))[:a.tokens], "from": len(head) - 1}
out["python_docs"] = {"ids": c.enc(Path(a.docs).read_text())[2000:2000 + a.tokens], "from": 16}
out["plan_zh"] = {"ids": c.enc(Path(a.zh).read_text())[400:400 + a.tokens], "from": 16}
Path(a.out).write_text(json.dumps(out))
for n, v in out.items():
    print(n, len(v["ids"]), "tokens, counted from", v["from"], repr(c.decode(v["ids"][v["from"]:v["from"] + 10])))
