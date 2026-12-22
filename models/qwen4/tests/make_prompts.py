"""The chat prompts of ref/chat.py as token ids, for tests/run_wafer.py (whose host has no tokenizer).   python
models/qwen4/tests/make_prompts.py --model M --out prompts.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref.chat import PROMPTS, Chat                     # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    c = Chat(a.model)
    Path(a.out).write_text(json.dumps({n: c.prompt(t, e) for n, (e, t) in PROMPTS.items()}))
    print("written", a.out)
