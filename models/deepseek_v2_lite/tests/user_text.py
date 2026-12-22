#!/usr/bin/env python3
"""The user's message of one prompt of a run's tokens.json, as text (standard library only). It is the long text of the service acceptance (accept_service.sh).

    python3 models/deepseek_v2_lite/tests/user_text.py --model MODEL --tokens models/deepseek_v2_lite/evidence/walk-5d19299/tokens.json --prompt b_32000 > user_32000.txt

A prompt of one user turn is <bos>User: TEXT\\n\\nAssistant: (serve/chat.py). The text of b_32000 is the one that run service-hw-001 used, byte for byte.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.serve.bpe import Tokenizer                             # noqa: E402
from models.deepseek_v2_lite.config import DSV2LITE as C              # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, help="directory with the checkpoint's tokenizer.json")
p.add_argument("--tokens", required=True)
p.add_argument("--prompt", default="b_32000")
a = p.parse_args()
ids = json.loads(Path(a.tokens).read_text())[a.prompt]["prompt"]
head, tail = "User: ", "\n\nAssistant:"
text = Tokenizer(Path(a.model) / "tokenizer.json").decode(ids[1:])
if ids[0] != C.bos or not text.startswith(head) or not text.endswith(tail):
    sys.exit(f"{a.prompt} is not a prompt of one user turn")
sys.stdout.write(text[len(head):-len(tail)])
