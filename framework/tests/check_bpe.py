#!/usr/bin/env python3
"""framework/serve/bpe.py against the `tokenizers` module (needs it): the repository's own text, code, several scripts, random Unicode.

    python framework/tests/check_bpe.py --tokenizer MODEL/tokenizer.json
"""
import argparse
import random
import sys
import sysconfig
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.serve.bpe import Stream, Tokenizer             # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokenizer", required=True)
p.add_argument("--random", type=int, default=20000)
a = p.parse_args()
from tokenizers import Tokenizer as HF                        # noqa: E402

ours, hf = Tokenizer(a.tokenizer), HF.from_file(a.tokenizer)
lib = Path(sysconfig.get_paths()["stdlib"])
texts = [f.read_text(errors="replace") for f in [*sorted(ROOT.rglob("*.md")), *sorted(ROOT.rglob("*.csl")), *sorted(lib.glob("*.py"))[:80]]]
texts += ["请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。", "I'LL we'd It's DON'T  x\u2019s", "  \n\n \t a\r\n\r\n  b   ", "1234567 ١٢٣٤ ½ x²",
          "Привет, как дела? Ça va?  été", "한국어 テスト ไทย हिन्दी עברית العربية", "🙂👩‍👩‍👧 e\u0301 \u200b|\u00a0|\x1c|\x1f", "a//b\n//c  ///\r\n/", ""]
rng = random.Random(1)
known = [c for c in map(chr, range(0x30000)) if unicodedata.category(c) not in ("Cn", "Cs", "Co")]
common = " \n\r\t/'sStTdDmMlLvVeErR0123456789.,;:!?()[]{}<>|#@abcXYZéßñ中文"
for _ in range(a.random):
    n = rng.randrange(1, 40)
    texts.append("".join(rng.choice(known) if rng.random() < 0.3 else rng.choice(common) for _ in range(n)))
t, bad, chars = time.time(), 0, 0
for x in texts:
    ids, want = ours.encode(x), hf.encode(x, add_special_tokens=False).ids
    s = Stream(ours)
    back = "".join(s.push([i]) for i in ids) + s.flush()
    chars += len(x)
    if ids != want or ours.decode(ids) != hf.decode(want, skip_special_tokens=False) or back != ours.decode(ids):
        bad += 1
        if bad <= 5:
            k = next((i for i, (u, v) in enumerate(zip(ids, want)) if u != v), min(len(ids), len(want)))
            print("differs:", repr(x[:80]), "token", k, ids[k:k + 4], want[k:k + 4])
print(f"{len(texts)} texts, {chars} characters, {bad} differ ({time.time() - t:.0f} s for both)")
sys.exit(bool(bad))
