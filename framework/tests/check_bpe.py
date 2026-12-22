#!/usr/bin/env python3
"""framework/serve/bpe.py against the `tokenizers` module (needs it): the repository's own text, code, many scripts, random Unicode, and the decoder fed one id at a time.

    python framework/tests/check_bpe.py --tokenizer MODEL/tokenizer.json [...]

Across interpreters (the cluster's user node has Python 3.11 and no `tokenizers`): every code point in five surroundings, as one digest of the ids per text.

    python framework/tests/check_bpe.py --tokenizer MODEL/tokenizer.json --write IDS.json      # where `tokenizers` is: its ids
    cs_python framework/tests/check_bpe.py --tokenizer MODEL/tokenizer.json --read IDS.json    # anywhere: framework/serve/bpe.py's, compared
"""
import argparse
import hashlib
import json
import random
import sys
import sysconfig
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.serve.bpe import Stream, Tokenizer             # noqa: E402

SCRIPTS = [
    "请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。", "丝绸之路" * 300, "他说：“你好！”（笑）……《红楼梦》第１２３回　全角", "東京都で、ひらがなとカタカナ。㐀㐁龦龧𠀀",
    "한국어 테스트 ไทยไม่มีเว้นวรรค हिन्दी में עברית العربية ქართული ᏣᎳᎩ Ⴀⴀ ᲐẞḀ", "Привет, как дела? Ça va?  été Ελληνικά Հայերեն",
    "I'LL we'd It's DON'T  x’s", "  \n\n \t a\r\n\r\n  b   ", " ", "   ", "\n", "\r\n ", "a \n", "a\t", "　 　a", "x y z\x85w  ",
    "1234567 ١٢٣٤ ½ x² Ⅷ ① 一二三 3.14e-5", "🙂👩‍👩‍👧 é ​| |\x1c|\x1f|\x00", "a//b\n//c  ///\r\n/ -----" + "-" * 500, "!" * 37 + " ?!", ""]


def texts(special, n_random):
    lib = Path(sysconfig.get_paths()["stdlib"])
    out = [f.read_text(errors="replace") for f in [*sorted(ROOT.rglob("*.md")), *sorted(ROOT.rglob("*.csl")), *sorted(lib.glob("*.py"))[:80]]] + SCRIPTS
    out += [f"a{s}b {s}\n{s}{s} {s[:-1]}" for s in special]
    rng = random.Random(1)
    known = [c for c in map(chr, range(0x30000)) if unicodedata.category(c) not in ("Cn", "Cs", "Co")]
    common = " \n\r\t/'sStTdDmMlLvVeErR0123456789.,;:!?()[]{}<>|#@abcXYZéßñ中文，。“”　"
    out += ["".join(rng.choice(known) if rng.random() < 0.3 else rng.choice(common) for _ in range(rng.randrange(1, 40))) for _ in range(n_random)]
    return out + ["".join(rng.choice(known) for _ in range(rng.randrange(1, 60))) for _ in range(n_random // 4)]


def check(file, n_random) -> int:
    from tokenizers import Tokenizer as HF
    ours, hf, t, bad, chars = Tokenizer(file), HF.from_file(file), time.time(), 0, 0
    todo = texts(ours.special, n_random)
    for x in todo:
        ids, want = ours.encode(x), hf.encode(x, add_special_tokens=False).ids
        s = Stream(ours)
        back = "".join(s.push([i]) for i in ids) + s.flush()
        chars += len(x)
        if ids != want or ours.decode(ids) != hf.decode(want, skip_special_tokens=False) or back != ours.decode(ids):
            bad += 1
            if bad <= 5:
                k = next((i for i, (u, v) in enumerate(zip(ids, want)) if u != v), min(len(ids), len(want)))
                print("differs:", repr(x[:80]), "token", k, ids[k:k + 4], want[k:k + 4])
    print(f"{file}: {len(todo)} texts, {chars} characters, {bad} differ ({time.time() - t:.0f} s for both)", flush=True)
    return bad


def code_point_texts():
    """Every code point from U+0020 to U+323AF except surrogates, 200 at a time in five surroundings, and the scripts above."""
    cps = [c for c in range(0x20, 0x323B0) if not 0xD800 <= c < 0xE000]
    out = []
    for i in range(0, len(cps), 200):
        chunk = "".join(map(chr, cps[i:i + 200]))
        out += [chunk, " ".join(chunk), "a" + "b ".join(chunk), "".join(f"x{c}1 " for c in chunk), "\n".join(c * 3 for c in chunk)]
    return out + SCRIPTS


def digests(encode):
    return [hashlib.sha256(json.dumps(encode(x)).encode()).hexdigest()[:16] for x in code_point_texts()]


def across(file, write, read) -> int:
    if write:
        from tokenizers import Tokenizer as HF
        hf = HF.from_file(file)
        got = digests(lambda x: hf.encode(x, add_special_tokens=False).ids)
        Path(write).write_text(json.dumps(dict(tokenizer=Path(file).name, python=sys.version.split()[0], digests=got)))
        print(f"{write}: {len(got)} texts of `tokenizers`")
        return 0
    want = json.loads(Path(read).read_text())["digests"]
    got = digests(Tokenizer(file).encode)
    bad = sum(u != v for u, v in zip(got, want)) + abs(len(got) - len(want))
    print(f"{file}: {len(got)} texts, Python {sys.version.split()[0]} (Unicode {unicodedata.unidata_version}), {bad} differ from {read}")
    return bad


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", required=True, nargs="+")
    p.add_argument("--random", type=int, default=20000)
    p.add_argument("--write", help="write the ids of `tokenizers` for the code-point texts (one --tokenizer)")
    p.add_argument("--read", help="compare framework/serve/bpe.py with ids written by --write (one --tokenizer)")
    a = p.parse_args()
    if (a.write or a.read) and len(a.tokenizer) != 1:
        p.error("--write and --read take one --tokenizer")
    if a.write or a.read:
        sys.exit(bool(across(a.tokenizer[0], a.write, a.read)))
    sys.exit(bool(sum(check(f, a.random) for f in a.tokenizer)))
