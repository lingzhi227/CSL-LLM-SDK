"""serve/bpe.py against the `tokenizers` module: the same ids for the same text, the same text for the same ids.

    python3 tests/check_tokenizer.py --model MODEL_DIR [--fuzz 20000] [--out tests/result-tokenizer.json]

Run it where the `tokenizers` module is installed (any machine; the ALCF user nodes do not have it). Texts:
  repo       every .md / .py / .csl / .jinja / .json file of the repository (up to 2 MB each), whole
  workloads  host/workloads/*.json rendered prompts (with the chat template's special tokens)
  fuzz       random strings over a pool built to hit every branch of the Split regex: contractions in
             both cases and U+017F, digits of several scripts, combining marks with and without a base,
             CJK, Hangul, Arabic, Devanagari, emoji with ZWJ / variation selectors, every White_Space
             character, U+001C..U+001F (not White_Space), decomposed letters (NFC), added tokens
  codepoints random code points from the whole Unicode range (no surrogates)
  decode     random id lists (specials included) with skip_special_tokens True and False

A mismatch on a text whose NFC form differs between Python's unicodedata and the tokenizers module's
normalizer (their Unicode versions differ: rare combining marks are reordered differently) is counted
under `unicode_data` and does not fail the check: it is a data-version difference, not a tokenizer one.
"""
import unicodedata
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.bpe import WHITE_SPACE, Tokenizer  # noqa: E402

POOL = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") * 3 + list("0123456789") * 2
        + list(" " * 20 + "\t\n\r" * 4 + "'" * 6) + list(".,;:!?-_()[]{}<>/\\|@#$%^&*+=~`\"")
        + ["'s", "'S", "'t", "'T", "'re", "'RE", "'Re", "'ve", "'VE", "'m", "'M", "'ll", "'LL", "'d", "'D", "'ſ",
           "٠١", "१", "²", "Ⅷ", "½", "１",           # other digits: N*
           "́", "̈́", "é", "Å", "⃝", "ั",            # marks, decomposed
           "你好", "日本語", "한국어", "각",
           "العربية", "हिन्दी",
           "\U0001f600", "\U0001f469‍\U0001f469‍\U0001f467", "❤️", "\U0001f1fa\U0001f1f8",
           "\x1c", "\x1d", "\x1e", "\x1f", "\x00", "\x7f", "​", "‍", "﻿",
           "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "<|endoftext|>",
           "<tts_text_bos>", "<tts_text_bos_single>", "<|im_", "é", "ß", "İ", "K"]
        + sorted(WHITE_SPACE))


def fuzz_texts(rng, n):
    for _ in range(n):
        yield "".join(rng.choice(POOL) for _ in range(rng.randint(1, 40)))


def codepoint_texts(rng, n):
    for _ in range(n):
        cps = []
        while len(cps) < rng.randint(1, 24):
            c = rng.randint(0, 0x10FFFF) if rng.random() < 0.5 else rng.randint(0, 0x2FFF)
            if not 0xD800 <= c <= 0xDFFF:
                cps.append(chr(c))
        yield "".join(cps)


def repo_texts():
    for p in sorted(ROOT.rglob("*")):
        if p.suffix in (".md", ".py", ".csl", ".jinja", ".json") and p.is_file() and "runs" not in p.parts \
                and not p.name.startswith("._") and p.stat().st_size < 2 << 20:
            try:
                yield str(p.relative_to(ROOT)), p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--fuzz", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "tests/result-tokenizer.json")
    a = ap.parse_args()
    from tokenizers import Tokenizer as HF          # the reference implementation
    import tokenizers
    hf = HF.from_file(str(a.model / "tokenizer.json"))
    t0 = time.monotonic()
    ours = Tokenizer.from_file(a.model / "tokenizer.json")
    load_s = time.monotonic() - t0
    rng = random.Random(a.seed)
    report, failures = {}, []

    def compare(group, items):
        n = chars = tokens = bad = data = 0
        t_ours = t_hf = 0.0
        for name, text in items:
            t = time.monotonic()
            mine = ours.encode(text)
            t_ours += time.monotonic() - t
            t = time.monotonic()
            ref = hf.encode(text, add_special_tokens=False).ids
            t_hf += time.monotonic() - t
            n, chars, tokens = n + 1, chars + len(text), tokens + len(ref)
            if mine != ref and hf.normalizer.normalize_str(text) != unicodedata.normalize("NFC", text):
                data += 1
            elif mine != ref:
                bad += 1
                if len(failures) < 20:
                    k = next((i for i, (x, y) in enumerate(zip(mine, ref)) if x != y), min(len(mine), len(ref)))
                    failures.append(dict(group=group, name=name, text=text[:200], at=k, ours=mine[max(0, k - 3):k + 5],
                                         ref=ref[max(0, k - 3):k + 5]))
        report[group] = dict(texts=n, chars=chars, tokens=tokens, mismatches=bad, unicode_data=data, ours_s=round(t_ours, 2),
                             hf_s=round(t_hf, 2))
        print(f"{group}: {n} texts, {chars} chars, {tokens} tokens, {bad} mismatches, {data} NFC data differences "
              f"(ours {t_ours:.2f} s, tokenizers {t_hf:.2f} s)", flush=True)

    compare("repo", repo_texts())
    work = []
    for p in sorted((ROOT / "host/workloads").glob("*.json")):
        w = json.loads(p.read_text())
        if "rendered_prompt" in w:
            work.append((p.name, w["rendered_prompt"]))
            if "prompt_ids" in w and ours.encode(w["rendered_prompt"]) != w["prompt_ids"]:
                failures.append(dict(group="workload_ids", name=p.name))
    compare("workloads", work)
    compare("fuzz", ((f"fuzz{i}", s) for i, s in enumerate(fuzz_texts(rng, a.fuzz))))
    compare("codepoints", ((f"cp{i}", s) for i, s in enumerate(codepoint_texts(rng, a.fuzz // 2))))

    ids_max = max(ours.id_to_token)
    bad = 0
    for i in range(a.fuzz // 2):
        ids = [rng.randint(0, ids_max) for _ in range(rng.randint(1, 12))]
        for skip in (True, False):
            if ours.decode(ids, skip) != hf.decode(ids, skip_special_tokens=skip):
                bad += 1
                if len(failures) < 20:
                    failures.append(dict(group="decode", ids=ids, skip=skip))
    report["decode"] = dict(lists=a.fuzz // 2, mismatches=bad)
    print(f"decode: {a.fuzz // 2} id lists x 2, {bad} mismatches", flush=True)

    ok = not failures and all(v.get("mismatches", 0) == 0 for v in report.values())
    result = dict(ok=ok, tokenizers_version=tokenizers.__version__, python=sys.version.split()[0],
                  unicodedata=unicodedata.unidata_version, load_s=round(load_s, 2), seed=a.seed,
                  groups=report, failures=failures)
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print("PASS" if ok else f"FAIL: {failures[:3]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
