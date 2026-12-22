#!/bin/sh
# Acceptance of the running service (ALCF node, after `deepseek status` says ready): a chat of five turns with code, one in Chinese, one about a document of
# 16,000 tokens, then tests/check_service.py (a client that leaves, tools, special tokens, the checkpoint ...) against the same server. Ends with the
# number of checks and of failed ones. The answers are for the reader; the tokens are judged by tests/gate.py on the server's record.
#   deepseek start --record $PWD/OUT/record.jsonl                     (mkdir OUT first; $PWD: the server runs elsewhere)
#   sh models/deepseek_v2_lite/tests/accept_service.sh OUT LONG_TEXT.txt
# LONG_TEXT.txt: the user message of a 32,000-token prompt of tests/make_long.py; three notes with codes at 10 %, 50 % and 90 % of its text,
# then "---" and the question. Its first, middle and last part are used, which hold the notes. Settings as for `deepseek` (serve.env or environment).
set -eu
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd)
[ -f "$root/serve.env" ] && . "$root/serve.env"
g=$here/../serve/bin/deepseek
out=$1; mkdir -p "$out"
PYTHONPATH=$root "${DEEPSEEK_PYTHON:?}" - "${DEEPSEEK_MODEL:?}/tokenizer.json" "$2" "$out/document-text.txt" <<'PY'
import sys
from framework.serve.bpe import Tokenizer
tok, src, out = Tokenizer(sys.argv[1]), open(sys.argv[2], encoding="utf-8").read(), sys.argv[3]
text, question = src.rsplit("\n\n---\n", 1)
n = int(len(text) * 16000 / len(tok.encode_text(text)) / 3)          # characters of each part
mid = (len(text) - n) // 2
doc = "\n\n[...]\n\n".join((text[:n], text[mid:mid + n], text[-n:])) + "\n\n---\n" + question
codes = [c for c in ("7319-KESTREL", "2846-JUNIPER", "9053-MARLIN") if c in doc]
print(f"document: {len(tok.encode_text(doc))} tokens, with the codes {codes}")
open(out, "w", encoding="utf-8").write(doc)
assert len(codes) == 3
PY
for c in chat chinese document; do
  rm -f "$out/$c.jsonl"
  sed "s|@DOCUMENT|@$out/document-text.txt|" "$here/chats/$c.txt" > "$out/$c-turns.txt"
  "$g" chat --script "$out/$c-turns.txt" --max 1500 --json "$out/$c.jsonl" | tee "$out/$c.txt"
done
[ -f "$out/record.jsonl" ] && set -- --record "$out/record.jsonl" || set --
(umask 077; "$g" key > "$out/key")
"$DEEPSEEK_PYTHON" "$here/check_service.py" --model "$DEEPSEEK_MODEL" --url "http://127.0.0.1:$("$g" port)" --key-file "$out/key" "$@" \
  --chats "$out/chat.jsonl" "$out/chinese.jsonl" "$out/document.jsonl" | tee "$out/checks.txt" || true
rm -f "$out/key"
"$g" status | tee "$out/status.txt"
grep -A 20 ' checks, ' "$out/checks.txt"
grep -q ' checks, 0 wrong' "$out/checks.txt"
