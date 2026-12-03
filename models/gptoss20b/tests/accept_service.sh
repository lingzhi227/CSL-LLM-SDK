#!/bin/sh
# Acceptance of the running service (ALCF node, after `gptoss start` says ready): two conversations with several turns each, the second with a
# 30,000-token text in its first message, then a tool call and a plain completion over the API. Everything the wafer saw and said is in the server's
# --record file; tests/gate.py judges it.
#   sh models/gptoss20b/tests/accept_service.sh OUT_DIR LONG_TEXT.txt
set -eu
here=$(cd "$(dirname "$0")" && pwd)
g=$here/../serve/bin/gptoss
out=$1; mkdir -p "$out"
$g chat --script "$here/chats/chat1.txt" --effort low --json "$out/chat1.jsonl" | tee "$out/chat1.txt"
sed "s|@LONG_TEXT|@$2|" "$here/chats/chat2.txt" > "$out/chat2-turns.txt"
$g chat --script "$out/chat2-turns.txt" --effort low --json "$out/chat2.jsonl" | tee "$out/chat2.txt"
url=http://127.0.0.1:$($g port)
api() { printf 'header = "Authorization: Bearer %s"\n' "$($g key)" | curl -s -K - "$url$1" -d "$2"; echo; }
api /v1/chat/completions '{"model":"gpt-oss-20b","reasoning_effort":"low","messages":[{"role":"user","content":"What is the weather in Zurich right now?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' | tee "$out/tool.json"
api /v1/chat/completions '{"model":"gpt-oss-20b","reasoning_effort":"low","messages":[{"role":"user","content":"What is the weather in Zurich right now?"},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Zurich\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"{\"temperature_c\": 3, \"sky\": \"snow\"}"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' | tee "$out/tool2.json"
api /v1/chat/completions '{"model":"gpt-oss-20b","reasoning_effort":"high","max_tokens":6000,"messages":[{"role":"user","content":"How many positive integers below 1000 are divisible by 7 but not by 5? Show the reasoning."}]}' | tee "$out/math.json"
$g status | tee "$out/status.txt"
