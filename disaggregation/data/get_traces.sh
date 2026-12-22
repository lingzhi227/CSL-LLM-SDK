#!/bin/sh
# The three public agent traces of experiment S1 -> data/traces/ (not in git).  Lengths, cache hits and times; no text.  Downloaded for the measurements on 2026-12-04.
#   TraceLab v0.0.2, CC BY 4.0, arXiv 2606.30560;   GitHub Copilot, one weekday, CC BY 4.0, arXiv 2608.00101;   ToolAgent of Kimi, Mooncake repository (Apache 2.0), FAST '25
set -eu
cd "$(dirname "$0")"; mkdir -p traces/tracelab traces/copilot traces/mooncake; cd traces
get() { [ -f "$1" ] || curl -sSL --fail -o "$1.part" "$2" && { [ -f "$1" ] || mv "$1.part" "$1"; }; echo "$3  $1" | sha256sum -c -; }
get tracelab/syfi_coding_trace.jsonl.gz https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz 11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65
get copilot/date.2026-06-03.tar.gz https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/date.2026-06-03.tar.gz 622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0
f=mooncake/toolagent_trace.jsonl                                      # a file of the repository: checked against git's own hash at commit 3cca71da
[ -f $f ] || curl -sSL --fail -o $f https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/toolagent_trace.jsonl
[ "$(git hash-object $f)" = b765599d1e0828b37f68d481563c385d3c11de54 ] && echo "$f: OK"
