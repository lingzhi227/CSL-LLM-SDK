#!/bin/sh
# Generate the program that runs on the CS-3 and check it: the layout, the hand-off routes, and its recorded identity (program.json).
#   sh models/gptoss20b/tools/build.sh            # python3 only, about a minute
#   sh models/gptoss20b/tools/build.sh --link     # also links one PE of every program class (needs cslc of SDK 2.10.1 on PATH or in ~/cerebras/sdk/2.10.1)
set -eu
cd "$(dirname "$0")/../../.."
PY=${PYTHON:-python3}
$PY models/gptoss20b/gen/wafer.py --out hw/gptoss20b
$PY models/gptoss20b/tests/check_wafer.py --dir hw/gptoss20b
$PY framework/tools/compile_key.py models/gptoss20b
if [ "${1:-}" = --link ]; then
  PATH=$HOME/cerebras/sdk/2.10.1:$PATH $PY framework/tools/mini_link.py hw/gptoss20b/programs.csl --min-stack 1024
fi
