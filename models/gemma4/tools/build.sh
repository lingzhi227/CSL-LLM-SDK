#!/bin/sh
# Generate the program that runs on the CS-3 and check it: the layout, the hand-off routes, and its recorded identity (program.json).
#   sh models/gemma4/tools/build.sh            # python3 only, about 20 seconds
#   sh models/gemma4/tools/build.sh --link     # also links one PE of every program class and checks every descriptor stride
#                                              # (needs cslc of SDK 2.10.1 in ~/cerebras/sdk/2.10.1 or in $CSLC; a few minutes)
set -eu
cd "$(dirname "$0")/../../.."
PY=${PYTHON:-python3}
$PY models/gemma4/gen/wafer.py --out hw/gemma4 --strip 225:64:2048
$PY models/gemma4/tests/check_wafer.py --dir hw/gemma4
$PY framework/tools/compile_key.py models/gemma4
if [ "${1:-}" = --link ]; then
  $PY framework/tools/mini_link.py hw/gemma4/layout.csl --min-stack 512        # the cell has 560 bytes of room for its stack
fi
