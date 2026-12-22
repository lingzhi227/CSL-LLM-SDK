#!/bin/sh
# Generate the program that runs on the CS-3 and check it: the layout, the hand-off routes, and its recorded identity (program.json).
#   sh models/deepseek_v2_lite/tools/build.sh            # python3 only, about a minute
#   sh models/deepseek_v2_lite/tools/build.sh --link     # also links one PE of each of the 505 program classes, about 15 minutes (needs cslc of SDK 2.10.1 on PATH or in ~/cerebras/sdk/2.10.1)
# The production program has no stage time stamps (--no-prof): about 200 cycles less per MLP block.
set -eu
cd "$(dirname "$0")/../../.."
PY=${PYTHON:-python3}
$PY models/deepseek_v2_lite/gen/wafer.py --out hw/deepseek_v2_lite --no-prof
$PY models/deepseek_v2_lite/tests/check_wafer.py --dir hw/deepseek_v2_lite
$PY framework/tools/compile_key.py models/deepseek_v2_lite
if [ "${1:-}" = --link ]; then
  PATH=$HOME/cerebras/sdk/2.10.1:$PATH $PY framework/tools/mini_link.py hw/deepseek_v2_lite/programs.csl --min-stack 1024
fi
