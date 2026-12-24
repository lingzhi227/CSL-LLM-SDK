#!/bin/sh
# Generate the program that runs on the CS-3 and check it: the layout (the generator checks that the ways of every hand-off between regions do not meet and that each hand-off
# has a colour that is free on every PE it crosses), and its recorded identity (program.json).
#   sh models/inkling2_mini/tools/build.sh            # python3 only, about 10 seconds
#   sh models/inkling2_mini/tools/build.sh --link     # also links one PE of every program class, minutes (needs cslc of SDK 2.10.1: CSLC, or ~/cerebras/sdk/2.10.1/cslc)
set -eu
cd "$(dirname "$0")/../../.."
PY=${PYTHON:-python3}
$PY -m models.inkling2_mini.gen.wafer --strip --encoder --out hw/inkling2_mini
$PY framework/tools/compile_key.py models/inkling2_mini
if [ "${1:-}" = --link ]; then
  # the same PE programs without the hand-off routes (routes do not change a PE's memory; the link check does not read the routes' loops over corner tables)
  $PY -m models.inkling2_mini.gen.wafer --strip --encoder --no-ways --out hw/inkling2_mini-link
  $PY framework/tools/mini_link.py hw/inkling2_mini-link/layout.csl --min-stack 512
fi
