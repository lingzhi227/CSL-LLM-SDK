#!/bin/sh
# Generate the program that runs on the CS-3 (the model with the DFlash drafter) and check it: the drafter's routes, the routes of the whole layout, and its
# recorded identity (program.json).
#   sh models/muse/tools/build.sh            # python3 only, a few minutes
#   sh models/muse/tools/build.sh --link     # also links one PE of every program class (needs cslc of SDK 2.10.1 on PATH or in ~/cerebras/sdk/2.10.1)
set -eu
cd "$(dirname "$0")/../../.."
PY=${PYTHON:-python3}
$PY models/muse/gen/wafer.py --out hw/muse --draft '{"kind": "dflash"}'
$PY models/muse/tests/check_draft_routes.py
$PY framework/tools/route_check.py hw/muse/layout.csl --exclude 20,21,22,23
$PY framework/tools/compile_key.py models/muse
if [ "${1:-}" = --link ]; then
  PATH=$HOME/cerebras/sdk/2.10.1:$PATH $PY framework/tools/mini_link.py hw/muse/layout.csl --min-stack 256
fi
