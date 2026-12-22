#!/bin/sh
# Generate the program that runs on the CS-3 and check it: the layout (every PE has one program, set before its routes, and every wire two ends, the routes that the
# cells set at run time included), and its recorded identity (program.json).
#   sh models/qwen4/tools/build.sh            # Python 3 with numpy, about two minutes
# The link of one PE of every program class (1,709 classes, about 12 minutes, cslc of SDK 2.10.1): python3 framework/tools/mini_link.py hw/qwen4/layout.csl
# (docs/running-on-alcf.md, section 6).
set -eu
cd "$(dirname "$0")/../../.."
PY=${PYTHON:-python3}
$PY models/qwen4/gen/engine.py --out hw/qwen4 --quiet
$PY models/qwen4/tests/check_layout.py hw/qwen4/layout.csl --engine
$PY framework/tools/compile_key.py models/qwen4
