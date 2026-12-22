#!/bin/sh
# A small program for the simulator (SDK 2.10.1): generate and compile into build/OUT.
#   sh models/gemma4/tools/sim_build.sh region OUT GENERATOR-ARGS...      (gen/region.py --help)
cd "$(dirname "$0")/../../.." || exit 1
export PATH=${CSLC_DIR:-$HOME/cerebras/sdk/2.10.1}:$PATH
g=$1; o=$2; shift 2
python3 "models/gemma4/gen/$g.py" --out "build/$o" --compile "$@" 2>&1 | grep -v INFO | grep -E "error|warning|\{\"out\"|Error|Traceback|note" | cut -c1-330 | head -30
ls "build/$o/out/bin" 2>/dev/null | wc -l | sed 's/$/ files in out\/bin/'
