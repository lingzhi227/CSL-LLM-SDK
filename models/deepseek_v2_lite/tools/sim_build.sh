#!/bin/sh
# A small program for the simulator (SDK 2.10.1): generate and compile into build/OUT.
#   sh models/deepseek_v2_lite/tools/sim_build.sh region|pool|wafer OUT GENERATOR-ARGS...      (gen/region.py, gen/pool.py, gen/wafer.py --help)
#   sh models/deepseek_v2_lite/tools/sim_build.sh wafer ring-16 --W 16 --H 16 --blocks em,m,m,mh --vc 20 --channels 8
cd "$(dirname "$0")/../../.." || exit 1
export PATH=$HOME/cerebras/sdk/2.10.1:$PATH
g=$1; o=$2; shift 2
python3 "models/deepseek_v2_lite/gen/$g.py" --out "build/$o" --compile "$@" 2>&1 | grep -v INFO | grep -E "error|warning|\{\"out\"|Error|^[A-Za-z]+Error|Traceback" | cut -c1-260 | head -20
ls "build/$o/out/bin" 2>/dev/null | wc -l | sed 's/$/ files in out\/bin/'
