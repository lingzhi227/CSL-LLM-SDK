#!/bin/sh
# Compile and simulate a one-PE probe directory: sh models/gptoss20b/probes/sim1.sh models/gptoss20b/probes/p1-mxfp4   (SDK 2.10.1)
cd "$1" || exit 1
export PATH=$HOME/cerebras/sdk/2.10.1:$PATH
cslc layout.csl --arch=wse3 --fabric-dims=${FABRIC:-8,3} --fabric-offsets=4,1 --memcpy --channels=1 -o out 2>&1 | grep -v INFO
[ -d out/bin ] || exit 1
timeout -k 30 ${LIMIT:-600} cs_python run.py 2>&1 | grep -v INFO
