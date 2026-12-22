#!/bin/sh
# G1 for the other two models, one after the other (the shared_interactive queue runs at most two jobs of a user at a time)
cd "$DISAGG_ROOT" || exit 1
T=../../prompts/long_130000.json
sh gpu/salloc_vllm.sh g1-dsv2-40-001 40 1 25 python3 -u ../../gpu/vllm_decode.py --model ../../weights/dsv2-lite-chat --text $T --vocab 100000 --trust --out g1.json --contexts 1024 8192 16384 --batches 1 --memory 0.95
sh gpu/salloc_vllm.sh g1-qwen-2x40-001 40 2 30 python3 -u ../../gpu/vllm_decode.py --model ../../weights/qwen38-27b --text $T --out g1.json --contexts 1024 8192 32768 44352 130000 --batches 1 4 --tp 2 --memory 0.93
sh gpu/salloc_vllm.sh g1-qwen-80-001 80 1 30 python3 -u ../../gpu/vllm_decode.py --model ../../weights/qwen38-27b --text $T --out g1.json --contexts 1024 8192 32768 44352 130000 --batches 1 4 --memory 0.95
sh gpu/salloc_run.sh g2-cuda-80-001 80 1 15 sh -c "../scan_kernel3 check && ../scan_kernel3 bench scan-cuda.json"
