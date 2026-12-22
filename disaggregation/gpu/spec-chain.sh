cd "$DISAGG_ROOT" || exit 1
for g in 3 0 2 1; do sh gpu/salloc_vllm.sh g1-qwen-2x40-spec$g-001 40 2 25 python3 -u ../../gpu/spec_decode.py run --model ../../weights/qwen38-27b --text ../../prompts/qwen_long.json --guesses $g --tp 2 --out spec.json --contexts 1024 8192 32768 44352 130000; done
