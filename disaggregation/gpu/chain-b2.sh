# B2: GPT-OSS-120B on one node with four 40 GB cards, one configuration after the other, every one its own short job:  nohup sh gpu/chain-b2.sh &
A=../b1-answers-001/answers.json M=../../weights/gpt-oss-120b H=../../weights/gpt-oss-120b-eagle3-v3
R="python3 -u ../../gpu/spec_120b.py --model $M --answers $A --tp 4 --out spec.json"
sh gpu/salloc_vllm.sh b2-none-001 40 4 00:20:00 $R --method none
for k in 3 5 7; do sh gpu/salloc_vllm.sh b2-eagle3-k$k-001 40 4 00:20:00 $R --method eagle3 --k $k --head $H; done
sh gpu/salloc_vllm.sh b2-serve-001 40 4 00:25:00 python3 -u ../../gpu/vllm_serve.py --model $M --text ../../prompts/long_130000.json --out serve.json --tp 4 --max-len 131072 --write-contexts 2048 32768 100000 --batches 1 2 4 8 --old 0 --new 1024 8192
