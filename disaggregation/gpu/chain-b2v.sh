# B2: time of a check of k drafts, one start of vLLM per k:  nohup sh gpu/chain-b2v.sh &
T=$PWD/prompts/long_130000.json
D=gpu/wafer_draft/wafer_draft-0.1.dist-info                          # how vLLM finds the plugin: an entry point in package metadata on PYTHONPATH
mkdir -p $D && printf 'Metadata-Version: 2.1\nName: wafer-draft\nVersion: 0.1\n' > $D/METADATA && printf '[vllm.general_plugins]\nwafer_draft = wafer_draft:register\n' > $D/entry_points.txt
export SHIFTER_MORE="--env=PYTHONPATH=$PWD/gpu/wafer_draft --env=WAFER_DRAFT=head --env=WAFER_TEXT=$T"
for k in ${KS:-4 8 16 24}; do
  sh gpu/salloc_vllm.sh b2-check-k$k-001 40 4 00:15:00 python3 -u ../../gpu/verify_time.py --model ../../weights/gpt-oss-120b --head ../../weights/gpt-oss-120b-eagle3-v3 --n $k --text $T --tp 4 --out verify.json --contexts 1024 32768 100000 --users 1 2 4 8
done
