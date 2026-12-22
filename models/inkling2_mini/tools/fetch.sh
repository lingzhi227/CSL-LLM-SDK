#!/bin/bash
# The official checkpoint, one exact revision, with checksums:  bash fetch.sh DIR      (19.6 GB; needs direct access to huggingface.co)
# The draft model of the checkpoint (mtp.safetensors, 0.64 GB) is not used by this release and is not fetched.
set -u
mkdir -p "$1"; cd "$1" || exit 1
B=https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
get() {
  mkdir -p "$(dirname "$1")"
  for k in 1 2 3 4 5 6 7 8 9 10; do
    [ -f "$1" ] && [ "$(stat -c %s "$1")" = "$2" ] && { echo "$(date -u +%FT%TZ) OK $1 $2"; return 0; }
    curl -fsSL -C - --retry 5 --retry-delay 10 --connect-timeout 30 -o "$1" "$B/$1" || { echo "$(date -u +%FT%TZ) retry $k $1"; sleep 10; }
  done
  echo "FAILED $1"; return 1
}
get README.md 55148; get config.json 2722; get generation_config.json 98; get hf_quant_config.json 67924; get chat_template.jinja 6868; get model.safetensors.index.json 109300; get processor_config.json 461
get special_tokens_map.json 529; get tokenizer_config.json 13235; get tokenizer.json 26178678; get tiktoken/tokenizer.model 3386494; get model-00001-of-00001.safetensors 19526019168
cat > SHA256SUMS <<'S'
65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1  model-00001-of-00001.safetensors
f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8  tiktoken/tokenizer.model
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6  tokenizer.json
S
sha256sum -c SHA256SUMS && echo ALLDONE
