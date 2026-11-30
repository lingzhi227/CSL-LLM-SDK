#!/bin/sh
# Regenerate the rc2 release program and check it byte for byte against the release.
#
#   sh tools/build_rc2.sh        # from any directory; about a minute, python3 >= 3.12, no SDK
#
# The program is the 2 x 2 wafer of the production region (16 layers each, paged FP8 KV, memcpy-free cells, the
# position tag) with the vocabulary head and the embedding table, which closes the token loop on the wafer. Its
# plan.json is the release's build/plan.json (sha256 in the release's build/MANIFEST.json); its layout.csl is
# what the release's artifact was compiled from.
#
# The output directories are part of the result: the layout reaches the PE programs through relative paths
# (../../../csl/...) and plan.json records the head's and the table's build directories. So they are fixed here.
# To compile the layout on the cluster, see docs/developer-guide.md ("Compile").
set -eu
cd "$(dirname "$0")/.."
KINDS=gmgmgmamgmgmgmamgmgmgmamgmgmgmam
mkdir -p debug
LOG=debug/build-rc2.txt
python3 gen/mlp.py --W 320 --H 544 --gdn $KINDS --centre --attn-NR 136 --mcfree --pos-tag \
    --out debug/real/kv136mcf-ptag > "$LOG"
python3 gen/lmhead.py --prod --reserve 0 --out debug/lmhead/prod-rc >> "$LOG"
python3 gen/embed.py --prod --body --out debug/emb/prod-rc >> "$LOG"
python3 gen/wafer.py --region debug/real/kv136mcf-ptag --cols 2 --rows 2 --handoff --lanes 3 \
    --head debug/lmhead/prod-rc --embed debug/emb/prod-rc --out debug/real/hwafer4l-rc2 >> "$LOG"
sha256sum -c <<SUMS
9dbf0aa77a2c79589512d45346ecb68363441d905cac5f27fbdcc473d7fe80fa  debug/real/hwafer4l-rc2/layout.csl
2e0f0059b7f87d8decac76b86f5c48cb3b5130553fb953de74368ea8a50edb1a  debug/real/hwafer4l-rc2/plan.json
SUMS
