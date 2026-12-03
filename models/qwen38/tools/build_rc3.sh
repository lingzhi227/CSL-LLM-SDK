#!/bin/sh
# Regenerate the rc3 release program and check it against the release: layout.csl byte for byte, plan.json, the
# compile key, and the two build outputs the host reads at load (the embedding plan's spec.json and the MTP region's
# plan.json). In a release's code/ directory this is the one-time step that writes those two inputs.
#
#   sh tools/build_rc3.sh                        # from any directory; ~25 min (the embedding plan ~20 of them)
#   PYTHON=python3.11 sh tools/build_rc3.sh      # the Python to use [python3]; no SDK, no numpy needed
#
# The program is the 2 x 2 wafer of the production region (16 layers each; paged FP8 KV with far KV pools; memcpy-free
# cells that also hold the embedding table; the position tag; MTP rollback), the vocabulary head with its two
# sources, and the MTP region in the middle strip with its lanes: the closed token loop with speculative decoding
# (3 drafts per pass). Its plan.json is the release's build/plan.json; its layout.csl is what the release's artifact
# was compiled from (its identity: program.json, framework/tools/compile_key.py).
#
# plan.json is compared by tools/plan_digest.py (floats to 9 significant digits): Python 3.12 changed float sum(),
# so the cycle estimates in a plan can differ in their last digit between Python versions (the release's plan.json
# has both kinds: its region was generated with Python 3.10, its head with 3.13). layout.csl and the key do not
# depend on the version.
#
# The output directories are part of the result: the layout reaches the PE programs through relative paths
# (../../../csl/...), plan.json records the head's, the MTP region's and the embedding plan's directories, and the
# compile key hashes the layout's path. So they are fixed here, with the names of the build that was compiled. The
# host reads two of these outputs at load (host/wafer_device.py): $EMB/spec.json (the embedding plan, 46 MB) and
# debug/ib/mtp-w/plan.json (the MTP region's plan). Both are checked byte for byte; the compiled build's spec.json
# differs from this one only in its provenance field build.region_plan, an absolute path on the machine that built it
# (this one records the relative path; nothing reads the field at load).
# tools/data/embed-raws.json is the embedding plan's input from the checkpoint (tools/embed_raws.py recomputes it).
# To compile the layout on the cluster, see docs/developer-guide.md ("Compile").
set -eu
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
KINDS=gmgmgmamgmgmgmamgmgmgmamgmgmgmam
EMB=debug/ib-cache/emb-ab7b8a75b319e15e
BANDS=tools/data/v3p-final-b16-trim-bands.json
mkdir -p debug/ib
LOG=debug/build-rc3.txt
echo "region, vocabulary head, MTP region (a few minutes)"
$PY gen/mlp.py --W 320 --H 544 --gdn $KINDS --centre --attn-NR 136 --mcfree --embed-cells 603 --embed-idle 10616 \
    --pos-tag --embed-rt --mtp-k 3 --loop-tag --cell-share-tiles --cell-lean-load --head-q-share --dsr-diet \
    --attn-band-diet --attn-pipe --out debug/ib/region > "$LOG"
$PY gen/lmhead.py --prod --out debug/ib/head >> "$LOG"
$PY gen/mtp.py --NR 208 --loop --wafer --kv-window --out debug/ib/mtp-w >> "$LOG"
echo "embedding plan (~20 min)"
$PY tools/embed_parts.py --placement v3p-final-b16-trim --region-plan debug/ib/region/plan.json \
    --raws tools/data/embed-raws.json --far-bands $BANDS --out $EMB >> "$LOG"
echo "wafer"
$PY gen/wafer.py --region debug/ib/region --head debug/ib/head --embed-cells $EMB --mtp debug/ib/mtp-w \
    --out debug/ib/wafer --cols 2 --rows 2 --handoff --lanes 3 --floorplan v3p-final-b16-trim --far-bands $BANDS \
    --pipeline --verify 3 --self-check >> "$LOG"
sha256sum -c - <<SUMS
3d790e6efda0e4dea2739d6e0c3cc54cb75eafbca37b7e9876a532835172fe83  debug/ib/wafer/layout.csl
beafe539a7430bc2e345a882c3a6c43e487093033fd0b1c1ed9bf118ce345779  debug/ib/mtp-w/plan.json
f7096cb951eeac68f58284d26d03802770ae5bb674bdb169fe3c7a52bce77fd8  $EMB/spec.json
SUMS
PLAN=$($PY tools/plan_digest.py debug/ib/wafer/plan.json)
echo "plan.json digest $PLAN"
test "$PLAN" = ad144efbd74be6827090002482c354bdf6dbd4f10e841eb94700ae2000364e3b
(cd ../.. && $PY framework/tools/compile_key.py models/qwen38)          # key and content, against models/qwen38/program.json
echo "rc3 program: layout, MTP plan and embedding spec identical to the release, plan.json equal, the program as recorded"
