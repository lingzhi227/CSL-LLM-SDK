#!/bin/sh
# As salloc_run.sh, inside the vLLM container:  sh salloc_vllm.sh NAME CARD NGPU MINUTES python3 ...      SHIFTER_MORE: more options for shifter, for example --env=NAME=VALUE
set -u
NAME=$1 CARD=$2 N=$3 MIN=$4; shift 4
. "$(dirname "$0")/env.sh"; D=$DISAGG_ROOT; mkdir -p "$D/runs/$NAME" && cd "$D/runs/$NAME" || exit 1
while [ "$(squeue --me -h -q gpu_shared_interactive | wc -l)" -ge 2 ]; do sleep 20; done      # at most two submitted at a time
echo "start $(date -u +%FT%TZ): $*" > job.out
if [ "$N" = 4 ]; then Q="-q interactive -N 1 -n 1 -c 128 --gpus 4"; else Q="-q shared_interactive -n 1 -c $((32 * N)) --gpus $N"; fi      # four cards are a whole node: 1 node-hour per hour
salloc -A "$DISAGG_ACCOUNT" -C "gpu&hbm${CARD}g" $Q -t "$MIN" -J "wgs-$NAME" \
  srun --cpu-bind=none shifter --image="$DISAGG_VLLM_IMAGE" --module=gpu --env=HF_HUB_OFFLINE=1 --env=VLLM_CACHE_ROOT=$D/cache/vllm --env=HOME=$D/cache --env=OMP_NUM_THREADS=8 ${SHIFTER_MORE:-} \
    sh -c 'echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L; "$@"' sh "$@" >> job.out 2>&1
echo "end $(date -u +%FT%TZ) code $?" >> job.out
