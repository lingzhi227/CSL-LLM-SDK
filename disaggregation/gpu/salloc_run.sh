#!/bin/sh
# One short GPU run on Perlmutter that gives the card back by itself:  sh salloc_run.sh NAME CARD NGPU MINUTES COMMAND...
# CARD: 40 or 80 (GB).  shared_interactive: at most 2 GPUs, charged 0.25 node-hours per GPU and hour, no queue most of the time.
# salloc ends with the command, so nothing stays allocated.  Output: $DISAGG_ROOT/runs/NAME/
set -u
NAME=$1 CARD=$2 N=$3 MIN=$4; shift 4
. "$(dirname "$0")/env.sh"; D=$DISAGG_ROOT; mkdir -p "$D/runs/$NAME" && cd "$D/runs/$NAME" || exit 1
export PATH=${DISAGG_TORCH_BIN:+$DISAGG_TORCH_BIN:}$PATH PYTHONNOUSERSITE=1 PYTHONPATH=$D HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16
while [ "$(squeue --me -h -q gpu_shared_interactive | wc -l)" -ge 2 ]; do sleep 20; done      # at most two submitted at a time
echo "start $(date -u +%FT%TZ): $*" > job.out
salloc -A "$DISAGG_ACCOUNT" -C "gpu&hbm${CARD}g" -q shared_interactive -n 1 -c $((32 * N)) --gpus "$N" -t "$MIN" -J "wgs-$NAME" \
  srun --cpu-bind=cores sh -c 'echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L; "$@"' sh "$@" >> job.out 2>&1
echo "end $(date -u +%FT%TZ) code $?" >> job.out
