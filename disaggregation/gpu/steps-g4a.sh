# G4a: the coupled step on two GPUs of one node, then the same with a clock that replays the wafer as the front.  Predictions were committed before (data/derived/g4a_prediction_*.csv)
B=$DISAGG_ROOT/runs/split_run
export MPICH_GPU_SUPPORT_ENABLED=0
srun -n 1 hostname
srun -n 2 --cpu-bind=cores $B run run.json
srun -n 2 --cpu-bind=cores $B run wafer.json wafer
