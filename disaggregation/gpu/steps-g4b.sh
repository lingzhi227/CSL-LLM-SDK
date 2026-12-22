# G4b: the same coupled step with the KV server on another node, over Slingshot; first with a GPU as the front, then with the clock that replays the wafer.  Predictions: data/derived/g4b_prediction_*.csv, committed before
B=$DISAGG_ROOT/runs/split_run
export MPICH_GPU_SUPPORT_ENABLED=0
R="srun -N 2 -n 2 --ntasks-per-node 1 --cpu-bind=map_cpu:49"
$R hostname
$R $B run wafer.json wafer
$R $B run run.json
