# X1 and X4b, second job, two nodes: the coupled runs.  Predictions were committed before (data/derived/x1_prediction.csv, x4b_prediction.csv)
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST"); set -- $nodes
export SLURM_HOSTFILE=$PWD/hosts MPICH_GPU_SUPPORT_ENABLED=0
printf '%s\n' $1 $2 $2 $2 $2 > hosts                                         # the front alone on the first node, the four cards on the second
B=$DISAGG_ROOT/runs/users_run G=$DISAGG_ROOT/data/derived
unset SLURM_NNODES SLURM_JOB_NUM_NODES SLURM_NTASKS_PER_NODE SLURM_TASKS_PER_NODE                       # srun would take them as --nodes, which does not go together with a host file
R="srun -n 5 --distribution=arbitrary -c 24 --gpus-per-node 4 --cpu-bind=cores"
$R $B run $G/x1-runs.txt run.json
$R $B run $G/x4b-runs.txt x4b-run.json
