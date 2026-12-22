# X1: the coupled runs of the test list (32K tokens, not in the real grid); the starts of the groups are spaced with the parts of x1-dev-004
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST"); set -- $nodes
export SLURM_HOSTFILE=$PWD/hosts MPICH_GPU_SUPPORT_ENABLED=0
printf '%s\n' $1 $2 $2 $2 $2 > hosts                                         # the front alone on the first node, the four cards on the second
B=$DISAGG_ROOT/runs/users_run G=$DISAGG_ROOT/data/derived
unset SLURM_NNODES SLURM_JOB_NUM_NODES SLURM_NTASKS_PER_NODE SLURM_TASKS_PER_NODE                       # srun would take them as --nodes, which does not go together with a host file
R="srun -n 5 --distribution=arbitrary -c 24 --gpus-per-node 4 --cpu-bind=cores"
$R $B run $G/x1-test.txt test-run.json
