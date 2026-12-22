#!/bin/sh
# Every table in data/derived again from the run records, numpy only:   sh analysis/make_tables.sh      (PYTHON=... to choose the interpreter; about 20 s)
# Then `git status data/derived` shows nothing: the tables were made by these commands.
# Not run here, on purpose:
#   the predictions (x2_users.py predict, x4_predict.py predict, x4b_heads.py predict, g4a_predict.py, sim/validate.py predict) and the run lists (make):
#     they were made before their runs from the parts alone and are kept as they were;
#   s1_validation_*.csv and s1_validation2_*.csv: results of the first two versions of the server model, kept as they were;
#   sim/traces.py (trace_stats.csv) and sim/cluster.py (s1_capacity_quick.csv): they need the traces (data/get_traces.sh);
#   loopback.py: it times the transport on the machine where it runs.
set -eu
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
D=../data
run() { echo "$*"; "$PY" "$@" > /dev/null; }
run extract_wafer.py
run breakeven.py
run gpu_scan.py
run breakeven_measured.py
run state_size.py
run virtual_system.py
run placement.py
run border.py
run border_coupled.py
for c in "g4a_prediction_two-gpus g4a-001_run g4a_result_two-gpus" "g4a_prediction_wafer-clock g4a-001_wafer g4a_result_wafer-clock" \
         "g4b_prediction_two-nodes g4b-001_run g4b_result_two-nodes" "g4b_prediction_two-nodes_wafer-clock g4b-001_wafer g4b_result_two-nodes_wafer-clock"; do
  set -- $c
  run g4a_compare.py "$D/derived/$1.csv" "$D/gpu/$2.json" "$D/derived/$3.csv"
done
run x4_predict.py compare
run x2_users.py compare
run x2_users.py compare x1
run x1_bound.py
run x4b_heads.py compare
run strategies.py
run sizing.py
run draft_lengths.py
run ../sim/validate.py compare "$D/gpu/s1-replay3-oss-001.json" "$D/gpu/s1-replay3-qwen-001.json"
