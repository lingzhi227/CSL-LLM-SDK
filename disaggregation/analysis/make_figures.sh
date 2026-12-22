#!/bin/sh
# The figures in figures/ from the tables in data/derived (matplotlib and numpy):   sh analysis/make_figures.sh
set -eu
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
for s in plot_breakeven plot_scan plot_placement plot_border plot_strategies plot_users; do echo "$s"; "$PY" "$s.py" > /dev/null; done
