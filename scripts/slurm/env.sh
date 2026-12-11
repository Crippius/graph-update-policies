
export DATA_DIR="${DATA_DIR:-${SCRATCH:+$SCRATCH/graph-update-policies/data}}"
export DATA_DIR="${DATA_DIR:-$PWD/data}"
export RUN_DIR="${RUN_DIR:-${SCRATCH:+$SCRATCH/graph-update-policies/logs}}"
export RUN_DIR="${RUN_DIR:-$PWD/logs}"
export PYTHONPATH="$PWD/peakweather${PYTHONPATH:+:$PYTHONPATH}"
