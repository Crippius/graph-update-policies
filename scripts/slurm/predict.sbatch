#!/bin/bash --login
#SBATCH --job-name=wind-predict
#SBATCH --output=%x-%j.out
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=7
#SBATCH --time=00:30:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh

export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
seed="${SLURM_ARRAY_TASK_ID:-0}"
checkpoints=("${CKPT_ROOT:-$HOME/graph-update-policies-checkpoints}"/*_seed"$seed")

srun uv run --no-sync python -m streaming.predict \
    "${checkpoints[0]}" "$RUN_DIR/predictions/seed$seed.npz" "$@"
