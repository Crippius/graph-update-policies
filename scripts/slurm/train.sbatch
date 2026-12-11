#!/bin/bash --login
#SBATCH --output=%x-%j.out
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=7
#SBATCH --time=06:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}" 
export WANDB_MODE=offline
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"

srun uv run --no-sync python -m experiments.run_wind_prediction \
    dataset.hparams.root="$DATA_DIR/v020" \
    hydra.run.dir="$RUN_DIR/$job" \
    +seed="${SLURM_ARRAY_TASK_ID:-0}" \
    "$@"
