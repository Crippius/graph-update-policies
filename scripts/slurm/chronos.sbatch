#!/bin/bash --login
# Zero-shot Chronos-2 on every 11th window of the frozen stream (seed 0). Extra arguments go to
# streaming.chronos_zeroshot, e.g. --stride 22.
# Compute nodes may have no internet: download the model once on the login node, from the repo root:
#   uv run python -c "from chronos import BaseChronosPipeline as B; B.from_pretrained('amazon/chronos-2')"
# Needs the frozen stream $RUN_DIR/predictions/seed0.npz (scripts/slurm/predict.sbatch).
#   sbatch scripts/slurm/chronos.sbatch
#SBATCH --job-name=wind-chronos
#SBATCH --output=%x-%j.out
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=7
#SBATCH --time=04:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1

export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
srun uv run --no-sync python -m streaming.chronos_zeroshot \
    "$RUN_DIR/predictions/seed0.npz" "$RUN_DIR/chronos/zeroshot.npz" "$@"
