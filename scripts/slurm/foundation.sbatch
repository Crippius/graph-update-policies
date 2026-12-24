#!/bin/bash --login
# Zero-shot forecast of a newer foundation model on every 11th window of the frozen stream (seed 0).
#   sbatch scripts/slurm/foundation.sbatch timestral
#   sbatch scripts/slurm/foundation.sbatch timesfm3
#   sbatch scripts/slurm/foundation.sbatch tirex2 --stride 55
# Extra arguments go to streaming.fm_zeroshot, e.g. --known-time (time features known ahead) or
# --checkpoint mistralai/Timestral-28M. TiRex-2 needs an Ampere GPU for its fast kernels, so on the
# V100s it runs on the CPU: time it with a large stride first.
# One-time setup on the login node, from the repo root (the compute nodes may have no internet):
#   uv sync --project foundation
#   uv run --project foundation python -c "from huggingface_hub import snapshot_download as d; \
#       [d(r) for r in ('NX-AI/TiRex-2', 'google/timesfm-3.0-pytorch', 'mistralai/Timestral-209M')]"
# Needs the frozen stream $RUN_DIR/predictions/seed0.npz (scripts/slurm/predict.sbatch).
#SBATCH --job-name=wind-foundation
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
export HF_HUB_OFFLINE=1

model="${1:?tirex2, timesfm3 or timestral}"
shift
tag="$model"
[[ " $* " == *" --known-time "* ]] && tag="$model-known"

export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
srun uv run --project foundation --no-sync python -m streaming.fm_zeroshot \
    "$model" "$RUN_DIR/predictions/seed0.npz" "$RUN_DIR/foundation/$tag.npz" "$@"
