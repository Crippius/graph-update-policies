#!/bin/bash --login
# Run an update policy over 2023 to October 2025 for one seed: at each update date, update the
# model on what is labelled so far, then forecast until the next update. Policies:
#   finetune         fine-tune on all history
#   finetune-recent  fine-tune on the last year only
#   retrain          retrain from scratch on all history
#   finetune-embeddings  fine-tune only the station embeddings (0.6% of the weights)
#   finetune-decoder     fine-tune only the decoder (25% of the weights)
# Schedules (second argument, default yearly): yearly = 3 updates, quarterly = 12, monthly = 34.
# Submit from the repo root:
#   sbatch --array=0 scripts/slurm/policy.sbatch finetune-recent
#   sbatch --array=0 --time=06:00:00 scripts/slurm/policy.sbatch retrain
#   sbatch --array=0 scripts/slurm/policy.sbatch finetune quarterly
#   sbatch --array=0 --time=08:00:00 scripts/slurm/policy.sbatch finetune monthly
# Needs the checkpoints in ~/graph-update-policies-checkpoints (override with CKPT_ROOT).
#SBATCH --job-name=wind-policy
#SBATCH --output=%x-%j.out
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=7
#SBATCH --time=03:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh

policy="${1:?finetune, finetune-recent or retrain}"
case "$policy" in
    finetune) flags=() ;;
    finetune-recent) flags=(--recent-years 1) ;;
    finetune-embeddings) flags=(--only embeddings) ;;
    finetune-decoder) flags=(--only decoder) ;;
    retrain) flags=(--scratch) ;;
    *) echo "unknown policy $policy"; exit 1 ;;
esac

schedule="${2:-yearly}"
case "$schedule" in
    yearly) step=12 ;;
    quarterly) step=3 ;;
    monthly) step=1 ;;
    *) echo "unknown schedule $schedule"; exit 1 ;;
esac

export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
seed="${SLURM_ARRAY_TASK_ID:-0}"
previous=("${CKPT_ROOT:-$HOME/graph-update-policies-checkpoints}"/*_seed"$seed")
previous="${previous[0]}"
root="$RUN_DIR/policies/$policy${2:+-$schedule}/seed$seed"

# update dates: from 2023-01-01 every `step` months, up to October 2025 (the end of the data)
dates=()
d=2023-01-01
while [[ "$d" < "2025-10-02" ]]; do
    dates+=("$d")
    d=$(date -d "$d +$step months" +%F)
done
parts=()

for i in "${!dates[@]}"; do
    at="${dates[$i]}"
    out="$root/$at"
    srun uv run --no-sync python -m streaming.finetune "$previous" "$at" "$out" ${flags[@]+"${flags[@]}"}
    next="${dates[$((i + 1))]:-}"  # empty after the last update: forecast to the end
    srun uv run --no-sync python -m streaming.predict "$out" "$root/forecast_$at.npz" \
        ${next:+--until "$next"}
    parts+=("$root/forecast_$at.npz")
    previous="$out"
done

uv run --no-sync python -m streaming.stitch "$root/stream.npz" \
    "$RUN_DIR/predictions/seed$seed.npz" "${parts[@]}"
cat "$root"/*/update.json
