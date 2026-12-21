#!/bin/bash --login
# Run a yearly update policy over 2022 to 2025 for one seed: at the start of each year, update
# the model on what is labelled so far, then forecast that year. Policies:
#   finetune         fine-tune on all history
#   finetune-recent  fine-tune on the last year only
#   retrain          retrain from scratch on all history
# Submit from the repo root:
#   sbatch --array=0 scripts/slurm/policy.sbatch finetune-recent
#   sbatch --array=0 --time=06:00:00 scripts/slurm/policy.sbatch retrain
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
    retrain) flags=(--scratch) ;;
    *) echo "unknown policy $policy"; exit 1 ;;
esac

export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
seed="${SLURM_ARRAY_TASK_ID:-0}"
previous=("${CKPT_ROOT:-$HOME/graph-update-policies-checkpoints}"/*_seed"$seed")
previous="${previous[0]}"
root="$RUN_DIR/policies/$policy/seed$seed"
years=(2023 2024 2025)
parts=()

for i in "${!years[@]}"; do
    year="${years[$i]}"
    out="$root/$year"
    srun uv run --no-sync python -m streaming.finetune "$previous" "$year-01-01" "$out" ${flags[@]+"${flags[@]}"}
    next="$((year + 1))-01-01"
    [ "$year" = "${years[-1]}" ] && next=""
    srun uv run --no-sync python -m streaming.predict "$out" "$root/forecast_$year.npz" \
        ${next:+--until "$next"}
    parts+=("$root/forecast_$year.npz")
    previous="$out"
done

uv run --no-sync python -m streaming.stitch "$root/stream.npz" \
    "$RUN_DIR/predictions/seed$seed.npz" "${parts[@]}"
cat "$root"/*/update.json
