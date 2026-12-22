#!/bin/bash --login
# Seasonal models, for the frozen model's own period (training ends 2021, forecasts 2022 to
# October 2025). One array task per season (winter, spring, summer, autumn), each:
# train a model on that season's windows only, then forecast the whole stream with it.
# Modes:
#   finetune  start from the frozen checkpoint and fine-tune on the season
#   scratch   train from scratch on the season
#   control   one fine-tune on all seasons with the same settings (use --array=0): separates
#             the effect of the season from extra training
# Submit from the repo root:
#   sbatch --array=0-3 scripts/slurm/seasons.sbatch finetune
#   sbatch --array=0-3 --time=04:00:00 scripts/slurm/seasons.sbatch scratch
#   sbatch --array=0 scripts/slurm/seasons.sbatch control
# Needs the checkpoints in ~/graph-update-policies-checkpoints (override with CKPT_ROOT).
#SBATCH --job-name=wind-seasons
#SBATCH --output=%x-%j.out
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=7
#SBATCH --time=02:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh

mode="${1:?finetune, scratch or control}"
seasons=(winter spring summer autumn)
season="${seasons[${SLURM_ARRAY_TASK_ID:-0}]}"
case "$mode" in
    finetune) flags=(--season "$season") ;;
    scratch) flags=(--scratch --season "$season") ;;
    control) flags=(); season=all ;;
    *) echo "unknown mode $mode"; exit 1 ;;
esac

export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
frozen=("${CKPT_ROOT:-$HOME/graph-update-policies-checkpoints}"/*_seed0)
frozen="${frozen[0]}"
root="$RUN_DIR/seasons/$mode"

srun uv run --no-sync python -m streaming.finetune "$frozen" 2022-01-01 "$root/$season" ${flags[@]+"${flags[@]}"}
srun uv run --no-sync python -m streaming.predict "$root/$season" "$root/$season.npz"
cat "$root/$season/update.json"
