#!/usr/bin/env bash
#SBATCH --account=torch_pr_627_general
#SBATCH --job-name=grB-check
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/yx3882/minimal_gr_b_20261208/logs/%x-%j.out
set -euo pipefail
source /scratch/yx3882/minimal_gr_b_20261208/ops/env.sh
export CUDA_VISIBLE_DEVICES=""
"$PY" -m research.minimal_env.historical_pool \
  --config research/hpc/minimal_rl_20261128/rl_stage_c2_from_control.json \
  --history /scratch/yx3882/minimal_rl_20261128/out/c2_from_control \
  --output "$WORK/data/historical_pool.json" > "$WORK/audit/roster_check.json"
"$PY" -m research.minimal_env.rl_train --config "$CFG" --check > "$WORK/audit/driver_check.json"
"$PY" "$CELL/preflight.py"
