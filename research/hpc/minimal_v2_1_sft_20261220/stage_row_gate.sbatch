#!/usr/bin/env bash
#SBATCH --job-name=mv21-row-gate
#SBATCH --account=torch_pr_627_general
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_v2_1_sft_20261220/logs/%x-%j.out
set -euo pipefail
WORK=/scratch/yx3882/minimal_v2_1_sft_20261220
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_v2_1_sft_20261220/cell.env"
cell_environment
export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl
mkdir -p "$OUT/row_gate"
cd "$SRC"
echo "[row gate] job ${SLURM_JOB_ID:-manual} node ${SLURMD_NODENAME:-?} source $(git -C "$SRC" rev-parse HEAD) $(date -u +%FT%TZ)"
[[ -s "$TRAIN_VIEW" && -s "$VALIDATION_VIEW" ]] || { echo "rows missing under $DATA/rows: deploy them first" >&2; exit 2; }
"$PY" -m research.minimal_env.build_sft_v2_1 --help >/dev/null
"$PY" - "$DATA/rows" <<'PY'
from pathlib import Path
import sys
from research.minimal_env.build_sft_v2_1 import audit_sft_v2_1_rows
report = audit_sft_v2_1_rows(Path(sys.argv[1]))
print("[sft_v2_1_audit]", report["passed"], "unconditional_looks=", report["unconditional_auxiliary_look_targets"])
PY
"$PY" "$TOOLS/row_gate.py" gate --train "$TRAIN_VIEW" --validation "$VALIDATION_VIEW" \
  --model-choice "$MODEL_CHOICE" --max-length "$TRAIN_MAX_LENGTH" --output-dir "$OUT/row_gate" | tee "$OUT/row_gate.json"
echo "mv21-row-gate-complete"
