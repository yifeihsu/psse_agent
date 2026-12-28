#!/usr/bin/env bash
#SBATCH --job-name=v22-rows
#SBATCH --account=torch_pr_627_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_20261228/logs/%x-%j.out
# The rows of both arms, built from the SFT-v2.1 rows (read only), checked against expected_rows.json, and put
# through the tokenizer's row gate, one arm after the other.  No GPU.  A later start skips what is done.
# The short CPU partition (six hours at most, 32 CPUs and 120 GB a user): on 2026-12-28 a job there started within a
# second while "cs" had 1,358 jobs waiting on priority.  The SFT-v2.1 row gate (54,566 rows) took 28 minutes and
# 72 GB; the two gates here run one after the other.
set -euo pipefail
WORK=/scratch/yx3882/sft_v22_20261228
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_20261228/cell.env"
cell_environment
mkdir -p "$LOGS" "$OUT" "$ROWS"
cd "$SRC"
echo "[rows] job ${SLURM_JOB_ID:-manual} node ${SLURMD_NODENAME:-?} source $(git -C "$SRC" rev-parse HEAD) $(date -u +%FT%TZ)"
[[ -s "$ROWS_SOURCE/train.jsonl" && -s "$ROWS_SOURCE/validation.jsonl" ]] || { echo "no SFT-v2.1 rows at $ROWS_SOURCE" >&2; exit 2; }
# The rows are tokenized here by the stack that trains on them.
check_stack "$DATA"

if [[ ! -s "$ROWS/manifest.json" ]]; then
  "$PY" -m research.minimal_env.format_rows --train "$ROWS_SOURCE/train.jsonl" --validation "$ROWS_SOURCE/validation.jsonl" \
    --output-dir "$ROWS" --prompt-format compact_v1 --workers "${SLURM_CPUS_PER_TASK:-4}"
fi
# The rows must be the ones measured locally: the same samples, the same bytes.  V22_ALLOW_OTHER_ROWS=1 goes on
# with rows that differ (after a change of the format's code, with expected_rows.json not yet rebuilt).
"$PY" - "$ROWS/manifest.json" "$ROWS_EXPECTED" "${V22_ALLOW_OTHER_ROWS:-0}" <<'PY'
import json, sys
built, expected, allow = json.load(open(sys.argv[1], encoding="utf-8")), json.load(open(sys.argv[2], encoding="utf-8")), sys.argv[3] == "1"
differences = []
if built["source"]["train"]["sha256"] != expected["source"]["train_sha256"]:
    differences.append("the SFT-v2.1 training rows are not the ones the selection was measured on")
for part in ("protected", "restored", "copies", "kept"):
    if built["selection"]["rows"][part] != expected["selection"][part]:
        differences.append(f"{part}: {built['selection']['rows'][part]} rows, expected {expected['selection'][part]}")
for name, both in expected["files"].items():
    for arm, want in both.items():
        got = built["files"][name][arm]
        if (got["rows"], got["sha256"]) != (want["rows"], want["sha256"]):
            differences.append(f"{name} of {arm}: {got['rows']} rows {got['sha256'][:12]}, expected {want['rows']} rows {want['sha256'][:12]}")
print("[rows]", json.dumps(built["selection"]["rows"], sort_keys=True))
if differences:
    print("[rows] the rows built here are not the expected ones:\n   " + "\n   ".join(differences), file=sys.stderr)
    raise SystemExit(0 if allow else 2)
print("[rows] both arms hold the expected rows")
PY

for arm in "${ARMS[@]}"; do
  V22_ARM=$arm resolve_arm
  if [[ -s "$OUT/row_gate_$ARM.json" ]]; then
    echo "[rows] the row gate of $ARM has passed"
    continue
  fi
  export MINIMAL_GATE_CACHE=$ARM_GATE_CACHE
  mkdir -p "$OUT/row_gate_$ARM"
  "$PY" "$TOOLS/row_gate.py" gate --train "$ARM_ROWS/train.jsonl" --validation "$ARM_ROWS/validation.jsonl" \
    --model-choice "$MODEL_CHOICE" --max-length "$TRAIN_MAX_LENGTH" --output-dir "$OUT/row_gate_$ARM" | tee "$OUT/row_gate_$ARM.json.part"
  mv -f "$OUT/row_gate_$ARM.json.part" "$OUT/row_gate_$ARM.json"
done
echo "v22-rows-complete"
