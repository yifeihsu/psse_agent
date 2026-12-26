#!/usr/bin/env bash
#SBATCH --job-name=mv2-train
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_v2_sft_20261207/logs/%x-%j.out
# The supervised pass on the rows of minimal_env_v2: the trainer and the trainer settings of the first supervised
# pass (research/hpc/minimal_sft_20261115), entered through research/minimal_env/train_sft.py, which keeps each
# row's own ten tools.  SFT_START names where the pass starts (cell.env): base or sft1.  Two settings follow the
# start: a new LoRA on the base model takes no --initial-adapter and the base rate.  max-steps is ceil(rows / 4),
# read from the row file here.
#
# --supervised-logits-only (psse_env/sft/supervised_logits.py): the loss computed from the logits of the target's
# span alone.  It is the same loss.  Without it the model projects every prompt position onto the vocabulary, about
# 1 MB a position, several copies at once: the first pass's first smoke (job 23284023, 2026-11-15) ran out of a
# 95 GB card on a row of 15,237 tokens, and these rows reach 19,088.
#
# The card list has b200 beside the four of the evaluation (the user, 2026-11-17, for training jobs: a pass keeps
# a card above 90% busy).  Host memory as the first pass: its row gate held 15.7 GB for 147 million tokens, so the
# 281 million of these rows are about 30 GB of the 96.
#
# SFT_MODE=smoke runs the same path on about 200 rows for two optimizer steps, the longest row of the view first,
# saving at each step and validating at the second, and first times the row gate on them.
#
# Output-guarded and resumable.  A preemption requeue restarts this script, which resumes from the newest complete
# checkpoint.  --requeue does not restart a job that reaches its time limit, so the pass runs as a chain of these
# jobs (submit_cell.sh); each link does the same.
set -euo pipefail
WORK=/scratch/yx3882/minimal_v2_sft_20261207
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_v2_sft_20261207/cell.env"
cell_environment
resolve_start
MODE=${SFT_MODE:-full}
case "$MODE" in
  full)
    STAGE_DIR=$OUT/pass_$START_NAME
    TRAIN_ROWS=$TRAIN_VIEW
    VALIDATION_ROWS=$VALIDATION_VIEW
    SAVE_STEPS=$SFT_SAVE_STEPS
    EVAL_STEPS=$SFT_EVAL_STEPS
    # The CPU row gate's result, the same for either start.
    export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl
    ;;
  smoke)
    STAGE_DIR=$OUT/smoke_$START_NAME
    TRAIN_ROWS=$STAGE_DIR/rows/train.jsonl
    VALIDATION_ROWS=$STAGE_DIR/rows/validation.jsonl
    SAVE_STEPS=1
    EVAL_STEPS=2
    export MINIMAL_GATE_CACHE=$STAGE_DIR/row_gate_cache.pkl
    ;;
  *) echo "SFT_MODE must be full or smoke, got $MODE" >&2; exit 2 ;;
esac
TRAIN_COMMAND=("$PY" "$TOOLS/train_sft.py")
TRAIN_DIR=$STAGE_DIR/training
RECEIPT=$STAGE_DIR/training.done
echo "[train:$MODE:$START_NAME] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
echo "[train:$MODE:$START_NAME] source $(git -C "$SRC" rev-parse HEAD) row limit $TRAIN_MAX_LENGTH tokens learning rate $START_LEARNING_RATE"
if [[ -s "$RECEIPT" ]]; then
  echo "[train:$MODE:$START_NAME] receipt present; nothing to train"
  echo "mv2-train-$MODE-$START_NAME-complete"
  exit 0
fi
if another_link_running; then
  echo "[train:$MODE:$START_NAME] another link of $SLURM_JOB_NAME is running; leaving it the output directory" >&2
  exit 3
fi
[[ -s "$TRAIN_VIEW" && -s "$VALIDATION_VIEW" ]] || { echo "rows missing under $DATA/rows: deploy them first" >&2; exit 2; }
if [[ -n "$START_ADAPTER" ]]; then
  [[ -s "$START_ADAPTER/adapter_model.safetensors" ]] || { echo "start adapter missing: $START_ADAPTER" >&2; exit 2; }
fi
mkdir -p "$TRAIN_DIR"
nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader \
  > "$LOGS/gpu-train-$MODE-$START_NAME-${SLURM_JOB_ID:-manual}-r${SLURM_RESTART_COUNT:-0}.csv" || true
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  >> "$LOGS/gpu-util-train-$MODE-$START_NAME-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
GPU_SAMPLER_PID=$!
stage_cleanup() { kill "$GPU_SAMPLER_PID" 2>/dev/null || true; }
trap stage_cleanup EXIT

cd "$SRC"
if [[ "$MODE" == smoke && ! ( -s "$TRAIN_ROWS" && -s "$VALIDATION_ROWS" ) ]]; then
  "$PY" "$TOOLS/row_gate.py" rows --train "$TRAIN_VIEW" --validation "$VALIDATION_VIEW" --out-dir "$STAGE_DIR/rows" \
    --train-rows "$SMOKE_TRAIN_ROWS" --validation-rows "$SMOKE_VALIDATION_ROWS" --seed "$SFT_SEED"
fi
# The step count is read from the same file the trainer reads, never from a note or a receipt; every row must be a
# row of this cell's contract.
read -r TRAIN_MAX_STEPS TRAIN_ROW_COUNT < <(
"$PY" - "$TRAIN_ROWS" "$VALIDATION_ROWS" "$ENV_CONTRACT" <<'PY' | tail -1
import json
import math
import sys
from psse_env.minimal.env import CONTRACTS
ROW_PROTOCOL = sys.argv[3]
if ROW_PROTOCOL not in CONTRACTS:
    raise SystemExit(f"{ROW_PROTOCOL} is not a contract of the minimal environment")
counts = []
for path in sys.argv[1:3]:
    count = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if (row.get("metadata") or {}).get("protocol") != ROW_PROTOCOL:
                raise SystemExit(f"{path}: {row.get('example_id')} is not a row of {ROW_PROTOCOL}")
            count += 1
    counts.append(count)
if not all(counts):
    raise SystemExit("empty row file")
print(math.ceil(counts[0] / 4), counts[0])
PY
)
if [[ "$MODE" == smoke ]]; then TRAIN_MAX_STEPS=2; fi
echo "[train:$MODE:$START_NAME] $TRAIN_ROW_COUNT rows -> $TRAIN_MAX_STEPS optimizer steps; save every $SAVE_STEPS, validate every $EVAL_STEPS"
if [[ "$MODE" == smoke && ! -s "$STAGE_DIR/gate_timing.json" ]]; then
  "$PY" "$TOOLS/row_gate.py" gate --train "$TRAIN_ROWS" --validation "$VALIDATION_ROWS" \
    --model-choice "$MODEL_CHOICE" --max-length "$TRAIN_MAX_LENGTH" --output-dir "$TRAIN_DIR" | tee "$STAGE_DIR/gate_timing.json"
fi

if [[ ! -s "$TRAIN_DIR/lora/adapter_model.safetensors" || ! -s "$TRAIN_DIR/research_run.json" ]]; then
  resume_args=()
  checkpoint_path=$("$PY" -m psse_env.sft.research_checkpoint \
    --output-dir "$TRAIN_DIR" --expected-base-model "$MODEL_ID" || true)
  if [[ -n "$checkpoint_path" ]]; then
    echo "[train:$MODE:$START_NAME] resuming from newest complete checkpoint: $checkpoint_path"
    resume_args+=(--resume-from-checkpoint "$checkpoint_path")
  fi
  if [[ "$MODE" == full ]]; then prune_checkpoints "$TRAIN_DIR" "$checkpoint_path"; fi
  "${TRAIN_COMMAND[@]}" \
    --model-choice "$MODEL_CHOICE" \
    --train "$TRAIN_ROWS" \
    --validation "$VALIDATION_ROWS" \
    "${START_ARGS[@]}" \
    --output-dir "$TRAIN_DIR" \
    --max-length "$TRAIN_MAX_LENGTH" \
    --strict-prompt-length \
    --supervised-logits-only \
    --batch-size 1 \
    --gradient-accumulation-steps 4 \
    --learning-rate "$START_LEARNING_RATE" \
    --epochs 1 \
    --max-steps "$TRAIN_MAX_STEPS" \
    --logging-steps 1 \
    --save-steps "$SAVE_STEPS" \
    --eval-steps "$EVAL_STEPS" \
    --lora-rank 16 \
    --lora-alpha 16 \
    --lora-dropout 0 \
    --smoke-steps 1 \
    --reload-canaries 1 \
    --seed "$SFT_SEED" \
    --run-name "$SFT_RUN_NAME-$MODE-$START_NAME" \
    --report-to none \
    "${resume_args[@]}"
fi
if [[ "$MODE" == smoke ]]; then
  # The resume path of the long job: what it would pick from what this run saved.
  checkpoint_path=$("$PY" -m psse_env.sft.research_checkpoint --output-dir "$TRAIN_DIR" --expected-base-model "$MODEL_ID")
  [[ -n "$checkpoint_path" ]] || { echo "no complete checkpoint after the smoke" >&2; exit 2; }
  echo "[train:smoke:$START_NAME] a resume would start from $checkpoint_path"
else
  prune_checkpoints "$TRAIN_DIR"
fi
"$PY" - "$TRAIN_DIR" "$RECEIPT" "$MODE" "$TRAIN_ROW_COUNT" "$TRAIN_MAX_STEPS" "$START_NAME" "$START_ADAPTER" "$ROWS_MANIFEST" "$SAVE_STEPS" "$EVAL_STEPS" "$START_LEARNING_RATE" "$ENV_CONTRACT" <<'PY'
import json
import os
import sys
import tempfile
from pathlib import Path
from psse_env.dagger.release_factories import checkpoint_tree_sha256

train_dir = Path(sys.argv[1])
run = json.loads((train_dir / "research_run.json").read_text(encoding="utf-8"))
# A later link must not turn a failed reload or canary into a receipt.
if run.get("passed") is not True:
    raise SystemExit(f"{train_dir / 'research_run.json'} did not pass: see its reload and completion_errors")
state_path = train_dir / "trainer_state.json"
state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
manifest_path = Path(sys.argv[8])
start = sys.argv[6]
payload = {
    "contract": "minimal_sft_training_done_v1",
    "environment_contract": sys.argv[12],
    "mode": sys.argv[3],
    "train_rows": int(sys.argv[4]),
    "max_steps": int(sys.argv[5]),
    "save_steps": int(sys.argv[9]),
    "eval_steps": int(sys.argv[10]),
    "global_step": state.get("global_step"),
    "start": start,
    "learning_rate": float(sys.argv[11]),
    "start_adapter_path": sys.argv[7] or None,
    "start_adapter_tree_sha256": checkpoint_tree_sha256(sys.argv[7]) if sys.argv[7] else None,
    "adapter_path": str(train_dir / "lora"),
    "adapter_tree_sha256": checkpoint_tree_sha256(train_dir / "lora"),
    "rows_manifest": json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None,
    "validation_losses": [{"step": entry.get("step"), "eval_loss": entry["eval_loss"]}
                           for entry in state.get("log_history", []) if "eval_loss" in entry],
    "reload": run.get("reload"),
    "research_run_passed": run.get("passed"),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
}
output = Path(sys.argv[2])
fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
with os.fdopen(fd, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(temporary, output)
print(json.dumps({key: payload[key] for key in ("mode", "start", "learning_rate", "train_rows", "max_steps", "global_step", "research_run_passed")}))
PY
echo "mv2-train-$MODE-$START_NAME-complete"
