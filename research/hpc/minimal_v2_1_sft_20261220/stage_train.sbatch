#!/usr/bin/env bash
#SBATCH --job-name=mv21-train
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=224G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_v2_1_sft_20261220/logs/%x-%j.out
set -euo pipefail
WORK=/scratch/yx3882/minimal_v2_1_sft_20261220
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_v2_1_sft_20261220/cell.env"
cell_environment
resolve_start
resolve_training
MODE=${SFT_MODE:-full}
case "$MODE" in
  full)
    STAGE_DIR=$OUT/pass_$START_NAME
    TRAIN_ROWS=$TRAIN_VIEW
    VALIDATION_ROWS=$VALIDATION_VIEW
    SAVE_STEPS=$SFT_SAVE_STEPS
    EVAL_STEPS=$SFT_EVAL_STEPS
    SELECT_BEST_ARGS=("${BEST_MODEL_ARGS[@]}")
    export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl
    ;;
  smoke)
    STAGE_DIR=$OUT/smoke_$START_NAME
    TRAIN_ROWS=$STAGE_DIR/rows/train.jsonl
    VALIDATION_ROWS=$STAGE_DIR/rows/validation.jsonl
    SAVE_STEPS=2
    EVAL_STEPS=4
    SELECT_BEST_ARGS=("${BEST_MODEL_ARGS[@]}")
    export MINIMAL_GATE_CACHE=$STAGE_DIR/row_gate_cache.pkl
    ;;
  *) echo "SFT_MODE must be full or smoke, got $MODE" >&2; exit 2 ;;
esac
TRAIN_COMMAND=("$PY" "$TOOLS/train_sft.py")
if (( SFT_GPUS > 1 )); then
  TORCHRUN="$(dirname "$PY")/torchrun"
  TRAIN_COMMAND=("$TORCHRUN" --standalone --nproc_per_node="$SFT_GPUS" "$TOOLS/train_sft.py")
fi
TRAIN_DIR=$STAGE_DIR/training
RECEIPT=$STAGE_DIR/training.done
echo "[train:$MODE:$START_NAME] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
echo "[train:$MODE:$START_NAME] source $(git -C "$SRC" rev-parse HEAD) row limit $TRAIN_MAX_LENGTH tokens lr $START_LEARNING_RATE precision $SFT_PRECISION gpus $SFT_GPUS batch ${SFT_BATCH_SIZE}x${SFT_GRAD_ACCUM}"
if [[ -s "$RECEIPT" ]]; then
  echo "[train:$MODE:$START_NAME] receipt present; nothing to train"
  echo "mv21-train-$MODE-$START_NAME-complete"
  exit 0
fi
if another_link_running; then
  echo "[train:$MODE:$START_NAME] another link of $SLURM_JOB_NAME is running; leaving it the output directory" >&2
  exit 3
fi
if (( SFT_GPUS > 1 )); then
  visible_gpus=0
  if command -v nvidia-smi >/dev/null 2>&1; then
    visible_gpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | grep -c . || true)
  fi
  if (( visible_gpus < SFT_GPUS )); then
    echo "SFT_GPUS=$SFT_GPUS requested, but only $visible_gpus visible CUDA devices allocated" >&2
    exit 2
  fi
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
read -r TRAIN_MAX_STEPS TRAIN_ROW_COUNT < <(
"$PY" - "$TRAIN_ROWS" "$VALIDATION_ROWS" "$ENV_CONTRACT" <<'PY' | tail -1
import json, math, sys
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
if [[ "$MODE" == smoke ]]; then
  TRAIN_MAX_STEPS=4
elif [[ -n "${SFT_MAX_STEPS_OVERRIDE:-}" ]]; then
  TRAIN_MAX_STEPS=$SFT_MAX_STEPS_OVERRIDE
fi
echo "[train:$MODE:$START_NAME] $TRAIN_ROW_COUNT rows -> $TRAIN_MAX_STEPS optimizer steps; save every $SAVE_STEPS, validate every $EVAL_STEPS"
if [[ "$MODE" == smoke && ! -s "$STAGE_DIR/gate_timing.json" ]]; then
  "$PY" "$TOOLS/row_gate.py" gate --train "$TRAIN_ROWS" --validation "$VALIDATION_ROWS" \
    --model-choice "$MODEL_CHOICE" --max-length "$TRAIN_MAX_LENGTH" --output-dir "$TRAIN_DIR" | tee "$STAGE_DIR/gate_timing.json"
fi

run_trainer() {
  local target_dir=$1 target_steps=$2
  shift 2
  "${TRAIN_COMMAND[@]}" \
    --model-choice "$MODEL_CHOICE" \
    --train "$TRAIN_ROWS" \
    --validation "$VALIDATION_ROWS" \
    "${START_ARGS[@]}" \
    --output-dir "$target_dir" \
    --max-length "$TRAIN_MAX_LENGTH" \
    --strict-prompt-length \
    --supervised-logits-only \
    --gradient-checkpointing "$SFT_GRADIENT_CHECKPOINTING" \
    "${PRECISION_ARGS[@]}" \
    "${FAST_KERNEL_ARGS[@]}" \
    "${SELECT_BEST_ARGS[@]}" \
    --batch-size "$SFT_BATCH_SIZE" \
    --gradient-accumulation-steps "$SFT_GRAD_ACCUM" \
    --learning-rate "$START_LEARNING_RATE" \
    --epochs 1 \
    --max-steps "$target_steps" \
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
    "$@"
}

if [[ ! -s "$TRAIN_DIR/lora/adapter_model.safetensors" || ! -s "$TRAIN_DIR/research_run.json" ]]; then
  resume_args=()
  checkpoint_path=$("$PY" -m psse_env.sft.research_checkpoint \
    --output-dir "$TRAIN_DIR" --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS" \
    "${CHECKPOINT_WORLD_ARGS[@]}")
  if [[ -n "$checkpoint_path" ]]; then
    echo "[train:$MODE:$START_NAME] resuming from newest complete checkpoint: $checkpoint_path"
    resume_args+=(--resume-from-checkpoint "$checkpoint_path")
  fi
  if [[ "$MODE" == full ]]; then prune_checkpoints "$TRAIN_DIR" "$checkpoint_path"; fi
  run_trainer "$TRAIN_DIR" "$TRAIN_MAX_STEPS" "${resume_args[@]}"
fi

if [[ "$MODE" == smoke ]]; then
  # Real 2-GPU continuous vs. checkpoint-resumed equivalence gate (verifies data_seed + sharded RNG determinism):
  # train 2 steps, copy checkpoint-2 into a clean sibling dir, resume to step 4, and compare steps 3 & 4 against the
  # unbroken 4-step smoke run above.
  RESUME_PROBE_DIR=$STAGE_DIR/resume_equivalence
  if [[ ! -s "$STAGE_DIR/resume_equivalence.json" ]]; then
    rm -rf "$RESUME_PROBE_DIR"
    mkdir -p "$RESUME_PROBE_DIR"
    cp -a "$TRAIN_DIR/checkpoint-2" "$RESUME_PROBE_DIR/checkpoint-2"
    ckpt2=$("$PY" -m psse_env.sft.research_checkpoint \
      --output-dir "$RESUME_PROBE_DIR" --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS")
    [[ -n "$ckpt2" ]] || { echo "checkpoint-2 missing or invalid in smoke" >&2; exit 2; }
    run_trainer "$RESUME_PROBE_DIR" 4 --resume-from-checkpoint "$ckpt2"
    "$PY" - "$TRAIN_DIR" "$RESUME_PROBE_DIR" "$STAGE_DIR/resume_equivalence.json" <<'PY'
import json, sys
from pathlib import Path
cont_dir, res_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cont_hist = json.loads((cont_dir / "trainer_state.json").read_text(encoding="utf-8")).get("log_history") or []
res_hist = json.loads((res_dir / "trainer_state.json").read_text(encoding="utf-8")).get("log_history") or []
cont_losses = {int(e["step"]): float(e["loss"]) for e in cont_hist if "loss" in e and "step" in e}
res_losses = {int(e["step"]): float(e["loss"]) for e in res_hist if "loss" in e and "step" in e}
cont_eval = {int(e["step"]): float(e["eval_loss"]) for e in cont_hist if "eval_loss" in e and "step" in e}
res_eval = {int(e["step"]): float(e["eval_loss"]) for e in res_hist if "eval_loss" in e and "step" in e}
diffs = {step: abs(cont_losses[step] - res_losses[step]) for step in (3, 4)}
eval_diff = abs(cont_eval[4] - res_eval[4])
# Under bf16 fused kernels on 2 GPUs, identical batch ordering matches within ~1e-3 (whereas different batch order differs by >0.1).
passed = all(d <= 5e-3 for d in diffs.values()) and eval_diff <= 5e-3
report = {"passed": passed, "continuous_losses": cont_losses, "resumed_losses": res_losses,
          "step_abs_diffs": diffs, "eval_step4_abs_diff": eval_diff}
out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("[smoke:resume_equivalence]", json.dumps(report, sort_keys=True))
if not passed:
    raise SystemExit(f"2-GPU checkpoint resume diverged from continuous run: {report}")
PY
  fi
else
  prune_checkpoints "$TRAIN_DIR"
fi

"$PY" - "$TRAIN_DIR" "$RECEIPT" "$MODE" "$TRAIN_ROW_COUNT" "$TRAIN_MAX_STEPS" "$START_NAME" "$START_ADAPTER" "$ROWS_MANIFEST" "$SAVE_STEPS" "$EVAL_STEPS" "$START_LEARNING_RATE" "$ENV_CONTRACT" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
from psse_env.dagger.release_factories import checkpoint_tree_sha256

train_dir = Path(sys.argv[1])
run = json.loads((train_dir / "research_run.json").read_text(encoding="utf-8"))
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
    "published_best_checkpoint": run.get("published_best_checkpoint"),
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
print(json.dumps({key: payload[key] for key in ("mode", "start", "learning_rate", "train_rows", "max_steps", "global_step", "published_best_checkpoint", "research_run_passed")}))
PY
echo "mv21-train-$MODE-$START_NAME-complete"
