#!/usr/bin/env bash
#SBATCH --job-name=fmt22-train
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=224G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_format_20261226/logs/%x-%j.out
# One link of one arm's pilot (FMT_ARM): the first PILOT_STEPS steps of a whole pass over that arm's rows, from the
# base model, with the trainer call of the SFT-v2.1 base pass.  FMT_MODE=smoke runs four steps on 200 rows instead.
# A link resumes from the newest checkpoint; the receipt (pilot.done) ends the chain.
set -euo pipefail
WORK=/scratch/yx3882/sft_v22_format_20261226
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_format_20261226/cell.env"
cell_environment
resolve_arm
MODE=${FMT_MODE:-pilot}
case "$MODE" in
  pilot)
    STAGE_DIR=$OUT/pilot_$ARM
    TRAIN_ROWS=$ARM_ROWS/train.jsonl
    VALIDATION_ROWS=$ARM_ROWS/validation.jsonl
    STOP_STEP=$PILOT_STEPS
    SAVE_STEPS=$SFT_SAVE_STEPS
    EVAL_STEPS=$SFT_EVAL_STEPS
    export MINIMAL_GATE_CACHE=$ARM_GATE_CACHE
    export PSSE_SFT_COMPACT_ROW_CACHE=$OUT/row_gate_cache_$ARM.compact
    ;;
  smoke)
    STAGE_DIR=$OUT/smoke_$ARM
    TRAIN_ROWS=$STAGE_DIR/rows/train.jsonl
    VALIDATION_ROWS=$STAGE_DIR/rows/validation.jsonl
    STOP_STEP=4
    SAVE_STEPS=2
    EVAL_STEPS=4
    export MINIMAL_GATE_CACHE=$STAGE_DIR/row_gate_cache.pkl
    export PSSE_SFT_COMPACT_ROW_CACHE=$STAGE_DIR/row_gate_cache.compact
    ;;
  *) echo "FMT_MODE must be pilot or smoke, got $MODE" >&2; exit 2 ;;
esac
TRAIN_DIR=$STAGE_DIR/training
RECEIPT=$STAGE_DIR/pilot.done
FAIL_MARKER=$STAGE_DIR/pilot.failed
[[ "${FMT_CLEAR_FAIL:-0}" == "1" ]] && rm -f "$FAIL_MARKER"
echo "[train:$MODE:$ARM] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
echo "[train:$MODE:$ARM] source $(git -C "$SRC" rev-parse HEAD) prompt format $ARM_FORMAT lr $SFT_LEARNING_RATE gpus $SFT_GPUS batch ${SFT_BATCH_SIZE}x${SFT_GRAD_ACCUM} attention ${FMT_ATTN:-stock}"
if [[ -s "$RECEIPT" ]]; then
  echo "[train:$MODE:$ARM] receipt present; nothing to train"
  cancel_waiting_links
  echo "fmt22-train-$MODE-$ARM-complete"
  exit 0
fi
if [[ -s "$FAIL_MARKER" ]]; then
  echo "[train:$MODE:$ARM] an earlier link failed ($(cat "$FAIL_MARKER")); not trying again (FMT_CLEAR_FAIL=1 clears it)" >&2
  exit 2
fi
if another_link_running; then
  echo "[train:$MODE:$ARM] another link of $SLURM_JOB_NAME is running; leaving it the output directory" >&2
  exit 3
fi
[[ -s "$ARM_ROWS/train.jsonl" && -s "$ARM_ROWS/validation.jsonl" ]] || { echo "rows missing under $ARM_ROWS: run the rows stage first" >&2; exit 2; }
mkdir -p "$LOGS" "$TRAIN_DIR"

GPU_SAMPLER_PID=
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader \
    > "$LOGS/gpu-train-$MODE-$ARM-${SLURM_JOB_ID:-manual}-r${SLURM_RESTART_COUNT:-0}.csv" || true
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    >> "$LOGS/gpu-util-train-$MODE-$ARM-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
  GPU_SAMPLER_PID=$!
fi
# When each checkpoint appeared (one every SAVE_STEPS steps): compare_arms.py reads the seconds a step takes from it.
PROGRESS_CSV=$LOGS/progress-train-$MODE-$ARM-${SLURM_JOB_ID:-manual}.csv
(
  set +e
  while true; do
    newest=$(ls -d "$TRAIN_DIR"/checkpoint-* 2>/dev/null | sed 's#.*/checkpoint-##' | grep -E '^[0-9]+$' | sort -n | tail -n 1)
    echo "$(date +%s),${newest:-0}" >> "$PROGRESS_CSV"
    sleep 20
  done
) &
PROGRESS_SAMPLER_PID=$!
PREEMPTING=0
stage_cleanup() {
  [[ -n "${GPU_SAMPLER_PID:-}" ]] && kill "$GPU_SAMPLER_PID" 2>/dev/null || true
  [[ -n "${PROGRESS_SAMPLER_PID:-}" ]] && kill "$PROGRESS_SAMPLER_PID" 2>/dev/null || true
}
on_preempt_signal() { PREEMPTING=1; stage_cleanup; exit 143; }
trap stage_cleanup EXIT
trap on_preempt_signal TERM INT USR1

cd "$SRC"
if [[ "$MODE" == smoke && ! ( -s "$TRAIN_ROWS" && -s "$VALIDATION_ROWS" ) ]]; then
  "$PY" "$TOOLS/row_gate.py" rows --train "$ARM_ROWS/train.jsonl" --validation "$ARM_ROWS/validation.jsonl" --out-dir "$STAGE_DIR/rows" \
    --train-rows "$SMOKE_TRAIN_ROWS" --validation-rows "$SMOKE_VALIDATION_ROWS" --seed "$SFT_SEED"
fi
# The whole pass's length: the schedule is laid out over it, and the trainer is told to stop at STOP_STEP.
read -r PASS_STEPS TRAIN_ROW_COUNT < <(
"$PY" - "$TRAIN_ROWS" "$VALIDATION_ROWS" "$ENV_CONTRACT" "$ARM_FORMAT" <<'PY' | tail -1
import json, math, sys
contract, prompt_format = sys.argv[3], sys.argv[4]
counts = []
for path in sys.argv[1:3]:
    count = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            metadata = json.loads(line).get("metadata") or {}
            if metadata.get("protocol") != contract:
                raise SystemExit(f"{path}: a row is not of {contract}")
            if metadata.get("prompt_format", "classic") != prompt_format:
                raise SystemExit(f"{path}: a row is written in {metadata.get('prompt_format', 'classic')}, not in {prompt_format}")
            count += 1
    counts.append(count)
if not all(counts):
    raise SystemExit("empty row file")
print(math.ceil(counts[0] / 4), counts[0])
PY
)
(( STOP_STEP <= PASS_STEPS )) || { echo "the pilot's $STOP_STEP steps are more than the pass's $PASS_STEPS" >&2; exit 2; }
echo "[train:$MODE:$ARM] $TRAIN_ROW_COUNT rows -> a pass of $PASS_STEPS steps, stopped after $STOP_STEP; save every $SAVE_STEPS, validate every $EVAL_STEPS"
export PSSE_SFT_STOP_AFTER_STEP=$STOP_STEP
export PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS=1 PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS=1
# The format the adapter reads, beside it: the evaluation refuses to prompt it in another.
"$PY" -c 'import sys; from psse_env.minimal.compact_format import write_prompt_format; write_prompt_format(sys.argv[1], sys.argv[2])' "$TRAIN_DIR" "$ARM_FORMAT"

visible_gpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | grep -c . || true)
(( visible_gpus >= SFT_GPUS )) || { echo "$SFT_GPUS cards asked for, $visible_gpus visible" >&2; exit 2; }
ATTENTION_ARGS=()
[[ -n "$FMT_ATTN" ]] && ATTENTION_ARGS=(--attn-implementation "$FMT_ATTN")
if [[ ! -s "$TRAIN_DIR/lora/adapter_model.safetensors" || ! -s "$TRAIN_DIR/research_run.json" ]]; then
  resume_args=()
  checkpoint_path=$("$PY" -m psse_env.sft.research_checkpoint \
    --output-dir "$TRAIN_DIR" --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS")
  if [[ -n "$checkpoint_path" ]]; then
    echo "[train:$MODE:$ARM] resuming from the newest complete checkpoint: $checkpoint_path"
    resume_args+=(--resume-from-checkpoint "$checkpoint_path")
  fi
  prune_checkpoints "$TRAIN_DIR" "$checkpoint_path"
  set +e
  "$(dirname "$PY")/torchrun" --standalone --nproc_per_node="$SFT_GPUS" "$TOOLS/train_sft.py" \
    --model-choice "$MODEL_CHOICE" \
    --train "$TRAIN_ROWS" \
    --validation "$VALIDATION_ROWS" \
    --output-dir "$TRAIN_DIR" \
    --max-length "$TRAIN_MAX_LENGTH" \
    --strict-prompt-length \
    --supervised-logits-only \
    --gradient-checkpointing "$SFT_GRADIENT_CHECKPOINTING" \
    --no-load-in-4bit \
    --optimizer adamw_torch_fused \
    --tf32 \
    --bf16-full-eval \
    "${ATTENTION_ARGS[@]}" \
    --batch-size "$SFT_BATCH_SIZE" \
    --gradient-accumulation-steps "$SFT_GRAD_ACCUM" \
    --learning-rate "$SFT_LEARNING_RATE" \
    --epochs 1 \
    --max-steps "$PASS_STEPS" \
    --logging-steps 1 \
    --save-steps "$SAVE_STEPS" \
    --eval-steps "$EVAL_STEPS" \
    --lora-rank 16 \
    --lora-alpha 16 \
    --lora-dropout 0 \
    --smoke-steps 1 \
    --reload-canaries 1 \
    --reload-canary-pool 8 \
    --seed "$SFT_SEED" \
    --run-name "$SFT_RUN_NAME-$MODE-$ARM" \
    --report-to none \
    "${resume_args[@]}"
  train_rc=$?
  set -e
  if (( train_rc != 0 )); then
    sleep 2
    if (( PREEMPTING == 0 && train_rc < 128 )); then
      # A failure of the run itself, not a preemption: the links that wait would only fail the same way.
      echo "trainer exit $train_rc, job ${SLURM_JOB_ID:-manual}, $(date -u +%FT%TZ)" > "$FAIL_MARKER"
      cancel_waiting_links
    fi
    echo "[train:$MODE:$ARM] the trainer ended with $train_rc" >&2
    exit "$train_rc"
  fi
fi

# The receipt: the adapter in training/lora is the model after STOP_STEP steps (no best-checkpoint selection here).
"$PY" - "$TRAIN_DIR" "$RECEIPT" "$ARM" "$ARM_FORMAT" "$STOP_STEP" "$PASS_STEPS" "$TRAIN_ROW_COUNT" "$(git -C "$SRC" rev-parse HEAD)" "${FMT_ATTN:-stock}" <<'PY'
import json, os, sys
from pathlib import Path
train_dir, receipt, arm, prompt_format, stop, pass_steps, rows, commit, attention = sys.argv[1:10]
run = json.loads((Path(train_dir) / "research_run.json").read_text(encoding="utf-8"))
state = json.loads((Path(train_dir) / "trainer_state.json").read_text(encoding="utf-8"))
if run.get("passed") is not True:
    raise SystemExit("research_run.json does not say the run passed")
if int(state["global_step"]) != int(stop):
    raise SystemExit(f"the trainer ended at step {state['global_step']}, not at {stop}")
if not (Path(train_dir) / f"checkpoint-{stop}").is_dir():
    raise SystemExit(f"no checkpoint-{stop}")
payload = {
    "arm": arm, "prompt_format": prompt_format, "stopped_after_step": int(stop), "pass_steps": int(pass_steps),
    "train_rows": int(rows), "source_commit": commit, "attention": attention,
    "validation_loss": {str(e["step"]): e["eval_loss"] for e in state["log_history"] if "eval_loss" in e},
    "tokens_seen": next((e["num_tokens"] for e in reversed(state["log_history"]) if "num_tokens" in e), None),
    "adapter": str(Path(train_dir) / "lora"), "research_run_passed": True,
}
temporary = receipt + f".tmp-{os.getpid()}"
Path(temporary).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, receipt)
print("[receipt]", json.dumps(payload, sort_keys=True))
PY
cancel_waiting_links
echo "fmt22-train-$MODE-$ARM-complete"
