#!/usr/bin/env bash
#SBATCH --job-name=v22-eval
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=l40s|a100|rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_20261228/logs/%x-%j.out
# One adapter on one set of cases (EVAL_NAME), greedy, prompted in the format it was trained on:
#   V22_ARM=<arm> EVAL_STEP=<step>     an arm's adapter of that step: the copy of an evaluation point, or the adapter
#                                      of the step the arm's pass ended on
#   V22_REFERENCE=<name>               a reference adapter (cell.env, REFERENCES), in the classic prompt
# A later start skips the episodes that are there.
set -euo pipefail
WORK=/scratch/yx3882/sft_v22_20261228
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_20261228/cell.env"
cell_environment
: "${EVAL_NAME:?EVAL_NAME must be one of ${EVAL_NAMES[*]}}"
EXTRA_EVAL_ARGS=()
case "$EVAL_NAME" in
  panel128) SUITE=$PANEL128_SUITE; REFERENCE=$DEV_REFERENCE ;;
  panel128_forced_spectra) SUITE=$PANEL128_SUITE; REFERENCE=$DEV_REFERENCE; EXTRA_EVAL_ARGS=(--force-opening-view spectra) ;;
  old300) SUITE=$OLD300_SUITE; REFERENCE=$OLD300_REFERENCE ;;
  *) echo "EVAL_NAME must be one of ${EVAL_NAMES[*]}, got $EVAL_NAME" >&2; exit 2 ;;
esac
if [[ -n "${V22_REFERENCE:-}" ]]; then
  WHAT=ref_$V22_REFERENCE
  ADAPTER=$(reference_adapter "$V22_REFERENCE")
  PROMPT_FORMAT=classic
  EVAL_DIR=$OUT/eval/$WHAT/$EVAL_NAME
else
  resolve_arm
  : "${EVAL_STEP:?EVAL_STEP must be a step of the pass of $ARM}"
  [[ "$EVAL_STEP" =~ ^[0-9]+$ ]] || { echo "EVAL_STEP must be a step number, got $EVAL_STEP" >&2; exit 2; }
  WHAT=$ARM/step_$EVAL_STEP
  PROMPT_FORMAT=$ARM_FORMAT
  EVAL_DIR=$OUT/eval/$WHAT/$EVAL_NAME
  POINT=$POINTS_DIR/step_$EVAL_STEP
  if [[ -s "$POINT/snapshot.json" ]]; then
    ADAPTER=$POINT/adapter
  elif [[ -s "$RECEIPT" ]] && grep -q "\"stopped_after_step\": $EVAL_STEP\b" "$RECEIPT"; then
    ADAPTER=$TRAIN_DIR/lora
  else
    echo "the adapter of step $EVAL_STEP of $ARM is not there yet: no copy in $POINT, and no receipt of a pass that ended on that step" >&2
    exit 2
  fi
fi
mkdir -p "$LOGS" "$EVAL_DIR"
cd "$SRC"
echo "[eval:$WHAT:$EVAL_NAME] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ) adapter $ADAPTER"
if [[ ! -s "$EVAL_DIR/evaluation.json" ]]; then
  [[ -s "$ADAPTER/adapter_model.safetensors" ]] || { echo "the adapter is not there: $ADAPTER" >&2; exit 2; }
  [[ -e "$SUITE" ]] || { echo "suite missing: $SUITE" >&2; exit 2; }
  if another_link_running; then
    echo "[eval:$WHAT:$EVAL_NAME] another job of this name is running; leaving it the output directory" >&2
    exit 3
  fi
  check_stack "$EVAL_DIR"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    >> "$LOGS/gpu-util-eval-${WHAT//\//-}-$EVAL_NAME-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
  GPU_SAMPLER_PID=$!
  cleanup() { kill "$GPU_SAMPLER_PID" 2>/dev/null || true; }
  trap cleanup EXIT

  EVALUATE=("$PY" -m research.minimal_env.evaluate --suite "$SUITE" --adapter "$ADAPTER" --output-dir "$EVAL_DIR"
            --model-choice "$MODEL_CHOICE" --max-actions "$EVAL_MAX_ACTIONS" --table-versions "$EVAL_TABLE_VERSIONS"
            --contract "$ENV_CONTRACT" --reference "$REFERENCE" --prompt-format "$PROMPT_FORMAT" "${EXTRA_EVAL_ARGS[@]}")
  if [[ -z "${EVAL_WORKERS:-}" ]]; then
    gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
    EVAL_WORKERS=$(eval_workers_for "${gpu_mib:-0}")
  fi
  echo "[eval:$WHAT:$EVAL_NAME] $EVAL_WORKERS worker(s) $(date -u +%FT%TZ)"
  if [[ "$EVAL_WORKERS" -gt 1 ]]; then
    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / EVAL_WORKERS ))
    pids=()
    for (( s = 0; s < EVAL_WORKERS; s++ )); do
      "${EVALUATE[@]}" --shard "$s/$EVAL_WORKERS" >> "$LOGS/eval-${WHAT//\//-}-$EVAL_NAME-${SLURM_JOB_ID:-manual}-shard$s.out" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || { echo "evaluation shard failed (pid $pid)" >&2; exit 1; }; done
  else
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
  fi
  "${EVALUATE[@]}"
fi
# The report is brought up to date with whatever has finished.
"$PY" "$CELL/report.py" --out "$OUT" || echo "[eval:$WHAT:$EVAL_NAME] the report could not be written yet" >&2
echo "v22-eval-${WHAT//\//-}-$EVAL_NAME-complete"
