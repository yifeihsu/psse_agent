#!/usr/bin/env bash
#SBATCH --job-name=fmt22-eval
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_format_20261226/logs/%x-%j.out
# One arm's pilot adapter (FMT_ARM) on one set of cases (EVAL_NAME), greedy, prompted in the arm's own format.
# A later start skips the episodes that are there.
set -euo pipefail
WORK=/scratch/yx3882/sft_v22_format_20261226
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_format_20261226/cell.env"
cell_environment
resolve_arm
: "${EVAL_NAME:?EVAL_NAME must be one of ${EVAL_NAMES[*]}}"
EXTRA_EVAL_ARGS=()
case "$EVAL_NAME" in
  panel128) SUITE=$PANEL128_SUITE; REFERENCE=$DEV_REFERENCE ;;
  panel128_forced_spectra) SUITE=$PANEL128_SUITE; REFERENCE=$DEV_REFERENCE; EXTRA_EVAL_ARGS=(--force-opening-view spectra) ;;
  old300) SUITE=$OLD300_SUITE; REFERENCE=$OLD300_REFERENCE ;;
  *) echo "EVAL_NAME must be one of ${EVAL_NAMES[*]}, got $EVAL_NAME" >&2; exit 2 ;;
esac
PILOT_DIR=$OUT/pilot_$ARM
ADAPTER=$PILOT_DIR/training/lora
EVAL_DIR=$OUT/eval_${EVAL_NAME}_$ARM
[[ -s "$PILOT_DIR/pilot.done" ]] || { echo "no receipt $PILOT_DIR/pilot.done: that pilot has not finished" >&2; exit 2; }
mkdir -p "$LOGS" "$EVAL_DIR"
cd "$SRC"
echo "[eval:$EVAL_NAME:$ARM] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
if [[ ! -s "$EVAL_DIR/evaluation.json" ]]; then
  [[ -s "$ADAPTER/adapter_model.safetensors" ]] || { echo "the adapter is not there: $ADAPTER" >&2; exit 2; }
  [[ -e "$SUITE" ]] || { echo "suite missing: $SUITE" >&2; exit 2; }
  if another_link_running; then
    echo "[eval:$EVAL_NAME:$ARM] another link of $SLURM_JOB_NAME is running; leaving it the output directory" >&2
    exit 3
  fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    >> "$LOGS/gpu-util-eval-$EVAL_NAME-$ARM-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
  GPU_SAMPLER_PID=$!
  cleanup() { kill "$GPU_SAMPLER_PID" 2>/dev/null || true; }
  trap cleanup EXIT

  EVALUATE=("$PY" -m research.minimal_env.evaluate --suite "$SUITE" --adapter "$ADAPTER" --output-dir "$EVAL_DIR"
            --model-choice "$MODEL_CHOICE" --max-actions "$EVAL_MAX_ACTIONS" --table-versions "$EVAL_TABLE_VERSIONS"
            --contract "$ENV_CONTRACT" --reference "$REFERENCE" --prompt-format "$ARM_FORMAT" "${EXTRA_EVAL_ARGS[@]}")
  if [[ -z "${EVAL_WORKERS:-}" ]]; then
    gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
    EVAL_WORKERS=$(eval_workers_for "${gpu_mib:-0}")
  fi
  echo "[eval:$EVAL_NAME:$ARM] $EVAL_WORKERS worker(s) $(date -u +%FT%TZ)"
  if [[ "$EVAL_WORKERS" -gt 1 ]]; then
    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / EVAL_WORKERS ))
    pids=()
    for (( s = 0; s < EVAL_WORKERS; s++ )); do
      "${EVALUATE[@]}" --shard "$s/$EVAL_WORKERS" >> "$LOGS/eval-$EVAL_NAME-$ARM-${SLURM_JOB_ID:-manual}-shard$s.out" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || { echo "evaluation shard failed (pid $pid)" >&2; exit 1; }; done
  fi
  "${EVALUATE[@]}"
fi
# When both arms have this evaluation, the comparison is brought up to date (it reads whatever is finished).
"$PY" "$CELL/compare_arms.py" --out "$OUT" --output-dir "$OUT/comparison" || echo "[eval:$EVAL_NAME:$ARM] the comparison could not be written yet" >&2
echo "fmt22-eval-$EVAL_NAME-$ARM-complete"
