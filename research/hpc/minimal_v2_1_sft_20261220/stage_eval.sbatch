#!/usr/bin/env bash
#SBATCH --job-name=mv21-eval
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
#SBATCH --output=/scratch/yx3882/minimal_v2_1_sft_20261220/logs/%x-%j.out
set -euo pipefail
WORK=/scratch/yx3882/minimal_v2_1_sft_20261220
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_v2_1_sft_20261220/cell.env"
cell_environment
resolve_start
: "${EVAL_NAME:?EVAL_NAME must be panel128, panel128_forced_spectra, dev, old300 or smoke}"
EXTRA_EVAL_ARGS=()
case "$EVAL_NAME" in
  panel128)
    PASS_DIR=$OUT/pass_$START_NAME
    SUITE=$PANEL128_SUITE
    REFERENCE=$DEV_REFERENCE
    ;;
  panel128_forced_spectra)
    PASS_DIR=$OUT/pass_$START_NAME
    SUITE=$PANEL128_SUITE
    REFERENCE=$DEV_REFERENCE
    EXTRA_EVAL_ARGS=(--force-opening-view spectra)
    ;;
  dev)
    PASS_DIR=$OUT/pass_$START_NAME
    SUITE=$DEV_SUITE
    REFERENCE=$DEV_REFERENCE
    ;;
  old300)
    PASS_DIR=$OUT/pass_$START_NAME
    SUITE=$OLD300_SUITE
    REFERENCE=$OLD300_REFERENCE
    ;;
  smoke)
    PASS_DIR=$OUT/smoke_$START_NAME
    SUITE=$SMOKE_SUITE
    REFERENCE=$DEV_REFERENCE
    ;;
  *) echo "EVAL_NAME must be panel128, panel128_forced_spectra, dev, old300 or smoke, got $EVAL_NAME" >&2; exit 2 ;;
esac
ADAPTER=$PASS_DIR/training/lora
EVAL_DIR=$OUT/eval_${EVAL_NAME}_$START_NAME
[[ -s "$PASS_DIR/training.done" ]] || { echo "no training receipt $PASS_DIR/training.done: that training has not finished" >&2; exit 2; }
mkdir -p "$LOGS" "$EVAL_DIR"
cd "$SRC"
echo "[eval:$EVAL_NAME:$START_NAME] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
if [[ ! -s "$EVAL_DIR/evaluation.json" ]]; then
  [[ -s "$ADAPTER/adapter_model.safetensors" ]] || { echo "the adapter is not there: $ADAPTER" >&2; exit 2; }
  if [[ "$EVAL_NAME" == smoke && ! -s "$SUITE" ]]; then
    mkdir -p "$(dirname "$SUITE")"
    "$PY" "$TOOLS/row_gate.py" suite --suite "$DEV_SUITE" --roots "$SMOKE_EVAL_ROOTS" --output "$SUITE"
  fi
  [[ -e "$SUITE" ]] || { echo "suite missing: $SUITE" >&2; exit 2; }
  if another_link_running; then
    echo "[eval:$EVAL_NAME:$START_NAME] another link of $SLURM_JOB_NAME is running; leaving it the output directory" >&2
    exit 3
  fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    >> "$LOGS/gpu-util-eval-$EVAL_NAME-$START_NAME-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
  GPU_SAMPLER_PID=$!
  cleanup() { kill "$GPU_SAMPLER_PID" 2>/dev/null || true; }
  trap cleanup EXIT

  EVALUATE=("$PY" -m research.minimal_env.evaluate --suite "$SUITE" --adapter "$ADAPTER" --output-dir "$EVAL_DIR"
            --model-choice "$MODEL_CHOICE" --max-actions "$EVAL_MAX_ACTIONS" --table-versions "$EVAL_TABLE_VERSIONS"
            --contract "$ENV_CONTRACT" --reference "$REFERENCE" "${EXTRA_EVAL_ARGS[@]}")
  if [[ -z "${EVAL_WORKERS:-}" ]]; then
    gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
    EVAL_WORKERS=$(eval_workers_for "${gpu_mib:-0}")
  fi
  echo "[eval:$EVAL_NAME:$START_NAME] $EVAL_WORKERS worker(s) $(date -u +%FT%TZ)"
  if [[ "$EVAL_WORKERS" -gt 1 ]]; then
    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / EVAL_WORKERS ))
    pids=()
    for (( s = 0; s < EVAL_WORKERS; s++ )); do
      "${EVALUATE[@]}" --shard "$s/$EVAL_WORKERS" >> "$LOGS/eval-$EVAL_NAME-$START_NAME-${SLURM_JOB_ID:-manual}-shard$s.out" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || { echo "evaluation shard failed (pid $pid)" >&2; exit 1; }; done
  fi
  "${EVALUATE[@]}"
fi

# Separate RL-readiness certification receipt: runs ONLY when both paired 128-case evaluations are complete,
# enforces expected panel IDs and real forced-spectra exposure, and NEVER swallows failures with '|| true'.
NAT128=$OUT/eval_panel128_$START_NAME
FRC128=$OUT/eval_panel128_forced_spectra_$START_NAME
if [[ "$EVAL_NAME" == panel128* && -s "$NAT128/evaluation.json" && -s "$FRC128/evaluation.json" ]]; then
  GATE_OUT=$OUT/pass_$START_NAME/sft_v2_1_gates.json
  RL_READY=$OUT/pass_$START_NAME/rl_ready.done
  if "$PY" -m research.minimal_env.audit_sft_v2_1 \
      --episodes-dir "$NAT128/episodes" \
      --forced-spectra-dir "$FRC128/episodes" \
      --expected-cases "$PANEL128_SUITE" \
      --min-episodes 128 \
      --output "$GATE_OUT"; then
    cp -f "$GATE_OUT" "$RL_READY"
    echo "[gate:$START_NAME] PASSED RL-readiness exit gate ($RL_READY)"
  else
    rm -f "$RL_READY"
    echo "[gate:$START_NAME] FAILED RL-readiness exit gate; see $GATE_OUT (evaluation.json preserved)" >&2
  fi
fi
echo "mv21-eval-$EVAL_NAME-$START_NAME-complete"
