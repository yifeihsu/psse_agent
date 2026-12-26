#!/usr/bin/env bash
#SBATCH --job-name=wk-smoke
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --time-min=00:50:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/window_kernel_smoke_20261226/logs/%x-%j.out
# Two short runs of the SFT-v2.1 trainer on two cards, the same rows in the same order: one with the stock attention,
# one with the sliding-window layers computed over their window only (psse_env/sft/windowed_attention.py).  Nothing of
# the pass is touched: its rows are read, and everything written goes under WK.  A run that has its result is not run
# again, so a preempted job goes on where it was.
set -euo pipefail
WK=/scratch/yx3882/window_kernel_smoke_20261226
# The pass's own settings and environment first, then this job's places instead of the pass's.
# shellcheck source=../minimal_v2_1_sft_20261220/cell.env
source "$WK/source/research/hpc/minimal_v2_1_sft_20261220/cell.env"
LIVE_ROWS=$DATA/rows
WORK=$WK
SRC=$WK/source
TOOLS=$SRC/research/minimal_env
CELL=$SRC/research/hpc/window_kernel_smoke_20261226
OUT=$WK/out
LOGS=$WK/logs
cell_environment
resolve_start
resolve_training
# The pass keeps its row tables and follows its intervals on resume; a sixteen-step run needs neither.
unset PSSE_SFT_COMPACT_ROW_CACHE PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS
WK_STEPS=${WK_STEPS:-16}
WK_VALIDATION_ROWS=${WK_VALIDATION_ROWS:-8}
ROWS=$OUT/rows
TORCHRUN="$(dirname "$PY")/torchrun"
mkdir -p "$OUT" "$LOGS"
cd "$SRC"
echo "[wk] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ) source $(git -C "$SRC" rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "$OUT/cards.txt"
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -c .) -ge 2 ]] || { echo "[wk] two cards are needed"; exit 2; }

# 1. The kernel alone on one card: the same numbers as the masked dense attention, and what each costs.
if [[ ! -s "$OUT/kernel.txt" ]]; then
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} "$PY" "$SRC/psse_env/sft/windowed_attention.py" \
    --self-check --device cuda --bench 2>&1 | tee "$OUT/kernel.part"
  grep -q "^self-check passed" "$OUT/kernel.part" || { echo "[wk] the kernel differs from the stock attention on this card"; exit 3; }
  mv -f "$OUT/kernel.part" "$OUT/kernel.txt"
fi

# 2. Rows: the pass's own cut for a smoke run (its longest row, then every kind of row in turn), four a step.
if [[ ! ( -s "$ROWS/train.jsonl" && -s "$ROWS/validation.jsonl" ) ]]; then
  "$PY" "$TOOLS/row_gate.py" rows --train "$LIVE_ROWS/train.jsonl" --validation "$LIVE_ROWS/validation.jsonl" \
    --out-dir "$ROWS" --train-rows $(( 4 * WK_STEPS )) --validation-rows "$WK_VALIDATION_ROWS" --seed "$SFT_SEED"
fi
export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl

# 3. The trainer as the pass starts it (stage_train.sbatch, run_trainer), but for WK_STEPS steps, without saves or
#    validation on the way, and with activation checkpointing on whatever the card (the pass's cards have it on).
run_kernel() {
  local name=$1
  shift
  local dir=$OUT/$name rc
  if [[ -s "$dir/run.json" ]]; then echo "[wk] $name: already timed"; return 0; fi
  rm -rf "$dir"
  mkdir -p "$dir"
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 \
    > "$dir/gpu.csv" 2>/dev/null &
  local sampler=$!
  echo "[wk] $name: the trainer starts $(date -u +%FT%TZ)"
  set +e
  "$TORCHRUN" --standalone --nproc_per_node=2 "$TOOLS/train_sft.py" \
    --model-choice "$MODEL_CHOICE" \
    --train "$ROWS/train.jsonl" \
    --validation "$ROWS/validation.jsonl" \
    "${START_ARGS[@]}" \
    --output-dir "$dir/training" \
    --max-length "$TRAIN_MAX_LENGTH" \
    --strict-prompt-length \
    --supervised-logits-only \
    --gradient-checkpointing on \
    "${PRECISION_ARGS[@]}" \
    "${FAST_KERNEL_ARGS[@]}" \
    --batch-size "$SFT_BATCH_SIZE" \
    --gradient-accumulation-steps "$SFT_GRAD_ACCUM" \
    --learning-rate "$START_LEARNING_RATE" \
    --epochs 1 \
    --max-steps "$WK_STEPS" \
    --logging-steps 1 \
    --save-steps 100000 \
    --eval-steps 100000 \
    --lora-rank 16 \
    --lora-alpha 16 \
    --lora-dropout 0 \
    --smoke-steps 1 \
    --reload-canaries 1 \
    --reload-canary-pool 8 \
    --seed "$SFT_SEED" \
    --run-name "wk-$name" \
    --report-to none \
    "$@" 2>&1 | "$PY" -u "$CELL/stamp.py" "$dir/trainer.log"
  rc=${PIPESTATUS[0]}
  set -e
  kill "$sampler" 2>/dev/null || true
  echo "[wk] $name: the trainer ended with $rc $(date -u +%FT%TZ)"
  # The steps are what is measured: a run whose steps were all logged counts, whatever a later check of the trainer said.
  "$PY" "$CELL/summarize.py" run "$dir" --name "$name" --steps "$WK_STEPS"
}

run_kernel dense
run_kernel windowed --attn-implementation sdpa_windowed
"$PY" "$CELL/summarize.py" compare "$OUT" | tee "$OUT/summary.txt"
echo "wk-smoke-complete $(date -u +%FT%TZ)"
