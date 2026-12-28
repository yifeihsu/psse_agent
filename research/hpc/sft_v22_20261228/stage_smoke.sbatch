#!/usr/bin/env bash
#SBATCH --job-name=v22-smoke
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_20261228/logs/%x-%j.out
# The smoke of the cell, one job on two cards: the pass's own trainer call on 32 rows of each arm for eight steps.
# It is the first run of this trainer, these rows and the windowed kernel on the new stack.  Per arm: the stock
# kernel and the windowed kernel; for the main arm also a run that is stopped at step four, resumed to step eight,
# and started once more from the last step's checkpoint; then a few cases evaluated with the main arm's adapter.
# Its report (out/smoke/smoke.md) says whether the smoke passed and which kernel the passes take (smoke_report.py).
# A run that has a good record is not run again, so a preempted job goes on where it was, and a smoke that failed
# runs again what failed.
set -euo pipefail
WORK=/scratch/yx3882/sft_v22_20261228
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_20261228/cell.env"
cell_environment
SMOKE=$OUT/smoke
STAMP=$SRC/research/hpc/window_kernel_smoke_20261226/stamp.py
HALF=$(( SMOKE_STEPS / 2 ))
ONE_CARD=$(cut -d, -f1 <<<"${CUDA_VISIBLE_DEVICES:-0}")
phase_ok() { [[ -s "$1" ]] && grep -q '"ok": true' "$1"; }
mkdir -p "$LOGS" "$SMOKE"
cd "$SRC"
echo "[smoke] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ) source $(git -C "$SRC" rev-parse HEAD)"
if [[ -s "$SMOKE/smoke.done" ]]; then
  echo "[smoke] passed already:"
  cat "$SMOKE/smoke.done"
  echo "v22-smoke-complete"
  exit 0
fi
for arm in "${ARMS[@]}"; do
  [[ -s "$ROWS/$arm/train.jsonl" && -s "$ROWS/$arm/validation.jsonl" ]] || { echo "rows missing under $ROWS/$arm: run the rows stage first" >&2; exit 2; }
done
check_stack "$SMOKE"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee -a "$SMOKE/cards.txt"
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -c .) -ge $SFT_GPUS ]] || { echo "[smoke] $SFT_GPUS cards are needed" >&2; exit 2; }
SAMPLER_PID=
on_signal() { [[ -n "$SAMPLER_PID" ]] && kill "$SAMPLER_PID" 2>/dev/null; exit 143; }
trap on_signal TERM INT USR1

# 1. The windowed kernel alone on one card: the same numbers as the masked dense attention on random states, and
#    what each costs at the rows' lengths.  A kernel that does not pass is not tried in the trainer.
if [[ ! -s "$SMOKE/kernel_selfcheck.txt" ]]; then
  rm -f "$SMOKE/kernel_selfcheck.failed"
  set +e
  CUDA_VISIBLE_DEVICES=$ONE_CARD "$PY" "$SRC/psse_env/sft/windowed_attention.py" \
    --self-check --device cuda --bench > "$SMOKE/kernel_selfcheck.part" 2>&1
  set -e
  cat "$SMOKE/kernel_selfcheck.part"
  if grep -q "^self-check passed" "$SMOKE/kernel_selfcheck.part"; then
    mv -f "$SMOKE/kernel_selfcheck.part" "$SMOKE/kernel_selfcheck.txt"
  else
    mv -f "$SMOKE/kernel_selfcheck.part" "$SMOKE/kernel_selfcheck.failed"
    echo "[smoke] the windowed kernel differs from the stock attention on this stack: the passes take the stock kernel" >&2
  fi
fi

# 2. The rows: the cut the row gate makes for a smoke (an arm's longest row, then every kind of row in turn).
for arm in "${ARMS[@]}"; do
  if [[ ! ( -s "$SMOKE/rows_$arm/train.jsonl" && -s "$SMOKE/rows_$arm/validation.jsonl" ) ]]; then
    "$PY" "$TOOLS/row_gate.py" rows --train "$ROWS/$arm/train.jsonl" --validation "$ROWS/$arm/validation.jsonl" \
      --out-dir "$SMOKE/rows_$arm" --train-rows "$SMOKE_TRAIN_ROWS" --validation-rows "$SMOKE_VALIDATION_ROWS" --seed "$SFT_SEED"
  fi
done

# 3. The trainer, as a training link calls it (cell.env, run_trainer): the schedule of the whole pass, stopped early.
#    run_phase ARM FOLDER NAME KERNEL FIRST_STEP STOP SAVE_STEPS EVAL_STEPS [more trainer options]
run_phase() {
  local arm=$1 folder=$2 name=$3 kernel=$4 first=$5 stop=$6 save=$7 validate=$8 rc
  shift 8
  local dir=$SMOKE/${arm}_$folder
  if phase_ok "$dir/phase_$name.json"; then echo "[smoke] $arm $name: recorded already"; return 0; fi
  mkdir -p "$dir"
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 \
    > "$dir/gpu_$name.csv" 2>/dev/null &
  SAMPLER_PID=$!
  # The row gate's cache and the trainer's row tables, as a training link names them: the first start of an arm
  # keeps the tables, every later one memory-maps them.
  export MINIMAL_GATE_CACHE=$SMOKE/row_gate_cache_$arm.pkl
  export PSSE_SFT_COMPACT_ROW_CACHE=$SMOKE/row_gate_cache_$arm.compact
  export PSSE_SFT_STOP_AFTER_STEP=$stop PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS=1 PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS=1
  "$PY" -c 'import sys; from psse_env.minimal.compact_format import write_prompt_format; write_prompt_format(sys.argv[1], sys.argv[2])' "$dir/training" "$arm"
  echo "[smoke] $arm $name: the trainer starts ($kernel kernel, steps $first to $stop) $(date -u +%FT%TZ)"
  rm -f "$dir/trainer_$name.log"
  set +e
  run_trainer "$dir/training" "$SMOKE/rows_$arm/train.jsonl" "$SMOKE/rows_$arm/validation.jsonl" "$PASS_STEPS" "$save" "$validate" \
    "$kernel" "$SFT_RUN_NAME-smoke-$arm-$name" "$@" 2>&1 | "$PY" -u "$STAMP" "$dir/trainer_$name.log"
  rc=${PIPESTATUS[0]}
  set -e
  kill "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=
  echo "[smoke] $arm $name: the trainer ended with $rc $(date -u +%FT%TZ)"
  "$PY" "$CELL/smoke_report.py" phase "$dir" --arm "$arm" --name "$name" --kernel "$kernel" --stop "$stop" \
    --exit-code "$rc" --first-step "$first"
}

for arm in "${ARMS[@]}"; do
  # Eight steps without a stop on the way, a checkpoint and a validation at the last.
  phase_ok "$SMOKE/${arm}_stock/phase_stock.json" || rm -rf "$SMOKE/${arm}_stock/training"
  run_phase "$arm" stock stock stock 1 "$SMOKE_STEPS" "$SMOKE_STEPS" "$SMOKE_STEPS"
  if [[ -s "$SMOKE/kernel_selfcheck.txt" ]]; then
    phase_ok "$SMOKE/${arm}_windowed/phase_windowed.json" || rm -rf "$SMOKE/${arm}_windowed/training"
    run_phase "$arm" windowed windowed sdpa_windowed 1 "$SMOKE_STEPS" "$SMOKE_STEPS" "$SMOKE_STEPS"
  fi
done
# The main arm once more, as a pass lives: stopped in the middle of its rows, then started again from the checkpoint
# the trainer's own selection finds.  Its adapter and report are removed in between, as a continued arm's are.
RESUME=$SMOKE/${MAIN_ARM}_resume
# newest_complete: the newest complete checkpoint of the resume run, as a training link finds it.
newest_complete() {
  "$PY" -m psse_env.sft.research_checkpoint --output-dir "$RESUME/training" \
    --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS"
}
# keep_to STEP: what a run that was cut short left past a step goes; the adapter and the report go too.
keep_to() {
  local kept
  rm -rf "$RESUME/training/lora" "$RESUME/training/research_run.json"
  for kept in "$RESUME/training"/checkpoint-*; do
    [[ -d "$kept" && "${kept##*-}" =~ ^[0-9]+$ ]] || continue
    if (( ${kept##*-} > $1 )); then rm -rf "$kept"; fi
  done
}
if ! phase_ok "$RESUME/phase_first.json"; then
  rm -rf "$RESUME/training" "$RESUME/phase_resumed.json" "$RESUME/phase_finish.json"
  run_phase "$MAIN_ARM" resume first stock 1 "$HALF" 2 "$SMOKE_STEPS"
fi
if phase_ok "$RESUME/phase_first.json" && ! phase_ok "$RESUME/phase_resumed.json"; then
  rm -f "$RESUME/phase_finish.json"
  keep_to "$HALF"
  checkpoint_path=$(newest_complete)
  [[ "${checkpoint_path##*[/\\]}" == "checkpoint-$HALF" ]] || { echo "[smoke] the newest complete checkpoint is '$checkpoint_path', not checkpoint-$HALF" >&2; exit 2; }
  run_phase "$MAIN_ARM" resume resumed stock $(( HALF + 1 )) "$SMOKE_STEPS" 2 "$SMOKE_STEPS" --resume-from-checkpoint "$checkpoint_path"
fi
# And as a link that was preempted while it finished: the checkpoint of the last step is there, the adapter is not.
# The start has nothing left to train and must leave the adapter of that step.
if phase_ok "$RESUME/phase_resumed.json" && ! phase_ok "$RESUME/phase_finish.json"; then
  keep_to "$SMOKE_STEPS"
  checkpoint_path=$(newest_complete)
  [[ "${checkpoint_path##*[/\\]}" == "checkpoint-$SMOKE_STEPS" ]] || { echo "[smoke] the newest complete checkpoint is '$checkpoint_path', not checkpoint-$SMOKE_STEPS" >&2; exit 2; }
  run_phase "$MAIN_ARM" resume finish stock $(( SMOKE_STEPS + 1 )) "$SMOKE_STEPS" 2 "$SMOKE_STEPS" --resume-from-checkpoint "$checkpoint_path"
fi

# 4. The evaluator, as an evaluation job calls it, on a few cases with the main arm's smoke adapter: its first run
#    on this stack with this prompt.  The adapter is nearly the base model; what counts is that episodes are played.
EVAL_SMOKE=$SMOKE/eval_$MAIN_ARM
if phase_ok "$SMOKE/${MAIN_ARM}_stock/phase_stock.json" && [[ ! -s "$EVAL_SMOKE/evaluation.json" ]]; then
  rm -rf "$EVAL_SMOKE"
  mkdir -p "$EVAL_SMOKE"
  echo "[smoke] evaluating $SMOKE_EVAL_CASES cases with the $MAIN_ARM adapter $(date -u +%FT%TZ)"
  set +e
  CUDA_VISIBLE_DEVICES=$ONE_CARD "$PY" -m research.minimal_env.evaluate --suite "$PANEL128_SUITE" \
    --adapter "$SMOKE/${MAIN_ARM}_stock/training/lora" --output-dir "$EVAL_SMOKE" --model-choice "$MODEL_CHOICE" \
    --max-actions "$EVAL_MAX_ACTIONS" --table-versions "$EVAL_TABLE_VERSIONS" --contract "$ENV_CONTRACT" \
    --prompt-format "$MAIN_ARM" --limit "$SMOKE_EVAL_CASES" > "$SMOKE/eval_$MAIN_ARM.log" 2>&1
  echo "[smoke] the evaluation ended with $? $(date -u +%FT%TZ)"
  set -e
  tail -n 5 "$SMOKE/eval_$MAIN_ARM.log" || true
fi

"$PY" "$CELL/smoke_report.py" decide "$SMOKE" --arms "${ARMS[@]}" --resume-arm "$MAIN_ARM" --beta2 "$SFT_ADAM_BETA2" \
  --warmup "$SFT_WARMUP_STEPS" --learning-rate "$SFT_LEARNING_RATE" --evaluation "$EVAL_SMOKE" --evaluation-cases "$SMOKE_EVAL_CASES"
echo "v22-smoke-complete $(date -u +%FT%TZ)"
