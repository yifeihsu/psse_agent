#!/usr/bin/env bash
#SBATCH --job-name=v22-train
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
#SBATCH --output=/scratch/yx3882/sft_v22_20261228/logs/%x-%j.out
# One link of one arm's pass (V22_ARM): from the base model over that arm's rows, to the step the arm stops at (the
# whole pass for the main arm, CONTROL_STEPS for the control), with the schedule of the whole pass.  A link resumes
# from the newest checkpoint; the receipt (pass.done) ends the chain.  While it trains, the link copies the adapter
# of each evaluation point it passes; the point's gate sees the copy, and the evaluation jobs behind the gate start.
set -euo pipefail
WORK=/scratch/yx3882/sft_v22_20261228
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_20261228/cell.env"
cell_environment
resolve_arm
TRAIN_ROWS=$ARM_ROWS/train.jsonl
VALIDATION_ROWS=$ARM_ROWS/validation.jsonl
[[ "${V22_CLEAR_FAIL:-0}" == "1" ]] && rm -f "$FAIL_MARKER" "$FAILED_STARTS"
echo "[train:$ARM] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
echo "[train:$ARM] source $(git -C "$SRC" rev-parse HEAD) prompt format $ARM_FORMAT, to step $ARM_STOP_STEP of $PASS_STEPS; lr $SFT_LEARNING_RATE beta2 $SFT_ADAM_BETA2 warm-up $SFT_WARMUP_STEPS tf32 $SFT_TF32 guard $SFT_COLLAPSE_GUARD; gpus $SFT_GPUS batch ${SFT_BATCH_SIZE}x${SFT_GRAD_ACCUM}"
mkdir -p "$LOGS" "$TRAIN_DIR" "$POINTS_DIR"
if [[ -s "$RECEIPT" ]]; then
  echo "[train:$ARM] receipt present; nothing to train"
  points_tick "$ARM_STOP_STEP" 0
  cancel_waiting_links
  echo "v22-train-$ARM-complete"
  exit 0
fi
if [[ -s "$FAIL_MARKER" ]]; then
  echo "[train:$ARM] an earlier link failed ($(cat "$FAIL_MARKER")); not trying again (V22_CLEAR_FAIL=1 clears it)" >&2
  exit 2
fi
if another_link_running; then
  echo "[train:$ARM] another link of $SLURM_JOB_NAME is running; leaving it the output directory" >&2
  exit 3
fi
# What stops this start here would stop every later link the same way: the chain ends (pass.failed) for a person.
[[ -s "$TRAIN_ROWS" && -s "$VALIDATION_ROWS" ]] || stop_chain "rows missing under $ARM_ROWS: run the rows stage first"
resolve_kernel || stop_chain "the attention kernel of the pass could not be settled"
check_stack "$STAGE_DIR" || stop_chain "the software stack is not the one this pass was started on"
echo "[train:$ARM] attention kernel $KERNEL"
export MINIMAL_GATE_CACHE=$ARM_GATE_CACHE
export PSSE_SFT_COMPACT_ROW_CACHE=$OUT/row_gate_cache_$ARM.compact

GPU_SAMPLER_PID=
CARD=
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader \
    > "$LOGS/gpu-train-$ARM-${SLURM_JOB_ID:-manual}-r${SLURM_RESTART_COUNT:-0}.csv" || true
  # The kind of card, in the link's log and beside a start that fails: a fault of one kind of card shows as one.
  CARD=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)
  echo "[train:$ARM] card: ${CARD:-not read}"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    >> "$LOGS/gpu-util-train-$ARM-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
  GPU_SAMPLER_PID=$!
fi
# The newest checkpoint as this link finds it: a link that writes a later one has gone on with the pass.
START_STEP=$(newest_checkpoint_step "$TRAIN_DIR")
# When each checkpoint appeared (one every SFT_SAVE_STEPS steps): report.py reads the seconds a step takes from it.
# The same loop keeps the evaluation points: a point's adapter is copied once the pass is SNAPSHOT_AFTER steps on.
PROGRESS_CSV=$LOGS/progress-train-$ARM-${SLURM_JOB_ID:-manual}.csv
(
  set +e
  ticks=0
  while true; do
    newest=$(newest_checkpoint_step "$TRAIN_DIR")
    echo "$(date +%s),$newest" >> "$PROGRESS_CSV"
    # A new checkpoint ends the row of starts that failed before one.
    (( newest > START_STEP )) && rm -f "$FAILED_STARTS"
    points_tick "$newest"
    ticks=$(( ticks + 1 ))
    if (( ticks % PRUNE_EVERY_TICKS == 0 )); then prune_checkpoints "$TRAIN_DIR"; fi
    sleep "$POINTS_TICK_SECONDS"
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
# The rows must be the ones the pass was laid out for: every row of this contract and this format, 46,054 of them.
# Reading them takes about a minute, and a link starts many times: the verdict is kept with the files' size and time.
ROWS_STAMP=$(stat -c '%s %Y' "$TRAIN_ROWS" "$VALIDATION_ROWS" | tr '\n' ' ')
if [[ -s "$STAGE_DIR/rows_checked.txt" && "$(sed -n 1p "$STAGE_DIR/rows_checked.txt")" == "$ROWS_STAMP" ]]; then
  TRAIN_ROW_COUNT=$(sed -n 2p "$STAGE_DIR/rows_checked.txt")
else
  TRAIN_ROW_COUNT=$("$PY" "$CELL/points.py" rows --train "$TRAIN_ROWS" --validation "$VALIDATION_ROWS" \
    --contract "$ENV_CONTRACT" --prompt-format "$ARM_FORMAT") || stop_chain "the rows under $ARM_ROWS are not rows of $ENV_CONTRACT written in $ARM_FORMAT"
  printf '%s\n%s\n' "$ROWS_STAMP" "$TRAIN_ROW_COUNT" > "$STAGE_DIR/rows_checked.txt"
fi
ROWS_PER_STEP=$(( SFT_GPUS * SFT_BATCH_SIZE * SFT_GRAD_ACCUM ))
(( (TRAIN_ROW_COUNT + ROWS_PER_STEP - 1) / ROWS_PER_STEP == PASS_STEPS )) \
  || stop_chain "$TRAIN_ROW_COUNT rows at $ROWS_PER_STEP a step are not the pass of $PASS_STEPS steps this cell is laid out for"
echo "[train:$ARM] $TRAIN_ROW_COUNT rows -> a pass of $PASS_STEPS steps, stopped after $ARM_STOP_STEP; save every $SFT_SAVE_STEPS, validate every $SFT_EVAL_STEPS; evaluation points: ${ARM_POINTS:-none}"
export PSSE_SFT_STOP_AFTER_STEP=$ARM_STOP_STEP
export PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS=1 PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS=1
# The format the adapter reads, beside it: the evaluation refuses to prompt it in another.
"$PY" -c 'import sys; from psse_env.minimal.compact_format import write_prompt_format; write_prompt_format(sys.argv[1], sys.argv[2])' "$TRAIN_DIR" "$ARM_FORMAT"

visible_gpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | grep -c . || true)
(( visible_gpus >= SFT_GPUS )) || { echo "$SFT_GPUS cards asked for, $visible_gpus visible" >&2; exit 2; }
if [[ ! -s "$TRAIN_DIR/lora/adapter_model.safetensors" || ! -s "$TRAIN_DIR/research_run.json" ]]; then
  resume_args=()
  if ! checkpoint_path=$("$PY" -m psse_env.sft.research_checkpoint \
      --output-dir "$TRAIN_DIR" --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS"); then
    # There are checkpoints and none can be resumed from.  At the very start of a pass (a preemption during its first
    # saves) they are set aside and the pass starts again from the base model; anywhere else a person looks.
    newest=$(newest_checkpoint_step "$TRAIN_DIR")
    (( newest <= 4 * SFT_SAVE_STEPS )) || stop_chain "no checkpoint under $TRAIN_DIR is complete (the newest is of step $newest)"
    mkdir -p "$TRAIN_DIR/incomplete"
    for kept in "$TRAIN_DIR"/checkpoint-*; do
      if [[ -d "$kept" ]]; then mv "$kept" "$TRAIN_DIR/incomplete/${kept##*/}_${SLURM_JOB_ID:-manual}_$(date +%s)"; fi
    done
    echo "[train:$ARM] the first checkpoints (to step $newest) were not complete: set aside in $TRAIN_DIR/incomplete; the pass starts from the base model"
    checkpoint_path=
  fi
  if [[ -n "$checkpoint_path" ]]; then
    echo "[train:$ARM] resuming from the newest complete checkpoint: $checkpoint_path"
    resume_args+=(--resume-from-checkpoint "$checkpoint_path")
  fi
  prune_checkpoints "$TRAIN_DIR" "$checkpoint_path"
  set +e
  run_trainer "$TRAIN_DIR" "$TRAIN_ROWS" "$VALIDATION_ROWS" "$PASS_STEPS" "$SFT_SAVE_STEPS" "$SFT_EVAL_STEPS" "$KERNEL" \
    "$SFT_RUN_NAME-$ARM" "${resume_args[@]}"
  train_rc=$?
  set -e
  if (( train_rc != 0 )); then
    sleep 2
    # The trainer's last check generates from the reloaded adapter and fails the run when no call can be read.  The
    # adapter of the stop step is written before that check: such a run is kept, and the receipt says what the check
    # found.  Anything else is a failure of the run itself or a preemption.
    if (( PREEMPTING == 0 )) && [[ -s "$TRAIN_DIR/lora/adapter_model.safetensors" && -s "$TRAIN_DIR/research_run.json" ]]; then
      echo "[train:$ARM] the trainer ended with $train_rc after writing the adapter: its reload check did not pass; kept" >&2
    else
      if (( PREEMPTING == 0 && train_rc < 128 )); then
        # A failure of the run itself, not a preemption.  The next link goes on from the newest checkpoint; the chain
        # ends only when TRAIN_FAILED_STARTS_MAX starts in a row have failed before writing one.  (As deployed on
        # 2026-12-28 the first such failure ended the chain: one start that ran out of memory on two B200 cards ended
        # the main arm's.)
        newest_now=$(newest_checkpoint_step "$TRAIN_DIR")
        if (( newest_now > START_STEP )); then
          rm -f "$FAILED_STARTS"
          echo "[train:$ARM] the trainer ended with $train_rc after the checkpoint of step $newest_now (the link began at $START_STEP): the next link goes on from there" >&2
        else
          echo "trainer exit $train_rc, job ${SLURM_JOB_ID:-manual}, node ${SLURMD_NODENAME:-?}, card ${CARD:-?}, $(date -u +%FT%TZ)" >> "$FAILED_STARTS"
          failed_starts=$(grep -c . "$FAILED_STARTS" || true)
          if (( failed_starts >= TRAIN_FAILED_STARTS_MAX )); then
            echo "trainer exit $train_rc: $failed_starts starts in a row failed before a new checkpoint (newest step $newest_now), job ${SLURM_JOB_ID:-manual}, $(date -u +%FT%TZ)" > "$FAIL_MARKER"
            cancel_waiting_links
          else
            echo "[train:$ARM] start $failed_starts of $TRAIN_FAILED_STARTS_MAX in a row that failed before a new checkpoint: the next link tries again" >&2
          fi
        fi
      fi
      echo "[train:$ARM] the trainer ended with $train_rc" >&2
      exit "$train_rc"
    fi
  fi
fi

# The receipt: the adapter in training/lora is the model after the arm's last step (no best-checkpoint selection).
"$PY" "$CELL/points.py" receipt --train-dir "$TRAIN_DIR" --receipt "$RECEIPT" --arm "$ARM" --prompt-format "$ARM_FORMAT" \
  --stop-step "$ARM_STOP_STEP" --pass-steps "$PASS_STEPS" --train-rows "$TRAIN_ROW_COUNT" \
  --source-commit "$(git -C "$SRC" rev-parse HEAD)" --attention "$KERNEL" --stack "$(cat "$STAGE_DIR/stack.txt")" \
  --recipe "lr=$SFT_LEARNING_RATE beta2=$SFT_ADAM_BETA2 warmup=$SFT_WARMUP_STEPS tf32=$SFT_TF32 guard=$SFT_COLLAPSE_GUARD"
rm -f "$FAILED_STARTS"
# Every point the pass went by is kept now, whatever the distance to its end.
kill "$PROGRESS_SAMPLER_PID" 2>/dev/null || true
wait "$PROGRESS_SAMPLER_PID" 2>/dev/null || true
points_tick "$ARM_STOP_STEP" 0
cancel_waiting_links
echo "v22-train-$ARM-complete"
