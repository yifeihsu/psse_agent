#!/usr/bin/env bash
#SBATCH --job-name=f32-check
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=h200|rtx6000|b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/float32_check_20261228/logs/%x-%j.out
# The float32 check of the SFT-v2.2 pass's two attention kernels, one job on one card.
#
# The pass's smoke (sft_v22_20261228, job 28392504) compared the kernels in bf16, where the stock kernel differs
# from itself by as much as the windowed one differs from it, and where the same rows at the same parameters gave a
# gradient norm of 537 with one kernel and 56 with the other.  Here the pass's own trainer call runs the first steps
# of the smoke's rows again, in bf16 and in float32, with both kernels:
#   - float32 stock against float32 windowed says whether the windowed kernel is the same computation in the model;
#   - bf16 against float32 says what a step's loss and gradient norm are without bf16's rounding.
# One card instead of two: the four rows of a step go through one after the other (accumulation 4 instead of 2 on
# each of two cards), which is the same four rows and the same mean gradient.  The cards asked for are the ones that
# hold the model in float32 with a row's activations (about 80 GB): 96 GB and more.
# A run that has a good record is not run again, and a run that was cut goes on from its last step's checkpoint.
set -euo pipefail
CHECK=/scratch/yx3882/float32_check_20261228
PASS_WORK=/scratch/yx3882/sft_v22_20261228
# The pass's recipe and its trainer call, from this folder's own copy of the source; then this folder's paths.
# shellcheck source=../sft_v22_20261228/cell.env
source "$CHECK/source/research/hpc/sft_v22_20261228/cell.env"
WORK=$CHECK
SRC=$WORK/source
TOOLS=$SRC/research/minimal_env
OUT=$WORK/out
LOGS=$WORK/logs
HERE=$SRC/research/hpc/float32_check_20261228
PASS_CELL=$SRC/research/hpc/sft_v22_20261228
STAMP=$SRC/research/hpc/window_kernel_smoke_20261226/stamp.py
SFT_GPUS=1
SFT_GRAD_ACCUM=4
# Always on: "auto" turns it off on the largest cards, and float32 activations without it do not fit there either.
SFT_GRADIENT_CHECKPOINTING=on
ARM=${F32_ARM:-compact_v1}
STEPS=${F32_STEPS:-4}
RUNS=${F32_RUNS:-bf16_stock bf16_windowed float32_stock float32_windowed bf16_stock_again}
NEEDED_MIB=${F32_NEEDED_MIB:-90000}
cell_environment
ROWS_DIR=$WORK/rows/$ARM
SMOKE=$PASS_WORK/out/smoke
phase_ok() { [[ -s "$1" ]] && grep -q '"ok": true' "$1"; }
mkdir -p "$LOGS" "$OUT" "$ROWS_DIR"
cd "$SRC"
echo "[f32] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ) source $(git -C "$SRC" rev-parse HEAD)"
[[ "$STEPS" =~ ^[0-9]+$ ]] && (( STEPS > 0 )) || { echo "F32_STEPS must be a number of steps, got $STEPS" >&2; exit 2; }
# The rows: the smoke's cut of the arm (its longest row, then every kind of row in turn), copied once.
for name in train validation; do
  if [[ ! -s "$ROWS_DIR/$name.jsonl" ]]; then
    [[ -s "$SMOKE/rows_$ARM/$name.jsonl" ]] || { echo "the smoke's rows are not there: $SMOKE/rows_$ARM/$name.jsonl" >&2; exit 2; }
    cp "$SMOKE/rows_$ARM/$name.jsonl" "$ROWS_DIR/.$name.jsonl.part"
    mv -f "$ROWS_DIR/.$name.jsonl.part" "$ROWS_DIR/$name.jsonl"
  fi
done
(( $(wc -l < "$ROWS_DIR/train.jsonl") >= STEPS * SFT_GPUS * SFT_BATCH_SIZE * SFT_GRAD_ACCUM )) \
  || { echo "$STEPS steps of four rows need more rows than $ROWS_DIR/train.jsonl holds" >&2; exit 2; }
check_stack "$OUT"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/cards.txt"
card_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
(( ${card_mib:-0} >= NEEDED_MIB )) || { echo "[f32] this card has ${card_mib:-0} MiB; the float32 runs need $NEEDED_MIB" >&2; exit 2; }
SAMPLER_PID=
on_signal() { [[ -n "$SAMPLER_PID" ]] && kill "$SAMPLER_PID" 2>/dev/null; exit 143; }
trap on_signal TERM INT USR1

# The windowed kernel on this card against the masked dense attention on random states (float64), as in the smoke.
if [[ ! -s "$OUT/kernel_selfcheck.txt" ]]; then
  set +e
  "$PY" "$SRC/psse_env/sft/windowed_attention.py" --self-check --device cuda > "$OUT/kernel_selfcheck.part" 2>&1
  set -e
  cat "$OUT/kernel_selfcheck.part"
  if grep -q "^self-check passed" "$OUT/kernel_selfcheck.part"; then
    mv -f "$OUT/kernel_selfcheck.part" "$OUT/kernel_selfcheck.txt"
  else
    mv -f "$OUT/kernel_selfcheck.part" "$OUT/kernel_selfcheck.failed"
    echo "[f32] the windowed kernel's own check did not pass on this card: its runs are left out" >&2
  fi
fi

report() {
  "$PY" "$HERE/check_report.py" "$OUT" --arm "$ARM" --steps "$STEPS" --smoke "$SMOKE" --runs $RUNS \
    || echo "[f32] the report could not be written" >&2
}

# run_phase NAME: one trainer run, named <precision>_<kernel>[_again].  The pass's trainer call (cell.env,
# run_trainer) with the schedule of the whole pass, stopped after STEPS steps, a checkpoint at every step.
run_phase() {
  local name=$1 precision kernel rc dir=$OUT/$1 extra=() tools=$TOOLS checkpoint_path
  case "$name" in
    bf16_*) precision=bf16 ;;
    float32_*) precision=float32 ;;
    *) echo "a run is named bf16_... or float32_..., got $name" >&2; return 2 ;;
  esac
  case "$name" in
    *_windowed|*_windowed_again) kernel=sdpa_windowed ;;
    *_stock|*_stock_again) kernel=stock ;;
    *) echo "a run names its kernel (stock or windowed), got $name" >&2; return 2 ;;
  esac
  if phase_ok "$dir/phase_$name.json"; then echo "[f32] $name: recorded already"; return 0; fi
  if [[ "$kernel" == sdpa_windowed && ! -s "$OUT/kernel_selfcheck.txt" ]]; then echo "[f32] $name: left out"; return 0; fi
  mkdir -p "$dir"
  if [[ -d "$dir/training" ]]; then
    # A run that was cut: it goes on from the last step it saved; without one it starts again.
    if checkpoint_path=$("$PY" -m psse_env.sft.research_checkpoint --output-dir "$dir/training" \
        --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS") && [[ -n "$checkpoint_path" ]]; then
      echo "[f32] $name: going on from ${checkpoint_path##*[/\\]}"
      extra+=(--resume-from-checkpoint "$checkpoint_path")
      rm -rf "$dir/training/lora" "$dir/training/research_run.json"
    else
      rm -rf "$dir/training"
      rm -f "$dir/trainer_$name.log"
    fi
  else
    rm -f "$dir/trainer_$name.log"
  fi
  if [[ "$precision" == float32 ]]; then
    # The launcher that loads the base model in float32; --no-bf16 takes the trainer's own autocast away.
    extra+=(--no-bf16)
    tools=$HERE/float32_tools
  fi
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 \
    >> "$dir/gpu_$name.csv" 2>/dev/null &
  SAMPLER_PID=$!
  export MINIMAL_GATE_CACHE=$OUT/row_gate_cache_$ARM.pkl
  export PSSE_SFT_COMPACT_ROW_CACHE=$OUT/row_gate_cache_$ARM.compact
  export PSSE_SFT_STOP_AFTER_STEP=$STEPS PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS=1 PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS=1
  "$PY" -c 'import sys; from psse_env.minimal.compact_format import write_prompt_format; write_prompt_format(sys.argv[1], sys.argv[2])' "$dir/training" "$ARM"
  echo "[f32] $name: the trainer starts ($kernel kernel, $precision, to step $STEPS) $(date -u +%FT%TZ)"
  set +e
  ( TOOLS=$tools
    run_trainer "$dir/training" "$ROWS_DIR/train.jsonl" "$ROWS_DIR/validation.jsonl" "$PASS_STEPS" 1 "$STEPS" \
      "$kernel" "f32-check-$name" "${extra[@]}" ) 2>&1 | "$PY" -u "$STAMP" "$dir/trainer_$name.log"
  rc=${PIPESTATUS[0]}
  set -e
  kill "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=
  echo "[f32] $name: the trainer ended with $rc $(date -u +%FT%TZ)"
  "$PY" "$PASS_CELL/smoke_report.py" phase "$dir" --arm "$ARM" --name "$name" --kernel "$kernel" --stop "$STEPS" \
    --exit-code "$rc" --first-step 1 || true
  report
}

for run in $RUNS; do
  run_phase "$run"
done
report
cat "$OUT/report.md" || true
failed=0
for run in $RUNS; do
  phase_ok "$OUT/$run/phase_$run.json" || { echo "[f32] $run has no good record" >&2; failed=1; }
done
echo "f32-check-$([[ $failed == 0 ]] && echo complete || echo incomplete) $(date -u +%FT%TZ)"
exit "$failed"
