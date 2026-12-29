#!/usr/bin/env bash
#SBATCH --job-name=ksw-rehearsal
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/kernel_switch_20261229/logs/%x-%j.out
# The rehearsal of a change of attention kernel between two links of an SFT-v2.2 pass, one job on one card.
#
# Both passes of the cell sft_v22_20261228 train with the stock kernel; the float32 check found the windowed kernel
# the same computation in the model.  A pass has never been started with one kernel and gone on with the other.
# Here that is done once, small, with the pass's own trainer call and the pass's own way of naming the kernel:
#   first      the kernel file names stock: steps 1 to HALF from the base model, as a link that ran out of time;
#   resumed    the kernel file is rewritten as the switch job rewrites it (set_pass_kernel.sh), and the same folder
#              is started again from its newest complete checkpoint, as the next link starts: steps HALF+1 to STEPS;
#   reference  a copy of the folder as "first" left it, started again with the stock kernel: the same steps.
# One card instead of two: the four rows of a step go through one after the other (accumulation 4 instead of 2 on
# each of two cards), which is the same four rows and the same mean gradient.  The cards are the ones the passes ask
# for.  A run that has a good record is not run again.
set -euo pipefail
SWITCH=/scratch/yx3882/kernel_switch_20261229
PASS_WORK=/scratch/yx3882/sft_v22_20261228
# The pass's recipe, its trainer call and its kernel selection, from this folder's own copy of the source; then this
# folder's paths.
# shellcheck source=../sft_v22_20261228/cell.env
source "$SWITCH/source/research/hpc/sft_v22_20261228/cell.env"
WORK=$SWITCH
SRC=$WORK/source
TOOLS=$SRC/research/minimal_env
OUT=$WORK/out
LOGS=$WORK/logs
HERE=$SRC/research/hpc/kernel_switch_20261229
PASS_CELL=$SRC/research/hpc/sft_v22_20261228
STAMP=$SRC/research/hpc/window_kernel_smoke_20261226/stamp.py
# shellcheck source=set_pass_kernel.sh
source "$HERE/set_pass_kernel.sh"
SFT_GPUS=1
SFT_GRAD_ACCUM=4
# As the passes' links: the kernel is the one the kernel file names.
V22_ATTN=auto
ARM=${KSW_ARM:-compact_v1}
HALF=${KSW_HALF:-4}
STEPS=${KSW_STEPS:-8}
NEEDED_MIB=${KSW_NEEDED_MIB:-44000}
cell_environment
ROWS_DIR=$WORK/rows/$ARM
SMOKE=$PASS_WORK/out/smoke
KERNEL_FILE=$OUT/pass_kernel.txt
SWITCHED=$OUT/switched
REFERENCE=$OUT/reference
phase_ok() { [[ -s "$1" ]] && grep -q '"ok": true' "$1"; }
mkdir -p "$LOGS" "$OUT" "$ROWS_DIR"
cd "$SRC"
echo "[rehearsal] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ) source $(git -C "$SRC" rev-parse HEAD)"
[[ "$HALF" =~ ^[0-9]+$ && "$STEPS" =~ ^[0-9]+$ ]] && (( HALF > 0 && STEPS > HALF )) \
  || { echo "KSW_HALF and KSW_STEPS must be steps, the first below the second, got $HALF and $STEPS" >&2; exit 2; }
# The marker is the report's to write: none stands while runs are made again.
rm -f "$OUT/rehearsal.ok"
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
(( ${card_mib:-0} >= NEEDED_MIB )) || { echo "[rehearsal] this card has ${card_mib:-0} MiB; a step of four rows needs $NEEDED_MIB" >&2; exit 2; }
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
    echo "[rehearsal] the windowed kernel's own check did not pass on this card: nothing is rehearsed" >&2
    exit 2
  fi
fi

report() {
  "$PY" "$HERE/rehearsal_report.py" "$OUT" --arm "$ARM" --half "$HALF" --steps "$STEPS" --kernel-file "$KERNEL_FILE" \
    --smoke "$SMOKE" || echo "[rehearsal] the report could not be written" >&2
}

# newest_complete FOLDER: the newest complete checkpoint of a run, as a training link finds it.
newest_complete() {
  "$PY" -m psse_env.sft.research_checkpoint --output-dir "$1/training" \
    --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS"
}
# keep_to FOLDER STEP: the run as a link that was cut at STEP leaves it: no adapter, no report, nothing past the step.
keep_to() {
  local kept
  rm -rf "$1/training/lora" "$1/training/research_run.json"
  for kept in "$1/training"/checkpoint-*; do
    [[ -d "$kept" && "${kept##*-}" =~ ^[0-9]+$ ]] || continue
    if (( ${kept##*-} > $2 )); then rm -rf "$kept"; fi
  done
}
# resume_point FOLDER: the checkpoint the next start of the run goes on from, which must be the one of step HALF.
resume_point() {
  local found
  found=$(newest_complete "$1") || { echo "[rehearsal] no complete checkpoint under $1/training" >&2; return 2; }
  [[ "${found##*[/\\]}" == "checkpoint-$HALF" ]] || { echo "[rehearsal] the newest complete checkpoint is '$found', not checkpoint-$HALF" >&2; return 2; }
  echo "$found"
}

# run_phase FOLDER NAME KERNEL FIRST_STEP STOP [more trainer options]: one trainer run, as a link calls the trainer
# (cell.env, run_trainer): the schedule of the whole pass, a checkpoint at every step, a validation every HALF steps.
run_phase() {
  local dir=$1 name=$2 kernel=$3 first=$4 stop=$5 rc
  shift 5
  mkdir -p "$dir"
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 \
    > "$dir/gpu_$name.csv" 2>/dev/null &
  SAMPLER_PID=$!
  export MINIMAL_GATE_CACHE=$OUT/row_gate_cache_$ARM.pkl
  export PSSE_SFT_COMPACT_ROW_CACHE=$OUT/row_gate_cache_$ARM.compact
  export PSSE_SFT_STOP_AFTER_STEP=$stop PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS=1 PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS=1
  "$PY" -c 'import sys; from psse_env.minimal.compact_format import write_prompt_format; write_prompt_format(sys.argv[1], sys.argv[2])' "$dir/training" "$ARM"
  echo "[rehearsal] $name: the trainer starts ($kernel kernel, steps $first to $stop) $(date -u +%FT%TZ)"
  rm -f "$dir/trainer_$name.log"
  set +e
  run_trainer "$dir/training" "$ROWS_DIR/train.jsonl" "$ROWS_DIR/validation.jsonl" "$PASS_STEPS" 1 "$HALF" \
    "$kernel" "ksw-rehearsal-$name" "$@" 2>&1 | "$PY" -u "$STAMP" "$dir/trainer_$name.log"
  rc=${PIPESTATUS[0]}
  set -e
  kill "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=
  echo "[rehearsal] $name: the trainer ended with $rc $(date -u +%FT%TZ)"
  "$PY" "$PASS_CELL/smoke_report.py" phase "$dir" --arm "$ARM" --name "$name" --kernel "$kernel" --stop "$stop" \
    --exit-code "$rc" --first-step "$first" || true
}

# 1. The first link: the kernel file names stock; from the base model to step HALF.
if ! phase_ok "$SWITCHED/phase_first.json"; then
  rm -rf "$SWITCHED" "$REFERENCE"
  set_pass_kernel "$KERNEL_FILE" stock
  resolve_kernel || { echo "[rehearsal] the kernel of the first link could not be settled" >&2; exit 2; }
  [[ "$KERNEL" == stock ]] || { echo "[rehearsal] the kernel file names stock and the start takes $KERNEL" >&2; exit 2; }
  echo "[rehearsal] attention kernel $KERNEL ($KERNEL_FILE)"
  run_phase "$SWITCHED" first "$KERNEL" 1 "$HALF"
fi
if ! phase_ok "$SWITCHED/phase_first.json"; then
  report
  echo "[rehearsal] the first link has no good record: there is nothing to go on from" >&2
  echo "ksw-rehearsal-not-passed $(date -u +%FT%TZ)" >&2
  exit 1
fi

# 2. The change, then the next link: the same folder, from its newest complete checkpoint, with the kernel the file
#    names now.  Before anything goes on in the folder, a copy of it is set aside for the reference.
if ! phase_ok "$SWITCHED/phase_resumed.json"; then
  keep_to "$SWITCHED" "$HALF"
  if ! phase_ok "$REFERENCE/phase_reference.json" && [[ ! -d "$REFERENCE/training" ]]; then
    rm -rf "$REFERENCE"
    mkdir -p "$REFERENCE"
    cp -a "$SWITCHED/training" "$REFERENCE/.training.part"
    mv "$REFERENCE/.training.part" "$REFERENCE/training"
  fi
  set_pass_kernel "$KERNEL_FILE" sdpa_windowed
  resolve_kernel || { echo "[rehearsal] the kernel of the next link could not be settled" >&2; exit 2; }
  [[ "$KERNEL" == sdpa_windowed ]] || { echo "[rehearsal] the kernel file names sdpa_windowed and the start takes $KERNEL" >&2; exit 2; }
  checkpoint_path=$(resume_point "$SWITCHED")
  echo "[rehearsal] attention kernel $KERNEL ($KERNEL_FILE); resuming from the newest complete checkpoint: $checkpoint_path"
  run_phase "$SWITCHED" resumed "$KERNEL" $(( HALF + 1 )) "$STEPS" --resume-from-checkpoint "$checkpoint_path"
fi

# 3. The reference: the copy, from the same checkpoint, with the stock kernel (named outright: the kernel file is the
#    other run's).
if ! phase_ok "$REFERENCE/phase_reference.json"; then
  [[ -d "$REFERENCE/training" ]] || { echo "[rehearsal] the copy the reference starts from is not there ($REFERENCE/training): remove $SWITCHED to rehearse again" >&2; exit 2; }
  keep_to "$REFERENCE" "$HALF"
  checkpoint_path=$(resume_point "$REFERENCE")
  echo "[rehearsal] reference: attention kernel stock; resuming from $checkpoint_path"
  run_phase "$REFERENCE" reference stock $(( HALF + 1 )) "$STEPS" --resume-from-checkpoint "$checkpoint_path"
fi

report
cat "$OUT/report.md" || true
if [[ -s "$OUT/rehearsal.ok" ]]; then
  echo "ksw-rehearsal-passed $(date -u +%FT%TZ)"
  exit 0
fi
echo "ksw-rehearsal-not-passed $(date -u +%FT%TZ)" >&2
exit 1
