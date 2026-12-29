#!/usr/bin/env bash
# Submit jobs of the SFT-v2.2 cell (/scratch/yx3882/sft_v22_20261228).  Run on the cluster.
#
#   submit_cell.sh rows                   the rows of both arms and their row gates (one CPU job)
#   submit_cell.sh smoke                  the smoke: eight steps of each arm on 32 rows, both kernels (one job, two cards)
#   submit_cell.sh calibrate              the reference adapters on the 128 cases with this cell's evaluator (one card each)
#   submit_cell.sh pass [MAIN] [CONTROL]  each arm's pass as a chain of links (defaults in cell.env), its seal, the
#                                         evaluations of its points (each behind its gate, a CPU job that waits for
#                                         the point's adapter) and of its end (behind the seal)
#   submit_cell.sh eval                   the evaluations that can run now and are neither done nor queued
#   submit_cell.sh all [MAIN] [CONTROL]   rows, smoke, calibrate and pass, each waiting for what it needs
#
# V22_ARMS="compact_v1" restricts pass and eval to some arms.  V22_ATTN names the kernel of the passes (stock,
# sdpa_windowed, or auto: the smoke's choice).  V22_REQUIRE_SMOKE=0 starts a pass without the smoke;
# V22_NO_EVAL=1 submits a pass without its evaluations; ALLOW_DUPLICATE=1 lifts the check for queued jobs.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/sft_v22_20261228
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_20261228/cell.env"
COMMAND=${1:?rows, smoke, calibrate, pass, eval or all}
[[ -d "$CELL" ]] || { echo "no source at $CELL: deploy first" >&2; exit 2; }
mkdir -p "$LOGS" "$OUT"
read -r -a CHOSEN_ARMS <<<"${V22_ARMS:-${ARMS[*]}}"
for arm in "${CHOSEN_ARMS[@]}"; do V22_ARM=$arm resolve_arm; done

positive() { [[ "$1" =~ ^[0-9]+$ && "$1" -ge 1 ]] || { echo "$2 must be a positive integer, got $1" >&2; exit 2; }; }
queued() { squeue -h -u "$USER" -n "$1" -o %i | head -n 1 || true; }
not_queued() {
  [[ -n "${ALLOW_DUPLICATE:-}" ]] && return 0
  local id
  id=$(queued "$1")
  [[ -z "$id" ]] || { echo "a job named $1 is already queued or running ($id); ALLOW_DUPLICATE=1 lifts this" >&2; exit 2; }
}
record() { echo "$1 source=$(git -C "$SRC" rev-parse --short=7 HEAD) submitted_at=$(date -u +%FT%TZ)" | tee -a "$WORK/submitted_jobs.txt"; }
# submit NAME DEPENDENCY EXPORTS SCRIPT [sbatch options]: prints the job id
submit() {
  local name=$1 dependency=$2 exports=$3 script=$4 id
  shift 4
  local options=("$@")
  [[ -n "$dependency" ]] && options+=(--dependency="$dependency")
  id=$(sbatch --parsable "${options[@]}" --job-name="$name" --export="$exports" "$CELL/$script") \
    || { echo "sbatch refused $name" >&2; exit 2; }
  id=${id%%;*}
  [[ "$id" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for $name: $id" >&2; exit 2; }
  echo "$id" >> "$SUBMITTED_NOW"
  echo "$id"
}
# A call that stops half way says what it had submitted: jobs that wait for one that was never submitted would stay.
SUBMITTED_NOW=$(mktemp "$WORK/.submitted_now.XXXXXX")
after_the_call() {
  local code=$?
  if (( code != 0 )) && [[ -s "$SUBMITTED_NOW" ]]; then
    echo "this call stopped with $code after submitting $(wc -l < "$SUBMITTED_NOW") job(s); to take them out of the queue:" >&2
    echo "  scancel $(tr '\n' ' ' < "$SUBMITTED_NOW")" >&2
  fi
  rm -f "$SUBMITTED_NOW"
}
trap after_the_call EXIT
suites_present() {
  [[ -s "$PANEL128_SUITE" && -s "$OLD300_SUITE" ]] || { echo "an evaluation suite is missing ($PANEL128_SUITE, $OLD300_SUITE)" >&2; exit 2; }
}
after_ok() {  # the afterok dependency on the job ids given (empty ones left out), or nothing
  local ids=() id
  for id in "$@"; do [[ -n "$id" ]] && ids+=("$id"); done
  (( ${#ids[@]} )) && { local IFS=:; echo "afterok:${ids[*]}"; }
  return 0
}

ROWS_JOB=
submit_rows() {
  local arm ready=1
  for arm in "${ARMS[@]}"; do [[ -s "$OUT/row_gate_$arm.json" ]] || ready=0; done
  if (( ready )); then echo "the rows of both arms are built and gated"; return 0; fi
  ROWS_JOB=$(queued v22-rows)
  if [[ -z "$ROWS_JOB" ]]; then
    [[ -s "$ROWS_SOURCE/train.jsonl" ]] || { echo "no SFT-v2.1 rows at $ROWS_SOURCE" >&2; exit 2; }
    ROWS_JOB=$(submit v22-rows "" ALL stage_rows.sbatch)
    record "v22-rows job=$ROWS_JOB"
  fi
}

SMOKE_JOB=
submit_smoke() {
  if [[ -s "$OUT/smoke/smoke.done" ]]; then echo "the smoke has passed: $(tr -d '\n' < "$OUT/smoke/smoke.done")"; return 0; fi
  submit_rows
  SMOKE_JOB=$(queued v22-smoke)
  if [[ -z "$SMOKE_JOB" ]]; then
    SMOKE_JOB=$(submit v22-smoke "$(after_ok "$ROWS_JOB")" ALL stage_smoke.sbatch --kill-on-invalid-dep=yes)
    record "v22-smoke job=$SMOKE_JOB${ROWS_JOB:+ after=$ROWS_JOB}"
  fi
}

submit_calibration() {
  local entry name evaluation id
  [[ -s "$PANEL128_SUITE" ]] || { echo "the suite of the 128 cases is missing ($PANEL128_SUITE)" >&2; exit 2; }
  for entry in "${REFERENCES[@]}"; do
    name=${entry%%=*}
    [[ -s "${entry#*=}/adapter_model.safetensors" ]] || { echo "no adapter in ${entry#*=} (reference $name)" >&2; exit 2; }
    for evaluation in "${POINT_EVAL_NAMES[@]}"; do
      [[ -s "$OUT/eval/ref_$name/$evaluation/evaluation.json" ]] && { echo "eval $evaluation of the reference $name is done"; continue; }
      [[ -n "$(queued "v22-ref-$name-$evaluation")" ]] && { echo "eval $evaluation of the reference $name is queued"; continue; }
      id=$(submit "v22-ref-$name-$evaluation" "" "ALL,V22_REFERENCE=$name,EVAL_NAME=$evaluation" stage_eval.sbatch)
      record "v22-ref-$name-$evaluation job=$id"
    done
  done
}

declare -A SEAL_JOB=()
# submit_eval JOB DEPENDENCY EXPORTS LINKS: an evaluation as LINKS jobs of one name, each after the one before.
submit_eval() {
  local job=$1 dependency=$2 exports=$3 links=$4 id previous= link first_options=()
  # An evaluation whose gate or seal ends badly leaves the queue with it.
  [[ -n "$dependency" ]] && first_options=(--kill-on-invalid-dep=yes)
  for (( link = 1; link <= links; link++ )); do
    if [[ -n "$previous" ]]; then
      # A later link goes on where the one before stopped; it needs what the first needed.
      id=$(submit "$job" "afterany:$previous${dependency:+,$dependency}" "$exports" stage_eval.sbatch "${first_options[@]}")
    else
      id=$(submit "$job" "$dependency" "$exports" stage_eval.sbatch "${first_options[@]}")
    fi
    record "$job job=$id${dependency:+ after=${dependency#*:}}${previous:+ after=$previous}"
    previous=$id
  done
}
eval_links_of() { if [[ "$1" == old300 ]]; then echo "$OLD300_EVAL_LINKS"; else echo 1; fi; }
# submit_evals_of ARM MODE: the evaluations of an arm's points and of its end that are neither done nor queued.
# MODE wait: a point whose adapter is not copied yet gets a gate (stage_gate.sbatch), and its evaluations wait for it;
# MODE ready: only what can run now.
submit_evals_of() {
  local arm=$1 mode=$2 step name id seal point job gate previous_gate= wanted exports
  V22_ARM=$arm resolve_arm
  seal=${SEAL_JOB[$arm]:-$(queued "v22-seal-$arm")}
  for step in $ARM_POINTS; do
    point=$POINTS_DIR/step_$step
    wanted=()
    for name in "${POINT_EVAL_NAMES[@]}"; do
      job=v22-eval-$arm-s$step-$name
      [[ -s "$OUT/eval/$arm/step_$step/$name/evaluation.json" ]] && { echo "eval $name of $arm at step $step is done"; continue; }
      [[ -n "$(queued "$job")" ]] && continue
      wanted+=("$name")
    done
    (( ${#wanted[@]} )) || continue
    gate=
    if [[ ! -s "$point/snapshot.json" ]]; then
      [[ "$mode" == wait ]] || continue
      gate=$(queued "v22-gate-$arm-s$step")
      if [[ -z "$gate" ]]; then
        gate=$(submit "v22-gate-$arm-s$step" "${previous_gate:+afterany:$previous_gate}" "ALL,V22_ARM=$arm,EVAL_STEP=$step" stage_gate.sbatch)
        record "v22-gate-$arm-s$step job=$gate${previous_gate:+ after=$previous_gate}"
      fi
      previous_gate=$gate
    fi
    for name in "${wanted[@]}"; do
      submit_eval "v22-eval-$arm-s$step-$name" "${gate:+afterok:$gate}" "ALL,V22_ARM=$arm,EVAL_STEP=$step,EVAL_NAME=$name" "$(eval_links_of "$name")"
    done
  done
  for name in $(arm_end_evals "$arm"); do
    job=v22-eval-$arm-s$ARM_STOP_STEP-$name
    exports="ALL,V22_ARM=$arm,EVAL_STEP=$ARM_STOP_STEP,EVAL_NAME=$name"
    [[ -s "$OUT/eval/$arm/step_$ARM_STOP_STEP/$name/evaluation.json" ]] && { echo "eval $name of $arm at its end is done"; continue; }
    [[ -n "$(queued "$job")" ]] && continue
    if [[ -s "$RECEIPT" ]]; then
      submit_eval "$job" "" "$exports" "$(eval_links_of "$name")"
    elif [[ -n "$seal" ]]; then
      submit_eval "$job" "afterok:$seal" "$exports" "$(eval_links_of "$name")"
    else
      echo "the pass of $arm has not ended and no chain is queued: its end (step $ARM_STOP_STEP) is evaluated once it has"
    fi
  done
}

submit_pass() {
  local main_links=${1:-$MAIN_LINKS} control_links=${2:-$CONTROL_LINKS} arm smoke first previous dependency link links ids time_args
  positive "$main_links" MAIN_LINKS
  positive "$control_links" CONTROL_LINKS
  case "$V22_ATTN" in stock|sdpa_windowed|auto) ;; *) echo "V22_ATTN must be stock, sdpa_windowed or auto, got $V22_ATTN" >&2; exit 2 ;; esac
  [[ -n "${V22_NO_EVAL:-}" ]] || suites_present
  submit_rows
  smoke=
  if [[ "${V22_REQUIRE_SMOKE:-1}" == "1" && ! -s "$OUT/smoke/smoke.done" ]]; then
    submit_smoke
    smoke=$SMOKE_JOB
  fi
  if [[ "$V22_ATTN" == auto && -z "$smoke" && ! -s "$OUT/pass_kernel.txt" && ! -s "$OUT/smoke/kernel.txt" ]]; then
    echo "V22_ATTN=auto takes the smoke's choice, and there is no smoke: name the kernel (V22_ATTN=stock or sdpa_windowed)" >&2
    exit 2
  fi
  time_args=(--time="$TRAIN_TIME")
  [[ -n "$TRAIN_TIME_MIN" ]] && time_args+=(--time-min="$TRAIN_TIME_MIN")
  record "v22-config main=$MAIN_ARM control_steps=$CONTROL_STEPS pass_steps=$PASS_STEPS lr=$SFT_LEARNING_RATE beta2=$SFT_ADAM_BETA2 warmup=$SFT_WARMUP_STEPS tf32=$SFT_TF32 guard=$SFT_COLLAPSE_GUARD attention=$V22_ATTN validate_every=$SFT_EVAL_STEPS points=${EVAL_POINTS// /,}"
  for arm in "${CHOSEN_ARMS[@]}"; do
    V22_ARM=$arm resolve_arm
    if [[ -s "$RECEIPT" ]]; then
      echo "the pass of $arm is done"
    else
      not_queued "v22-train-$arm"
      not_queued "v22-seal-$arm"
      rm -f "$FAIL_MARKER" "$FAILED_STARTS"
      if [[ "$arm" == "$MAIN_ARM" ]]; then links=$main_links; else links=$control_links; fi
      first=$(after_ok "$ROWS_JOB" "$smoke")
      previous=
      ids=()
      for (( link = 1; link <= links; link++ )); do
        # The first link waits for the rows and the smoke; every later one for the link before it, however it ends.
        # All of them need the smoke to have passed: when it fails, the whole chain leaves the queue.
        if [[ -n "$previous" ]]; then
          dependency="afterany:$previous"
          [[ -n "$smoke" ]] && dependency+=",afterok:$smoke"
        else
          dependency=$first
        fi
        previous=$(submit "v22-train-$arm" "$dependency" "ALL,V22_ARM=$arm" stage_train.sbatch \
          --cpus-per-task="$TRAIN_CPUS" --mem="${TRAIN_MEM_GB}G" "${time_args[@]}" --kill-on-invalid-dep=yes)
        ids+=("$previous")
      done
      SEAL_JOB[$arm]=$(submit "v22-seal-$arm" "afterany:$previous" "ALL,V22_ARM=$arm" stage_seal.sbatch)
      mkdir -p "$STAGE_DIR"
      printf '%s\n' "${ids[*]} seal ${SEAL_JOB[$arm]}" >> "$STAGE_DIR/chain.txt"
      record "v22-train-$arm to_step=$ARM_STOP_STEP links=${ids[*]} seal=${SEAL_JOB[$arm]}${first:+ dep=$first}"
    fi
    [[ -n "${V22_NO_EVAL:-}" ]] || submit_evals_of "$arm" wait
  done
}

case "$COMMAND" in
  rows) submit_rows ;;
  smoke) submit_smoke ;;
  calibrate) submit_calibration ;;
  pass) submit_pass "${2:-}" "${3:-}" ;;
  eval)
    suites_present
    for arm in "${CHOSEN_ARMS[@]}"; do submit_evals_of "$arm" ready; done
    ;;
  all)
    [[ -n "${V22_NO_EVAL:-}" ]] || suites_present
    submit_smoke
    submit_calibration
    submit_pass "${2:-}" "${3:-}"
    ;;
  *) echo "unknown command $COMMAND (rows, smoke, calibrate, pass, eval or all)" >&2; exit 2 ;;
esac
squeue -u "$USER" -o "%.12i %.40j %.9T %.10M %.26E %.20R" | grep -E "JOBID|v22-" || true
