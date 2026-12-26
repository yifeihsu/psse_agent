#!/usr/bin/env bash
# Submit jobs of the prompt-format experiment (/scratch/yx3882/sft_v22_format_20261226).  Run on the cluster.
#
#   submit_cell.sh rows            the rows of both arms and their row gates (one CPU job)
#   submit_cell.sh smoke           four steps of each arm on 200 of its rows (two cards each)
#   submit_cell.sh pilot [LINKS]   each arm's pilot as a chain of LINKS links (default 4), its seal and its evaluations
#   submit_cell.sh eval            each arm's evaluations alone (after its seal, or at once where the pilot is done)
#   submit_cell.sh all [LINKS]     rows, smoke and pilot, each waiting for the one before
#
# FMT_ARMS="classic" restricts a command to some arms.  FMT_REQUIRE_SMOKE=0 starts a pilot without its smoke;
# FMT_NO_EVAL=1 submits a pilot without its evaluations; ALLOW_DUPLICATE=1 lifts the check for queued jobs.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/sft_v22_format_20261226
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_format_20261226/cell.env"
COMMAND=${1:?rows, smoke, pilot, eval or all}
[[ -d "$CELL" ]] || { echo "no source at $CELL: deploy first" >&2; exit 2; }
mkdir -p "$LOGS" "$OUT"
read -r -a CHOSEN_ARMS <<<"${FMT_ARMS:-${ARMS[*]}}"
for arm in "${CHOSEN_ARMS[@]}"; do FMT_ARM=$arm resolve_arm; done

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
  id=$(sbatch --parsable "${options[@]}" --job-name="$name" --export="$exports" "$CELL/$script")
  id=${id%%;*}
  [[ "$id" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for $name: $id" >&2; exit 2; }
  echo "$id"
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
  ROWS_JOB=$(queued fmt22-rows)
  if [[ -z "$ROWS_JOB" ]]; then
    [[ -s "$ROWS_SOURCE/train.jsonl" ]] || { echo "no SFT-v2.1 rows at $ROWS_SOURCE" >&2; exit 2; }
    ROWS_JOB=$(submit fmt22-rows "" ALL stage_rows.sbatch)
    record "fmt22-rows job=$ROWS_JOB"
  fi
}

declare -A SMOKE_JOB=()
submit_smoke_of() {
  local arm=$1
  if [[ -s "$OUT/smoke_$arm/pilot.done" ]]; then echo "the smoke of $arm has passed"; return 0; fi
  not_queued "fmt22-smoke-$arm"
  rm -f "$OUT/smoke_$arm/pilot.failed"
  SMOKE_JOB[$arm]=$(submit "fmt22-smoke-$arm" "$(after_ok "$ROWS_JOB")" "ALL,FMT_ARM=$arm,FMT_MODE=smoke" stage_train.sbatch \
    --cpus-per-task="$TRAIN_CPUS" --mem=96G --time=02:00:00)
  record "fmt22-smoke-$arm job=${SMOKE_JOB[$arm]}${ROWS_JOB:+ after=$ROWS_JOB}"
}
submit_smoke() {
  local arm
  submit_rows
  for arm in "${CHOSEN_ARMS[@]}"; do submit_smoke_of "$arm"; done
}

declare -A SEAL_JOB=()
submit_evals() {
  local arm name seal id
  for arm in "${CHOSEN_ARMS[@]}"; do
    seal=${SEAL_JOB[$arm]:-$(queued "fmt22-seal-$arm")}
    if [[ -z "$seal" && ! -s "$OUT/pilot_$arm/pilot.done" ]]; then
      echo "no pilot of $arm is done or queued: submit the pilot first" >&2
      exit 2
    fi
    [[ -s "$PANEL128_SUITE" && -s "$OLD300_SUITE" ]] || { echo "an evaluation suite is missing ($PANEL128_SUITE, $OLD300_SUITE)" >&2; exit 2; }
    for name in "${EVAL_NAMES[@]}"; do
      [[ -s "$OUT/eval_${name}_$arm/evaluation.json" ]] && { echo "eval $name of $arm is done"; continue; }
      not_queued "fmt22-eval-$name-$arm"
      id=$(submit "fmt22-eval-$name-$arm" "$(after_ok "$seal")" "ALL,FMT_ARM=$arm,EVAL_NAME=$name" stage_eval.sbatch)
      record "fmt22-eval-$name-$arm job=$id${seal:+ after=$seal}"
    done
  done
}

submit_pilot() {
  local links=${1:-4} arm smoke first previous dependency link ids time_args
  positive "$links" LINKS
  positive "$PILOT_STEPS" PILOT_STEPS
  submit_rows
  time_args=(--time="$TRAIN_TIME")
  [[ -n "$TRAIN_TIME_MIN" ]] && time_args+=(--time-min="$TRAIN_TIME_MIN")
  for arm in "${CHOSEN_ARMS[@]}"; do
    if [[ -s "$OUT/pilot_$arm/pilot.done" ]]; then echo "the pilot of $arm is done"; continue; fi
    not_queued "fmt22-train-$arm"
    not_queued "fmt22-seal-$arm"
    rm -f "$OUT/pilot_$arm/pilot.failed"
    smoke=
    if [[ "${FMT_REQUIRE_SMOKE:-1}" == "1" && ! -s "$OUT/smoke_$arm/pilot.done" ]]; then
      smoke=${SMOKE_JOB[$arm]:-$(queued "fmt22-smoke-$arm")}
      if [[ -z "$smoke" ]]; then
        submit_smoke_of "$arm"
        smoke=${SMOKE_JOB[$arm]:-}
      fi
    fi
    first=$(after_ok "$ROWS_JOB" "$smoke")
    previous=
    ids=()
    for (( link = 1; link <= links; link++ )); do
      # The first link waits for the rows and the smoke; every later one for the link before it, however it ends.
      if [[ -n "$previous" ]]; then dependency="afterany:$previous"; else dependency=$first; fi
      previous=$(submit "fmt22-train-$arm" "$dependency" "ALL,FMT_ARM=$arm,FMT_MODE=pilot" stage_train.sbatch \
        --cpus-per-task="$TRAIN_CPUS" --mem="${TRAIN_MEM_GB}G" "${time_args[@]}")
      ids+=("$previous")
    done
    SEAL_JOB[$arm]=$(submit "fmt22-seal-$arm" "afterany:$previous" "ALL,FMT_ARM=$arm" stage_seal.sbatch)
    mkdir -p "$OUT/pilot_$arm"
    printf '%s\n' "${ids[*]} seal ${SEAL_JOB[$arm]}" > "$OUT/pilot_$arm/chain.txt"
    record "fmt22-train-$arm steps=$PILOT_STEPS links=${ids[*]} seal=${SEAL_JOB[$arm]}${first:+ dep=$first} attention=${FMT_ATTN:-stock}"
  done
  [[ -n "${FMT_NO_EVAL:-}" ]] || submit_evals
}

case "$COMMAND" in
  rows) submit_rows ;;
  smoke) submit_smoke ;;
  pilot) submit_pilot "${2:-4}" ;;
  eval) submit_evals ;;
  all)
    submit_smoke
    submit_pilot "${2:-4}"
    ;;
  *) echo "unknown command $COMMAND (rows, smoke, pilot, eval or all)" >&2; exit 2 ;;
esac
squeue -u "$USER" -o "%.12i %.32j %.9T %.10M %.26E %.20R" | grep -E "JOBID|fmt22-" || true
