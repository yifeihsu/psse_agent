#!/usr/bin/env bash
# Submit jobs of the isolated SFT-v2.1 2-card bf16 cell (/scratch/yx3882/minimal_v2_1_sft_20261220).
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/minimal_v2_1_sft_20261220
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_v2_1_sft_20261220/cell.env"
COMMAND=${1:?smoke, pass, eval or all}
SFT_START=${2:-$SFT_START_DEFAULT}
resolve_start
resolve_training
[[ -d "$CELL" ]] || { echo "no source at $CELL: deploy first" >&2; exit 2; }
mkdir -p "$LOGS" "$OUT/pass_$START_NAME"

positive() { [[ "$1" =~ ^[0-9]+$ && "$1" -ge 1 ]] || { echo "$2 must be a positive integer, got $1" >&2; exit 2; }; }
not_queued() {
  [[ -n "${ALLOW_DUPLICATE:-}" ]] && return 0
  local queued
  # The job the new links are told to wait for (SFT_AFTER_ANY_JOB) is not a duplicate of them.
  queued=$(squeue -h -u "$USER" -n "$1" -o %i | grep -vx "${SFT_AFTER_ANY_JOB:-none}" || true)
  [[ -z "$queued" ]] || { echo "jobs named $1 are already queued or running ($queued); ALLOW_DUPLICATE=1 lifts this" >&2; exit 2; }
}
record() { echo "$1 source=$(git -C "$SRC" rev-parse --short=7 HEAD) submitted_at=$(date -u +%FT%TZ)" | tee -a "$WORK/submitted_jobs.txt"; }
check_rows() { [[ -s "$TRAIN_VIEW" && -s "$VALIDATION_VIEW" ]] || { echo "rows missing under $DATA/rows: deploy them first" >&2; exit 2; }; }
check_suites() {
  [[ -d "$DEV_SUITE" ]] || { echo "the development suite is not at $DEV_SUITE: deploy it first" >&2; exit 2; }
  [[ -s "$PANEL128_SUITE" ]] || { echo "the 128-case panel is not at $PANEL128_SUITE" >&2; exit 2; }
  [[ -s "$OLD300_SUITE" ]] || { echo "the old development cases are not at $OLD300_SUITE" >&2; exit 2; }
}

chain() {
  local name=$1 links=$2 script=$3 first=$4 exports=$5
  shift 5
  local extra=("$@") previous= link ids=()
  for (( link = 1; link <= links; link++ )); do
    local dependency=()
    if [[ -n "$previous" ]]; then dependency=(--dependency="afterany:$previous"); elif [[ -n "$first" ]]; then dependency=(--dependency="$first"); fi
    previous=$(sbatch --parsable "${dependency[@]}" "${extra[@]}" --job-name="$name" --export="$exports" "$CELL/$script")
    previous=${previous%%;*}
    [[ "$previous" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for $name: $previous" >&2; exit 2; }
    ids+=("$previous")
  done
  echo "${ids[*]}"
}

newest_checkpoint_step() {
  local newest
  newest=$( { find "$1" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null || true; } | sed 's#.*/checkpoint-##' \
    | { grep -E '^[0-9]+$' || true; } | sort -n | tail -n 1 )
  echo "${newest:-0}"
}

train_links() {
  local rows steps done_steps sec_per_step stint
  rows=$(grep -c . "$TRAIN_VIEW")
  steps=$(( (rows + 3) / 4 ))
  [[ -n "${SFT_MAX_STEPS_OVERRIDE:-}" ]] && steps=$SFT_MAX_STEPS_OVERRIDE
  done_steps=$(newest_checkpoint_step "$OUT/pass_$START_NAME/training")
  (( done_steps > steps )) && done_steps=$steps
  # Seconds of running a kept step costs with starts, validation and the steps a preemption loses (the base pass on
  # two cards: 61 while each start rebuilt the row tables and saves came every 32 steps, about 52 expected since).
  sec_per_step=$(( 110 / ${SFT_GPUS:-2} ))
  (( sec_per_step < 25 )) && sec_per_step=25
  # Only a link that reaches its time limit, or fails, is used up (a preempted one is requeued), and the shortest
  # limit a link can be given is the floor.
  stint=$(( $(clock_seconds "${TRAIN_TIME_MIN:-$TRAIN_TIME}") - 900 ))
  (( stint < 900 )) && stint=900
  echo "train view: $rows rows, $steps optimizer steps, $done_steps done (~${sec_per_step}s/step on ${SFT_GPUS} GPUs, links of $(( stint / 60 )) min or more)" >&2
  echo $(( ((steps - done_steps) * sec_per_step + stint - 1) / stint + 2 ))
}

SMOKE_JOB=
smoke_gate_passed() {
  local smoke_dir=$OUT/smoke_$START_NAME
  [[ -s "$smoke_dir/training.done" && -s "$smoke_dir/resume_equivalence.json" ]] || return 1
  "$PY" - "$smoke_dir/training.done" "$smoke_dir/resume_equivalence.json" <<'PY' >/dev/null 2>&1
import json, sys
done = json.loads(open(sys.argv[1], encoding="utf-8").read())
eq = json.loads(open(sys.argv[2], encoding="utf-8").read())
raise SystemExit(0 if done.get("research_run_passed") is True and eq.get("passed") is True else 1)
PY
}

submit_smoke() {
  check_rows
  [[ -d "$DEV_SUITE" ]] || { echo "the development suite is not at $DEV_SUITE: deploy it first" >&2; exit 2; }
  not_queued "mv21-smoke-$START_NAME"
  not_queued "mv21-eval-smoke-$START_NAME"
  local id eval_id smoke_mem=${SFT_SMOKE_MEM_GB:-96} smoke_time=${SFT_SMOKE_TIME:-02:00:00}
  id=$(chain "mv21-smoke-$START_NAME" 1 stage_train.sbatch "" "ALL,SFT_MODE=smoke,SFT_START=$START_NAME" "${TRAIN_SBATCH_ARGS[@]}" --mem="${smoke_mem}G" --time="$smoke_time")
  record "mv21-smoke-$START_NAME gpus=$SFT_GPUS mem=${smoke_mem}G time=$smoke_time job=$id"
  SMOKE_JOB=$id
  if [[ ! -s "$OUT/eval_smoke_$START_NAME/evaluation.json" ]]; then
    eval_id=$(sbatch --parsable --dependency="afterok:$id" --time=06:00:00 --job-name="mv21-eval-smoke-$START_NAME" \
      --export="ALL,EVAL_NAME=smoke,SFT_START=$START_NAME" "$CELL/stage_eval.sbatch")
    record "mv21-eval-smoke-$START_NAME job=${eval_id%%;*} after=$id"
  fi
}

PASS_LAST=
submit_pass() {
  check_rows
  local links=${1:-}
  [[ -n "$links" ]] || links=$(train_links)
  positive "$links" LINKS
  not_queued "mv21-train-$START_NAME"
  local gate= smoke_job= first= ids after_ok_ids=()
  rm -f "$OUT/pass_$START_NAME/training.failed"
  if [[ -s "$OUT/row_gate.json" ]]; then
    echo "the row gate has passed ($OUT/row_gate.json); the pass starts without re-running it"
  else
    gate=$(squeue -h -u "$USER" -n mv21-row-gate -o %i | head -n 1 || true)
    if [[ -z "$gate" ]]; then
      gate=$(chain mv21-row-gate 1 stage_row_gate.sbatch "" ALL)
      record "mv21-row-gate job=$gate"
    fi
    after_ok_ids+=("$gate")
  fi
  if [[ "${SFT_REQUIRE_SMOKE:-1}" == "1" ]]; then
    if smoke_gate_passed; then
      echo "the 2-GPU smoke & resume-equivalence gate has passed ($OUT/smoke_$START_NAME/resume_equivalence.json)"
    else
      smoke_job=${SMOKE_JOB:-$(squeue -h -u "$USER" -n "mv21-smoke-$START_NAME" -o %i | head -n 1 || true)}
      if [[ -z "$smoke_job" ]]; then
        rm -f "$OUT/smoke_$START_NAME/training.failed"
        submit_smoke
        smoke_job=$SMOKE_JOB
      fi
      echo "gating mv21-train-$START_NAME behind mv21-smoke-$START_NAME (afterok:$smoke_job)"
      after_ok_ids+=("$smoke_job")
    fi
  fi
  if [[ -n "${SFT_AFTER_JOB:-}" ]]; then
    after_ok_ids+=("$SFT_AFTER_JOB")
  fi
  if (( ${#after_ok_ids[@]} > 0 )); then
    first="afterok:$(IFS=:; echo "${after_ok_ids[*]}")"
  fi
  if [[ -n "${SFT_AFTER_ANY_JOB:-}" ]]; then
    # A link of an earlier submission that is still running or requeued: the new links wait until it has ended,
    # however it ends (cancel it while it waits in the queue and they take over from its newest checkpoint).
    positive "$SFT_AFTER_ANY_JOB" SFT_AFTER_ANY_JOB
    first="${first:+$first,}afterany:$SFT_AFTER_ANY_JOB"
  fi
  ids=$(chain "mv21-train-$START_NAME" "$links" stage_train.sbatch "$first" "ALL,SFT_MODE=full,SFT_START=$START_NAME" "${TRAIN_SBATCH_ARGS[@]}" "${TRAIN_TIME_ARGS[@]}")
  record "mv21-train-$START_NAME gpus=$SFT_GPUS cpus=$TRAIN_CPUS mem=${TRAIN_MEM_GB}G time=$TRAIN_TIME${TRAIN_TIME_MIN:+ time-min=$TRAIN_TIME_MIN} links=$ids${first:+ dep=$first}"
  PASS_LAST=${ids##* }
  printf '%s\n' "$PASS_LAST" > "$OUT/pass_$START_NAME/last_link.txt"
}

submit_evals() {
  local after=${1:-} dev_links=${EVAL_DEV_LINKS:-3} old_links=${EVAL_OLD300_LINKS:-2} panel_links=${EVAL_PANEL_LINKS:-1} name ids links
  positive "$dev_links" EVAL_DEV_LINKS
  positive "$old_links" EVAL_OLD300_LINKS
  positive "$panel_links" EVAL_PANEL_LINKS
  check_suites
  for name in panel128 panel128_forced_spectra dev old300; do
    not_queued "mv21-eval-$name-$START_NAME"
  done
  if [[ -z "$after" && ! -s "$OUT/pass_$START_NAME/training.done" ]]; then
    [[ -s "$OUT/pass_$START_NAME/last_link.txt" ]] || { echo "no training receipt and no pass submitted for $START_NAME" >&2; exit 2; }
    after=$(<"$OUT/pass_$START_NAME/last_link.txt")
  fi
  for name in panel128 panel128_forced_spectra dev old300; do
    case "$name" in
      dev) links=$dev_links ;;
      old300) links=$old_links ;;
      *) links=$panel_links ;;
    esac
    ids=$(chain "mv21-eval-$name-$START_NAME" "$links" stage_eval.sbatch "${after:+afterok:$after}" "ALL,EVAL_NAME=$name,SFT_START=$START_NAME")
    record "mv21-eval-$name-$START_NAME links=$ids${after:+ after=$after}"
  done
}

case "$COMMAND" in
  smoke)
    rm -f "$OUT/smoke_$START_NAME/training.failed"
    submit_smoke
    ;;
  pass) submit_pass "${3:-}" ;;
  eval) submit_evals "${3:-}" ;;
  all)
    submit_pass ""
    submit_evals "$PASS_LAST"
    ;;
  *) echo "unknown command $COMMAND (smoke, pass, eval or all)" >&2; exit 2 ;;
esac
squeue -u "$USER" -o "%.12i %.28j %.9T %.10M %.26E %.20R"
