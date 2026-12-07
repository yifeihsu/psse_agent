#!/usr/bin/env bash
# Submit the jobs of the supervised pass on the rows of minimal_env_v2.  Run on torch, or through ssh stdin:
#
#   wsl -- ssh torch bash -s -- smoke [START]                    < research/hpc/minimal_v2_sft_20261207/submit_cell.sh
#   wsl -- ssh torch bash -s -- pass [START] [LINKS]             < ...   the row gate on a CPU node, then the pass (links from the rows)
#   wsl -- ssh torch bash -s -- eval [START] [AFTER_JOB]         < ...   the pass's adapter on the 767 development cases and on the old 300
#   wsl -- ssh torch bash -s -- all [START]                      < ...   the row gate, the pass, its two evaluations
#
# START is where the pass starts, base or sft1 (cell.env; default base).  The starts keep their output apart, so
# both can be submitted.
#
# smoke submits the training smoke (two optimizer steps on about 200 rows, the longest first, after timing the row
# gate on them) and, after it, the evaluation smoke (that smoke's adapter on one development case of every class).
# Why chains: Slurm requeues a preempted job, not one that reaches its time limit.  Each link follows the one before
# it (afterany), resumes from what is on disk, and exits at once when nothing is left; a chain's dependents wait for
# its last link to end well (afterok).  Nothing here pins a card type or a partition.  ALLOW_DUPLICATE=1 lifts the
# refusal of a job name already queued.  EVAL_DEV_LINKS and EVAL_OLD300_LINKS set the evaluations' link counts.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/minimal_v2_sft_20261207
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_v2_sft_20261207/cell.env"
COMMAND=${1:?smoke, pass, eval or all}
SFT_START=${2:-$SFT_START_DEFAULT}
resolve_start
[[ -d "$CELL" ]] || { echo "no source at $CELL: deploy first" >&2; exit 2; }
mkdir -p "$LOGS" "$OUT/pass_$START_NAME"

positive() { [[ "$1" =~ ^[0-9]+$ && "$1" -ge 1 ]] || { echo "$2 must be a positive integer, got $1" >&2; exit 2; }; }
not_queued() {
  [[ -n "${ALLOW_DUPLICATE:-}" ]] && return 0
  local queued
  queued=$(squeue -h -u "$USER" -n "$1" -o %i || true)
  [[ -z "$queued" ]] || { echo "jobs named $1 are already queued or running ($queued); ALLOW_DUPLICATE=1 lifts this" >&2; exit 2; }
}
record() { echo "$1 source=$(git -C "$SRC" rev-parse --short=7 HEAD) submitted_at=$(date -u +%FT%TZ)" | tee -a "$WORK/submitted_jobs.txt"; }
check_rows() { [[ -s "$TRAIN_VIEW" && -s "$VALIDATION_VIEW" ]] || { echo "rows missing under $DATA/rows: deploy them first" >&2; exit 2; }; }
check_suites() {
  [[ -d "$DEV_SUITE" ]] || { echo "the development suite is not at $DEV_SUITE: deploy it first" >&2; exit 2; }
  [[ -s "$OLD300_SUITE" ]] || { echo "the old development cases are not at $OLD300_SUITE" >&2; exit 2; }
}

# chain NAME LINKS SCRIPT FIRST_DEPENDENCY EXPORTS: prints the links' ids, the last one last.
chain() {
  local name=$1 links=$2 script=$3 first=$4 exports=$5 previous= link ids=()
  for (( link = 1; link <= links; link++ )); do
    local dependency=()
    if [[ -n "$previous" ]]; then dependency=(--dependency="afterany:$previous"); elif [[ -n "$first" ]]; then dependency=(--dependency="$first"); fi
    previous=$(sbatch --parsable "${dependency[@]}" --job-name="$name" --export="$exports" "$CELL/$script")
    previous=${previous%%;*}
    [[ "$previous" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for $name: $previous" >&2; exit 2; }
    ids+=("$previous")
  done
  echo "${ids[*]}"
}

# One optimizer step per four rows.  The first pass (research/hpc/minimal_sft_20261115) ran 51 s a step over the
# whole pass, its 24 preemptions and its validations included, on steps of about 39,000 tokens (35 to 40 s a step
# on an H200, 40 to 52 on an RTX PRO 6000).  These steps hold about 49,400 (the 22,518 rows of the selection are
# 12,338 tokens each on average, by the row gate run on this machine with a sibling model's tokenizer), which is
# 65 s at the first pass's overall rate and 49 s on an H200.  80 s a step is counted, 11 h of each 12-hour link,
# plus one spare link: a link that finds nothing left exits at once.
train_links() {
  local rows steps
  rows=$(grep -c . "$TRAIN_VIEW")
  steps=$(( (rows + 3) / 4 ))
  echo "train view: $rows rows, $steps optimizer steps" >&2
  echo $(( (steps * 80 + 39599) / 39600 + 1 ))
}

PASS_LAST=
submit_pass() {
  check_rows
  local links=${1:-}
  [[ -n "$links" ]] || links=$(train_links)
  positive "$links" LINKS
  not_queued "mv2-train-$START_NAME"
  local gate= first= ids
  if [[ -s "$OUT/row_gate.json" ]]; then
    echo "the row gate has passed ($OUT/row_gate.json); the pass starts without it"
  else
    # The row gate first, on a CPU node: the pass starts only if every row passes, and every start of a link then
    # loads the gate's result.  A gate another start's pass has queued is the one to wait for.
    gate=$(squeue -h -u "$USER" -n mv2-row-gate -o %i | head -n 1 || true)
    if [[ -z "$gate" ]]; then
      gate=$(chain mv2-row-gate 1 stage_row_gate.sbatch "" ALL)
      record "mv2-row-gate job=$gate"
    fi
    first="afterok:$gate"
  fi
  ids=$(chain "mv2-train-$START_NAME" "$links" stage_train.sbatch "$first" "ALL,SFT_MODE=full,SFT_START=$START_NAME")
  record "mv2-train-$START_NAME links=$ids${gate:+ after=$gate}"
  PASS_LAST=${ids##* }
  printf '%s\n' "$PASS_LAST" > "$OUT/pass_$START_NAME/last_link.txt"
}

# The two evaluations of the pass's adapter, each a chain of its own after the pass.  By the first pass's rate
# (6.4 s a generated step on prompts of 9,700 tokens at the median; these are 13,000) the 767 development cases
# take 10 to 15 hours of one process, more if the adapter runs to the action limit: three links cover one process
# on an 80 GB card.  The old 300 took 1 h 19 min with two processes.
submit_evals() {
  local after=${1:-} dev_links=${EVAL_DEV_LINKS:-3} old_links=${EVAL_OLD300_LINKS:-2} name ids
  positive "$dev_links" EVAL_DEV_LINKS
  positive "$old_links" EVAL_OLD300_LINKS
  check_suites
  not_queued "mv2-eval-dev-$START_NAME"
  not_queued "mv2-eval-old300-$START_NAME"
  if [[ -z "$after" && ! -s "$OUT/pass_$START_NAME/training.done" ]]; then
    [[ -s "$OUT/pass_$START_NAME/last_link.txt" ]] || { echo "no training receipt and no pass submitted for $START_NAME: name the pass's last job as AFTER_JOB, or submit pass first" >&2; exit 2; }
    after=$(<"$OUT/pass_$START_NAME/last_link.txt")
  fi
  for name in dev old300; do
    if [[ "$name" == dev ]]; then local links=$dev_links; else local links=$old_links; fi
    ids=$(chain "mv2-eval-$name-$START_NAME" "$links" stage_eval.sbatch "${after:+afterok:$after}" "ALL,EVAL_NAME=$name,SFT_START=$START_NAME")
    record "mv2-eval-$name-$START_NAME links=$ids${after:+ after=$after}"
  done
}

case "$COMMAND" in
  smoke)
    check_rows
    [[ -d "$DEV_SUITE" ]] || { echo "the development suite is not at $DEV_SUITE: deploy it first" >&2; exit 2; }
    not_queued "mv2-smoke-$START_NAME"
    not_queued "mv2-eval-smoke-$START_NAME"
    id=$(chain "mv2-smoke-$START_NAME" 1 stage_train.sbatch "" "ALL,SFT_MODE=smoke,SFT_START=$START_NAME")
    record "mv2-smoke-$START_NAME job=$id"
    if [[ -s "$OUT/eval_smoke_$START_NAME/evaluation.json" ]]; then
      echo "the evaluation smoke is done ($OUT/eval_smoke_$START_NAME/evaluation.json); not submitted again"
    else
      # After the training smoke: it reads that smoke's adapter.  An adapter of two steps may use all 16 actions on
      # every one of the 32 cases: about 500 generated steps, two to three hours of one process on an 80 GB card.
      eval_id=$(sbatch --parsable --dependency="afterok:$id" --time=06:00:00 --job-name="mv2-eval-smoke-$START_NAME" \
        --export="ALL,EVAL_NAME=smoke,SFT_START=$START_NAME" "$CELL/stage_eval.sbatch")
      record "mv2-eval-smoke-$START_NAME job=${eval_id%%;*} after=$id"
    fi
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
