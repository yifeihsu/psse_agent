#!/usr/bin/env bash
# Submit the jobs of stage C1 (the workplan of 2026-11-28).  Run on torch, or through ssh stdin:
#
#   wsl -- ssh torch bash -s -- c1-smoke                          < research/hpc/minimal_rl_20261128/submit_cell.sh
#   wsl -- ssh torch bash -s -- train-pass [PARTS]                < ...
#   wsl -- ssh torch bash -s -- deterrence-smoke                  < ...
#   wsl -- ssh torch bash -s -- control ITERATIONS [LINKS]        < ...
#   wsl -- ssh torch bash -s -- c1-sft ITERATIONS [LINKS]         < ...
#   wsl -- ssh torch bash -s -- c1-stageb ITERATIONS [LINKS]      < ...
#   wsl -- ssh torch bash -s -- c1-deterrence ITERATIONS [LINKS]  < ...
#   wsl -- ssh torch bash -s -- train-pass-c1 [PARTS]             < ...
#   wsl -- ssh torch bash -s -- accuracy-smoke                    < ...
#   wsl -- ssh torch bash -s -- c2-accuracy ITERATIONS [LINKS]    < ...
#   wsl -- ssh torch bash -s -- train-pass-control [PARTS]        < ...
#   wsl -- ssh torch bash -s -- from-control-smoke                < ...
#   wsl -- ssh torch bash -s -- c2-from-control ITERATIONS [LINKS] < ...
#
# control, c1-sft, c1-stageb, c1-deterrence, c2-accuracy and c2-from-control submit a chain that takes the run to
# ITERATIONS iterations in all, from wherever its manifest stands: a run at iteration 3 goes on to 9 with
# "c1-sft 9".  Why a chain: Slurm requeues a preempted job, not one that reaches its time limit.  Each link follows
# the one before it (afterany), goes on from the manifest, and exits at once when the target is reached.  Every run
# has its own folder and the runs may run at the same time.
#
# c1-smoke is two small iterations of c1-sft and deterrence-smoke two of c1-deterrence: each one job with a
# four-hour limit.  train-pass evaluates stage B's adapter on the training cases a truth-built sequence repairs, in
# PARTS jobs at once (4 unless named), and a closing job that also writes stage B's evaluation of the adapter as
# the baseline of the runs from it.  deterrence-smoke, c1-stageb and c1-deterrence are refused until train-pass has
# finished.
#
# The accuracy arm (2026-12-02) starts from the first arm's adapter after 17 optimizer steps.  train-pass-c1 is the
# same greedy pass, of that adapter, and its closing job writes the first arm's evaluation of the adapter as the
# arm's baseline; accuracy-smoke is two small iterations of the arm in one job; c2-accuracy is its chain.  The last
# two are refused until train-pass-c1 has finished.
#
# The fork run from the control (drafted 2026-12-05) starts from the control's adapter after 113 optimizer steps.
# train-pass-control is the same greedy pass, of that adapter, and its closing job writes the control's evaluation
# of the adapter as the run's baseline; from-control-smoke is two small iterations of the run in one job;
# c2-from-control is its chain.  The last two are refused until train-pass-control has finished.
#
# Nothing here pins a card type or a partition.  ALLOW_DUPLICATE=1 lifts the refusal of a job name already queued.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/minimal_rl_20261128
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_rl_20261128/cell.env"
COMMAND=${1:?c1-smoke, train-pass, deterrence-smoke, control, c1-sft, c1-stageb, c1-deterrence, train-pass-c1, accuracy-smoke, c2-accuracy, train-pass-control, from-control-smoke or c2-from-control}
[[ -d "$CELL" ]] || { echo "no source at $CELL: deploy first" >&2; exit 2; }
mkdir -p "$LOGS" "$OUT"

positive() { [[ "$1" =~ ^[0-9]+$ && "$1" -ge 1 ]] || { echo "$2 must be a positive integer, got $1" >&2; exit 2; }; }
not_queued() {
  [[ -n "${ALLOW_DUPLICATE:-}" ]] && return 0
  local queued
  queued=$(squeue -h -u "$USER" -n "$1" -o %i || true)
  [[ -z "$queued" ]] || { echo "jobs named $1 are already queued or running ($queued); ALLOW_DUPLICATE=1 lifts this" >&2; exit 2; }
}
record() { echo "$1 source=$(git -C "$SRC" rev-parse --short=7 HEAD) submitted_at=$(date -u +%FT%TZ)" | tee -a "$WORK/submitted_jobs.txt"; }
# What a job reads in place, by where its run starts: sft (the supervised model), stageb (stage B's adapter),
# c1best (the first arm's adapter after 17 steps), controlbest (the control's adapter after 113 steps), or
# stageb-smoke, c1best-smoke and controlbest-smoke (the same three, without the development evaluation a smoke
# does not take).
inputs_ready() {
  [[ -s "$PASS/training.done" ]] || { echo "no training receipt $PASS/training.done: the supervised pass has not finished" >&2; exit 2; }
  source_files_agree || exit 2
  case "$1" in
    sft)
      [[ -s "$TRAIN_PASS/evaluation.json" ]] || { echo "no training pass $TRAIN_PASS/evaluation.json of the supervised model" >&2; exit 2; }
      [[ -s "$DEV_PASS/evaluation.json" ]] || { echo "no evaluation $DEV_PASS/evaluation.json of the supervised model" >&2; exit 2; }
      ;;
    stageb|stageb-smoke)
      stage_b_ready
      [[ -s "$TRAIN_PASS_STAGE_B/evaluation.json" ]] \
        || { echo "no training pass $TRAIN_PASS_STAGE_B/evaluation.json of stage B's adapter: submit train-pass first and let it finish" >&2; exit 2; }
      [[ "$1" == stageb-smoke || -s "$DEV_PASS_STAGE_B/evaluation.json" ]] \
        || { echo "no evaluation $DEV_PASS_STAGE_B/evaluation.json of stage B's adapter: the closing job of train-pass writes it" >&2; exit 2; }
      ;;
    c1best|c1best-smoke)
      c1_best_ready
      [[ -s "$TRAIN_PASS_C1_BEST/evaluation.json" ]] \
        || { echo "no training pass $TRAIN_PASS_C1_BEST/evaluation.json of the first arm's adapter: submit train-pass-c1 first and let it finish" >&2; exit 2; }
      [[ "$1" == c1best-smoke || -s "$DEV_PASS_C1_BEST/evaluation.json" ]] \
        || { echo "no evaluation $DEV_PASS_C1_BEST/evaluation.json of the first arm's adapter: the closing job of train-pass-c1 writes it" >&2; exit 2; }
      ;;
    controlbest|controlbest-smoke)
      control_best_ready
      [[ -s "$TRAIN_PASS_CONTROL_BEST/evaluation.json" ]] \
        || { echo "no training pass $TRAIN_PASS_CONTROL_BEST/evaluation.json of the control's adapter: submit train-pass-control first and let it finish" >&2; exit 2; }
      [[ "$1" == controlbest-smoke || -s "$DEV_PASS_CONTROL_BEST/evaluation.json" ]] \
        || { echo "no evaluation $DEV_PASS_CONTROL_BEST/evaluation.json of the control's adapter: the closing job of train-pass-control writes it" >&2; exit 2; }
      ;;
    *) echo "inputs_ready takes sft, stageb, stageb-smoke, c1best, c1best-smoke, controlbest or controlbest-smoke, got $1" >&2; exit 2 ;;
  esac
}
# Stage B's iteration: its adapter and stage B's evaluation of it.
stage_b_ready() {
  [[ -s "$STAGE_B_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $STAGE_B_ADAPTER: stage B's iteration is not there" >&2; exit 2; }
  [[ -s "$STAGE_B_ITERATION/evaluation.json" ]] || { echo "no evaluation $STAGE_B_ITERATION/evaluation.json: stage B did not evaluate this adapter" >&2; exit 2; }
}
# The first arm's iteration the accuracy arm starts from: its adapter and the first arm's evaluation of it.
c1_best_ready() {
  [[ -s "$C1_BEST_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $C1_BEST_ADAPTER: the first arm's iteration is not there" >&2; exit 2; }
  [[ -s "$C1_BEST_ITERATION/evaluation.json" ]] || { echo "no evaluation $C1_BEST_ITERATION/evaluation.json: the first arm did not evaluate this adapter" >&2; exit 2; }
}
# The control's iteration the run from the control starts from: its adapter and the control's evaluation of it.
control_best_ready() {
  [[ -s "$CONTROL_BEST_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $CONTROL_BEST_ADAPTER: the control's iteration is not there" >&2; exit 2; }
  [[ -s "$CONTROL_BEST_ITERATION/evaluation.json" ]] || { echo "no evaluation $CONTROL_BEST_ITERATION/evaluation.json: the control did not evaluate this adapter" >&2; exit 2; }
}

# chain NAME LINKS EXPORTS: prints the links' ids, the last one last.
chain() {
  local name=$1 links=$2 exports=$3 previous= link ids=()
  for (( link = 1; link <= links; link++ )); do
    local dependency=()
    [[ -n "$previous" ]] && dependency=(--dependency="afterany:$previous")
    previous=$(sbatch --parsable "${dependency[@]}" --job-name="$name" --export="$exports" "$CELL/stage_rl.sbatch")
    previous=${previous%%;*}
    [[ "$previous" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for $name: $previous" >&2; exit 2; }
    ids+=("$previous")
  done
  echo "${ids[*]}"
}

# Links for the iterations still to run: HOURS an iteration, 11 hours of each 12-hour link, plus one spare.  The
# hours are estimates from the card time stage A and stage B took (README.md, "Cost"): none of these runs has run.
run_links() { echo $(( ($1 * $2 + 10) / 11 + 1 )); }
CONTROL_HOURS=8
C1_HOURS=10
# The accuracy arm forks every case, decodes a beam at every state and evaluates every iteration; so does the run
# from the control, which is submitted with the same hours.
ACCURACY_HOURS=12

# run RUN START ITERATIONS [LINKS] HOURS: the chain of a run, from wherever its manifest stands.
run() {
  local name=$1 start=$2 target=$3 links=${4:-} hours=$5 at=0
  positive "$target" ITERATIONS
  inputs_ready "$start"
  [[ -s "$OUT/$name/manifest.json" ]] && at=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["iteration"]))' "$OUT/$name/manifest.json")
  (( target > at )) || { echo "the run $name is at iteration $at already: name a target above it" >&2; exit 2; }
  [[ -n "$links" ]] || links=$(run_links $(( target - at )) "$hours")
  positive "$links" LINKS
  not_queued "mrc-$name"
  local ids
  ids=$(chain "mrc-$name" "$links" "ALL,RL_RUN=$name,RL_TARGET=$target")
  record "mrc-$name from=$at target=$target links=$ids"
}

# smoke RUN START: two small iterations in one job.
smoke() {
  local name=$1 start=$2 id
  not_queued "mrc-$name"
  inputs_ready "$start"
  id=$(sbatch --parsable --time=04:00:00 --job-name="mrc-$name" --export="ALL,RL_RUN=$name,RL_TARGET=2" "$CELL/stage_rl.sbatch")
  record "mrc-$name job=${id%%;*}"
}

case "$COMMAND" in
  c1-smoke)
    smoke c1_from_sft_smoke sft
    ;;
  deterrence-smoke)
    smoke c1_deterrence_smoke stageb-smoke
    ;;
  control)
    run control_noforks sft "${2:?how many iterations the run should reach in all}" "${3:-}" "$CONTROL_HOURS"
    ;;
  c1-sft)
    run c1_from_sft sft "${2:?how many iterations the run should reach in all}" "${3:-}" "$C1_HOURS"
    ;;
  c1-stageb)
    run c1_from_stageb stageb "${2:?how many iterations the run should reach in all}" "${3:-}" "$C1_HOURS"
    ;;
  c1-deterrence)
    run c1_deterrence stageb "${2:?how many iterations the run should reach in all}" "${3:-}" "$C1_HOURS"
    ;;
  train-pass)
    # Stage B's adapter on the training cases a truth-built sequence repairs: PARTS jobs at once, each with its
    # own share of the cases, and a closing job after them all.
    parts=${2:-4}
    positive "$parts" PARTS
    stage_b_ready
    source_files_agree || exit 2
    [[ ! ( -s "$TRAIN_PASS_STAGE_B/evaluation.json" && -s "$DEV_PASS_STAGE_B/evaluation.json" ) ]] \
      || { echo "the training pass is done already: $TRAIN_PASS_STAGE_B/evaluation.json" >&2; exit 2; }
    not_queued mrc-train-pass
    not_queued mrc-train-pass-close
    ids=()
    for (( part = 0; part < parts; part++ )); do
      id=$(sbatch --parsable --job-name=mrc-train-pass --export="ALL,PASS_PART=$part/$parts" "$CELL/stage_train_pass.sbatch")
      id=${id%%;*}
      [[ "$id" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for part $part: $id" >&2; exit 2; }
      ids+=("$id")
    done
    after=$(IFS=:; echo "${ids[*]}")
    close=$(sbatch --parsable --dependency="afterany:$after" --job-name=mrc-train-pass-close --export=ALL,PASS_PART=close "$CELL/stage_train_pass.sbatch")
    record "mrc-train-pass parts=${ids[*]} close=${close%%;*}"
    ;;
  train-pass-c1)
    # The first arm's adapter after 17 optimizer steps on the same training cases, for the accuracy arm: PARTS jobs
    # at once and a closing job after them all, as train-pass, in folders of its own.
    parts=${2:-4}
    positive "$parts" PARTS
    c1_best_ready
    source_files_agree || exit 2
    [[ ! ( -s "$TRAIN_PASS_C1_BEST/evaluation.json" && -s "$DEV_PASS_C1_BEST/evaluation.json" ) ]] \
      || { echo "the training pass is done already: $TRAIN_PASS_C1_BEST/evaluation.json" >&2; exit 2; }
    not_queued mrc-train-pass-c1best
    not_queued mrc-train-pass-c1best-close
    ids=()
    for (( part = 0; part < parts; part++ )); do
      id=$(sbatch --parsable --job-name=mrc-train-pass-c1best --export="ALL,PASS_OF=c1best,PASS_PART=$part/$parts" "$CELL/stage_train_pass.sbatch")
      id=${id%%;*}
      [[ "$id" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for part $part: $id" >&2; exit 2; }
      ids+=("$id")
    done
    after=$(IFS=:; echo "${ids[*]}")
    close=$(sbatch --parsable --dependency="afterany:$after" --job-name=mrc-train-pass-c1best-close --export=ALL,PASS_OF=c1best,PASS_PART=close "$CELL/stage_train_pass.sbatch")
    record "mrc-train-pass-c1best parts=${ids[*]} close=${close%%;*}"
    ;;
  accuracy-smoke)
    smoke c2_accuracy_smoke c1best-smoke
    ;;
  c2-accuracy)
    run c2_accuracy c1best "${2:?how many iterations the run should reach in all}" "${3:-}" "$ACCURACY_HOURS"
    ;;
  train-pass-control)
    # The control's adapter after 113 optimizer steps on the same training cases, for the run from the control:
    # PARTS jobs at once and a closing job after them all, as train-pass, in folders of its own.
    parts=${2:-4}
    positive "$parts" PARTS
    control_best_ready
    source_files_agree || exit 2
    [[ ! ( -s "$TRAIN_PASS_CONTROL_BEST/evaluation.json" && -s "$DEV_PASS_CONTROL_BEST/evaluation.json" ) ]] \
      || { echo "the training pass is done already: $TRAIN_PASS_CONTROL_BEST/evaluation.json" >&2; exit 2; }
    not_queued mrc-train-pass-controlbest
    not_queued mrc-train-pass-controlbest-close
    ids=()
    for (( part = 0; part < parts; part++ )); do
      id=$(sbatch --parsable --job-name=mrc-train-pass-controlbest --export="ALL,PASS_OF=controlbest,PASS_PART=$part/$parts" "$CELL/stage_train_pass.sbatch")
      id=${id%%;*}
      [[ "$id" =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id for part $part: $id" >&2; exit 2; }
      ids+=("$id")
    done
    after=$(IFS=:; echo "${ids[*]}")
    close=$(sbatch --parsable --dependency="afterany:$after" --job-name=mrc-train-pass-controlbest-close --export=ALL,PASS_OF=controlbest,PASS_PART=close "$CELL/stage_train_pass.sbatch")
    record "mrc-train-pass-controlbest parts=${ids[*]} close=${close%%;*}"
    ;;
  from-control-smoke)
    smoke c2_from_control_smoke controlbest-smoke
    ;;
  c2-from-control)
    run c2_from_control controlbest "${2:?how many iterations the run should reach in all}" "${3:-}" "$ACCURACY_HOURS"
    ;;
  *) echo "unknown command $COMMAND (c1-smoke, train-pass, deterrence-smoke, control, c1-sft, c1-stageb, c1-deterrence, train-pass-c1, accuracy-smoke, c2-accuracy, train-pass-control, from-control-smoke or c2-from-control)" >&2; exit 2 ;;
esac
squeue -u "$USER" -o "%.12i %.28j %.9T %.10M %.26E %.20R"
