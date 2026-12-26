#!/usr/bin/env bash
# Submit stages of the full-spectrum allocation arm (research/hpc/v2_alloc_20261226).  Run on torch, in no job:
#
#   bash $V2AL_HOME/source/research/hpc/v2_alloc_20261226/submit.sh preflight NAME ADAPTER [BASELINE_FROM]
#       check (no card: tests, pin, the driver's check) -> smoke of the plain arm (one card, at most 1 h 45 min)
#   bash .../submit.sh smoke ARM                 one more smoke: forks or looks (one card, at most 3 h: a round in
#                                                small with forks at the first state of every case no sample solved)
#   bash .../submit.sh launch ARM ROUNDS [LINKS] the run: LINKS jobs of 12 h, one after the other
#   bash .../submit.sh old300 ARM LABEL          one adapter (baseline, iteration_NNN) on the 300 first-contract cases
#
# ARM is forks, looks or plain.  The run's folder, locks, job names (v2al-*) and job ids are its own; nothing
# outside $V2AL_HOME is written.  A stage that has an id file is not submitted again: to submit a failed one
# again, remove jobs/<name>.id (every stage goes on from the files it wrote).
#
# A link starts when the one before it has ended, however it ended, and goes on from the run's manifest; one that
# finds the rounds done exits at once.  Cards: any of the five types of 80 GB and more, no single type pinned,
# and every card job opts into preemption with a requeue.
set -euo pipefail
umask 077
export V2AL_HOME=${V2AL_HOME:-/scratch/yx3882/v2_alloc_20261226}
cd "$V2AL_HOME"
mkdir -p jobs logs audit
exec 9>jobs/submit.lock
flock -n 9 || { echo "another submit is running"; exit 3; }
STAGE=$V2AL_HOME/source/research/hpc/v2_alloc_20261226/stage.sh
SBATCH=${V2AL_SBATCH:-sbatch}
[[ "$(git -C source rev-parse HEAD)" == "$(cat audit/COMMIT)" ]] || { echo "the source is not at the deployed commit" >&2; exit 2; }
submit_stage() {   # the job's name, then sbatch's arguments, then "--", then the stage and its arguments
    local name=$1 id
    shift
    local -a options=()
    while [[ "$1" != "--" ]]; do options+=("$1"); shift; done
    shift
    if [[ ! -s "jobs/$name.id" ]]; then
        id=$("$SBATCH" --parsable --job-name="v2al-$name" --output="$V2AL_HOME/logs/$name-%j.log" \
             --kill-on-invalid-dep=yes --export=ALL,V2AL_HOME="$V2AL_HOME" "${options[@]}" "$STAGE" "$@")
        printf '%s\n' "${id%%;*}" >"jobs/$name.id"
    fi
    echo "$name $(cat "jobs/$name.id")"
}
job() { cat "jobs/$1.id"; }
arm_name() { case "$1" in forks|looks|plain) ;; *) echo "the arms are forks, looks, plain" >&2; exit 2;; esac; }
cpu=(--time=01:30:00 --cpus-per-task=6 --mem=48G)
card=(--cpus-per-task=8 --mem=128G --gres=gpu:1 '--comment=preemption=yes;requeue=true' '--constraint=a100|h100|h200|rtx6000|b200')
case "${1:-}" in
 preflight)
    name=${2:?a name for the starting adapter (letters, digits, - _ .)}
    adapter=${3:?the starting adapter folder}
    submit_stage check "${cpu[@]}" -- check "$name" "$adapter" ${4:+"$4"}
    submit_stage smoke-plain --dependency="afterok:$(job check)" --time=01:45:00 "${card[@]}" -- smoke plain
    ;;
 smoke)
    arm_name "${2:?arm}"
    [[ -s jobs/check.id ]] || { echo "run the preflight first" >&2; exit 4; }
    # The stage ends itself ten minutes under these (stage.sh, smoke): an arm with forks has its forks to make.
    limit=01:45:00
    [[ "$2" == plain ]] || limit=03:00:00
    submit_stage "smoke-$2" --dependency="afterok:$(job check)" --time="$limit" "${card[@]}" -- smoke "$2"
    ;;
 launch)
    arm_name "${2:?arm}"
    rounds=${3:?rounds}
    [[ "$rounds" =~ ^[0-9]+$ ]] && ((rounds >= 1)) || { echo "rounds is a positive number" >&2; exit 2; }
    [[ -s out/anchor.json && -s audit/pinned.sha256 ]] || { echo "the run is not pinned: run the preflight first" >&2; exit 4; }
    sha256sum --quiet -c audit/pinned.sha256
    # A round of the forks arm is about a day of one card, of the other two about two thirds of one (README).
    per_round=2; [[ "$2" == forks ]] && per_round=3
    links=${4:-$((rounds * per_round))}
    previous=''
    for ((k = 1; k <= links; k++)); do
        name="$2-r$rounds-$k"
        if [[ -n "$previous" ]]; then
            submit_stage "$name" --dependency="afterany:$previous" --time=12:00:00 "${card[@]}" -- run "$2" "$rounds"
        else
            submit_stage "$name" --time=12:00:00 "${card[@]}" -- run "$2" "$rounds"
        fi
        previous=$(job "$name")
    done
    ;;
 old300)
    arm_name "${2:?arm}"
    label=${3:?baseline or iteration_NNN}
    submit_stage "old300-$2-$label" --time=04:00:00 "${card[@]}" -- old300 "$2" "$label"
    ;;
 *) echo "usage: submit.sh preflight NAME ADAPTER [BASELINE_FROM] | smoke ARM | launch ARM ROUNDS [LINKS] | old300 ARM LABEL" >&2; exit 2;;
esac
date -Is
