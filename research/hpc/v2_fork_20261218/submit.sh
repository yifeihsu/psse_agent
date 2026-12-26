#!/usr/bin/env bash
# Submit stages of the GF arm (research/hpc/v2_fork_20261218).  Run on torch, in no job:
#
#   bash /scratch/yx3882/v2_fork_20261218/code/submit.sh preflight    check -> share -> smoke
#   bash /scratch/yx3882/v2_fork_20261218/code/submit.sh launch       fork0 -> first -> roll1 -> last -> compare
#
# The arm has its own folder, locks, job names (v2gf-*) and job ids.  Nothing outside $GF is written: the probe's
# folder is read, in place, behind its own hash receipts.  A job that has an id file is not submitted again;
# to submit a failed one again, remove jobs/<name>.id (the stages resume from the files they wrote).
#
# The fork stages are long (hours a case under the second contract) and are submitted as three links each, a
# link starting when the one before it has ended, however it ended: a link goes on from the cases and branches
# the earlier ones finished, and one that finds nothing left exits at once.  The stage after them starts only
# if the last link ended well, which it does only when every case of the round is forked.
#
# Cards: the lists the probe's arms use, so the arms differ in nothing a card decides.  Updates and the
# evaluation take a card of 96 GB or more; rollouts take any of the five types.  No single type is pinned, and
# every card job opts into preemption with a requeue.
set -euo pipefail
umask 077
GF=/scratch/yx3882/v2_fork_20261218
V=/scratch/yx3882/v2_probe_20261214
cd "$GF"
exec 9>jobs/submit.lock
flock -n 9 || exit 3
sha256sum --quiet -c audit/code.sha256
sha256sum --quiet -c audit/parent.sha256
submit_stage() {   # the job's name, the stage it runs, sbatch's arguments
    local name=$1 stage=$2 id
    shift 2
    if [[ ! -s "jobs/$name.id" ]]; then
        id=$(sbatch --parsable --job-name="v2gf-$name" --output="$GF/logs/$name-%A-%a.log" \
             --kill-on-invalid-dep=yes "$@" code/stage.sh "$stage")
        printf '%s\n' "$id" >"jobs/$name.id"
    fi
    echo "$name $(cat "jobs/$name.id")"
}
job() { cat "jobs/$1.id"; }
completed() {   # a job's name: whether its job ended well
    local id
    id=$(job "$1")
    [[ "$(sacct -n -P -X -j "$id" --format=State 2>/dev/null | tail -n 1)" == COMPLETED ]] && return 0
    [[ "$(scontrol show job -o "$id" 2>/dev/null)" == *"JobState=COMPLETED "* ]] && return 0
    echo "the $1 job ($id) has not completed" >&2
    return 4
}
cpu=(--time=01:30:00 --cpus-per-task=6 --mem=48G)
card=(--cpus-per-task=16 --mem=128G --gres=gpu:1 '--comment=preemption=yes;requeue=true')
gpu=(--time=11:45:00 "${card[@]}")
update_cards='--constraint=h200|rtx6000|b200'
rollout_cards='--constraint=a100|h100|rtx6000|h200|b200'
case "${1:-}" in
 preflight)
    submit_stage check check "${cpu[@]}"
    submit_stage share share --dependency="afterok:$(job check)" "${cpu[@]}"
    submit_stage smoke smoke --dependency="afterok:$(job share)" --time=01:30:00 "${card[@]}" "$rollout_cards"
    ;;
 launch)
    sha256sum --quiet -c audit/preflight.sha256
    sha256sum --quiet -c audit/shared.sha256
    completed share
    if [[ -s jobs/smoke.id ]]; then completed smoke; fi
    # GF's first update requires its sampled rows to be G0's batch: the digests are in the report of G0's first update.
    [[ -s "$V/rl/G0/iteration_000/continuity.json" ]] || { echo "G0's first update has not finished"; exit 4; }
    cards=("${gpu[@]}" --array=0-3 "$rollout_cards")
    submit_stage fork0a fork0 "${cards[@]}"
    submit_stage fork0b fork0 --dependency="afterany:$(job fork0a)" "${cards[@]}"
    submit_stage fork0c fork0 --dependency="afterany:$(job fork0b)" "${cards[@]}"
    submit_stage first first --dependency="afterok:$(job fork0c)" "${gpu[@]}" "$update_cards"
    # Every link of the second round waits for the first update as well: if that fails, none of them starts.
    submit_stage roll1a roll1 --dependency="afterok:$(job first)" "${cards[@]}"
    submit_stage roll1b roll1 --dependency="afterok:$(job first),afterany:$(job roll1a)" "${cards[@]}"
    submit_stage roll1c roll1 --dependency="afterok:$(job first),afterany:$(job roll1b)" "${cards[@]}"
    submit_stage last last --dependency="afterok:$(job roll1c)" "${gpu[@]}" "$update_cards"
    submit_stage compare compare --dependency="afterok:$(job last)" "${cpu[@]}"
    ;;
 *) echo "usage: submit.sh preflight|launch" >&2; exit 2;;
esac
date -Is
