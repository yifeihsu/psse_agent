#!/usr/bin/env bash
# Resume an interrupted submission using the recorded IDs. A wave is immutable.
set -euo pipefail
umask 077
X=/scratch/yx3882/s12_20261225
cd "$X"
exec 7>jobs/data-submit.lock
flock -n 7
wave=${1:-0}
[[ $wave =~ ^[0-9]+$ ]]
opt=(--parsable --account=torch_pr_627_general --ntasks=1 --nodes=1 --requeue --kill-on-invalid-dep=yes --chdir="$X" --open-mode=append)
submit(){
    local stage=$1 id p=jobs/$1-$wave.id
    shift
    if [[ ! -s $p ]]; then
        id=$(sbatch "${opt[@]}" --job-name="s12-$stage" "$@")
        [[ $id =~ ^[0-9]+$ ]]
        printf '%s\n' "$id" >"$p"
        printf '%q ' sbatch "${opt[@]}" --job-name="s12-$stage" "$@" >"$p.command"
    fi
    id=$(<"$p")
    [[ $id =~ ^[0-9]+$ ]]
    echo "$stage $id"
}
sha256sum --quiet -c DRAW.SHA256
sha256sum --quiet -c SCORE.SHA256
D=$(sha256sum DRAW.SHA256 | cut -d' ' -f1)
S=$(sha256sum SCORE.SHA256 | cut -d' ' -f1)
submit draw --cpus-per-task=12 --mem=40G --time=00:55:00 --array=0-3 --output="$X/logs/draw-$wave-%A-%a.log" generator/generate.sh "$D" generate "$wave" 4
submit seal --cpus-per-task=3 --mem=32G --time=00:20:00 --dependency=afterok:"$(<jobs/draw-$wave.id)" --output="$X/logs/seal-$wave-%j.log" generator/generate.sh "$D" seal "$wave"
submit indexcheck --cpus-per-task=4 --mem=32G --time=00:25:00 --dependency=afterok:"$(<jobs/seal-$wave.id)" --output="$X/logs/indexcheck-$wave-%j.log" generator/score.sh "$S" prepare "$wave" 4
submit index --cpus-per-task=16 --mem=128G --time=03:30:00 --gres=gpu:1 '--constraint=a100|h100|h200|rtx6000|b200' '--comment=preemption=yes;requeue=true' --array=0-3 --dependency=afterok:"$(<jobs/indexcheck-$wave.id)" --output="$X/logs/index-$wave-%A-%a.log" generator/score.sh "$S" score "$wave" 4
submit indexseal --cpus-per-task=4 --mem=32G --time=00:25:00 --dependency=afterok:"$(<jobs/index-$wave.id)" --output="$X/logs/indexseal-$wave-%j.log" generator/score.sh "$S" seal "$wave" 4
