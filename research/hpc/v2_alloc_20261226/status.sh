#!/usr/bin/env bash
# Read-only: the cell's jobs and what each arm's files say.  Run on torch (a login node is enough: no project import).
#   bash $V2AL_HOME/source/research/hpc/v2_alloc_20261226/status.sh
set -uo pipefail
V2AL_HOME=${V2AL_HOME:-/scratch/yx3882/v2_alloc_20261226}
cd "$V2AL_HOME" || exit 2
PYBIN=/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python
[[ -x "$PYBIN" ]] || PYBIN=python3
echo "== $(date -u +'%F %T UTC')  commit $(cat audit/COMMIT 2>/dev/null || echo '(not deployed)')"
echo "== jobs"
squeue -h -u "$USER" -o '%.10i %.26j %.9T %.10M %.11l %.20S %R' 2>/dev/null | grep ' v2al-' || echo "(no job of the cell is queued or running)"
for name in jobs/*.id; do
    [[ -s "$name" ]] || continue
    id=$(cat "$name")
    printf '%s %s %s\n' "$(basename "$name" .id)" "$id" "$(sacct -n -P -X -j "$id" --format=State,Elapsed,NodeList 2>/dev/null | tail -n 1)"
done
if [[ -s out/anchor.json ]]; then
    echo "== pinned"
    "$PYBIN" -c 'import json,sys; a=json.load(open("out/anchor.json")); print(json.dumps({"adapter": a["adapter"]["name"], "from": a["adapter"]["source"], "step": a["adapter"]["trainer_global_step"], "cases": a["data"]["cases"]}))'
fi
runs=()
for arm in forks looks plain smoke_forks smoke_looks smoke_plain; do [[ -d "out/$arm" ]] && runs+=("out/$arm"); done
if ((${#runs[@]})); then "$PYBIN" source/research/hpc/v2_alloc_20261226/read_status.py "${runs[@]}"; fi
for arm in forks looks plain; do
    last=$(ls -t logs/"$arm"-r*.log 2>/dev/null | head -n 1)
    [[ -n "$last" ]] && { echo "== last lines of $last"; tail -n 6 "$last"; }
done
exit 0
