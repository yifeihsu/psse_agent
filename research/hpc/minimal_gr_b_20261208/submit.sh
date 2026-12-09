#!/usr/bin/env bash
# Submit one bounded continuation chain for the historically screened G-R run.
set -euo pipefail
source /scratch/yx3882/minimal_gr_b_20261208/ops/env.sh
test -s "$WORK/audit/preflight.json"
test -s "$CELL/train.sbatch"
test "$CFG" = "$CELL/G-R.json"
name=grB25-GR
pending=$(squeue -h -u "$USER" -n "$name" -o '%i %T')
if [[ -n "$pending" ]]; then
  echo "Existing $name jobs:" >&2
  echo "$pending" >&2
  exit 2
fi
run="$WORK/out/seed_20261202/G-R"
if [[ -s "$run/manifest.json" ]]; then
  it=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["iteration"])' "$run/manifest.json")
  if (( it >= 3 )); then echo "Three rounds already reached"; exit 0; fi
fi
mkdir -p "$WORK/logs"
# Atomic guard against concurrent submission. Preserve even a partial receipt.
launch="$WORK/audit/launch"
mkdir "$launch" || { echo "Inspect the existing launch directory before any recovery: $launch" >&2; exit 2; }
sha256sum "$WORK/ops/env.sh" "$CELL/submit.sh" "$CELL/train.sbatch" "$CFG" \
  "$WORK/audit/preflight.json" > "$launch/scripts.sha256"
log="$launch/jobs.tsv"
printf 'stage\tjob\tdependency\n' > "$log"
prev=first
# A successful link finishes the run. Only an unsuccessful chain prefix
# needs another allocation. Including every predecessor keeps the rest
# ineligible after success even when Slurm cancels an unused intermediate job.
prior=
for i in {1..6}; do
  dep=-
  opts=()
  if [[ -n "$prior" ]]; then
    dep="afternotok$prior"
    opts+=("--dependency=$dep" --kill-on-invalid-dep=yes)
  fi
  job=$(sbatch --parsable --job-name="$name" "${opts[@]}" "$CELL/train.sbatch" "$prev")
  job=${job%%;*}
  [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply $job" >&2; exit 2; }
  printf 'G-R-%d\t%s\t%s\n' "$i" "$job" "$dep" | tee -a "$log"
  prior="$prior:$job"
  prev="$job"
done
