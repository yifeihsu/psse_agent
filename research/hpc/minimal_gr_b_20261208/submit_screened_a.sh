#!/usr/bin/env bash
# Run only after the separate one-GPU check_screened_a.sbatch has succeeded.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
source /scratch/yx3882/minimal_gr_b_20261208/source_A/research/hpc/minimal_gr_b_20261208/screened_a_env.sh
a=$A_AUDIT
name=grB25-A
exec 8>"$a/submit.lock"
flock -n 8 || exit 2
pending=$(squeue -h -u "$USER" -n "$name" -o '%i %T')
[[ -z "$pending" ]] || { echo "Existing Screened A jobs $pending" >&2; exit 2; }
check=$(cat "$a/check.id")
[[ "$check" =~ ^[0-9]+$ ]]
[[ "$(sacct -n -P -X -j "$check" -o State,ExitCode)" == 'COMPLETED|0:0' ]]
test -s "$a/preflight.json" && test -s "$a/driver_check.json" || exit 2
state=$("$PY" "$CELL/screened_a_audit.py" state)
[[ "$state" == '0 baseline' ]] || { echo "Expected a fresh A run, found $state" >&2; exit 2; }
cap=${GR_MAX_WORKERS_PER_GPU:-4}
[[ "$cap" =~ ^[1-4]$ ]]
launch="$a/launch"
mkdir "$launch"
git rev-parse HEAD > "$launch/commit"
printf '%s\n' "$cap" > "$launch/worker_cap"
sha256sum "$CELL"/{screened_a_env.sh,screened_a_audit.py,screened_a_runtime.py,dual_gpu.py,round6_runtime.py,round6_audit.py,check_screened_a.sbatch,train_screened_a.sbatch,submit_screened_a.sh,A.json,G-R.json} \
  "$a/preflight.json" "$a/driver_check.json" "$launch/worker_cap" > "$launch/scripts.sha256"
printf 'stage\tjob\tdependency\n' > "$launch/jobs.tsv"
prev=first
prior=
for i in {1..6}; do
  dep=-
  opts=()
  if [[ -n "$prior" ]]; then
    dep="afternotok$prior"
    opts=("--dependency=$dep" --kill-on-invalid-dep=yes)
  fi
  job=$(env -u CUDA_VISIBLE_DEVICES -u GR_ALLOCATED_DEVICES sbatch --parsable \
      --job-name="$name" "${opts[@]}" "$CELL/train_screened_a.sbatch" "$prev")
  job=${job%%;*}
  [[ "$job" =~ ^[0-9]+$ ]] || exit 2
  printf 'A-%d\t%s\t%s\n' "$i" "$job" "$dep" | tee -a "$launch/jobs.tsv"
  prior="$prior:$job"
  prev="$job"
done
sha256sum "$launch/jobs.tsv" > "$launch/jobs.sha256"
