#!/usr/bin/env bash
# Direct admission is the default. Optional staging requires a scheduler
# that supports user release of held jobs.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
source /scratch/yx3882/minimal_gr_b_20261208/source/research/hpc/minimal_gr_b_20261208/round6_env.sh
a=$ROUND6_AUDIT
name=grB25-GR
mode=${1:-submit}
case "$mode" in submit|--stage|--release) ;; *) echo "Use submit, --stage or --release" >&2; exit 2;; esac
mkdir -p "$a"
exec 8>"$a/submit.lock"
flock -n 8 || exit 2
state=$("$PY" "$CELL/round6_audit.py" state)
if [[ "$state" == '6 rollout' ]]; then echo 'Already complete'; exit 0; fi
old_idle() {
  local others
  others=$(squeue -h -u "$USER" -n grB41-GR -o '%i %T')
  if [[ -n "$others" ]]; then echo "Old writer chain still present: $others" >&2; exit 2; fi
}
release() {
  old_idle
  test -s "$a/chain.ready"
  sha256sum -c "$a/scripts.sha256"
  sha256sum -c "$a/jobs.sha256"
  local first meta
  first=$(cat "$a/chain.ready")
  [[ "$first" =~ ^[0-9]+$ ]]
  meta=$(scontrol show job -o "$first")
  [[ " $meta " == *" JobName=$name "* && " $meta " == *" JobState=PENDING "* &&
     " $meta " == *" Command=$CELL/train_round6_2gpu.sbatch "* ]]
  scontrol release "$first"
  date -u +%FT%TZ > "$a/released.utc"
  echo "Released $first"
}
if [[ "$mode" == --release ]]; then release; exit 0; fi
if [[ "$mode" != --stage ]]; then old_idle; fi
existing=$(squeue -h -u "$USER" -n "$name" -o '%i %T')
if [[ -n "$existing" ]]; then echo "Existing $name jobs: $existing" >&2; exit 2; fi
cap=${GR_MAX_WORKERS_PER_GPU:-4}
[[ "$cap" =~ ^[1-4]$ ]] || { echo "GR_MAX_WORKERS_PER_GPU must be 1..4" >&2; exit 2; }
export GR_MAX_WORKERS_PER_GPU=$cap
# Exclusive creation preserves the job receipt, including on partial submission.
(set -C; printf 'stage\tjob\tdependency\n' > "$a/jobs.tsv")
git rev-parse HEAD > "$a/launch.commit"
printf '%s\n' "$state" > "$a/initial.state"
printf '%s\n' "$cap" > "$a/worker_cap"
sha256sum "$CELL"/{round6_env.sh,round6_audit.py,dual_gpu.py,round6_runtime.py,train_round6_2gpu.sbatch,submit_round6_2gpu.sh} \
  "$CFG" "$WORK/audit/preflight.json" "$a/worker_cap" > "$a/scripts.sha256"
prev=first
prior=
for i in {1..6}; do
  dep=-
  opts=()
  if [[ "$mode" == --stage ]]; then opts=(--hold); fi
  if [[ -n "$prior" ]]; then
    dep="afternotok$prior"
    opts=("--dependency=$dep" --kill-on-invalid-dep=yes)
  fi
  # Do not export a submit-host mask (even an empty one) into a GPU job.
  job=$(env -u CUDA_VISIBLE_DEVICES -u GR_ALLOCATED_DEVICES sbatch --parsable \
      --job-name="$name" "${opts[@]}" "$CELL/train_round6_2gpu.sbatch" "$prev")
  job=${job%%;*}
  [[ "$job" =~ ^[0-9]+$ ]] || exit 2
  printf 'round6-%d\t%s\t%s\n' "$i" "$job" "$dep" | tee -a "$a/jobs.tsv"
  if (( i == 1 )); then first=$job; fi
  prior="$prior:$job"
  prev=$job
done
sha256sum "$a/jobs.tsv" > "$a/jobs.sha256"
printf '%s\n' "$first" > "$a/chain.ready"
if [[ "$mode" == --stage ]]; then
  echo "Staged $first. Stop only the prior writer chain, wait until it leaves the queue, then use --release."
else
  echo "Submitted $first directly"
fi
