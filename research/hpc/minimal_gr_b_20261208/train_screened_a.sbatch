#!/usr/bin/env bash
#SBATCH --job-name=grB25-A
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=h200|rtx6000|b200
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_gr_b_20261208/audit/screened_A/%x-%j.out
set -euo pipefail
export GR_ALLOCATED_DEVICES="${CUDA_VISIBLE_DEVICES-}"
export CUDA_VISIBLE_DEVICES=""
source /scratch/yx3882/minimal_gr_b_20261208/source_A/research/hpc/minimal_gr_b_20261208/screened_a_env.sh
a=$A_AUDIT
exec 9>"$a/A.lock"
flock -n 9 || { echo "Another Screened A writer holds A.lock" >&2; exit 2; }
sha256sum -c "$a/launch/scripts.sha256"
export GR_MAX_WORKERS_PER_GPU
GR_MAX_WORKERS_PER_GPU=$(cat "$a/launch/worker_cap")
[[ "${SLURM_GPUS_ON_NODE:-2}" == 2 ]] || exit 2
state() {
  local line
  line=$("$PY" "$CELL/screened_a_audit.py" state)
  read -r it phase <<< "$line"
  echo "iteration=$it phase=$phase $(date -u +%FT%TZ)"
}
echo "Screened A job=$SLURM_JOB_ID node=$(hostname) restart=${SLURM_RESTART_COUNT:-0} commit=$(git rev-parse HEAD)"
state
prev=${1:-first}
if (( it < 6 )) && [[ "$prev" != first ]]; then
  [[ "$prev" =~ ^[0-9]+$ ]]
  prior=""
  for attempt in {1..12}; do
    prior=$(sacct -X -n -P -j "$prev" -o State | cut -d'|' -f1)
    case "$prior" in TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL) break;; esac
    sleep 5
  done
  case "$prior" in
    TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL) echo "Resuming after $prev $prior";;
    *) echo "Inspect predecessor $prev ($prior) before continuing" >&2; exit 3;;
  esac
fi
if (( it < 6 )); then
  export ROUND6_ATTEMPT
  ROUND6_ATTEMPT=$(mktemp -d "$a/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}-XXXXXX")
  echo "attempt=$ROUND6_ATTEMPT"
  # Isolate temporary numerical-tool outputs and generated kernels.
  tmp_root=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
  export TMPDIR
  TMPDIR=$(mktemp -d "$tmp_root/screened-A-$SLURM_JOB_ID-XXXXXX")
  export TEMP="$TMPDIR" TMP="$TMPDIR" TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
  "$PY" "$CELL/round6_runtime.py" discover
  "$PY" "$CELL/round6_runtime.py" monitor &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
  "$PY" "$CELL/screened_a_runtime.py" recheck
fi
while (( it < 6 )); do
  "$PY" "$CELL/screened_a_runtime.py" phase "$it" "$phase"
  state
done
test "$it:$phase" = 6:rollout
echo "Verified Screened A at +1, +9, +17, +25, +33 and +41 with full dev300 evaluations $(date -u +%FT%TZ)"
