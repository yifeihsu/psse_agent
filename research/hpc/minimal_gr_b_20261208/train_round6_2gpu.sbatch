#!/usr/bin/env bash
#SBATCH --job-name=grB25-GR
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
#SBATCH --output=/scratch/yx3882/minimal_gr_b_20261208/audit/launch_round6/%x-%j.out
set -euo pipefail
# No Python interpreter (including the coordinator) may inherit both GPUs.
export GR_ALLOCATED_DEVICES="${CUDA_VISIBLE_DEVICES-}"
export CUDA_VISIBLE_DEVICES=""
source /scratch/yx3882/minimal_gr_b_20261208/source/research/hpc/minimal_gr_b_20261208/round6_env.sh
prev=${1:-first}
a=$ROUND6_AUDIT
exec 9>"$a/writer.lock"
flock -n 9 || { echo "Another dual-GPU writer is active" >&2; exit 2; }
sha256sum -c "$a/scripts.sha256"
export GR_MAX_WORKERS_PER_GPU
GR_MAX_WORKERS_PER_GPU=$(cat "$a/worker_cap")
[[ "${SLURM_GPUS_ON_NODE:-2}" == 2 ]] || { echo "Expected exactly two GPUs" >&2; exit 2; }
test -z "$(squeue -h -u "$USER" -n grB41-GR -o '%i')"
state() {
  local line
  line=$("$PY" "$CELL/round6_audit.py" state)
  read -r it phase <<< "$line"
  echo "iteration=$it phase=$phase $(date -u +%FT%TZ)"
}
echo "job=$SLURM_JOB_ID node=$(hostname) restart=${SLURM_RESTART_COUNT:-0} commit=$(git rev-parse HEAD)"
state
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
  "$PY" "$CELL/round6_runtime.py" discover
  "$PY" "$CELL/round6_runtime.py" monitor &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
fi
while (( it < 6 )); do
  "$PY" "$CELL/round6_runtime.py" phase "$it" "$phase"
  state
done
test "$it:$phase" = 6:rollout
echo "Verified +25, +33 and +41 with full dev300 evaluations $(date -u +%FT%TZ)"
