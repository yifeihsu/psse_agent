#!/usr/bin/env bash
#SBATCH --job-name=grB25-GR
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=h200|rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_gr_b_20261208/logs/%x-%j.out
set -euo pipefail
source /scratch/yx3882/minimal_gr_b_20261208/ops/env.sh
prev=$1
run="$WORK/out/seed_20261202/G-R"
test -s "$WORK/audit/preflight.json"
sha256sum -c "$WORK/audit/launch/scripts.sha256"
python3 - "$CFG" "$run" "$WORK/audit/preflight.json" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
cfg, run, receipt = map(Path, sys.argv[1:])
plan = json.loads(cfg.read_text())
check = json.loads(receipt.read_text())
if check.get("ok") is not True:
    raise SystemExit("Preflight did not pass")
if check["commit"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
    raise SystemExit("Preflight commit mismatch")
if check["config_sha256"] != hashlib.sha256(cfg.read_bytes()).hexdigest():
    raise SystemExit("Preflight configuration mismatch")
s = plan["scalar_training"]
if hashlib.sha256(Path(s["historical_pool"]).read_bytes()).hexdigest() != check["pool_sha256"]:
    raise SystemExit("Historical sampling pool changed")
if hashlib.sha256(Path(s["initial_returns"]).read_bytes()).hexdigest() != check["initial_index_sha256"]:
    raise SystemExit("Starting index changed")
if (Path(plan["output_dir"]) != run or s["arm"] != "G-R" or s.get("first_batch_from")
        or plan["seed"] != 20261202 or not plan["baseline_evaluation"]):
    raise SystemExit("Expected an independent G-R run with the registered output and seed")
PY

state() {
  local line
  line=$(python3 - "$run" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
bad = list(run.glob("iteration_*/integrity_failure.json"))
if bad:
    raise SystemExit(f"Integrity stop: {bad}")
p = run / "manifest.json"
m = json.loads(p.read_text()) if p.exists() else dict(iteration=0, phase="baseline")
it = m["iteration"]
if type(it) is not int or not 0 <= it <= 3:
    raise SystemExit(f"Unexpected round {it}")
for j in range(it):
    d = run / f"iteration_{j:03d}"
    result = json.loads((d / "update_report.json").read_text())
    expected = 1 + 8*j
    if (not result["integrity"]["ok"] or result["optimizer"]["steps_after"] != expected
            or len(json.loads((d / "evaluation.json").read_text())["episodes"]) != 300):
        raise SystemExit(f"Review update count, integrity and dev300 evaluation in {d}")
print(it, m["phase"])
PY
  )
  read -r it phase <<< "$line"
  echo "iteration=$it phase=$phase $(date -u +%FT%TZ)"
}
echo "G-R job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) commit=$(git rev-parse HEAD) $(date -u +%FT%TZ)"
state
if (( it == 3 )); then echo "Three evaluated rounds already complete"; exit 0; fi

# An unfinished run can continue after infrastructure interruptions only.
# The active job may itself be requeued by Slurm and uses the same manifest.
if [[ "$prev" != first ]]; then
  [[ "$prev" =~ ^[0-9]+$ ]]
  for attempt in {1..12}; do
    prior=$(sacct -X -n -P -j "$prev" -o State | cut -d'|' -f1)
    case "$prior" in TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL) break;; esac
    sleep 5
  done
  case "$prior" in
    TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL) echo "Continuing after $prev ($prior)" ;;
    *) echo "Unexpected predecessor state '$prior'. Inspect job $prev." >&2; exit 3 ;;
  esac
fi
driver=("$PY" -m research.minimal_env.rl_train --config "$CFG")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  >> "$WORK/logs/gpu-$SLURM_JOB_ID.csv" 2>/dev/null &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
while (( it < 3 )); do
  case "$phase" in
    rollout|evaluate)
      pids=()
      for shard in 0 1; do
        OMP_NUM_THREADS=8 "${driver[@]}" --phase "$phase" --shard "$shard/2" \
          >> "$WORK/logs/$SLURM_JOB_ID-G-R-$it-$phase-$shard.log" 2>&1 &
        pids+=("$!")
      done
      rc=0
      for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
      if (( rc != 0 )); then echo "Inspect $phase shard logs for $SLURM_JOB_ID" >&2; exit "$rc"; fi
      ;;
    baseline|update) ;;
    *) echo "Unexpected phase $phase" >&2; exit 2 ;;
  esac
  # Only the unsharded call seals the phase and advances the manifest.
  OMP_NUM_THREADS=16 "${driver[@]}" --phase "$phase"
  state
done
test "$it:$phase" = 3:rollout
echo "Verified +1, +9 and +17 including dev300 evaluations at $(date -u +%FT%TZ)"
