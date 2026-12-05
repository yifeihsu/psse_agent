#!/usr/bin/env bash
#SBATCH --job-name=mrc
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_rl_20261128/logs/%x-%j.out
# RL in the minimal environment (research/minimal_env/rl_train.py), stage C1 of the workplan of 2026-11-28.  RL_RUN
# names the run, its folder under out and its config:
#
#   control_noforks      stage B's config with the forks off (rl_control_noforks.json).
#   c1_from_sft          from the supervised model: dual clip, the cap on a taught call's probability, the KL term on
#                        supervised rows, the cost of a repeated refused call, no forks of a case no branch can beat
#                        (rl_stage_c1_from_sft.json).
#   c1_from_sft_smoke    two small iterations of it: the first update takes one step (its optimizer is new), the
#                        second four.  Read for what only the model can show.
#   c1_from_stageb       the same from stage B's adapter (rl_stage_c1_from_stageb.json).
#   c1_deterrence        c1_from_stageb with the deterrence rows (rl_stage_c1_deterrence.json).
#   c1_deterrence_smoke  two small iterations of it.
#   c2_accuracy          the accuracy arm (2026-12-02), from the first arm's adapter after 17 optimizer steps: C1's
#                        reward, the deterrence rows, an even draw, and a state beam in the forks, which tries the
#                        runner-up call at every state (rl_stage_c2_accuracy.json).
#   c2_accuracy_smoke    two small iterations of it.
#   c2_from_control      the fork run from the control (drafted 2026-12-05), from the control's adapter after 113
#                        optimizer steps: the accuracy arm's settings with a floor on the return of a branch a fork
#                        row teaches and the beam's rows at earlier states (rl_stage_c2_from_control.json).
#   c2_from_control_smoke
#                        two small iterations of it.
#
# The first three start from the supervised pass's adapter and draw by that adapter's greedy pass over the training
# cases.  The next three start from stage B's adapter, the two after them from the first arm's and the last two from
# the control's: each draws by its starting adapter's own pass, which this cell's stage_train_pass.sbatch makes, and
# takes as its baseline the earlier run's own evaluation of that adapter, which the stage's closing job writes again
# in the form a baseline is read in.  Everything another cell made is read in place.
#
# RL_TARGET is the iteration count at which the job stops.  The job runs whatever phase the run's manifest is at,
# one process per phase, until the manifest reaches the target or the time runs out; a later link or a preemption
# requeue goes on from the manifest.  Rollouts, forks and evaluations keep one file per case and the update
# checkpoints itself, so a restart loses at most the case or the checkpoint interval in flight.
set -euo pipefail
WORK=/scratch/yx3882/minimal_rl_20261128
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_rl_20261128/cell.env"
cell_environment
: "${RL_RUN:?RL_RUN must be control_noforks, c1_from_sft, c1_from_sft_smoke, c1_from_stageb, c1_deterrence, c1_deterrence_smoke, c2_accuracy, c2_accuracy_smoke, c2_from_control or c2_from_control_smoke}"
: "${RL_TARGET:?RL_TARGET must be the iteration count at which the job stops}"
# Two workers share a card from this much memory; a run whose forks decode a beam asks for more (cell.env).
TWO_WORKERS_FROM_MIB=$RL_TWO_WORKERS_FROM_MIB
case "$RL_RUN" in
  control_noforks) CFG=$CELL/rl_control_noforks.json; START=sft ;;
  c1_from_sft|c1_from_sft_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=sft ;;
  c1_from_stageb|c1_deterrence|c1_deterrence_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=stageb ;;
  c2_accuracy|c2_accuracy_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=c1best; TWO_WORKERS_FROM_MIB=$RL_TWO_WORKERS_FROM_MIB_BEAM ;;
  c2_from_control|c2_from_control_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=controlbest; TWO_WORKERS_FROM_MIB=$RL_TWO_WORKERS_FROM_MIB_BEAM ;;
  *) echo "RL_RUN must be control_noforks, c1_from_sft, c1_from_sft_smoke, c1_from_stageb, c1_deterrence, c1_deterrence_smoke, c2_accuracy, c2_accuracy_smoke, c2_from_control or c2_from_control_smoke, got $RL_RUN" >&2; exit 2 ;;
esac
[[ "$RL_TARGET" =~ ^[0-9]+$ && "$RL_TARGET" -ge 1 ]] || { echo "RL_TARGET must be a positive integer, got $RL_TARGET" >&2; exit 2; }
RUN_DIR=$OUT/$RL_RUN
DRIVER=("$PY" -m research.minimal_env.rl_train --config "$CFG")
mkdir -p "$LOGS" "$OUT"
cd "$SRC"
echo "[rl:$RL_RUN] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
echo "[rl:$RL_RUN] source $(git -C "$SRC" rev-parse HEAD) target $RL_TARGET iteration(s) prompt limit $RESEARCH_MAX_INPUT_TOKENS tokens"
[[ -s "$CFG" ]] || { echo "no config $CFG" >&2; exit 2; }
# The supervised adapter: where a run from the supervised model starts, and the KL reference of every run but the
# accuracy arm and the run from the control, which are held to the adapter they start from.
[[ -s "$PASS/training.done" ]] || { echo "no training receipt $PASS/training.done: the supervised pass has not finished" >&2; exit 2; }
[[ -s "$PASS_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $PASS_ADAPTER" >&2; exit 2; }
source_files_agree || exit 2
if [[ "$START" == sft ]]; then
  # What the run draws by: the starting adapter's greedy pass over the cases with a truth-built sequence.
  [[ -s "$TRAIN_PASS/evaluation.json" ]] \
    || { echo "no training pass $TRAIN_PASS/evaluation.json: the supervised model's pass over the training cases is not there" >&2; exit 2; }
elif [[ "$START" == stageb ]]; then
  [[ -s "$STAGE_B_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $STAGE_B_ADAPTER: stage B's iteration is not there" >&2; exit 2; }
  [[ -s "$TRAIN_PASS_STAGE_B/evaluation.json" ]] \
    || { echo "no training pass $TRAIN_PASS_STAGE_B/evaluation.json of stage B's adapter: submit train-pass first and let it finish" >&2; exit 2; }
  # The smoke evaluates its eight development cases itself; a run takes stage B's evaluation of the adapter.
  [[ "$RL_RUN" == *_smoke || -s "$DEV_PASS_STAGE_B/evaluation.json" ]] \
    || { echo "no evaluation $DEV_PASS_STAGE_B/evaluation.json of stage B's adapter: the closing job of train-pass writes it" >&2; exit 2; }
elif [[ "$START" == c1best ]]; then
  # The accuracy arm: the first arm's adapter, that adapter's own pass over the training cases and, but for the
  # smoke, the first arm's evaluation of it as the baseline.
  [[ -s "$C1_BEST_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $C1_BEST_ADAPTER: the first arm's iteration is not there" >&2; exit 2; }
  [[ -s "$TRAIN_PASS_C1_BEST/evaluation.json" ]] \
    || { echo "no training pass $TRAIN_PASS_C1_BEST/evaluation.json of the first arm's adapter: submit train-pass-c1 first and let it finish" >&2; exit 2; }
  [[ "$RL_RUN" == *_smoke || -s "$DEV_PASS_C1_BEST/evaluation.json" ]] \
    || { echo "no evaluation $DEV_PASS_C1_BEST/evaluation.json of the first arm's adapter: the closing job of train-pass-c1 writes it" >&2; exit 2; }
else
  # The run from the control: the control's adapter, that adapter's own pass over the training cases and, but for
  # the smoke, the control's evaluation of it as the baseline.
  [[ -s "$CONTROL_BEST_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $CONTROL_BEST_ADAPTER: the control's iteration is not there" >&2; exit 2; }
  [[ -s "$TRAIN_PASS_CONTROL_BEST/evaluation.json" ]] \
    || { echo "no training pass $TRAIN_PASS_CONTROL_BEST/evaluation.json of the control's adapter: submit train-pass-control first and let it finish" >&2; exit 2; }
  [[ "$RL_RUN" == *_smoke || -s "$DEV_PASS_CONTROL_BEST/evaluation.json" ]] \
    || { echo "no evaluation $DEV_PASS_CONTROL_BEST/evaluation.json of the control's adapter: the closing job of train-pass-control writes it" >&2; exit 2; }
fi

if another_link_running; then
  echo "[rl:$RL_RUN] another link of $SLURM_JOB_NAME is running; leaving it the run directory" >&2
  exit 3
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  >> "$LOGS/gpu-util-rl-$RL_RUN-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
GPU_SAMPLER_PID=$!
cleanup() { kill "$GPU_SAMPLER_PID" 2>/dev/null || true; }
trap cleanup EXIT

status_field() { "${DRIVER[@]}" --status | "$PY" -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"; }
# An update that shows a stop condition leaves a marker beside its report and the run where it is.
stopped_by_integrity() {
  local marker
  marker=$(printf '%s/iteration_%03d/integrity_failure.json' "$RUN_DIR" "$(status_field iteration)")
  [[ -s "$marker" ]] && { echo "[rl:$RL_RUN] stopped: the update of iteration $(status_field iteration) failed an integrity check ($marker)"; cat "$marker"; echo; }
}
if (( $(status_field iteration) >= RL_TARGET )); then
  echo "[rl:$RL_RUN] the run is at iteration $(status_field iteration), the target $RL_TARGET: nothing to do"
  echo "mrc-$RL_RUN-complete"
  exit 0
fi
if stopped_by_integrity; then echo "mrc-$RL_RUN-stopped"; exit 0; fi
# The inputs, before any GPU time: the suites load, the first iteration's cases draw, the adapter is there.
"${DRIVER[@]}" --check

# A rollout or evaluation process leaves the card idle while the numerical tools run on the CPUs; on a large card
# two processes share it, each taking every second case, and the call without a shard then finishes what is left
# and closes the phase.  The update is one process.
if [[ -z "${RL_WORKERS:-}" ]]; then
  gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
  RL_WORKERS=1
  (( ${gpu_mib:-0} >= TWO_WORKERS_FROM_MIB )) && RL_WORKERS=2
fi
echo "[rl:$RL_RUN] $RL_WORKERS worker(s) for the rollout, the forks and the evaluations"
CPUS=${SLURM_CPUS_PER_TASK:-8}
while (( $(status_field iteration) < RL_TARGET )); do
  phase=$(status_field phase)
  echo "[rl:$RL_RUN] iteration $(status_field iteration) phase $phase $(date -u +%FT%TZ)"
  if [[ "$phase" != update && "$RL_WORKERS" -gt 1 ]]; then
    export OMP_NUM_THREADS=$(( CPUS / RL_WORKERS ))
    pids=()
    for (( s = 0; s < RL_WORKERS; s++ )); do
      "${DRIVER[@]}" --phase "$phase" --shard "$s/$RL_WORKERS" >> "$LOGS/$phase-$RL_RUN-${SLURM_JOB_ID:-manual}-shard$s.out" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || { echo "$phase shard failed (pid $pid)" >&2; exit 1; }; done
  fi
  export OMP_NUM_THREADS=$CPUS
  if ! "${DRIVER[@]}" --phase "$phase"; then
    if stopped_by_integrity; then echo "mrc-$RL_RUN-stopped"; exit 0; fi
    echo "$phase failed" >&2
    exit 1
  fi
done
"${DRIVER[@]}" --status
echo "[rl:$RL_RUN] target of $RL_TARGET iteration(s) reached $(date -u +%FT%TZ)"
echo "mrc-$RL_RUN-complete"
