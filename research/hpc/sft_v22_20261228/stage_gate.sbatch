#!/usr/bin/env bash
#SBATCH --job-name=v22-gate
#SBATCH --account=torch_pr_627_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_20261228/logs/%x-%j.out
# The gate of one evaluation point of one arm (V22_ARM, EVAL_STEP).  It waits, on one CPU, until a training link has
# copied the adapter of that step (points_<arm>/step_<S>/snapshot.json) and then ends well; the evaluation jobs of the
# point wait for it (afterok), so they start when the adapter is there, with nothing about a queued job changed.
# It ends badly, and the evaluation jobs leave the queue with it, when the pass has failed, or has finished without
# the copy, or has had no link queued or running for some minutes.  The gates of an arm wait for one another
# (afterany), so one of them runs at a time.
# It runs in the short CPU partition, where a job starts within seconds (six hours at most): after
# GATE_REQUEUE_AFTER seconds of one run it puts itself back in the queue and starts again with a new limit.  A job
# may do that here (probe job 28391477 of 2026-12-28: "scontrol requeue" of itself returned 0).
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/sft_v22_20261228
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_20261228/cell.env"
resolve_arm
: "${EVAL_STEP:?EVAL_STEP must be an evaluation point of $ARM}"
[[ "$EVAL_STEP" =~ ^[0-9]+$ ]] || { echo "EVAL_STEP must be a step number, got $EVAL_STEP" >&2; exit 2; }
POINT=$POINTS_DIR/step_$EVAL_STEP
echo "[gate:$ARM:$EVAL_STEP] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
started=$(date +%s)
idle=0
after_receipt=0
while true; do
  if [[ -s "$POINT/snapshot.json" ]]; then
    echo "[gate:$ARM:$EVAL_STEP] the adapter is copied $(date -u +%FT%TZ)"
    echo "v22-gate-$ARM-$EVAL_STEP-complete"
    exit 0
  fi
  if [[ -s "$FAIL_MARKER" ]]; then
    echo "[gate:$ARM:$EVAL_STEP] the pass has failed ($(cat "$FAIL_MARKER")): step $EVAL_STEP is not evaluated" >&2
    exit 1
  fi
  if [[ -s "$RECEIPT" ]]; then
    # The link that wrote the receipt copies every point the pass went by right after it: a few looks for that.
    after_receipt=$(( after_receipt + 1 ))
    if (( after_receipt > GATE_IDLE_CHECKS )); then
      echo "[gate:$ARM:$EVAL_STEP] the pass is done and the adapter of step $EVAL_STEP was not copied" >&2
      exit 1
    fi
  elif listed=$(squeue -h -u "${USER:-$(id -un)}" -n "v22-train-$ARM" -o %i 2>/dev/null); then
    # No receipt, and no link of the arm queued or running: the chain is over (out of links, or cancelled).
    if [[ -z "$listed" ]]; then idle=$(( idle + 1 )); else idle=0; fi
    if (( idle >= GATE_IDLE_CHECKS )); then
      echo "[gate:$ARM:$EVAL_STEP] no link of $ARM is queued or running and the adapter of step $EVAL_STEP is not copied: step $EVAL_STEP is not evaluated by this chain" >&2
      exit 1
    fi
  fi
  if (( $(date +%s) - started > GATE_REQUEUE_AFTER )); then
    # Before the time limit ends this job badly: back into the queue, where it starts again with a new limit.
    echo "[gate:$ARM:$EVAL_STEP] back into the queue for a new time limit $(date -u +%FT%TZ)"
    scontrol requeue "${SLURM_JOB_ID:-0}" || echo "[gate:$ARM:$EVAL_STEP] the requeue was refused; waiting on to the limit" >&2
    started=$(date +%s)
  fi
  sleep "$GATE_POLL_SECONDS"
done
