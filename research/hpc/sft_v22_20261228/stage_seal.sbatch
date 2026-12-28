#!/usr/bin/env bash
#SBATCH --job-name=v22-seal
#SBATCH --account=torch_pr_627_general
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_20261228/logs/%x-%j.out
# The end of an arm's chain of links (V22_ARM): it runs once the last link has ended, however it ended, and succeeds
# only if the pass's receipt is there.  The evaluations of the arm's end wait for this job, not for a link, so they
# start as soon as the pass is done and not after one more wait for two cards.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/sft_v22_20261228
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_20261228/cell.env"
resolve_arm
if [[ -s "$RECEIPT" ]]; then
  echo "[seal:$ARM] the pass is done:"
  cat "$RECEIPT"
  echo "v22-seal-$ARM-complete"
  exit 0
fi
echo "[seal:$ARM] the chain has ended without a receipt ($RECEIPT)" >&2
[[ -s "$FAIL_MARKER" ]] && cat "$FAIL_MARKER" >&2
echo "[seal:$ARM] newest checkpoint: step $(newest_checkpoint_step "$TRAIN_DIR") of $ARM_STOP_STEP" >&2
# The evaluation jobs that wait held for a point this chain did not reach would wait for ever: they leave the queue.
# The next chain of this arm (submit_cell.sh pass) submits them again.
for held in "$POINTS_DIR"/step_*/held_jobs.txt; do
  [[ -s "$held" && ! -e "${held%/*}/released" ]] || continue
  ids=$(tr -s ' \n' '  ' < "$held")
  echo "[seal:$ARM] cancelling the held evaluation jobs of ${held%/*}: $ids" >&2
  # shellcheck disable=SC2086
  scancel $ids 2>/dev/null || true
  rm -f "$held"
done
exit 1
