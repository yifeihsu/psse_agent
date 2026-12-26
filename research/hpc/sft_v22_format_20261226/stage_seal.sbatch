#!/usr/bin/env bash
#SBATCH --job-name=fmt22-seal
#SBATCH --account=torch_pr_627_general
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/sft_v22_format_20261226/logs/%x-%j.out
# The end of an arm's chain of pilot links (FMT_ARM): it runs once the last link has ended, however it ended, and
# succeeds only if the pilot's receipt is there.  The evaluations wait for this job, not for a link, so they start as
# soon as the pilot is done and not after one more wait for two cards.
set -euo pipefail
WORK=/scratch/yx3882/sft_v22_format_20261226
# shellcheck source=cell.env
source "$WORK/source/research/hpc/sft_v22_format_20261226/cell.env"
resolve_arm
RECEIPT=$OUT/pilot_$ARM/pilot.done
if [[ -s "$RECEIPT" ]]; then
  echo "[seal:$ARM] the pilot is done:"
  cat "$RECEIPT"
  echo "fmt22-seal-$ARM-complete"
  exit 0
fi
echo "[seal:$ARM] the chain has ended without a receipt ($RECEIPT)" >&2
[[ -s "$OUT/pilot_$ARM/pilot.failed" ]] && cat "$OUT/pilot_$ARM/pilot.failed" >&2
exit 1
