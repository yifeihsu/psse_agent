#!/usr/bin/env bash
#SBATCH --job-name=ksw-switch
#SBATCH --account=torch_pr_627_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/kernel_switch_20261229/logs/%x-%j.out
# The change of the attention kernel of the SFT-v2.2 passes, from stock to the windowed kernel: one line in one file.
#
# A training link of that cell reads out/pass_kernel.txt when it starts and trains with the kernel it names; the
# file is the same for both arms.  This job rewrites it once the control arm has ended (submit_switch.sh makes it
# wait, afterok, for the control's seal job), so the control is stock from its first step to its last and the main
# arm takes the windowed kernel at its next link start.  A link that is running is not touched: it read the file
# when it started.
# It changes nothing unless the rehearsal of such a change passed (this cell's out/rehearsal.ok), the control has its
# receipt, the main arm's chain has not failed, and the file names stock.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
SWITCH=/scratch/yx3882/kernel_switch_20261229
PASS_WORK=/scratch/yx3882/sft_v22_20261228
HERE=$SWITCH/source/research/hpc/kernel_switch_20261229
# shellcheck source=set_pass_kernel.sh
source "$HERE/set_pass_kernel.sh"
TO=${KSW_TO:-sdpa_windowed}
CONTROL=${KSW_CONTROL_ARM:-classic}
MAIN=${KSW_MAIN_ARM:-compact_v1}
FILE=$PASS_WORK/out/pass_kernel.txt
RECORD=$PASS_WORK/out/kernel_changes.txt
echo "[switch] job ${SLURM_JOB_ID:-manual} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ): $FILE to $TO"
refuse() { echo "[switch] $1: the kernel file is left as it is" >&2; exit 2; }
[[ -s "$SWITCH/out/rehearsal.ok" ]] || refuse "the rehearsal has no good record ($SWITCH/out/rehearsal.ok)"
[[ -s "$PASS_WORK/out/pass_$CONTROL/pass.done" ]] || refuse "the control arm ($CONTROL) has no receipt yet: a link of it would start with the other kernel"
[[ ! -e "$PASS_WORK/out/pass_$MAIN/pass.failed" ]] || refuse "the main arm's chain has failed ($PASS_WORK/out/pass_$MAIN/pass.failed)"
[[ -s "$FILE" ]] || refuse "$FILE is not there or is empty"
now=$(cat "$FILE")
if [[ "$now" == "$TO" ]]; then
  echo "[switch] $FILE names $TO already: nothing to do"
  echo "ksw-switch-complete"
  exit 0
fi
[[ "$now" == stock ]] || refuse "$FILE names '$now', not stock"
set_pass_kernel "$FILE" "$TO"
newest=$(ls -d "$PASS_WORK/out/pass_$MAIN/training"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | grep -E '^[0-9]+$' | sort -n | tail -n 1 || true)
echo "$(date -u +%FT%TZ) $now -> $TO, job ${SLURM_JOB_ID:-manual}: the control ($CONTROL) has its receipt; the main arm ($MAIN) had checkpoint ${newest:-none} as its newest and takes $TO at its next link start" \
  | tee -a "$RECORD"
echo "[switch] the links running now (they read the file when they started):"
squeue -h -u "${USER:-$(id -un)}" -n "v22-train-$MAIN" -t RUNNING -o "%i %j %M %N" 2>/dev/null || true
echo "ksw-switch-complete"
