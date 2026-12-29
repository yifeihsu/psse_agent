#!/usr/bin/env bash
# Queue the change of the passes' kernel behind the end of the control arm.  Run on torch, after the rehearsal passed.
#
#   bash /scratch/yx3882/kernel_switch_20261229/source/research/hpc/kernel_switch_20261229/submit_switch.sh
#
# The switch job (stage_switch.sbatch, one CPU, minutes) waits, afterok, for the control arm's seal job, which runs
# when the control's chain of links has ended and succeeds only if the control has its receipt.  If the seal fails
# the switch job leaves the queue and the kernel file stays as it is.  Nothing about a queued job is changed.
# KSW_NOW=1 submits it without a job to wait for, for a control that has ended already (the job checks the receipt).
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
SWITCH=/scratch/yx3882/kernel_switch_20261229
HERE=$SWITCH/source/research/hpc/kernel_switch_20261229
PASS_WORK=/scratch/yx3882/sft_v22_20261228
CONTROL=${KSW_CONTROL_ARM:-classic}
me=${USER:-$(id -un)}
[[ -s "$HERE/stage_switch.sbatch" ]] || { echo "the cell's source is not deployed: $HERE" >&2; exit 2; }
[[ -s "$SWITCH/out/rehearsal.ok" ]] || { echo "the rehearsal has no good record ($SWITCH/out/rehearsal.ok): nothing is queued" >&2; exit 2; }
[[ "$(cat "$PASS_WORK/out/pass_kernel.txt" 2>/dev/null)" == stock ]] \
  || { echo "$PASS_WORK/out/pass_kernel.txt does not name stock: nothing is queued" >&2; exit 2; }
queued=$(squeue -h -u "$me" -n ksw-switch -o %i | tr '\n' ' ')
if [[ -n "${queued// /}" ]]; then echo "ksw-switch is queued or running already: $queued"; exit 0; fi
wait_args=()
waits_for=nothing
if [[ "${KSW_NOW:-0}" != "1" ]]; then
  seal=$(squeue -h -u "$me" -n "v22-seal-$CONTROL" -o %i | tr '\n' ' ')
  read -r -a seals <<<"$seal"
  (( ${#seals[@]} == 1 )) || { echo "expected one v22-seal-$CONTROL job in the queue, found: '${seal% }' (KSW_NOW=1 submits without one)" >&2; exit 2; }
  wait_args=(--dependency="afterok:${seals[0]}" --kill-on-invalid-dep=yes)
  waits_for="afterok:${seals[0]}"
fi
mkdir -p "$SWITCH/logs"
id=$(sbatch --parsable --export=ALL --job-name=ksw-switch "${wait_args[@]}" "$@" "$HERE/stage_switch.sbatch")
echo "ksw-switch job=$id waits_for=$waits_for source=$(git -C "$SWITCH/source" rev-parse --short HEAD) submitted_at=$(date -u +%FT%TZ)" \
  | tee -a "$SWITCH/submitted_jobs.txt"
