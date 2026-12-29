#!/usr/bin/env bash
# Submit the rehearsal of a kernel change at a resume: one job on one card.  Run on torch, after deploy_from_windows.sh.
#
#   bash /scratch/yx3882/kernel_switch_20261229/source/research/hpc/kernel_switch_20261229/submit_rehearsal.sh
#
# KSW_HALF (4), KSW_STEPS (8) and KSW_ARM (compact_v1) reach the job through the environment.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
SWITCH=/scratch/yx3882/kernel_switch_20261229
HERE=$SWITCH/source/research/hpc/kernel_switch_20261229
PASS_WORK=/scratch/yx3882/sft_v22_20261228
[[ -s "$HERE/stage_rehearsal.sbatch" ]] || { echo "the cell's source is not deployed: $HERE" >&2; exit 2; }
[[ -s "$PASS_WORK/out/smoke/rows_${KSW_ARM:-compact_v1}/train.jsonl" ]] \
  || { echo "the smoke's rows of ${KSW_ARM:-compact_v1} are not there ($PASS_WORK/out/smoke)" >&2; exit 2; }
queued=$(squeue -h -u "${USER:-$(id -un)}" -n ksw-rehearsal -o %i | tr '\n' ' ')
if [[ -n "${queued// /}" ]]; then echo "ksw-rehearsal is queued or running already: $queued"; exit 0; fi
mkdir -p "$SWITCH/logs" "$SWITCH/out"
id=$(sbatch --parsable --export=ALL --job-name=ksw-rehearsal "$@" "$HERE/stage_rehearsal.sbatch")
echo "ksw-rehearsal job=$id source=$(git -C "$SWITCH/source" rev-parse --short HEAD) half=${KSW_HALF:-4} steps=${KSW_STEPS:-8} submitted_at=$(date -u +%FT%TZ)" \
  | tee -a "$SWITCH/submitted_jobs.txt"
