#!/usr/bin/env bash
# Submit the float32 check: one job on one card.  Run on torch, after deploy_from_windows.sh.
#
#   bash /scratch/yx3882/float32_check_20261228/source/research/hpc/float32_check_20261228/submit_check.sh
#
# F32_STEPS (4), F32_RUNS and F32_ARM (compact_v1) reach the job through the environment.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
CHECK=/scratch/yx3882/float32_check_20261228
HERE=$CHECK/source/research/hpc/float32_check_20261228
PASS_WORK=/scratch/yx3882/sft_v22_20261228
[[ -s "$HERE/stage_check.sbatch" ]] || { echo "the check's source is not deployed: $HERE" >&2; exit 2; }
[[ -s "$PASS_WORK/out/smoke/rows_${F32_ARM:-compact_v1}/train.jsonl" ]] \
  || { echo "the smoke's rows of ${F32_ARM:-compact_v1} are not there ($PASS_WORK/out/smoke)" >&2; exit 2; }
queued=$(squeue -h -u "${USER:-$(id -un)}" -n f32-check -o %i | tr '\n' ' ')
if [[ -n "${queued// /}" ]]; then echo "f32-check is queued or running already: $queued"; exit 0; fi
mkdir -p "$CHECK/logs" "$CHECK/out"
id=$(sbatch --parsable --export=ALL "$@" "$HERE/stage_check.sbatch")
echo "f32-check job=$id source=$(git -C "$CHECK/source" rev-parse --short HEAD) steps=${F32_STEPS:-4} submitted_at=$(date -u +%FT%TZ)" \
  | tee -a "$CHECK/submitted_jobs.txt"
