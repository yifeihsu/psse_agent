#!/usr/bin/env bash
#SBATCH --job-name=grB25-A-check
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=h100|h200|rtx6000|b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/yx3882/minimal_gr_b_20261208/audit/screened_A/%x-%j.out
set -euo pipefail
source /scratch/yx3882/minimal_gr_b_20261208/source_A/research/hpc/minimal_gr_b_20261208/screened_a_env.sh
# Use only the first allocated device, even before the driver imports torch.
gpu=${CUDA_VISIBLE_DEVICES:-}
if [[ -z "$gpu" ]]; then
  gpu=$(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
[[ "$gpu" =~ ^([0-9]+|GPU-[a-fA-F0-9-]+)$ ]] || exit 2
export CUDA_VISIBLE_DEVICES="$gpu"
exec 9>"$A_AUDIT/A.lock"
flock -n 9
echo "preflight job=$SLURM_JOB_ID node=$(hostname) visible=$CUDA_VISIBLE_DEVICES $(date -u +%FT%TZ)"
"$PY" "$CELL/screened_a_audit.py" preflight
