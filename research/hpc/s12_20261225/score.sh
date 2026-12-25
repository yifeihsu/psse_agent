#!/usr/bin/env bash
set -euo pipefail
umask 077
X=/scratch/yx3882/s12_20261225
cd "$X"
export SRC=/scratch/yx3882/r1_ab_20261220/source
test "$(git -C "$SRC" rev-parse HEAD)" = 6ab32c53dcf2b2813749ddddea53452fa76c013c
GIT_OPTIONAL_LOCKS=0 git -C "$SRC" diff --quiet HEAD -- psse_env research/minimal_env research/hpc/r1_ab_20261220
echo "$1  SCORE.SHA256" |sha256sum --quiet -c -
sha256sum --quiet -c SCORE.SHA256
sha256sum --quiet -c DRAW.SHA256
run="${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
export PYTHONPATH="$X/generator:$SRC" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME=/scratch/yx3882/.cache/huggingface
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PSSE_LOCAL_DIAGNOSTIC_BUILD=1 PSSE_EXPERT_VARIANT=baseline_compare
unset PSSE_MULTI_SCAN_RCOND GR_MAX_WORKERS_PER_GPU
export RESEARCH_MAX_INPUT_TOKENS=32768 RESEARCH_MAX_NEW_TOKENS=256 PSSE_GR_PREFIX_CACHE=0 PSSE_GR_CACHE_FROZEN=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PY=/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python
export PATH="$(dirname "$PY"):$PATH"
TMPDIR=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/s12score_$run.XXXXXX")
export TMPDIR TEMP=$TMPDIR TMP=$TMPDIR TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor TRITON_CACHE_DIR=$TMPDIR/triton
echo "$(date -Is) host=$(hostname) task=$2 wave=$3 job=$run"
if [[ "$2" == score ]];then
    host=$(hostname -s)
    node=${SLURMD_NODENAME:-$host}
    for n in "${node%%.*}" "$host"; do
        [[ "$n" =~ ^[A-Za-z0-9-]+$ ]]
        if [[ "$n" == gb007 || -f "denied/$n" ]];then
            printf '%s\n' "$n" > "audit/$run.rejected"
            exit 88
        fi
    done
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]];then
        export GR_ALLOCATED_DEVICES="$CUDA_VISIBLE_DEVICES" CUDA_VISIBLE_DEVICES=''
    fi
    exec 8>"jobs/score-$3-$SLURM_ARRAY_TASK_ID.lock"
    flock -n 8
    nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.used,utilization.gpu --format=csv,noheader -l 60 >>"logs/gpu-$run.csv" 2>/dev/null &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true' EXIT
    "$PY" -B generator/scoring_pass.py "$2" "$3" "$SLURM_ARRAY_TASK_ID" "$4"
else
    export CUDA_VISIBLE_DEVICES=''
    "$PY" -B generator/scoring_pass.py "$2" "$3" "$4"
fi
date -Is
