#!/usr/bin/env bash
set -euo pipefail
umask 077
X=/scratch/yx3882/r1_ab_20261220
cd "$X"
id=${SLURM_JOB_ID:?}
run="$id-${SLURM_RESTART_COUNT:-0}"
if [[ $1 == pair ]]; then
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
    printf '%s\n' "$node" > "audit/$run.started"
else
    export CUDA_VISIBLE_DEVICES=''
fi
echo "$2  SHA256SUMS" | sha256sum --quiet -c -
sha256sum --quiet -c SHA256SUMS
export SRC="$X/source"
C="$SRC/research/hpc/r1_ab_20261220"
test "$(git -C "$SRC" rev-parse HEAD)" = "$(cat COMMIT)"
git -C "$SRC" diff --quiet HEAD --
export PYTHONPATH="$SRC:$C" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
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
export TMPDIR=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/r1_$run.XXXXXX")
export TEMP=$TMPDIR TMP=$TMPDIR TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor TRITON_CACHE_DIR=$TMPDIR/triton
echo "$(date -Is) node=$(hostname) job=$run operation=$1"
case "$1" in
    prepare)
        "$PY" -B -m unittest test_anchor test_fault test_launch -v
        "$PY" -B "$C/experiment.py" prepare
        "$PY" -B "$C/experiment.py" validate
        for arm in R1-A R1-B; do
            "$PY" -B -m research.minimal_env.rl_train --config "$X/$arm.json" --check >"audit/$arm.driver-check.log"
        done
        sha256sum protocol.json >audit/prepare.sha256
        ;;
    pair)
        exec 8>jobs/train.lock
        flock -n 8
        echo "$4  protocol.json" | sha256sum --quiet -c -
        nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.used,utilization.gpu --format=csv,noheader -l 60 >>"logs/gpu-$run.csv" 2>/dev/null &
        mon=$!
        trap 'kill "$mon" 2>/dev/null || true' EXIT
        "$PY" -B "$C/run_pair.py"
        ;;
    watch)
        "$PY" -B "$C/submit.py" watch "$3" "$4" "$5"
        ;;
    *) exit 2 ;;
esac
date -Is
