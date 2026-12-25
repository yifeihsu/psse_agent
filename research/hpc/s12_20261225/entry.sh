#!/usr/bin/env bash
set -euo pipefail
umask 077
X=/scratch/yx3882/s12_20261225
cd "$X"
export SRC="$X/source"
C="$SRC/research/hpc/s12_20261225"
run="${SLURM_JOB_ID:?}-${SLURM_RESTART_COUNT:-0}"
if [[ $2 == train ]];then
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
echo "$1  SHA256SUMS" | sha256sum --quiet -c -
sha256sum --quiet -c SHA256SUMS
test "$(git -C "$SRC" rev-parse HEAD)" = "$(cat COMMIT)"
GIT_OPTIONAL_LOCKS=0 git -C "$SRC" diff --quiet HEAD --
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
TMPDIR=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/s12_$run.XXXXXX")
export TMPDIR TEMP=$TMPDIR TMP=$TMPDIR TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor TRITON_CACHE_DIR=$TMPDIR/triton
echo "$(date -Is) node=$(hostname) job=$run operation=$2 arm_or_wave=$3"
case "$2" in
    prepare)
        exec 9>jobs/prepare.lock
        flock -n 9
        "$PY" -B "$C/prepare.py" "$3"
        for arm in shared8 wide4 repeat8 fresh8; do
            "$PY" -B -m research.minimal_env.rl_train --config "$X/$arm.json" --check >"audit/$arm.driver-check.log"
        done
        "$PY" -B "$C/ready.py"
        "$PY" -B "$C/submit.py" launch "$3"
        ;;
    train)
        case "$3" in shared8|wide4|repeat8|fresh8) ;; *) exit 2 ;; esac
        exec 8>"jobs/$3.lock"
        flock -n 8
        echo "$5  protocol.json" | sha256sum --quiet -c -
        nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.used,utilization.gpu --format=csv,noheader -l 60 >>"logs/gpu-$run.csv" 2>/dev/null &
        mon=$!
        trap 'kill "$mon" 2>/dev/null || true' EXIT
        "$PY" -B "$C/runner.py" run "$3"
        ;;
    verify)
        "$PY" -B "$C/submit.py" verify "$3" "$4" "$5" "$6"
        ;;
    *) exit 2 ;;
esac
date -Is
