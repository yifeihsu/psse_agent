#!/usr/bin/env bash
# The only Slurm step using the original, unchanged simulator checkout.
set -euo pipefail
umask 077
X=/scratch/yx3882/s12_20261225
cd "$X"
export SRC=/scratch/yx3882/r1_ab_20261220/source
test "$(git -C "$SRC" rev-parse HEAD)" = 6ab32c53dcf2b2813749ddddea53452fa76c013c
GIT_OPTIONAL_LOCKS=0 git -C "$SRC" diff --quiet HEAD -- psse_env research/compound_errors
echo "$1  DRAW.SHA256" | sha256sum -c --quiet -
sha256sum --quiet -c DRAW.SHA256
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$X/generator:$SRC" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PSSE_LOCAL_DIAGNOSTIC_BUILD=1 PSSE_EXPERT_VARIANT=baseline_compare
unset PSSE_MULTI_SCAN_RCOND
export PY=/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python
export PATH="$(dirname "$PY"):$PATH"
TMPDIR=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/s12draw_${SLURM_JOB_ID}.XXXXXX")
export TMPDIR TEMP=$TMPDIR TMP=$TMPDIR
echo "$(date -Is) host=$(hostname) task=$2 wave=$3"
"$PY" -B -c "import design;design.pin_model()"
case "$2" in
    generate) "$PY" -B generator/fresh.py generate "$3" "${SLURM_ARRAY_TASK_ID}" "$4" ;;
    seal) "$PY" -B generator/fresh.py seal "$3" ;;
    *) exit 2 ;;
esac
date -Is
