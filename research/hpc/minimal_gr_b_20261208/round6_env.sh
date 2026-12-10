#!/usr/bin/env bash
# The old ops/env.sh pins the original whole checkout. Keep it intact.
# round6_audit.py verifies ancestry, unchanged core, config and inputs instead.
set -euo pipefail
umask 077
export WORK=/scratch/yx3882/minimal_gr_b_20261208
export SRC="$WORK/source"
export CELL="$SRC/research/hpc/minimal_gr_b_20261208"
export CFG="$CELL/G-R.json"
export PY=/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python
export PATH=/opt/slurm/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$SRC"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline
export HF_HOME=/scratch/yx3882/.cache/huggingface
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1
export RESEARCH_MAX_INPUT_TOKENS=32768 RESEARCH_MAX_NEW_TOKENS=256
export PSSE_LOCAL_DIAGNOSTIC_BUILD=1 PSSE_EXPERT_VARIANT=baseline_compare
export PSSE_GR_PREFIX_CACHE=0 PSSE_GR_CACHE_FROZEN=0
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
unset PSSE_MULTI_SCAN_RCOND
export ROUND6_AUDIT="$WORK/audit/launch_round6"
cd "$SRC"
test -x "$PY" && test -s "$CFG"
