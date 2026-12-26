#!/usr/bin/env bash
#SBATCH --account=torch_pr_627_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
# One stage of the full-spectrum allocation arm (research/hpc/v2_alloc_20261226; README.md beside this file).
#
#   stage.sh check NAME ADAPTER [BASELINE_FROM]   no card: the receipts, the code's tests, the pin, the driver's check
#   stage.sh smoke ARM                            one card: one round in small (forks at a case's first state only),
#                                                 cut off when its time is over
#   stage.sh run ARM ROUNDS                       one card: the run from where its manifest stands, up to ROUNDS rounds
#   stage.sh old300 ARM LABEL                     one card: one adapter of the run on the 300 first-contract cases
#
# Every stage goes on from the files the earlier ones wrote: a sampled episode, a fork branch, a block of update
# rows and an evaluated case are each kept as they finish, so a preempted or timed-out job loses minutes.
# The run's folder is $V2AL_HOME.  Outside it the stages only read: the model cache, the development suite and
# the first-contract cases named below.
set -euo pipefail
umask 077
export V2AL_HOME=${V2AL_HOME:-/scratch/yx3882/v2_alloc_20261226}
cd "$V2AL_HOME"
SRC=${V2AL_SOURCE:-$V2AL_HOME/source}
CODE=$SRC/research/hpc/v2_alloc_20261226
# The tests put stand-ins in these two; a job uses the deployed driver and the jobs' interpreter.
ARM_PY=${V2AL_ARM_PY:-$CODE/arm.py}
export PY=${V2AL_PY:-/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python}
OLD300=${V2AL_OLD300:-/scratch/yx3882/compound_rl_20261107/data/suites/ieee14_dev300.json}
export PATH="$(dirname "$PY"):$PATH" PYTHONPATH="$SRC" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
# The model cache is named here and never taken from the job's environment: sbatch hands a job the variables
# of the shell that submitted it, and the login shell has an HF_HOME of its own, which holds no model.
export HF_HOME=${V2AL_HF_HOME:-/scratch/yx3882/.cache/huggingface}
unset HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline PSSE_LOCAL_DIAGNOSTIC_BUILD=1 PSSE_EXPERT_VARIANT=baseline_compare
export RESEARCH_MAX_INPUT_TOKENS=32768 RESEARCH_MAX_NEW_TOKENS=256 PYTORCH_ALLOC_CONF=expandable_segments:True
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# One process a model here, so the position tables are never the second rank's; the seed is set all the same.
export PYTHONHASHSEED=0
unset PSSE_MULTI_SCAN_RCOND
run=${SLURM_JOB_ID:-local}-${SLURM_RESTART_COUNT:-0}
TMPDIR=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/v2al_$run.XXXXXX")
export TMPDIR TMP=$TMPDIR TEMP=$TMPDIR TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
mkdir -p audit jobs logs out
stage=${1:?stage}
shift
echo "$(date -Is) host=$(hostname) job=$run stage=$stage $*"

# The deployed code and data are the ones the receipts name.
receipts() {
    [[ "$(git -C "$SRC" rev-parse HEAD)" == "$(cat audit/COMMIT)" ]] || { echo "the source is not at the deployed commit"; exit 21; }
    GIT_OPTIONAL_LOCKS=0 git -C "$SRC" diff --quiet HEAD -- || { echo "the source has local changes"; exit 21; }
    (cd data && sha256sum --quiet -c SHA256SUMS) || { echo "the roster is not the deployed one"; exit 21; }
}
arm() { "$PY" -B "$ARM_PY" --home "$V2AL_HOME" "$@"; }

# One visible card.  A sampling or evaluating process holds about 36 GB under the second contract, so a card
# takes one below 90 GB and one per 40 GB above, four at most; the update is one process on any of them.
gpu_setup() {
    [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo "one card is needed"; exit 31; }
    local mem
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
    ((mem >= 75000)) || { echo "the card has $mem MiB: 75,000 are needed"; exit 32; }
    workers=1
    if ((mem >= 90000)); then workers=$((mem / 40000)); fi
    ((workers <= 4)) || workers=4
    echo "device=$CUDA_VISIBLE_DEVICES workers=$workers min_mib=$mem"
    nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.used,utilization.gpu --format=csv,noheader -l 60 >>"logs/gpu-$run.csv" 2>/dev/null &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
}

# The shards of a sharded phase on this card: one process a worker.  Then the caller closes the phase unsharded.
parallel() {
    local name=$1 operation=$2 k pid sub status=0
    shift 2
    local -a pids=()
    for ((k = 0; k < workers; k++)); do
        sub=$(mktemp -d "$TMPDIR/worker.XXXXXX")
        TMPDIR="$sub" TMP="$sub" TEMP="$sub" "$PY" -B "$ARM_PY" --home "$V2AL_HOME" phase "$name" "$operation" \
            --shard "$k/$workers" "$@" >>"logs/$name-$operation-$run-$k.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if ((status)); then tail -n 14 logs/"$name-$operation-$run"-*.log; return 1; fi
}

# One phase of the run, whole: its shards where it has them, then the call that closes it.
one_phase() {
    local name=$1 operation=$2
    shift 2
    case "$operation" in
      baseline|rollout|evaluate)
        parallel "$name" "$operation" "$@"
        arm phase "$name" "$operation" "$@";;
      update)
        OMP_NUM_THREADS=8 arm phase "$name" update "$@";;
      *) echo "unexpected phase: $operation"; return 5;;
    esac
}

# The run, phase after phase, until ROUNDS rounds are done (the manifest then stands at "ROUNDS rollout").
drive() {
    local name=$1 rounds=$2 state it operation
    shift 2
    while true; do
        state=$(arm status "$name" "$@")
        read -r it operation <<<"$state"
        echo "$(date -Is) $name is at $state"
        if ((it >= rounds)); then
            [[ "$operation" == rollout ]] || { echo "round $it is past the $rounds asked for"; return 5; }
            return 0
        fi
        one_phase "$name" "$operation" "$@"
        [[ "$(arm status "$name" "$@")" != "$state" ]] || { echo "the phase did not advance: $state"; return 6; }
    done
}

case "$stage" in
 check)
    # No card.  The receipts, the changed code under the jobs' interpreter, its tests, then the pin and the
    # driver's own check of every arm (it loads both suites and draws the first round) with the look-up of
    # the base model's files in the cache this environment names, which is the one a card job reads.
    export CUDA_VISIBLE_DEVICES=''
    name=${1:?a name for the starting adapter}
    adapter=${2:?the starting adapter folder}
    baseline_from=${3:-}
    receipts
    "$PY" -m py_compile "$CODE"/*.py "$SRC"/psse_env/rl/allocation.py "$SRC"/psse_env/rl/gradient_log.py \
        "$SRC"/psse_env/rl/update.py "$SRC"/psse_env/minimal/forks.py "$SRC"/research/minimal_env/allocation_training.py \
        "$SRC"/research/minimal_env/rl_train.py
    (cd "$SRC" && "$PY" -m unittest psse_env.rl.test_allocation psse_env.rl.test_gradient_log \
        research.minimal_env.test_allocation_training research.hpc.v2_alloc_20261226.test_arm)
    if [[ -n "$baseline_from" ]]; then
        arm pin --adapter "$adapter" --name "$name" --baseline-from "$baseline_from"
    else
        arm pin --adapter "$adapter" --name "$name"
    fi
    # The anchor and the six configs by name: a smoke leaves read-outs beside them that are not pinned.
    sha256sum out/anchor.json out/{forks,looks,plain}.json out/smoke_{forks,looks,plain}.json >audit/pinned.sha256
    for one in forks looks plain; do arm check "$one" >"audit/check-$one.json"; done
    # Every smoke's config too: a smoke of an arm with forks holds a setting its arm does not (the bound on the
    # forked states), and a config the driver refuses should be found here and not by a card job.
    for one in forks looks plain; do arm check "$one" --smoke >"audit/check-smoke-$one.json"; done
    echo "pinned: $(cat out/anchor.json | head -c 400)"
    ;;
 smoke)
    # One card, a round of the arm's smoke config, phase after phase, cut off when the time is over.  What it
    # is for: the first sampled episodes, fork branches, update rows and evaluated cases on the real model, and
    # what each costs.  A cut is not a failure: the read-outs below say how far it came.
    # The time one start has, ten minutes under the job's limit (submit.sh): 95 minutes without forks, 170 with
    # them.  By the costs measured 2026-12-26 a round in small without forks is about 65 minutes on a card with
    # two workers (44 were measured on one with four), and the forks of four cases at their first state add at
    # most 35 (README, section 6).
    name=${1:?arm}
    receipts
    sha256sum --quiet -c audit/pinned.sha256
    gpu_setup
    box=5700
    [[ "$name" == plain ]] || box=10200
    box=${V2AL_SMOKE_SECONDS:-$box}
    echo "$(date -Is) smoke $name has $box s a start"
    deadline=$((SECONDS + box))
    while true; do
        state=$(arm status "$name" --smoke)
        read -r it operation <<<"$state"
        echo "$(date -Is) smoke $name is at $state"
        ((it < 1)) || break
        left=$((deadline - SECONDS))
        ((left > 180)) || { echo "the smoke's time is over at $state"; break; }
        status=0
        # 124: the time was over inside the phase, which is what the cut is for.  Anything else is a failure.
        # timeout runs the phase in a process group of its own and ends the whole group, the workers included.
        ( export -f one_phase parallel arm; export ARM_PY run workers
          timeout "$left" bash -c 'set -euo pipefail; one_phase "$@"' _ "$name" "$operation" --smoke ) || status=$?
        if ((status == 124)); then echo "the smoke's time was over inside $state"; break; fi
        ((status == 0)) || exit 1
    done
    arm report "$name" --smoke | tee "out/smoke_$name.report.jsonl"
    arm branches "$name" 0 --smoke | tee "out/smoke_$name.branches.json"
    ;;
 run)
    name=${1:?arm}
    rounds=${2:?rounds}
    exec 8>"jobs/$name.lock"
    flock -n 8 || { echo "another job is running the $name arm"; exit 3; }
    receipts
    sha256sum --quiet -c audit/pinned.sha256
    gpu_setup
    drive "$name" "$rounds"
    arm report "$name" | tail -n 3
    ;;
 old300)
    # One adapter of the run on the 300 first-contract cases, under the second contract: the old skill's reading.
    name=${1:?arm}
    label=${2:?baseline or iteration_NNN}
    receipts
    sha256sum --quiet -c audit/pinned.sha256
    gpu_setup
    adapter=$(arm adapter "$name" "$label")
    out="out/$name/old300/$label"
    mkdir -p "$out"
    evaluate() { "$PY" -B -m research.minimal_env.evaluate --suite "$OLD300" --adapter "$adapter" --output-dir "$out" \
        --contract minimal_env_v2 --reference "$SRC/research/hpc/minimal_v2_sft_20261207/dev300_reference.json" "$@"; }
    if [[ ! -s "$out/evaluation.json" ]]; then
        status=0
        pids=()
        for ((k = 0; k < workers; k++)); do
            sub=$(mktemp -d "$TMPDIR/worker.XXXXXX")
            TMPDIR="$sub" TMP="$sub" TEMP="$sub" evaluate --shard "$k/$workers" >>"logs/$name-old300-$label-$run-$k.log" 2>&1 &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        ((status == 0)) || { tail -n 14 logs/"$name-old300-$label-$run"-*.log; exit 1; }
        evaluate
    fi
    "$PY" -c 'import json,sys; s=json.load(open(sys.argv[1]))["summary"]; print(json.dumps({"totals": s.get("totals"), "by_reference": s.get("by_reference")}))' "$out/evaluation.json"
    ;;
 *) echo "usage: stage.sh check|smoke|run|old300 ..." >&2; exit 7;;
esac
date -Is
