#!/usr/bin/env bash
#SBATCH --account=torch_pr_627_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
# One stage of the GF arm (research/hpc/v2_fork_20261218): G0 of the V2 probe with one-step forks.
# The arm's folder is $GF.  The probe's folder $V is read only: its runtime, its code, its data, its frozen adapter
# and G0's first-round samples are read in place, each behind the hash receipt the probe sealed for it.
set -euo pipefail
umask 077
export GF=/scratch/yx3882/v2_fork_20261218
# The probe's own environment file: the interpreter, the offline model cache, the prompt limits, a node-local
# TMPDIR, gpu_setup, and its checks of the probe's code and of the frozen adapter.  It changes directory to $V.
source /scratch/yx3882/v2_probe_20261214/code/env.sh
sha256sum --quiet -c audit/ready.sha256
export PYTHONPATH="$GF/code:$V/code:$V/source"
cd "$GF"
sha256sum --quiet -c audit/parent.sha256
sha256sum --quiet -c audit/code.sha256
stage=$1
part=${SLURM_ARRAY_TASK_ID:-0}
blocks=${SLURM_ARRAY_TASK_COUNT:-1}
exec 8>"jobs/$stage-$part.lock"
flock -n 8 || exit 3
# The sealed plan from the preflight on; G0's first-round samples, as copied, from the share on.
case "$stage" in
 check) ;;
 share) sha256sum --quiet -c audit/preflight.sha256;;
 *) sha256sum --quiet -c audit/preflight.sha256; sha256sum --quiet -c audit/shared.sha256;;
esac
run() { "$PY" code/gf_train.py "$@"; }
# The shards of a phase this card takes: one process per worker (gpu_setup counts them from the card's memory).
# In an array of $blocks tasks, task $part takes the cases at positions $part modulo $blocks, whatever cards the
# other tasks got, so the tasks' shards cover the round once.
parallel() {
    local phase=$1 it=$2 k sub pid status=0
    local -a pids=()
    for ((k=0;k<workers;k++)); do
        sub=$(mktemp -d "$TMPDIR/worker.XXXXXX")
        TMPDIR="$sub" OMP_NUM_THREADS=$((16/workers)) "$PY" code/gf_train.py "$phase" --iteration "$it" \
            --shard "$((part+blocks*k))/$((workers*blocks))" >>"logs/$phase-$it-$SLURM_JOB_ID-$part-$k.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if ((status)); then tail -n 14 logs/"$phase-$it-$SLURM_JOB_ID-$part"-*.log; exit 1; fi
}
case "$stage" in
 check)
    # No card: the runtime's receipt, the arm's tests (the two-round dry run on the probe's 64 + 128 cases
    # included), then the plan, which is refused unless it is G0's with the declared differences.
    export CUDA_VISIBLE_DEVICES=''
    (cd "$V" && sha256sum --quiet -c audit/runtime.sha256)
    V2_PROBE_DATA="$V/data" "$PY" -m unittest -v test_gf
    run prepare
    sha256sum rl/GF/v2_plan.json >audit/preflight.sha256
    ;;
 share)
    # No card: G0's 32 first-round group files, copied and checked against the digests G0 sealed.
    export CUDA_VISIBLE_DEVICES=''
    # The probe's receipt of the first round G0 and G1 share: G0's line of it.
    (cd "$V" && grep ' rl/G0/iteration_000/groups.json$' audit/paired.sha256 | sha256sum --quiet -c -)
    run share
    sha256sum rl/GF/shared.json rl/GF/iteration_000/trajectories/groups/*.jsonl >audit/shared.sha256
    ;;
 smoke)
    # One card, one process, at most an hour: the forks of single cases of the first round by the arm's own path,
    # one case after the other (the forks of a case the adapter already repairs in few calls are skipped), cut
    # off when the hour is over.  It measures what a branch costs on the real model.  Every branch finished here
    # is kept: the first round's shards go on from it.
    gpu_setup
    [[ "$(run status)" == "0 rollout" ]] || { echo "the run is past the first rollout"; exit 5; }
    deadline=$((SECONDS + ${SMOKE_SECONDS:-3600}))
    for k in 0 1 2 3 4 5 6 7; do
        left=$((deadline - SECONDS))
        ((left > 120)) || break
        status=0
        timeout "$left" "$PY" code/gf_train.py rollout --iteration 0 --shard "$k/32" >>"logs/smoke-$SLURM_JOB_ID.log" 2>&1 || status=$?
        # 124: the hour was over in the middle of a case, which is what the cut is for.  Anything else is a failure.
        if ((status != 0 && status != 124)); then tail -n 30 "logs/smoke-$SLURM_JOB_ID.log"; exit 1; fi
    done
    run forks --iteration 0 >out/smoke_forks.json
    cat out/smoke_forks.json
    grep -q '"branches_measured": [1-9]' out/smoke_forks.json || { echo "no branch was measured"; exit 1; }
    ;;
 fork0|roll1)
    # Cards in an array: the first round's forks (its samples are G0's), or the second round's samples and forks.
    # The stage is submitted as links, one after the other: a link that runs out of time or is preempted leaves
    # its finished cases and branches, and the next one goes on; a link with nothing left loads no model.
    gpu_setup
    it=0; [[ "$stage" == roll1 ]] && it=1
    state=$(run status)
    echo "$(date -Is) GF $stage $state"
    if [[ "$state" != "$it rollout" ]]; then
        read -r at _phase <<<"$state"
        if ((at > it)) || [[ "$state" == "$it update" || "$state" == "$it evaluate" ]]; then exit 0; fi
        echo "the run is at $state, before round $it's rollout"; exit 5
    fi
    parallel rollout "$it"
    ;;
 first|last)
    # One card.  first: close the first rollout, the first update (one optimizer step), the closure of the
    # evaluation the driver skips.  last: close the second rollout, the second update (eight steps), the evaluation.
    gpu_setup
    for ((loop=0;loop<6;loop++)); do
        state=$(run status)
        read -r it phase <<<"$state"
        echo "$(date -Is) GF $stage $state"
        case "$stage $state" in
          'first 1 rollout'|'last 2 rollout') date -Is; exit 0;;
          # Every shard has finished: the closing call samples and forks nothing, and refuses to if a file is missing.
          'first 0 rollout'|'last 1 rollout') run rollout --iteration "$it";;
          'first 0 update'|'last 1 update') OMP_NUM_THREADS=12 run update --iteration "$it";;
          'first 0 evaluate') run evaluate --iteration 0;;
          'last 1 evaluate') parallel evaluate 1; run evaluate --iteration 1;;
          *) echo "unexpected phase for $stage: $state"; exit 5;;
        esac
    done
    exit 6
    ;;
 compare)
    # No card: the forks read with the truth (offline), and the 128 development cases beside the probe's arms.
    export CUDA_VISIBLE_DEVICES=''
    "$PY" code/gf_eval.py audit >out/fork_audit.txt
    "$PY" code/gf_eval.py compare --reference code/dev_reference.json
    ;;
 *) exit 7;;
esac
date -Is
