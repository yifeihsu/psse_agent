#!/usr/bin/env bash
#SBATCH --job-name=mrc-train-pass
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_rl_20261128/logs/%x-%j.out
# What the runs that start from an adapter of an earlier run read, made once for that adapter: the adapter, greedy,
# on the training cases a truth-built sequence repairs (research/minimal_env/evaluate.py with --cases), which is
# what those runs draw by; and the earlier run's own evaluation of the adapter on the development cases, written
# again in the form a run's baseline is read in (research/minimal_env/adopt_evaluation.py: the episodes are copied
# and nothing is evaluated a second time).
#
#   PASS_OF=stageb       stage B's adapter, for c1_from_stageb and c1_deterrence (the default).
#   PASS_OF=c1best       the first arm's adapter after 17 optimizer steps, for c2_accuracy.
#   PASS_OF=controlbest  the control's adapter after 113 optimizer steps, for c2_from_control.
#   PASS_PART=I/N        this job's part of the training cases, I from 0 to N-1.  The cases are dealt to 2N shards
#                        and a part is two of them: on a large card both run at once, on a smaller one the second
#                        follows the first.
#   PASS_PART=close      write the development evaluation, run whatever training case is still missing and write
#                        the pass's evaluation.json.  Submitted to follow every part.
#
# One file per case, so a preempted job loses the case it was on and a later start skips what is there.  Nothing
# here is a run of the RL driver; the earlier run's folders are read in place and everything is written under this
# cell's out, each adapter's pass in a folder of its own.
set -euo pipefail
WORK=/scratch/yx3882/minimal_rl_20261128
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_rl_20261128/cell.env"
cell_environment
: "${PASS_PART:?PASS_PART must be I/N (the part of the cases this job runs) or close}"
PASS_OF=${PASS_OF:-stageb}
case "$PASS_OF" in
  stageb) OF_WHOM="stage B"; OF_ADAPTER=$STAGE_B_ADAPTER; OF_ITERATION=$STAGE_B_ITERATION; OF_TRAIN_PASS=$TRAIN_PASS_STAGE_B; OF_DEV_PASS=$DEV_PASS_STAGE_B ;;
  c1best) OF_WHOM="the first arm"; OF_ADAPTER=$C1_BEST_ADAPTER; OF_ITERATION=$C1_BEST_ITERATION; OF_TRAIN_PASS=$TRAIN_PASS_C1_BEST; OF_DEV_PASS=$DEV_PASS_C1_BEST ;;
  controlbest) OF_WHOM="the control"; OF_ADAPTER=$CONTROL_BEST_ADAPTER; OF_ITERATION=$CONTROL_BEST_ITERATION; OF_TRAIN_PASS=$TRAIN_PASS_CONTROL_BEST; OF_DEV_PASS=$DEV_PASS_CONTROL_BEST ;;
  *) echo "PASS_OF must be stageb, c1best or controlbest, got $PASS_OF" >&2; exit 2 ;;
esac
mkdir -p "$LOGS" "$OUT"
cd "$SRC"
echo "[train-pass:$PASS_PART] of $PASS_OF, job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
echo "[train-pass:$PASS_PART] source $(git -C "$SRC" rev-parse HEAD) prompt limit $RESEARCH_MAX_INPUT_TOKENS tokens"
[[ -s "$OF_ADAPTER/adapter_model.safetensors" ]] || { echo "no adapter at $OF_ADAPTER: the iteration of $OF_WHOM is not there" >&2; exit 2; }
[[ -s "$OF_ITERATION/evaluation.json" ]] || { echo "no evaluation $OF_ITERATION/evaluation.json: $OF_WHOM did not evaluate this adapter" >&2; exit 2; }
source_files_agree || exit 2
EVALUATE=("$PY" -m research.minimal_env.evaluate --suite "$TRAIN_SUITE" --adapter "$OF_ADAPTER" --output-dir "$OF_TRAIN_PASS"
          --cases "$TRUTH_SEQUENCES" --model-choice "$MODEL_CHOICE" --max-actions "$RL_MAX_ACTIONS" --table-versions "$RL_TABLE_VERSIONS")
echo "[train-pass:$PASS_PART] adapter $OF_ADAPTER suite $TRAIN_SUITE cases $TRUTH_SEQUENCES output $OF_TRAIN_PASS"
if [[ -s "$OF_TRAIN_PASS/evaluation.json" && -s "$OF_DEV_PASS/evaluation.json" ]]; then
  echo "[train-pass:$PASS_PART] both evaluations present; nothing to do"
  echo "mrc-train-pass-complete"
  exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  >> "$LOGS/gpu-util-train-pass-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
GPU_SAMPLER_PID=$!
cleanup() { kill "$GPU_SAMPLER_PID" 2>/dev/null || true; }
trap cleanup EXIT
CPUS=${SLURM_CPUS_PER_TASK:-8}

if [[ "$PASS_PART" == close ]]; then
  export OMP_NUM_THREADS=$CPUS
  # The earlier run's evaluation of the adapter, as the baseline of the runs that start from it.  No model is loaded.
  "$PY" -m research.minimal_env.adopt_evaluation --iteration-dir "$OF_ITERATION" --suite "$DEV_SUITE" \
    --output-dir "$OF_DEV_PASS" --reference "$DEV_REFERENCE"
  echo "[train-pass:close] development evaluation written at $OF_DEV_PASS $(date -u +%FT%TZ)"
  if [[ ! -s "$OF_TRAIN_PASS/evaluation.json" ]]; then
    "${EVALUATE[@]}"
  fi
  echo "[train-pass:close] evaluation written $(date -u +%FT%TZ)"
  echo "mrc-train-pass-complete"
  exit 0
fi

[[ "$PASS_PART" =~ ^([0-9]+)/([0-9]+)$ ]] || { echo "PASS_PART must be I/N or close, got $PASS_PART" >&2; exit 2; }
part=${BASH_REMATCH[1]}
parts=${BASH_REMATCH[2]}
(( parts >= 1 && part < parts )) || { echo "PASS_PART $PASS_PART names no part: I runs from 0 to N-1" >&2; exit 2; }
if [[ -s "$OF_TRAIN_PASS/evaluation.json" ]]; then
  echo "[train-pass:$PASS_PART] the pass's evaluation.json is present; nothing to do"
  echo "mrc-train-pass-part-done"
  exit 0
fi
shards=$(( 2 * parts ))
mine=("$(( 2 * part ))/$shards" "$(( 2 * part + 1 ))/$shards")
if [[ -z "${PASS_WORKERS:-}" ]]; then
  gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
  PASS_WORKERS=1
  (( ${gpu_mib:-0} >= RL_TWO_WORKERS_FROM_MIB )) && PASS_WORKERS=2
fi
echo "[train-pass:$PASS_PART] shards ${mine[*]}, $PASS_WORKERS at a time"
if (( PASS_WORKERS > 1 )); then
  export OMP_NUM_THREADS=$(( CPUS / 2 ))
  pids=()
  for shard in "${mine[@]}"; do
    "${EVALUATE[@]}" --shard "$shard" >> "$LOGS/train-pass-${SLURM_JOB_ID:-manual}-shard${shard%/*}.out" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || { echo "a shard of part $PASS_PART failed (pid $pid)" >&2; exit 1; }; done
else
  export OMP_NUM_THREADS=$CPUS
  for shard in "${mine[@]}"; do
    "${EVALUATE[@]}" --shard "$shard" >> "$LOGS/train-pass-${SLURM_JOB_ID:-manual}-shard${shard%/*}.out" 2>&1
  done
fi
echo "[train-pass:$PASS_PART] its shards are done $(date -u +%FT%TZ)"
echo "mrc-train-pass-part-done"
