#!/usr/bin/env bash
# Deploy the cell of stage C1 (the workplan of 2026-11-28) on torch from the Windows checkout.  Submits nothing.
#
#   bash research/hpc/minimal_rl_20261128/deploy_from_windows.sh <commit40>
#   DEPLOY_BESIDE="RUN ..." DEPLOY_BESIDE_READ="PATH ..." bash .../deploy_from_windows.sh <commit40>
#       (the second form moves the source beside queued or running jobs of the named runs: see the queue check)
#
# The cell gets a work directory and a source of its own: stage B's source is cloned there (same objects, fast) and
# never moved, because stage B's run reads it at every phase.  Then the incremental git bundle goes in through ssh
# stdin with its checksum verified (wsl scp cannot take a Windows path, and a pipe into wsl ssh hangs: files go in
# with <).  Nothing else is uploaded: the suites, the supervised pass's adapter and its two evaluations, stage
# B's adapter and its evaluation, and this cell's own first-arm and control adapters are read where they are.
# Needs a live WSL SSH master for the torch alias (scripts/start_torch_ssh_master.ps1) and the sources committed on
# BRANCH.
set -euo pipefail
COMMIT=${1:?40-hex commit to deploy}
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be 40 hex" >&2; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CELL_REL=research/hpc/minimal_rl_20261128
WORK=/scratch/yx3882/minimal_rl_20261128
BRANCH=${BRANCH:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}
SOURCE_CELL=${SOURCE_CELL:-/scratch/yx3882/minimal_rl_20261122}
PASS=/scratch/yx3882/minimal_sft_20261115/out/pass_base
DEV_PASS=/scratch/yx3882/minimal_sft_20261115/out/eval_dev300_base
TRAIN_PASS=/scratch/yx3882/minimal_rl_20261116/out/train_pass
STAGE_B=/scratch/yx3882/minimal_rl_20261122
STAGE_B_ITERATION=$STAGE_B/out/forks/iteration_005
# The first arm's iteration the accuracy arm starts from: this cell's own run, read in place.
C1_BEST_ITERATION=$WORK/out/c1_from_sft/iteration_002
# The control's iteration the fork run from the control starts from: this cell's own run, read in place.
CONTROL_BEST_ITERATION=$WORK/out/control_noforks/iteration_014
PYTHON=${PYTHON:-python}
SHORT=${COMMIT:0:7}
CONFIGS=("$CELL_REL/rl_control_noforks.json" "$CELL_REL/rl_stage_c1_from_sft.json" "$CELL_REL/rl_stage_c1_from_sft_smoke.json"
         "$CELL_REL/rl_stage_c1_from_stageb.json" "$CELL_REL/rl_stage_c1_deterrence.json" "$CELL_REL/rl_stage_c1_deterrence_smoke.json"
         "$CELL_REL/rl_stage_c2_accuracy.json" "$CELL_REL/rl_stage_c2_accuracy_smoke.json"
         "$CELL_REL/rl_stage_c2_from_control.json" "$CELL_REL/rl_stage_c2_from_control_smoke.json")
# Relative to the repo (the script works from it): with MSYS_NO_PATHCONV set, git.exe takes a POSIX /c/... path
# literally and cannot create the bundle.
BUNDLE_LOCAL=output/deploy_mrc_${SHORT}.bundle
export MSYS_NO_PATHCONV=1

cd "$REPO"
[[ "$(git rev-parse "$BRANCH")" == "$COMMIT" ]] || { echo "$BRANCH is not at $COMMIT" >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no -- research psse_env scripts tools)" ]] \
  || { echo "commit the sources first (tracked modifications under research/, psse_env/, scripts/ or tools/)" >&2; exit 2; }
for path in "$CELL_REL/cell.env" "$CELL_REL/stage_rl.sbatch" "$CELL_REL/stage_train_pass.sbatch" "$CELL_REL/submit_cell.sh" \
            "$CELL_REL/status_cell.sh" "${CONFIGS[@]}" \
            research/hpc/minimal_rl_20261116/train_truth_sequences.json research/hpc/minimal_sft_20261115/dev300_reference.json \
            research/minimal_env/rl_train.py research/minimal_env/evaluate.py research/minimal_env/adopt_evaluation.py \
            research/minimal_env/truth_sequences.py psse_env/minimal/forks.py psse_env/minimal/policy.py psse_env/minimal/env.py \
            psse_env/minimal/observation.py psse_env/minimal/rollout.py psse_env/minimal/scoring.py \
            psse_env/dagger/research_policy_factory.py psse_env/rl/update.py psse_env/rl/rows.py psse_env/rl/integrity.py; do
  git cat-file -e "$COMMIT:$path" 2>/dev/null || { echo "$path is not in $COMMIT: commit the cell first" >&2; exit 2; }
done
# What the stages and the configs ask of the code must be in the deployed source.
git grep -q "kl_reference_adapter" "$COMMIT" -- research/minimal_env/rl_train.py || { echo "$COMMIT's driver has no kl_reference_adapter (the runs from stage B)" >&2; exit 2; }
git grep -q "def deterrence_rows" "$COMMIT" -- research/minimal_env/rl_train.py || { echo "$COMMIT's driver has no deterrence rows" >&2; exit 2; }
git grep -q "skip_unbeatable_cases" "$COMMIT" -- psse_env/minimal/forks.py || { echo "$COMMIT's forks have no skip_unbeatable_cases" >&2; exit 2; }
git grep -q "def harmful_branches" "$COMMIT" -- psse_env/minimal/forks.py || { echo "$COMMIT's forks name no harmful branches" >&2; exit 2; }
git grep -q "dual_clip_ratio" "$COMMIT" -- psse_env/rl/update.py || { echo "$COMMIT's update has no dual_clip_ratio" >&2; exit 2; }
git grep -q "supervised_max_seq_logprob" "$COMMIT" -- psse_env/rl/update.py || { echo "$COMMIT's update has no supervised_max_seq_logprob" >&2; exit 2; }
git grep -q "kl_on_supervised" "$COMMIT" -- psse_env/rl/update.py || { echo "$COMMIT's update has no kl_on_supervised" >&2; exit 2; }
git grep -q "preservation_multiplicity" "$COMMIT" -- psse_env/rl/rows.py || { echo "$COMMIT's row builder has no preservation_multiplicity" >&2; exit 2; }
git grep -q "repeat_tool_error" "$COMMIT" -- psse_env/minimal/scoring.py || { echo "$COMMIT's scoring has no repeat_tool_error" >&2; exit 2; }
git grep -q -e '"--iteration-dir"' "$COMMIT" -- research/minimal_env/adopt_evaluation.py || { echo "$COMMIT's adopt_evaluation has no --iteration-dir" >&2; exit 2; }
# The accuracy arm: the forks' state beam, and the candidate decoding behind it.
git grep -q "state_beam_size" "$COMMIT" -- psse_env/minimal/forks.py || { echo "$COMMIT's forks have no state_beam_size (the accuracy arm)" >&2; exit 2; }
git grep -q "def act_candidates" "$COMMIT" -- psse_env/minimal/policy.py || { echo "$COMMIT's policy has no act_candidates (the accuracy arm)" >&2; exit 2; }
git grep -q "def generate_candidates" "$COMMIT" -- psse_env/dagger/research_policy_factory.py || { echo "$COMMIT's research policy has no generate_candidates (the accuracy arm)" >&2; exit 2; }
git grep -q "PASS_OF" "$COMMIT" -- "$CELL_REL/stage_train_pass.sbatch" || { echo "$COMMIT's training-pass stage takes no PASS_OF (the accuracy arm's pass)" >&2; exit 2; }
# The fork run from the control: the floor on a taught branch's return, the beam's rows at earlier states (in the
# forks and where the update reads the stored forks), and the pass of the control's adapter.
git grep -q "min_target_return" "$COMMIT" -- psse_env/minimal/forks.py || { echo "$COMMIT's forks have no min_target_return (the run from the control)" >&2; exit 2; }
git grep -q "earlier_beam_rows" "$COMMIT" -- psse_env/minimal/forks.py || { echo "$COMMIT's forks have no earlier_beam_rows (the run from the control)" >&2; exit 2; }
git grep -q "earlier_beam_rows=settings.earlier_beam_rows" "$COMMIT" -- research/minimal_env/rl_train.py || { echo "$COMMIT's driver does not pass earlier_beam_rows on to the stored forks (the run from the control)" >&2; exit 2; }
git grep -q "controlbest" "$COMMIT" -- "$CELL_REL/stage_train_pass.sbatch" || { echo "$COMMIT's training-pass stage has no pass of the control's adapter (the run from the control)" >&2; exit 2; }
# Every config loads under this checkout's driver.  Their paths are torch's; loading opens none of them.
"$PYTHON" -c 'import sys; from research.minimal_env.rl_train import MinimalRLConfig; [MinimalRLConfig.load(path) for path in sys.argv[1:]]; print("configs load")' \
  "${CONFIGS[@]}"
# The file of truth-built sequences is the one this checkout's loader reads.
"$PYTHON" -c 'import sys; from research.minimal_env import truth_sequences; print("truth-built sequences:", len(truth_sequences.load(sys.argv[1])), "cases")' \
  research/hpc/minimal_rl_20261116/train_truth_sequences.json

remote_sha() { wsl -- ssh torch "sha256sum $1 2>/dev/null | cut -d' ' -f1" || true; }

# upload_verified LOCAL REMOTE
upload_verified() {
  local sha
  sha=$(sha256sum "$1" | cut -d' ' -f1)
  if [[ "$(remote_sha "$2")" == "$sha" ]]; then
    echo "already on torch: $2"
    return 0
  fi
  wsl -- ssh torch "cat > $2.part" < "$1"
  [[ "$(remote_sha "$2.part")" == "$sha" ]] || { echo "upload corrupted: $1" >&2; return 2; }
  wsl -- ssh torch "mv -f $2.part $2"
  echo "uploaded: $2 ($(stat -c %s "$1") bytes)"
}

wsl -- ssh -o NumberOfPasswordPrompts=0 torch "echo ssh_ok" || { echo "no SSH master: run scripts/start_torch_ssh_master.ps1 first" >&2; exit 2; }
# A job of this cell reads the source at every phase: the source is not moved under one that is queued or running.
# A list without the marker after it is no answer (the scheduler timed out, or the connection dropped), and the
# deploy stops there: an empty list would read as an empty queue.
#
# DEPLOY_BESIDE names runs whose jobs (mrc-<run>) may stay queued or running while the source moves, for a deploy
# that changes nothing those runs read.  The script cannot judge that.  It lists every changed file a job of such
# a run reads and stops unless DEPLOY_BESIDE_READ names each one: the word of whoever read those diffs.  A job
# of any other run of the cell stops the deploy as before, and so does every job when DEPLOY_BESIDE is not set.
listed=$(wsl -- ssh torch "/opt/slurm/bin/squeue -h -u yx3882 -o %j && echo squeue_answered" || true)
[[ "$listed" == *squeue_answered* ]] || { echo "squeue gave no answer on torch: the queue is not known, and nothing is deployed" >&2; exit 2; }
# jobs_of_the_cell LISTED RUNS: how many jobs of the cell are of other runs than RUNS, and how many of RUNS.
jobs_of_the_cell() {
  local name others=0 named=0
  while IFS= read -r name; do
    [[ "$name" == mrc-* ]] || continue
    if [[ " $2 " == *" ${name#mrc-} "* ]]; then named=$((named + 1)); else others=$((others + 1)); fi
  done <<<"$1"
  echo "$others $named"
}
# changes_a_job_reads CHANGED RUNS: of the changed files (one a line), those a queued or running job of RUNS reads:
# the settings its stage sources, its config, the two files it compares with stage B's source, and the code (every
# Python file that is not a test, and everything else under psse_env/ and research/minimal_env/).  The stage's own
# script is not among them: the scheduler keeps the copy a job was submitted with.
changes_a_job_reads() {
  local path run config
  while IFS= read -r path; do
    case "$path" in
      ""|test_*.py|*/test_*.py) continue ;;
      "$CELL_REL/cell.env"|*.py|psse_env/*|research/minimal_env/*) echo "$path"; continue ;;
      research/hpc/minimal_rl_20261116/train_truth_sequences.json|research/hpc/minimal_sft_20261115/dev300_reference.json) echo "$path"; continue ;;
    esac
    for run in $2; do
      [[ "$run" == control_noforks ]] && config=rl_control_noforks.json || config=rl_stage_$run.json
      [[ "$path" != "$CELL_REL/$config" ]] || echo "$path"
    done
  done <<<"$1"
}
read -r queued beside <<<"$(jobs_of_the_cell "$listed" "${DEPLOY_BESIDE:-}")"
[[ "$queued" == 0 ]] || { echo "$queued job(s) of this cell are queued or running on torch: the source is not moved under them" >&2; exit 2; }
wsl -- ssh torch "set -e; mkdir -p $WORK/logs $WORK/out; if [ ! -d $WORK/source/.git ]; then git clone -q $SOURCE_CELL/source $WORK/source; fi; echo source_ready"
REMOTE_HEAD=$(wsl -- ssh torch "git -C $WORK/source rev-parse HEAD")
if (( beside > 0 )); then
  git cat-file -e "$REMOTE_HEAD^{commit}" 2>/dev/null || { echo "torch source is at $REMOTE_HEAD, which this repository does not have" >&2; exit 2; }
  changed=$(git diff --name-only "$REMOTE_HEAD" "$COMMIT")
  unread=0
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    if [[ " ${DEPLOY_BESIDE_READ:-} " == *" $path "* ]]; then
      echo "beside $DEPLOY_BESIDE: $path differs, and is named as read"
    else
      echo "beside $DEPLOY_BESIDE: $path differs between ${REMOTE_HEAD:0:7} and $SHORT and is not named in DEPLOY_BESIDE_READ" >&2
      unread=$((unread + 1))
    fi
  done <<<"$(changes_a_job_reads "$changed" "$DEPLOY_BESIDE")"
  (( unread == 0 )) || { echo "$unread file(s) a job of $DEPLOY_BESIDE reads differ: the source is not moved under its $beside job(s)" >&2; exit 2; }
  echo "$beside job(s) of $DEPLOY_BESIDE stay queued or running: the source moves beside them"
fi
if [[ "$REMOTE_HEAD" == "$COMMIT" ]]; then
  echo "source already at $SHORT"
else
  git cat-file -e "$REMOTE_HEAD^{commit}" 2>/dev/null || { echo "torch source is at $REMOTE_HEAD, which this repository does not have" >&2; exit 2; }
  mkdir -p "$(dirname "$BUNDLE_LOCAL")"
  git bundle create "$BUNDLE_LOCAL" "$REMOTE_HEAD..$BRANCH"
  echo "bundle $(stat -c %s "$BUNDLE_LOCAL") bytes"
  upload_verified "$BUNDLE_LOCAL" "$WORK/deploy_${SHORT}.bundle"
  wsl -- ssh torch bash -s <<EOF
set -e
git -C $WORK/source fetch -q $WORK/deploy_${SHORT}.bundle $BRANCH
git -C $WORK/source -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "\$(git -C $WORK/source rev-parse HEAD)" = "$COMMIT"
echo source_at_$SHORT
EOF
fi

# What the cell reads in place.
wsl -- ssh torch "test -x /scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python && echo python_present || echo PYTHON_MISSING"
wsl -- ssh torch "test -s $PASS/training.done && test -s $PASS/training/lora/adapter_model.safetensors && echo supervised_adapter_present || echo SUPERVISED_ADAPTER_MISSING"
wsl -- ssh torch "test -s $DEV_PASS/evaluation.json && echo supervised_development_evaluation_present || echo SUPERVISED_DEVELOPMENT_EVALUATION_MISSING"
wsl -- ssh torch "test -s $TRAIN_PASS/evaluation.json && echo supervised_training_pass_present || echo SUPERVISED_TRAINING_PASS_MISSING"
# The two files the configs name in stage B's source are the ones this cell's source holds.
for file in research/hpc/minimal_sft_20261115/dev300_reference.json research/hpc/minimal_rl_20261116/train_truth_sequences.json; do
  wsl -- ssh torch "cmp -s $STAGE_B/source/$file $WORK/source/$file && echo same_in_both_sources:$file || echo DIFFERS_OR_MISSING:$file"
done
# Stage B's iteration: the adapter the runs from stage B start from, and stage B's evaluation of it with its episodes.
wsl -- ssh torch "test -s $STAGE_B_ITERATION/adapter/adapter_model.safetensors && echo stage_b_adapter_present || echo STAGE_B_ADAPTER_MISSING"
wsl -- ssh torch "test -s $STAGE_B_ITERATION/evaluation.json && echo stage_b_evaluation_present || echo STAGE_B_EVALUATION_MISSING"
wsl -- ssh torch "ls $STAGE_B_ITERATION/evaluation/episodes 2>/dev/null | wc -l | sed 's/^/stage_b_evaluation_episodes:/'"
# The first arm's iteration: the adapter the accuracy arm starts from, and the first arm's evaluation of it with its episodes.
wsl -- ssh torch "test -s $C1_BEST_ITERATION/adapter/adapter_model.safetensors && echo c1_best_adapter_present || echo C1_BEST_ADAPTER_MISSING"
wsl -- ssh torch "test -s $C1_BEST_ITERATION/evaluation.json && echo c1_best_evaluation_present || echo C1_BEST_EVALUATION_MISSING"
wsl -- ssh torch "ls $C1_BEST_ITERATION/evaluation/episodes 2>/dev/null | wc -l | sed 's/^/c1_best_evaluation_episodes:/'"
# The control's iteration: the adapter the fork run from the control starts from, and the control's evaluation of
# it with its episodes.
wsl -- ssh torch "test -s $CONTROL_BEST_ITERATION/adapter/adapter_model.safetensors && echo control_best_adapter_present || echo CONTROL_BEST_ADAPTER_MISSING"
wsl -- ssh torch "test -s $CONTROL_BEST_ITERATION/evaluation.json && echo control_best_evaluation_present || echo CONTROL_BEST_EVALUATION_MISSING"
wsl -- ssh torch "ls $CONTROL_BEST_ITERATION/evaluation/episodes 2>/dev/null | wc -l | sed 's/^/control_best_evaluation_episodes:/'"
# The suites, as the RL series planned them.  The series file is named relative to the repo: Windows Python cannot
# open a /c/... path.
planned() { "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"][sys.argv[2]][sys.argv[3]])' research/hpc/rl_improvement_20261110/series.json "$1" "$2"; }
for suite in training_suite development_suite; do
  path=$(planned "$suite" path)
  found=$(remote_sha "$path")
  if [[ "$found" == "$(planned "$suite" sha256)" ]]; then echo "as planned: $suite ($path)"; else echo "DIFFERS from the plan: $suite ($path) is ${found:-missing}" >&2; fi
done
cat <<EOF
deployed; nothing submitted.  The order of work (README.md of the cell), each step on the user's word:
  1. the first smoke:    wsl -- ssh torch bash -s -- c1-smoke < $CELL_REL/submit_cell.sh
  2. status:             wsl -- ssh torch bash -s < $CELL_REL/status_cell.sh
  3. the runs from the supervised model:
                         wsl -- ssh torch bash -s -- c1-sft ITERATIONS < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- control ITERATIONS < $CELL_REL/submit_cell.sh
  4. for the runs from stage B, once its third evaluation is read:
                         wsl -- ssh torch bash -s -- train-pass < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- deterrence-smoke < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- c1-stageb ITERATIONS < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- c1-deterrence ITERATIONS < $CELL_REL/submit_cell.sh
  5. for the accuracy arm, from the first arm's adapter after 17 steps:
                         wsl -- ssh torch bash -s -- train-pass-c1 < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- accuracy-smoke < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- c2-accuracy ITERATIONS < $CELL_REL/submit_cell.sh
  6. for the fork run from the control, from the control's adapter after 113 steps:
                         wsl -- ssh torch bash -s -- train-pass-control < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- from-control-smoke < $CELL_REL/submit_cell.sh
                         wsl -- ssh torch bash -s -- c2-from-control ITERATIONS < $CELL_REL/submit_cell.sh
EOF
