#!/usr/bin/env bash
# Deploy the cell of the supervised pass on rows of minimal_env_v2 on torch from the Windows checkout.  Submits
# nothing.
#
#   bash research/hpc/minimal_v2_sft_20261207/deploy_from_windows.sh <commit40>
#
# The cell gets a work directory and a source of its own: the first supervised pass's source is cloned there (same
# objects, fast) and never moved or written to.  Then, as in the other cells: the incremental git bundle through
# ssh stdin with its checksum verified (wsl scp cannot take a Windows path, and a pipe into wsl ssh hangs: files go
# in with <), the two row views with a manifest (rows_manifest.py) and the selection's report, and the development
# suite the evaluation reads.  The row views and the suite are large and compress several times over, so they go
# packed (gzip files made here, the suite as one archive) and are unpacked on torch, where each file's checksum is
# compared with the one taken here.  Calls to the login node are slow, so there are few of them.  Needs a live WSL
# SSH master for the torch alias (scripts/start_torch_ssh_master.ps1) and the sources committed on BRANCH.
#
# SELECTION_DIR names the folder select_rows wrote, DEV_SUITE_DIR the development suite's folder (a manifest and
# suite/<class>.json).  output/ is not in git and both were built in the worktree this cell was written in, so the
# defaults are this checkout's; from another checkout name the folders.
set -euo pipefail
COMMIT=${1:?40-hex commit to deploy}
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be 40 hex" >&2; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CELL_REL=research/hpc/minimal_v2_sft_20261207
WORK=/scratch/yx3882/minimal_v2_sft_20261207
BRANCH=${BRANCH:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}
SOURCE_CELL=${SOURCE_CELL:-/scratch/yx3882/minimal_sft_20261115}
SFT1_ADAPTER=/scratch/yx3882/minimal_sft_20261115/out/pass_base/training/lora
OLD300_SUITE=/scratch/yx3882/compound_rl_20261107/data/suites/ieee14_dev300.json
REMOTE_PY=/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python
SELECTION_DIR=${SELECTION_DIR:-$REPO/output/minimal_v2_f3_20261207/selection_train}
DEV_SUITE_DIR=${DEV_SUITE_DIR:-$REPO/output/fault_families_v2_20261206/dev}
PYTHON=${PYTHON:-python}
SHORT=${COMMIT:0:7}
# Relative to the repo (the script works from it): with MSYS_NO_PATHCONV set, git.exe takes a POSIX /c/... path
# literally and cannot create the bundle.
BUNDLE_LOCAL=output/deploy_mv2_${SHORT}.bundle
PACK_LOCAL=output/deploy_mv2_pack
export MSYS_NO_PATHCONV=1
# Windows Python reads C:\ paths; MSYS_NO_PATHCONV keeps Git Bash from converting /c/ ones on its own.
winpath() { cygpath -w "$1" 2>/dev/null || printf '%s' "$1"; }

# Another session's fork run lives in the RL cell's directory: this cell reads nothing there and clones nothing
# from it.
case "$SOURCE_CELL" in *minimal_rl_20261128*) echo "SOURCE_CELL must not be the RL cell's directory" >&2; exit 2 ;; esac

cd "$REPO"
[[ "$(git rev-parse "$BRANCH")" == "$COMMIT" ]] || { echo "$BRANCH is not at $COMMIT" >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no -- research psse_env scripts tools)" ]] \
  || { echo "commit the sources first (tracked modifications under research/, psse_env/, scripts/ or tools/)" >&2; exit 2; }
for path in "$CELL_REL/cell.env" "$CELL_REL/stage_row_gate.sbatch" "$CELL_REL/stage_train.sbatch" "$CELL_REL/stage_eval.sbatch" \
            "$CELL_REL/submit_cell.sh" "$CELL_REL/status_cell.sh" "$CELL_REL/dev_reference.json" "$CELL_REL/dev300_reference.json" \
            research/minimal_env/train_sft.py research/minimal_env/row_gate.py research/minimal_env/evaluate.py \
            research/minimal_env/suites.py psse_env/minimal/env.py psse_env/minimal/observation.py psse_env/minimal/policy.py \
            psse_env/minimal/scoring.py psse_env/minimal/disturbances.py psse_env/sft/supervised_logits.py; do
  git cat-file -e "$COMMIT:$path" 2>/dev/null || { echo "$path is not in $COMMIT: commit the cell first" >&2; exit 2; }
done
# The trainer entry must take rows of the second contract, the evaluation must run in it, and the pass must compute
# its loss from the target's span: without that the longest row runs out of any card.
git grep -q MINIMAL_PROTOCOLS "$COMMIT" -- research/minimal_env/train_sft.py || { echo "$COMMIT's trainer entry takes rows of minimal_env_v1 only" >&2; exit 2; }
git grep -q -e '"--contract"' "$COMMIT" -- research/minimal_env/evaluate.py || { echo "$COMMIT's evaluation has no --contract" >&2; exit 2; }
git grep -q -e "--supervised-logits-only" "$COMMIT" -- "$CELL_REL/stage_train.sbatch" || { echo "$COMMIT's training stage lacks --supervised-logits-only" >&2; exit 2; }
git grep -q -e "--supervised-logits-only" "$COMMIT" -- psse_env/sft/research_cli.py || { echo "$COMMIT's trainer has no --supervised-logits-only" >&2; exit 2; }

[[ -d "$SELECTION_DIR" ]] || { echo "no selection at $SELECTION_DIR: name it with SELECTION_DIR" >&2; exit 2; }
[[ -s "$DEV_SUITE_DIR/manifest.json" && -d "$DEV_SUITE_DIR/suite" ]] || { echo "no suite folder at $DEV_SUITE_DIR: name it with DEV_SUITE_DIR" >&2; exit 2; }
TRAIN_LOCAL=$SELECTION_DIR/train.jsonl
VALIDATION_LOCAL=$SELECTION_DIR/validation.jsonl
REPORT_LOCAL=$SELECTION_DIR/selection_report.json
MANIFEST_LOCAL=$SELECTION_DIR/manifest.json
# The manifest refuses views that are not the ones the selection report describes, rows of another contract and
# any carriage return.
"$PYTHON" -m research.hpc.minimal_v2_sft_20261207.rows_manifest --selection-dir "$(winpath "$SELECTION_DIR")" --commit "$COMMIT" \
  --output "$(winpath "$MANIFEST_LOCAL")"
# The reference the evaluation is split by is the committed one only if it is this suite's.
mkdir -p "$PACK_LOCAL"
"$PYTHON" -m research.minimal_env.suites reference "$(winpath "$DEV_SUITE_DIR")" "$(winpath "$REPO/$PACK_LOCAL/dev_reference.json")" > /dev/null
git show "$COMMIT:$CELL_REL/dev_reference.json" | cmp -s - "$PACK_LOCAL/dev_reference.json" \
  || { echo "$CELL_REL/dev_reference.json in $COMMIT is not the reference of the suite at $DEV_SUITE_DIR" >&2; exit 2; }

remote_sha() { wsl -- ssh torch "sha256sum $1 2>/dev/null | cut -d' ' -f1" || true; }

# upload_verified LOCAL REMOTE: the file as it is.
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

# upload_packed LOCAL REMOTE: the file through gzip; the checksum compared on torch is the unpacked file's.
upload_packed() {
  local sha packed
  sha=$(sha256sum "$1" | cut -d' ' -f1)
  if [[ "$(remote_sha "$2")" == "$sha" ]]; then
    echo "already on torch: $2"
    return 0
  fi
  packed=$PACK_LOCAL/$(basename "$1").gz
  gzip -c "$1" > "$packed"
  wsl -- ssh torch "cat > $2.gz.part" < "$packed"
  [[ "$(wsl -- ssh torch "gzip -dc $2.gz.part > $2.part && sha256sum $2.part | cut -d' ' -f1" || true)" == "$sha" ]] \
    || { echo "upload corrupted: $1" >&2; return 2; }
  wsl -- ssh torch "mv -f $2.part $2 && rm -f $2.gz.part"
  echo "uploaded: $2 ($(stat -c %s "$1") bytes, $(stat -c %s "$packed") packed)"
}

wsl -- ssh -o NumberOfPasswordPrompts=0 torch "echo ssh_ok" || { echo "no SSH master: run scripts/start_torch_ssh_master.ps1 first" >&2; exit 2; }
# Replacing the rows under a pass that has checkpoints would resume it on other rows.  Two plain calls and a
# comparison here: wsl -- runs its arguments through a shell of its own, so a command substitution meant for torch
# inside an ssh command string is expanded on the WSL side, where the rows are not.
if [[ -n "$(wsl -- ssh torch "ls -d $WORK/out/pass_*/training/checkpoint-* 2>/dev/null | head -n 1" || true)" ]]; then
  [[ "$(remote_sha "$WORK/data/rows/train.jsonl")" == "$(sha256sum "$TRAIN_LOCAL" | cut -d' ' -f1)" ]] \
    || { echo "a pass on torch has checkpoints on other rows: remove its folder under $WORK/out first" >&2; exit 2; }
fi
wsl -- ssh torch "set -e; mkdir -p $WORK/logs $WORK/out $WORK/data/rows $WORK/data/suites/dev; if [ ! -d $WORK/source/.git ]; then git clone -q $SOURCE_CELL/source $WORK/source; fi; echo source_ready"
REMOTE_HEAD=$(wsl -- ssh torch "git -C $WORK/source rev-parse HEAD")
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

upload_packed "$TRAIN_LOCAL" "$WORK/data/rows/train.jsonl"
upload_packed "$VALIDATION_LOCAL" "$WORK/data/rows/validation.jsonl"
upload_verified "$MANIFEST_LOCAL" "$WORK/data/rows/manifest.json"
upload_verified "$REPORT_LOCAL" "$WORK/data/rows/selection_report.json"

# The development suite: its manifest and one file a class, as one archive.  The list of checksums taken here goes
# first; the suite is on torch when every file there matches it.
SUITE_SUMS=$PACK_LOCAL/dev_suite.sha256
SUITE_PACK=$PACK_LOCAL/dev_suite.tar.gz
( cd "$DEV_SUITE_DIR" && sha256sum manifest.json suite/*.json ) > "$SUITE_SUMS"
echo "development suite: $(grep -c . "$SUITE_SUMS") files"
upload_verified "$SUITE_SUMS" "$WORK/data/suites/dev/dev_suite.sha256"
suite_state() { wsl -- ssh torch "cd $WORK/data/suites/dev && sha256sum -c --status dev_suite.sha256 2>/dev/null && echo suite_matches || echo suite_differs" || true; }
if [[ "$(suite_state)" == suite_matches ]]; then
  echo "already on torch: $WORK/data/suites/dev"
else
  tar -czf "$SUITE_PACK" -C "$DEV_SUITE_DIR" manifest.json suite
  upload_verified "$SUITE_PACK" "$WORK/data/suites/dev_suite.tar.gz"
  wsl -- ssh torch "tar -xzf $WORK/data/suites/dev_suite.tar.gz -C $WORK/data/suites/dev && rm -f $WORK/data/suites/dev_suite.tar.gz && echo unpacked"
  [[ "$(suite_state)" == suite_matches ]] || { echo "the development suite on torch is not the one here" >&2; exit 2; }
  echo "uploaded: $WORK/data/suites/dev ($(stat -c %s "$SUITE_PACK") bytes packed)"
fi

# What the cell reads in place, and whether the deployed source imports the second contract in the job
# environment: one call (the script goes in on stdin; the inner one is Python's).
checks=$(wsl -- ssh torch bash -s <<EOF
test -s $SFT1_ADAPTER/adapter_model.safetensors && echo sft1_adapter_present || echo SFT1_ADAPTER_MISSING
test -x $REMOTE_PY && echo python_present || echo PYTHON_MISSING
test -s $WORK/source/$CELL_REL/dev_reference.json && echo reference_present || echo REFERENCE_MISSING
echo "old300 \$(sha256sum $OLD300_SUITE 2>/dev/null | cut -d' ' -f1)"
cd $WORK/source && PYTHONPATH=$WORK/source PYTHONDONTWRITEBYTECODE=1 $REMOTE_PY - <<'PY' || echo SECOND_CONTRACT_DOES_NOT_IMPORT
from psse_env.minimal.env import CONTRACTS
import psse_env.minimal.disturbances
import Harmonics.hse_utils
print("contracts", *CONTRACTS)
PY
EOF
)
echo "$checks"
# The old development cases, as the RL series planned them.  The series file is named relative to the repo: Windows
# Python cannot open a /c/... path.
planned() { "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"][sys.argv[2]][sys.argv[3]])' research/hpc/rl_improvement_20261110/series.json "$1" "$2"; }
path=$(planned development_suite path)
[[ "$path" == "$OLD300_SUITE" ]] || echo "the series plans the old development cases at $path, the cell reads $OLD300_SUITE" >&2
found=$(sed -n 's/^old300 //p' <<<"$checks")
if [[ -n "$found" && "$found" == "$(planned development_suite sha256)" ]]; then echo "as planned: the old development cases ($OLD300_SUITE)"; else echo "DIFFERS from the plan: $OLD300_SUITE is ${found:-missing}" >&2; fi
cat <<EOF
deployed; nothing submitted.  The order of work (README.md of the cell), each step on the user's word:
  1. smoke:    wsl -- ssh torch bash -s -- smoke < $CELL_REL/submit_cell.sh
  2. status:   wsl -- ssh torch bash -s < $CELL_REL/status_cell.sh
  3. the row gate, the pass, its two evaluations: wsl -- ssh torch bash -s -- all < $CELL_REL/submit_cell.sh
     (or one at a time: pass, then eval; a second word names the start, base or sft1)
EOF
