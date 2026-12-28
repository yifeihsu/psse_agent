#!/usr/bin/env bash
# Deploy the source of the SFT-v2.2 cell to /scratch/yx3882/sft_v22_20261228 on torch.
# Source only: the rows of both arms are built there from the SFT-v2.1 rows.  Submits nothing.
#
#   bash research/hpc/sft_v22_20261228/deploy_from_windows.sh <commit40>
set -euo pipefail
COMMIT=${1:?40-hex commit to deploy}
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be 40 hex" >&2; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CELL_REL=research/hpc/sft_v22_20261228
WORK=/scratch/yx3882/sft_v22_20261228
# The checkout the new clone is made from (read only): the SFT-v2.1 cell's, which holds nearly all of the history.
SOURCE_CHECKOUT=${SOURCE_CHECKOUT:-/scratch/yx3882/minimal_v2_1_sft_20261220/source}
BRANCH=${BRANCH:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}
SHORT=${COMMIT:0:7}
BUNDLE_LOCAL=output/deploy_v22_${SHORT}.bundle
export MSYS_NO_PATHCONV=1

cd "$REPO"
[[ "$(git rev-parse "$BRANCH")" == "$COMMIT" ]] || { echo "$BRANCH is not at $COMMIT" >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no -- research psse_env scripts tools)" ]] \
  || { echo "commit the sources first (tracked modifications under research/, psse_env/, scripts/ or tools/)" >&2; exit 2; }
for path in "$CELL_REL/cell.env" "$CELL_REL/expected_rows.json" "$CELL_REL/stage_rows.sbatch" "$CELL_REL/stage_smoke.sbatch" \
            "$CELL_REL/stage_train.sbatch" "$CELL_REL/stage_gate.sbatch" "$CELL_REL/stage_seal.sbatch" "$CELL_REL/stage_eval.sbatch" "$CELL_REL/submit_cell.sh" \
            "$CELL_REL/status_cell.sh" "$CELL_REL/points.py" "$CELL_REL/smoke_report.py" "$CELL_REL/report.py" \
            research/hpc/window_kernel_smoke_20261226/stamp.py research/minimal_env/format_rows.py \
            research/minimal_env/train_sft.py research/minimal_env/row_gate.py research/minimal_env/evaluate.py \
            psse_env/minimal/compact_format.py psse_env/sft/research_cli.py psse_env/sft/collapse_guard.py \
            psse_env/sft/windowed_attention.py research/hpc/minimal_v2_sft_20261207/dev_reference.json \
            research/hpc/minimal_v2_sft_20261207/dev300_reference.json; do
  git cat-file -e "$COMMIT:$path" 2>/dev/null || { echo "$path is not in $COMMIT: commit first" >&2; exit 2; }
done

remote_sha() { wsl -- ssh torch "sha256sum $1 2>/dev/null | cut -d' ' -f1" || true; }
upload_verified() {
  local sha
  sha=$(sha256sum "$1" | cut -d' ' -f1)
  [[ "$(remote_sha "$2")" == "$sha" ]] && { echo "already on torch: $2"; return 0; }
  wsl -- ssh torch "cat > $2.part" < "$1"
  [[ "$(remote_sha "$2.part")" == "$sha" ]] || { echo "upload corrupted: $1" >&2; return 2; }
  wsl -- ssh torch "mv -f $2.part $2"
  echo "uploaded: $2 ($(stat -c %s "$1") bytes)"
}

wsl -- ssh -o NumberOfPasswordPrompts=0 torch "echo ssh_ok" || { echo "no SSH master: run scripts/start_torch_ssh_master.ps1 first" >&2; exit 2; }
if [[ -z "${FORCE:-}" && -n "$(wsl -- ssh torch "ls -d $WORK/out/pass_*/training/checkpoint-* 2>/dev/null | head -n 1" || true)" ]]; then
  echo "a pass on torch has checkpoints: another source would change what a resumed arm runs (FORCE=1 deploys anyway)" >&2
  exit 2
fi
wsl -- ssh torch "set -e; mkdir -p $WORK/logs $WORK/out $WORK/data; if [ ! -d $WORK/source/.git ]; then git clone -q --no-hardlinks $SOURCE_CHECKOUT $WORK/source; fi; echo source_ready"
REMOTE_HEAD=$(wsl -- ssh torch "git -C $WORK/source rev-parse HEAD")
if [[ "$REMOTE_HEAD" != "$COMMIT" ]]; then
  git cat-file -e "$REMOTE_HEAD^{commit}" 2>/dev/null \
    || { echo "the checkout on torch is at $REMOTE_HEAD, which this repository does not hold" >&2; exit 2; }
  mkdir -p "$(dirname "$BUNDLE_LOCAL")"
  git bundle create "$BUNDLE_LOCAL" "$REMOTE_HEAD..$BRANCH"
  upload_verified "$BUNDLE_LOCAL" "$WORK/deploy_${SHORT}.bundle"
  wsl -- ssh torch bash -s <<REMOTE
set -e
git -C $WORK/source fetch -q $WORK/deploy_${SHORT}.bundle $BRANCH
git -C $WORK/source -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "\$(git -C $WORK/source rev-parse HEAD)" = "$COMMIT"
REMOTE
fi
echo "deployed the SFT-v2.2 cell's source ($SHORT) to $WORK; nothing submitted."
echo "next, on torch: bash $WORK/source/$CELL_REL/submit_cell.sh all    (or rows, smoke, calibrate, pass one by one)"
