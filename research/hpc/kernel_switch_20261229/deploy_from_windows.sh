#!/usr/bin/env bash
# Deploy this cell's source to its own folder on torch, /scratch/yx3882/kernel_switch_20261229.
# The clone is made from the float32 check's checkout (read only; the objects are shared by hard links, which leaves
# that folder's files as they are).  Submits nothing.
#
#   bash research/hpc/kernel_switch_20261229/deploy_from_windows.sh <commit40>
set -euo pipefail
COMMIT=${1:?40-hex commit to deploy}
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be 40 hex" >&2; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CELL_REL=research/hpc/kernel_switch_20261229
SWITCH=/scratch/yx3882/kernel_switch_20261229
SOURCE_CHECKOUT=${SOURCE_CHECKOUT:-/scratch/yx3882/float32_check_20261228/source}
BRANCH=${BRANCH:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}
SHORT=${COMMIT:0:7}
BUNDLE_LOCAL=output/deploy_ksw_${SHORT}.bundle
export MSYS_NO_PATHCONV=1

cd "$REPO"
[[ "$(git rev-parse "$BRANCH")" == "$COMMIT" ]] || { echo "$BRANCH is not at $COMMIT" >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no -- research psse_env scripts tools)" ]] \
  || { echo "commit the sources first (tracked modifications under research/, psse_env/, scripts/ or tools/)" >&2; exit 2; }
for path in "$CELL_REL/stage_rehearsal.sbatch" "$CELL_REL/stage_switch.sbatch" "$CELL_REL/set_pass_kernel.sh" \
            "$CELL_REL/submit_rehearsal.sh" "$CELL_REL/submit_switch.sh" "$CELL_REL/rehearsal_report.py" \
            research/hpc/sft_v22_20261228/cell.env research/hpc/sft_v22_20261228/smoke_report.py \
            research/hpc/window_kernel_smoke_20261226/stamp.py research/minimal_env/train_sft.py \
            psse_env/sft/research_cli.py psse_env/sft/research_checkpoint.py psse_env/sft/windowed_attention.py \
            psse_env/minimal/compact_format.py; do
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
if [[ -z "${FORCE:-}" && -n "$(wsl -- ssh torch "ls -d $SWITCH/out/switched/training 2>/dev/null | head -n 1" || true)" ]]; then
  echo "the rehearsal on torch has runs: another source would change what a run that goes on runs (FORCE=1 deploys anyway)" >&2
  exit 2
fi
wsl -- ssh torch "set -e; mkdir -p $SWITCH/logs $SWITCH/out; if [ ! -d $SWITCH/source/.git ]; then git clone -q $SOURCE_CHECKOUT $SWITCH/source; fi; echo source_ready"
REMOTE_HEAD=$(wsl -- ssh torch "git -C $SWITCH/source rev-parse HEAD")
if [[ "$REMOTE_HEAD" != "$COMMIT" ]]; then
  git cat-file -e "$REMOTE_HEAD^{commit}" 2>/dev/null \
    || { echo "the checkout on torch is at $REMOTE_HEAD, which this repository does not hold" >&2; exit 2; }
  mkdir -p "$(dirname "$BUNDLE_LOCAL")"
  git bundle create "$BUNDLE_LOCAL" "$REMOTE_HEAD..$BRANCH"
  upload_verified "$BUNDLE_LOCAL" "$SWITCH/deploy_${SHORT}.bundle"
  wsl -- ssh torch bash -s <<REMOTE
set -e
git -C $SWITCH/source fetch -q $SWITCH/deploy_${SHORT}.bundle $BRANCH
git -C $SWITCH/source -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "\$(git -C $SWITCH/source rev-parse HEAD)" = "$COMMIT"
REMOTE
fi
echo "deployed the kernel-switch cell's source ($SHORT) to $SWITCH; nothing submitted."
echo "next, on torch: bash $SWITCH/source/$CELL_REL/submit_rehearsal.sh"
