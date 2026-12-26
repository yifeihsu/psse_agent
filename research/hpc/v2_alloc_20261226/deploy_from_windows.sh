#!/usr/bin/env bash
# Put the full-spectrum allocation arm on torch from the Windows checkout: the source at a commit, and the roster
# of training cases.  Submits nothing and starts nothing.
#
#   bash research/hpc/v2_alloc_20261226/deploy_from_windows.sh <commit40>
#
# The cell gets a folder and a source of its own (/scratch/yx3882/v2_alloc_20261226).  The source is cloned on torch
# from a clone that is already there (BASE: the supervised pass's, read only) and moved to the commit by a git
# bundle of what that clone lacks.  The roster (output/v2_alloc_20261226/data, built by `arm.py roster`: about
# 300 MB, 512 cases) goes as one packed archive with its list of checksums, which is checked on torch before a
# file is moved into place.  Three calls to the login node (they are slow): read the base clone's commit, upload
# one archive, run deploy_remote.sh.  Needs a live WSL SSH master for the torch alias
# (scripts/start_torch_ssh_master.ps1) and BRANCH at the commit.
#
# The development suite and the 300 first-contract cases are on torch already and are read in place; the
# starting adapter is copied by the pin (stage `check`), not here.
set -euo pipefail
COMMIT=${1:?40-hex commit to deploy}
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be 40 hex" >&2; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CELL_REL=research/hpc/v2_alloc_20261226
REMOTE_HOME=${V2AL_HOME:-/scratch/yx3882/v2_alloc_20261226}
BASE=${V2AL_BASE_SOURCE:-/scratch/yx3882/minimal_v2_1_sft_20261220/source}
REMOTE_PY=${V2AL_PY:-/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python}
BRANCH=${BRANCH:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}
DATA_REL=${V2AL_DATA:-output/v2_alloc_20261226/data}
SHORT=${COMMIT:0:7}
# Relative to the repo: with MSYS_NO_PATHCONV set, git.exe and tar take a POSIX /c/... path literally.
PACK=output/deploy_v2al_${SHORT}
export MSYS_NO_PATHCONV=1
# The dry run names a local stand-in for the login node here; a deploy uses the WSL SSH master.
if [[ -n "${V2AL_REMOTE_SHELL:-}" ]]; then read -r -a SSH <<<"$V2AL_REMOTE_SHELL"; else SSH=(wsl -- ssh -o BatchMode=yes -o NumberOfPasswordPrompts=0 torch); fi

cd "$REPO"
[[ "$(git rev-parse "$BRANCH")" == "$COMMIT" ]] || { echo "$BRANCH is not at $COMMIT" >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no -- research psse_env scripts tools)" ]] \
  || { echo "commit the sources first (tracked modifications under research/, psse_env/, scripts/ or tools/)" >&2; exit 2; }
for path in "$CELL_REL/arm.py" "$CELL_REL/read_status.py" "$CELL_REL/stage.sh" "$CELL_REL/submit.sh" "$CELL_REL/status.sh" \
            "$CELL_REL/deploy_remote.sh" "$CELL_REL/test_arm.py" psse_env/rl/allocation.py psse_env/rl/gradient_log.py \
            research/minimal_env/allocation_training.py research/hpc/minimal_v2_sft_20261207/dev_reference.json \
            research/hpc/minimal_v2_sft_20261207/dev300_reference.json; do
  git cat-file -e "$COMMIT:$path" 2>/dev/null || { echo "$path is not in $COMMIT: commit the cell first" >&2; exit 2; }
done
for name in stage.sh submit.sh status.sh deploy_remote.sh; do
  if git cat-file blob "$COMMIT:$CELL_REL/$name" | grep -q $'\r'; then echo "$name holds carriage returns in $COMMIT" >&2; exit 2; fi
done
[[ -s "$DATA_REL/SHA256SUMS" && -s "$DATA_REL/roster.json" && -d "$DATA_REL/train/suite" ]] \
  || { echo "no roster at $DATA_REL: build it with arm.py roster, or name it with V2AL_DATA" >&2; exit 2; }
(cd "$DATA_REL" && sha256sum --quiet -c SHA256SUMS) || { echo "the roster at $DATA_REL is not the one its checksums name" >&2; exit 2; }

BASE_HEAD=$("${SSH[@]}" "git -C $BASE rev-parse HEAD") \
  || { echo "torch did not answer: is the SSH master up (scripts/start_torch_ssh_master.ps1)?" >&2; exit 2; }
BASE_HEAD=$(printf '%s' "$BASE_HEAD" | tr -d '\r\n')
[[ "$BASE_HEAD" =~ ^[0-9a-f]{40}$ ]] || { echo "the base clone $BASE answered '$BASE_HEAD'" >&2; exit 2; }
git cat-file -e "$BASE_HEAD^{commit}" 2>/dev/null || { echo "the base clone is at $BASE_HEAD, which this repository does not have" >&2; exit 2; }

rm -rf "$PACK" "$PACK.tar"
mkdir -p "$PACK"
if [[ "$BASE_HEAD" == "$COMMIT" ]]; then
  : > "$PACK/source.bundle"
else
  git bundle create "$PACK/source.bundle" "$BASE_HEAD..$BRANCH"
fi
tar -C "$(dirname "$DATA_REL")" -czf "$PACK/data.tar.gz" "$(basename "$DATA_REL")"
git cat-file blob "$COMMIT:$CELL_REL/deploy_remote.sh" > "$PACK/deploy_remote.sh"
cp "$DATA_REL/SHA256SUMS" "$PACK/DATA_SHA256SUMS"
(cd "$PACK" && sha256sum source.bundle data.tar.gz DATA_SHA256SUMS > SHA256SUMS)
tar -C "$PACK" -cf "$PACK.tar" SHA256SUMS source.bundle data.tar.gz DATA_SHA256SUMS
SHA=$(sha256sum "$PACK.tar" | cut -d' ' -f1)
echo "pack $(stat -c %s "$PACK.tar") bytes (bundle $(stat -c %s "$PACK/source.bundle"), roster $(stat -c %s "$PACK/data.tar.gz")), sha256 $SHA"
"${SSH[@]}" "mkdir -p $REMOTE_HOME && cat > $REMOTE_HOME/deploy_$SHORT.tar.part" < "$PACK.tar" \
  || { echo "the upload failed" >&2; exit 2; }
"${SSH[@]}" bash -s -- "$SHA" "$COMMIT" "$BRANCH" "$REMOTE_HOME" "$BASE" "$REMOTE_PY" < "$PACK/deploy_remote.sh"
