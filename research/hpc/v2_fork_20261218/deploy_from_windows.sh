#!/usr/bin/env bash
# Put the GF arm's code on torch from the Windows checkout.  Submits nothing and starts nothing.
#
#   bash research/hpc/v2_fork_20261218/deploy_from_windows.sh <commit40> [replace]
#
# The arm brings six small files and no source of its own: it runs on the probe's runtime
# (/scratch/yx3882/v2_probe_20261214/source, commit 79b29e6), read in place, as the G2 arm does.  The files are
# taken from the commit, not from the working tree, packed with their checksums, sent through ssh stdin (wsl scp
# cannot take a Windows path) and unpacked on torch by deploy_remote.sh.  That script also takes the receipts the
# stages check: the arm's code, and the probe's own receipt files as they stand at that moment.  Two calls to the
# login node.  Needs a live WSL SSH master for the torch alias (scripts/start_torch_ssh_master.ps1).
#
# Nothing in the probe's folder is written: deploy_remote.sh reads six of its receipt files and writes under
# /scratch/yx3882/v2_fork_20261218 only.  'replace' puts new code under a run that has already sealed its plan.
set -euo pipefail
COMMIT=${1:?40-hex commit to deploy}
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be 40 hex" >&2; exit 2; }
REPLACE=${2:-}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CELL_REL=research/hpc/v2_fork_20261218
REFERENCE_REL=research/hpc/minimal_v2_sft_20261207/dev_reference.json
GF=/scratch/yx3882/v2_fork_20261218
RUNTIME=79b29e699f4f5f336750b03477671bc8cdc263c5
FILES=(gf_train.py gf_eval.py test_gf.py stage.sh submit.sh)
SHORT=${COMMIT:0:7}
# Relative to the repo: with MSYS_NO_PATHCONV set, git.exe and tar take a POSIX /c/... path literally.
PACK=output/deploy_v2gf_${SHORT}
export MSYS_NO_PATHCONV=1
SSH=(wsl -- ssh -o BatchMode=yes -o NumberOfPasswordPrompts=0 torch)

cd "$REPO"
git cat-file -e "$COMMIT^{commit}" 2>/dev/null || { echo "$COMMIT is not in this repository" >&2; exit 2; }
git cat-file -e "$RUNTIME^{commit}" 2>/dev/null || { echo "the probe's runtime commit $RUNTIME is not in this repository" >&2; exit 2; }
# The arm was tested on the runtime's code.  The files it patches or leans on must not have moved since.
for path in psse_env/minimal/forks.py psse_env/rl/update.py psse_env/rl/rows.py psse_env/rl/rollout.py; do
  git diff --quiet "$RUNTIME" "$COMMIT" -- "$path" \
    || { echo "$path differs between the probe's runtime and $COMMIT: test the arm on the runtime again" >&2; exit 2; }
done
rm -rf "$PACK" "$PACK.tar"
mkdir -p "$PACK/code"
for name in "${FILES[@]}"; do
  git cat-file blob "$COMMIT:$CELL_REL/$name" > "$PACK/code/$name" \
    || { echo "$CELL_REL/$name is not in $COMMIT: commit the cell first" >&2; exit 2; }
done
git cat-file blob "$COMMIT:$REFERENCE_REL" > "$PACK/code/dev_reference.json"
git cat-file blob "$COMMIT:$CELL_REL/deploy_remote.sh" > "$PACK/deploy_remote.sh"
if grep -l $'\r' "$PACK"/code/* "$PACK/deploy_remote.sh"; then echo "carriage returns in the files above" >&2; exit 2; fi
(cd "$PACK/code" && sha256sum "${FILES[@]}" dev_reference.json > ../SHA256SUMS)
tar -C "$PACK" -cf "$PACK.tar" SHA256SUMS code
SHA=$(sha256sum "$PACK.tar" | cut -d' ' -f1)
echo "pack $(stat -c %s "$PACK.tar") bytes, sha256 $SHA"
"${SSH[@]}" "mkdir -p $GF && cat > $GF/deploy_$SHORT.tar.part" < "$PACK.tar" \
  || { echo "the upload failed: is the SSH master up (scripts/start_torch_ssh_master.ps1)?" >&2; exit 2; }
"${SSH[@]}" bash -s -- "$SHA" "$COMMIT" "$REPLACE" < "$PACK/deploy_remote.sh"
