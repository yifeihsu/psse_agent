#!/usr/bin/env bash
# The torch side of deploy_from_windows.sh: unpack the GF arm's code and take the receipts its stages check.
# Runs on the login node through ssh stdin:  bash -s -- <sha256 of the pack> <commit> [replace]
# Writes under /scratch/yx3882/v2_fork_20261218 only.  Of the probe's folder it reads the runtime's commit and
# hashes five receipt files (small text files); it starts no Python and submits nothing.
set -euo pipefail
umask 077
SHA=${1:?sha256 of the pack}
COMMIT=${2:?commit}
REPLACE=${3:-}
GF=/scratch/yx3882/v2_fork_20261218
V=/scratch/yx3882/v2_probe_20261214
RUNTIME=79b29e699f4f5f336750b03477671bc8cdc263c5
PACK=$GF/deploy_${COMMIT:0:7}.tar
names=(gf_train.py gf_eval.py test_gf.py stage.sh submit.sh dev_reference.json)
hashes() { (cd "$1" && sha256sum "${names[@]/#/code/}"); }

cd "$GF"
[[ "$(sha256sum "$PACK.part" | cut -d' ' -f1)" == "$SHA" ]] || { echo "the pack arrived changed" >&2; exit 2; }
mv -f "$PACK.part" "$PACK"
rm -rf deploy.tmp
mkdir deploy.tmp
tar --no-same-owner --no-same-permissions -C deploy.tmp -xf "$PACK"
(cd deploy.tmp/code && sha256sum --quiet -c ../SHA256SUMS)
bash -n deploy.tmp/code/stage.sh
bash -n deploy.tmp/code/submit.sh
[[ "$(cat "$V/audit/runtime.commit")" == "$RUNTIME" ]] || { echo "the probe's runtime is not at $RUNTIME" >&2; exit 2; }
queued=$(squeue -h -u "$USER" -o %j | grep '^v2gf-' || true)
if [[ -n "$queued" ]]; then
    echo "jobs of the arm are in the queue: their code is not replaced under them" >&2; exit 3
fi
mkdir -p audit code jobs logs out rl
# A run that has sealed its plan holds the hash of gf_train.py in it, and refuses any other.
if [[ -e rl/GF/v2_plan.json && -e audit/code.sha256 && "$REPLACE" != replace ]] && ! hashes deploy.tmp | cmp -s - audit/code.sha256; then
    echo "a run of the arm stands on other code: pass 'replace' to put this code under it" >&2; exit 3
fi
for name in "${names[@]}"; do cp -f "deploy.tmp/code/$name" "code/$name"; done
chmod 600 code/*.py code/*.json
chmod 700 code/*.sh
hashes . > audit/code.sha256
sha256sum "$V/audit/probe.sha256" "$V/audit/ready.sha256" "$V/audit/runtime.sha256" "$V/audit/adapter.sha256" \
          "$V/audit/paired.sha256" > audit/parent.sha256
printf '%s\n' "$COMMIT" > audit/code.commit
rm -rf deploy.tmp
echo "deployed $COMMIT to $GF"
cat audit/code.sha256
