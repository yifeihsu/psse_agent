#!/usr/bin/env bash
# The torch side of deploy_from_windows.sh.  Runs on the login node through ssh stdin:
#   bash -s -- <sha256 of the pack> <commit> <branch> <the cell's folder> <the base clone> <the jobs' python>
# Writes under the cell's folder only.  Of the base clone it reads git objects (a clone); it starts no job and
# imports nothing (py_compile reads the files and runs none of them).
set -euo pipefail
umask 077
# (No apostrophe inside a ${N:?word}: it opens a quoted string that swallows the lines after it.)
SHA=${1:?sha256 of the pack}
COMMIT=${2:?commit}
BRANCH=${3:?branch}
CELL=${4:?cell folder}
BASE=${5:?the base clone}
PY=${6:?python of the jobs}
SHORT=${COMMIT:0:7}
REL=research/hpc/v2_alloc_20261226
cd "$CELL"
PACK=$CELL/deploy_$SHORT.tar
[[ "$(sha256sum "$PACK.part" | cut -d' ' -f1)" == "$SHA" ]] || { echo "the pack arrived changed" >&2; exit 2; }
mv -f "$PACK.part" "$PACK"
if command -v squeue >/dev/null 2>&1; then
    queued=$(squeue -h -u "$USER" -o %j | grep '^v2al-' || true)
    [[ -z "$queued" ]] || { echo "jobs of the cell are in the queue: nothing is replaced under them" >&2; exit 3; }
fi
rm -rf deploy.tmp
mkdir deploy.tmp
tar --no-same-owner --no-same-permissions -C deploy.tmp -xf "$PACK"
(cd deploy.tmp && sha256sum --quiet -c SHA256SUMS)
mkdir -p audit jobs logs out
# The roster: a pinned run stands on the one it was pinned with.
if [[ -s data/SHA256SUMS ]] && cmp -s data/SHA256SUMS deploy.tmp/DATA_SHA256SUMS; then
    echo "the roster is on torch already"
else
    [[ ! -e out/anchor.json ]] || { echo "a pinned run stands on another roster: it is not replaced" >&2; exit 3; }
    rm -rf data.tmp data.old
    mkdir data.tmp
    tar --no-same-owner --no-same-permissions -C data.tmp -xzf deploy.tmp/data.tar.gz
    (cd data.tmp/data && sha256sum --quiet -c SHA256SUMS)
    cmp -s data.tmp/data/SHA256SUMS deploy.tmp/DATA_SHA256SUMS || { echo "the archive holds another roster than its list" >&2; exit 2; }
    [[ ! -e data ]] || mv data data.old
    mv data.tmp/data data
    rm -rf data.tmp data.old
    echo "roster: $(grep -c . data/SHA256SUMS) files"
fi
# The source: a clone of the base clone, moved to the commit by the bundle of what the base lacks.
if [[ ! -d source/.git ]]; then git -c advice.detachedHead=false clone -q "$BASE" source; fi
if [[ "$(git -C source rev-parse HEAD)" != "$COMMIT" ]]; then
    [[ -z "$(git -C source status --porcelain --untracked-files=no)" ]] || { echo "the source on torch has local changes" >&2; exit 3; }
    if [[ -s deploy.tmp/source.bundle ]]; then
        git -C source fetch -q "$CELL/deploy.tmp/source.bundle" "$BRANCH"
        git -C source -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
    else
        git -C source -c advice.detachedHead=false checkout -q --detach "$COMMIT"
    fi
fi
[[ "$(git -C source rev-parse HEAD)" == "$COMMIT" ]] || { echo "the source did not reach $COMMIT" >&2; exit 2; }
for name in stage.sh submit.sh status.sh; do bash -n "source/$REL/$name"; done
# Valid under the jobs' interpreter (the checkout was written under a newer one): compiled, not imported.
if [[ -x "$PY" ]]; then
    "$PY" -m py_compile source/$REL/arm.py source/$REL/read_status.py source/$REL/test_arm.py \
        source/psse_env/rl/allocation.py source/psse_env/rl/gradient_log.py source/psse_env/rl/update.py \
        source/psse_env/rl/advantages.py source/psse_env/minimal/forks.py \
        source/research/minimal_env/allocation_training.py source/research/minimal_env/rl_train.py
else
    echo "no interpreter at $PY: the sources were not compiled here"
fi
# A pinned run holds its configs' digests; new code under it changes none of them, but say that it is there.
[[ ! -e out/anchor.json ]] || echo "note: a pinned run is in $CELL/out; its configs and adapter are unchanged"
printf '%s\n' "$COMMIT" > audit/COMMIT
rm -rf deploy.tmp
echo "deployed $COMMIT to $CELL"
