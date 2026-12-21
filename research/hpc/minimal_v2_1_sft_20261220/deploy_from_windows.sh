#!/usr/bin/env bash
# Deploy the isolated SFT-v2.1 cell to /scratch/yx3882/minimal_v2_1_sft_20261220 on torch.  Submits nothing.
#
#   bash research/hpc/minimal_v2_1_sft_20261220/deploy_from_windows.sh <commit40>
set -euo pipefail
COMMIT=${1:?40-hex commit to deploy}
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be 40 hex" >&2; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CELL_REL=research/hpc/minimal_v2_1_sft_20261220
REF_CELL_REL=research/hpc/minimal_v2_sft_20261207
WORK=/scratch/yx3882/minimal_v2_1_sft_20261220
BRANCH=${BRANCH:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}
SOURCE_CELL=${SOURCE_CELL:-/scratch/yx3882/minimal_sft_20261115}
SFT1_ADAPTER=/scratch/yx3882/minimal_sft_20261115/out/pass_base/training/lora
OLD300_SUITE=/scratch/yx3882/compound_rl_20261107/data/suites/ieee14_dev300.json
REMOTE_PY=/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python
SELECTION_DIR=${SELECTION_DIR:-$REPO/output/minimal_v2_1_sft_20261220/selection_train}
DEV_SUITE_DIR=${DEV_SUITE_DIR:-$REPO/output/fault_families_v2_20261206/dev}
PYTHON=${PYTHON:-python}
SHORT=${COMMIT:0:7}
BUNDLE_LOCAL=output/deploy_mv21_${SHORT}.bundle
PACK_LOCAL=output/deploy_mv21_pack
export MSYS_NO_PATHCONV=1
winpath() { cygpath -w "$1" 2>/dev/null || printf '%s' "$1"; }

case "$SOURCE_CELL" in
  *minimal_rl_20261128*|*minimal_v2_sft_20261207*|*v2_probe*|*v2_g2*|*v2_g3*|*r1_ab*)
    echo "SOURCE_CELL must not point to an active RL or v2 experiment directory" >&2; exit 2 ;;
esac

cd "$REPO"
[[ "$(git rev-parse "$BRANCH")" == "$COMMIT" ]] || { echo "$BRANCH is not at $COMMIT" >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no -- research psse_env scripts tools)" ]] \
  || { echo "commit the sources first (tracked modifications under research/, psse_env/, scripts/ or tools/)" >&2; exit 2; }

for path in "$CELL_REL/cell.env" "$CELL_REL/stage_row_gate.sbatch" "$CELL_REL/stage_train.sbatch" "$CELL_REL/stage_eval.sbatch" \
            "$CELL_REL/submit_cell.sh" "$CELL_REL/status_cell.sh" "$REF_CELL_REL/dev_reference.json" "$REF_CELL_REL/dev300_reference.json" \
            research/minimal_env/build_sft_v2_1.py research/minimal_env/audit_sft_v2_1.py \
            research/minimal_env/train_sft.py research/minimal_env/row_gate.py research/minimal_env/evaluate.py \
            psse_env/minimal/truth.py psse_env/sft/research_cli.py psse_env/sft/training.py; do
  git cat-file -e "$COMMIT:$path" 2>/dev/null || { echo "$path is not in $COMMIT: commit first" >&2; exit 2; }
done

[[ -d "$SELECTION_DIR" ]] || { echo "no selection at $SELECTION_DIR: name it with SELECTION_DIR" >&2; exit 2; }
[[ -s "$DEV_SUITE_DIR/manifest.json" && -d "$DEV_SUITE_DIR/suite" ]] || { echo "no suite folder at $DEV_SUITE_DIR: name it with DEV_SUITE_DIR" >&2; exit 2; }
TRAIN_LOCAL=$SELECTION_DIR/train.jsonl
VALIDATION_LOCAL=$SELECTION_DIR/validation.jsonl
REPORT_LOCAL=$SELECTION_DIR/selection_report.json
MANIFEST_LOCAL=$SELECTION_DIR/manifest.json

"$PYTHON" -c 'import sys; from pathlib import Path; from research.minimal_env.build_sft_v2_1 import audit_sft_v2_1_rows; audit_sft_v2_1_rows(Path(sys.argv[1]))' "$(winpath "$SELECTION_DIR")"
"$PYTHON" -m research.hpc.minimal_v2_sft_20261207.rows_manifest --selection-dir "$(winpath "$SELECTION_DIR")" --commit "$COMMIT" \
  --output "$(winpath "$MANIFEST_LOCAL")"

mkdir -p "$PACK_LOCAL"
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
upload_packed() {
  local sha packed
  sha=$(sha256sum "$1" | cut -d' ' -f1)
  [[ "$(remote_sha "$2")" == "$sha" ]] && { echo "already on torch: $2"; return 0; }
  packed=$PACK_LOCAL/$(basename "$1").gz
  gzip -c "$1" > "$packed"
  wsl -- ssh torch "cat > $2.gz.part" < "$packed"
  [[ "$(wsl -- ssh torch "gzip -dc $2.gz.part > $2.part && sha256sum $2.part | cut -d' ' -f1" || true)" == "$sha" ]] \
    || { echo "upload corrupted: $1" >&2; return 2; }
  wsl -- ssh torch "mv -f $2.part $2 && rm -f $2.gz.part"
  echo "uploaded: $2 ($(stat -c %s "$1") bytes, $(stat -c %s "$packed") packed)"
}

wsl -- ssh -o NumberOfPasswordPrompts=0 torch "echo ssh_ok" || { echo "no SSH master: run scripts/start_torch_ssh_master.ps1 first" >&2; exit 2; }
if [[ -n "$(wsl -- ssh torch "ls -d $WORK/out/pass_*/training/checkpoint-* 2>/dev/null | head -n 1" || true)" ]]; then
  [[ "$(remote_sha "$WORK/data/rows/train.jsonl")" == "$(sha256sum "$TRAIN_LOCAL" | cut -d' ' -f1)" ]] \
    || { echo "a pass on torch has checkpoints on other rows: remove its folder under $WORK/out first" >&2; exit 2; }
fi
wsl -- ssh torch "set -e; mkdir -p $WORK/logs $WORK/out $WORK/data/rows $WORK/data/suites/dev; if [ ! -d $WORK/source/.git ]; then git clone -q $SOURCE_CELL/source $WORK/source; fi; echo source_ready"
REMOTE_HEAD=$(wsl -- ssh torch "git -C $WORK/source rev-parse HEAD")
if [[ "$REMOTE_HEAD" != "$COMMIT" ]]; then
  mkdir -p "$(dirname "$BUNDLE_LOCAL")"
  git bundle create "$BUNDLE_LOCAL" "$REMOTE_HEAD..$BRANCH"
  upload_verified "$BUNDLE_LOCAL" "$WORK/deploy_${SHORT}.bundle"
  wsl -- ssh torch bash -s <<EOF
set -e
git -C $WORK/source fetch -q $WORK/deploy_${SHORT}.bundle $BRANCH
git -C $WORK/source -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "\$(git -C $WORK/source rev-parse HEAD)" = "$COMMIT"
EOF
fi

upload_packed "$TRAIN_LOCAL" "$WORK/data/rows/train.jsonl"
upload_packed "$VALIDATION_LOCAL" "$WORK/data/rows/validation.jsonl"
upload_verified "$MANIFEST_LOCAL" "$WORK/data/rows/manifest.json"
upload_verified "$REPORT_LOCAL" "$WORK/data/rows/selection_report.json"

SUITE_SUMS=$PACK_LOCAL/dev_suite.sha256
SUITE_PACK=$PACK_LOCAL/dev_suite.tar.gz
( cd "$DEV_SUITE_DIR" && sha256sum manifest.json suite/*.json ) > "$SUITE_SUMS"
upload_verified "$SUITE_SUMS" "$WORK/data/suites/dev/dev_suite.sha256"
suite_state() { wsl -- ssh torch "cd $WORK/data/suites/dev && sha256sum -c --status dev_suite.sha256 2>/dev/null && echo suite_matches || echo suite_differs" || true; }
if [[ "$(suite_state)" != suite_matches ]]; then
  tar -czf "$SUITE_PACK" -C "$DEV_SUITE_DIR" manifest.json suite
  upload_verified "$SUITE_PACK" "$WORK/data/suites/dev_suite.tar.gz"
  wsl -- ssh torch "tar -xzf $WORK/data/suites/dev_suite.tar.gz -C $WORK/data/suites/dev && rm -f $WORK/data/suites/dev_suite.tar.gz"
  [[ "$(suite_state)" == suite_matches ]] || { echo "the development suite on torch is not the one here" >&2; exit 2; }
fi
echo "deployed SFT-v2.1 cell to $WORK; nothing submitted."
