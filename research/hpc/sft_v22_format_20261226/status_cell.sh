#!/usr/bin/env bash
# Read-only status of the prompt-format experiment (/scratch/yx3882/sft_v22_format_20261226).  Run on the cluster.
exec 2>&1
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/sft_v22_format_20261226
OUT=$WORK/out
echo "at $(date -u +%FT%TZ) on $(hostname)"
echo "=== source and rows"
git -C "$WORK/source" rev-parse HEAD 2>/dev/null | sed 's/^/    source /'
for arm in classic compact_v1; do
  ls -la "$WORK/data/rows/$arm" 2>/dev/null | tail -n +2 | awk -v arm="$arm" '$9 ~ /jsonl$/ {print "    " arm, $5, $9}'
  [ -s "$OUT/row_gate_$arm.json" ] && echo "    the row gate of $arm has passed"
done
echo "=== queue"
squeue -u "$USER" -h -o "%i %j %T %M %R" | grep -E "fmt22-" | sed 's/^/    /' || true
for arm in classic compact_v1; do
  for stage in smoke pilot; do
    dir=$OUT/${stage}_$arm
    [ -d "$dir" ] || continue
    echo "=== $stage of $arm"
    if [ -s "$dir/pilot.done" ]; then echo "    receipt:"; sed 's/^/      /' "$dir/pilot.done"; else echo "    no receipt yet"; fi
    [ -s "$dir/pilot.failed" ] && echo "    FAILED: $(cat "$dir/pilot.failed")"
    ls -d "$dir"/training/checkpoint-* 2>/dev/null | sed 's#.*/checkpoint-##' | sort -n | tail -4 | tr '\n' ' ' | sed 's/^/    newest checkpoints: /'; echo
  done
  for name in panel128 panel128_forced_spectra old300; do
    dir=$OUT/eval_${name}_$arm
    [ -d "$dir" ] || continue
    echo "    eval $name of $arm: $(ls "$dir/episodes" 2>/dev/null | wc -l) episodes$([ -s "$dir/evaluation.json" ] && echo ', complete')"
  done
done
if [ -s "$OUT/comparison/comparison.md" ]; then echo "=== comparison"; cat "$OUT/comparison/comparison.md"; fi
echo status_done
