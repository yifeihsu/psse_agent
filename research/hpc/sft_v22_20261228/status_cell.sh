#!/usr/bin/env bash
# Read-only status of the SFT-v2.2 cell (/scratch/yx3882/sft_v22_20261228).  Run on the cluster.
exec 2>&1
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/sft_v22_20261228
OUT=$WORK/out
echo "at $(date -u +%FT%TZ) on $(hostname)"
echo "=== source and rows"
git -C "$WORK/source" rev-parse HEAD 2>/dev/null | sed 's/^/    source /'
for arm in classic compact_v1; do
  ls -la "$WORK/data/rows/$arm" 2>/dev/null | tail -n +2 | awk -v arm="$arm" '$9 ~ /jsonl$/ {print "    " arm, $5, $9}'
  [ -s "$OUT/row_gate_$arm.json" ] && echo "    the row gate of $arm has passed"
done
echo "=== queue"
# One line per job name and state: how many, and the first one's id, time and reason.
squeue -u "$USER" -h -o "%j %T %i %M %r" | grep -E "^v22-" | sort | awk '{key = $1 " " $2; if (key != last) {if (last != "") print "    " count " x " line; count = 0; line = $0; last = key} count++} END {if (last != "") print "    " count " x " line}' | head -80 || true
echo "=== smoke"
if [ -s "$OUT/smoke/smoke.md" ]; then sed -n 1,12p "$OUT/smoke/smoke.md" | sed 's/^/    /'; else ls "$OUT/smoke" 2>/dev/null | tr '\n' ' ' | sed 's/^/    /'; echo; fi
[ -s "$OUT/pass_kernel.txt" ] && echo "    kernel of the passes: $(cat "$OUT/pass_kernel.txt")"
for arm in classic compact_v1; do
  dir=$OUT/pass_$arm
  [ -d "$dir" ] || continue
  echo "=== pass of $arm"
  if [ -s "$dir/pass.done" ]; then echo "    receipt:"; sed 's/^/      /' "$dir/pass.done"; else echo "    no receipt yet"; fi
  [ -s "$dir/pass.failed" ] && echo "    FAILED: $(cat "$dir/pass.failed")"
  if [ -s "$dir/failed_starts.txt" ]; then echo "    starts in a row that failed before a checkpoint:"; sed 's/^/      /' "$dir/failed_starts.txt"; fi
  ls -d "$dir"/training/checkpoint-* 2>/dev/null | sed 's#.*/checkpoint-##' | sort -n | tail -4 | tr '\n' ' ' | sed 's/^/    newest checkpoints: /'; echo
  newest=$(ls -d "$dir"/training/checkpoint-* 2>/dev/null | sed 's#.*/checkpoint-##' | sort -n | tail -1)
  if [ -n "$newest" ] && [ -s "$dir/training/checkpoint-$newest/trainer_state.json" ]; then
    # The last sixteen logged steps and every validation, as the trainer wrote them.
    python3 - "$dir/training/checkpoint-$newest/trainer_state.json" <<'PY' | sed 's/^/    /'
import json, statistics, sys
history = json.load(open(sys.argv[1]))["log_history"]
steps = [e for e in history if "loss" in e and "eval_loss" not in e]
last = steps[-16:]
if last:
    norms = [e["grad_norm"] for e in last if e.get("grad_norm") is not None]
    print(f"steps {last[0]['step']}-{last[-1]['step']}: loss mean {statistics.mean(e['loss'] for e in last):.4f} max {max(e['loss'] for e in last):.4f}; "
          f"gradient norm median {statistics.median(norms):.1f} max {max(norms):.1f}; rate {last[-1].get('learning_rate')}")
print("validation loss: " + ", ".join(f"{e['step']}: {e['eval_loss']:.4f}" for e in history if "eval_loss" in e))
PY
  fi
  if [ -s "$dir/training/collapse_guard/events.jsonl" ]; then echo "    COLLAPSE GUARD events: $(wc -l < "$dir/training/collapse_guard/events.jsonl")"; tail -n 2 "$dir/training/collapse_guard/events.jsonl" | cut -c1-400 | sed 's/^/      /'; fi
  for point in "$OUT/points_$arm"/step_*; do
    [ -d "$point" ] || continue
    step=${point##*_}
    state="adapter not copied yet"
    [ -s "$point/snapshot.json" ] && state="adapter copied $(sed -n 's/.*"taken_at": *"\([^"]*\)".*/\1/p' "$point/snapshot.json" | head -n 1)"
    echo "    point $step: $state"
  done
  for dir in "$OUT/eval/$arm"/step_*/*; do
    [ -d "$dir" ] || continue
    echo "    eval ${dir#$OUT/eval/}: $(ls "$dir/episodes" 2>/dev/null | wc -l) episodes$([ -s "$dir/evaluation.json" ] && echo ', complete')"
  done
done
for dir in "$OUT"/eval/ref_*/*; do
  [ -d "$dir" ] || continue
  echo "    eval ${dir#$OUT/eval/}: $(ls "$dir/episodes" 2>/dev/null | wc -l) episodes$([ -s "$dir/evaluation.json" ] && echo ', complete')"
done
if [ -s "$OUT/report/report.md" ]; then echo "=== report"; cat "$OUT/report/report.md"; fi
echo status_done
