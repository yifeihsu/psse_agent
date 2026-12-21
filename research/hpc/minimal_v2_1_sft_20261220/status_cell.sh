#!/usr/bin/env bash
# Read-only status of the isolated SFT-v2.1 cell (/scratch/yx3882/minimal_v2_1_sft_20261220).
exec 2>&1
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/minimal_v2_1_sft_20261220
OUT=$WORK/out
LOGS=$WORK/logs
echo "at $(date -u +%FT%TZ) on $(hostname)"
echo "=== source, rows and suite"
git -C "$WORK/source" rev-parse HEAD 2>/dev/null | sed 's/^/    source /'
ls -la "$WORK/data/rows" 2>/dev/null | tail -n +2 | awk '{print "    " $5, $9}'
echo "    development suite: $(ls "$WORK/data/suites/dev/suite" 2>/dev/null | wc -l) class files"
echo "=== queue"
squeue -u "$USER" -h -o "%i %j %T %M %R" | grep -E "mv21-" | sed 's/^/    /' || true
for stage in smoke_base smoke_v2_4864 smoke_sft1 pass_base pass_v2_4864 pass_sft1; do
  dir=$OUT/$stage
  [ -d "$dir/training" ] || continue
  echo "=== $stage"
  [ -s "$dir/training.done" ] && echo "    receipt present" || echo "    no receipt yet"
  [ -s "$dir/resume_equivalence.json" ] && echo "    2-GPU resume check: $(cat "$dir/resume_equivalence.json")"
  ls -d "$dir"/training/checkpoint-* 2>/dev/null | sed 's#.*/checkpoint-##' | sort -n | tail -4 | tr '\n' ' ' | sed 's/^/    newest checkpoints: /'; echo
done
for start in base v2_4864 sft1; do
  gates=$OUT/pass_$start/sft_v2_1_gates.json
  ready=$OUT/pass_$start/rl_ready.done
  [ -s "$gates" ] && { echo "=== SFT-v2.1 behavioral gates ($start, rl_ready=$([ -s "$ready" ] && echo YES || echo NO))"; cat "$gates"; }
done
echo status_done
