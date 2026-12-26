#!/usr/bin/env bash
# Where the supervised pass on rows of minimal_env_v2 stands.  Read-only; run on torch or through ssh stdin:
#
#   wsl -- ssh torch bash -s < research/hpc/minimal_v2_sft_20261207/status_cell.sh
exec 2>&1
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/minimal_v2_sft_20261207
OUT=$WORK/out
LOGS=$WORK/logs
echo "at $(date -u +%FT%TZ) on $(hostname)"
echo "=== source, rows and suite"
git -C "$WORK/source" rev-parse HEAD 2>/dev/null | sed 's/^/    source /'
ls -la "$WORK/data/rows" 2>/dev/null | tail -n +2 | awk '{print "    " $5, $9}'
echo "    development suite: $(ls "$WORK/data/suites/dev/suite" 2>/dev/null | wc -l) class files"
echo "=== submitted"
tail -n 14 "$WORK/submitted_jobs.txt" 2>/dev/null | sed 's/^/    /'
echo "=== queue"
squeue -u "$USER" -h -o "%i %j %T %M %R" | grep -E "mv2-" | sed 's/^/    /'
[ -s "$OUT/row_gate.json" ] && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("=== row gate:", d.get("rows_gated"), "rows in", d.get("gate_seconds"), "s; lengths", json.dumps(d.get("length_audit"))[:700]); print("    actions", json.dumps(d.get("action_distribution")))' "$OUT/row_gate.json"
# The row gate holds every tokenized row in memory: what it took says what a link of the pass needs.  The cluster's
# clock is local time, and sacct reads -S in it.
sacct -n -P -u "$USER" --name=mv2-row-gate -S "$(date -d '21 days ago' +%F)" -o JobID,State,Elapsed,MaxRSS 2>/dev/null | grep -E '\.batch' | tail -n 2 | sed 's/^/    row gate job (id|state|elapsed|largest memory): /'
for stage in smoke_base smoke_sft1 pass_base pass_sft1; do
  dir=$OUT/$stage
  [ -d "$dir/training" ] || continue
  echo "=== $stage"
  [ -s "$dir/training.done" ] && echo "    receipt present" || echo "    no receipt yet"
  [ -s "$dir/gate_timing.json" ] && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("    row gate:", d.get("rows_gated"), "rows in", d.get("gate_seconds"), "s; lengths", json.dumps(d.get("length_audit"))[:500])' "$dir/gate_timing.json"
  ls -d "$dir"/training/checkpoint-* 2>/dev/null | sed 's#.*/checkpoint-##' | sort -n | tail -3 | tr '\n' ' ' | sed 's/^/    newest checkpoints: /'; echo
  python3 - "$dir" <<'PY'
import glob, json, os, sys
stage = sys.argv[1]
states = sorted(glob.glob(f"{stage}/training/checkpoint-*/trainer_state.json"), key=lambda path: int(path.split("checkpoint-")[1].split("/")[0]))
for path in ([f"{stage}/training/trainer_state.json"] if os.path.isfile(f"{stage}/training/trainer_state.json") else states[-1:]):
    state = json.load(open(path))
    history = state.get("log_history") or []
    losses = [entry["loss"] for entry in history if "loss" in entry]
    evaluations = [(entry.get("step"), round(entry["eval_loss"], 4)) for entry in history if "eval_loss" in entry]
    recent = losses[-64:]
    print(f"    step {state.get('global_step')} of {state.get('max_steps')}; training loss, last {len(recent)} steps: "
          f"{sum(recent) / max(1, len(recent)):.4f}; validation losses {evaluations[-6:]}")
report = f"{stage}/training/training_stage.json"
if os.path.isfile(report):
    # How the forward was called: "kept" got the target's span alone; "ignored" or "refused" means the memory was not saved.
    print("    supervised-span loss:", json.dumps(json.load(open(report)).get("supervised_logits"), sort_keys=True))
receipt = f"{stage}/training.done"
if os.path.isfile(receipt):
    done = json.load(open(receipt))
    print("    receipt:", json.dumps({key: done.get(key) for key in ("mode", "start", "environment_contract", "learning_rate", "train_rows", "max_steps", "global_step",
                                                                    "research_run_passed", "validation_losses", "adapter_tree_sha256")})[:900])
PY
done
echo "=== evaluations under minimal_env_v2 (development cases: the true diagnosis repairs 714 of 767; old cases: 247 of 300, the rule expert's recorded episodes 184)"
python3 - "$OUT" "$LOGS" <<'PY'
import glob, json, os, sys
out, logs = sys.argv[1], sys.argv[2]
KEYS = ("cases", "solved", "strict_solved", "solved_and_declared_resolved", "solved_but_not_declared", "false_resolved", "declared_unresolved",
        "episodes_with_a_damaged_healthy_object", "tool_errors", "budget_exhausted", "prompt_limit", "estimator_passes_at_end")
LABELS = (("dev", "the 767 development cases"), ("old300", "the old 300 development cases"), ("smoke", "smoke: one case of every class, the training smoke's adapter"))
for start in ("base", "sft1"):
    for name, label in LABELS:
        folder = f"{out}/eval_{name}_{start}"
        if not os.path.isdir(folder):
            continue
        episodes = f"{folder}/episodes"
        print(f"    {label}, the pass from {start}: episodes written {len(os.listdir(episodes)) if os.path.isdir(episodes) else 0}")
        # The card by the minute while this evaluation ran: how busy, and the most memory in use.
        used, busy = [], []
        for path in glob.glob(f"{logs}/gpu-util-eval-{name}-{start}-*.csv"):
            for line in open(path):
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 3:
                    try:
                        busy.append(float(parts[1].split()[0]))
                        used.append(float(parts[2].split()[0]))
                    except ValueError:
                        pass
        if used:
            print(f"        card: {len(used)} minutes sampled, mean utilization {sum(busy) / len(busy):.0f}%, most memory in use {max(used):.0f} MiB")
        path = f"{folder}/evaluation.json"
        if not os.path.isfile(path):
            print("        evaluation.json: not yet")
            continue
        summary = json.load(open(path)).get("summary") or {}
        totals = summary.get("totals") or {}
        print("        " + ", ".join(f"{key} {totals.get(key, 0)}" for key in KEYS))
        print(f"        mean actions {summary.get('mean_actions')}, mean reward {summary.get('mean_reward')}, prompt tokens {json.dumps(summary.get('prompt_tokens'))}")
        print(f"        actions by tool {json.dumps(summary.get('actions_by_tool'), sort_keys=True)}")
        groups = summary.get("by_reference") or {}
        solvable = [cell for group, cell in groups.items() if group != "neither repairs"]
        if solvable:
            print(f"        of the cases the true diagnosis repairs: solved {sum(cell.get('solved', 0) for cell in solvable)} of "
                  f"{sum(cell.get('cases', 0) for cell in solvable)}")
        for group, cell in groups.items():
            if cell.get("cases"):
                print(f"        {group}: solved {cell.get('solved', 0)} of {cell.get('cases', 0)} (strict {cell.get('strict_solved', 0)})")
        errors = {key[6:]: value for key, value in totals.items() if key.startswith("error:")}
        if errors:
            print(f"        refused calls by code {json.dumps(errors, sort_keys=True)}")
        classes = summary.get("by_class") or {}
        if name != "smoke" and classes:
            print("        solved of cases, by class: " + ", ".join(f"{label} {cell.get('solved', 0)}/{cell.get('cases', 0)}" for label, cell in sorted(classes.items())))
PY
echo "=== logs: preemptions, and lines that name a failure"
for log in "$LOGS"/mv2-*.out; do
  [ -f "$log" ] || continue
  echo "    $(basename "$log"): $(wc -l < "$log") lines; preemptions $(grep -c 'DUE TO PREEMPTION' "$log"); 'Traceback' $(grep -c 'Traceback' "$log"); last: $(grep -vE 'Warning|warnings.warn|^\s*$' "$log" | tail -1 | cut -c1-200)"
done
echo status_done
