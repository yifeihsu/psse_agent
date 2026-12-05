#!/usr/bin/env bash
# Where the runs of stage C1 (the workplan of 2026-11-28), the accuracy arm, the fork run from the control and the
# training passes stand.  Read-only; run on torch or through ssh stdin:
#
#   wsl -- ssh torch bash -s < research/hpc/minimal_rl_20261128/status_cell.sh
exec 2>&1
export PATH=/opt/slurm/bin:$PATH
WORK=/scratch/yx3882/minimal_rl_20261128
OUT=$WORK/out
LOGS=$WORK/logs
PASS=/scratch/yx3882/minimal_sft_20261115/out/pass_base
STAGE_B_ITERATION=/scratch/yx3882/minimal_rl_20261122/out/forks/iteration_005
C1_BEST_ITERATION=$OUT/c1_from_sft/iteration_002
CONTROL_BEST_ITERATION=$OUT/control_noforks/iteration_014
echo "at $(date -u +%FT%TZ) on $(hostname)"
echo "=== source"
git -C "$WORK/source" rev-parse HEAD 2>/dev/null | sed 's/^/    source /'
echo "=== where the runs start"
[ -s "$PASS/training.done" ] && echo "    the supervised pass: receipt present; adapter $PASS/training/lora" || echo "    the supervised pass: no receipt (the pass has not finished)"
[ -s "$STAGE_B_ITERATION/adapter/adapter_model.safetensors" ] && echo "    stage B: adapter $STAGE_B_ITERATION/adapter" || echo "    stage B: no adapter at $STAGE_B_ITERATION/adapter"
[ -s "$C1_BEST_ITERATION/adapter/adapter_model.safetensors" ] && echo "    the first arm after 17 steps: adapter $C1_BEST_ITERATION/adapter" || echo "    the first arm after 17 steps: no adapter at $C1_BEST_ITERATION/adapter"
[ -s "$CONTROL_BEST_ITERATION/adapter/adapter_model.safetensors" ] && echo "    the control after 113 steps: adapter $CONTROL_BEST_ITERATION/adapter" || echo "    the control after 113 steps: no adapter at $CONTROL_BEST_ITERATION/adapter"
echo "=== submitted"
tail -n 12 "$WORK/submitted_jobs.txt" 2>/dev/null | sed 's/^/    /'
echo "=== queue"
squeue -u "$USER" -h -o "%i %j %T %M %R" | grep -E "mrc-" | sed 's/^/    /'
echo "=== what the runs from an earlier run's adapter read"
python3 - "$OUT" <<'PASSPY'
import glob, json, os, sys

out = sys.argv[1]


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


# Whose adapter, the folder of its training pass and the folder of its adopted development evaluation.
for whose, passed, adopted in (("stage B", "train_pass_stageb", "eval_dev300_stageb"),
                               ("the first arm", "train_pass_c1_best", "eval_dev300_c1_best"),
                               ("the control", "train_pass_control_best", "eval_dev300_control_best")):
    folder = f"{out}/{passed}"
    payload = load(f"{folder}/evaluation.json")
    written = len(glob.glob(f"{folder}/episodes/*.json"))
    if payload:
        episodes = payload.get("episodes") or []
        repaired = sum(1 for episode in episodes if episode.get("solved"))
        print(f"    training pass of {whose}'s adapter: {len(episodes)} cases, repaired {repaired}, left unrepaired {len(episodes) - repaired}; "
              f"adapter {payload.get('adapter')}")
    elif written:
        print(f"    training pass of {whose}'s adapter: {written} episodes written, no summary yet")
    else:
        print(f"    training pass of {whose}'s adapter: not started")
    payload = load(f"{out}/{adopted}/evaluation.json")
    if payload:
        summary = payload.get("summary") or {}
        totals = summary.get("totals") or {}
        solvable = [cell for group, cell in (summary.get("by_reference") or {}).items() if group != "neither repairs"]
        print(f"    {whose}'s evaluation of the adapter, taken as the baseline: solved {totals.get('solved')} of {totals.get('cases')} cases"
              + (f", {sum(cell.get('solved', 0) for cell in solvable)} of the {sum(cell.get('cases', 0) for cell in solvable)} a truth-built "
                 f"sequence repairs" if solvable else "")
              + f"; adopted from {(payload.get('adopted_from') or {}).get('iteration_dir')}")
    else:
        print(f"    {whose}'s evaluation of the adapter, taken as the baseline: not written yet")
PASSPY
for run in c1_from_sft_smoke c1_deterrence_smoke c2_accuracy_smoke c2_from_control_smoke control_noforks c1_from_sft c1_from_stageb c1_deterrence c2_accuracy c2_from_control; do
  dir=$OUT/$run
  [ -s "$dir/manifest.json" ] || continue
  echo "=== $run"
  python3 - "$dir" <<'PY'
import glob, json, os, sys

run = sys.argv[1]


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def evaluation_line(label, payload):
    if not payload:
        return
    summary = payload.get("summary") or {}
    if "skipped" in summary:
        print(f"    {label}: skipped ({summary['skipped']})")
        return
    totals = summary.get("totals") or {}
    keys = ("cases", "solved", "strict_solved", "solved_and_declared_resolved", "false_resolved", "declared_unresolved",
            "budget_exhausted", "prompt_limit", "episodes_with_a_damaged_healthy_object", "tool_errors")
    print(f"    {label}: " + ", ".join(f"{key} {totals.get(key, 0)}" for key in keys)
          + f"; mean actions {summary.get('mean_actions')}, mean reward {summary.get('mean_reward')}")
    print(f"        solver calls: substation {totals.get('substation_solves', 0)}, WLS {totals.get('wls_solves', 0)}, "
          f"parameter fits {totals.get('parameter_fits', 0)}, measurement repairs {totals.get('measurement_repairs', 0)}")
    solvable = [cell for group, cell in (summary.get("by_reference") or {}).items() if group != "neither repairs"]
    if solvable:
        print(f"        of the cases a truth-built sequence repairs: solved {sum(cell.get('solved', 0) for cell in solvable)} of "
              f"{sum(cell.get('cases', 0) for cell in solvable)}")
    for group, cell in (summary.get("by_reference") or {}).items():
        print(f"        {group}: solved {cell.get('solved', 0)} of {cell.get('cases', 0)}")
    against = payload.get("against_baseline")
    if against:
        print(f"        against the baseline: {against.get('solved_before')} -> {against.get('solved_now')} of "
              f"{against.get('cases_in_both')}, gained {len(against.get('gained') or [])}, lost {len(against.get('lost') or [])}")
    if payload.get("baseline_source"):
        print(f"        source: {payload['baseline_source']}")


manifest = load(f"{run}/manifest.json") or {}
print(f"    at iteration {manifest.get('iteration')}, phase {manifest.get('phase')}; adapter {manifest.get('current_adapter')}")
evaluation_line("baseline", load(f"{run}/baseline/evaluation.json"))
done = len(glob.glob(f"{run}/baseline/evaluation/episodes/*.json"))
if done and not os.path.isfile(f"{run}/baseline/evaluation.json"):
    print(f"    baseline: {done} episodes written, no summary yet")
for folder in sorted(glob.glob(f"{run}/iteration_*")):
    print(f"    --- {os.path.basename(folder)}")
    groups = len(glob.glob(f"{folder}/trajectories/groups/*.jsonl"))
    forked = len(glob.glob(f"{folder}/forks/cases/*.json"))
    rollout = load(f"{folder}/rollout_summary.json")
    if rollout:
        store = rollout.get("store") or {}
        totals = store.get("totals") or {}
        keys = ("groups", "episodes", "solved", "false_resolved", "declared_unresolved", "budget_exhausted", "prompt_limit",
                "unpaired_trajectories", "groups_with_reward_spread", "groups_with_repaired_and_unrepaired_samples",
                "groups_with_every_sample_repaired", "groups_with_no_sample_repaired")
        print("        rollout: " + ", ".join(f"{key} {totals.get(key, 0)}" for key in keys))
        print(f"        rollout: mean reward {store.get('mean_reward')}, mean actions {store.get('mean_actions')}, steps with every "
              f"token above 0.99: {store.get('fraction_of_steps_with_every_token_above_0_99')} of {store.get('sampled_steps_with_probabilities')}; "
              f"{round(float(rollout.get('seconds') or 0) / 3600, 2)} h in the closing call")
        # The second of these two lines is the one to watch: in stage B the sampled episodes of the cases the
        # starting adapter repairs fell (91, 81, 63 of 96 in iterations 5 to 7) before an evaluation showed it.
        focus = rollout.get("focus") or {}
        for name in ("left_unrepaired_by_the_starting_adapter", "repaired_by_the_starting_adapter"):
            cell = focus.get(name)
            if cell:
                print(f"        focus, cases {name.replace('_', ' ')}: {cell.get('cases')} drawn of {(focus.get('available') or {}).get(name)}; "
                      f"with a repaired sample {cell.get('cases_with_a_repaired_sample')}, with none {cell.get('cases_with_no_sample_repaired')}; "
                      f"episodes repaired {cell.get('episodes_repaired')} of {cell.get('episodes')}")
        forks = rollout.get("forks")
        if forks:
            ftotals = forks.get("totals") or {}
            statuses = {key[9:]: value for key, value in ftotals.items() if key.startswith("branches_")}
            print(f"        forks: {forks.get('cases_forked')} of {forks.get('cases_drawn')} cases; greedy episode unrepaired "
                  f"{ftotals.get('own_episode_unrepaired', 0)}, one forced step repairs {ftotals.get('unrepaired_cases_one_forced_step_repairs', 0)} of them; "
                  f"states {ftotals.get('states', 0)}, branches {ftotals.get('branches', 0)} {json.dumps(statuses, sort_keys=True)}; "
                  f"cases no branch can beat, not forked: {ftotals.get('cases_skipped_as_unbeatable', 0)}")
            print(f"        forks: states with a branch to teach {ftotals.get('states_with_a_better_branch', 0)} "
                  f"({ftotals.get('better_branches_that_repair_an_unrepaired_case', 0)} repair an unrepaired case), by tool "
                  f"{json.dumps(forks.get('better_branches_by_tool'), sort_keys=True)}, margin {json.dumps(forks.get('margin'), sort_keys=True)}; "
                  f"forced prefixes canonical {ftotals.get('forced_prefixes_canonical', 0)} of {ftotals.get('forced_prefixes_checked', 0)}; "
                  f"{round(float(forks.get('seconds') or 0) / 3600, 2)} h of forks")
    elif groups or forked:
        print(f"        rollout: {groups} groups and {forked} forked cases written, not closed")
    report = load(f"{folder}/update_report.json")
    if report:
        rows = report.get("rows") or {}
        keys = ("rows", "policy_rows", "preservation_rows", "shared_steps_merged", "informative_groups", "groups_incomplete", "trajectories_unpaired",
                "prompt_length_mismatches", "prompt_digest_mismatches", "prompt_digest_missing", "prompt_truncated_rows",
                "rows_without_sampling_record_rejected", "supervised_rows", "supervised_rows_unrenderable")
        print("        rows: " + ", ".join(f"{key} {rows.get(key, 0)}" for key in keys))
        update = report.get("update")
        forks = rows.get("one_step_forks")
        if forks:
            print(f"        fork rows in the update: {forks.get('rows')} of {forks.get('candidates')} kept branches in {forks.get('cases')} cases, "
                  f"by tool {json.dumps(forks.get('rows_by_tool'), sort_keys=True)}; whose branch repairs {forks.get('rows_whose_branch_repairs')} "
                  f"(weight {forks.get('weight_of_rows_whose_branch_repairs')} of {forks.get('weight_of_rows')}), "
                  f"within one action's cost {forks.get('rows_within_one_action_cost')}; row weights {json.dumps(forks.get('row_weights'))}; "
                  f"not rendered {forks.get('unrenderable')}, over the input limit {forks.get('prompt_over_the_input_limit')}")
            # Counted by the driver since the row option for the beam's candidate at an earlier state (2026-12-04).
            if "rows_from_the_beam" in forks:
                print(f"        fork rows from the beam: {forks.get('rows_from_the_beam')}, of them at an earlier state "
                      f"{forks.get('rows_from_the_beam_at_an_earlier_state')} "
                      f"(weight {forks.get('weight_of_rows_from_the_beam_at_an_earlier_state')})")
        deterrence = rows.get("fork_deterrence")
        if deterrence:
            # How many harmful branches the gate lets through is what only the model can show.
            print(f"        deterrence rows in the update: {deterrence.get('rows')} of {deterrence.get('candidates')} harmful branches; "
                  f"below the probability {deterrence.get('min_prob')}: {deterrence.get('below_min_prob')}; by tool "
                  f"{json.dumps(deterrence.get('rows_by_tool'), sort_keys=True)}; weight {deterrence.get('weight')}; no stored observation "
                  f"{deterrence.get('missing_observation')}, not rendered {deterrence.get('unrenderable')}, over the input limit "
                  f"{deterrence.get('prompt_over_the_input_limit')}")
        if update is None:
            print(f"        update: none ({report.get('note')})")
        else:
            checks = update.get("on_policy_check") or [{}]
            print(f"        update: {update.get('optimizer_steps')} step(s) on {update.get('rows')} rows in {round(float(update.get('seconds') or 0) / 3600, 2)} h; "
                  f"rows per step {(update.get('row_accounting') or {}).get('rows_per_step')}")
            print(f"        update: policy loss {update.get('policy_loss')}, kl {update.get('kl')}, supervised loss {update.get('supervised_loss')}, "
                  f"grad norm {update.get('grad_norm')}")
            # How far each step's log-probabilities are from the sampled ones: the first is the numerical gap, the
            # later ones add what the earlier steps moved.
            print("        update: mean |log ratio| to the sampler by step "
                  + json.dumps([check.get("mean_abs_log_ratio") for check in checks])
                  + ", on uncertain tokens " + json.dumps([check.get("uncertain_mean_abs_log_ratio") for check in checks]))
            # The clip check counts them.  The on-policy check holds a counter of the same name that nothing fills
            # (it is recorded without the advantage), so it reads zero whatever the dual clip did.
            clips = update.get("clip_check") or []
            if (update.get("settings") or {}).get("dual_clip_ratio") is None:
                taken = "none (the run has no dual clip)"
            elif not clips:
                taken = "not recorded (the update holds no clip check)"
            else:
                taken = json.dumps([clip.get("dual_clipped_tokens") for clip in clips])
            print("        update: tokens the dual clip took out of the gradient by step " + taken)
            print(f"        update: optimizer {json.dumps(report.get('optimizer'), sort_keys=True)}; KL reference {report.get('kl_reference')}; "
                  f"resumed from {update.get('resumed_from')}")
        integrity = report.get("integrity") or {}
        print(f"        integrity: ok {integrity.get('ok')}; failures {integrity.get('failures')}; warnings {integrity.get('warnings')}")
    elif os.path.isdir(f"{folder}/update_checkpoint"):
        state = load(f"{folder}/update_checkpoint/state.json") or {}
        print(f"        update: running; checkpoint at step {state.get('completed_chunks')}, row {state.get('chunk_rows_done')}")
    if os.path.isfile(f"{folder}/integrity_failure.json"):
        print(f"        STOPPED: {json.dumps(load(f'{folder}/integrity_failure.json'))[:600]}")
    evaluation_line("evaluation", load(f"{folder}/evaluation.json"))
    done = len(glob.glob(f"{folder}/evaluation/episodes/*.json"))
    if done and not os.path.isfile(f"{folder}/evaluation.json"):
        print(f"        evaluation: {done} episodes written, no summary yet")
PY
done
echo "=== logs: preemptions, lines that name a failure, and the card"
for log in "$LOGS"/mrc-*.out; do
  [ -f "$log" ] || continue
  echo "    $(basename "$log"): $(wc -l < "$log") lines; preemptions $(grep -c 'DUE TO PREEMPTION' "$log"); 'Traceback' $(grep -c 'Traceback' "$log"); last: $(grep -vE 'Warning|warnings.warn|^\s*$' "$log" | tail -1 | cut -c1-200)"
done
for samples in "$LOGS"/gpu-util-rl-*.csv "$LOGS"/gpu-util-train-pass-*.csv; do
  [ -f "$samples" ] || continue
  awk -F', ' -v name="$(basename "$samples")" '{gsub(/ MiB/,"",$3); if ($3+0>m) m=$3+0; gsub(/ %/,"",$2); s+=$2; n++} END {if (n) printf "    %s: %d samples, peak memory %d MiB, mean utilization %.0f%%\n", name, n, m, s/n}' "$samples"
done
echo status_done
