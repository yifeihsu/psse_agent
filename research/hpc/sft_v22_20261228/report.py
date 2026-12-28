#!/usr/bin/env python3
"""The SFT-v2.2 cell's passes and evaluations side by side, from whatever has finished.

    python research/hpc/sft_v22_20261228/report.py --out OUT [--output-dir OUT/report] [--logs LOGS]

For each arm (``classic``, ``compact_v1``) it reads the pass's receipt and the trainer's newest state
(``OUT/pass_<arm>``), the times its checkpoints appeared (``LOGS/progress-train-<arm>-*.csv``) and its
evaluations (``OUT/eval/<arm>/step_<S>/<name>/evaluation.json``); for each reference adapter, its evaluations
(``OUT/eval/ref_<name>/<name>/evaluation.json``).  It writes ``report.json`` and ``report.md``:

* training: the validation loss at every validation step, the tokens a step read, the seconds a step took, what
  the collapse guard recorded;
* every evaluation: what each adapter solved, step by step;
* the two arms at the steps both were evaluated at, case by case (both, one only, neither), with the exact
  two-sided McNemar test on the cases only one arm solved, overall and by kind of case;
* every adapter against every reference adapter on the same cases, the same way;
* the evaluation points whose copied adapter is no longer the one the pass holds at that step (a replay from
  further back made the step again): their evaluations are of an adapter the pass left behind.

Both arms saw the same samples in the same order with the same recipe, so their differences are the prompt
format's, up to the noise of one run on one set of cases.  This file reports the numbers and says how small a
difference the paired test can see; it draws no conclusion.  Standard library only.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ARMS = ("classic", "compact_v1")
EVALUATIONS = ("panel128", "panel128_forced_spectra", "old300")
#: The conventional compound classes, the ones SFT-v2.1 writes twice.
COMPOUND = frozenset({"cb2_split", "cb2_mixed", "rx_cb_meter", "cb2_dangling", "rx_cb_distant", "meter_rx2", "meter_on_rx",
                      "rx_cb_shared_bus", "rx2_distant", "rx_cb_same_line", "rx2_adjacent"})
DISTURBANCES = ("hif", "unbalance", "harmonic")
GROUPS = ("all", "conventional compound", "conventional single and clean", "with a disturbance")
#: The training job samples its newest checkpoint every 20 seconds; a longer silence is a new start of the job.
SAMPLE_GAP_SECONDS = 120.0


def _read(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def class_group(name: str | None) -> str:
    text = str(name or "")
    if text in COMPOUND:
        return "conventional compound"
    if any(word in text for word in DISTURBANCES):
        return "with a disturbance"
    return "conventional single and clean"


def mcnemar(first_only: int, second_only: int) -> float | None:
    """Exact two-sided p of the cases only one side solved; ``None`` where there is none."""
    total = first_only + second_only
    if total == 0:
        return None
    tail = sum(math.comb(total, k) for k in range(min(first_only, second_only) + 1))
    return min(1.0, 2.0 * tail / 2 ** total)


def smallest_visible_difference(cases: int, level: float = 0.05) -> int:
    """How many cases one side must solve that the other does not, with none the other way, for the test to reach ``level``."""
    for count in range(1, cases + 1):
        if mcnemar(count, 0) < level:
            return count
    return cases + 1


def step_seconds(samples: Sequence[tuple[float, int]], *, save_steps: int, eval_steps: int) -> list[float]:
    """Seconds a step took, one value per interval between two checkpoints one save apart with no validation between.

    ``samples`` are (time, newest checkpoint's step) as the training job wrote them every few seconds, in order.  A
    job that is preempted and started again writes on in the same file: a gap in the samples is a new start, and
    the checkpoint a start finds was not timed by it.
    """
    arrivals: dict[int, float] = {}
    previous: int | None = None
    last_moment: float | None = None
    values: list[float] = []
    for moment, step in samples:
        if last_moment is not None and moment - last_moment > SAMPLE_GAP_SECONDS:
            arrivals, previous = {}, None
        last_moment = moment
        if previous is None:
            previous = step
            continue
        if step == previous:
            continue
        if step - previous == save_steps and previous in arrivals and step % eval_steps:
            values.append((moment - arrivals[previous]) / save_steps)
        arrivals[step] = moment
        previous = step
    return values


def _progress(logs: Path, arm: str) -> list[list[tuple[float, int]]]:
    runs = []
    for name in sorted(glob.glob(str(logs / f"progress-train-{arm}-*.csv"))):
        samples = []
        for line in Path(name).read_text(encoding="utf-8", errors="replace").splitlines():
            moment, _, step = line.partition(",")
            if moment.strip().isdigit() and step.strip().isdigit():
                samples.append((float(moment), int(step)))
        if samples:
            runs.append(samples)
    return runs


def newest_state(training: Path) -> dict[str, Any] | None:
    """The trainer's state at the newest step it wrote: the newest checkpoint's, or the one at the pass's end."""
    found: list[tuple[int, Path]] = []
    for path in training.glob("checkpoint-*/trainer_state.json"):
        step = path.parent.name.rsplit("-", 1)[-1]
        if step.isdigit():
            found.append((int(step), path))
    states = [state for state in (_read(path) for _, path in sorted(found, reverse=True)[:2]) if state]
    final = _read(training / "trainer_state.json")
    if final:
        states.append(final)
    return max(states, key=lambda state: int(state.get("global_step") or 0)) if states else None


def training(out: Path, logs: Path, arm: str) -> dict[str, Any] | None:
    folder = out / f"pass_{arm}"
    receipt = _read(folder / "pass.done")
    state = newest_state(folder / "training")
    if receipt is None and state is None:
        return None
    history = (state or {}).get("log_history") or []
    logged = [entry for entry in history if "loss" in entry and "eval_loss" not in entry]
    losses = [entry["loss"] for entry in logged]
    norms = [entry["grad_norm"] for entry in logged if isinstance(entry.get("grad_norm"), (int, float))]
    accuracy = [entry["mean_token_accuracy"] for entry in history if "mean_token_accuracy" in entry]
    tokens = [entry["num_tokens"] for entry in history if "num_tokens" in entry]
    seconds = [value for run in _progress(logs, arm)
               for value in step_seconds(run, save_steps=int((state or {}).get("save_steps") or 8),
                                         eval_steps=int((state or {}).get("eval_steps") or 256))]
    steps = int((state or {}).get("global_step") or 0)
    events = folder / "training" / "collapse_guard" / "events.jsonl"
    kernel = out / "pass_kernel.txt"
    return {
        "finished": receipt is not None, "steps": steps, "pass_steps": (state or {}).get("max_steps"),
        "stops_after_step": (receipt or {}).get("stopped_after_step"),
        "validation_loss": {str(entry["step"]): entry["eval_loss"] for entry in history if "eval_loss" in entry},
        "train_loss_last_64_steps": round(statistics.mean(losses[-64:]), 4) if losses else None,
        "gradient_norm_median_last_64_steps": round(statistics.median(norms[-64:]), 2) if norms else None,
        "gradient_norm_largest": round(max(norms), 1) if norms else None,
        "token_accuracy_last_64_steps": round(statistics.mean(accuracy[-64:]), 4) if accuracy else None,
        "tokens_read": tokens[-1] if tokens else None,
        "tokens_per_step": round(tokens[-1] / steps) if tokens and steps else None,
        "seconds_per_step": {"median": round(statistics.median(seconds), 1), "intervals": len(seconds)} if seconds else None,
        "attention": (receipt or {}).get("attention") or (kernel.read_text(encoding="utf-8").strip() if kernel.is_file() else None),
        "recipe": (receipt or {}).get("recipe"), "stack": (receipt or {}).get("stack"),
        "source_commit": (receipt or {}).get("source_commit"),
        "reload_check_passed": (receipt or {}).get("reload_check_passed"),
        "collapse_guard_events": len(events.read_text(encoding="utf-8").splitlines()) if events.is_file() else 0,
    }


def evaluation(folder: Path, prompt_format: str) -> dict[str, Any] | None:
    payload = _read(folder / "evaluation.json")
    if payload is None:
        return None
    prompted = (payload.get("settings") or {}).get("prompt_format", "classic")
    if prompted != prompt_format:
        raise SystemExit(f"{folder} was prompted in {prompted}, not in {prompt_format}")
    totals = payload["summary"]["totals"]
    return {
        "cases": totals.get("cases"), "solved": totals.get("solved"), "strict_solved": totals.get("strict_solved"),
        "false_resolved": totals.get("false_resolved"), "prompt_limit": totals.get("prompt_limit"),
        "damaged_healthy_objects": totals.get("damaged_healthy_objects"), "tool_errors": totals.get("tool_errors"),
        "mean_actions": payload["summary"].get("mean_actions"),
        "prompt_tokens_median": (payload["summary"].get("prompt_tokens") or {}).get("median"),
        "episodes": {episode["scenario_id"]: {"solved": bool(episode["solved"]), "class": episode.get("class")}
                     for episode in payload["episodes"]},
    }


def paired(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    """Two adapters' episodes case by case."""
    def table(cases: Sequence[str]) -> dict[str, Any]:
        both = sum(first[case]["solved"] and second[case]["solved"] for case in cases)
        first_only = sum(first[case]["solved"] and not second[case]["solved"] for case in cases)
        second_only = sum(second[case]["solved"] and not first[case]["solved"] for case in cases)
        return {"cases": len(cases), "both": both, "first_only": first_only, "second_only": second_only,
                "neither": len(cases) - both - first_only - second_only, "net_for_second": second_only - first_only,
                "exact_two_sided_p": mcnemar(first_only, second_only),
                "smallest_visible_difference": smallest_visible_difference(len(cases)) if cases else None}

    common = [case for case in first if case in second]
    out = {"all": table(common), "cases_in_one_only": len(set(first) ^ set(second))}
    for group in GROUPS[1:]:
        cases = [case for case in common if class_group(first[case]["class"]) == group]
        if cases:
            out[group] = table(cases)
    out["first_only_cases"] = sorted(case for case in common if first[case]["solved"] and not second[case]["solved"])
    out["second_only_cases"] = sorted(case for case in common if second[case]["solved"] and not first[case]["solved"])
    return out


def left_behind(out: Path, arm: str) -> list[int]:
    """The evaluation points of an arm whose copied adapter is not the one the pass holds at that step any more."""
    try:
        import points
    except ImportError:   # the helper sits beside this file
        return []
    try:
        return [entry["step"] for entry in points.verify(out / f"pass_{arm}" / "training", out / f"points_{arm}")
                if entry["same_as_the_pass"] is False]
    except (OSError, ValueError, KeyError):
        return []


def _numbers(found: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in found.items() if key != "episodes"}


def compare(out: Path, logs: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": list(ARMS), "training": {}, "evaluations": {}, "arm_pairs": [], "reference_pairs": []}
    for arm in ARMS:
        result["training"][arm] = training(out, logs, arm)
    both = [result["training"][arm] for arm in ARMS]
    if all(both) and all(item["tokens_per_step"] for item in both):
        result["training"]["tokens_per_step_ratio"] = round(both[1]["tokens_per_step"] / both[0]["tokens_per_step"], 4)
        if all(item["seconds_per_step"] for item in both):
            result["training"]["seconds_per_step_ratio"] = round(
                both[1]["seconds_per_step"]["median"] / both[0]["seconds_per_step"]["median"], 4)
    references: dict[str, dict[str, dict[str, Any]]] = {}
    for folder in sorted((out / "eval").glob("ref_*")):
        for name in EVALUATIONS:
            found = evaluation(folder / name, "classic")
            if found:
                references.setdefault(name, {})[folder.name[4:]] = found
    for name in EVALUATIONS:
        rows: list[dict[str, Any]] = []
        by_step: dict[int, dict[str, dict[str, Any]]] = {}
        for arm in ARMS:
            for folder in (out / "eval" / arm).glob(f"step_*/{name}"):
                step = folder.parent.name.split("_", 1)[1]
                if not step.isdigit():
                    continue
                found = evaluation(folder, arm)
                if found:
                    by_step.setdefault(int(step), {})[arm] = found
        for step in sorted(by_step):
            for arm in ARMS:
                if arm in by_step[step]:
                    rows.append({"adapter": arm, "step": step, **_numbers(by_step[step][arm])})
                    for reference, found in references.get(name, {}).items():
                        result["reference_pairs"].append({"evaluation": name, "reference": reference, "adapter": arm, "step": step,
                                                          "paired": paired(found["episodes"], by_step[step][arm]["episodes"])})
            if all(arm in by_step[step] for arm in ARMS):
                result["arm_pairs"].append({"evaluation": name, "step": step,
                                            "paired": paired(by_step[step][ARMS[0]]["episodes"], by_step[step][ARMS[1]]["episodes"])})
        for reference, found in references.get(name, {}).items():
            rows.append({"adapter": f"reference {reference}", "step": None, **_numbers(found)})
        result["evaluations"][name] = rows
    result["finished"] = {arm: bool(item and item["finished"]) for arm, item in zip(ARMS, both)}
    result["points_left_behind"] = {arm: left_behind(out, arm) for arm in ARMS}
    return result


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _pair_lines(pairs: Mapping[str, Any], first: str, second: str) -> list[str]:
    lines = [f"| cases | n | both | {first} only | {second} only | neither | exact two-sided p | visible from |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in GROUPS:
        if group in pairs:
            row = pairs[group]
            lines.append(f"| {group} | {row['cases']} | {row['both']} | {row['first_only']} | {row['second_only']} | {row['neither']} | "
                         f"{_cell(row['exact_two_sided_p'])} | {_cell(row['smallest_visible_difference'])} |")
    return lines


def markdown(result: Mapping[str, Any]) -> str:
    lines = ["# SFT-v2.2: the compact_v1 pass and its classic control", "",
             "Only what has finished is shown. " + ", ".join(f"{arm}: pass {'done' if done else 'not done'}" for arm, done in result["finished"].items()) + ".", "",
             "## Training", "", "| | classic | compact_v1 |", "|---|---:|---:|"]
    arms = [result["training"].get(arm) or {} for arm in ARMS]
    rows = [("steps done", "steps"), ("stops after step", "stops_after_step"), ("tokens read per step", "tokens_per_step"),
            ("train loss, last 64 steps", "train_loss_last_64_steps"), ("token accuracy, last 64 steps", "token_accuracy_last_64_steps"),
            ("gradient norm before clipping, median of the last 64 steps", "gradient_norm_median_last_64_steps"),
            ("gradient norm before clipping, largest", "gradient_norm_largest"),
            ("collapse guard events", "collapse_guard_events"), ("attention kernel", "attention"), ("recipe", "recipe")]
    for label, key in rows:
        lines.append(f"| {label} | {_cell(arms[0].get(key))} | {_cell(arms[1].get(key))} |")
    seconds = [(arm.get("seconds_per_step") or {}) for arm in arms]
    lines.append(f"| seconds per step (median) | {_cell(seconds[0].get('median'))} | {_cell(seconds[1].get('median'))} |")
    for step in sorted({int(step) for arm in arms for step in (arm.get("validation_loss") or {})}):
        values = [(arm.get("validation_loss") or {}).get(str(step)) for arm in arms]
        lines.append(f"| validation loss at step {step} | {_cell(values[0])} | {_cell(values[1])} |")
    for key, label in (("tokens_per_step_ratio", "tokens per step"), ("seconds_per_step_ratio", "seconds per step")):
        if key in result["training"]:
            lines += ["", f"compact_v1 against classic, {label}: {result['training'][key]:.3f}"]
    lines += ["", "Each arm's validation loss is on the 256 validation rows written in its own format. The seconds are comparable "
                  "only where both arms ran on the same kind of card (see the gpu-train-*.csv logs).", ""]
    for arm, steps in (result.get("points_left_behind") or {}).items():
        if steps:
            lines += [f"**{arm}: the adapter evaluated at step(s) {', '.join(str(step) for step in steps)} is not the one the pass holds at "
                      "that step now** (after a collapse the pass replayed from further back and made the step again).", ""]
    for name, rows in result["evaluations"].items():
        if not rows:
            continue
        lines += [f"## Evaluation {name}", "",
                  "| adapter | step | cases | solved | solved, old strict audit | declared resolved wrongly | healthy objects damaged | tool errors | mean actions | median prompt tokens | over the prompt limit |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            lines.append(f"| {row['adapter']} | {_cell(row['step'])} | " + " | ".join(
                _cell(row.get(key)) for key in ("cases", "solved", "strict_solved", "false_resolved", "damaged_healthy_objects", "tool_errors",
                                                 "mean_actions", "prompt_tokens_median", "prompt_limit")) + " |")
        lines.append("")
    if result["arm_pairs"]:
        lines += ["## The two arms at the same step, case by case", ""]
        for entry in result["arm_pairs"]:
            lines += [f"### {entry['evaluation']}, step {entry['step']}", ""] + _pair_lines(entry["paired"], "classic", "compact_v1") + [""]
    if result["reference_pairs"]:
        lines += ["## Against the reference adapters, case by case", ""]
        for entry in result["reference_pairs"]:
            lines += [f"### {entry['evaluation']}: {entry['adapter']} at step {entry['step']} against reference {entry['reference']}", ""]
            lines += _pair_lines(entry["paired"], f"reference {entry['reference']}", entry["adapter"]) + [""]
    if result["arm_pairs"] or result["reference_pairs"]:
        lines += ["'Visible from' is how many cases one side must solve that the other does not, with none the other way, for the test "
                  "to fall under 0.05: a smaller difference cannot be told from chance on these cases. The p-values are not corrected "
                  "for the number of comparisons.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="the cell's out folder")
    parser.add_argument("--logs", type=Path, default=None, help="the cell's logs folder (default: beside out)")
    parser.add_argument("--output-dir", type=Path, default=None, help="where to write (default: OUT/report)")
    args = parser.parse_args(argv)
    logs = args.logs or args.out.parent / "logs"
    target = args.output_dir or args.out / "report"
    result = compare(args.out, logs)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in (("report.json", json.dumps(result, indent=1, sort_keys=True) + "\n"), ("report.md", markdown(result))):
        temporary = target / f".{name}.tmp-{os.getpid()}"
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, target / name)
    print(json.dumps({"finished": result["finished"],
                      "evaluations": {name: [[row["adapter"], row["step"], row["solved"]] for row in rows]
                                      for name, rows in result["evaluations"].items()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
