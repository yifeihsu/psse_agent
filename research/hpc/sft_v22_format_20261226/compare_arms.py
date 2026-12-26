#!/usr/bin/env python3
"""The two arms of the prompt-format experiment side by side, from whatever has finished.

    python research/hpc/sft_v22_format_20261226/compare_arms.py --out OUT [--output-dir OUT/comparison] [--logs LOGS]

For each arm (``classic``, ``compact_v1``) it reads the pilot's receipt and trainer state
(``OUT/pilot_<arm>``), the times its checkpoints appeared (``LOGS/progress-train-pilot-<arm>-*.csv``) and its
evaluations (``OUT/eval_<name>_<arm>/evaluation.json``), and writes ``comparison.json`` and ``comparison.md``:

* training: the validation loss at every validation step, the tokens a step read, the seconds a step took;
* every evaluation: what each arm solved, and the two arms case by case (both, one only, neither) with the exact
  two-sided McNemar test on the cases only one arm solved, overall and for the conventional compound classes.

Both arms saw the same samples in the same order, so the differences are the prompt format's, up to the noise of one
run on one set of cases.  This file reports the numbers and says how small a difference the paired test can see; it
draws no conclusion.  Standard library only.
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
    """Exact two-sided p of the cases only one arm solved; ``None`` where there is none."""
    total = first_only + second_only
    if total == 0:
        return None
    tail = sum(math.comb(total, k) for k in range(min(first_only, second_only) + 1))
    return min(1.0, 2.0 * tail / 2 ** total)


def smallest_visible_difference(cases: int, level: float = 0.05) -> int:
    """How many cases one arm must solve that the other does not, with none the other way, for the test to reach ``level``."""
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
    for name in sorted(glob.glob(str(logs / f"progress-train-pilot-{arm}-*.csv"))):
        samples = []
        for line in Path(name).read_text(encoding="utf-8", errors="replace").splitlines():
            moment, _, step = line.partition(",")
            if moment.strip().isdigit() and step.strip().isdigit():
                samples.append((float(moment), int(step)))
        if samples:
            runs.append(samples)
    return runs


def training(out: Path, logs: Path, arm: str) -> dict[str, Any] | None:
    receipt = _read(out / f"pilot_{arm}" / "pilot.done")
    state = _read(out / f"pilot_{arm}" / "training" / "trainer_state.json")
    if receipt is None and state is None:
        return None
    history = (state or {}).get("log_history") or []
    losses = [entry["loss"] for entry in history if "loss" in entry]
    accuracy = [entry["mean_token_accuracy"] for entry in history if "mean_token_accuracy" in entry]
    tokens = [entry["num_tokens"] for entry in history if "num_tokens" in entry]
    seconds = [value for run in _progress(logs, arm)
               for value in step_seconds(run, save_steps=int((state or {}).get("save_steps") or 8),
                                         eval_steps=int((state or {}).get("eval_steps") or 128))]
    steps = int((state or {}).get("global_step") or 0)
    return {
        "finished": receipt is not None, "steps": steps, "pass_steps": (state or {}).get("max_steps"),
        "validation_loss": {str(entry["step"]): entry["eval_loss"] for entry in history if "eval_loss" in entry},
        "train_loss_last_64_steps": round(statistics.mean(losses[-64:]), 4) if losses else None,
        "token_accuracy_last_64_steps": round(statistics.mean(accuracy[-64:]), 4) if accuracy else None,
        "tokens_read": tokens[-1] if tokens else None,
        "tokens_per_step": round(tokens[-1] / steps) if tokens and steps else None,
        "seconds_per_step": {"median": round(statistics.median(seconds), 1), "intervals": len(seconds)} if seconds else None,
        "attention": (receipt or {}).get("attention"), "source_commit": (receipt or {}).get("source_commit"),
    }


def evaluation(out: Path, name: str, arm: str) -> dict[str, Any] | None:
    payload = _read(out / f"eval_{name}_{arm}" / "evaluation.json")
    if payload is None:
        return None
    if (payload.get("settings") or {}).get("prompt_format", "classic") != arm:
        raise SystemExit(f"eval_{name}_{arm} was prompted in {(payload.get('settings') or {}).get('prompt_format', 'classic')}, not in {arm}")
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
    """The two arms' episodes case by case: ``first`` is the classic arm, ``second`` the other."""
    def table(cases: Sequence[str]) -> dict[str, Any]:
        both = sum(first[case]["solved"] and second[case]["solved"] for case in cases)
        first_only = sum(first[case]["solved"] and not second[case]["solved"] for case in cases)
        second_only = sum(second[case]["solved"] and not first[case]["solved"] for case in cases)
        return {"cases": len(cases), "both": both, "classic_only": first_only, "compact_only": second_only,
                "neither": len(cases) - both - first_only - second_only, "net_for_compact": second_only - first_only,
                "exact_two_sided_p": mcnemar(first_only, second_only),
                "smallest_visible_difference": smallest_visible_difference(len(cases)) if cases else None}

    common = [case for case in first if case in second]
    out = {"all": table(common), "cases_in_one_arm_only": len(set(first) ^ set(second))}
    for group in ("conventional compound", "conventional single and clean", "with a disturbance"):
        cases = [case for case in common if class_group(first[case]["class"]) == group]
        if cases:
            out[group] = table(cases)
    out["classic_only_cases"] = sorted(case for case in common if first[case]["solved"] and not second[case]["solved"])
    out["compact_only_cases"] = sorted(case for case in common if second[case]["solved"] and not first[case]["solved"])
    return out


def compare(out: Path, logs: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": list(ARMS), "training": {}, "evaluations": {}}
    for arm in ARMS:
        result["training"][arm] = training(out, logs, arm)
    both = [result["training"][arm] for arm in ARMS]
    if all(both) and all(item["tokens_per_step"] for item in both):
        result["training"]["tokens_per_step_ratio"] = round(both[1]["tokens_per_step"] / both[0]["tokens_per_step"], 4)
        if all(item["seconds_per_step"] for item in both):
            result["training"]["seconds_per_step_ratio"] = round(
                both[1]["seconds_per_step"]["median"] / both[0]["seconds_per_step"]["median"], 4)
    for name in EVALUATIONS:
        arms = {arm: evaluation(out, name, arm) for arm in ARMS}
        entry: dict[str, Any] = {arm: ({key: value for key, value in found.items() if key != "episodes"} if found else None)
                                 for arm, found in arms.items()}
        if all(arms.values()):
            entry["paired"] = paired(arms[ARMS[0]]["episodes"], arms[ARMS[1]]["episodes"])
        result["evaluations"][name] = entry
    result["complete"] = all(item and item["finished"] for item in both) and all(
        "paired" in entry for entry in result["evaluations"].values())
    return result


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def markdown(result: Mapping[str, Any]) -> str:
    lines = ["# Prompt format: classic against compact_v1, the same samples in the same order", ""]
    if not result["complete"]:
        lines += ["**Not complete.** Only what has finished is shown.", ""]
    lines += ["## Training", "", "| | classic | compact_v1 |", "|---|---:|---:|"]
    arms = [result["training"].get(arm) or {} for arm in ARMS]
    rows = [("steps done", "steps"), ("tokens read per step", "tokens_per_step"), ("train loss, last 64 steps", "train_loss_last_64_steps"),
            ("token accuracy, last 64 steps", "token_accuracy_last_64_steps"), ("attention kernel", "attention")]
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
    lines += ["", "The seconds are comparable only where both arms ran on the same kind of card (see the gpu-train-*.csv logs).", ""]
    for name, entry in result["evaluations"].items():
        lines += [f"## Evaluation {name}", "", "| | classic | compact_v1 |", "|---|---:|---:|"]
        for label, key in (("cases", "cases"), ("solved", "solved"), ("solved, old strict audit", "strict_solved"),
                           ("declared resolved wrongly", "false_resolved"), ("healthy objects damaged", "damaged_healthy_objects"),
                           ("tool errors", "tool_errors"), ("mean actions", "mean_actions"), ("median prompt tokens", "prompt_tokens_median"),
                           ("episodes over the prompt limit", "prompt_limit")):
            lines.append(f"| {label} | {_cell((entry.get(ARMS[0]) or {}).get(key))} | {_cell((entry.get(ARMS[1]) or {}).get(key))} |")
        pairs = entry.get("paired")
        if pairs:
            lines += ["", "| cases | n | both | classic only | compact only | neither | exact two-sided p | visible from |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for group in ("all", "conventional compound", "conventional single and clean", "with a disturbance"):
                if group in pairs:
                    row = pairs[group]
                    lines.append(f"| {group} | {row['cases']} | {row['both']} | {row['classic_only']} | {row['compact_only']} | {row['neither']} | "
                                 f"{_cell(row['exact_two_sided_p'])} | {_cell(row['smallest_visible_difference'])} |")
            lines += ["", "'Visible from' is how many cases one arm must solve that the other does not, with none the other way, "
                          "for the test to fall under 0.05: a smaller difference cannot be told from chance on these cases."]
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="the cell's out folder")
    parser.add_argument("--logs", type=Path, default=None, help="the cell's logs folder (default: beside out)")
    parser.add_argument("--output-dir", type=Path, default=None, help="where to write (default: OUT/comparison)")
    args = parser.parse_args(argv)
    logs = args.logs or args.out.parent / "logs"
    target = args.output_dir or args.out / "comparison"
    result = compare(args.out, logs)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in (("comparison.json", json.dumps(result, indent=1, sort_keys=True) + "\n"), ("comparison.md", markdown(result))):
        temporary = target / f".{name}.tmp-{os.getpid()}"
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, target / name)
    print(json.dumps({"complete": result["complete"],
                      "evaluations": {name: {arm: (entry.get(arm) or {}).get("solved") for arm in ARMS}
                                      for name, entry in result["evaluations"].items()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
