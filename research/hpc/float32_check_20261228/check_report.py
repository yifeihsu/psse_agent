#!/usr/bin/env python3
"""The float32 check's readings side by side: OUT/report.md and OUT/report.json.

    check_report.py OUT --arm compact_v1 --steps 4 --smoke SMOKE --runs bf16_stock bf16_windowed float32_stock ...

A run is OUT/<name>/ as ``stage_check.sbatch`` leaves it: ``phase_<name>.json`` (written by the pass cell's
``smoke_report.py phase``) once the run has ended, and before that the trainer's state in its newest checkpoint,
so the report can be made while the job runs.  Every run trains the same rows in the same order from the same
start; the learning rate is zero at the first step, so the parameters are the same in every run at steps one and
two, and differ after that only by what a few steps of a rate below 1e-5 can move.

The report gives numbers and no verdict: the difference between the kernels in float32, and of bf16 from float32.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

#: The smoke's runs of the same steps on two cards, where the arm has them: column title -> (folder, phase).
SMOKE_RUNS = (("stock", ("{arm}_stock", "stock")), ("stock again", ("{arm}_resume", "first")), ("windowed", ("{arm}_windowed", "windowed")))


def _read(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def precision_of(name: str) -> str:
    return "float32" if name.startswith("float32_") else "bf16"


def kernel_of(name: str) -> str:
    return "windowed" if "_windowed" in name else "stock"


def title_of(name: str) -> str:
    return f"{precision_of(name)} {kernel_of(name)}" + (" again" if name.endswith("_again") else "")


def _state_steps(history: Sequence[dict[str, Any]], steps: int) -> tuple[dict[int, dict[str, Any]], dict[int, float]]:
    """A trainer state's own lines by step (loss, gradient norm, rate, tokens) and its validation losses."""
    found: dict[int, dict[str, Any]] = {}
    validation: dict[int, float] = {}
    for entry in history:
        step = int(entry.get("step") or 0)
        if "eval_loss" in entry:
            validation[step] = float(entry["eval_loss"])
        elif "loss" in entry and 1 <= step <= steps:
            found[step] = {"loss": _number(entry.get("loss")), "grad_norm": _number(entry.get("grad_norm")),
                           "learning_rate": _number(entry.get("learning_rate")), "num_tokens": _number(entry.get("num_tokens")),
                           "mean_token_accuracy": _number(entry.get("mean_token_accuracy"))}
    return found, validation


def newest_state(training: Path) -> dict[str, Any] | None:
    """The trainer's state at the end of a run, or in the newest checkpoint of one that is still running."""
    state = _read(training / "trainer_state.json")
    if state:
        return state
    best: tuple[int, dict[str, Any]] | None = None
    for folder in training.glob("checkpoint-*"):
        tail = folder.name.rsplit("-", 1)[-1]
        candidate = _read(folder / "trainer_state.json") if tail.isdigit() else None
        if candidate and (best is None or int(tail) > best[0]):
            best = (int(tail), candidate)
    return best[1] if best else None


def read_run(out: Path, name: str, steps: int) -> dict[str, Any]:
    folder = out / name
    phase = _read(folder / f"phase_{name}.json")
    state = newest_state(folder / "training") or {}
    by_step, validation = _state_steps(state.get("log_history") or [], steps)
    record: dict[str, Any] = {"name": name, "title": title_of(name), "precision": precision_of(name), "kernel": kernel_of(name),
                              "state": "no record yet", "steps": by_step, "validation_loss": validation}
    if phase:
        record.update({
            "state": "ended" if phase.get("ok") else "ended without a good record", "exit_code": phase.get("exit_code"),
            "reached_step": phase.get("reached_step"), "seconds_per_step_median": phase.get("seconds_per_step_median"),
            "seconds_per_step_of_the_loop": phase.get("seconds_per_step_of_the_loop"), "peak_card_mib": phase.get("peak_card_mib"),
            "kernel_calls": phase.get("kernel_calls"), "reload_check_passed": phase.get("reload_check_passed"),
        })
        for entry in phase.get("steps") or []:
            step = int(entry["step"])
            by_step.setdefault(step, {}).update({key: entry.get(key) for key in ("loss", "grad_norm", "learning_rate") if entry.get(key) is not None})
            by_step[step]["seconds"] = entry.get("seconds")
        for step, value in (phase.get("validation_loss") or {}).items():
            validation[int(step)] = float(value)
    elif by_step:
        record["state"] = f"running, {max(by_step)} of {steps} steps logged"
        record["reached_step"] = max(by_step)
    return record


def read_smoke(smoke: Path | None, arm: str, steps: int) -> dict[str, dict[int, dict[str, Any]]]:
    """The smoke's two-card runs of the same steps: title -> step -> loss and gradient norm."""
    found: dict[str, dict[int, dict[str, Any]]] = {}
    if smoke is None:
        return found
    for title, (folder, phase) in SMOKE_RUNS:
        record = _read(smoke / folder.format(arm=arm) / f"phase_{phase}.json")
        if not record:
            continue
        by_step = {int(entry["step"]): {"loss": entry.get("loss"), "grad_norm": entry.get("grad_norm")}
                   for entry in record.get("steps") or [] if 1 <= int(entry["step"]) <= steps}
        if by_step:
            found[title] = by_step
    return found


def _cell(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}g}" if abs(value) >= 1e4 or (value != 0 and abs(value) < 1e-3) else f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def compare(first: dict[str, Any] | None, second: dict[str, Any] | None, steps: int) -> dict[str, Any] | None:
    """``second`` against ``first`` over the steps both have: loss differences, and gradient norms as a ratio."""
    if not first or not second:
        return None
    loss: dict[int, float] = {}
    ratio: dict[int, float] = {}
    for step in range(1, steps + 1):
        a, b = first["steps"].get(step) or {}, second["steps"].get(step) or {}
        if a.get("loss") is not None and b.get("loss") is not None:
            loss[step] = b["loss"] - a["loss"]
        if a.get("grad_norm") and b.get("grad_norm"):
            ratio[step] = b["grad_norm"] / a["grad_norm"]
    if not loss and not ratio:
        return None
    absolute = [abs(value) for value in loss.values()]
    return {"of": second["name"], "against": first["name"], "loss_difference": loss, "grad_norm_ratio": ratio,
            "largest_loss_difference": max(absolute) if absolute else None,
            "median_loss_difference": statistics.median(absolute) if absolute else None,
            "largest_grad_norm_ratio": max(ratio.values()) if ratio else None,
            "smallest_grad_norm_ratio": min(ratio.values()) if ratio else None}


PAIRS = (("float32_stock", "float32_windowed", "float32: windowed against stock (the kernel alone)"),
         ("float32_stock", "bf16_stock", "stock kernel: bf16 against float32"),
         ("float32_windowed", "bf16_windowed", "windowed kernel: bf16 against float32"),
         ("bf16_stock", "bf16_stock_again", "bf16 stock against itself (a second run)"),
         ("bf16_stock", "bf16_windowed", "bf16: windowed against stock (what the smoke compared)"))


def build(out: Path, runs: Sequence[str], *, arm: str, steps: int, smoke: Path | None) -> dict[str, Any]:
    records = {name: read_run(out, name, steps) for name in runs}
    comparisons = []
    for first, second, title in PAIRS:
        found = compare(records.get(first), records.get(second), steps)
        if found:
            comparisons.append({"title": title, **found})
    cards = (out / "cards.txt").read_text(encoding="utf-8", errors="replace").splitlines() if (out / "cards.txt").is_file() else []
    return {"arm": arm, "steps": steps, "runs": records, "comparisons": comparisons, "smoke": read_smoke(smoke, arm, steps),
            "cards": sorted(set(line.strip() for line in cards if line.strip())),
            "stack": (out / "stack.txt").read_text(encoding="utf-8").strip() if (out / "stack.txt").is_file() else None,
            "kernel_self_check": "passed" if (out / "kernel_selfcheck.txt").is_file() else "failed" if (out / "kernel_selfcheck.failed").is_file() else "not run"}


def markdown(result: dict[str, Any]) -> str:
    runs, steps = result["runs"], result["steps"]
    names = list(runs)
    lines = [f"# Float32 check of the attention kernels ({result['arm']}, the smoke's rows, one card)", "",
             "Every run trains the same rows in the same order from the same start, four rows a step. The learning rate is "
             "zero at step one, so at steps one and two the parameters are the same in every run.", ""]
    if result["cards"]:
        lines += ["Card: " + "; ".join(result["cards"]) + ".", ""]
    lines += [f"The windowed kernel's own check on this card: {result['kernel_self_check']}.", "",
              "| run | state | reached | seconds a step (median) | of the whole loop | peak card MiB | kernel calls (windowed / stock) |",
              "|---|---|---:|---:|---:|---|---|"]
    for name in names:
        record = runs[name]
        calls = record.get("kernel_calls") or {}
        peak = ", ".join(_cell(value) for value in (record.get("peak_card_mib") or {}).values()) or "-"
        lines.append(f"| {record['title']} | {record['state']} | {_cell(record.get('reached_step'))} of {steps} | "
                     f"{_cell(record.get('seconds_per_step_median'))} | {_cell(record.get('seconds_per_step_of_the_loop'))} | {peak} | "
                     f"{(str(calls.get('windowed')) + ' / ' + str(calls.get('stock'))) if calls else '-'} |")
    smoke = result["smoke"]
    for key, heading, digits in (("loss", "Loss of a step", 6), ("grad_norm", "Gradient norm before clipping", 5)):
        extra = [title for title in smoke] if key == "grad_norm" else []
        lines += ["", f"## {heading}", "",
                  "| step | rate | " + " | ".join(runs[name]["title"] for name in names)
                  + "".join(f" | smoke, two cards: {title}" for title in extra) + " |",
                  "|---:|---:|" + "---:|" * (len(names) + len(extra))]
        for step in range(1, steps + 1):
            rate = next((runs[name]["steps"][step].get("learning_rate") for name in names if step in runs[name]["steps"]), None)
            row = [_cell((runs[name]["steps"].get(step) or {}).get(key), digits) for name in names]
            row += [_cell((smoke[title].get(step) or {}).get(key), digits) for title in extra]
            lines.append(f"| {step} | {_cell(rate)} | " + " | ".join(row) + " |")
    validations = sorted({step for name in names for step in runs[name]["validation_loss"]})
    if validations:
        lines += ["", "## Validation loss", "", "| after step | " + " | ".join(runs[name]["title"] for name in names) + " |",
                  "|---:|" + "---:|" * len(names)]
        for step in validations:
            lines.append(f"| {step} | " + " | ".join(_cell(runs[name]["validation_loss"].get(step), 6) for name in names) + " |")
    if result["comparisons"]:
        lines += ["", "## One run against another", "",
                  "A loss difference is the second run's loss minus the first's; a gradient norm ratio the second's over the first's.", "",
                  "| comparison | loss difference by step | largest | median | gradient norm ratio by step |", "|---|---|---:|---:|---|"]
        for found in result["comparisons"]:
            by_step = ", ".join(f"{step}: {value:+.2e}" for step, value in sorted(found["loss_difference"].items()))
            ratios = ", ".join(f"{step}: {value:.4g}" for step, value in sorted(found["grad_norm_ratio"].items()))
            lines.append(f"| {found['title']} | {by_step or '-'} | {_cell(found['largest_loss_difference'], 3)} | "
                         f"{_cell(found['median_loss_difference'], 3)} | {ratios or '-'} |")
    tokens = [[(runs[name]["steps"].get(step) or {}).get("num_tokens") for step in range(1, steps + 1)] for name in names]
    if any(value is not None for row in tokens for value in row):
        lines += ["", "Tokens the trainer counted to each step, by run (the same rows give the same counts): "
                  + "; ".join(f"{runs[name]['title']} {', '.join(_cell(value) for value in row)}" for name, row in zip(names, tokens)) + "."]
    if result["stack"]:
        lines += ["", f"Stack: {result['stack']}."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", default="compact_v1")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--smoke", type=Path, default=None)
    parser.add_argument("--runs", nargs="+", default=["bf16_stock", "bf16_windowed", "float32_stock", "float32_windowed", "bf16_stock_again"])
    args = parser.parse_args(argv)
    result = build(args.out, args.runs, arm=args.arm, steps=args.steps, smoke=args.smoke)
    _write(args.out / "report.json", json.dumps(result, indent=1, sort_keys=True) + "\n")
    _write(args.out / "report.md", markdown(result))
    print(json.dumps({name: record["state"] for name, record in result["runs"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
