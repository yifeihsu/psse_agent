#!/usr/bin/env python3
"""What the rehearsal of a change of attention kernel at a resume found: OUT/report.md, report.json, rehearsal.ok.

    rehearsal_report.py OUT --arm compact_v1 --half 4 --steps 8 --kernel-file OUT/pass_kernel.txt [--smoke SMOKE]

The rehearsal job (``stage_rehearsal.sbatch``) leaves three trainer runs, each with the record the pass cell's
``smoke_report.py phase`` writes:

    switched/phase_first.json        steps 1 to HALF with the stock kernel, from the base model
    switched/phase_resumed.json      the same folder, started again from the checkpoint of step HALF after the kernel
                                     file was rewritten: steps HALF+1 to STEPS with the windowed kernel
    reference/phase_reference.json   a copy of the folder as "first" left it, started again with the stock kernel

``rehearsal.ok`` is written when every check below holds, and removed when one does not.  The checks are of the
mechanics of the change: the next start went on from the right step with the windowed kernel, with the schedule and
Adam's state carried over, to an adapter that passed the trainer's own reload check.  A reading that is missing
counts as a failure.

The losses are shown step by step and held to one coarse line only (``GROSS_LOSS_GAP``).  That line is not a bound
on noise: in bf16 the two kernels differed by up to 0.131 on a step at identical parameters in the pass cell's
smoke, and the stock kernel from itself by up to 0.062 once two runs had taken different steps.  A kernel that
computed something else would be whole units away.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

#: A step of the resumed run may differ from the reference's same step by this much (see the module's text).
GROSS_LOSS_GAP = 0.5
#: The smoke's runs of the same rows on two cards, where the arm has them: column title -> (folder, phase).
SMOKE_RUNS = (("stock", ("{arm}_stock", "stock")), ("windowed", ("{arm}_windowed", "windowed")),
              ("stock, resumed", ("{arm}_resume", "resumed")))


def _read(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def by_step(record: dict[str, Any] | None, key: str) -> dict[int, float]:
    found: dict[int, float] = {}
    for step in (record or {}).get("steps") or []:
        value = step.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            found[int(step["step"])] = float(value)
    return found


def adam_steps(checkpoint: Path) -> list[int] | None:
    """The step counts Adam holds for its parameters in a saved optimizer (None where it cannot be read)."""
    try:
        import torch

        state = torch.load(str(checkpoint / "optimizer.pt"), map_location="cpu", weights_only=False)
        counts = {int(round(float(entry["step"]))) for entry in state["state"].values() if "step" in entry}
    except Exception:
        return None
    return sorted(counts) or None


def _what(record: dict[str, Any] | None) -> str:
    if not record:
        return "no record"
    steps = [step["step"] for step in record.get("steps") or []]
    span = f"steps {steps[0]} to {steps[-1]}" if steps else "no step"
    return (f"{span}, reached step {record.get('reached_step')}, trainer exit {record.get('exit_code')}, "
            f"kernel {record.get('kernel')}, adapter {'written' if record.get('adapter_written') else 'not written'}")


def _check(name: str, holds: Any, found: str) -> dict[str, Any]:
    return {"check": name, "holds": bool(holds), "found": found}


def build(out: Path, *, arm: str, half: int, steps: int, kernel_file: Path, smoke: Path | None) -> dict[str, Any]:
    first = _read(out / "switched" / "phase_first.json")
    resumed = _read(out / "switched" / "phase_resumed.json")
    reference = _read(out / "reference" / "phase_reference.json")
    own = list(range(half + 1, steps + 1))
    try:
        named = kernel_file.read_text(encoding="utf-8").strip()
    except OSError:
        named = None
    checks: list[dict[str, Any]] = []

    selfcheck = (out / "kernel_selfcheck.txt").is_file()
    checks.append(_check("the windowed kernel passed its own check on this card", selfcheck,
                         "kernel_selfcheck.txt is there" if selfcheck else "no kernel_selfcheck.txt"))
    checks.append(_check(
        f"the first link trained steps 1 to {half} with the stock kernel",
        first and first.get("ok") and first.get("exit_code") == 0 and first.get("kernel") == "stock"
        and not first.get("kernel_calls") and sorted(by_step(first, "loss")) == list(range(1, half + 1)), _what(first)))
    checks.append(_check(
        f"the next start went on from step {half} and trained steps {half + 1} to {steps}",
        resumed and resumed.get("ok") and resumed.get("exit_code") == 0 and sorted(by_step(resumed, "loss")) == own, _what(resumed)))
    calls = (resumed or {}).get("kernel_calls") or {}
    checks.append(_check(
        "that start computed its sliding layers with the windowed kernel, the one the kernel file names",
        resumed and resumed.get("kernel") == "sdpa_windowed" and (calls.get("windowed") or 0) > 0 and named == "sdpa_windowed",
        f"the kernel file names {named}; calls computed over the window {calls.get('windowed')}, by the stock function {calls.get('stock')}"))
    checks.append(_check(
        "its adapter passed the trainer's reload check",
        resumed and resumed.get("adapter_written") and resumed.get("reload_check_passed") is True,
        f"reload check passed: {(resumed or {}).get('reload_check_passed')}"))
    checks.append(_check(
        "the reference went on from the same checkpoint with the stock kernel",
        reference and reference.get("ok") and reference.get("exit_code") == 0 and reference.get("kernel") == "stock"
        and not reference.get("kernel_calls") and sorted(by_step(reference, "loss")) == own, _what(reference)))

    rate_first, rate_resumed, rate_reference = (by_step(record, "learning_rate") for record in (first, resumed, reference))
    same_rates = all(step in rate_resumed and step in rate_reference
                     and math.isclose(rate_resumed[step], rate_reference[step], rel_tol=1e-6, abs_tol=1e-12) for step in own)
    rising = half in rate_first and (half + 1) in rate_resumed and rate_resumed[half + 1] > rate_first[half]
    checks.append(_check(
        "the learning rate goes on along the schedule",
        same_rates and rising,
        f"step {half}: {rate_first.get(half)}; step {half + 1}: {rate_resumed.get(half + 1)} with the windowed kernel, "
        f"{rate_reference.get(half + 1)} in the reference"))

    adam = {"at the change": adam_steps(out / "switched" / "training" / f"checkpoint-{half}"),
            "after the windowed steps": adam_steps(out / "switched" / "training" / f"checkpoint-{steps}"),
            "after the reference's steps": adam_steps(out / "reference" / "training" / f"checkpoint-{steps}")}
    checks.append(_check(
        "Adam's state was carried over the change (its step count is the pass's)",
        adam["at the change"] == [half] and adam["after the windowed steps"] == [steps],
        "; ".join(f"{where}: {found if found is not None else 'not read'}" for where, found in adam.items())))

    loss_resumed, loss_reference = by_step(resumed, "loss"), by_step(reference, "loss")
    gaps = {step: abs(loss_resumed[step] - loss_reference[step]) for step in own if step in loss_resumed and step in loss_reference}
    checks.append(_check(
        f"no step's loss is more than {GROSS_LOSS_GAP} from the reference's",
        len(gaps) == len(own) and max(gaps.values()) <= GROSS_LOSS_GAP,
        f"largest difference {max(gaps.values()):.4f}" if gaps else "no step to compare"))

    context: dict[str, dict[str, Any] | None] = {}
    if smoke is not None:
        for title, (folder, phase) in SMOKE_RUNS:
            context[title] = _read(smoke / folder.format(arm=arm) / f"phase_{phase}.json")
    runs = {"first": first, "resumed": resumed, "reference": reference}
    try:
        cards = sorted(set((out / "cards.txt").read_text(encoding="utf-8").splitlines()))
    except OSError:
        cards = []
    return {
        "passed": all(entry["holds"] for entry in checks), "checks": checks, "arm": arm, "half": half, "steps": steps,
        "kernel_file": str(kernel_file), "kernel_named": named, "cards": cards, "adam_steps": adam,
        "loss_gap": {str(step): round(gap, 6) for step, gap in gaps.items()},
        "runs": {name: record for name, record in runs.items()},
        "smoke": {title: {"loss": {str(step): value for step, value in by_step(record, "loss").items()},
                          "grad_norm": {str(step): value for step, value in by_step(record, "grad_norm").items()}}
                  for title, record in context.items() if record},
    }


def _cell(value: float | None, digits: int) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _steps_table(result: dict[str, Any], key: str, digits: int) -> list[str]:
    runs, half, steps = result["runs"], result["half"], result["steps"]
    first, resumed, reference = (by_step(runs[name], key) for name in ("first", "resumed", "reference"))
    smoke = result["smoke"]
    titles = [f"smoke, two cards: {title}" for title in smoke]
    lines = ["| step | first link, stock | next start, windowed | reference, stock |"
             + ("" if key != "loss" else " difference |") + "".join(f" {title} |" for title in titles),
             "|---:|---:|---:|---:|" + ("" if key != "loss" else "---:|") + "---:|" * len(titles)]
    for step in range(1, steps + 1):
        gap = result["loss_gap"].get(str(step)) if key == "loss" else None
        row = [str(step), _cell(first.get(step), digits), _cell(resumed.get(step), digits), _cell(reference.get(step), digits)]
        if key == "loss":
            row.append(_cell(gap, 4))
        row += [_cell(smoke[title][key].get(str(step)), digits) for title in smoke]
        lines.append("| " + " | ".join(row) + " |")
    return lines + [f"Steps {half + 1} to {steps} are the ones after the change."]


def markdown(result: dict[str, Any]) -> str:
    half, steps = result["half"], result["steps"]
    lines = [
        "# Rehearsal of a change of attention kernel at a resume", "",
        f"Arm {result['arm']}, one card, four rows a step; the kernel file is rewritten after step {half}.",
        "Card: " + ("; ".join(result["cards"]) if result["cards"] else "not recorded") + ".", "",
        "## Mechanics: " + ("every check holds" if result["passed"] else "NOT every check holds"), "",
        "| check | holds | found |", "|---|---|---|"]
    lines += [f"| {entry['check']} | {'yes' if entry['holds'] else 'NO'} | {entry['found']} |" for entry in result["checks"]]
    lines += ["", "## Loss of a step", ""] + _steps_table(result, "loss", 6)
    lines += ["", "## Gradient norm before clipping", ""] + _steps_table(result, "grad_norm", 1)
    lines += ["", "## Learning rate, time and memory", "",
              "| run | kernel | steps | rate of its first step | seconds a step, median | peak card memory, MiB | validation loss |",
              "|---|---|---|---:|---:|---:|---|"]
    for name, title in (("first", "first link"), ("resumed", "next start"), ("reference", "reference")):
        record = result["runs"][name] or {}
        own = [step["step"] for step in record.get("steps") or []]
        rates = by_step(record, "learning_rate")
        peak = max((record.get("peak_card_mib") or {}).values(), default=None)
        validation = ", ".join(f"step {step}: {value:.4f}" for step, value in sorted((record.get("validation_loss") or {}).items(), key=lambda item: int(item[0])))
        span = f"{own[0]} to {own[-1]}" if own else "none"
        first_rate = f"{rates[own[0]]:.4g}" if own and own[0] in rates else ""
        lines.append(f"| {title} | {record.get('kernel', '')} | {span} | {first_rate} | "
                     f"{_cell(record.get('seconds_per_step_median'), 1)} | {_cell(peak, 0)} | {validation} |")
    lines += ["",
              "What this does not show: two cards, the pass's own rows, or a change later in a pass than its first steps "
              f"(the rate is below 1e-5 here).  The line on the losses ({GROSS_LOSS_GAP}) is coarse on purpose: see the "
              "report's source for the differences measured between two runs of the same steps.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", default="compact_v1")
    parser.add_argument("--half", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--kernel-file", type=Path, default=None)
    parser.add_argument("--smoke", type=Path, default=None)
    args = parser.parse_args(argv)
    kernel_file = args.kernel_file or args.out / "pass_kernel.txt"
    result = build(args.out, arm=args.arm, half=args.half, steps=args.steps, kernel_file=kernel_file, smoke=args.smoke)
    result["written_at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write(args.out / "report.json", json.dumps(result, indent=1, sort_keys=True) + "\n")
    _write(args.out / "report.md", markdown(result))
    marker = args.out / "rehearsal.ok"
    if result["passed"]:
        _write(marker, f"every check of the rehearsal holds, {result['written_at']}, job {os.environ.get('SLURM_JOB_ID', 'manual')}\n")
    else:
        marker.unlink(missing_ok=True)
        failed = [entry["check"] for entry in result["checks"] if not entry["holds"]]
        print("the rehearsal did not pass: " + "; ".join(failed), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
