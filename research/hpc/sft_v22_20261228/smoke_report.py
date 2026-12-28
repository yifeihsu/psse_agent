#!/usr/bin/env python3
"""What the smoke of the SFT-v2.2 cell found, and the attention kernel it chooses for the passes.

    smoke_report.py phase FOLDER --arm A --name N --kernel K --stop S --exit-code RC [--first-step F]
        one trainer run of the smoke -> FOLDER/phase_<N>.json
    smoke_report.py decide SMOKE --arms classic compact_v1 --beta2 0.99 --warmup 128 --learning-rate 1e-4
        every phase side by side -> SMOKE/smoke.json, smoke.md, kernel.txt, and smoke.done when the smoke passed

The smoke runs the pass's own trainer call on 32 rows of each arm, eight optimizer steps, on two cards:

    <arm>_stock      eight steps with the stock attention, from the base model, to the adapter and its reload check
    <arm>_windowed   the same eight steps with the windowed kernel
    <arm>_resume     (the main arm) four steps, a stop, then a start that resumes from the checkpoint to step eight

At the first eight steps of the schedule the learning rate is at most 8/128 of its peak, so the adapter has hardly
moved and every run reads nearly the base model's loss on the same rows: two runs that compute the same function
agree step by step.  The resumed run against the stock one gives the size of the disagreement between two runs of
the same computation; the windowed one is held to that.

The smoke passes when every arm's stock run and the resumed run reached step eight with finite losses, wrote their
adapters, and the optimizer that was saved holds the recipe's beta2.  The windowed kernel is chosen for the passes
when it passed its own check against the stock attention on random states, and on every arm its run reached step
eight, its losses agree with the stock run's within the tolerance, and its median step took less than 0.9 of the
stock one's.  Otherwise the passes train with the stock kernel.  Either way both arms get the same kernel.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

STAMPED = re.compile(r"^\s*(\d+\.\d+) (.*)$")
RECORD = re.compile(r"\{[^{}]*\}")
CALLS = re.compile(r"\[windowed attention\] (\d+) calls computed over the window, (\d+) by the stock function")
#: Losses of two runs of the same rows may differ by this much before the kernel is held responsible.
LOSS_TOLERANCE_FLOOR = 0.02
SPEED_RATIO_NEEDED = 0.9


def number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=1, sort_keys=True) + "\n"
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def stamped_steps(log: Path) -> tuple[list[float], dict[str, int] | None]:
    """The moments (seconds since the run's start) at which the trainer logged its optimizer steps, in order."""
    moments, calls = [], None
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], None
    for line in lines:
        stamped = STAMPED.match(line)
        if not stamped:
            continue
        at, text = float(stamped.group(1)), stamped.group(2)
        found = CALLS.search(text)
        if found:
            calls = {"windowed": int(found.group(1)), "stock": int(found.group(2))}
        for piece in RECORD.findall(text):
            try:
                record = ast.literal_eval(piece)
            except (ValueError, SyntaxError):
                continue
            if isinstance(record, dict) and "loss" in record and "grad_norm" in record and "eval_loss" not in record:
                moments.append(at)
    return moments, calls


def peak_card_mib(csv: Path) -> dict[str, float]:
    memory: dict[str, float] = {}
    try:
        lines = csv.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and number(fields[2]) is not None:
            memory[fields[1]] = max(memory.get(fields[1], 0.0), float(fields[2]))
    return {card: memory[card] for card in sorted(memory)}


def saved_betas(checkpoint: Path) -> list[float] | None:
    """Adam's betas as the saved optimizer holds them (None where torch or the file is not there)."""
    try:
        import torch

        state = torch.load(str(checkpoint / "optimizer.pt"), map_location="cpu", weights_only=False)
        return [float(value) for value in state["param_groups"][0]["betas"]]
    except Exception:
        return None


def phase(folder: Path, *, arm: str, name: str, kernel: str, stop: int, exit_code: int, first_step: int = 1) -> dict[str, Any]:
    """One trainer run: the steps it logged (``first_step`` is the first step this run trained itself)."""
    training = folder / "training"
    state = _read(training / "trainer_state.json") or _read(training / f"checkpoint-{stop}" / "trainer_state.json") or {}
    history = state.get("log_history") or []
    moments, calls = stamped_steps(folder / f"trainer_{name}.log")
    own = [entry for entry in history if "loss" in entry and "eval_loss" not in entry and first_step <= int(entry.get("step") or 0) <= stop]
    steps = []
    for index, entry in enumerate(own):
        # The moments are those of this run's own steps, in order; the first has no step before it to be timed from.
        seconds = round(moments[index] - moments[index - 1], 3) if 0 < index < len(moments) and len(moments) == len(own) else None
        steps.append({"step": int(entry["step"]), "loss": number(entry.get("loss")), "grad_norm": number(entry.get("grad_norm")),
                      "learning_rate": number(entry.get("learning_rate")), "seconds": seconds})
    run = _read(training / "research_run.json") or {}
    reached = int(state.get("global_step") or 0)
    losses = [step["loss"] for step in steps]
    adapter = training / "lora" / "adapter_model.safetensors"
    timed = [step["seconds"] for step in steps if step["seconds"]]
    record = {
        "arm": arm, "name": name, "kernel": kernel, "stop": stop, "first_step": first_step, "exit_code": exit_code,
        "reached_step": reached, "steps": steps,
        "validation_loss": {str(entry["step"]): entry["eval_loss"] for entry in history if "eval_loss" in entry},
        "seconds_per_step_median": round(statistics.median(timed), 3) if timed else None,
        "peak_card_mib": peak_card_mib(folder / f"gpu_{name}.csv"),
        "kernel_calls": calls,
        "betas": saved_betas(training / f"checkpoint-{stop}"),
        "adapter_written": adapter.is_file() and adapter.stat().st_size > 0,
        "reload_check_passed": run.get("passed") if run else None,
        "adapter_reloaded": (run.get("reload") or {}).get("adapter_reloaded") if run else None,
    }
    record["ok"] = bool(
        reached == stop and len(steps) == stop - first_step + 1
        and all(loss is not None and math.isfinite(loss) for loss in losses)
        and record["adapter_written"]
    )
    _write(folder / f"phase_{name}.json", record)
    return record


def _losses(record: dict[str, Any] | None) -> dict[int, float]:
    return {step["step"]: step["loss"] for step in (record or {}).get("steps", []) if step["loss"] is not None}


def largest_difference(first: dict[int, float], second: dict[int, float]) -> float | None:
    common = sorted(set(first) & set(second))
    return round(max(abs(first[step] - second[step]) for step in common), 6) if common else None


def decide(smoke: Path, arms: Sequence[str], *, beta2: float, warmup: int, learning_rate: float) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": {}, "problems": [], "recipe": {"beta2": beta2, "warmup_steps": warmup, "learning_rate": learning_rate}}
    self_check = (smoke / "kernel_selfcheck.txt").is_file()
    result["kernel_self_check_passed"] = self_check
    spreads = []
    for arm in arms:
        stock = _read(smoke / f"{arm}_stock" / "phase_stock.json")
        windowed = _read(smoke / f"{arm}_windowed" / "phase_windowed.json")
        first = _read(smoke / f"{arm}_resume" / "phase_first.json")
        resumed = _read(smoke / f"{arm}_resume" / "phase_resumed.json")
        entry: dict[str, Any] = {"stock": stock, "windowed": windowed, "first": first, "resumed": resumed}
        if not (stock and stock["ok"]):
            result["problems"].append(f"{arm}: the stock run did not reach its last step with an adapter")
        if first is not None or resumed is not None:
            if not (first and first["ok"] and resumed and resumed["ok"]):
                result["problems"].append(f"{arm}: the stopped and resumed run did not reach its last step with an adapter")
            repeat = {**_losses(first), **_losses(resumed)}
            entry["repeat_largest_loss_difference"] = largest_difference(_losses(stock), repeat)
            if entry["repeat_largest_loss_difference"] is not None:
                spreads.append(entry["repeat_largest_loss_difference"])
        for record in (stock, resumed):
            if record and record.get("betas") is not None and abs(record["betas"][1] - beta2) > 1e-12:
                result["problems"].append(f"{arm} {record['name']}: the saved optimizer holds beta2 {record['betas'][1]}, not {beta2}")
        # The schedule: the rate logged at step k of the warm-up is k / warmup of the peak (the trainer logs it after
        # the scheduler has moved on), so it rises step by step and stays below the peak.
        rates = [step["learning_rate"] for step in (stock or {}).get("steps", []) if step["learning_rate"] is not None]
        if warmup > 0 and rates and not (all(a < b for a, b in zip(rates, rates[1:])) and rates[-1] < learning_rate):
            result["problems"].append(f"{arm}: the logged learning rates do not rise through the warm-up: {rates}")
        entry["windowed_largest_loss_difference"] = largest_difference(_losses(stock), _losses(windowed))
        if stock and windowed and stock.get("seconds_per_step_median") and windowed.get("seconds_per_step_median"):
            entry["windowed_seconds_ratio"] = round(windowed["seconds_per_step_median"] / stock["seconds_per_step_median"], 3)
        result["arms"][arm] = entry
    tolerance = max([LOSS_TOLERANCE_FLOOR] + [2.0 * spread for spread in spreads])
    result["loss_tolerance"] = round(tolerance, 4)
    reasons = []
    if not self_check:
        reasons.append("the kernel's own check against the stock attention did not pass")
    for arm in arms:
        entry = result["arms"][arm]
        windowed = entry["windowed"]
        if not (windowed and windowed["ok"]):
            reasons.append(f"{arm}: the windowed run did not reach its last step")
            continue
        calls = windowed.get("kernel_calls")
        if calls is not None and calls.get("windowed", 0) <= 0:
            reasons.append(f"{arm}: no attention call was computed over the window")
        difference = entry["windowed_largest_loss_difference"]
        if difference is None or difference > tolerance:
            reasons.append(f"{arm}: the windowed losses differ from the stock ones by {difference} (tolerance {tolerance:.4g})")
        ratio = entry.get("windowed_seconds_ratio")
        if ratio is None or ratio >= SPEED_RATIO_NEEDED:
            reasons.append(f"{arm}: a windowed step takes {ratio} of a stock one (needed: under {SPEED_RATIO_NEEDED})")
    result["kernel"] = "stock" if reasons else "sdpa_windowed"
    result["why_not_windowed"] = reasons
    result["passed"] = not result["problems"]
    return result


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def markdown(result: dict[str, Any]) -> str:
    lines = ["# SFT-v2.2 smoke", "",
             f"**{'Passed' if result['passed'] else 'NOT passed'}.** Kernel for the passes: **{result['kernel']}**.", ""]
    for problem in result["problems"]:
        lines.append(f"- problem: {problem}")
    for reason in result["why_not_windowed"]:
        lines.append(f"- not windowed: {reason}")
    lines += ["", f"Loss tolerance between two runs of the same rows: {result['loss_tolerance']}", ""]
    for arm, entry in result["arms"].items():
        lines += [f"## {arm}", "", "| run | reached | seconds a step (median) | peak card MiB | beta2 saved | reload check | adapter |", "|---|---:|---:|---|---:|---|---|"]
        for key in ("stock", "windowed", "first", "resumed"):
            record = entry.get(key)
            if not record:
                continue
            peak = ", ".join(f"{value:.0f}" for value in record["peak_card_mib"].values()) or "-"
            lines.append(f"| {key} | {record['reached_step']} of {record['stop']} | {_cell(record['seconds_per_step_median'])} | {peak} | "
                         f"{_cell((record.get('betas') or [None, None])[1])} | {_cell(record['reload_check_passed'])} | "
                         f"{'written' if record['adapter_written'] else 'MISSING'} |")
        lines += ["", f"Windowed against stock: largest loss difference {_cell(entry.get('windowed_largest_loss_difference'))}, "
                      f"seconds ratio {_cell(entry.get('windowed_seconds_ratio'))}; "
                      f"resumed against stock: {_cell(entry.get('repeat_largest_loss_difference'))}", "",
                  "| step | rate | stock loss | windowed loss | resumed loss | stock grad norm | windowed grad norm | resumed grad norm |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        by_run = {key: {step["step"]: step for step in (entry.get(key) or {}).get("steps", [])} for key in ("stock", "windowed", "first", "resumed")}
        repeat = {**by_run["first"], **by_run["resumed"]}
        for step in sorted(set(by_run["stock"]) | set(by_run["windowed"]) | set(repeat)):
            row = [by_run["stock"].get(step, {}), by_run["windowed"].get(step, {}), repeat.get(step, {})]
            lines.append(f"| {step} | {_cell(row[0].get('learning_rate'))} | " + " | ".join(_cell(item.get("loss")) for item in row) + " | "
                         + " | ".join(_cell(item.get("grad_norm")) for item in row) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("phase")
    one.add_argument("folder", type=Path)
    one.add_argument("--arm", required=True)
    one.add_argument("--name", required=True)
    one.add_argument("--kernel", required=True)
    one.add_argument("--stop", required=True, type=int)
    one.add_argument("--exit-code", required=True, type=int)
    one.add_argument("--first-step", type=int, default=1)
    every = commands.add_parser("decide")
    every.add_argument("smoke", type=Path)
    every.add_argument("--arms", nargs="+", required=True)
    every.add_argument("--beta2", type=float, required=True)
    every.add_argument("--warmup", type=int, required=True)
    every.add_argument("--learning-rate", type=float, required=True)
    args = parser.parse_args(argv)
    if args.command == "phase":
        record = phase(args.folder, arm=args.arm, name=args.name, kernel=args.kernel, stop=args.stop, exit_code=args.exit_code,
                       first_step=args.first_step)
        print("[smoke]", json.dumps({key: record[key] for key in ("arm", "name", "kernel", "reached_step", "ok", "seconds_per_step_median",
                                                                 "betas", "reload_check_passed")}, sort_keys=True))
        return 0
    result = decide(args.smoke, args.arms, beta2=args.beta2, warmup=args.warmup, learning_rate=args.learning_rate)
    _write(args.smoke / "smoke.json", result)
    _write(args.smoke / "smoke.md", markdown(result))
    _write(args.smoke / "kernel.txt", result["kernel"] + "\n")
    if result["passed"]:
        _write(args.smoke / "smoke.done", {"kernel": result["kernel"], "loss_tolerance": result["loss_tolerance"],
                                           "why_not_windowed": result["why_not_windowed"]})
    print(markdown(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
