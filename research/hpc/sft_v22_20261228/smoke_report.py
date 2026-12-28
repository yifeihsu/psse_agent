#!/usr/bin/env python3
"""What the smoke of the SFT-v2.2 cell found, and the attention kernel it chooses for the passes.

    smoke_report.py phase FOLDER --arm A --name N --kernel K --stop S --exit-code RC [--first-step F]
        one trainer run of the smoke -> FOLDER/phase_<N>.json
    smoke_report.py decide SMOKE --arms classic compact_v1 --resume-arm compact_v1 --beta2 0.99 --warmup 128
                           --learning-rate 1e-4 [--evaluation DIR --evaluation-cases 4]
        every run side by side -> SMOKE/smoke.json, smoke.md, kernel.txt, and smoke.done when the smoke passed

The smoke runs the pass's own trainer call on 32 rows of each arm, eight optimizer steps, on two cards:

    <arm>_stock      eight steps with the stock attention, from the base model, to the adapter and its reload check
    <arm>_windowed   the same eight steps with the windowed kernel
    <arm>_resume     (the main arm) "first": four steps and a stop; "resumed": a start from that checkpoint to step
                     eight; "finish": a start from the checkpoint of step eight itself, which has nothing left to
                     train and must write the adapter of step eight (a link preempted while it finished)

At the first eight steps of the schedule the learning rate is at most 8/128 of its peak, so the adapter has hardly
moved and every run reads nearly the base model's loss on the same rows: two runs that compute the same function on
the same rows agree step by step.  "first" against the stock run (steps one to four, two independent runs of the
same computation) gives the noise.  Everything else is held to that:

* the resumed run against the stock run on steps five to eight: a resume that went on with other rows, or without
  its optimizer, shows here;
* the windowed run against the stock run on all eight steps.

The bound is the larger of 0.02 and a multiple of the noise (three times for the resume, twice for the kernel),
never above 0.05; noise above 0.05 is itself a failure.

The smoke passes when every run it needs reached its last step with finite losses and wrote its adapter, the
optimizer that was saved holds the recipe's beta2, the learning rate rises through the warm-up, the trainer kept
its row tables and a later start memory-mapped them, the resume agrees with the unbroken run, and (when one was
made) the evaluation of a few cases with the main arm's smoke adapter wrote its result.  A reading that is missing
counts as a failure, not as a pass.

The windowed kernel is chosen when it passed its own check against the stock attention on random states and, on
every arm, its run reached step eight, computed its sliding layers over the window, agrees with the stock run
within the bound, and its median step took less than 0.9 of the stock one's.  When it was measured and falls short
the passes train with the stock kernel.  When it could not be measured (no timing, no call count, a run that is
not there) the smoke does not pass: the difference is a third of the pass's cost, and it is not settled by default.
Either way both arms get the same kernel.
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
ROW_TABLES = re.compile(r"\[compact rows\] (.*)$")
#: Losses of two runs of the same rows may differ by this much before anything is held responsible ...
LOSS_BOUND_FLOOR = 0.02
#: ... and never by more than this.
LOSS_BOUND_CAP = 0.05
RESUME_NOISE_FACTOR = 3.0
KERNEL_NOISE_FACTOR = 2.0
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


def read_log(log: Path) -> dict[str, Any]:
    """From a run's stamped log: when each optimizer step was logged, the kernel's call counts, the row tables."""
    moments: list[float] = []
    calls: dict[str, int] | None = None
    tables: list[str] = []
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in lines:
        stamped = STAMPED.match(line)
        if not stamped:
            continue
        at, text = float(stamped.group(1)), stamped.group(2)
        found = CALLS.search(text)
        if found:   # one line per rank: the ranks are added up
            calls = {"windowed": (calls or {}).get("windowed", 0) + int(found.group(1)),
                     "stock": (calls or {}).get("stock", 0) + int(found.group(2))}
        said = ROW_TABLES.search(text)
        if said:
            message = said.group(1)
            if "rows kept in" in message:
                status = "kept"
            elif "memory-mapped from" in message:
                status = "memory-mapped"
            elif "was filled by another start" in message:
                status = "kept"
            else:
                status = "problem: " + message[:160]
            if status not in tables:
                tables.append(status)
        for piece in RECORD.findall(text):
            try:
                record = ast.literal_eval(piece)
            except (ValueError, SyntaxError):
                continue
            if isinstance(record, dict) and "loss" in record and "grad_norm" in record and "eval_loss" not in record:
                moments.append(at)
    return {"moments": moments, "calls": calls, "row_tables": tables}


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
    """One trainer run: the steps it trained itself, ``first_step`` to ``stop`` (none when it only finished)."""
    training = folder / "training"
    state = _read(training / "trainer_state.json") or _read(training / f"checkpoint-{stop}" / "trainer_state.json") or {}
    history = state.get("log_history") or []
    log = read_log(folder / f"trainer_{name}.log")
    moments = log["moments"]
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
    # Where the steps' own lines could not be read: the whole loop's time over its steps (it holds the validation too).
    runtime = next((number(entry["train_runtime"]) for entry in reversed(history) if "train_runtime" in entry), None)
    record = {
        "arm": arm, "name": name, "kernel": kernel, "stop": stop, "first_step": first_step, "exit_code": exit_code,
        "reached_step": reached, "steps": steps,
        "validation_loss": {str(entry["step"]): entry["eval_loss"] for entry in history if "eval_loss" in entry},
        "seconds_per_step_median": round(statistics.median(timed), 3) if timed else None,
        "seconds_per_step_of_the_loop": round(runtime / len(own), 3) if runtime and own else None,
        "peak_card_mib": peak_card_mib(folder / f"gpu_{name}.csv"),
        "kernel_calls": log["calls"], "row_tables": log["row_tables"],
        "betas": saved_betas(training / f"checkpoint-{stop}"),
        "adapter_written": adapter.is_file() and adapter.stat().st_size > 0,
        "reload_check_passed": run.get("passed") if run else None,
        "adapter_reloaded": (run.get("reload") or {}).get("adapter_reloaded") if run else None,
    }
    record["ok"] = bool(
        reached == stop and len(steps) == max(0, stop - first_step + 1)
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


def bound(noise: float | None, factor: float) -> float:
    return round(min(LOSS_BOUND_CAP, max(LOSS_BOUND_FLOOR, factor * (noise or 0.0))), 4)


def seconds_ratio(stock: dict[str, Any] | None, windowed: dict[str, Any] | None) -> tuple[float | None, str | None]:
    """A windowed step's time over a stock one's, from the steps' own lines where both runs have them."""
    for key, source in (("seconds_per_step_median", "the steps' own times"), ("seconds_per_step_of_the_loop", "the whole loop's time")):
        if stock and windowed and stock.get(key) and windowed.get(key):
            return round(windowed[key] / stock[key], 3), source
    return None, None


def decide(smoke: Path, arms: Sequence[str], *, resume_arm: str, beta2: float, warmup: int, learning_rate: float,
           evaluation: Path | None = None, evaluation_cases: int = 0) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": {}, "problems": [], "resume_arm": resume_arm,
                              "recipe": {"beta2": beta2, "warmup_steps": warmup, "learning_rate": learning_rate}}
    problems: list[str] = result["problems"]
    check_passed, check_failed = (smoke / "kernel_selfcheck.txt").is_file(), (smoke / "kernel_selfcheck.failed").is_file()
    result["kernel_self_check"] = "passed" if check_passed else "failed" if check_failed else "not run"
    noise = None
    for arm in arms:
        entry = {name: _read(smoke / f"{arm}_{folder}" / f"phase_{name}.json")
                 for name, folder in (("stock", "stock"), ("windowed", "windowed"), ("first", "resume"), ("resumed", "resume"), ("finish", "resume"))}
        stock = entry["stock"]
        if not (stock and stock["ok"]):
            problems.append(f"{arm}: the stock run did not reach its last step with an adapter")
        needed = [stock]
        if arm == resume_arm:
            for name, what in (("first", "the run stopped half way"), ("resumed", "the resumed run"), ("finish", "the start from the last step's checkpoint")):
                if not (entry[name] and entry[name]["ok"]):
                    problems.append(f"{arm}: {what} did not reach its last step with an adapter")
            needed.append(entry["resumed"])
            # Two independent runs of steps one to four: the noise.  Then the resume against the unbroken run.
            noise = largest_difference(_losses(stock), _losses(entry["first"]))
            entry["repeat_largest_loss_difference"] = noise
            entry["resume_largest_loss_difference"] = largest_difference(_losses(stock), _losses(entry["resumed"]))
            entry["resume_bound"] = bound(noise, RESUME_NOISE_FACTOR)
            if noise is None or entry["resume_largest_loss_difference"] is None:
                problems.append(f"{arm}: the resumed run could not be compared with the unbroken one")
            elif noise > LOSS_BOUND_CAP:
                problems.append(f"{arm}: two runs of the same four steps differ by {noise} in their losses (more than {LOSS_BOUND_CAP})")
            elif entry["resume_largest_loss_difference"] > entry["resume_bound"]:
                problems.append(f"{arm}: after the resume the losses differ from the unbroken run's by {entry['resume_largest_loss_difference']} "
                                f"(bound {entry['resume_bound']}): the resume may not have gone on with the same rows and state")
        for record in needed:
            if not record:
                continue
            if record.get("betas") is None:
                problems.append(f"{arm} {record['name']}: the saved optimizer could not be read (no beta2 to check)")
            elif abs(record["betas"][1] - beta2) > 1e-12:
                problems.append(f"{arm} {record['name']}: the saved optimizer holds beta2 {record['betas'][1]}, not {beta2}")
        # The schedule: the rate logged at step k of the warm-up is k / warmup of the peak (the trainer logs it after
        # the scheduler has moved on), so it rises step by step and stays below the peak.
        rates = [step["learning_rate"] for step in (stock or {}).get("steps", []) if step["learning_rate"] is not None]
        if warmup > 0 and stock and not (len(rates) >= 2 and all(a < b for a, b in zip(rates, rates[1:])) and rates[-1] < learning_rate):
            problems.append(f"{arm}: the logged learning rates do not rise through the warm-up: {rates}")
        # The row tables: the first start of an arm keeps them, a later one memory-maps them.
        said = {name: (record or {}).get("row_tables") or [] for name, record in entry.items() if isinstance(record, dict)}
        entry["row_tables"] = said
        for name, statuses in said.items():
            for status in statuses:
                if status.startswith("problem: "):
                    problems.append(f"{arm} {name}: the row tables: {status[len('problem: '):]}")
        if stock and not said.get("stock"):
            problems.append(f"{arm}: the stock run said nothing about its row tables (a pass would build them at every start)")
        later = [status for name, statuses in said.items() if name != "stock" for status in statuses]
        if stock and any(isinstance(entry[name], dict) for name in ("windowed", "first", "resumed", "finish")) and "memory-mapped" not in later:
            problems.append(f"{arm}: no later start memory-mapped the row tables the first one kept")
        entry["windowed_largest_loss_difference"] = largest_difference(_losses(stock), _losses(entry["windowed"]))
        entry["windowed_seconds_ratio"], entry["windowed_seconds_from"] = seconds_ratio(stock, entry["windowed"])
        result["arms"][arm] = entry
    result["noise"] = noise
    result["kernel_bound"] = bound(noise, KERNEL_NOISE_FACTOR)

    # The kernel: measured and short of the rule (the stock kernel it is), or not measured (nothing is settled).
    short, unknown = [], []
    if check_failed:
        short.append("the kernel's own check against the stock attention did not pass")
    elif not check_passed:
        unknown.append("the kernel's own check against the stock attention was not run")
    for arm in arms:
        entry = result["arms"][arm]
        windowed = entry["windowed"]
        if not windowed:
            if check_passed:
                unknown.append(f"{arm}: there is no windowed run")
            continue
        if not windowed["ok"]:
            short.append(f"{arm}: the windowed run did not reach its last step with an adapter")
            continue
        calls = windowed.get("kernel_calls")
        if calls is None:
            unknown.append(f"{arm}: the windowed run did not say how many attention calls it computed over the window")
        elif calls.get("windowed", 0) <= 0:
            short.append(f"{arm}: no attention call was computed over the window")
        difference = entry["windowed_largest_loss_difference"]
        if difference is None:
            unknown.append(f"{arm}: the windowed run's losses could not be compared with the stock run's")
        elif difference > result["kernel_bound"]:
            short.append(f"{arm}: the windowed losses differ from the stock ones by {difference} (bound {result['kernel_bound']})")
        ratio = entry["windowed_seconds_ratio"]
        if ratio is None:
            unknown.append(f"{arm}: no time of a step could be read for both kernels")
        elif ratio >= SPEED_RATIO_NEEDED:
            short.append(f"{arm}: a windowed step takes {ratio} of a stock one (needed: under {SPEED_RATIO_NEEDED})")
    result["kernel"] = "stock" if short or unknown else "sdpa_windowed"
    result["why_not_windowed"] = short
    result["not_measured"] = [] if short else unknown
    if unknown and not short:
        problems.append("the windowed kernel could not be judged (" + "; ".join(unknown) + "): the kernel is not settled by default")

    if evaluation is not None:
        payload = _read(evaluation / "evaluation.json")
        totals = ((payload or {}).get("summary") or {}).get("totals") or {}
        result["evaluation"] = {"cases": totals.get("cases"), "solved": totals.get("solved"), "tool_errors": totals.get("tool_errors"),
                                "prompt_format": ((payload or {}).get("settings") or {}).get("prompt_format", "classic") if payload else None}
        if not payload or totals.get("cases") != evaluation_cases:
            problems.append(f"the evaluation of {evaluation_cases} cases with the smoke's {resume_arm} adapter did not write its result "
                            f"(cases: {totals.get('cases')})")
        elif result["evaluation"]["prompt_format"] != resume_arm:
            problems.append(f"the smoke's evaluation prompted in {result['evaluation']['prompt_format']}, not in {resume_arm}")
    result["passed"] = not problems
    return result


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def markdown(result: dict[str, Any]) -> str:
    lines = ["# SFT-v2.2 smoke", "",
             f"**{'Passed' if result['passed'] else 'NOT passed'}.** Kernel for the passes: **{result['kernel']}**"
             + ("." if result["passed"] else " (not settled: the smoke did not pass)."), ""]
    for problem in result["problems"]:
        lines.append(f"- problem: {problem}")
    for reason in result["why_not_windowed"]:
        lines.append(f"- not windowed: {reason}")
    lines += ["", f"The kernel's own check: {result['kernel_self_check']}. Noise (two runs of steps one to four): {_cell(result['noise'])}; "
                  f"bound for the kernel: {_cell(result['kernel_bound'])}.", ""]
    if "evaluation" in result:
        found = result["evaluation"]
        lines += [f"Evaluation with the smoke's {result['resume_arm']} adapter: {_cell(found['cases'])} cases run, {_cell(found['solved'])} solved, "
                  f"{_cell(found['tool_errors'])} tool errors, prompted in {_cell(found['prompt_format'])}.", ""]
    for arm, entry in result["arms"].items():
        lines += [f"## {arm}", "", "| run | reached | seconds a step (median) | of the whole loop | peak card MiB | beta2 saved | row tables | reload check | adapter |",
                  "|---|---:|---:|---:|---|---:|---|---|---|"]
        for key in ("stock", "windowed", "first", "resumed", "finish"):
            record = entry.get(key)
            if not record:
                continue
            peak = ", ".join(f"{value:.0f}" for value in record["peak_card_mib"].values()) or "-"
            lines.append(f"| {key} | {record['reached_step']} of {record['stop']} | {_cell(record['seconds_per_step_median'])} | "
                         f"{_cell(record.get('seconds_per_step_of_the_loop'))} | {peak} | {_cell((record.get('betas') or [None, None])[1])} | "
                         f"{'; '.join(record.get('row_tables') or []) or '-'} | {_cell(record['reload_check_passed'])} | "
                         f"{'written' if record['adapter_written'] else 'MISSING'} |")
        lines += ["", f"Windowed against stock: largest loss difference {_cell(entry.get('windowed_largest_loss_difference'))}, "
                      f"a step takes {_cell(entry.get('windowed_seconds_ratio'))} of a stock one"
                      + (f" (from {entry['windowed_seconds_from']})" if entry.get("windowed_seconds_from") else "") + "."]
        if "resume_bound" in entry:
            lines += [f"Resumed against unbroken, steps five to eight: {_cell(entry.get('resume_largest_loss_difference'))} "
                      f"(bound {_cell(entry['resume_bound'])}); two runs of steps one to four: {_cell(entry.get('repeat_largest_loss_difference'))}."]
        lines += ["", "| step | rate | stock loss | windowed loss | resumed loss | stock grad norm | windowed grad norm | resumed grad norm |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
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
    every.add_argument("--resume-arm", required=True)
    every.add_argument("--beta2", type=float, required=True)
    every.add_argument("--warmup", type=int, required=True)
    every.add_argument("--learning-rate", type=float, required=True)
    every.add_argument("--evaluation", type=Path, default=None)
    every.add_argument("--evaluation-cases", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "phase":
        record = phase(args.folder, arm=args.arm, name=args.name, kernel=args.kernel, stop=args.stop, exit_code=args.exit_code,
                       first_step=args.first_step)
        print("[smoke]", json.dumps({key: record[key] for key in ("arm", "name", "kernel", "reached_step", "ok", "seconds_per_step_median",
                                                                 "betas", "row_tables", "reload_check_passed")}, sort_keys=True))
        return 0
    result = decide(args.smoke, args.arms, resume_arm=args.resume_arm, beta2=args.beta2, warmup=args.warmup,
                    learning_rate=args.learning_rate, evaluation=args.evaluation, evaluation_cases=args.evaluation_cases)
    _write(args.smoke / "smoke.json", result)
    _write(args.smoke / "smoke.md", markdown(result))
    done = args.smoke / "smoke.done"
    if result["passed"]:
        _write(args.smoke / "kernel.txt", result["kernel"] + "\n")
        _write(done, {"kernel": result["kernel"], "kernel_bound": result["kernel_bound"], "why_not_windowed": result["why_not_windowed"]})
    else:   # nothing a pass could take for a settled choice
        for stale in (args.smoke / "kernel.txt", done):
            stale.unlink(missing_ok=True)
    print(markdown(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
