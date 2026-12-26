"""Read the stamped trainer logs of the two runs and say what the windowed kernel changed.

    python summarize.py run OUT/dense --name dense       one run: its steps, card memory, kernel calls -> run.json
    python summarize.py compare OUT                       both runs side by side -> result.json, result.md

A logged optimizer step is a line such as
    12.345 {'loss': '0.2487', 'grad_norm': '5.369', 'learning_rate': '9.507e-05', 'num_tokens': '4.643e+04', ...}
The time of step k is the gap between the lines of steps k - 1 and k; the first step has none (the model
is still warming up, and nothing before it marks its beginning).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
from pathlib import Path

STAMPED = re.compile(r"^\s*(\d+\.\d+) (.*)$")
RECORD = re.compile(r"\{[^{}]*\}")
CALLS = re.compile(r"\[windowed attention\] (\d+) calls computed over the window, (\d+) by the stock function")


def number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_run(folder: Path) -> dict:
    steps, final, calls = [], {}, None
    for line in (folder / "trainer.log").read_text(encoding="utf-8", errors="replace").splitlines():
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
            if not isinstance(record, dict):
                continue
            if "train_runtime" in record:
                final = {key: number(value) for key, value in record.items()}
            elif "loss" in record and "grad_norm" in record and "eval_loss" not in record:
                steps.append({"at": at, "loss": number(record["loss"]), "grad_norm": number(record["grad_norm"]),
                              "num_tokens": number(record.get("num_tokens"))})
    for index, step in enumerate(steps):
        step["seconds"] = round(step["at"] - steps[index - 1]["at"], 3) if index else None
    memory: dict[str, float] = {}
    cards = folder / "gpu.csv"
    if cards.is_file():
        for line in cards.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) >= 3 and number(fields[2]) is not None:
                memory[fields[1]] = max(memory.get(fields[1], 0.0), float(fields[2]))
    return {"steps": steps, "final": final, "kernel_calls": calls,
            "peak_card_mib": {card: memory[card] for card in sorted(memory)}}


def compare(dense: dict, windowed: dict) -> dict:
    pairs = []
    for index, (a, b) in enumerate(zip(dense["steps"], windowed["steps"]), start=1):
        pairs.append({
            "step": index,
            "dense_seconds": a["seconds"], "windowed_seconds": b["seconds"],
            "dense_loss": a["loss"], "windowed_loss": b["loss"],
            "dense_grad_norm": a["grad_norm"], "windowed_grad_norm": b["grad_norm"],
        })
    timed = [pair for pair in pairs if pair["dense_seconds"] and pair["windowed_seconds"]]
    result: dict = {"steps_compared": len(pairs), "steps_timed": len(timed), "pairs": pairs}
    if timed:
        dense_total = sum(pair["dense_seconds"] for pair in timed)
        windowed_total = sum(pair["windowed_seconds"] for pair in timed)
        ratios = [pair["dense_seconds"] / pair["windowed_seconds"] for pair in timed]
        result.update(
            dense_seconds_per_step=round(dense_total / len(timed), 2),
            windowed_seconds_per_step=round(windowed_total / len(timed), 2),
            time_saved_percent=round(100 * (1 - windowed_total / dense_total), 1),
            speedup=round(dense_total / windowed_total, 3),
            speedup_by_step_median=round(statistics.median(ratios), 3),
            speedup_by_step_min=round(min(ratios), 3),
            speedup_by_step_max=round(max(ratios), 3),
        )
    first = pairs[0] if pairs else None
    if first and first["dense_loss"] and first["windowed_loss"] is not None:
        result["first_step_loss_difference"] = round(abs(first["dense_loss"] - first["windowed_loss"]), 6)
    differences = [abs(pair["dense_loss"] - pair["windowed_loss"]) for pair in pairs
                   if pair["dense_loss"] is not None and pair["windowed_loss"] is not None]
    if differences:
        result["largest_loss_difference"] = round(max(differences), 6)
    result["peak_card_mib"] = {"dense": dense["peak_card_mib"], "windowed": windowed["peak_card_mib"]}
    result["kernel_calls"] = {"dense": dense["kernel_calls"], "windowed": windowed["kernel_calls"]}
    return result


def report(result: dict) -> str:
    lines = ["# Windowed attention against the stock kernel: one two-card run each, same rows, same order", ""]
    if "speedup" in result:
        lines += [
            f"- Seconds per optimizer step (steps 2 on): stock {result['dense_seconds_per_step']}, "
            f"windowed {result['windowed_seconds_per_step']}.",
            f"- Time saved: {result['time_saved_percent']}% of the step (speed-up {result['speedup']}; "
            f"by step: median {result['speedup_by_step_median']}, "
            f"from {result['speedup_by_step_min']} to {result['speedup_by_step_max']}).",
        ]
    if "first_step_loss_difference" in result:
        lines.append(f"- Loss: differs by {result['first_step_loss_difference']} at the first step and by at most "
                     f"{result['largest_loss_difference']} over the run (losses are logged to four digits).")
    lines += [f"- Peak card memory (MiB): {json.dumps(result['peak_card_mib'])}.",
              f"- Kernel calls: {json.dumps(result['kernel_calls'])}.", "",
              "| step | stock s | windowed s | stock loss | windowed loss | stock grad norm | windowed grad norm |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for pair in result["pairs"]:
        lines.append("| {step} | {dense_seconds} | {windowed_seconds} | {dense_loss} | {windowed_loss} | "
                     "{dense_grad_norm} | {windowed_grad_norm} |".format(**pair))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("folder", type=Path)
    run.add_argument("--name", required=True)
    run.add_argument("--steps", type=int, default=0)
    both = commands.add_parser("compare")
    both.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        found = read_run(args.folder)
        found["name"] = args.name
        if args.steps and len(found["steps"]) < args.steps:
            print(f"{args.name}: {len(found['steps'])} of {args.steps} steps logged; not a complete run")
            return 3
        (args.folder / "run.json").write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
        timed = [step["seconds"] for step in found["steps"] if step["seconds"]]
        print(f"{args.name}: {len(found['steps'])} steps, {sum(timed) / max(1, len(timed)):.2f} s a step after the first, "
              f"peak card memory {found['peak_card_mib']} MiB, kernel calls {found['kernel_calls']}")
        return 0
    dense = json.loads((args.out / "dense" / "run.json").read_text(encoding="utf-8"))
    windowed = json.loads((args.out / "windowed" / "run.json").read_text(encoding="utf-8"))
    result = compare(dense, windowed)
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = report(result)
    (args.out / "result.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
