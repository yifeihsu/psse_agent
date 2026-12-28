#!/usr/bin/env python3
"""What a training link of the SFT-v2.2 cell keeps beside its pass: the rows' check, the adapters of the
evaluation points, and the receipt.

    points.py rows     --train T --validation V --contract C --prompt-format F     prints the number of training rows
    points.py snapshot --checkpoint DIR --point DIR --step S --arm A --prompt-format F
    points.py receipt  --train-dir DIR --receipt FILE --arm A --prompt-format F --stop-step S --pass-steps N ...
    points.py verify   --train-dir DIR --points-dir DIR                            prints one JSON line per point

An evaluation point is a step of the pass whose adapter is evaluated while the pass trains on.  The pass's own
checkpoint of that step stays where it is (the trainer may resume from it, and the collapse guard may set it aside);
``snapshot`` copies its two adapter files into ``<point>/adapter``, with the prompt format beside them, and records
what it copied in ``<point>/snapshot.json``.  The copy is made in a folder of its own and renamed into place, so an
``adapter`` folder is whole or not there, and a second call finds the first one's work and leaves it.

``verify`` says, for each point, whether the adapter that was copied is still the one the pass holds at that step:
after a replay from further back (a second collapse at one place) the pass makes that step again with other weights.
The cell's report calls it, so an evaluation of an adapter the pass has since left behind is marked as such.

Standard library only, apart from the format's own module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
SNAPSHOT = "snapshot.json"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: Any) -> None:
    """Whole or not at all."""
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(train: Path, validation: Path, contract: str, prompt_format: str) -> int:
    """The number of training rows, after checking that every row of both files is of the contract and the format."""
    counts = []
    for path in (train, validation):
        count = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                metadata = json.loads(line).get("metadata") or {}
                if metadata.get("protocol") != contract:
                    raise SystemExit(f"{path}: a row is not of {contract}")
                written = metadata.get("prompt_format", "classic")
                if written != prompt_format:
                    raise SystemExit(f"{path}: a row is written in {written}, not in {prompt_format}")
                count += 1
        if not count:
            raise SystemExit(f"{path}: no row")
        counts.append(count)
    return counts[0]


def _history(state: dict[str, Any], step: int) -> dict[str, Any]:
    """What the trainer's log says up to a step: the validation losses and the last training losses."""
    history = [entry for entry in state.get("log_history") or [] if int(entry.get("step") or 0) <= step]
    losses = [entry["loss"] for entry in history if "loss" in entry]
    return {
        "validation_loss": {str(entry["step"]): entry["eval_loss"] for entry in history if "eval_loss" in entry},
        "train_loss_last_64_steps": round(sum(losses[-64:]) / len(losses[-64:]), 4) if losses else None,
        "tokens_seen": next((entry["num_tokens"] for entry in reversed(history) if "num_tokens" in entry), None),
    }


def snapshot(checkpoint: Path, point: Path, *, step: int, arm: str, prompt_format: str) -> dict[str, Any]:
    """Copy a checkpoint's adapter into ``point/adapter`` and record it.  Returns the record."""
    record_path = point / SNAPSHOT
    if record_path.is_file():
        return _read(record_path)
    state = _read(checkpoint / "trainer_state.json")
    if int(state.get("global_step") or -1) != step:
        raise SystemExit(f"{checkpoint} is at step {state.get('global_step')}, not at {step}")
    for name in ADAPTER_FILES:
        if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size <= 0:
            raise SystemExit(f"{checkpoint / name} is missing or empty")
    point.mkdir(parents=True, exist_ok=True)
    target = point / "adapter"
    if not target.is_dir():
        for stale in point.glob("adapter.tmp-*"):   # a copy that was cut short (one link at a time works on an arm)
            shutil.rmtree(stale, ignore_errors=True)
        staging = point / f"adapter.tmp-{os.getpid()}"
        staging.mkdir()
        for name in ADAPTER_FILES:
            shutil.copyfile(checkpoint / name, staging / name)
        if sha256(staging / ADAPTER_FILES[0]) != sha256(checkpoint / ADAPTER_FILES[0]):
            shutil.rmtree(staging, ignore_errors=True)
            raise SystemExit(f"the copy of {checkpoint / ADAPTER_FILES[0]} differs from it")
        try:
            os.rename(staging, target)
        except OSError:
            if not target.is_dir():     # anything but another call having finished first
                raise
            shutil.rmtree(staging, ignore_errors=True)
    from psse_env.minimal.compact_format import write_prompt_format

    write_prompt_format(point, prompt_format)     # the evaluator looks beside the adapter's folder
    record = {
        "arm": arm, "step": step, "prompt_format": prompt_format,
        "adapter": str(target), "adapter_sha256": sha256(target / ADAPTER_FILES[0]),
        "adapter_bytes": (target / ADAPTER_FILES[0]).stat().st_size,
        "source_checkpoint": str(checkpoint), "taken_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job": os.environ.get("SLURM_JOB_ID", "manual"), **_history(state, step),
    }
    _write(record_path, record)
    return record


def receipt(train_dir: Path, receipt_path: Path, *, arm: str, prompt_format: str, stop_step: int, pass_steps: int,
            train_rows: int, source_commit: str, attention: str, stack: str, recipe: str) -> dict[str, Any]:
    """The receipt of an arm's pass: its adapter is the model after ``stop_step`` steps."""
    state = _read(train_dir / "trainer_state.json")
    if int(state["global_step"]) != stop_step:
        raise SystemExit(f"the trainer ended at step {state['global_step']}, not at {stop_step}")
    adapter = train_dir / "lora"
    if not (adapter / ADAPTER_FILES[0]).is_file() or (adapter / ADAPTER_FILES[0]).stat().st_size <= 0:
        raise SystemExit(f"no adapter in {adapter}")
    run_path = train_dir / "research_run.json"
    run = _read(run_path) if run_path.is_file() else {}
    reload = run.get("reload") or {}
    events = train_dir / "collapse_guard" / "events.jsonl"
    payload = {
        "arm": arm, "prompt_format": prompt_format, "stopped_after_step": stop_step, "pass_steps": pass_steps,
        "train_rows": train_rows, "source_commit": source_commit, "attention": attention, "stack": stack, "recipe": recipe,
        "adapter": str(adapter), "adapter_sha256": sha256(adapter / ADAPTER_FILES[0]),
        # The trainer's last check generates from the reloaded adapter; a pass is kept whatever it finds.
        "reload_check_passed": run.get("passed") is True,
        "adapter_reloaded": reload.get("adapter_reloaded"),
        "collapse_guard_events": len(events.read_text(encoding="utf-8").splitlines()) if events.is_file() else 0,
        **_history(state, stop_step),
    }
    _write(receipt_path, payload)
    return payload


def verify(train_dir: Path, points_dir: Path) -> list[dict[str, Any]]:
    """Each point against the pass's checkpoint of its step (``same`` is None where that checkpoint is not there)."""
    found = []
    for record_path in sorted(points_dir.glob(f"step_*/{SNAPSHOT}"), key=lambda path: int(path.parent.name.split("_")[1])):
        record = _read(record_path)
        held = train_dir / f"checkpoint-{record['step']}" / ADAPTER_FILES[0]
        same = (sha256(held) == record["adapter_sha256"]) if held.is_file() else None
        found.append({"step": record["step"], "same_as_the_pass": same, "taken_at": record.get("taken_at")})
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rows = commands.add_parser("rows")
    rows.add_argument("--train", required=True, type=Path)
    rows.add_argument("--validation", required=True, type=Path)
    rows.add_argument("--contract", required=True)
    rows.add_argument("--prompt-format", required=True)
    take = commands.add_parser("snapshot")
    take.add_argument("--checkpoint", required=True, type=Path)
    take.add_argument("--point", required=True, type=Path)
    take.add_argument("--step", required=True, type=int)
    take.add_argument("--arm", required=True)
    take.add_argument("--prompt-format", required=True)
    done = commands.add_parser("receipt")
    done.add_argument("--train-dir", required=True, type=Path)
    done.add_argument("--receipt", required=True, type=Path)
    done.add_argument("--arm", required=True)
    done.add_argument("--prompt-format", required=True)
    done.add_argument("--stop-step", required=True, type=int)
    done.add_argument("--pass-steps", required=True, type=int)
    done.add_argument("--train-rows", required=True, type=int)
    done.add_argument("--source-commit", default="")
    done.add_argument("--attention", default="")
    done.add_argument("--stack", default="")
    done.add_argument("--recipe", default="")
    check = commands.add_parser("verify")
    check.add_argument("--train-dir", required=True, type=Path)
    check.add_argument("--points-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "rows":
        print(count_rows(args.train, args.validation, args.contract, args.prompt_format))
    elif args.command == "snapshot":
        record = snapshot(args.checkpoint, args.point, step=args.step, arm=args.arm, prompt_format=args.prompt_format)
        print("[snapshot]", json.dumps({key: record[key] for key in ("arm", "step", "adapter_sha256", "taken_at")}, sort_keys=True))
    elif args.command == "receipt":
        payload = receipt(args.train_dir, args.receipt, arm=args.arm, prompt_format=args.prompt_format, stop_step=args.stop_step,
                          pass_steps=args.pass_steps, train_rows=args.train_rows, source_commit=args.source_commit,
                          attention=args.attention, stack=args.stack, recipe=args.recipe)
        print("[receipt]", json.dumps(payload, sort_keys=True))
    else:
        for line in verify(args.train_dir, args.points_dir):
            print(json.dumps(line, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
