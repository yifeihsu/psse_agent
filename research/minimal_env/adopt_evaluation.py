"""An evaluation the RL driver made inside a run, written again in the form of ``research.minimal_env.evaluate``.

The driver (``research.minimal_env.rl_train``) evaluates an iteration's adapter into ``iteration_NNN/evaluation.json``
and keeps the episodes under ``iteration_NNN/evaluation/episodes``.  ``research.minimal_env.evaluate`` writes
``evaluation.json`` and ``episodes/`` in one folder with its settings spelled another way, and that is the only form
a run's ``baseline_from`` reads.  So a run that starts from another run's adapter cannot take that run's own
evaluation of the adapter as its baseline: it would evaluate the adapter a second time.

This copies the episodes and writes the summary again from them.  No model is loaded and nothing is evaluated:

    python -m research.minimal_env.adopt_evaluation --iteration-dir RUN/iteration_005 --suite DEV.json \
        --output-dir OUT/eval_of_that_adapter [--reference REFERENCE.json]

Refused: an iteration with no finished evaluation (none, or one the run skipped), an evaluation whose settings are
not all recorded, a case of the suite without an episode, a copy whose totals are not the ones the driver wrote,
and an output folder that already holds another evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.minimal_env import evaluate  # noqa: E402

#: The precisions the driver records, and what ``research.minimal_env.evaluate`` calls them.
PRECISIONS = {"bf16": False, "4bit": True}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def standalone_settings(found: Mapping[str, Any]) -> dict[str, Any]:
    """The driver's record of an evaluation's settings, as ``research.minimal_env.evaluate`` writes them."""
    settings = found.get("settings")
    if not isinstance(settings, Mapping):
        raise ValueError("the evaluation records no settings")
    limits = settings.get("prompt_limits")
    if not isinstance(limits, Mapping) or limits.get("max_input_tokens") is None or limits.get("max_new_tokens") is None:
        raise ValueError("the evaluation records no prompt limits (settings.prompt_limits)")
    if settings.get("precision") not in PRECISIONS:
        raise ValueError(f"the evaluation's precision is {settings.get('precision')!r}, not one of {sorted(PRECISIONS)}")
    if settings.get("decoding") != "greedy":
        raise ValueError(f"the evaluation's decoding is {settings.get('decoding')!r}, not greedy")
    for name in ("model_choice", "max_actions"):
        if settings.get(name) is None:
            raise ValueError(f"the evaluation records no {name}")
    if "table_versions" not in settings:
        raise ValueError("the evaluation records no table_versions")
    return {
        "model_choice": settings["model_choice"], "load_in_4bit": PRECISIONS[settings["precision"]], "decoding": "greedy",
        "max_actions": int(settings["max_actions"]), "table_versions": settings["table_versions"],
        "max_input_tokens": str(int(limits["max_input_tokens"])), "max_new_tokens": str(int(limits["max_new_tokens"])),
    }


def adopt(iteration_dir: Path, *, suite: Path, output_dir: Path, reference: Path | None = None) -> dict[str, Any]:
    """Write ``output_dir`` as ``research.minimal_env.evaluate`` would have, from the driver's evaluation of an iteration."""
    iteration_dir, suite, output_dir = Path(iteration_dir), Path(suite), Path(output_dir)
    source = iteration_dir / "evaluation.json"
    if not source.is_file():
        raise ValueError(f"{iteration_dir} holds no evaluation (evaluation.json)")
    found = _read(source)
    summary = found.get("summary") if isinstance(found.get("summary"), Mapping) else {}
    if "skipped" in summary:
        raise ValueError(f"{iteration_dir}'s evaluation was skipped: {summary['skipped']}")
    if not isinstance(summary.get("totals"), Mapping) or not found.get("adapter"):
        raise ValueError(f"{source} is not a finished evaluation of an adapter")
    settings = standalone_settings(found)
    origin = {"iteration_dir": str(iteration_dir), "iteration": found.get("iteration")}

    target = output_dir / "evaluation.json"
    if target.is_file():
        there = _read(target)
        if there.get("adopted_from") != origin or there.get("adapter") != str(found["adapter"]):
            raise ValueError(f"{output_dir} already holds another evaluation (of {there.get('adapter')}, "
                             f"adopted from {there.get('adopted_from')})")

    roots = evaluate.load_suite(suite)
    if not roots:
        raise ValueError(f"suite {suite} holds no case")
    episodes = output_dir / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    copied = 0
    for root in roots:
        name = f"{evaluate._safe_name(evaluate.case_id(root))}.json"
        origin_file = iteration_dir / "evaluation" / "episodes" / name
        if not origin_file.is_file():
            raise ValueError(f"{iteration_dir} has no episode of the case {evaluate.case_id(root)}: its evaluation is "
                             f"not one of every case of {suite}")
        if (episodes / name).is_file() and (episodes / name).read_bytes() == origin_file.read_bytes():
            continue
        temporary = episodes / f".{name}.tmp-{os.getpid()}"
        shutil.copyfile(origin_file, temporary)
        os.replace(temporary, episodes / name)
        copied += 1
    records, missing = evaluate.read_episodes(roots, episodes)
    if missing:  # every file was just checked or copied
        raise RuntimeError(f"{len(missing)} cases have no episode after the copy (first: {missing[0]})")
    payload = evaluate.evaluation_payload(
        records, suite=str(suite), adapter=str(found["adapter"]), settings=settings,
        reference=_read(Path(reference)) if reference is not None else None)
    # The same episodes summarize to the same totals; anything else is not the evaluation the driver made.
    theirs, mine = dict(summary["totals"]), dict(payload["summary"]["totals"])
    different = {key: {"driver": theirs.get(key), "copy": mine.get(key)}
                 for key in sorted(set(theirs) | set(mine)) if theirs.get(key) != mine.get(key)}
    if different:
        raise ValueError(f"the copied episodes do not summarize to the totals of {source}: {different}")
    payload["adopted_from"] = origin
    evaluate._write_json(target, payload)
    totals = payload["summary"]["totals"]
    brief = {"adopted_from": origin, "output_dir": str(output_dir), "adapter": payload["adapter"], "episodes_copied": copied,
             "cases": totals.get("cases"), "solved": totals.get("solved"), "strict_solved": totals.get("strict_solved")}
    if "by_reference" in payload["summary"]:
        brief["by_reference"] = payload["summary"]["by_reference"]
    return brief


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iteration-dir", required=True, type=Path,
                        help="an iteration folder of a run of research.minimal_env.rl_train with a finished evaluation")
    parser.add_argument("--suite", required=True, type=Path, help="the suite that evaluation was made on")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        brief = adopt(args.iteration_dir, suite=args.suite, output_dir=args.output_dir, reference=args.reference)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(brief, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
