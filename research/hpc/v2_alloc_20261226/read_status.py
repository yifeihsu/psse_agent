"""What a run's files say, read with the standard library alone (usable on a login node: no project import).

    python read_status.py RUN_DIR [RUN_DIR ...]

One line per iteration: the rollout's allocation, the forks, the update and the evaluation, a few numbers each.
The files are the driver's (``research.minimal_env.rl_train``): ``manifest.json``, ``baseline/evaluation.json`` and,
per iteration, ``rollout_summary.json``, ``update_report.json`` and ``evaluation.json``.  A file that is not there
yet is left out.  Nothing here reads a case, an episode or an audit copy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def evaluation_line(payload: Mapping[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary") or {}
    if summary.get("skipped"):
        return {"skipped": summary["skipped"]}
    found: dict[str, Any] = {"totals": summary.get("totals"), "mean_actions": summary.get("mean_actions")}
    if "by_reference" in summary:
        found["by_reference"] = summary["by_reference"]
    if "against_baseline" in payload:
        found["against_baseline"] = {key: (len(value) if isinstance(value, list) else value)
                                     for key, value in payload["against_baseline"].items()}
    return found


def report(run_dir: str | Path) -> list[dict[str, Any]]:
    run = Path(run_dir)
    lines: list[dict[str, Any]] = []
    baseline = _read(run / "baseline" / "evaluation.json")
    if baseline:
        lines.append({"iteration": "baseline", "evaluation": evaluation_line(baseline)})
    for folder in sorted(run.glob("iteration_*")):
        line: dict[str, Any] = {"iteration": folder.name}
        rollout = _read(folder / "rollout_summary.json")
        if rollout:
            found = rollout.get("allocation") or {}
            line["rollout"] = {key: found.get(key) for key in (
                "groups", "episodes", "screen", "final", "stopped_by", "groups_with_policy_rows", "screen_solved_rate",
                "screen_mean_return")}
            line["rollout"]["seconds"] = rollout.get("seconds")
            if rollout.get("forks"):
                totals = rollout["forks"].get("totals") or {}
                line["forks"] = {"cases_forked": rollout["forks"].get("cases_forked"),
                                 **{key: totals.get(key) for key in ("states", "branches", "cases_with_a_better_branch",
                                                                     "states_with_a_better_branch")},
                                 "seconds": rollout["forks"].get("seconds")}
        update = _read(folder / "update_report.json")
        if update:
            done = update.get("update")
            if isinstance(done, Mapping):
                log = done.get("gradient_log") or {}
                line["update"] = {
                    "rows": done.get("rows"), "policy_rows": done.get("policy_rows"),
                    "supervised_rows": done.get("supervised_rows"), "optimizer_steps": done.get("optimizer_steps"),
                    "seconds": done.get("seconds"), "kl": done.get("kl"),
                    "steps_signal_fraction": (log.get("steps") or {}).get("signal_fraction"),
                    "cases_mean_cosine": (log.get("cases") or {}).get("mean_cosine"),
                    "cases_for_even_signal": (log.get("cases") or {}).get("for_even_signal"),
                }
            else:
                line["update"] = {"note": update.get("note")}
            line["update"]["integrity_ok"] = (update.get("integrity") or {}).get("ok")
        evaluation = _read(folder / "evaluation.json")
        if evaluation:
            line["evaluation"] = evaluation_line(evaluation)
        lines.append(line)
    manifest = _read(run / "manifest.json")
    if manifest:
        lines.append({"run_is_at": f"{manifest.get('iteration')} {manifest.get('phase')}"})
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    folders = list(sys.argv[1:] if argv is None else argv)
    if not folders:
        print(__doc__)
        return 2
    for folder in folders:
        print(f"== {folder}")
        for line in report(folder):
            print(json.dumps(line, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
