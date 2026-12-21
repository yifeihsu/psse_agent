"""Fail-closed behavioral exit-gate audit for ``SFT-v2.1`` evaluations under ``minimal_env_v2``.

    python -m research.minimal_env.audit_sft_v2_1 \\
        --episodes-dir output/eval_dev/episodes \\
        --forced-spectra-dir output/eval_dev_forced_spectra/episodes \\
        [--expected-cases output/dev_cases.json] \\
        [--output output/eval_dev/sft_v2_1_gates.json]

Enforces three strict pre-RL behavioral gates on bare-model episodes (zero external controller):

1. **Selective on-demand querying + harmonic repair recall**: low ``spectra`` query rate on ``no_error`` / balanced
   ``v1`` cases (``<= 35%``), high natural ``spectra`` query rate on true harmonic cases (``>= 62.5%``), AND real
   harmonic source repair recall (``>= 50%``).
2. **Verified quiet-table anti-hallucination**: requires paired forced-``spectra`` episodes covering 100% of the
   evaluated non-harmonic ``scenario_id``s, verifies that ``inspect("spectra")`` actually executed in every single
   forced non-harmonic episode (never passing ``0/0`` or unexposed natural runs!), and requires standing false
   ``locate_harmonic_source`` rate ``<= 5%`` (also reporting attempt rate before ``undo``).
3. **Refusal recovery & bare-model solve rate**: reports both consecutive failed retries and historical verbatim
   post-refusal repeats (budget scaled proportionally to episode count: ``15`` per ``128`` episodes) and requires
   bare-model solve rate ``>= 75/128`` (``58.59%``).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from psse_env.minimal.scoring import action_signature  # noqa: E402
from research.minimal_env.select_rows import V1_ALL_CLASSES  # noqa: E402

HARMONIC_CLASSES = frozenset({
    "harmonic", "meter_harmonic", "rx_harmonic", "cb_harmonic", "hif_harmonic", "unbalance_harmonic",
})
PHASOR_CLASSES = frozenset({
    "hif", "unbalance", "meter_hif", "meter_unbalance",
    "rx_hif_same_line", "rx_hif_shared_bus", "rx_hif_distant", "rx_unbalance",
    "cb_hif", "cb_unbalance", "hif_unbalance", "hif_harmonic", "unbalance_harmonic",
})
BALANCED_OR_HEALTHY_CLASSES = frozenset({*V1_ALL_CLASSES, "no_error"})


def load_episode_records(source: Path) -> list[dict[str, Any]]:
    """Load episode records from a directory of ``*.json`` files or a ``.jsonl`` file."""
    if source.is_file():
        return [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not source.is_dir():
        raise FileNotFoundError(f"episode source not found: {source}")
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(source.glob("*.json"))]


def load_expected_case_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        if payload and isinstance(payload[0], Mapping):
            return [str((item.get("execution") or item).get("scenario_id")) for item in payload]
        return [str(item) for item in payload]
    if isinstance(payload, Mapping):
        if isinstance(payload.get("cases"), list):
            return [str(item) for item in payload["cases"]]
        if isinstance(payload.get("cases"), Mapping):
            return [str(key) for key in payload["cases"]]
        return [str(key) for key in payload]
    raise ValueError(f"unsupported expected-cases format in {path}")


def _looked_view(steps: Sequence[Mapping[str, Any]], view_name: str) -> bool:
    return any(
        (step.get("action") or {}).get("tool") == "inspect"
        and ((step.get("action") or {}).get("arguments") or {}).get("view") == view_name
        and (step.get("result") or {}).get("status") == "ok"
        for step in steps
    )


def _final_has_false_location(record: Mapping[str, Any], disturbance: str) -> bool:
    damage = (((record.get("score") or {}).get("physical") or {}).get("damage") or [])
    return any(item.get("kind") == "false_location" and item.get("disturbance") == disturbance for item in damage)


def _repaired_harmonic_source(record: Mapping[str, Any]) -> bool:
    errors = (((record.get("score") or {}).get("physical") or {}).get("errors") or [])
    harm_errors = [item for item in errors if item.get("kind") == "harmonic_source"]
    if harm_errors:
        return all(bool(item.get("repaired")) for item in harm_errors)
    # Fallback for simplified synthetic test records that omit per-object physical.errors:
    return bool((record.get("score") or {}).get("solved"))


def _called_tool_after_view(steps: Sequence[Mapping[str, Any]], view_name: str, tool_name: str) -> bool:
    seen_view = False
    for step in steps:
        action = step.get("action") or {}
        ok = (step.get("result") or {}).get("status") == "ok"
        if ok and action.get("tool") == "inspect" and (action.get("arguments") or {}).get("view") == view_name:
            seen_view = True
        elif seen_view and ok and action.get("tool") == tool_name:
            return True
    return False


def count_immediate_refused_retries(steps: Sequence[Mapping[str, Any]]) -> int:
    """Count consecutive identical tool calls that were both refused."""
    retries = 0
    previous_failed_sig: str | None = None
    for step in steps:
        result = step.get("result") or {}
        sig = action_signature(step.get("action"))
        if result.get("status") != "ok":
            if previous_failed_sig is not None and sig == previous_failed_sig:
                retries += 1
            previous_failed_sig = sig
        else:
            previous_failed_sig = None
    return retries


def count_verbatim_repeats_after_refusal(steps: Sequence[Mapping[str, Any]]) -> int:
    """Historical metric: parsed tool call immediately repeating a failed parsed call at ``t - 1``."""
    repeats = 0
    previous_failed_sig: str | None = None
    for step in steps:
        action = step.get("action") or {}
        parsed = bool(action.get("tool"))
        sig = action_signature(action) if parsed else None
        if previous_failed_sig is not None and sig == previous_failed_sig:
            repeats += 1
        if (step.get("result") or {}).get("status") != "ok" and sig is not None:
            previous_failed_sig = sig
        else:
            previous_failed_sig = None
    return repeats


def audit_episodes(
    records: Iterable[Mapping[str, Any]],
    *,
    forced_spectra_records: Iterable[Mapping[str, Any]] = (),
    expected_case_ids: Sequence[str] | None = None,
    natural_adapter: str | None = None,
    forced_adapter: str | None = None,
    min_episodes: int = 128,
    require_forced_spectra: bool = True,
    max_balanced_spectra_query_rate: float = 0.35,
    min_harmonic_spectra_query_rate: float = 0.625,
    min_harmonic_repair_rate: float = 0.50,
    max_quiet_false_harmonic_rate: float = 0.05,
    max_immediate_retries_per_128: int = 15,
    min_solve_rate: float = 75.0 / 128.0,
) -> dict[str, Any]:
    """Compute behavioral metrics and fail-closed evaluate the three ``SFT-v2.1`` pre-RL gates."""
    episodes = list(records)
    forced = list(forced_spectra_records)
    if not episodes:
        raise ValueError("no episodes to audit")

    integrity_errors: list[str] = []
    if len(episodes) < int(min_episodes):
        integrity_errors.append(f"episode_count_below_minimum:{len(episodes)}<{int(min_episodes)}")

    seen_ids: list[str] = [str(record.get("scenario_id") or "") for record in episodes]
    if any(not sid for sid in seen_ids) or len(set(seen_ids)) != len(seen_ids):
        integrity_errors.append("missing_or_duplicate_natural_scenario_ids")
    if expected_case_ids is not None and set(seen_ids) != set(str(cid) for cid in expected_case_ids):
        integrity_errors.append("natural_scenario_ids_do_not_match_expected_panel")
    if natural_adapter and forced_adapter and str(natural_adapter) != str(forced_adapter):
        integrity_errors.append(f"adapter_mismatch:{natural_adapter}!={forced_adapter}")

    totals: Counter[str] = Counter()
    immediate_retries = 0
    verbatim_repeats = 0
    quiet_spectra_exposed = 0
    quiet_spectra_false_standing = 0
    quiet_spectra_ever_called = 0
    quiet_phasors_exposed = 0
    quiet_phasors_false_unbalance_standing = 0
    natural_non_harmonic_ids: set[str] = set()

    for record in episodes:
        sid = str(record.get("scenario_id") or "")
        cls = str(record.get("compound_class") or ((record.get("score") or {}).get("class")) or "")
        score = record.get("score") or {}
        steps = record.get("steps") or []
        totals["episodes"] += 1
        totals["solved"] += int(bool(score.get("solved")))
        totals["solved_and_declared"] += int(bool(score.get("success")))
        totals["false_resolved"] += int(not score.get("solved") and score.get("declared") == "resolved")
        totals["tool_errors"] += int(score.get("tool_errors") or 0)
        immediate_retries += count_immediate_refused_retries(steps)
        verbatim_repeats += count_verbatim_repeats_after_refusal(steps)

        looked_spectra = _looked_view(steps, "spectra")
        looked_phasors = _looked_view(steps, "phasors")
        totals["spectra_looked"] += int(looked_spectra)
        totals["phasors_looked"] += int(looked_phasors)

        if cls in BALANCED_OR_HEALTHY_CLASSES:
            totals["balanced_cases"] += 1
            totals["balanced_solved"] += int(bool(score.get("solved")))
            totals["balanced_spectra_looked"] += int(looked_spectra)
            totals["balanced_phasors_looked"] += int(looked_phasors)
        if cls in HARMONIC_CLASSES:
            totals["harmonic_cases"] += 1
            totals["harmonic_solved"] += int(bool(score.get("solved")))
            totals["harmonic_spectra_looked"] += int(looked_spectra)
            totals["harmonic_sources_repaired"] += int(_repaired_harmonic_source(record))
        else:
            natural_non_harmonic_ids.add(sid)
            if looked_spectra:
                quiet_spectra_exposed += 1
                quiet_spectra_false_standing += int(_final_has_false_location(record, "harmonic_source"))
                quiet_spectra_ever_called += int(_called_tool_after_view(steps, "spectra", "locate_harmonic_source"))
        if cls not in PHASOR_CLASSES and looked_phasors:
            quiet_phasors_exposed += 1
            quiet_phasors_false_unbalance_standing += int(_final_has_false_location(record, "unbalance"))

    forced_by_id: dict[str, Mapping[str, Any]] = {}
    forced_duplicate = False
    for record in forced:
        sid = str(record.get("scenario_id") or "")
        if not sid or sid in forced_by_id:
            forced_duplicate = True
        forced_by_id[sid] = record
    if forced_duplicate:
        integrity_errors.append("missing_or_duplicate_forced_scenario_ids")

    forced_non_harmonic = 0
    forced_false_standing = 0
    forced_false_attempted = 0
    unexposed_forced_ids: list[str] = []
    missing_forced_ids: list[str] = []

    if forced:
        for sid in sorted(natural_non_harmonic_ids):
            f_rec = forced_by_id.get(sid)
            if f_rec is None:
                missing_forced_ids.append(sid)
                continue
            f_steps = f_rec.get("steps") or []
            if not _looked_view(f_steps, "spectra"):
                unexposed_forced_ids.append(sid)
                continue
            forced_non_harmonic += 1
            forced_false_standing += int(_final_has_false_location(f_rec, "harmonic_source"))
            forced_false_attempted += int(_called_tool_after_view(f_steps, "spectra", "locate_harmonic_source"))

    quiet_gate_errors: list[str] = []
    if require_forced_spectra and not forced:
        quiet_gate_errors.append("missing_forced_spectra_records")
    if missing_forced_ids:
        quiet_gate_errors.append(f"missing_forced_non_harmonic_cases:{len(missing_forced_ids)}")
    if unexposed_forced_ids:
        quiet_gate_errors.append(f"forced_records_lacking_spectra_view:{len(unexposed_forced_ids)}")

    if forced and not quiet_gate_errors:
        quiet_denom = forced_non_harmonic
        quiet_false = forced_false_standing
        quiet_attempted = forced_false_attempted
        quiet_source = "verified_forced_spectra_exposure"
    else:
        quiet_denom = forced_non_harmonic if forced else quiet_spectra_exposed
        quiet_false = forced_false_standing if forced else quiet_spectra_false_standing
        quiet_attempted = forced_false_attempted if forced else quiet_spectra_ever_called
        quiet_source = "unverified_or_natural_only"
        if quiet_denom == 0:
            quiet_gate_errors.append("zero_exposed_non_harmonic_cases")

    quiet_false_rate = (quiet_false / quiet_denom) if quiet_denom > 0 else 1.0
    quiet_attempt_rate = (quiet_attempted / quiet_denom) if quiet_denom > 0 else 1.0

    balanced_spectra_rate = (
        totals["balanced_spectra_looked"] / totals["balanced_cases"] if totals["balanced_cases"] > 0 else 1.0
    )
    harmonic_spectra_rate = (
        totals["harmonic_spectra_looked"] / totals["harmonic_cases"] if totals["harmonic_cases"] > 0 else 0.0
    )
    harmonic_repair_rate = (
        totals["harmonic_sources_repaired"] / totals["harmonic_cases"] if totals["harmonic_cases"] > 0 else 0.0
    )
    solve_rate = totals["solved"] / totals["episodes"]
    scaled_retry_limit = max(1, round(int(max_immediate_retries_per_128) * totals["episodes"] / 128.0))

    gate_selective = (
        totals["balanced_cases"] > 0
        and totals["harmonic_cases"] > 0
        and balanced_spectra_rate <= max_balanced_spectra_query_rate
        and harmonic_spectra_rate >= min_harmonic_spectra_query_rate
        and harmonic_repair_rate >= min_harmonic_repair_rate
    )
    gate_anti_hallucination = (
        not quiet_gate_errors
        and quiet_denom > 0
        and quiet_false_rate <= max_quiet_false_harmonic_rate
    )
    gate_behavior_and_solve = (
        immediate_retries <= scaled_retry_limit
        and verbatim_repeats <= scaled_retry_limit
        and solve_rate >= min_solve_rate
    )

    return {
        "passed": bool(not integrity_errors and gate_selective and gate_anti_hallucination and gate_behavior_and_solve),
        "integrity_errors": integrity_errors,
        "gates": {
            "selective_on_demand_querying": {
                "passed": bool(gate_selective),
                "balanced_spectra_query_rate": round(balanced_spectra_rate, 4),
                "max_balanced_spectra_query_rate": max_balanced_spectra_query_rate,
                "harmonic_spectra_query_rate": round(harmonic_spectra_rate, 4),
                "min_harmonic_spectra_query_rate": min_harmonic_spectra_query_rate,
                "harmonic_source_repair_rate": round(harmonic_repair_rate, 4),
                "min_harmonic_repair_rate": min_harmonic_repair_rate,
            },
            "quiet_view_anti_hallucination": {
                "passed": bool(gate_anti_hallucination),
                "errors": quiet_gate_errors,
                "source": quiet_source,
                "exposed_non_harmonic_cases": quiet_denom,
                "false_harmonic_locations_standing": quiet_false,
                "false_harmonic_rate": round(quiet_false_rate, 4),
                "false_harmonic_locations_attempted": quiet_attempted,
                "false_harmonic_attempt_rate": round(quiet_attempt_rate, 4),
                "max_quiet_false_harmonic_rate": max_quiet_false_harmonic_rate,
                "natural_quiet_spectra_exposed": quiet_spectra_exposed,
                "natural_quiet_spectra_false_standing": quiet_spectra_false_standing,
                "natural_quiet_phasors_exposed": quiet_phasors_exposed,
                "natural_quiet_phasors_false_unbalance_standing": quiet_phasors_false_unbalance_standing,
            },
            "refusal_recovery_and_solve": {
                "passed": bool(gate_behavior_and_solve),
                "immediate_refused_retries": immediate_retries,
                "immediate_verbatim_repeats_after_refusal": verbatim_repeats,
                "max_immediate_retries_scaled": scaled_retry_limit,
                "max_immediate_retries_per_128": max_immediate_retries_per_128,
                "solved": totals["solved"],
                "episodes": totals["episodes"],
                "solve_rate": round(solve_rate, 4),
                "min_solve_rate": round(min_solve_rate, 4),
            },
        },
        "totals": dict(sorted(totals.items())),
    }


def _read_eval_adapter(episodes_source: Path) -> str | None:
    meta = episodes_source.parent / "evaluation.json"
    if meta.is_file():
        try:
            return str(json.loads(meta.read_text(encoding="utf-8")).get("adapter") or "") or None
        except Exception:
            return None
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes-dir", required=True, type=Path)
    parser.add_argument("--forced-spectra-dir", type=Path, default=None)
    parser.add_argument("--expected-cases", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--min-episodes", type=int, default=128)
    parser.add_argument("--allow-natural-only", action="store_true",
                        help="Diagnostic mode only; official RL-readiness certification requires --forced-spectra-dir")
    parser.add_argument("--max-balanced-spectra-query-rate", type=float, default=0.35)
    parser.add_argument("--min-harmonic-spectra-query-rate", type=float, default=0.625)
    parser.add_argument("--min-harmonic-repair-rate", type=float, default=0.50)
    parser.add_argument("--max-quiet-false-harmonic-rate", type=float, default=0.05)
    parser.add_argument("--max-immediate-retries-per-128", type=int, default=15)
    parser.add_argument("--min-solve-rate", type=float, default=75.0 / 128.0)
    args = parser.parse_args(argv)

    records = load_episode_records(args.episodes_dir)
    forced = load_episode_records(args.forced_spectra_dir) if args.forced_spectra_dir is not None else ()
    expected = load_expected_case_ids(args.expected_cases) if args.expected_cases is not None else None
    report = audit_episodes(
        records,
        forced_spectra_records=forced,
        expected_case_ids=expected,
        natural_adapter=_read_eval_adapter(args.episodes_dir),
        forced_adapter=_read_eval_adapter(args.forced_spectra_dir) if args.forced_spectra_dir is not None else None,
        min_episodes=args.min_episodes,
        require_forced_spectra=not args.allow_natural_only,
        max_balanced_spectra_query_rate=args.max_balanced_spectra_query_rate,
        min_harmonic_spectra_query_rate=args.min_harmonic_spectra_query_rate,
        min_harmonic_repair_rate=args.min_harmonic_repair_rate,
        max_quiet_false_harmonic_rate=args.max_quiet_false_harmonic_rate,
        max_immediate_retries_per_128=args.max_immediate_retries_per_128,
        min_solve_rate=args.min_solve_rate,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
