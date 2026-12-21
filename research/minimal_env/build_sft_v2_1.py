"""One-command ``SFT-v2.1`` de-biased demonstration builder, Option-A selector, and strict fail-closed row audit.

    python -m research.minimal_env.build_sft_v2_1 \\
        --suite output/fault_families_v2_20261206/train \\
        --output-dir output/minimal_v2_1_sft_20261220 \\
        --workers 20

Runs:
1. ``research.minimal_env.build_demonstrations`` under ``minimal_env_v2`` with ``--recoveries 1``,
   ``--negative-views 1``, ``--refusals`` and ``--breakers-last``;
2. ``research.minimal_env.select_rows`` with Option-A balanced multi-fault upsampling
   (``--repeat-class v1_compound=2``, validation untouched);
3. ``audit_sft_v2_1_rows``: enforces both negative and positive de-biasing invariants (rejecting empty splits, legacy
   F3 SFT rows where ``P(H=0 | spectra shown) == 0``, train/validation physical-root overlap, masked-step leakage,
   ``scan_dimension_mismatch`` refusals, ``success`` vs ``breakers_last`` prompt target conflicts, or missing
   disturbance / delayed ``undo(version)`` / preservation coverage).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from psse_env.minimal.env import CONTRACT_V2  # noqa: E402
from psse_env.minimal.truth import TARGET_KINDS  # noqa: E402
from research.minimal_env import build_demonstrations, select_rows  # noqa: E402
from research.minimal_env.audit_sft_v2_1 import HARMONIC_CLASSES, PHASOR_CLASSES  # noqa: E402

SPECTRA_HEADER = "== Spectra (network model of version "
PHASORS_HEADER = "== Phasors (network model of version "
REQUIRED_DEMONSTRATIONS = ("success", "negative_view", "recovery", "refusal", "breakers_last")
REQUIRED_DISTURBANCE_UNDOS = ("locate_harmonic_source", "locate_unbalance", "locate_hif")


def _target_call(row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    calls = (row.get("messages") or [])[-1].get("tool_calls") or []
    function = (calls[0].get("function") or {}) if calls else {}
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    return str(function.get("name") or ""), dict(arguments)


def _prompt_digest(row: Mapping[str, Any]) -> str:
    messages = (row.get("messages") or [])[:2]
    tools = row.get("tools") or []
    payload = json.dumps({"messages": messages, "tools": tools}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _physical_root(row: Mapping[str, Any]) -> str:
    return str(
        row.get("physical_root_fingerprint")
        or row.get("root_scenario_id")
        or row.get("scenario_id")
        or ""
    ).strip()


def audit_sft_v2_1_rows(
    selection_dir: Path,
    *,
    require_full_families: bool = True,
    min_quiet_spectra_share: float = 0.15,
    min_quiet_phasors_share: float = 0.08,
) -> dict[str, Any]:
    """Fail-closed audit of an ``SFT-v2.1`` selection directory.

    Raises ``ValueError`` when any required invariant fails (including when fed legacy F3 SFT rows or empty files).
    """
    train_path = selection_dir / "train.jsonl"
    val_path = selection_dir / "validation.jsonl"
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(f"missing train.jsonl or validation.jsonl under {selection_dir}")

    unconditional_look_leaks: list[str] = []
    masked_kind_leaks: list[str] = []
    unsolved_auxiliary_rows: list[str] = []
    quiet_view_hallucinations: list[str] = []
    structural_scan_refusals: list[str] = []

    weighted_counts: Counter[str] = Counter()
    unique_counts: Counter[str] = Counter()
    unique_demo_cases: dict[str, set[str]] = defaultdict(set)
    unique_undo_cases_by_tool: dict[str, set[str]] = defaultdict(set)
    weighted_undo_rows_by_tool: Counter[str] = Counter()
    unique_undo_modes: Counter[str] = Counter()
    refusal_categories: Counter[str] = Counter()

    train_cases: set[str] = set()
    val_cases: set[str] = set()
    train_roots: set[str] = set()
    val_roots: set[str] = set()
    train_rows = 0
    val_rows = 0
    val_repeats = 0

    spectra_shown_unique_rows = 0
    spectra_shown_non_harmonic_rows = 0
    phasors_shown_unique_rows = 0
    phasors_shown_non_phasor_rows = 0
    quiet_spectra_cases: set[str] = set()
    quiet_phasors_cases: set[str] = set()
    preservation_rows = 0

    prompt_targets_by_demo: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for split, path, case_set, root_set in (
        ("train", train_path, train_cases, train_roots),
        ("validation", val_path, val_cases, val_roots),
    ):
        with path.open("rb") as stream:
            for line_no, raw in enumerate(stream, start=1):
                if b"\r" in raw:
                    raise ValueError(f"{path.name}:{line_no} contains CR byte")
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if (row.get("metadata") or {}).get("protocol") != CONTRACT_V2:
                    raise ValueError(f"{path.name}:{line_no} protocol != {CONTRACT_V2}")
                example_id = str(row.get("example_id") or "")
                is_repeat = ":repeat" in example_id
                if split == "validation":
                    val_rows += 1
                    if is_repeat:
                        val_repeats += 1
                else:
                    train_rows += 1
                scenario_id = str(row.get("scenario_id") or "").strip()
                root_id = _physical_root(row)
                if not scenario_id or not root_id:
                    raise ValueError(f"{path.name}:{line_no} missing scenario_id or physical_root_fingerprint")
                case_set.add(scenario_id)
                root_set.add(root_id)

                minimal = row.get("minimal") or {}
                cls = str(minimal.get("class") or "")
                demo = str(minimal.get("demonstration") or "")
                kind = str(minimal.get("kind") or "")
                if kind not in TARGET_KINDS:
                    masked_kind_leaks.append(f"{split}:{example_id}:{kind}")
                if demo in ("negative_view", "recovery", "refusal", "breakers_last"):
                    if minimal.get("sequence_solved") is False:
                        unsolved_auxiliary_rows.append(f"{split}:{example_id}:{demo}")

                tool, args = _target_call(row)
                user_prompt = str(((row.get("messages") or [{}, {}])[1].get("content")) or "")
                spectra_shown = SPECTRA_HEADER in user_prompt
                phasors_shown = PHASORS_HEADER in user_prompt

                # Invariant 1: NEVER supervise inspect("spectra") on non-harmonic cases or inspect("phasors") on non-phasor cases.
                if tool == "inspect":
                    view_name = str(args.get("view") or "")
                    if view_name == "spectra" and cls not in HARMONIC_CLASSES:
                        unconditional_look_leaks.append(f"{split}:{example_id}:{cls}:spectra")
                    elif view_name == "phasors" and cls not in PHASOR_CLASSES:
                        unconditional_look_leaks.append(f"{split}:{example_id}:{cls}:phasors")

                # Invariant 2: on a quiet table, never supervise off-target reductions or locations.
                if cls not in HARMONIC_CLASSES and spectra_shown:
                    if tool == "locate_harmonic_source" or (tool == "reduce_readings" and args.get("source") == "spectra"):
                        quiet_view_hallucinations.append(f"{split}:{example_id}:spectra->{tool}")
                if cls not in PHASOR_CLASSES and phasors_shown:
                    if tool in ("locate_unbalance", "locate_hif") or (
                        tool == "reduce_readings" and args.get("source") == "phasors"
                    ):
                        quiet_view_hallucinations.append(f"{split}:{example_id}:phasors->{tool}")

                if split == "train":
                    weighted_counts[f"demo:{demo}"] += 1
                    weighted_counts[f"tool:{tool}"] += 1
                    if demo == "recovery" and tool == "undo":
                        inj = str(((minimal.get("injected_error") or {}).get("tool")) or "")
                        if inj:
                            weighted_undo_rows_by_tool[inj] += 1
                    if not is_repeat:
                        unique_counts[f"demo:{demo}"] += 1
                        unique_counts[f"tool:{tool}"] += 1
                        unique_demo_cases[demo].add(scenario_id)
                        if demo in ("success", "breakers_last"):
                            target_sig = json.dumps({"tool": tool, "arguments": args}, sort_keys=True)
                            prompt_targets_by_demo[_prompt_digest(row)][demo].add(target_sig)
                        if spectra_shown:
                            spectra_shown_unique_rows += 1
                            if cls not in HARMONIC_CLASSES:
                                spectra_shown_non_harmonic_rows += 1
                                quiet_spectra_cases.add(scenario_id)
                        if phasors_shown:
                            phasors_shown_unique_rows += 1
                            if cls not in PHASOR_CLASSES:
                                phasors_shown_non_phasor_rows += 1
                                quiet_phasors_cases.add(scenario_id)
                        # Preservation: valid recorded disturbance location + quiet second view shown -> finish("resolved").
                        if (
                            demo == "negative_view"
                            and tool == "finish"
                            and args.get("outcome") == "resolved"
                            and spectra_shown
                            and phasors_shown
                            and (cls in HARMONIC_CLASSES or cls in PHASOR_CLASSES)
                        ):
                            preservation_rows += 1
                        if demo == "recovery" and tool == "undo":
                            inj = str(((minimal.get("injected_error") or {}).get("tool")) or "")
                            if inj:
                                unique_undo_cases_by_tool[inj].add(scenario_id)
                            mode = str(minimal.get("recovery_mode") or ("delayed" if "version" in args else "immediate"))
                            unique_undo_modes[mode] += 1
                        if demo == "refusal":
                            cat = str(minimal.get("refusal_category") or "unknown")
                            refusal_categories[cat] += 1
                            if cat == "scan_dimension_mismatch":
                                structural_scan_refusals.append(example_id)

    failures: list[str] = []
    if train_rows == 0 or val_rows == 0:
        failures.append(f"empty split: train_rows={train_rows}, validation_rows={val_rows}")
    if not train_cases or not val_cases:
        failures.append(f"empty case set: train_cases={len(train_cases)}, validation_cases={len(val_cases)}")
    case_overlap = sorted(train_cases & val_cases)
    root_overlap = sorted(train_roots & val_roots)
    if case_overlap or root_overlap:
        failures.append(f"train/validation overlap: cases={case_overlap[:3]}, roots={root_overlap[:3]}")
    if val_repeats > 0:
        failures.append(f"validation view contains {val_repeats} repeated rows")
    if unconditional_look_leaks:
        failures.append(f"unconditional auxiliary look targets leaked: {unconditional_look_leaks[:5]}")
    if masked_kind_leaks:
        failures.append(f"masked non-target step kinds leaked: {masked_kind_leaks[:5]}")
    if unsolved_auxiliary_rows:
        failures.append(f"unsolved auxiliary rows present: {unsolved_auxiliary_rows[:5]}")
    if quiet_view_hallucinations:
        failures.append(f"off-target disturbance actions on quiet view: {quiet_view_hallucinations[:5]}")
    if structural_scan_refusals:
        failures.append(f"post-split scan_dimension_mismatch refusals present: {structural_scan_refusals[:5]}")

    success_breakers_conflicts = sum(
        1
        for by_demo in prompt_targets_by_demo.values()
        if "success" in by_demo and "breakers_last" in by_demo
        and len(by_demo["success"] | by_demo["breakers_last"]) > 1
    )
    if success_breakers_conflicts > 0:
        failures.append(f"success vs breakers_last identical-prompt target conflicts: {success_breakers_conflicts}")

    p_non_harm_given_spectra = (
        spectra_shown_non_harmonic_rows / spectra_shown_unique_rows if spectra_shown_unique_rows > 0 else 0.0
    )
    p_non_phasor_given_phasors = (
        phasors_shown_non_phasor_rows / phasors_shown_unique_rows if phasors_shown_unique_rows > 0 else 0.0
    )
    if spectra_shown_non_harmonic_rows == 0 or p_non_harm_given_spectra < min_quiet_spectra_share:
        failures.append(
            f"insufficient quiet-spectra prompt coverage: {spectra_shown_non_harmonic_rows}/{spectra_shown_unique_rows} "
            f"({p_non_harm_given_spectra:.3f} < {min_quiet_spectra_share:.3f})"
        )
    if phasors_shown_non_phasor_rows == 0 or p_non_phasor_given_phasors < min_quiet_phasors_share:
        failures.append(
            f"insufficient quiet-phasors prompt coverage: {phasors_shown_non_phasor_rows}/{phasors_shown_unique_rows} "
            f"({p_non_phasor_given_phasors:.3f} < {min_quiet_phasors_share:.3f})"
        )

    if require_full_families:
        missing_demos = [name for name in REQUIRED_DEMONSTRATIONS if not unique_demo_cases.get(name)]
        if missing_demos:
            failures.append(f"missing required demonstration families: {missing_demos}")
        missing_undos = [name for name in REQUIRED_DISTURBANCE_UNDOS if not unique_undo_cases_by_tool.get(name)]
        if missing_undos:
            failures.append(f"missing disturbance undo coverage for: {missing_undos}")
        for mode in ("immediate", "delayed"):
            if unique_undo_modes[mode] == 0:
                failures.append(f"missing {mode} undo recovery coverage")
        if preservation_rows == 0:
            failures.append("missing preservation contrast rows (valid location + quiet second view -> finish resolved)")

    if failures:
        raise ValueError("SFT-v2.1 row audit failed: " + " | ".join(failures))

    return {
        "passed": True,
        "train_rows": train_rows,
        "validation_rows": val_rows,
        "train_cases": len(train_cases),
        "validation_cases": len(val_cases),
        "unconditional_auxiliary_look_targets": 0,
        "success_vs_breakers_last_prompt_conflicts": success_breakers_conflicts,
        "quiet_view_exposure": {
            "spectra_shown_unique_rows": spectra_shown_unique_rows,
            "spectra_shown_non_harmonic_rows": spectra_shown_non_harmonic_rows,
            "quiet_spectra_unique_cases": len(quiet_spectra_cases),
            "p_non_harmonic_given_spectra_shown": round(p_non_harm_given_spectra, 4),
            "phasors_shown_unique_rows": phasors_shown_unique_rows,
            "phasors_shown_non_phasor_rows": phasors_shown_non_phasor_rows,
            "quiet_phasors_unique_cases": len(quiet_phasors_cases),
            "p_non_phasor_given_phasors_shown": round(p_non_phasor_given_phasors, 4),
            "preservation_contrast_rows": preservation_rows,
        },
        "unique_cases_by_demonstration": {k: len(v) for k, v in sorted(unique_demo_cases.items())},
        "unique_recovery_undo_cases_by_tool": {k: len(v) for k, v in sorted(unique_undo_cases_by_tool.items())},
        "weighted_recovery_undo_rows_by_tool": dict(sorted(weighted_undo_rows_by_tool.items())),
        "unique_recovery_undo_by_mode": dict(sorted(unique_undo_modes.items())),
        "unique_refusal_rows_by_category": dict(sorted(refusal_categories.items())),
        "unique_train_counts": dict(sorted(unique_counts.items())),
        "weighted_train_counts": dict(sorted(weighted_counts.items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--recoveries", type=int, default=1)
    parser.add_argument("--negative-views", type=int, default=1)
    parser.add_argument("--repeat-class", action="append", default=None,
                        help="repeat-class specification(s) for select_rows (default: v1_compound=2)")
    parser.add_argument("--per-class", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validation-share", type=float, default=0.06)
    parser.add_argument("--validation-rows", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--derived-case-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    demo_dir = args.output_dir / "demonstrations_train"
    sel_dir = args.output_dir / "selection_train"
    demo_argv = [
        "--suite", str(args.suite),
        "--output-dir", str(demo_dir),
        "--contract", CONTRACT_V2,
        "--workers", str(args.workers),
        "--recoveries", str(args.recoveries),
        "--negative-views", str(args.negative_views),
        "--refusals",
        "--breakers-last",
        "--seed", str(args.seed),
    ]
    if args.per_class is not None:
        demo_argv += ["--per-class", str(args.per_class)]
    if args.limit is not None:
        demo_argv += ["--limit", str(args.limit)]
    if args.derived_case_dir is not None:
        demo_argv += ["--derived-case-dir", str(args.derived_case_dir)]

    rc = build_demonstrations.main(demo_argv)
    if rc != 0:
        return rc

    repeats = args.repeat_class if args.repeat_class is not None else ["v1_compound=2"]
    sel_argv = [
        "--demonstrations", str(demo_dir),
        "--output-dir", str(sel_dir),
        "--validation-share", str(args.validation_share),
        "--validation-rows", str(args.validation_rows),
        "--seed", str(args.seed),
    ]
    for spec in repeats:
        sel_argv += ["--repeat-class", spec]
    rc = select_rows.main(sel_argv)
    if rc != 0:
        return rc

    audit = audit_sft_v2_1_rows(sel_dir)
    (sel_dir / "sft_v2_1_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
