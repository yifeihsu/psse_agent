"""The verification gates of a ``build_suite_v2`` output folder, as one report.

    python -m research.fault_families_20261204.gates_v2 output/<folder of one split> [--other output/<another split> ...]

Reads ``manifest.json``, ``gates.jsonl``, the class files under ``suite/`` and, when they are there,
``null_identity.jsonl`` and ``prompt_tokens.json`` (``count_tokens_v2.py`` under a Python that loads the tokenizer).
Writes ``gates_report.md`` and ``gates_summary.json`` beside them.

Gates:

1. Admission and solvable share per class, and by where a disturbance sits against the other error of its case.
2. The true object in each view: its rank in the column that carries it, at the first state and after the case's
   other errors are corrected (both tables are drawn on the operator's model as it stands), and whether every bus
   the true diagnosis names for a load or a source is a row of the table shown at that step.
3. Wrong locations: how often the estimate also clears with the disturbance located somewhere else, or not at
   all (cases built with ``--wrong-locations``).
4. Prompt size.
5. Leak audit: does a case say which class it is by anything but the physics of what it holds?
   (a) A disturbance of no size leaves the case's undisturbed state as it is (``--null-identity``).
   (b) The view columns a disturbance does not touch are distributed alike in every class: the largest
       difference between a class and the rest is compared with what shuffled class labels give.
   (c) A classifier on those columns cannot tell the new classes from the ``v1`` classes.
   (d) One form: field sets and formats.
6. Coverage: the lines, buses and breakers the errors and disturbances sit on, and the load level per class.
7. Orders of the true corrections (cases built with ``--order-sweep``).
8. Splits: no case and no label shared with the folders named by ``--other``.

Nothing here is read by the environment or by a policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DISTURBANCE_KINDS = ("hif", "unbalance", "harmonic_source")
#: The view columns that are zero, up to sensor noise, wherever the network is balanced and free of distortion
#: (``build_suite_v2.QUIET_BUS_COLUMNS`` and ``QUIET_LINE_COLUMNS``), and the kinds of disturbance that touch them.
QUIET = {
    "phasors": {"columns": ("max_v0", "max_v2", "max_p2", "max_p0", "max_s0", "max_s2", "max_f0", "max_f2", "max_t0", "max_t2"),
                "touched_by": ("hif", "unbalance")},
    "spectra": {"columns": ("max_total", "min_fit", "max_fit"), "touched_by": ("harmonic_source",)},
}
#: Gate 5b: shuffles of the class labels, and the p-value under which a view's quiet columns fail.
QUIET_SHUFFLES = 2000
QUIET_P_LIMIT = 0.01
#: A disturbance of no size must leave the undisturbed state within the three-phase solver's tolerance.
NULL_IDENTITY_LIMIT = 1e-8
#: Refusals of the null-identity check that say nothing about the data: the three-phase model takes one breaker
#: error, and some networks with a breaker error do not solve in it.
NULL_IDENTITY_EXPECTED_REFUSALS = ("three_phase_model_takes_one_breaker_error", "three_phase_solve_diverged",
                                   "three_phase_dispatch_unavailable", "opf_diverged")
GROUPS = ("errors of v1 only", "one disturbance alone", "a disturbance beside a meter error", "a disturbance beside a stale line",
          "a disturbance beside a breaker error", "two disturbances", "nothing wrong")


def auc(a: Sequence[float], b: Sequence[float]) -> float:
    """Probability that a value from ``a`` exceeds one from ``b`` (0.5: not separable)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def auc_z(value: float, first: int, second: int) -> float:
    """How many standard deviations an AUC lies from 0.5 when the two samples are draws of one distribution."""
    return (value - 0.5) / math.sqrt((first + second + 1) / (12.0 * first * second))


def largest_z(ranks: np.ndarray, member: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Class against the rest for one column: each class's AUC from its rank sum, and its distance from 0.5 (z)."""
    total = ranks.shape[0]
    area = (ranks @ member - sizes * (sizes + 1) / 2.0) / (sizes * (total - sizes))
    return area, (area - 0.5) / np.sqrt((total + 1) / (12.0 * sizes * (total - sizes)))


def share(count: int, total: int) -> str:
    return f"{count} of {total}" + (f" ({100.0 * count / total:.1f}%)" if total else "")


def group_of(spec: Any) -> str:
    kinds = tuple(getattr(spec, "disturbances", ()))
    meters = spec.meters[0] if isinstance(spec.meters, (list, tuple)) else spec.meters
    if getattr(spec, "healthy", False):
        return "nothing wrong"
    if not kinds:
        return "errors of v1 only"
    if len(kinds) > 1:
        return "two disturbances"
    if spec.breakers:
        return "a disturbance beside a breaker error"
    if spec.parameters:
        return "a disturbance beside a stale line"
    return "a disturbance beside a meter error" if int(meters) > 0 else "one disturbance alone"


def kinds_of(record: Mapping[str, Any]) -> set[str]:
    return {str(atom["kind"]) for atom in record["atoms"]}


def label_keys(record: Mapping[str, Any]) -> list[tuple]:
    """What identifies the corpus labels a case used: the fault's place and size, the load's bus and phase shares."""
    keys: list[tuple] = []
    for atom in record["atoms"]:
        if atom["kind"] == "hif":
            keys.append(("hif", int(atom["line_index1"]), str(atom["phase"]), round(float(atom["position"]), 12),
                         round(float(atom["resistance_ohm"]), 9)))
        elif atom["kind"] == "unbalance":
            shares = atom.get("fractions") or {}
            keys.append(("unbalance", int(atom["bus"]), *[round(float(shares[phase]), 12) for phase in sorted(shares)]))
    return keys


def shape_of(envelope: Mapping[str, Any]) -> str:
    """One hash of everything about a case's form that is not a value."""
    execution = envelope["execution"]
    metadata = execution["metadata"]
    telemetry = metadata.get("substation_telemetry") or {}

    def kinds(row: Mapping[str, Any]) -> list[tuple[str, str]]:
        return sorted((key, type(value).__name__ if not isinstance(value, list) else f"list{len(value)}") for key, value in row.items())

    def named(rows: Sequence[Mapping[str, Any]], *keys: str) -> list[list[Any]]:
        return [[row.get(key) for key in keys] for row in rows]

    scans = metadata.get("auxiliary_scans") or []
    # the places the rows are read at (nodes of the substation model, or buses in a folder of the first build):
    # the same in every case, whatever it holds
    places = [named(metadata["three_phase_voltages"], "node", "substation", "bus"),
              named(metadata["three_phase_branch_currents"], "branch", "from_node", "to_node", "from_bus", "to_bus"),
              named(metadata["harmonic_measurements"], "node", "substation", "bus"),
              [[key, len(scan[key])] for scan in scans for key in sorted(scan)]]
    parts = [places, sorted(metadata), sorted(execution), kinds(metadata["three_phase_voltages"][0]), kinds(metadata["three_phase_branch_currents"][0]),
             kinds(metadata["harmonic_measurements"][0]), len(metadata["three_phase_voltages"]), len(metadata["three_phase_branch_currents"]),
             len(metadata["harmonic_measurements"]), len(scans), sorted(scans[0]) if scans else None,
             sorted(metadata["parameter_scans"]), len(metadata["parameter_scans"]["z_scans"]), sorted(telemetry),
             sorted(telemetry.get("sigma") or {}), metadata.get("three_phase_sigma"), metadata.get("branch_current_sigma_pu"),
             metadata.get("harmonic_orders"), metadata.get("evidence_profile"), sorted(metadata.get("operator_noise") or {}),
             sorted(set(row.get("sigma") for row in metadata["harmonic_measurements"])), len(execution["measurements"])]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def classifier_auc(x: np.ndarray, y: np.ndarray, *, folds: int = 5, repeats: int = 3) -> tuple[float, float]:
    """Cross-validated AUC of a gradient-boosted classifier (mean and spread over the folds of all repeats)."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    scores: list[float] = []
    for repeat in range(repeats):
        split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=repeat)
        scores += list(cross_val_score(GradientBoostingClassifier(random_state=repeat), x, y, cv=split, scoring="roc_auc"))
    return float(np.mean(scores)), float(np.std(scores))


def null_auc(x: np.ndarray, y: np.ndarray, *, draws: int = 8) -> tuple[float, float]:
    """The same classifier on the same labels in a shuffled order: what "cannot tell apart" looks like at this size."""
    rng = np.random.default_rng(0)
    values = [classifier_auc(x, rng.permutation(y), repeats=1)[0] for _draw in range(draws)]
    return float(np.mean(values)), float(np.std(values))


def read_records(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (folder / "gates.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    from psse_env.providers.disturbance_cases import suite_classes
    from psse_env.providers.scenario_generator import HARMONIC_SOURCE_CANDIDATES

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--other", type=Path, nargs="*", default=[], help="folders of the other splits, for gate 8")
    parser.add_argument("--labels-dir", type=Path, default=REPO_ROOT / "output" / "ff_v2_corpora",
                        help="folder of the label corpora, to list the lines and buses a label can name")
    args = parser.parse_args(argv)
    folder = args.folder
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    drawn = read_records(folder)
    specs = suite_classes()
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in drawn:
        by_class[record["class"]].append(record)
    records = [record for record in drawn if record.get("admitted", True)]      # what a policy will meet
    checks: list[tuple[str, str, str]] = []
    out: list[str] = []
    summary: dict[str, Any] = {"folder": folder.name, "split": manifest.get("split"), "seed": manifest["seed"],
                               "source_commit": manifest.get("source_commit"), "drawn": len(drawn), "admitted": manifest["roots"],
                               "solvable": manifest["solvable"], "not_admitted": manifest["not_admitted"]}

    # ---------------------------------------------------------------- 1. admission and solvable share
    out += ["## 1. Admission and solvable share per class", "",
            "Refused at the draw: the generator's own admission (the reported model must alarm; with a disturbance the "
            "corrected model must still alarm with it and be clean without it).  Not admitted: the true diagnosis repairs "
            "every error by the terminal score and the estimate still alarms at the generator's level (chi-square at 0.01, "
            "or a normalized residual of 4).  Solvable: the true diagnosis repairs every error; the other admitted cases "
            "stay in the suite as failures of every arm.  The environment tests the chi-square at 0.05, so some repaired "
            "cases end on an estimate that fails its test; the column counts them.", "",
            "| class | asked | refused at the draw | drawn | not admitted | admitted | solvable | of these, estimate fails the "
            "environment's test at the end | actions of that path (median) | not repaired: what stayed wrong |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    summary["classes"] = {}
    groups: dict[str, Counter] = {name: Counter() for name in GROUPS}
    for name, entry in manifest["classes"].items():
        rows = by_class.get(name, [])
        mine = [record for record in rows if record.get("admitted", True)]
        solved = [record for record in mine if record["truth_pass"]["solved"]]
        failing = sum(not record["truth_pass"]["final"]["passes"] for record in solved)
        stayed: Counter = Counter()
        for record in mine:
            if not record["truth_pass"]["solved"]:
                wrong = [item["kind"] for item in record["truth_pass"]["errors"] if not item.get("repaired")]
                stayed[", ".join(sorted(wrong)) or ("damage" if record["truth_pass"]["damage"] else "estimate")] += 1
        refused = ", ".join(f"{reason} {count}" for reason, count in sorted(entry["refused_by_reason"].items())) or "none"
        actions = np.median([record["truth_pass"]["actions"] for record in solved]) if solved else float("nan")
        out.append(f"| {name} | {entry['asked']} | {refused} | {len(rows)} | {len(rows) - len(mine)} | {len(mine)} | "
                   f"{share(len(solved), len(mine))} | {failing} | {actions:g} | "
                   f"{'; '.join(f'{key}: {count}' for key, count in stayed.most_common()) or 'none'} |")
        summary["classes"][name] = {"asked": entry["asked"], "drawn": len(rows), "admitted": len(mine), "solved": len(solved),
                                    "solved_with_failing_estimate": int(failing), "refused_by_reason": entry["refused_by_reason"]}
        group = groups[group_of(specs[name])]
        group.update(classes=1, asked=entry["asked"], drawn=len(rows), admitted=len(mine), solved=len(solved),
                     refused=sum(entry["refused_by_reason"].values()))
    out += ["", "| kind of class | classes | asked | refused at the draw | drawn | not admitted | admitted | solvable |",
            "|---|---|---|---|---|---|---|---|"]
    for name in GROUPS:
        group = groups[name]
        if group["classes"]:
            out.append(f"| {name} | {group['classes']} | {group['asked']} | {group['refused']} | {group['drawn']} | "
                       f"{group['drawn'] - group['admitted']} | {group['admitted']} | {share(group['solved'], group['admitted'])} |")
    total = Counter()
    for group in groups.values():
        total.update(group)
    out.append(f"| all | {total['classes']} | {total['asked']} | {total['refused']} | {total['drawn']} | "
               f"{total['drawn'] - total['admitted']} | {total['admitted']} | {share(total['solved'], total['admitted'])} |")
    summary["groups"] = {name: dict(group) for name, group in groups.items() if group["classes"]}
    short = [name for name, entry in summary["classes"].items() if entry["drawn"] < entry["asked"]]
    checks.append(("1. admission", "counts", f"{total['admitted']} admitted of {total['drawn']} drawn, "
                   f"{total['solved']} solvable" + (f"; fewer drawn than asked in {', '.join(short)}" if short else "")))

    three_phase = [record for record in drawn if isinstance((record.get("source") or {}).get("three_phase"), Mapping)]
    careful = [record for record in three_phase if record["source"]["three_phase"].get("careful_solve")]
    if three_phase:
        beside = Counter(str(atom["cb_name"]) for record in careful for atom in record["atoms"] if atom["kind"] == "breaker")
        out += ["", f"Three-phase solves: {len(three_phase)} cases drawn hold a fault or an unbalanced load; {len(careful)} of them were "
                    "solved with the careful iteration of the units' voltage regulation (the default one did not converge)"
                    + (": by class " + ", ".join(f"{name} {count}" for name, count in sorted(Counter(record["class"] for record in careful).items()))
                       + "; by the breaker error beside it " + (", ".join(f"{name} {count}" for name, count in sorted(beside.items())) or "none")
                       if careful else "") + "."]
        summary["careful_solves"] = {"cases": len(three_phase), "careful": len(careful), "by_breaker": dict(beside),
                                     "by_class": dict(Counter(record["class"] for record in careful))}

    # by where the disturbance sits
    out += ["", "Where a disturbance sits against the other error of its case (cases drawn; a bus split and a hanging line "
                "end are the two effects of a breaker error):", "",
            "| class | the other error | relation | drawn | not admitted | admitted | solvable |", "|---|---|---|---|---|---|---|"]
    summary["relations"] = {}
    for name, rows in by_class.items():
        spec = specs[name]
        if not getattr(spec, "disturbances", ()) or not (spec.parameters or spec.breakers):
            continue
        cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for record in rows:
            other = next(atom for atom in record["atoms"] if atom["kind"] in {"parameter", "breaker"})
            effect = str(other.get("physical_effect") or "stale line").replace("_", " ")
            relation = next((item["relation"] for item in record["relations"]
                             if item.get("kinds", [None])[-1] in DISTURBANCE_KINDS), "none")
            cells[(effect, str(relation).replace("_", " "))].append(record)
        for (effect, relation), items in sorted(cells.items()):
            kept = [record for record in items if record.get("admitted", True)]
            solved = sum(record["truth_pass"]["solved"] for record in kept)
            out.append(f"| {name} | {effect} | {relation} | {len(items)} | {len(items) - len(kept)} | {len(kept)} | {share(solved, len(kept))} |")
            summary["relations"][f"{name}: {effect}, {relation}"] = {"drawn": len(items), "admitted": len(kept), "solved": int(solved)}
    out.append("")

    # ---------------------------------------------------------------- 2. the true object in each view
    out += ["## 2. The true object in each view", "",
            "Rank 1 means the true object has the extreme value of the column among all objects of the case; ties count "
            "against it.  First state of every admitted case that holds the disturbance.", "",
            "| disturbance | column | cases | rank 1 | rank 2 or 3 | worse | value at the true object (median) | best other object (median) |",
            "|---|---|---|---|---|---|---|---|"]
    summary["ranks"] = {}
    columns = (("hif", "line_rank_s0", "s0 of the line", "s0", "next_s0"), ("hif", "phase_rank", "largest of sa, sb, sc on the line", None, None),
               ("unbalance", "bus_rank_p2", "p2 of the bus", "p2", "next_p2"), ("unbalance", "bus_rank_p0", "p0 of the bus", "p0", None),
               ("unbalance", "bus_rank_v2", "v2 of the bus", "v2", None),
               ("harmonic", "bus_rank_fit", "fit of the bus (smallest)", "fit", "next_fit"),
               ("harmonic", "bus_rank_total", "total of the bus", None, None))
    for kind, key, label, own, other in columns:
        rows = [record["views"][kind] for record in records if kind in (record.get("views") or {}) and record["views"][kind].get(key) is not None]
        if not rows:
            continue
        ranks = [int(row[key]) for row in rows]
        first, near = sum(rank == 1 for rank in ranks), sum(rank in (2, 3) for rank in ranks)
        own_text = f"{np.median([row[own] for row in rows]):.4g}" if own else ""
        other_text = f"{np.median([row[other] for row in rows]):.4g}" if other else ""
        out.append(f"| {kind} | {label} | {len(rows)} | {share(first, len(rows))} | {near} | {len(rows) - first - near} | {own_text} | {other_text} |")
        summary["ranks"][f"{kind}:{key}"] = {"cases": len(rows), "rank1": first, "rank2or3": near}
    carried = (("hif", "line_rank_s0", "hif", "faulted line by s0"), ("unbalance", "bus_rank_p2", "unbalance", "unbalanced bus by p2"),
               ("unbalance", "bus_rank_p0", "unbalance_p0", "unbalanced bus by p0"), ("harmonic", "bus_rank_fit", "harmonic", "source bus by fit"))
    out += ["", "The same by class, for the columns that carry the object (rank 1 of cases):", "",
            "| class | " + " | ".join(label for _kind, _key, _tag, label in carried) + " |", "|---|" + "---|" * len(carried)]
    summary["ranks_by_class"] = {}
    for name in manifest["classes"]:
        cells = []
        for kind, key, tag, _label in carried:
            rows = [record["views"][kind] for record in by_class.get(name, []) if record.get("admitted", True)
                    and kind in (record.get("views") or {}) and record["views"][kind].get(key) is not None]
            cells.append(share(sum(int(row[key]) == 1 for row in rows), len(rows)) if rows else "")
            if rows:
                summary["ranks_by_class"][f"{name}:{tag}"] = {"cases": len(rows), "rank1": sum(int(row[key]) == 1 for row in rows)}
        if any(cells):
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    # where the column does not put the true object first
    ranked = [record for record in records if ((record.get("views") or {}).get("unbalance") or {}).get("bus_rank_p2") is not None]
    behind = [record for record in ranked if int(record["views"]["unbalance"]["bus_rank_p2"]) != 1]
    if behind:
        with_fault = [record for record in behind if "first_bus_p2_at_fault_end" in record["views"]["unbalance"]]
        at_end = sum(bool(record["views"]["unbalance"]["first_bus_p2_at_fault_end"]) for record in with_fault)
        by_p0 = [record for record in behind if record["views"]["unbalance"].get("bus_rank_p0") is not None]
        p0_first = sum(int(record["views"]["unbalance"]["bus_rank_p0"]) == 1 for record in by_p0)
        out += ["", f"Unbalanced bus not first by `p2`: {len(behind)} cases ({dict(Counter(record['class'] for record in behind))}); "
                    f"{len(with_fault)} of them also hold a fault, and in {at_end} of these the first bus is an end of the faulted line."
                    + (f"  By `p0` the bus is first in {p0_first} of these {len(by_p0)}." if by_p0 else "")]
        summary["unbalance_not_first"] = {"cases": len(behind), "with_fault": len(with_fault), "first_bus_at_fault_end": at_end,
                                          "first_by_p0": p0_first if by_p0 else None}
    two = [record["views"]["unbalance"] for record in ranked if record["views"]["unbalance"].get("bus_rank_p0") is not None]
    if two:
        either = sum(1 in (int(row["bus_rank_p2"]), int(row["bus_rank_p0"])) for row in two)
        both = sum(int(row["bus_rank_p2"]) == 1 and int(row["bus_rank_p0"]) == 1 for row in two)
        out += ["", f"Unbalanced bus first by `p2` and by `p0`: {share(both, len(two))}; by one of the two: {share(either, len(two))}; "
                    f"by neither: {len(two) - either}."]
        summary["unbalance_two_columns"] = {"cases": len(two), "both": both, "either": either}
    without_row = Counter()
    for record in records:
        for stage in ("views", "views_after_corrections"):
            found = record.get(stage) or {}
            if "unbalance" in found and "row_bus" in found["unbalance"] and found["unbalance"].get("bus_rank_p2") is None:
                without_row[f"{stage}: unbalanced load"] += 1
            if "harmonic" in found and "row_bus" in found["harmonic"] and found["harmonic"].get("bus_rank_total") is None:
                without_row[f"{stage}: harmonic source"] += 1
    summary["object_without_row"] = dict(without_row)
    if without_row:
        out += ["", "The bus that holds the load or the source has no row in the table: " + ", ".join(f"{key} {count}" for key, count in sorted(without_row.items())) + "."]

    after_records = [record for record in records if record.get("views_after_corrections")]
    summary["after_corrections"] = {}
    summary["harmonic_after_corrections"] = {}
    if after_records:
        out += ["", "Both tables are drawn on the operator's network model as it stands: a row for every bus of that model, the "
                    "currents summed over the lines that end on a bus in it, and the spectra's fit through its network.  The true "
                    "object first in its column at the first state, and after the case's other errors are corrected with the tools "
                    "(the true corrections of breakers, lines and meters, each as its tool performs it on the readings as they are).  "
                    "A breaker correction that splits a bus gives the tables a bus more; the load or the source is then looked up on "
                    "the bus that holds it.", "",
                "| class | column | cases | first at the first state | first after the corrections | tables with another number of buses "
                "after | object on a bus of another number after | corrections that failed |", "|---|---|---|---|---|---|---|---|"]
        for name in manifest["classes"]:
            for kind, key, tag, label in carried:
                rows = [record for record in after_records if record["class"] == name and kind in record["views_after_corrections"]
                        and kind in record["views"] and record["views"][kind].get(key) is not None
                        and record["views_after_corrections"][kind].get(key) is not None]
                if not rows:
                    continue
                before_first = sum(int(record["views"][kind][key]) == 1 for record in rows)
                after_first = sum(int(record["views_after_corrections"][kind][key]) == 1 for record in rows)
                resized = sum(record["views_after_corrections"].get("bus_rows") != record["views"].get("bus_rows") for record in rows)
                renamed = sum(record["views_after_corrections"][kind].get("row_bus") not in (None, record["views_after_corrections"][kind].get("bus"))
                              for record in rows)
                failed = sum(status != "ok" for record in rows for status in record["views_after_corrections"].get("statuses") or [])
                out.append(f"| {name} | {label} | {len(rows)} | {share(before_first, len(rows))} | {share(after_first, len(rows))} | {resized} | "
                           f"{'' if kind == 'hif' else renamed} | {failed} |")
                summary["after_corrections"][f"{name}:{tag}"] = {"cases": len(rows), "first_before": before_first, "first_after": after_first,
                                                                 "resized": resized, "renamed": renamed, "failed_corrections": failed}
                if tag == "harmonic":
                    summary["harmonic_after_corrections"][name] = {"cases": len(rows), "first_before": before_first, "first_after": after_first,
                                                                   "failed_corrections": failed}

    # the true diagnosis's own path: is every bus it names a row of the table it was shown?
    if any("located_rows" in record["truth_pass"] for record in records):
        tool_of = {"unbalance": "locate_unbalance", "harmonic_source": "locate_harmonic_source"}
        located = [(record, item) for record in records for item in record["truth_pass"].get("located_rows") or []]
        outside = [record["class"] for record, item in located if item["in_table"] is False]
        unseen = [record["class"] for record, item in located if item["in_table"] is None]
        elsewhere = 0
        for record, item in located:
            planning = {tool_of[atom["kind"]]: int(atom["bus"]) for atom in record["atoms"] if atom["kind"] in tool_of}
            elsewhere += int(item["bus"] != planning.get(item["tool"]))
        twice = Counter(view for record in records for view, count in Counter(record["truth_pass"].get("looks") or []).items()
                        if count > 1 and view != "breakers")
        skipped = sum(int(record["truth_pass"].get("skipped_looks") or 0) for record in records)
        out += ["", f"The true diagnosis's own path: {len(located)} locations of a load or a source.  The bus named is a row of the table "
                    f"shown at that step in {len(located) - len(outside) - len(unseen)}"
                    + (f", not a row in {len(outside)} ({dict(Counter(outside))})" if outside else "")
                    + (f", named with the view not shown in {len(unseen)} ({dict(Counter(unseen))})" if unseen else "")
                    + f"; in {elsewhere} the load or the source sits on a bus of another number than its planning bus.  Cases that look at "
                    f"a view a second time because a breaker correction changed the buses in between: "
                    + (", ".join(f"{view} {count}" for view, count in sorted(twice.items())) or "none")
                    + f"; looks left out for lack of actions: {skipped}."]
        summary["located_rows"] = {"locations": len(located), "outside": len(outside), "view_not_shown": len(unseen),
                                   "on_another_bus": elsewhere, "looked_twice": dict(twice), "skipped_looks": skipped}
        checks.append(("2b. located bus in the shown table", "PASS" if not outside and not unseen and not without_row else "FAIL",
                       f"{len(located) - len(outside) - len(unseen)} of {len(located)} buses the true diagnosis names are rows of the table "
                       f"shown at that step" + (f"; objects without a row: {dict(without_row)}" if without_row else "")))
    worst = min((entry["rank1"] / entry["cases"] for key, entry in summary["ranks"].items()
                 if key in {"hif:line_rank_s0", "unbalance:bus_rank_p2", "harmonic:bus_rank_fit"}), default=float("nan"))
    # after the 2b line, so the order of the checks stays that of the report
    position = next((index for index, check in enumerate(checks) if check[0].startswith("2b.")), len(checks))
    checks.insert(position, ("2. views", "counts", "true object first in its column: " + "; ".join(
        f"{label} {share(summary['ranks'][key]['rank1'], summary['ranks'][key]['cases'])}"
        for key, label in (("hif:line_rank_s0", "faulted line by s0"), ("unbalance:bus_rank_p2", "unbalanced bus by p2"),
                           ("unbalance:bus_rank_p0", "unbalanced bus by p0"), ("harmonic:bus_rank_fit", "source bus by fit"))
        if key in summary["ranks"])))
    summary["ranks_worst_share"] = worst
    out.append("")

    # ---------------------------------------------------------------- 3. wrong locations
    tried = [record for record in records if record.get("wrong_locations")]
    out += ["## 3. Does the estimate tell a right location from a wrong one?", ""]
    summary["wrong_locations"] = {}
    if tried:
        out += ["Cases with one disturbance and nothing else wrong.  Each cell counts cases whose estimate passes after the actions named.", "",
                "| class | cases | no action | reduction alone | reduction and true location | true location, no reduction | "
                "wrong locations tried | wrong locations that also clear | cases with one or more |",
                "|---|---|---|---|---|---|---|---|---|"]
        for name in manifest["classes"]:
            rows = [record["wrong_locations"] for record in tried if record["class"] == name]
            if not rows:
                continue
            tested = sum(row["tested"] for row in rows)
            also = sum(len(row["also_clear"]) for row in rows)
            out.append(f"| {name} | {len(rows)} | {sum(row['nothing'] for row in rows)} | {sum(row['reduction_alone'] for row in rows)} | "
                       f"{sum(row['true_location'] for row in rows)} | {sum(row['true_location_without_reduction'] for row in rows)} | "
                       f"{tested} | {share(also, tested)} | {sum(bool(row['also_clear']) for row in rows)} |")
            summary["wrong_locations"][name] = {"cases": len(rows), "tested": tested, "also_clear": also,
                                                "reduction_alone": sum(row["reduction_alone"] for row in rows),
                                                "true_location": sum(row["true_location"] for row in rows),
                                                "true_without_reduction": sum(row["true_location_without_reduction"] for row in rows)}
        checks.append(("3. wrong locations", "counts", "; ".join(
            f"{name}: {100 * entry['also_clear'] / max(1, entry['tested']):.1f}% of wrong locations also clear"
            for name, entry in summary["wrong_locations"].items())))
    else:
        out.append("Not run for this folder (`--wrong-locations`).")
    out.append("")

    # ---------------------------------------------------------------- 4. prompt size
    out += ["## 4. Prompt size", "", "Characters of the user message (system prompt and tool list are fixed).  The last stage, where "
            "the folder has it: the true diagnosis's own actions, its looks included, with the phasors and the spectra shown "
            "first and the breakers read at the last version, so that the three views and two versions' tables are in the "
            "prompt (the stage before it leaves the breaker table out).", "",
            "| stage | median | largest | system | tools |", "|---|---|---|---|---|"]
    summary["prompt_chars"] = {}
    for stage in ("first", "both_views", "after_true_diagnosis_with_both_views", "end_of_true_diagnosis_with_every_view"):
        if not all(stage in record["prompt"] for record in records):
            continue
        sizes = [record["prompt"][stage]["user"] for record in records]
        system = sorted({record["prompt"][stage]["system"] for record in records})
        tools = sorted({record["prompt"][stage]["tools"] for record in records})
        out.append(f"| {stage.replace('_', ' ')} | {int(np.median(sizes))} | {max(sizes)} | {system[0]} to {system[-1]} | {tools[0]} to {tools[-1]} |")
        summary["prompt_chars"][stage] = {"median": int(np.median(sizes)), "max": int(max(sizes))}
    tokens_path = folder / "prompt_tokens.json"
    if tokens_path.is_file():
        tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
        out += ["", f"Tokens of the whole rendered prompt (system, tools and user through the chat template; {tokens['tokenizer']}), "
                    f"{tokens['prompts']} sampled prompts:", "", "| stage | median | largest | characters per token |", "|---|---|---|---|"]
        for stage, entry in tokens["stages"].items():
            out.append(f"| {stage.replace('_', ' ')} | {entry['median']} | {entry['max']} | {entry['chars_per_token']:.2f} |")
        summary["prompt_tokens"] = tokens["stages"]
        checks.append(("4. prompt size", "counts", "largest prompt " + str(max(entry["max"] for entry in tokens["stages"].values())) + " tokens"))
    else:
        checks.append(("4. prompt size", "counts", f"largest user message {max(entry['max'] for entry in summary['prompt_chars'].values())} "
                                                   "characters (no token count in the folder)"))
    out.append("")

    # ---------------------------------------------------------------- 5. leak audit
    out += ["## 5. Leak audit", "",
            "Every class is drawn by one generator on one model, and a disturbance enters a case only as the difference of "
            "two solves of the case's own true network, laid over its undisturbed state.  So a case can differ from one "
            "without the disturbance only by what the disturbance does.  The four checks below test that.", ""]
    # (a) null identity
    identity_path = folder / "null_identity.jsonl"
    summary["null_identity"] = {}
    out += ["### 5a. A disturbance of no size", ""]
    if identity_path.is_file():
        identity = [json.loads(line) for line in identity_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out += [f"{len(identity)} cases of {len({row['class'] for row in identity})} classes.  On the case's own true network (its stale "
                "lines, its breaker error): a fault of a billion per unit at the place of its own fault (a drawn place where it "
                "has none), an unbalanced load with equal phase shares, a harmonic source of zero distortion.  Largest change "
                "of the undisturbed state, in per unit:", "",
                "| disturbance of no size | cases solved | substation readings | phasors | spectra | refused (reason: cases) |",
                "|---|---|---|---|---|---|"]
        largest = 0.0
        unexpected: Counter = Counter()
        whole: Counter = Counter(row["refused"] for row in identity if "refused" in row)
        for kind in ("hif", "unbalance", "harmonic"):
            rows = [row[kind] for row in identity if kind in row]
            done = [row for row in rows if "refused" not in row]
            refused = Counter(row["refused"] for row in rows if "refused" in row)
            unexpected.update({reason: count for reason, count in refused.items() if reason not in NULL_IDENTITY_EXPECTED_REFUSALS})
            cells = [max((row[key] for row in done), default=float("nan")) for key in ("readings", "phasors", "spectra")]
            largest = max([largest, *[value for value in cells if value == value]])
            out.append(f"| {kind} | {len(done)} | {cells[0]:.1e} | {cells[1]:.1e} | {cells[2]:.1e} | "
                       f"{', '.join(f'{reason}: {count}' for reason, count in sorted(refused.items())) or 'none'} |")
            summary["null_identity"][kind] = {"cases": len(done), "readings": cells[0], "phasors": cells[1], "spectra": cells[2],
                                              "refused": dict(refused)}
        unexpected.update({reason: count for reason, count in whole.items() if reason not in NULL_IDENTITY_EXPECTED_REFUSALS})
        if whole:
            out += ["", "Cases whose undisturbed state could not be solved again: " + ", ".join(f"{reason}: {count}" for reason, count in sorted(whole.items())) + "."]
        by_kind_of_class: dict[str, list[float]] = defaultdict(list)
        for row in identity:
            values = [row[kind][key] for kind in ("hif", "unbalance", "harmonic") if kind in row and "refused" not in row[kind]
                      for key in ("readings", "phasors", "spectra")]
            if values:
                by_kind_of_class[group_of(specs[row["class"]])].append(max(values))
        out += ["", "Largest change by kind of class: " + "; ".join(f"{name} {max(values):.1e} ({len(values)} cases)"
                                                                     for name, values in by_kind_of_class.items()) + ".", ""]
        verdict = "PASS" if largest < NULL_IDENTITY_LIMIT and not unexpected else "FAIL"
        checks.append(("5a. disturbance of no size", verdict, f"largest change {largest:.1e} per unit over {len(identity)} cases "
                       f"(limit {NULL_IDENTITY_LIMIT:.0e})" + (f"; unexpected refusals {dict(unexpected)}" if unexpected else "")))
        summary["null_identity"].update(cases=len(identity), largest=largest, unexpected_refusals=dict(unexpected))
    else:
        out += ["Not run for this folder (`--null-identity`).", ""]

    # (b) quiet columns across classes
    from scipy.stats import rankdata

    out += ["### 5b. The columns a disturbance does not touch", "",
            "A fault or an unbalanced load shows in the sequence columns of the phasor view and a harmonic source in the "
            "spectra view.  In every class without them these columns hold sensor noise alone, so their largest entry per "
            "case must be distributed alike in every such class.  Each class is compared with all the other classes of the "
            "same reference set (AUC: probability that a case of the class shows the larger value; 0.5 is no difference; z: "
            "its distance from 0.5 in standard deviations of two samples of one distribution).  Among some twenty classes "
            "the largest z is near 2 by chance, so it is read against the same statistic with the class labels shuffled "
            f"({QUIET_SHUFFLES} times): p is the share of shuffles that give a largest z at least as large.", "",
            "| view | column | classes compared | cases | smallest AUC (class) | largest AUC (class) | largest abs z | "
            "shuffled labels: 95% point | p |", "|---|---|---|---|---|---|---|---|---|"]
    summary["quiet_columns"] = {}
    summary["quiet_views"] = {}
    beyond3 = beyond4 = comparisons = 0
    reference: dict[str, list[dict[str, Any]]] = {}
    rng = np.random.default_rng(0)
    for view, entry in QUIET.items():
        reference[view] = [record for record in records if not kinds_of(record) & set(entry["touched_by"])]
        rows = [record for record in reference[view]
                if all(record["views"]["background"].get(column) is not None for column in entry["columns"])]
        counts = Counter(record["class"] for record in rows)
        names = [name for name in manifest["classes"] if counts[name] >= 5]
        rows = [record for record in rows if record["class"] in names]
        if len(names) < 2:
            continue
        label = np.array([names.index(record["class"]) for record in rows])
        member = np.eye(len(names))[label]
        sizes = member.sum(axis=0)
        orders = [rng.permutation(len(rows)) for _shuffle in range(QUIET_SHUFFLES)]
        shuffled = np.zeros((QUIET_SHUFFLES, len(entry["columns"])))
        found = []
        for position, column in enumerate(entry["columns"]):
            ranks = rankdata(np.array([record["views"]["background"][column] for record in rows], dtype=float))
            area, z = largest_z(ranks, member, sizes)
            for shuffle, order in enumerate(orders):
                shuffled[shuffle, position] = np.abs(largest_z(ranks, member[order], sizes)[1]).max()
            low, high = int(np.argmin(area)), int(np.argmax(area))
            worst = float(np.abs(z).max())
            found.append(worst)
            comparisons += len(names)
            beyond3 += int((np.abs(z) >= 3.0).sum())
            beyond4 += int((np.abs(z) >= 4.0).sum())
            p = float((shuffled[:, position] >= worst).mean())
            out.append(f"| {view} | {column} | {len(names)} | {len(rows)} | {area[low]:.3f} ({names[low]}) | {area[high]:.3f} ({names[high]}) | "
                       f"{worst:.2f} | {np.quantile(shuffled[:, position], 0.95):.2f} | {p:.3f} |")
            summary["quiet_columns"][f"{view}:{column}"] = {"largest_abs_z": worst, "p": p, "classes": {
                name: {"auc": float(area[index]), "z": float(z[index]), "cases": int(sizes[index])} for index, name in enumerate(names)}}
        whole = shuffled.max(axis=1)        # the same shuffles for every column of the view
        p_view = float((whole >= max(found)).mean())
        out.append(f"| {view} | every column | {len(names)} | {len(rows)} | | | {max(found):.2f} | {np.quantile(whole, 0.95):.2f} | {p_view:.3f} |")
        summary["quiet_views"][view] = {"largest_abs_z": float(max(found)), "p": p_view, "shuffled_95": float(np.quantile(whole, 0.95)),
                                        "classes": len(names), "cases": len(rows)}
    out += ["", f"{comparisons} class-against-rest comparisons in all: {beyond3} beyond 3 standard deviations, {beyond4} beyond 4.", ""]
    if summary["quiet_views"]:
        checks.append(("5b. columns a disturbance does not touch",
                       "PASS" if all(item["p"] >= QUIET_P_LIMIT for item in summary["quiet_views"].values()) else "FAIL",
                       "; ".join(f"{view}: largest z {item['largest_abs_z']:.2f} over {item['classes']} classes, p {item['p']:.2f} against "
                                 f"shuffled class labels" for view, item in summary["quiet_views"].items())
                       + f" (fails under {QUIET_P_LIMIT})"))
    summary["quiet_columns_counts"] = {"comparisons": comparisons, "beyond3": beyond3, "beyond4": beyond4}

    # (c) classifier
    out += ["### 5c. A classifier on those columns", "",
            "Gradient-boosted classifier, five folds three times: can the columns of a view tell the new classes of its "
            "reference set from the `v1` classes?  The last column is the same classifier on the same labels in a shuffled "
            "order.", "",
            "| view | new classes (cases) | v1 classes (cases) | AUC | spread over folds | shuffled labels |", "|---|---|---|---|---|---|"]
    summary["quiet_classifier"] = {}
    try:
        told = []
        for view, entry in QUIET.items():
            rows = [record for record in reference[view]
                    if all(record["views"]["background"].get(column) is not None for column in entry["columns"])]
            y = np.array([int(group_of(specs[record["class"]]) != "errors of v1 only") for record in rows])
            if min(int(y.sum()), int((1 - y).sum())) < 20:
                out.append(f"| {view} | {int(y.sum())} | {int((1 - y).sum())} | too few cases | | |")
                continue
            x = np.array([[record["views"]["background"][column] for column in entry["columns"]] for record in rows], dtype=float)
            mean, spread = classifier_auc(x, y)
            null_mean, null_spread = null_auc(x, y)
            new = sorted({record["class"] for record, label in zip(rows, y) if label})
            out.append(f"| {view} | {', '.join(new)} ({int(y.sum())}) | {int((1 - y).sum())} | {mean:.3f} | {spread:.3f} | "
                       f"{null_mean:.3f} +- {null_spread:.3f} |")
            summary["quiet_classifier"][view] = {"auc": mean, "spread": spread, "null": null_mean, "null_spread": null_spread,
                                                 "new": int(y.sum()), "v1": int((1 - y).sum())}
            if abs(mean - 0.5) > abs(null_mean - 0.5) + 3.0 * max(null_spread, 0.01):
                told.append(f"{view} {mean:.3f}")
        if summary["quiet_classifier"]:
            checks.append(("5c. classifier on those columns", "FAIL" if told else "PASS", "; ".join(
                f"{view}: AUC {entry['auc']:.3f} against {entry['null']:.3f} +- {entry['null_spread']:.3f} with shuffled labels"
                for view, entry in summary["quiet_classifier"].items())))
    except ImportError:
        out.append("scikit-learn is not available: no classifier read.")
    out.append("")

    # (d) one form
    out += ["### 5d. One form", ""]
    shapes: dict[str, Counter] = {}
    for path in sorted((folder / "suite").glob("*.json")):
        shapes[path.stem] = Counter(shape_of(envelope) for envelope in json.loads(path.read_text(encoding="utf-8")))
    distinct = sorted({shape for counter in shapes.values() for shape in counter})
    cases = sum(sum(counter.values()) for counter in shapes.values())
    out.append(f"Field sets and formats over the {cases} admitted cases: {len(distinct)} distinct ({', '.join(distinct)}).")
    if len(distinct) > 1:
        for name, counter in shapes.items():
            out.append(f"- {name}: {dict(counter)}")
    summary["formats"] = {"distinct": len(distinct), "by_class": {name: dict(counter) for name, counter in shapes.items()}}
    checks.append(("5d. one form", "PASS" if len(distinct) == 1 else "FAIL", f"{len(distinct)} distinct form over {cases} cases"))
    out.append("")

    # ---------------------------------------------------------------- 6. coverage
    out += ["## 6. Coverage", ""]
    pool: dict[str, Counter] = {"hif": Counter(), "unbalance": Counter()}
    for kind, key in (("hif", "branch_row0"), ("unbalance", "unbalance_bus")):
        corpus = (manifest.get("labels") or {}).get(kind, {}).get("corpus")
        path = args.labels_dir / str(corpus) / "samples.jsonl"
        if corpus and path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    label = json.loads(line).get("label") or {}
                    if key in label:
                        pool[kind][int(label[key]) + (1 if kind == "hif" else 0)] += 1
    objects = {"fault: line": Counter(), "fault: phase": Counter(), "unbalanced load: bus": Counter(), "harmonic source: bus": Counter(),
               "stale line": Counter(), "breaker with a hanging line end": Counter(), "breaker with a bus split": Counter(),
               "bad meter: kind of reading": Counter()}
    for record in records:
        for atom in record["atoms"]:
            if atom["kind"] == "hif":
                objects["fault: line"][int(atom["line_index1"])] += 1
                objects["fault: phase"][str(atom["phase"])] += 1
            elif atom["kind"] == "unbalance":
                objects["unbalanced load: bus"][int(atom["bus"])] += 1
            elif atom["kind"] == "harmonic_source":
                objects["harmonic source: bus"][int(atom["bus"])] += 1
            elif atom["kind"] == "parameter":
                objects["stale line"][int(atom["line_index1"])] += 1
            elif atom["kind"] == "breaker":
                objects["breaker with a bus split" if atom.get("physical_effect") == "bus_split" else "breaker with a hanging line end"][str(atom["cb_name"])] += 1
            elif atom["kind"] == "meter":
                index = int(atom["index"])
                objects["bad meter: kind of reading"]["voltage" if index < 14 else "injection" if index < 42 else "flow"] += 1
    expected = {"fault: line": sorted(pool["hif"]), "unbalanced load: bus": sorted(pool["unbalance"]),
                "harmonic source: bus": sorted(int(bus) for bus in HARMONIC_SOURCE_CANDIDATES)}
    missing: dict[str, list[int]] = {}
    out += ["Admitted cases per object (object: cases).", ""]
    for kind, counter in objects.items():
        keys = sorted(counter, key=lambda key: (isinstance(key, str), key))
        if kind.startswith("breaker"):
            out.append(f"- {kind}: {len(counter)} breakers, {sum(counter.values())} cases")
        else:
            out.append(f"- {kind}: " + ", ".join(f"{key}: {counter[key]}" for key in keys))
        if expected.get(kind):
            absent = [key for key in expected[kind] if key not in counter]
            out[-1] += f" (the labels name {len(expected[kind])} of them" + (f"; without a case: {absent})" if absent else "; all have cases)")
            if absent:
                missing[kind] = absent
    summary["objects"] = {kind: {str(key): count for key, count in counter.items()} for kind, counter in objects.items()}
    by_class_objects: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for record in records:
        for atom in record["atoms"]:
            if atom["kind"] in DISTURBANCE_KINDS:
                by_class_objects[record["class"]][atom["kind"]].add(int(atom["line_index1"] if atom["kind"] == "hif" else atom["bus"]))
    out += ["", "Distinct places per class (fault lines, unbalanced buses, source buses):", "",
            "| class | fault lines | unbalanced buses | source buses |", "|---|---|---|---|"]
    for name in manifest["classes"]:
        if name in by_class_objects:
            cells = [str(len(by_class_objects[name][kind])) if by_class_objects[name][kind] else "" for kind in DISTURBANCE_KINDS]
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    checks.append(("6. coverage", "PASS" if not missing else "FAIL",
                   "every line and bus the labels name, and every source bus, has a case" if not missing else f"without a case: {missing}"))
    out += ["", "Load level per class (the admission selects on it; it must not name the class):", "",
            "| class | cases | smallest | quartile | median | quartile | largest |", "|---|---|---|---|---|---|---|"]
    summary["load_scale"] = {}
    for name in manifest["classes"]:
        scales = [float(record["load_scale"]) for record in records if record["class"] == name]
        if scales:
            low, q1, mid, q3, high = np.quantile(scales, [0, 0.25, 0.5, 0.75, 1])
            out.append(f"| {name} | {len(scales)} | {low:.3f} | {q1:.3f} | {mid:.3f} | {q3:.3f} | {high:.3f} |")
            summary["load_scale"][name] = {"median": float(mid), "q1": float(q1), "q3": float(q3)}
    scales_by_class = {name: [float(record["load_scale"]) for record in records if record["class"] == name] for name in manifest["classes"]}
    scales_by_class = {name: values for name, values in scales_by_class.items() if len(values) >= 5}
    if len(scales_by_class) > 1:
        cells = {}
        for name, mine in scales_by_class.items():
            rest = [value for other, values in scales_by_class.items() if other != name for value in values]
            area = auc(mine, rest)
            cells[name] = (area, auc_z(area, len(mine), len(rest)))
        apart = sorted((name for name in cells if abs(cells[name][1]) >= 3.0), key=lambda name: cells[name][0])
        out += ["", "Load level of a class against all others (AUC, 0.5 is no difference): "
                + (", ".join(f"{name} {cells[name][0]:.3f}" for name in apart) + " lie beyond 3 standard deviations; the others do not."
                   if apart else "no class lies beyond 3 standard deviations.")]
        summary["load_scale_auc"] = {name: {"auc": area, "z": z} for name, (area, z) in cells.items()}
    out.append("")

    # ---------------------------------------------------------------- 7. orders
    swept = [record for record in records if record.get("order_sweep")]
    out += ["## 7. Orders of the true corrections", ""]
    summary["orders"] = {}
    if swept:
        out += ["Every order of a case's true corrections was run, up to the limit of the build.  A case counts as solved by "
                "an order when that order ends in a state the terminal score calls repaired.", "",
                "| class | cases with two or more corrections | orders run | orders that solve | cases every order solves | "
                "cases some orders solve | cases no order solves | default order fails, another solves |",
                "|---|---|---|---|---|---|---|---|"]
        precedence: dict[tuple[str, str], Counter] = defaultdict(Counter)
        for name in manifest["classes"]:
            rows = [record for record in swept if record["class"] == name]
            if not rows:
                continue
            orders = sum(len(record["order_sweep"]) for record in rows)
            solving = sum(sum(item["solved"] for item in record["order_sweep"]) for record in rows)
            every = sum(all(item["solved"] for item in record["order_sweep"]) for record in rows)
            none = sum(not any(item["solved"] for item in record["order_sweep"]) for record in rows)
            rescued = sum(not record["order_sweep"][0]["solved"] and any(item["solved"] for item in record["order_sweep"]) for record in rows)
            out.append(f"| {name} | {len(rows)} | {orders} | {share(solving, orders)} | {every} | {len(rows) - every - none} | {none} | {rescued} |")
            summary["orders"][name] = {"cases": len(rows), "orders": orders, "solving": solving, "every": every, "none": none, "rescued": rescued}
            for record in rows:
                if all(item["solved"] for item in record["order_sweep"]) or not any(item["solved"] for item in record["order_sweep"]):
                    continue      # the order decides nothing in this case
                for item in record["order_sweep"]:
                    first = {}
                    for position, tool in enumerate(item["tools"]):
                        first.setdefault(tool, position)
                    for a in first:
                        for b in first:
                            if a < b:
                                key = (a, b) if first[a] < first[b] else (b, a)
                                precedence[key][bool(item["solved"])] += 1
        decided = [(pair, counter) for pair, counter in precedence.items() if sum(counter.values()) >= 10]
        if decided:
            out += ["", "In the cases where the order decides (some orders solve, some do not): orders that solve, by which of "
                        "two tools comes first.", "", "| first | then | orders | solve |", "|---|---|---|---|"]
            for (a, b), counter in sorted(decided, key=lambda item: (min(item[0]), max(item[0]), item[0])):
                out.append(f"| {a} | {b} | {sum(counter.values())} | {share(counter[True], sum(counter.values()))} |")
            summary["precedence"] = {f"{a} before {b}": {"orders": sum(counter.values()), "solve": counter[True]} for (a, b), counter in decided}
        some = sum(entry["cases"] - entry["every"] - entry["none"] for entry in summary["orders"].values())
        cases = sum(entry["cases"] for entry in summary["orders"].values())
        checks.append(("7. orders", "counts", f"the order decides in {some} of {cases} cases with two or more corrections; "
                       f"in {sum(entry['rescued'] for entry in summary['orders'].values())} the default order fails and another solves"))
    else:
        out.append("Not run for this folder (`--order-sweep`).")
    out.append("")

    # ---------------------------------------------------------------- 8. splits
    out += ["## 8. Splits", ""]
    summary["splits"] = {}
    if args.other:
        mine_ids = {record["scenario_id"] for record in drawn}
        mine_labels = {key for record in drawn for key in label_keys(record)}
        shared_total = 0
        for other in args.other:
            theirs = read_records(other)
            other_manifest = json.loads((other / "manifest.json").read_text(encoding="utf-8"))
            ids = mine_ids & {record["scenario_id"] for record in theirs}
            labels = mine_labels & {key for record in theirs for key in label_keys(record)}
            same_corpus = [kind for kind in ("hif", "unbalance")
                           if (manifest.get("labels") or {}).get(kind, {}).get("corpus") == (other_manifest.get("labels") or {}).get(kind, {}).get("corpus")]
            shared_total += len(ids) + len(labels) + len(same_corpus) + int(other_manifest["seed"] == manifest["seed"])
            out.append(f"- against `{other.name}` ({other_manifest.get('split')}, seed {other_manifest['seed']}, {len(theirs)} cases drawn): "
                       f"{len(ids)} shared scenario ids, {len(labels)} shared labels of {len(mine_labels)} used here, "
                       f"{len(same_corpus)} shared label corpora.")
            summary["splits"][other.name] = {"shared_ids": len(ids), "shared_labels": len(labels), "shared_corpora": same_corpus}
        checks.append(("8. splits", "PASS" if shared_total == 0 else "FAIL",
                       f"no case, label, corpus or seed shared with {', '.join(other.name for other in args.other)}" if shared_total == 0
                       else "shared items: see the section"))
    else:
        out.append("No other folder named (`--other`).")
    used = Counter(key[0] for record in drawn for key in label_keys(record))
    distinct_labels = Counter(key[0] for key in {key for record in drawn for key in label_keys(record)})
    out += ["", "Labels used in this folder (a label is used at most once per class and may appear in several classes): "
            + "; ".join(f"{kind}: {used[kind]} uses of {distinct_labels[kind]} labels" for kind in sorted(used)) + "."]
    out.append("")

    model = manifest.get("three_phase_model") or {}
    if model:
        reactances = model.get("machine_x2_pu") or {}
        form = (f"Three-phase model `{model.get('name')}`: loads of {str(model.get('loads')).replace('_', ' ')}"
                + ("; units with a reactance to the negative sequence, in per unit of 100 MVA: "
                   + ", ".join(f"bus {bus} {float(value):.4f}" for bus, value in sorted(reactances.items(), key=lambda item: int(item[0])))
                   if reactances else "") + f".  Phasor and spectrum rows: `{manifest.get('auxiliary_rows')}`.")
    else:
        form = ("Three-phase model and row form are not in this manifest: a folder of the first build (stiff source at bus 1 as the "
                "only path of negative-sequence current, loads of constant power, rows per bus).")
    summary["three_phase_model"] = model or None
    summary["auxiliary_rows"] = manifest.get("auxiliary_rows")
    head = [f"# Verification gates: {folder.name}", "",
            f"Split `{manifest.get('split')}`, seed {manifest['seed']}, source commit `{manifest.get('source_commit')}`"
            + (f" with {len(manifest['source_changes'])} files changed or untracked" if manifest.get("source_changes") else "") + ".  "
            f"{len(drawn)} cases drawn in {len(manifest['classes'])} classes, {manifest['roots']} admitted "
            f"({manifest['solvable']} of them repaired by the true diagnosis), {manifest['not_admitted']} not admitted.", "", form, "",
            "| gate | result | what was found |", "|---|---|---|"]
    head += [f"| {name} | {verdict} | {detail} |" for name, verdict, detail in checks]
    head += ["", "`counts`: a gate that reports numbers and has no pass mark.", ""]
    summary["checks"] = [{"gate": name, "result": verdict, "detail": detail} for name, verdict, detail in checks]
    text = "\n".join(head + out) + "\n"
    (folder / "gates_report.md").write_text(text, encoding="utf-8")
    (folder / "gates_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
