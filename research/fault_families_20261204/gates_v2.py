"""The verification gates of a ``build_suite_v2`` output folder, as one report.

    python -m research.fault_families_20261204.gates_v2 output/fault_families_v2_stage1_20261204

Reads ``manifest.json``, ``gates.jsonl``, ``path_audit.jsonl``, the class files under ``suite/`` and, when it is
there, ``prompt_tokens.json`` (``count_tokens_v2.py`` under a Python that loads the tokenizer).  Writes
``gates_report.md`` and ``gates_summary.json`` beside them.

Gates:

1. Solvable share per class: cases the true diagnosis clears in the environment, of the cases drawn.
2. The true object in each view: its rank in the column that carries it, and how far that column separates
   cases with the disturbance from cases without.
3. Wrong locations: how often the estimate also clears with the disturbance located somewhere else, or not at all.
4. Prompt size.
5. Path audit: healthy cases through each generation path at the same load levels.  Any feature or classifier
   that tells the paths apart names the family without physics.
6. One form: field sets and formats per class, and the load level per class.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DISTURBANCE_OF = {"hif": "hif", "meter_hif": "hif", "rx_hif_same_line": "hif", "rx_hif_shared_bus": "hif", "rx_hif_distant": "hif",
                  "unbalance": "unbalance", "meter_unbalance": "unbalance", "harmonic": "harmonic", "meter_harmonic": "harmonic"}


def auc(a: Sequence[float], b: Sequence[float]) -> float:
    """Probability that a value from ``a`` exceeds one from ``b`` (0.5: not separable)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def share(count: int, total: int) -> str:
    return f"{count} of {total}" + (f" ({100.0 * count / total:.1f}%)" if total else "")


def shape_of(envelope: Mapping[str, Any]) -> str:
    """One hash of everything about a case's form that is not a value."""
    execution = envelope["execution"]
    metadata = execution["metadata"]
    telemetry = metadata.get("substation_telemetry") or {}

    def kinds(row: Mapping[str, Any]) -> list[tuple[str, str]]:
        return sorted((key, type(value).__name__ if not isinstance(value, list) else f"list{len(value)}") for key, value in row.items())

    scans = metadata.get("auxiliary_scans") or []
    parts = [sorted(metadata), sorted(execution), kinds(metadata["three_phase_voltages"][0]), kinds(metadata["three_phase_branch_currents"][0]),
             kinds(metadata["harmonic_measurements"][0]), len(metadata["three_phase_voltages"]), len(metadata["three_phase_branch_currents"]),
             len(metadata["harmonic_measurements"]), len(scans), sorted(scans[0]) if scans else None,
             sorted(metadata["parameter_scans"]), len(metadata["parameter_scans"]["z_scans"]), sorted(telemetry),
             sorted(telemetry.get("sigma") or {}), metadata.get("three_phase_sigma"), metadata.get("branch_current_sigma_pu"),
             metadata.get("harmonic_orders"), metadata.get("evidence_profile"), sorted(metadata.get("operator_noise") or {}),
             sorted(set(row.get("sigma") for row in metadata["harmonic_measurements"]))]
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


def null_auc(x: np.ndarray, *, draws: int = 6) -> tuple[float, float]:
    """The same classifier on labels that mean nothing: what "cannot tell apart" looks like at this size."""
    rng = np.random.default_rng(0)
    values = []
    for _draw in range(draws):
        y = rng.permutation(np.arange(len(x)) % 2)
        values.append(classifier_auc(x, y, repeats=1)[0])
    return float(np.mean(values)), float(np.std(values))


def main(argv: Sequence[str] | None = None) -> int:
    folder = Path((argv if argv is not None else sys.argv[1:])[0])
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (folder / "gates.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_class[record["class"]].append(record)
    out: list[str] = [f"# Verification gates: {folder.name}", "",
                      f"Source commit `{manifest.get('source_commit')}`, seed {manifest['seed']}, {len(records)} cases drawn, "
                      f"{manifest['roots']} admitted ({manifest['solvable']} of them repaired by the true diagnosis), "
                      f"{manifest['not_admitted']} not admitted.", ""]
    summary: dict[str, Any] = {"cases": len(records), "admitted": manifest["roots"], "solvable": manifest["solvable"],
                               "not_admitted": manifest["not_admitted"]}

    # ---------------------------------------------------------------- 1. solvable share
    out += ["## 1. Admission and solvable share per class", "",
            "Not admitted: the true diagnosis repairs every error by the terminal score and the estimate still alarms at the "
            "generator's level (chi-square at 0.01, or a normalized residual of 4).  Solvable: the true diagnosis repairs "
            "every error; the other admitted cases stay in the suite as failures of every arm.  The environment tests the "
            "chi-square at 0.05, so some repaired cases end on an estimate that fails its test; the column counts them.", "",
            "| class | asked | refused at the draw | drawn | not admitted | admitted | solvable | of these, estimate fails the "
            "environment's test at the end | actions of that path (median) | not repaired: what stayed wrong |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    summary["solvable"] = {}
    for name, entry in manifest["classes"].items():
        drawn = by_class.get(name, [])
        mine = [record for record in drawn if record.get("admitted", True)]
        solved = [record for record in mine if record["truth_pass"]["solved"]]
        failing = sum(not record["truth_pass"]["final"]["passes"] for record in solved)
        stayed: Counter = Counter()
        for record in mine:
            if not record["truth_pass"]["solved"]:
                wrong = [item["kind"] for item in record["truth_pass"]["errors"] if not item.get("repaired")]
                stayed[", ".join(sorted(wrong)) or ("damage" if record["truth_pass"]["damage"] else "estimate")] += 1
        refused = ", ".join(f"{reason} {count}" for reason, count in sorted(entry["refused_by_reason"].items())) or "none"
        actions = np.median([record["truth_pass"]["actions"] for record in solved]) if solved else float("nan")
        out.append(f"| {name} | {entry['asked']} | {refused} | {len(drawn)} | {len(drawn) - len(mine)} | {len(mine)} | "
                   f"{share(len(solved), len(mine))} | {failing} | {actions:g} | "
                   f"{'; '.join(f'{key}: {count}' for key, count in stayed.items()) or 'none'} |")
        summary["solvable"][name] = {"drawn": len(drawn), "admitted": len(mine), "solved": len(solved),
                                     "solved_with_failing_estimate": int(failing)}
    kept = [record for record in records if record.get("admitted", True)]
    new = [record for record in kept if record["class"] in DISTURBANCE_OF and not record["mechanics_only"]]
    out += ["", f"Admitted cases with a physical disturbance (mechanics-only classes left out): "
                f"{share(sum(record['truth_pass']['solved'] for record in new), len(new))} repaired by the true diagnosis.", ""]
    records = kept      # the gates below read the admitted cases

    # ---------------------------------------------------------------- 2. the true object in each view
    out += ["## 2. The true object in each view", "",
            "Rank 1 means the true object has the extreme value of the column among all objects of the case; ties count against it.", "",
            "| disturbance | column | cases | rank 1 | rank 2 or 3 | worse | value at the true object (median) | best other object (median) |",
            "|---|---|---|---|---|---|---|---|"]
    summary["ranks"] = {}
    columns = (("hif", "line_rank_s0", "s0 of the line", "s0", "next_s0"), ("hif", "phase_rank", "largest of sa, sb, sc on the line", None, None),
               ("unbalance", "bus_rank_p2", "p2 of the bus", "p2", "next_p2"), ("unbalance", "bus_rank_v2", "v2 of the bus", "v2", None),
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
        summary["ranks"][f"{kind}:{key}"] = {"cases": len(rows), "rank1": first}
    out += ["", "How far a column separates cases with the disturbance from all other cases (probability that a case with it "
                "shows the larger column maximum; 0.5 is no separation, 1 is complete):", ""]
    summary["family_separation"] = {}
    for kind, column, label in (("hif", "max_s0", "largest s0 of a line"), ("unbalance", "max_abs_p2", "largest |p2| of a bus"),
                                ("unbalance", "max_v2", "largest v2 of a bus"), ("harmonic", "max_total", "largest total of a bus")):
        with_it = [record["views"]["background"][column] for record in records if DISTURBANCE_OF.get(record["class"]) == kind]
        without = [record["views"]["background"][column] for record in records if DISTURBANCE_OF.get(record["class"]) != kind]
        if with_it and without:
            value = auc(with_it, without)
            out.append(f"- {label}, {kind} against the rest: {value:.3f} (with it: median {np.median(with_it):.4g}, smallest {min(with_it):.4g}; "
                       f"without: median {np.median(without):.4g}, largest {max(without):.4g})")
            summary["family_separation"][f"{kind}:{column}"] = value
    out.append("")

    # ---------------------------------------------------------------- 3. wrong locations
    out += ["## 3. Does the estimate tell a right location from a wrong one?", "",
            "Cases with one disturbance and nothing else wrong.  Each row counts cases whose estimate passes after the actions named.", "",
            "| class | cases | no action | reduction alone | reduction and true location | true location, no reduction | "
            "wrong locations tried | wrong locations that also clear | cases with one or more |",
            "|---|---|---|---|---|---|---|---|---|"]
    summary["wrong_locations"] = {}
    for name in ("hif", "unbalance", "harmonic"):
        rows = [record["wrong_locations"] for record in by_class.get(name, []) if record.get("wrong_locations")]
        if not rows:
            continue
        tested = sum(row["tested"] for row in rows)
        also = sum(len(row["also_clear"]) for row in rows)
        out.append(f"| {name} | {len(rows)} | {sum(row['nothing'] for row in rows)} | {sum(row['reduction_alone'] for row in rows)} | "
                   f"{sum(row['true_location'] for row in rows)} | {sum(row['true_location_without_reduction'] for row in rows)} | "
                   f"{tested} | {share(also, tested)} | {sum(bool(row['also_clear']) for row in rows)} |")
        summary["wrong_locations"][name] = {"cases": len(rows), "tested": tested, "also_clear": also,
                                            "reduction_alone": sum(row["reduction_alone"] for row in rows),
                                            "true_without_reduction": sum(row["true_location_without_reduction"] for row in rows)}
    out.append("")

    # ---------------------------------------------------------------- 4. prompt size
    out += ["## 4. Prompt size", "", "Characters of the user message (system prompt and tool list are fixed per kind of case).", "",
            "| stage | median | largest | system | tools |", "|---|---|---|---|---|"]
    summary["prompt_chars"] = {}
    for stage in ("first", "both_views", "after_true_diagnosis_with_both_views"):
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
    out.append("")

    # ---------------------------------------------------------------- 5. path audit
    audit_path = folder / "path_audit.jsonl"
    if audit_path.is_file():
        audit = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        paths = sorted({row["path"] for row in audit})
        names = sorted(audit[0]["features"])
        per = {path: [row for row in audit if row["path"] == path] for path in paths}
        out += ["## 5. Path audit: healthy cases through each generation path", "",
                f"{', '.join(f'{path} {len(rows)}' for path, rows in per.items())} cases at the same {len(per[paths[0]])} load levels.  "
                f"Formats: {len({row['shape'] for row in audit})} distinct.  Alarms on the reported model: "
                + ", ".join(f"{path} {int(sum(row['features']['alarmed'] for row in rows))}" for path, rows in per.items()) + ".", ""]
        summary["path_audit"] = {"cases_per_path": len(per[paths[0]]), "formats": len({row["shape"] for row in audit}),
                                 "alarms": {path: int(sum(row["features"]["alarmed"] for row in rows)) for path, rows in per.items()}}
        base = paths[0]
        out += [f"Single features, probability that a case of the other path shows the larger value than one of `{base}` (0.5: cannot tell):", "",
                "| feature | " + " | ".join(f"median {path}" for path in paths) + " | " + " | ".join(f"{path} vs {base}" for path in paths[1:]) + " |",
                "|---|" + "---|" * (2 * len(paths) - 1)]
        worst: dict[str, tuple[float, str]] = {path: (0.0, "") for path in paths[1:]}
        for name in names:
            values = {path: [row["features"][name] for row in per[path]] for path in paths}
            aucs = {path: auc(values[path], values[base]) for path in paths[1:]}
            for path, value in aucs.items():
                if abs(value - 0.5) > worst[path][0]:
                    worst[path] = (abs(value - 0.5), name)
            out.append(f"| {name} | " + " | ".join(f"{np.median(values[path]):.4g}" for path in paths) + " | "
                       + " | ".join(f"{aucs[path]:.3f}" for path in paths[1:]) + " |")
        out.append("")
        try:
            sets = {
                "the features above": lambda rows: np.array([[row["features"][name] for name in names] for row in rows]),
                "readings minus phasors, channel by channel (mean over the scans, in sigmas)": lambda rows: np.array([row["beside"] for row in rows]),
                "the 122 readings alone": lambda rows: np.array([row["readings"] for row in rows]),
                "all of these together": lambda rows: np.array([[row["features"][name] for name in names] + row["beside"] + row["readings"]
                                                               for row in rows]),
            }
            out += ["Gradient-boosted classifier, five folds three times, area under the curve (0.5: cannot tell).  "
                    "The last column is the same classifier on labels that mean nothing.", "",
                    "| pair | inputs | AUC | spread over folds | meaningless labels |", "|---|---|---|---|---|"]
            summary["path_audit"]["classifier"] = {}
            pairs = [(paths[i], paths[j]) for i in range(len(paths)) for j in range(i + 1, len(paths))]
            for first, second in pairs:
                rows = per[first] + per[second]
                y = np.array([0] * len(per[first]) + [1] * len(per[second]))
                for label, make in sets.items():
                    x = make(rows)
                    mean, spread = classifier_auc(x, y)
                    null_mean, null_spread = null_auc(x)
                    out.append(f"| {first} vs {second} | {label} | {mean:.3f} | {spread:.3f} | {null_mean:.3f} +- {null_spread:.3f} |")
                    summary["path_audit"]["classifier"][f"{first} vs {second}: {label}"] = {"auc": mean, "spread": spread, "null": null_mean,
                                                                                            "null_spread": null_spread}
        except ImportError:
            out.append("scikit-learn is not available: no classifier read.")
        out.append("")

    # ---------------------------------------------------------------- 6. one form
    out += ["## 6. One form", ""]
    shapes: dict[str, Counter] = {}
    suite_dir = folder / "suite"
    for path in sorted(suite_dir.glob("*.json")):
        shapes[path.stem] = Counter(shape_of(envelope) for envelope in json.loads(path.read_text(encoding="utf-8")))
    distinct = sorted({shape for counter in shapes.values() for shape in counter})
    out.append(f"Field sets and formats over the {sum(sum(counter.values()) for counter in shapes.values())} admitted cases: "
               f"{len(distinct)} distinct ({', '.join(distinct)}).")
    if len(distinct) > 1:
        for name, counter in shapes.items():
            out.append(f"- {name}: {dict(counter)}")
    summary["formats"] = {"distinct": len(distinct), "by_class": {name: dict(counter) for name, counter in shapes.items()}}
    out += ["", "Load level per class (the operating point must not name the class):", "",
            "| class | cases | smallest | quartile | median | quartile | largest |", "|---|---|---|---|---|---|---|"]
    for name in manifest["classes"]:
        scales = [float(record["load_scale"]) for record in by_class.get(name, [])]
        if scales:
            low, q1, mid, q3, high = np.quantile(scales, [0, 0.25, 0.5, 0.75, 1])
            out.append(f"| {name} | {len(scales)} | {low:.3f} | {q1:.3f} | {mid:.3f} | {q3:.3f} | {high:.3f} |")
    objects = {"hif": Counter(), "unbalance": Counter(), "harmonic": Counter()}
    for record in records:
        for atom in record["atoms"]:
            if atom["kind"] == "hif":
                objects["hif"][int(atom["line_index1"])] += 1
            elif atom["kind"] == "unbalance":
                objects["unbalance"][int(atom["bus"])] += 1
            elif atom["kind"] == "harmonic_source":
                objects["harmonic"][int(atom["bus"])] += 1
    out += ["", "Where the disturbances sit (object: cases):", ""]
    for kind, counter in objects.items():
        out.append(f"- {kind}: " + ", ".join(f"{key}: {count}" for key, count in sorted(counter.items())))
    summary["objects"] = {kind: dict(sorted(counter.items())) for kind, counter in objects.items()}
    out.append("")

    text = "\n".join(out) + "\n"
    (folder / "gates_report.md").write_text(text, encoding="utf-8")
    (folder / "gates_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
