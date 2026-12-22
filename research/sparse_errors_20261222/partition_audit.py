"""Check the cluster partition on the suite's real solves (step 1 of the cluster-first study, 2026-12-22).

    python -m research.sparse_errors_20261222.partition_audit --suite output/sparse_errors_20261222/suite \\
        --output output/sparse_errors_20261222/partition --workers 28

For every case, at the reported state: one estimate of the minimal
environment's kernel, its clusters and each cluster's test
(``psse_env.minimal.clusters``).  The truth is read afterwards, offline, to
say where each injected error fell:

* an error is **flagged** when the estimate flags its own element: a bad
  meter's own residual; a line's multiplier or one of the four flow meters on
  it (the October probe's rule);
* its **home** is the cluster of its strongest own flag, and it is **alone**
  when no other error has the same home;
* it is **inside** a cluster when the cluster's region shows its element,
  flagged or not;
* its **rank** is where its element stands in its home region's table, by
  normalized multiplier for a line and by normalized residual for a meter.

``records.jsonl`` has one line per case; ``summary.json`` the counts by class
and by number of errors.  Nothing here reaches an environment or a policy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: The level of the October probe's local test (the environment's own test is at its provider's level, 0.05).
PROBE_ALPHA = 0.01
FLOW_CHANNELS = ("Pf", "Qf", "Pt", "Qt")


def errors_of(root: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The injected errors of a case with the element each one is on (audit part; offline)."""
    compound = root["audit"]["compound"]
    solos = compound.get("solo_effects") or []
    out = []
    for position, atom in enumerate(compound["atoms"]):
        solo = solos[position] if position < len(solos) else {}
        record = {"atom": position, "target_effect_ratio": atom.get("target_effect_ratio"),
                  "effect_ratio": solo.get("effect_ratio"),
                  "alarms_alone": bool((solo.get("noisy") or {}).get("alarmed"))}
        if atom["kind"] == "parameter":
            record.update(kind="line", line=int(atom["line_index1"]))
        elif atom["kind"] == "meter":
            record.update(kind="meter", meter=int(atom["index"]), channel=str(atom["channel"]))
        else:
            raise ValueError(f"unsupported error kind {atom['kind']!r}")
        out.append(record)
    return out


def _score(value: Any) -> float:
    try:
        return abs(float(value))
    except (TypeError, ValueError):
        return 0.0


def place_errors(estimate: Mapping[str, Any], regions: Sequence[Any], errors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each error's flags, home cluster, the clusters whose region shows it, and its rank there (module docstring)."""
    meters = {int(row["index"]): row for row in estimate.get("meters") or []}
    lines = {int(row["line"]): row for row in estimate.get("lines") or []}
    line_score = {number: max(_score(row.get("lr")), _score(row.get("lx"))) for number, row in lines.items()}
    meter_score = {index: _score(row.get("residual")) for index, row in meters.items()}
    flows_of: dict[int, list[int]] = {}
    for index, row in meters.items():
        if str(row["channel"]) in FLOW_CHANNELS:
            flows_of.setdefault(int(row["at"]), []).append(index)
    cluster_of_meter = {index: region.cluster for region in regions for index in region.flagged_meters}
    cluster_of_line = {number: region.cluster for region in regions for number in region.flagged_lines}
    by_number = {region.cluster: region for region in regions}
    placed = []
    for error in errors:
        if error["kind"] == "line":
            number = int(error["line"])
            own = ([("line", number, line_score.get(number, 0.0))] if number in cluster_of_line else []) + [
                ("meter", index, meter_score[index]) for index in flows_of.get(number, []) if index in cluster_of_meter]
            inside = [region.cluster for region in regions if number in region.lines]
            score, order = line_score.get(number, 0.0), line_score
            table = lambda region: region.lines  # noqa: E731
        else:
            number = int(error["meter"])
            own = [("meter", number, meter_score.get(number, 0.0))] if number in cluster_of_meter else []
            inside = [region.cluster for region in regions if number in region.meters]
            score, order = meter_score.get(number, 0.0), meter_score
            table = lambda region: region.meters  # noqa: E731
        home = None
        if own:
            kind, element, _ = max(own, key=lambda item: item[2])
            home = (cluster_of_line if kind == "line" else cluster_of_meter)[element]
        rank_home = None
        if home is not None and number in table(by_number[home]):
            rank_home = 1 + sum(1 for other in table(by_number[home]) if order.get(other, 0.0) > score)
        placed.append({**error, "score": score, "flagged": bool(own), "home": home, "inside": inside,
                       "rank_home": rank_home, "rank_whole": 1 + sum(1 for value in order.values() if value > score)})
    return placed


def region_text(estimate: Mapping[str, Any]) -> str:
    """The text one version of an estimate takes in the prompt (the observation's own rendering)."""
    from psse_env.minimal import observation as render

    return "\n".join(render._version_block({"version": 0, "parent": None, "in_effect": True, "estimate": estimate},
                                           current=True, created_by={}))


_KERNEL: Any = None


def _init_worker(derived: str) -> None:
    global _KERNEL
    os.environ.setdefault("PSSE_MULTI_SCAN_RCOND", "sparse_symmetric")
    from psse_env.minimal.kernel import NumericalKernel

    _KERNEL = NumericalKernel(derived_case_dir=os.path.join(derived, f"worker_{os.getpid()}"))


def audit_case(root: Mapping[str, Any]) -> dict[str, Any]:
    from psse_env.minimal import clusters
    from psse_env.minimal.env import execution_part
    from psse_env.minimal.scoring import estimator_passes

    started = time.perf_counter()
    execution = execution_part(root)
    state = {"case": execution["case"], "measurements": execution["measurements"], "metadata": execution.get("metadata") or {}}
    compound = root["audit"]["compound"]
    record: dict[str, Any] = {"scenario_id": execution["scenario_id"], "class": compound["class"],
                              "count": len(compound["atoms"])}
    estimate = _KERNEL.estimate(state)
    if not estimate.get("converged"):
        return {**record, "converged": False, "error": estimate.get("error")}
    regions = clusters.partition(estimate)
    errors = place_errors(estimate, regions, errors_of(root))
    tests: list[dict[str, Any]] = []
    probe_tests: list[dict[str, Any]] = []
    if regions:
        details = clusters.residual_details(_KERNEL.providers, state)
        tests = [clusters.regional_test(details, region.meters, _KERNEL.providers.chi2_alpha) for region in regions]
        probe_tests = [clusters.regional_test(details, region.meters, PROBE_ALPHA) for region in regions]
    whole_chars = len(region_text(estimate))
    cluster_rows = []
    for region, test, probe in zip(regions, tests, probe_tests):
        cut = clusters.region_estimate(estimate, region, test)
        cluster_rows.append({
            "cluster": region.cluster, "core": list(region.core), "buses": len(region.buses), "lines": len(region.lines),
            "meters": len(region.meters), "flagged_meters": len(region.flagged_meters),
            "flagged_lines": len(region.flagged_lines), "energy": test["energy"], "threshold": test["threshold"],
            "mean": test["mean"], "dof": test["dof"], "alarm": test["alarm"], "alarm_probe_level": probe["alarm"],
            "max_residual": cut["max_residual"], "chars": len(region_text(cut)),
            "home_of": [error["atom"] for error in errors if error["home"] == region.cluster],
            "shows": [error["atom"] for error in errors if region.cluster in error["inside"]],
        })
    return {
        **record, "converged": True,
        "estimate": {key: estimate[key] for key in ("chi_square", "chi_square_threshold", "chi_square_dof", "max_residual")},
        "estimator_passes": estimator_passes(estimate),
        "whole": {"buses": estimate["bus_count"], "lines": estimate["line_count"], "meters": len(estimate["meters"]),
                  "chars": whole_chars},
        "clusters": cluster_rows, "errors": errors, "seconds": round(time.perf_counter() - started, 2),
    }


def _share(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def _quantiles(values: Sequence[float]) -> dict[str, float] | None:
    import numpy as np

    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return {"p10": float(np.percentile(array, 10)), "p50": float(np.percentile(array, 50)),
            "p90": float(np.percentile(array, 90)), "max": float(array.max()), "mean": round(float(array.mean()), 2)}


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts over a set of case records (see the module docstring for the terms)."""
    solved = [record for record in records if record.get("converged")]
    errors = [(record, error) for record in solved for error in record["errors"]]
    clusters = [(record, cluster) for record in solved for cluster in record["clusters"]]
    holding = Counter(min(len(cluster["home_of"]), 4) for _, cluster in clusters)
    with_error = sum(count for size, count in holding.items() if size >= 1)
    alone = 0
    ranks: dict[str, list[int]] = {}
    for record, error in errors:
        shared = sum(1 for other in record["errors"] if other["home"] is not None and other["home"] == error["home"])
        is_alone = error["home"] is not None and shared == 1
        alone += is_alone
        if error["rank_home"] is not None:
            ranks.setdefault(f"{error['kind']}_{'alone' if is_alone else 'shared'}", []).append(int(error["rank_home"]))
    multi = [record for record in solved if record["count"] >= 2]

    def separated(record: Mapping[str, Any]) -> bool:
        homes = [error["home"] for error in record["errors"]]
        return all(home is not None for home in homes) and len(set(homes)) == len(homes)

    def small(record: Mapping[str, Any]) -> bool:
        return all(len(cluster["home_of"]) <= 2 for cluster in record["clusters"])

    def covered(record: Mapping[str, Any]) -> bool:
        return all(error["inside"] for error in record["errors"])

    return {
        "cases": len(records),
        "converged": len(solved),
        "errors": len(errors),
        "errors_per_case": round(len(errors) / len(solved), 3) if solved else None,
        "cases_by_error_count": dict(sorted(Counter(record["count"] for record in solved).items())),
        "cases_estimator_alarms": sum(1 for record in solved if not record["estimator_passes"]),
        "cases_without_cluster": sum(1 for record in solved if not record["clusters"]),
        "clusters": len(clusters),
        "clusters_per_case": _quantiles([len(record["clusters"]) for record in solved]),
        "clusters_with_regional_alarm": sum(1 for _, cluster in clusters if cluster["alarm"]),
        "clusters_by_errors_at_home": {("4+" if size == 4 else str(size)): holding[size] for size in sorted(holding)},
        "share_of_error_clusters_by_errors_at_home": {
            ("4+" if size == 4 else str(size)): _share(holding[size], with_error) for size in sorted(holding) if size >= 1},
        "clusters_without_error_at_home": holding.get(0, 0),
        "clusters_without_error_at_home_per_case": round(holding.get(0, 0) / len(solved), 4) if solved else None,
        "clusters_showing_no_error": sum(1 for _, cluster in clusters if not cluster["shows"]),
        "errors_flagged": sum(1 for _, error in errors if error["flagged"]),
        "errors_inside_a_region": sum(1 for _, error in errors if error["inside"]),
        "errors_inside_two_or_more_regions": sum(1 for _, error in errors if len(error["inside"]) >= 2),
        "errors_alone_at_home": alone,
        "share_errors_flagged": _share(sum(1 for _, error in errors if error["flagged"]), len(errors)),
        "share_errors_inside_a_region": _share(sum(1 for _, error in errors if error["inside"]), len(errors)),
        "share_errors_alone_at_home": _share(alone, len(errors)),
        "cases_every_error_inside_a_region": sum(1 for record in solved if covered(record)),
        "cases_every_error_alone": sum(1 for record in solved if separated(record)),
        "cases_no_cluster_above_two_errors": sum(1 for record in solved if small(record)),
        "multi_error_cases": len(multi),
        "multi_error_cases_every_error_alone": sum(1 for record in multi if separated(record)),
        "multi_error_cases_no_cluster_above_two_errors": sum(1 for record in multi if small(record)),
        "region_meters": _quantiles([cluster["meters"] for _, cluster in clusters]),
        "region_meters_by_errors_at_home": {
            str(size): _quantiles([cluster["meters"] for _, cluster in clusters if min(len(cluster["home_of"]), 4) == size])
            for size in sorted(holding)},
        "share_regions_at_most_256_meters": _share(sum(1 for _, cluster in clusters if cluster["meters"] <= 256), len(clusters)),
        "region_chars": _quantiles([cluster["chars"] for _, cluster in clusters]),
        "whole_chars": _quantiles([record["whole"]["chars"] for record in solved]),
        "rank_at_home": {
            name: {"errors": len(values), "top1": _share(sum(1 for v in values if v <= 1), len(values)),
                   "top3": _share(sum(1 for v in values if v <= 3), len(values)),
                   "top5": _share(sum(1 for v in values if v <= 5), len(values))}
            for name, values in sorted(ranks.items())},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--classes", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="cases per class (a smoke run)")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    from research.minimal_env.suites import class_of, load_suite

    roots = load_suite(args.suite, args.classes)
    if args.limit:
        seen: Counter = Counter()
        kept = []
        for root in roots:
            if seen[class_of(root)] < args.limit:
                seen[class_of(root)] += 1
                kept.append(root)
        roots = kept
    args.output.mkdir(parents=True, exist_ok=True)
    derived = str(args.output / "derived_cases")
    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(derived,)) as pool:
            for number, record in enumerate(pool.map(audit_case, roots, chunksize=4), start=1):
                records.append(record)
                if number % 50 == 0 or number == len(roots):
                    print(f"{number}/{len(roots)}  {time.perf_counter() - started:.0f}s", flush=True)
    else:
        _init_worker(derived)
        for number, root in enumerate(roots, start=1):
            records.append(audit_case(root))
            if number % 10 == 0 or number == len(roots):
                print(f"{number}/{len(roots)}  {time.perf_counter() - started:.0f}s", flush=True)
    with (args.output / "records.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    from psse_env.minimal.clusters import ClusterSettings

    classes = sorted({record["class"] for record in records})
    summary = {
        "suite": str(args.suite),
        "settings": ClusterSettings().as_dict(),
        "probe_alpha": PROBE_ALPHA,
        "all": summarize(records),
        "by_class": {name: summarize([record for record in records if record["class"] == name]) for name in classes},
        "by_class_and_error_count": {
            name: {str(count): summarize([record for record in records if record["class"] == name and record["count"] == count])
                   for count in sorted({record["count"] for record in records if record["class"] == name})}
            for name in classes},
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output / "summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    brief = ("cases", "errors", "clusters", "share_errors_flagged", "share_errors_inside_a_region", "share_errors_alone_at_home",
             "cases_every_error_alone", "cases_no_cluster_above_two_errors", "clusters_without_error_at_home_per_case")
    print(json.dumps({name: {key: cell[key] for key in brief} for name, cell in summary["by_class"].items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
