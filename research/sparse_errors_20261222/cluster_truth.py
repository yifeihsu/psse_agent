"""Truth-built sequences on the variable-count suite: the whole network, and cluster by cluster (2026-12-22).

    python -m research.sparse_errors_20261222.cluster_truth --suite output/sparse_errors_20261222/suite \\
        --output output/sparse_errors_20261222/truth --workers 28 [--stamp]

Two privileged passes per case, both through the minimal environment and both
scored by its audits.  They read the truth to choose the corrections and give
reference numbers only.

**Whole network.**  ``psse_env.minimal.truth.build_success`` as on IEEE 14:
the true lines one fit each, the true meters as one group, ``finish``, with
other orders tried when the first does not end repaired.  With ``--stamp``
its outcome is written into the suite as ``audit.compound.truth_pass``, the
solvable set an evaluation is split by (``solved`` is this pass, as on
IEEE 14; the other passes' outcomes are recorded beside it).

Where that pass leaves the case unrepaired it runs once more with **second
fits**: after the first order, the true objects still unrepaired are corrected
again, at most twice, inside the same sixteen actions.  This is the control
for the pass below, whose later episodes fit a line again.

**Cluster by cluster.**  A fixed outer loop over episodes:

1. estimate the current state and partition it (``psse_env.minimal.clusters``);
   stop when the estimator passes both tests, when every cluster has been
   worked since the state last changed, when the estimator alarms and
   nothing is flagged, or at the episode limit (24);
2. take, among the clusters not yet worked, the one with the largest regional
   excess (its energy minus the energy's mean);
3. run one episode of ``RegionDiagnosisEnv`` on its region from the current
   state, with the corrections of the true errors the region shows that are
   not yet repaired (the same builder and order rule; with none, ``finish``
   at once);
4. the episode's final state is the next current state, and an episode that
   changed the state reopens every cluster.

An episode is scored against a truth cut to its own errors: every other
object's reference is its value when the episode opened, so an error left to
another cluster is neither this episode's miss nor its damage.  The case is
scored at the end against the whole truth, all or nothing, as every case is.

The outer loop is a rule (which cluster next, when to stop).  It reads the
estimate only, never the truth; the truth chooses the corrections inside an
episode and nothing else.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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

BR_R, BR_X = 2, 3
DEFAULT_MAX_ORDERS = 6
#: Second fits of the whole-network control (the truth builder's own number beside a disturbance).
REFIT_ROUNDS = 2
#: Episodes of one case at most: a fixed number, so that the loop's stop reads nothing of the truth.
EPISODE_LIMIT = 24


def describe(action: Mapping[str, Any]) -> dict[str, Any]:
    return {"tool": action["tool"], "arguments": copy.deepcopy(dict(action.get("arguments") or {}))}


def element_of(error: Mapping[str, Any]) -> tuple[str, int]:
    return (str(error["kind"]), int(error["line"] if error["kind"] == "line" else error["meter"]))


def cut_case(root: Mapping[str, Any], state: Mapping[str, Any], inside: Sequence[tuple[str, int]]) -> dict[str, Any]:
    """The case as one episode sees it: it opens at ``state`` and its truth is cut to the errors ``inside``.

    Every other line and meter's reference is its value in ``state``, so an
    error left to another cluster is neither a miss nor damage here, and the
    corrections of earlier episodes are part of the opening state, not changes
    this episode has to account for.
    """
    from psse_env.minimal.scoring import _branch

    truth = root["audit"]["truth"]
    lines = {number for kind, number in inside if kind == "line"}
    meters = {number for kind, number in inside if kind == "meter"}
    current = _branch(state["case"])
    clean_case = copy.deepcopy(truth["clean_case"])
    for row in range(len(clean_case["branch"])):
        if row + 1 not in lines:
            clean_case["branch"][row][BR_R] = float(current[row, BR_R])
            clean_case["branch"][row][BR_X] = float(current[row, BR_X])
    measured = [float(value) for value in state["measurements"]]
    clean_measurements = [float(value) if index in meters else measured[index]
                          for index, value in enumerate(truth["clean_measurements"])]
    cut = {
        **copy.deepcopy({key: value for key, value in truth.items() if key not in ("clean_case", "clean_measurements")}),
        "clean_case": clean_case,
        "clean_measurements": clean_measurements,
        "true_parameter_errors": [copy.deepcopy(row) for row in truth.get("true_parameter_errors") or []
                                  if int(row["line_index1"]) in lines],
        "true_measurement_errors": [copy.deepcopy(row) for row in truth.get("true_measurement_errors") or []
                                    if int(row["index"]) in meters],
        "true_topology_errors": [],
    }
    opening = root["execution"]
    metadata = dict(state.get("metadata") or {})
    execution = {**opening, "case": state["case"], "measurements": measured,
                 "metadata": {key: copy.deepcopy(metadata[key]) for key in opening.get("metadata") or {} if key in metadata}}
    return {**root, "execution": execution, "audit": {**root["audit"], "truth": cut}}


def unrepaired(comparison: Mapping[str, Any]) -> set[tuple[str, int]]:
    return {(item["kind"], int(item["line"] if item["kind"] == "line" else item["meter"]))
            for item in comparison["errors"] if not item["repaired"]}


def score_brief(score: Mapping[str, Any]) -> dict[str, Any]:
    physical = score["physical"]
    return {
        "solved": bool(score["solved"]), "strict": bool(score["strict"]["solved"]),
        "estimator_passes": bool(score["estimator_passes"]), "declared": score["declared"], "actions": int(score["actions"]),
        "tool_errors": int(score["tool_errors"]),
        "errors": [{key: item[key] for key in ("kind", "line", "meter", "repaired") if key in item} for item in physical["errors"]],
        "damage": [{key: item[key] for key in ("kind", "line", "meter") if key in item} for item in physical["damage"]],
    }


def estimate_brief(estimate: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The numbers of a whole-network estimate a test at any level can be read from."""
    if not estimate or not estimate.get("converged"):
        return None
    return {key: estimate.get(key) for key in ("chi_square", "chi_square_threshold", "chi_square_dof", "max_residual",
                                               "residual_threshold")}


def built_brief(built: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **score_brief(built["score"]),
        "order": [describe(action) for action in built["order"]],
        "sequence": [describe(step["action"]) for step in built["steps"]],
        "orders_tried": int(built["orders_tried"]), "orders_available": int(built["orders_available"]),
        "failed_corrections": [{"action": describe(item["action"]), "error_code": item.get("error_code")}
                               for item in built["failed_corrections"]],
    }


def whole_pass(root: Mapping[str, Any], env: Any, *, max_orders: int = DEFAULT_MAX_ORDERS) -> dict[str, Any]:
    """The true diagnosis in one episode on the whole network (the IEEE 14 truth pass, unchanged)."""
    from psse_env.minimal import truth

    started = time.perf_counter()
    env.aim(None)
    built = truth.build_success(root, env, max_orders=max_orders)
    if len(built["runs"]) > 1:
        # The builder tried several orders and the environment holds the last run; put the kept one back.
        built = {**built, **truth.run_order(env, root, built["order"]),
                 "runs": built["runs"], "orders_tried": built["orders_tried"], "orders_available": built["orders_available"]}
    return {**built_brief(built), "final": estimate_brief(env.whole_estimate()), "cost": dict(built["score"]["cost"]),
            "seconds": round(time.perf_counter() - started, 2)}


def whole_refit_pass(root: Mapping[str, Any], env: Any, order: Sequence[Mapping[str, Any]], *,
                     rounds: int = REFIT_ROUNDS) -> dict[str, Any]:
    """The whole-network episode in ``order``, then the true objects still unrepaired corrected once more.

    At most ``rounds`` times and inside the same action budget.  The control
    for the cluster-by-cluster pass, whose later episodes fit a line again
    when the first fit, made beside other errors, did not repair it.
    """
    from psse_env.minimal import truth

    started = time.perf_counter()
    env.aim(None)
    run = truth._Run(env, root)
    failed = truth._apply_corrections(run, order, kind=truth.KIND_CORRECTION, inspect_kind=truth.KIND_INSPECT)
    refits: list[dict[str, Any]] = []
    for _ in range(int(rounds)):
        again = truth._refits(run) if not run.env.done else []
        if not again or not run.room(reserve=len(again)):
            break
        refits += again
        failed += truth._apply_corrections(run, again, kind=truth.KIND_CORRECTION, inspect_kind=truth.KIND_INSPECT, retry=False)
    truth._finish(run)
    built = truth._record(run, demonstration="success", order=order, failed=failed)
    return {**built_brief({**built, "orders_tried": 1, "orders_available": 1}), "refits": [describe(action) for action in refits],
            "final": estimate_brief(env.whole_estimate()), "cost": dict(built["score"]["cost"]),
            "seconds": round(time.perf_counter() - started, 2)}


def cluster_pass(root: Mapping[str, Any], env: Any, *, max_orders: int = DEFAULT_MAX_ORDERS,
                 episode_limit: int = EPISODE_LIMIT) -> dict[str, Any]:
    """The true diagnosis one cluster at a time (module docstring)."""
    from psse_env.minimal import clusters, truth
    from psse_env.minimal.env import execution_part
    from psse_env.minimal.scoring import audit_scenario, estimator_passes, physical_comparison, strict_audit
    from research.sparse_errors_20261222.partition_audit import errors_of

    started = time.perf_counter()
    scenario = audit_scenario(root)
    execution = execution_part(root)
    state: dict[str, Any] = {"case": execution["case"], "measurements": list(execution["measurements"]),
                             "metadata": copy.deepcopy(dict(execution.get("metadata") or {}))}
    errors = [element_of(error) for error in errors_of(root)]
    limit = int(episode_limit)
    worked: set[tuple[int, ...]] = set()
    episodes: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    solves = Counter()
    stop = "episode_limit"
    while True:
        found = clusters.clusters_of_state(env.kernel, state, alpha=env.alpha)
        solves["partition_estimates"] += 1
        whole = found["estimate"]
        if not whole.get("converged"):
            stop = "estimate_failed"
            break
        if estimator_passes(whole):
            stop = "estimator_passes"
            break
        candidates = [(region, test) for region, test in zip(found["regions"], found["tests"]) if region.core not in worked]
        if not candidates:
            stop = "every_cluster_worked" if found["regions"] else "alarm_without_cluster"
            break
        if len(episodes) >= limit:
            break
        region, test = max(candidates, key=lambda item: item[1]["energy"] - item[1]["mean"])
        open_errors = unrepaired(physical_comparison(scenario, state))
        inside = [element for element in errors if element in open_errors
                  and element[1] in (region.lines if element[0] == "line" else region.meters)]
        case = cut_case(root, state, inside)
        env.aim(region, state)
        built = truth.build_success(case, env, max_orders=max_orders)
        if len(built["runs"]) > 1:
            # The builder tried several orders and the environment holds the last run; put the kept one back.
            built = {**built, **truth.run_order(env, case, built["order"]),
                     "runs": built["runs"], "orders_tried": built["orders_tried"], "orders_available": built["orders_available"]}
        modifications = env.modifications_in_effect()
        after = env.test()
        episodes.append({
            "episode": len(episodes) + 1,
            "region": {"cluster": region.cluster, "core": list(region.core), "buses": len(region.buses),
                       "lines": len(region.lines), "meters": len(region.meters),
                       "flagged_meters": len(region.flagged_meters), "flagged_lines": len(region.flagged_lines)},
            "clusters_open": len(found["regions"]),
            "test_before": {key: test[key] for key in ("energy", "threshold", "mean", "dof", "alarm")},
            "test_after": None if after is None else {key: after[key] for key in ("energy", "threshold", "mean", "dof", "alarm")},
            "region_passes_after": estimator_passes(env.estimate()),
            "errors_shown": [list(element) for element in inside],
            **built_brief(built),
            "corrections_in_effect": len(modifications),
        })
        solves.update({key: int(value) for key, value in built["score"]["cost"].items() if key != "seconds"})
        if modifications:
            ledger += modifications
            state = env.final_state()
            worked = set()
        else:
            worked.add(region.core)
    final = physical_comparison(scenario, state)
    strict = strict_audit(scenario, state, ledger, declared=None)
    last = found["estimate"]
    shown = {tuple(element) for episode in episodes for element in map(tuple, episode["errors_shown"])}
    return {
        "solved": bool(final["solved"]), "strict": bool(strict["solved"]), "strict_reasons": strict["reasons"],
        "estimator_passes": bool(last.get("converged")) and estimator_passes(last), "final": estimate_brief(last),
        "clusters_left": len(found["regions"]) if last.get("converged") else None,
        "stop": stop, "episodes": episodes, "episode_count": len(episodes),
        "actions": sum(episode["actions"] for episode in episodes),
        "corrections_in_effect": len(ledger),
        "errors": [{key: item[key] for key in ("kind", "line", "meter", "repaired") if key in item} for item in final["errors"]],
        "errors_never_shown": [list(element) for element in errors if element not in shown],
        "damage": [{key: item[key] for key in ("kind", "line", "meter") if key in item} for item in final["damage"]],
        "solves": dict(solves), "seconds": round(time.perf_counter() - started, 2),
    }


_ENV: Any = None
_OPTIONS: dict[str, Any] = {}


def _init_worker(derived: str, options: Mapping[str, Any]) -> None:
    global _ENV, _OPTIONS
    os.environ.setdefault("PSSE_MULTI_SCAN_RCOND", "sparse_symmetric")
    from psse_env.minimal.clusters import RegionDiagnosisEnv
    from psse_env.minimal.kernel import NumericalKernel

    _OPTIONS = dict(options)
    _ENV = RegionDiagnosisEnv(NumericalKernel(derived_case_dir=os.path.join(derived, f"worker_{os.getpid()}")),
                              max_actions=int(options["max_actions"]))


def run_case(root: Mapping[str, Any]) -> dict[str, Any]:
    compound = root["audit"]["compound"]
    record: dict[str, Any] = {"scenario_id": root["execution"]["scenario_id"], "class": compound["class"],
                              "count": len(compound["atoms"])}
    for name, run in (("whole", whole_pass), ("clusters", cluster_pass)):
        if name in _OPTIONS["passes"]:
            try:
                record[name] = run(root, _ENV, max_orders=int(_OPTIONS["max_orders"]))
            except Exception as error:  # one case's failure is a record, not the end of the run
                record[name] = {"error": f"{type(error).__name__}: {error}"}
    whole = record.get("whole")
    if whole is not None and "error" not in whole and not whole["solved"]:
        # Where one fit per line already repairs the case, second fits have nothing to do and the control is that run.
        try:
            record["whole_refit"] = whole_refit_pass(root, _ENV, whole["order"])
        except Exception as error:
            record["whole_refit"] = {"error": f"{type(error).__name__}: {error}"}
    return record


def _share(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"cases": len(records), "errors": sum(record["count"] for record in records)}
    for name in ("whole", "clusters"):
        done = [record[name] for record in records if name in record and "error" not in record[name]]
        if not any(name in record for record in records):
            continue
        cell: dict[str, Any] = {
            "ran": len(done),
            "failed_to_run": sum(1 for record in records if name in record and "error" in record[name]),
            "solved": sum(1 for item in done if item["solved"]),
            "solved_both_audits": sum(1 for item in done if item["solved"] and item["strict"]),
            "estimator_passes": sum(1 for item in done if item["estimator_passes"]),
            "solved_and_estimator_passes": sum(1 for item in done if item["solved"] and item["estimator_passes"]),
            "errors_repaired": sum(1 for item in done for error in item["errors"] if error["repaired"]),
            "errors_total": sum(len(item["errors"]) for item in done),
            "cases_with_damage": sum(1 for item in done if item["damage"]),
            "actions_mean": round(sum(item["actions"] for item in done) / len(done), 2) if done else None,
        }
        cell["share_solved"] = _share(cell["solved"], len(done))
        cell["share_errors_repaired"] = _share(cell["errors_repaired"], cell["errors_total"])
        if name == "clusters":
            episodes = [episode for item in done for episode in item["episodes"]]
            with_errors = [episode for episode in episodes if episode["errors_shown"]]
            cell.update({
                "stop": dict(Counter(item["stop"] for item in done)),
                "episodes": len(episodes),
                "episodes_per_case_mean": round(len(episodes) / len(done), 2) if done else None,
                "episodes_showing_an_error": len(with_errors),
                "episodes_showing_an_error_solved": sum(1 for episode in with_errors if episode["solved"]),
                "episodes_showing_an_error_solved_and_region_passes": sum(
                    1 for episode in with_errors if episode["solved"] and episode["region_passes_after"]),
                "episodes_showing_no_error": len(episodes) - len(with_errors),
                "episodes_by_errors_shown": dict(sorted(Counter(min(len(episode["errors_shown"]), 4) for episode in episodes).items())),
                "episode_actions_max": max((episode["actions"] for episode in episodes), default=0),
                "cases_with_an_error_never_shown": sum(1 for item in done if item["errors_never_shown"]),
                "errors_never_shown": sum(len(item["errors_never_shown"]) for item in done),
            })
        out[name] = cell
    again = [record["whole_refit"] for record in records if "whole_refit" in record]
    if "whole" in out:
        # The control ran only where one fit a line left the case unrepaired; elsewhere it is that run.
        rescued = sum(1 for item in again if "error" not in item and item["solved"])
        out["whole_refit"] = {"ran": len(again), "failed_to_run": sum(1 for item in again if "error" in item),
                              "solved_where_it_ran": rescued, "solved_with_the_plain_pass": out["whole"]["solved"] + rescued}

    def whole_solved(record: Mapping[str, Any]) -> bool:
        item = record.get("whole_refit")
        return bool(record["whole"]["solved"] or (item is not None and "error" not in item and item["solved"]))

    both = [record for record in records if all(name in record and "error" not in record[name] for name in ("whole", "clusters"))]
    if both:
        out["both_passes"] = {
            "cases": len(both),
            "solved_by_both": sum(1 for record in both if record["whole"]["solved"] and record["clusters"]["solved"]),
            "whole_only": sum(1 for record in both if record["whole"]["solved"] and not record["clusters"]["solved"]),
            "clusters_only": sum(1 for record in both if not record["whole"]["solved"] and record["clusters"]["solved"]),
            "neither": sum(1 for record in both if not record["whole"]["solved"] and not record["clusters"]["solved"]),
        }
        out["second_fits_against_clusters"] = {
            "cases": len(both),
            "solved_by_both": sum(1 for record in both if whole_solved(record) and record["clusters"]["solved"]),
            "whole_only": sum(1 for record in both if whole_solved(record) and not record["clusters"]["solved"]),
            "clusters_only": sum(1 for record in both if not whole_solved(record) and record["clusters"]["solved"]),
            "neither": sum(1 for record in both if not whole_solved(record) and not record["clusters"]["solved"]),
        }
    return out


def stamp(suite: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Write each case's whole-network truth pass into the suite's class files (``audit.compound.truth_pass``)."""
    from research.minimal_env.suites import suite_files

    by_case = {record["scenario_id"]: record["whole"] for record in records
               if "whole" in record and "error" not in record["whole"]}
    others = {record["scenario_id"]: {name: bool(record[name]["solved"]) for name in ("whole_refit", "clusters")
                                      if name in record and "error" not in record[name]} for record in records}
    written: dict[str, int] = {}
    solvable: dict[str, int] = {}
    for name, source in suite_files(suite):
        rows = json.loads(source.read_text(encoding="utf-8"))
        for row in rows:
            whole = by_case.get(row["execution"]["scenario_id"])
            if whole is None:
                raise ValueError(f"case {row['execution']['scenario_id']} has no whole-network truth pass to record")
            other = others.get(row["execution"]["scenario_id"]) or {}
            row["audit"]["compound"]["truth_pass"] = {
                "solved": bool(whole["solved"]), "strict": bool(whole["strict"]),
                "estimate_passes": bool(whole["estimator_passes"]), "order": whole["order"],
                "actions": int(whole["actions"]), "orders_tried": int(whole["orders_tried"]),
                # The other two passes, where they ran: second fits on the whole network, and cluster by cluster.
                "solved_with_second_fits": bool(whole["solved"] or other.get("whole_refit", False)),
                **({"solved_cluster_by_cluster": other["clusters"]} if "clusters" in other else {})}
        source.write_bytes((json.dumps(rows, sort_keys=True) + "\n").encode("utf-8"))
        written[name] = len(rows)
        solvable[name] = sum(1 for row in rows if row["audit"]["compound"]["truth_pass"]["solved"])
    manifest_path = suite / "manifest.json"
    if manifest_path.exists():
        # The class files changed: the manifest says so, with their new hashes and the solvable counts.
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, entry in (manifest.get("files") or {}).items():
            entry["sha256"] = hashlib.sha256((suite / entry["path"]).read_bytes()).hexdigest()
        manifest["truth_pass"] = {"pass": "whole network, psse_env.minimal.truth.build_success", "cases_by_class": written,
                                  "solvable_by_class": solvable}
        manifest_path.write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return {"cases_by_class": written, "solvable_by_class": solvable}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--classes", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="cases per class (a smoke run)")
    parser.add_argument("--passes", nargs="+", default=["whole", "clusters"], choices=("whole", "clusters"))
    parser.add_argument("--max-actions", type=int, default=16, help="action budget of one episode")
    parser.add_argument("--max-orders", type=int, default=DEFAULT_MAX_ORDERS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stamp", action="store_true", help="write the whole-network pass into the suite as truth_pass")
    parser.add_argument("--stamp-from", type=Path, default=None,
                        help="run nothing: write the whole-network pass of these stored records into the suite")
    args = parser.parse_args(argv)
    if args.stamp and (args.limit or args.classes or "whole" not in args.passes):
        parser.error("--stamp needs the whole-network pass on every case of the suite")
    if args.stamp_from is not None:
        with args.stamp_from.open(encoding="utf-8") as stream:
            print(json.dumps(stamp(args.suite, [json.loads(line) for line in stream if line.strip()]), indent=2), flush=True)
        return 0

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
    options = {"passes": list(args.passes), "max_actions": int(args.max_actions), "max_orders": int(args.max_orders)}
    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(derived, options)) as pool:
            for number, record in enumerate(pool.map(run_case, roots, chunksize=2), start=1):
                records.append(record)
                if number % 25 == 0 or number == len(roots):
                    print(f"{number}/{len(roots)}  {time.perf_counter() - started:.0f}s", flush=True)
    else:
        _init_worker(derived, options)
        for number, root in enumerate(roots, start=1):
            records.append(run_case(root))
            if number % 5 == 0 or number == len(roots):
                print(f"{number}/{len(roots)}  {time.perf_counter() - started:.0f}s", flush=True)
    with (args.output / "records.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    classes = sorted({record["class"] for record in records})
    summary = {
        "suite": str(args.suite), "options": options,
        "all": summarize(records),
        "by_class": {name: summarize([record for record in records if record["class"] == name]) for name in classes},
        "by_class_and_error_count": {
            name: {str(count): summarize([record for record in records if record["class"] == name and record["count"] == count])
                   for count in sorted({record["count"] for record in records if record["class"] == name})}
            for name in classes},
        "seconds": round(time.perf_counter() - started, 1),
    }
    if args.stamp:
        summary["stamped"] = stamp(args.suite, records)
    (args.output / "summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps(summary["by_class"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
