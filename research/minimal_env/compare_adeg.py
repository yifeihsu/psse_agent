r"""Compare matched greedy A/D/E/G evaluations at one zero-based iteration.

python -m research.minimal_env.compare_adeg --runs OUT --reference REF.json \
    --seed 20261202 --iteration 2 --output comparison.json

Repeat --seed for paired runs. REF maps every scenario_id to {truth: bool, expert: bool}.
Supply --clusters with an independently justified case -> cluster JSON map for intervals,
or --independent-cases only if each case really is independent. Positive paired differences
favor the first arm. The primary contrast is G minus E retention on starting successes.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

ARMS = "ADEG"
PAIRS = ("GE", "GA", "DA", "ED")
COSTS = ("wls_solves", "substation_solves", "parameter_fits", "measurement_repairs", "tool_errors")


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)


def _check_ids(rows, expected, source):
    missing, extra = set(expected) - set(rows), set(rows) - set(expected)
    if missing or extra:
        raise ValueError(f"{source}: case IDs differ, missing {sorted(missing)[:3]}, extra {sorted(extra)[:3]}")


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"expected nonnegative integer for {name}, got {value!r}")
    return value


def ratio(n, d):
    return n / d if d else None


def _episode_costs(folder, rows):
    """Detailed costs are absent from evaluation.json. Never impute missing costs as zero."""
    if not folder.exists():
        return
    seen = set()
    for path in folder.glob("*.json"):
        record = read(path)
        key = record["scenario_id"]
        if key not in rows or key in seen:
            raise ValueError(f"{path}: unexpected or duplicate episode {key}")
        seen.add(key)
        row, score = rows[key], record["score"]
        physical = score["physical"]
        tools = [str((s.get("action") or {}).get("tool")) for s in record["steps"]]
        if (tools != row["actions"] or score["solved"] != row["solved"]
                or score["strict"]["solved"] != row["strict_solved"] or score["declared"] != row["declared"]
                or record["outcome"] != row["outcome"] or record.get("compound_class") != row["class"]
                or (physical["true_errors"], physical["repaired"], physical["damaged"])
                != (row["errors"], row["repaired"], row["damaged"])):
            raise ValueError(f"{path}: episode does not match evaluation")
        raw = dict(score["cost"], tool_errors=score["tool_errors"])
        row["cost"] = {k: _count(raw[k], k) for k in COSTS}
        row["action_count"] = _count(score["actions"], "actions")
    _check_ids(seen, rows, folder)


def load(path, reference, iteration):
    data = read(path)
    if (data.get("contract") != "minimal_model_evaluation_v1" or not data.get("suite")
            or not data.get("adapter") or data.get("settings", {}).get("decoding") != "greedy"
            or data.get("iteration") != iteration or (iteration is None and not data.get("baseline"))):
        raise ValueError(f"{path}: expected completed greedy evaluation at requested checkpoint")
    rows = {}
    for row in data["episodes"]:
        key = row["scenario_id"]
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError(f"{path}: invalid or duplicate scenario_id {key!r}")
        errors, fixed, damage = (_count(row[k], k) for k in ("errors", "repaired", "damaged"))
        if (fixed > errors or row["solved"] is not (fixed == errors and not damage)
                or type(row["strict_solved"]) is not bool or row["declared"] not in (None, "resolved", "unresolved")
                or not isinstance(row["actions"], list) or not all(isinstance(a, str) for a in row["actions"])):
            raise ValueError(f"{path}: invalid outcome for {key}")
        # A prompt-limit refusal appends a placeholder step without executing it.
        count = len(row["actions"]) - int(row["outcome"] == "prompt_limit" and row["actions"][-1:] == ["None"])
        rows[key] = {k: row[k] for k in ("class", "errors", "repaired", "damaged", "solved", "strict_solved",
                                         "declared", "outcome", "actions")}
        rows[key]["action_count"] = count
    _check_ids(rows, reference, path)
    _episode_costs(path.parent / "evaluation" / "episodes", rows)
    totals = data["summary"]["totals"]
    if (totals["cases"] != len(rows) or totals["solved"] != sum(r["solved"] for r in rows.values())
            or totals["strict_solved"] != sum(r["strict_solved"] for r in rows.values())):
        raise ValueError(f"{path}: evaluation totals disagree with episodes")
    costs = {k: _count(totals[k], k) for k in COSTS}
    if all("cost" in r for r in rows.values()) and any(
            sum(r["cost"][k] for r in rows.values()) != costs[k] for k in COSTS):
        raise ValueError(f"{path}: solver or tool error totals disagree with episodes")
    return data, rows, costs


def summary(rows, totals=None):
    n = len(rows)
    solved = sum(r["solved"] for r in rows)
    claims = sum(r["declared"] == "resolved" for r in rows)
    good = sum(r["solved"] and r["declared"] == "resolved" for r in rows)
    if totals is None and rows and all("cost" in r for r in rows):
        totals = {k: sum(r["cost"][k] for r in rows) for k in COSTS}
    return dict(cases=n, solved=solved, repair_rate=ratio(solved, n),
                strict_solved=sum(r["strict_solved"] for r in rows),
                solved_and_declared=good, solved_not_declared=solved - good,
                solved_handed_off=sum(r["solved"] and r["declared"] == "unresolved" for r in rows),
                declared_resolved=claims, declaration_coverage=ratio(claims, n),
                false_resolved=claims - good, error_among_claims=ratio(claims - good, claims),
                damage_cases=sum(r["damaged"] > 0 for r in rows),
                damaged_objects=sum(r["damaged"] for r in rows),
                all_errors_repaired_with_damage=sum(r["repaired"] == r["errors"] and r["damaged"] > 0 for r in rows),
                undo=sum(r["actions"].count("undo") for r in rows),
                line_fit_calls=sum(r["actions"].count("correct_parameters") for r in rows),
                budget_exhausted=sum(r["outcome"] == "budget_exhausted" for r in rows),
                mean_actions=ratio(sum(r["action_count"] for r in rows), n), solver_and_error_counts=totals)


def exact_mcnemar(wins, losses):
    """Two-sided conditional binomial test of equal discordance probabilities."""
    n = wins + losses
    return min(1.0, (2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1))) / (1 << n))


def paired(first, second, ids):
    wins = sorted((first - second) & ids)
    losses = sorted((second - first) & ids)
    return dict(cases=len(ids), wins=len(wins), losses=len(losses), won_ids=wins, lost_ids=losses,
                delta=ratio(len(wins) - len(losses), len(ids)),
                mcnemar_p=exact_mcnemar(len(wins), len(losses)) if ids else None)


def _percentile(ordered, p):
    pos = (len(ordered) - 1) * p
    lo = math.floor(pos)
    return ordered[lo] + (pos - lo) * (ordered[math.ceil(pos)] - ordered[lo])


def aggregate(differences, ids, clusters, draws, seed):
    """Average over matched seeds first, then resample whole clusters with case weighting."""
    if not ids:
        return dict(mean=None, seed_range=None, ci95=None, reason="empty denominator")
    values = [sum(d[i] for i in ids) / len(ids) for d in differences]
    out = dict(mean=statistics.mean(values), seed_range=[min(values), max(values)], ci95=None)
    if clusters is None:
        return dict(out, reason="independent clusters not specified")
    groups = defaultdict(list)
    for i in sorted(ids):
        groups[clusters[i]].append(sum(d[i] for d in differences))
    blocks = [(sum(v), len(v) * len(differences)) for v in groups.values()]
    out["clusters"] = len(blocks)
    if len(blocks) < 2:
        return dict(out, reason="fewer than two independent clusters")
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        sums, counts = zip(*rng.choices(blocks, k=len(blocks)))
        samples.append(sum(sums) / sum(counts))
    samples.sort()
    out["ci95"] = [_percentile(samples, p) for p in (.025, .975)]
    return out


def _steps(folder):
    path = folder / "update_report.json"
    if not path.exists():
        return None
    report = read(path)
    if report.get("integrity", {}).get("ok") is False:
        raise ValueError(f"{path}: update failed integrity checks")
    steps = (report.get("optimizer") or {}).get("steps_after")
    return None if steps is None else _count(steps, "steps_after")


def compare(runs, reference, seeds, iteration=2, *, clusters=None, draws=5000, bootstrap_seed=20261207):
    if not seeds or len(set(seeds)) != len(seeds) or iteration < 0 or draws < 1:
        raise ValueError("provide distinct seeds, a nonnegative iteration and positive bootstrap count")
    if not reference or any(not i.strip() or any(type(r.get(k)) is not bool for k in ("truth", "expert"))
                            for i, r in reference.items()):
        raise ValueError("reference requires truth and expert booleans for each scenario_id")
    if clusters is not None:
        _check_ids(clusters, reference, "clusters")
        if any(type(c) not in (str, int) or not str(c).strip() for c in clusters.values()):
            raise ValueError("cluster IDs must be nonempty strings or integers")
    ids = set(reference)
    u = {i for i in ids if reference[i]["truth"]}
    if not u:
        raise ValueError("reference has no truth-repairable cases")
    expert = {i for i in u if reference[i]["expert"]}
    baseline = identity = None
    per_seed, effects, steps = {}, defaultdict(list), []
    for seed in seeds:
        path = runs / f"seed_{seed}"
        by_arm, counts, metadata = {}, {}, {}
        for arm in ARMS:
            root = path / arm
            config = root / "paired_config.json"
            if config.exists():
                cfg = read(config)["config"]
                if cfg["seed"] != seed or cfg["counterfactual"]["arm"] != arm:
                    raise ValueError(f"{config}: wrong seed or arm")
            base, start, costs = load(root / "baseline/evaluation.json", reference, None)
            key = (base["adapter"], base["suite"], base["settings"])
            if baseline is None:
                baseline, identity = start, key
            if identity != key or baseline != start:
                raise ValueError(f"{root}: starting adapter, evaluation settings or baseline episodes differ")
            by_arm["start"], counts["start"] = start, costs
            checkpoint = root / f"iteration_{iteration:03d}"
            data, rows, totals = load(checkpoint / "evaluation.json", reference, iteration)
            if (data["suite"], data["settings"]) != identity[1:] or any(
                    (rows[i]["class"], rows[i]["errors"]) != (start[i]["class"], start[i]["errors"]) for i in ids):
                raise ValueError(f"{checkpoint}: suite, settings or case definitions differ")
            by_arm[arm], counts[arm] = rows, totals
            steps.append(_steps(checkpoint))
            # A copied evaluation can have valid IDs and still belong to the wrong arm.
            # Compare the portable run suffix, since archives can move between hosts.
            suffix = data["adapter"].replace("\\", "/").rstrip("/").split("/")[-4:]
            if suffix[-1] == "adapter" and suffix != [path.name, arm, checkpoint.name, "adapter"]:
                raise ValueError(f"{checkpoint}: adapter belongs to another run or checkpoint")
            if any(m["adapter"] == data["adapter"] for m in metadata.values()):
                raise ValueError(f"{checkpoint}: duplicate adapter across arms")
            metadata[arm] = dict(adapter=data["adapter"], optimizer_steps=steps[-1], evaluation=str(checkpoint / "evaluation.json"))

        solved = {a: {i for i, r in rows.items() if r["solved"]} for a, rows in by_arm.items()}
        b0 = u & solved["start"]
        strata = dict(all=ids, U=u, outside_U=ids - u, B0=b0, missed_at_start=u - b0,
                      expert_in_U=expert, nonexpert_in_U=u - expert)
        strata.update({f"class_in_U/{name}": {i for i in u if baseline[i]["class"] == name}
                       for name in sorted({baseline[i]["class"] for i in u}, key=str)})
        metrics = {}
        for group, subset in strata.items():
            metrics[group] = {}
            for arm, rows in by_arm.items():
                m = summary([rows[i] for i in subset], counts[arm] if group == "all" else None)
                m["new_vs_start"] = len(subset & (solved[arm] - solved["start"]))
                m["lost_vs_start"] = len(subset & (solved["start"] - solved[arm]))
                initial = len(subset & solved["start"])
                m["starting_successes"] = initial
                m["loss_rate"] = ratio(m["lost_vs_start"], initial)
                m["retention_rate"] = ratio(initial - m["lost_vs_start"], initial)
                m["extra_line_fit_calls_vs_start"] = sum(rows[i]["actions"].count("correct_parameters")
                                                        - baseline[i]["actions"].count("correct_parameters") for i in subset)
                metrics[group][arm] = m
        comparisons = {}
        for pair in PAIRS:
            first, second = (solved[a] for a in pair)
            comparisons[pair] = {}
            diff = {i: int(i in first) - int(i in second) for i in ids}
            for group in ("U", "B0", "missed_at_start", "all"):
                comparisons[pair][group] = paired(first, second, strata[group])
                effects[pair, group].append(diff)
        e, g = (solved[a] & (u - b0) for a in "EG")
        overlap = dict(E_new_kept_by_G=sorted(e & g), E_new_lost_by_G=sorted(e - g), G_only_new=sorted(g - e),
                       share_E_new_kept=ratio(len(e & g), len(e)), new_delta=len(g) - len(e),
                       retention_count_delta=len(b0 & solved["G"]) - len(b0 & solved["E"]))
        per_seed[str(seed)] = dict(checkpoints=metadata, metrics=metrics, paired=comparisons, G_vs_E=overlap,
                                   vs_start={a: paired(solved[a], solved["start"], u) for a in ARMS},
                                   cases={i: dict(reference=reference[i], cluster=clusters[i] if clusters else None,
                                                  arms={a: rows[i] for a, rows in by_arm.items()}) for i in sorted(ids)})
    combined = {pair: {group: aggregate(d, strata[group], clusters, draws, bootstrap_seed)
                       for (p, group), d in effects.items() if p == pair} for pair in PAIRS}
    return dict(contract="minimal_adeg_comparison_v1", iteration=iteration, observed_optimizer_steps=steps,
                all_at_step_17=all(s == 17 for s in steps), suite=identity[1], starting_adapter=identity[0],
                primary="GE/B0 retention difference at step 17", key_secondary="GA/U physical repair difference",
                interpretation="Paired physical success, first minus second. Exact two-sided case McNemar p values "
                               "are unadjusted and assume independent cases. Percentile intervals resample supplied "
                               "independent clusters within each denominator, conditional on these seeds. Null costs "
                               "mean detailed episode files were unavailable. Extra line-fit calls are signed count "
                               "changes, not judgments that a fit was unnecessary. Iteration alone does not verify steps.",
                bootstrap=dict(draws=draws, seed=bootstrap_seed) if clusters is not None else None,
                per_seed=per_seed, across_seeds=combined)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--seed", action="append", type=int, help="repeat for multiple seeds, default 20261202")
    parser.add_argument("--iteration", type=int, default=2)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clusters", type=Path)
    group.add_argument("--independent-cases", action="store_true")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261207)
    parser.add_argument("--output", type=Path, help="JSON destination (default stdout)")
    args = parser.parse_args(argv)
    try:
        ref = read(args.reference)
        clusters = read(args.clusters) if args.clusters else ({i: i for i in ref} if args.independent_cases else None)
        report = compare(args.runs, ref, args.seed or [20261202], args.iteration, clusters=clusters,
                         draws=args.draws, bootstrap_seed=args.bootstrap_seed)
        report["reference"] = str(args.reference)
        report["cluster_source"] = str(args.clusters) if args.clusters else ("independent cases" if clusters else None)
        body = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(body + "\n", encoding="utf-8")
        else:
            print(body)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
