"""Compare greedy G-R versus A on matched scenarios and actual optimizer steps.

The primary endpoint is the physical repair difference on U at step 17.
Other steps and metrics are secondary. Supply --clusters with an exact JSON
mapping from case ID to independent cluster ID for conditional intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from research.minimal_env import compare_adeg as ev


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _sealed(path):
    payload = ev.read(path)
    expected = payload.pop("sha256", None)
    if expected != _digest(payload):
        raise ValueError(f"{path}: invalid manifest checksum")
    return payload


def _provenance(root, seed, arm, iteration):
    """Compare sealed training manifests. Later samples come from different policies."""
    marker = _sealed(root / "paired_config.json")
    cfg = marker["config"]
    scalar = cfg["scalar_training"]
    if (
        cfg.pop("seed") != seed
        or scalar.pop("arm") != arm
        or cfg.get("focus")
        or cfg.get("counterfactual")
        or not marker["contract"]
    ):
        raise ValueError(f"{root}: unexpected seed, arm or protocol")
    cfg.pop("output_dir")
    scalar.pop("first_batch_from", None)
    weights = scalar.pop("weights", None)
    forks = cfg.pop("forks")
    if bool(forks.get("enabled")) != (arm == "G-R") or (
        arm == "G-R" and not forks.get("scalar_only")
    ):
        raise ValueError(f"{root}: unexpected fork settings")
    rounds = []
    for j in range(iteration + 1):
        path = root / f"iteration_{j:03d}" / "paired_batch.json"
        batch = _sealed(path)
        ctx = batch["context"]
        roots = ctx["roots"]
        if (
            ctx["arm"] != arm
            or not roots
            or len(set(roots)) != len(roots)
            or not ctx["cases"]
        ):
            raise ValueError(f"{path}: invalid arm or draw")
        record = dict(roots=roots, cases=ctx["cases"])
        if j == 0:
            groups = {
                k: v
                for k, v in batch["files"].items()
                if k.startswith("trajectories/groups/")
            }
            names = {
                "trajectories/groups/"
                + "".join(c if c.isalnum() or c in "-_." else "_" for c in r)
                + ".jsonl"
                for r in roots
            }
            if (
                set(groups) != names
                or len(names) != len(roots)
                or not all(groups.values())
                or not ctx["common"]
            ):
                raise ValueError(f"{path}: incomplete first sample manifest")
            record.update(common=ctx["common"], sampled_groups=_digest(groups))
        rounds.append(record)
    return marker, rounds, dict(forks=forks, weights=weights)


def _checkpoint(root, iteration, expected_steps, reference):
    seed, arm = root.parent.name, root.name
    folder = root / f"iteration_{iteration:03d}"
    data, rows, costs = ev.load(folder / "evaluation.json", reference, iteration)
    suffix = data["adapter"].replace("\\", "/").rstrip("/").split("/")[-4:]
    if suffix != [seed, arm, folder.name, "adapter"]:
        raise ValueError(f"{folder}: wrong adapter {data['adapter']}")
    actual = ev._steps(folder)
    if actual != expected_steps:
        raise ValueError(
            f"{folder}: expected {expected_steps} optimizer steps, found {actual}"
        )
    return (
        data,
        rows,
        costs,
        dict(
            adapter=data["adapter"],
            optimizer_steps=actual,
            evaluation=str(folder / "evaluation.json"),
        ),
    )


def _metrics(rows, start, subset, costs):
    result = ev.summary([rows[i] for i in subset], costs)
    for label, field in (("physical", "solved"), ("strict", "strict_solved")):
        old = {i for i in subset if start[i][field]}
        new = {i for i in subset if rows[i][field]}
        result[label] = dict(
            rate=ev.ratio(len(new), len(subset)),
            initial=len(old),
            gained=len(new - old),
            lost=len(old - new),
            retained=len(new & old),
            retention_rate=ev.ratio(len(new & old), len(old)),
        )
    result["extra_line_fit_calls_vs_start"] = result["line_fit_calls"] - sum(
        start[i]["actions"].count("correct_parameters") for i in subset
    )
    return result


def _overlap(start, control, treatment, subset):
    a = (control - start) & subset
    g = (treatment - start) & subset
    return dict(
        new_in_both=sorted(a & g),
        new_A_only=sorted(a - g),
        new_GR_only=sorted(g - a),
        fraction_A_gains_kept=ev.ratio(len(a & g), len(a)),
        new_count_delta=len(g) - len(a),
        retained_count_delta=len(start & treatment & subset)
        - len(start & control & subset),
    )


def compare(
    runs,
    reference,
    seeds,
    iteration=2,
    *,
    steps=None,
    clusters=None,
    draws=5000,
    bootstrap_seed=20261207,
):
    steps = 1 + 8 * iteration if steps is None else steps
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or iteration < 0
        or steps < 1
        or draws < 1
    ):
        raise ValueError(
            "expected distinct seeds, nonnegative iteration, positive steps and draws"
        )
    if not reference or any(
        not i.strip() or any(type(row.get(k)) is not bool for k in ("truth", "expert"))
        for i, row in reference.items()
    ):
        raise ValueError("each case needs boolean truth and expert reference flags")
    if clusters is not None:
        ev._check_ids(clusters, reference, "cluster mapping")
        if any(
            type(c) not in (str, int) or not str(c).strip() for c in clusters.values()
        ):
            raise ValueError("cluster IDs must be nonempty strings or integers")
    ids = set(reference)
    u = {i for i in ids if reference[i]["truth"]}
    if not u:
        raise ValueError("reference has no truth-repairable cases")
    expert = {i for i in u if reference[i]["expert"]}
    common = common_config = None
    per_seed, effects, methods = {}, defaultdict(list), {}
    for seed in seeds:
        rows, costs, metadata = {}, {}, {}
        schedule = None
        for arm in ("A", "G-R"):
            root = runs / f"seed_{seed}" / arm
            cfg, draws_used, method = _provenance(root, seed, arm, iteration)
            if methods.setdefault(arm, method) != method:
                raise ValueError(f"{root}: arm settings differ across seeds")
            if common_config is None:
                common_config = cfg
            if cfg != common_config:
                raise ValueError(f"{root}: training settings differ")
            if schedule is None:
                schedule = draws_used
            if draws_used != schedule:
                raise ValueError(
                    f"{root}: first samples, initial policy or paired draw schedule differ"
                )
            base, start, initial_costs = ev.load(
                root / "baseline/evaluation.json", reference, None
            )
            if (
                base["adapter"] != cfg["config"]["initial_adapter"]
                or base["suite"] != cfg["config"]["development_suite"]
            ):
                raise ValueError(
                    f"{root}: baseline does not match the configured starting adapter or suite"
                )
            identity = (
                base["adapter"],
                base["suite"],
                base["settings"],
                start,
                initial_costs,
            )
            if common is None:
                common = identity
            if identity != common:
                raise ValueError(
                    f"{root}: baseline, suite, settings or starting adapter changed"
                )
            rows["start"], costs["start"] = start, initial_costs
            data, rows[arm], costs[arm], metadata[arm] = _checkpoint(
                root, iteration, steps, reference
            )
            if (data["suite"], data["settings"]) != common[1:3] or any(
                (rows[arm][i]["class"], rows[arm][i]["errors"])
                != (start[i]["class"], start[i]["errors"])
                for i in ids
            ):
                raise ValueError(f"{root}: suite, settings or case definitions differ")

        b0 = {i for i in u if start[i]["solved"]}
        strict_b0 = {i for i in u if start[i]["strict_solved"]}
        strata = dict(
            U=u,
            all=ids,
            outside_U=ids - u,
            B0=b0,
            strict_B0=strict_b0,
            strict_missed_at_start=u - strict_b0,
            missed_at_start=u - b0,
            expert_in_U=expert,
            hard_in_U=u - expert,
            hard_missed_at_start=u - expert - b0,
        )
        summary_groups = dict(strata)
        for name in sorted({start[i]["class"] for i in u}, key=str):
            summary_groups[f"class_in_U/{name}"] = {
                i for i in u if start[i]["class"] == name
            }
        metrics = {
            group: {
                arm: _metrics(
                    items, start, subset, costs[arm] if group == "all" else None
                )
                for arm, items in rows.items()
            }
            for group, subset in summary_groups.items()
        }
        paired, overlap, vs_start = {}, {}, {}
        for label, field in (("physical", "solved"), ("strict", "strict_solved")):
            successes = {
                arm: {i for i in ids if items[i][field]} for arm, items in rows.items()
            }
            g, a, old = (successes[k] for k in ("G-R", "A", "start"))
            overlap[label] = _overlap(old, a, g, u)
            vs_start[label] = {
                arm: ev.paired(successes[arm], old, u) for arm in ("A", "G-R")
            }
            paired[label] = {k: ev.paired(g, a, subset) for k, subset in strata.items()}
            effects[label].append({i: int(i in g) - int(i in a) for i in ids})
        per_seed[str(seed)] = dict(
            checkpoints=metadata,
            matched_draws=schedule,
            metrics=metrics,
            GR_vs_A=paired,
            overlap_in_U=overlap,
            vs_start_in_U=vs_start,
            cases={
                i: dict(
                    reference=reference[i],
                    cluster=clusters[i] if clusters else None,
                    arms={arm: items[i] for arm, items in rows.items()},
                )
                for i in sorted(ids)
            },
        )
    pooled = {
        label: {
            group: ev.aggregate(diffs, subset, clusters, draws, bootstrap_seed)
            for group, subset in strata.items()
        }
        for label, diffs in effects.items()
    }
    return dict(
        contract="minimal_gr_comparison_v1",
        iteration=iteration,
        matched_optimizer_steps=steps,
        at_primary_endpoint=steps == 17,
        primary="physical/U at 17 additional optimizer steps",
        direction="G-R minus A",
        suite=common[1],
        initial_adapter=common[0],
        arm_settings=methods,
        scalar_settings=common_config["config"]["scalar_training"],
        per_seed=per_seed,
        across_seeds=pooled,
        bootstrap=dict(draws=draws, seed=bootstrap_seed)
        if clusters is not None
        else None,
        interpretation=[
            "U has a witnessed reference repair. Hard means the rule expert missed the case within U. "
            "B0 uses starting physical success. Use strict_B0 for the paired strict retention comparison.",
            "McNemar p values are two-sided, unadjusted and assume independent cases. Paired percentile intervals "
            "resample independent clusters within each denominator and condition on the observed seeds.",
            "First sample equality uses checksums recorded in the sealed manifests. Later rounds share ordered "
            "training cases and generate their own trajectories.",
            "Solver counts are evaluation costs. Subgroup totals require detailed episodes. Extra line-fit calls "
            "are signed count differences. Matching steps does not match training cost or establish a mechanism.",
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        help="repeat for multiple seeds, default 20261202",
    )
    parser.add_argument(
        "--iteration", type=int, default=2, help="zero-based directory index"
    )
    parser.add_argument(
        "--steps", type=int, help="required actual count, default 1 + 8 * iteration"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clusters", type=Path)
    group.add_argument(
        "--independent-cases", action="store_true", help="only if cases are independent"
    )
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261207)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        ref = ev.read(args.reference)
        clusters = (
            ev.read(args.clusters)
            if args.clusters
            else ({i: i for i in ref} if args.independent_cases else None)
        )
        report = compare(
            args.runs,
            ref,
            args.seed or [20261202],
            args.iteration,
            steps=args.steps,
            clusters=clusters,
            draws=args.draws,
            bootstrap_seed=args.bootstrap_seed,
        )
        report["reference"] = str(args.reference)
        report["cluster_source"] = (
            str(args.clusters)
            if args.clusters
            else ("independent cases" if clusters else None)
        )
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
