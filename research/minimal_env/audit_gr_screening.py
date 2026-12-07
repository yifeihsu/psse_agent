"""Audit label and selection differences on the same archived one-action alternatives.

Run offline with --main pointing to the checkout holding the Experiment 0 and B
archives. Uses no model, optimizer, replay or additional branch. Physical labels
enter only this diagnostic. No candidate scoring or training results are inferred.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from psse_env.rl.scalar_counterfactual import scalar_role
from research.minimal_env.compare_adeg import read

END = ("resolved", "unresolved", "budget_exhausted")


def folders(main):
    tmp = main / "tmp"
    first = tmp / "experiment0_20261206/raw"
    for j in range(3):
        yield f"accuracy{j}", first / f"c2_accuracy/iteration_{j:03}/forks/cases"
    yield "control0", first / "c2_from_control/iteration_000/forks/cases"
    for j in (1, 2):
        yield (
            f"control{j}",
            tmp
            / f"control_fork_review_20261207/c2_from_control/iteration_{j:03}/forks/cases",
        )
    yield "control3", tmp / "control_review_20261207_pm/iteration_003/forks/cases"


def excluded(item):
    if item.get("status") != "ran":
        return "not_run"
    if not item.get("executed"):
        return "refused"
    if item.get("noop"):
        return "noop"
    if item.get("drifted_at") is not None or item.get("prefix_canonical") is False:
        return "drift_or_prefix"
    if (
        item.get("stopped_early")
        or item.get("generation_truncated")
        or item.get("policy_errors")
        or item.get("outcome") not in END
    ):
        return "incomplete"
    return None


def confusion(c, prefix, item, threshold):
    solved, high = item["solved"], item["return"] >= threshold
    if type(solved) is not bool or not math.isfinite(item["return"]):
        raise ValueError("invalid archived physical label or scalar return")
    c[
        f"{prefix}_"
        + ("tp" if solved and high else "fn" if solved else "fp" if high else "tn")
    ] += 1
    if solved and not high:
        c[f"{prefix}_miss_" + str(item.get("declared") or item["outcome"])] += 1
    if high and item.get("declared") != "resolved":
        c[f"{prefix}_high_without_claim"] += 1


def screen(record, threshold):
    """One pool. Compare the physical and threshold partitions before any loss or position choice."""
    own = record["own"]
    if len(own["steps"]) != record["states"] or own["outcome"] not in END:
        raise ValueError("invalid own trajectory")
    c = Counter(
        case_rounds=1, raw_branches=len(record["branches"]), own_states=record["states"]
    )
    confusion(c, "own", own, threshold)
    groups = [[] for _ in own["steps"]]
    for b in record["branches"]:
        why = excluded(b)
        if why:
            c["excluded_" + why] += 1
            continue
        if not 0 <= b["state"] < len(groups):
            raise ValueError("invalid branch state")
        groups[b["state"]].append(b)
    flags, first = set(), {}
    for t, (step, alternatives) in enumerate(zip(own["steps"], groups)):
        if not alternatives:
            c["own_only_states"] += 1
            continue
        signatures = [
            json.dumps(item["action"], sort_keys=True) for item in [step, *alternatives]
        ]
        if len(signatures) != len(set(signatures)):
            raise ValueError("duplicate candidate would change the common budget")
        c["comparable_states"] += 1
        c["alternatives"] += len(alternatives)
        for item in alternatives:
            confusion(c, "alternative", item, threshold)
        pool = [own, *alternatives]
        solved = [v["solved"] for v in pool]
        high = [v["return"] >= threshold for v in pool]
        varies = any(v["return"] != own["return"] for v in alternatives)
        physical_rescue = not solved[0] and any(solved)
        scalar_improve = not high[0] and any(high)
        scalar_preserve = high[0] and varies
        expected = (
            "improve" if scalar_improve else "preserve" if scalar_preserve else None
        )
        if scalar_role([v["return"] for v in pool], threshold) != expected:
            raise ValueError("archive rule disagrees with training role")
        # Keep the same eligibility rule when swapping only the high/low label.
        truth_preserve = solved[0] and varies
        physical_hazard = solved[0] and not all(solved)
        outcomes = dict(
            physical_rescue=physical_rescue,
            scalar_improve=scalar_improve,
            rescue_kept=physical_rescue and scalar_improve,
            rescue_missed=physical_rescue and not scalar_improve,
            improve_already_repaired=scalar_improve and solved[0],
            improve_only_finish=scalar_improve
            and all(
                v["action"]["tool"] == "finish"
                for v in alternatives
                if v["return"] >= threshold
            ),
            truth_preserve=truth_preserve,
            scalar_preserve=scalar_preserve,
            physical_hazard=physical_hazard,
            hazard_kept=physical_hazard and scalar_preserve,
            hazard_with_nonfinish=solved[0]
            and any(
                not v["solved"] and v["action"]["tool"] != "finish"
                for v in alternatives
            ),
            preserve_with_nonfinish_failure=scalar_preserve
            and any(
                not v["solved"] and v["action"]["tool"] != "finish"
                for v in alternatives
            ),
            preserve_without_physical_failure=scalar_preserve and all(solved),
            preserve_only_finish_failures=scalar_preserve
            and not all(solved)
            and all(
                v["action"]["tool"] == "finish" for v in alternatives if not v["solved"]
            ),
            any_label_diff=solved != high,
        )
        for name, yes in outcomes.items():
            if yes:
                c["states_" + name] += 1
                flags.add(name)
                first.setdefault(name, t)
    # A root with some missed states can still have another retained rescue.
    for name in flags:
        c["roots_" + name] += 1
    c["roots_no_retained_rescue"] += int(
        "physical_rescue" in flags and "rescue_kept" not in flags
    )
    c["roots_no_retained_hazard"] += int(
        "physical_hazard" in flags and "hazard_kept" not in flags
    )
    # Same one-state allowance, same ordering and no backfilling. This diagnostic
    # removes any advantage from spending more supervision on a long trajectory.
    for channel, truth, scalar in (
        ("improve", "physical_rescue", "scalar_improve"),
        ("preserve", "truth_preserve", "scalar_preserve"),
    ):
        if truth in first or scalar in first:
            where = (
                "scalar_only"
                if truth not in first
                else "truth_only"
                if scalar not in first
                else "same_state"
                if first[truth] == first[scalar]
                else "different_state"
            )
            c[f"one_slot_{channel}_{where}"] += 1
    return c


def audit(main, threshold=0.55):
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    batches, ids, hashes = {}, {}, {}
    zero = Counter()
    for name, folder in folders(main):
        files = sorted(folder.glob("*.json"))
        if len(files) != 32:
            raise ValueError(f"expected 32 cases in {folder}, found {len(files)}")
        ids[name], batches[name] = set(), Counter()
        for path in files:
            payload = read(path)
            r = payload["record"]
            if (
                payload["case"] != path.stem
                or r["scenario_id"] != path.stem
                or path.stem in ids[name]
                or r["contract"] != "minimal_one_step_forks_v2"
            ):
                raise ValueError(f"unexpected or duplicate record: {path}")
            ids[name].add(path.stem)
            hashes[f"{name}/{path.name}"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            batches[name].update(screen(r, threshold))
            zero.update(screen(r, 0.0))

    def pooled(names):
        result = Counter()
        for name in names:
            result.update(batches[name])
        for label in ("own", "alternative"):
            for cell in ("tp", "fp", "fn", "tn"):
                result.setdefault(f"{label}_{cell}", 0)
        result["unique_scenario_ids"] = len(set.union(*(ids[k] for k in names)))
        return dict(result)

    first = list(batches)[:4]
    if (
        pooled(first)["raw_branches"],
        pooled(first)["alternatives"],
        pooled(first)["states_physical_rescue"],
    ) != (4326, 3206, 165):
        raise ValueError("Experiment 0 common-pool counts changed")
    return dict(
        contract="minimal_gr_screening_v1",
        threshold=threshold,
        input_sha256=hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
        experiment0=pooled(first),
        later_control=pooled(list(batches)[4:]),
        combined=pooled(list(batches)),
        exploratory_nonnegative_return={
            k: zero[k]
            for k in (
                "own_tp",
                "own_fp",
                "own_fn",
                "own_tn",
                "alternative_tp",
                "alternative_fp",
                "alternative_fn",
                "alternative_tn",
                "roots_rescue_kept",
                "states_rescue_kept",
            )
        },
        batches=batches,
        interpretation=[
            "The seven historical batches contain training cases only. Control0 appears once. Case-round counts "
            "can repeat a scenario ID. Counts absent from a batch are zero.",
            "Both screens see every recorded comparable state and the same unique calls, without new sampling. "
            "The original call may have been refused. Executed alternatives need a natural ending. Historical "
            "files do not verify every prompt, truncation or replay condition in the new collector.",
            "TP/FP/FN/TN use return >= threshold as positive and final physical repair as reference. Own episodes "
            "are counted once per case-round. Alternative endpoints are counted once per retained branch.",
            "Physical rescue requires an unrepaired original with a repaired alternative. Scalar improvement "
            "requires low original return and a high alternative. Preservation requires a high original and "
            "varying returns. Truth preservation swaps only the original label. Hazard means a repaired original "
            "with an unrepaired alternative. Missing some states differs from losing every rescue in a root.",
            "The one_slot sensitivity allows each screen at most one state per root, taking its earliest eligible "
            "state with no backfill. Actual G-R uses all eligible states. Counts compare label choice with the same "
            "ordering and allowance. They do not imply equal gradient norms or wall time.",
            "The retrospective return >= 0 sensitivity reuses exactly the same records. Repeated refusal costs "
            "can push repaired episodes below zero. This check does not change the configured threshold.",
            "The historical draw used privileged filters and could skip states after refusals. This comparison "
            "holds search expenditure fixed, not the number of supervised states. It does not reproduce old G "
            "selection, measure new full-suite coverage, compare gradients or establish a learned accuracy gain.",
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    body = json.dumps(
        audit(args.main, args.threshold), indent=2, sort_keys=True, allow_nan=False
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
