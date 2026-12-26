"""GF on the 128 development cases beside the probe's arms, and what its forks found.

``compare`` reads the greedy evaluation each finished arm made after its ninth optimizer step, case by case, in
the probe's own measures (``metrics._episode``, ``_total``, ``_pairs``): SFT (the starting adapter, from the
supervised cell's evaluation), G0, G1 and G2 where they have finished, and GF.  Where the probe has sealed its own
comparison (``out/rl_paired.json``), the summaries and comparisons it holds are computed again here first, and a
difference stops the comparison: GF is then read by the same measures on the same files.  G0 and GF are required,
with both of their updates verified.  G1 and G2 are read where they can be: each has a trainer and a plan of its
own, so it is taken by its manifest and its 128 episodes alone (G1's check is that the probe's sealed numbers for
it come out again), and an arm that cannot be read is left out with the reason, not allowed to stop the
comparison of the two that matter here.

``audit`` reads the forks with the truth: the whole records ``gf_train`` set aside (``fork_audit``), through
``psse_env.minimal.forks.summarize``.  It is the offline reading of what a single forced step repairs.  No phase of
the training reads those files.

Environment: ``V`` (the probe's folder), ``GF`` (this arm's folder); ``G2`` (the G2 arm's folder) and
``SFT_NATURAL`` (the supervised adapter's evaluation of the development suite) where they are not the cluster's.
Everything outside ``GF`` is read only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import gf_train as g
import metrics as mt

t, rt, fk = g.t, g.rt, g.fk
require, read, seal, sha = g.require, g.read, g.seal, g.sha

G2_HOME = "/scratch/yx3882/v2_g2_20261216"
SFT_NATURAL = "/scratch/yx3882/minimal_v2_sft_fast_20261209/out/eval_dev_base_ckpt4864"
#: Every pair read, the arm named first against the one named second; a pair with an unfinished arm is left out.
PAIRS = (("G0", "SFT"), ("G1", "SFT"), ("G1", "G0"), ("G2", "SFT"), ("G2", "G0"), ("G2", "G1"),
         (g.ARM, "SFT"), (g.ARM, "G0"), (g.ARM, "G1"), (g.ARM, "G2"))
#: What the probe's own comparison holds: recomputed here before GF is added.
SEALED_ARMS = ("SFT", "G0", "G1")
SEALED_PAIRS = ("G0_vs_SFT", "G1_vs_SFT", "G1_vs_G0")


def plain(value: Any) -> Any:
    """A result as it reads back from a file (a Counter is a mapping there)."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def write(path: Path, value: Any) -> None:
    """A reading of finished files: written whole, and written again when it is read again (as arms finish)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    partial.write_text(json.dumps(plain(value), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(partial, path)


def finished(folder: Path, loader: Callable[[Path], tuple[Any, Any]]) -> tuple[Path | None, str | None]:
    """The episodes of an arm's last evaluation, or why they are not read: the run has to stand at its end with
    both updates verified (one optimizer step, then eight more)."""
    if not (folder / "v2_plan.json").is_file():
        return None, "no plan"
    cfg, _plan = loader(folder)
    manifest = rt.load_manifest(cfg)
    if (manifest.iteration, manifest.phase) != (2, "rollout"):
        return None, f"the run is at round {manifest.iteration}, phase {manifest.phase}"
    for it in (0, 1):
        t.verify_update(rt.iteration_dir(cfg, it), it)
    return folder / "iteration_001" / "evaluation" / "episodes", None


def finished_plain(folder: Path) -> tuple[Path | None, str | None]:
    """The same for an arm with a trainer of its own, whose plan G0's loader does not read: by its manifest alone."""
    if not (folder / "manifest.json").is_file():
        return None, "no manifest"
    manifest = read(folder / "manifest.json")
    if (manifest.get("iteration"), manifest.get("phase")) != (2, "rollout"):
        return None, f"the run is at round {manifest.get('iteration')}, phase {manifest.get('phase')}"
    return folder / "iteration_001" / "evaluation" / "episodes", None


def episodes(path: Path, ids: Sequence[str], *, exactly: bool) -> dict[str, Any]:
    found = {file.stem for file in path.glob("*.json")}
    require(found == set(ids) if exactly else found >= set(ids), f"{path} does not hold the development cases")
    table = {}
    for case in ids:
        episode = read(path / f"{case}.json")
        require(episode["scenario_id"] == case, f"{path}: wrong episode for {case}")
        for step in episode["steps"]:
            step["forced"] = False
        table[case] = mt._episode(episode)
    return table


def compare(probe: Path, home: Path, *, g2_home: Path, sft: Path, reference: Path | None = None) -> dict[str, Any]:
    ids = read(probe / "data" / "protocol.json")["ids"]["rlval"]
    roots = read(probe / "data" / "rlval.json")
    require([root["execution"]["scenario_id"] for root in roots] == ids and len(ids) == len(set(ids)) == 128,
            "the development file is not the protocol's panel")
    classes = {root["execution"]["scenario_id"]: str(root["audit"]["compound"]["class"]) for root in roots}
    stats: dict[str, dict[str, Any]] = {"SFT": episodes(sft / "episodes", ids, exactly=False)}
    left_out: dict[str, str] = {}
    for arm, folder, loader in (("G0", probe / "rl" / "G0", t.load), ("G1", probe / "rl" / "G1", None),
                                ("G2", g2_home / "rl" / "G2", None), (g.ARM, home / "rl" / g.ARM, g.load)):
        try:
            path, why = finished(folder, loader) if loader is not None else finished_plain(folder)
            table = episodes(path, ids, exactly=True) if path is not None else None
        except (ValueError, KeyError, TypeError, OSError) as error:
            if arm in ("G0", g.ARM):
                raise
            table, why = None, f"not readable here: {type(error).__name__}: {error}"
        if table is None:
            left_out[arm] = str(why)
        else:
            stats[arm] = table
    require("G0" in stats and g.ARM in stats, f"G0 and {g.ARM} must both have finished: {left_out}")
    sealed_path = probe / "out" / "rl_paired.json"
    sealed = read(sealed_path) if sealed_path.is_file() else None

    def differs(arm: str) -> str | None:
        """What of the probe's sealed numbers for an arm the files read here do not give again."""
        if sealed["summaries"].get(arm) != plain(mt._total(stats[arm].values())):
            return f"the probe's sealed summary of {arm} is not reproduced"
        for name in SEALED_PAIRS:
            a, b = name.split("_vs_")
            if (arm in (a, b) and a in stats and b in stats and name in sealed["comparisons"]
                    and sealed["comparisons"][name] != plain(mt._pairs(stats[a], stats[b], ids))):
                return f"the probe's sealed comparison {name} is not reproduced"
        return None

    if sealed is not None:
        # G1 first: once it is left out, a pair with it no longer stands against SFT or G0.
        if "G1" in stats and "G1" in sealed["summaries"]:
            why = differs("G1")
            if why is not None:
                del stats["G1"]
                left_out["G1"] = why
        for arm in ("SFT", "G0"):
            why = differs(arm)
            require(why is None, str(why))
    summaries = {arm: mt._total(table.values()) for arm, table in stats.items()}
    comparisons = {f"{a}_vs_{b}": mt._pairs(stats[a], stats[b], ids) for a, b in PAIRS if a in stats and b in stats}
    reproduced: Any = None if sealed is None else {
        "file": str(sealed_path), "sha256": sha(sealed_path),
        "arms": [arm for arm in SEALED_ARMS if arm in stats and arm in sealed["summaries"]],
        "comparisons": [name for name in SEALED_PAIRS if name in comparisons and name in sealed["comparisons"]]}
    result: dict[str, Any] = {
        "cases": len(ids), "arms": list(stats), "arms_left_out": left_out,
        "arms_read_by_their_manifest_alone": [arm for arm in ("G1", "G2") if arm in stats],
        "summaries": summaries, "comparisons": comparisons,
        "the_probes_sealed_comparison_reproduced": reproduced,
        # Four cases of each class: a count per class is a reading aid, not a result.
        "solved_by_class": {name: {arm: sum(table[case]["physical"] for case in ids if classes[case] == name)
                                   for arm, table in stats.items()}
                            for name in sorted(set(classes.values()))},
        "cases_per_class": {name: sum(1 for case in ids if classes[case] == name) for name in sorted(set(classes.values()))},
    }
    if reference is not None:
        known = read(reference)
        require(all(case in known for case in ids), "the reference does not know every development case")
        solvable = [case for case in ids if known[case]["truth"]]
        result["solvable"] = {
            "cases_a_truth_built_sequence_repairs": len(solvable), "of": len(ids), "reference": str(reference),
            "solved": {arm: sum(table[case]["physical"] for case in solvable) for arm, table in stats.items()},
            "solved_outside": {arm: sum(table[case]["physical"] for case in ids if case not in solvable)
                               for arm, table in stats.items()}}
    write(home / "out" / "gf_comparison.json", result)
    return result


def audit(home: Path) -> dict[str, Any]:
    """The forks of both rounds read with the truth, from the records set aside for that."""
    cfg, plan = g.load(home / "rl" / g.ARM)
    result: dict[str, Any] = {}
    for it in (0, 1):
        folder = g.audit_dir(cfg, it)
        store = fk.ForkStore(rt.iteration_dir(cfg, it) / "forks")
        records = []
        for case in plan["draws"][it]:
            path = folder / f"{fk._safe_name(case)}.json"
            if not path.is_file():
                continue
            whole = read(path)["record"]
            if store.has(case):
                kept, same = g.scalar_payload({"record": whole})
                require(kept["record"] == store.read(case)["record"] and same == whole,
                        f"the audit record of {case} is not the trainer's record with its truth fields")
            records.append(whole)
        result[f"iteration_{it:03d}"] = {"cases_drawn": len(plan["draws"][it]), "cases_read": len(records),
                                         **(fk.summarize(records) if records else {})}
    write(home / "out" / "fork_audit.json", result)
    return result


def _table(result: Mapping[str, Any]) -> str:
    lines = [f"{'arm':4} {'solved':>6} {'strict':>6} {'false claim':>11} {'damage':>6} {'at limit':>8} {'calls':>6} {'reward':>7}"]
    for arm, row in result["summaries"].items():
        lines.append(f"{arm:4} {row['physical']:>6} {row['strict']:>6} {row['false_claim']:>11} {row['damage']:>6} "
                     f"{row['budget']:>8} {row['mean_calls']:>6.2f} {row['mean_reward']:>7.3f}")
    for name, row in result["comparisons"].items():
        lines.append(f"{name}: gained {row['wins']}, lost {row['losses']}, net {row['net']}, "
                     f"exact two-sided p {row['nominal_mcnemar_p']:.3f} (one pass, unadjusted)")
    if "solvable" in result:
        lines.append(f"solved of the {result['solvable']['cases_a_truth_built_sequence_repairs']} solvable: "
                     f"{result['solvable']['solved']}")
    if result["arms_left_out"]:
        lines.append(f"not read: {result['arms_left_out']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("op", choices=("compare", "audit"))
    parser.add_argument("--reference", type=Path, help="{case: {'truth': bool}}: which cases a truth-built sequence repairs")
    args = parser.parse_args()
    probe = Path(os.environ["V"]).resolve()
    home = Path(os.environ["GF"]).resolve()
    if args.op == "audit":
        print(json.dumps(audit(home), indent=1))
        return
    result = compare(probe, home, g2_home=Path(os.environ.get("G2", G2_HOME)),
                     sft=Path(os.environ.get("SFT_NATURAL", SFT_NATURAL)), reference=args.reference)
    print(_table(result))


if __name__ == "__main__":
    main()
