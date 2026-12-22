"""Draw the variable-count suite (step 1 of the cluster-first study, 2026-12-22).

    python -m research.sparse_errors_20261222.build_suite --output-dir output/sparse_errors_20261222/suite \\
        --densities 1 2 --roots 300 --seed 20261222 --shards 14 --workers 28

One class per density (``sparse_1``, ``sparse_2``: errors per hundred
branches), each drawn by ``research.sparse_errors_20261222.generator`` in
shards, every shard its own generator seeded from the suite seed, the class
name and the shard number, with its own folder of derived case files.  The
options are the compound study's (``scada_only``, physical admission, the
residual test at 4, the 10-sigma meter floor), with the effect floor at the
band's low end.

The output is a suite folder as ``research.minimal_env.suites.load_suite``
reads it: ``manifest.json`` and ``suite/<class>.json``, each a list of release
envelopes with the offline draw under ``audit.compound``; ``atoms.jsonl`` holds
one line per case with its errors.  A shard is stored when it finishes and
``--resume`` keeps the stored ones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SUITE_CONTRACT = "sparse_errors_suite_v1"


def shard_file(output: Path, name: str, shard: int) -> Path:
    return output / "shards" / f"{name}_{int(shard):03d}.json"


def build_shard(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: one shard of one class with its own generator, seed and derived-case folder."""
    from research.compound_errors.build_suite import envelope_of
    from research.sparse_errors_20261222.generator import SparseErrorGenerator, SparseSpec

    started = time.perf_counter()
    spec = SparseSpec.coerce(payload["spec"])
    count, seed, shard = int(payload["count"]), int(payload["seed"]), int(payload["shard"])
    output = Path(payload["output"])
    generator = SparseErrorGenerator(
        sparse_classes=[spec],
        seed=seed,
        derived_case_dir=str(output / "derived_cases" / f"{spec.name}_{shard:03d}"),
        system=str(payload["system"]),
        compound_effect_floor=float(spec.band[0]),
        **dict(payload["generator_options"]),
    )
    rows = [envelope_of(row) for row in generator.build_sparse({spec.name: count})]
    result = {
        "class": spec.name,
        "shard": shard,
        "seed": seed,
        "requested": count,
        "built": len(rows),
        "attempts": len(generator.skipped) + len(rows),
        "skipped_by_reason": dict(Counter(entry["reason"] for entry in generator.skipped)),
        "element_refusals": dict(generator.element_refusals),
        "seconds": round(time.perf_counter() - started, 1),
    }
    target = shard_file(output, spec.name, shard)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps({"result": result, "rows": rows}), encoding="utf-8")
    partial.replace(target)
    return result


def atoms_record(envelope: Mapping[str, Any]) -> dict[str, Any]:
    compound = envelope["audit"]["compound"]
    return {
        "scenario_id": envelope["execution"]["scenario_id"],
        "class": compound["class"],
        "count": compound["sparse"]["count"],
        "atoms": compound["atoms"],
        "relations": compound["relations"],
        "solo_effect_ratios": [effect.get("effect_ratio") for effect in compound["solo_effects"]],
        "silent_atoms": compound["silent_atoms"],
        "detection": compound["detection"],
        "load_scale": compound["load_scale"],
        "element_refusals": compound["sparse"]["element_refusals"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--system", default="case118")
    parser.add_argument("--densities", nargs="+", type=float, default=[1.0, 2.0], help="errors per hundred branches")
    parser.add_argument("--roots", type=int, default=300, help="cases per density")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--shards", type=int, default=1, help="generators per class")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="keep the shards already stored")
    args = parser.parse_args(argv)

    from research.compound_errors.build_suite import GENERATOR_OPTIONS, class_shards, source_commit
    from research.sparse_errors_20261222 import generator as sparse
    from psse_env.systems import resolve_system

    case_id = resolve_system(args.system).case_id
    specs = [sparse.SparseSpec.of_density(density) for density in args.densities]
    plan = {spec.name: int(args.roots) for spec in specs}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    payloads = [
        {"spec": spec.as_dict(), "count": count, "seed": seed, "shard": shard, "system": case_id,
         "output": str(output), "generator_options": GENERATOR_OPTIONS}
        for spec in specs
        for shard, seed, count in class_shards(args.seed, spec.name, plan[spec.name], args.shards)
    ]
    stored: dict[tuple[str, int], dict[str, Any]] = {}
    if args.resume:
        for payload in payloads:
            source = shard_file(output, payload["spec"]["name"], payload["shard"])
            if source.is_file():
                stored[(payload["spec"]["name"], payload["shard"])] = json.loads(source.read_text(encoding="utf-8"))["result"]
    pending = [payload for payload in payloads if (payload["spec"]["name"], payload["shard"]) not in stored]
    print(f"[suite] {case_id}: {len(specs)} classes in {len(payloads)} shards ({len(stored)} stored), "
          f"{sum(plan.values())} cases planned, seed {args.seed}, workers {args.workers}", flush=True)
    started = time.perf_counter()
    results = list(stored.values())
    if args.workers > 1 and len(pending) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(build_shard, payload) for payload in pending]):
                results.append(future.result())
                print(json.dumps(results[-1], sort_keys=True), flush=True)
    else:
        for payload in pending:
            results.append(build_shard(payload))
            print(json.dumps(results[-1], sort_keys=True), flush=True)
    results.sort(key=lambda item: (list(plan).index(item["class"]), int(item["shard"])))

    suite_dir = output / "suite"
    suite_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    ids: list[str] = []
    counts: dict[str, Counter] = {}
    with (output / "atoms.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for spec in specs:
            rows: list[dict[str, Any]] = []
            for result in results:
                if result["class"] == spec.name:
                    rows.extend(json.loads(shard_file(output, spec.name, result["shard"]).read_text(encoding="utf-8"))["rows"])
            target = suite_dir / f"{spec.name}.json"
            target.write_bytes((json.dumps(rows, sort_keys=True) + "\n").encode("utf-8"))
            files[spec.name] = {"path": f"suite/{spec.name}.json", "cases": len(rows),
                                "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
            counts[spec.name] = Counter(int(row["audit"]["compound"]["sparse"]["count"]) for row in rows)
            for row in rows:
                ids.append(row["execution"]["scenario_id"])
                stream.write(json.dumps(atoms_record(row), sort_keys=True) + "\n")
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate scenario ids across shards")
    skipped: Counter = Counter()
    refusals: Counter = Counter()
    for result in results:
        skipped.update(result["skipped_by_reason"])
        refusals.update(result["element_refusals"])
    manifest = {
        "contract": SUITE_CONTRACT,
        "system": case_id,
        "seed": int(args.seed),
        "plan": plan,
        "classes": [spec.as_dict() for spec in specs],
        "shards": int(args.shards),
        "generator_options": {**GENERATOR_OPTIONS, "compound_physics": "bus_branch", "compound_only": True,
                              "compound_effect_floor": float(sparse.BAND[0])},
        "draw": {"contract": sparse.SPARSE_CONTRACT, "fit_tolerance": sparse.FIT_TOLERANCE,
                 "factor_limits": list(sparse.FACTOR_LIMITS), "meter_sigma_limit": sparse.METER_SIGMA_LIMIT,
                 "element_draws": sparse.ELEMENT_DRAWS, "fit_evaluations": sparse.FIT_EVALUATIONS,
                 "meter_channels": list(sparse.METER_CHANNELS)},
        "cases": len(ids),
        "cases_by_class": {name: files[name]["cases"] for name in files},
        "error_counts_by_class": {name: {str(count): cell[count] for count in sorted(cell)} for name, cell in counts.items()},
        "files": files,
        "shard_results": results,
        "skipped_by_reason": dict(skipped),
        "element_refusals": dict(refusals),
        "source_commit": source_commit(),
        "command": " ".join(["python -m research.sparse_errors_20261222.build_suite",
                             *(str(part) for part in (argv if argv is not None else sys.argv[1:]))]),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps({key: manifest[key] for key in ("cases", "cases_by_class", "error_counts_by_class",
                                                      "skipped_by_reason", "element_refusals", "seconds")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
