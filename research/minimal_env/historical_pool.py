"""Reproduce c2_from_control's privileged sampling, independently of G-R rewards.

Only the offline exporter opens the historical demonstrations and physical
evaluation. The runtime reader accepts two ordered ID lists, pinned by hash.
History is checked in full before any roster is published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from psse_env.rl.integrity import IntegrityError


SIZES = {"failed": 309, "solved": 1784}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise IntegrityError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _resolve(pool, cases):
    if not isinstance(pool, dict) or set(pool) != set(SIZES):
        raise IntegrityError("expected exactly failed and solved ID arrays")
    seen = set()
    result = []
    for name, size in SIZES.items():
        ids = pool[name]
        if not isinstance(ids, list) or len(ids) != size:
            raise IntegrityError(f"expected {size} historical {name} IDs")
        for key in ids:
            if not isinstance(key, str) or not key.strip() or key in seen or key not in cases:
                raise IntegrityError(f"invalid, duplicate or unknown historical ID {key!r}")
            seen.add(key)
        result.append([cases[key] for key in ids])
    return tuple(result)


def read_pool(path, sha256, cases):
    """Return unmodified scenarios in B's two original pre-shuffle orders."""
    try:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise IntegrityError("historical sampling pool checksum mismatch")
        return _resolve(json.loads(raw, object_pairs_hook=_unique), cases)
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"cannot read historical sampling pool {path}: {exc}") from exc


def draw_historical(settings, cases, seed, iteration):
    """Use B's original pre-shuffle order. No membership field is attached to a case."""
    from psse_env.rl.train import iteration_roots

    failed, solved = read_pool(settings.historical_pool, settings.historical_pool_sha256, cases)
    n, m = settings.low_per_iteration, settings.high_per_iteration
    if len(failed) < n or len(solved) < m:
        raise ValueError("not enough cases in the historical strata")
    chosen = iteration_roots(failed, iteration=iteration, roots_per_iteration=n, seed=seed)
    chosen += iteration_roots(solved, iteration=iteration, roots_per_iteration=m, seed=seed + 1)
    return chosen, dict(
        sampling="privileged_historical_B", pool_sha256=settings.historical_pool_sha256,
        eligible=len(failed) + len(solved), failed=len(failed), solved=len(solved),
        drawn_failed=n, drawn_solved=m,
    )


def _publish(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_bytes(raw)
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise IntegrityError(f"refusing to replace different historical pool {path}")
    finally:
        tmp.unlink(missing_ok=True)


def export(config, history, output):
    """Offline reconstruction using the original focus split and both permutations."""
    from research.minimal_env import rl_train as rt, scalar_training

    history, output = Path(history), Path(output)
    focus = config.focus_settings()
    if (not focus.enabled or focus.examples or config.seed != 20261202
            or (focus.failed_per_iteration, focus.solved_per_iteration) != (16, 16)):
        raise IntegrityError("expected the original c2_from_control focus and seed")
    suite = rt.load_suite(config.training_suite)
    cases = scalar_training.inventory(suite)
    if config.development_suite:
        dev = scalar_training.inventory(rt.load_suite(config.development_suite))
        if set(dev).intersection(cases):
            raise IntegrityError("training and development IDs overlap")

    # The legacy loader coerces solved to bool and collapses repeated IDs.
    # Reject ambiguous inputs before replaying that exact implementation.
    evaluation = Path(focus.evaluation) / "evaluation.json"
    records = json.loads(evaluation.read_bytes(), object_pairs_hook=_unique)["episodes"]
    labels = {}
    for entry in records:
        key = entry["scenario_id"]
        if not isinstance(key, str) or key in labels or type(entry.get("solved")) is not bool:
            raise IntegrityError("expected one boolean outcome per historical evaluation ID")
        labels[key] = entry["solved"]
    json.loads(Path(focus.truth_sequences).read_bytes(), object_pairs_hook=_unique)
    split = rt.focus_cases(config, suite)
    pool = {name: [rt.scenario_root(x) for x in split[name]] for name in SIZES}
    _resolve(pool, cases)
    if labels != {k: name == "solved" for name in SIZES for k in pool[name]}:
        raise IntegrityError("historical evaluation and focus roster disagree")

    matches = []
    for i in range(6):
        p = history / f"iteration_{i:03d}" / "roots.json"
        failed, solved = rt.focused_draw(config, split, i)
        expected = [rt.scenario_root(x) for x in failed + solved]
        if json.loads(p.read_bytes()) != expected:
            raise IntegrityError(f"historical draws or order differ at {p}")
        matches.append(i)
    raw = (json.dumps(pool, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    _publish(output, raw)
    return dict(
        output=str(output),
        sha256=hashlib.sha256(raw).hexdigest(),
        counts={k: len(v) for k, v in pool.items()},
        matching_rounds=len(matches),
        matched_iterations=matches,
        seed=config.seed,
        source_sha256={
            str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (config.training_suite, focus.truth_sequences, evaluation)
        },
    )


def main():
    from research.minimal_env import rl_train as rt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="historical c2_from_control config")
    parser.add_argument("--history", required=True, type=Path, help="directory containing B's iteration folders")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(rt.MinimalRLConfig.load(args.config), args.history, args.output), indent=2))


if __name__ == "__main__":
    main()
