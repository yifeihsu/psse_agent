"""Build the scalar stratification index once from the full training roster.

The initial adapter is evaluated greedily using the *training* reward.
An optional shard writes only its per-case totals. Run without --shard
to fill any gaps and publish the common index. No gradient update.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from psse_env.minimal import scoring
from psse_env.dagger import release_audit
from psse_env.minimal.episode import run_episode
from psse_env.minimal.scoring import RewardWeights
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.train import parse_shard
from research.minimal_env import paired_training as paired, rl_train as rt, scalar_training as scalar


def source_stamp(config):
    """Opaque archival identity for the scoring process, never an input to sampling or gradients."""
    return dict(
        suite=paired._file(Path(config.training_suite)),
        scorer=paired._file(Path(scoring.__file__)),
        tolerances=paired._file(Path(release_audit.__file__)),
    )


def check_source(config, suite=None):
    dest = Path(scalar.settings(config).initial_returns)
    stamp = paired._read(dest.with_name(dest.name + ".source.json"))
    if stamp != dict(source=source_stamp(config), index=paired._file(dest)):
        raise IntegrityError("scoring sources or initial index changed; rebuild under a fresh path")
    if config.development_suite:
        train = {r["execution"]["scenario_id"] for r in (suite if suite is not None else rt.load_suite(config.training_suite))}
        held = {r["execution"]["scenario_id"] for r in rt.load_suite(config.development_suite)}
        if train & held:
            raise IntegrityError("training and evaluation IDs overlap")


def build(config, shard=None, progress=None):
    s = scalar.settings(config)
    cases = scalar.inventory(rt.load_suite(config.training_suite))
    if config.development_suite:
        held = {r["execution"]["scenario_id"] for r in rt.load_suite(config.development_suite)}
        if held.intersection(cases):
            raise IntegrityError("training and evaluation IDs overlap")
    identity = scalar.index_identity(config, cases)
    dest = Path(s.initial_returns)
    parts = dest.with_name(dest.name + ".parts")
    source = source_stamp(config)
    paired._save(parts / "identity.json", {"identity": identity, "source": source}, immutable=True)
    returns = {}
    policy = env = None
    weights = RewardWeights.from_mapping(config.reward)
    try:
        for i, (key, root) in enumerate(cases.items()):
            if shard is not None and i % shard[1] != shard[0]:
                continue
            path = parts / (paired.digest(key) + ".json")
            if not path.exists():
                if policy is None:
                    env = rt.environment(config)
                    policy = rt.greedy_policy_factory(config, config.initial_adapter)()
                ep = run_episode(env, root, policy, weights=weights, keep_observations=False)
                if any(step.get("policy_error") for step in ep["steps"]):
                    raise IntegrityError(f"initial greedy generation failed at {key}; no partial index published")
                paired._save(path, dict(identity=identity, root=key, total=scalar.total(ep)), immutable=True)
            part = paired._read(path)
            if (
                set(part) != {"identity", "root", "total"}
                or part["identity"] != identity
                or part["root"] != key
                or not scalar.finite(part["total"])
            ):
                raise IntegrityError(f"invalid initial scalar record for {key}")
            returns[key] = part["total"]
            if progress:
                progress(dict(root=key, completed=len(returns)))
    finally:
        if policy is not None:
            del policy
            rt._release_models()
    if shard is None:
        if set(returns) != set(cases):
            raise IntegrityError("incomplete initial return index")
        if source_stamp(config) != source:
            raise IntegrityError("scoring sources changed during the starting pass")
        paired._save(dest, dict(identity=identity, returns=returns), immutable=True)
        paired._save(
            dest.with_name(dest.name + ".source.json"), dict(source=source, index=paired._file(dest)), immutable=True
        )
    low = sum(v < s.threshold for v in returns.values())
    return dict(
        index=str(dest), published=shard is None, shard=shard, total=len(returns), low=low, high=len(returns) - low
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--shard", help="optional i/n; omit on the closing invocation")
    args = p.parse_args()
    config = rt.MinimalRLConfig.load(args.config)
    print(json.dumps(build(config, parse_shard(args.shard), rt._print_progress), sort_keys=True))


if __name__ == "__main__":
    main()
