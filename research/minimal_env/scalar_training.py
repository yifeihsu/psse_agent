"""Scalar A and G-R updates with an optional, explicitly privileged historical sampler.

Full scenarios are needed by the simulator's terminal scorer. The trainable
objects below receive observations, executed calls, sampling records and one
scalar per episode. The initial pass covers the entire supplied training suite.
Historical or explicitly ordered rosters can use privileged sampling offline.
The ordered sampler receives only IDs and validates their scalar strata here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

from psse_env.minimal.episode import run_episode
from psse_env.minimal.forks import ForkStore
from psse_env.minimal.rollout import _trace
from psse_env.minimal.scoring import RewardWeights
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.scalar_counterfactual import DEFAULT_ETA, DEFAULT_IMPROVE_RATIO
from psse_env.rl.rollout import (
    RecordingPolicy,
    Trajectory,
    TrajectoryStore,
    pair_records_with_trace,
    sample_seed,
    scenario_root,
)
from psse_env.rl.train import apply_prompt_limits, iteration_dir, iteration_roots
from research.minimal_env import paired_training as paired

CONTRACT = "minimal_return_only_v1"


@dataclass(frozen=True)
class Settings:
    arm: str
    initial_returns: str
    low_per_iteration: int = 16
    high_per_iteration: int = 16
    threshold: float = 0.55
    eta: float = DEFAULT_ETA
    first_batch_from: str | None = None
    weights: dict[str, float] | None = None
    historical_pool: str | None = None
    historical_pool_sha256: str | None = None
    improve_ratio: float = DEFAULT_IMPROVE_RATIO
    ordered_draws: list[list[str]] | None = None


def finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def settings(config) -> Settings:
    try:
        s = Settings(**config.scalar_training)
    except TypeError as exc:
        raise ValueError(f"invalid scalar_training configuration: {exc}") from exc
    if s.arm not in ("A", "G-R", "R1-B"):
        raise ValueError("scalar_training.arm must be A, G-R or R1-B")
    if config.counterfactual or config.focus or config.root_sampling or config.roots_per_iteration is not None:
        raise ValueError("scalar updates cannot mix in legacy supervision, demonstrations or alternate sampling")
    if not finite(s.improve_ratio) or s.improve_ratio <= 0:
        raise ValueError("improve_ratio must be positive and finite")
    if s.improve_ratio != DEFAULT_IMPROVE_RATIO and (s.arm != "G-R" or s.weights is not None):
        raise ValueError("custom improve_ratio requires automatic G-R calibration")
    if s.ordered_draws is not None:
        if (s.arm != "A" or s.historical_pool is not None or s.first_batch_from is not None
                or not isinstance(s.ordered_draws, list) or not s.ordered_draws):
            raise ValueError("an ordered roster requires a standalone scalar A run")
        for row in s.ordered_draws:
            if (not isinstance(row, list) or not row or not all(isinstance(k, str) and k for k in row)
                    or len(row) != len(set(row))):
                raise ValueError("ordered draws require unique nonempty IDs within each iteration")
    if s.historical_pool is not None or s.historical_pool_sha256 is not None:
        if (not isinstance(s.historical_pool, str) or not s.historical_pool.strip()
                or not isinstance(s.historical_pool_sha256, str) or len(s.historical_pool_sha256) != 64
                or any(c not in "0123456789abcdef" for c in s.historical_pool_sha256)):
            raise ValueError("privileged sampling requires the historical_pool path and pinned SHA-256")
        if s.first_batch_from is not None:
            raise ValueError("historical sampling collects its own first batch")
    if not isinstance(s.initial_returns, str) or not s.initial_returns.strip():
        raise ValueError("initial_returns must name the common full-suite return index")
    if not finite(s.threshold) or not finite(s.eta) or s.eta <= 0:
        raise ValueError("expected a finite return threshold and positive finite eta")
    if any(type(v) is not int or v < 1 for v in (s.low_per_iteration, s.high_per_iteration)):
        raise ValueError("positive scalar stratum sizes required")
    if s.first_batch_from is not None and (
        s.arm not in ("G-R", "R1-B")
        or not isinstance(s.first_batch_from, str)
        or not s.first_batch_from.strip()
        or Path(s.first_batch_from).resolve() == Path(config.output_dir).resolve()
    ):
        raise ValueError("only G-R or R1-B can import the first samples from a separate A run")
    if s.weights is not None and (
        s.arm != "G-R"
        or not isinstance(s.weights, dict)
        or set(s.weights) != {"lambda_I", "lambda_P"}
        or not all(finite(v) and v >= 0 for v in s.weights.values())
    ):
        raise ValueError("explicit G-R weights need finite nonnegative lambda_I and lambda_P")
    f = config.fork_settings()
    if (f.enabled, f.scalar_only) != ((s.arm != "A"), (s.arm != "A")):
        raise ValueError("G-R and R1-B require scalar_only forks, A has no forks")
    if s.arm == "R1-B" and (not s.first_batch_from or s.threshold != .55 or s.eta != .25
                            or f.state_beam_size != 2 or f.tool_beam_size != 1 or f.argument_samples
                            or f.own_tool_samples or not f.stop_on_refused_call):
        raise ValueError("R1-B requires the matched first draw and bounded scalar intervention settings")
    if config.temperature != 1 or config.advantage_method != "grpo" or config.advantage_scale != "none":
        raise ValueError("use temperature-one unscaled GRPO")
    if config.update_settings(0).chunk_by != "group":
        raise ValueError("scalar runs require whole root chunks")
    return s


def inventory(suite):
    """Use stable public execution IDs only. Ignore ordering and descriptive grouping."""
    result = {}
    for case in suite:
        key = case["execution"]["scenario_id"]
        if not isinstance(key, str) or not key or key in result or scenario_root(case) != key:
            raise IntegrityError("missing, duplicate or inconsistent execution ID")
        result[key] = case
    if not result:
        raise IntegrityError("empty training suite")
    return dict(sorted(result.items()))


def index_identity(config, cases):
    # The score index is independent of arm and training seed. Bind every
    # execution input and scoring setting, never a latent value or class.
    limits = apply_prompt_limits(config)
    return paired.digest(
        dict(
            contract=CONTRACT,
            model=config.base_model,
            revision=config.base_revision,
            adapter=paired._adapter(config.initial_adapter),
            quantized=config.load_in_4bit,
            inputs={k: paired.digest(v["execution"]) for k, v in cases.items()},
            max_actions=config.max_actions,
            table_versions=config.table_versions,
            max_input=limits["max_input_tokens"],
            max_new=limits["max_new_tokens"],
            reward=asdict(RewardWeights.from_mapping(config.reward)),
        )
    )


def draw(config, suite, iteration):
    s = settings(config)
    cases = inventory(suite)
    index = paired._read(Path(s.initial_returns))
    if set(index) != {"identity", "returns"} or index["identity"] != index_identity(config, cases):
        raise IntegrityError("starting-return index does not match the complete training inputs, model or reward")
    returns = index["returns"]
    if not isinstance(returns, dict) or set(returns) != set(cases) or not all(map(finite, returns.values())):
        raise IntegrityError("the starting-return index must contain exactly one finite total per training case")
    if s.historical_pool is not None:
        from research.minimal_env.historical_pool import draw_historical

        chosen, counts = draw_historical(s, cases, config.seed, iteration)
        return chosen, dict(counts, state_threshold=s.threshold, index=paired.digest(index))
    low = [cases[k] for k in cases if returns[k] < s.threshold]
    high = [cases[k] for k in cases if returns[k] >= s.threshold]
    if len(low) < s.low_per_iteration or len(high) < s.high_per_iteration:
        raise ValueError(f"not enough distinct training cases in scalar strata: {len(low)} low, {len(high)} high")
    if s.ordered_draws is not None:
        if type(iteration) is not int or not 0 <= iteration < len(s.ordered_draws):
            raise IntegrityError("no ordered draw for this iteration")
        for ids in s.ordered_draws:
            if (len(ids) != s.low_per_iteration + s.high_per_iteration or not set(ids).issubset(returns)
                    or sum(returns[k] < s.threshold for k in ids) != s.low_per_iteration):
                raise IntegrityError("ordered roster does not match the initial scalar strata")
        chosen = [cases[k] for k in s.ordered_draws[iteration]]
    else:
        chosen = iteration_roots(low, iteration=iteration, roots_per_iteration=s.low_per_iteration, seed=config.seed)
        chosen += iteration_roots(high, iteration=iteration, roots_per_iteration=s.high_per_iteration, seed=config.seed + 1)
    return chosen, dict(
        low=len(low),
        high=len(high),
        threshold=s.threshold,
        drawn_low=s.low_per_iteration,
        drawn_high=s.high_per_iteration,
        index=paired.digest(index),
    )


def total(episode):
    value = episode["reward"]["total"]
    if not finite(value):
        raise IntegrityError("terminal score is not a finite number")
    return float(value)


def validate_trajectory(t):
    from psse_env.minimal.scalar_records import validate_call, validate_observation

    if (
        t.contract != CONTRACT
        or not t.steps
        or t.family != "unstratified"
        or t.evaluation
        or t.lifecycle
        or t.policy_identity
        or set(t.reward) != {"total"}
        or not finite(t.reward["total"])
        or not t.pairing_ok
        or t.pairing_note
    ):
        raise IntegrityError("unexpected metadata or invalid scalar-only trajectory")
    for i, step in enumerate(t.steps, 1):
        validate_observation(step.model_observation)
        validate_call(step.action)
        if (
            step.step != i
            or not step.prompt_digest
            or not step.token_probabilities
            or len(step.token_probabilities) != len(step.completion_token_ids)
            or not all(finite(p) and 0 < p <= 1 for p in step.token_probabilities)
            or step.prompt_tokens != step.original_prompt_tokens
        ):
            raise IntegrityError("a sampled step lacks provenance or has a truncated prompt")


def rollout_roots(scenarios, *, store_dir, samples, base_seed, env_factory, policy_factory, weights, progress=None):
    """Project directly from the episode boundary. Never store audit or reward components in training rows."""
    store = TrajectoryStore(store_dir)
    for number, case in enumerate(scenarios, 1):
        key = case["execution"]["scenario_id"]
        group = []
        for i in range(samples):
            seed = sample_seed(base_seed, key, i)
            policy = RecordingPolicy(policy_factory(seed))
            ep = run_episode(env_factory(), case, policy, weights=weights, keep_observations=False)
            steps, ok, note = pair_records_with_trace(policy.records, _trace(ep))
            t = Trajectory(
                root=key,
                family="unstratified",
                sample_index=i,
                episode_seed=seed,
                steps=steps,
                reward={"total": total(ep)},
                evaluation={},
                pairing_ok=ok,
                pairing_note=note,
                contract=CONTRACT,
            )
            validate_trajectory(t)
            group.append(t)
        path = store.write_group(key, group)
        paired.bind_member(Path(store_dir).parent, path)
        if progress:
            progress(dict(root=key, done=number, of=len(scenarios), returns=[t.total_reward for t in group]))
    return store


def summary(store):
    returns = []
    groups = 0
    for _, group in store.iter_groups():
        groups += 1
        returns.extend(t.total_reward for t in group)
    return dict(groups=groups, episodes=len(returns), mean_return=math.fsum(returns) / max(1, len(returns)))


def fork_progress(out, store, progress):
    def collected(event):
        paired.bind_member(out, store._path(event["fork"]))
        if progress:
            progress(event)

    return collected


def prepare_update(config, manifest, model, *, render_prompt, prompt_token_ids, render_target, side_inputs, resuming):
    from psse_env.rl.scalar_counterfactual import ScalarUpdate
    from research.minimal_env.scalar_groups import build_groups

    s = settings(config)
    out = iteration_dir(config, manifest.iteration)
    batch = paired._read(out / "paired_batch.json")
    roots = batch["context"]["roots"]
    identity = paired.digest(batch)
    if s.arm == "R1-B":
        from research.minimal_env.r1_training import prepare_margin
        return prepare_margin(config, manifest, model, roots, identity, render_prompt=render_prompt,
                              prompt_token_ids=prompt_token_ids, render_target=render_target,
                              required_side_inputs=side_inputs, resuming=resuming)
    groups = []
    selection = {}
    if s.arm == "G-R":
        scores = paired.FrozenScores(out / "frozen_scores.json", identity, model, readonly=resuming)
        training = model.training
        model.eval()
        try:
            groups, selection = build_groups(
                ForkStore(out / "forks"),
                roots=roots,
                render_prompt=render_prompt,
                prompt_token_ids=prompt_token_ids,
                render_target=render_target,
                score=scores,
                max_length=config.max_length,
                required_side_inputs=side_inputs,
                eta=s.eta,
                threshold=s.threshold,
            )
            scores.flush()
        finally:
            model.train(training)
        targets = []
        for g in groups:
            record = g.record()
            checksum = paired.digest(record)
            del record["rows"]
            targets.append(dict(record, tensor_record_digest=checksum))
        frozen = dict(batch=identity, selection=selection, groups=targets, scores_digest=paired.digest(scores.scores))
        path = out / "frozen_targets.json"
        if resuming and not path.exists():
            raise IntegrityError("missing frozen scalar targets on resume")
        paired._save(path, frozen, immutable=True)
    aux = ScalarUpdate(
        roots,
        groups,
        arm=s.arm,
        weights=s.weights,
        improve_ratio=s.improve_ratio,
        identity=identity,
        calibration_path=Path(config.output_dir) / "calibration.json",
        calibration_identity=paired.digest(config.as_dict()),
        allow_calibration=manifest.iteration == 0,
    )
    return aux, dict(
        arm=s.arm,
        batch=identity,
        counts=aux.counts,
        state_counts=aux.state_counts,
        selection=selection.get("counts", {}),
        excluded=selection.get("excluded", {}),
        first_batch_from=s.first_batch_from if manifest.iteration == 0 else None,
    )
