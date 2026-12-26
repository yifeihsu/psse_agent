"""The driver's side of adaptive rollout allocation (``psse_env.rl.allocation``; the ``allocation`` block of a config).

A run with the block draws an iteration's cases itself (slices of one seeded permutation, or a fixed number from
every stratum of the suite), samples them by the stop-and-top-up rule, records what the rule gave every case, and
scores the groups for the update with the baseline and the spread threshold the block names.

The sampled episodes are stored as the scalar arms store them (``research.minimal_env.scalar_training``): the
observation the policy read, the call it made, its sampling record and one scalar return; no score, no audit
field, no class.  A group's file is written again after every episode, so a preempted rollout loses at most the
episode it was in, and a restart goes on from the samples a file holds.  Whether a group is complete is read
from its own samples, by the rule, so a shard needs nothing from another shard and the closing call needs no
plan: it finds every drawn case's group complete or samples what is owed.

``allocation.json`` beside the groups is the record: the rule, every case's samples by stage, what the screen
showed, why the group stopped, and each group file's digest.  The update refuses groups that are not the ones
the record names.

The draw by stratum (``allocation.strata``) reads a label from the audit part of the suite's cases
(``psse_env.rl.sampling.root_stratum``; ``compound_class`` is the error class of the compound suites and of the
suites of ``minimal_env_v2``).  The label shapes the draw and the report's table; it is in no record the update
reads.

Forks beside it (``forks.enabled``).  ``fork_unsolved`` makes them on the cases whose samples hold no solved
episode; ``fork_looks_only`` keeps, of the calls planned at a state, only the looks; ``fork_max_states`` forks only
the first states of a case's own episode (a smoke's bound on what its forks cost).  The forks of an allocation
run keep the scalar boundary of its samples: a forked case is stored without its repaired flags and its class
(set to null and ``unknown``), and the record as the fork code wrote it goes to ``fork_audit/`` under the run's
folder, which no update reads (``fork_audit`` reads it afterwards).  Which rows are kept is decided on returns
alone, as it always was.  Every finished branch of a case that is not done yet is kept under the same folder, so
a preempted rollout goes on at the branch it was in (``psse_env.minimal.forks.kept_branch``).

Which branches give a row (``forks.min_target_return``).  Read on returns alone, a forked case that no branch
repairs still has a best branch: declaring it unresolved at once, which ends above the own failed episode by the
false claim and the actions it saves.  With ``fork_unsolved`` nearly every forked case is of that kind when the
policy repairs little, and the rows then teach an earlier "unresolved" and no repair (the smoke of 2026-12-26:
133 branches of three cases, none repaired; on the case that was searched whole both kept branches were that
call).  A floor at the rule's own line, ``forks.min_target_return`` equal to ``allocation.solved_return``, keeps
the rows of the branches that end repaired and declared, and no others; it reads the return and nothing else.

The same code runs both contracts: the environment is the run's (``config.contract``).  Under the first contract
every stored observation is checked against the closed field list of the scalar records; the second contract has
no such list yet, so there the check is that every observation names the run's contract and every step carries
its sampling record.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from psse_env.minimal.actions import INSPECT
from psse_env.minimal.env import CONTRACT as FIRST_CONTRACT
from psse_env.minimal.episode import run_episode
from psse_env.minimal.forks import ForkStore, _safe_name
from psse_env.minimal.forks import summarize as summarize_forks
from psse_env.minimal.rollout import _trace
from psse_env.rl import allocation
from psse_env.rl.advantages import GroupAdvantages, group_advantages, summarize_groups
from psse_env.rl.allocation import AllocationSettings
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.rollout import (
    RecordingPolicy,
    Trajectory,
    TrajectoryStore,
    pair_records_with_trace,
    sample_seed,
    scenario_root,
)
from psse_env.rl.sampling import STRATUM_KEYS, root_stratum, stratified_roots, stratum_sizes
from psse_env.rl.train import iteration_dir, iteration_roots
from research.minimal_env import scalar_training

RECORD_FILE = "allocation.json"
#: What the fork code writes from the hidden truth beside a return: whether the episode or the branch repaired.
TRUTH_FIELDS = ("solved", "strict_solved")
#: The totals of ``psse_env.minimal.forks.summarize`` that count those flags.
TRUTH_TOTALS = (
    "own_episode_repaired", "own_episode_unrepaired", "unrepaired_cases_one_forced_step_repairs",
    "unrepaired_cases_one_forced_step_repairs_in_the_policys_own_decoding",
    "unrepaired_cases_repaired_after_a_refused_call", "better_branches_that_repair_an_unrepaired_case",
)
NOT_RECORDED = "not in the run's records (scalar-only): read fork_audit (allocation_training.fork_audit)"


def settings(config: Any) -> AllocationSettings:
    """The ``allocation`` block of ``config``, checked with the settings it does not go with."""
    found = AllocationSettings.from_mapping(config.allocation)
    if (config.scalar_training or config.counterfactual or config.focus or config.root_sampling
            or config.roots_per_iteration is not None):
        raise ValueError("allocation draws and samples an iteration's cases itself: leave scalar_training, counterfactual, "
                         "focus and root_sampling empty and roots_per_iteration null")
    if int(config.samples_per_root) != int(found.initial_samples):
        raise ValueError(f"samples_per_root ({config.samples_per_root}) must be allocation.initial_samples "
                         f"({found.initial_samples}): the screen is the run's fixed part")
    if config.advantage_scale != "none":
        raise ValueError("allocation needs advantage_scale 'none': update_min_spread is a difference of returns")
    if config.update_settings(0).chunk_by != "group":
        raise ValueError("allocation needs update.chunk_by 'group': a case's samples stay in one optimizer step")
    forks = config.fork_settings()
    if found.fork_unsolved and not forks.enabled:
        raise ValueError("allocation.fork_unsolved names the cases the forks are made on: set forks.enabled")
    if found.fork_looks_only and not forks.enabled:
        raise ValueError("allocation.fork_looks_only names the calls the forks force: set forks.enabled")
    if found.fork_max_states is not None and not forks.enabled:
        raise ValueError("allocation.fork_max_states names the states the forks are made at: set forks.enabled")
    if forks.enabled and (forks.argument_samples or forks.own_tool_samples):
        # A forced call a sampling policy writes is not a function of the state, so its branch cannot be kept
        # across a preemption, and the forks of an allocation run are kept branch by branch.
        raise ValueError("allocation keeps the forks branch by branch: leave forks.argument_samples and own_tool_samples at 0")
    if found.strata and found.strata["key"] not in STRATUM_KEYS:
        raise ValueError(f"allocation.strata.key must be one of {STRATUM_KEYS}, got {found.strata['key']!r}")
    return found


# ------------------------------------------------------------------ the draw


def draw(config: Any, suite: Sequence[Mapping[str, Any]], iteration: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The cases one iteration screens, and what the draw was made from."""
    found = settings(config)
    if found.strata:
        key = str(found.strata["key"])
        sizes = stratum_sizes(suite, key)
        counts = ({str(name): int(value) for name, value in found.strata["counts"].items()} if "counts" in found.strata
                  else {name: int(found.strata["per_stratum"]) for name in sizes})
        if found.cases_per_iteration is not None and sum(counts.values()) != int(found.cases_per_iteration):
            raise ValueError(f"the strata give {sum(counts.values())} cases an iteration, cases_per_iteration says "
                             f"{found.cases_per_iteration} (strata of the suite: {sizes})")
        chosen = stratified_roots(suite, iteration=int(iteration), counts=counts, key=key, seed=int(config.seed))
        drawn = Counter(root_stratum(root, key) for root in chosen)
        # How many iterations pass before the smallest stratum's cases come round again.
        fresh = min((sizes[name] // count for name, count in counts.items() if count), default=None)
        report: dict[str, Any] = {"mode": "stratified", "key": key, "cases": len(chosen), "strata": len(sizes),
                                  "available": sizes, "drawn": dict(sorted(drawn.items())),
                                  "iterations_before_a_case_repeats": fresh}
    else:
        chosen = iteration_roots(suite, iteration=int(iteration), roots_per_iteration=int(found.cases_per_iteration),
                                 seed=int(config.seed))
        report = {"mode": "permutation", "cases": len(chosen), "available": len(suite),
                  "iterations_before_a_case_repeats": len(suite) // max(1, len(chosen))}
    keys = [scenario_root(root) for root in chosen]
    if len(set(keys)) != len(keys):
        raise ValueError("the draw holds a case twice: the suite is smaller than the draw, or it repeats an id")
    return chosen, report


def strata_of(config: Any, drawn: Sequence[Mapping[str, Any]]) -> dict[str, str] | None:
    """Each drawn case's stratum, for the report's table alone (``None`` without a draw by stratum)."""
    found = AllocationSettings.from_mapping(config.allocation)
    if not found.strata:
        return None
    return {scenario_root(root): root_stratum(root, str(found.strata["key"])) for root in drawn}


# ------------------------------------------------------------------ the samples


def signature(trajectory: Trajectory) -> tuple[tuple[int, ...], ...]:
    """What the policy sampled in one episode: equal for two samples exactly when they are the same episode."""
    return tuple(tuple(int(token) for token in step.completion_token_ids) for step in trajectory.steps)


def validate_trajectory(trajectory: Trajectory, contract: str) -> None:
    """A stored sample is a scalar-only record of the run's contract with its sampling record whole."""
    if contract == FIRST_CONTRACT:
        scalar_training.validate_trajectory(trajectory)
        return
    if (trajectory.contract != scalar_training.CONTRACT or not trajectory.steps or trajectory.family != "unstratified"
            or trajectory.evaluation or trajectory.lifecycle or trajectory.policy_identity
            or set(trajectory.reward) != {"total"} or not scalar_training.finite(trajectory.reward["total"])
            or not trajectory.pairing_ok or trajectory.pairing_note):
        raise IntegrityError("unexpected metadata or invalid scalar-only trajectory")
    for number, step in enumerate(trajectory.steps, 1):
        if (step.step != number or not isinstance(step.model_observation, Mapping)
                or step.model_observation.get("contract") != contract or not step.prompt_digest
                or not step.token_probabilities or len(step.token_probabilities) != len(step.completion_token_ids)
                or not all(scalar_training.finite(value) and 0 < value <= 1 for value in step.token_probabilities)
                or step.prompt_tokens != step.original_prompt_tokens):
            raise IntegrityError("a sampled step lacks provenance, is of another contract or has a truncated prompt")


def held(store: TrajectoryStore, key: str, *, base_seed: int, contract: str) -> list[Trajectory]:
    """The samples a case's file holds, checked: sample ``i`` at position ``i`` with the seed the run gives it."""
    if not store._path(key).is_file():
        return []
    group = store.read_group(key)
    for index, trajectory in enumerate(group):
        if (trajectory.root != key or int(trajectory.sample_index) != index
                or int(trajectory.episode_seed) != sample_seed(base_seed, key, index)):
            raise IntegrityError(f"the stored samples of {key} are not this iteration's: sample {index} has another "
                                 "root, index or seed")
        validate_trajectory(trajectory, contract)
    return group


def decide(found: AllocationSettings, group: Sequence[Trajectory]) -> allocation.Decision:
    return allocation.decide(found, [trajectory.total_reward for trajectory in group],
                             [signature(trajectory) for trajectory in group] if found.stuck_distinct else None)


def sample(case: Mapping[str, Any], key: str, index: int, *, base_seed: int, contract: str,
           env_factory: Callable[[], Any], policy_factory: Callable[[int], Any], weights: Any) -> Trajectory:
    """One sampled episode of ``case`` as a scalar-only record (``scalar_training.rollout_roots`` writes the same)."""
    seed = sample_seed(base_seed, key, index)
    policy = RecordingPolicy(policy_factory(seed))
    episode = run_episode(env_factory(), case, policy, weights=weights, keep_observations=False)
    steps, paired, note = pair_records_with_trace(policy.records, _trace(episode))
    trajectory = Trajectory(root=key, family="unstratified", sample_index=index, episode_seed=seed, steps=steps,
                            reward={"total": scalar_training.total(episode)}, evaluation={}, pairing_ok=paired,
                            pairing_note=note, contract=scalar_training.CONTRACT)
    validate_trajectory(trajectory, contract)
    return trajectory


def collect(scenarios: Sequence[Mapping[str, Any]], *, store_dir: str | Path, found: AllocationSettings, base_seed: int,
            contract: str, env_factory: Callable[[], Any], policy_factory: Callable[[int], Any], weights: Any,
            progress: Callable[[Mapping[str, Any]], None] | None = None) -> dict[str, int]:
    """Sample ``scenarios`` by the rule: for every case the samples it is owed, one file write after each episode."""
    store = TrajectoryStore(store_dir)
    episodes = 0
    cases = 0
    for number, case in enumerate(scenarios, 1):
        key = scenario_root(case)
        group = held(store, key, base_seed=base_seed, contract=contract)
        before = len(group)
        decision = decide(found, group)
        if len(group) > decision.target:
            raise IntegrityError(f"the stored group of {key} holds {len(group)} samples and the rule gives {decision.target}")
        while len(group) < decision.target:
            group.append(sample(case, key, len(group), base_seed=base_seed, contract=contract, env_factory=env_factory,
                                policy_factory=policy_factory, weights=weights))
            store.write_group(key, group)
            decision = decide(found, group)
        new = len(group) - before
        episodes += new
        cases += int(bool(new))
        if progress and new:
            progress({"root": key, "done": number, "of": len(scenarios), "samples": len(group), "new": new,
                      "stages": list(decision.stages), "stopped_by": decision.stopped_by,
                      "returns": [trajectory.total_reward for trajectory in group]})
    return {"episodes": episodes, "cases": cases}


def pending(store: TrajectoryStore, found: AllocationSettings, scenarios: Sequence[Mapping[str, Any]], *,
            base_seed: int, contract: str) -> list[dict[str, Any]]:
    """The cases of ``scenarios`` whose group is not complete under the rule."""
    owed = []
    for case in scenarios:
        group = held(store, scenario_root(case), base_seed=base_seed, contract=contract)
        if not decide(found, group).complete(len(group)):
            owed.append(dict(case))
    return owed


def unsolved(store: TrajectoryStore, found: AllocationSettings, scenarios: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The cases of ``scenarios`` whose complete group holds no solved sample: the ones a fork is for."""
    kept = []
    for case in scenarios:
        key = scenario_root(case)
        if not store._path(key).is_file():
            continue
        group = store.read_group(key)
        if group and decide(found, group).complete(len(group)) and \
                allocation.group_class(found, [trajectory.total_reward for trajectory in group]) == allocation.NONE_SOLVED:
            kept.append(dict(case))
    return kept


# ------------------------------------------------------------------ the forks


def fork_audit_dir(config: Any, iteration: int) -> Path:
    """Where an iteration's forks keep what no update reads: the records with their repaired flags, and the
    branches a case that is not done yet has finished."""
    return Path(config.output_dir) / "fork_audit" / f"iteration_{int(iteration):03d}"


def scalar_payload(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A forked case as the run keeps it, and the record as the fork code wrote it (for the offline audit).

    The kept record loses nothing a row is chosen or rendered from: returns, calls, statuses, the states'
    observations.  The repaired flags are set to null and the class to ``unknown``.
    """
    whole = json.loads(json.dumps(payload["record"], allow_nan=False))
    kept = json.loads(json.dumps(whole, allow_nan=False))
    kept["class"] = "unknown"
    for part in [kept["own"], *kept.get("branches", []), *kept.get("better", []), *kept.get("harmful", [])]:
        for name in TRUTH_FIELDS:
            if name in part:
                part[name] = None
    return {**dict(payload), "record": kept}, whole


def is_scalar(record: Mapping[str, Any]) -> bool:
    parts = [record["own"], *record.get("branches", []), *record.get("better", []), *record.get("harmful", [])]
    return record.get("class") == "unknown" and all(part.get(name) is None for part in parts for name in TRUTH_FIELDS)


class ScalarForkStore(ForkStore):
    """The fork store of an allocation run: a case's record goes to the store without its repaired flags and
    its class, and whole to ``audit_dir``, which no update reads."""

    def __init__(self, directory: str | Path, audit_dir: str | Path) -> None:
        super().__init__(directory)
        self.audit_dir = Path(audit_dir)

    def write(self, case: str, payload: Mapping[str, Any]) -> Path:
        kept, whole = scalar_payload(payload)
        path = self.audit_dir / f"{_safe_name(str(case))}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps({"case": str(case), "record": whole}, sort_keys=True, allow_nan=False) + "\n",
                             encoding="utf-8", newline="\n")
        os.replace(temporary, path)
        return super().write(case, kept)


def fork_store(config: Any, iteration: int) -> ScalarForkStore:
    return ScalarForkStore(iteration_dir(config, iteration) / "forks", fork_audit_dir(config, iteration))


def scalar_fork_summary(found: Mapping[str, Any]) -> dict[str, Any]:
    """``psse_env.minimal.forks.summarize`` of scalar-only records, without the counts those records cannot give."""
    kept = dict(found)
    if isinstance(found.get("totals"), Mapping):
        kept["totals"] = {name: value for name, value in found["totals"].items() if name not in TRUTH_TOTALS}
    if isinstance(found.get("margin"), Mapping):
        kept["margin"] = {name: value for name, value in found["margin"].items()
                          if name != "total_of_branches_that_repair_an_unrepaired_case"}
    for name in ("first_repairing_branch_by_tool", "by_class"):
        kept.pop(name, None)
    kept["truth_counts"] = NOT_RECORDED
    return kept


def scalar_fork_rows(report: Mapping[str, Any]) -> dict[str, Any]:
    """The update's report of its fork rows, without the two counts it reads from repaired flags."""
    return {**dict(report), "rows_whose_branch_repairs": None, "weight_of_rows_whose_branch_repairs": None,
            "truth_counts": NOT_RECORDED}


def fork_audit(config: Any, iteration: int) -> dict[str, Any]:
    """Offline: what an iteration's forks found, read with the repaired flags the audit copies hold."""
    folder = fork_audit_dir(config, iteration)
    records = [json.loads(path.read_text(encoding="utf-8"))["record"] for path in sorted(folder.glob("*.json"))]
    return {"iteration": int(iteration), "cases_forked": len(records), **(summarize_forks(records) if records else {})}


class ForkPlan:
    """A fork planner (``psse_env.minimal.forks.fork_case``) for the two settings of the block that shape a
    case's forks.  One is built for every case.

    ``looks_only`` (``allocation.fork_looks_only``): of the calls planned at a state only the looks are kept.  A
    look is the ``inspect`` the policy writes itself (it chooses the view) and, under ``minimal_env_v2``, the look
    at the phasors and the look at the spectra the harness gives whole.

    ``max_states`` (``allocation.fork_max_states``): only the first that many states of the own episode are
    forked (``None``: every state).  The fork code asks about the states in their order, once each, so the count
    of the questions is the state's position.

    It reads the planned calls' tool names and how many states it was asked about, and nothing else: not the
    observation, not the policy's own call.
    """

    def __init__(self, *, looks_only: bool = False, max_states: int | None = None) -> None:
        self.looks_only = bool(looks_only)
        self.max_states = None if max_states is None else int(max_states)
        self.asked = 0

    def visit(self, observation: Mapping[str, Any], action: Any) -> bool:
        self.asked += 1
        return self.max_states is None or self.asked <= self.max_states

    def select(self, observation: Mapping[str, Any], own_action: Any, plan: Sequence[Any]) -> list[Any]:
        return [entry for entry in plan if entry[0] == INSPECT] if self.looks_only else list(plan)


class LooksOnly(ForkPlan):
    """Every state is forked, and of the calls planned there only the looks are kept (:class:`ForkPlan`)."""

    def __init__(self) -> None:
        super().__init__(looks_only=True)


def fork_planner(found: AllocationSettings) -> Callable[[], ForkPlan] | None:
    """What builds a case's planner under the block's settings; ``None`` where they leave the fork code's plan as
    it is (every state, every planned call)."""
    if not found.fork_looks_only and found.fork_max_states is None:
        return None
    return lambda: ForkPlan(looks_only=found.fork_looks_only, max_states=found.fork_max_states)


# ------------------------------------------------------------------ the record


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _groups(store: TrajectoryStore, found: AllocationSettings, keys: Sequence[str], *, base_seed: int,
            contract: str) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    records: dict[str, dict[str, Any]] = {}
    rewards: dict[str, list[float]] = {}
    for key in keys:
        group = held(store, key, base_seed=base_seed, contract=contract)
        values = [trajectory.total_reward for trajectory in group]
        try:
            record = allocation.group_record(found, values, [signature(trajectory) for trajectory in group])
        except ValueError as error:
            raise IntegrityError(f"the group of {key} is not complete: {error}") from error
        records[key] = {**record, "sha256": _digest(store._path(key))}
        rewards[key] = values
    return records, rewards


def seal(config: Any, iteration: int, drawn: Sequence[Mapping[str, Any]], draw_report: Mapping[str, Any]) -> dict[str, Any]:
    """Write the iteration's ``allocation.json`` once every drawn case's group is complete, and return its summary."""
    found = settings(config)
    out = iteration_dir(config, iteration)
    store = TrajectoryStore(out / "trajectories")
    keys = [scenario_root(root) for root in drawn]
    extra = sorted(set(store.roots()) - set(keys))
    if extra:
        raise IntegrityError(f"the store holds groups of cases the iteration did not draw (first: {extra[0]})")
    records, rewards = _groups(store, found, keys, base_seed=int(config.seed) + int(iteration), contract=str(config.contract))
    summary = allocation.summarize(found, records, rewards)
    labels = strata_of(config, drawn)
    if labels is not None:
        table: dict[str, Counter] = {}
        for key in keys:
            cell = table.setdefault(labels[key], Counter())
            cell["cases"] += 1
            cell["episodes"] += int(records[key]["samples"])
            cell[f"screen_{records[key]['screen']}"] += 1
            cell[records[key]["class"]] += 1
            cell["with_policy_rows"] += int(bool(records[key]["policy_rows"]))
        # From the suite's audit labels: a table for the reader, in no record the update reads.
        summary["by_stratum"] = {name: dict(sorted(cell.items())) for name, cell in sorted(table.items())}
    record = {"contract": allocation.ALLOCATION_CONTRACT, "iteration": int(iteration), "settings": found.as_dict(),
              "base_seed": int(config.seed) + int(iteration), "draw": dict(draw_report), "roots": keys, "groups": records}
    path = out / RECORD_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return summary


def verify(config: Any, iteration: int) -> dict[str, Any]:
    """The iteration's record, with every group file still the one it names; anything else is refused."""
    found = settings(config)
    out = iteration_dir(config, iteration)
    path = out / RECORD_FILE
    if not path.is_file():
        raise IntegrityError(f"{path} is missing: the rollout phase did not close")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("contract") != allocation.ALLOCATION_CONTRACT or record.get("iteration") != int(iteration)
            or record.get("settings") != json.loads(json.dumps(found.as_dict()))):
        raise IntegrityError("the allocation record was written for another iteration or under another rule")
    store = TrajectoryStore(out / "trajectories")
    keys = list(record["roots"])
    if sorted(store.roots()) != sorted(keys) or json.loads((out / "roots.json").read_text(encoding="utf-8")) != keys:
        raise IntegrityError("the stored groups are not the cases the allocation record names")
    for key in keys:
        if _digest(store._path(key)) != record["groups"][key]["sha256"]:
            raise IntegrityError(f"the group of {key} changed after the rollout closed")
    return record


# ------------------------------------------------------------------ the scores


def summary(config: Any, iteration: int) -> dict[str, Any]:
    """What a closed rollout holds, from its record (``allocation.summarize``)."""
    found = settings(config)
    record = verify(config, iteration)
    store = TrajectoryStore(iteration_dir(config, iteration) / "trajectories")
    rewards = {key: [trajectory.total_reward for trajectory in store.read_group(key)] for key in record["roots"]}
    return allocation.summarize(found, record["groups"], rewards)


def score_groups(config: Any, iteration: int, store: TrajectoryStore
                 ) -> tuple[list[tuple[list[Trajectory], GroupAdvantages]], dict[str, Any]]:
    """Every group with its advantages under the block's baseline and spread threshold, in the record's order."""
    found = settings(config)
    record = verify(config, iteration)
    groups: list[tuple[list[Trajectory], GroupAdvantages]] = []
    by_root: dict[str, GroupAdvantages] = {}
    for key in record["roots"]:
        trajectories = held(store, key, base_seed=int(record["base_seed"]), contract=str(config.contract))
        entry = record["groups"][key]
        if len(trajectories) != int(entry["samples"]):
            raise IntegrityError(f"the group of {key} holds {len(trajectories)} samples, its record {entry['samples']}")
        advantages = group_advantages(
            [trajectory.total_reward for trajectory in trajectories], method=config.advantage_method,
            scale=config.advantage_scale, root=key, stages=entry["stages"] if found.baseline == "staged" else None,
            min_spread=float(found.update_min_spread))
        groups.append((trajectories, advantages))
        by_root[key] = advantages
    scores: dict[str, Any] = dict(summarize_groups(by_root))
    scores.update(episodes=sum(len(trajectories) for trajectories, _ in groups),
                  advantage={"method": config.advantage_method, "scale": config.advantage_scale,
                             "baseline": found.baseline, "min_spread": float(found.update_min_spread)},
                  allocation=allocation.summarize(found, record["groups"],
                                                  {key: list(by_root[key].rewards) for key in record["roots"]}))
    return groups, scores


__all__ = ["ForkPlan", "LooksOnly", "NOT_RECORDED", "RECORD_FILE", "ScalarForkStore", "TRUTH_FIELDS", "collect", "decide",
           "draw", "fork_audit", "fork_audit_dir", "fork_planner", "fork_store", "held", "is_scalar", "pending", "sample",
           "scalar_fork_rows",
           "scalar_fork_summary", "scalar_payload", "score_groups", "seal", "settings", "signature", "strata_of", "summary",
           "unsolved", "validate_trajectory", "verify"]
