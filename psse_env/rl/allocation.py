"""Adaptive rollout allocation: a screen of every drawn case, then more samples only where they can teach.

GRPO with a fixed group size spends the same K samples on a case the policy solves every time, on one it never
solves and on one it solves sometimes.  Only the last kind gives an update something to learn from: the advantage
of a sample is its return less its group's baseline, and a group whose samples all returned the same has none.
Read 2026-12-25 from stored rounds of 256 episodes (32 cases x 8): 11 to 16 groups of 32 held a solved and an
unsolved sample on the first contract, 16 to 19 on the second, and those groups carried 78 to 95 percent of the
round's absolute advantage.

The rule here (``stop and top up``) is per case and reads the case's own samples only:

1. **Screen.**  ``initial_samples`` episodes of every drawn case.
2. **Stop** a case whose screen is solved in every sample (``solved_samples``, by default the screen itself).
3. **Top up** a case whose screen holds a solved and an unsolved sample to ``mixed_samples``.
4. **Top up** a case whose screen holds no solved sample along the ladder ``unsolved_samples``: to the first rung,
   and to the next one only while still no sample is solved.  ``stuck_distinct`` ends the ladder early for a
   case whose samples so far are (nearly) one and the same episode: more sampling at the same temperature would
   draw it again, so such a case is named in the report instead (a case for a forced branch, not for sampling).

A decision is taken at a stage boundary and reads the samples before it, in sample order.  Sample ``i`` of a case
has the seed a fixed-size rollout gives it, so the first ``initial_samples`` episodes of a case are the ones a
fixed-size run with the same seed and adapter draws.

What the rule may read: a sample's scalar return and the tokens the policy sampled.  It never reads a truth flag,
a class label or a reference action.  ``solved_return`` is a line on the return, the one the scalar arms already
draw at 0.55 (a repaired and declared episode returns above it, every other one below).

**What the adaptive size does to the gradient** (the reason for ``stages``).  How many samples a case gets depends
on what its first samples returned.  Write ``g`` for the case's policy gradient and ``N`` for its number of
samples.  With a baseline that is independent of the sample it is subtracted from, every sample's term has
expectation ``g`` given the stages before it, and whether a stage exists is settled by the stages before it, so
the case's summed term has expectation ``E[N] g`` (Wald's identity): the direction is exact and the case's weight
is its expected number of samples.  That weight is the allocation's purpose: more of an update goes to the cases
the policy does not solve reliably, by at most the ratio of the largest group to the screen.  The baseline that
satisfies the condition takes a sample's own stage and the stages before it (``baseline: staged``,
:func:`psse_env.rl.advantages.group_advantages` with ``stages``).  The whole group's mean (``baseline: group``,
plain GRPO) reads samples whose existence the sample itself helped decide, so its estimate is no longer exact.
How far off, enumerated exactly for a policy with two outcomes (``test_allocation``): the staged leave-one-out
estimate equals ``E[N] g`` at every solve rate; the whole group's leave-one-out estimate lies between 0.96 and
1.02 of it for the rules 4 to 8, 4 to 8 to 16 and 4 to 16.  That is small beside the sampling noise but it is not
zero, and it is in the direction of the gradient either way.  ``group`` keeps the advantages of a group adding
up to zero, so what its samples share cancels inside an optimizer step; ``staged`` gives that up, and it does
not compare a sample with the samples drawn after its stage (a screen without a solved sample then has no
advantage of its own, and the contrast sits on the later stage's samples).

**What it does to the round's statistics.**  A mean over all samples of a round counts a hard case more often than
an easy one.  The screen is the unweighted part: every case has exactly ``initial_samples`` screen samples drawn
before any decision, so ``screen`` means in :func:`summarize` estimate the policy's return and solve rate on the
drawn cases, and the all-sample means are reported beside them, labelled.

``update_min_spread`` is the update's half of the rule: a group whose returns differ by less than it gives no
policy row (its advantages are set to zero and the row builder keeps it for the KL term as it keeps a group that
scored the same).  What is dropped is bounded: every advantage of such a group is smaller than the spread.  It is
mostly the cost of an action or two among samples that all solved the case, so with a threshold above the cost
terms the update no longer optimizes the number of actions inside such groups.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping, Sequence

ALLOCATION_CONTRACT = "rl_rollout_allocation_v1"
ALL_SOLVED = "all_solved"
MIXED = "mixed"
NONE_SOLVED = "none_solved"
PENDING = "pending"
GROUP_CLASSES = (ALL_SOLVED, MIXED, NONE_SOLVED)
BASELINES = ("group", "staged")

#: Why a group stops where it does.
STOP_SCREEN_SOLVED = "the screen is solved in every sample"
STOP_MIXED = "the screen holds a solved and an unsolved sample"
STOP_FIRST_SOLVED = "a solved sample appeared"
STOP_STUCK = "the samples repeat one another"
STOP_LADDER = "the ladder ended"


def _integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"allocation.{name} must be an integer of at least {minimum}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class AllocationSettings:
    """The ``allocation`` block of a config (the module docstring)."""

    #: Cases an iteration screens.  With ``strata`` it may be left out: the strata's counts then give it.
    cases_per_iteration: int | None = None
    initial_samples: int = 4
    #: A sample whose return is at least this counts as solved.
    solved_return: float = 0.55
    #: Total samples of a case whose screen is mixed.
    mixed_samples: int = 8
    #: Totals a case without a solved sample is taken to, one rung at a time while none is solved; empty: no top-up.
    unsolved_samples: tuple[int, ...] = (8,)
    #: Total samples of a case whose screen is solved in every sample (``None``: the screen).
    solved_samples: int | None = None
    #: End the ladder for a case whose samples so far show at most this many different episodes (0: never).
    stuck_distinct: int = 0
    #: A group whose returns differ by less than this gives no policy row.
    update_min_spread: float = 0.2
    #: ``group``: the baseline of plain GRPO; ``staged``: a sample's own stage and the stages before it.
    baseline: str = "group"
    #: The draw by stratum: ``{"key": <stratum key>, "per_stratum": n}`` or ``{"key": ..., "counts": {name: n}}``
    #: (:mod:`psse_env.rl.sampling`).  Empty: slices of one seeded permutation.  The labels come from the suite's
    #: audit part and shape the draw only; no record the update reads holds them.
    strata: Mapping[str, Any] = field(default_factory=dict)
    #: Fork only the cases whose sampled group holds no solved sample (needs ``forks.enabled``): the cases
    #: sampling gave no contrast for.
    fork_unsolved: bool = False
    #: Of the calls the fork code plans at a state, force only the looks (``inspect``): the look the policy
    #: writes itself and, under ``minimal_env_v2``, the looks at the two auxiliary views (needs ``forks.enabled``).
    #: A look changes nothing in the operator's model, so such a fork tests what the policy does with evidence
    #: it did not ask for, at a fraction of the branches.
    fork_looks_only: bool = False
    #: Fork only the first this many states of a case's own episode (``None``: every state; needs
    #: ``forks.enabled``).  It bounds what a case's forks cost by a count the run fixes beforehand, and it reads
    #: nothing of the case.  It is a smoke's setting: a repair can lie at any state, so a run leaves it out.
    fork_max_states: int | None = None

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "AllocationSettings":
        payload = dict(payload or {})
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown allocation fields: {unknown}")
        if "unsolved_samples" in payload:
            ladder = payload["unsolved_samples"]
            if not isinstance(ladder, (list, tuple)):
                raise ValueError("allocation.unsolved_samples must be a list of totals")
            payload["unsolved_samples"] = tuple(ladder)
        if "strata" in payload:
            if not isinstance(payload["strata"], Mapping):
                raise ValueError("allocation.strata must be an object")
            payload["strata"] = dict(payload["strata"])
        settings = cls(**payload)
        settings.validate()
        return settings

    def validate(self) -> None:
        first = _integer(self.initial_samples, "initial_samples", minimum=2)
        _integer(self.mixed_samples, "mixed_samples", minimum=first)
        if self.solved_samples is not None:
            _integer(self.solved_samples, "solved_samples", minimum=first)
        previous = first
        for rung in self.unsolved_samples:
            previous = _integer(rung, "unsolved_samples", minimum=previous + 1)
        _integer(self.stuck_distinct, "stuck_distinct", minimum=0)
        for name in ("solved_return", "update_min_spread"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"allocation.{name} must be a finite number")
        if float(self.update_min_spread) < 0.0:
            raise ValueError("allocation.update_min_spread must be nonnegative")
        if self.baseline not in BASELINES:
            raise ValueError(f"allocation.baseline must be one of {BASELINES}, got {self.baseline!r}")
        for name in ("fork_unsolved", "fork_looks_only"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"allocation.{name} must be true or false")
        if self.fork_max_states is not None:
            _integer(self.fork_max_states, "fork_max_states", minimum=1)
        strata = dict(self.strata)
        unknown = sorted(set(strata) - {"key", "per_stratum", "counts"})
        if unknown:
            raise ValueError(f"unknown allocation.strata fields: {unknown}")
        if strata:
            if not isinstance(strata.get("key"), str) or not strata["key"]:
                raise ValueError("allocation.strata needs a key: the stratum label the draw is made by")
            if ("per_stratum" in strata) == ("counts" in strata):
                raise ValueError("allocation.strata takes per_stratum (the same count for every stratum) or counts, one of them")
            if "per_stratum" in strata:
                _integer(strata["per_stratum"], "strata.per_stratum", minimum=1)
            else:
                counts = strata["counts"]
                if not isinstance(counts, Mapping) or not counts:
                    raise ValueError("allocation.strata.counts must map stratum names to case counts")
                for name, value in counts.items():
                    _integer(value, f"strata.counts[{name!r}]", minimum=0)
                if self.cases_per_iteration is not None and sum(int(v) for v in counts.values()) != int(self.cases_per_iteration):
                    raise ValueError("allocation.strata.counts do not add up to cases_per_iteration")
        if self.cases_per_iteration is None:
            if not strata:
                raise ValueError("allocation needs cases_per_iteration, or strata whose counts give it")
        else:
            _integer(self.cases_per_iteration, "cases_per_iteration", minimum=1)

    @property
    def largest_group(self) -> int:
        """The most samples the rule can give one case."""
        return max([int(self.initial_samples), int(self.mixed_samples), int(self.solved_samples or 0),
                    *[int(rung) for rung in self.unsolved_samples]])

    def as_dict(self) -> dict[str, Any]:
        found = {name: (list(value) if isinstance(value, tuple) else dict(value) if isinstance(value, Mapping) else value)
                 for name, value in ((name, getattr(self, name)) for name in self.__dataclass_fields__)}
        # Left out when unset: a round's record written before the setting existed is then still this rule's.
        if found["fork_max_states"] is None:
            del found["fork_max_states"]
        return found


@dataclass(frozen=True)
class Decision:
    """What the rule says of a group, given the samples in hand."""

    #: Samples the group should hold.  More than it holds: that many are owed; equal: the group is complete.
    target: int
    #: Sizes of the stages decided so far, in sample order; they add up to ``target``.
    stages: tuple[int, ...]
    #: What the screen showed (``pending`` until the screen is complete).
    screen: str
    #: Why no stage follows the last one (``None`` while samples are owed).
    stopped_by: str | None

    def complete(self, held: int) -> bool:
        return int(held) == self.target and self.stopped_by is not None


def solved_flags(settings: AllocationSettings, rewards: Sequence[float]) -> list[bool]:
    return [float(value) >= float(settings.solved_return) for value in rewards]


def group_class(settings: AllocationSettings, rewards: Sequence[float]) -> str:
    """Whether every sample, some or none of ``rewards`` is solved."""
    flags = solved_flags(settings, rewards)
    if not flags:
        raise ValueError("a group needs at least one reward")
    if all(flags):
        return ALL_SOLVED
    return MIXED if any(flags) else NONE_SOLVED


def decide(settings: AllocationSettings, rewards: Sequence[float],
           signatures: Sequence[Hashable] | None = None) -> Decision:
    """The rule on the samples a group holds, in sample order (the module docstring).

    ``signatures`` are one hashable value per sample that is equal for two samples exactly when the policy
    sampled the same episode (its completion tokens); they are read only when ``stuck_distinct`` is set.

    The decision at a boundary reads the samples before the boundary only, so the same call on a longer prefix
    of the same group never takes back a stage it decided on a shorter one.
    """
    values = [float(value) for value in rewards]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("rewards must be finite")
    held = len(values)
    first = int(settings.initial_samples)
    if held < first:
        return Decision(target=first, stages=(first,), screen=PENDING, stopped_by=None)
    flags = solved_flags(settings, values)
    solved = sum(flags[:first])

    def staged(total: int) -> tuple[int, ...]:
        return (first,) if total <= first else (first, total - first)

    if solved == first:
        total = max(first, int(settings.solved_samples or first))
        return Decision(target=total, stages=staged(total), screen=ALL_SOLVED, stopped_by=STOP_SCREEN_SOLVED)
    if solved > 0:
        total = max(first, int(settings.mixed_samples))
        return Decision(target=total, stages=staged(total), screen=MIXED, stopped_by=STOP_MIXED)
    stages = [first]
    total = first
    for rung in settings.unsolved_samples:
        # The decision to go on to ``rung`` is taken with ``total`` samples in hand.
        if any(flags[:total]):
            return Decision(target=total, stages=tuple(stages), screen=NONE_SOLVED, stopped_by=STOP_FIRST_SOLVED)
        if settings.stuck_distinct:
            if signatures is None or len(signatures) < total:
                raise ValueError("stuck_distinct needs the signature of every sample")
            if len(set(signatures[:total])) <= int(settings.stuck_distinct):
                return Decision(target=total, stages=tuple(stages), screen=NONE_SOLVED, stopped_by=STOP_STUCK)
        stages.append(int(rung) - total)
        total = int(rung)
        if held < total:
            return Decision(target=total, stages=tuple(stages), screen=NONE_SOLVED, stopped_by=None)
    reason = STOP_FIRST_SOLVED if any(flags[:total]) else STOP_LADDER
    return Decision(target=total, stages=tuple(stages), screen=NONE_SOLVED, stopped_by=reason)


def spread(rewards: Sequence[float]) -> float:
    values = [float(value) for value in rewards]
    return (max(values) - min(values)) if values else 0.0


def group_record(settings: AllocationSettings, rewards: Sequence[float],
                 signatures: Sequence[Hashable] | None = None) -> dict[str, Any]:
    """One complete group as the allocation record keeps it; raises when the group is not what the rule gives."""
    decision = decide(settings, rewards, signatures)
    if not decision.complete(len(rewards)):
        raise ValueError(f"the group holds {len(rewards)} samples and the rule gives {decision.target}"
                         + ("" if decision.stopped_by else " (samples are owed)"))
    flags = solved_flags(settings, rewards)
    record: dict[str, Any] = {
        "samples": len(rewards),
        "stages": list(decision.stages),
        "screen": decision.screen,
        "screen_solved": sum(flags[: int(settings.initial_samples)]),
        "class": group_class(settings, rewards),
        "solved": sum(flags),
        "stopped_by": decision.stopped_by,
        "spread": spread(rewards),
        "policy_rows": spread(rewards) >= float(settings.update_min_spread) and spread(rewards) > 0.0,
    }
    if signatures is not None:
        record["distinct"] = len(set(signatures[: len(rewards)]))
    return record


def summarize(settings: AllocationSettings, groups: Mapping[str, Mapping[str, Any]],
              rewards: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """What a round's allocation was: the groups by class, where the episodes went, and the round's means.

    ``groups`` are :func:`group_record` records by root and ``rewards`` the returns behind them.  The ``screen``
    figures are over the screen samples only, the same number for every case and drawn before any decision: they
    estimate the policy on the drawn cases.  The ``all_samples`` figures count a case as often as it was sampled.
    """
    first = int(settings.initial_samples)
    by_screen = Counter(record["screen"] for record in groups.values())
    by_class = Counter(record["class"] for record in groups.values())
    sizes = Counter(int(record["samples"]) for record in groups.values())
    stopped = Counter(str(record["stopped_by"]) for record in groups.values())
    episodes = sum(int(record["samples"]) for record in groups.values())
    screen_rewards = [float(value) for root in groups for value in list(rewards[root])[:first]]
    all_rewards = [float(value) for root in groups for value in rewards[root]]
    policy = [root for root, record in groups.items() if record["policy_rows"]]
    count = len(groups)

    def mean(values: Sequence[float]) -> float | None:
        return (math.fsum(values) / len(values)) if values else None

    def rate(values: Sequence[float]) -> float | None:
        return (sum(solved_flags(settings, values)) / len(values)) if values else None

    return {
        "contract": ALLOCATION_CONTRACT,
        "groups": count,
        "episodes": episodes,
        "episodes_in_the_screen": first * count,
        "episodes_topped_up": episodes - first * count,
        "episodes_of_a_fixed_round": {str(size): size * count for size in sorted({first, int(settings.mixed_samples),
                                                                                  settings.largest_group})},
        "groups_by_size": {str(size): sizes[size] for size in sorted(sizes)},
        "screen": {name: by_screen.get(name, 0) for name in GROUP_CLASSES},
        "final": {name: by_class.get(name, 0) for name in GROUP_CLASSES},
        "stopped_by": dict(sorted(stopped.items())),
        # The cases the update takes policy rows from, and the episodes they hold.
        "groups_with_policy_rows": len(policy),
        "episodes_with_policy_rows": sum(int(groups[root]["samples"]) for root in policy),
        "screen_mean_return": mean(screen_rewards),
        "screen_solved_rate": rate(screen_rewards),
        "all_samples_mean_return": mean(all_rewards),
        "all_samples_solved_rate": rate(all_rewards),
        # Sampling gave these no solved episode: the cases a forced branch is for.
        "unsolved_roots": sorted(root for root, record in groups.items() if record["class"] == NONE_SOLVED),
        "stuck_roots": sorted(root for root, record in groups.items() if record["stopped_by"] == STOP_STUCK),
    }


def expected_episodes(settings: AllocationSettings, screen_shares: Mapping[str, float], *,
                      second_rung_share: float = 1.0) -> float:
    """Expected episodes a case costs, from the share of screens of each class (a planning aid, not a rule).

    ``screen_shares`` gives the shares of ``all_solved``, ``mixed`` and ``none_solved`` screens;
    ``second_rung_share`` the share of the none-solved cases that are still unsolved at each further rung.
    The screen's width for a budget of episodes is the budget over this number.
    """
    shares = {name: float(screen_shares.get(name, 0.0)) for name in GROUP_CLASSES}
    total = sum(shares.values())
    if not total > 0.0:
        raise ValueError("screen_shares must hold a positive share")
    first = int(settings.initial_samples)
    solved = max(first, int(settings.solved_samples or first))
    mixed = max(first, int(settings.mixed_samples))
    unsolved = float(first)
    reach = 1.0
    previous = first
    for position, rung in enumerate(settings.unsolved_samples):
        if position:
            reach *= float(second_rung_share)
        unsolved += reach * (int(rung) - previous)
        previous = int(rung)
    return (shares[ALL_SOLVED] * solved + shares[MIXED] * mixed + shares[NONE_SOLVED] * unsolved) / total


__all__ = [
    "ALLOCATION_CONTRACT", "ALL_SOLVED", "AllocationSettings", "BASELINES", "Decision", "GROUP_CLASSES", "MIXED",
    "NONE_SOLVED", "PENDING", "STOP_FIRST_SOLVED", "STOP_LADDER", "STOP_MIXED", "STOP_SCREEN_SOLVED", "STOP_STUCK",
    "decide", "expected_episodes", "group_class", "group_record", "solved_flags", "spread", "summarize",
]
