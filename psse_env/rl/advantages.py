"""Group-relative advantages over the K sampled episodes of one root.

GRPO: the advantage of an episode is its reward minus the group mean, divided
by the group standard deviation when ``scale`` is ``"group"``.  RLOO: the
baseline is the mean of the *other* episodes of the group (leave one out),
which is unbiased for the policy gradient.  Either way a group whose episodes
all scored the same carries no signal and is dropped before training, which
is also the measurement that says whether a draw is hard enough for RL to
learn from (plan section 6, step 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

ADVANTAGE_METHODS = ("grpo", "rloo")
SCALE_MODES = ("group", "none")


@dataclass(frozen=True)
class GroupAdvantages:
    root: str
    rewards: tuple[float, ...]
    advantages: tuple[float, ...]
    mean: float
    std: float
    informative: bool


def _stage_ends(stages: Sequence[int], count: int) -> list[int]:
    """For every sample, the number of samples in its own stage and the stages before it."""
    sizes = [int(size) for size in stages]
    if any(size <= 0 for size in sizes) or sum(sizes) != count:
        raise ValueError(f"stages must be positive sizes that add up to the group's {count} rewards, got {list(stages)}")
    ends: list[int] = []
    total = 0
    for size in sizes:
        total += size
        ends.extend([total] * size)
    return ends


def group_advantages(
    rewards: Sequence[float],
    *,
    method: str = "grpo",
    scale: str = "group",
    epsilon: float = 1e-6,
    root: str = "",
    stages: Sequence[int] | None = None,
    min_spread: float = 0.0,
) -> GroupAdvantages:
    """The advantages of one group (the module docstring).

    ``stages`` (2026-12-25) is for a group whose size was decided as it was sampled
    (:mod:`psse_env.rl.allocation`): the sizes of its stages, in sample order.  The baseline of a sample is then
    taken over its own stage and the stages before it only.  Whether a later stage exists was decided by looking
    at the earlier samples, so a baseline that reads the later ones depends on the sample it is subtracted from,
    and the gradient estimate is no longer unbiased; one that stops at the sample's own stage is independent of
    the sample (leave one out) or scales its gradient by a known factor (the group mean), whatever the rule that
    decided the stages.  The price: a sample is not compared with the samples drawn after its stage, and the
    advantages of the group no longer add up to zero.  ``None`` is one stage, the group as it always was.

    ``min_spread`` marks a group whose rewards differ by less than it as uninformative: its advantages are zero
    and the row builder treats it as a group that scored the same (preservation rows only).
    """
    if method not in ADVANTAGE_METHODS:
        raise ValueError(f"method must be one of {ADVANTAGE_METHODS}, got {method!r}")
    if scale not in SCALE_MODES:
        raise ValueError(f"scale must be one of {SCALE_MODES}, got {scale!r}")
    values = [float(value) for value in rewards]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("rewards must be finite")
    count = len(values)
    if count == 0:
        raise ValueError("a group needs at least one reward")
    if not math.isfinite(float(min_spread)) or float(min_spread) < 0.0:
        raise ValueError("min_spread must be finite and nonnegative")
    ends = _stage_ends(stages, count) if stages is not None else [count] * count
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    std = math.sqrt(variance)
    informative = count >= 2 and std > epsilon and (max(values) - min(values)) >= float(min_spread)
    if not informative:
        return GroupAdvantages(root=root, rewards=tuple(values), advantages=tuple(0.0 for _ in values),
                               mean=mean, std=std, informative=False)
    centered: list[float] = []
    for index, value in enumerate(values):
        end = ends[index]
        seen = sum(values[:end])
        if method == "grpo":
            centered.append(value - seen / end)
        elif end < 2:
            raise ValueError("a leave-one-out baseline needs a first stage of at least two samples")
        else:
            centered.append(value - (seen - value) / (end - 1))
    if scale == "group":
        centered = [value / (std + epsilon) for value in centered]
    return GroupAdvantages(root=root, rewards=tuple(values), advantages=tuple(centered),
                           mean=mean, std=std, informative=True)


def summarize_groups(groups: Mapping[str, GroupAdvantages]) -> dict[str, float | int]:
    """How much signal the sampled batch carries, for the iteration record."""
    total = len(groups)
    informative = sum(1 for group in groups.values() if group.informative)
    means = [group.mean for group in groups.values()]
    return {
        "groups": total,
        "informative_groups": informative,
        "informative_fraction": (informative / total) if total else 0.0,
        "mean_reward": (sum(means) / total) if total else 0.0,
        "min_group_mean": min(means) if means else 0.0,
        "max_group_mean": max(means) if means else 0.0,
    }


__all__ = ["ADVANTAGE_METHODS", "SCALE_MODES", "GroupAdvantages", "group_advantages", "summarize_groups"]
