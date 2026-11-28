"""Training rows from recorded steps: the prompt the policy decoded from, the tokens it sampled.

A row is exact on-policy data: the prompt is re-rendered from the stored
model observation with the same renderer the policy used, checked against
the recorded prompt length (and, when the record carries one, the digest of
the prompt token ids), and the completion is the recorded token list.  No
target is re-rendered from the parsed action, so the trained tokens are the
sampled ones.  Rows carry their trajectory's advantage.  When the policy
recorded the probability of each token it sampled, the row also carries
those as log-probabilities, the reference the update checks itself against
(and clips against, when asked).

Three kinds of rows (:class:`RowSettings`, 2026-10-17; lifecycle rows 2026-11-07):

- **policy rows** come from informative groups (samples that scored
  differently) and carry the group advantage;
- **preservation rows** come from groups whose samples all scored the same.
  They carry a zero advantage, so they add nothing to the policy gradient,
  and exist so the KL penalty to the starting adapter also covers the states
  the policy already handles the same way every time.  Without them a KL
  anchor sees only the contexts of the informative groups (the external
  review of 2026-10-17, item 2.3);
- **lifecycle rows** (``lifecycle_credit`` > 0): the step of every labelled
  lifecycle decision (:mod:`psse_env.rl.lifecycle`) carries a term of
  ``+credit`` when the decision agrees with the truth audit and ``-credit``
  when it does not.  Inside an informative trajectory the term rides on the
  policy row beside its group advantage; in a group whose samples all scored
  the same the decision steps alone become rows (``lifecycle_only``), with a
  zero advantage, so the decision is trained whether or not the outcome
  reached it.  The update normalizes the lifecycle term over the lifecycle
  rows of the step, one weight per decision, apart from the policy term;
- **supervised rows** (``lifecycle_form`` ``supervised``): one row per
  labelled decision whose completion is the audit's choice rendered as the
  student was trained to emit it (:mod:`psse_env.rl.targets`), on the step's
  own prompt.  The update trains its tokens with weight ``credit``, one
  weight per decision, outside the policy term, the KL term, the clip and
  the on-policy check (the completion was not sampled).  In this form the
  sampled decision rows carry no lifecycle term.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from psse_env.rl.advantages import GroupAdvantages
from psse_env.rl.lifecycle import accepted_before, decision_sign, is_rejected_candidate
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.rl.reward import LIFECYCLE_FORMS
from psse_env.rl.rollout import Trajectory

ROWS_CONTRACT = "rl_training_rows_v3"
#: ``render_target(model_observation, sampled_text, decision) -> completion token ids`` of the audit's choice; raises
#: ``ValueError`` when the choice cannot be rendered (:class:`psse_env.rl.targets.TargetRenderer`).
TargetRendererLike = Callable[[Mapping[str, Any], str, Mapping[str, Any]], Sequence[int]]
#: A recorded sampling probability below this is clamped before the log, so a
#: token whose probability the sampler's float32 softmax rounded to zero still
#: gives a finite reference log-probability.
MIN_SAMPLING_PROBABILITY = 1e-12
PRESERVATION_MODES = ("none", "one", "all")
PRESERVATION_MULTIPLICITIES = ("sampled", "group")

PromptRenderer = Callable[[Mapping[str, Any]], str]
PromptTokenizer = Callable[[str], tuple[list[int], int]]


@dataclass(frozen=True)
class RowSettings:
    """What :func:`build_rows` admits; the defaults keep the pre-2026-10-17 behaviour."""

    #: Skip an informative group when any of its trajectories is unpaired,
    #: instead of training on the paired ones with advantages computed over
    #: all of them.
    require_complete_groups: bool = False
    #: Refuse rows whose prompt would be truncated again on the update side
    #: (the trained context would differ from the sampled one).
    reject_truncated_prompts: bool = False
    #: Refuse rows whose record carries no prompt digest or whose re-rendered
    #: prompt has a different one.
    require_prompt_digest: bool = False
    #: Refuse rows without recorded sampling probabilities (a clipped update
    #: needs the behaviour log-probabilities of every row).
    require_sampling_records: bool = False
    #: ``none``: no preservation rows; ``one``: the first paired trajectory of
    #: each uninformative group; ``all``: every paired trajectory of them.
    preservation: str = "none"
    #: Multiplicity assigned to preservation rows under ``preservation == 'one'``:
    #: ``sampled`` keeps ``1`` (the single evaluated trajectory); ``group`` sets
    #: ``multiplicity = len(paired)`` so one forward/backward pass carries the
    #: full group's KL retention weight.
    preservation_multiplicity: str = "sampled"
    #: At most this many uninformative groups contribute preservation rows
    #: (a seeded draw); ``None`` is all of them.
    preservation_max_groups: int | None = None
    #: Collapse identical ``(input_ids, completion_tokens)`` policy steps shared
    #: across the trajectories of one group into a single row carrying the sum
    #: of their advantages and their sample multiplicity for the KL term.  What
    #: every trajectory of a group shares then has an exact zero advantage
    #: before per-row gradient bounds or PPO ratio clipping are applied, and
    #: runs one forward/backward pass instead of K.
    merge_shared_steps: bool = False
    seed: int = 0

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "RowSettings":
        payload = dict(payload or {})
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown rows fields: {unknown}")
        settings = cls(**payload)
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.preservation not in PRESERVATION_MODES:
            raise ValueError(f"rows.preservation must be one of {PRESERVATION_MODES}, got {self.preservation!r}")
        if self.preservation_multiplicity not in PRESERVATION_MULTIPLICITIES:
            raise ValueError(
                f"rows.preservation_multiplicity must be one of {PRESERVATION_MULTIPLICITIES}, "
                f"got {self.preservation_multiplicity!r}"
            )
        if self.preservation_max_groups is not None and int(self.preservation_max_groups) < 0:
            raise ValueError("rows.preservation_max_groups must be nonnegative when set")
        if not isinstance(self.merge_shared_steps, bool):
            raise ValueError("rows.merge_shared_steps must be true or false")


@dataclass
class TrainingRow:
    root: str
    sample_index: int
    step: int
    advantage: float
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    completion_mask: list[int]
    side_inputs: dict[str, list[int]] = field(default_factory=dict)
    prompt_truncated: bool = False
    #: Natural log of each completion token's probability under the
    #: distribution the policy sampled it from, as the policy recorded it;
    #: ``None`` when the step carried no record or the record did not match
    #: the completion token for token.
    sampling_logprobs: list[float] | None = None
    #: Completion tokens of the whole trajectory this row belongs to, set by
    #: :func:`build_rows`; the ``trajectory`` loss normalization divides by
    #: it so a trajectory weighs the same whatever its length.
    trajectory_tokens: int | None = None
    #: Whether the re-rendered prompt's digest equals the recorded one;
    #: ``None`` when the record carried no digest.
    prompt_digest_matches: bool | None = None
    #: A preservation row: zero advantage, present for the KL term only.
    preservation: bool = False
    #: The lifecycle term of a labelled decision step (``+credit`` agreeing
    #: with the audit, ``-credit`` disagreeing); zero on every other row.
    lifecycle_term: float = 0.0
    #: A row built for its lifecycle term alone (a decision step of a
    #: trajectory whose group gave it no advantage): zero advantage, outside
    #: the policy normalization.
    lifecycle_only: bool = False
    #: A supervised row: the completion is the audit's choice, not a sampled
    #: one; ``lifecycle_term`` is its weight.  No sampling record, no
    #: advantage, outside the policy and KL normalizations.
    supervised: bool = False
    #: The lifecycle decision a row belongs to (:func:`decision_record`): the
    #: audit's label and where the decision sits in its episode.  Report-only
    #: (the update's decision diagnostics read it); ``None`` on every row that
    #: is not a labelled decision.
    decision: dict[str, Any] | None = None
    #: A decision row whose term is the fork-local advantage from learner
    #: continuations (:mod:`psse_env.rl.decision_credit`), not the audit's
    #: membership label.  The term rides in ``lifecycle_term``.
    decision_credit: bool = False
    #: How many identical sampled steps of one group were merged into this row
    #: (``RowSettings.merge_shared_steps``); ``1`` without merging.
    multiplicity: int = 1
    policy_multiplicity: int | None = None
    #: A supervised deterrence row: minimizes sequence unlikelihood ``-log(1 - p_seq)``
    #: weighted by ``lifecycle_term > 0`` instead of positive log-likelihood.
    deterrence: bool = False

    @property
    def policy_row(self) -> bool:
        """Whether the row carries a group advantage and counts toward the policy normalization."""
        return not self.preservation and not self.lifecycle_only and not self.supervised

    @property
    def effective_policy_multiplicity(self) -> int:
        """How many policy rows' token/row weight this row represents in the policy denominator."""
        if self.policy_multiplicity is not None:
            return int(self.policy_multiplicity)
        return int(self.multiplicity) if self.policy_row else 0

    @property
    def completion_tokens(self) -> int:
        return int(sum(self.completion_mask))

    @property
    def trajectory_key(self) -> tuple[str, int]:
        return (self.root, int(self.sample_index))

    def model_record(self) -> dict[str, list[int]]:
        record = {
            "input_ids": list(self.input_ids),
            "attention_mask": list(self.attention_mask),
            "labels": list(self.labels),
            "completion_mask": list(self.completion_mask),
        }
        record.update({key: list(value) for key, value in self.side_inputs.items()})
        return record


def _merge_group_policy_rows(rows: Sequence[TrainingRow]) -> tuple[list[TrainingRow], int, int]:
    """Merge identical ``(completion_tokens, input_ids)`` plain policy steps within one group.

    Returns ``(merged_rows, saved_row_count, saved_completion_tokens)``.  Rows carrying a
    lifecycle or decision-credit term are kept untouched in their position; plain policy
    rows that share exact prompt and completion token ids sum their advantages (zeroed
    within floating-point roundoff when every sample of the group took the step) and
    record how many samples contributed via ``multiplicity`` / ``policy_multiplicity``.
    """
    clusters: dict[tuple[int, tuple[int, ...]], list[TrainingRow]] = {}
    ordered: list[TrainingRow | tuple[int, tuple[int, ...]]] = []
    for row in rows:
        if not row.policy_row or row.lifecycle_term != 0.0 or row.decision_credit or row.decision is not None:
            ordered.append(row)
            continue
        key = (int(row.completion_tokens), tuple(row.input_ids))
        if key not in clusters:
            clusters[key] = [row]
            ordered.append(key)
        else:
            clusters[key].append(row)
    merged: list[TrainingRow] = []
    saved_rows = 0
    saved_tokens = 0
    for item in ordered:
        if isinstance(item, TrainingRow):
            merged.append(item)
            continue
        cluster = clusters[item]
        first = cluster[0]
        if len(cluster) == 1:
            merged.append(first)
            continue
        net_advantage = sum(float(member.advantage) for member in cluster)
        if abs(net_advantage) <= 1e-12:
            net_advantage = 0.0
        total_multiplicity = sum(int(member.multiplicity) for member in cluster)
        total_policy = sum(int(member.effective_policy_multiplicity) for member in cluster)
        first.advantage = net_advantage
        first.multiplicity = total_multiplicity
        first.policy_multiplicity = total_policy
        merged.append(first)
        extra = len(cluster) - 1
        saved_rows += extra
        saved_tokens += extra * int(first.completion_tokens)
    return merged, saved_rows, saved_tokens


def sampling_logprobs_for(
    completion_ids: Sequence[int], probabilities: Sequence[float] | None
) -> list[float] | None:
    """The recorded sampling probabilities as log-probabilities, or ``None`` when they do not pair with the completion."""

    if probabilities is None:
        return None
    values = [float(value) for value in probabilities]
    if len(values) != len(completion_ids) or not values:
        return None
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 + 1e-6 for value in values):
        return None
    return [math.log(min(1.0, max(value, MIN_SAMPLING_PROBABILITY))) for value in values]


def build_step_row(
    *,
    root: str,
    sample_index: int,
    step: int,
    advantage: float,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    max_length: int,
    required_side_inputs: Sequence[str] = (),
    sampling_probabilities: Sequence[float] | None = None,
    prompt_digest: str | None = None,
    preservation: bool = False,
    lifecycle_term: float = 0.0,
    lifecycle_only: bool = False,
    supervised: bool = False,
    decision: Mapping[str, Any] | None = None,
    decision_credit: bool = False,
    deterrence: bool = False,
) -> TrainingRow:
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if lifecycle_only and not lifecycle_term:
        raise ValueError("a lifecycle-only row needs a nonzero lifecycle term")
    if preservation and (lifecycle_term or lifecycle_only or supervised):
        raise ValueError("a preservation row carries no lifecycle term")
    if deterrence and not supervised:
        raise ValueError("a deterrence row must be a supervised row with a positive lifecycle_term weight")
    if supervised and (lifecycle_only or float(advantage) != 0.0 or not lifecycle_term or float(lifecycle_term) < 0.0
                       or sampling_probabilities is not None):
        raise ValueError("a supervised row has a positive lifecycle term, no advantage and no sampling record")
    if decision_credit and (supervised or preservation or float(advantage) != 0.0):
        raise ValueError("a decision-credit row is a sampled decision row whose only term is the fork-local advantage")
    prompt = [int(value) for value in prompt_ids]
    completion = [int(value) for value in completion_ids]
    if not completion:
        raise ValueError("a training row needs at least one completion token")
    if len(completion) >= max_length:
        raise ValueError(f"completion of {len(completion)} tokens does not fit max_length={max_length}")
    full = prompt + completion
    slice_start = max(0, len(full) - int(max_length))
    used = full[slice_start:]
    prompt_kept = len(prompt) - slice_start
    completion_mask = [0] * prompt_kept + [1] * len(completion)
    labels = [token if keep else -100 for token, keep in zip(used, completion_mask)]
    side_inputs = {name: [0] * len(used) for name in dict.fromkeys(required_side_inputs)}
    sampling_logprobs = sampling_logprobs_for(completion, sampling_probabilities)
    return TrainingRow(
        root=root,
        sample_index=sample_index,
        step=step,
        advantage=float(advantage),
        input_ids=used,
        attention_mask=[1] * len(used),
        labels=labels,
        completion_mask=completion_mask,
        side_inputs=side_inputs,
        prompt_truncated=slice_start > 0,
        sampling_logprobs=sampling_logprobs,
        prompt_digest_matches=(prompt_token_digest(prompt) == prompt_digest) if prompt_digest else None,
        preservation=bool(preservation),
        lifecycle_term=float(lifecycle_term),
        lifecycle_only=bool(lifecycle_only),
        supervised=bool(supervised),
        decision=dict(decision) if isinstance(decision, Mapping) else None,
        decision_credit=bool(decision_credit),
        deterrence=bool(deterrence),
    )


def decision_record(trajectory: Trajectory, index: int) -> dict[str, Any]:
    """What a row keeps of the lifecycle decision it belongs to: the audit's label and where the decision sits.

    ``ordinal`` counts the episode's decisions on accepted candidates from
    zero, so ``ordinal == 0`` is the first accepted candidate, and
    ``earlier_declines`` how many of the earlier ones the policy declined.
    ``candidate`` is ``rejected`` for a decision on a candidate the
    acceptance check did not accept (a choice only where the commit rule is
    lifted); such a decision moves neither count.
    Read by the update's decision diagnostics and the reports only.
    """

    decision = trajectory.lifecycle[index]
    return {
        "tool": decision.get("tool"),
        "label": decision.get("label"),
        "agrees": decision.get("agrees"),
        "target_is_true": decision.get("target_is_true"),
        "verdict": decision.get("verdict"),
        "correction_tool": decision.get("correction_tool"),
        "position": decision.get("position"),
        "ordinal": accepted_before(trajectory.lifecycle, index),
        "earlier_declines": sum(1 for earlier in trajectory.lifecycle[:index] if earlier.get("declined")),
        "candidate": "rejected" if is_rejected_candidate(decision) else "accepted",
    }


def paired_decisions(trajectory: Trajectory) -> list[tuple[int, int, dict[str, Any]]]:
    """``(index, position, decision)`` of every labelled decision that pairs with a step of the trajectory."""

    paired: list[tuple[int, int, dict[str, Any]]] = []
    for index, decision in enumerate(trajectory.lifecycle):
        position = decision.get("position")
        if decision_sign(decision) is None or isinstance(position, bool) or not isinstance(position, int):
            continue
        if not 0 <= position < len(trajectory.steps):
            continue
        step = trajectory.steps[position]
        if step.tool and decision.get("tool") and step.tool != decision.get("tool"):
            continue
        paired.append((index, position, decision))
    return paired


def decision_terms(trajectory: Trajectory, credit: float) -> dict[int, float]:
    """Step position -> signed lifecycle term of every labelled decision of a trajectory (empty when ``credit`` is zero).

    A decision whose recorded tool differs from the step's tool at its
    position does not pair with the trajectory and is left unscored.
    """

    terms: dict[int, float] = {}
    if credit <= 0.0:
        return terms
    for decision in trajectory.lifecycle:
        sign = decision_sign(decision)
        position = decision.get("position")
        if sign is None or isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(trajectory.steps):
            continue
        step = trajectory.steps[position]
        if step.tool and decision.get("tool") and step.tool != decision.get("tool"):
            continue
        terms[position] = credit * sign
    return terms


def build_rows(
    groups: Sequence[tuple[Sequence[Trajectory], GroupAdvantages]],
    *,
    render_prompt: PromptRenderer,
    prompt_token_ids: PromptTokenizer,
    max_length: int,
    required_side_inputs: Sequence[str] = (),
    include_invalid_steps: bool = True,
    settings: RowSettings | None = None,
    lifecycle_credit: float = 0.0,
    lifecycle_form: str = "sampled",
    render_target: TargetRendererLike | None = None,
    decision_values: Mapping[tuple[str, int, int], Mapping[str, Any]] | None = None,
    decision_credit_weight: float = 1.0,
) -> tuple[list[TrainingRow], dict[str, Any]]:
    """Rows for every step of every informative, correctly paired trajectory, plus the preservation rows ``settings``
    ask for and, with ``lifecycle_credit``, the lifecycle rows of every labelled decision in the form asked for (the
    module docstring): ``sampled`` puts the term on the sampled decision rows, ``supervised`` adds a row per decision
    with the audit's choice rendered by ``render_target``.

    With ``lifecycle_credit`` zero the rows are exactly those of the
    pre-2026-11-07 builder, preservation draw included.

    ``decision_values`` (:mod:`psse_env.rl.decision_credit`; workplan of
    2026-11-10, stage 4) maps ``(root, sample_index, position)`` of a sampled
    decision to its fork-local advantage from learner continuations.  Such a
    covered decision is credited by what its choice led to, not by whether
    its target belongs to the injected faults: its sampled row carries
    ``decision_credit_weight`` times the local advantage as its only term
    (no episode advantage), and no supervised row is built for it.  Every
    other row is built as without the values.  The credited row is the
    sampled one, with its own sampling record; a forced alternative is never
    a row.
    """

    settings = settings or RowSettings()
    settings.validate()
    credit = float(lifecycle_credit)
    if not math.isfinite(credit) or credit < 0.0:
        raise ValueError("lifecycle_credit must be finite and nonnegative")
    if lifecycle_form not in LIFECYCLE_FORMS:
        raise ValueError(f"lifecycle_form must be one of {LIFECYCLE_FORMS}, got {lifecycle_form!r}")
    if lifecycle_form == "supervised" and credit > 0.0 and render_target is None:
        raise ValueError("the supervised lifecycle form needs a target renderer")
    sampled_credit = credit if lifecycle_form == "sampled" else 0.0
    weight = float(decision_credit_weight)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("decision_credit_weight must be finite and nonnegative")
    values = dict(decision_values or {})
    for key, value in values.items():
        local = value.get("advantage") if isinstance(value, Mapping) else None
        if isinstance(local, bool) or not isinstance(local, (int, float)) or not math.isfinite(float(local)):
            raise ValueError(f"the decision value of {key} carries no finite local advantage")
    values_used: set[tuple[str, int, int]] = set()
    rows: list[TrainingRow] = []
    report: dict[str, Any] = {
        "contract": ROWS_CONTRACT,
        "settings": {k: getattr(settings, k) for k in RowSettings.__dataclass_fields__},
        "groups": len(groups),
        "informative_groups": 0,
        "groups_incomplete": 0,
        "trajectories": 0,
        "trajectories_unpaired": 0,
        "steps": 0,
        "rows": 0,
        "policy_rows": 0,
        "preservation_groups": 0,
        "preservation_rows": 0,
        "preservation_tokens": 0,
        "prompt_length_mismatches": 0,
        "prompt_digest_missing": 0,
        "prompt_digest_mismatches": 0,
        "empty_completions": 0,
        "invalid_steps_excluded": 0,
        "prompt_truncated_rows": 0,
        "prompt_truncated_rows_rejected": 0,
        # Steps whose prompt the policy itself cut at its input limit before decoding (the bounded mode's
        # silent cut; a complete-history policy refuses instead).  The row re-renders with the same cut.
        "prompts_cut_at_generation": 0,
        "rows_without_sampling_record_rejected": 0,
        "completion_tokens": 0,
        "rows_with_sampling_probabilities": 0,
        "lifecycle_credit": credit,
        "lifecycle_decisions_labelled": 0,
        "lifecycle_rows": 0,
        "lifecycle_rows_agreeing": 0,
        "lifecycle_rows_disagreeing": 0,
        "lifecycle_only_rows": 0,
        "lifecycle_only_trajectories": 0,
        "lifecycle_form": lifecycle_form,
        "supervised_decisions": 0,
        "supervised_rows": 0,
        "supervised_rows_agreeing": 0,
        "supervised_rows_disagreeing": 0,
        "supervised_rows_unrenderable": 0,
        "supervised_tokens": 0,
        # Of the supervised rows, those on a rejected candidate the policy kept or rolled back (the commit rule lifted).
        "supervised_rows_on_rejected_candidates": 0,
        "decision_credit_weight": weight if values else 0.0,
        "decision_values": len(values),
        "decision_credit_rows": 0,
        "decision_credit_covered_zero_advantage": 0,
        "decision_credit_rows_without_record": 0,
        "decision_values_unmatched": 0,
        "supervised_rows_replaced_by_credit": 0,
    }

    def credit_of(trajectory: Trajectory, position: int, tool: str | None) -> float | None:
        """The fork-local advantage of a covered decision step, ``None`` when the step is not covered.

        A value written for another action than the step's is refused: the
        advantage is of the action the policy sampled there.
        """
        key = (trajectory.root, int(trajectory.sample_index), int(position))
        value = values.get(key)
        if value is None:
            return None
        if value.get("tool") and tool and str(value["tool"]) != str(tool):
            raise ValueError(f"the decision value of {key} is for {value['tool']!r}, the sampled step is {tool!r}")
        values_used.add(key)
        return float(value["advantage"])

    def trajectory_rows(trajectory: Trajectory, advantage: float, *, preservation: bool, decisions_only: bool = False) -> list[TrainingRow]:
        """Rows of one trajectory: every step, or its labelled decision steps alone (``decisions_only``).

        A labelled decision step carries its lifecycle term beside the
        advantage; in a preservation trajectory such a step is a lifecycle
        row rather than a preservation row.
        """
        terms = decision_terms(trajectory, sampled_credit)
        records = {position: decision_record(trajectory, index) for index, position, _decision in paired_decisions(trajectory)}
        built: list[TrainingRow] = []
        for position, step in enumerate(trajectory.steps):
            term = terms.get(position, 0.0)
            local = credit_of(trajectory, position, step.tool) if values and position in records else None
            credited = local is not None
            if credited:
                # Credited by what the choice led to: the local advantage replaces both the
                # membership term and the step's episode advantage.
                term = weight * float(local)
                if term == 0.0:
                    report["decision_credit_covered_zero_advantage"] += 1
            if decisions_only and term == 0.0:
                continue
            report["steps"] += 1
            if not include_invalid_steps and step.execution_status != "success":
                report["invalid_steps_excluded"] += 1
                continue
            if not step.completion_token_ids:
                report["empty_completions"] += 1
                continue
            if int(step.original_prompt_tokens or 0) > int(step.prompt_tokens or 0) > 0:
                report["prompts_cut_at_generation"] += 1
            rendered = render_prompt(step.model_observation)
            prompt_ids, _original = prompt_token_ids(rendered)
            if step.prompt_tokens and len(prompt_ids) != int(step.prompt_tokens):
                report["prompt_length_mismatches"] += 1
                continue
            if settings.require_prompt_digest and not step.prompt_digest:
                report["prompt_digest_missing"] += 1
                continue
            lifecycle_only = bool(term) and (decisions_only or preservation)
            row = build_step_row(
                root=trajectory.root,
                sample_index=trajectory.sample_index,
                step=step.step,
                advantage=0.0 if (lifecycle_only or credited) else advantage,
                prompt_ids=prompt_ids,
                completion_ids=step.completion_token_ids,
                max_length=max_length,
                required_side_inputs=required_side_inputs,
                sampling_probabilities=step.token_probabilities or None,
                prompt_digest=step.prompt_digest,
                preservation=preservation and not term,
                lifecycle_term=term,
                lifecycle_only=lifecycle_only,
                decision=records.get(position),
                decision_credit=credited and bool(term),
            )
            if credited and row.sampling_logprobs is None:
                # The local advantage is of the sampled action under the behaviour policy:
                # without the record of that sampling the row is not the policy's own.
                report["decision_credit_rows_without_record"] += 1
                continue
            if row.prompt_digest_matches is False:
                report["prompt_digest_mismatches"] += 1
                if settings.require_prompt_digest:
                    continue
            if row.prompt_truncated:
                report["prompt_truncated_rows"] += 1
                if settings.reject_truncated_prompts:
                    report["prompt_truncated_rows_rejected"] += 1
                    continue
            if settings.require_sampling_records and row.sampling_logprobs is None:
                report["rows_without_sampling_record_rejected"] += 1
                continue
            built.append(row)
        total_tokens = sum(row.completion_tokens for row in built)
        for row in built:
            row.trajectory_tokens = total_tokens
            report["rows"] += 1
            report["completion_tokens"] += row.completion_tokens
            if row.sampling_logprobs is not None:
                report["rows_with_sampling_probabilities"] += 1
            if row.lifecycle_term and not row.decision_credit:
                report["lifecycle_rows"] += 1
                report["lifecycle_rows_agreeing" if row.lifecycle_term > 0.0 else "lifecycle_rows_disagreeing"] += 1
            if row.lifecycle_only:
                report["lifecycle_only_rows"] += 1
            if row.decision_credit:
                report["decision_credit_rows"] += 1
        return built

    def decision_rows(trajectory: Trajectory) -> list[TrainingRow]:
        """The lifecycle rows of a paired trajectory whose group gave it no advantage."""
        built = trajectory_rows(trajectory, 0.0, preservation=False, decisions_only=True)
        if built:
            report["trajectories"] += 1
            report["lifecycle_only_trajectories"] += 1
        return built

    def supervised_rows_of(trajectory: Trajectory) -> list[TrainingRow]:
        """One supervised row per labelled decision of a paired trajectory: the audit's choice as the completion, on
        the step's own prompt, checked like a sampled row's prompt.  A decision the continuation values cover has
        none: there the outcome credit replaces the membership label."""
        assert render_target is not None
        built: list[TrainingRow] = []
        for index, decision in enumerate(trajectory.lifecycle):
            sign = decision_sign(decision)
            position = decision.get("position")
            if sign is None or isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(trajectory.steps):
                continue
            step = trajectory.steps[position]
            if step.tool and decision.get("tool") and step.tool != decision.get("tool"):
                continue
            if (trajectory.root, int(trajectory.sample_index), int(position)) in values:
                report["supervised_rows_replaced_by_credit"] += 1
                continue
            report["supervised_decisions"] += 1
            rendered = render_prompt(step.model_observation)
            prompt_ids, _original = prompt_token_ids(rendered)
            if step.prompt_tokens and len(prompt_ids) != int(step.prompt_tokens):
                report["prompt_length_mismatches"] += 1
                continue
            if settings.require_prompt_digest and not step.prompt_digest:
                report["prompt_digest_missing"] += 1
                continue
            try:
                target_ids = [int(value) for value in render_target(step.model_observation, step.text, decision)]
            except ValueError:
                target_ids = []
            if not target_ids:
                report["supervised_rows_unrenderable"] += 1
                continue
            row = build_step_row(
                root=trajectory.root,
                sample_index=trajectory.sample_index,
                step=step.step,
                advantage=0.0,
                prompt_ids=prompt_ids,
                completion_ids=target_ids,
                max_length=max_length,
                required_side_inputs=required_side_inputs,
                prompt_digest=step.prompt_digest,
                lifecycle_term=credit,
                supervised=True,
                decision=decision_record(trajectory, index),
            )
            if row.prompt_digest_matches is False:
                report["prompt_digest_mismatches"] += 1
                if settings.require_prompt_digest:
                    continue
            if row.prompt_truncated:
                report["prompt_truncated_rows"] += 1
                if settings.reject_truncated_prompts:
                    report["prompt_truncated_rows_rejected"] += 1
                    continue
            row.trajectory_tokens = row.completion_tokens
            built.append(row)
            report["rows"] += 1
            report["completion_tokens"] += row.completion_tokens
            report["supervised_rows"] += 1
            report["supervised_tokens"] += row.completion_tokens
            report["supervised_rows_agreeing" if sign > 0.0 else "supervised_rows_disagreeing"] += 1
            report["supervised_rows_on_rejected_candidates"] += int(is_rejected_candidate(decision))
        return built

    decision_rows_wanted = sampled_credit > 0.0 or bool(values)
    supervised: list[TrainingRow] = []
    uninformative: list[Sequence[Trajectory]] = []
    for trajectories, advantages in groups:
        report["lifecycle_decisions_labelled"] += sum(trajectory.labelled_decisions for trajectory in trajectories)
        if lifecycle_form == "supervised" and credit > 0.0:
            for trajectory in trajectories:
                if trajectory.pairing_ok:
                    supervised.extend(supervised_rows_of(trajectory))
        if not advantages.informative:
            uninformative.append(trajectories)
            continue
        if len(advantages.advantages) != len(trajectories):
            raise ValueError(f"group {advantages.root} has {len(trajectories)} trajectories and {len(advantages.advantages)} advantages")
        if settings.require_complete_groups and not all(trajectory.pairing_ok for trajectory in trajectories):
            report["groups_incomplete"] += 1
            report["trajectories_unpaired"] += sum(1 for trajectory in trajectories if not trajectory.pairing_ok)
            # The group's decisions still carry their labels.
            if decision_rows_wanted:
                for trajectory in trajectories:
                    if trajectory.pairing_ok:
                        rows.extend(decision_rows(trajectory))
            continue
        report["informative_groups"] += 1
        group_built: list[TrainingRow] = []
        for trajectory, advantage in zip(trajectories, advantages.advantages):
            report["trajectories"] += 1
            if not trajectory.pairing_ok:
                report["trajectories_unpaired"] += 1
                continue
            built = trajectory_rows(trajectory, advantage, preservation=False)
            group_built.extend(built)
            report["policy_rows"] += len(built)
        if settings.merge_shared_steps and len(group_built) > 1:
            merged, saved_rows, saved_tokens = _merge_group_policy_rows(group_built)
            report["rows"] -= saved_rows
            report["policy_rows"] -= saved_rows
            report["completion_tokens"] -= saved_tokens
            report["rows_with_sampling_probabilities"] -= sum(
                1 for row in group_built if row.sampling_logprobs is not None
            ) - sum(1 for row in merged if row.sampling_logprobs is not None)
            report["shared_steps_merged"] = int(report.get("shared_steps_merged") or 0) + saved_rows
            group_built = merged
        rows.extend(group_built)

    if uninformative:
        # The preservation draw: the same seeded order over the same list of
        # groups as before 2026-11-07, so a run without the credit is unchanged.
        order = list(range(len(uninformative)))
        random.Random(f"{settings.seed}:preservation").shuffle(order)
        if settings.preservation == "none":
            kept: list[int] = []
        elif settings.preservation_max_groups is not None:
            kept = order[: int(settings.preservation_max_groups)]
        else:
            kept = order
        kept_set = set(kept)
        for index in sorted(kept):
            paired = [trajectory for trajectory in uninformative[index] if trajectory.pairing_ok]
            if not paired:
                continue
            chosen = paired[:1] if settings.preservation == "one" else paired
            built: list[TrainingRow] = []
            for trajectory in chosen:
                report["trajectories"] += 1
                built.extend(trajectory_rows(trajectory, 0.0, preservation=True))
            if built:
                if settings.preservation == "one" and settings.preservation_multiplicity == "group":
                    group_multiplicity = len(paired)
                    for row in built:
                        if row.preservation:
                            row.multiplicity = group_multiplicity
                report["preservation_groups"] += 1
                report["preservation_rows"] += sum(1 for row in built if row.preservation)
                report["preservation_tokens"] += sum(row.completion_tokens for row in built if row.preservation)
                rows.extend(built)
            if decision_rows_wanted:
                for trajectory in paired[len(chosen):]:
                    rows.extend(decision_rows(trajectory))
        if decision_rows_wanted:
            for index in range(len(uninformative)):
                if index in kept_set:
                    continue
                for trajectory in uninformative[index]:
                    if trajectory.pairing_ok:
                        rows.extend(decision_rows(trajectory))
    rows.extend(supervised)
    # A value whose decision no paired trajectory holds trained nothing; the driver's integrity check reads this.
    report["decision_values_unmatched"] = len(set(values) - values_used)
    return rows, report


__all__ = [
    "MIN_SAMPLING_PROBABILITY",
    "PRESERVATION_MODES",
    "PRESERVATION_MULTIPLICITIES",
    "ROWS_CONTRACT",
    "PromptRenderer",
    "PromptTokenizer",
    "RowSettings",
    "TargetRendererLike",
    "TrainingRow",
    "build_rows",
    "build_step_row",
    "decision_record",
    "decision_terms",
    "paired_decisions",
    "sampling_logprobs_for",
]
