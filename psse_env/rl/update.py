"""The on-policy LoRA update.

One gradient pass per rollout batch, so the importance ratio is one and the
loss is the advantage-weighted log-likelihood of the sampled completion
tokens, normalized by the number of completion tokens in the optimizer step
(the DAPO normalization TRL uses by default).  Log-probabilities are taken at
the sampling temperature, so the policy being optimized is the one that
produced the samples.  That ratio-one reading is exact for the first
optimizer step of a batch only; with ``optimizer_steps > 1`` the later steps
see parameters the earlier ones moved.  ``clip_ratio`` turns the loss into
the clipped PPO surrogate against the probabilities the policy recorded when
it sampled, which makes those later steps sound.  With or without it, every
optimizer step reports how far its log-probabilities are from the recorded
ones (:class:`OnPolicyCheck`), so a run can tell the numerical gap between
the decoding pass and the training pass from the drift its own steps add.

An optional KL penalty (``beta_kl > 0``) keeps the policy near a reference
adapter, estimated with the k3 estimator on the sampled tokens.  The
reference is the starting adapter of the run, loaded beside the trained one
as a second PEFT adapter named ``reference``; it is never the bare base
model, which would pull the student back toward the untuned Gemma.

A row with a lifecycle term (:mod:`psse_env.rl.rows`, 2026-11-07) adds the
same surrogate once more with that term in place of the advantage, averaged
over the row's tokens and normalized over the lifecycle rows of the step, so
every labelled decision weighs the same whatever the policy normalization and
however long its trajectory.  A lifecycle-only row has no policy term and
counts toward the KL normalization like a preservation row.  A supervised
row (the audit's choice as the completion) trains the plain log-likelihood of
its tokens with its term as the weight, averaged over the row and normalized
over the supervised rows of the step; it has no reference, clip or sampling
record, and stays outside every other normalization.

Rows are long prompts with short completions, so each row is its own forward
pass and the model is asked for the completion logits only
(``logits_to_keep``).  An :class:`UpdateCheckpoint` makes the update survive
preemption: the adapter and optimizer state after every optimizer step, and
the accumulated gradients every few rows inside a step, are written as
immutable files committed by one ``state.json``.

Two settings change how an update steps (2026-11-09), both off by default
so that a recorded run reads the same.  ``chunk_by='group'`` keeps every
sample of a root in one optimizer step: a group's advantages sum to zero, so
what its samples share cancels within the step, and a group dealt to two
steps hands each of them one side of that sum.  ``carry_optimizer`` has the
caller continue one optimizer across the updates of a run
(:func:`build_optimizer` with the state the last update left), so that a
weight moves by how steadily its gradient points; the first step of a new
AdamW moves every weight by the learning rate times the sign of its
gradient, whatever the gradient's size.

Three more, for the experiment series of 2026-11-10 (stage 0 of its
workplan), again off by default.  ``fresh_optimizer_steps`` is the number of
steps an update takes while its optimizer is new: two steps of a new AdamW
still move every weight the way the first step's rows point, so a run that
takes several steps per update once the moments are carried takes one in its
first.  ``step_diagnostics`` adds a report of every optimizer step that
changes nothing the step does (:class:`StepDiagnostics`): the step's gradient
split by loss term, the rows that carry it, how far the weights moved, and
what the policy gives the lifecycle choices.  Every update now also reports
how its rows were dealt (``row_accounting``: each row in exactly one step of
the one pass) and binds its checkpoint to a digest of the batch, so a
checkpoint, and the clip baseline kept in it, cannot be continued on another
batch of the same size.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from psse_env.rl.checkpoint_files import publish
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.rl.rows import TrainingRow

UPDATE_CONTRACT = "rl_on_policy_lora_update_v2"
#: ``dapo``: every completion token of the optimizer step weighs the same, so
#: a trajectory weighs as many tokens as it has (a 40-step looping sample
#: outweighs seven 6-step ones).  ``sequence``: every row (step) weighs the
#: same.  ``trajectory``: every trajectory weighs the same, whatever its
#: length; a row's tokens are divided by its trajectory's tokens and the
#: step by its number of trajectories.
LOSS_NORMALIZATIONS = ("dapo", "sequence", "trajectory")
CLIP_REFERENCES = ("sampler", "training")
#: What the first optimizer step of an update clips against (``UpdateSettings.first_step_baseline``).
FIRST_STEP_BASELINES = ("persisted", "own")
#: How the rows of an update are dealt to its optimizer steps: whole
#: ``trajectory`` (root, sample) units, or whole ``group`` units (every sample
#: of a root).  A group's advantages sum to zero only inside one step.
CHUNKINGS = ("trajectory", "group")
SUPERVISED_NORMALIZATIONS = ("rows", "groups")
REFERENCE_ADAPTER = "reference"
TRAINED_ADAPTER = "default"


@dataclass(frozen=True)
class UpdateSettings:
    learning_rate: float = 1e-5
    beta_kl: float = 0.0
    optimizer_steps: int = 1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    loss_normalization: str = "dapo"
    use_logits_to_keep: bool = True
    temperature: float = 1.0
    seed: int = 20261014
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    #: Per-row gradient bound (2026-10-15, after a pilot step whose norm was
    #: 5,255 against 37 to 58 elsewhere).  Each row's gradient is clipped to
    #: ``max_row_grad_norm`` and, once ``row_grad_norm_warmup`` rows with a
    #: nonzero gradient have been seen in the optimizer step, to
    #: ``row_grad_norm_factor`` times their median norm, so no single row
    #: can set a step's direction.  A row whose gradient is not finite is
    #: dropped.  Both unset keeps the plain accumulation.
    #:
    #: Caution (hard-draw run, 2026-10-15): most rows sample tokens of
    #: probability close to 1, so their gradients are nearly zero and the
    #: median row norm was 1e-4 against a 95th percentile of 1.5; five times
    #: the median then clipped 40% of the rows, the ones carrying the signal.
    #: The median is not a usable scale for these rows; prefer the absolute
    #: cap, set well above the largest row norm a step reports.
    max_row_grad_norm: float | None = None
    row_grad_norm_factor: float | None = None
    row_grad_norm_warmup: int = 16
    #: PPO-style clip of the importance ratio against the probabilities the
    #: policy recorded when it sampled (``None``: the plain on-policy loss,
    #: whose ratio-one assumption holds for the first optimizer step of a
    #: batch only).  A row without a sampling record keeps the plain loss.
    #: At ratio one the clipped surrogate has the same gradient as the plain
    #: loss, so the first step is unchanged by it.
    clip_ratio: float | None = None
    #: Refuse the batch when the first optimizer step's mean absolute
    #: log-ratio between the recomputed and the recorded sampling
    #: log-probabilities exceeds this (``None``: report only).  At the first
    #: step the parameters are the sampling parameters, so the gap is the
    #: numerical difference between the decoding and training passes; a
    #: large one means the update is not training the policy that sampled.
    max_on_policy_log_ratio: float | None = None
    #: What the clipped ratio is taken against.  ``sampler``: the
    #: probabilities the policy recorded when it sampled.  ``training``: the
    #: training pass itself before the first optimizer step (one extra
    #: forward per row, persisted with the checkpoint), so the first step
    #: has a ratio of exactly one and later steps clip against the true
    #: pre-update policy.  The sampler's probabilities then serve the
    #: on-policy check only.  Measured 2026-10-17 on the smoke test of the
    #: fix rerun: the sampling pass (bf16 inference) and the training pass
    #: (4-bit training preparation, norms and embeddings in float32) differ
    #: by a mean absolute log-ratio of 0.005 over all tokens but 0.37 over
    #: the decision tokens, with single tokens off by 1.85; against the
    #: sampler such a token is clipped or scaled by a factor of six at the
    #: first step for a numerical reason, not a policy change.
    clip_reference: str = "sampler"
    #: How rows are dealt to the optimizer steps (see ``CHUNKINGS``).  With
    #: ``trajectory`` and more than one step, the samples of a group land in
    #: different steps: each step then sees one side of advantages that sum
    #: to zero, and two steps of a new AdamW turn the two sides into a net
    #: move of about 0.95 of the learning rate on weights whose gradient over
    #: the whole batch is zero (the run of 2026-11-08, plan point 46).
    #: ``group`` keeps every group in one step.
    chunk_by: str = "trajectory"
    #: Continue one optimizer across the updates of a run instead of building
    #: a new one for each.  The update itself steps whatever optimizer it is
    #: given; the driver reads this, builds the optimizer from the state the
    #: last update left (:func:`build_optimizer`) and saves the state this
    #: update leaves.  The first step of a new AdamW moves each weight by the
    #: learning rate times the sign of its gradient; with the moments carried,
    #: a weight moves by how steadily its gradient has pointed one way.
    carry_optimizer: bool = False
    #: The optimizer steps of an update whose optimizer is new (it has taken
    #: no step yet: the first update of a run, and every update of a run that
    #: does not carry its optimizer); ``None`` keeps ``optimizer_steps``.
    #: After the first step of a new AdamW every weight has moved the
    #: learning rate against the sign of the first step's gradient, and a
    #: second step can only lengthen or shorten that move (between 0.26 and
    #: 2.0 of the learning rate; RL plan, point 49 of 2026-11-10), so two
    #: steps follow the half of the batch that came first.  A run that takes
    #: several steps per update once its moments are carried sets this to 1.
    fresh_optimizer_steps: int | None = None
    #: Report-only diagnostics of every optimizer step
    #: (:class:`StepDiagnostics`).  The step's gradient and the weights it
    #: leaves are the same with or without them; they cost one extra backward
    #: pass for each further loss term of a row and a copy of the trainable
    #: weights.
    step_diagnostics: bool = False
    #: What the first optimizer step of an update takes as its clip baseline.
    #: ``persisted``: the baseline of ``clip_reference``, as in every
    #: recorded run.  ``own``: the row's own log-probabilities in the pass
    #: that trains it.  Before the first step the model has not moved, so the
    #: ratio is one by definition; the persisted baseline is that only when
    #: the pass that wrote it and the pass that trains the row ran on one GPU
    #: type (first arm, 2026-11-10: resumed stints on other card types gave a
    #: mean gap of 0.024 and 0.064 on decision tokens at step one, with 32
    #: and 93 tokens beyond the clip).  An update of one step then needs no
    #: baseline pass at all and runs none.  Later steps clip against the
    #: persisted baseline either way.
    first_step_baseline: str = "persisted"
    #: How many rows of a step the diagnostics name, largest gradient first.
    diagnostic_top_rows: int = 8
    #: Whether the diagnostics split the step's gradient by loss term.  The
    #: split is what costs: one more backward pass for each further term of a
    #: row (about 1.4 times the update's time on the first arm's batches).
    #: Without it the diagnostics keep the row norms, the rows that carry the
    #: step, the lifecycle probabilities and the step's size, at no extra pass.
    diagnostic_components: bool = True
    #: How supervised rows are normalized within an optimizer step: ``rows``
    #: divides by the number of supervised rows in the step (the historical
    #: default); ``groups`` divides by the number of groups (cases) in the step,
    #: so a row's weight does not depend on how many other cases in the step
    #: produced supervised rows.
    supervised_normalization: str = "rows"
    #: Multiply ``max_row_grad_norm`` on a supervised row by its weight
    #: (``lifecycle_term``), which clips the unweighted score gradient and
    #: preserves the relative weights between high-margin repairs and smaller
    #: margins.
    scale_supervised_row_bound: bool = False
    #: Ye et al. (2020) dual-clip upper ratio bound ``c > 1 + clip_ratio`` for
    #: negative-advantage tokens: clamps ``surrogate >= c * A`` so off-policy
    #: negative-advantage tokens with ``r > c`` have zero gradient instead of an
    #: unbounded downward push.  ``None`` keeps standard one-sided PPO clipping.
    dual_clip_ratio: float | None = None
    #: Apply the reference-adapter KL penalty (``beta_kl > 0``) to supervised
    #: rows as well as sampled rows, anchoring off-policy/fork targets to the
    #: reference distribution.
    kl_on_supervised: bool = False
    #: Upper cap on a positive supervised row's total sequence log-probability
    #: ``<= 0`` (e.g., ``math.log(0.75)`` for a 75% call probability ceiling,
    #: independent of completion token count): once ``logprobs.sum()`` exceeds
    #: this ceiling, the positive supervised gradient vanishes.
    supervised_max_seq_logprob: float | None = None
    #: Minimum sequence probability ``p_theta(y|s) in [0, 1)`` required for a
    #: negative supervised deterrence row (``lifecycle_term < 0``) to apply
    #: sequence unlikelihood; below this threshold the deterrence loss is zero.
    deterrence_min_prob: float = 0.0
    #: Report-only (2026-12-25): how far the gradients of the update's optimizer
    #: steps, and of its cases, agree with one another
    #: (:mod:`psse_env.rl.gradient_log`).  The step's gradient and the weights
    #: it leaves are the same with or without it; it costs one pass over the
    #: trainable weights for every row with an advantage and every step.  The
    #: three fields are left out of :meth:`as_dict` while the log is off, so a
    #: checkpoint or a report written before they existed reads as it did.
    gradient_log: bool = False
    gradient_log_dim: int = 16384
    gradient_log_seed: int = 20261225

    @property
    def bounds_rows(self) -> bool:
        return self.max_row_grad_norm is not None or self.row_grad_norm_factor is not None

    def validate(self) -> None:
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.beta_kl) or self.beta_kl < 0:
            raise ValueError("beta_kl must be finite and nonnegative")
        if self.optimizer_steps <= 0:
            raise ValueError("optimizer_steps must be positive")
        if self.loss_normalization not in LOSS_NORMALIZATIONS:
            raise ValueError(f"loss_normalization must be one of {LOSS_NORMALIZATIONS}")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        for name in ("max_row_grad_norm", "row_grad_norm_factor"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(float(value)) or float(value) <= 0):
                raise ValueError(f"{name} must be finite and positive when set")
        if self.row_grad_norm_warmup < 1:
            raise ValueError("row_grad_norm_warmup must be at least 1")
        if self.clip_ratio is not None and (
            isinstance(self.clip_ratio, bool)
            or not math.isfinite(float(self.clip_ratio))
            or not 0.0 < float(self.clip_ratio) < 1.0
        ):
            raise ValueError("clip_ratio must lie in (0, 1) when set")
        if self.dual_clip_ratio is not None:
            if isinstance(self.dual_clip_ratio, bool) or not isinstance(self.dual_clip_ratio, (int, float)):
                raise ValueError("dual_clip_ratio must be a finite float when set")
            if self.clip_ratio is None:
                raise ValueError("dual_clip_ratio requires clip_ratio to be set")
            if not math.isfinite(float(self.dual_clip_ratio)) or float(self.dual_clip_ratio) <= 1.0 + float(self.clip_ratio):
                raise ValueError("dual_clip_ratio must be finite and greater than 1 + clip_ratio when set")
        if self.max_on_policy_log_ratio is not None and (
            not math.isfinite(float(self.max_on_policy_log_ratio)) or float(self.max_on_policy_log_ratio) <= 0.0
        ):
            raise ValueError("max_on_policy_log_ratio must be finite and positive when set")
        if self.clip_reference not in CLIP_REFERENCES:
            raise ValueError(f"clip_reference must be one of {CLIP_REFERENCES}, got {self.clip_reference!r}")
        if self.chunk_by not in CHUNKINGS:
            raise ValueError(f"chunk_by must be one of {CHUNKINGS}, got {self.chunk_by!r}")
        if not isinstance(self.carry_optimizer, bool):
            raise ValueError("carry_optimizer must be true or false")
        fresh = self.fresh_optimizer_steps
        if fresh is not None and (isinstance(fresh, bool) or not isinstance(fresh, int) or fresh <= 0):
            raise ValueError("fresh_optimizer_steps must be a positive integer when set")
        if not isinstance(self.step_diagnostics, bool):
            raise ValueError("step_diagnostics must be true or false")
        if self.first_step_baseline not in FIRST_STEP_BASELINES:
            raise ValueError(f"first_step_baseline must be one of {FIRST_STEP_BASELINES}, got {self.first_step_baseline!r}")
        if isinstance(self.diagnostic_top_rows, bool) or not isinstance(self.diagnostic_top_rows, int) or self.diagnostic_top_rows < 0:
            raise ValueError("diagnostic_top_rows must be a nonnegative integer")
        if not isinstance(self.diagnostic_components, bool):
            raise ValueError("diagnostic_components must be true or false")
        if self.supervised_normalization not in SUPERVISED_NORMALIZATIONS:
            raise ValueError(
                f"supervised_normalization must be one of {SUPERVISED_NORMALIZATIONS}, got {self.supervised_normalization!r}"
            )
        if not isinstance(self.scale_supervised_row_bound, bool):
            raise ValueError("scale_supervised_row_bound must be true or false")
        if not isinstance(self.kl_on_supervised, bool):
            raise ValueError("kl_on_supervised must be true or false")
        if self.supervised_max_seq_logprob is not None:
            if isinstance(self.supervised_max_seq_logprob, bool) or not isinstance(self.supervised_max_seq_logprob, (int, float)):
                raise ValueError("supervised_max_seq_logprob must be a finite float <= 0 when set")
            if not math.isfinite(float(self.supervised_max_seq_logprob)) or float(self.supervised_max_seq_logprob) > 0.0:
                raise ValueError("supervised_max_seq_logprob must be finite and <= 0 when set")
        if isinstance(self.deterrence_min_prob, bool) or not isinstance(self.deterrence_min_prob, (int, float)):
            raise ValueError("deterrence_min_prob must be a finite float in [0, 1)")
        if not math.isfinite(float(self.deterrence_min_prob)) or not 0.0 <= float(self.deterrence_min_prob) < 1.0:
            raise ValueError("deterrence_min_prob must lie in [0, 1)")
        if not isinstance(self.gradient_log, bool):
            raise ValueError("gradient_log must be true or false")
        if isinstance(self.gradient_log_dim, bool) or not isinstance(self.gradient_log_dim, int) or self.gradient_log_dim < 16:
            raise ValueError("gradient_log_dim must be an integer of at least 16")
        if isinstance(self.gradient_log_seed, bool) or not isinstance(self.gradient_log_seed, int):
            raise ValueError("gradient_log_seed must be an integer")

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.gradient_log:
            for name in ("gradient_log", "gradient_log_dim", "gradient_log_seed"):
                data.pop(name)
        return data


class RowGradientBound:
    """The per-row bound of one optimizer step and the row norms it has seen."""

    def __init__(self, settings: UpdateSettings, norms: Sequence[float] = (), clipped: int = 0, dropped: int = 0) -> None:
        self.settings = settings
        self.norms = [float(value) for value in norms]
        self.clipped = int(clipped)
        self.dropped = int(dropped)

    def bound(self) -> float | None:
        """The bound for the next row, from the rows before it."""
        bounds: list[float] = []
        if self.settings.max_row_grad_norm is not None:
            bounds.append(float(self.settings.max_row_grad_norm))
        if self.settings.row_grad_norm_factor is not None:
            nonzero = sorted(value for value in self.norms if value > 0.0)
            if len(nonzero) >= self.settings.row_grad_norm_warmup:
                middle = len(nonzero) // 2
                median = nonzero[middle] if len(nonzero) % 2 else 0.5 * (nonzero[middle - 1] + nonzero[middle])
                bounds.append(float(self.settings.row_grad_norm_factor) * median)
        return min(bounds) if bounds else None

    def bound_for(self, row: TrainingRow | None = None) -> float | None:
        """The bound applied to ``row`` (scaled by ``|lifecycle_term|`` on supervised rows when configured)."""
        limit = self.bound()
        if limit is not None and row is not None and row.supervised and self.settings.scale_supervised_row_bound:
            return limit * abs(float(row.lifecycle_term))
        return limit

    def record(self, norm: float, *, clipped: bool, dropped: bool) -> None:
        if dropped:
            self.dropped += 1
            return
        self.norms.append(float(norm))
        self.clipped += int(clipped)

    def summary(self) -> dict[str, Any]:
        values = sorted(self.norms)
        nonzero = [value for value in values if value > 0.0]

        def quantile(q: float) -> float | None:
            if not values:
                return None
            return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]

        return {
            "rows": len(values) + self.dropped,
            "nonzero_rows": len(nonzero),
            "median": quantile(0.5),
            "p95": quantile(0.95),
            "max": values[-1] if values else None,
            "clipped": self.clipped,
            "dropped_nonfinite": self.dropped,
            "bound_after_step": self.bound(),
        }


class OnPolicyCheck:
    """How far one optimizer step's log-probabilities are from the ones the policy sampled with.

    Rows carry the sampling probabilities the policy recorded; the update
    recomputes the same tokens' log-probabilities with the model it trains.
    At the first optimizer step of a batch the parameters are the sampling
    parameters, so any gap is numerical (the training forward pass against
    the cached decoding pass); from the second step on it also holds the
    drift the earlier steps introduced.  ``threshold`` is a log-ratio: the
    tokens beyond it are the ones a PPO clip of that size would clip.
    """

    #: A token sampled with probability below this is a decision token: the
    #: tool name, a target, an argument the policy was unsure about.  Their
    #: gap is reported separately, because an average over the mostly
    #: near-certain formatting tokens hides a gap where it matters.
    UNCERTAIN_LOGPROB = math.log(0.99)

    def __init__(self, *, threshold: float = math.log(1.2), state: Mapping[str, Any] | None = None) -> None:
        state = dict(state or {})
        self.threshold = float(state.get("threshold") or threshold)
        self.rows = int(state.get("rows") or 0)
        self.rows_without_record = int(state.get("rows_without_record") or 0)
        self.tokens = int(state.get("tokens") or 0)
        self.sum_abs = float(state.get("sum_abs") or 0.0)
        self.sum = float(state.get("sum") or 0.0)
        self.max_abs = float(state.get("max_abs") or 0.0)
        self.beyond = int(state.get("beyond") or 0)
        self.dual_clipped = int(state.get("dual_clipped") or 0)
        self.uncertain_tokens = int(state.get("uncertain_tokens") or 0)
        self.uncertain_sum_abs = float(state.get("uncertain_sum_abs") or 0.0)
        self.uncertain_max_abs = float(state.get("uncertain_max_abs") or 0.0)

    def record(
        self,
        logprobs: Any,
        sampling_logprobs: Any | None,
        *,
        weight: int = 1,
        advantage: float | None = None,
        dual_clip_ratio: float | None = None,
    ) -> None:
        """Compare one row's recomputed log-probabilities (shape ``[n]``) with its recorded ones."""
        copies = max(1, int(weight))
        if sampling_logprobs is None:
            self.rows_without_record += copies
            return
        recorded = sampling_logprobs.detach().float().reshape(-1)
        delta = logprobs.detach().float().reshape(-1) - recorded
        self.rows += copies
        count = int(delta.numel())
        self.tokens += copies * count
        if count:
            self.sum_abs += copies * float(delta.abs().sum())
            self.sum += copies * float(delta.sum())
            self.max_abs = max(self.max_abs, float(delta.abs().max()))
            self.beyond += copies * int((delta.abs() > self.threshold).sum())
            if dual_clip_ratio is not None and advantage is not None and float(advantage) < 0.0:
                self.dual_clipped += copies * int((delta > math.log(float(dual_clip_ratio))).sum())
            uncertain = delta[recorded < self.UNCERTAIN_LOGPROB]
            if int(uncertain.numel()):
                self.uncertain_tokens += copies * int(uncertain.numel())
                self.uncertain_sum_abs += copies * float(uncertain.abs().sum())
                self.uncertain_max_abs = max(self.uncertain_max_abs, float(uncertain.abs().max()))

    def state(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "rows": self.rows,
            "rows_without_record": self.rows_without_record,
            "tokens": self.tokens,
            "sum_abs": self.sum_abs,
            "sum": self.sum,
            "max_abs": self.max_abs,
            "beyond": self.beyond,
            "dual_clipped": self.dual_clipped,
            "uncertain_tokens": self.uncertain_tokens,
            "uncertain_sum_abs": self.uncertain_sum_abs,
            "uncertain_max_abs": self.uncertain_max_abs,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "rows_without_record": self.rows_without_record,
            "tokens": self.tokens,
            "mean_log_ratio": (self.sum / self.tokens) if self.tokens else None,
            "mean_abs_log_ratio": (self.sum_abs / self.tokens) if self.tokens else None,
            "max_abs_log_ratio": self.max_abs if self.tokens else None,
            "tokens_beyond_threshold": self.beyond,
            "dual_clipped_tokens": self.dual_clipped,
            "threshold_log_ratio": self.threshold,
            "uncertain_tokens": self.uncertain_tokens,
            "uncertain_mean_abs_log_ratio": (self.uncertain_sum_abs / self.uncertain_tokens) if self.uncertain_tokens else None,
            "uncertain_max_abs_log_ratio": self.uncertain_max_abs if self.uncertain_tokens else None,
        }


@dataclass
class UpdateReport:
    contract: str
    rows: int
    completion_tokens: int
    optimizer_steps: int
    policy_loss: list[float]
    kl: list[float]
    grad_norm: list[float]
    mean_advantage: float
    seconds: float
    settings: dict[str, Any]
    resumed_from: dict[str, Any] | None = None
    #: Per optimizer step, when the per-row bound is on: row norm quantiles,
    #: rows clipped and rows dropped as non-finite.
    row_grad_norms: list[dict[str, Any]] = field(default_factory=list)
    #: Per optimizer step: the gap between the recomputed and the recorded
    #: sampling log-probabilities (:class:`OnPolicyCheck`).
    on_policy_check: list[dict[str, Any]] = field(default_factory=list)
    #: Rows carrying an advantage, and preservation rows (zero advantage,
    #: present for the KL term only).
    policy_rows: int = 0
    preservation_rows: int = 0
    #: Per optimizer step, when a clip is set: the gap between the
    #: recomputed log-probabilities and the clip baseline, with the tokens
    #: beyond the clip (the ones the surrogate actually clipped or scaled).
    clip_check: list[dict[str, Any]] = field(default_factory=list)
    #: Per optimizer step: the lifecycle term's loss (zero without lifecycle
    #: rows), and how many rows carried a lifecycle term.
    lifecycle_loss: list[float] = field(default_factory=list)
    lifecycle_rows: int = 0
    #: Per optimizer step: the supervised lifecycle term's loss (zero without
    #: supervised rows), and how many supervised rows there were.
    supervised_loss: list[float] = field(default_factory=list)
    supervised_rows: int = 0
    #: Groups (roots) whose policy rows sit in more than one optimizer step.
    #: The advantages of a group sum to zero only inside one step, so this
    #: is zero under ``chunk_by='group'`` or with a single optimizer step.
    split_groups: int = 0
    #: How the rows were dealt to the steps of the one pass
    #: (:func:`row_accounting`): every admitted row in exactly one step.
    row_accounting: dict[str, Any] = field(default_factory=dict)
    #: Whether the optimizer had taken no step when the update began, and the
    #: steps the update therefore planned (``fresh_optimizer_steps``).
    fresh_optimizer: bool | None = None
    planned_steps: int | None = None
    #: The digest that binds the update's checkpoint to this batch of rows.
    batch_digest: str | None = None
    #: Per optimizer step, with ``step_diagnostics``: :meth:`StepDiagnostics.summary`.
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    auxiliary: dict[str, Any] | None = None
    #: With ``gradient_log``: :meth:`psse_env.rl.gradient_log.GradientLog.summary`.
    gradient_log: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        report = asdict(self)
        if self.auxiliary is None:
            report.pop("auxiliary")
        if self.gradient_log is None:
            report.pop("gradient_log")
        return report


class AuxiliaryUpdate(Protocol):
    """One frozen set of targets for an entire pass, separate from sampled rows.

    Include all drawn roots, even those without a sampled row or target. The
    caller's immutable digest binds the input model and the ordered candidate
    tokens, labels, denominators and weighting settings. A control uses this
    same schedule with a no-op callback. apply adds to the existing base
    gradients and returns a finite JSON report. It must restore model mode,
    leave empty gradients absent, and never step or clip the optimizer.
    """

    roots: Sequence[str]
    digest: str

    def apply(self, model: Any, *, roots: tuple[str, ...], chunk_count: int,
              chunk_index: int) -> Mapping[str, Any]: ...


def row_kind(row: TrainingRow) -> str:
    """What a row trains: the audit's choice, a decision by its outcome, a decision by its label, the KL term alone, or the policy."""

    if row.supervised:
        return "supervised"
    if row.decision_credit:
        return "decision_credit"
    if row.lifecycle_only:
        return "lifecycle_only"
    if row.preservation:
        return "preservation"
    return "policy"


def batch_digest(rows: Sequence[TrainingRow]) -> str:
    """A digest of the batch an update trains on: every row's identity, weights and tokens, in order.

    A checkpoint records it, and a resumed update whose rows give another
    digest is refused.  The row and step counts alone let a checkpoint of
    one batch continue on another of the same size, with that batch's clip
    baseline and partial gradients.
    """

    digest = hashlib.sha256()
    for row in rows:
        head = [str(row.root), int(row.sample_index), int(row.step), repr(float(row.advantage)), repr(float(row.lifecycle_term)),
                row_kind(row), len(row.input_ids), int(row.completion_tokens)]
        if int(row.multiplicity) != 1 or row.policy_multiplicity is not None:
            head.extend([int(row.multiplicity), int(row.effective_policy_multiplicity)])
        if getattr(row, "deterrence", False):
            head.append("deterrence")
        digest.update(json.dumps(head, separators=(",", ":")).encode("utf-8"))
        digest.update(prompt_token_digest(row.input_ids).encode("ascii"))
    return digest.hexdigest()


def plan_digest(chunks: Sequence[Sequence[int]]) -> str:
    """A digest of the order an update takes its rows in: the rows of every optimizer step, as they are run.

    A checkpoint counts the rows it has done; which rows those are is their
    position in this order.  The order comes from the seed and the deal, so a
    resumed update that built another order (a changed seed, another way of
    dealing) would skip rows it never ran and run again rows it had: the
    checkpoint records the digest and such a resume is refused.
    """

    plan = [[int(index) for index in chunk] for chunk in chunks]
    return hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode("ascii")).hexdigest()


def row_accounting(rows: Sequence[TrainingRow], chunks: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Whether the deal puts every admitted row in exactly one optimizer step of the one pass an update makes.

    This is a property of the plan.  That the rows run are the plan's rows
    also after a preemption is what the checkpoint's ``plan_digest`` holds.
    """

    seen: dict[int, int] = {}
    for chunk in chunks:
        for index in chunk:
            seen[int(index)] = seen.get(int(index), 0) + 1
    duplicated = sorted(index for index, count in seen.items() if count > 1)
    missing = sorted(set(range(len(rows))) - set(seen))
    unknown = sorted(index for index in seen if not 0 <= index < len(rows))
    return {
        "passes": 1,
        "rows": len(rows),
        "rows_per_step": [len(chunk) for chunk in chunks],
        "rows_by_kind": {kind: sum(1 for row in rows if row_kind(row) == kind)
                         for kind in ("policy", "preservation", "lifecycle_only", "decision_credit", "supervised")},
        "rows_duplicated": len(duplicated),
        "rows_missing": len(missing),
        "rows_unknown": len(unknown),
        "each_row_once": not duplicated and not missing and not unknown,
        "plan_digest": plan_digest(chunks),
    }


#: Keys of a partial-gradient file that hold a diagnostic component's accumulated gradient, not the step's.
COMPONENT_PREFIX = "__component__/"
#: The loss terms a step's gradient is split by.
COMPONENTS = ("policy", "lifecycle", "kl", "supervised")
_ROLLBACK_TOOL = "rollback_state"


class StepDiagnostics:
    """What one optimizer step did, for the report (``UpdateSettings.step_diagnostics``).

    Nothing here feeds back into the step.  It keeps, for the step in
    progress:

    * each row's gradient norm before the row bound and whether the bound
      clipped it, so the rows that carry a step can be named after the
      update's checkpoint is gone;
    * the step's accumulated gradient split by loss term (the policy term,
      the lifecycle term of sampled decision rows, the KL term, the
      supervised term), each row's part scaled as the row bound scaled the
      row;
    * for every row of a labelled lifecycle decision, the probability the
      model gives the row's completion at this step: the audit's choice on
      a supervised row, the sampled choice on a sampled decision row.

    At the step it adds how far the weights moved.  ``partial_state`` and
    ``component_payload`` let a preempted step continue its record.
    """

    def __init__(self, settings: UpdateSettings, state: Mapping[str, Any] | None = None) -> None:
        state = dict(state or {})
        self.settings = settings
        #: ``[row index, norm before the bound, clipped, dropped]`` in the order the rows were processed.
        self.row_norms: list[list[Any]] = [list(item) for item in state.get("row_norms") or []]
        self.decisions: list[dict[str, Any]] = [dict(item) for item in state.get("decisions") or []]
        self.component_rows: dict[str, int] = {str(k): int(v) for k, v in (state.get("component_rows") or {}).items()}
        self.components: dict[str, list[Any]] = {}
        self._before: list[Any] | None = None
        self._components_summary: dict[str, Any] = {}
        self._step_norm: float | None = None

    # -- rows -------------------------------------------------------------------------------------------
    def record_row(self, index: int, row: TrainingRow, *, norm: float, clipped: bool, dropped: bool, logprobs: Any) -> None:
        self.row_norms.append([int(index), float(norm) if math.isfinite(norm) else None, bool(clipped), bool(dropped)])
        decision = row.decision
        if not isinstance(decision, Mapping):
            return
        completion_tool = decision.get("label") if row.supervised else decision.get("tool")
        probability = float(math.exp(min(0.0, float(logprobs.detach().float().sum()))))
        self.decisions.append({
            "row": int(index),
            # The decision the row belongs to: its sampled row and its supervised row are two readings of one decision.
            "key": [str(row.root), int(row.sample_index), int(row.step)],
            "kind": row_kind(row),
            "completion_tool": completion_tool,
            "probability": probability,
            # Two-way reading: what is not on this completion is on the other choice.
            "p_decline": probability if completion_tool == _ROLLBACK_TOOL else 1.0 - probability,
            "target_is_true": decision.get("target_is_true"),
            "agrees": decision.get("agrees"),
            "ordinal": decision.get("ordinal"),
            "earlier_declines": decision.get("earlier_declines"),
            "correction_tool": decision.get("correction_tool"),
            # "rejected" for a candidate the acceptance check did not accept (a choice with the commit rule lifted).
            "candidate": decision.get("candidate"),
        })

    def add_components(self, parts: Mapping[str, Sequence[Any]]) -> None:
        for name, gradients in parts.items():
            accumulated = self.components.setdefault(name, [None] * len(gradients))
            for position, gradient in enumerate(gradients):
                if gradient is None:
                    continue
                accumulated[position] = gradient if accumulated[position] is None else accumulated[position].add_(gradient)
            self.component_rows[name] = self.component_rows.get(name, 0) + 1

    # -- persistence across a preemption ------------------------------------------------------------------
    def partial_state(self) -> dict[str, Any]:
        return {"row_norms": [list(item) for item in self.row_norms], "decisions": [dict(item) for item in self.decisions],
                "component_rows": dict(self.component_rows)}

    def component_payload(self, names: Sequence[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for component, gradients in self.components.items():
            for name, gradient in zip(names, gradients):
                if gradient is not None:
                    payload[f"{COMPONENT_PREFIX}{component}/{name}"] = gradient.detach().cpu()
        return payload

    def load_components(self, saved: Mapping[str, Any], named_parameters: Sequence[tuple[str, Any]]) -> None:
        self.components = {}
        for component in COMPONENTS:
            gradients = [saved.get(f"{COMPONENT_PREFIX}{component}/{name}") for name, _parameter in named_parameters]
            if any(gradient is not None for gradient in gradients):
                self.components[component] = [
                    None if gradient is None else gradient.to(parameter.device, dtype=parameter.dtype)
                    for gradient, (_name, parameter) in zip(gradients, named_parameters)
                ]

    # -- the step -----------------------------------------------------------------------------------------
    def before_step(self, parameters: Sequence[Any]) -> None:
        """Read the step's accumulated gradient (before the global clip) and keep the weights it will move."""

        total = [parameter.grad for parameter in parameters]
        squared = sum(float((gradient.detach().float() ** 2).sum()) for gradient in total if gradient is not None)
        self._step_norm = math.sqrt(squared)
        summary: dict[str, Any] = {}
        for name, gradients in self.components.items():
            own = dot = 0.0
            for gradient, whole in zip(gradients, total):
                if gradient is None:
                    continue
                own += float((gradient.detach().float() ** 2).sum())
                if whole is not None:
                    dot += float((gradient.detach().float() * whole.detach().float()).sum())
            norm = math.sqrt(own)
            summary[name] = {
                "rows": self.component_rows.get(name, 0),
                "norm": norm,
                # The share of the step's gradient that lies along this term: the shares add up to one.
                "share_of_step": (dot / squared) if squared > 0.0 else None,
                "cosine_with_step": (dot / (norm * self._step_norm)) if norm > 0.0 and squared > 0.0 else None,
            }
        self._components_summary = summary
        self._before = [parameter.detach().clone() for parameter in parameters]

    def summary(self, rows: Sequence[TrainingRow], parameters: Sequence[Any], *, grad_norm: float) -> dict[str, Any]:
        """The step's record, read after the optimizer stepped."""

        settings = self.settings
        moved = self._movement(parameters, grad_norm=grad_norm)
        norms = [(index, norm, clipped) for index, norm, clipped, dropped in self.row_norms if norm is not None and not dropped]
        squared_total = sum(norm * norm for _index, norm, _clipped in norms)
        by_kind: dict[str, dict[str, Any]] = {}
        for index, norm, clipped in norms:
            entry = by_kind.setdefault(row_kind(rows[index]), {"rows": 0, "clipped": 0, "squared_norm": 0.0})
            entry["rows"] += 1
            entry["clipped"] += int(clipped)
            entry["squared_norm"] += norm * norm
        for entry in by_kind.values():
            entry["squared_norm_share"] = (entry.pop("squared_norm") / squared_total) if squared_total > 0.0 else None
        top = []
        for index, norm, clipped in sorted(norms, key=lambda item: (-item[1], item[0]))[: settings.diagnostic_top_rows]:
            row = rows[index]
            top.append({
                "row": index, "root": row.root, "sample_index": int(row.sample_index), "step": int(row.step), "kind": row_kind(row),
                "advantage": float(row.advantage), "lifecycle_term": float(row.lifecycle_term),
                "completion_tokens": int(row.completion_tokens), "norm": norm, "clipped": clipped,
                "squared_norm_share": (norm * norm / squared_total) if squared_total > 0.0 else None,
            })
        dropped = sum(1 for _index, _norm, _clipped, was_dropped in self.row_norms if was_dropped)
        return {
            "rows": len(self.row_norms),
            "rows_clipped": sum(1 for _index, _norm, clipped in norms if clipped),
            "rows_clipped_fraction": (sum(1 for _i, _n, clipped in norms if clipped) / len(norms)) if norms else None,
            "rows_dropped_nonfinite": dropped,
            "global_clip_scale": min(1.0, settings.max_grad_norm / grad_norm) if grad_norm > 0.0 and math.isfinite(grad_norm) else None,
            "gradient_norm_before_global_clip": self._step_norm,
            "components": self._components_summary,
            "rows_by_kind": dict(sorted(by_kind.items())),
            "top_rows": top,
            "top_rows_squared_norm_share": sum(item["squared_norm_share"] or 0.0 for item in top) if squared_total > 0.0 else None,
            "movement": moved,
            "decisions": decision_summary(self.decisions),
        }

    def _movement(self, parameters: Sequence[Any], *, grad_norm: float) -> dict[str, Any]:
        """How far the step moved the trainable weights, in units of the learning rate."""

        if self._before is None:
            return {}
        rate = float(self.settings.learning_rate)
        squared = absolute = weights = dot = largest = 0.0
        count = 0
        for before, parameter in zip(self._before, parameters):
            delta = (parameter.detach() - before).float()
            squared += float((delta * delta).sum())
            absolute += float(delta.abs().sum())
            largest = max(largest, float(delta.abs().max())) if delta.numel() else largest
            weights += float((before.float() ** 2).sum())
            if parameter.grad is not None:
                dot += float((delta * parameter.grad.detach().float()).sum())
            count += int(delta.numel())
        norm = math.sqrt(squared)
        clipped_norm = min(grad_norm, float(self.settings.max_grad_norm)) if math.isfinite(grad_norm) else None
        return {
            "weights": count,
            "update_norm": norm,
            "relative_to_weight_norm": (norm / math.sqrt(weights)) if weights > 0.0 else None,
            # One for a step that moves every weight by exactly the learning rate (the first step of a new AdamW).
            "rms_over_learning_rate": (math.sqrt(squared / count) / rate) if count else None,
            "mean_abs_over_learning_rate": (absolute / count / rate) if count else None,
            "max_abs_over_learning_rate": largest / rate,
            # How much of the move lies along the step's own descent direction.
            "cosine_with_descent": (-dot / (norm * clipped_norm)) if norm > 0.0 and clipped_norm else None,
        }


def _auc(positives: Sequence[float], negatives: Sequence[float]) -> float | None:
    """The chance a positive scores above a negative, ties counting half."""

    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            wins += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
    return wins / (len(positives) * len(negatives))


def decision_summary(decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the model gives the lifecycle choices on a step's decision rows.

    ``p_decline`` is the probability of rolling the accepted candidate back,
    read two ways (what is not on the row's completion is on the other
    choice).  The groups are the audit's: true targets at an episode's first
    accepted candidate and at later ones, and wrong targets; ``auc`` is the
    chance a wrong target gets a higher decline probability than a true one,
    which a shift of every probability leaves where it is.

    A decision that has both a sampled row and a supervised row in the step
    is counted once, by its supervised row (the probability of the audit's
    choice); ``rows`` says how many rows of each kind were read.

    Decisions on rejected candidates (a run with the commit rule lifted has
    them) are read apart, under ``rejected_candidates``: there the minority
    choice is keeping, so the groups give the probability of keeping and
    ``auc_true_above_wrong`` the chance a true target gets a higher one than
    a wrong target.  Every other field is of accepted candidates, as before.
    """

    rows_by_kind: dict[str, int] = {}
    unique: dict[Any, Mapping[str, Any]] = {}
    for position, item in enumerate(decisions):
        rows_by_kind[str(item.get("kind"))] = rows_by_kind.get(str(item.get("kind")), 0) + 1
        key = tuple(item["key"]) if item.get("key") is not None else ("row", position)
        if key not in unique or item.get("kind") == "supervised":
            unique[key] = item
    rejected = [item for item in unique.values() if item.get("candidate") == "rejected"]
    decisions = [item for item in unique.values() if item.get("candidate") != "rejected"]

    def group(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        values = [float(item["p_decline"]) for item in items]
        return {
            "decisions": len(values),
            "mean_p_decline": (sum(values) / len(values)) if values else None,
            "p_decline_above_half": sum(1 for value in values if value > 0.5),
        }

    def keep_group(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        values = [1.0 - float(item["p_decline"]) for item in items]
        return {
            "decisions": len(values),
            "mean_p_keep": (sum(values) / len(values)) if values else None,
            "p_keep_above_half": sum(1 for value in values if value > 0.5),
        }

    labelled = [item for item in decisions if item.get("target_is_true") is not None]
    true = [item for item in labelled if item["target_is_true"]]
    wrong = [item for item in labelled if not item["target_is_true"]]
    first = lambda items: [item for item in items if not item.get("ordinal")]  # noqa: E731
    later = lambda items: [item for item in items if item.get("ordinal")]  # noqa: E731
    rejected_true = [item for item in rejected if item.get("target_is_true") is True]
    rejected_wrong = [item for item in rejected if item.get("target_is_true") is False]
    rejected_block = {"rejected_candidates": {
        "decisions": len(rejected_true) + len(rejected_wrong),
        "true_target": keep_group(rejected_true),
        "wrong_target": keep_group(rejected_wrong),
        "auc_true_above_wrong": _auc([1.0 - float(item["p_decline"]) for item in rejected_true],
                                     [1.0 - float(item["p_decline"]) for item in rejected_wrong]),
    }} if rejected else {}
    return {
        **rejected_block,
        "decisions": len(labelled),
        "rows": dict(sorted(rows_by_kind.items())),
        "true_target": group(true),
        "true_target_first_candidate": group(first(true)),
        "true_target_later_candidate": group(later(true)),
        "true_target_after_a_decline": group([item for item in true if item.get("earlier_declines")]),
        "wrong_target": group(wrong),
        "wrong_target_first_candidate": group(first(wrong)),
        "wrong_target_later_candidate": group(later(wrong)),
        "auc_wrong_above_true": _auc([float(item["p_decline"]) for item in wrong], [float(item["p_decline"]) for item in true]),
        "auc_first_candidates": _auc([float(item["p_decline"]) for item in first(wrong)],
                                     [float(item["p_decline"]) for item in first(true)]),
        "by_correction_tool": {
            str(tool): {"true_target": group([item for item in true if item.get("correction_tool") == tool]),
                        "wrong_target": group([item for item in wrong if item.get("correction_tool") == tool])}
            for tool in sorted({str(item.get("correction_tool")) for item in labelled})
        },
    }


@dataclass
class UpdateCheckpoint:
    """Where and how often a running update persists itself.

    ``save_model(model, directory)`` writes the trained weights (a PEFT
    ``save_pretrained`` of the trained adapter in the driver); the caller
    reloads them from :meth:`model_dir` before resuming.
    """

    directory: Path
    save_model: Callable[[Any, Path], None]
    every_rows: int = 32

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        if self.every_rows <= 0:
            raise ValueError("every_rows must be positive")

    @property
    def state_path(self) -> Path:
        return self.directory / "state.json"

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def model_dir(self) -> Path | None:
        """The weights to reload before resuming, or ``None`` before the first optimizer step."""
        state = self.load_state()
        if not state or not state.get("model_dir"):
            return None
        path = self.directory / str(state["model_dir"])
        return path if path.exists() else None


def _commit_state(checkpoint: UpdateCheckpoint, state: Mapping[str, Any]) -> None:
    if "auxiliary_plan" in state:
        # Base forwards may use dropout. Restore their streams also when an
        # interrupted candidate pass is replayed from the preceding boundary.
        import torch

        state = dict(state)
        streams = [torch.get_rng_state()]
        if torch.cuda.is_initialized():
            streams.extend(torch.cuda.get_rng_state_all())
        state["torch_rng"] = [bytes(stream.tolist()).hex() for stream in streams]
    checkpoint.directory.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.state_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(dict(state), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    publish(temporary, checkpoint.state_path)
    keep = {str(state.get("model_dir") or ""), str(state.get("optimizer_file") or ""), str(state.get("grads_file") or "")}
    for path in checkpoint.directory.iterdir():
        if path.name in {"state.json"} or path.name in keep:
            continue
        if path.name.startswith(("step_", "optimizer_", "grads_")):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)


def _row_tensors(row: TrainingRow, device: Any, torch_module: Any) -> dict[str, Any]:
    record = row.model_record()
    tensors = {
        "input_ids": torch_module.tensor([record["input_ids"]], dtype=torch_module.long, device=device),
        "attention_mask": torch_module.tensor([record["attention_mask"]], dtype=torch_module.long, device=device),
    }
    for key, values in record.items():
        if key in {"input_ids", "attention_mask", "labels", "completion_mask"}:
            continue
        tensors[key] = torch_module.tensor([values], dtype=torch_module.long, device=device)
    return tensors


def completion_logprobs(
    model: Any, row: TrainingRow, *, use_logits_to_keep: bool = True, temperature: float = 1.0
) -> Any:
    """Log-probabilities of the row's completion tokens under ``model`` at ``temperature`` (shape ``[n]``).

    The completion is the last ``n`` tokens of the row.  With
    ``logits_to_keep`` the model returns the last ``n + 1`` logits only; the
    first ``n`` of those predict the completion tokens.
    """

    import torch

    device = _model_device(model)
    inputs = _row_tensors(row, device, torch)
    n = row.completion_tokens
    if n <= 0:
        raise ValueError("row has no completion tokens")
    outputs = None
    if use_logits_to_keep:
        try:
            outputs = model(**inputs, logits_to_keep=n + 1, use_cache=False)
        except TypeError:
            outputs = None
    if outputs is None:
        outputs = model(**inputs, use_cache=False)
    logits = outputs.logits
    if logits.shape[1] > n + 1:
        logits = logits[:, -(n + 1) :, :]
    predicting = logits[:, :-1, :].float() / float(temperature)
    targets = inputs["input_ids"][:, -n:]
    logprobs = torch.log_softmax(predicting, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logprobs[0]


def _model_device(model: Any) -> Any:
    device = getattr(model, "device", None)
    if device is not None:
        return device
    for parameter in model.parameters():
        return parameter.device
    raise ValueError("model has no parameters")


def peft_reference_logprobs(
    model: Any,
    *,
    adapter_name: str = REFERENCE_ADAPTER,
    trained_adapter: str = TRAINED_ADAPTER,
    use_logits_to_keep: bool = True,
    temperature: float = 1.0,
) -> Callable[[TrainingRow], Any]:
    """Reference log-probabilities from a second PEFT adapter of the same model.

    PEFT's ``set_adapter`` also flips ``requires_grad`` on the adapters it
    activates and deactivates, so the trainable flags are snapshotted before
    the switch and restored after it; the function asserts that the set of
    trainable parameters is unchanged.
    """

    config = getattr(model, "peft_config", None)
    if not isinstance(config, Mapping) or adapter_name not in config:
        raise ValueError(
            f"a KL penalty needs the starting adapter loaded as PEFT adapter {adapter_name!r}; "
            "set beta_kl to 0 otherwise"
        )
    if trained_adapter not in config:
        raise ValueError(f"the trained adapter {trained_adapter!r} is not loaded")

    def reference(row: TrainingRow) -> Any:
        import torch

        flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        try:
            model.set_adapter(adapter_name)
            with torch.no_grad():
                values = completion_logprobs(
                    model, row, use_logits_to_keep=use_logits_to_keep, temperature=temperature
                ).detach()
        finally:
            model.set_adapter(trained_adapter)
            for name, parameter in model.named_parameters():
                wanted = flags.get(name)
                if wanted is not None and parameter.requires_grad != wanted:
                    parameter.requires_grad_(wanted)
        after = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        before = {name for name, value in flags.items() if value}
        if after != before:
            raise RuntimeError("switching to the reference adapter changed the trainable parameter set")
        return values

    return reference


def _trainable_parameters(model: Any) -> list[Any]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _chunks(rows: Sequence[TrainingRow], settings: UpdateSettings) -> list[list[int]]:
    """Row indices per optimizer step, whole trajectories kept together.

    Trajectories (root, sample) are shuffled by the seed and dealt round
    robin to the steps, so every step holds about the same number of them
    and a trajectory's rows are never split across steps.  Under the
    ``trajectory`` normalization that is what gives each trajectory one
    weight; splitting rows across steps gave a trajectory with rows in two
    steps a different total weight from one with rows in one (the external
    review of 2026-10-17, item 2.4).

    That deal splits groups: the samples of a root land in different steps.
    ``chunk_by='group'`` deals whole groups instead (:func:`_group_chunks`).
    """

    if settings.chunk_by == "group":
        return _group_chunks(rows, settings)
    by_trajectory: dict[tuple[str, int], list[int]] = {}
    for index, row in enumerate(rows):
        by_trajectory.setdefault(row.trajectory_key, []).append(index)
    keys = list(by_trajectory)
    random.Random(settings.seed).shuffle(keys)
    chunk_count = min(settings.optimizer_steps, len(keys))
    chunks: list[list[int]] = [[] for _ in range(chunk_count)]
    for position, key in enumerate(keys):
        chunks[position % chunk_count].extend(by_trajectory[key])
    return chunks


def _group_chunks(rows: Sequence[TrainingRow], settings: UpdateSettings) -> list[list[int]]:
    """Row indices per optimizer step, whole groups (every sample of a root) kept together.

    The advantage of a sample is its reward minus its group's mean, so a
    group's advantages sum to zero and whatever its samples share (the steps
    before they part, the prompt's common prefix) cancels in the gradient.
    That holds inside one optimizer step only.  Dealt by trajectory, a
    group's samples land in different steps, each step sees one side of the
    sum, and an optimizer that normalizes each step by the gradient's size
    does not give back in the second step what it took in the first (the run
    of 2026-11-08, plan point 46).

    Groups are shuffled by the seed and dealt round robin, the groups with
    policy rows first, so every step holds about the same number of them.  A
    group's preservation and supervised rows travel with it.
    """

    by_group: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_group.setdefault(row.root, []).append(index)
    keys = list(by_group)
    random.Random(settings.seed).shuffle(keys)
    # A stable sort: the groups with policy rows keep their shuffled order, ahead of the rest.
    keys.sort(key=lambda key: not any(rows[index].policy_row for index in by_group[key]))
    chunk_count = min(settings.optimizer_steps, len(keys))
    chunks: list[list[int]] = [[] for _ in range(chunk_count)]
    for position, key in enumerate(keys):
        chunks[position % chunk_count].extend(by_group[key])
    return chunks


def _fixed_root_chunks(rows: Sequence[TrainingRow], roots: Sequence[str], seed: int,
                       planned: int) -> tuple[list[list[str]], list[list[int]]]:
    """Deal every root once, independently of rewards and auxiliary selection."""
    order = list(roots)
    if not order or len(set(order)) != len(order) or not all(isinstance(r, str) and r for r in order):
        raise ValueError("auxiliary roots must be distinct nonempty strings")
    random.Random(seed).shuffle(order)
    count = min(planned, len(order))
    plan = [order[j::count] for j in range(count)]
    slot = {root: j for j, group in enumerate(plan) for root in group}
    chunks: list[list[int]] = [[] for _ in plan]
    for i, row in enumerate(rows):
        if row.root not in slot:
            raise ValueError(f"base row outside the auxiliary root schedule: {row.root}")
        chunks[slot[row.root]].append(i)
    # The first on-policy check and own clip baseline need sampled rows before
    # any parameter change. Rotate intact blocks only if the first has none.
    first = next(j for j, block in enumerate(chunks) if block)
    return plan[first:] + plan[:first], chunks[first:] + chunks[:first]


def _auxiliary_manifest(auxiliary: AuxiliaryUpdate, root_chunks: list[list[str]],
                        rows: Sequence[TrainingRow]) -> dict[str, Any]:
    if not isinstance(auxiliary.digest, str) or not auxiliary.digest.strip():
        raise ValueError("auxiliary update needs a frozen input digest")
    # Supplement the historical batch_digest, which predates sampler clipping
    # and does not include the sampling record or token-aligned side inputs.
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps([row.sampling_logprobs, row.trajectory_tokens, row.attention_mask,
                             row.completion_mask, row.side_inputs], sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode("utf-8"))
    return {"digest": auxiliary.digest, "root_chunks": root_chunks, "base_inputs_digest": h.hexdigest()}


def _split_groups(rows: Sequence[TrainingRow], chunks: Sequence[Sequence[int]]) -> int:
    """How many groups (roots) have policy rows in more than one optimizer step."""

    steps: dict[str, set[int]] = {}
    for position, chunk in enumerate(chunks):
        for index in chunk:
            if rows[index].policy_row:
                steps.setdefault(rows[index].root, set()).add(position)
    return sum(1 for positions in steps.values() if len(positions) > 1)


def _sampled_trajectory_count(rows: Sequence[TrainingRow], sampled: Sequence[int]) -> int:
    """Effective trajectory count of ``sampled`` rows, honouring group-multiplicity preservation."""

    by_key: dict[tuple[str, int], int] = {}
    for index in sampled:
        row = rows[index]
        mult = int(row.multiplicity) if row.preservation else 1
        key = row.trajectory_key
        if mult > by_key.get(key, 0):
            by_key[key] = mult
    return sum(by_key.values())


def _chunk_weights(
    rows: Sequence[TrainingRow],
    chunk: Sequence[int],
    *,
    kl_on_supervised: bool = False,
) -> dict[str, int]:
    """Token, row and trajectory counts of a step, for the policy rows, the lifecycle rows and all rows.

    The policy term is normalized over the rows that carry an advantage, the
    lifecycle term over the rows that carry a lifecycle term, and the KL term
    over every sampled row (plus supervised rows when ``kl_on_supervised`` is
    active), so preservation and lifecycle-only rows regularize without
    diluting the policy gradient.
    """

    policy = [index for index in chunk if rows[index].policy_row]
    sampled = [index for index in chunk if not rows[index].supervised]
    supervised = [index for index in chunk if rows[index].supervised]
    sampled_tokens = sum(int(rows[index].multiplicity) * rows[index].completion_tokens for index in sampled)
    sampled_rows = sum(int(rows[index].multiplicity) for index in sampled)
    sampled_trajectories = _sampled_trajectory_count(rows, sampled)
    supervised_kl_tokens = sum(int(rows[index].multiplicity) * rows[index].completion_tokens for index in supervised)
    supervised_kl_rows = sum(int(rows[index].multiplicity) for index in supervised)
    return {
        "tokens": sampled_tokens,
        "policy_tokens": sum(int(rows[index].effective_policy_multiplicity) * rows[index].completion_tokens for index in policy),
        "rows": sampled_rows,
        "policy_rows": sum(int(rows[index].effective_policy_multiplicity) for index in policy),
        "groups": len({rows[index].root for index in chunk}),
        "lifecycle_rows": sum(1 for index in sampled if rows[index].lifecycle_term),
        "supervised_rows": len(supervised),
        "trajectories": sampled_trajectories,
        "policy_trajectories": len({rows[index].trajectory_key for index in policy}),
        "kl_tokens": sampled_tokens + (supervised_kl_tokens if kl_on_supervised else 0),
        "kl_rows": sampled_rows + (supervised_kl_rows if kl_on_supervised else 0),
        "kl_trajectories": sampled_trajectories + (supervised_kl_rows if kl_on_supervised else 0),
    }


def build_optimizer(model: Any, settings: UpdateSettings, state: Mapping[str, Any] | None = None) -> Any:
    """The update's AdamW over the model's trainable parameters, continued from ``state`` when one is given.

    ``state`` is the ``state_dict()`` an earlier update's optimizer left, for
    the same trainable parameters in the same order (the same adapter on the
    same base, loaded the same way).  Its moments and step counts are kept;
    the learning rate, betas, epsilon and weight decay are the ones
    ``settings`` names now, not the ones saved with it.

    Why carry it: the first step of a new AdamW moves every weight by the
    learning rate times the sign of its gradient, so an update of one or two
    steps that starts a new optimizer is a sign step whatever the gradients'
    sizes.  With the moments carried, a weight whose gradient keeps its sign
    from update to update moves the learning rate each time and one whose
    gradient flips moves about a twentieth of it.  The other side of that:
    a step whose gradient is zero still moves a weight along the momentum
    earlier steps left (0.67 of the learning rate on the step after a first
    one, at the default betas); ``adam_beta1 = 0`` rules that out.
    """

    import torch

    parameters = _trainable_parameters(model)
    if not parameters:
        raise ValueError("model has no trainable parameters")
    optimizer = torch.optim.AdamW(
        parameters,
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        betas=(settings.adam_beta1, settings.adam_beta2),
        eps=settings.adam_epsilon,
    )
    if state is not None:
        _check_optimizer_state(state, parameters)
        # A copy: load_state_dict keeps the tensors that need no cast, the step counters among them,
        # so an optimizer loaded from another's live state would step that one's counters and moments.
        optimizer.load_state_dict(copy.deepcopy(dict(state)))
        # load_state_dict restores the saved hyperparameters with the moments; the settings in force win.
        for group in optimizer.param_groups:
            group["lr"] = settings.learning_rate
            group["weight_decay"] = settings.weight_decay
            group["betas"] = (settings.adam_beta1, settings.adam_beta2)
            group["eps"] = settings.adam_epsilon
    return optimizer


def _check_optimizer_state(state: Mapping[str, Any], parameters: Sequence[Any]) -> None:
    """Refuse a carried optimizer state that was not written for these trainable parameters.

    ``load_state_dict`` pairs the saved moments with the parameters by
    position and checks their number only, so a state for other parameters
    of the same count would load and fail, or broadcast, at the first step.
    """

    groups = state.get("param_groups") if isinstance(state, Mapping) else None
    entries = state.get("state") if isinstance(state, Mapping) else None
    if not isinstance(groups, (list, tuple)) or not isinstance(entries, Mapping):
        raise RuntimeError("the carried optimizer state is not an optimizer state_dict")
    identifiers = [identifier for group in groups for identifier in group.get("params", ())]
    if len(identifiers) != len(parameters):
        raise RuntimeError(
            f"the carried optimizer state was written for {len(identifiers)} trainable parameters, "
            f"the model has {len(parameters)}"
        )
    for identifier, parameter in zip(identifiers, parameters):
        moment = (entries.get(identifier) or {}).get("exp_avg")
        if moment is not None and tuple(moment.shape) != tuple(parameter.shape):
            raise RuntimeError(
                "the carried optimizer state was written for other trainable parameters: a moment of shape "
                f"{tuple(moment.shape)} for a parameter of shape {tuple(parameter.shape)}"
            )


def optimizer_steps_taken(state: Mapping[str, Any] | None) -> int:
    """How many steps the optimizer that wrote ``state`` (a ``state_dict()``) had taken; zero for none or a new one."""

    if not state:
        return 0
    counts = [int(entry["step"]) for entry in (state.get("state") or {}).values()
              if isinstance(entry, Mapping) and "step" in entry]
    return max(counts, default=0)


def save_optimizer_state(optimizer: Any, path: str | Path) -> None:
    """Write the optimizer's ``state_dict()`` for a later update to continue from, through a temporary file."""

    import torch

    _save_tensors(Path(path), optimizer.state_dict(), torch)


def load_optimizer_state(path: str | Path) -> dict[str, Any]:
    """The state :func:`save_optimizer_state` wrote, on the CPU (the optimizer moves it to its parameters)."""

    import torch

    return torch.load(Path(path), map_location="cpu")


def policy_gradient_update(
    model: Any,
    rows: Sequence[TrainingRow],
    settings: UpdateSettings,
    *,
    optimizer: Any | None = None,
    reference_logprobs: Callable[[TrainingRow], Any] | None = None,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    checkpoint: UpdateCheckpoint | None = None,
    auxiliary: AuxiliaryUpdate | None = None,
    gradient_log_path: str | Path | None = None,
) -> UpdateReport:
    """Apply ``settings.optimizer_steps`` AdamW steps over ``rows`` and report the losses.

    With ``beta_kl > 0`` and no ``reference_logprobs``, the reference is the
    model's PEFT adapter named ``reference``.  Policy rows with a zero
    advantage still count toward the policy normalization, as in GRPO;
    preservation rows (``row.preservation``) and lifecycle-only rows
    (``row.lifecycle_only``) count toward the KL normalization only, and a
    row's lifecycle term (``row.lifecycle_term``) is normalized over the
    step's lifecycle rows.  With a ``checkpoint``, a resumed call (same
    rows in the same order, same settings; anything else is refused)
    continues from the last committed state; the caller
    must have reloaded the model from ``checkpoint.model_dir()`` when it is
    not ``None``.  ``optimizer`` is the optimizer to step: a new AdamW when
    ``None``, or one the caller continues across updates
    (:func:`build_optimizer`); a resumed call loads the checkpoint's
    optimizer state over either. With an AuxiliaryUpdate, the root schedule
    is fixed before considering auxiliary labels. Each callback sees the
    accumulated, individually bounded base gradients before the one global
    clip and step. A preemption inside it replays the entire callback from
    the last committed base gradients, never a partially added group.
    With ``settings.gradient_log`` the report holds how far the steps' and
    the cases' gradients agree (:mod:`psse_env.rl.gradient_log`), and
    ``gradient_log_path`` names a file the sketches behind it are written to.
    """

    import torch

    settings.validate()
    started = time.perf_counter()
    if not rows:
        raise ValueError("no training rows")
    parameters = _trainable_parameters(model)
    if not parameters:
        raise ValueError("model has no trainable parameters")
    gradient_log = None
    if settings.gradient_log:
        from psse_env.rl.gradient_log import GradientLog

        gradient_log = GradientLog(parameters, torch, dim=int(settings.gradient_log_dim), seed=int(settings.gradient_log_seed))
    if settings.beta_kl > 0.0 and reference_logprobs is None:
        reference_logprobs = peft_reference_logprobs(
            model, use_logits_to_keep=settings.use_logits_to_keep, temperature=settings.temperature
        )
    if optimizer is None:
        optimizer = build_optimizer(model, settings)
    if settings.clip_ratio is not None:
        missing = [row for row in rows if not row.supervised
                   and (row.sampling_logprobs is None or len(row.sampling_logprobs) != row.completion_tokens)]
        if missing:
            first = missing[0]
            raise ValueError(
                f"clip_ratio needs the behaviour log-probabilities of every row; {len(missing)} of {len(rows)} rows have "
                f"none or a mismatched record (first: root {first.root} sample {first.sample_index} step {first.step}). "
                "Build the rows with require_sampling_records or sample with a recording policy."
            )
    state = checkpoint.load_state() if checkpoint is not None else None
    # Whether the optimizer is new is read before a checkpoint's state is loaded over it, so a
    # resumed update plans the steps the interrupted one planned (which its checkpoint also records).
    fresh = optimizer_steps_taken(optimizer.state_dict()) == 0
    if auxiliary is not None and state is not None and "fresh_optimizer" in state:
        fresh = bool(state["fresh_optimizer"])
    planned = int(settings.optimizer_steps)
    if settings.fresh_optimizer_steps is not None:
        if state is not None and state.get("planned_steps") is not None:
            planned = int(state["planned_steps"])
        elif fresh:
            planned = int(settings.fresh_optimizer_steps)
    auxiliary_plan = None
    auxiliary_steps: list[dict[str, Any]] = []
    if auxiliary is None:
        chunks = _chunks(rows, settings if planned == settings.optimizer_steps else replace(settings, optimizer_steps=planned))
    else:
        if settings.chunk_by != "group" or any(row.supervised for row in rows):
            raise ValueError("auxiliary updates require group chunking and no legacy supervised rows")
        root_chunks, chunks = _fixed_root_chunks(rows, auxiliary.roots, settings.seed, planned)
        auxiliary_plan = _auxiliary_manifest(auxiliary, root_chunks, rows)
    accounting = row_accounting(rows, chunks)
    if not accounting["each_row_once"]:
        raise RuntimeError(f"the deal of rows to optimizer steps is not one pass over the batch: {accounting}")
    digest = batch_digest(rows)
    kl_on_supervised = bool(settings.kl_on_supervised and settings.beta_kl > 0.0)
    weights = [_chunk_weights(rows, chunk, kl_on_supervised=kl_on_supervised) for chunk in chunks]
    chunk_tokens = [weight["tokens"] for weight in weights]
    policy_losses: list[float] = []
    kls: list[float] = []
    lifecycle_losses: list[float] = []
    supervised_losses: list[float] = []
    grad_norms: list[float] = []
    start_chunk = 0
    start_row = 0
    partial_policy = 0.0
    partial_kl = 0.0
    partial_lifecycle = 0.0
    partial_supervised = 0.0
    partial_rows: Mapping[str, Any] = {}
    row_summaries: list[dict[str, Any]] = []
    check_summaries: list[dict[str, Any]] = []
    clip_summaries: list[dict[str, Any]] = []
    partial_check: Mapping[str, Any] = {}
    partial_clip: Mapping[str, Any] = {}
    resumed_from: dict[str, Any] | None = None
    extra_state: dict[str, Any] = {}
    if auxiliary_plan is not None:
        extra_state.update(auxiliary_plan=auxiliary_plan, auxiliary_steps=auxiliary_steps, fresh_optimizer=fresh)
    if settings.chunk_by != "trajectory":
        # Recorded so that a resumed update cannot continue under the other chunking (same row and
        # step counts, other rows per step); left out under the default, whose state reads as before.
        extra_state["chunk_by"] = settings.chunk_by
    extra_state["batch_digest"] = digest
    # What the rows a checkpoint counts as done were: their order, and the settings their gradient was taken under.
    plan = accounting["plan_digest"]
    extra_state["plan_digest"] = plan
    extra_state["settings"] = settings.as_dict()
    if settings.fresh_optimizer_steps is not None:
        extra_state["planned_steps"] = planned
    diagnostic_steps: list[dict[str, Any]] = []
    partial_diagnostics: Mapping[str, Any] = {}
    if settings.step_diagnostics:
        extra_state["step_diagnostics"] = diagnostic_steps
        extra_state["partial_diagnostics"] = {}
    if state is not None:
        if state.get("auxiliary_plan") != auxiliary_plan:
            raise RuntimeError("checkpoint auxiliary digest, root schedule or sampled inputs changed")
        if auxiliary is not None:
            auxiliary_steps.extend(state["auxiliary_steps"])
            completed = int(state["completed_chunks"])
            if not 0 <= completed <= len(chunks) or len(auxiliary_steps) != completed:
                raise RuntimeError("checkpoint auxiliary cursor does not match completed chunks")
            if sum(step["stepped"] for step in auxiliary_steps) != len(state["grad_norms"]):
                raise RuntimeError("checkpoint auxiliary optimizer step count changed")
            if any(step["chunk_index"] != i for i, step in enumerate(auxiliary_steps)):
                raise RuntimeError("checkpoint auxiliary chunk order changed")
            if hasattr(auxiliary, "weights") and any(
                step["result"].get("weights") != auxiliary.weights for step in auxiliary_steps
            ):
                raise RuntimeError("checkpoint auxiliary calibration weights changed")
            if not state.get("optimizer_file") or (completed and checkpoint.model_dir() is None):
                raise RuntimeError("missing auxiliary checkpoint model or optimizer")
            if not all(state.get(k) for k in ("plan_digest", "batch_digest", "settings")):
                raise RuntimeError("incomplete auxiliary checkpoint provenance")
            done = int(state.get("chunk_rows_done") or 0)
            if done < 0 or (done and (completed == len(chunks) or done > len(chunks[completed])
                                      or not state.get("grads_file"))):
                raise RuntimeError("invalid auxiliary checkpoint base row cursor")
        if int(state.get("row_count", -1)) != len(rows) or int(state.get("chunk_count", -1)) != len(chunks):
            raise RuntimeError("the update checkpoint was written for a different batch of rows")
        if state.get("batch_digest") and str(state["batch_digest"]) != digest:
            raise RuntimeError(
                "the update checkpoint was written for a different batch of rows: the rows now give another batch digest"
            )
        if settings.step_diagnostics:
            diagnostic_steps.extend(dict(item) for item in state.get("step_diagnostics") or [])
            partial_diagnostics = state.get("partial_diagnostics") or {}
        written_by = str(state.get("chunk_by") or "trajectory")
        if written_by != settings.chunk_by:
            raise RuntimeError(
                f"the update checkpoint's optimizer steps were dealt by {written_by!r}, "
                f"the settings now say chunk_by={settings.chunk_by!r}"
            )
        # The gradient the checkpoint holds was accumulated under its own settings and its own order of rows.
        recorded_settings = state.get("settings")
        if isinstance(recorded_settings, Mapping):
            current = settings.as_dict()
            changed = {name: (recorded_settings.get(name), current.get(name))
                       for name in sorted(set(recorded_settings) | set(current)) if recorded_settings.get(name) != current.get(name)}
            if changed:
                raise RuntimeError(
                    f"the update checkpoint was written under other settings (then, now): {changed}. The gradient it holds "
                    "cannot be continued under these; remove the checkpoint to start the update again"
                )
        recorded_plan = state.get("plan_digest")
        if recorded_plan and str(recorded_plan) != plan:
            raise RuntimeError(
                "the update checkpoint was written for another order of the rows: the rows it counts as done are not the "
                "first rows of the order built now, so a resume would run some rows twice and others never; remove the "
                "checkpoint to start the update again"
            )
        plan_verified = bool(recorded_plan) and isinstance(recorded_settings, Mapping)
        start_chunk = int(state["completed_chunks"])
        start_row = int(state.get("chunk_rows_done") or 0)
        policy_losses = [float(v) for v in state.get("policy_losses") or []]
        kls = [float(v) for v in state.get("kls") or []]
        lifecycle_losses = [float(v) for v in state.get("lifecycle_losses") or []]
        supervised_losses = [float(v) for v in state.get("supervised_losses") or []]
        grad_norms = [float(v) for v in state.get("grad_norms") or []]
        partial_policy = float(state.get("partial_policy") or 0.0)
        partial_kl = float(state.get("partial_kl") or 0.0)
        partial_lifecycle = float(state.get("partial_lifecycle") or 0.0)
        partial_supervised = float(state.get("partial_supervised") or 0.0)
        partial_rows = state.get("partial_row_norms") or {}
        row_summaries = list(state.get("row_grad_norms") or [])
        partial_check = state.get("partial_on_policy") or {}
        check_summaries = list(state.get("on_policy_checks") or [])
        partial_clip = state.get("partial_clip") or {}
        clip_summaries = list(state.get("clip_checks") or [])
        if state.get("old_logprobs_file"):
            extra_state["old_logprobs_file"] = str(state["old_logprobs_file"])
        if state.get("optimizer_file"):
            optimizer.load_state_dict(torch.load(checkpoint.directory / state["optimizer_file"], map_location="cpu"))
        if gradient_log is not None:
            if state.get("gradient_log_file"):
                gradient_log.load(checkpoint.directory / state["gradient_log_file"])
                extra_state["gradient_log_file"] = str(state["gradient_log_file"])
            if len(gradient_log.steps) != len(grad_norms):
                # Report-only: an update never stops for its log, the report says what the log lacks.
                gradient_log.incomplete = (f"the checkpoint holds the sketches of {len(gradient_log.steps)} of the "
                                           f"{len(grad_norms)} optimizer steps taken before the update resumed")
        resumed_from = {"completed_chunks": start_chunk, "chunk_rows_done": start_row}
        if not plan_verified:
            # A checkpoint from before the order and the settings were recorded: read in the integrity warnings.
            resumed_from["plan_verified"] = False

    # The clip baseline from the training pass: every row's log-probabilities
    # under the model as it stands before the first optimizer step, taken
    # without a gradient, persisted beside the checkpoint so a resumed update
    # clips against the same baseline after the model has moved.  The pass
    # over a full batch of long prompts outlasts a preemption slot, so it
    # persists its partial result every ``checkpoint.every_rows`` rows and a
    # restarted update continues from there (the model has not moved yet).
    training_old: list[Any] | None = None
    # With its own forward as the first step's baseline, an update of one step clips against nothing persisted.
    own_first_step = settings.clip_ratio is not None and settings.first_step_baseline == "own"
    if settings.clip_ratio is not None and settings.clip_reference == "training" and not (own_first_step and planned == 1):
        if extra_state.get("old_logprobs_file"):
            training_old = torch.load(checkpoint.directory / extra_state["old_logprobs_file"], map_location="cpu")
            if len(training_old) != len(rows):
                raise RuntimeError("the persisted clip baseline was written for a different batch of rows")
        elif start_chunk > 0 or (checkpoint is not None and checkpoint.model_dir() is not None):
            raise RuntimeError("the update checkpoint has no clip baseline although an optimizer step was applied")
        else:
            baseline_digest = digest
            if auxiliary_plan is not None:
                baseline_digest = hashlib.sha256(json.dumps(
                    [digest, auxiliary_plan, settings.as_dict()], sort_keys=True, allow_nan=False
                ).encode("utf-8")).hexdigest()
            training_old = _partial_baseline(checkpoint, rows, torch, baseline_digest)
            if training_old:
                resumed_from = {"completed_chunks": 0, "chunk_rows_done": 0, "baseline_rows_done": len(training_old)}
            model.eval()
            with torch.no_grad():
                for index in range(len(training_old), len(rows)):
                    if rows[index].supervised:
                        training_old.append(None)
                    else:
                        training_old.append(
                            completion_logprobs(model, rows[index], use_logits_to_keep=settings.use_logits_to_keep,
                                                temperature=settings.temperature).detach().float().cpu()
                        )
                    if checkpoint is not None and (index + 1) % checkpoint.every_rows == 0 and index + 1 < len(rows):
                        _save_tensors(checkpoint.directory / PARTIAL_BASELINE_FILE,
                                      {"rows": len(rows), "logprobs": training_old, "batch_digest": baseline_digest}, torch)
                        if progress is not None:
                            progress({"clip_baseline_rows": index + 1, "rows": len(rows)})
            if checkpoint is not None:
                _save_tensors(checkpoint.directory / "old_logprobs.pt", training_old, torch)
                (checkpoint.directory / PARTIAL_BASELINE_FILE).unlink(missing_ok=True)
                extra_state["old_logprobs_file"] = "old_logprobs.pt"
    clip_threshold = math.log(1.0 + float(settings.clip_ratio)) if settings.clip_ratio is not None else math.log(1.2)

    if auxiliary is not None and state is None:
        # Rollout and frozen scoring can consume different RNG streams across arms.
        torch.manual_seed(settings.seed)
    if auxiliary is not None and state is not None:
        streams = [torch.tensor(list(bytes.fromhex(value)), dtype=torch.uint8) for value in state["torch_rng"]]
        torch.set_rng_state(streams[0])
        if len(streams) > 1:
            if len(streams) != torch.cuda.device_count() + 1:
                raise RuntimeError("CUDA device count changed since the auxiliary checkpoint")
            torch.cuda.set_rng_state_all(streams[1:])
    model.train()
    for chunk_index in range(start_chunk, len(chunks)):
        chunk = chunks[chunk_index]
        tokens = chunk_tokens[chunk_index]
        first_row = start_row if chunk_index == start_chunk else 0
        bound = (
            RowGradientBound(settings, norms=partial_rows.get("norms") or (), clipped=int(partial_rows.get("clipped") or 0),
                             dropped=int(partial_rows.get("dropped") or 0))
            if first_row > 0 else RowGradientBound(settings)
        )
        check = OnPolicyCheck(state=partial_check if first_row > 0 else None)
        clip_check = OnPolicyCheck(threshold=clip_threshold, state=partial_clip if first_row > 0 else None)
        diagnostics = (StepDiagnostics(settings, state=partial_diagnostics if first_row > 0 else None)
                       if settings.step_diagnostics else None)
        if first_row == 0:
            optimizer.zero_grad(set_to_none=True)
            chunk_policy = 0.0
            chunk_kl = 0.0
            chunk_lifecycle = 0.0
            chunk_supervised = 0.0
        else:
            optimizer.zero_grad(set_to_none=True)
            saved = torch.load(checkpoint.directory / state["grads_file"], map_location="cpu")
            for name, parameter in _named_trainable(model):
                if name in saved:
                    parameter.grad = saved[name].to(parameter.device, dtype=parameter.dtype)
            if diagnostics is not None:
                diagnostics.load_components(saved, _named_trainable(model))
            if gradient_log is not None:
                gradient_log.load_partial(saved)
            chunk_policy = partial_policy
            chunk_kl = partial_kl
            chunk_lifecycle = partial_lifecycle
            chunk_supervised = partial_supervised
        weight = weights[chunk_index]
        base_kl_loss = float(state["partial_base_kl_loss"]) if auxiliary is not None and first_row else 0.0
        chunk_row_multiplicity = sum(int(rows[index].multiplicity) for index in chunk)
        for position in range(first_row, len(chunk)):
            row = rows[chunk[position]]
            multiplicity = int(row.multiplicity)
            kl_term = None
            # The row's loss by term, for the diagnostics alone; the step's gradient comes from ``loss``.
            components: dict[str, Any] = {}
            # The policy term is normalized over the policy rows of the step, the
            # lifecycle term over its lifecycle rows (one weight per decision),
            # the KL term over all of its KL-eligible rows.
            if settings.loss_normalization == "dapo":
                policy_scale = 1.0 / max(1, weight["policy_tokens"])
                kl_scale = 1.0 / max(1, weight["kl_tokens"])
                reduce = torch.sum
            elif settings.loss_normalization == "trajectory":
                # A row without a trajectory total (rows built outside build_rows) is its own trajectory.
                own = max(1, int(row.trajectory_tokens or row.completion_tokens))
                policy_scale = 1.0 / (own * max(1, weight["policy_trajectories"]))
                kl_scale = 1.0 / (own * max(1, weight["kl_trajectories"]))
                reduce = torch.sum
            else:
                policy_scale = 1.0 / max(1, weight["policy_rows"])
                kl_scale = 1.0 / max(1, weight["kl_rows"])
                reduce = torch.mean
            if row.supervised:
                # The supervised lifecycle term: the audit's or fork's choice rendered
                # as the completion, not a sampled one, so no clip, sampling record or
                # on-policy check applies; one weight per decision.  When
                # ``kl_on_supervised`` is active, run the reference pass before the
                # trainable forward so no autograd graph is alive across adapter switches.
                reference = reference_logprobs(row).detach() if kl_on_supervised else None
                logprobs = completion_logprobs(
                    model, row, use_logits_to_keep=settings.use_logits_to_keep, temperature=settings.temperature
                )
                supervised_denom = weight["groups"] if settings.supervised_normalization == "groups" else weight["supervised_rows"]
                supervised_scale = 1.0 / max(1, supervised_denom)
                token_count = max(1, int(logprobs.numel()))
                seq_sum = logprobs.sum()
                weight_term = float(row.lifecycle_term)
                if getattr(row, "deterrence", False):
                    seq_prob = torch.exp(seq_sum)
                    if settings.deterrence_min_prob > 0.0 and float(seq_prob.detach()) < float(settings.deterrence_min_prob):
                        supervised_term = seq_sum * 0.0
                    else:
                        clamped_prob = torch.clamp(seq_prob, max=1.0 - 1e-6)
                        supervised_term = (-torch.log1p(-clamped_prob) / token_count) * weight_term
                else:
                    if settings.supervised_max_seq_logprob is not None:
                        seq_sum = torch.clamp(seq_sum, max=float(settings.supervised_max_seq_logprob))
                    supervised_term = -(seq_sum / token_count) * weight_term
                supervised_loss = supervised_term * supervised_scale
                loss = supervised_loss
                components["supervised"] = supervised_loss
                chunk_supervised += float(supervised_term.detach()) * supervised_scale
                if reference is not None:
                    delta = reference.to(logprobs.device) - logprobs
                    kl_term = torch.exp(delta) - delta - 1.0
                    kl_loss = settings.beta_kl * float(multiplicity) * reduce(kl_term) * kl_scale
                    loss = loss + kl_loss
                    if diagnostics is not None:
                        components["kl"] = kl_loss
            else:
                # The reference pass runs first, with no autograd graph alive while
                # the adapter is switched (gradient checkpointing recomputes the
                # forward during backward with whatever adapter is active then).
                reference = reference_logprobs(row).detach() if settings.beta_kl > 0.0 else None
                logprobs = completion_logprobs(
                    model, row, use_logits_to_keep=settings.use_logits_to_keep, temperature=settings.temperature
                )
                sampler_old = None
                if row.sampling_logprobs is not None and len(row.sampling_logprobs) == int(logprobs.shape[0]):
                    sampler_old = torch.tensor(list(row.sampling_logprobs), dtype=logprobs.dtype, device=logprobs.device)
                check.record(logprobs, sampler_old, weight=multiplicity)
                if training_old is not None and training_old[chunk[position]] is not None:
                    clip_old = training_old[chunk[position]].to(device=logprobs.device, dtype=logprobs.dtype)
                else:
                    clip_old = sampler_old
                # Against the baseline of ``clip_reference`` in every step, so the report shows the gap the
                # first step would have clipped on (numerical only: the model has not moved).  A one-step
                # update that ran no baseline pass has nothing to compare with.
                if settings.clip_ratio is not None and not (own_first_step and training_old is None
                                                            and settings.clip_reference == "training"):
                    clip_check.record(
                        logprobs,
                        clip_old,
                        weight=multiplicity,
                        advantage=0.0 if row.lifecycle_only else float(row.advantage),
                        dual_clip_ratio=settings.dual_clip_ratio,
                    )
                if own_first_step and chunk_index == 0:
                    clip_old = logprobs.detach()
                # A lifecycle-only row has no policy term; a preservation row keeps
                # its zero-advantage term, as before, outside the policy normalization.
                policy_term = None
                if not row.lifecycle_only:
                    policy_term = _policy_term(
                        logprobs, clip_old, float(row.advantage), settings.clip_ratio, torch,
                        dual_clip_ratio=settings.dual_clip_ratio,
                    )
                lifecycle_term = None
                if row.lifecycle_term:
                    lifecycle_term = _policy_term(
                        logprobs, clip_old, float(row.lifecycle_term), settings.clip_ratio, torch,
                        dual_clip_ratio=settings.dual_clip_ratio,
                    )
                if reference is not None:
                    delta = reference.to(logprobs.device) - logprobs
                    kl_term = torch.exp(delta) - delta - 1.0
                loss = logprobs.new_zeros(())
                if policy_term is not None:
                    loss = loss + reduce(policy_term) * policy_scale
                    chunk_policy += float(reduce(policy_term).detach()) * policy_scale
                    if diagnostics is not None and float(row.advantage) != 0.0:  # a zero advantage gives a zero gradient
                        components["policy"] = reduce(policy_term) * policy_scale
                if lifecycle_term is not None:
                    lifecycle_scale = 1.0 / max(1, weight["lifecycle_rows"])
                    loss = loss + lifecycle_term.mean() * lifecycle_scale
                    chunk_lifecycle += float(lifecycle_term.mean().detach()) * lifecycle_scale
                    if diagnostics is not None:
                        components["lifecycle"] = lifecycle_term.mean() * lifecycle_scale
                if kl_term is not None:
                    kl_loss = settings.beta_kl * float(multiplicity) * reduce(kl_term) * kl_scale
                    loss = loss + kl_loss
                    if diagnostics is not None:
                        components["kl"] = kl_loss
            # Report-only: the row's own gradient, as it joins the step's sum, read by the gradient log.
            on_row = (lambda gradients, row=row: gradient_log.add_row(row, gradients)) if gradient_log is not None else None
            if diagnostics is not None:
                norm, clipped, finite = _diagnosed_row_backward(loss, components if settings.diagnostic_components else {},
                                                                parameters, bound, diagnostics, torch, bounded=settings.bounds_rows,
                                                                row=row, on_row=on_row)
                diagnostics.record_row(chunk[position], row, norm=norm, clipped=clipped, dropped=not finite, logprobs=logprobs)
            elif settings.bounds_rows:
                _bounded_row_backward(loss, parameters, bound, torch, row=row, on_row=on_row)
            else:
                loss.backward()
            if kl_term is not None:
                chunk_kl += float(multiplicity) * float(kl_term.mean().detach()) / max(1, chunk_row_multiplicity)
                if auxiliary is not None:
                    # The historical 'kl' is a row mean. Keep the actual
                    # objective's token weights and beta in the new report.
                    base_kl_loss += float(kl_loss.detach())
            done = position + 1
            if checkpoint is not None and (
                (done < len(chunk) and done % checkpoint.every_rows == 0)
                or (auxiliary is not None and done == len(chunk))
            ):
                _save_partial(checkpoint, model, optimizer,
                              state_base={**_state_base(rows, chunks, chunk_index, policy_losses, kls, grad_norms,
                                                        lifecycle_losses, supervised_losses),
                                          "row_grad_norms": list(row_summaries),
                                          "partial_row_norms": {"norms": list(bound.norms), "clipped": bound.clipped,
                                                                "dropped": bound.dropped},
                                          "on_policy_checks": list(check_summaries),
                                          "partial_on_policy": check.state(),
                                          "clip_checks": list(clip_summaries),
                                          "partial_clip": clip_check.state(),
                                          **({"partial_base_kl_loss": base_kl_loss} if auxiliary is not None else {}),
                                          **extra_state,
                                          **({"partial_diagnostics": diagnostics.partial_state()} if diagnostics is not None else {})},
                              rows_done=done, partial_policy=chunk_policy, partial_kl=chunk_kl,
                              partial_lifecycle=chunk_lifecycle, partial_supervised=chunk_supervised, previous=state,
                              components={
                                  **(diagnostics.component_payload([name for name, _parameter in _named_trainable(model)])
                                     if diagnostics is not None else {}),
                                  **(gradient_log.partial_payload() if gradient_log is not None else {}),
                              } or None)
                state = checkpoint.load_state()
        if chunk_index == 0 and settings.max_on_policy_log_ratio is not None:
            gap = check.summary()
            mean_gap = gap.get("mean_abs_log_ratio")
            if gap["rows_without_record"] or mean_gap is None or mean_gap > float(settings.max_on_policy_log_ratio):
                raise RuntimeError(
                    "the first optimizer step is not on policy: mean absolute log-ratio between the recomputed and the "
                    f"recorded sampling log-probabilities {mean_gap} (limit {settings.max_on_policy_log_ratio}), "
                    f"{gap['rows_without_record']} rows without a record; decision tokens: {gap['uncertain_tokens']} "
                    f"with mean gap {gap['uncertain_mean_abs_log_ratio']}. The update was not applied."
                )
        if auxiliary is not None:
            result = dict(auxiliary.apply(model, roots=tuple(root_chunks[chunk_index]),
                                          chunk_count=len(chunks), chunk_index=chunk_index))
            # Keep the in-memory and resumed reports identical, including
            # conversion of immutable coefficient tuples to JSON arrays.
            result = json.loads(json.dumps(result, allow_nan=False))
        # A block can contain only auxiliary targets, or nothing at all. Do
        # not advance Adam's moments on an empty block, even with zero buffers.
        stepped = bool(chunk) or any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in parameters)
        grad_norm = 0.0
        post_norm = 0.0
        if stepped:
            if diagnostics is not None:
                diagnostics.before_step(parameters)
            # Read before the global clip scales the gradient in place.
            step_sketch = gradient_log.sketch([parameter.grad for parameter in parameters]) if gradient_log is not None else None
            grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, settings.max_grad_norm,
                                                            error_if_nonfinite=auxiliary is not None))
            if gradient_log is not None:
                gradient_log.close_step(step_sketch, grad_norm=grad_norm, rows=len(chunk))
            if auxiliary is not None:
                clip_norms = {}
                for p in parameters:
                    if p.grad is not None:
                        clip_norms.setdefault(p.device, []).append(torch.linalg.vector_norm(p.grad.detach().float()))
                post_norm = math.hypot(*(float(torch.linalg.vector_norm(torch.stack(ns))) for ns in clip_norms.values()))
            optimizer.step()
            if diagnostics is not None:
                diagnostic_steps.append(diagnostics.summary(rows, parameters, grad_norm=grad_norm))
            policy_losses.append(chunk_policy)
            kls.append(chunk_kl)
            lifecycle_losses.append(chunk_lifecycle)
            supervised_losses.append(chunk_supervised)
            grad_norms.append(grad_norm)
            if settings.bounds_rows:
                row_summaries.append(bound.summary())
            check_summaries.append(check.summary())
            if settings.clip_ratio is not None:
                clip_summaries.append(clip_check.summary())
        if auxiliary is not None:
            auxiliary_steps.append({
                "chunk_index": chunk_index, "stepped": stepped, "result": result,
                "base_counts": dict(weight), "base_kl_loss": base_kl_loss,
                "base_loss": chunk_policy + chunk_lifecycle + base_kl_loss,
                "pre_clip_norm": grad_norm, "post_clip_norm": post_norm,
            })
        if checkpoint is not None:
            if gradient_log is not None:
                # Written before the state that names it, like the step's weights and optimizer.
                checkpoint.directory.mkdir(parents=True, exist_ok=True)
                log_file = f"{GRADIENT_LOG_PREFIX}{chunk_index + 1}.pt"
                gradient_log.save(checkpoint.directory / log_file)
                extra_state["gradient_log_file"] = log_file
            _save_step(checkpoint, model, optimizer, rows=rows, chunks=chunks, completed=chunk_index + 1,
                       policy_losses=policy_losses, kls=kls, grad_norms=grad_norms, row_summaries=row_summaries,
                       check_summaries=check_summaries, clip_summaries=clip_summaries, extra_state=extra_state,
                       lifecycle_losses=lifecycle_losses, supervised_losses=supervised_losses)
            state = checkpoint.load_state()
            if gradient_log is not None:
                for stale in checkpoint.directory.glob(f"{GRADIENT_LOG_PREFIX}*.pt"):
                    if stale.name != extra_state["gradient_log_file"]:
                        stale.unlink(missing_ok=True)
        if progress is not None:
            progress({
                "optimizer_step": len(grad_norms),
                **({"auxiliary": auxiliary_steps[-1]} if auxiliary is not None else {}),
                "rows": len(chunk),
                "completion_tokens": tokens,
                "policy_loss": chunk_policy,
                "kl": chunk_kl,
                "lifecycle_loss": chunk_lifecycle,
                "lifecycle_rows": weight["lifecycle_rows"],
                "supervised_loss": chunk_supervised,
                "supervised_rows": weight["supervised_rows"],
                "grad_norm": grad_norm,
                "row_grad_norms": row_summaries[-1] if stepped and settings.bounds_rows else None,
                "on_policy_check": check_summaries[-1] if stepped else None,
                "clip_check": clip_summaries[-1] if stepped and clip_summaries else None,
                "movement": diagnostic_steps[-1].get("movement") if stepped and diagnostics is not None else None,
                "elapsed_seconds": time.perf_counter() - started,
            })
    model.eval()
    mean_advantage = sum(row.advantage for row in rows) / len(rows)
    if gradient_log is not None and gradient_log_path is not None:
        gradient_log.save(gradient_log_path)
    return UpdateReport(
        contract=UPDATE_CONTRACT,
        rows=len(rows),
        completion_tokens=sum(chunk_tokens),
        optimizer_steps=len(grad_norms),
        policy_loss=policy_losses,
        kl=kls,
        grad_norm=grad_norms,
        mean_advantage=float(mean_advantage),
        seconds=time.perf_counter() - started,
        settings=settings.as_dict(),
        resumed_from=resumed_from,
        row_grad_norms=row_summaries,
        on_policy_check=check_summaries,
        policy_rows=sum(1 for row in rows if row.policy_row),
        preservation_rows=sum(1 for row in rows if row.preservation),
        clip_check=clip_summaries,
        lifecycle_loss=lifecycle_losses,
        lifecycle_rows=sum(1 for row in rows if row.lifecycle_term and not row.supervised),
        supervised_loss=supervised_losses,
        supervised_rows=sum(1 for row in rows if row.supervised),
        split_groups=_split_groups(rows, chunks),
        row_accounting=accounting,
        fresh_optimizer=fresh,
        planned_steps=planned,
        batch_digest=digest,
        diagnostics=[dict(item) for item in diagnostic_steps],
        auxiliary={**auxiliary_plan, "steps": auxiliary_steps} if auxiliary_plan is not None else None,
        gradient_log=gradient_log.summary() if gradient_log is not None else None,
    )


def _policy_term(
    logprobs: Any,
    old_logprobs: Any | None,
    advantage: float,
    clip_ratio: float | None,
    torch_module: Any,
    *,
    dual_clip_ratio: float | None = None,
) -> Any:
    """Per-token policy loss: the plain on-policy term, or the (optionally dual-)clipped PPO surrogate.

    The surrogate needs both a clip and the row's recorded sampling
    log-probabilities; ``min(r A, clip(r) A)`` with ``r`` the per-token
    ratio, and ``max(min(r A, clip(r) A), c A)`` for ``A < 0`` when
    ``dual_clip_ratio = c`` is set.  At ``r = 1`` its gradient is ``A`` times
    the score, the plain term's gradient, so a first optimizer step is the
    same either way.  A clip without a record is refused: a silent fall-back
    to the plain term would train an unclipped step the caller believes is
    clipped.
    """

    if clip_ratio is None:
        return -(advantage * logprobs)
    if old_logprobs is None:
        raise ValueError("clip_ratio is set but the row carries no clip baseline")
    ratio = torch_module.exp(logprobs - old_logprobs)
    clipped = torch_module.clamp(ratio, 1.0 - float(clip_ratio), 1.0 + float(clip_ratio))
    surrogate = torch_module.minimum(ratio * advantage, clipped * advantage)
    if dual_clip_ratio is not None and float(advantage) < 0.0:
        floor = logprobs.new_tensor(float(dual_clip_ratio) * float(advantage))
        surrogate = torch_module.maximum(surrogate, floor)
    return -surrogate


def _bounded_row_backward(
    loss: Any, parameters: Sequence[Any], bound: RowGradientBound, torch_module: Any, *, row: TrainingRow | None = None,
    on_row: Callable[[Sequence[Any]], None] | None = None,
) -> None:
    """Backpropagate one row alone, clip its gradient to the row bound and add it to the step's sum.

    The step's accumulated gradient is held aside while the row's own
    gradient is computed, so the row's norm is measured on its own; a row
    whose norm is not finite contributes nothing.  ``on_row`` is shown the
    row's gradient as it joins the sum (report-only readers).
    """

    held = [parameter.grad for parameter in parameters]
    for parameter in parameters:
        parameter.grad = None
    loss.backward()
    limit = bound.bound_for(row)
    norm = float(torch_module.nn.utils.clip_grad_norm_(parameters, max_norm=limit if limit is not None else float("inf")))
    finite = math.isfinite(norm)
    bound.record(norm, clipped=bool(finite and limit is not None and norm > limit), dropped=not finite)
    if on_row is not None and finite:
        on_row([parameter.grad for parameter in parameters])
    for parameter, previous in zip(parameters, held):
        row_gradient = parameter.grad if finite else None
        if previous is None:
            parameter.grad = row_gradient
        elif row_gradient is None:
            parameter.grad = previous
        else:
            parameter.grad = previous.add_(row_gradient)


def _diagnosed_row_backward(
    loss: Any, components: Mapping[str, Any], parameters: Sequence[Any], bound: RowGradientBound, diagnostics: StepDiagnostics,
    torch_module: Any, *, bounded: bool, row: TrainingRow | None = None,
    on_row: Callable[[Sequence[Any]], None] | None = None,
) -> tuple[float, bool, bool]:
    """One row's backward pass in a step with diagnostics; returns the row's norm, whether it was clipped, whether it was finite.

    The step's gradient is built exactly as :func:`_bounded_row_backward`
    builds it: the row's gradient of ``loss`` alone, clipped to the row bound
    (to nothing without one), added to the step's sum.  The split by loss
    term is extra: every term but the last is backpropagated once more on
    the retained graph and scaled as the bound scaled the row, and the last
    is what remains of the row's gradient, so the parts add up to the row and
    a row with one term costs no extra pass.
    """

    held = [parameter.grad for parameter in parameters]
    for parameter in parameters:
        parameter.grad = None
    names = [name for name, term in components.items() if term is not None and getattr(term, "requires_grad", False)]
    loss.backward(retain_graph=len(names) > 1)
    limit = bound.bound_for(row) if bounded else None
    norm = float(torch_module.nn.utils.clip_grad_norm_(parameters, max_norm=limit if limit is not None else float("inf")))
    finite = math.isfinite(norm)
    clipped = bool(finite and limit is not None and norm > limit)
    bound.record(norm, clipped=clipped, dropped=not finite)
    row_total = [parameter.grad for parameter in parameters]
    if finite and names:
        # The factor clip_grad_norm_ applied to the row.
        scale = min(1.0, float(limit) / (norm + 1e-6)) if limit is not None else 1.0
        remainder = [None if gradient is None else gradient.detach().clone() for gradient in row_total]
        parts: dict[str, list[Any]] = {}
        for index, name in enumerate(names[:-1]):
            for parameter in parameters:
                parameter.grad = None
            components[name].backward(retain_graph=index < len(names) - 2)
            part: list[Any] = []
            for position, parameter in enumerate(parameters):
                gradient = parameter.grad
                if gradient is not None:
                    gradient = gradient.detach().mul(scale)
                    if remainder[position] is not None:
                        remainder[position].sub_(gradient)
                part.append(gradient)
            parts[name] = part
        parts[names[-1]] = remainder
        diagnostics.add_components(parts)
    if on_row is not None and finite:
        on_row(row_total)
    for parameter, previous, gradient in zip(parameters, held, row_total):
        row_gradient = gradient if finite else None
        if previous is None:
            parameter.grad = row_gradient
        elif row_gradient is None:
            parameter.grad = previous
        else:
            parameter.grad = previous.add_(row_gradient)
    return norm, clipped, finite


def _named_trainable(model: Any) -> list[tuple[str, Any]]:
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]


def _state_base(rows, chunks, chunk_index, policy_losses, kls, grad_norms, lifecycle_losses=(), supervised_losses=()) -> dict[str, Any]:
    return {
        "contract": UPDATE_CONTRACT,
        "row_count": len(rows),
        "chunk_count": len(chunks),
        "completed_chunks": int(chunk_index),
        "policy_losses": list(policy_losses),
        "kls": list(kls),
        "lifecycle_losses": list(lifecycle_losses),
        "supervised_losses": list(supervised_losses),
        "grad_norms": list(grad_norms),
    }


#: The clip baseline of a preempted training pass, resumed by the next incarnation of the update.
PARTIAL_BASELINE_FILE = "old_logprobs.partial.pt"
#: The gradient log's completed steps in an update's checkpoint: ``gradient_log_<steps>.pt``, named by ``state.json``.
GRADIENT_LOG_PREFIX = "gradient_log_"


def _save_tensors(path: Path, payload: Any, torch_module: Any) -> None:
    """Write ``payload`` with ``torch.save`` through a temporary file, so a preemption leaves no half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch_module.save(payload, temporary)
    publish(temporary, path)


def _partial_baseline(checkpoint: UpdateCheckpoint | None, rows: Sequence[TrainingRow], torch_module: Any,
                      digest: str | None = None) -> list[Any]:
    """The rows of the clip baseline that a preempted training pass persisted, checked against ``rows``
    (their number, their completion lengths and, where the file records one, the batch digest)."""
    if checkpoint is None or not (checkpoint.directory / PARTIAL_BASELINE_FILE).is_file():
        return []
    payload = torch_module.load(checkpoint.directory / PARTIAL_BASELINE_FILE, map_location="cpu")
    saved = list(payload.get("logprobs") or []) if isinstance(payload, Mapping) else []
    if (
        not isinstance(payload, Mapping)
        or int(payload.get("rows", -1)) != len(rows)
        or len(saved) > len(rows)
        or any(
            (entry is not None) if rows[index].supervised else (entry is None or len(entry) != rows[index].completion_tokens)
            for index, entry in enumerate(saved)
        )
        or (digest is not None and payload.get("batch_digest") and str(payload["batch_digest"]) != digest)
    ):
        raise RuntimeError("the partial clip baseline was written for a different batch of rows")
    return saved


def _save_partial(checkpoint, model, optimizer, *, state_base, rows_done, partial_policy, partial_kl, previous,
                  partial_lifecycle=0.0, partial_supervised=0.0, components=None) -> None:
    import torch

    checkpoint.directory.mkdir(parents=True, exist_ok=True)
    name = f"grads_c{state_base['completed_chunks']}_r{rows_done}.pt"
    temporary = checkpoint.directory / (name + ".tmp")
    payload = {key: parameter.grad.detach().cpu() for key, parameter in _named_trainable(model) if parameter.grad is not None}
    # The diagnostics' split of the same gradient travels in the same file, under keys no parameter has.
    payload.update(components or {})
    torch.save(payload, temporary)
    publish(temporary, checkpoint.directory / name)
    previous = previous or {}
    optimizer_file = previous.get("optimizer_file")
    if "auxiliary_plan" in state_base and not optimizer_file:
        # A first-block interruption can precede the first model checkpoint
        # but still depend on Adam moments carried from the previous round.
        optimizer_file = "optimizer_initial.pt"
        _save_tensors(checkpoint.directory / optimizer_file, optimizer.state_dict(), torch)
    _commit_state(checkpoint, {
        **state_base,
        "chunk_rows_done": int(rows_done),
        "partial_policy": float(partial_policy),
        "partial_kl": float(partial_kl),
        "partial_lifecycle": float(partial_lifecycle),
        "partial_supervised": float(partial_supervised),
        "grads_file": name,
        "model_dir": previous.get("model_dir"),
        "optimizer_file": optimizer_file,
    })


def _save_step(checkpoint, model, optimizer, *, rows, chunks, completed, policy_losses, kls, grad_norms, row_summaries=(),
               check_summaries=(), clip_summaries=(), extra_state=None, lifecycle_losses=(), supervised_losses=()) -> None:
    import torch

    checkpoint.directory.mkdir(parents=True, exist_ok=True)
    model_dir = f"step_{completed}"
    temporary_dir = checkpoint.directory / (model_dir + ".tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    checkpoint.save_model(model, temporary_dir)
    final_dir = checkpoint.directory / model_dir
    if final_dir.exists():
        shutil.rmtree(final_dir)
    temporary_dir.rename(final_dir)
    optimizer_file = f"optimizer_{completed}.pt"
    temporary = checkpoint.directory / (optimizer_file + ".tmp")
    torch.save(optimizer.state_dict(), temporary)
    publish(temporary, checkpoint.directory / optimizer_file)
    _commit_state(checkpoint, {
        **_state_base(rows, chunks, completed, policy_losses, kls, grad_norms, lifecycle_losses, supervised_losses),
        "row_grad_norms": list(row_summaries),
        "partial_row_norms": {},
        "on_policy_checks": list(check_summaries),
        "partial_on_policy": {},
        "clip_checks": list(clip_summaries),
        "partial_clip": {},
        "chunk_rows_done": 0,
        "partial_policy": 0.0,
        "partial_kl": 0.0,
        "partial_lifecycle": 0.0,
        "partial_supervised": 0.0,
        "grads_file": None,
        "model_dir": model_dir,
        "optimizer_file": optimizer_file,
        **dict(extra_state or {}),
    })


__all__ = [
    "AuxiliaryUpdate",
    "CHUNKINGS",
    "COMPONENTS",
    "LOSS_NORMALIZATIONS",
    "OnPolicyCheck",
    "StepDiagnostics",
    "batch_digest",
    "decision_summary",
    "row_accounting",
    "row_kind",
    "REFERENCE_ADAPTER",
    "RowGradientBound",
    "TRAINED_ADAPTER",
    "UPDATE_CONTRACT",
    "UpdateCheckpoint",
    "UpdateReport",
    "UpdateSettings",
    "build_optimizer",
    "completion_logprobs",
    "load_optimizer_state",
    "optimizer_steps_taken",
    "peft_reference_logprobs",
    "plan_digest",
    "policy_gradient_update",
    "save_optimizer_state",
]
