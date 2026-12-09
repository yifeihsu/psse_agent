"""G-R: conditional full-call cross entropy using only scalar replay returns.

A group contains one prompt and the original call followed by comparable alternatives.
Both channels use the same frozen exponential tilt. Channel membership changes only
the normalization and calibrated coefficient. No call is treated as an on-policy draw.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .counterfactual import _cos, _digest, _dropout_off, _lse, _norm, _prob, _take, _write_calibration
from .rows import TrainingRow

DEFAULT_ETA = 0.25
DEFAULT_IMPROVE_RATIO = 0.20


def scalar_role(returns: Sequence[float], threshold: float = .55) -> str | None:
    """Classify on the comparable set, with the original trajectory at index zero."""
    if not math.isfinite(threshold) or not all(math.isfinite(v) for v in returns):
        raise ValueError("non-finite scalar return or threshold")
    if len(returns) < 2:
        return None
    own = returns[0]
    if own < threshold:
        return "improve" if max(returns) >= threshold else None
    return "preserve" if any(v != own for v in returns[1:]) else None


@dataclass(frozen=True)
class ScalarGroup:
    root: str
    state: int
    rows: Sequence[TrainingRow]
    old_logps: Sequence[float]
    returns: Sequence[float]
    eta: float = DEFAULT_ETA
    threshold: float = .55

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "old_logps", tuple(map(float, self.old_logps)))
        object.__setattr__(self, "returns", tuple(map(float, self.returns)))
        if not self.root or self.state < 0 or not math.isfinite(self.eta) or self.eta <= 0:
            raise ValueError("invalid scalar group root, state or temperature")
        if len(self.rows) != len(self.old_logps) or len(self.rows) != len(self.returns):
            raise ValueError("candidate arrays have different lengths")
        if not all(math.isfinite(x) and x <= 0. for x in self.old_logps):
            raise ValueError("expected finite unforced full-call log probabilities")
        if scalar_role(self.returns, self.threshold) is None:
            raise ValueError("ineligible scalar group")
        prompt, seen = None, set()
        for row in self.rows:
            count = row.completion_tokens
            cut = len(row.input_ids) - count
            if (row.root != self.root or row.prompt_truncated or row.prompt_digest_matches is False
                    or cut <= 0 or count <= 0 or row.completion_mask != [0]*cut + [1]*count
                    or any(len(v) != len(row.input_ids) for v in row.model_record().values())):
                raise ValueError("invalid scalar group prompt or completion")
            prefix = (row.input_ids[:cut], row.attention_mask[:cut],
                      {k: v[:cut] for k, v in row.side_inputs.items()})
            if prompt is not None and prompt != prefix:
                raise ValueError("full-call group must use one prompt")
            prompt = prefix
            suffix = tuple(row.input_ids[cut:])
            if suffix in seen:
                raise ValueError("duplicate complete call")
            seen.add(suffix)

    @property
    def kind(self) -> str:
        role = scalar_role(self.returns, self.threshold)
        assert role is not None  # established at construction
        return role

    def targets(self) -> tuple[float, ...]:
        shift = max(self.returns)
        return _prob([z + (v - shift) / self.eta for z, v in zip(self.old_logps, self.returns)])

    def record(self) -> dict:
        # Serialize model tensors explicitly. Unrelated TrainingRow annotations
        # cannot affect either the target or the checkpoint identity.
        rows = [dict(sample_index=r.sample_index, step=r.step, input_ids=r.input_ids,
                     attention_mask=r.attention_mask, labels=r.labels, completion_mask=r.completion_mask,
                     side_inputs=r.side_inputs) for r in self.rows]
        return dict(root=self.root, state=self.state, kind=self.kind, rows=rows,
                    old_logps=list(self.old_logps), returns=list(self.returns),
                    eta=self.eta, threshold=self.threshold, targets=list(self.targets()))

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> ScalarGroup:
        data = dict(record)
        kind, targets = data.pop("kind"), data.pop("targets")
        data["rows"] = [TrainingRow(root=data["root"], advantage=0., supervised=True, lifecycle_term=1., **row)
                        for row in data["rows"]]
        group = cls(**data)
        if kind != group.kind or tuple(targets) != group.targets():
            raise ValueError("scalar group metadata disagrees with frozen scores")
        return group


def group_terms(group: ScalarGroup, logps: Sequence[float]) -> dict:
    """True conditional CE and its derivative in each student's full-call score."""
    z = tuple(map(float, logps))
    if len(z) != len(group.rows) or not all(map(math.isfinite, z)):
        raise ValueError("invalid student scores")
    prior, q, r = _prob(group.old_logps), group.targets(), _prob(z)
    total = _lse(z)
    loss = math.fsum(t * (total - s) for t, s in zip(q, z))
    coeff = [p - t for p, t in zip(r, q)]
    # Use the zero-sum identity for the largest component to retain tiny
    # opposing terms when the dominant probabilities both round to one.
    largest = max(range(len(z)), key=lambda j: max(r[j], q[j]))
    coeff[largest] = -math.fsum(c for j, c in enumerate(coeff) if j != largest)
    return dict(root=group.root, state=group.state, kind=group.kind, returns=list(group.returns),
                old_logps=list(group.old_logps), current_logps=list(z), prior=list(prior),
                target=list(q), student=list(r), loss=loss, coefficients=coeff, log_candidate_mass=total)


def stream_group(model, group: ScalarGroup, *, scale: float = 1.) -> dict:
    """Hold one graph at a time. Replay random masks and preserve the base RNG."""
    import torch
    from .update import completion_logprobs

    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with _dropout_off(model), torch.random.fork_rng(devices=devices):
        rng, scores = [], []
        with torch.no_grad():
            for row in group.rows:
                rng.append((torch.get_rng_state(), [torch.cuda.get_rng_state(d) for d in devices]))
                scores.append(float(completion_logprobs(model, row).sum()))
        terms = group_terms(group, scores)
        gap = 0.
        for row, old, c, (cpu, cuda) in zip(group.rows, scores, terms["coefficients"], rng):
            if not c or not scale:
                continue
            torch.set_rng_state(cpu)
            for d, state in zip(devices, cuda):
                torch.cuda.set_rng_state(state, d)
            score = completion_logprobs(model, row).sum()
            gap = max(gap, abs(float(score.detach()) - old))
            (score * (scale * c)).backward()
            del score
    return dict(terms, scale=scale, max_recompute_delta=gap)


def _weights(values):
    if set(values) != {"lambda_I", "lambda_P"} or any(
            isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError("expected finite nonnegative lambda_I and lambda_P")
    return {k: float(v) for k, v in values.items()}


def _improve_ratio(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("improve_ratio must be finite and positive")
    return float(value)


def _calibrate(norms, improve_ratio):
    for key in ("base", "I", "P"):
        if not math.isfinite(norms[key]) or norms[key] <= 0.:
            raise ValueError(f"cannot calibrate {key}: zero or non-finite norm")
    return _weights({"lambda_I": improve_ratio * norms["base"] / norms["I"],
                     "lambda_P": .10 * norms["base"] / norms["P"]})


def read_calibration(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    checksum = data.pop("sha256", None)
    if checksum != _digest(data) or data.get("version") not in (1, 2) or data.get("arm") != "G-R":
        raise ValueError("invalid G-R calibration version, arm or checksum")
    if ("improve_ratio" in data) != (data["version"] == 2):
        raise ValueError("improve_ratio disagrees with calibration version")
    ratio = _improve_ratio(data.get("improve_ratio", DEFAULT_IMPROVE_RATIO))
    if data["weights"] != _calibrate(data["norms"], ratio):
        raise ValueError("G-R weights disagree with calibration norms")
    return dict(data, sha256=checksum)


class ScalarUpdate:
    """Hook for the base updater, after base gradients and before global clipping.

    Every selected state of a root is in its root's chunk. Divide by the number
    of that root's selected states, then by the round's selected roots for its
    channel. Multiply by the number of chunks so their mean recovers this objective.
    """

    def __init__(self, roots, groups, *, arm="G-R", weights=None, calibration_path=None, identity="",
                 calibration_identity="", allow_calibration=True, improve_ratio=DEFAULT_IMPROVE_RATIO):
        self.arm = arm
        self.improve_ratio = _improve_ratio(improve_ratio)
        if self.improve_ratio != DEFAULT_IMPROVE_RATIO and (arm != "G-R" or weights is not None):
            raise ValueError("custom improve_ratio requires automatic G-R calibration")
        self.roots, self.groups = tuple(roots), tuple(groups)
        if arm not in ("A", "G-R") or (arm == "A" and self.groups):
            raise ValueError("expected G-R or A without candidate groups")
        if arm == "A":
            if weights is not None and any(_weights(weights).values()):
                raise ValueError("A has no auxiliary weights")
            weights = {"lambda_I": 0., "lambda_P": 0.}
        if not self.roots or len(set(self.roots)) != len(self.roots):
            raise ValueError("expected distinct drawn roots")
        if len({(g.root, g.state) for g in self.groups}) != len(self.groups):
            raise ValueError("duplicate scalar root/state")
        if len({(g.eta, g.threshold) for g in self.groups}) > 1:
            raise ValueError("all scalar groups in a round require the same eta and threshold")
        own = {}
        for g in self.groups:
            if g.root not in self.roots or own.setdefault(g.root, g.returns[0]) != g.returns[0]:
                raise ValueError("unknown root or inconsistent original return")
        self.per_root = Counter(g.root for g in self.groups)
        self.counts, self.state_counts = {}, {}
        for key, role in (("I", "improve"), ("P", "preserve")):
            selected = [g.root for g in self.groups if g.kind == role]
            self.counts[key], self.state_counts[key] = len(set(selected)), len(selected)

        self._path = Path(calibration_path) if calibration_path is not None else None
        self._cal_id = calibration_identity
        self.calibration = None
        fixed = _weights(weights) if weights is not None else None
        self.weights = fixed
        if fixed is None:
            if self._path is not None and self._path.exists():
                self.calibration = read_calibration(self._path)
                if self.calibration.get("improve_ratio", DEFAULT_IMPROVE_RATIO) != self.improve_ratio:
                    raise ValueError("G-R calibration improve_ratio changed")
                if self.calibration["calibration_identity"] != calibration_identity:
                    raise ValueError("G-R calibration identity changed")
                self.weights = self.calibration["weights"]
            elif not allow_calibration:
                raise ValueError("missing frozen G-R calibration")
        # Stay stable across first-batch preemption after calibration publication.
        # Later batches bind the already published calibration into their identity.
        self.digest = _digest(dict(**self._calibration_protocol(), arm=self.arm, roots=self.roots, counts=self.counts,
                                   groups=[_digest(g.record()) for g in self.groups], identity=identity,
                                   calibration_identity=calibration_identity, fixed=fixed,
                                   allow_calibration=allow_calibration,
                                   frozen=None if allow_calibration else self.calibration))
        if self.calibration and allow_calibration and self.calibration["initial_digest"] != self.digest:
            raise ValueError("G-R calibration inputs changed on first-batch resume")

    def _calibration_protocol(self):
        # Preserve the original first-batch and checkpoint digests for the 0.20 protocol.
        if self.improve_ratio == DEFAULT_IMPROVE_RATIO:
            return dict(version=1)
        return dict(version=2, improve_ratio=self.improve_ratio)

    def _freeze(self, norms):
        weights = _calibrate(norms, self.improve_ratio)
        data = dict(**self._calibration_protocol(), arm=self.arm, calibration_identity=self._cal_id,
                    initial_digest=self.digest, norms=norms, weights=weights)
        data["sha256"] = _digest(data)
        if self._path is not None:
            _write_calibration(self._path, data)
        self.calibration, self.weights = data, weights

    def apply(self, model, *, roots, chunk_count, chunk_index):
        import torch

        active = set(roots)
        if (len(active) != len(roots) or not active.issubset(self.roots)
                or not 0 <= chunk_index < chunk_count):
            raise ValueError("invalid G-R chunk")
        if self.weights is None and (chunk_count != 1 or active != set(self.roots)):
            raise ValueError("first calibration requires the whole draw in one optimizer chunk")
        params = [p for p in model.parameters() if p.requires_grad]
        base = _take(params)
        reports, grads, losses = [], {}, {}
        scales = {key: chunk_count / max(1, count) for key, count in self.counts.items()}
        try:
            for key, role in (("I", "improve"), ("P", "preserve")):
                parts = []
                for g in self.groups:
                    if g.root in active and g.kind == role:
                        scale = scales[key] / self.per_root[g.root]
                        report = stream_group(model, g, scale=scale)
                        reports.append(report)
                        parts.append(scale * report["loss"])
                losses[key] = math.fsum(parts)
                grads[key] = _take(params)
            norms = dict(base=_norm(base), I=_norm(grads["I"]), P=_norm(grads["P"]))
            if self.weights is None:
                self._freeze(norms)
            cosines = {
                "base_I": _cos(base, grads["I"], norms["base"], norms["I"]),
                "base_P": _cos(base, grads["P"], norms["base"], norms["P"]),
                "I_P": _cos(grads["I"], grads["P"], norms["I"], norms["P"]),
            }
            weighted = {k: self.weights["lambda_" + k] for k in grads}
            ratios = {k: weighted[k] * norms[k] / norms["base"] if norms["base"] else None for k in grads}
            result = dict(arm=self.arm, chunk_index=chunk_index, chunk_count=chunk_count,
                          weights=dict(self.weights), calibration=self.calibration, counts=self.counts,
                          state_counts=self.state_counts, scales=scales, groups=reports, losses=losses,
                          norms=norms, cosines=cosines, weighted_norm_ratios=ratios,
                          auxiliary_loss=math.fsum(weighted[k] * losses[k] for k in grads))
            json.dumps(result, allow_nan=False)
            with torch.no_grad():
                for i, param in enumerate(params):
                    grad = base[i]
                    for key in grads:
                        extra = grads[key][i]
                        if weighted[key] and extra is not None:
                            grad = (extra * weighted[key] if grad is None
                                    else grad.add(extra, alpha=weighted[key]))
                    param.grad = grad
            return result
        except BaseException:
            # Retry starts with the original base gradient, never a partial group.
            for p, old in zip(params, base):
                p.grad = old
            raise
