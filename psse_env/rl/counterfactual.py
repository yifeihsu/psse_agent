"""Conditional supervision on complete alternative calls from a single replayed state.

Candidates never enter the on-policy row list. The optimizer invokes CounterfactualUpdate
after all base rows in a chunk and before global clipping. Only that optimizer steps.
Torch is optional for reading frozen groups and checking the scalar loss formulas.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .checkpoint_files import publish
from .rows import TrainingRow


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _lse(scores: Sequence[float]) -> float:
    high = max(scores)
    return high + math.log(math.fsum(math.exp(s - high) for s in scores))


def _prob(scores: Sequence[float]) -> tuple[float, ...]:
    z = _lse(scores)
    return tuple(math.exp(s - z) for s in scores)


def _log_sigmoid(x: float) -> float:
    return min(x, 0.) - math.log1p(math.exp(-abs(x)))


def _partition(z, solved):
    positive = [a for a, good in zip(z, solved) if good]
    harmful = [a for a, good in zip(z, solved) if not good]
    return _lse(positive), _lse(harmful)


@dataclass(frozen=True)
class CandidateGroup:
    """One root, one zero-based state. Own call first, then deterministic tie order."""

    root: str
    state: int
    kind: str
    rows: Sequence[TrainingRow]
    old_logps: Sequence[float]
    returns: Sequence[float]
    solved: Sequence[bool]
    eta: float = 0.5
    kappa: float = math.log(2.)

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "old_logps", tuple(map(float, self.old_logps)))
        object.__setattr__(self, "returns", tuple(map(float, self.returns)))
        object.__setattr__(self, "solved", tuple(self.solved))
        if not self.root or self.state < 0 or self.kind not in ("hard", "soft", "protect"):
            raise ValueError("invalid candidate root, state or kind")
        n = len(self.rows)
        if any(len(x) != n for x in (self.old_logps, self.returns, self.solved)):
            raise ValueError("candidate arrays have different lengths")
        if any(type(s) is not bool for s in self.solved) or set(self.solved) != {True, False}:
            raise ValueError("both successful and unsuccessful boolean labels are required")
        if self.solved[0] != (self.kind == "protect"):
            raise ValueError("own call must fail for correction and succeed for protection")
        if not all(math.isfinite(v) for v in (*self.old_logps, *self.returns, self.eta, self.kappa)):
            raise ValueError("non-finite candidate inputs")
        if self.eta <= 0 or self.kappa <= 0:
            raise ValueError("eta and kappa must be positive")
        prompt, seen = None, set()
        for row in self.rows:
            count = row.completion_tokens
            cut = len(row.input_ids) - count
            if (row.root != self.root or row.prompt_truncated or row.prompt_digest_matches is False
                    or cut <= 0 or count <= 0 or row.completion_mask != [0]*cut + [1]*count
                    or any(len(v) != len(row.input_ids) for v in row.model_record().values())):
                raise ValueError("invalid candidate row, root or prompt")
            prefix = (row.input_ids[:cut], row.attention_mask[:cut],
                      {k: v[:cut] for k, v in row.side_inputs.items()})
            if prompt is not None and prefix != prompt:
                raise ValueError("candidates must share the same prompt")
            prompt = prefix
            suffix = tuple(row.input_ids[cut:])
            if suffix in seen:
                raise ValueError("duplicate complete candidate")
            seen.add(suffix)

    def targets(self) -> tuple[float, ...]:
        """Frozen D/E distribution or the reference tilt for G (not G's loss)."""
        if self.kind == "hard":
            top = max(v for v, good in zip(self.returns, self.solved) if good)
            index = next(i for i, (v, good) in enumerate(zip(self.returns, self.solved))
                         if good and top - v <= 1e-9)
            return tuple(float(i == index) for i in range(len(self.rows)))
        if self.kind == "soft":
            best = max(self.returns)
            return _prob([z + (v - best) / self.eta for z, v in zip(self.old_logps, self.returns)])
        return _prob([z if good else z - self.kappa for z, good in zip(self.old_logps, self.solved)])

    def record(self) -> dict:
        return dict(root=self.root, state=self.state, kind=self.kind, rows=[asdict(row) for row in self.rows],
                    old_logps=list(self.old_logps), returns=list(self.returns), solved=list(self.solved),
                    eta=self.eta, kappa=self.kappa, targets=list(self.targets()))

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> CandidateGroup:
        data = dict(record)
        targets = data.pop("targets")
        data["rows"] = [TrainingRow(**row) for row in data["rows"]]
        group = cls(**data)
        if tuple(targets) != group.targets():
            raise ValueError("stored candidate targets disagree with frozen inputs")
        return group


def group_terms(group: CandidateGroup, logps: Sequence[float]) -> dict:
    """True loss and detached derivatives w.r.t. full-call log probabilities.

    FP32 model scores are reduced as Python doubles, including tail probabilities.
    The active protection branch uses log odds, including near saturation at one.
    """
    z = tuple(map(float, logps))
    if len(z) != len(group.rows) or not all(map(math.isfinite, z)):
        raise ValueError("invalid student scores")
    q = group.targets()
    r = _prob(z)
    a0, b0 = _partition(group.old_logps, group.solved)
    a, b = _partition(z, group.solved)
    old_odds, odds = b0 - a0, b - a
    u, w = (math.exp(_log_sigmoid(x)) for x in (old_odds, odds))
    report = dict(root=group.root, state=group.state, kind=group.kind, student=r, target=q,
                  old_logps=group.old_logps, current_logps=z, solved=group.solved,
                  old_failure_mass=u, failure_mass=w, log_candidate_mass=_lse(z),
                  top_solved=group.solved[max(range(len(z)), key=z.__getitem__)],
                  success_tv=0.5 * math.fsum(abs(math.exp(zi-a) - math.exp(old-a0))
                                              for zi, old, good in zip(z, group.old_logps, group.solved) if good))
    if group.kind != "protect":
        total = _lse(z)
        loss = math.fsum(t * (total - zi) for t, zi in zip(q, z))
        coeff = tuple(p - t for p, t in zip(r, q))
    else:
        target_odds = old_odds - group.kappa
        log_v, log_safe = _log_sigmoid(target_odds), _log_sigmoid(-target_odds)
        v, safe = math.exp(log_v), math.exp(log_safe)
        loss = excess = 0.
        if odds > target_odds:
            # sigma(odds) - sigma(target_odds), stable even when both round to 1.
            excess = w * safe * (-math.expm1(target_odds - odds))
            loss = max(0., v * (log_v - _log_sigmoid(odds)) + safe * (log_safe - _log_sigmoid(-odds)))
        coeff = tuple(-excess * math.exp(zi-a) if good else excess * math.exp(zi-b)
                      for zi, good in zip(z, group.solved))
        report.update(target_failure_mass=v, excess=excess, active=odds > target_odds)
    return dict(report, loss=loss, coefficients=coeff)


@contextmanager
def _dropout_off(model):
    # Keep training mode on the transformer so gradient checkpointing stays enabled.
    import torch
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.modules.dropout._DropoutNd) and m.training]
    try:
        for m in dropouts:
            m.training = False
        yield
    finally:
        for m in dropouts:
            m.training = True


def stream_group(model, group: CandidateGroup, *, scale: float = 1.) -> dict:
    """Add the exact first derivative, retaining only one candidate graph at a time."""
    import torch
    from .update import completion_logprobs

    # Also replay RNG for functional dropout. Auxiliary work must not advance
    # the base RNG (different arms process different numbers of candidates).
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with _dropout_off(model), torch.random.fork_rng(devices=devices):
        rng, scores = [], []
        with torch.no_grad():
            for row in group.rows:
                rng.append((torch.get_rng_state(), [torch.cuda.get_rng_state(d) for d in devices]))
                scores.append(float(completion_logprobs(model, row).sum()))
        result = group_terms(group, scores)
        max_delta = 0.
        for row, score, c, (cpu, cuda) in zip(group.rows, scores, result["coefficients"], rng):
            if not scale or not c:
                continue
            torch.set_rng_state(cpu)
            for d, state in zip(devices, cuda):
                torch.cuda.set_rng_state(state, d)
            logp = completion_logprobs(model, row).sum()
            max_delta = max(max_delta, abs(float(logp.detach()) - score))
            (logp * (scale * c)).backward()
            del logp
    return dict(result, scale=scale, max_recompute_delta=max_delta)

def _checked_weights(weights, arm):
    if set(weights) != {"lambda_I", "lambda_P"}:
        raise ValueError("weights require lambda_I and lambda_P")
    values = {k: float(v) for k, v in weights.items()}
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError("non-finite or negative auxiliary weight")
    if (arm != "G" and values["lambda_P"]) or (arm == "A" and values["lambda_I"]):
        raise ValueError("weight for an inactive objective")
    return values


def _calibrate(arm, norms, shared):
    for component in ("base", "E", "P") if arm == "G" else ("base", "E"):
        if not math.isfinite(norms[component]) or norms[component] <= 0:
            raise ValueError(f"cannot calibrate {component}: zero or non-finite gradient norm")
    return _checked_weights({
        "lambda_I": shared if shared is not None else 0.20 * norms["base"] / norms["E"],
        "lambda_P": 0.10 * norms["base"] / norms["P"] if arm == "G" else 0.,
    }, arm)


def read_calibration(path: str | Path) -> dict:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    checksum = record.pop("sha256", None)
    if checksum != _digest(record) or record.get("version") != 1:
        raise ValueError("invalid calibration file version or checksum")
    if record["weights"] != _calibrate(record["arm"], record["norms"], record["shared_lambda_i"]):
        raise ValueError("calibration weights disagree with saved norms")
    return dict(record, sha256=checksum)


def _write_calibration(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
        publish(Path(name), path)
    finally:
        Path(name).unlink(missing_ok=True)


def _take(parameters):
    """Transfer ownership of existing gradients without cloning trainable adapters."""
    result = [p.grad for p in parameters]
    for p in parameters:
        p.grad = None
    return result


def _dot(left, right):
    # Keep parameters on their respective devices. Synchronize once per device.
    import torch
    totals = {}
    for x, y in zip(left, right):
        if x is not None and y is not None:
            d = torch.dot(x.float().reshape(-1), y.float().reshape(-1)).double()
            totals[d.device] = totals.get(d.device, 0.) + d
    result = math.fsum(float(v) for v in totals.values())
    if not math.isfinite(result):
        raise ValueError("non-finite gradient dot product")
    return result


def _norm(g):
    return math.sqrt(_dot(g, g))


def _cos(x, y, nx, ny):
    return _dot(x, y) / (nx * ny) if nx and ny else None


class CounterfactualUpdate:
    """Auxiliary channel invoked once per complete base chunk, before global clipping.

    Pass the full draw (also roots with no base rows). Each group belongs to exactly
    one chunk by root. Calibration uses the single first optimizer chunk, then its
    per-arm file is reused across all later iterations with allow_calibration=False.
    """

    def __init__(self, roots, groups, *, arm, weights=None, calibration_path=None, identity="",
                 calibration_identity="", allow_calibration=True, shared_lambda_i=None):
        self.roots = tuple(roots)
        self.groups = tuple(groups)
        self.arm = arm
        if arm not in ("A", "D", "E", "G"):
            raise ValueError("unknown counterfactual arm")
        if len(set(self.roots)) != len(self.roots) or not self.roots:
            raise ValueError("expected distinct drawn roots")
        if len({g.root for g in self.groups}) != len(self.groups):
            raise ValueError("at most one group per root")
        allowed = {"A": (), "D": ("hard",), "E": ("soft",), "G": ("soft", "protect")}[arm]
        if any(g.root not in self.roots or g.kind not in allowed for g in self.groups):
            raise ValueError("candidate group is outside the draw or incompatible with arm")
        self.counts = {"I": sum(g.kind != "protect" for g in self.groups),
                       "P": sum(g.kind == "protect" for g in self.groups)}
        if shared_lambda_i is not None:
            if (weights is not None or arm not in ("D", "G") or not math.isfinite(shared_lambda_i)
                    or shared_lambda_i <= 0):
                raise ValueError("shared_lambda_i must be positive for D or G without fixed weights")
        self._path = Path(calibration_path) if calibration_path is not None else None
        self._shared = shared_lambda_i
        self._cal_id = calibration_identity
        self.calibration = None
        if arm == "A" and weights is None:
            weights = {"lambda_I": 0., "lambda_P": 0.}
        self.weights = None if weights is None else _checked_weights(weights, arm)
        fixed = self.weights
        if fixed is None:
            if self._path is not None and self._path.exists():
                record = read_calibration(self._path)
                if (record["arm"] != arm or record["calibration_identity"] != calibration_identity
                        or record["shared_lambda_i"] != shared_lambda_i):
                    raise ValueError("calibration identity, arm or shared coefficient changed")
                self.calibration = record
                self.weights = record["weights"]
            elif not allow_calibration:
                raise ValueError("missing frozen weights after the calibration iteration")
        self.digest = _digest(dict(version=1, arm=arm, roots=self.roots, counts=self.counts,
                                   groups=[_digest(g.record()) for g in self.groups],
                                   identity=identity, calibration_identity=calibration_identity,
                                   shared_lambda_i=shared_lambda_i, allow_calibration=allow_calibration,
                                   fixed=fixed, frozen=None if allow_calibration else self.calibration))
        if self.calibration and allow_calibration and self.calibration["initial_digest"] != self.digest:
            raise ValueError("first-batch candidate data changed since calibration")

    def _freeze(self, norms):
        weights = _calibrate(self.arm, norms, self._shared)
        record = dict(version=1, arm=self.arm, calibration_identity=self._cal_id,
                      initial_digest=self.digest, shared_lambda_i=self._shared, norms=norms, weights=weights)
        record["sha256"] = _digest(record)
        if self._path is not None:
            _write_calibration(self._path, record)
        self.calibration = record
        self.weights = weights

    def apply(self, model, *, roots, chunk_count, chunk_index):
        import torch

        active = set(roots)
        if (len(active) != len(roots) or not active.issubset(self.roots)
                or not 0 <= chunk_index < chunk_count):
            raise ValueError("invalid counterfactual chunk")
        calibrating = self.weights is None
        if calibrating and (chunk_count != 1 or active != set(self.roots)):
            raise ValueError("first calibration requires the entire draw in one optimizer chunk")
        params = [p for p in model.parameters() if p.requires_grad]
        base = _take(params)
        groups = [g for g in self.groups if g.root in active]
        scale = {k: chunk_count / max(1, n) for k, n in self.counts.items()}
        reports = []
        losses, grads = {}, {}
        try:
            for key in ("I", "P"):
                selected = [g for g in groups if (g.kind == "protect") == (key == "P")]
                terms = [stream_group(model, g, scale=scale[key]) for g in selected]
                reports.extend(terms)
                losses[key] = math.fsum(t["loss"] * scale[key] for t in terms)
                grads[key] = _take(params)
            norms = dict(base=_norm(base), I=_norm(grads["I"]), P=_norm(grads["P"]))
            if calibrating:
                e_norm = norms["I"]
                if self.arm == "D":
                    # D updates with hard targets but uses the matched E scale.
                    for g in groups:
                        stream_group(model, replace(g, kind="soft"), scale=scale["I"])
                    e_norm = _norm(_take(params))
                self._freeze(dict(base=norms["base"], E=e_norm, P=norms["P"]))
            cosines = {
                "base_I": _cos(base, grads["I"], norms["base"], norms["I"]),
                "base_P": _cos(base, grads["P"], norms["base"], norms["P"]),
                "I_P": _cos(grads["I"], grads["P"], norms["I"], norms["P"]),
            }
            weighted = {k: self.weights["lambda_" + k] for k in ("I", "P")}
            ratios = {k: weighted[k] * norms[k] / norms["base"] if norms["base"] else None for k in weighted}
            report = dict(arm=self.arm, chunk_index=chunk_index, chunk_count=chunk_count,
                          weights=dict(self.weights), calibration=self.calibration, counts=self.counts,
                          scales=scale, groups=reports, losses=losses, norms=norms, cosines=cosines,
                          weighted_norm_ratios=ratios, auxiliary_loss=sum(weighted[k]*losses[k] for k in weighted))
            # Fresh and resumed reports must have identical JSON value types.
            report = json.loads(json.dumps(report, allow_nan=False))
            with torch.no_grad():
                for i, param in enumerate(params):
                    grad = base[i]
                    for k in ("I", "P"):
                        extra = grads[k][i]
                        if weighted[k] and extra is not None:
                            grad = (extra * weighted[k] if grad is None
                                    else grad.add(extra, alpha=weighted[k]))
                    param.grad = grad
            return report
        except BaseException:
            # A preempted candidate is never a partial base gradient on retry.
            for p, old in zip(params, base):
                p.grad = old
            raise
