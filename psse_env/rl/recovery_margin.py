"""R1-B. Stop increasing the score once a successful call beats every failing alternative.

The only labels are frozen terminal scalar returns. Compute the exact squared
hinge subgradient on one hard pair per active state. Recompute the winning rows
individually, with the same RNG, to bound long-context activation memory.
"""
from __future__ import annotations

import json
import math
from collections import Counter

from .counterfactual import _cos, _digest, _dropout_off, _norm, _take

VERSION = "recovery_margin_v1"
MARGIN = math.log(2.)
RATIO = .25
THRESHOLD = .55


def terms(returns, scores):
    if len(returns) != len(scores) or not all(math.isfinite(v) for v in (*returns, *scores)):
        raise ValueError("expected matching finite scores and returns")
    good = [i for i, v in enumerate(returns) if v >= THRESHOLD]
    bad = [i for i, v in enumerate(returns) if v < THRESHOLD]
    if not good or not bad:
        raise ValueError("need both high and low returns")
    # First occurrence wins ties. A valid subgradient of the active maximum.
    pos, neg = (max(indices, key=scores.__getitem__) for indices in (good, bad))
    gap = scores[pos] - scores[neg]
    shortfall = max(0., MARGIN - gap)
    return dict(pos=pos, neg=neg, gap=gap, shortfall=shortfall, loss=shortfall**2)


def stream_margin(model, group, scale):
    import torch
    from .update import completion_logprobs

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid state weight")
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with _dropout_off(model), torch.random.fork_rng(devices=devices):
        scores, rng = [], []
        with torch.no_grad():
            for row in group.rows:
                rng.append((torch.get_rng_state(), [torch.cuda.get_rng_state(d) for d in devices]))
                scores.append(float(completion_logprobs(model, row).float().sum()))
        t = terms(group.returns, scores)
        delta = 0.
        if t["shortfall"]:
            for i, sign in ((t["pos"], -1.), (t["neg"], 1.)):
                cpu, gpu = rng[i]
                torch.set_rng_state(cpu)
                for d, state in zip(devices, gpu):
                    torch.cuda.set_rng_state(state, d)
                z = completion_logprobs(model, group.rows[i]).float().sum()
                delta = max(delta, abs(float(z.detach()) - scores[i]))
                (z * (scale * sign * 2. * t["shortfall"])).backward()
                del z
        return dict(t, root=group.root, state=group.state, kind=group.kind, scale=scale,
                    scores=scores, max_recompute_delta=delta)


class MarginUpdate:
    """One additive gradient, bounded relative to the pre-global-clip GRPO gradient.

    Each label direction gets half the auxiliary mass when both are represented.
    Average states within root, then roots within direction. Fixed root scheduling
    distributes the resulting batch mean over optimizer chunks. The initial
    multiplier is calibrated once, written durably and can only be capped down.
    """
    def __init__(self, roots, groups, *, identity, read_initial, save_initial):
        self.roots = tuple(roots)
        self.groups = tuple(groups)
        self.weights = dict(ratio_cap=RATIO, margin=MARGIN)
        self.digest = _digest(dict(version=VERSION, threshold=THRESHOLD, weights=self.weights,
                                   identity=identity, roots=self.roots,
                                   groups=[_digest(g.record()) for g in self.groups]))
        if not self.roots or len(set(self.roots)) != len(self.roots):
            raise ValueError("invalid draw")
        self.per_root = Counter()
        seen = set()
        for g in self.groups:
            if g.root not in self.roots or g.threshold != THRESHOLD or (g.root, g.state) in seen:
                raise ValueError("unknown root, threshold mismatch or duplicate state")
            terms(g.returns, g.old_logps)
            self.per_root[g.kind, g.root] += 1
            seen.add((g.root, g.state))
        self.counts = Counter(role for role, _root in self.per_root)
        self.read_initial, self.save_initial = read_initial, save_initial

    def apply(self, model, *, roots, chunk_count, chunk_index):
        import torch

        if not 0 <= chunk_index < chunk_count or not set(roots) <= set(self.roots):
            raise ValueError("unknown optimizer chunk")
        params = [p for p in model.parameters() if p.requires_grad]
        base = _take(params)
        try:
            details = []
            for g in self.groups:
                if g.root in roots:
                    scale = chunk_count / (len(self.counts) * self.counts[g.kind] * self.per_root[g.kind, g.root])
                    details.append(stream_margin(model, g, scale))
            aux = _take(params)
            b, c = _norm(base), _norm(aux)
            initial = self.read_initial()
            if b and c:
                cap = RATIO * b / c
                if initial is None:
                    initial = self.save_initial(cap, chunk_index, b, c)
                if not math.isfinite(initial) or initial <= 0.:
                    raise ValueError("invalid initial multiplier")
                weight = min(initial, cap)
            else:
                weight = 0.
            ratio = c * weight / b if b else 0.
            angle = _cos(base, aux, b, c)
            loss = math.fsum(x["loss"] * x["scale"] for x in details)
            result = dict(arm="R1-B", chunk_index=chunk_index, weights=self.weights,
                          initial_multiplier=initial, multiplier=weight, groups=details,
                          raw_loss=loss, auxiliary_loss=loss * weight, base_norm=b,
                          auxiliary_norm=c, ratio=ratio, cosine=angle,
                          active=sum(x["shortfall"] > 0 for x in details))
            json.dumps(result, allow_nan=False)
            if ratio > RATIO + 1.e-9:
                raise ValueError("gradient bound violated")
            with torch.no_grad():
                for p, gb, gc in zip(params, base, aux):
                    if gc is not None and weight:
                        p.grad = gc * weight if gb is None else gb.add(gc, alpha=weight)
                    else:
                        p.grad = gb
            return result
        except BaseException:
            for p, old in zip(params, base):
                p.grad = old
            raise
