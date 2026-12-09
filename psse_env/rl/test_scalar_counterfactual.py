"""G-R scalar routing, conditional loss, root weighting and optimizer recovery."""
from __future__ import annotations

import copy
import json
import math
from dataclasses import replace

import pytest

from . import test_update as tiny
from .rows import build_step_row
from .scalar_counterfactual import (
    ScalarGroup, ScalarUpdate, group_terms, read_calibration, scalar_role, stream_group,
)
from .update import UpdateCheckpoint, UpdateSettings, policy_gradient_update


def group(root="a", state=0, values=(-.1, .92, -.5)):
    rows = [build_step_row(root=root, sample_index=2003, step=state+1, advantage=0., supervised=True,
                           lifecycle_term=1., prompt_ids=[1, 2+state], completion_ids=ids, max_length=32)
            for ids in ([4, 5], [4, 7, 5], [8, 5])]
    return ScalarGroup(root, state, rows, [-2., -3., -5.], values)


def test_scalar_roles_include_small_losses_and_better_alternatives():
    assert scalar_role([]) is None
    assert scalar_role([.99]) is None
    assert scalar_role([.1, .54]) is None
    assert scalar_role([.1, .55]) == "improve"
    assert scalar_role([.55, .55]) is None
    assert scalar_role([.55, .9]) == "preserve"
    assert scalar_role([.55, math.nextafter(.55, 0.)]) == "preserve"
    assert scalar_role([0., -.1], threshold=0.) == "preserve"
    with pytest.raises(ValueError, match="non-finite"):
        scalar_role([.91, float("nan")])


def test_group_records_validate_candidates_and_freeze_inputs():
    g = group()
    record = json.loads(json.dumps(g.record()))
    assert ScalarGroup.from_record(record).record() == record
    with pytest.raises(ValueError, match="metadata"):
        ScalarGroup.from_record(dict(record, targets=[1., 0., 0.]))
    with pytest.raises(ValueError, match="duplicate"):
        replace(g, rows=[g.rows[0], g.rows[0], g.rows[1]])
    with pytest.raises(ValueError, match="one prompt"):
        replace(g, rows=[replace(g.rows[0], input_ids=[2, 1, 4, 5]), *g.rows[1:]])
    with pytest.raises(ValueError, match="ineligible"):
        replace(g, returns=[.1]*3)
    with pytest.raises(ValueError, match="duplicate"):
        ScalarUpdate(["a"], [g, g])
    with pytest.raises(ValueError, match="inconsistent"):
        ScalarUpdate(["a"], [g, group(state=1, values=(.9, .83, -.2))])
    with pytest.raises(ValueError, match="missing frozen"):
        ScalarUpdate(["a"], [g], allow_calibration=False)


def test_same_formula_in_both_channels_and_finite_difference():
    g = group()
    h = replace(g, returns=tuple(x+1. for x in g.returns))
    assert (g.kind, h.kind) == ("improve", "preserve")
    assert h.targets() == pytest.approx(g.targets(), abs=1e-14)
    for current in ([-5., -1., -3.], [-1000., -2., -1002.]):
        terms = group_terms(g, current)
        assert sum(terms["coefficients"]) == pytest.approx(0., abs=1e-14)
        assert terms["coefficients"] == pytest.approx(group_terms(h, current)["coefficients"])
        for j, c in enumerate(terms["coefficients"]):
            a, b = current.copy(), current.copy()
            a[j] += 1e-5
            b[j] -= 1e-5
            fd = (group_terms(g, a)["loss"] - group_terms(g, b)["loss"]) / 2e-5
            assert c == pytest.approx(fd, abs=1e-7)


def test_preservation_can_redistribute_to_an_alternative():
    # The scalar tilt can favor even a below-threshold alternative over its
    # previous mass if another candidate has a much worse return.
    g = replace(group(), eta=.5, returns=(.95, -.30, -.90), old_logps=tuple(map(math.log, [.01, .35, .64])))
    result = group_terms(g, g.old_logps)
    assert g.kind == "preserve"
    assert result["target"][1] > .52 and result["coefficients"][1] < 0.
    better = replace(g, returns=(.90, .96, .95))
    assert better.targets()[0] < .01


def reference(model, g):
    """Independent direct joint autograd, including the full unequal-length calls."""
    import torch

    scores = []
    for row in g.rows:
        ids = row.input_ids
        ll = model.table[ids[:-1]].log_softmax(-1)
        scores.append(ll[torch.arange(len(ids)-1), ids[1:]][-row.completion_tokens:].sum())
    z = torch.stack(scores).double()
    old = torch.tensor(g.old_logps, dtype=torch.double)
    q = (old + torch.tensor(g.returns, dtype=torch.double)/g.eta).softmax(0)
    loss = -(q * z.log_softmax(0)).sum()
    return float(loss.detach()), torch.autograd.grad(loss, model.table)[0]


@pytest.mark.parametrize("values", [(-.1, .92, -.5), (.91, .95, -.3)])
def test_stream_equals_full_group_autograd(values):
    torch = pytest.importorskip("torch")
    model = tiny._TinyLM()
    g = group(values=values)
    loss, grad = reference(model, g)
    result = stream_group(model, g, scale=1.7)
    assert result["loss"] == pytest.approx(loss, abs=1e-6)
    assert result["max_recompute_delta"] == 0.
    torch.testing.assert_close(model.table.grad, grad*1.7, atol=1e-6, rtol=1e-6)


def test_small_nonzero_coefficients_reach_backward():
    torch = pytest.importorskip("torch")
    model = tiny._TinyLM()
    g = group(values=(.95, .95 - 1e-7, .95 + 1e-7))
    assert g.eta == .25
    with torch.no_grad():
        from .update import completion_logprobs
        z = tuple(float(completion_logprobs(model, r).sum()) for r in g.rows)
    g = replace(g, old_logps=z)
    _, grad = reference(model, g)
    c = stream_group(model, g)["coefficients"]
    assert 0 < max(map(abs, c)) < 1e-6
    assert math.fsum(c) == pytest.approx(0., abs=1e-20)
    assert torch.count_nonzero(model.table.grad)
    torch.testing.assert_close(model.table.grad, grad, atol=1e-13, rtol=1e-4)


def draw():
    return [group(), group(state=1, values=(-.1, .3, .6)), group("b"), group("c", values=(.88, .87, .89))]


def test_per_root_then_channel_means_with_disjoint_chunks():
    torch = pytest.importorskip("torch")
    model = tiny._TinyLM()
    groups = draw()
    update = ScalarUpdate(["a", "b", "c", "d"], groups, weights=dict(lambda_I=.4, lambda_P=.7))
    expected = [reference(model, g) for g in groups]
    coefs = [.4/4, .4/4, .4/2, .7]
    assert update.counts == {"I": 2, "P": 1} and update.state_counts == {"I": 3, "P": 1}
    losses, grads = [], []
    for j, roots in enumerate([("a", "c"), ("b",), ("d",)]):
        model.table.grad = torch.ones_like(model.table)
        result = update.apply(model, roots=roots, chunk_count=3, chunk_index=j)
        if j == 0:
            assert [term["scale"] for term in result["groups"]] == [.75, .75, 3.]
        losses.append(result["auxiliary_loss"])
        grads.append(model.table.grad - 1.)
    assert losses[-1] == 0.
    assert sum(losses)/3 == pytest.approx(sum(c*loss for c, (loss, _) in zip(coefs, expected)), abs=1e-6)
    torch.testing.assert_close(sum(grads)/3, sum(c*g for c, (_, g) in zip(coefs, expected)),
                               atol=1e-6, rtol=1e-6)


def test_fixed_return_twins_ignore_unrelated_metadata_including_gradients():
    torch = pytest.importorskip("torch")
    original = draw()
    twin = copy.deepcopy(original)
    for g in twin:
        for i, row in enumerate(g.rows):
            row.decision = {"private_audit": {"annotation": i % 2, "outcome": "changed"}}
            row.advantage = float(i+10)
            row.lifecycle_term = float(i+20)
    assert [g.record() for g in original] == [g.record() for g in twin]
    def apply(groups):
        model = tiny._TinyLM()
        model.table.grad = torch.ones_like(model.table)
        update = ScalarUpdate(["a", "b", "c"], groups)
        report = update.apply(model, roots=update.roots, chunk_count=1, chunk_index=0)
        return update.digest, report, model.table.grad
    digest, report, grad = apply(original)
    other, twin_report, twin_grad = apply(twin)
    assert digest == other and report == twin_report
    assert torch.equal(grad, twin_grad)


def test_missing_channel_stops_auto_calibration_without_damaging_base():
    torch = pytest.importorskip("torch")
    model = tiny._TinyLM()
    model.table.grad = torch.ones_like(model.table)
    update = ScalarUpdate(["a"], [group()])
    with pytest.raises(ValueError, match="calibrate P"):
        update.apply(model, roots=["a"], chunk_count=1, chunk_index=0)
    assert torch.equal(model.table.grad, torch.ones_like(model.table))


def test_calibration_protocol_preserves_original_digest_and_rejects_invalid_ratios(tmp_path):
    roots = ("a", "b", "c")
    path = tmp_path / "calibration.json"
    original = ScalarUpdate(roots, draw(), calibration_path=path)
    # Captured from the frozen 31d6b08 implementation with these inputs.
    assert original.digest == "5aedb48f77acbdecee6ef9f1ad46b56c3be1f2d343a1fdde50cc03c318e19df0"
    assert ScalarUpdate(roots, draw(), improve_ratio=.30).digest != original.digest
    original._freeze(dict(base=1., I=2., P=3.))
    assert read_calibration(path)["sha256"] == "77b825a3c85522354af063aabc498499493f90b77dffcf784c1f9ce098456fbc"
    for invalid in (True, "0.30", None, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="improve_ratio"):
            ScalarUpdate(roots, draw(), improve_ratio=invalid)
    with pytest.raises(ValueError, match="automatic"):
        ScalarUpdate(roots, draw(), improve_ratio=.30, weights=dict(lambda_I=.1, lambda_P=.2))
    with pytest.raises(ValueError, match="automatic"):
        ScalarUpdate(roots, [], arm="A", improve_ratio=.30)


@pytest.mark.parametrize("ratio", [.20, .30])
def test_real_optimizer_calibration_preemption_and_frozen_resume(tmp_path, ratio):
    torch = pytest.importorskip("torch")
    roots = ("a", "b", "c")
    rows = [tiny._group_row(r, i, [1, 2], [3+i], advantage)
            for r in roots for i, advantage in enumerate((1., -1.))]
    settings = UpdateSettings(chunk_by="group", optimizer_steps=1, seed=7, loss_normalization="dapo",
                              learning_rate=.01, max_grad_norm=.5, max_row_grad_norm=.01)
    def step(hook, cp=None, model=None):
        if model is None:
            model = tiny._TinyLM()
        report = policy_gradient_update(model, rows, settings, checkpoint=cp, auxiliary=hook)
        return model.table.detach(), report.auxiliary

    baseline, _ = step(ScalarUpdate(roots, [], arm="A"))
    zero, _ = step(ScalarUpdate(roots, draw(), weights=dict(lambda_I=0., lambda_P=0.)))
    assert torch.equal(baseline, zero)
    expected, report = step(ScalarUpdate(roots, draw(), improve_ratio=ratio))
    assert report["steps"][0]["result"]["weighted_norm_ratios"] == pytest.approx(dict(I=ratio, P=.10))
    path = tmp_path / "calibration.json"
    cp = UpdateCheckpoint(tmp_path / "checkpoint", tiny._save_tiny, every_rows=2)
    def build(**kwargs):
        return ScalarUpdate(roots, draw(), calibration_path=path, improve_ratio=ratio, **kwargs)
    hook = build()
    apply = hook.apply
    def stop(*args, **kwargs):
        apply(*args, **kwargs)
        raise tiny._Preempted("before optimizer step")
    hook.apply = stop
    with pytest.raises(tiny._Preempted):
        step(hook, cp)
    assert path.exists() and read_calibration(path)["weights"] == hook.weights
    assert read_calibration(path).get("improve_ratio", .20) == ratio
    other = .30 if ratio == .20 else .20
    for first in (True, False):
        with pytest.raises(ValueError, match="improve_ratio changed"):
            ScalarUpdate(roots, draw(), calibration_path=path, improve_ratio=other, allow_calibration=first)
    assert build().digest == hook.digest
    got, resumed = step(build(), cp)
    assert torch.equal(got, expected) and resumed["steps"] == report["steps"]
    _, final = step(build(), cp, tiny._load_tiny(cp.model_dir()))
    assert final == resumed
    assert build(allow_calibration=False, identity="next").weights == hook.weights
    with pytest.raises(ValueError, match="identity"):
        build(calibration_identity="different seed")
    with pytest.raises(ValueError, match="inputs changed"):
        build(identity="different batch")
    changed = read_calibration(path)
    changed["weights"]["lambda_P"] += .1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="checksum"):
        build()
