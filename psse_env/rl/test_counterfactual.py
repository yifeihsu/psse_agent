"""Independent loss, exact streamed gradient and optimizer-hook checks for A/D/E/G."""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from .counterfactual import CandidateGroup, CounterfactualUpdate, group_terms, read_calibration, stream_group
from .rows import build_step_row


def group(kind="soft", root="i", old=(-2., -1., -3.)):
    rows = [build_step_row(root=root, sample_index=-1, step=1, advantage=0., prompt_ids=[0, 1],
                           completion_ids=ids, max_length=16) for ids in ([2, 3], [2, 4], [5, 3, 4])]
    labels = (True, False, True) if kind == "protect" else (False, True, True)
    return CandidateGroup(root, 0, kind, rows, old, [-.3, .91, .92], labels)


def test_record_ties_and_input_checks():
    hard = replace(group("hard"), returns=(2., .9, .9 + 1e-10))
    assert hard.targets() == (0., 1., 0.)  # higher failing utility and near-tied second success
    info = json.loads(json.dumps(hard.record()))
    assert CandidateGroup.from_record(info) == hard
    with pytest.raises(ValueError, match="targets"):
        CandidateGroup.from_record(dict(info, targets=[0., 0., 1.]))
    with pytest.raises(ValueError, match="duplicate"):
        replace(hard, rows=[hard.rows[0], hard.rows[0], hard.rows[1]])
    with pytest.raises(ValueError, match="both"):
        replace(hard, solved=[False]*3)
    with pytest.raises(ValueError, match="same prompt"):
        replace(hard, rows=[replace(hard.rows[0], input_ids=[1, 1, 2, 3]), *hard.rows[1:]])
    with pytest.raises(ValueError, match="finite"):
        replace(hard, old_logps=[-1., -2., float("-inf")])
    soft = replace(hard, kind="soft", returns=(0., 0., 0.))
    assert group_terms(soft, soft.old_logps)["coefficients"] == (0., 0., 0.)
    assert replace(soft, returns=(5., 5., 5.)).targets() == soft.targets()


@pytest.mark.parametrize("kind", ["hard", "soft", "protect"])
def test_coefficients_finite_difference_and_tail(kind):
    g = group(kind)
    for z in [(-1., -1.5, -2.), (-2., -20., -1.), (-1000., -1., -1002.), (-1., -1000., -2.)]:
        terms = group_terms(g, z)
        assert sum(terms["coefficients"]) == pytest.approx(0., abs=2e-13)
        for j, c in enumerate(terms["coefficients"]):
            h = 1e-5
            a, b = list(z), list(z)
            a[j] += h
            b[j] -= h
            fd = (group_terms(g, a)["loss"] - group_terms(g, b)["loss"]) / (2*h)
            assert c == pytest.approx(fd, abs=1e-7)
    if kind == "protect":
        assert group_terms(g, (-2., -20., -1.))["loss"] == 0.


def test_protection_threshold_and_first_gradient():
    g = group("protect")
    init = group_terms(g, g.old_logps)
    assert init["coefficients"] == pytest.approx([r-t for r, t in zip(init["student"], g.targets())])
    u = init["old_failure_mass"]
    assert init["target_failure_mass"] == pytest.approx(u / (2-u))
    for shift in (-.1, -1e-7, 0., 1e-7, .1):
        z = (-2., -1. - g.kappa + shift, -3.)
        result = group_terms(g, z)
        if shift <= 0:
            assert result["loss"] == pytest.approx(0., abs=1e-15)
            assert result["coefficients"] == pytest.approx([0.]*3, abs=1e-15)
        else:
            assert result["loss"] > 0.
            assert result["coefficients"][1] > 0.
    tiny = replace(g, old_logps=(-80., -1., -81.))
    assert group_terms(tiny, tiny.old_logps)["coefficients"][1] > 0.  # both masses round to one


def tiny_model():
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.linspace(-.5, .4, 36).reshape(6, 6))
            self.drop = torch.nn.Dropout(.5)
            self.spare = torch.nn.Parameter(torch.ones(1))
            self.calls = []

        def forward(self, input_ids, **kwargs):
            self.calls.append((self.training, self.drop.training, torch.is_grad_enabled()))
            return SimpleNamespace(logits=self.drop(self.table[input_ids]))
    return Model()


def reference(model, g):
    """Direct autograd with all candidates alive and the scalar objective, no manual weights."""
    import torch

    z = []
    for row in g.rows:
        ids = row.input_ids
        ll = model.table[ids[:-1]].log_softmax(-1)
        chosen = ll[torch.arange(len(ids)-1), ids[1:]]
        z.append(chosen[-row.completion_tokens:].sum())
    z = torch.stack(z).double()
    old = torch.tensor(g.old_logps, dtype=torch.double)
    if g.kind == "protect":
        failed = ~torch.tensor(g.solved)
        u = old.softmax(0)[failed].sum()
        v = u / (2-u)
        w = z.softmax(0)[failed].sum()
        loss = (v*(v/w).log() + (1-v)*((1-v)/(1-w)).log()) if w > v else w*0
    else:
        target = (torch.tensor([0., 0., 1.]) if g.kind == "hard"
                  else (old + torch.tensor(g.returns, dtype=torch.double)/g.eta).softmax(0))
        loss = -(target * z.log_softmax(0)).sum()
    return float(loss.detach()), torch.autograd.grad(loss, model.table)[0]


@pytest.mark.parametrize("kind", ["hard", "soft", "protect"])
def test_two_pass_equals_joint_autograd(kind):
    model = tiny_model()
    import torch

    g = group(kind, old=(-2., -3., -4.))
    expected_loss, grad = reference(model, g)
    result = stream_group(model, g, scale=2.4)
    assert result["loss"] == pytest.approx(expected_loss, abs=1e-6)
    torch.testing.assert_close(model.table.grad, grad*2.4, atol=1e-6, rtol=1e-6)
    assert result["max_recompute_delta"] == 0.
    assert model.calls == [(True, False, False)]*3 + [(True, False, True)]*3
    assert model.training and model.drop.training
    assert model.spare.grad is None


def test_functional_dropout_rng_replayed_and_isolated():
    model = tiny_model()
    import torch

    forward = model.forward

    def noisy(**kwargs):
        out = forward(**kwargs)
        out.logits = torch.nn.functional.dropout(out.logits, .3, training=model.training)
        return out

    model.forward = noisy
    before = torch.get_rng_state()
    report = stream_group(model, group())
    assert report["max_recompute_delta"] == 0.
    assert torch.equal(torch.get_rng_state(), before)
    assert model.training and model.drop.training


def run(update, model, roots=None, n=1, i=0):
    return update.apply(model, roots=update.roots if roots is None else roots, chunk_count=n, chunk_index=i)


def test_round_denominators_and_base_retained():
    model = tiny_model()
    import torch

    i, j, p = group(), group(root="j"), group("protect", "p", (-2., -3., -4.))
    roots = ("i", "j", "p", "none")
    obj = CounterfactualUpdate(roots, [i, j, p], arm="G", weights=dict(lambda_I=.2, lambda_P=.1))
    li, gi = reference(model, i)
    lp, gp = reference(model, p)
    model.table.grad = torch.ones_like(gi)
    result = run(obj, model, ("i", "p"), 3)
    assert result["scales"] == {"I": 1.5, "P": 3.}
    assert result["auxiliary_loss"] == pytest.approx(.2*1.5*li + .1*3*lp)
    torch.testing.assert_close(model.table.grad, 1. + .2*1.5*gi + .1*3*gp)
    model.zero_grad(set_to_none=True)
    empty = run(obj, model, ("none",), 3, 1)
    assert empty["auxiliary_loss"] == 0. and model.table.grad is None
    last = run(obj, model, ("j",), 3, 2)
    assert (result["losses"]["I"] + last["losses"]["I"]) / 3 == pytest.approx(li)
    assert result["losses"]["P"] / 3 == pytest.approx(lp)


def test_calibration_shared_resume_and_changed_inputs(tmp_path):
    model = tiny_model()
    import torch

    roots = ["i", "p"]
    soft, p = group(), group("protect", "p", (-2., -3., -4.))
    def apply(obj):
        model.table.grad = torch.ones_like(model.table)
        return run(obj, model)

    e = CounterfactualUpdate(roots, [soft], arm="E")
    re = apply(e)
    assert re["weighted_norm_ratios"]["I"] == pytest.approx(.2)
    assert re["weighted_norm_ratios"]["P"] == 0.
    d = CounterfactualUpdate(roots, [replace(soft, kind="hard")], arm="D")
    rd = apply(d)
    assert rd["weights"] == re["weights"]
    assert rd["norms"]["I"] != re["norms"]["I"]
    path = tmp_path / "calibration.json"
    options = dict(arm="G", calibration_path=path, calibration_identity="seed", shared_lambda_i=.123)
    g = CounterfactualUpdate(roots, [soft, p], **options)
    rg = apply(g)
    assert rg["weights"]["lambda_I"] == .123
    assert rg["weighted_norm_ratios"]["P"] == pytest.approx(.1)
    saved = read_calibration(path)
    assert saved == rg["calibration"]
    resumed = CounterfactualUpdate(roots, [soft, p], **options)
    assert resumed.digest == g.digest and resumed.weights == g.weights
    assert apply(resumed) == rg
    later = CounterfactualUpdate(roots, [], allow_calibration=False, **options)
    assert later.weights == g.weights and later.digest != g.digest
    with pytest.raises(ValueError, match="changed"):
        CounterfactualUpdate(roots, [soft], **options)
    with pytest.raises(ValueError, match="changed"):
        CounterfactualUpdate(roots, [soft, p], **dict(options, shared_lambda_i=.124))
    saved["weights"]["lambda_I"] += .1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="checksum"):
        CounterfactualUpdate(roots, [soft, p], **options)


def test_zero_overrides_and_failed_calibration_are_non_destructive():
    model = tiny_model()
    import torch

    update = CounterfactualUpdate(["i"], [group()], arm="E", weights=dict(lambda_I=0., lambda_P=0.))
    run(update, model)
    assert model.table.grad is None
    auto = CounterfactualUpdate(["i"], [group()], arm="E")
    with pytest.raises(ValueError, match="calibrate base"):
        run(auto, model)
    assert model.table.grad is None
    model.table.grad = torch.ones_like(model.table)
    before = model.table.grad.clone()
    with pytest.raises(ValueError, match="calibrate E"):
        run(CounterfactualUpdate(["i"], [], arm="E"), model)
    torch.testing.assert_close(before, model.table.grad)
    with pytest.raises(ValueError, match="missing frozen"):
        CounterfactualUpdate(["i"], [group()], arm="E", allow_calibration=False)
