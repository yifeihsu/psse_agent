"""The update's two additions for the RL plan of 2026-11-28 (its sections 4.1 and 4.3), on the tiny bigram model.

The worse-branch term: a row whose call a fork measured as worse than the model's own is pushed down with a
gradient of ``weight * pi / N`` times the call's score, where ``pi`` is the probability the model gives the whole
call.  The dual clip: a sampled token with a negative advantage that has become far more probable than when it was
sampled has a constant term.  Without such rows and without the setting, an update is what it was.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from psse_env.rl.integrity import update_integrity
from psse_env.rl.rows import build_step_row
from psse_env.rl.update import (
    WORSE_BRANCH_MIN_TERM,
    StepSums,
    UpdateCheckpoint,
    UpdateSettings,
    _policy_term,
    batch_digest,
    completion_logprobs,
    policy_gradient_update,
    row_accounting,
    row_kind,
)

try:
    import torch

    from psse_env.rl.test_update import _GradRecorder, _Preempted, _TinyLM, _group_row, _load_tiny, _save_tiny, _with_record
except Exception:  # pragma: no cover - torch is optional for the pure-Python tests
    torch = None

GROUPS = {"supervised_normalization": "groups"}


def _worse(root: str, prompt, completion, weight: float, *, branch: int = 0, step: int = 1):
    """A worse-branch row: the forced call ``completion`` on ``prompt`` cost its episode ``weight``."""
    return build_step_row(root=root, sample_index=3000 + branch, step=step, advantage=0.0, prompt_ids=prompt,
                          completion_ids=completion, max_length=64, lifecycle_term=weight, supervised=True, worse_branch=True)


def _taught(root: str, prompt, completion, weight: float, *, step: int = 1):
    """A fork row: the forced call ``completion`` on ``prompt`` gained its episode ``weight``."""
    return build_step_row(root=root, sample_index=2000, step=step, advantage=0.0, prompt_ids=prompt, completion_ids=completion,
                          max_length=64, lifecycle_term=weight, supervised=True)


def _gradient(rows, model=None, **settings):
    model = model if model is not None else _TinyLM()
    recorder = _GradRecorder(model)
    report = policy_gradient_update(model, rows, UpdateSettings(learning_rate=0.1, optimizer_steps=1, max_grad_norm=1e6,
                                                                **{**GROUPS, **settings}), optimizer=recorder)
    return recorder.grad, report


def _probability(model, row) -> float:
    return float(completion_logprobs(model, row).sum().exp())


@unittest.skipIf(torch is None, "torch is not installed")
class WorseBranchTermTests(unittest.TestCase):
    def test_a_worse_branch_row_is_a_supervised_row_of_its_own_kind(self) -> None:
        row = _worse("r", [1, 2, 3], [4, 5], 0.5)
        self.assertEqual((row.supervised, row.worse_branch, row.policy_row, row.advantage, row.sampling_logprobs),
                         (True, True, False, 0.0, None))
        self.assertEqual((row_kind(row), row_kind(_taught("r", [1, 2, 3], [4, 5], 0.5))), ("worse_branch", "supervised"))
        # The digest tells the two apart: a checkpoint of one batch cannot continue on the other.
        self.assertNotEqual(batch_digest([row]), batch_digest([_taught("r", [1, 2, 3], [4, 5], 0.5)]))
        # It is refused with what a supervised row is refused with, and never without being one.
        for bad in (dict(supervised=False), dict(lifecycle_term=0.0), dict(lifecycle_term=-0.5), dict(advantage=1.0),
                    dict(sampling_probabilities=[0.5, 0.5]), dict(preservation=True), dict(lifecycle_only=True)):
            options = {"lifecycle_term": 0.5, "supervised": True, "advantage": 0.0, **bad}
            with self.assertRaises(ValueError, msg=str(bad)):
                build_step_row(root="r", sample_index=3000, step=1, prompt_ids=[1, 2, 3], completion_ids=[4, 5], max_length=64,
                               worse_branch=True, **options)

    def test_the_gradient_is_the_weight_times_the_calls_probability_times_its_mean_score(self) -> None:
        row = _worse("r", [1, 2, 3], [4, 5], 0.5)
        gradient, report = _gradient([row])
        # By hand: d/dtheta of weight * exp(sum of the token log-probabilities) / N, one case in the step.
        model = _TinyLM()
        logprobs = completion_logprobs(model, row)
        pi = float(logprobs.sum().exp())
        (0.5 * logprobs.sum().exp() / 2).backward()
        self.assertTrue(torch.allclose(gradient, model.table.grad, atol=1e-9))
        # ... which is pi times the gradient that raises the call with the same weight, with the other sign.
        raised, _ = _gradient([_taught("r", [1, 2, 3], [4, 5], 0.5)])
        self.assertTrue(torch.allclose(gradient, -pi * raised, atol=1e-8))
        self.assertGreater(float(gradient.abs().max()), 0.0)
        step = report.worse_branch[0]
        self.assertEqual((step["rows"], step["rows_with_a_gradient"], step["rows_below_the_minimum_term"]), (1, 1, 0))
        self.assertAlmostEqual(step["weight"], 0.5)
        self.assertAlmostEqual(step["weighted_probability"], 0.5 * pi, places=7)
        self.assertAlmostEqual(step["max_probability"], pi, places=7)
        self.assertAlmostEqual(step["loss"], 0.5 * pi / 2, places=7)
        # Its own count and its own loss: the rows whose likelihood is raised report nothing of it.
        self.assertEqual((report.worse_branch_rows, report.supervised_rows, report.policy_rows, report.supervised_loss), (1, 0, 0, [0.0]))
        self.assertEqual(report.row_accounting["rows_by_kind"]["worse_branch"], 1)

    def test_the_update_lowers_the_call_and_twice_the_weight_pushes_twice_as_hard(self) -> None:
        row = _worse("r", [1, 2, 3], [4, 5], 0.5)
        model = _TinyLM()
        before = _probability(model, row)
        policy_gradient_update(model, [row], UpdateSettings(learning_rate=0.1, optimizer_steps=1, **GROUPS))
        self.assertLess(_probability(model, row), before)
        single, _ = _gradient([row])
        double, _ = _gradient([_worse("r", [1, 2, 3], [4, 5], 1.0)])
        self.assertTrue(torch.allclose(double, 2.0 * single, atol=1e-9))
        # The same call on the same prompt, raised by a fork row elsewhere and lowered here: the two meet in one
        # unit, and the lowering side is the smaller by the call's probability.
        both, _ = _gradient([_taught("a", [1, 2, 3], [4, 5], 0.5), _worse("b", [1, 2, 3], [4, 5], 0.5)])
        alone, _ = _gradient([_taught("a", [1, 2, 3], [4, 5], 0.5)])
        pi = _probability(_TinyLM(), row)
        # Two cases in the step: each row weighs half of what it weighs alone.
        self.assertTrue(torch.allclose(both, 0.5 * (1.0 - pi) * alone, atol=1e-8))

    def test_a_call_the_model_never_makes_gets_no_gradient_and_no_backward_pass(self) -> None:
        model = _TinyLM()
        with torch.no_grad():
            model.table[3, 4] = -40.0  # after token 3 the model does not write token 4
        row = _worse("r", [1, 2, 3], [4, 5], 1.5)
        self.assertLess(1.5 * _probability(model, row) / 2, WORSE_BRANCH_MIN_TERM)
        before = model.table.detach().clone()
        report = policy_gradient_update(model, [row], UpdateSettings(learning_rate=0.1, optimizer_steps=1, max_row_grad_norm=1.0,
                                                                     scale_supervised_row_bound=True, **GROUPS))
        self.assertTrue(torch.equal(before, model.table.detach()))
        step = report.worse_branch[0]
        self.assertEqual((step["rows"], step["rows_with_a_gradient"], step["rows_below_the_minimum_term"], step["loss"]), (1, 0, 1, 0.0))
        self.assertAlmostEqual(step["weight"], 1.5)
        self.assertEqual((report.grad_norm, report.row_grad_norms[0]["rows"], report.row_grad_norms[0]["nonzero_rows"]), ([0.0], 1, 0))
        # The step is taken all the same, so a carried optimizer counts it.
        self.assertEqual(report.optimizer_steps, 1)
        # Beside a row with a gradient, the row without one changes nothing: the step is the other row's.
        other = _worse("r", [2, 3, 6], [7, 8], 0.5, branch=1)
        with_it, _ = _gradient([row, other], model=_cold(model))
        without, _ = _gradient([other], model=_cold(model))
        self.assertTrue(torch.equal(with_it, without))

    def test_the_rows_need_the_normalization_by_cases(self) -> None:
        with self.assertRaisesRegex(ValueError, "supervised_normalization 'groups'"):
            policy_gradient_update(_TinyLM(), [_worse("r", [1, 2, 3], [4, 5], 0.5)], UpdateSettings(learning_rate=0.1))

    def test_they_are_outside_the_sampled_rows_terms_and_checks(self) -> None:
        calls: list[int] = []

        def reference(row):
            calls.append(row.sample_index)
            return completion_logprobs(_TinyLM(seed=1), row).detach()

        model = _TinyLM()
        sampled = _with_record(model, [_group_row("a", 0, [1, 2, 3], [4, 5], 1.0), _group_row("a", 1, [2, 3], [6], -1.0)])
        rows = sampled + [_taught("a", [3, 4], [7], 0.75), _worse("a", [3, 4], [8], 0.5), _worse("b", [4, 5], [9, 10], 0.25, branch=2)]
        settings = UpdateSettings(learning_rate=0.05, optimizer_steps=1, beta_kl=0.1, clip_ratio=0.2, clip_reference="training",
                                  max_on_policy_log_ratio=0.5, chunk_by="group", **GROUPS)
        report = policy_gradient_update(model, rows, settings, reference_logprobs=reference)
        self.assertEqual(sorted(calls), [0, 1])  # the reference pass saw the sampled rows alone
        self.assertEqual((report.on_policy_check[0]["rows"], report.on_policy_check[0]["rows_without_record"]), (2, 0))
        self.assertEqual((report.policy_rows, report.supervised_rows, report.worse_branch_rows), (2, 1, 2))
        self.assertEqual(report.row_accounting["rows_by_kind"],
                         {"policy": 2, "preservation": 0, "lifecycle_only": 0, "decision_credit": 0, "supervised": 1, "worse_branch": 2})
        self.assertTrue(report.row_accounting["each_row_once"])
        self.assertEqual((report.worse_branch[0]["rows"], report.completion_tokens), (2, 3))  # the sampled tokens alone
        self.assertGreater(report.supervised_loss[0], 0.0)
        # The gradients of the three kinds add up, each under its own normalization.
        def gradient(batch):
            return _gradient(batch)[0]

        plain =[_group_row("a", 0, [1, 2, 3], [4, 5], 1.0), _group_row("a", 1, [2, 3], [6], -1.0)]
        taught, worse = _taught("a", [3, 4], [7], 0.75), _worse("a", [3, 4], [8], 0.5)
        self.assertTrue(torch.allclose(gradient(plain + [taught, worse]), gradient(plain) + gradient([taught]) + gradient([worse]),
                                       atol=1e-7))

    def test_each_row_is_in_one_step_with_its_case(self) -> None:
        rows = []
        for number, root in enumerate(("a", "b", "c", "d")):
            rows += [_group_row(root, 0, [1 + number, 2], [3], 1.0), _group_row(root, 1, [2 + number, 3], [4], -1.0),
                     _worse(root, [3, 4 + number], [5, 6], 0.5, branch=number), _worse(root, [3, 4 + number], [7], 0.25, branch=number + 1)]
        settings = UpdateSettings(learning_rate=0.01, optimizer_steps=2, chunk_by="group", **GROUPS)
        report = policy_gradient_update(_TinyLM(), rows, settings)
        self.assertEqual((report.optimizer_steps, report.row_accounting["each_row_once"], report.row_accounting["rows_per_step"]),
                         (2, True, [8, 8]))
        self.assertEqual([step["rows"] for step in report.worse_branch], [4, 4])
        self.assertEqual((report.split_groups, report.worse_branch_rows), (0, 8))
        self.assertTrue(update_integrity({"update": report.as_dict(), "rows": {"rows": len(rows)}})["ok"])

    def test_a_preempted_update_resumes_to_the_same_weights_and_the_same_sums(self) -> None:
        def rows():
            built = []
            for number, root in enumerate(("a", "b", "c")):
                built += [_group_row(root, 0, [1 + number, 2], [3], 1.0), _group_row(root, 1, [2 + number, 3], [4], -1.0),
                          _taught(root, [3, 4 + number], [8], 0.75), _worse(root, [3, 4 + number], [5, 6], 0.5, branch=number),
                          _worse(root, [3, 4 + number], [7], 0.25, branch=number + 1)]
            return built

        settings = UpdateSettings(learning_rate=0.05, optimizer_steps=2, chunk_by="group", max_row_grad_norm=1.0,
                                  scale_supervised_row_bound=True, **GROUPS)
        whole_model = _TinyLM()
        whole = policy_gradient_update(whole_model, rows(), settings)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = UpdateCheckpoint(directory=Path(directory) / "ckpt", save_model=_save_tiny, every_rows=2)
            with self.assertRaises(_Preempted):
                policy_gradient_update(_TinyLM(fail_after=8), rows(), settings, checkpoint=checkpoint)
            state = checkpoint.load_state()
            self.assertGreater(int(state["chunk_rows_done"]), 0)
            self.assertGreater(state["partial_sums"]["worse_branch/rows"], 0)  # the step in progress keeps its sums
            model_dir = checkpoint.model_dir()
            resumed_model = _load_tiny(model_dir) if model_dir is not None else _TinyLM()
            resumed = policy_gradient_update(resumed_model, rows(), settings, checkpoint=checkpoint)
        self.assertIsNotNone(resumed.resumed_from)
        self.assertTrue(torch.allclose(whole_model.table, resumed_model.table, atol=1e-7))
        for one, other in zip(whole.worse_branch, resumed.worse_branch):
            self.assertEqual((one["rows"], one["rows_with_a_gradient"]), (other["rows"], other["rows_with_a_gradient"]))
            for name in ("weight", "weighted_probability", "loss", "max_probability"):
                self.assertAlmostEqual(one[name], other[name], places=6, msg=name)
        self.assertEqual(sum(step["rows"] for step in resumed.worse_branch), 6)

    def test_a_term_that_is_not_a_number_stops_the_run(self) -> None:
        report = {"update": {"policy_loss": [0.0], "kl": [0.0], "grad_norm": [0.1], "worse_branch": [{"rows": 1, "loss": float("nan")}],
                             "optimizer_steps": 1, "rows": 1, "row_accounting": {"each_row_once": True}},
                  "rows": {"rows": 1}}
        found = update_integrity(report)
        self.assertFalse(found["ok"])
        self.assertIn("nonfinite_update", found["failures"][0])
        report["update"]["worse_branch"][0]["loss"] = 0.001
        self.assertTrue(update_integrity(report)["ok"])


def _cold(model):
    """A copy of the tiny model with the same weights."""
    copy = _TinyLM()
    copy.load_state_dict(model.state_dict())
    return copy


@unittest.skipIf(torch is None, "torch is not installed")
class UnchangedWithoutTheRowsTests(unittest.TestCase):
    """A batch without worse-branch rows under settings without the dual clip: the update and its records are what they were."""

    def _rows(self):
        return [_group_row("a", 0, [1, 2, 3], [4, 5], 1.0), _group_row("a", 1, [2, 3], [6], -1.0),
                _group_row("b", 0, [3, 4], [7], 0.0, preservation=True), _taught("b", [4, 5], [8, 9], 0.5)]

    def test_the_kinds_the_digest_and_the_checkpoint_name_nothing_new(self) -> None:
        rows = self._rows()
        self.assertEqual([row_kind(row) for row in rows], ["policy", "policy", "preservation", "supervised"])
        chunks = [[0, 1, 2, 3]]
        self.assertEqual(row_accounting(rows, chunks)["rows_by_kind"],
                         {"policy": 2, "preservation": 1, "lifecycle_only": 0, "decision_credit": 0, "supervised": 1})
        # The digest of this batch as the update computed it before the rows existed (commit 38e135d, read from an
        # export of that commit): a checkpoint written then still continues now.
        self.assertEqual(batch_digest(rows), "c8892c88bb4a68d4113f646e545b523bd23b08726ec56a82411d043a5da03745")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = UpdateCheckpoint(directory=Path(directory) / "ckpt", save_model=_save_tiny, every_rows=1)
            report = policy_gradient_update(_TinyLM(), rows, UpdateSettings(learning_rate=0.05, optimizer_steps=1, chunk_by="group",
                                                                            **GROUPS), checkpoint=checkpoint)
            state = checkpoint.load_state()
        self.assertEqual((report.worse_branch_rows, report.worse_branch, report.dual_clip), (0, [], []))
        self.assertFalse({"step_sums", "partial_sums"} & set(state))
        self.assertIsNone(state["settings"]["dual_clip_ratio"])

    def test_the_settings_refuse_a_dual_clip_without_a_clip_or_inside_it(self) -> None:
        self.assertIsNone(UpdateSettings().dual_clip_ratio)
        UpdateSettings(clip_ratio=0.2, dual_clip_ratio=3.0).validate()
        for bad in (dict(dual_clip_ratio=3.0), dict(clip_ratio=0.2, dual_clip_ratio=1.2), dict(clip_ratio=0.2, dual_clip_ratio=1.0),
                    dict(clip_ratio=0.2, dual_clip_ratio=float("inf")), dict(clip_ratio=0.2, dual_clip_ratio=True)):
            with self.assertRaises(ValueError, msg=str(bad)):
                UpdateSettings(**bad).validate()


@unittest.skipIf(torch is None, "torch is not installed")
class DualClipTests(unittest.TestCase):
    def _gradients(self, ratio: float, advantage: float, dual: float | None):
        old = torch.log(torch.tensor([0.1, 0.2]))
        logprobs = (old + math.log(ratio)).clone().requires_grad_(True)
        _policy_term(logprobs, old, advantage, 0.2, torch, dual_clip_ratio=dual).sum().backward()
        return logprobs.grad

    def test_beyond_the_ratio_a_negative_advantage_has_a_constant_term(self) -> None:
        # Four times as probable as when it was sampled, with a negative advantage: the plain clip pushes it back
        # with a gradient that grows with the ratio; the dual clip at three holds the term constant.
        plain = self._gradients(4.0, -1.0, None)
        self.assertTrue(torch.allclose(plain, torch.tensor([4.0, 4.0])))
        self.assertTrue(torch.equal(self._gradients(4.0, -1.0, 3.0), torch.zeros(2)))
        old = torch.log(torch.tensor([0.1, 0.2]))
        term = _policy_term(old + math.log(4.0), old, -1.0, 0.2, torch, dual_clip_ratio=3.0)
        self.assertTrue(torch.allclose(term, torch.tensor([3.0, 3.0])))  # the loss is -c * A

    def test_inside_the_ratio_and_for_every_positive_advantage_the_term_is_the_plain_clips(self) -> None:
        for ratio in (0.5, 1.0, 1.1, 2.0, 2.9):
            self.assertTrue(torch.allclose(self._gradients(ratio, -1.0, 3.0), self._gradients(ratio, -1.0, None)), ratio)
        for ratio in (0.5, 1.0, 1.1, 2.0, 4.0, 10.0):
            for advantage in (1.0, 0.25, 0.0):
                self.assertTrue(torch.allclose(self._gradients(ratio, advantage, 3.0), self._gradients(ratio, advantage, None)),
                                (ratio, advantage))
        # At a ratio of one the gradient is the advantage times the score, with or without either clip.
        self.assertTrue(torch.allclose(self._gradients(1.0, -1.0, 3.0), torch.tensor([1.0, 1.0])))

    def test_the_update_counts_the_tokens_it_held_and_is_unchanged_where_it_held_none(self) -> None:
        def rows(model, shift: float):
            # The recorded sampling log-probabilities lie ``shift`` below today's, so every ratio is exp(shift).
            return _with_record(model, [_group_row("a", 0, [1, 2, 3], [4, 5], 1.0), _group_row("a", 1, [2, 3], [6], -1.0)],
                                shift=-shift)

        def run(shift: float, dual: float | None):
            model = _TinyLM()
            recorder = _GradRecorder(model)
            settings = UpdateSettings(learning_rate=0.1, optimizer_steps=1, max_grad_norm=1e6, clip_ratio=0.2, dual_clip_ratio=dual)
            report = policy_gradient_update(model, rows(model, shift), settings, optimizer=recorder)
            return recorder.grad, report

        # Ratios of four: the one token of the negative-advantage row is held; the positive row is clipped as before.
        held, report = run(math.log(4.0), 3.0)
        plain, plain_report = run(math.log(4.0), None)
        self.assertEqual((report.dual_clip[0]["tokens"], report.dual_clip[0]["rows"]), (1, 1))
        self.assertAlmostEqual(report.dual_clip[0]["max_ratio"], 4.0, places=4)
        self.assertEqual(plain_report.dual_clip, [])
        self.assertFalse(torch.allclose(held, plain, atol=1e-6))
        model = _TinyLM()
        only = _with_record(model, [_group_row("a", 0, [1, 2, 3], [4, 5], 1.0)], shift=-math.log(4.0))
        # The positive row's tokens are beyond the clip on its flat side: no gradient from it either way.
        recorder = _GradRecorder(model)
        policy_gradient_update(model, only, UpdateSettings(learning_rate=0.1, optimizer_steps=1, max_grad_norm=1e6, clip_ratio=0.2,
                                                           dual_clip_ratio=3.0), optimizer=recorder)
        self.assertEqual(float(recorder.grad.abs().max()), 0.0)
        self.assertEqual(float(held.abs().max()), 0.0)  # so with the negative row held, the step has no gradient at all
        self.assertGreater(float(plain.abs().max()), 0.0)
        # Ratios of two: nothing is held, and the step is the plain clip's.
        inside, report = run(math.log(2.0), 3.0)
        plain, _ = run(math.log(2.0), None)
        self.assertEqual((report.dual_clip[0]["tokens"], report.dual_clip[0]["rows"]), (0, 0))
        self.assertTrue(torch.allclose(inside, plain, atol=1e-12))


@unittest.skipIf(torch is None, "torch is not installed")
class StepSumsTests(unittest.TestCase):
    def test_the_sums_continue_from_their_state(self) -> None:
        sums = StepSums()
        sums.add("worse_branch/rows")
        sums.add("worse_branch/weight", 0.5)
        sums.highest("worse_branch/max_probability", 0.2)
        again = StepSums(sums.state())
        again.add("worse_branch/rows")
        again.highest("worse_branch/max_probability", 0.1)
        found = again.worse_branch_summary()
        self.assertEqual((found["rows"], found["rows_with_a_gradient"], found["rows_below_the_minimum_term"], found["weight"],
                          found["max_probability"]), (2, 0, 2, 0.5, 0.2))
        self.assertEqual(StepSums().dual_clip_summary(), {"tokens": 0, "rows": 0, "max_ratio": None})


if __name__ == "__main__":
    unittest.main()
