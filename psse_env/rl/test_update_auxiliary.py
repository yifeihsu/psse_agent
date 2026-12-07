"""Exercise the optional grouped callback with the same tiny LM as the base updater."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from psse_env.rl import test_update as tiny
from psse_env.rl.update import (
    UpdateCheckpoint, UpdateSettings, build_optimizer, optimizer_steps_taken, policy_gradient_update,
)

torch = tiny.torch


class Hook:
    def __init__(self, roots=("a", "b", "c"), *, active=(), interrupt=None):
        self.roots = roots
        self.active = set(active)
        self.digest = "frozen manifest:" + ",".join(sorted(active))
        self.weights = {"scale": 2.0}
        self.interrupt = interrupt
        self.calls = []

    def apply(self, model, *, roots, chunk_count, chunk_index):
        self.calls.append((roots, chunk_count, chunk_index))
        base = model.table.grad
        norm = 0.0 if base is None else float(base.norm())
        for root in roots:
            if root in self.active:
                (self.weights["scale"] * model.table[0, 0]).backward()
        if chunk_index == self.interrupt:
            raise tiny._Preempted("between candidate groups")
        return {"weights": dict(self.weights), "base_norm": norm}


def rows():
    return [tiny._group_row(root, sample, [1, 2], [3 + sample], advantage)
            for root in ("a", "b", "c") for sample, advantage in enumerate((1.0, -1.0))]


@unittest.skipIf(torch is None, "torch unavailable")
class AuxiliaryUpdateTests(unittest.TestCase):
    def setUp(self):
        self.settings = UpdateSettings(chunk_by="group", optimizer_steps=3, seed=7, loss_normalization="dapo",
                                       learning_rate=0.01, max_grad_norm=0.5, max_row_grad_norm=0.01)

    def test_separate_denominators_and_clipping(self):
        settings = replace(self.settings, fresh_optimizer_steps=1)
        neutral = tiny._TinyLM()
        plain = tiny._TinyLM()
        a = policy_gradient_update(neutral, rows(), settings, auxiliary=Hook())
        old = policy_gradient_update(plain, rows(), settings)
        self.assertNotIn("auxiliary", old.as_dict())
        self.assertTrue(torch.equal(neutral.table, plain.table))
        model = tiny._TinyLM()
        opt = tiny._GradRecorder(model)
        out = policy_gradient_update(model, rows(), settings, optimizer=opt, auxiliary=Hook(active=["a"]))
        self.assertEqual(out.optimizer_steps, 1)
        self.assertEqual(a.row_accounting, out.row_accounting)
        self.assertEqual(a.policy_loss, out.policy_loss)
        self.assertEqual(a.row_grad_norms, out.row_grad_norms)
        step = out.auxiliary["steps"][0]
        self.assertEqual(step["base_counts"]["policy_tokens"], 6)
        self.assertEqual(step["base_counts"]["kl_tokens"], 6)
        self.assertAlmostEqual(step["result"]["base_norm"], a.grad_norm[0], places=6)
        self.assertGreaterEqual(step["pre_clip_norm"], 2.0)
        self.assertAlmostEqual(step["post_clip_norm"], 0.5, places=5)
        self.assertGreater(float(opt.grad[0, 0]), 0.49)

    def test_empty_and_auxiliary_only_blocks_and_fresh_schedule(self):
        settings = replace(self.settings, fresh_optimizer_steps=1)
        model = tiny._TinyLM()
        optimizer = build_optimizer(model, settings)
        hook = Hook(active=["b"])
        first = policy_gradient_update(model, rows(), settings, auxiliary=hook, optimizer=optimizer)
        self.assertEqual(first.optimizer_steps, 1)
        self.assertEqual(len(hook.calls), 1)
        second = policy_gradient_update(model, rows()[:2], settings, auxiliary=hook, optimizer=optimizer)
        schedule = second.auxiliary["root_chunks"]
        self.assertEqual(schedule[0], ["a"])
        self.assertCountEqual(schedule, [["a"], ["b"], ["c"]])
        self.assertEqual(len(hook.calls), 4)
        self.assertEqual([step["stepped"] for step in second.auxiliary["steps"]],
                         [group != ["c"] for group in schedule])
        self.assertEqual(second.optimizer_steps, 2)
        self.assertEqual(len(second.grad_norm), 2)
        self.assertEqual(optimizer_steps_taken(optimizer.state_dict()), 3)
        other = policy_gradient_update(tiny._TinyLM(), rows()[:2], self.settings, auxiliary=Hook())
        self.assertEqual(other.auxiliary["root_chunks"], schedule)
        self.assertEqual(other.optimizer_steps, 1)

    def test_callback_restart_restores_base_without_double_counting(self):
        settings = replace(self.settings, beta_kl=0.04, clip_ratio=0.2, first_step_baseline="own",
                           clip_reference="sampler", step_diagnostics=True)
        records = tiny._with_record(tiny._TinyLM(), rows())
        def ref(row):
            return torch.full((row.completion_tokens,), -2.0)

        full = tiny._TinyLM()
        want = policy_gradient_update(full, records, settings, auxiliary=Hook(active=["a", "b", "c"]),
                                      reference_logprobs=ref)
        with tempfile.TemporaryDirectory() as d:
            cp = UpdateCheckpoint(Path(d), tiny._save_tiny, every_rows=1)
            with self.assertRaises(tiny._Preempted):
                policy_gradient_update(tiny._TinyLM(), records, settings, checkpoint=cp, reference_logprobs=ref,
                                       auxiliary=Hook(active=["a", "b", "c"], interrupt=1))
            state = cp.load_state()
            self.assertEqual((state["completed_chunks"], state["chunk_rows_done"]), (1, 2))
            self.assertEqual(len(state["auxiliary_steps"]), 1)
            for mutation in ("targets", "order", "weights", "sampler", "missing_hook"):
                hook = Hook(active=["a", "b", "c"])
                changed = tiny._with_record(tiny._TinyLM(), rows())
                if mutation == "targets":
                    hook.digest += "changed"
                elif mutation == "order":
                    hook.roots = tuple(reversed(hook.roots))
                elif mutation == "weights":
                    hook.weights["scale"] = 3.0
                elif mutation == "sampler":
                    changed[0].sampling_logprobs[0] += 0.2
                else:
                    hook = None
                with self.subTest(mutation=mutation), self.assertRaisesRegex(RuntimeError, "auxiliary"):
                    policy_gradient_update(tiny._load_tiny(cp.model_dir()), changed, settings, checkpoint=cp,
                                           auxiliary=hook, reference_logprobs=ref)
            model = tiny._load_tiny(cp.model_dir())
            hook = Hook(active=["a", "b", "c"])
            got = policy_gradient_update(model, records, settings, checkpoint=cp, auxiliary=hook, reference_logprobs=ref)
            self.assertEqual([x[2] for x in hook.calls], [1, 2])
            self.assertTrue(torch.equal(model.table, full.table))
            self.assertEqual(got.optimizer_steps, want.optimizer_steps)
            self.assertEqual(got.auxiliary, want.auxiliary)
            self.assertEqual(got.on_policy_check, want.on_policy_check)
            self.assertEqual(got.grad_norm, want.grad_norm)
            self.assertEqual(got.kl, want.kl)

    def test_partial_base_restart_in_first_block_preserves_carried_optimizer(self):
        settings = replace(self.settings, fresh_optimizer_steps=1)

        class StochasticLM(tiny._TinyLM):
            def forward(self, *args, **kwargs):
                output = super().forward(*args, **kwargs)
                output.logits = torch.nn.functional.dropout(output.logits, p=0.2, training=self.training)
                return output

        def start():
            torch.manual_seed(884)
            model = StochasticLM()
            opt = build_optimizer(model, settings)
            policy_gradient_update(model, rows(), settings, optimizer=opt, auxiliary=Hook())
            return model, opt

        full, opt = start()
        want = policy_gradient_update(full, rows(), settings, optimizer=opt, auxiliary=Hook(active=["b"]))
        interrupted, opt = start()
        interrupted.calls.clear()
        interrupted.fail_after = 1
        with tempfile.TemporaryDirectory() as d:
            cp = UpdateCheckpoint(Path(d), tiny._save_tiny, every_rows=1)
            with self.assertRaises(tiny._Preempted):
                policy_gradient_update(interrupted, rows(), settings, optimizer=opt, checkpoint=cp,
                                       auxiliary=Hook(active=["b"]))
            self.assertIsNone(cp.model_dir())
            self.assertEqual(cp.load_state()["chunk_rows_done"], 1)
            interrupted.fail_after = None
            torch.manual_seed(9999)  # simulate a fresh interpreter after interruption
            # No caller-supplied optimizer on resume. The partial checkpoint
            # must hold the warm moments as well as the accumulated gradients.
            got = policy_gradient_update(interrupted, rows(), settings, checkpoint=cp, auxiliary=Hook(active=["b"]))
            self.assertFalse(got.fresh_optimizer)
            self.assertEqual(got.optimizer_steps, 3)
            self.assertEqual(got.auxiliary, want.auxiliary)
            self.assertTrue(torch.equal(full.table, interrupted.table))

    def test_reject_invalid_inputs_and_nonfinite_reports(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            policy_gradient_update(tiny._TinyLM(), rows(), self.settings, auxiliary=Hook(roots=["a", "a"]))
        with self.assertRaisesRegex(ValueError, "outside"):
            policy_gradient_update(tiny._TinyLM(), rows(), self.settings, auxiliary=Hook(roots=["a"]))
        hook = Hook()
        hook.weights["scale"] = float("nan")
        with self.assertRaises(ValueError):
            policy_gradient_update(tiny._TinyLM(), rows(), self.settings, auxiliary=hook)

    def test_real_group_calibration_zero_weight_controls_and_resume(self):
        from psse_env.rl.counterfactual import CandidateGroup, CounterfactualUpdate
        from psse_env.rl.update import completion_logprobs

        settings = replace(self.settings, fresh_optimizer_steps=1)
        data = rows()
        start = tiny._TinyLM()
        roots = ("a", "b", "c")

        def group(root, kind, pair, success):
            scores = [float(completion_logprobs(start, r).detach().sum()) for r in pair]
            return CandidateGroup(root, 1, kind, pair, scores, [0.1, 0.8], success)

        repair = group("a", "soft", data[:2], [False, True])
        protect = group("b", "protect", data[2:4], [True, False])
        both = [repair, protect]
        zero = {"lambda_I": 0.0, "lambda_P": 0.0}
        repair_only = {"lambda_I": 0.3, "lambda_P": 0.0}

        def run(arm, groups, weights=None, **kwargs):
            model = tiny._TinyLM()
            callback = CounterfactualUpdate(roots, groups, arm=arm, weights=weights)
            report = policy_gradient_update(model, data, settings, auxiliary=callback, **kwargs)
            return model.table.detach(), report.auxiliary["steps"][0]

        a, a_step = run("A", [])
        g_zero, g_zero_step = run("G", both, zero)
        self.assertTrue(torch.equal(a, g_zero))
        self.assertEqual(a_step["base_counts"], g_zero_step["base_counts"])
        e, e_step = run("E", [repair], repair_only)
        g_no_p, g_step = run("G", both, repair_only)
        self.assertTrue(torch.equal(e, g_no_p))
        self.assertEqual(e_step["result"]["scales"]["I"], g_step["result"]["scales"]["I"])
        full, expected = run("G", both)
        self.assertAlmostEqual(expected["result"]["weighted_norm_ratios"]["I"], 0.20)
        self.assertAlmostEqual(expected["result"]["weighted_norm_ratios"]["P"], 0.10)

        with tempfile.TemporaryDirectory() as d:
            calibration = Path(d) / "calibration.json"
            cp = UpdateCheckpoint(Path(d) / "checkpoint", tiny._save_tiny, every_rows=2)

            def build():
                return CounterfactualUpdate(roots, both, arm="G", calibration_path=calibration)

            callback = build()
            apply = callback.apply

            def interrupt(*args, **kwargs):
                apply(*args, **kwargs)
                raise tiny._Preempted("after calibration, before optimizer step")

            callback.apply = interrupt
            with self.assertRaises(tiny._Preempted):
                policy_gradient_update(start, data, settings, checkpoint=cp, auxiliary=callback)
            self.assertTrue(calibration.exists())
            self.assertIsNone(cp.model_dir())
            resumed = tiny._TinyLM()
            report = policy_gradient_update(resumed, data, settings, checkpoint=cp, auxiliary=build())
            self.assertTrue(torch.equal(full, resumed.table))
            self.assertEqual(report.auxiliary["steps"][0], expected)
            finished = tiny._load_tiny(cp.model_dir())
            again = policy_gradient_update(finished, data, settings, checkpoint=cp, auxiliary=build())
            self.assertEqual(len(finished.calls), 0)
            self.assertEqual(again.auxiliary, report.auxiliary)


if __name__ == "__main__":
    unittest.main()
