"""The gradient log: its sketches against exact gradients, and that an update is the same with or without it."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from psse_env.rl.update import UpdateCheckpoint, UpdateSettings, policy_gradient_update

try:
    import torch

    from psse_env.rl.gradient_log import GRADIENT_LOG_CONTRACT, GradientLog, agreement
    from psse_env.rl.test_update import _group_row, _load_tiny, _Preempted, _save_tiny, _TinyLM, _with_record
except Exception:  # pragma: no cover - torch is optional for the pure-Python tests
    torch = None

#: Far more buckets than the tiny model has weights (144), so two weights almost never share one.
DIM = 1 << 18


def _rows():
    """Six cases of two samples each; the samples of a case part at their completion."""
    rows = []
    for index in range(6):
        root = f"case{index}"
        prompt = [1 + index, 2 + (index % 3), 3]
        rows.append(_group_row(root, 0, prompt, [4 + index % 4, 5], 0.5 + 0.1 * index))
        rows.append(_group_row(root, 1, prompt, [8 - index % 3], -0.5 - 0.1 * index))
    return rows


def _settings(**changes) -> UpdateSettings:
    payload = dict(learning_rate=0.01, optimizer_steps=3, chunk_by="group", max_row_grad_norm=10.0, gradient_log=True,
                   gradient_log_dim=DIM)
    payload.update(changes)
    return UpdateSettings(**payload)


@unittest.skipIf(torch is None, "torch is not installed")
class SketchTests(unittest.TestCase):
    def test_a_sketch_is_linear_and_keeps_dot_products(self) -> None:
        generator = torch.Generator().manual_seed(5)
        shapes = [(40, 30), (500,), (7, 9, 11)]
        parameters = [torch.zeros(shape) for shape in shapes]
        log = GradientLog(parameters, torch, dim=4096, seed=3)
        first = [torch.randn(shape, generator=generator) for shape in shapes]
        second = [0.6 * a + 0.8 * torch.randn(a.shape, generator=generator) for a in first]
        left, right = log.sketch(first), log.sketch(second)
        both = log.sketch([a + b for a, b in zip(first, second)])
        self.assertTrue(torch.allclose(both, left + right, atol=1e-4))
        exact = sum(float((a * b).sum()) for a, b in zip(first, second))
        norms = math.sqrt(sum(float((a * a).sum()) for a in first) * sum(float((b * b).sum()) for b in second))
        # Unbiased, with an error of about 1 / sqrt(dim) of the two norms' product.
        self.assertLess(abs(float(left @ right) - exact) / norms, 5.0 / math.sqrt(4096))
        self.assertAlmostEqual(float(left.norm()) / math.sqrt(sum(float((a * a).sum()) for a in first)), 1.0, delta=0.1)
        # A weight without a gradient adds nothing; the buckets are the seed's.
        self.assertTrue(torch.allclose(log.sketch([first[0], None, None]) + log.sketch([None, first[1], first[2]]), left,
                                       atol=1e-4))
        again = GradientLog(parameters, torch, dim=4096, seed=3).sketch(first)
        self.assertTrue(torch.equal(again, left))
        self.assertFalse(torch.equal(GradientLog(parameters, torch, dim=4096, seed=4).sketch(first), left))
        with self.assertRaises(ValueError):
            GradientLog(parameters, torch, dim=8)

    def test_agreement_reads_a_common_direction(self) -> None:
        generator = torch.Generator().manual_seed(9)
        common = torch.randn(2000, generator=generator, dtype=torch.float64)
        noise = torch.randn(8, 2000, generator=generator, dtype=torch.float64)
        found = agreement(common + noise, torch)
        # Signal and noise of equal size: half of a vector's squared norm is shared, one more vector evens them.
        self.assertAlmostEqual(found["signal_fraction"], 0.5, delta=0.05)
        self.assertAlmostEqual(found["for_even_signal"], 1.0, delta=0.25)
        self.assertAlmostEqual(found["signal_to_noise_of_the_sum"], 8.0, delta=2.0)
        self.assertGreater(found["cosine_of_the_two_halves"], 0.7)
        self.assertEqual((found["vectors"], found["pairs"]), (8, 28))
        nothing = agreement(noise, torch)
        self.assertLess(abs(nothing["mean_cosine"]), 0.05)
        self.assertIsNone(agreement(noise[:1], torch)["mean_cosine"])


@unittest.skipIf(torch is None, "torch is not installed")
class UpdateTests(unittest.TestCase):
    def test_the_update_is_the_same_with_and_without_the_log(self) -> None:
        plain_model, logged_model = _TinyLM(seed=1), _TinyLM(seed=1)
        plain = policy_gradient_update(plain_model, _with_record(plain_model, _rows()), _settings(gradient_log=False))
        logged = policy_gradient_update(logged_model, _with_record(logged_model, _rows()), _settings())
        self.assertTrue(torch.equal(plain_model.table, logged_model.table))
        self.assertEqual((plain.grad_norm, plain.policy_loss), (logged.grad_norm, logged.policy_loss))
        self.assertIsNone(plain.gradient_log)
        self.assertNotIn("gradient_log", plain.as_dict())
        # Off, the settings read as they did before the log existed.
        self.assertFalse({"gradient_log", "gradient_log_dim", "gradient_log_seed"} & set(plain.settings))
        self.assertEqual(logged.settings["gradient_log_dim"], DIM)
        found = logged.gradient_log
        self.assertEqual((found["contract"], found["dim"], found["weights"]), (GRADIENT_LOG_CONTRACT, DIM, 144))
        self.assertEqual(found["step_norms"], logged.grad_norm)
        self.assertEqual((found["steps"]["vectors"], found["cases"]["vectors"], found["cases"]["rows"]), (3, 6, 12))
        self.assertIsNone(found["incomplete"])
        for bad in (dict(gradient_log=1), dict(gradient_log_dim=8), dict(gradient_log_seed=1.5)):
            with self.assertRaises(ValueError, msg=str(bad)):
                _settings(**bad).validate()

    def test_the_sketches_are_the_gradients_the_steps_took(self) -> None:
        """Against the exact gradient of every step, kept by an optimizer that records what it is given."""
        model = _TinyLM(seed=2)
        rows = _with_record(model, _rows())
        taken: list = []
        optimizer = torch.optim.SGD([model.table], lr=0.01)
        step = optimizer.step

        def recording_step(*args, **kwargs):
            taken.append(model.table.grad.detach().clone().double().reshape(-1))
            return step(*args, **kwargs)

        optimizer.step = recording_step
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gradient_log.pt"
            # No global clip in effect (the bound is far above the norms), so what the optimizer saw is what was sketched.
            report = policy_gradient_update(model, rows, _settings(max_grad_norm=1e6), optimizer=optimizer, gradient_log_path=path)
            kept = torch.load(path, map_location="cpu")
        self.assertEqual(len(taken), 3)
        exact = torch.stack(taken)
        scale = torch.outer(exact.norm(dim=1), exact.norm(dim=1))
        cosines = (exact @ exact.T) / scale
        found = torch.tensor(report.gradient_log["step_cosines"], dtype=torch.float64)
        self.assertTrue(torch.allclose(found, cosines, atol=0.02), (found, cosines))
        for sketched, norm in zip(report.gradient_log["step_sketch_norms"], exact.norm(dim=1).tolist()):
            self.assertAlmostEqual(sketched / norm, 1.0, delta=0.02)
        # Every row is a policy row with an advantage, so a step's cases add up to the step.
        self.assertEqual((kept["contract"], len(kept["steps"])), (GRADIENT_LOG_CONTRACT, 3))
        for entry in kept["steps"]:
            self.assertEqual(sorted(entry["case_rows"].values()), [2, 2])
            total = sum(entry["cases"].values())
            self.assertTrue(torch.allclose(total, entry["sketch"], atol=1e-6))

    def test_a_row_without_an_advantage_is_not_a_case_gradient(self) -> None:
        model = _TinyLM(seed=2)
        rows = _rows() + [_group_row("quiet", 0, [9, 3], [2], 0.0, preservation=True)]
        report = policy_gradient_update(model, _with_record(model, rows), _settings())
        self.assertEqual((report.gradient_log["cases"]["vectors"], report.gradient_log["rows_sketched"]), (6, 12))

    def test_without_a_gradient_for_every_row_only_the_steps_are_read(self) -> None:
        model = _TinyLM(seed=2)
        report = policy_gradient_update(model, _with_record(model, _rows()), _settings(max_row_grad_norm=None))
        self.assertEqual(report.gradient_log["steps"]["vectors"], 3)
        self.assertIsNone(report.gradient_log["cases"])

    def test_a_runs_logs_are_read_iteration_by_iteration(self) -> None:
        import contextlib
        import io

        from psse_env.rl import gradient_log

        with tempfile.TemporaryDirectory() as folder:
            for iteration, sign in enumerate((1.0, 1.0, -1.0)):
                model = _TinyLM(seed=2)
                rows = _rows()
                for row in rows:
                    row.advantage *= sign
                (Path(folder) / f"iteration_{iteration:03d}").mkdir()
                policy_gradient_update(model, _with_record(model, rows), _settings(),
                                       gradient_log_path=Path(folder) / f"iteration_{iteration:03d}" / "gradient_log.pt")
            (Path(folder) / "iteration_003").mkdir()  # an iteration without a log is passed over
            entries = gradient_log.read_run(folder)
            self.assertEqual([entry["iteration"] for entry in entries], ["iteration_000", "iteration_001", "iteration_002"])
            self.assertIsNone(entries[0]["cosine_with_the_update_before"])
            # The same rows give the same gradient; the same rows with every advantage reversed give its opposite.
            self.assertAlmostEqual(entries[1]["cosine_with_the_update_before"], 1.0, places=6)
            self.assertLess(entries[2]["cosine_with_the_update_before"], -0.9)
            self.assertEqual((entries[0]["steps"]["vectors"], entries[0]["cases"]["vectors"]), (3, 6))
            shown = io.StringIO()
            with contextlib.redirect_stdout(shown):
                self.assertEqual(gradient_log.main([folder]), 0)
            self.assertEqual(len([line for line in shown.getvalue().splitlines() if line.startswith("iteration_")]), 3)

    def test_a_preempted_update_resumes_its_log(self) -> None:
        settings = _settings()
        whole_model = _TinyLM(seed=4)
        with tempfile.TemporaryDirectory() as folder:
            whole_path = Path(folder) / "whole.pt"
            whole = policy_gradient_update(whole_model, _with_record(whole_model, _rows()), settings, gradient_log_path=whole_path)
            expected = torch.load(whole_path, map_location="cpu")
            # Cut inside the second step (after its first two rows), then inside the third.
            for cut in (7, 11):
                directory = Path(folder) / f"checkpoint{cut}"
                checkpoint = UpdateCheckpoint(directory=directory, save_model=_save_tiny, every_rows=1)
                first = _TinyLM(seed=4, fail_after=cut)
                rows = _with_record(_TinyLM(seed=4), _rows())
                with self.assertRaises(_Preempted):
                    policy_gradient_update(first, rows, settings, checkpoint=checkpoint)
                state = checkpoint.load_state()
                self.assertGreater(int(state["completed_chunks"]), 0)
                self.assertTrue((directory / state["gradient_log_file"]).is_file())
                self.assertEqual(len(list(directory.glob("gradient_log_*.pt"))), 1)
                resumed_model = _load_tiny(checkpoint.model_dir(), seed=4)
                path = Path(folder) / f"resumed{cut}.pt"
                resumed = policy_gradient_update(resumed_model, rows, settings, checkpoint=checkpoint, gradient_log_path=path)
                self.assertIsNotNone(resumed.resumed_from)
                self.assertTrue(torch.allclose(resumed_model.table, whole_model.table, atol=1e-7))
                self.assertIsNone(resumed.gradient_log["incomplete"])
                found = torch.load(path, map_location="cpu")
                self.assertEqual(len(found["steps"]), len(expected["steps"]))
                for mine, theirs in zip(found["steps"], expected["steps"]):
                    self.assertTrue(torch.allclose(mine["sketch"], theirs["sketch"], atol=1e-6))
                    self.assertEqual(mine["case_rows"], theirs["case_rows"])
                    for root, sketch in theirs["cases"].items():
                        self.assertTrue(torch.allclose(mine["cases"][root], sketch, atol=1e-6))
                self.assertEqual(resumed.gradient_log["rows_sketched"], whole.gradient_log["rows_sketched"])


if __name__ == "__main__":
    unittest.main()
