"""``research.minimal_env.adopt_evaluation``: an evaluation a run made of its own adapter becomes the baseline of a
run that starts from that adapter, and nothing that is not that evaluation does.

The run is the driver's own, with the stand-ins of ``research.minimal_env.test_rl_train`` in the model's place.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from research.minimal_env import adopt_evaluation
from research.minimal_env import test_rl_train as driver_tests
from research.minimal_env.rl_train import iteration_dir

try:
    import torch
except Exception:  # pragma: no cover - the driver's stand-in model needs torch
    torch = None


def setUpModule() -> None:
    driver_tests.setUpModule()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_run(folder: str, **overrides):
    """One iteration of a run, to its evaluation; returns the config and the iteration's folder."""
    config = driver_tests._config(folder, **overrides)
    for phase in ("rollout", "update", "evaluate"):
        driver_tests._run(config, phase)
    return config, iteration_dir(config, 0)


def _no_policy(config, adapter):
    def build():
        raise AssertionError("the baseline was evaluated again")

    return build


@unittest.skipIf(torch is None, "torch is not installed")
class AdoptEvaluationTests(unittest.TestCase):
    def test_a_runs_evaluation_of_its_adapter_is_the_baseline_of_a_run_that_starts_from_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins({}) as rl:
            first, iteration = _first_run(folder)
            written = _json(iteration / "evaluation.json")
            self.assertGreater(written["summary"]["totals"]["solved"], 0)  # the updated adapter repairs
            reference = Path(folder) / "reference.json"
            ids = [root["execution"]["scenario_id"] for root in driver_tests.ROOTS]
            reference.write_text(json.dumps({ids[0]: {"expert": True, "truth": True}, ids[1]: {"expert": False, "truth": True}}),
                                 encoding="utf-8")
            adopted = Path(folder) / "adopted"
            brief = adopt_evaluation.adopt(iteration, suite=Path(first.development_suite), output_dir=adopted, reference=reference)
            self.assertEqual((brief["cases"], brief["solved"], brief["episodes_copied"]),
                             (2, written["summary"]["totals"]["solved"], 2))
            self.assertEqual(sum(cell.get("cases", 0) for cell in brief["by_reference"].values()), 2)

            # The folder is one research.minimal_env.evaluate could have written: its settings in that module's
            # spelling, the adapter the driver evaluated, the same totals, the episodes byte for byte.
            payload = _json(adopted / "evaluation.json")
            limits = rl.apply_prompt_limits(first)
            self.assertEqual(payload["settings"], {
                "model_choice": first.model_choice, "load_in_4bit": False, "decoding": "greedy", "max_actions": int(first.max_actions),
                "table_versions": int(first.table_versions) or None, "max_input_tokens": str(limits["max_input_tokens"]),
                "max_new_tokens": str(limits["max_new_tokens"])})
            self.assertEqual(payload["adapter"], str(iteration / "adapter"))
            self.assertEqual(payload["summary"]["totals"], written["summary"]["totals"])
            self.assertEqual(payload["adopted_from"], {"iteration_dir": str(iteration), "iteration": 0})
            self.assertEqual([entry["scenario_id"] for entry in payload["episodes"]], ids)
            for source in (iteration / "evaluation" / "episodes").iterdir():
                self.assertEqual((adopted / "episodes" / source.name).read_bytes(), source.read_bytes(), source.name)

            # A run that starts from that adapter takes it as its baseline and builds no policy for it.
            def second(name: str, baseline_from: Path):
                return driver_tests._config(folder, initial_adapter=str(iteration / "adapter"), baseline_evaluation=True,
                                            baseline_from=str(baseline_from), output_dir=str(Path(folder) / name))

            with mock.patch.object(rl, "greedy_policy_factory", _no_policy):
                config = second("second", adopted)
                self.assertEqual(driver_tests._run(config, "baseline", shard=(0, 2)), {"shard": "0/2", "evaluated": 0})
                taken = driver_tests._run(config, "baseline")
            self.assertEqual((taken["solved"], taken["baseline_source"]), (written["summary"]["totals"]["solved"], str(adopted)))
            self.assertEqual(rl.load_manifest(config).phase, "rollout")

            # What the copy is for.  The iteration's own folder is refused: the driver spells its settings another
            # way.  And the folder of its episodes holds no evaluation.json, so the run evaluates the adapter again.
            with self.assertRaisesRegex(ValueError, "not an evaluation of this run's starting adapter"):
                driver_tests._run(second("direct", iteration), "baseline")
            again = driver_tests._run(second("episodes_folder", iteration / "evaluation"), "baseline")
            self.assertEqual(again["baseline_source"], "evaluated by this run")

    def test_a_second_call_copies_nothing_and_another_evaluation_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins({}):
            first, iteration = _first_run(folder)
            suite, adopted = Path(first.development_suite), Path(folder) / "adopted"
            adopt_evaluation.adopt(iteration, suite=suite, output_dir=adopted)
            before = (adopted / "evaluation.json").read_bytes()
            self.assertEqual(adopt_evaluation.adopt(iteration, suite=suite, output_dir=adopted)["episodes_copied"], 0)
            self.assertEqual((adopted / "evaluation.json").read_bytes(), before)
            # A copy cut short (an episode missing, no summary) is completed.
            partial = Path(folder) / "partial"
            (partial / "episodes").mkdir(parents=True)
            name = sorted(path.name for path in (adopted / "episodes").iterdir())[0]
            (partial / "episodes" / name).write_bytes((adopted / "episodes" / name).read_bytes())
            self.assertEqual(adopt_evaluation.adopt(iteration, suite=suite, output_dir=partial)["episodes_copied"], 1)
            self.assertEqual(_json(partial / "evaluation.json")["summary"], _json(adopted / "evaluation.json")["summary"])
            # A folder that holds the evaluation of another adapter is left as it is.
            other = _json(adopted / "evaluation.json")
            (adopted / "evaluation.json").write_text(json.dumps({**other, "adapter": str(Path(folder) / "another")}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already holds another evaluation"):
                adopt_evaluation.adopt(iteration, suite=suite, output_dir=adopted)

    def test_what_is_not_a_finished_evaluation_of_every_case_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins({}):
            first, iteration = _first_run(folder)
            suite = Path(first.development_suite)
            source = iteration / "evaluation.json"
            written = source.read_text(encoding="utf-8")
            found = json.loads(written)

            def refused(pattern: str, name: str, where: Path = iteration) -> None:
                with self.assertRaisesRegex(ValueError, pattern, msg=name):
                    adopt_evaluation.adopt(where, suite=suite, output_dir=Path(folder) / name)
                self.assertFalse((Path(folder) / name / "evaluation.json").exists(), name)

            refused("holds no evaluation", "nowhere", Path(folder) / "no_such_iteration")
            # An episode missing: the evaluation is not one of every case of the suite.
            episode = sorted((iteration / "evaluation" / "episodes").iterdir())[0]
            kept = episode.read_bytes()
            episode.unlink()
            refused("has no episode of the case", "episode_missing")
            episode.write_bytes(kept)
            # Totals that the episodes do not give.
            totals = {**found["summary"]["totals"], "solved": found["summary"]["totals"]["solved"] + 1}
            source.write_text(json.dumps({**found, "summary": {**found["summary"], "totals": totals}}), encoding="utf-8")
            refused("do not summarize to the totals", "other_totals")
            # Settings that are not all recorded, or not the ones an evaluation is made under.
            for name, settings, pattern in (
                    ("no_limits", {key: value for key, value in found["settings"].items() if key != "prompt_limits"}, "no prompt limits"),
                    ("no_precision", {**found["settings"], "precision": None}, "precision"),
                    ("sampled", {**found["settings"], "decoding": "sampled"}, "not greedy"),
                    ("no_budget", {**found["settings"], "max_actions": None}, "records no max_actions")):
                source.write_text(json.dumps({**found, "settings": settings}), encoding="utf-8")
                refused(pattern, name)
            source.write_text(written, encoding="utf-8")
            adopt_evaluation.adopt(iteration, suite=suite, output_dir=Path(folder) / "good")  # restored: taken

    def test_an_evaluation_the_run_skipped_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins({}):
            first, iteration = _first_run(folder, evaluate_every=2)
            self.assertIn("skipped", _json(iteration / "evaluation.json")["summary"])
            with self.assertRaisesRegex(ValueError, "was skipped"):
                adopt_evaluation.adopt(iteration, suite=Path(first.development_suite), output_dir=Path(folder) / "adopted")

    def test_the_command_prints_what_it_adopted_and_names_a_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins({}):
            first, iteration = _first_run(folder)
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                code = adopt_evaluation.main(["--iteration-dir", str(iteration), "--suite", first.development_suite,
                                              "--output-dir", str(Path(folder) / "adopted")])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(printed.getvalue())["adapter"], str(iteration / "adapter"))
            with self.assertRaises(SystemExit) as stopped:
                adopt_evaluation.main(["--iteration-dir", str(Path(folder) / "nowhere"), "--suite", first.development_suite,
                                       "--output-dir", str(Path(folder) / "other")])
            self.assertIn("holds no evaluation", str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
