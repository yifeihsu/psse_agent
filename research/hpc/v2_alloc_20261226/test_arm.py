"""The full-spectrum allocation arm's cell: its roster, its configs, a pinned round through the real driver, and its
job loop.

What stands in for the model is what stands in for it in the driver's own tests (``research.minimal_env.test_rl_train``):
scripted policies and the tiny model.  The job loop is run with a stand-in for ``arm.py`` that only keeps the run's
place, so the test reads the order of the calls a job makes, not what they compute.  None of this measures accuracy.

    python -m unittest research.hpc.v2_alloc_20261226.test_arm          (from the checkout; also what `stage.sh check` runs)
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv  # noqa: E402
from psse_env.minimal.forks import ForkStore, better_branches  # noqa: E402
from psse_env.research_models import GEMMA4_12B  # noqa: E402
from psse_env.rl.rollout import TrajectoryStore, sample_seed  # noqa: E402
from psse_env.rl.train import iteration_dir  # noqa: E402
from research.hpc.v2_alloc_20261226 import arm  # noqa: E402
from research.minimal_env import allocation_training, rl_train, suites  # noqa: E402
from research.minimal_env import test_rl_train as fixture  # noqa: E402
from research.minimal_env.rl_train import MinimalRLConfig  # noqa: E402

torch = fixture.torch


def _fake_case(name: str, klass: str, *, readings: float, solved: bool = True) -> dict:
    return {"execution": {"scenario_id": name, "measurements": {"values": [readings, readings + 1.0]}},
            "grouping": {"physical_root_fingerprint": f"physical_{name}"},
            "audit": {"compound": {"class": klass, "truth_pass": {"solved": solved}}}}


def _fake_model_cache(folder: Path, *, model_type: str = GEMMA4_12B.architecture, weights: bool = True) -> Path:
    """A model cache that holds the base model's snapshot at the pinned revision: its config and, unless told
    otherwise, a file of weights (a few bytes: the check looks the files up and loads nothing)."""
    snapshot = folder / ("models--" + GEMMA4_12B.model_id.replace("/", "--")) / "snapshots" / GEMMA4_12B.revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    if weights:
        (snapshot / "model.safetensors").write_bytes(b"weights")
    return folder


def _fake_suite(folder: Path, classes: dict[str, list[dict]]) -> Path:
    (folder / "suite").mkdir(parents=True)
    for name, cases in classes.items():
        (folder / "suite" / f"{name}.json").write_text(json.dumps(cases), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({"plan": {name: len(cases) for name, cases in classes.items()}}), encoding="utf-8")
    return folder


class RosterTests(unittest.TestCase):
    def _inputs(self, folder: Path) -> tuple[Path, Path, Path]:
        classes = {klass: [_fake_case(f"{klass}{index}", klass, readings=100.0 * offset + index, solved=index != 0)
                           for index in range(6)]
                   for offset, klass in enumerate(("hif", "harmonic", "unbalance"))}
        suite = _fake_suite(folder / "train", classes)
        selection = folder / "selection_cases.json"
        held = ["hif5", "harmonic4"]
        selection.write_text(json.dumps({"train": sorted(case["execution"]["scenario_id"] for cases in classes.values()
                                                         for case in cases if case["execution"]["scenario_id"] not in held),
                                         "validation": held}), encoding="utf-8")
        dev = _fake_suite(folder / "dev", {"hif": [_fake_case("dev0", "hif", readings=9000.0)]})
        return suite, selection, dev

    def test_the_roster_takes_training_cases_of_every_class_and_none_that_was_held_out(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            suite, selection, dev = self._inputs(Path(folder))
            record = arm.build_roster(suite, selection, Path(folder) / "data", dev=dev, per_class=3, seed=7)
            self.assertEqual((record["cases"], record["per_class"], sorted(record["classes"])), (9, 3, ["harmonic", "hif", "unbalance"]))
            chosen = {name: entry["cases"] for name, entry in record["classes"].items()}
            self.assertFalse({"hif5", "harmonic4"} & {case for cases in chosen.values() for case in cases})
            self.assertEqual({name: (entry["eligible"], entry["held_out"]) for name, entry in record["classes"].items()},
                             {"hif": (5, 1), "harmonic": (5, 1), "unbalance": (6, 0)})
            # The count of chosen cases the true diagnosis repairs is for the reader; a case it does not repair stays in.
            self.assertEqual(record["repaired_by_the_true_diagnosis"],
                             sum(1 for cases in chosen.values() for case in cases if not case.endswith("0")))
            written = suites.load_suite(Path(folder) / "data" / "train")
            # The written suite reads back class by class (by name), each class in the order it was chosen.
            self.assertEqual([case["execution"]["scenario_id"] for case in written],
                             [case for name in sorted(chosen) for case in chosen[name]])
            self.assertEqual(arm.verify_data(Path(folder) / "data")["cases"], 9)
            self.assertEqual(record["repeated_within_the_roster"], {"physical": 0, "readings": 0})
            # The same seed chooses the same cases; the choice reads ids alone.
            again = arm.build_roster(suite, selection, Path(folder) / "again", dev=dev, per_class=3, seed=7)
            self.assertEqual({name: entry["cases"] for name, entry in again["classes"].items()}, chosen)
            other = arm.build_roster(suite, selection, Path(folder) / "other", dev=dev, per_class=3, seed=8)
            self.assertNotEqual({name: entry["cases"] for name, entry in other["classes"].items()}, chosen)
            with self.assertRaisesRegex(RuntimeError, "built once"):
                arm.build_roster(suite, selection, Path(folder) / "data", dev=dev, per_class=3, seed=7)
            target = Path(folder) / "data" / "train" / "suite" / "hif.json"
            target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "not the file the roster wrote"):
                arm.verify_data(Path(folder) / "data")

    def test_a_case_the_development_suite_also_holds_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            suite, selection, _dev = self._inputs(Path(folder))
            for number, twin in enumerate(({"execution": {"scenario_id": "unbalance3", "measurements": {"values": [1.0]}}},
                                           _fake_case("other", "hif", readings=203.0),
                                           {**_fake_case("another", "hif", readings=7.0),
                                            "grouping": {"physical_root_fingerprint": "physical_unbalance3"}})):
                dev = _fake_suite(Path(folder) / f"dev{number}", {"hif": [twin]})
                with self.assertRaisesRegex(RuntimeError, "with a development case"):
                    # All six cases of the class are taken, so the twin's case is among them.
                    arm.build_roster(suite, selection, Path(folder) / f"data{number}", dev=dev, per_class=5, seed=1)
            with self.assertRaisesRegex(RuntimeError, "the roster takes 6"):
                arm.build_roster(suite, selection, Path(folder) / "many", per_class=6)


class ConfigTests(unittest.TestCase):
    def _configs(self, smoke: bool = False) -> dict[str, dict]:
        home = Path("/scratch/yx3882/v2_alloc_20261226")
        return {name: arm.arm_config(home, name, adapter=home / "frozen" / "c384", smoke=smoke) for name in arm.ARMS}

    def test_the_three_arms_differ_in_the_forks_alone(self) -> None:
        configs = self._configs()
        for name, payload in configs.items():
            config = MinimalRLConfig(**payload)
            config.validate()
            rule = allocation_training.settings(config)
            self.assertEqual((config.contract, config.samples_per_root, rule.unsolved_samples, dict(rule.strata)),
                             (CONTRACT_V2, 4, (8,), {"key": "compound_class", "per_stratum": 1}))
            self.assertEqual((rule.fork_unsolved, rule.fork_looks_only, config.fork_settings().enabled),
                             {"forks": (True, False, True), "looks": (True, True, True), "plain": (False, False, False)}[name])
            # A fork row needs a branch that returns at least what the rule calls solved: one line for both.
            self.assertEqual(config.fork_settings().min_target_return, None if name == "plain" else rule.solved_return)
            self.assertEqual((rule.solved_return, rule.fork_max_states), (0.55, None))
            settings = config.update_settings(0)
            self.assertTrue(settings.gradient_log and settings.carry_optimizer)
            self.assertEqual((settings.optimizer_steps, settings.fresh_optimizer_steps, config.evaluate_every), (8, 1, 4))
        forks, looks, plain = (copy.deepcopy(configs[name]) for name in arm.ARMS)
        self.assertEqual(looks["allocation"].pop("fork_looks_only"), True)
        for payload in (forks, looks, plain):
            payload.pop("output_dir")
        self.assertEqual(forks, looks)
        self.assertEqual(forks.pop("forks"), arm.FORKS)
        self.assertEqual(plain.pop("forks"), {"enabled": False})
        self.assertEqual(forks["allocation"].pop("fork_unsolved"), True)
        for key in arm.SUPERVISED:
            forks["update"].pop(key)
        self.assertEqual(forks, plain)

    def test_the_arms_are_the_drivers_examples_with_the_ladder_cut_at_eight(self) -> None:
        folder = Path(rl_train.__file__).parent
        example = json.loads((folder / "rl_allocation_v2_forks_config_example.json").read_text(encoding="utf-8"))
        mine = self._configs()["forks"]
        self.assertEqual(mine["forks"], example["forks"])
        self.assertEqual(mine["forks"]["min_target_return"], mine["allocation"]["solved_return"])
        self.assertEqual(mine["update"], example["update"])
        self.assertEqual(mine["rows"], example["rows"])
        self.assertEqual(mine["reward"], example["reward"])
        self.assertEqual({**mine["allocation"], "unsolved_samples": [8, 16]}, example["allocation"])

    def test_a_smoke_differs_from_its_arm_in_size_alone(self) -> None:
        arms, smokes = self._configs(), self._configs(smoke=True)
        for name in arm.ARMS:
            whole, small = copy.deepcopy(arms[name]), copy.deepcopy(smokes[name])
            MinimalRLConfig(**small).validate()
            changed = {key for key in set(whole) | set(small) if whole.get(key) != small.get(key)}
            self.assertEqual(changed, {"output_dir", "samples_per_root", "development_limit", "evaluate_every",
                                       "baseline_evaluation", "allocation"})
            rule = {key for key in set(whole["allocation"]) | set(small["allocation"])
                    if whole["allocation"].get(key) != small["allocation"].get(key)}
            # With forks, one more: the smoke forks a case at its first state only (what bounds its time).
            forked = name != "plain"
            self.assertEqual(rule, {"strata", "cases_per_iteration", "initial_samples", "mixed_samples", "unsolved_samples"}
                             | ({"fork_max_states"} if forked else set()))
            self.assertEqual(small["allocation"].get("fork_max_states"), 1 if forked else None)
            self.assertNotIn("fork_max_states", whole["allocation"])
            # Which branch gives a row is the arm's, not a matter of size.
            self.assertEqual(small["forks"], whole["forks"])


@unittest.skipIf(torch is None, "local torch needed")
class ModelFilesTests(unittest.TestCase):
    """The look-up of the base model's files, as the loader makes it and with nothing loaded."""

    # What the look-up reads of a run's config: the driver's model choice "12b" resolves to these.
    CONFIG = types.SimpleNamespace(base_model=GEMMA4_12B.model_id, base_revision=GEMMA4_12B.revision,
                                   architecture=GEMMA4_12B.architecture, local_files_only=True)

    def test_the_base_model_is_found_in_the_cache_at_the_pinned_revision(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            cache = _fake_model_cache(Path(folder) / "cache")
            found = arm.model_files(self.CONFIG, cache_dir=cache)
            self.assertEqual((found["model"], found["revision"], found["weights"]),
                             (GEMMA4_12B.model_id, GEMMA4_12B.revision, ["model.safetensors"]))
            self.assertEqual(Path(found["folder"]).name, GEMMA4_12B.revision)

    def test_a_cache_without_the_model_is_refused_and_named(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / "login_shell_cache"
            empty.mkdir()
            with self.assertRaisesRegex(RuntimeError, "not where this job reads it.*login_shell_cache"):
                arm.model_files(self.CONFIG, cache_dir=empty)

    def test_a_snapshot_without_weights_or_of_another_model_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "no weights beside"):
                arm.model_files(self.CONFIG, cache_dir=_fake_model_cache(Path(folder) / "a", weights=False))
            with self.assertRaisesRegex(RuntimeError, "is a 'gemma4' model"):
                arm.model_files(self.CONFIG, cache_dir=_fake_model_cache(Path(folder) / "b", model_type="gemma4"))


class RunTests(unittest.TestCase):
    """A pinned run of the forks arm's smoke config, phase by phase, with the driver's stand-ins for the model."""

    @classmethod
    def setUpClass(cls) -> None:
        fixture.setUpModule()

    def _home(self, folder: Path) -> tuple[Path, Path, Path]:
        """A run's folder with a roster of two classes x three copies of the fixture's meter case, a development
        file of two more copies with its reference, and an adapter folder as a supervised pass leaves one."""
        def copy_of(name: str, klass: str) -> dict:
            case = copy.deepcopy(fixture.ROOTS[0])
            case["execution"]["scenario_id"] = name
            for holder in (case, case.get("grouping") or {}):
                if "scenario_id" in holder:
                    holder["scenario_id"] = name
            case.setdefault("audit", {}).setdefault("compound", {})["class"] = klass
            return case

        home = folder / "home"
        source = _fake_suite(folder / "train", {klass: [copy_of(f"{klass}{index}", klass) for index in range(3)]
                                                for klass in ("alpha", "beta")})
        selection = folder / "selection_cases.json"
        selection.write_text(json.dumps({"train": [f"{klass}{index}" for klass in ("alpha", "beta") for index in range(3)],
                                         "validation": ["none"]}), encoding="utf-8")
        # The copies share their readings, so the check against the development suite is left out here.
        arm.build_roster(source, selection, home / "data", per_class=3, seed=3)
        dev = folder / "dev.json"
        dev.write_text(json.dumps([copy_of("dev0", "alpha"), copy_of("dev1", "beta")]), encoding="utf-8")
        reference = folder / "reference.json"
        reference.write_text(json.dumps({name: {"expert": None, "truth": True} for name in ("dev0", "dev1")}), encoding="utf-8")
        adapter = folder / "checkpoint-384"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
        (adapter / "optimizer.pt").write_bytes(b"not copied")
        (adapter / "trainer_state.json").write_text(json.dumps({"global_step": 384}), encoding="utf-8")
        arm.pin(home, adapter=adapter, name="c384", dev=dev, reference=reference)
        return home, adapter, dev

    def _stand_ins(self, home: Path):
        """The driver's stand-ins, the second contract's environment, and samples that repair every second case's
        first sample only (a mixed screen) and none of the others' (a case for the forks)."""
        config = arm.load_config(home, "forks", smoke=True)
        cases = [case["execution"]["scenario_id"] for case in suites.load_suite(home / "data" / "train")]
        repairs = {sample_seed(config.seed + iteration, case, index): (number % 2 == 0 and index == 0)
                   for iteration in range(2) for number, case in enumerate(cases) for index in range(8)}

        def sampling(_config, adapter):
            return lambda seed: fixture._Scripted(repair=repairs[int(seed)])

        def environment(config_):
            return MinimalDiagnosisEnv(fixture.KERNEL, contract=str(config_.contract), max_actions=int(config_.max_actions),
                                       table_versions=int(config_.table_versions) or None)

        # The arm's own update settings run as they are.  Two things only the real model has are stood in for:
        # the reference adapter of the KL term (the tiny model is its own reference, so the term is zero) and
        # sampling records that are the trained model's own probabilities (the scripted policies report fixed ones,
        # which the update's on-policy check would rightly refuse).
        from psse_env.rl import update as update_module
        from psse_env.rl.test_update import _TinyLM, _with_record

        build = rl_train.build_rows

        def recorded_rows(groups, **options):
            rows, found = build(groups, **options)
            _with_record(_TinyLM(seed=3), rows)
            return rows, found

        def own_reference(model, **options):
            return lambda row: update_module.completion_logprobs(model, row, **options).detach()

        @contextlib.contextmanager
        def patched():
            # The driver's stand-ins first; this test's own replace three of them.
            with fixture._stand_ins({}), mock.patch.multiple(
                    rl_train, sampling_policy_factory=sampling, environment=environment, build_rows=recorded_rows), \
                    mock.patch.object(update_module, "peft_reference_logprobs", own_reference):
                yield

        return patched()

    def test_a_pinned_smoke_round_runs_phase_by_phase(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home, adapter, _dev = self._home(Path(folder))
            anchor = arm.read(home / "out" / "anchor.json")
            self.assertEqual((anchor["adapter"]["name"], anchor["adapter"]["trainer_global_step"], anchor["data"]["cases"]),
                             ("c384", 384, 6))
            # The adapter is the run's own copy: what a pass rotates away later does not take it along.
            frozen = home / "frozen" / "c384"
            self.assertEqual(sorted(path.name for path in frozen.iterdir()),
                             ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json"])
            self.assertEqual(sorted(anchor["configs"]), sorted(f"{prefix}{name}.json" for name in arm.ARMS for prefix in ("", "smoke_")))
            cache = _fake_model_cache(Path(folder) / "cache")
            with self._stand_ins(home), mock.patch("builtins.print"):
                found = arm.check(home, "forks", smoke=True, cache_dir=cache)
                self.assertEqual((found["cases_drawn_for_the_first_iteration"], found["environment"]["contract"]), (4, CONTRACT_V2))
                self.assertEqual(found["base_model_files"]["weights"], ["model.safetensors"])
                # The check is what stands between a model cache without the model and a card job.
                with self.assertRaisesRegex(RuntimeError, "not where this job reads it"):
                    arm.check(home, "forks", smoke=True, cache_dir=Path(folder) / "another_cache")
                self.assertEqual(arm.status(home, "forks", smoke=True), "0 rollout")
                with self.assertRaisesRegex(RuntimeError, "not at update"):
                    arm.phase(home, "forks", "update", smoke=True)
                for shard in ("0/2", "1/2"):
                    arm.phase(home, "forks", "rollout", shard=shard, smoke=True)
                self.assertEqual(arm.status(home, "forks", smoke=True), "0 rollout")   # a shard does not close the phase
                arm.phase(home, "forks", "rollout", smoke=True)
                config = arm.load_config(home, "forks", smoke=True)
                groups = TrajectoryStore(iteration_dir(config, 0) / "trajectories")
                sizes = sorted(len(groups.read_group(root)) for root in groups.roots())
                self.assertEqual(sizes, [4, 4, 4, 4])                                  # mixed and unsolved screens of two, topped up
                forked = [case for case, _payload in ForkStore(iteration_dir(config, 0) / "forks").iter()]
                self.assertEqual(len(forked), 2)                                       # the two cases no sample solved
                # What the update will teach of them: the forced correction that repairs each, a branch that
                # ends above the rule's solved line.  (The stand-in's own episode is one state long, so the
                # smoke's bound on the forked states leaves nothing out here.)
                taught = rl_train.stored_forks(iteration_dir(config, 0), config.fork_settings())
                self.assertEqual(sorted(str(payload["case"]) for payload in taught), sorted(forked))
                for payload in taught:
                    [row] = payload["better"]
                    self.assertEqual((row["state"], row["tool"]), (0, "correct_measurements"))
                    self.assertGreaterEqual(row["return"], allocation_training.settings(config).solved_return)
                arm.phase(home, "forks", "update", smoke=True)
                for shard in ("0/2", "1/2"):
                    arm.phase(home, "forks", "evaluate", shard=shard, smoke=True)
                arm.phase(home, "forks", "evaluate", smoke=True)
                self.assertEqual(arm.status(home, "forks", smoke=True), "1 rollout")
                lines = arm.report(home, "forks", smoke=True)
            self.assertEqual([line.get("iteration") for line in lines], ["iteration_000", None])
            self.assertEqual(lines[-1], {"run_is_at": "1 rollout"})
            round_ = lines[0]
            self.assertEqual((round_["rollout"]["groups"], round_["rollout"]["episodes"], round_["rollout"]["final"]),
                             (4, 16, {"all_solved": 0, "mixed": 2, "none_solved": 2}))
            self.assertEqual(round_["forks"]["cases_forked"], 2)
            self.assertTrue(round_["update"]["integrity_ok"])
            self.assertGreaterEqual(round_["update"]["supervised_rows"], 1)            # a forced correction became a row
            self.assertEqual(round_["evaluation"]["totals"]["cases"], 2)             # the two development cases
            self.assertIn("by_reference", round_["evaluation"])
            # Offline reads: the forks with their repaired flags, and the branches with what they cost.
            audit = arm.forks_read(home, "forks", 0, smoke=True)
            self.assertEqual((audit["cases_forked"], audit["totals"]["own_episode_unrepaired"]), (2, 2))
            branches = arm.branches_read(home, "forks", 0, smoke=True)
            self.assertEqual((branches["cases_with_a_branch"], branches["branches"]), (2, audit["totals"]["branches"]))
            self.assertIn("inspect", branches["by_forced_tool"])
            self.assertGreater(branches["branches_timed"], 0)
            self.assertGreaterEqual(branches["seconds_total"], branches["seconds_longest"])
            self.assertEqual(arm.adapter_of(home, "forks", "baseline"), frozen)
            # The run stands on what it was pinned with: another adapter, other data or another config is refused.
            with self.assertRaisesRegex(RuntimeError, "choose another name"):
                (adapter / "adapter_model.safetensors").write_bytes(b"other weights")
                arm.pin(home, adapter=adapter, name="c384", dev=_dev, reference=Path(folder) / "reference.json")
            (frozen / "adapter_model.safetensors").write_bytes(b"swapped")
            with self.assertRaisesRegex(RuntimeError, "changed after the run was pinned"):
                arm.status(home, "forks", smoke=True)

    def test_a_forked_case_no_branch_repairs_gives_no_row(self) -> None:
        """The first smoke of ``forks`` in small (2026-12-26): the adapter claims every case, and no forced call
        repairs one.  The best branch of such a case is to declare it unresolved at once."""

        class NeverRepairs(fixture._Scripted):
            def act_forced(self, observation: dict, tool: str) -> dict:
                # The stand-in's forced call is the case's true correction where the tool has one: not here.
                with mock.patch.dict(fixture.REPAIRS, {key: [] for key in list(fixture.REPAIRS)}):
                    return super().act_forced(observation, tool)

        with tempfile.TemporaryDirectory() as folder:
            home, _adapter, _dev = self._home(Path(folder))
            greedy = mock.patch.object(rl_train, "greedy_policy_factory",
                                       lambda config, adapter: (lambda: NeverRepairs(repair=False)))
            with self._stand_ins(home), greedy, mock.patch("builtins.print"):
                arm.phase(home, "forks", "rollout", smoke=True)
                config = arm.load_config(home, "forks", smoke=True)
                settings = config.fork_settings()
                out = iteration_dir(config, 0)
                forked = list(ForkStore(out / "forks").iter())
                self.assertEqual(len(forked), 2)
                for _case, payload in forked:
                    record = payload["record"]
                    self.assertLess(record["own"]["return"], -0.5)                     # the false claim
                    carried_out = [branch for branch in record["branches"]
                                   if branch["status"] == "ran" and branch.get("executed") and not branch.get("noop")]
                    best = max(carried_out, key=lambda branch: branch["return"])
                    self.assertEqual((best["tool"], best["action"]["arguments"]), ("finish", {"outcome": "unresolved"}))
                    self.assertGreater(best["return"] - record["own"]["return"], settings.min_gain)
                    self.assertLess(best["return"], settings.min_target_return)
                    # Read on the returns alone that call is the case's row.  Under the floor the case has none.
                    self.assertEqual([(item["tool"], item["action"]["arguments"]) for item in better_branches(record, settings.min_gain)],
                                     [("finish", {"outcome": "unresolved"})])
                    self.assertEqual(record["better"], [])
                self.assertEqual(rl_train.stored_forks(out, settings), [])
                report = arm.phase(home, "forks", "update", smoke=True)
            # The update is the sampled rows': the forks add nothing to it, and it is none the worse for that.
            self.assertTrue(report["integrity"]["ok"], report["integrity"])
            self.assertIsNotNone(report["update"])
            self.assertNotIn("one_step_forks", report["rows"])
            self.assertFalse(report["rows"].get("supervised_rows"))
            # The offline read still says what the search found: two cases forked, neither repaired by a forced step.
            audit = arm.forks_read(home, "forks", 0, smoke=True)
            self.assertEqual((audit["cases_forked"], audit["totals"]["own_episode_unrepaired"],
                              audit["totals"].get("unrepaired_cases_one_forced_step_repairs", 0),
                              audit["totals"].get("cases_with_a_better_branch", 0)), (2, 2, 0, 0))

    def test_the_looks_arm_forces_only_looks(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home, _adapter, _dev = self._home(Path(folder))
            with self._stand_ins(home), mock.patch("builtins.print"):
                arm.phase(home, "looks", "rollout", smoke=True)
                config = arm.load_config(home, "looks", smoke=True)
            tools = {branch["tool"] for _case, payload in ForkStore(iteration_dir(config, 0) / "forks").iter()
                     for branch in payload["record"]["branches"]}
            self.assertEqual(tools, {"inspect"})

    def test_a_smoke_forks_a_case_at_its_first_state_only(self) -> None:
        """The run's rule forks every state of a case; its smoke's, the first.  The greedy stand-in here looks at
        the estimate and then claims the case, so its own episode has two states and is not repaired."""
        look = {"tool": "inspect", "arguments": {"view": "estimate"}}

        class LooksThenClaims(fixture._Scripted):
            def act(self, observation: dict) -> dict:
                # The stand-in plays the case's script from its first state on: here the script is one look.
                with mock.patch.dict(fixture.REPAIRS, {key: [look] for key in list(fixture.REPAIRS)}):
                    return super().act(observation)

        with tempfile.TemporaryDirectory() as folder:
            home, _adapter, _dev = self._home(Path(folder))
            greedy = mock.patch.object(rl_train, "greedy_policy_factory",
                                       lambda config, adapter: (lambda: LooksThenClaims(repair=True)))
            states: dict[bool, set] = {}
            for smoke in (True, False):
                config = arm.load_config(home, "forks", smoke=smoke)
                payload = dict(config.as_dict())
                if not smoke:
                    # The run's own rule on the smoke's few cases (its draw by class needs the whole roster).
                    payload["allocation"] = {**payload["allocation"], **arm.SMOKE["allocation"]}
                    payload["allocation"].pop("strata")
                    payload["samples_per_root"] = arm.SMOKE["samples_per_root"]
                    payload["output_dir"] = str(Path(folder) / "whole")
                    payload["baseline_evaluation"] = False
                    config = MinimalRLConfig(**payload)
                    config.validate()
                self.assertEqual(allocation_training.settings(config).fork_max_states, 1 if smoke else None)
                with self._stand_ins(home), greedy, mock.patch("builtins.print"):
                    rl_train.run_phase(config, "rollout")
                records = [payload["record"] for _case, payload in ForkStore(iteration_dir(config, 0) / "forks").iter()]
                self.assertEqual(len(records), 2)
                self.assertEqual([record["states"] for record in records], [2, 2])
                states[smoke] = {branch["state"] for record in records for branch in record["branches"]}
                # The forced correction repairs the case at either state.  A row is the later one: the own look
                # before it leads there (``better_branches``), so the smoke, which stops at the first, has the
                # first state's.
                self.assertEqual([[item["state"] for item in record["better"]] for record in records],
                                 [[0], [0]] if smoke else [[1], [1]])
            self.assertEqual(states, {True: {0}, False: {0, 1}})


def _bash() -> str | None:
    """A bash that reads this machine's paths (on Windows: Git's, not the WSL launcher)."""
    found = shutil.which("bash")
    if found and "system32" in found.lower():
        for candidate in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
            if Path(candidate).is_file():
                return candidate
        return None
    return found


FAKE_ARM = r'''
"""A stand-in for arm.py in the job loop's dry run: it keeps the run's place and a list of the calls it got."""
import json, os, sys
from pathlib import Path

at = sys.argv.index("--home")
home = Path(sys.argv[at + 1])
args = [value for value in sys.argv[1:at] + sys.argv[at + 2:] if value != "--smoke"]
state_file, calls_file = home / "fake_state.json", home / "fake_calls.jsonl"
state = json.loads(state_file.read_text()) if state_file.is_file() else {"iteration": 0, "phase": "baseline"}
command = args[0]
if command == "status":
    print(state["iteration"], state["phase"])
elif command == "phase":
    name, operation = args[1], args[2]
    shard = args[args.index("--shard") + 1] if "--shard" in args else None
    with calls_file.open("a") as stream:
        stream.write(json.dumps({"arm": name, "operation": operation, "shard": shard, "at": [state["iteration"], state["phase"]],
                                 "threads": os.environ.get("OMP_NUM_THREADS"), "cache": os.environ.get("HF_HUB_CACHE")}) + "\n")
    if operation != state["phase"]:
        sys.exit(9)
    if os.environ.get("FAKE_FAIL") == f"{operation}:{shard}":
        sys.exit(4)
    if shard is None:
        order = ["baseline", "rollout", "update", "evaluate"]
        if operation == "evaluate":
            state = {"iteration": state["iteration"] + 1, "phase": "rollout"}
        else:
            state["phase"] = order[order.index(operation) + 1]
        state_file.write_text(json.dumps(state))
elif command in ("report", "branches"):
    print(json.dumps({"fake": command}))
'''


class JobLoopTests(unittest.TestCase):
    def test_the_scripts_parse(self) -> None:
        bash = _bash()
        if bash is None:
            self.skipTest("no bash on this machine")
        for name in ("stage.sh", "submit.sh", "status.sh", "deploy_from_windows.sh", "deploy_remote.sh"):
            text = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertNotIn(b"\r", text, name)
            done = subprocess.run([bash, "-n", str(HERE / name)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            # An apostrophe inside a ${N:?word} opens a quoted string: the lines up to the next apostrophe are
            # swallowed and the script still parses (the deploy's dry run found two assignments lost that way).
            for number, line in enumerate(text.decode("utf-8").splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                self.assertIsNone(re.search(r"\$\{[^}]*'", line), f"{name}:{number}: {line}")
                # A job gets the variables of the shell that submitted it, so what runs in one falls back on its
                # own default only for a name that is this cell's or the scheduler's: an HF_HOME the login shell
                # had sent both first smokes to a model cache without the model.
                if name in ("stage.sh", "submit.sh", "status.sh"):
                    for found in re.finditer(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-", line):
                        self.assertRegex(found.group(1), r"^(V2AL_[A-Z0-9_]+|SLURM_[A-Z0-9_]+|TMPDIR|CUDA_VISIBLE_DEVICES)$",
                                         f"{name}:{number}: {line}")

    def _run(self, bash: str, home: Path, *stage: str, **extra: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "V2AL_HOME": home.as_posix(), "V2AL_SOURCE": (home / "source").as_posix(),
               "V2AL_ARM_PY": str(home / "fake_arm.py"), "V2AL_PY": sys.executable, "CUDA_VISIBLE_DEVICES": "0",
               "TMPDIR": (home / "tmp").as_posix(), "PATH": (home / "bin").as_posix() + os.pathsep + os.environ["PATH"],
               # The cell names its model cache; the one the submitting shell has is not the job's.
               "V2AL_HF_HOME": (home / "hf").as_posix(), "HF_HOME": (home / "login_shell_cache").as_posix(), **extra}
        for name in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "SLURM_TMPDIR"):
            env.pop(name, None)
        script = home / "stage.sh"
        script.write_bytes((HERE / "stage.sh").read_bytes().replace(b"\r\n", b"\n"))
        return subprocess.run([bash, script.as_posix(), *stage], capture_output=True, text=True, env=env, timeout=600)

    def _deployed(self, bash: str, home: Path) -> None:
        """A run's folder as a deploy and a pin leave it, with stand-ins for the card, the lock and ``arm.py``."""
        for name in ("bin", "tmp", "data", "audit", "source"):
            (home / name).mkdir()
        (home / "fake_arm.py").write_text(FAKE_ARM, encoding="utf-8")
        # A card of 97,887 MiB (two workers), a lock that is always free, and the receipts a deploy leaves.
        for name, body in (("nvidia-smi", 'case "$*" in *-l*) exit 0;; esac\necho 97887\n'), ("flock", "exit 0\n")):
            (home / "bin" / name).write_bytes(f"#!/usr/bin/env bash\n{body}".encode("utf-8"))
            os.chmod(home / "bin" / name, 0o755)
        (home / "data" / "roster.json").write_text("{}", encoding="utf-8")
        git = ["git", "-C", str(home / "source"), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", "init", "-q", str(home / "source")], check=True)
        (home / "source" / "file").write_text("x", encoding="utf-8")
        subprocess.run([*git, "add", "file"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "one"], check=True)
        commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        (home / "audit" / "COMMIT").write_text(commit + "\n", encoding="utf-8")
        sums = subprocess.run([bash, "-c", "cd data && sha256sum roster.json > SHA256SUMS && cd .. && sha256sum data/SHA256SUMS > audit/pinned.sha256"],
                              cwd=home, capture_output=True, text=True)
        self.assertEqual(sums.returncode, 0, sums.stderr)

    def test_a_smoke_runs_one_round_and_is_cut_off_when_its_time_is_over(self) -> None:
        bash = _bash()
        if bash is None or shutil.which("git") is None or shutil.which("timeout") is None:
            self.skipTest("bash, git and timeout are needed")
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            self._deployed(bash, home)
            (home / "fake_state.json").write_text(json.dumps({"iteration": 0, "phase": "rollout"}), encoding="utf-8")
            # No time left for a phase: the smoke says so, calls none, and still writes its read-outs.
            short = self._run(bash, home, "smoke", "forks", V2AL_SMOKE_SECONDS="60")
            self.assertEqual(short.returncode, 0, short.stdout[-2000:] + short.stderr[-2000:])
            self.assertIn("the smoke's time is over at 0 rollout", short.stdout)
            self.assertIn("smoke forks has 60 s a start", short.stdout)
            self.assertFalse((home / "fake_calls.jsonl").exists())
            done = self._run(bash, home, "smoke", "forks")
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            # Left to itself a start has ten minutes less than its job (submit.sh): 170 minutes with forks.
            self.assertIn("smoke forks has 10200 s a start", done.stdout)
            found = [json.loads(line) for line in (home / "fake_calls.jsonl").read_text().splitlines()]
            self.assertEqual([item["operation"] for item in found if item["shard"] is None], ["rollout", "update", "evaluate"])
            self.assertEqual(len(found), 3 + 2 + 2)
            # Every process of the job read the cell's model cache, not the one its environment came with.
            self.assertEqual({os.path.normcase(os.path.normpath(item["cache"])) for item in found},
                             {os.path.normcase(os.path.normpath(str(home / "hf" / "hub")))})
            self.assertEqual(json.loads((home / "fake_state.json").read_text()), {"iteration": 1, "phase": "rollout"})
            for name in ("smoke_forks.report.jsonl", "smoke_forks.branches.json"):
                self.assertTrue((home / "out" / name).is_file(), name)
            # A phase that fails fails the smoke.
            (home / "fake_state.json").write_text(json.dumps({"iteration": 0, "phase": "rollout"}), encoding="utf-8")
            self.assertEqual(self._run(bash, home, "smoke", "forks", FAKE_FAIL="rollout:0/2").returncode, 1)
            # Without forks a start has 95 minutes, and the looks arm has what the forks arm has.
            for name, seconds in (("plain", 5700), ("looks", 10200)):
                (home / "fake_state.json").write_text(json.dumps({"iteration": 1, "phase": "rollout"}), encoding="utf-8")
                found = self._run(bash, home, "smoke", name)
                self.assertEqual(found.returncode, 0, found.stdout[-2000:] + found.stderr[-2000:])
                self.assertIn(f"smoke {name} has {seconds} s a start", found.stdout)

    def test_a_smoke_is_submitted_with_the_time_its_arm_needs(self) -> None:
        bash = _bash()
        if bash is None or shutil.which("git") is None:
            self.skipTest("bash and git are needed")
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            self._deployed(bash, home)
            # A stand-in for sbatch: it keeps the arguments it got and answers with a job id.
            (home / "bin" / "sbatch").write_bytes(
                b'#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >>"$V2AL_HOME/sbatch_calls.txt"\n'
                b'echo $((4000 + $(wc -l <"$V2AL_HOME/sbatch_calls.txt")))\n')
            os.chmod(home / "bin" / "sbatch", 0o755)
            script = home / "submit.sh"
            script.write_bytes((HERE / "submit.sh").read_bytes().replace(b"\r\n", b"\n"))
            env = {**os.environ, "V2AL_HOME": home.as_posix(), "PATH": (home / "bin").as_posix() + os.pathsep + os.environ["PATH"]}
            env.pop("V2AL_SBATCH", None)
            for stage in (("preflight", "c1", "/some/adapter"), ("smoke", "forks"), ("smoke", "looks"), ("smoke", "forks")):
                done = subprocess.run([bash, script.as_posix(), *stage], capture_output=True, text=True, env=env, timeout=300)
                self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])
            calls = (home / "sbatch_calls.txt").read_text(encoding="utf-8").splitlines()
            limits = {re.search(r"--job-name=v2al-(\S+)", call).group(1): re.search(r"--time=(\S+)", call).group(1) for call in calls}
            # The check (no card), the smoke without forks, and the two with them; a stage with an id is not sent twice.
            self.assertEqual(limits, {"check": "01:30:00", "smoke-plain": "01:45:00", "smoke-forks": "03:00:00", "smoke-looks": "03:00:00"})
            self.assertEqual(len(calls), 4)
            for call in calls[1:]:
                self.assertIn("--dependency=afterok:4001", call)
                self.assertIn("preemption=yes;requeue=true", call)
                self.assertIn("--constraint=a100|h100|h200|rtx6000|b200", call)
            # Nothing but the preflight and a smoke was asked for: no run.
            self.assertFalse([call for call in calls if " run " in call])

    def test_a_job_takes_the_run_phase_by_phase_and_stops_at_the_rounds_asked_for(self) -> None:
        bash = _bash()
        if bash is None or shutil.which("git") is None:
            self.skipTest("bash and git are needed")
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            self._deployed(bash, home)

            def calls() -> list[tuple]:
                path = home / "fake_calls.jsonl"
                found = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
                return [(item["operation"], item["shard"]) for item in found]

            done = self._run(bash, home, "run", "forks", "2")
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            sharded = lambda operation: sorted([(operation, "0/2"), (operation, "1/2")]) + [(operation, None)]
            round_ = sharded("rollout") + [("update", None)] + sharded("evaluate")
            found = calls()
            # Shards may be logged in either order; the closing call comes after both.
            self.assertEqual(len(found), 3 + 2 * 7)
            self.assertEqual(sorted(found[:2]) + found[2:3], sharded("baseline"))
            for start in (3, 10):
                block = found[start:start + 7]
                self.assertEqual(sorted(block[:2]) + block[2:4] + sorted(block[4:6]) + block[6:], round_)
            self.assertEqual(json.loads((home / "fake_state.json").read_text()), {"iteration": 2, "phase": "rollout"})
            self.assertIn("workers=2", done.stdout)
            # The update is one process with its threads; the sharded calls keep one thread each.
            threads = {json.loads(line)["operation"]: json.loads(line)["threads"] for line in (home / "fake_calls.jsonl").read_text().splitlines()}
            self.assertEqual((threads["update"], threads["rollout"]), ("8", "1"))
            # A second job finds the rounds done and calls nothing; a third asked for one more round runs it.
            self.assertEqual(self._run(bash, home, "run", "forks", "2").returncode, 0)
            self.assertEqual(len(calls()), 17)
            self.assertEqual(self._run(bash, home, "run", "forks", "3").returncode, 0)
            self.assertEqual(calls()[17:][2:4] + calls()[-1:], [("rollout", None), ("update", None), ("evaluate", None)])
            # A shard that fails stops the job before the phase is closed.
            before = len(calls())
            failed = self._run(bash, home, "run", "forks", "4", FAKE_FAIL="rollout:1/2")
            self.assertNotEqual(failed.returncode, 0)
            self.assertNotIn(("rollout", None), calls()[before:])
            self.assertEqual(json.loads((home / "fake_state.json").read_text()), {"iteration": 3, "phase": "rollout"})
            # A changed source or roster is refused before anything runs.
            (home / "source" / "file").write_text("y", encoding="utf-8")
            refused = self._run(bash, home, "run", "forks", "4")
            self.assertEqual((refused.returncode, len(calls())), (21, before + 2))


if __name__ == "__main__":
    unittest.main()
