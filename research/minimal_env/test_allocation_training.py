"""Adaptive rollout allocation in the RL driver, on the real numerical environment with stand-ins for the model.

The cases are copies of one generated case under different ids (the stand-in policies repair it or claim it, as a
plan says for every sample), so the tests exercise the rule, the store, the record, the scores and the update,
never accuracy.  The stand-ins are those of ``test_rl_train``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv
from psse_env.minimal.forks import ForkStore
from psse_env.rl import allocation
from psse_env.rl.advantages import group_advantages
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.rollout import TrajectoryStore, sample_seed
from psse_env.rl.train import iteration_dir
from research.minimal_env import allocation_training, rl_train
from research.minimal_env import test_rl_train as fixture
from research.minimal_env.rl_train import MinimalRLConfig

torch = fixture.torch

#: Screen 2, a mixed case to 4, a case without a solved sample to 4 and then 6: the rule in small.
RULE = {"cases_per_iteration": 6, "initial_samples": 2, "mixed_samples": 4, "unsolved_samples": [4, 6]}
#: Whether each sample of each case repairs it (the stand-in's script), in sample order.
PLAN = {
    "case00": [True, True],                               # solved in the screen: no more samples
    "case01": [True, False, False, False],                # a mixed screen: topped up once
    "case02": [False, False, False, True],                # solved first in the top-up: the ladder ends there
    "case03": [False] * 6,                                # never solved: the whole ladder
    "case04": [False, True, True, True],
    "case05": [False] * 6,
}
SIZES = {"case00": 2, "case01": 4, "case02": 4, "case03": 6, "case04": 4, "case05": 6}
CLASSES = ("a", "b", "c")


def setUpModule() -> None:
    fixture.setUpModule()


def _cases(count: int = 6) -> list[dict]:
    """Copies of the fixture's meter case (the one its true corrections repair) under ``count`` ids, three classes."""
    cases = []
    for index in range(count):
        case = copy.deepcopy(fixture.ROOTS[0])
        name = f"case{index:02d}"
        case["execution"]["scenario_id"] = name
        for holder in (case, case.get("grouping") or {}):
            if "scenario_id" in holder:
                holder["scenario_id"] = name
        case.setdefault("audit", {}).setdefault("compound", {})["class"] = CLASSES[index % len(CLASSES)]
        cases.append(case)
    return cases


def _config(folder: str, *, cases: int = 6, **overrides) -> MinimalRLConfig:
    suite = Path(folder) / "suite.json"
    if not suite.is_file():
        suite.write_text(json.dumps(_cases(cases)), encoding="utf-8")
    payload = {"development_suite": None, "baseline_evaluation": False, "samples_per_root": 2, "allocation": dict(RULE),
               "rows": dict(fixture.FOCUS_ROWS),
               "update": {"learning_rate": 0.01, "carry_optimizer": True, "chunk_by": "group", "max_row_grad_norm": 1.0}}
    payload.update(overrides)
    return fixture._config(folder, **payload)


def _planned(config: MinimalRLConfig, holder: dict, plan: dict | None = None):
    """A sampling stand-in that follows ``plan``: the sample with seed ``sample_seed(base, case, i)`` repairs the
    case or claims it as the plan's entry ``i`` says.  ``holder['fail_at']`` cuts the sampling after that many
    episodes, as a preemption does."""
    plan = plan or PLAN
    lookup = {sample_seed(config.seed + iteration, case, index): flag
              for iteration in range(3) for case, flags in plan.items() for index, flag in enumerate(flags)}

    def sampling(_config, adapter):
        def factory(seed):
            holder.setdefault("seeds", []).append(int(seed))
            if holder.get("fail_at") is not None and len(holder["seeds"]) > int(holder["fail_at"]):
                raise fixture._Stop()
            return fixture._Scripted(repair=lookup[int(seed)])

        return factory

    return mock.patch.object(rl_train, "sampling_policy_factory", sampling)


def _groups(config: MinimalRLConfig, iteration: int = 0) -> dict[str, list]:
    store = TrajectoryStore(iteration_dir(config, iteration) / "trajectories")
    return {root: store.read_group(root) for root in store.roots()}


def _files(config: MinimalRLConfig, iteration: int = 0) -> dict[str, str]:
    folder = iteration_dir(config, iteration) / "trajectories" / "groups"
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.glob("*.jsonl"))}


class ConfigTests(unittest.TestCase):
    def test_the_block_is_checked_with_what_it_does_not_go_with(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            config = _config(folder)
            self.assertEqual(allocation_training.settings(config).largest_group, 6)
            for bad in (dict(samples_per_root=4), dict(roots_per_iteration=2), dict(advantage_scale="group"),
                        dict(root_sampling={"mode": "stratified", "key": "compound_class", "counts": {"a": 1}}),
                        dict(update={"learning_rate": 0.01, "chunk_by": "trajectory"}),
                        dict(allocation={**RULE, "fork_unsolved": True}),
                        dict(allocation={**RULE, "strata": {"key": "difficulty", "per_stratum": 1}}),
                        dict(allocation={**RULE, "unsolved_samples": [2]}), dict(allocation={"initial_samples": 2})):
                with self.assertRaises(ValueError, msg=str(bad)):
                    _config(folder, **bad)
            # A run without the block reads as it did: the field is not in its record.
            self.assertNotIn("allocation", fixture._config(folder).as_dict())
            self.assertEqual(config.as_dict()["allocation"], RULE)
            path = Path(folder) / "rl.json"
            path.write_text(json.dumps(config.as_dict()), encoding="utf-8")
            self.assertEqual(MinimalRLConfig.load(path).allocation, RULE)

    def test_the_draw_takes_the_same_number_of_cases_from_every_class(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            config = _config(folder, cases=12, allocation={**RULE, "cases_per_iteration": None,
                                                           "strata": {"key": "compound_class", "per_stratum": 2}})
            suite = rl_train.load_suite(config.training_suite)
            seen: list[str] = []
            for iteration in range(2):
                drawn, report = allocation_training.draw(config, suite, iteration)
                by_class: dict[str, int] = {}
                for case in drawn:
                    by_class[case["audit"]["compound"]["class"]] = by_class.get(case["audit"]["compound"]["class"], 0) + 1
                self.assertEqual(by_class, {"a": 2, "b": 2, "c": 2})
                self.assertEqual((report["mode"], report["cases"], report["drawn"]), ("stratified", 6, {"a": 2, "b": 2, "c": 2}))
                self.assertEqual(report["iterations_before_a_case_repeats"], 2)
                seen.extend(case["execution"]["scenario_id"] for case in drawn)
            # Every case of a class is used before one comes round again, and the driver's own draw is the same.
            self.assertEqual(len(set(seen)), 12)
            self.assertEqual([case["execution"]["scenario_id"] for case in rl_train.select_iteration_roots(config, suite, 1)], seen[6:])
            explicit = _config(folder, cases=12, allocation={**RULE, "cases_per_iteration": 4,
                                                             "strata": {"key": "compound_class", "counts": {"a": 3, "b": 1, "c": 0}}})
            drawn, report = allocation_training.draw(explicit, suite, 0)
            self.assertEqual(report["drawn"], {"a": 3, "b": 1})
            sliced, report = allocation_training.draw(_config(folder, cases=12, allocation={**RULE, "cases_per_iteration": 4}), suite, 1)
            self.assertEqual((report["mode"], len(sliced), report["iterations_before_a_case_repeats"]), ("permutation", 4, 3))
            with self.assertRaisesRegex(ValueError, "exceed the stratum sizes"):
                allocation_training.draw(_config(folder, cases=12, allocation={
                    **RULE, "cases_per_iteration": None, "strata": {"key": "compound_class", "per_stratum": 5}}), suite, 0)

    def test_the_example_configs_load_and_set_the_rule_for_each_contract(self) -> None:
        folder = Path(rl_train.__file__).parent
        first = MinimalRLConfig.load(folder / "rl_allocation_config_example.json")
        second = MinimalRLConfig.load(folder / "rl_allocation_v2_config_example.json")
        self.assertEqual((first.contract, second.contract), ("minimal_env_v1", CONTRACT_V2))
        rule, spectrum = allocation_training.settings(first), allocation_training.settings(second)
        # The three classical error types: 40 cases a round, a case without a solved sample to 8.
        self.assertEqual((rule.cases_per_iteration, rule.unsolved_samples, dict(rule.strata)), (40, (8,), {}))
        # The full spectrum: one case of every error class a round, and one more rung for a case nothing solved.
        self.assertEqual((spectrum.cases_per_iteration, spectrum.unsolved_samples, dict(spectrum.strata)),
                         (None, (8, 16), {"key": "compound_class", "per_stratum": 1}))
        for config in (first, second):
            settings = config.update_settings(0)
            self.assertTrue(settings.gradient_log and settings.bounds_rows)
            self.assertEqual((config.samples_per_root, config.advantage_scale, settings.chunk_by), (4, "none", "group"))
            self.assertFalse(config.fork_settings().enabled)
        # Apart from the contract, the suites and the draw, the two are one treatment.
        left, right = first.as_dict(), second.as_dict()
        for key in ("output_dir", "training_suite", "development_suite", "reference", "initial_adapter", "contract", "allocation"):
            left.pop(key), right.pop(key)
        self.assertEqual(left, right)
        left_rule, right_rule = dict(first.allocation), dict(second.allocation)
        for key in ("cases_per_iteration", "strata", "unsolved_samples"):
            left_rule.pop(key, None), right_rule.pop(key, None)
        self.assertEqual(left_rule, right_rule)

    def test_the_fork_example_adds_the_forks_of_the_unsolved_cases_and_nothing_else(self) -> None:
        folder = Path(rl_train.__file__).parent
        plain = MinimalRLConfig.load(folder / "rl_allocation_v2_config_example.json")
        forked = MinimalRLConfig.load(folder / "rl_allocation_v2_forks_config_example.json")
        self.assertTrue(allocation_training.settings(forked).fork_unsolved)
        settings = forked.fork_settings()
        self.assertTrue(settings.enabled and settings.skip_unbeatable_cases and settings.ignore_noop_inspect)
        self.assertEqual((settings.min_gain, settings.state_beam_size, settings.scalar_only), (0.1, 0, False))
        # The fork rows are read as the first contract's fork arm read them, with one thing added: a row needs a
        # branch that returns at least the rule's solved line, so a forked case no branch repairs teaches nothing.
        earlier = json.loads((folder.parent / "hpc" / "minimal_rl_20261128" / "rl_stage_c1_from_sft.json").read_text(encoding="utf-8"))
        self.assertNotIn("min_target_return", earlier["forks"])
        self.assertEqual(forked.forks, {**earlier["forks"], "min_target_return": 0.55})
        self.assertEqual(settings.min_target_return, allocation_training.settings(forked).solved_return)
        added = {key: value for key, value in forked.update.items() if plain.update.get(key) != value}
        self.assertEqual(added, {key: earlier["update"][key] for key in
                                 ("supervised_normalization", "scale_supervised_row_bound", "kl_on_supervised",
                                  "supervised_max_seq_logprob")})
        left, right = plain.as_dict(), forked.as_dict()
        for key in ("output_dir", "forks", "update"):
            left.pop(key), right.pop(key)
        right["allocation"] = {key: value for key, value in right["allocation"].items() if key != "fork_unsolved"}
        self.assertEqual(left, right)

    def test_the_check_names_the_screen_and_the_most_the_rule_can_add(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            found = rl_train.check(_config(folder))
            self.assertEqual((found["cases_drawn_for_the_first_iteration"], found["episodes_per_iteration"],
                              found["episodes_per_iteration_at_most"]), (6, 12, 36))
            self.assertEqual(found["allocation"]["unsolved_samples"], [4, 6])
            self.assertEqual(found["allocation_draw"]["mode"], "permutation")


@unittest.skipIf(torch is None, "local torch needed")
class IterationTests(unittest.TestCase):
    def test_one_iteration_samples_by_the_rule_and_updates_on_the_groups_that_differ(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            holder: dict = {}
            config = _config(folder, update={"learning_rate": 0.01, "carry_optimizer": True, "chunk_by": "group",
                                             "max_row_grad_norm": 1.0, "gradient_log": True, "gradient_log_dim": 4096})
            out = iteration_dir(config, 0)
            with fixture._stand_ins(holder), _planned(config, holder):
                first = fixture._run(config, "rollout", shard=(0, 2))
                second = fixture._run(config, "rollout", shard=(1, 2))
                self.assertEqual((first["episodes_sampled"], second["episodes_sampled"]), (2 + 4 + 4, 4 + 6 + 6))
                self.assertFalse((out / allocation_training.RECORD_FILE).exists())  # a shard does not close the phase
                closed = fixture._run(config, "rollout")
                self.assertEqual((closed["episodes_sampled"], closed["groups_sampled"]), (0, 0))
                groups = _groups(config)
                self.assertEqual({root: len(group) for root, group in groups.items()}, SIZES)
                # Scalar-only records with the seeds a fixed-size rollout gives the same samples.
                for root, group in groups.items():
                    for index, trajectory in enumerate(group):
                        self.assertEqual((trajectory.sample_index, trajectory.episode_seed),
                                         (index, sample_seed(config.seed, root, index)))
                        self.assertEqual((set(trajectory.reward), trajectory.evaluation, trajectory.family),
                                         ({"total"}, {}, "unstratified"))
                        self.assertEqual(trajectory.total_reward >= 0.55, PLAN[root][index])
                found = closed["allocation"]
                self.assertEqual((found["groups"], found["episodes"], found["episodes_in_the_screen"], found["episodes_topped_up"]),
                                 (6, 26, 12, 14))
                self.assertEqual(found["screen"], {"all_solved": 1, "mixed": 2, "none_solved": 3})
                self.assertEqual(found["final"], {"all_solved": 1, "mixed": 3, "none_solved": 2})
                self.assertEqual(found["unsolved_roots"], ["case03", "case05"])
                self.assertEqual((found["groups_with_policy_rows"], found["episodes_with_policy_rows"]), (3, 12))
                self.assertEqual(found["groups_by_size"], {"2": 1, "4": 3, "6": 2})
                self.assertAlmostEqual(found["screen_solved_rate"], 4 / 12)
                self.assertAlmostEqual(found["all_samples_solved_rate"], 7 / 26)
                self.assertEqual(closed["store"]["episodes"], 26)
                record = json.loads((out / allocation_training.RECORD_FILE).read_text(encoding="utf-8"))
                self.assertEqual(record["roots"], sorted(SIZES))
                self.assertEqual({root: entry["stages"] for root, entry in record["groups"].items()},
                                 {"case00": [2], "case01": [2, 2], "case02": [2, 2], "case03": [2, 2, 2], "case04": [2, 2],
                                  "case05": [2, 2, 2]})
                self.assertEqual(record["groups"]["case02"]["stopped_by"], allocation.STOP_FIRST_SOLVED)
                self.assertEqual(record["groups"]["case03"]["stopped_by"], allocation.STOP_LADDER)
                # The record and the trained rows hold no label of the case.
                self.assertNotIn("by_stratum", found)

                report = fixture._run(config, "update")
                self.assertTrue(report["integrity"]["ok"], report["integrity"])
                scores = report["scores"]
                self.assertEqual((scores["groups"], scores["informative_groups"], scores["episodes"]), (6, 3, 26))
                self.assertEqual(scores["advantage"], {"method": "grpo", "scale": "none", "baseline": "group", "min_spread": 0.2})
                self.assertEqual(scores["allocation"]["final"], found["final"])
                rows = report["rows"]
                self.assertEqual((rows["informative_groups"], rows["preservation_groups"], rows["trajectories_unpaired"]), (3, 3, 0))
                self.assertEqual(report["update"]["optimizer_steps"], 1)
                advantages = json.loads((out / "advantages.json").read_text(encoding="utf-8"))["by_root"]
                self.assertEqual(sorted(root for root, entry in advantages.items() if entry["informative"]),
                                 ["case01", "case02", "case04"])
                self.assertAlmostEqual(sum(advantages["case02"]["advantages"]), 0.0)
                # The gradient log of the same update: the cases with policy rows, and its file beside the report.
                log = report["update"]["gradient_log"]
                self.assertEqual((log["steps"]["vectors"], log["cases"]["vectors"]), (1, 3))
                self.assertTrue((out / rl_train.GRADIENT_LOG_FILE).is_file())
                self.assertEqual(sorted(torch.load(out / rl_train.GRADIENT_LOG_FILE, map_location="cpu")["steps"][0]["cases"]),
                                 ["case01", "case02", "case04"])
                fixture._run(config, "evaluate")
                # The next iteration draws again and screens with the updated adapter.
                again = fixture._run(config, "rollout")
                self.assertEqual(again["episodes_sampled"], 26)
                self.assertEqual(rl_train.load_manifest(config).iteration, 1)
                self.assertEqual({root: len(group) for root, group in _groups(config, 1).items()}, SIZES)

    def test_the_staged_baseline_compares_a_sample_with_its_own_and_earlier_stages(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            holder: dict = {}
            config = _config(folder, allocation={**RULE, "baseline": "staged"})
            with fixture._stand_ins(holder), _planned(config, holder):
                fixture._run(config, "rollout")
                report = fixture._run(config, "update")
            self.assertTrue(report["integrity"]["ok"])
            self.assertEqual(report["scores"]["advantage"]["baseline"], "staged")
            advantages = json.loads((iteration_dir(config, 0) / "advantages.json").read_text(encoding="utf-8"))["by_root"]
            groups = _groups(config)
            for root in ("case01", "case02", "case04"):
                rewards = [trajectory.total_reward for trajectory in groups[root]]
                expected = group_advantages(rewards, method="grpo", scale="none", stages=[2, 2]).advantages
                self.assertEqual(tuple(advantages[root]["advantages"]), expected)
            # A screen without a solved sample has no advantage of its own; the contrast sits on the top-up.
            self.assertEqual(advantages["case02"]["advantages"][:2], [0.0, 0.0])
            self.assertGreater(advantages["case02"]["advantages"][3], 0.5)

    def test_a_case_whose_samples_repeat_one_another_is_named_not_sampled_again(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            holder: dict = {}
            config = _config(folder, allocation={**RULE, "stuck_distinct": 1})
            with fixture._stand_ins(holder), _planned(config, holder):
                closed = fixture._run(config, "rollout")
            found = closed["allocation"]
            # The stand-in's unsolved episodes are one and the same, so every unsolved screen stops at once:
            # case02 too, whose third sample further on would have solved it.  That is what the setting gives up.
            self.assertEqual(found["stuck_roots"], ["case02", "case03", "case05"])
            self.assertEqual((found["episodes"], found["groups_by_size"]), (2 + 4 + 2 + 2 + 4 + 2, {"2": 4, "4": 2}))
            self.assertEqual(found["unsolved_roots"], ["case02", "case03", "case05"])

    def test_a_preempted_rollout_goes_on_from_the_samples_it_has(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            whole_holder: dict = {}
            for name in ("whole", "cut"):
                (Path(folder) / name).mkdir()
            whole = _config(str(Path(folder) / "whole"))
            with fixture._stand_ins(whole_holder), _planned(whole, whole_holder):
                fixture._run(whole, "rollout")
            cut_holder: dict = {"fail_at": 9}
            cut = _config(str(Path(folder) / "cut"))
            with fixture._stand_ins(cut_holder), _planned(cut, cut_holder):
                with self.assertRaises(fixture._Stop):
                    fixture._run(cut, "rollout")
                # Nine episodes are on disk: two whole groups and the first sample of the third.
                self.assertEqual({root: len(group) for root, group in _groups(cut).items()},
                                 {"case00": 2, "case01": 4, "case02": 3})
                self.assertEqual(rl_train.load_manifest(cut).phase, "rollout")
                cut_holder["fail_at"] = None
                resumed = fixture._run(cut, "rollout")
            self.assertEqual(resumed["episodes_sampled"], 26 - 9)
            # The same samples as the rollout that was not cut, file for file; no episode was sampled twice.
            self.assertEqual(_files(cut), _files(whole))
            self.assertEqual(len(cut_holder["seeds"]), 26 + 1)
            self.assertEqual(sorted(set(cut_holder["seeds"])), sorted(set(whole_holder["seeds"])))

    def test_groups_that_are_not_the_recorded_ones_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            holder: dict = {}
            config = _config(folder)
            with fixture._stand_ins(holder), _planned(config, holder):
                fixture._run(config, "rollout")
                store = TrajectoryStore(iteration_dir(config, 0) / "trajectories")
                group = store.read_group("case03")
                store.write_group("case03", group[:4])  # a group the rule still owes samples
                with self.assertRaisesRegex(IntegrityError, "changed after the rollout closed"):
                    fixture._run(config, "update")
                store.write_group("case03", group)
                fixture._run(config, "update")
            # A file of another iteration's samples is not continued.
            other = _config(folder)
            with fixture._stand_ins({}), _planned(other, {}):
                fixture._run(other, "evaluate")
                target = TrajectoryStore(iteration_dir(other, 1) / "trajectories")
                target.write_group("case00", group[:1])
                with self.assertRaisesRegex(IntegrityError, "not this iteration's"):
                    fixture._run(other, "rollout")

    def test_only_the_cases_without_a_solved_sample_are_forked(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            holder: dict = {}
            config = _config(folder, forks={"enabled": True}, allocation={**RULE, "fork_unsolved": True})
            out = iteration_dir(config, 0)
            with fixture._stand_ins(holder), _planned(config, holder):
                part = fixture._run(config, "rollout", shard=(1, 2))   # case01, case03, case05
                self.assertEqual(part["cases_forked"], 2)
                closed = fixture._run(config, "rollout")
                self.assertEqual(sorted(case for case, _payload in ForkStore(out / "forks").iter()), ["case03", "case05"])
                self.assertEqual((closed["forks"]["cases_drawn"], closed["forks"]["cases_forked"]), (6, 2))
                report = fixture._run(config, "update")
            self.assertTrue(report["integrity"]["ok"], report["integrity"])
            forks = report["rows"]["one_step_forks"]
            self.assertEqual((forks["cases"], forks["rows"], report["rows"]["supervised_rows"]), (2, 2, 2))
            # What the run keeps of a forked case holds no repaired flag and no class: not in the store, not in
            # the rollout's summary, not in the update's report.
            for _case, payload in ForkStore(out / "forks").iter():
                self.assertTrue(allocation_training.is_scalar(payload["record"]))
                self.assertEqual(payload["record"]["class"], "unknown")
            self.assertIsNone(forks["rows_whose_branch_repairs"])
            self.assertNotIn("own_episode_unrepaired", closed["forks"]["totals"])
            self.assertNotIn("by_class", closed["forks"])
            # The audit copies hold them: the forced true correction repairs each of the two cases.
            audit = allocation_training.fork_audit(config, 0)
            self.assertEqual((audit["cases_forked"], audit["totals"]["own_episode_unrepaired"],
                              audit["totals"]["unrepaired_cases_one_forced_step_repairs"]), (2, 2, 2))
            self.assertEqual(sorted(path.stem for path in allocation_training.fork_audit_dir(config, 0).glob("*.json")),
                             ["case03", "case05"])
            # Without the setting the forks are made on every drawn case, as before.
            (Path(folder) / "all").mkdir()
            everything = _config(str(Path(folder) / "all"), forks={"enabled": True})
            with fixture._stand_ins({}), _planned(everything, {}):
                self.assertEqual(fixture._run(everything, "rollout")["forks"]["cases_forked"], 6)

    def test_forks_cut_off_inside_a_case_go_on_at_the_branch_they_were_in(self) -> None:
        class Cut(BaseException):
            """A preemption: the episode runner takes an ordinary exception for the policy's own failure."""

        def greedy(holder):
            class Counted(fixture._Scripted):
                def act(self, observation):
                    holder["calls"] = holder.get("calls", 0) + 1
                    return super().act(observation)

                def act_forced(self, observation, tool):
                    holder["forced"] = holder.get("forced", 0) + 1
                    if holder.get("cut_at") is not None and holder["forced"] >= holder["cut_at"]:
                        raise Cut()
                    return super().act_forced(observation, tool)

            return mock.patch.object(rl_train, "greedy_policy_factory", lambda config, adapter: (lambda: Counted(repair=False)))

        def timeless(config):
            found = {}
            for case, payload in ForkStore(iteration_dir(config, 0) / "forks").iter():
                payload["record"].pop("seconds", None)
                for branch in payload["record"]["branches"]:
                    branch.pop("seconds", None)
                found[case] = payload
            return found

        with tempfile.TemporaryDirectory() as folder:
            rule = {**RULE, "fork_unsolved": True}
            for name in ("whole", "cut"):
                (Path(folder) / name).mkdir()
            whole = _config(str(Path(folder) / "whole"), forks={"enabled": True}, allocation=rule)
            whole_holder: dict = {}
            with fixture._stand_ins({}), _planned(whole, {}), greedy(whole_holder):
                fixture._run(whole, "rollout")
            cut = _config(str(Path(folder) / "cut"), forks={"enabled": True}, allocation=rule)
            holder: dict = {"cut_at": 3}
            with fixture._stand_ins({}), _planned(cut, {}), greedy(holder):
                with self.assertRaises(Cut):
                    fixture._run(cut, "rollout")
                branches = allocation_training.fork_audit_dir(cut, 0) / "branches"
                kept = len(list(branches.glob("*/*.json")))
                self.assertGreaterEqual(kept, 2)                                   # the branches finished before the cut
                self.assertEqual(list(ForkStore(iteration_dir(cut, 0) / "forks").iter()), [])  # no case was whole yet
                self.assertEqual(len(_groups(cut)), 6)                             # the samples were, and are not drawn again
                before = dict(holder)
                holder["cut_at"] = None
                resumed = fixture._run(cut, "rollout")
            self.assertEqual((resumed["episodes_sampled"], resumed["cases_forked"]), (0, 2))
            self.assertEqual(timeless(cut), timeless(whole))
            # The two forced calls that had finished were not asked again.
            self.assertEqual(holder["forced"] - before["forced"], whole_holder["forced"] - 2)

    def test_forks_that_force_only_looks_plan_a_fraction_of_the_branches(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for name in ("every", "looks"):
                (Path(folder) / name).mkdir()
            every = _config(str(Path(folder) / "every"), forks={"enabled": True}, allocation={**RULE, "fork_unsolved": True})
            looks = _config(str(Path(folder) / "looks"), forks={"enabled": True},
                            allocation={**RULE, "fork_unsolved": True, "fork_looks_only": True})
            found = {}
            for name, config in (("every", every), ("looks", looks)):
                with fixture._stand_ins({}), _planned(config, {}):
                    found[name] = fixture._run(config, "rollout")["forks"]
                    report = fixture._run(config, "update")
                self.assertTrue(report["integrity"]["ok"], report["integrity"])
            tools = {branch["tool"] for _case, payload in ForkStore(iteration_dir(looks, 0) / "forks").iter()
                     for branch in payload["record"]["branches"]}
            self.assertEqual(tools, {"inspect"})
            # The same two cases and states.  A state has six branches when every other tool is forced (the five
            # other tools and the other outcome of ``finish``) and one when only looks are.
            self.assertEqual((found["looks"]["cases_forked"], found["looks"]["totals"]["states"]),
                             (found["every"]["cases_forked"], found["every"]["totals"]["states"]))
            self.assertEqual((found["every"]["totals"]["branches"], found["looks"]["totals"]["branches"]), (12, 2))
            # This stand-in claims the case whatever a look shows, so its looks teach nothing; the rule is the same.
            self.assertEqual(found["looks"]["totals"]["cases_with_a_better_branch"], 0)
            self.assertNotIn("one_step_forks", report["rows"])
            with self.assertRaises(ValueError):
                _config(folder, allocation={**RULE, "fork_looks_only": True})  # the forks are not enabled
            with self.assertRaises(ValueError):
                _config(folder, forks={"enabled": True, "argument_samples": 1}, allocation=dict(RULE))

    def test_forks_at_a_cases_first_states_only_are_the_same_branches_and_fewer(self) -> None:
        def branches_of(config) -> dict[str, list[tuple]]:
            return {case: [(branch["state"], branch["tool"], json.dumps(branch["action"], sort_keys=True), branch["status"],
                            branch.get("return")) for branch in payload["record"]["branches"]]
                    for case, payload in ForkStore(iteration_dir(config, 0) / "forks").iter()}

        def repairs():
            # A greedy stand-in whose own episode has more than one state: it makes the case's true corrections,
            # then claims it.  (The forks of a repaired episode teach nothing; the test reads where the branches are.)
            return mock.patch.object(rl_train, "greedy_policy_factory",
                                     lambda config, adapter: (lambda: fixture._Scripted(repair=True)))

        with tempfile.TemporaryDirectory() as folder:
            rules = {"every": {}, "first": {"fork_max_states": 1}, "looks": {"fork_max_states": 1, "fork_looks_only": True}}
            found, states, records = {}, {}, {}
            for name, added in rules.items():
                (Path(folder) / name).mkdir()
                config = _config(str(Path(folder) / name), forks={"enabled": True}, allocation={**RULE, "fork_unsolved": True, **added})
                with fixture._stand_ins({}), _planned(config, {}), repairs():
                    closed = fixture._run(config, "rollout")
                    report = fixture._run(config, "update")
                self.assertTrue(report["integrity"]["ok"], report["integrity"])
                found[name] = branches_of(config)
                states[name] = closed["forks"]["totals"]["states"]
                records[name] = json.loads((iteration_dir(config, 0) / allocation_training.RECORD_FILE).read_text(encoding="utf-8"))
            # The same two cases, whose own episodes have the same states under every rule.
            self.assertEqual({name: sorted(cases) for name, cases in found.items()}, {name: ["case03", "case05"] for name in rules})
            self.assertEqual(len(set(states.values())), 1)
            self.assertGreater(states["every"], 2)                                     # more than one state a case
            for case, whole in found["every"].items():
                self.assertGreater(max(state for state, *_rest in whole), 0)
                # The bound keeps the first state's branches as they are, in their order, and drops the others.
                self.assertEqual(found["first"][case], [branch for branch in whole if branch[0] == 0])
                self.assertEqual(found["looks"][case], [branch for branch in whole if branch[0] == 0 and branch[1] == "inspect"])
                self.assertTrue(found["looks"][case])
            # The round's record names the bound where one is set, and holds nothing of it where none is.
            self.assertNotIn("fork_max_states", records["every"]["settings"])
            self.assertEqual((records["first"]["settings"]["fork_max_states"], records["looks"]["settings"]["fork_max_states"]), (1, 1))
            # Without either setting the fork code's own plan stands: no planner is built.
            self.assertIsNone(allocation_training.fork_planner(
                allocation.AllocationSettings.from_mapping({**RULE, "fork_unsolved": True})))
            with self.assertRaises(ValueError):
                _config(folder, allocation={**RULE, "fork_max_states": 1})         # the forks are not enabled
            with self.assertRaises(ValueError):
                _config(folder, forks={"enabled": True}, allocation={**RULE, "fork_max_states": 0})

    def test_the_planner_counts_the_states_it_is_asked_about(self) -> None:
        plan = [("inspect", "given", None, None, {}, None), ("finish", "given", None, None, {}, None), ("undo", "own_decoding", None, None, None, None)]
        two = allocation_training.ForkPlan(max_states=2)
        self.assertEqual([two.visit({}, None) for _ in range(4)], [True, True, False, False])
        self.assertEqual(two.select({}, None, plan), plan)
        looks = allocation_training.LooksOnly()
        self.assertEqual([looks.visit({}, None) for _ in range(20)], [True] * 20)
        self.assertEqual(looks.select({}, None, plan), plan[:1])
        both = allocation_training.ForkPlan(looks_only=True, max_states=1)
        self.assertEqual(([both.visit({}, None) for _ in range(2)], both.select({}, None, plan)), ([True, False], plan[:1]))

    def test_the_second_contract_runs_the_same_rule(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            holder: dict = {}
            config = _config(folder, contract=CONTRACT_V2,
                             allocation={**RULE, "cases_per_iteration": None, "strata": {"key": "compound_class", "per_stratum": 2}})

            def environment(config_):
                return MinimalDiagnosisEnv(fixture.KERNEL, contract=str(config_.contract), max_actions=int(config_.max_actions),
                                           table_versions=int(config_.table_versions) or None)

            with fixture._stand_ins(holder), _planned(config, holder), mock.patch.object(rl_train, "environment", environment):
                closed = fixture._run(config, "rollout")
                report = fixture._run(config, "update")
            self.assertEqual(closed["environment"]["contract"], CONTRACT_V2)
            self.assertEqual(closed["allocation"]["episodes"], 26)
            for group in _groups(config).values():
                for trajectory in group:
                    self.assertTrue(all(step.model_observation["contract"] == CONTRACT_V2 for step in trajectory.steps))
            # The draw's table by class is for the reader: two cases of every class, and what the screen showed of them.
            table = closed["allocation"]["by_stratum"]
            self.assertEqual({name: cell["cases"] for name, cell in table.items()}, {"a": 2, "b": 2, "c": 2})
            self.assertEqual(table["a"]["none_solved"], 1)   # case00 (solved) and case03 (never)
            self.assertEqual(closed["allocation_draw"]["drawn"], {"a": 2, "b": 2, "c": 2})
            self.assertTrue(report["integrity"]["ok"], report["integrity"])
            text = (iteration_dir(config, 0) / "trajectories" / "groups" / "case00.jsonl").read_text(encoding="utf-8")
            self.assertNotIn('"audit"', text)
            self.assertNotIn('"class"', text)


if __name__ == "__main__":
    unittest.main()
