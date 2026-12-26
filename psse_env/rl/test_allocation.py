from __future__ import annotations

import random
import unittest

from psse_env.rl import allocation
from psse_env.rl.advantages import group_advantages
from psse_env.rl.allocation import AllocationSettings, decide, expected_episodes, group_record, summarize

SOLVED, FAILED = 0.95, -0.1


def _settings(**changes) -> AllocationSettings:
    return AllocationSettings.from_mapping({"cases_per_iteration": 8, **changes})


def _run(settings: AllocationSettings, outcomes) -> tuple[list[float], allocation.Decision]:
    """Feed ``outcomes`` (an iterator of returns) to the rule until it owes no sample."""
    rewards: list[float] = []
    source = iter(outcomes)
    while True:
        decision = decide(settings, rewards, list(rewards))
        if len(rewards) >= decision.target:
            return rewards, decision
        rewards.append(next(source))


class SettingsTests(unittest.TestCase):
    def test_the_block_is_checked(self) -> None:
        settings = _settings()
        self.assertEqual((settings.initial_samples, settings.mixed_samples, settings.unsolved_samples), (4, 8, (8,)))
        self.assertEqual(settings.largest_group, 8)
        self.assertEqual(_settings(unsolved_samples=[8, 16]).largest_group, 16)
        self.assertEqual(_settings(unsolved_samples=[8, 16]).as_dict()["unsolved_samples"], [8, 16])
        for bad in ({"initial_samples": 1}, {"mixed_samples": 3}, {"unsolved_samples": [4]}, {"unsolved_samples": [8, 8]},
                    {"unsolved_samples": 8}, {"solved_samples": 2}, {"stuck_distinct": -1}, {"update_min_spread": -0.1},
                    {"baseline": "mean"}, {"solved_return": float("nan")}, {"fork_unsolved": 1}, {"cases": 3},
                    {"fork_max_states": 0}, {"fork_max_states": True}, {"fork_max_states": 1.5},
                    {"cases_per_iteration": 0}, {"strata": {"key": "compound_class"}},
                    {"strata": {"key": "compound_class", "per_stratum": 1, "counts": {"a": 1}}},
                    {"strata": {"per_stratum": 1}}, {"strata": {"key": "compound_class", "counts": {"a": 3}}}):
            with self.assertRaises(ValueError, msg=str(bad)):
                _settings(**bad)
        with self.assertRaises(ValueError):
            AllocationSettings.from_mapping({})  # neither a number of cases nor strata
        by_stratum = AllocationSettings.from_mapping({"strata": {"key": "compound_class", "per_stratum": 2}})
        self.assertIsNone(by_stratum.cases_per_iteration)
        # The bound on a case's forked states is recorded where it is set and nowhere else: a round's record
        # written before the setting existed is the record of a rule without it.
        self.assertIsNone(settings.fork_max_states)
        self.assertNotIn("fork_max_states", settings.as_dict())
        self.assertEqual(_settings(fork_max_states=2).as_dict()["fork_max_states"], 2)
        self.assertEqual(AllocationSettings.from_mapping(_settings(fork_max_states=2).as_dict()), _settings(fork_max_states=2))
        self.assertEqual(AllocationSettings.from_mapping(settings.as_dict()), settings)


class RuleTests(unittest.TestCase):
    def test_the_screen_comes_first_and_a_solved_screen_stops(self) -> None:
        settings = _settings()
        self.assertEqual(decide(settings, []), allocation.Decision(4, (4,), allocation.PENDING, None))
        self.assertEqual(decide(settings, [SOLVED] * 3).target, 4)
        rewards, decision = _run(settings, [SOLVED] * 16)
        self.assertEqual((len(rewards), decision.stages, decision.screen, decision.stopped_by),
                         (4, (4,), allocation.ALL_SOLVED, allocation.STOP_SCREEN_SOLVED))
        self.assertTrue(decision.complete(4))
        rewards, decision = _run(_settings(solved_samples=6), [SOLVED] * 16)
        self.assertEqual((len(rewards), decision.stages), (6, (4, 2)))

    def test_a_mixed_screen_is_topped_up_once(self) -> None:
        for screen in ([SOLVED, FAILED, FAILED, FAILED], [SOLVED, SOLVED, FAILED, SOLVED]):
            rewards, decision = _run(_settings(unsolved_samples=[8, 16]), screen + [FAILED] * 16)
            self.assertEqual((len(rewards), decision.stages, decision.screen, decision.stopped_by),
                             (8, (4, 4), allocation.MIXED, allocation.STOP_MIXED))
        rewards, decision = _run(_settings(mixed_samples=4), [SOLVED, FAILED, FAILED, FAILED] + [FAILED] * 16)
        self.assertEqual((len(rewards), decision.stages), (4, (4,)))

    def test_an_unsolved_screen_climbs_the_ladder_while_nothing_is_solved(self) -> None:
        settings = _settings(unsolved_samples=[8, 16])
        rewards, decision = _run(settings, [FAILED] * 32)
        self.assertEqual((len(rewards), decision.stages, decision.stopped_by), (16, (4, 4, 8), allocation.STOP_LADDER))
        # A solved sample in the first rung ends the ladder there: the group has its contrast.
        rewards, decision = _run(settings, [FAILED] * 5 + [SOLVED] + [FAILED] * 32)
        self.assertEqual((len(rewards), decision.stages, decision.stopped_by), (8, (4, 4), allocation.STOP_FIRST_SOLVED))
        rewards, decision = _run(settings, [FAILED] * 12 + [SOLVED] + [FAILED] * 32)
        self.assertEqual((len(rewards), decision.stages, decision.stopped_by), (16, (4, 4, 8), allocation.STOP_FIRST_SOLVED))
        rewards, decision = _run(_settings(unsolved_samples=[]), [FAILED] * 32)
        self.assertEqual((len(rewards), decision.stages, decision.stopped_by), (4, (4,), allocation.STOP_LADDER))
        self.assertEqual(decide(settings, [FAILED] * 6).target, 8)
        self.assertIsNone(decide(settings, [FAILED] * 6).stopped_by)

    def test_samples_that_repeat_one_another_get_no_more(self) -> None:
        settings = _settings(unsolved_samples=[8, 16], stuck_distinct=1)
        decision = decide(settings, [FAILED] * 4, ["a", "a", "a", "a"])
        self.assertEqual((decision.target, decision.stopped_by), (4, allocation.STOP_STUCK))
        decision = decide(settings, [FAILED] * 4, ["a", "b", "a", "a"])
        self.assertEqual((decision.target, decision.stopped_by), (8, None))
        with self.assertRaises(ValueError):
            decide(settings, [FAILED] * 4)  # the signatures are what the setting reads
        # Two different episodes are still "stuck" for a setting of two.
        self.assertEqual(decide(_settings(stuck_distinct=2), [FAILED] * 4, ["a", "b", "a", "b"]).stopped_by, allocation.STOP_STUCK)

    def test_a_decision_never_takes_back_a_stage(self) -> None:
        """What the rule says of a prefix stays true of every longer prefix of the same group."""
        generator = random.Random(7)
        for _ in range(300):
            settings = _settings(unsolved_samples=generator.choice([[], [8], [8, 16], [6, 9, 20]]),
                                 mixed_samples=generator.choice([4, 8, 12]), stuck_distinct=generator.choice([0, 1, 2]),
                                 solved_samples=generator.choice([None, 4, 6]))
            rate = generator.choice([0.0, 0.1, 0.5, 0.9, 1.0])
            rewards = [SOLVED if generator.random() < rate else FAILED for _ in range(32)]
            marks = [generator.choice("ab") for _ in range(32)]
            seen: list[allocation.Decision] = []
            held = 0
            while True:
                decision = decide(settings, rewards[:held], marks[:held])
                for earlier in seen:
                    self.assertEqual(decision.stages[: len(earlier.stages)], earlier.stages)
                    self.assertGreaterEqual(decision.target, earlier.target)
                seen.append(decision)
                if held >= decision.target:
                    break
                held = decision.target
            self.assertTrue(decision.complete(held))
            self.assertEqual(sum(decision.stages), held)
            # More samples than the rule gives are not a complete group.
            self.assertFalse(decide(settings, rewards[: held + 1], marks[: held + 1]).complete(held + 1))

    def test_a_group_record_names_what_the_rule_gave(self) -> None:
        settings = _settings(unsolved_samples=[8, 16])
        rewards = [FAILED] * 5 + [SOLVED, FAILED, FAILED]
        record = group_record(settings, rewards, list("aabbcdee"))
        self.assertEqual({key: record[key] for key in ("samples", "stages", "screen", "screen_solved", "class", "solved", "distinct")},
                         {"samples": 8, "stages": [4, 4], "screen": allocation.NONE_SOLVED, "screen_solved": 0,
                          "class": allocation.MIXED, "solved": 1, "distinct": 5})
        self.assertTrue(record["policy_rows"])
        self.assertAlmostEqual(record["spread"], SOLVED - FAILED)
        # Solved every time with an action more or less: no policy row at the default threshold.
        self.assertFalse(group_record(settings, [0.96, 0.95, 0.94, 0.95])["policy_rows"])
        self.assertTrue(group_record(_settings(update_min_spread=0.0), [0.96, 0.95, 0.94, 0.95])["policy_rows"])
        self.assertFalse(group_record(_settings(update_min_spread=0.0), [0.95] * 4)["policy_rows"])
        for short in ([FAILED] * 4, [FAILED] * 9, [SOLVED] * 5):
            with self.assertRaises(ValueError):
                group_record(settings, short)


class SummaryTests(unittest.TestCase):
    def test_the_screen_figures_weigh_every_case_once(self) -> None:
        settings = _settings(unsolved_samples=[8, 16])
        rewards = {"easy": [SOLVED] * 4, "mixed": [SOLVED, FAILED, FAILED, FAILED] + [FAILED, SOLVED, FAILED, FAILED],
                   "hard": [FAILED] * 16}
        groups = {root: group_record(settings, values) for root, values in rewards.items()}
        report = summarize(settings, groups, rewards)
        self.assertEqual((report["groups"], report["episodes"], report["episodes_in_the_screen"], report["episodes_topped_up"]),
                         (3, 28, 12, 16))
        self.assertEqual(report["groups_by_size"], {"4": 1, "8": 1, "16": 1})
        self.assertEqual(report["screen"], {"all_solved": 1, "mixed": 1, "none_solved": 1})
        self.assertEqual(report["final"], {"all_solved": 1, "mixed": 1, "none_solved": 1})
        self.assertEqual((report["groups_with_policy_rows"], report["episodes_with_policy_rows"]), (1, 8))
        self.assertEqual((report["unsolved_roots"], report["stuck_roots"]), (["hard"], []))
        # Five of the twelve screen samples are solved; over all samples the hard case counts four times as often.
        self.assertAlmostEqual(report["screen_solved_rate"], 5 / 12)
        self.assertAlmostEqual(report["all_samples_solved_rate"], 6 / 28)
        self.assertAlmostEqual(report["screen_mean_return"], (5 * SOLVED + 7 * FAILED) / 12)
        self.assertEqual(report["episodes_of_a_fixed_round"], {"4": 12, "8": 24, "16": 48})

    def test_the_expected_cost_of_a_case_follows_the_rule(self) -> None:
        settings = _settings(unsolved_samples=[8, 16])
        shares = {"all_solved": 22, "mixed": 24, "none_solved": 18}
        # 22 cases stop at 4, 24 go to 8, and the 18 without a solved sample to 8 and (here: all of them) to 16.
        self.assertAlmostEqual(expected_episodes(settings, shares), (22 * 4 + 24 * 8 + 18 * 16) / 64)
        self.assertAlmostEqual(expected_episodes(settings, shares, second_rung_share=0.5), (22 * 4 + 24 * 8 + 18 * 12) / 64)
        with self.assertRaises(ValueError):
            expected_episodes(settings, {})


class EstimatorTests(unittest.TestCase):
    """The gradient estimate under the rule, enumerated exactly for a policy with two outcomes.

    A sample is solved with probability ``p`` (return 1) and unsolved otherwise (return 0); with ``p`` the sigmoid
    of the policy's one weight, the score of a solved sample is ``1 - p`` and of an unsolved one ``-p``, and the
    case's policy gradient is ``g = p (1 - p)``.
    """

    RULES = ({}, {"unsolved_samples": [8, 16]}, {"unsolved_samples": [16]}, {"unsolved_samples": [8, 16], "mixed_samples": 16})
    RATES = (0.1, 0.5, 0.9)

    @staticmethod
    def _expectations(settings: AllocationSettings, rate: float, *, method: str, staged: bool) -> dict[str, float]:
        totals = {"estimate": 0.0, "samples": 0.0, "scaled_samples": 0.0}

        def walk(outcomes: list[int], probability: float) -> None:
            rewards = [float(value) for value in outcomes]
            decision = decide(settings, rewards)
            if len(rewards) < decision.target:
                walk(outcomes + [1], probability * rate)
                walk(outcomes + [0], probability * (1.0 - rate))
                return
            stages = decision.stages if staged else None
            advantages = group_advantages(rewards, method=method, scale="none", stages=stages).advantages
            scores = [(1.0 - rate) if value else -rate for value in outcomes]
            totals["estimate"] += probability * sum(a * s for a, s in zip(advantages, scores))
            totals["samples"] += probability * len(rewards)
            # The group mean includes the sample itself: a sample among ``m`` carries (m - 1) / m of its gradient.
            ends = [end for size, end in zip(decision.stages, _ends(decision.stages)) for _ in range(size)]
            totals["scaled_samples"] += probability * sum((end - 1) / end for end in ends)

        def _ends(sizes) -> list[int]:
            total, found = 0, []
            for size in sizes:
                total += size
                found.append(total)
            return found

        walk([], 1.0)
        return totals

    def test_the_staged_baselines_are_exact_whatever_the_rule(self) -> None:
        for rule in self.RULES:
            settings = _settings(solved_return=0.5, **rule)
            for rate in self.RATES:
                gradient = rate * (1.0 - rate)
                left_out = self._expectations(settings, rate, method="rloo", staged=True)
                self.assertAlmostEqual(left_out["estimate"], left_out["samples"] * gradient, places=9, msg=f"{rule} {rate}")
                mean = self._expectations(settings, rate, method="grpo", staged=True)
                self.assertAlmostEqual(mean["estimate"], mean["scaled_samples"] * gradient, places=9, msg=f"{rule} {rate}")

    def test_the_whole_group_baseline_is_close_but_not_exact(self) -> None:
        ratios = []
        for rule in self.RULES:
            settings = _settings(solved_return=0.5, **rule)
            for rate in self.RATES:
                found = self._expectations(settings, rate, method="rloo", staged=False)
                ratios.append(found["estimate"] / (found["samples"] * rate * (1.0 - rate)))
        # What the module docstring says: within a few percent of the exact value, and not equal to it.
        self.assertGreater(min(ratios), 0.96)
        self.assertLess(max(ratios), 1.02)
        self.assertGreater(max(abs(ratio - 1.0) for ratio in ratios), 0.02)

    def test_a_fixed_group_is_one_stage(self) -> None:
        rewards = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        for method in ("grpo", "rloo"):
            self.assertEqual(group_advantages(rewards, method=method, scale="none", stages=[8]).advantages,
                             group_advantages(rewards, method=method, scale="none").advantages)


if __name__ == "__main__":
    unittest.main()
