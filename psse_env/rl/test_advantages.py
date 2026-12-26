from __future__ import annotations

import math
import unittest

from psse_env.rl.advantages import group_advantages, summarize_groups


class AdvantageTests(unittest.TestCase):
    def test_grpo_centers_and_scales_within_the_group(self) -> None:
        group = group_advantages([1.0, 0.0, 1.0, 0.0], root="r")
        self.assertTrue(group.informative)
        self.assertAlmostEqual(sum(group.advantages), 0.0)
        self.assertAlmostEqual(group.std, 0.5)
        self.assertAlmostEqual(group.advantages[0], 0.5 / (0.5 + 1e-6))
        self.assertAlmostEqual(group.advantages[1], -0.5 / (0.5 + 1e-6))

    def test_unscaled_grpo_keeps_reward_units(self) -> None:
        group = group_advantages([0.8, 0.2], scale="none")
        self.assertAlmostEqual(group.advantages[0], 0.3)
        self.assertAlmostEqual(group.advantages[1], -0.3)

    def test_rloo_uses_the_leave_one_out_baseline(self) -> None:
        group = group_advantages([1.0, 0.0, 0.0, 0.0], method="rloo", scale="none")
        self.assertAlmostEqual(group.advantages[0], 1.0)
        self.assertAlmostEqual(group.advantages[1], -1.0 / 3.0)

    def test_a_group_without_variance_carries_no_signal(self) -> None:
        for rewards in ([1.0, 1.0, 1.0], [0.0], [-0.3, -0.3]):
            group = group_advantages(rewards)
            self.assertFalse(group.informative)
            self.assertEqual(set(group.advantages), {0.0})

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            group_advantages([])
        with self.assertRaises(ValueError):
            group_advantages([math.nan, 1.0])
        with self.assertRaises(ValueError):
            group_advantages([1.0, 0.0], method="ppo")
        with self.assertRaises(ValueError):
            group_advantages([1.0, 0.0], scale="batch")

    def test_a_staged_baseline_stops_at_the_samples_own_stage(self) -> None:
        rewards = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        left_out = group_advantages(rewards, method="rloo", scale="none", stages=[4, 4])
        # The screen is compared with itself alone; the second stage with everything up to it.
        self.assertEqual(left_out.advantages[:4], (0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(left_out.advantages[4], 1.0)
        for value in left_out.advantages[5:]:
            self.assertAlmostEqual(value, -1.0 / 7.0)
        mean = group_advantages(rewards, method="grpo", scale="none", stages=[4, 4])
        self.assertEqual(mean.advantages[:4], (0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(mean.advantages[4], 0.875)
        self.assertAlmostEqual(mean.advantages[5], -0.125)
        # A later stage does not change what an earlier sample is compared with.
        longer = group_advantages(rewards + [1.0] * 8, method="rloo", scale="none", stages=[4, 4, 8])
        self.assertEqual(longer.advantages[:8], left_out.advantages)
        whole = group_advantages(rewards, method="grpo", scale="none")
        self.assertAlmostEqual(sum(whole.advantages), 0.0)
        self.assertNotAlmostEqual(sum(mean.advantages), 0.0)
        for bad in ([4, 3], [4, 4, 1], [0, 8], []):
            with self.assertRaises(ValueError, msg=str(bad)):
                group_advantages(rewards, stages=bad)
        with self.assertRaises(ValueError):
            group_advantages([0.0, 1.0], method="rloo", stages=[1, 1])

    def test_a_group_under_the_spread_threshold_carries_no_signal(self) -> None:
        rewards = [0.96, 0.95, 0.94, 0.95]
        self.assertTrue(group_advantages(rewards, scale="none").informative)
        quiet = group_advantages(rewards, scale="none", min_spread=0.2)
        self.assertFalse(quiet.informative)
        self.assertEqual(set(quiet.advantages), {0.0})
        self.assertTrue(group_advantages([0.95, -0.1], scale="none", min_spread=0.2).informative)
        with self.assertRaises(ValueError):
            group_advantages(rewards, min_spread=-1.0)

    def test_summary_counts_informative_groups(self) -> None:
        groups = {"a": group_advantages([1.0, 0.0], root="a"), "b": group_advantages([1.0, 1.0], root="b")}
        summary = summarize_groups(groups)
        self.assertEqual(summary["groups"], 2)
        self.assertEqual(summary["informative_groups"], 1)
        self.assertAlmostEqual(summary["informative_fraction"], 0.5)
        self.assertAlmostEqual(summary["mean_reward"], 0.75)
        self.assertEqual(summarize_groups({})["groups"], 0)


if __name__ == "__main__":
    unittest.main()
