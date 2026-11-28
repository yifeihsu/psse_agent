"""Validation tests for ``research/hpc/minimal_rl_20261128`` configs against ``MinimalRLConfig``."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from research.minimal_env.rl_train import MinimalRLConfig

CELL_DIR = Path(__file__).resolve().parent
STAGE_B_CONFIG = CELL_DIR.parent / "minimal_rl_20261122" / "rl_forks.json"


class MinimalRL20261128CellTests(unittest.TestCase):
    def test_all_configs_parse_and_validate(self) -> None:
        names = (
            "rl_control_noforks.json",
            "rl_stage_c1_from_sft.json",
            "rl_stage_c1_from_stageb.json",
            "rl_stage_c1_deterrence.json",
            "rl_stage_c2_efficiency.json",
        )
        for name in names:
            cfg = MinimalRLConfig.load(CELL_DIR / name)
            self.assertEqual(cfg.model_choice, "12b", name)
            self.assertFalse(cfg.load_in_4bit, name)
            self.assertTrue(cfg.stop_on_integrity_failure, name)

    def test_control_noforks_differs_from_stage_b_by_forks_disabled_and_output_dir_only(self) -> None:
        stage_b = json.loads(STAGE_B_CONFIG.read_text(encoding="utf-8"))
        control = json.loads((CELL_DIR / "rl_control_noforks.json").read_text(encoding="utf-8"))
        differing_keys = sorted(k for k in set(stage_b) | set(control) if stage_b.get(k) != control.get(k))
        self.assertEqual(differing_keys, ["forks", "output_dir"])
        self.assertFalse(control["forks"]["enabled"])

    def test_stage_c1_and_c2_zero_rule_and_memory_safe_settings(self) -> None:
        c1_sft = MinimalRLConfig.load(CELL_DIR / "rl_stage_c1_from_sft.json")
        c1_sb = MinimalRLConfig.load(CELL_DIR / "rl_stage_c1_from_stageb.json")
        c1_det = MinimalRLConfig.load(CELL_DIR / "rl_stage_c1_deterrence.json")
        c2_eff = MinimalRLConfig.load(CELL_DIR / "rl_stage_c2_efficiency.json")

        for cfg in (c1_sft, c1_sb, c1_det, c2_eff):
            fk = cfg.fork_settings()
            upd = cfg.update_settings(0)
            self.assertEqual(fk.own_tool_samples, 0)
            self.assertEqual(fk.state_beam_size, 0)
            self.assertEqual(fk.tool_beam_size, 1)
            self.assertEqual(upd.dual_clip_ratio, 3.0)
            self.assertTrue(upd.kl_on_supervised)
            self.assertIsNotNone(upd.supervised_max_seq_logprob)

        self.assertTrue(c1_sft.fork_settings().skip_unbeatable_cases)
        self.assertTrue(c1_sb.fork_settings().skip_unbeatable_cases)
        self.assertEqual(c1_sb.kl_reference_adapter, c1_sft.initial_adapter)

        # Deterrence arm enables probability-gated deterrence and does not skip solved own episodes
        self.assertFalse(c1_det.fork_settings().skip_unbeatable_cases)
        self.assertGreater(c1_det.fork_settings().deterrence_weight, 0.0)
        self.assertEqual(c1_det.fork_settings().deterrence_min_prob, 0.05)

        # Efficiency arm sets scalar return floor min_target_return >= 0.55 so unresolved shortcuts are excluded
        self.assertEqual(c2_eff.fork_settings().min_gain, 0.02)
        self.assertEqual(c2_eff.fork_settings().min_target_return, 0.55)
        self.assertGreater(c2_eff.reward["substation_solve_cost"], 0.0)


if __name__ == "__main__":
    unittest.main()
