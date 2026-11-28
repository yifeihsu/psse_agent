"""Unit tests for Streamlined V2 additions in ``psse_env.minimal.forks`` and ``research.minimal_env.rl_train``:
1. Scalar upper-bound case skipping (``skip_unbeatable_cases`` via ``max_episode_reward``).
2. Scalar target-return floor (``min_target_return`` rejecting ``finish(unresolved)`` shortcuts without reading ``solved``).
3. Explicit ``kl_reference_adapter`` in ``MinimalRLConfig``.
4. Probability-gated deterrence (``deterrence_rows`` dropping near-zero-probability premature ``finish(resolved)``
   while keeping high-probability harmful ``undo``, with preemption-safe ``deterrence_selected.json`` caching).
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from psse_env.minimal import truth
from psse_env.minimal.env import MinimalDiagnosisEnv
from psse_env.minimal.forks import (
    FORK_SAMPLE,
    STATUS_RAN,
    ForkSettings,
    ForkStore,
    better_branches,
    fork_case,
    harmful_branches,
    summarize,
)
from psse_env.minimal.kernel import NumericalKernel
from psse_env.minimal.scoring import RewardWeights, max_episode_reward, truth_targets
from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, Round0ScenarioGenerator
from psse_env.rl.integrity import update_integrity
from psse_env.rl.rows import RowSettings, build_step_row
from psse_env.rl.update import UpdateSettings, policy_gradient_update
from research.minimal_env.rl_train import DETERRENCE_SAMPLE, MinimalRLConfig, deterrence_rows, stored_forks


class _TinySeqModel(torch.nn.Module if torch is not None else object):
    """Assignable per-token logits by completion first-token ID for testing probability-gated deterrence."""

    def __init__(self, vocab_size: int = 32, target_probs: Mapping[int, float] | None = None) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.logits_table = torch.nn.Parameter(torch.zeros(vocab_size, dtype=torch.float32))
        if target_probs:
            with torch.no_grad():
                # Set base tokens low so specified first-token IDs achieve approximate desired probability
                self.logits_table.fill_(-6.0)
                self.logits_table[0] = 0.0
                for tok_id, prob in target_probs.items():
                    # p = exp(z) / (1 + exp(z)) => z = log(p / (1 - p))
                    self.logits_table[int(tok_id)] = math.log(prob / (1.0 - prob))

    def forward(self, input_ids: Any, attention_mask: Any = None, logits_to_keep: int | None = None, **_: Any) -> Any:
        del attention_mask
        seq_len = int(input_ids.shape[-1])
        keep = seq_len if logits_to_keep is None else int(logits_to_keep)
        out = self.logits_table.view(1, 1, -1).expand(int(input_ids.shape[0]), keep, self.vocab_size).contiguous()
        return type("_Out", (), {"logits": out})()


class _SolvedMeterStandIn:
    """Greedy policy that immediately repairs the true meter and finishes resolved in 2 actions (return = 0.98)."""

    def __init__(self, meters: list[int]) -> None:
        self._meters = list(meters)

    def act(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        used = int(observation["budget"]["used"])
        if used == 0:
            return {"tool": "correct_measurements", "arguments": {"meters": self._meters}}
        return {"tool": "finish", "arguments": {"outcome": "resolved"}}

    def act_forced(self, observation: Mapping[str, Any], tool: str) -> dict[str, Any]:
        del observation
        if tool == "inspect":
            return {"tool": "inspect", "arguments": {"view": "breakers"}}
        if tool == "undo":
            return {"tool": "undo", "arguments": {}}
        if tool == "correct_parameters":
            return {"tool": "correct_parameters", "arguments": {"line": 1}}
        if tool == "correct_topology":
            return {"tool": "correct_topology", "arguments": {"breaker": "CB_UNKNOWN", "status": "closed"}}
        return {"tool": "correct_measurements", "arguments": {"meters": self._meters}}


class StreamlinedForksAndDriverTests(unittest.TestCase):
    def test_skip_unbeatable_cases_uses_scalar_ceiling_and_skips_zero_branches(self) -> None:
        from research.compound_errors.build_suite import envelope_of

        gen = Round0ScenarioGenerator(
            seed=11,
            evidence_profile="scada_only",
            admission_mode="physical",
            normalized_residual_threshold=4.0,
            min_measurement_error_sigma=10.0,
        )
        spec = next(item for item in DEFAULT_COMPOUND_CLASSES if item.name == "control_meter")
        root = envelope_of(gen._build_compound_class(spec, 1)[0])
        kernel = NumericalKernel()
        meters = truth_targets(root)["meters"]
        policy = _SolvedMeterStandIn(meters)
        weights = RewardWeights()  # max_episode_reward = 0.99; 2-step solved episode earns 0.98

        # With min_gain=0.10, ceiling(0.99) - own(0.98) = 0.01 <= 0.10 -> skipped!
        skipped_payload = fork_case(
            root,
            env_factory=lambda: MinimalDiagnosisEnv(kernel),
            policy=policy,
            weights=weights,
            settings=ForkSettings(enabled=True, min_gain=0.10, skip_unbeatable_cases=True),
        )
        rec = skipped_payload["record"]
        self.assertAlmostEqual(rec["own"]["return"], 0.98, places=9)
        self.assertTrue(rec.get("skipped_unbeatable"))
        self.assertEqual(rec["branches"], [])
        self.assertEqual(skipped_payload["observations"], {})
        summary = summarize([rec])
        self.assertEqual(summary["totals"]["cases_skipped_as_unbeatable"], 1)

        # With min_gain=0.005 (efficiency probe), ceiling(0.99) - own(0.98) = 0.01 > 0.005 -> NOT skipped!
        ran_payload = fork_case(
            root,
            env_factory=lambda: MinimalDiagnosisEnv(kernel),
            policy=policy,
            weights=weights,
            settings=ForkSettings(
                enabled=True,
                min_gain=0.005,
                skip_unbeatable_cases=True,
                stop_on_refused_call=True,
                ignore_noop_inspect=True,
            ),
        )
        self.assertFalse(ran_payload["record"].get("skipped_unbeatable", False))
        self.assertGreater(len(ran_payload["record"]["branches"]), 0)
        self.assertEqual(max_episode_reward(weights, min_actions=1), 0.99)

    def test_min_target_return_filters_unresolved_shortcuts_purely_by_scalar_return(self) -> None:
        record = {
            "own": {"return": -0.08, "solved": False, "actions": 8},
            "branches": [
                # Unsolved shortcut saving 7 actions: return = -0.01 (gain = +0.07 > 0.02, but return < 0.55!)
                {
                    "state": 0,
                    "tool": "finish",
                    "status": STATUS_RAN,
                    "executed": True,
                    "noop": False,
                    "action": {"tool": "finish", "arguments": {"outcome": "unresolved"}},
                    "arguments": "given",
                    "return": -0.01,
                    "solved": False,
                    "actions": 1,
                },
                # Genuine shortcut on another case/state reaching return = 0.94 >= 0.55
                {
                    "state": 1,
                    "tool": "correct_parameters",
                    "status": STATUS_RAN,
                    "executed": True,
                    "noop": False,
                    "action": {"tool": "correct_parameters", "arguments": {"line": 2}},
                    "arguments": "own_decoding",
                    "return": 0.94,
                    "solved": True,
                    "actions": 3,
                },
            ],
        }
        # Without min_target_return on a case that has ONLY the -0.01 shortcut:
        failed_only = {"own": record["own"], "branches": [record["branches"][0]]}
        self.assertEqual(len(better_branches(failed_only, min_gain=0.02, min_target_return=None)), 1)
        self.assertEqual(better_branches(failed_only, min_gain=0.02, min_target_return=0.55), [])

        kept = better_branches(record, min_gain=0.02, min_target_return=0.55)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["tool"], "correct_parameters")

    def test_kl_reference_adapter_validation_and_default(self) -> None:
        cfg_default = MinimalRLConfig(
            output_dir="out",
            training_suite="train.json",
            initial_adapter="/path/to/stage_b_best",
        )
        cfg_default.validate()
        self.assertIsNone(cfg_default.kl_reference_adapter)

        cfg_explicit = MinimalRLConfig(
            output_dir="out",
            training_suite="train.json",
            initial_adapter="/path/to/stage_b_best",
            kl_reference_adapter="/path/to/sft_base",
        )
        cfg_explicit.validate()
        self.assertEqual(cfg_explicit.kl_reference_adapter, "/path/to/sft_base")

        with self.assertRaises(ValueError):
            MinimalRLConfig(
                output_dir="out",
                training_suite="train.json",
                initial_adapter="/path/to/stage_b_best",
                kl_reference_adapter="   ",
            ).validate()

    @unittest.skipIf(torch is None, "torch is not installed")
    def test_probability_gated_deterrence_drops_zero_prob_finish_and_deters_high_prob_undo_with_cache(self) -> None:
        # Simulate exact reviewer scenario: at state 1 on a solved episode (own_return = 0.97),
        # finish(resolved) has larger raw harm (1.48) but tiny model probability (~0.0005),
        # whereas undo() has moderate harm (0.62) and real model probability (~0.30 >= 0.05)!
        obs_stub = {"contract": "minimal_env_v1", "state_marker": 1}
        payload = {
            "case": "r0_meter_case",
            "record": {
                "own": {"return": 0.97, "solved": True, "actions": 3},
                "branches": [
                    {
                        "state": 1,
                        "tool": "finish",
                        "status": STATUS_RAN,
                        "executed": True,
                        "noop": False,
                        "action": {"tool": "finish", "arguments": {"outcome": "resolved"}},
                        "arguments": "given",
                        "return": -0.51,
                        "solved": False,
                        "actions": 2,
                    },
                    {
                        "state": 1,
                        "tool": "undo",
                        "status": STATUS_RAN,
                        "executed": True,
                        "noop": False,
                        "action": {"tool": "undo", "arguments": {}},
                        "arguments": "own_decoding",
                        "return": 0.35,
                        "solved": False,
                        "actions": 5,
                    },
                ],
            },
            "observations": {"1": obs_stub},
        }
        fork_cfg = ForkSettings(
            enabled=True,
            min_gain=0.10,
            deterrence_weight=0.5,
            deterrence_harm_margin=0.25,
            deterrence_min_own_return=0.5,
            deterrence_min_prob=0.05,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ForkStore(tmp_path / "forks").write("r0_meter_case", payload)
            loaded = stored_forks(tmp_path, fork_cfg)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(loaded[0]["harmful"]), 2)  # both finish (-0.51) and undo (0.35) are staged

            # Token ID 10 = finish(resolved) at prob 0.001 (< 0.05); Token ID 11 = undo() at prob 0.30 (>= 0.05)
            model = _TinySeqModel(vocab_size=32, target_probs={10: 0.001, 11: 0.30})
            cache_file = tmp_path / "deterrence_selected.json"

            def render_target(_obs: Mapping[str, Any], action: Mapping[str, Any]) -> list[int]:
                return [10] if action["tool"] == "finish" else [11]

            upd_cfg = UpdateSettings(learning_rate=0.05, deterrence_min_prob=0.05, max_grad_norm=10.0)
            kept, rep = deterrence_rows(
                loaded,
                model=model,
                fork_settings=fork_cfg,
                update_settings=upd_cfg,
                render_prompt=lambda o: json.dumps(o, sort_keys=True),
                prompt_token_ids=lambda _s: ([1, 2, 3], 3),
                render_target=render_target,
                max_length=32,
                required_side_inputs=(),
                row_settings=RowSettings(),
                selection_cache=cache_file,
            )
            self.assertEqual(rep["candidates"], 2)
            self.assertEqual(rep["below_min_prob"], 1)  # finish(resolved) dropped!
            self.assertEqual(rep["rows"], 1)
            self.assertEqual(rep["rows_by_tool"], {"undo": 1})
            self.assertEqual(kept[0].sample_index, DETERRENCE_SAMPLE)
            self.assertNotEqual(kept[0].sample_index, FORK_SAMPLE)
            self.assertTrue(kept[0].deterrence)
            self.assertGreater(kept[0].lifecycle_term, 0.0)
            self.assertTrue(cache_file.is_file())

            # Simulate mid-update preemption: even if model weights now drop token 11 below 0.05,
            # reloading from selection_cache returns the exact same TrainingRow!
            moved_model = _TinySeqModel(vocab_size=32, target_probs={10: 0.20, 11: 0.001})
            resumed_kept, _ = deterrence_rows(
                loaded,
                model=moved_model,
                fork_settings=fork_cfg,
                update_settings=upd_cfg,
                render_prompt=lambda o: json.dumps(o, sort_keys=True),
                prompt_token_ids=lambda _s: ([1, 2, 3], 3),
                render_target=render_target,
                max_length=32,
                required_side_inputs=(),
                row_settings=RowSettings(),
                selection_cache=cache_file,
            )
            self.assertEqual(len(resumed_kept), 1)
            self.assertEqual(resumed_kept[0].input_ids, kept[0].input_ids)

            # Verify policy_gradient_update decreases P(undo) while passing update_integrity!
            pol_row = build_step_row(
                root="r0_meter_case",
                sample_index=0,
                step=0,
                advantage=0.1,
                prompt_ids=[1, 2, 3],
                completion_ids=[0],
                max_length=32,
            )
            with torch.no_grad():
                prob_undo_before = float(torch.softmax(model.logits_table, dim=0)[11].item())
            pol_row.sampling_logprobs = [float(torch.log_softmax(model.logits_table, dim=0)[0].item())]
            upd_report = policy_gradient_update(model, [pol_row] + kept, upd_cfg)
            with torch.no_grad():
                prob_undo_after = float(torch.softmax(model.logits_table, dim=0)[11].item())
            self.assertLess(prob_undo_after, prob_undo_before)
            integrity = update_integrity({"rows": {"rows": 2}, "update": upd_report.as_dict()})
            self.assertTrue(integrity["ok"], integrity["failures"])


if __name__ == "__main__":
    unittest.main()
