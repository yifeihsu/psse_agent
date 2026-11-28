"""Unit tests for streamlined WP1 in ``psse_env.minimal.scoring``:
repeated identical refusal escalation, deterministic solver-cost weights, scalar reward ceiling,
and zero modification to ``MinimalDiagnosisEnv``.
"""
from __future__ import annotations

import copy
import unittest
from typing import Any

from psse_env.minimal import observation as view, truth
from psse_env.minimal.env import CONTRACT, MinimalDiagnosisEnv
from psse_env.minimal.episode import ScriptedPolicy, run_episode
from psse_env.minimal.forks import state_digest
from psse_env.minimal.kernel import NumericalKernel
from psse_env.minimal.scoring import (
    SCORING_CONTRACT,
    RewardWeights,
    action_signature,
    episode_reward,
    max_episode_reward,
    score_env,
    score_episode,
    truth_targets,
)
from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, Round0ScenarioGenerator

GENERATOR_OPTIONS = dict(
    evidence_profile="scada_only",
    admission_mode="physical",
    normalized_residual_threshold=4.0,
    min_measurement_error_sigma=10.0,
)
ROOTS: dict[str, dict[str, Any]] = {}
KERNEL: NumericalKernel | None = None


def setUpModule() -> None:
    global KERNEL
    from research.compound_errors.build_suite import envelope_of

    generator = Round0ScenarioGenerator(seed=11, **GENERATOR_OPTIONS)
    KERNEL = NumericalKernel()
    for name in ("control_meter", "cb2_split"):
        spec = next(item for item in DEFAULT_COMPOUND_CLASSES if item.name == name)
        ROOTS[name] = envelope_of(generator._build_compound_class(spec, 1)[0])


def _env(**options: Any) -> MinimalDiagnosisEnv:
    assert KERNEL is not None
    return MinimalDiagnosisEnv(KERNEL, **options)


class StreamlinedScoringTests(unittest.TestCase):
    def test_reward_weights_validation_and_default_v1_exactness(self) -> None:
        default = RewardWeights()
        self.assertEqual(default.repeat_tool_error, 0.0)
        self.assertEqual(default.repeat_tool_error_cap, 1.0)
        self.assertEqual(default.wls_solve_cost, 0.0)
        self.assertEqual(default.substation_solve_cost, 0.0)
        self.assertEqual(default.parameter_fit_cost, 0.0)
        self.assertEqual(default.measurement_repair_cost, 0.0)
        self.assertAlmostEqual(max_episode_reward(default, min_actions=1), 0.99, places=12)

        for bad in (
            {"repeat_tool_error": -0.01},
            {"wls_solve_cost": True},
            {"substation_solve_cost": float("nan")},
            {"parameter_fit_cost": float("inf")},
            {"unknown_field": 0.1},
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                RewardWeights.from_mapping(bad)

        root = ROOTS["control_meter"]
        meters = truth_targets(root)["meters"]
        ep = run_episode(_env(), root, ScriptedPolicy([{"tool": "correct_measurements", "arguments": {"meters": meters}}]))
        self.assertEqual(ep["score"]["contract"], SCORING_CONTRACT)
        self.assertTrue(ep["score"]["solved"])
        self.assertAlmostEqual(ep["reward"]["total"], 1.0 - 0.01 * ep["score"]["actions"], places=12)
        self.assertEqual(ep["reward"]["repeat_tool_error_cost"], 0.0)
        self.assertEqual(ep["reward"]["solver_cost"], 0.0)

    def test_repeated_refusal_escalation_and_cap(self) -> None:
        root = ROOTS["cb2_split"]
        bad_call = {"tool": "correct_topology", "arguments": {"breaker": "CB_DOES_NOT_EXIST", "status": "closed"}}
        other_bad = {"tool": "correct_parameters", "arguments": {"line": 999}}
        # 4 identical failures -> 4 * 3 // 2 = 6 units; 1 distinct failure -> 0 units
        policy = ScriptedPolicy([bad_call, bad_call, other_bad, bad_call, bad_call], outcome="unresolved")
        weights = RewardWeights(repeat_tool_error=0.05, repeat_tool_error_cap=0.20)
        ep = run_episode(_env(), root, policy, weights=weights)
        self.assertEqual(ep["score"]["tool_errors"], 5)
        self.assertEqual(ep["score"]["repeated_tool_error_units"], 6)
        # 6 * 0.05 = 0.30, capped at 0.20
        self.assertAlmostEqual(ep["reward"]["repeat_tool_error_cost"], 0.20, places=12)

        uncapped = episode_reward(ep["score"], RewardWeights(repeat_tool_error=0.05, repeat_tool_error_cap=1.0))
        self.assertAlmostEqual(uncapped["repeat_tool_error_cost"], 0.30, places=12)
        self.assertEqual(action_signature({"tool": "undo", "arguments": {}}), '{"arguments": {}, "tool": "undo"}')

    def test_deterministic_solver_cost_terms(self) -> None:
        root = ROOTS["control_meter"]
        meters = truth_targets(root)["meters"]
        actions = [
            {"tool": "inspect", "arguments": {"view": "breakers"}},
            {"tool": "correct_measurements", "arguments": {"meters": meters}},
        ]
        weights = RewardWeights(
            action_cost=0.02,
            wls_solve_cost=0.002,
            substation_solve_cost=0.003,
            parameter_fit_cost=0.005,
            measurement_repair_cost=0.004,
        )
        ep = run_episode(_env(), root, ScriptedPolicy(actions), weights=weights)
        cost = ep["score"]["cost"]
        expected_solver = (
            0.002 * cost["wls_solves"]
            + 0.003 * cost["substation_solves"]
            + 0.005 * cost["parameter_fits"]
            + 0.004 * cost["measurement_repairs"]
        )
        self.assertGreater(cost["substation_solves"], 0)
        self.assertAlmostEqual(ep["reward"]["solver_cost"], expected_solver, places=12)
        self.assertAlmostEqual(ep["reward"]["total"], 1.0 - 0.02 * 3 - expected_solver, places=12)

    def test_minimal_env_is_completely_untouched_and_leak_free(self) -> None:
        root = copy.deepcopy(ROOTS["control_meter"])
        env = _env()
        obs = env.reset(root)
        self.assertEqual(obs["contract"], CONTRACT)
        self.assertFalse(hasattr(env, "step_costs"))
        self.assertFalse(hasattr(env, "version_state"))
        text_a = view.user_text(obs)
        digest_a = state_digest(obs)

        tampered = copy.deepcopy(root)
        tampered["audit"]["truth"]["true_measurement_errors"] = []
        obs_b = _env().reset(tampered)
        self.assertEqual(view.user_text(obs_b), text_a)
        self.assertEqual(state_digest(obs_b), digest_a)


if __name__ == "__main__":
    unittest.main()
