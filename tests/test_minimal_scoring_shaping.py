"""Unit tests for WP1: offline potential-based step shaping, deterministic solver costs, and refusal escalation."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from psse_env.minimal import forks, observation as view, truth
from psse_env.minimal.env import CONTRACT, MinimalDiagnosisEnv
from psse_env.minimal.episode import OUTCOME_PROMPT_LIMIT, ScriptedPolicy, run_episode
from psse_env.minimal.forks import state_digest
from psse_env.minimal.kernel import NumericalKernel
from psse_env.minimal.rollout import rollout_group
from psse_env.minimal.scoring import (
    SCORING_CONTRACT,
    RewardWeights,
    action_signature,
    episode_reward,
    score_env,
    score_episode,
    truth_targets,
)
from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, Round0ScenarioGenerator
from psse_env.rl.rollout import StepRecord, TrajectoryStore
from psse_env.state_store import find_forbidden_policy_paths

GENERATOR_OPTIONS = dict(
    evidence_profile="scada_only",
    admission_mode="physical",
    normalized_residual_threshold=4.0,
    min_measurement_error_sigma=10.0,
)
CLASSES = ("rx_cb_meter", "cb2_split", "control_meter")
ROOTS: dict[str, dict[str, Any]] = {}
KERNEL: NumericalKernel | None = None


def setUpModule() -> None:
    global KERNEL
    from research.compound_errors.build_suite import envelope_of

    generator = Round0ScenarioGenerator(seed=11, **GENERATOR_OPTIONS)
    KERNEL = NumericalKernel()
    for name in CLASSES:
        spec = next(item for item in DEFAULT_COMPOUND_CLASSES if item.name == name)
        for row in generator._build_compound_class(spec, 4 if name == "rx_cb_meter" else 1):
            root = envelope_of(row)
            if name != "rx_cb_meter" or truth.build_success(root, MinimalDiagnosisEnv(KERNEL))["solved"]:
                ROOTS[name] = root
                break
        assert name in ROOTS, name


def _env(**options: Any) -> MinimalDiagnosisEnv:
    assert KERNEL is not None
    return MinimalDiagnosisEnv(KERNEL, **options)


def _healthy_meter(root: dict[str, Any]) -> int:
    true = set(truth_targets(root)["meters"])
    zero = set(root["execution"]["metadata"].get("structural_zero_indices") or [])
    return next(index for index in range(60, 100) if index not in true and index not in zero)


def _find_damaging_healthy_line(root: dict[str, Any]) -> int | None:
    """Find a healthy line on ``root`` where ``correct_parameters`` succeeds and alters R/X outside clean tolerance."""
    true_lines = set(truth_targets(root)["lines"])
    for line in range(1, 21):
        if line in true_lines:
            continue
        env = _env()
        env.reset(root)
        _, result = env.step({"tool": "correct_parameters", "arguments": {"line": line}})
        if result.get("status") == "ok" and score_env(root, env)["physical"]["damaged"] > 0:
            return line
    return None


def _v1_reference_total(score: dict[str, Any], weights: RewardWeights | None = None) -> float:
    weights = weights or RewardWeights()
    solved = bool(score["solved"])
    declared = score.get("declared")
    outcome = weights.success if solved and declared == "resolved" else weights.unclaimed_success if solved else 0.0
    false_claim = weights.false_resolved if declared == "resolved" and not solved else 0.0
    damage = min(weights.damage * int(score["physical"]["damaged"]), weights.damage_cap)
    actions = weights.action_cost * int(score.get("actions") or 0)
    errors = weights.tool_error * int(score.get("tool_errors") or 0)
    seconds = weights.tool_second * float((score.get("cost") or {}).get("tool_seconds") or 0.0)
    return float(outcome - false_claim - damage - actions - errors - seconds)


def _assert_telescopes(testcase: unittest.TestCase, reward: dict[str, Any], expected_steps: int) -> None:
    step_rewards = reward["step_rewards"]
    rtgs = reward["step_returns_to_go"]
    testcase.assertEqual(len(step_rewards), expected_steps)
    testcase.assertEqual(len(rtgs), expected_steps)
    if expected_steps >= 1:
        testcase.assertLess(abs(sum(step_rewards) - reward["total"]), 1e-12)
        testcase.assertLess(abs(rtgs[0] - reward["total"]), 1e-12)
        for idx in range(expected_steps):
            testcase.assertLess(abs(rtgs[idx] - sum(step_rewards[idx:])), 1e-12)


class _RecordedScript:
    """Scripted policy leaving sampling generation records compatible with ``RecordingPolicy``."""

    def __init__(self, actions: list[dict[str, Any]], *, outcome: str = "resolved") -> None:
        self._actions = [copy.deepcopy(a) for a in actions]
        self._outcome = outcome
        self._calls = 0
        self.last_generation: dict[str, Any] | None = None
        self.research_policy_identity = {"adapter": "wp1-test"}

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        action = (
            self._actions.pop(0)
            if self._actions
            else {"tool": "finish", "arguments": {"outcome": self._outcome}}
        )
        self.last_generation = {
            "model_observation": copy.deepcopy(observation),
            "prompt_tokens": 12,
            "original_prompt_tokens": 12,
            "completion_token_ids": [1, 2, 3],
            "text": json.dumps(action, sort_keys=True),
            "call_index": self._calls,
            "completion_token_probabilities": [0.8, 0.9, 1.0],
            "prompt_token_digest": state_digest(observation),
        }
        self._calls += 1
        return action


class BackwardCompatibilityAndObservationInvarianceTests(unittest.TestCase):
    def test_default_reward_weights_are_bit_exact_with_v1(self) -> None:
        root = ROOTS["rx_cb_meter"]
        order = truth.orders(truth.truth_corrections(root), 1)[0]
        trajectories = [
            ScriptedPolicy(order, outcome="resolved"),
            ScriptedPolicy(order, outcome="unresolved"),
            ScriptedPolicy(order[:1], outcome="resolved"),
            ScriptedPolicy([{"tool": "correct_measurements", "arguments": {"meters": [_healthy_meter(root)]}}], outcome="resolved"),
            ScriptedPolicy([{"tool": "correct_topology", "arguments": {"breaker": "CB_NONE", "status": "open"}}] * 3, outcome="unresolved"),
        ]
        for policy in trajectories:
            episode = run_episode(_env(), root, policy)
            score = episode["score"]
            reward = episode["reward"]
            self.assertEqual(score["contract"], SCORING_CONTRACT)
            self.assertEqual(reward["total"], _v1_reference_total(score))
            self.assertEqual(reward["solver_cost"], 0.0)
            self.assertEqual(reward["repeat_tool_error_cost"], 0.0)
            self.assertEqual(reward["partial_outcome"], 0.0)
            _assert_telescopes(self, reward, len(episode["steps"]))

    def test_reward_weights_validation_rejects_invalid_values(self) -> None:
        valid = RewardWeights.from_mapping(
            {
                "repeat_tool_error": 0.05,
                "repeat_tool_error_cap": 1.0,
                "wls_solve_cost": 0.002,
                "substation_solve_cost": 0.003,
                "parameter_fit_cost": 0.005,
                "measurement_repair_cost": 0.001,
                "partial_repair": 0.25,
                "step_potential_weight": 0.5,
            }
        )
        self.assertEqual(valid.step_potential_weight, 0.5)
        for bad in (
            {"repeat_tool_error": -0.01},
            {"repeat_tool_error_cap": -1.0},
            {"wls_solve_cost": float("nan")},
            {"substation_solve_cost": float("inf")},
            {"parameter_fit_cost": float("-inf")},
            {"measurement_repair_cost": True},
            {"partial_repair": False},
            {"step_potential_weight": "0.5"},
            {"action_cost": -0.1},
            {"unknown_field": 0.1},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                RewardWeights.from_mapping(bad)
        with self.assertRaises(ValueError):
            RewardWeights(step_potential_weight=-0.5)
        with self.assertRaises(ValueError):
            RewardWeights(wls_solve_cost=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RewardWeights(partial_repair=math.nan)

    def test_observation_history_and_state_digest_have_zero_extra_keys(self) -> None:
        root = ROOTS["rx_cb_meter"]
        order = truth.orders(truth.truth_corrections(root), 1)[0]
        env = _env()
        obs0 = env.reset(root)
        self.assertEqual(obs0["contract"], CONTRACT)
        self.assertEqual(obs0["history"], [])
        actions = [
            {"tool": "inspect", "arguments": {"view": "breakers"}},
            order[0],
            {"tool": "undo", "arguments": {}},
            order[0],
            {"tool": "correct_topology", "arguments": {"breaker": "CB_MISSING", "status": "open"}},
            {"tool": "inspect", "arguments": {"view": "estimate", "version": 0}},
            {"tool": "finish", "arguments": {"outcome": "unresolved"}},
        ]
        expected_versions = [0, 1, 0, 2, 2, 2, 2]
        for action, expected_v in zip(actions, expected_versions):
            obs, result = env.step(action)
            self.assertEqual(set(obs.keys()), {"contract", "breaker_model", "budget", "current_version", "versions", "modifications", "history"})
            event = obs["history"][-1]
            self.assertEqual(set(event.keys()), {"step", "version", "action", "result"})
            inferred_after = (
                int(result["to_version"])
                if result.get("status") == "ok" and "to_version" in result
                else int(event["version"])
            )
            self.assertEqual(inferred_after, expected_v)
            self.assertEqual(obs["current_version"], expected_v)
            # Re-rendering user_text and state_digest works identically on deep copies.
            self.assertEqual(state_digest(obs), state_digest(copy.deepcopy(obs)))
            self.assertEqual(view.user_text(obs), view.user_text(copy.deepcopy(obs)))


class PotentialShapingAndTelescopingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shaping_weights = RewardWeights(
            step_potential_weight=0.5,
            repeat_tool_error=0.05,
            repeat_tool_error_cap=1.0,
            wls_solve_cost=0.002,
            substation_solve_cost=0.003,
            parameter_fit_cost=0.005,
            measurement_repair_cost=0.001,
            partial_repair=0.2,
        )

    def test_telescoping_across_solved_partial_undo_refusal_and_prompt_limit_episodes(self) -> None:
        root = ROOTS["rx_cb_meter"]
        order = truth.orders(truth.truth_corrections(root), 1)[0]

        # 1. Solved multi-fault episode.
        solved_ep = run_episode(_env(), root, ScriptedPolicy([{"tool": "inspect", "arguments": {"view": "breakers"}}, *order]), weights=self.shaping_weights)
        self.assertTrue(solved_ep["score"]["solved"])
        self.assertEqual(solved_ep["reward"]["partial_outcome"], 0.0)
        _assert_telescopes(self, solved_ep["reward"], len(solved_ep["steps"]))

        # 2. Partial repair episode (1 of 3 true errors repaired, declared unresolved).
        partial_ep = run_episode(_env(), root, ScriptedPolicy([order[0]], outcome="unresolved"), weights=self.shaping_weights)
        self.assertFalse(partial_ep["score"]["solved"])
        repaired_count = partial_ep["score"]["physical"]["repaired"]
        true_count = partial_ep["score"]["physical"]["true_errors"]
        self.assertGreater(repaired_count, 0)
        self.assertAlmostEqual(partial_ep["reward"]["partial_outcome"], 0.2 * (repaired_count / true_count))
        _assert_telescopes(self, partial_ep["reward"], len(partial_ep["steps"]))

        # 3. Multiple corrections + undo(version=0) + damage.
        undo_actions = [
            order[0],
            order[1],
            {"tool": "undo", "arguments": {"version": 0}},
            {"tool": "correct_measurements", "arguments": {"meters": [_healthy_meter(root)]}},
        ]
        undo_ep = run_episode(_env(), root, ScriptedPolicy(undo_actions, outcome="resolved"), weights=self.shaping_weights)
        _assert_telescopes(self, undo_ep["reward"], len(undo_ep["steps"]))

        # 4. Repeated refusal loop hitting budget_exhausted.
        bad_call = {"tool": "correct_topology", "arguments": {"breaker": "CB_NO_SUCH", "status": "open"}}
        loop_ep = run_episode(_env(max_actions=8), root, ScriptedPolicy([bad_call] * 8), weights=self.shaping_weights)
        self.assertEqual(len(loop_ep["steps"]), 8)
        _assert_telescopes(self, loop_ep["reward"], 8)

        # 5. PromptLimitError on step 1 (0 env actions, 1 episode step) and mid-episode after a repair.
        class PromptLimitError(RuntimeError):
            pass

        class ImmediatePromptLimit:
            def act(self, observation: dict[str, Any]) -> dict[str, Any]:
                raise PromptLimitError("prompt overflow at step 1")

        pl_first = run_episode(_env(), root, ImmediatePromptLimit(), weights=self.shaping_weights)
        self.assertEqual(pl_first["outcome"], OUTCOME_PROMPT_LIMIT)
        self.assertEqual((pl_first["score"]["actions"], len(pl_first["steps"])), (0, 1))
        _assert_telescopes(self, pl_first["reward"], 1)

        class MidEpisodePromptLimit:
            def __init__(self) -> None:
                self.calls = 0

            def act(self, observation: dict[str, Any]) -> dict[str, Any]:
                self.calls += 1
                if self.calls == 1:
                    return copy.deepcopy(order[0])
                if self.calls == 2:
                    return {"tool": "inspect", "arguments": {"view": "estimate"}}
                raise PromptLimitError("prompt overflow at step 3")

        pl_mid = run_episode(_env(), root, MidEpisodePromptLimit(), weights=self.shaping_weights)
        self.assertEqual(pl_mid["outcome"], OUTCOME_PROMPT_LIMIT)
        self.assertEqual((pl_mid["score"]["actions"], len(pl_mid["steps"])), (2, 3))
        self.assertGreater(pl_mid["reward"]["step_rewards"][0], 0.0)
        _assert_telescopes(self, pl_mid["reward"], 3)

        # 6. Synthetic score dict without step_transitions.
        synthetic = episode_reward(
            {"solved": False, "declared": "unresolved", "physical": {"damaged": 1}, "actions": 4, "tool_errors": 0, "cost": {}},
            self.shaping_weights,
        )
        _assert_telescopes(self, synthetic, 4)

    def test_repair_then_undo_then_healthy_damage_assigns_positive_repair_and_negative_undo_damage_credit(self) -> None:
        root = ROOTS["control_meter"]
        true_repair = {"tool": "correct_measurements", "arguments": {"meters": truth_targets(root)["meters"]}}
        damaging_line = _find_damaging_healthy_line(root)
        if damaging_line is not None:
            damage_action = {"tool": "correct_parameters", "arguments": {"line": damaging_line}}
        else:
            damage_action = {"tool": "correct_measurements", "arguments": {"meters": [_healthy_meter(root)]}}

        weights = RewardWeights(step_potential_weight=0.5)
        env = _env()
        policy = ScriptedPolicy([true_repair, {"tool": "undo", "arguments": {}}, damage_action], outcome="resolved")
        episode = run_episode(env, root, policy, weights=weights)
        score = episode["score"]
        reward = episode["reward"]

        self.assertFalse(score["solved"])
        self.assertGreaterEqual(score["physical"]["damaged"], 1)
        self.assertEqual(len(episode["steps"]), 4)
        _assert_telescopes(self, reward, 4)

        step_rewards = reward["step_rewards"]
        rtgs = reward["step_returns_to_go"]
        # Step 0 repaired all true faults -> positive step reward (+0.5 * 1.0 - 0.01 = +0.49).
        self.assertAlmostEqual(step_rewards[0], 0.49, places=9)
        self.assertGreater(step_rewards[0], 0.0)
        # Step 1 undid the repair -> strongly negative step reward (-0.5 * 1.0 - 0.01 = -0.51) and RTG worse than G_0.
        self.assertAlmostEqual(step_rewards[1], -0.51, places=9)
        self.assertLess(rtgs[1], rtgs[0] - 0.4)
        # Step 2 damaged a healthy component -> negative step reward and strongly negative RTG.
        self.assertLess(step_rewards[2], -0.10)
        self.assertLess(rtgs[2], -0.50)

        # Verify score_env performs zero extra WLS solves when computing offline version potentials.
        wls_before = env.cost()["wls_solves"]
        rescore = score_env(root, env)
        self.assertEqual(env.cost()["wls_solves"], wls_before)
        self.assertEqual(len(rescore["step_transitions"]), 4)


class RefusalEscalationSolverCostsAndRolloutTests(unittest.TestCase):
    def test_repeated_identical_refused_calls_escalate_quadratically_and_respect_cap(self) -> None:
        root = ROOTS["control_meter"]
        bad_a = {"tool": "correct_topology", "arguments": {"breaker": "CB_MISSING_A", "status": "open"}}
        bad_b = {"tool": "correct_parameters", "arguments": {"line": 999}}
        self.assertEqual(action_signature(bad_a), forks.signature(bad_a))

        # 4 failures of bad_a (0 + 1 + 2 + 3 = 6 units) and 2 failures of bad_b (0 + 1 = 1 unit) -> 7 units total.
        actions = [bad_a, bad_b, bad_a, bad_a, bad_b, bad_a]
        uncapped = RewardWeights(repeat_tool_error=0.05, repeat_tool_error_cap=10.0)
        ep_uncapped = run_episode(_env(), root, ScriptedPolicy(actions, outcome="unresolved"), weights=uncapped)
        self.assertEqual(ep_uncapped["score"]["repeated_tool_error_units"], 7)
        self.assertAlmostEqual(ep_uncapped["reward"]["repeat_tool_error_cost"], 0.35)
        self.assertEqual(
            [tr["repeat_error_increment"] for tr in ep_uncapped["score"]["step_transitions"][:6]],
            [0, 0, 1, 2, 1, 3],
        )
        _assert_telescopes(self, ep_uncapped["reward"], 7)

        # Capped at 0.22: cumulative repeat cost clamps cleanly at 0.22 and still telescopes.
        capped = RewardWeights(repeat_tool_error=0.05, repeat_tool_error_cap=0.22)
        ep_capped = run_episode(_env(), root, ScriptedPolicy(actions, outcome="unresolved"), weights=capped)
        self.assertAlmostEqual(ep_capped["reward"]["repeat_tool_error_cost"], 0.22)
        _assert_telescopes(self, ep_capped["reward"], 7)
        # Steps 0..6 are unresolved with 0 potential delta; step 5's repeat increment (3 units) only pays 0.02 up to cap!
        # Step 4 reached 4 units = 0.20; step 5 reaches 7 units -> capped at 0.22 (delta 0.02 + 0.01 action + 0.02 error = -0.05).
        self.assertAlmostEqual(ep_capped["reward"]["step_rewards"][5], -0.05, places=9)

    def test_deterministic_solver_costs_and_machine_time_independence(self) -> None:
        root = ROOTS["rx_cb_meter"]
        order = truth.orders(truth.truth_corrections(root), 1)[0]
        env = _env()
        weights = RewardWeights(
            wls_solve_cost=0.002,
            substation_solve_cost=0.003,
            parameter_fit_cost=0.005,
            measurement_repair_cost=0.004,
            step_potential_weight=0.5,
        )
        ep = run_episode(env, root, ScriptedPolicy([{"tool": "inspect", "arguments": {"view": "breakers"}}, *order]), weights=weights)
        step_costs = env.step_costs()
        total_cost = env.cost()
        self.assertEqual(len(step_costs), len(ep["steps"]))
        # Initial reset runs 1 WLS solve; remaining WLS solves and all other solver counts equal sum of step_costs.
        self.assertEqual(1 + sum(item["wls_solves"] for item in step_costs), total_cost["wls_solves"])
        for key in ("substation_solves", "parameter_fits", "measurement_repairs"):
            self.assertEqual(sum(item[key] for item in step_costs), total_cost[key])

        expected_solver = (
            0.002 * total_cost["wls_solves"]
            + 0.003 * total_cost["substation_solves"]
            + 0.005 * total_cost["parameter_fits"]
            + 0.004 * total_cost["measurement_repairs"]
        )
        self.assertAlmostEqual(ep["reward"]["solver_cost"], expected_solver, places=12)
        _assert_telescopes(self, ep["reward"], len(ep["steps"]))

        # Perturbing wall-clock tool_seconds leaves deterministic reward & step returns 100% bit-identical.
        perturbed_score = copy.deepcopy(ep["score"])
        perturbed_score["cost"]["tool_seconds"] = 999.999
        perturbed_reward = episode_reward(perturbed_score, weights, num_steps=len(ep["steps"]))
        self.assertEqual(perturbed_reward["total"], ep["reward"]["total"])
        self.assertEqual(perturbed_reward["step_rewards"], ep["reward"]["step_rewards"])
        self.assertEqual(perturbed_reward["step_returns_to_go"], ep["reward"]["step_returns_to_go"])

    def test_step_record_and_trajectory_store_round_trip(self) -> None:
        root = ROOTS["control_meter"]
        repair = [{"tool": "correct_measurements", "arguments": {"meters": truth_targets(root)["meters"]}}]
        weights = RewardWeights(step_potential_weight=0.5, measurement_repair_cost=0.004, wls_solve_cost=0.002)
        scripts = iter([repair, []])
        group = rollout_group(
            root,
            samples=2,
            base_seed=17,
            env_factory=_env,
            policy_factory=lambda _seed: _RecordedScript(next(scripts)),
            weights=weights,
        )
        self.assertEqual(len(group), 2)
        for trajectory in group:
            self.assertTrue(trajectory.pairing_ok)
            self.assertEqual(len(trajectory.steps), len(trajectory.reward["step_rewards"]))
            self.assertLess(abs(trajectory.steps[0].return_to_go - trajectory.total_reward), 1e-12)  # type: ignore[operator]
            for step, sr, rtg in zip(trajectory.steps, trajectory.reward["step_rewards"], trajectory.reward["step_returns_to_go"]):
                self.assertEqual(step.step_reward, sr)
                self.assertEqual(step.return_to_go, rtg)

        with tempfile.TemporaryDirectory() as folder:
            store = TrajectoryStore(folder)
            store.write_group(group[0].root, group)
            loaded = store.read_group(group[0].root)
        self.assertEqual(len(loaded), 2)
        for orig, restored in zip(group, loaded):
            self.assertEqual([s.step_reward for s in restored.steps], [s.step_reward for s in orig.steps])
            self.assertEqual([s.return_to_go for s in restored.steps], [s.return_to_go for s in orig.steps])

        # Check 0.0 and None round-trip on StepRecord.from_dict.
        zero_step = StepRecord.from_dict({"step": 0, "step_reward": 0.0, "return_to_go": 0.0})
        self.assertEqual((zero_step.step_reward, zero_step.return_to_go), (0.0, 0.0))
        legacy_step = StepRecord.from_dict({"step": 0})
        self.assertIsNone(legacy_step.step_reward)
        self.assertIsNone(legacy_step.return_to_go)


class ZeroLeakageInvariantsTests(unittest.TestCase):
    def test_zero_leakage_into_minimal_diagnosis_env(self) -> None:
        root = ROOTS["control_meter"]
        leaking_top = {
            **copy.deepcopy(root["execution"]),
            "true_measurement_errors": root["audit"]["truth"]["true_measurement_errors"],
        }
        with self.assertRaises(ValueError):
            _env().reset(leaking_top)

        leaking_meta = copy.deepcopy(root)
        leaking_meta["execution"]["metadata"]["clean_measurements"] = root["audit"]["truth"]["clean_measurements"]
        with self.assertRaises(ValueError):
            _env().reset(leaking_meta)

        # Swapping audit truth produces identical observations and state digests at every step.
        swapped = copy.deepcopy(root)
        swapped["audit"] = copy.deepcopy(ROOTS["cb2_split"]["audit"])
        actions = [
            {"tool": "inspect", "arguments": {"view": "breakers"}},
            {"tool": "correct_measurements", "arguments": {"meters": truth_targets(root)["meters"]}},
            {"tool": "finish", "arguments": {"outcome": "resolved"}},
        ]
        digests_a, digests_b = [], []
        env_a, env_b = _env(), _env()
        obs_a, obs_b = env_a.reset(root), env_b.reset(swapped)
        digests_a.append(state_digest(obs_a))
        digests_b.append(state_digest(obs_b))
        for action in actions:
            obs_a, _ = env_a.step(copy.deepcopy(action))
            obs_b, _ = env_b.step(copy.deepcopy(action))
            self.assertEqual(find_forbidden_policy_paths(obs_a), [])
            digests_a.append(state_digest(obs_a))
            digests_b.append(state_digest(obs_b))
        self.assertEqual(digests_a, digests_b)
        self.assertNotEqual(score_env(root, env_a)["solved"], score_env(swapped, env_b)["solved"])

        # score_episode without version_states keeps backward-compatible contract.
        plain_score = score_episode(
            root,
            final=env_a.final_state(),
            modifications=env_a.modifications_in_effect(),
            declared="resolved",
            estimate=env_a.estimate(),
            history=env_a.history(),
            cost=env_a.cost(),
        )
        self.assertNotIn("step_transitions", plain_score)
        self.assertEqual(plain_score["repeated_tool_error_units"], 0)


if __name__ == "__main__":
    unittest.main()
