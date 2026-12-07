"""Zero-Domain-Rule & Observation/Truth-Isolation Invariant Gate Tests (Streamlined V2).

Enforces the governing contract of ``docs/minimal_rl_accuracy_efficiency_workplan_20261128.md``:
1. No ``CORRECTION_TOOLS`` or numerical estimator threshold gates in fork selection, RL rows/update, or RL driver.
2. ``is_noop_inspect`` may check ``flip_chi_square is not None`` for column presence only, never numerical comparisons.
3. Fork selection (``better_branches`` with and without ``earlier_beam_rows``, ``harmful_branches``,
   ``states_above_the_own_return``, ``min_target_return``) depends strictly on scalar ``return`` and execution
   status—flipping hidden truth booleans (``solved``, ``strict_solved``) never alters selected actions, margins,
   harms, or state sets.
4. ``MinimalDiagnosisEnv.observation()`` and ``state_digest()`` remain strictly free of trainer-only and audit keys.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

from psse_env.minimal.env import MinimalDiagnosisEnv
from psse_env.minimal.forks import (
    STATUS_RAN,
    better_branches,
    harmful_branches,
    state_digest,
    states_above_the_own_return,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

PURE_RL_MODULES = (
    "psse_env/minimal/forks.py",
    "psse_env/rl/update.py",
    "psse_env/rl/rows.py",
    "psse_env/rl/advantages.py",
    "psse_env/rl/integrity.py",
    "research/minimal_env/rl_train.py",
    "research/minimal_env/scalar_training.py",
    "research/minimal_env/scalar_groups.py",
    "psse_env/rl/scalar_counterfactual.py",
)


def test_return_only_selection_has_no_endpoint_labels_or_tool_specific_rules() -> None:
    # The simulator/renderer enumerate the interface. These modules decide
    # which groups to teach and how to weight them, independently of tool names.
    forbidden = {"solved", "strict_solved", "truth", "damage", "damaged", "physical",
                 "class_of", "scenario_family", "truth_sequences", "finish", "inspect",
                 "FINISH", "INSPECT", "informative_inspect", "correct_parameters"}
    for name in ("research/minimal_env/scalar_training.py", "research/minimal_env/scalar_groups.py",
                 "psse_env/rl/scalar_counterfactual.py"):
        tree = ast.parse((REPO_ROOT / name).read_text(encoding="utf-8"))
        symbols = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        symbols.update(n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute))
        symbols.update(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
        assert not (symbols & forbidden), (name, sorted(symbols & forbidden))

FORBIDDEN_IDENTIFIERS_AND_KEYS = frozenset({
    "CORRECTION_TOOLS",
    "chi_square",
    "chi_square_threshold",
    "max_residual",
    "residual_threshold",
    "estimator_passes",
})


def _string_and_name_literals(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_IDENTIFIERS_AND_KEYS or node.value == "flip_chi_square":
                found.add(node.value)
    return found


def test_pure_rl_modules_contain_no_domain_rules_or_threshold_gates() -> None:
    for rel_path in PURE_RL_MODULES:
        path = REPO_ROOT / rel_path
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        tokens = _string_and_name_literals(tree)
        forbidden_hits = sorted(tokens & FORBIDDEN_IDENTIFIERS_AND_KEYS)
        assert not forbidden_hits, f"{rel_path} references forbidden rule/threshold symbols: {forbidden_hits}"

        if rel_path != "psse_env/minimal/forks.py":
            assert "flip_chi_square" not in tokens, f"{rel_path} must not reference flip_chi_square"


def test_forks_flip_chi_square_used_only_for_column_presence_in_is_noop_inspect() -> None:
    path = REPO_ROOT / "psse_env/minimal/forks.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    functions_referencing_flip: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if "flip_chi_square" in _string_and_name_literals(node):
                functions_referencing_flip.append(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Compare) and "flip_chi_square" in _string_and_name_literals(sub):
                        for op in sub.ops:
                            assert isinstance(op, (ast.Is, ast.IsNot)), (
                                f"flip_chi_square in {node.name} must only check presence (is/is not None), got {type(op).__name__}"
                            )
    assert functions_referencing_flip in ([], ["is_noop_inspect"])


def _without_reporting_labels(items):
    return [{k: v for k, v in item.items() if k not in ("solved", "strict_solved")} for item in items]


def test_fork_selection_and_deterrence_are_strictly_independent_of_hidden_solved_booleans() -> None:
    base_record: dict[str, Any] = {
        "own": {"return": 0.88, "solved": True, "strict_solved": True, "actions": 4},
        "branches": [
            {
                "state": 0,
                "tool": "correct_measurements",
                "status": STATUS_RAN,
                "executed": True,
                "noop": False,
                "action": {"tool": "correct_measurements", "arguments": {"meters": [3]}},
                "arguments": "own_decoding",
                "return": 0.96,
                "solved": True,
                "strict_solved": True,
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
                "return": 0.25,
                "solved": False,
                "strict_solved": False,
                "actions": 5,
            },
            {
                "state": 2,
                "tool": "finish",
                "status": STATUS_RAN,
                "executed": True,
                "noop": False,
                "action": {"tool": "finish", "arguments": {"outcome": "unresolved"}},
                "arguments": "given",
                "return": -0.02,
                "solved": False,
                "strict_solved": False,
                "actions": 2,
            },
        ],
    }
    flipped = copy.deepcopy(base_record)
    flipped["own"]["solved"] = not flipped["own"]["solved"]
    flipped["own"]["strict_solved"] = not flipped["own"]["strict_solved"]
    for branch in flipped["branches"]:
        branch["solved"] = not branch["solved"]
        branch["strict_solved"] = not branch["strict_solved"]

    for floor in (None, 0.55):
        assert states_above_the_own_return(base_record, min_target_return=floor) == states_above_the_own_return(
            flipped, min_target_return=floor
        )
        for min_gain in (0.0, 0.02, 0.10):
            chosen_base = better_branches(base_record, min_gain=min_gain, min_target_return=floor)
            chosen_flip = better_branches(flipped, min_gain=min_gain, min_target_return=floor)
            assert _without_reporting_labels(chosen_base) == _without_reporting_labels(chosen_flip)

    assert harmful_branches(base_record, harm_margin=0.25, min_own_return=0.5) == harmful_branches(
        flipped, harm_margin=0.25, min_own_return=0.5
    )


def test_beam_rows_at_earlier_states_are_strictly_independent_of_hidden_solved_booleans() -> None:
    # ``earlier_beam_rows``: the beam's call at the third state, the forced call that repairs two states later and
    # the honest declaration at the last one.  The row added for the beam's call reads returns and execution alone.
    def branch(state: int, tool: str, arguments: dict, writer: str, value: float, solved: bool, **more: Any) -> dict[str, Any]:
        return {
            "state": state,
            "tool": tool,
            "status": STATUS_RAN,
            "executed": True,
            "noop": False,
            "action": {"tool": tool, "arguments": arguments},
            "arguments": writer,
            "return": value,
            "solved": solved,
            "strict_solved": solved,
            "actions": 4,
            **more,
        }

    base_record: dict[str, Any] = {
        "own": {"return": -0.56, "solved": False, "strict_solved": False, "actions": 6},
        "branches": [
            branch(2, "correct_parameters", {"line": 19}, "beam", 0.95, True, beam_rank=1),
            branch(4, "correct_parameters", {"line": 19}, "own_decoding", 0.93, True),
            branch(5, "finish", {"outcome": "unresolved"}, "given", -0.06, False),
        ],
    }
    flipped = copy.deepcopy(base_record)
    flipped["own"]["solved"] = not flipped["own"]["solved"]
    flipped["own"]["strict_solved"] = not flipped["own"]["strict_solved"]
    for item in flipped["branches"]:
        item["solved"] = not item["solved"]
        item["strict_solved"] = not item["strict_solved"]

    for floor in (None, 0.55):
        for min_gain in (0.0, 0.02, 0.10):
            chosen_base = better_branches(base_record, min_gain=min_gain, min_target_return=floor, earlier_beam_rows=True)
            chosen_flip = better_branches(flipped, min_gain=min_gain, min_target_return=floor, earlier_beam_rows=True)
            assert _without_reporting_labels(chosen_base) == _without_reporting_labels(chosen_flip)
    added = [item for item in better_branches(base_record, min_gain=0.10, earlier_beam_rows=True) if item.get("earlier_beam")]
    assert [(item["state"], item["arguments"]) for item in added] == [(2, "beam")]


def test_minimal_env_observation_exposes_no_trainer_or_audit_fields() -> None:
    from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, Round0ScenarioGenerator
    from research.compound_errors.build_suite import envelope_of

    generator = Round0ScenarioGenerator(
        seed=11,
        evidence_profile="scada_only",
        admission_mode="physical",
        normalized_residual_threshold=4.0,
        min_measurement_error_sigma=10.0,
    )
    spec = next(item for item in DEFAULT_COMPOUND_CLASSES if item.name == "control_meter")
    scenario = envelope_of(generator._build_compound_class(spec, 1)[0])
    env = MinimalDiagnosisEnv()
    obs0 = env.reset(scenario)
    digest0 = state_digest(obs0)
    assert set(obs0.keys()) == {
        "contract",
        "breaker_model",
        "budget",
        "current_version",
        "versions",
        "modifications",
        "history",
    }
    obs1, _ = env.step({"tool": "finish", "arguments": {"outcome": "unresolved"}})
    assert len(obs1["history"]) == 1
    assert set(obs1["history"][0].keys()) == {"step", "version", "action", "result"}
    serialized = repr(obs1)
    for forbidden_key in ("step_costs", "step_transitions", "clean_case", "clean_measurements", "true_parameter_errors"):
        assert forbidden_key not in serialized
    assert isinstance(digest0, str) and len(digest0) == 64
