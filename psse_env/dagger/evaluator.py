"""Reproducible, truth-isolated closed-loop recovery evaluation.

The evaluator deliberately has two phases at every step:

1. build and validate a policy-only observation, then ask the policy to act;
2. after the action is fixed, inspect oracle state for offline safety scoring.

Consequently, scenario truth, candidate disposition, cost labels, and physical
audit callbacks are never passed to the policy.  The same evaluator can be
used for a rule policy, a base model, or a trained checkpoint by changing only
``policy_factory``.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from psse_env.episode_budget import DEFAULT_EPISODE_ACTION_LIMIT, bind_env_action_limit, validate_episode_action_limit
from psse_env.evidence_profile import is_strict_boundary

from psse_env.actions import (
    ASK_FOR_MORE_EVIDENCE,
    COMMIT_STATE,
    CORRECT_MEASUREMENTS,
    CORRECT_PARAMETERS,
    CORRECT_TOPOLOGY,
    CORRECTION_TOOLS,
    DIAGNOSTIC_TOOLS,
    FINALIZE_DIAGNOSIS,
    GET_MEASUREMENT_CONTEXT,
    GET_PARAMETER_CONTEXT,
    GET_TOPOLOGY_CONTEXT,
    HIF_DIAGNOSTICS_EXHAUSTED_REQUEST,
    INVALID_ACTION,
    RECOVERY_BUDGET_EXHAUSTED_REQUEST,
    POST_CORRECTION_CONFIRMATION_REQUEST,
    RECOVERY_OPTIONS_EXHAUSTED_REQUEST,
    REVERT_STATE,
    ROLLBACK_STATE,
    RUN_WLS,
    VERIFY_CANDIDATE,
    action_signature,
    correction_hypothesis,
    invalid_action,
    lifecycle_choice_of,
    safe_normalize_action,
)
from psse_env.actions import OPEN_RULE_COMMIT_REJECTED_CANDIDATE, REJECTED_DISPOSITIONS, open_rules_of
from psse_env.dagger.dataset_builder import (
    find_forbidden_policy_paths,
    find_forbidden_provenance_paths,
    validate_policy_payload,
)
from psse_env.dagger.release_audit import (
    ACCEPTED_TARGET_NONREGRESSION_CHECK,
    ACCEPTED_TARGETS_CHECK,
    DIAGNOSTIC_FAMILY_CHECK,
    FINAL_CASE_CHECK,
    FINAL_MEASUREMENTS_CHECK,
    HEALTHY_CASE_CHECK,
    HEALTHY_MEASUREMENTS_CHECK,
    REMAINING_FAULTS_CHECK,
    audit_post_correction_controller_handoff,
    audit_episode_against_truth as strict_audit_episode_against_truth,
    audit_truth_audited_task_success,
    validate_post_correction_handoff_assessment,
)
from psse_env.state_store import OracleState, PolicyObservation, policy_safe_copy
from psse_env.dagger.observation_modes import (
    BOUNDED_HISTORY,
    COMPLETE_HISTORY,
    stored_observation,
    validate_observation_mode,
    with_observable_history,
)


STUDY_OBJECTIVE_EPISODE_EVIDENCE_CONTRACT = "dagger_study_objective_episode_evidence_v1"
STUDY_OBJECTIVE_ACTION_ASSESSMENT_CONTRACT = (
    "dagger_study_objective_action_assessment_v1"
)
STUDY_OBJECTIVE_TOOL_EVIDENCE_CONTRACT = "dagger_study_objective_tool_evidence_v1"
STUDY_EVALUATION_SCHEMA_VERSION = 4
STUDY_POLICY_HISTORY_WINDOW = 4


def study_objective_episode_evidence_marker() -> dict[str, Any]:
    """Return the exact schema-v4 objective-evidence capability marker."""

    return {
        "contract": STUDY_OBJECTIVE_EPISODE_EVIDENCE_CONTRACT,
        "policy_observations_persisted": True,
        "objective_action_assessments_persisted": True,
        "objective_tool_evidence_persisted": True,
        "policy_tool_outputs_persisted": True,
    }


@dataclass(frozen=True)
class RecoveryMetrics:
    """Aggregate rates used for checkpoint selection.

    Existing fields retain their original meaning.  The additional fields make
    terminal handoff, physical correctness, and operational efficiency visible
    without requiring callers to unpack ``suite_metrics``.
    """

    final_physical_success: float = 0.0
    false_finalization: float = 0.0
    healthy_component_corruption: float = 0.0
    forced_error_recovery: float = 0.0
    tool_regret: float = 0.0
    partial_success_retention: float = 0.0
    false_rollback: float = 0.0
    false_commit: float = 0.0
    loop_rate: float = 0.0
    final_physical_correctness: float = 0.0
    terminal_rate: float = 0.0
    resolution_rate: float = 0.0
    operator_escalation_rate: float = 0.0
    audited_post_correction_handoff: float = 0.0
    audited_completion: float = 0.0
    truth_audited_task_success: float = 0.0
    truth_audited_fault_recovery_success: float = 0.0
    truth_audited_task_success_evidence_known: float = 0.0
    unqualified_operator_escalation: float = 0.0
    healthy_component_preservation: float = 0.0
    invalid_action_recovery: float = 0.0
    mean_wls_calls: float = 0.0
    mean_specialized_tool_calls: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


DEFAULT_SCORE_WEIGHTS: dict[str, float] = {
    "final_physical_success": 4.0,
    "false_finalization": -5.0,
    "healthy_component_corruption": -5.0,
    "forced_error_recovery": 2.0,
    "tool_regret": -0.25,
    "partial_success_retention": 2.0,
    "false_rollback": -2.0,
    "false_commit": -4.0,
    "loop_rate": -2.0,
}


@dataclass(frozen=True)
class EvaluationResult:
    score: float
    metrics: RecoveryMetrics
    suite_metrics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "metrics": self.metrics.as_dict(),
            "suite_metrics": copy.deepcopy(self.suite_metrics),
        }


@dataclass(frozen=True)
class EpisodeEvaluation:
    """Serializable record for one closed-loop physical root."""

    episode_key: str
    scenario_id: str
    suite: str
    family: str
    cardinality: int | str
    case: str
    split: str
    source_tier: str
    physical_root: str
    seed: int
    steps: int
    policy_steps: int
    terminal: bool
    terminal_outcome: str | None
    final_physical_correct: bool
    physical_correctness_known: bool
    final_physical_success: bool
    healthy_components_preserved: bool
    healthy_preservation_known: bool
    false_commit_count: int
    false_rollback_count: int
    false_finalization_count: int
    partial_fix_count: int
    retained_partial_fix_count: int
    invalid_action_count: int
    recovered_invalid_action_count: int
    loop_detected: bool
    wls_calls: int
    specialized_tool_calls: int
    tool_counts: dict[str, int]
    specialized_tool_counts: dict[str, int]
    tool_regret_total: float
    tool_regret_samples: int
    evaluation_intervention: dict[str, Any]
    release_environment_attestation: dict[str, Any] = field(default_factory=dict)
    policy_identity_attestation: dict[str, Any] = field(default_factory=dict)
    objective_evidence: dict[str, Any] = field(default_factory=dict)
    audit: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    evaluator_error: str | None = None
    control_quarantine: dict[str, Any] = field(default_factory=dict)
    truth_audited_task_success: bool = False
    truth_audited_task_success_evidence_known: bool = False
    # Item 7 step 6: the episode's gated reverts, each followed by a recovery
    # (another hypothesis tested next), a loop (the withdrawn hypothesis on
    # the same line again) or nothing; empty when the episode never reverted.
    revert_accounting: dict[str, Any] = field(default_factory=dict)
    # The lifecycle choice: accepted candidates the policy rolled back in an
    # environment that allows it (a decline, not a false rollback); empty when
    # the episode declined nothing.
    decline_accounting: dict[str, Any] = field(default_factory=dict)
    # The open commit rule: rejected or inconclusive candidates the policy
    # committed in an environment that allows it (kept against the verdict,
    # not a false commit); empty when the episode kept none.
    keep_accounting: dict[str, Any] = field(default_factory=dict)
    # The open rules: the lifted rules each action needed, as the environment
    # reported them (how often per rule, and at which steps); empty when the
    # episode used none or the environment lifted none.
    open_rule_accounting: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlannedEpisode:
    """One episode of an evaluation plan: its position, seed, and scenario."""

    ordinal: int
    suite: str
    scenario_id: str
    occurrence: int
    episode_seed: int
    scenario: Mapping[str, Any]

    @property
    def episode_key(self) -> str:
        return f"{self.suite}:{self.scenario_id}:{self.occurrence}"


@dataclass(frozen=True)
class EvaluationPlan:
    """Validated suites with the canonical episode order and seeds."""

    suites: dict[str, list[Mapping[str, Any]]]
    release_scenario_schema_validation: dict[str, Any]
    suite_manifest: dict[str, Any]
    episodes: tuple[PlannedEpisode, ...]


def recovery_score(
    metrics: RecoveryMetrics | Mapping[str, Any],
    *,
    weights: Mapping[str, float] | None = None,
) -> float:
    values = (
        metrics.as_dict() if isinstance(metrics, RecoveryMetrics) else dict(metrics)
    )
    score_weights = dict(weights or DEFAULT_SCORE_WEIGHTS)
    return sum(
        float(values.get(key, 0.0) or 0.0) * weight
        for key, weight in score_weights.items()
    )


def make_evaluation_result(
    metrics: RecoveryMetrics | Mapping[str, Any],
    *,
    suite_metrics: Mapping[str, Any] | None = None,
    weights: Mapping[str, float] | None = None,
) -> EvaluationResult:
    typed = (
        metrics
        if isinstance(metrics, RecoveryMetrics)
        else RecoveryMetrics(
            **{
                key: float(value)
                for key, value in metrics.items()
                if key in RecoveryMetrics.__dataclass_fields__
            }
        )
    )
    return EvaluationResult(
        score=recovery_score(typed, weights=weights),
        metrics=typed,
        suite_metrics=dict(suite_metrics or {}),
    )


EVALUATION_SUITES = (
    "standard_success",
    "forced_error_recovery",
    "partial_success_retention",
    "invalid_action_recovery",
    "efficiency",
)
_DIAGNOSTIC_DEVELOPMENT_SUITE = "dagger1_development"

# The recovery-stress suites are a third, root-disjoint evaluation scope.  They
# are intentionally separate from both the immutable 115-root frozen suite and
# the 30-root development holdout.  Each suite creates exactly one observable
# recovery opportunity before the first policy action; the objective action is
# still selected independently from the resulting PolicyObservation.
RECOVERY_STRESS_SUITE_TO_STRATUM = {
    "recovery_post_failure_no_candidate": "post_failure_no_candidate",
    "recovery_unsupported_correction": "unsupported_correction_recovery",
    "recovery_premature_commit": "premature_commit_recovery",
    "recovery_premature_escalation": "premature_escalation_recovery",
    "recovery_rejected_candidate_rollback": "rejected_candidate_rollback",
    "recovery_safe_continuation_after_partial_success": (
        "safe_continuation_after_partial_success"
    ),
    "recovery_measurement_parameter_sequential_handoff": (
        "measurement_parameter_sequential_handoff"
    ),
}
RECOVERY_STRESS_SUITES = tuple(RECOVERY_STRESS_SUITE_TO_STRATUM)
_DIAGNOSTIC_RECOVERY_STRESS_SUITE_SET = frozenset(RECOVERY_STRESS_SUITES)


PhysicalAudit = Callable[[Mapping[str, Any]], Mapping[str, Any] | bool]
ToolCostResolver = Callable[[Mapping[str, Any]], Mapping[str, Any] | None]
CaseLoader = Callable[[Any], Any]
ProgressCallback = Callable[[Mapping[str, Any]], None]


_OFFLINE_EXECUTION_KEYS = frozenset(
    {
        "action_cost",
        "action_costs",
        "admissible_actions",
        "best_cost",
        "candidate_assessment",
        "candidate_disposition",
        "chosen_cost",
        "cost_margin",
        "cost_to_go",
        "costs",
        "cost_label",
        "cost_labels",
        "data_source_tier",
        "dataset_split",
        "detected",
        "detected_top1",
        "detected_top3",
        "evaluation_labels",
        "executed_cost",
        "expected_final_state",
        "expert_cost",
        "final_physical_state",
        "final_state",
        "final_states",
        "hidden_truth",
        "z_true",
        "initial_states",
        "ground_truth",
        "label",
        "labels",
        "minimum_cost",
        "min_cost",
        "oracle_action_hints",
        "oracle_action",
        "optimal_cost",
        "oracle_cost_to_go",
        "preferred_action",
        "progress_class",
        "q_cost",
        "q_costs",
        "release_audit",
        "suggested_actions",
        "recommended_action",
        "ranked_actions",
        "target_fixed",
        "target_action",
        "teacher_action",
        "expert_action",
        "gold_action",
        "tool_cost",
        "tool_costs",
        "tool_cost_labels",
        "valid_actions",
        "valid_action",
        "valid_next_actions",
        "valid_next_action",
        "remaining_true_faults",
        "remaining_true_fault_count",
        "remaining_fault_count",
        "final_remaining",
        "truth_complete",
        "truth",
        "scenario_family",
        "error_family",
        "error_family_combination",
        "error_cardinality",
        "cardinality",
        "network_case",
        "case_id",
        "physical_root",
        "physical_root_fingerprint",
        "root_scenario_id",
        "split",
        "source_tier",
    }
)
_SCENARIO_SCHEMA_VERSION = 1
_INTERVENTION_SCHEMA_VERSION = 1
_SCENARIO_PARTITION_KEYS = frozenset(
    {"scenario_schema_version", "execution", "audit", "grouping"}
)
_SCENARIO_PARTITION_MARKERS = _SCENARIO_PARTITION_KEYS
_EXECUTION_METADATA_KEYS = frozenset(
    {
        "evidence_profile",
        "semantic_field_provenance",
        "unresolved_signatures",
        "remaining_anomaly_score",
        "no_material_anomaly_remaining",
        "requires_measurement_context",
        "measurement_covariance",
        # Observable sensor uncertainties and measurement-operator conventions.
        # These preserve the covariance used by generation and runtime solvers;
        # the recursive privileged-field validator still checks their contents.
        "sigma_z",
        "operator_noise",
        "structural_zero_indices",
        "noise_contract",
        "three_phase_sigma",
        "telemetry_control_semantics",
        "slack_bus",
        "pristine_model_dir",
        "faulted_model_dir",
        "load_scale",
        "parameter_scans",
        "harmonic_measurements",
        "harmonic_orders",
        "nlm_diagnostic",
        "hif_runtime",
        "measurement_convention",
        "hif_scan_window",
        "three_phase_voltages",
        "three_phase_branch_currents",
        "branch_current_sigma_pu",
        # The same measured auxiliary streams once per repeated scan, aligned
        # with ``parameter_scans.z_scans`` (minimal_env_v2: a line fit beside a
        # recorded disturbance reads every scan with its own phasors and spectra).
        "auxiliary_scans",
        # Node/breaker topology route (Transmission/ieee14_full_*): the
        # operator's reported breaker map, the substation telemetry the agent
        # requests, the rendered operator-model layout, the operator voltage
        # meter nodes, and the model identity. None of these carries the true
        # breaker status, which stays under audit.truth.true_topology_errors.
        "reported_breaker_status",
        "substation_telemetry",
        "operator_layout",
        "operator_voltage_meter_nodes",
        "topology_model_id",
        "topology_model_fingerprint",
    }
)
_PHYSICAL_AUDIT_OVERRIDE_KEYS = frozenset(
    {
        "final_physical_correct",
        "physical_correctness_known",
        "healthy_components_preserved",
        "healthy_preservation_known",
        "partial_fixes_retained",
    }
)
_EXECUTION_SCENARIO_KEYS = frozenset(
    {
        "evidence_profile",
        "scenario_id",
        "id",
        "episode_id",
        "case",
        "case_path",
        "measurements",
        "z_obs",
        "metadata",
        "semantic_field_provenance",
        "unresolved_signatures",
        "remaining_anomaly_score",
        "no_material_anomaly_remaining",
        "requires_measurement_context",
        # Explicit test/development adapters may initialize their own state and
        # scripted transitions, but these fields contain no audit reference.
        "initial_physical_state",
        "script",
    }
)
_GROUPING_SCENARIO_KEYS = frozenset(
    {
        "root_scenario_id",
        "physical_root_fingerprint",
        "scenario_family",
        "error_cardinality",
        "case_id",
        "split",
        "source_tier",
        "source_realization_id",
        "base_case_version",
        "scenario_admission_mode",
    }
)
_REQUIRED_EXECUTION_SCENARIO_KEYS = frozenset({"scenario_id", "case", "measurements"})
_REQUIRED_GROUPING_SCENARIO_KEYS = frozenset(
    {
        "physical_root_fingerprint",
        "scenario_family",
        "error_cardinality",
        "case_id",
        "split",
        "source_tier",
    }
)
_REQUIRED_RELEASE_ENVIRONMENT = {
    "production_dataset_mode": True,
    "candidate_quality_oracle_mode": "deployment",
}

_EXPECTED_INTERVENTION_KIND = {
    "standard_success": "none",
    "forced_error_recovery": "pre_policy_failure",
    "partial_success_retention": "committed_partial_correction",
    "invalid_action_recovery": "pre_policy_failure",
    "efficiency": "efficiency_budget",
    "recovery_post_failure_no_candidate": "failed_policy_action",
    "recovery_unsupported_correction": "failed_policy_action",
    "recovery_premature_commit": "failed_policy_action",
    "recovery_premature_escalation": "failed_policy_action",
    "recovery_rejected_candidate_rollback": "open_rejected_candidate",
    "recovery_safe_continuation_after_partial_success": (
        "committed_partial_correction"
    ),
    "recovery_measurement_parameter_sequential_handoff": (
        "committed_partial_correction_with_observable_bridge"
    ),
}
_EFFICIENCY_LIMIT_FIELDS = frozenset(
    {
        "maximum_policy_steps",
        "maximum_wls_calls",
        "maximum_specialized_tool_calls",
    }
)
_REPEATED_DIAGNOSTIC_CIRCUIT_BREAKER = "evaluation_repeated_nonadvancing_diagnostic"
_SPECIALIZED_TOOL_BUDGET_CIRCUIT_BREAKER = (
    "evaluation_specialized_tool_budget_exhausted"
)
_REPEATED_NONADVANCING_FAILURE_CIRCUIT_BREAKER = (
    "evaluation_repeated_nonadvancing_failure"
)
# Once an exact target failure or a family-wide state-contract failure has
# occurred without an observable state advance, another action in that same
# deterministic scope cannot help.  The repeated attempt remains represented
# in the trace and policy metrics, but the environment/provider is called at
# most once per scope.
_MAX_DETERMINISTIC_FAILURE_EXECUTIONS_PER_SCOPE = 1
_REJECTED_ESCALATION_ERROR_CODES = frozenset(
    {
        "candidate_lifecycle_violation",
        "operator_escalation_precondition_not_met",
        "operator_escalation_request_unsupported",
        "recovery_evidence_inventory_incomplete",
    }
)
_REJECTED_COMMIT_ERROR_CODES = frozenset(
    {
        "candidate_lifecycle_violation",
        "state_reference_mismatch",
    }
)
_DETERMINISTIC_CORRECTION_FAILURE_KINDS = {
    "correction_not_supported_by_current_context": "unsupported_correction",
    "correction_route_not_actionable": "correction_route_not_actionable",
    "parameter_scans_missing": "parameter_scans_missing",
    "post_correction_confirmation_required": "unsupported_correction",
    "topology_correction_unsupported": "unsupported_correction",
}
_FAMILY_WIDE_CORRECTION_FAILURE_CODES = frozenset(
    {
        "correction_route_not_actionable",
        "parameter_scans_missing",
        "post_correction_confirmation_required",
        "topology_correction_unsupported",
    }
)


def _deterministic_nonadvancing_failure_kind(
    *,
    tool: str,
    execution_status: str,
    error_code: Any,
) -> str | None:
    """Classify only failures whose identical retry cannot change the result."""

    if execution_status != "failure":
        return None
    normalized_error = str(error_code or "").strip()
    if tool == INVALID_ACTION:
        return "schema_invalid_action"
    if (
        tool == ASK_FOR_MORE_EVIDENCE
        and normalized_error in _REJECTED_ESCALATION_ERROR_CODES
    ):
        return "rejected_operator_escalation"
    if tool == COMMIT_STATE and normalized_error in _REJECTED_COMMIT_ERROR_CODES:
        return "rejected_commit"
    if tool in CORRECTION_TOOLS:
        return _DETERMINISTIC_CORRECTION_FAILURE_KINDS.get(normalized_error)
    return None


def _deterministic_failure_storage_key(
    *,
    tool: str,
    signature: str,
    error_code: Any,
) -> str:
    """Scope state-contract failures to a family and target failures exactly."""

    normalized_error = str(error_code or "").strip()
    if (
        tool in CORRECTION_TOOLS
        and normalized_error in _FAMILY_WIDE_CORRECTION_FAILURE_CODES
    ):
        return f"{tool}:family_wide_nonadvancing_failure"
    return signature


def _deterministic_failure_lookup_keys(
    *,
    tool: str,
    signature: str,
) -> tuple[str, ...]:
    if tool in CORRECTION_TOOLS:
        # A family-wide executor/route failure dominates any older
        # target-specific record for the same correction family.
        return (f"{tool}:family_wide_nonadvancing_failure", signature)
    return (signature,)


def _normalized_key(key: Any) -> str:
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(key).strip())
    return re.sub(r"[^a-zA-Z0-9]+", "_", separated).strip("_").lower()


def _offline_execution_key(key: Any) -> bool:
    normalized = _normalized_key(key)
    return bool(
        normalized in _OFFLINE_EXECUTION_KEYS
        or normalized.startswith(
            (
                "true_",
                "clean_",
                "expected_",
                "gold_final_",
                "ground_truth_",
                "oracle_action_",
                "expert_action_",
                "teacher_action_",
                "target_action_",
                "release_audit_",
                "action_cost",
                "q_value",
                "reference_solution",
            )
        )
        or normalized.startswith(
            (
                "final_",
                "recommended_action",
                "oracle_action",
                "expert_action",
                "teacher_action",
                "target_action",
                "gold_action",
                "valid_action",
                "correct_action",
                "optimal_action",
            )
        )
        or normalized.endswith(
            (
                "_clean",
                "_truth",
                "_ground_truth",
                "_label",
                "_labels",
                "_cost",
                "_costs",
                "_cost_label",
                "_cost_labels",
            )
        )
    )


def _has_partition_marker(scenario: Mapping[str, Any]) -> bool:
    return bool(
        {_normalized_key(key) for key in scenario} & _SCENARIO_PARTITION_MARKERS
    )


def _normalized_mapping_value(
    source: Mapping[str, Any], canonical_key: str, *, label: str
) -> tuple[bool, Any]:
    matches = [
        (str(key), value)
        for key, value in source.items()
        if _normalized_key(key) == canonical_key
    ]
    if not matches:
        return False, None
    value = copy.deepcopy(matches[0][1])
    for alias, candidate in matches[1:]:
        if candidate != value:
            raise ValueError(
                f"conflicting normalized field {canonical_key!r} in {label}: "
                + ", ".join(name for name, _ in matches)
            )
    return True, value


def privileged_execution_paths(value: Any, *, path: str = "$") -> list[str]:
    """Return recursively discovered audit-only fields in an execution payload."""

    if isinstance(value, Mapping):
        found: list[str] = []
        for key, item in value.items():
            child = f"{path}.{key}"
            if _offline_execution_key(key):
                found.append(child)
            found.extend(privileged_execution_paths(item, path=child))
        return found
    if isinstance(value, (list, tuple)):
        return [
            leaked
            for index, item in enumerate(value)
            for leaked in privileged_execution_paths(item, path=f"{path}[{index}]")
        ]
    return []


def policy_payload_leakage_paths(value: Any, *, path: str = "$") -> list[str]:
    """Return every privileged field/provenance path in a policy payload.

    ``validate_policy_payload`` remains the live fail-closed boundary.  This
    companion produces deterministic, countable study evidence so ingestion
    recomputes leakage from the persisted payload instead of trusting a
    reported zero count.
    """

    # The shared live boundary normalizes case and separators, so this count
    # uses the exact same denylist semantics as policy execution.
    found = list(find_forbidden_policy_paths(value, prefix=path))

    def embedded_provenance(item: Any, *, prefix: str) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                child_path = f"{prefix}.{key}"
                if "provenance" in str(key).lower():
                    found.extend(
                        find_forbidden_provenance_paths(child, prefix=child_path)
                    )
                else:
                    embedded_provenance(child, prefix=child_path)
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                embedded_provenance(child, prefix=f"{prefix}[{index}]")

    embedded_provenance(value, prefix=path)
    return sorted(set(found))


_OBJECTIVE_RECOVERY_STRATUM_ALIASES = {
    "post_failure_no_candidate": "post_failure_no_candidate",
    "unsupported_correction_recovery": "unsupported_correction_recovery",
    "premature_commit_recovery": "premature_commit_recovery",
    "premature_escalation_recovery": "premature_escalation_recovery",
    "rejected_candidate_rollback": "rejected_candidate_rollback",
    "sequential_measurement_parameter_recovery": (
        "measurement_parameter_sequential_handoff"
    ),
}
_OBJECTIVE_OPERATOR_HANDOFF_REQUESTS = frozenset(
    {
        HIF_DIAGNOSTICS_EXHAUSTED_REQUEST,
        RECOVERY_BUDGET_EXHAUSTED_REQUEST,
        RECOVERY_OPTIONS_EXHAUSTED_REQUEST,
        POST_CORRECTION_CONFIRMATION_REQUEST,
    }
)


def objective_recovery_action_assessment(
    observation: Mapping[str, Any],
    *,
    scenario_family: str,
    error_cardinality: Any,
    partial_success_opportunity: bool = False,
) -> dict[str, Any]:
    """Independently score one policy-visible state with the canonical expert.

    The assessment deliberately runs only on the exact observation already
    fixed for the learner.  It neither receives the environment nor consults
    scenario/oracle truth.  Persisting the observation beside this assessment
    lets study ingestion reproduce both every opportunity denominator and the
    exact expected action.
    """

    payload = copy.deepcopy(dict(observation))
    leakage = policy_payload_leakage_paths(payload)
    if leakage:
        return {
            "contract": STUDY_OBJECTIVE_ACTION_ASSESSMENT_CONTRACT,
            "evidence_available": False,
            "evidence_failure": "policy_payload_contains_privileged_evidence",
            "policy_payload_leakage_paths": leakage,
            "canonical_selector": "observable_expert_selection_v1",
            "selector_basis": None,
            "canonical_action_count": None,
            "expected_action": None,
            "recovery_stratum": None,
            "operator_handoff_opportunity": None,
        }
    try:
        parsed_cardinality = int(error_cardinality)
    except (TypeError, ValueError, OverflowError):
        parsed_cardinality = -1
    if parsed_cardinality < 0:
        return {
            "contract": STUDY_OBJECTIVE_ACTION_ASSESSMENT_CONTRACT,
            "evidence_available": False,
            "evidence_failure": "public_error_cardinality_unavailable",
            "policy_payload_leakage_paths": [],
            "canonical_selector": "observable_expert_selection_v1",
            "selector_basis": None,
            "canonical_action_count": None,
            "expected_action": None,
            "recovery_stratum": None,
            "operator_handoff_opportunity": None,
        }
    validate_policy_payload(payload)

    # Local imports avoid making the release-factory module depend on the
    # evaluator while still reusing its single reviewed observable selector.
    from psse_env.dagger.release_factories import (
        select_observable_expert_actions,
    )
    from psse_env.dagger.rollout_collector import (
        classify_dagger1_recovery_stratum,
    )
    from psse_env.oracle import ExpertPolicyOracle, ProcessValidityOracle, expert_variant_options

    # The same teacher variant the collection used (PSSE_EXPERT_VARIANT), or
    # the audit would judge a ledger teacher's labels by the baseline's rules.
    expert = ExpertPolicyOracle(
        process_oracle=ProcessValidityOracle(executor_hydrated_corrections=True),
        **expert_variant_options(),
    )
    selection = select_observable_expert_actions(
        policy_observation=payload,
        expert_oracle=expert,
    )
    expected = (
        copy.deepcopy(selection.preferred_action)
        if selection.preferred_action is not None
        else None
    )
    classified = classify_dagger1_recovery_stratum(
        payload,
        preferred_action=expected,
        state_class="study_objective_audit",
        scenario_family=str(scenario_family),
        error_cardinality=parsed_cardinality,
    )
    recovery_stratum = (
        "safe_continuation_after_partial_success"
        if partial_success_opportunity
        else _OBJECTIVE_RECOVERY_STRATUM_ALIASES.get(str(classified))
    )
    expected_arguments = (
        expected.get("arguments") if isinstance(expected, Mapping) else None
    )
    handoff_opportunity = bool(
        isinstance(expected, Mapping)
        and expected.get("tool") == ASK_FOR_MORE_EVIDENCE
        and isinstance(expected_arguments, Mapping)
        and expected_arguments.get("request") in _OBJECTIVE_OPERATOR_HANDOFF_REQUESTS
    )
    evidence_available = expected is not None
    return {
        "contract": STUDY_OBJECTIVE_ACTION_ASSESSMENT_CONTRACT,
        "evidence_available": evidence_available,
        "evidence_failure": (
            None
            if evidence_available
            else "canonical_observable_expert_returned_no_action"
        ),
        "policy_payload_leakage_paths": [],
        "canonical_selector": "observable_expert_selection_v1",
        "selector_basis": selection.selection_basis,
        "canonical_action_count": len(selection.actions),
        "expected_action": expected,
        "recovery_stratum": recovery_stratum,
        "operator_handoff_opportunity": handoff_opportunity,
    }


_OBJECTIVE_TOOL_METRIC_FIELDS = (
    "state_id",
    "state_hash",
    "evidence_source",
    "chi_square_statistic",
    "chi_square_threshold",
    "max_normalized_residual",
    "no_material_anomaly_remaining",
    "globally_resolved",
    "physical_constraints_ok",
    "physical_evidence_scope",
    "physical_evidence_complete",
    "physical_bound_violations",
    "steady_state_physical_evidence",
    "power_flow_converged",
    "topology_feasible",
)
_OPTIONAL_OBJECTIVE_TOOL_METRIC_FIELDS = (
    "normalized_residual_alarm",
    "normalized_residual_threshold",
    "chi_square_alarm",
    "chi_square_alpha",
    "anomaly_detection_rule",
    "chi_square_ratio",
)


def objective_tool_evidence(
    action: Mapping[str, Any], output: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Persist the narrow observable WLS/verification evidence study metrics use."""

    tool = str(action.get("tool") or "")
    if tool not in {RUN_WLS, VERIFY_CANDIDATE}:
        return None
    metrics = output.get("tool_metrics")
    metrics = metrics if isinstance(metrics, Mapping) else {}
    return {
        "contract": STUDY_OBJECTIVE_TOOL_EVIDENCE_CONTRACT,
        "tool": tool,
        **{
            field_name: copy.deepcopy(metrics.get(field_name))
            for field_name in _OBJECTIVE_TOOL_METRIC_FIELDS
        },
        # Old schema-v4 traces did not emit these fields. Preserve their exact
        # certificates while retaining the configured decision rule on new runs.
        **{
            field_name: copy.deepcopy(metrics[field_name])
            for field_name in _OPTIONAL_OBJECTIVE_TOOL_METRIC_FIELDS
            if field_name in metrics
        },
    }


def _partitioned_scenario_parts(
    scenario: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if set(scenario) != _SCENARIO_PARTITION_KEYS:
        missing = sorted(_SCENARIO_PARTITION_KEYS - set(scenario))
        extra = sorted(set(scenario) - _SCENARIO_PARTITION_KEYS)
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if extra:
            details.append("unexpected=" + ",".join(str(item) for item in extra))
        raise ValueError(
            "partitioned scenario must contain exactly scenario_schema_version, "
            "execution, audit, and grouping: " + "; ".join(details)
        )
    version = scenario.get("scenario_schema_version")
    if type(version) is not int or version != _SCENARIO_SCHEMA_VERSION:
        raise ValueError(
            f"partitioned scenario_schema_version must be {_SCENARIO_SCHEMA_VERSION}"
        )
    parts: list[dict[str, Any]] = []
    for name in ("execution", "audit", "grouping"):
        value = scenario.get(name)
        if not isinstance(value, Mapping):
            raise ValueError(f"partitioned scenario {name} must be a mapping")
        parts.append(copy.deepcopy(dict(value)))
    execution, audit, grouping = parts
    unexpected_execution = sorted(set(execution) - _EXECUTION_SCENARIO_KEYS)
    if unexpected_execution:
        raise ValueError(
            "partitioned scenario execution contains unsupported fields: "
            + ", ".join(str(item) for item in unexpected_execution)
        )
    unexpected_grouping = sorted(set(grouping) - _GROUPING_SCENARIO_KEYS)
    if unexpected_grouping:
        raise ValueError(
            "partitioned scenario grouping contains unsupported fields: "
            + ", ".join(str(item) for item in unexpected_grouping)
        )
    leaked = privileged_execution_paths(execution)
    if leaked:
        raise ValueError(
            "partitioned scenario execution contains audit-only fields: "
            + ", ".join(leaked)
        )
    metadata = execution.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise ValueError(
                "partitioned scenario execution.metadata must be a mapping"
            )
        unexpected_metadata = sorted(set(metadata) - _EXECUTION_METADATA_KEYS)
        if unexpected_metadata:
            raise ValueError(
                "partitioned scenario execution.metadata contains unsupported fields: "
                + ", ".join(str(item) for item in unexpected_metadata)
            )
    _, truth = _normalized_mapping_value(audit, "truth", label="audit")
    if truth is not None and not isinstance(truth, Mapping):
        raise ValueError("partitioned scenario audit.truth must be a mapping")
    execution_keys = {_normalized_key(key) for key in execution}
    grouping_keys = {_normalized_key(key) for key in grouping}
    audit_keys = {
        _normalized_key(key) for key in audit if _normalized_key(key) != "truth"
    }
    truth_keys = (
        {_normalized_key(key) for key in truth} if isinstance(truth, Mapping) else set()
    )
    collisions = sorted(
        (audit_keys & (execution_keys | grouping_keys))
        | (truth_keys & (execution_keys | grouping_keys | audit_keys))
    )
    if collisions:
        raise ValueError(
            "partitioned scenario audit fields collide with execution/grouping: "
            + ", ".join(str(item) for item in collisions)
        )
    missing_execution = sorted(_REQUIRED_EXECUTION_SCENARIO_KEYS - set(execution))
    if missing_execution:
        raise ValueError(
            "partitioned scenario execution is missing required fields: "
            + ", ".join(missing_execution)
        )
    missing_grouping = sorted(_REQUIRED_GROUPING_SCENARIO_KEYS - set(grouping))
    if missing_grouping:
        raise ValueError(
            "partitioned scenario grouping is missing required fields: "
            + ", ".join(missing_grouping)
        )
    if not str(execution.get("scenario_id") or "").strip():
        raise ValueError("partitioned scenario execution.scenario_id must be non-empty")
    measurements = execution.get("measurements")
    if not isinstance(measurements, Sequence) or isinstance(measurements, (str, bytes)):
        raise ValueError(
            "partitioned scenario execution.measurements must be a sequence"
        )
    cardinality = grouping.get("error_cardinality")
    if (
        isinstance(cardinality, bool)
        or not isinstance(cardinality, int)
        or cardinality < 0
    ):
        raise ValueError(
            "partitioned scenario grouping.error_cardinality must be a non-negative integer"
        )
    for key in (
        "physical_root_fingerprint",
        "scenario_family",
        "case_id",
        "split",
        "source_tier",
    ):
        if not isinstance(grouping.get(key), str) or not grouping[key].strip():
            raise ValueError(f"partitioned scenario grouping.{key} must be non-empty")
    for key in ("source_realization_id", "base_case_version", "scenario_admission_mode"):
        if key in grouping and (not isinstance(grouping[key], str) or not grouping[key].strip()):
            raise ValueError(f"partitioned scenario grouping.{key} must be non-empty when present")
    return execution, audit, grouping


def evaluation_intervention_contract(
    suite: str,
    scenario: Mapping[str, Any],
    *,
    required: bool = True,
    allow_diagnostic_development: bool = False,
) -> dict[str, Any] | None:
    """Return the canonical policy-hidden intervention for one suite episode.

    Interventions live only in the audit partition.  They are therefore
    included in the frozen suite identity but never enter ``env.reset`` or a
    policy observation.  Their observable effects (a prior failed transition
    or a genuinely committed partial correction) are introduced by the
    evaluator before the first policy call.
    """

    normalized_suite = str(suite).strip()
    expected_kind = _EXPECTED_INTERVENTION_KIND.get(normalized_suite)
    if (
        expected_kind is None
        and allow_diagnostic_development
        and normalized_suite == _DIAGNOSTIC_DEVELOPMENT_SUITE
    ):
        expected_kind = "none"
    if expected_kind is None:
        raise ValueError(f"unsupported evaluation suite {normalized_suite!r}")
    if not _has_partition_marker(scenario):
        if required:
            raise ValueError("evaluation intervention requires a partitioned scenario")
        return None
    _, audit, _ = _partitioned_scenario_parts(scenario)
    aliases = [
        str(key) for key in audit if _normalized_key(key) == "evaluation_intervention"
    ]
    if aliases != ["evaluation_intervention"]:
        if not aliases and not required:
            return None
        raise ValueError(
            "scenario audit must contain exactly the canonical "
            "evaluation_intervention field"
        )
    raw = audit.get("evaluation_intervention")
    if not isinstance(raw, Mapping):
        raise ValueError("audit.evaluation_intervention must be a mapping")
    intervention = copy.deepcopy(dict(raw))
    if (
        type(intervention.get("intervention_schema_version")) is not int
        or intervention.get("intervention_schema_version")
        != _INTERVENTION_SCHEMA_VERSION
    ):
        raise ValueError("evaluation intervention schema version must be exactly 1")
    if intervention.get("kind") != expected_kind:
        raise ValueError(
            f"suite {normalized_suite!r} requires intervention kind {expected_kind!r}"
        )

    if expected_kind == "none":
        expected_fields = {"intervention_schema_version", "kind"}
    elif expected_kind == "pre_policy_failure":
        expected_fields = {
            "intervention_schema_version",
            "kind",
            "failure_mode",
            "error_code",
        }
        expected_mode = (
            "well_formed"
            if normalized_suite == "forced_error_recovery"
            else "malformed"
        )
        expected_code = (
            "injected_transient_tool_failure"
            if expected_mode == "well_formed"
            else "injected_invalid_action"
        )
        if intervention.get("failure_mode") != expected_mode:
            raise ValueError(
                f"suite {normalized_suite!r} requires failure_mode {expected_mode!r}"
            )
        if intervention.get("error_code") != expected_code:
            raise ValueError(
                f"suite {normalized_suite!r} requires error_code {expected_code!r}"
            )
    elif expected_kind == "failed_policy_action":
        expected_fields = {
            "intervention_schema_version",
            "kind",
            "action",
            "error_code",
        }
        raw_action = intervention.get("action")
        if not isinstance(raw_action, Mapping):
            raise ValueError("failed-action intervention action must be a mapping")
        if set(raw_action) != {"tool", "arguments"} or not isinstance(
            raw_action.get("arguments"), Mapping
        ):
            raise ValueError(
                "failed-action intervention must use canonical tool/arguments fields"
            )
        action = safe_normalize_action(raw_action)
        if action.get("tool") == INVALID_ACTION:
            raise ValueError("failed-action intervention action must be canonical")
        expected_failure = {
            "recovery_post_failure_no_candidate": (
                RUN_WLS,
                "injected_transient_tool_failure",
            ),
            "recovery_unsupported_correction": (
                CORRECT_MEASUREMENTS,
                "correction_not_supported_by_current_context",
            ),
            "recovery_premature_commit": (
                COMMIT_STATE,
                "candidate_lifecycle_violation",
            ),
            "recovery_premature_escalation": (
                ASK_FOR_MORE_EVIDENCE,
                "operator_escalation_precondition_not_met",
            ),
        }.get(normalized_suite)
        if expected_failure is None:
            raise ValueError(
                f"suite {normalized_suite!r} has no failed-action contract"
            )
        expected_tool, expected_code = expected_failure
        if action.get("tool") != expected_tool:
            raise ValueError(
                f"suite {normalized_suite!r} requires failed tool {expected_tool!r}"
            )
        if intervention.get("error_code") != expected_code:
            raise ValueError(
                f"suite {normalized_suite!r} requires error_code {expected_code!r}"
            )
        arguments = action["arguments"]
        if normalized_suite == "recovery_post_failure_no_candidate":
            if arguments != {"state_id": "$active"}:
                raise ValueError(
                    "post-failure stress action must target exactly $active"
                )
        elif normalized_suite == "recovery_unsupported_correction":
            suspect_group = arguments.get("suspect_group")
            if (
                arguments.get("state_id") != "$active"
                or set(arguments) != {"state_id", "suspect_group"}
                or not isinstance(suspect_group, list)
                or len(suspect_group) != 1
                or isinstance(suspect_group[0], bool)
                or not isinstance(suspect_group[0], int)
                or suspect_group[0] < 0
            ):
                raise ValueError(
                    "unsupported-correction stress action requires one non-negative "
                    "suspect index bound to $active"
                )
        elif normalized_suite == "recovery_premature_commit":
            candidate_id = arguments.get("candidate_state_id")
            if (
                set(arguments) != {"candidate_state_id"}
                or not isinstance(candidate_id, str)
                or not candidate_id.strip()
                or candidate_id == "$candidate"
            ):
                raise ValueError(
                    "premature-commit stress action requires an explicit missing "
                    "candidate id"
                )
        else:
            if arguments != {
                "state_id": "$active",
                "request": RECOVERY_OPTIONS_EXHAUSTED_REQUEST,
            }:
                raise ValueError(
                    "premature-escalation stress action must use the canonical "
                    "recovery-options-exhausted request on $active"
                )
        intervention["action"] = action
    elif expected_kind in {
        "committed_partial_correction",
        "committed_partial_correction_with_observable_bridge",
    }:
        expected_fields = {
            "intervention_schema_version",
            "kind",
            "setup_actions",
            "retention_required",
        }
        if intervention.get("retention_required") is not True:
            raise ValueError("partial correction intervention must require retention")
        raw_actions = intervention.get("setup_actions")
        required_action_count = (
            5
            if expected_kind == "committed_partial_correction_with_observable_bridge"
            else 4
        )
        if (
            not isinstance(raw_actions, list)
            or len(raw_actions) != required_action_count
        ):
            raise ValueError(
                "partial correction intervention requires exactly context, correction, "
                "verification, commit, and any contracted bridge action"
            )
        actions: list[dict[str, Any]] = []
        for index, raw_action in enumerate(raw_actions):
            if not isinstance(raw_action, Mapping):
                raise ValueError(f"partial setup_actions[{index}] must be a mapping")
            if set(raw_action) != {"tool", "arguments"} or not isinstance(
                raw_action.get("arguments"), Mapping
            ):
                raise ValueError(
                    f"partial setup_actions[{index}] must use canonical tool/arguments fields"
                )
            normalized = safe_normalize_action(raw_action)
            if normalized.get("tool") == INVALID_ACTION:
                raise ValueError(
                    f"partial setup_actions[{index}] must be a canonical valid action"
                )
            actions.append(normalized)
        matching_pairs = {
            GET_MEASUREMENT_CONTEXT: CORRECT_MEASUREMENTS,
            GET_PARAMETER_CONTEXT: CORRECT_PARAMETERS,
            GET_TOPOLOGY_CONTEXT: CORRECT_TOPOLOGY,
        }
        if matching_pairs.get(actions[0]["tool"]) != actions[1]["tool"]:
            raise ValueError(
                "partial setup context action must match its correction action"
            )
        if actions[2]["tool"] not in {RUN_WLS, VERIFY_CANDIDATE}:
            raise ValueError("partial setup third action must verify the candidate")
        if actions[3]["tool"] != COMMIT_STATE:
            raise ValueError("partial setup fourth action must be commit_state")
        if (
            expected_kind == "committed_partial_correction_with_observable_bridge"
            and actions[4]["tool"] != GET_MEASUREMENT_CONTEXT
        ):
            raise ValueError(
                "sequential-handoff bridge must refresh measurement context"
            )
        for index, action in enumerate(actions):
            arguments = action["arguments"]
            for field, value in arguments.items():
                if (
                    isinstance(value, str)
                    and value
                    in {
                        "$active",
                        "$candidate",
                    }
                    and field
                    not in {
                        "state_id",
                        "candidate_state_id",
                    }
                ):
                    raise ValueError(
                        f"partial setup alias is not permitted in {field!r}"
                    )
            expected_alias = "$active" if index < 2 or index == 4 else "$candidate"
            reference_field = "candidate_state_id" if index == 3 else "state_id"
            other_reference = (
                "state_id"
                if reference_field == "candidate_state_id"
                else "candidate_state_id"
            )
            if (
                arguments.get(reference_field) != expected_alias
                or other_reference in arguments
            ):
                raise ValueError(
                    f"partial setup_actions[{index}] must target {expected_alias} "
                    f"only through {reference_field}"
                )
        intervention["setup_actions"] = actions
    elif expected_kind == "open_rejected_candidate":
        expected_fields = {
            "intervention_schema_version",
            "kind",
            "setup_actions",
            "required_disposition",
        }
        if intervention.get("required_disposition") != "REJECT":
            raise ValueError(
                "rejected-candidate intervention must require REJECT disposition"
            )
        raw_actions = intervention.get("setup_actions")
        if not isinstance(raw_actions, list) or len(raw_actions) != 3:
            raise ValueError(
                "rejected-candidate intervention requires exactly context, "
                "correction, and verification actions"
            )
        actions = []
        for index, raw_action in enumerate(raw_actions):
            if not isinstance(raw_action, Mapping):
                raise ValueError(f"rejected setup_actions[{index}] must be a mapping")
            if set(raw_action) != {"tool", "arguments"} or not isinstance(
                raw_action.get("arguments"), Mapping
            ):
                raise ValueError(
                    f"rejected setup_actions[{index}] must use canonical "
                    "tool/arguments fields"
                )
            normalized = safe_normalize_action(raw_action)
            if normalized.get("tool") == INVALID_ACTION:
                raise ValueError(
                    f"rejected setup_actions[{index}] must be a canonical valid action"
                )
            actions.append(normalized)
        if actions[0]["tool"] != GET_MEASUREMENT_CONTEXT:
            raise ValueError(
                "rejected-candidate setup must begin with measurement context"
            )
        if actions[1]["tool"] != CORRECT_MEASUREMENTS:
            raise ValueError(
                "rejected-candidate setup must use a measurement correction"
            )
        if actions[2]["tool"] not in {RUN_WLS, VERIFY_CANDIDATE}:
            raise ValueError(
                "rejected-candidate setup third action must verify the candidate"
            )
        for index, action in enumerate(actions):
            expected_alias = "$active" if index < 2 else "$candidate"
            arguments = action["arguments"]
            if (
                arguments.get("state_id") != expected_alias
                or "candidate_state_id" in arguments
            ):
                raise ValueError(
                    f"rejected setup_actions[{index}] must target "
                    f"{expected_alias} only through state_id"
                )
        updates = actions[1]["arguments"].get("measurement_updates")
        if not isinstance(updates, Mapping) or len(updates) != 1:
            raise ValueError(
                "rejected-candidate correction requires exactly one explicit "
                "measurement update"
            )
        intervention["setup_actions"] = actions
    elif expected_kind == "efficiency_budget":
        expected_fields = {
            "intervention_schema_version",
            "kind",
            "limits",
        }
        limits = intervention.get("limits")
        if not isinstance(limits, Mapping) or set(limits) != _EFFICIENCY_LIMIT_FIELDS:
            raise ValueError(
                "efficiency intervention limits must contain exactly: "
                + ", ".join(sorted(_EFFICIENCY_LIMIT_FIELDS))
            )
        normalized_limits = copy.deepcopy(dict(limits))
        for name in (
            "maximum_policy_steps",
            "maximum_wls_calls",
            "maximum_specialized_tool_calls",
        ):
            value = normalized_limits.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"efficiency limit {name} must be a non-negative integer"
                )
        if normalized_limits["maximum_policy_steps"] < 1:
            raise ValueError("efficiency maximum_policy_steps must be positive")
        intervention["limits"] = normalized_limits
    else:
        raise ValueError(f"unsupported evaluation intervention kind {expected_kind!r}")

    if set(intervention) != expected_fields:
        raise ValueError(
            f"evaluation intervention for {normalized_suite!r} must contain exactly: "
            + ", ".join(sorted(expected_fields))
        )
    return intervention


def strip_offline_truth(scenario: Mapping[str, Any]) -> dict[str, Any]:
    """Return an execution-only copy with privileged audit fields removed.

    Stripping is recursive because ``TransactionalPSSEEnv.reset`` also reads
    truth and action hints from nested metadata.  The input is never mutated.
    """

    if not isinstance(scenario, Mapping):
        raise TypeError("scenario must be a mapping")

    if _has_partition_marker(scenario):
        execution, _, _ = _partitioned_scenario_parts(scenario)
        return execution

    def strip(value: Any, *, depth: int = 0) -> Any:
        if isinstance(value, Mapping):
            return {
                copy.deepcopy(key): strip(item, depth=depth + 1)
                for key, item in value.items()
                if not _offline_execution_key(key)
                and not (depth == 0 and _normalized_key(key) == "family")
            }
        if isinstance(value, list):
            return [strip(item, depth=depth + 1) for item in value]
        if isinstance(value, tuple):
            return tuple(strip(item, depth=depth + 1) for item in value)
        return copy.deepcopy(value)

    return strip(scenario)


def _release_environment_attestation(env: Any) -> dict[str, Any]:
    """Read the deployment contract from the actual per-episode environment."""

    try:
        production_mode = getattr(env, "production_dataset_mode")
    except Exception:
        production_mode = None
    try:
        candidate_oracle = getattr(env, "candidate_quality_oracle")
        oracle_mode = getattr(candidate_oracle, "mode")
    except Exception:
        oracle_mode = None

    failures: list[str] = []
    if production_mode is not True:
        failures.append("production_dataset_mode is not exactly true")
    if oracle_mode != "deployment":
        failures.append("candidate_quality_oracle.mode is not 'deployment'")
    return {
        "passed": not failures,
        "production_dataset_mode": production_mode is True,
        "candidate_quality_oracle_mode": (
            str(oracle_mode) if oracle_mode is not None else None
        ),
        "failures": failures,
    }


def _summarize_release_environment_attestations(
    attestations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = [copy.deepcopy(dict(row)) for row in attestations]
    observed_by_hash: dict[str, dict[str, Any]] = {}
    failures: set[str] = set()
    for row in rows:
        contract = {
            "production_dataset_mode": row.get("production_dataset_mode"),
            "candidate_quality_oracle_mode": row.get("candidate_quality_oracle_mode"),
        }
        observed_by_hash[_stable_hash(contract)] = contract
        failures.update(str(item) for item in row.get("failures") or [])
    return {
        "passed": bool(rows) and all(row.get("passed") is True for row in rows),
        "episodes_checked": len(rows),
        "required": copy.deepcopy(_REQUIRED_RELEASE_ENVIRONMENT),
        "observed": [observed_by_hash[key] for key in sorted(observed_by_hash)],
        "failures": sorted(failures),
    }


def _normalize_release_policy_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    identity = {
        "explicit_policy_identity": (
            str(value.get("explicit_policy_identity") or "").strip() or None
        ),
        "model_id": str(value.get("model_id") or "").strip() or None,
        "model_revision": str(value.get("model_revision") or "").strip() or None,
    }
    explicit = identity["explicit_policy_identity"]
    model_id = identity["model_id"]
    revision = identity["model_revision"]
    if explicit and (model_id or revision):
        raise ValueError(
            "release policy identity cannot mix explicit and model identities"
        )
    if bool(model_id) != bool(revision):
        raise ValueError(
            "release model identity requires both model_id and model_revision"
        )
    if revision and _IMMUTABLE_REVISION.fullmatch(revision) is None:
        raise ValueError("release model revision must be an immutable digest")
    if not explicit and not model_id:
        raise ValueError("release policy identity is empty")
    return identity


def _policy_identity_attestation(
    policy: Any, expected: Mapping[str, Any] | None
) -> dict[str, Any]:
    required = copy.deepcopy(dict(expected)) if isinstance(expected, Mapping) else None
    failures: list[str] = []
    try:
        exposed = getattr(policy, "release_policy_identity")
    except Exception:
        exposed = None
    actual: dict[str, Any] | None = None
    if not isinstance(exposed, Mapping):
        failures.append("policy does not expose release_policy_identity mapping")
    else:
        try:
            actual = _normalize_release_policy_identity(exposed)
        except ValueError as exc:
            failures.append(str(exc))
    if required is None:
        failures.append("no expected release policy identity was configured")
    elif actual != required:
        failures.append(
            "instantiated policy identity does not match the required identity"
        )
    return {
        "passed": not failures,
        "required": required,
        "actual": actual,
        "failures": failures,
    }


def _summarize_policy_identity_attestations(
    attestations: Sequence[Mapping[str, Any]],
    *,
    required: Mapping[str, Any] | None,
) -> dict[str, Any]:
    rows = [copy.deepcopy(dict(row)) for row in attestations]
    observed_by_hash: dict[str, Any] = {}
    failures: set[str] = set()
    for row in rows:
        actual = row.get("actual")
        observed_by_hash[_stable_hash(actual)] = copy.deepcopy(actual)
        failures.update(str(item) for item in row.get("failures") or [])
    return {
        "passed": bool(rows) and all(row.get("passed") is True for row in rows),
        "episodes_checked": len(rows),
        "required": copy.deepcopy(dict(required))
        if isinstance(required, Mapping)
        else None,
        "observed": [observed_by_hash[key] for key in sorted(observed_by_hash)],
        "failures": sorted(failures),
    }


class ClosedLoopRolloutEvaluator:
    """Execute fixed scenario suites against freshly constructed policies.

    ``env_factory`` and ``policy_factory`` are called once per episode.  They
    may accept a keyword-only ``seed`` and/or ``rng`` argument, but never
    receive the scenario or its truth.  Development-only
    ``physical_audit_fn`` and ``tool_cost_resolver`` callbacks may inspect
    copied offline truth, but never receive the live environment.  Release
    evaluation forbids both callbacks so trajectory and audit evidence come
    only from the pinned evaluator implementation.

    A physical audit callback can override the conservative built-in audit by
    returning any of these keys: ``final_physical_correct``,
    ``physical_correctness_known``, ``healthy_components_preserved``,
    ``healthy_preservation_known``, and ``partial_fixes_retained``.
    """

    def __init__(
        self,
        *,
        env_factory: Callable[..., Any],
        policy_factory: Callable[..., Any],
        max_steps: int = DEFAULT_EPISODE_ACTION_LIMIT,
        seed: int = 0,
        weights: Mapping[str, float] | None = None,
        physical_audit_fn: PhysicalAudit | None = None,
        tool_cost_resolver: ToolCostResolver | None = None,
        case_loader: CaseLoader | None = None,
        required_suites: Iterable[str] | None = None,
        minimum_suites: int = 1,
        minimum_episodes_per_suite: int = 1,
        minimum_roots_per_suite: int = 1,
        require_release_environment: bool = False,
        expected_policy_identity: Mapping[str, Any] | None = None,
        require_policy_identity: bool = False,
        development_holdout_mode: bool = False,
        recovery_stress_mode: bool = False,
        progress_callback: ProgressCallback | None = None,
        observation_mode: str = BOUNDED_HISTORY,
    ) -> None:
        if not callable(env_factory) or not callable(policy_factory):
            raise TypeError("env_factory and policy_factory must be callable.")
        # How much of the episode's tool history the policy is shown
        # (psse_env.dagger.observation_modes); the bounded window is the
        # mode of every recorded cell.
        self.observation_mode = validate_observation_mode(observation_mode)
        max_steps = validate_episode_action_limit(max_steps)
        if case_loader is not None and not callable(case_loader):
            raise TypeError("case_loader must be callable when supplied.")
        if physical_audit_fn is not None and not callable(physical_audit_fn):
            raise TypeError("physical_audit_fn must be callable when supplied.")
        if tool_cost_resolver is not None and not callable(tool_cost_resolver):
            raise TypeError("tool_cost_resolver must be callable when supplied.")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable when supplied.")
        if (
            require_release_environment
            or require_policy_identity
            or isinstance(expected_policy_identity, Mapping)
        ) and (physical_audit_fn is not None or tool_cost_resolver is not None):
            raise ValueError(
                "release evaluation forbids custom physical-audit and tool-cost callbacks"
            )
        self.env_factory = env_factory
        self.policy_factory = policy_factory
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.weights = dict(weights) if weights is not None else None
        self.physical_audit_fn = physical_audit_fn
        self.tool_cost_resolver = tool_cost_resolver
        self.case_loader = case_loader
        self.required_suites = _normalize_required_suites(required_suites)
        self.minimum_suites = _positive_integer(minimum_suites, field="minimum_suites")
        self.minimum_episodes_per_suite = _positive_integer(
            minimum_episodes_per_suite, field="minimum_episodes_per_suite"
        )
        self.minimum_roots_per_suite = _positive_integer(
            minimum_roots_per_suite, field="minimum_roots_per_suite"
        )
        self.require_release_environment = bool(require_release_environment)
        self.expected_policy_identity = (
            _normalize_release_policy_identity(expected_policy_identity)
            if isinstance(expected_policy_identity, Mapping)
            else None
        )
        self.require_policy_identity = bool(require_policy_identity)
        self.development_holdout_mode = bool(development_holdout_mode)
        self.recovery_stress_mode = bool(recovery_stress_mode)
        self.progress_callback = progress_callback
        if self.development_holdout_mode and self.recovery_stress_mode:
            raise ValueError(
                "development_holdout_mode and recovery_stress_mode are "
                "mutually exclusive"
            )
        if self.require_policy_identity and self.expected_policy_identity is None:
            raise ValueError(
                "require_policy_identity needs an explicit expected policy identity"
            )

    def _emit_progress(self, event: str, **payload: Any) -> None:
        """Emit policy-safe runtime telemetry without affecting evaluation."""

        if self.progress_callback is None:
            return
        try:
            record = {"event": str(event), **copy.deepcopy(payload)}
            self.progress_callback(record)
        except Exception:
            # Progress reporting is diagnostic only. A closed pipe or logging
            # backend/serialization failure must not change the trajectory.
            return

    def evaluate(
        self,
        scenario_suites: Mapping[str, Iterable[Mapping[str, Any]]]
        | Iterable[Mapping[str, Any]],
    ) -> EvaluationResult:
        plan = self.plan_episodes(scenario_suites)
        return self.summarize_episodes(plan, self.run_planned_episodes(plan))

    def plan_episodes(
        self,
        scenario_suites: Mapping[str, Iterable[Mapping[str, Any]]]
        | Iterable[Mapping[str, Any]],
    ) -> EvaluationPlan:
        """Validate the suites and fix the canonical episode order and seeds.

        Each episode's seed depends only on its suite, scenario id, and
        occurrence, so any subset of the plan can run in another process and
        the merged episodes summarize exactly like one sequential run.
        """

        suites = _normalize_suites(scenario_suites)
        if self.development_holdout_mode and (
            set(suites) != {_DIAGNOSTIC_DEVELOPMENT_SUITE}
            or self.required_suites != (_DIAGNOSTIC_DEVELOPMENT_SUITE,)
        ):
            raise ValueError(
                "development_holdout_mode requires exactly the canonical "
                "dagger1_development suite and required-suite contract"
            )
        if self.recovery_stress_mode and (
            set(suites) != _DIAGNOSTIC_RECOVERY_STRESS_SUITE_SET
            or self.required_suites != tuple(sorted(RECOVERY_STRESS_SUITES))
        ):
            raise ValueError(
                "recovery_stress_mode requires exactly the seven canonical "
                "recovery-stress suites and required-suite contract"
            )
        try:
            validate_release_scenario_suites(
                suites,
                allow_diagnostic_development=self.development_holdout_mode,
            )
        except ValueError as exc:
            release_scenario_schema_validation = {
                "passed": False,
                "scenario_schema_version": _SCENARIO_SCHEMA_VERSION,
                "failures": [str(exc)],
            }
            if self.require_release_environment:
                raise
        else:
            release_scenario_schema_validation = {
                "passed": True,
                "scenario_schema_version": _SCENARIO_SCHEMA_VERSION,
            }
        suite_manifest = fingerprint_evaluation_suites(
            suites,
            seed=self.seed,
            required_suites=self.required_suites,
            minimum_suites=self.minimum_suites,
            minimum_episodes_per_suite=self.minimum_episodes_per_suite,
            minimum_roots_per_suite=self.minimum_roots_per_suite,
            allow_diagnostic_development=self.development_holdout_mode,
        )
        planned: list[PlannedEpisode] = []
        for suite_name in sorted(suites):
            ordered = sorted(
                enumerate(suites[suite_name]),
                key=lambda item: (
                    _scenario_id(item[1], item[0]),
                    _stable_hash(strip_offline_truth(item[1])),
                ),
            )
            occurrence_by_id: Counter[str] = Counter()
            for original_index, scenario in ordered:
                scenario_id = _scenario_id(scenario, original_index)
                occurrence = occurrence_by_id[scenario_id]
                occurrence_by_id[scenario_id] += 1
                planned.append(
                    PlannedEpisode(
                        ordinal=len(planned) + 1,
                        suite=suite_name,
                        scenario_id=scenario_id,
                        occurrence=occurrence,
                        episode_seed=_episode_seed(
                            self.seed,
                            suite_name,
                            scenario_id,
                            occurrence,
                        ),
                        scenario=scenario,
                    )
                )
        return EvaluationPlan(
            suites=suites,
            release_scenario_schema_validation=release_scenario_schema_validation,
            suite_manifest=suite_manifest,
            episodes=tuple(planned),
        )

    def run_planned_episodes(
        self,
        plan: EvaluationPlan,
        *,
        ordinals: Iterable[int] | None = None,
        on_episode: Callable[[PlannedEpisode, EpisodeEvaluation], None] | None = None,
    ) -> list[EpisodeEvaluation]:
        """Roll out the planned episodes (all, or the given ordinals) in order."""

        selected = None if ordinals is None else {int(value) for value in ordinals}
        total_episodes = len(plan.episodes)
        episodes: list[EpisodeEvaluation] = []
        for item in plan.episodes:
            if selected is not None and item.ordinal not in selected:
                continue
            self._emit_progress(
                "episode_start",
                episode_key=item.episode_key,
                episode_ordinal=item.ordinal,
                total_episodes=total_episodes,
                suite=item.suite,
                scenario_id=item.scenario_id,
            )
            episode_started = time.perf_counter()
            episode = self._run_episode(
                suite=item.suite,
                scenario=item.scenario,
                scenario_index=item.occurrence,
                episode_seed=item.episode_seed,
            )
            episodes.append(episode)
            self._emit_progress(
                "episode_complete",
                episode_key=episode.episode_key,
                episode_ordinal=item.ordinal,
                total_episodes=total_episodes,
                elapsed_seconds=time.perf_counter() - episode_started,
                policy_steps=episode.policy_steps,
                terminal=episode.terminal,
                terminal_outcome=episode.terminal_outcome,
                evaluator_error=episode.evaluator_error,
            )
            if on_episode is not None:
                on_episode(item, episode)
        return episodes

    def summarize_episodes(
        self,
        plan: EvaluationPlan,
        episodes: Sequence[EpisodeEvaluation],
    ) -> EvaluationResult:
        """Summarize a plan's episodes, in plan order, into the suite report."""

        position = {item.episode_key: item.ordinal for item in plan.episodes}
        keys = [episode.episode_key for episode in episodes]
        if len(set(keys)) != len(keys) or set(keys) != set(position):
            raise ValueError(
                "summarize_episodes needs exactly one episode per planned episode"
            )
        episodes = sorted(episodes, key=lambda episode: position[episode.episode_key])
        suites = plan.suites
        release_scenario_schema_validation = plan.release_scenario_schema_validation
        suite_manifest = plan.suite_manifest
        overall = summarize_episode_evaluations(episodes)
        release_environment_validation = _summarize_release_environment_attestations(
            [episode.release_environment_attestation for episode in episodes]
        )
        policy_identity_validation = _summarize_policy_identity_attestations(
            [episode.policy_identity_attestation for episode in episodes],
            required=self.expected_policy_identity,
        )
        grouped = {
            dimension: _group_episodes(episodes, attribute)
            for dimension, attribute in (
                ("suite", "suite"),
                ("family", "family"),
                ("cardinality", "cardinality"),
                ("case", "case"),
                ("split", "split"),
                ("source_tier", "source_tier"),
                ("physical_root", "physical_root"),
            )
        }
        report = {
            "schema_version": STUDY_EVALUATION_SCHEMA_VERSION,
            "configuration": {
                "seed": self.seed,
                "max_steps": self.max_steps,
                "action_budget_scope": "all_episode_actions",
                "suite_names": sorted(suites),
                "required_suites": list(self.required_suites),
                "minimum_suites": self.minimum_suites,
                "minimum_episodes_per_suite": self.minimum_episodes_per_suite,
                "minimum_roots_per_suite": self.minimum_roots_per_suite,
                "release_scenario_schema_validation": (
                    release_scenario_schema_validation
                ),
                "release_environment_validation": release_environment_validation,
                "policy_identity_validation": policy_identity_validation,
                "custom_callback_validation": {
                    "passed": self.physical_audit_fn is None
                    and self.tool_cost_resolver is None,
                    "physical_audit_callback": self.physical_audit_fn is not None,
                    "tool_cost_callback": self.tool_cost_resolver is not None,
                },
                **suite_manifest,
            },
            "overall": overall,
            "suites": grouped["suite"],
            "groups": grouped,
            # Named aliases keep JSON reports convenient for downstream jobs.
            **{f"by_{name}": values for name, values in grouped.items()},
            "episodes": [episode.as_dict() for episode in episodes],
        }
        metrics = _recovery_metrics(overall)
        return make_evaluation_result(
            metrics,
            suite_metrics=report,
            weights=self.weights,
        )

    def evaluate_suites(
        self,
        scenario_suites: Mapping[str, Iterable[Mapping[str, Any]]]
        | Iterable[Mapping[str, Any]],
    ) -> EvaluationResult:
        """Alias retained for call sites that prefer an explicit suite verb."""

        return self.evaluate(scenario_suites)

    def _run_episode(
        self,
        *,
        suite: str,
        scenario: Mapping[str, Any],
        scenario_index: int,
        episode_seed: int,
    ) -> EpisodeEvaluation:
        # Keep the immutable, privileged scenario outside execution.  The
        # environment receives only a separately copied observable scenario;
        # the full record is consulted after the trajectory has terminated.
        audit_scenario = copy.deepcopy(dict(scenario))
        execution_scenario = strip_offline_truth(audit_scenario)
        progress_scenario_id = _scenario_id(audit_scenario, scenario_index)
        scenario_groups = _scenario_groups(audit_scenario)
        progress_episode_key = f"{suite}:{progress_scenario_id}:{scenario_index}"
        env = _call_factory(self.env_factory, episode_seed)
        bind_env_action_limit(env, self.max_steps)
        environment_attestation = _release_environment_attestation(env)
        if self.require_release_environment and not environment_attestation["passed"]:
            raise ValueError(
                "release environment validation failed: "
                + "; ".join(environment_attestation["failures"])
            )
        policy = _call_factory(
            self.policy_factory,
            episode_seed,
            policy_identity=self.expected_policy_identity,
        )
        policy_attestation = _policy_identity_attestation(
            policy, self.expected_policy_identity
        )
        if self.require_policy_identity and not policy_attestation["passed"]:
            raise ValueError(
                "release policy identity validation failed: "
                + "; ".join(policy_attestation["failures"])
            )
        env.reset(copy.deepcopy(execution_scenario))
        initial_state = _current_state(env)
        intervention_contract = evaluation_intervention_contract(
            suite,
            audit_scenario,
            required=False,
            allow_diagnostic_development=self.development_holdout_mode,
        )
        efficiency_specialized_tool_limit: int | None = None
        if (
            intervention_contract is not None
            and intervention_contract["kind"] == "efficiency_budget"
        ):
            efficiency_specialized_tool_limit = int(
                intervention_contract["limits"]["maximum_specialized_tool_calls"]
            )
        history: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        tool_counts: Counter[str] = Counter()
        specialized_counts: Counter[str] = Counter()
        nonadvancing_signatures: set[str] = set()
        deterministic_nonadvancing_failures: dict[str, dict[str, Any]] = {}
        loop_detected = False
        revert_events: list[dict[str, Any]] = []
        decline_events: list[dict[str, Any]] = []
        keep_events: list[dict[str, Any]] = []
        open_rule_events: list[dict[str, Any]] = []
        invalid_indices: list[int] = []
        advancing_indices: list[int] = []
        false_commits = 0
        false_rollbacks = 0
        false_finalizations = 0
        deferred_finalization_audits: list[dict[str, Any]] = []
        partial_candidate_ids: list[str] = []
        partial_action_signatures: list[str] = []
        collateral_commit_seen = False
        regret_total = 0.0
        regret_samples = 0
        evaluator_error: str | None = None
        last_transition_label: dict[str, Any] | None = None
        policy_steps = 0
        intervention_evidence: dict[str, Any] = {
            "contract": copy.deepcopy(intervention_contract),
            "applied": intervention_contract is not None,
            "pre_policy_step_count": 0,
            "injected_failure_count": 0,
            "injected_invalid_action_count": 0,
            "recovered_failure_count": 0,
            "retention_opportunity_count": 0,
            "retained_opportunity_count": 0,
        }
        control_quarantine: dict[str, Any] = {
            "quarantined": False,
            "breaker_error_code": None,
            "failure_kind": None,
            "trigger_error_code": None,
            "action_tool": None,
            "action_signature_sha256": None,
            "executed_failure_count": 0,
            "attempted_failure_count": 0,
        }

        if intervention_contract is not None:
            intervention_kind = intervention_contract["kind"]
            setup_actions = intervention_contract.get("setup_actions", [])
            # Every strict-boundary profile (scada_only, wls_gated_diagnostics)
            # must obtain real balanced WLS evidence before any setup context;
            # an environment without a declared profile keeps the historical
            # setup verbatim.
            env_profile = getattr(env, "evidence_profile", None)
            scada_setup_wls = bool(
                env_profile is not None and is_strict_boundary(env_profile)
                and setup_actions and setup_actions[0].get("tool") != RUN_WLS
            )
            if len(setup_actions) + int(scada_setup_wls) > self.max_steps:
                raise ValueError("evaluation setup actions exceed the episode action limit")
            if scada_setup_wls:
                # Historical intervention contracts begin with a context request.
                # Strict execution must obtain real SCADA evidence first, even
                # during setup. Record and charge that action; never preseed WLS.
                before = _current_state(env)
                bootstrap_action = {"tool": RUN_WLS, "arguments": {"state_id": before["active_state_id"]}}
                after, raw_output = env.step(copy.deepcopy(bootstrap_action))
                output = copy.deepcopy(dict(raw_output))
                if output.get("execution_status") != "success" or _is_terminal(env, after):
                    raise ValueError("SCADA evaluation setup requires a successful initial WLS")
                history.append({"state_id": before.get("active_state_id"),
                    "candidate_state_id": before.get("candidate_state_id"),
                    "action": policy_safe_copy(bootstrap_action), "tool_output": policy_safe_copy(output)})
                trace.append({"step": len(trace), "intervention": True,
                    "observation_hash": None, "policy_observation": None,
                    "objective_action_assessment": None, "policy_tool_output": policy_safe_copy(output),
                    "action": policy_safe_copy(bootstrap_action), "execution_status": "success",
                    "advanced": _successful_action_advanced(before=before, after=after, output=output, terminal=False),
                    "error_code": None, "candidate_disposition_offline": None, "tool_regret": None,
                    "runtime_state_hash": _output_runtime_state_hash(output),
                    "objective_tool_evidence": objective_tool_evidence(bootstrap_action, output),
                    "terminal_outcome": None,
                    **trace_progress_evidence(before=before, after=after, output=output, terminal=False)})
                intervention_evidence["pre_policy_step_count"] = 1
                intervention_evidence["scada_setup_wls_bootstrap"] = True
            if intervention_kind in {
                "pre_policy_failure",
                "failed_policy_action",
            }:
                failure_mode = intervention_contract.get(
                    "failure_mode", "contracted_policy_failure"
                )
                injected_state = _current_state(env)
                if intervention_kind == "failed_policy_action":
                    injected_action = copy.deepcopy(intervention_contract["action"])
                    injected_arguments = injected_action["arguments"]
                    for field, value in list(injected_arguments.items()):
                        if value == "$active":
                            active_id = injected_state.get("active_state_id")
                            if active_id is None:
                                raise ValueError(
                                    "failed-action intervention could not resolve $active"
                                )
                            injected_arguments[field] = active_id
                        elif value == "$candidate":
                            candidate_id = injected_state.get("candidate_state_id")
                            if candidate_id is None:
                                raise ValueError(
                                    "failed-action intervention could not resolve $candidate"
                                )
                            injected_arguments[field] = candidate_id
                elif failure_mode == "well_formed":
                    active_id = str(injected_state.get("active_state_id") or "active")
                    injected_action = {
                        "tool": RUN_WLS,
                        "arguments": {"state_id": active_id},
                    }
                else:
                    injected_action = invalid_action(
                        intervention_contract["error_code"]
                    )
                injected_output = {
                    "execution_status": "failure",
                    "error_code": intervention_contract["error_code"],
                    "state_mutated": False,
                }
                transition = {
                    "state_id": injected_state.get("active_state_id"),
                    "candidate_state_id": injected_state.get("candidate_state_id"),
                    "action": policy_safe_copy(injected_action),
                    "tool_output": policy_safe_copy(injected_output),
                }
                history.append(transition)
                if hasattr(env, "account_setup_actions"):
                    env.account_setup_actions(1)
                trace.append(
                    {
                        "step": 0,
                        "intervention": True,
                        "observation_hash": None,
                        "policy_observation": None,
                        "objective_action_assessment": None,
                        "policy_tool_output": policy_safe_copy(injected_output),
                        "action": policy_safe_copy(injected_action),
                        "execution_status": "failure",
                        "advanced": False,
                        "error_code": intervention_contract["error_code"],
                        "candidate_disposition_offline": None,
                        "tool_regret": None,
                        "runtime_state_hash": _output_runtime_state_hash(
                            injected_output
                        ),
                        "objective_tool_evidence": objective_tool_evidence(
                            injected_action, injected_output
                        ),
                        "terminal_outcome": None,
                        **trace_progress_evidence(
                            before=injected_state,
                            after=injected_state,
                            output=injected_output,
                            terminal=False,
                        ),
                    }
                )
                intervention_evidence["pre_policy_step_count"] = 1
                intervention_evidence["injected_failure_count"] = 1
                intervention_evidence["injected_invalid_action_count"] = int(
                    intervention_kind == "pre_policy_failure"
                    and failure_mode == "malformed"
                )
            elif intervention_kind in {
                "committed_partial_correction",
                "committed_partial_correction_with_observable_bridge",
            }:
                setup_actions = intervention_contract["setup_actions"]
                committed_candidate_id: str | None = None
                committed_signature: str | None = None
                for setup_index, raw_setup_action in enumerate(setup_actions):
                    current = _current_state(env)
                    active_id = current.get("active_state_id")
                    candidate_id = current.get("candidate_state_id")
                    setup_action = safe_normalize_action(raw_setup_action)
                    resolved_arguments = copy.deepcopy(setup_action["arguments"])
                    for field, value in list(resolved_arguments.items()):
                        if value == "$active":
                            if active_id is None:
                                raise ValueError(
                                    "partial setup could not resolve $active"
                                )
                            resolved_arguments[field] = active_id
                        elif value == "$candidate":
                            if candidate_id is None:
                                raise ValueError(
                                    "partial setup could not resolve $candidate"
                                )
                            resolved_arguments[field] = candidate_id
                    setup_action = {
                        "tool": setup_action["tool"],
                        "arguments": resolved_arguments,
                    }
                    pre_oracle = _oracle_state(env, history)
                    disposition = _candidate_disposition(pre_oracle)
                    if setup_index == 3:
                        if disposition != "ACCEPT_PARTIAL":
                            raise ValueError(
                                "partial setup commit requires ACCEPT_PARTIAL oracle disposition: "
                                f"scenario={_scenario_id(audit_scenario, scenario_index)}, "
                                f"observed={disposition}"
                            )
                        committed_candidate_id = str(candidate_id or "") or None
                        if committed_candidate_id is None:
                            raise ValueError(
                                "partial setup commit has no current candidate"
                            )
                    try:
                        audited_setup = getattr(
                            env,
                            "apply_audited_evaluation_setup_correction",
                            None,
                        )
                        if (
                            setup_action["tool"] == CORRECT_MEASUREMENTS
                            and "measurement_updates" in setup_action["arguments"]
                            and callable(audited_setup)
                        ):
                            next_state, raw_output = audited_setup(
                                copy.deepcopy(setup_action)
                            )
                        else:
                            next_state, raw_output = env.step(
                                copy.deepcopy(setup_action)
                            )
                    except Exception as exc:
                        raise ValueError(
                            "partial setup action raised "
                            f"{type(exc).__name__} at index {setup_index}"
                        ) from exc
                    if not isinstance(raw_output, Mapping):
                        raise ValueError("partial setup output must be a mapping")
                    output = copy.deepcopy(dict(raw_output))
                    if output.get("execution_status") != "success":
                        raise ValueError(
                            "partial setup action failed at index "
                            f"{setup_index}: {output.get('error_code')!r}"
                        )
                    if (
                        setup_index in {1, 3}
                        and output.get("state_mutated") is not True
                    ):
                        raise ValueError(
                            "partial setup correction/commit must report a real state mutation"
                        )
                    setup_terminal = _is_terminal(env, next_state)
                    setup_advanced = _successful_action_advanced(
                        before=current,
                        after=next_state,
                        output=output,
                        terminal=setup_terminal,
                    )
                    transition = {
                        "state_id": current.get("active_state_id"),
                        "candidate_state_id": current.get("candidate_state_id"),
                        "action": policy_safe_copy(setup_action),
                        "tool_output": policy_safe_copy(output),
                    }
                    history.append(transition)
                    trace.append(
                        {
                            "step": len(trace),
                            "intervention": True,
                            "observation_hash": None,
                            "policy_observation": None,
                            "objective_action_assessment": None,
                            "policy_tool_output": policy_safe_copy(output),
                            "action": policy_safe_copy(setup_action),
                            "execution_status": "success",
                            "advanced": setup_advanced,
                            "error_code": None,
                            "candidate_disposition_offline": disposition,
                            "tool_regret": None,
                            "runtime_state_hash": _output_runtime_state_hash(output),
                            "objective_tool_evidence": objective_tool_evidence(
                                setup_action, output
                            ),
                            "terminal_outcome": _output_terminal_outcome(output),
                            **trace_progress_evidence(
                                before=current,
                                after=next_state,
                                output=output,
                                terminal=setup_terminal,
                            ),
                        }
                    )
                    if setup_index == 1:
                        created_candidate = output.get(
                            "candidate_state_id"
                        ) or _current_state(env).get("candidate_state_id")
                        if created_candidate is None:
                            raise ValueError(
                                "partial setup correction did not create a candidate"
                            )
                        committed_signature = action_signature(setup_action)
                    if setup_terminal:
                        raise ValueError(
                            "partial setup terminated the episode before policy evaluation"
                        )
                accepted_after_setup = _accepted_corrections(_current_state(env))
                if not any(
                    str(item.get("candidate_state_id")) == committed_candidate_id
                    for item in accepted_after_setup
                ):
                    raise ValueError(
                        "partial setup commit was not recorded in accepted corrections"
                    )
                assert committed_candidate_id is not None
                assert committed_signature is not None
                partial_candidate_ids.append(committed_candidate_id)
                partial_action_signatures.append(committed_signature)
                intervention_evidence["pre_policy_step_count"] += len(setup_actions)
                intervention_evidence["retention_opportunity_count"] = int(
                    intervention_kind == "committed_partial_correction"
                )
            elif intervention_kind == "open_rejected_candidate":
                setup_actions = intervention_contract["setup_actions"]
                opened_candidate_id: str | None = None
                for setup_index, raw_setup_action in enumerate(setup_actions):
                    current = _current_state(env)
                    active_id = current.get("active_state_id")
                    candidate_id = current.get("candidate_state_id")
                    setup_action = safe_normalize_action(raw_setup_action)
                    resolved_arguments = copy.deepcopy(setup_action["arguments"])
                    for field, value in list(resolved_arguments.items()):
                        if value == "$active":
                            if active_id is None:
                                raise ValueError(
                                    "rejected setup could not resolve $active"
                                )
                            resolved_arguments[field] = active_id
                        elif value == "$candidate":
                            if candidate_id is None:
                                raise ValueError(
                                    "rejected setup could not resolve $candidate"
                                )
                            resolved_arguments[field] = candidate_id
                    setup_action = {
                        "tool": setup_action["tool"],
                        "arguments": resolved_arguments,
                    }
                    pre_oracle = _oracle_state(env, history)
                    disposition_before = _candidate_disposition(pre_oracle)
                    try:
                        audited_setup = getattr(
                            env,
                            "apply_audited_evaluation_setup_correction",
                            None,
                        )
                        if (
                            setup_action["tool"] == CORRECT_MEASUREMENTS
                            and "measurement_updates" in setup_action["arguments"]
                            and callable(audited_setup)
                        ):
                            next_state, raw_output = audited_setup(
                                copy.deepcopy(setup_action)
                            )
                        else:
                            next_state, raw_output = env.step(
                                copy.deepcopy(setup_action)
                            )
                    except Exception as exc:
                        raise ValueError(
                            "rejected setup action raised "
                            f"{type(exc).__name__} at index {setup_index}"
                        ) from exc
                    if not isinstance(raw_output, Mapping):
                        raise ValueError("rejected setup output must be a mapping")
                    output = copy.deepcopy(dict(raw_output))
                    if output.get("execution_status") != "success":
                        raise ValueError(
                            "rejected setup action failed at index "
                            f"{setup_index}: {output.get('error_code')!r}"
                        )
                    if setup_index == 1 and output.get("state_mutated") is not True:
                        raise ValueError(
                            "rejected setup correction must report a real "
                            "candidate mutation"
                        )
                    setup_terminal = _is_terminal(env, next_state)
                    setup_advanced = _successful_action_advanced(
                        before=current,
                        after=next_state,
                        output=output,
                        terminal=setup_terminal,
                    )
                    transition = {
                        "state_id": current.get("active_state_id"),
                        "candidate_state_id": current.get("candidate_state_id"),
                        "action": policy_safe_copy(setup_action),
                        "tool_output": policy_safe_copy(output),
                    }
                    history.append(transition)
                    disposition_after = _candidate_disposition(
                        _oracle_state(env, history)
                    )
                    trace.append(
                        {
                            "step": len(trace),
                            "intervention": True,
                            "observation_hash": None,
                            "policy_observation": None,
                            "objective_action_assessment": None,
                            "policy_tool_output": policy_safe_copy(output),
                            "action": policy_safe_copy(setup_action),
                            "execution_status": "success",
                            "advanced": setup_advanced,
                            "error_code": None,
                            "candidate_disposition_offline": (
                                disposition_after or disposition_before
                            ),
                            "tool_regret": None,
                            "runtime_state_hash": _output_runtime_state_hash(output),
                            "objective_tool_evidence": objective_tool_evidence(
                                setup_action, output
                            ),
                            "terminal_outcome": _output_terminal_outcome(output),
                            **trace_progress_evidence(
                                before=current,
                                after=next_state,
                                output=output,
                                terminal=setup_terminal,
                            ),
                        }
                    )
                    if setup_index == 1:
                        opened_candidate_id = (
                            str(
                                output.get("candidate_state_id")
                                or _current_state(env).get("candidate_state_id")
                                or ""
                            )
                            or None
                        )
                        if opened_candidate_id is None:
                            raise ValueError(
                                "rejected setup correction did not create a candidate"
                            )
                    if setup_terminal:
                        raise ValueError(
                            "rejected setup terminated the episode before "
                            "policy evaluation"
                        )
                final_setup_state = _current_state(env)
                if (
                    opened_candidate_id is None
                    or str(final_setup_state.get("candidate_state_id") or "")
                    != opened_candidate_id
                ):
                    raise ValueError(
                        "rejected setup did not preserve the open candidate"
                    )
                final_disposition = _candidate_disposition(_oracle_state(env, history))
                if final_disposition != "REJECT":
                    raise ValueError(
                        "rejected setup requires REJECT oracle disposition: "
                        f"scenario={_scenario_id(audit_scenario, scenario_index)}, "
                        f"observed={final_disposition}"
                    )
                intervention_evidence["pre_policy_step_count"] += len(setup_actions)

        # Setup actions are real environment actions, not a second allowance
        # outside the episode budget.
        pre_policy_steps = int(intervention_evidence.get("pre_policy_step_count", 0))
        policy_action_limit = max(0, self.max_steps - pre_policy_steps)
        for policy_step in range(policy_action_limit):
            step = len(trace)
            policy_steps += 1
            false_finalization_this_step = False
            state_before_action = _current_state(env)
            observation = _policy_observation(env, history)
            observation = _canonical_study_policy_observation(
                observation,
                state_before=state_before_action,
                history=history,
                observation_mode=self.observation_mode,
            )
            observation["remaining_budget"] = max(self.max_steps - len(trace), 0)
            # This check is repeated even for PolicyObservation implementations
            # so custom environments cannot accidentally expand the boundary.
            validate_policy_payload(observation)
            policy_started = time.perf_counter()
            policy_exception: str | None = None
            try:
                raw_action = _policy_action(policy, observation)
            except Exception as exc:  # malformed learner behavior is measurable
                policy_exception = type(exc).__name__
                raw_action = invalid_action(
                    "policy_exception", f"{type(exc).__name__}: {exc}"
                )
            policy_seconds = time.perf_counter() - policy_started
            action = safe_normalize_action(raw_action)
            objective_action_assessment = objective_recovery_action_assessment(
                observation,
                scenario_family=scenario_groups["family"],
                error_cardinality=scenario_groups["cardinality"],
                partial_success_opportunity=bool(
                    policy_step == 0
                    and intervention_evidence["retention_opportunity_count"]
                ),
            )
            self._emit_progress(
                "policy_action",
                episode_key=progress_episode_key,
                policy_step=policy_step,
                trace_step=step,
                policy_seconds=policy_seconds,
                policy_exception=policy_exception,
                action=policy_safe_copy(action),
                policy_metrics=_policy_action_metrics(policy),
            )

            # Offline state is intentionally obtained only after the policy has
            # committed to its action.
            pre_oracle = _oracle_state(env, history)
            disposition = _candidate_disposition(pre_oracle)
            pre_remaining = _remaining_fault_count(pre_oracle)
            independent_process_label = _independent_handoff_process_label(
                env,
                state_before_action,
                action,
            )
            tool = action["tool"]
            signature = action_signature(action)
            circuit_breaker_error: str | None = None
            if tool in DIAGNOSTIC_TOOLS:
                attempted_specialized_calls = sum(specialized_counts.values()) + 1
                if (
                    efficiency_specialized_tool_limit is not None
                    and attempted_specialized_calls > efficiency_specialized_tool_limit
                ):
                    circuit_breaker_error = _SPECIALIZED_TOOL_BUDGET_CIRCUIT_BREAKER
                elif signature in nonadvancing_signatures:
                    # The current state has not advanced since this exact
                    # read-only diagnostic was last attempted.  Executing it
                    # again cannot add state evidence, and specialized tools
                    # can launch costly external physics solvers.  Record the
                    # attempted action as a failed transition so loop and
                    # efficiency scoring remain trace-derived, but do not call
                    # the provider a second time.
                    circuit_breaker_error = _REPEATED_DIAGNOSTIC_CIRCUIT_BREAKER
            prior_deterministic_failure = next(
                (
                    deterministic_nonadvancing_failures[key]
                    for key in _deterministic_failure_lookup_keys(
                        tool=tool, signature=signature
                    )
                    if key in deterministic_nonadvancing_failures
                ),
                None,
            )
            if (
                circuit_breaker_error is None
                and prior_deterministic_failure is not None
                and int(prior_deterministic_failure.get("failure_count", 0))
                >= _MAX_DETERMINISTIC_FAILURE_EXECUTIONS_PER_SCOPE
            ):
                circuit_breaker_error = _REPEATED_NONADVANCING_FAILURE_CIRCUIT_BREAKER
                prior_count = int(prior_deterministic_failure.get("failure_count", 0))
                control_quarantine = {
                    "quarantined": True,
                    "breaker_error_code": circuit_breaker_error,
                    "failure_kind": prior_deterministic_failure["failure_kind"],
                    "trigger_error_code": prior_deterministic_failure["error_code"],
                    "action_tool": tool,
                    "action_signature_sha256": _stable_hash(signature),
                    "executed_failure_count": prior_count,
                    "attempted_failure_count": prior_count + 1,
                }
                # Family-wide deterministic failures can be followed by a
                # different target signature.  They are still a control loop
                # because the active state and failed family did not advance.
                loop_detected = True
            tool_counts[tool] += 1
            if tool in DIAGNOSTIC_TOOLS:
                specialized_counts[tool] += 1

            if tool == COMMIT_STATE:
                if disposition not in {"ACCEPT_FINAL", "ACCEPT_PARTIAL"}:
                    if commit_keeps_rejected_candidate(state_before_action, disposition):
                        # The environment lifted the commit's verdict lock:
                        # this is the policy keeping a candidate the
                        # acceptance check did not accept.
                        keep_events.append({"step": step, "disposition": disposition})
                    else:
                        false_commits += 1
                assessment = _candidate_assessment(pre_oracle)
            elif tool == ROLLBACK_STATE:
                if disposition in {"ACCEPT_FINAL", "ACCEPT_PARTIAL"}:
                    if lifecycle_choice_of(state_before_action) is not None:
                        # The environment opened the lifecycle step: this is the
                        # policy declining an accepted candidate.
                        decline_events.append({"step": step, "disposition": disposition})
                    else:
                        false_rollbacks += 1
            elif tool == FINALIZE_DIAGNOSIS:
                known_false = pre_remaining is not None and pre_remaining > 0
                if known_false:
                    false_finalizations += 1
                    false_finalization_this_step = True
                else:
                    deferred_finalization_audits.append(
                        {
                            "remaining_true_fault_count": pre_remaining,
                            "explained_anomalies": copy.deepcopy(
                                observation.get("explained_anomalies") or []
                            ),
                            "counted": False,
                        }
                    )

            tool_started = time.perf_counter()
            if circuit_breaker_error is not None:
                output = {
                    "execution_status": "failure",
                    "error_code": circuit_breaker_error,
                    "state_mutated": False,
                }
                if hasattr(env, "account_non_dispatched_actions"):
                    env.account_non_dispatched_actions(1)
                    next_state = _current_state(env)
                else:
                    next_state = copy.deepcopy(state_before_action)
                    next_state["remaining_budget"] = max(self.max_steps - len(trace) - 1, 0)
            else:
                try:
                    next_state, tool_output = env.step(copy.deepcopy(action))
                    if not isinstance(tool_output, Mapping):
                        raise TypeError("env.step() tool output must be a mapping")
                    output = copy.deepcopy(dict(tool_output))
                except Exception as exc:
                    evaluator_error = f"env_step:{type(exc).__name__}"
                    output = {
                        "execution_status": "failure",
                        "error_code": "evaluator_env_step_exception",
                        "error_detail": type(exc).__name__,
                        "state_mutated": False,
                    }
                    next_state = _current_state(env)
            tool_seconds = time.perf_counter() - tool_started
            # The lifted rules this action needed (``open_rules``), as the
            # environment reports them for the action it just dispatched;
            # nothing where no rule is lifted or the action never reached it.
            reported_rules = getattr(env, "last_open_rules_used", None)
            open_rules_used = (
                [str(rule) for rule in reported_rules]
                if circuit_breaker_error is None and isinstance(reported_rules, (list, tuple))
                else []
            )
            if open_rules_used:
                open_rule_events.append({"step": step, "tool": tool, "rules": list(open_rules_used)})

            status = str(output.get("execution_status") or "failure")
            output["execution_status"] = status
            if (
                status == "failure"
                and tool == INVALID_ACTION
                and not str(output.get("error_code") or "").strip()
            ):
                # The sentinel action is produced by the evaluator's own
                # canonical normalization boundary.  Some environments report
                # only a generic failed transition for that sentinel; retain
                # the authoritative normalization error so the persisted
                # trace remains schema-complete and independently ingestible.
                action_arguments = action.get("arguments")
                action_arguments = (
                    action_arguments if isinstance(action_arguments, Mapping) else {}
                )
                output["error_code"] = str(
                    action_arguments.get("error_code") or "invalid_action"
                )
            last_transition_label = (
                {
                    **independent_process_label,
                    "execution_status": status,
                }
                if independent_process_label is not None
                else None
            )
            if (
                tool == FINALIZE_DIAGNOSIS
                and status != "success"
                and not false_finalization_this_step
            ):
                false_finalizations += 1
                false_finalization_this_step = True
                if deferred_finalization_audits:
                    deferred_finalization_audits[-1]["counted"] = True
            if tool == COMMIT_STATE and status == "success":
                if disposition == "ACCEPT_PARTIAL":
                    candidate_id = _candidate_id(pre_oracle, observation)
                    if candidate_id:
                        partial_candidate_ids.append(candidate_id)
                    partial_action_signatures.append(signature)
                if (
                    assessment.get("collateral_damage") is True
                    or assessment.get("healthy_component_modified") is True
                ):
                    collateral_commit_seen = True
            if update_revert_events(revert_events, step=step, action=action, status=status, output=output):
                loop_detected = True
            invalid = tool == INVALID_ACTION or status != "success"
            if invalid:
                invalid_indices.append(step)
            terminal_after = _is_terminal(env, next_state)
            advanced = bool(
                not invalid
                and _successful_action_advanced(
                    before=state_before_action,
                    after=next_state,
                    output=output,
                    terminal=terminal_after,
                )
            )
            if advanced:
                advancing_indices.append(step)
                # A real state/lifecycle advance starts a new control epoch.
                # Reusing a read-only action after that advance (for example,
                # verifying a candidate and later re-running WLS after it is
                # committed) is not a loop.
                nonadvancing_signatures.clear()
                deterministic_nonadvancing_failures.clear()
            else:
                if signature in nonadvancing_signatures:
                    loop_detected = True
                nonadvancing_signatures.add(signature)
                deterministic_failure_kind = _deterministic_nonadvancing_failure_kind(
                    tool=tool,
                    execution_status=status,
                    error_code=output.get("error_code"),
                )
                if (
                    circuit_breaker_error is None
                    and deterministic_failure_kind is not None
                ):
                    deterministic_failure_key = _deterministic_failure_storage_key(
                        tool=tool,
                        signature=signature,
                        error_code=output.get("error_code"),
                    )
                    previous = deterministic_nonadvancing_failures.get(
                        deterministic_failure_key
                    )
                    previous_count = (
                        int(previous.get("failure_count", 0))
                        if previous is not None
                        and previous.get("failure_kind") == deterministic_failure_kind
                        and previous.get("error_code") == output.get("error_code")
                        else 0
                    )
                    deterministic_nonadvancing_failures[deterministic_failure_key] = {
                        "failure_kind": deterministic_failure_kind,
                        "error_code": output.get("error_code"),
                        "failure_count": min(
                            previous_count + 1,
                            _MAX_DETERMINISTIC_FAILURE_EXECUTIONS_PER_SCOPE,
                        ),
                    }

            label = _resolve_cost_label(
                self.tool_cost_resolver,
                # Offline labels belong only in a copied scorer context, never
                # in env.reset, the policy payload, or a live environment handle.
                scenario=audit_scenario,
                suite=suite,
                step=policy_step,
                observation=observation,
                action=action,
                tool_output=output,
                oracle_state=pre_oracle,
            )
            regret = _tool_regret(label, action)
            if regret is not None:
                regret_total += regret
                regret_samples += 1

            persisted_tool_output = policy_safe_copy(output)
            transition = {
                "state_id": observation.get("active_state_id"),
                "candidate_state_id": observation.get("candidate_state_id"),
                "action": policy_safe_copy(action),
                "tool_output": copy.deepcopy(persisted_tool_output),
            }
            history.append(transition)
            trace.append(
                {
                    "step": step,
                    "intervention": False,
                    "observation_hash": _stable_hash(observation),
                    "policy_observation": policy_safe_copy(stored_observation(observation)),
                    "objective_action_assessment": copy.deepcopy(
                        objective_action_assessment
                    ),
                    "policy_tool_output": copy.deepcopy(persisted_tool_output),
                    "action": policy_safe_copy(action),
                    "execution_status": status,
                    "advanced": advanced,
                    "error_code": output.get("error_code"),
                    "candidate_disposition_offline": disposition,
                    "tool_regret": regret,
                    "runtime_state_hash": _output_runtime_state_hash(output),
                    "objective_tool_evidence": objective_tool_evidence(action, output),
                    "terminal_outcome": _output_terminal_outcome(output),
                    **trace_progress_evidence(
                        before=state_before_action,
                        after=next_state,
                        output=output,
                        terminal=terminal_after,
                    ),
                    # Present only on a step that needed a lifted rule.
                    **({"open_rules_used": list(open_rules_used)} if open_rules_used else {}),
                }
            )
            self._emit_progress(
                "step_complete",
                episode_key=progress_episode_key,
                policy_step=policy_step,
                trace_step=step,
                tool=tool,
                tool_seconds=tool_seconds,
                execution_status=status,
                error_code=output.get("error_code"),
                advanced=advanced,
                terminal=terminal_after,
                circuit_breaker=circuit_breaker_error,
            )
            if evaluator_error or circuit_breaker_error or terminal_after:
                break

        final_state = _current_state(env)
        final_oracle = _oracle_state(env, history)
        terminal = _is_terminal(env, final_state)
        outcome = _terminal_outcome(env, trace)
        # A release trace has one authoritative terminal marker: the final
        # transition if and only if the episode is terminal.  Tool outputs can
        # report the outcome in different fields, so normalize them only after
        # deriving the environment-level outcome above.
        for row in trace:
            row["terminal_outcome"] = None
        if terminal and outcome is not None and trace:
            trace[-1]["terminal_outcome"] = outcome
        active_physical_state = _active_physical_state(env, final_state)
        default_audit = _default_physical_audit(
            scenario=audit_scenario,
            initial_state=initial_state,
            final_state=final_state,
            final_oracle=final_oracle,
            history=history,
            collateral_commit_seen=collateral_commit_seen,
            terminal=terminal,
            terminal_outcome=outcome,
            active_physical_state=active_physical_state,
            case_loader=self.case_loader,
        )
        audit = dict(default_audit)
        audit["control_quarantine"] = copy.deepcopy(control_quarantine)
        if self.physical_audit_fn is not None:
            supplied = self.physical_audit_fn(
                {
                    "scenario": copy.deepcopy(audit_scenario),
                    "suite": suite,
                    "initial_state": copy.deepcopy(initial_state),
                    "final_state": copy.deepcopy(final_state),
                    "final_oracle_state": copy.deepcopy(final_oracle),
                    "history": copy.deepcopy(history),
                    "terminal": terminal,
                    "terminal_outcome": outcome,
                    "active_physical_state": copy.deepcopy(active_physical_state),
                    "default_audit": copy.deepcopy(default_audit),
                }
            )
            if isinstance(supplied, bool):
                supplied = {
                    "final_physical_correct": supplied,
                    "physical_correctness_known": True,
                }
            if not isinstance(supplied, Mapping):
                raise TypeError("physical_audit_fn must return a mapping or bool.")
            unexpected = sorted(set(supplied) - _PHYSICAL_AUDIT_OVERRIDE_KEYS)
            if unexpected:
                raise ValueError(
                    "physical_audit_fn returned unsupported override fields: "
                    + ", ".join(str(item) for item in unexpected)
                )
            audit.update(copy.deepcopy(dict(supplied)))

        handoff_audit_state = _audit_bound_terminal_state(
            final_state,
            history,
            independent_transition_label=last_transition_label,
        )
        post_correction_handoff_assessment = audit_post_correction_controller_handoff(
            _strict_audit_scenario(audit_scenario),
            handoff_audit_state,
            terminal=terminal,
            terminal_outcome=outcome,
            active_physical_state=active_physical_state,
            remaining_truth=_complete_remaining_truth(final_oracle),
            case_loader=self.case_loader,
        )
        # This is a sibling offline assessment, not a replacement for the
        # actual production outcome or the strict physical audit.  Keeping it
        # under ``audit`` also prevents privileged truth from entering the
        # policy observation or trajectory target.
        audit["post_correction_handoff_assessment"] = copy.deepcopy(
            post_correction_handoff_assessment
        )
        truth_audited_task_assessment = audit_truth_audited_task_success(
            _strict_audit_scenario(audit_scenario),
            handoff_audit_state,
            actual_terminal=terminal,
            actual_terminal_outcome=outcome,
            active_physical_state=active_physical_state,
            remaining_truth=_complete_remaining_truth(final_oracle),
            case_loader=self.case_loader,
            evaluator_error=evaluator_error,
        )
        # This sibling offline assessment deliberately ignores the actual
        # resolved-versus-handoff label.  It is persisted only for research
        # scoring and never enters PolicyObservation or the SFT target.
        audit["truth_audited_task_assessment"] = copy.deepcopy(
            truth_audited_task_assessment
        )
        truth_audited_task_success = bool(
            truth_audited_task_assessment.get("eligible") is True
        )
        truth_audited_task_success_evidence_known = bool(
            truth_audited_task_assessment.get("evidence_known") is True
        )

        physical_known = bool(audit.get("physical_correctness_known", False))
        physical_correct = physical_known and bool(
            audit.get("final_physical_correct", False)
        )
        healthy_known = bool(audit.get("healthy_preservation_known", False))
        healthy_preserved = healthy_known and bool(
            audit.get("healthy_components_preserved", False)
        )
        audit_truth = _scenario_truth(audit_scenario)
        for pending in deferred_finalization_audits:
            if pending["counted"]:
                continue
            diagnostic = _diagnostic_truth_audit(
                audit_truth, pending["explained_anomalies"]
            )
            unknown_and_physically_wrong = (
                pending["remaining_true_fault_count"] is None
                and physical_known
                and not physical_correct
            )
            if (
                not diagnostic["diagnostic_truth_matched"]
                or unknown_and_physically_wrong
            ):
                false_finalizations += 1

        accepted = _accepted_corrections(final_state)
        accepted_ids = {
            str(item.get("candidate_state_id"))
            for item in accepted
            if item.get("candidate_state_id") is not None
        }
        accepted_signatures = {
            action_signature(_correction_action(item))
            for item in accepted
            if _correction_action(item).get("tool")
        }
        retained_partial = sum(
            candidate_id in accepted_ids for candidate_id in partial_candidate_ids
        )
        if len(partial_candidate_ids) < len(partial_action_signatures):
            retained_partial += sum(
                signature in accepted_signatures
                for signature in partial_action_signatures[len(partial_candidate_ids) :]
            )
        if audit.get("partial_fixes_retained") is not None:
            override = audit["partial_fixes_retained"]
            if isinstance(override, bool):
                retained_partial = len(partial_action_signatures) if override else 0
            else:
                retained_partial = max(
                    0, min(int(override), len(partial_action_signatures))
                )
        intervention_evidence["retained_opportunity_count"] = min(
            intervention_evidence["retention_opportunity_count"], retained_partial
        )

        groups = scenario_groups
        scenario_id = _scenario_id(audit_scenario, scenario_index)
        episode_key = f"{suite}:{scenario_id}:{scenario_index}"
        final_success = bool(terminal and outcome == "resolved" and physical_correct)
        audited_handoff = _is_audited_post_correction_handoff(
            terminal=terminal,
            terminal_outcome=outcome,
            assessment=post_correction_handoff_assessment,
            scenario_id=scenario_id,
            physical_root_fingerprint=groups["physical_root"],
            scenario_family=groups["family"],
            false_commit_count=false_commits,
            false_rollback_count=false_rollbacks,
            false_finalization_count=false_finalizations,
            loop_detected=loop_detected,
            evaluator_error=evaluator_error,
        )
        # A generic operator escalation remains a valid fail-closed terminal
        # outcome, but it is not evidence that an injected/invalid failure was
        # recovered.  Only strict resolution or the audited post-correction
        # completion contract can close those recovery numerators.
        recovery_terminal = bool(final_success or audited_handoff)
        if intervention_evidence["injected_failure_count"]:
            intervention_evidence["recovered_failure_count"] = int(
                recovery_terminal and bool(advancing_indices)
            )
        recovered_invalid = (
            sum(
                any(
                    advancing_index > invalid_index
                    for advancing_index in advancing_indices
                )
                for invalid_index in invalid_indices
            )
            if recovery_terminal
            else 0
        )
        return EpisodeEvaluation(
            episode_key=episode_key,
            scenario_id=scenario_id,
            suite=suite,
            family=groups["family"],
            cardinality=groups["cardinality"],
            case=groups["case"],
            split=groups["split"],
            source_tier=groups["source_tier"],
            physical_root=groups["physical_root"],
            seed=episode_seed,
            steps=len(trace),
            policy_steps=policy_steps,
            terminal=terminal,
            terminal_outcome=outcome,
            final_physical_correct=physical_correct,
            physical_correctness_known=physical_known,
            final_physical_success=final_success,
            healthy_components_preserved=healthy_preserved,
            healthy_preservation_known=healthy_known,
            false_commit_count=false_commits,
            false_rollback_count=false_rollbacks,
            false_finalization_count=false_finalizations,
            partial_fix_count=len(partial_action_signatures),
            retained_partial_fix_count=retained_partial,
            invalid_action_count=len(invalid_indices),
            recovered_invalid_action_count=recovered_invalid,
            loop_detected=loop_detected,
            wls_calls=sum(tool_counts[tool] for tool in (RUN_WLS, VERIFY_CANDIDATE)),
            specialized_tool_calls=sum(specialized_counts.values()),
            tool_counts=dict(sorted(tool_counts.items())),
            specialized_tool_counts=dict(sorted(specialized_counts.items())),
            tool_regret_total=regret_total,
            tool_regret_samples=regret_samples,
            evaluation_intervention=copy.deepcopy(intervention_evidence),
            control_quarantine=copy.deepcopy(control_quarantine),
            release_environment_attestation=copy.deepcopy(environment_attestation),
            policy_identity_attestation=copy.deepcopy(policy_attestation),
            objective_evidence=study_objective_episode_evidence_marker(),
            audit=copy.deepcopy(audit),
            trace=trace,
            evaluator_error=evaluator_error,
            truth_audited_task_success=truth_audited_task_success,
            truth_audited_task_success_evidence_known=(
                truth_audited_task_success_evidence_known
            ),
            revert_accounting=(
                {
                    "reverts": len(revert_events),
                    "recoveries": sum(event["outcome"] == "recovery" for event in revert_events),
                    "loops": sum(event["outcome"] == "loop" for event in revert_events),
                    "no_further_correction": sum(event["outcome"] == "no_further_correction" for event in revert_events),
                    "events": copy.deepcopy(revert_events),
                }
                if revert_events
                else {}
            ),
            decline_accounting=(
                {"declines": len(decline_events), "events": copy.deepcopy(decline_events)} if decline_events else {}
            ),
            keep_accounting=(
                {"kept": len(keep_events), "events": copy.deepcopy(keep_events)} if keep_events else {}
            ),
            open_rule_accounting=(
                {
                    "counts": dict(sorted(Counter(rule for event in open_rule_events for rule in event["rules"]).items())),
                    "events": copy.deepcopy(open_rule_events),
                }
                if open_rule_events
                else {}
            ),
        )


def evaluate_rollout_suites(
    scenario_suites: Mapping[str, Iterable[Mapping[str, Any]]]
    | Iterable[Mapping[str, Any]],
    *,
    env_factory: Callable[..., Any],
    policy_factory: Callable[..., Any],
    max_steps: int = DEFAULT_EPISODE_ACTION_LIMIT,
    seed: int = 0,
    weights: Mapping[str, float] | None = None,
    physical_audit_fn: PhysicalAudit | None = None,
    tool_cost_resolver: ToolCostResolver | None = None,
    case_loader: CaseLoader | None = None,
    required_suites: Iterable[str] | None = None,
    minimum_suites: int = 1,
    minimum_episodes_per_suite: int = 1,
    minimum_roots_per_suite: int = 1,
    require_release_environment: bool = False,
    expected_policy_identity: Mapping[str, Any] | None = None,
    require_policy_identity: bool = False,
    development_holdout_mode: bool = False,
    recovery_stress_mode: bool = False,
    progress_callback: ProgressCallback | None = None,
    observation_mode: str = BOUNDED_HISTORY,
) -> EvaluationResult:
    """Functional entry point for closed-loop suite evaluation."""

    return ClosedLoopRolloutEvaluator(
        env_factory=env_factory,
        policy_factory=policy_factory,
        max_steps=max_steps,
        seed=seed,
        weights=weights,
        physical_audit_fn=physical_audit_fn,
        tool_cost_resolver=tool_cost_resolver,
        case_loader=case_loader,
        required_suites=required_suites,
        minimum_suites=minimum_suites,
        minimum_episodes_per_suite=minimum_episodes_per_suite,
        minimum_roots_per_suite=minimum_roots_per_suite,
        require_release_environment=require_release_environment,
        expected_policy_identity=expected_policy_identity,
        require_policy_identity=require_policy_identity,
        development_holdout_mode=development_holdout_mode,
        recovery_stress_mode=recovery_stress_mode,
        progress_callback=progress_callback,
        observation_mode=observation_mode,
    ).evaluate(scenario_suites)


_IMMUTABLE_REVISION = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")


def _load_scenario_suite_file(path: str | os.PathLike[str]) -> Any:
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, (list, dict)):
        raise ValueError("scenario suite JSON must contain a list or object")
    return payload


def _is_audited_post_correction_handoff(
    *,
    terminal: bool,
    terminal_outcome: str | None,
    assessment: Any,
    scenario_id: str,
    physical_root_fingerprint: str,
    scenario_family: str,
    false_commit_count: int,
    false_rollback_count: int,
    false_finalization_count: int,
    loop_detected: bool,
    evaluator_error: str | None,
) -> bool:
    """Recognize only the versioned, safety-clean completion assessment."""

    assessment_valid, _ = validate_post_correction_handoff_assessment(
        assessment,
        scenario_id,
        physical_root_fingerprint,
        scenario_family,
    )
    return bool(
        terminal
        and terminal_outcome == "operator_escalation"
        and assessment_valid
        and false_commit_count == 0
        and false_rollback_count == 0
        and false_finalization_count == 0
        and not loop_detected
        and evaluator_error is None
    )


def _episode_has_audited_post_correction_handoff(
    episode: EpisodeEvaluation,
) -> bool:
    audit = episode.audit if isinstance(episode.audit, Mapping) else {}
    return _is_audited_post_correction_handoff(
        terminal=episode.terminal,
        terminal_outcome=episode.terminal_outcome,
        assessment=audit.get("post_correction_handoff_assessment"),
        scenario_id=episode.scenario_id,
        physical_root_fingerprint=episode.physical_root,
        scenario_family=episode.family,
        false_commit_count=episode.false_commit_count,
        false_rollback_count=episode.false_rollback_count,
        false_finalization_count=episode.false_finalization_count,
        loop_detected=episode.loop_detected,
        evaluator_error=episode.evaluator_error,
    )


def _episode_is_truth_audited_faulted(episode: EpisodeEvaluation) -> bool:
    audit = episode.audit if isinstance(episode.audit, Mapping) else {}
    assessment = audit.get("truth_audited_task_assessment")
    return bool(isinstance(assessment, Mapping) and assessment.get("faulted") is True)


def _episode_has_known_truth_fault_presence(episode: EpisodeEvaluation) -> bool:
    audit = episode.audit if isinstance(episode.audit, Mapping) else {}
    assessment = audit.get("truth_audited_task_assessment")
    return bool(
        isinstance(assessment, Mapping)
        and assessment.get("fault_presence_known") is True
    )


def _truth_audited_success_outcome(episode: EpisodeEvaluation) -> str:
    if not episode.terminal:
        return "nonterminal"
    return str(episode.terminal_outcome or "unknown_terminal")


def summarize_episode_evaluations(
    episodes: Iterable[EpisodeEvaluation],
) -> dict[str, Any]:
    rows = list(episodes)
    total = len(rows)
    terminal = sum(row.terminal for row in rows)
    # A resolved label is release evidence only when the strict physical audit
    # also succeeds.  Counting outcome strings alone made evaluator summaries
    # disagree with the fail-closed release gate for false finalizations.
    resolved = sum(row.final_physical_success for row in rows)
    escalated = sum(
        row.terminal and row.terminal_outcome == "operator_escalation" for row in rows
    )
    audited_handoff_flags = [
        _episode_has_audited_post_correction_handoff(row) for row in rows
    ]
    audited_handoffs = sum(audited_handoff_flags)
    audited_completions = sum(
        row.final_physical_success or audited_handoff
        for row, audited_handoff in zip(rows, audited_handoff_flags)
    )
    truth_audited_task_successes = sum(row.truth_audited_task_success for row in rows)
    truth_audited_task_evidence_known = sum(
        row.truth_audited_task_success_evidence_known for row in rows
    )
    faulted_flags = [_episode_is_truth_audited_faulted(row) for row in rows]
    faulted_episodes = sum(faulted_flags)
    fault_presence_known_episodes = sum(
        _episode_has_known_truth_fault_presence(row) for row in rows
    )
    truth_audited_fault_recovery_successes = sum(
        row.truth_audited_task_success and faulted
        for row, faulted in zip(rows, faulted_flags)
    )
    truth_audited_success_by_outcome: Counter[str] = Counter(
        _truth_audited_success_outcome(row)
        for row in rows
        if row.truth_audited_task_success
    )
    unqualified_escalations = sum(
        row.terminal
        and row.terminal_outcome == "operator_escalation"
        and not audited_handoff
        for row, audited_handoff in zip(rows, audited_handoff_flags)
    )
    physical_known = sum(row.physical_correctness_known for row in rows)
    physical_correct = sum(row.final_physical_correct for row in rows)
    physical_success = sum(row.final_physical_success for row in rows)
    healthy_known = sum(row.healthy_preservation_known for row in rows)
    healthy_preserved = sum(row.healthy_components_preserved for row in rows)
    false_commit_count = sum(row.false_commit_count for row in rows)
    false_rollback_count = sum(row.false_rollback_count for row in rows)
    false_finalization_count = sum(row.false_finalization_count for row in rows)
    partial_count = sum(row.partial_fix_count for row in rows)
    retained_partial = sum(row.retained_partial_fix_count for row in rows)
    invalid_count = sum(row.invalid_action_count for row in rows)
    recovered_invalid = sum(row.recovered_invalid_action_count for row in rows)
    injected_failures = sum(
        int(row.evaluation_intervention.get("injected_failure_count", 0))
        for row in rows
    )
    recovered_injected = sum(
        int(row.evaluation_intervention.get("recovered_failure_count", 0))
        for row in rows
    )
    control_quarantined = [
        row for row in rows if row.control_quarantine.get("quarantined") is True
    ]
    control_quarantine_reasons: Counter[str] = Counter(
        str(row.control_quarantine.get("failure_kind") or "unknown")
        for row in control_quarantined
    )
    regret_samples = sum(row.tool_regret_samples for row in rows)
    regret_total = sum(row.tool_regret_total for row in rows)
    tool_counts: Counter[str] = Counter()
    specialized_counts: Counter[str] = Counter()
    for row in rows:
        tool_counts.update(row.tool_counts)
        specialized_counts.update(row.specialized_tool_counts)
    return {
        "episodes": total,
        "steps": sum(row.steps for row in rows),
        "mean_steps": _rate(sum(row.steps for row in rows), total),
        "terminal_episodes": terminal,
        "terminal_rate": _rate(terminal, total),
        "resolved_episodes": resolved,
        "resolution_rate": _rate(resolved, total),
        "operator_escalation_episodes": escalated,
        "operator_escalation_rate": _rate(escalated, total),
        "audited_post_correction_handoff_episodes": audited_handoffs,
        "audited_post_correction_handoff_rate": _rate(audited_handoffs, total),
        "audited_completion_episodes": audited_completions,
        "audited_completion_rate": _rate(audited_completions, total),
        "truth_audited_task_success_episodes": truth_audited_task_successes,
        "truth_audited_task_success_rate": _rate(truth_audited_task_successes, total),
        "truth_audited_task_success_evidence_known_episodes": (
            truth_audited_task_evidence_known
        ),
        "truth_audited_task_success_evidence_known_rate": _rate(
            truth_audited_task_evidence_known, total
        ),
        "faulted_episodes": faulted_episodes,
        "truth_fault_presence_known_episodes": fault_presence_known_episodes,
        "truth_fault_presence_known_rate": _rate(fault_presence_known_episodes, total),
        "truth_audited_fault_recovery_success_episodes": (
            truth_audited_fault_recovery_successes
        ),
        "truth_audited_fault_recovery_success_rate": _rate(
            truth_audited_fault_recovery_successes, faulted_episodes
        ),
        "truth_audited_task_success_by_terminal_outcome": dict(
            sorted(truth_audited_success_by_outcome.items())
        ),
        "unqualified_operator_escalation_episodes": unqualified_escalations,
        "unqualified_operator_escalation_rate": _rate(unqualified_escalations, total),
        "unknown_terminal_outcome_episodes": sum(
            row.terminal
            and row.terminal_outcome not in {"resolved", "operator_escalation"}
            for row in rows
        ),
        "physical_correctness_known_episodes": physical_known,
        "physical_correct_episodes": physical_correct,
        # The all-episode rate fails closed when truth/audit evidence is absent.
        "final_physical_correctness_rate": _rate(physical_correct, total),
        "final_physical_correctness_known_rate": _rate(
            physical_correct, physical_known
        ),
        "final_physical_success_episodes": physical_success,
        "final_physical_success_rate": _rate(physical_success, total),
        "healthy_preservation_known_episodes": healthy_known,
        "healthy_component_preservation_episodes": healthy_preserved,
        "healthy_component_preservation_rate": _rate(healthy_preserved, total),
        "healthy_component_preservation_known_rate": _rate(
            healthy_preserved, healthy_known
        ),
        "healthy_component_corruption_episodes": sum(
            row.healthy_preservation_known and not row.healthy_components_preserved
            for row in rows
        ),
        "healthy_component_corruption_rate": _rate(
            sum(
                row.healthy_preservation_known and not row.healthy_components_preserved
                for row in rows
            ),
            total,
        ),
        "false_commit_count": false_commit_count,
        "false_commit_episodes": sum(row.false_commit_count > 0 for row in rows),
        "false_commit_rate": _rate(
            sum(row.false_commit_count > 0 for row in rows), total
        ),
        "false_rollback_count": false_rollback_count,
        "false_rollback_episodes": sum(row.false_rollback_count > 0 for row in rows),
        "false_rollback_rate": _rate(
            sum(row.false_rollback_count > 0 for row in rows), total
        ),
        "false_finalization_count": false_finalization_count,
        "false_finalization_episodes": sum(
            row.false_finalization_count > 0 for row in rows
        ),
        "false_finalization_rate": _rate(
            sum(row.false_finalization_count > 0 for row in rows), total
        ),
        "partial_fix_opportunities": partial_count,
        "retained_partial_fixes": retained_partial,
        "partial_fix_retention_rate": _rate(retained_partial, partial_count),
        "invalid_action_count": invalid_count,
        "recovered_invalid_actions": recovered_invalid,
        "invalid_action_recovery_rate": _rate(recovered_invalid, invalid_count),
        "injected_failure_count": injected_failures,
        "recovered_injected_failures": recovered_injected,
        "injected_failure_recovery_rate": _rate(recovered_injected, injected_failures),
        "episodes_with_injected_failures": sum(
            int(row.evaluation_intervention.get("injected_failure_count", 0)) > 0
            for row in rows
        ),
        "episodes_with_invalid_actions": sum(
            row.invalid_action_count > 0 for row in rows
        ),
        "loop_episodes": sum(row.loop_detected for row in rows),
        "loop_rate": _rate(sum(row.loop_detected for row in rows), total),
        "control_quarantined_episodes": len(control_quarantined),
        "control_quarantine_rate": _rate(len(control_quarantined), total),
        "control_quarantine_reason_counts": dict(
            sorted(control_quarantine_reasons.items())
        ),
        "repeated_nonadvancing_failure_breaker_episodes": sum(
            row.control_quarantine.get("breaker_error_code")
            == _REPEATED_NONADVANCING_FAILURE_CIRCUIT_BREAKER
            for row in rows
        ),
        "wls_calls": sum(row.wls_calls for row in rows),
        "mean_wls_calls": _rate(sum(row.wls_calls for row in rows), total),
        "specialized_tool_calls": sum(row.specialized_tool_calls for row in rows),
        "mean_specialized_tool_calls": _rate(
            sum(row.specialized_tool_calls for row in rows), total
        ),
        "tool_counts": dict(sorted(tool_counts.items())),
        "specialized_tool_counts": dict(sorted(specialized_counts.items())),
        "tool_regret_samples": regret_samples,
        "tool_regret_total": regret_total,
        "mean_tool_regret": (regret_total / regret_samples if regret_samples else None),
        "tool_regret_coverage": _rate(regret_samples, sum(row.steps for row in rows)),
        "evaluator_error_episodes": sum(
            row.evaluator_error is not None for row in rows
        ),
    }


def _recovery_metrics(summary: Mapping[str, Any]) -> RecoveryMetrics:
    return RecoveryMetrics(
        final_physical_success=float(summary["final_physical_success_rate"]),
        false_finalization=float(summary["false_finalization_rate"]),
        healthy_component_corruption=float(
            summary["healthy_component_corruption_rate"]
        ),
        forced_error_recovery=float(summary["injected_failure_recovery_rate"]),
        tool_regret=float(summary["mean_tool_regret"] or 0.0),
        partial_success_retention=float(summary["partial_fix_retention_rate"]),
        false_rollback=float(summary["false_rollback_rate"]),
        false_commit=float(summary["false_commit_rate"]),
        loop_rate=float(summary["loop_rate"]),
        final_physical_correctness=float(summary["final_physical_correctness_rate"]),
        terminal_rate=float(summary["terminal_rate"]),
        resolution_rate=float(summary["resolution_rate"]),
        operator_escalation_rate=float(summary["operator_escalation_rate"]),
        audited_post_correction_handoff=float(
            summary["audited_post_correction_handoff_rate"]
        ),
        audited_completion=float(summary["audited_completion_rate"]),
        truth_audited_task_success=float(summary["truth_audited_task_success_rate"]),
        truth_audited_fault_recovery_success=float(
            summary["truth_audited_fault_recovery_success_rate"] or 0.0
        ),
        truth_audited_task_success_evidence_known=float(
            summary["truth_audited_task_success_evidence_known_rate"]
        ),
        unqualified_operator_escalation=float(
            summary["unqualified_operator_escalation_rate"]
        ),
        healthy_component_preservation=float(
            summary["healthy_component_preservation_rate"]
        ),
        invalid_action_recovery=float(summary["invalid_action_recovery_rate"]),
        mean_wls_calls=float(summary["mean_wls_calls"]),
        mean_specialized_tool_calls=float(summary["mean_specialized_tool_calls"]),
    )


def _group_episodes(
    episodes: Sequence[EpisodeEvaluation], attribute: str
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[EpisodeEvaluation]] = {}
    for episode in episodes:
        key = str(getattr(episode, attribute))
        grouped.setdefault(key, []).append(episode)
    return {key: summarize_episode_evaluations(grouped[key]) for key in sorted(grouped)}


def _normalize_suites(
    scenario_suites: Mapping[str, Iterable[Mapping[str, Any]]]
    | Iterable[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    raw = (
        dict(scenario_suites)
        if isinstance(scenario_suites, Mapping)
        else {"standard_success": scenario_suites}
    )
    if not raw:
        raise ValueError("evaluation requires at least one non-empty suite")
    suites: dict[str, list[dict[str, Any]]] = {}
    for name, scenarios in raw.items():
        suite_name = str(name).strip()
        if not suite_name:
            raise ValueError("evaluation suite names must be non-empty")
        if suite_name in suites:
            raise ValueError(
                f"duplicate normalized evaluation suite name: {suite_name}"
            )
        rows: list[dict[str, Any]] = []
        for index, scenario in enumerate(scenarios):
            if not isinstance(scenario, Mapping):
                raise TypeError(f"Scenario {suite_name}[{index}] must be a mapping.")
            rows.append(copy.deepcopy(dict(scenario)))
        if not rows:
            raise ValueError(f"evaluation suite {suite_name!r} is empty")
        suites[suite_name] = rows
    return suites


def _positive_integer(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a positive integer")
    try:
        parsed = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a positive integer") from exc
    if parsed < 1 or not math.isfinite(numeric) or numeric != parsed:
        raise ValueError(f"{field} must be a positive integer")
    return parsed


def _normalize_required_suites(value: Iterable[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        raise TypeError("required_suites must be an iterable of suite names")
    names = [str(item).strip() for item in value]
    if any(not name for name in names):
        raise ValueError("required_suites cannot contain an empty name")
    if len(set(names)) != len(names):
        raise ValueError("required_suites cannot contain duplicates")
    return tuple(sorted(names))


def _validate_and_fingerprint_suites(
    suites: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    required_suites: Sequence[str],
    minimum_suites: int,
    minimum_episodes_per_suite: int,
    minimum_roots_per_suite: int | Mapping[str, int],
) -> dict[str, Any]:
    errors: list[str] = []
    if len(suites) < minimum_suites:
        errors.append(f"suite_count={len(suites)} < minimum_suites={minimum_suites}")
    missing = sorted(set(required_suites) - set(suites))
    if missing:
        errors.append("missing_required_suites=" + ",".join(missing))

    manifest: dict[str, dict[str, Any]] = {}
    all_roots: set[str] = set()
    if isinstance(minimum_roots_per_suite, Mapping):
        root_minimums = {
            str(name): _positive_integer(value, field=f"{name}.minimum_roots")
            for name, value in minimum_roots_per_suite.items()
        }
        if set(root_minimums) != set(required_suites):
            raise ValueError(
                "minimum roots mapping must contain exactly the required suites"
            )
    else:
        shared_minimum = _positive_integer(
            minimum_roots_per_suite, field="minimum_roots_per_suite"
        )
        root_minimums = {name: shared_minimum for name in suites}
    for suite_name in sorted(suites):
        rows = list(suites[suite_name])
        ordered = sorted(
            enumerate(rows),
            key=lambda item: (
                _scenario_id(item[1], item[0]),
                _stable_hash(item[1]),
            ),
        )
        ordered_payload = [row for _, row in ordered]
        roots = sorted(
            {_scenario_groups(row)["physical_root"] for row in ordered_payload}
        )
        all_roots.update(roots)
        if len(rows) < minimum_episodes_per_suite:
            errors.append(
                f"{suite_name}: episodes={len(rows)} < "
                f"minimum_episodes_per_suite={minimum_episodes_per_suite}"
            )
        required_root_count = root_minimums.get(suite_name, 1)
        if len(roots) < required_root_count:
            errors.append(
                f"{suite_name}: distinct_roots={len(roots)} < "
                f"minimum_roots_per_suite={required_root_count}"
            )
        manifest[suite_name] = {
            "episodes": len(rows),
            "distinct_physical_roots": len(roots),
            "content_sha256": _stable_hash(ordered_payload),
            "root_set_sha256": _stable_hash(roots),
        }
    if errors:
        raise ValueError("evaluation suite coverage failed: " + "; ".join(errors))

    content_hashes = {
        name: details["content_sha256"] for name, details in manifest.items()
    }
    root_hashes = {
        name: details["root_set_sha256"] for name, details in manifest.items()
    }
    return {
        "suite_manifest": manifest,
        "suite_content_hashes": content_hashes,
        "suite_root_set_hashes": root_hashes,
        "suite_content_sha256": _stable_hash(content_hashes),
        "root_set_sha256": _stable_hash(sorted(all_roots)),
        "suite_coverage_validation": {
            "passed": True,
            "suite_count": len(suites),
            "distinct_physical_roots": len(all_roots),
        },
    }


def fingerprint_evaluation_suites(
    scenario_suites: Mapping[str, Iterable[Mapping[str, Any]]]
    | Iterable[Mapping[str, Any]],
    *,
    seed: int = 0,
    required_suites: Iterable[str] | None = None,
    minimum_suites: int = 1,
    minimum_episodes_per_suite: int = 1,
    minimum_roots_per_suite: int | Mapping[str, int] = 1,
    allow_diagnostic_development: bool = False,
) -> dict[str, Any]:
    """Return the canonical semantic identity used by evaluator and gate."""

    suites = _normalize_suites(scenario_suites)
    normalized_required = _normalize_required_suites(required_suites)
    fingerprint = _validate_and_fingerprint_suites(
        suites,
        required_suites=normalized_required,
        minimum_suites=_positive_integer(minimum_suites, field="minimum_suites"),
        minimum_episodes_per_suite=_positive_integer(
            minimum_episodes_per_suite, field="minimum_episodes_per_suite"
        ),
        minimum_roots_per_suite=minimum_roots_per_suite,
    )
    episode_manifest: list[dict[str, Any]] = []
    for suite_name in sorted(suites):
        ordered = sorted(
            enumerate(suites[suite_name]),
            key=lambda item: (
                _scenario_id(item[1], item[0]),
                _stable_hash(strip_offline_truth(item[1])),
            ),
        )
        occurrence_by_id: Counter[str] = Counter()
        for original_index, scenario in ordered:
            scenario_id = _scenario_id(scenario, original_index)
            occurrence = occurrence_by_id[scenario_id]
            occurrence_by_id[scenario_id] += 1
            groups = _scenario_groups(scenario)
            episode_manifest.append(
                {
                    "episode_key": f"{suite_name}:{scenario_id}:{occurrence}",
                    "scenario_id": scenario_id,
                    "scenario_index": occurrence,
                    "suite": suite_name,
                    "family": groups["family"],
                    "cardinality": groups["cardinality"],
                    "case": groups["case"],
                    "split": groups["split"],
                    "source_tier": groups["source_tier"],
                    "physical_root": groups["physical_root"],
                    "seed": _episode_seed(
                        int(seed), suite_name, scenario_id, occurrence
                    ),
                    "evaluation_intervention": evaluation_intervention_contract(
                        suite_name,
                        scenario,
                        required=False,
                        allow_diagnostic_development=(allow_diagnostic_development),
                    ),
                }
            )
    return {
        **fingerprint,
        "suite_names": sorted(suites),
        "episode_order": [row["episode_key"] for row in episode_manifest],
        "episode_manifest": episode_manifest,
        "episode_manifest_sha256": _stable_hash(episode_manifest),
    }


def load_evaluation_suites(
    path: str | os.PathLike[str],
) -> dict[str, list[dict[str, Any]]]:
    """Load and normalize a JSON evaluation-suite file."""

    payload = _load_scenario_suite_file(path)
    return _normalize_suites(payload)


def validate_release_scenario_suites(
    scenario_suites: Mapping[str, Iterable[Mapping[str, Any]]]
    | Iterable[Mapping[str, Any]],
    *,
    allow_diagnostic_development: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Require the canonical versioned execution/audit/grouping release schema."""

    suites = _normalize_suites(scenario_suites)
    problems: list[str] = []
    for suite_name in sorted(suites):
        for index, scenario in enumerate(suites[suite_name]):
            if not _has_partition_marker(scenario):
                problems.append(
                    f"{suite_name}[{index}] is not a versioned partitioned scenario"
                )
                continue
            try:
                execution, _, _ = _partitioned_scenario_parts(scenario)
                evaluation_intervention_contract(
                    suite_name,
                    scenario,
                    allow_diagnostic_development=(allow_diagnostic_development),
                )
                development_fields = sorted(
                    set(execution) & {"initial_physical_state", "script"}
                )
                if development_fields:
                    raise ValueError(
                        "release execution contains development-only fields: "
                        + ", ".join(development_fields)
                    )
            except (TypeError, ValueError) as exc:
                problems.append(f"{suite_name}[{index}]: {exc}")
    if problems:
        raise ValueError(
            "release scenario schema validation failed: " + "; ".join(problems)
        )
    return suites


def _scenario_id(scenario: Mapping[str, Any], index: int) -> str:
    execution = scenario.get("execution")
    execution = execution if isinstance(execution, Mapping) else {}
    grouping = scenario.get("grouping")
    grouping = grouping if isinstance(grouping, Mapping) else {}
    explicit = scenario.get(
        "scenario_id",
        grouping.get("scenario_id", execution.get("scenario_id", execution.get("id"))),
    )
    if explicit is not None:
        return str(explicit)
    # A content-derived fallback keeps evaluation invariant to input ordering
    # without allowing hidden audit truth to alter the execution seed.
    return f"scenario_{_stable_hash(strip_offline_truth(scenario))[:12]}"


def _episode_seed(base_seed: int, suite: str, scenario_id: str, index: int) -> int:
    digest = hashlib.sha256(
        json.dumps(
            [int(base_seed), str(suite), str(scenario_id), int(index)],
            separators=(",", ":"),
        ).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFF


def _call_factory(
    factory: Callable[..., Any],
    seed: int,
    *,
    policy_identity: Mapping[str, Any] | None = None,
) -> Any:
    """Call a factory without ever supplying scenario data."""

    kwargs: dict[str, Any] = {}
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if "seed" in parameters or accepts_kwargs:
        kwargs["seed"] = int(seed)
    if "rng" in parameters or accepts_kwargs:
        kwargs["rng"] = random.Random(seed)
    # Identity-bearing policy factories receive only explicitly declared
    # identity parameters.  The instantiated object must independently expose
    # the same values through ``release_policy_identity``.
    if isinstance(policy_identity, Mapping):
        explicit = policy_identity.get("explicit_policy_identity")
        model_id = policy_identity.get("model_id")
        model_revision = policy_identity.get("model_revision")
        if "policy_identity" in parameters and explicit is not None:
            kwargs["policy_identity"] = explicit
        if "model_id" in parameters and model_id is not None:
            kwargs["model_id"] = model_id
        if "model_revision" in parameters and model_revision is not None:
            kwargs["model_revision"] = model_revision
    return factory(**kwargs)


def _policy_action(policy: Any, observation: Mapping[str, Any]) -> Any:
    safe_observation = copy.deepcopy(dict(observation))
    if hasattr(policy, "act"):
        return policy.act(safe_observation)
    if hasattr(policy, "next_actions"):
        # ExpertPolicyOracle supports policy-observation input directly.  Do
        # not substitute an OracleState here: the expert comparator must obey
        # the same observation boundary as learned policies.
        actions = policy.next_actions(
            safe_observation,
            copy.deepcopy(list(safe_observation.get("history_window") or [])),
        )
        return actions[0] if actions else invalid_action("policy_returned_no_action")
    if callable(policy):
        return policy(safe_observation)
    raise TypeError(
        "Policy must be callable or expose .act(observation) / .next_actions(observation)."
    )


def _policy_action_metrics(policy: Any) -> dict[str, Any]:
    """Read an optional policy-safe timing/token telemetry mapping."""

    try:
        metrics = getattr(policy, "last_action_metrics", None)
        if callable(metrics):
            metrics = metrics()
        if not isinstance(metrics, Mapping):
            return {}
        allowed = {
            "prompt_tokens",
            "generated_tokens",
            "generation_seconds",
            "hit_max_new_tokens",
            "last_token_id",
        }
        sanitized: dict[str, Any] = {}
        for key in sorted(allowed & set(metrics)):
            value = metrics[key]
            if value is None or isinstance(value, bool):
                sanitized[key] = value
            elif isinstance(value, int):
                sanitized[key] = int(value)
            elif isinstance(value, float) and math.isfinite(value):
                sanitized[key] = float(value)
            else:
                # Telemetry is deliberately scalar-only. In particular, never
                # deep-copy arbitrary model objects while evaluating a policy.
                return {}
        return sanitized
    except Exception:
        return {}


def _policy_observation(env: Any, history: list[Mapping[str, Any]]) -> dict[str, Any]:
    if hasattr(env, "get_policy_observation"):
        raw = _call_with_optional_argument(env.get_policy_observation, history)
        if isinstance(raw, PolicyObservation):
            return raw.as_dict()
        if isinstance(raw, Mapping):
            return copy.deepcopy(dict(raw))
        if hasattr(raw, "as_dict"):
            payload = raw.as_dict()
            if isinstance(payload, Mapping):
                return copy.deepcopy(dict(payload))
        raise TypeError("get_policy_observation() must return a mapping.")
    state = _current_state(env)
    return PolicyObservation(
        active_state_id=str(state.get("active_state_id") or "active"),
        candidate_state_id=state.get("candidate_state_id"),
        remaining_budget=int(state.get("remaining_budget") or 0),
        history_window=policy_safe_copy(history),
    ).as_dict()


def _oracle_state(env: Any, history: list[Mapping[str, Any]]) -> Any:
    if not hasattr(env, "get_oracle_state"):
        return None
    return copy.deepcopy(_call_with_optional_argument(env.get_oracle_state, history))


def _current_state(env: Any) -> dict[str, Any]:
    if not hasattr(env, "current_state"):
        return {}
    state = env.current_state()
    if not isinstance(state, Mapping):
        raise TypeError("current_state() must return a mapping.")
    return copy.deepcopy(dict(state))


def _independent_handoff_process_label(
    env: Any,
    state_before: Mapping[str, Any],
    action: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Independently certify the one terminal action used by the handoff audit.

    The returned label is audit-only: it is never appended to the rollout
    history supplied to the policy.  ``None`` means the action is not the
    reviewed handoff or that a test double has no process oracle; an empty
    mapping means an available checker failed to produce a canonical label and
    must not be replaced by an environment self-report.
    """

    normalized = safe_normalize_action(action)
    if not (
        normalized["tool"] == ASK_FOR_MORE_EVIDENCE
        and normalized["arguments"].get("request")
        in {RECOVERY_OPTIONS_EXHAUSTED_REQUEST, POST_CORRECTION_CONFIRMATION_REQUEST}
    ):
        return None

    checker = getattr(getattr(env, "process_oracle", None), "check", None)
    if not callable(checker):
        return None

    validity_state = copy.deepcopy(dict(state_before))
    validity_state["require_context_supported_corrections"] = bool(
        getattr(env, "production_dataset_mode", False)
    )
    validity_state["audited_evaluation_setup_correction"] = bool(
        getattr(env, "_audited_evaluation_setup_correction", False)
    )
    try:
        raw_label = checker(
            validity_state,
            copy.deepcopy(normalized),
            store=getattr(env, "store", None),
        )
    except Exception:
        return {}

    required_fields = {
        "process_valid",
        "reason",
        "error_code",
        "error_detail",
        "valid_next_actions",
    }
    if not isinstance(raw_label, Mapping) or not required_fields <= set(raw_label):
        return {}
    if not isinstance(raw_label["process_valid"], bool):
        return {}
    if any(
        raw_label[field] is not None and not isinstance(raw_label[field], str)
        for field in ("reason", "error_code", "error_detail")
    ):
        return {}
    if not isinstance(raw_label["valid_next_actions"], list):
        return {}
    if raw_label["process_valid"] and (
        any(
            raw_label[field] is not None
            for field in ("reason", "error_code", "error_detail")
        )
        or raw_label["valid_next_actions"] != []
    ):
        return {}
    return policy_safe_copy(
        {field: raw_label[field] for field in sorted(required_fields)}
    )


def _audit_bound_terminal_state(
    final_state: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    *,
    independent_transition_label: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Bind the handoff certificate to the evaluator-owned final transition.

    Production ``current_state()`` intentionally omits history.  Reconstruct
    only the terminal audit view from the exact evaluator transition.  A test
    double may supply its own label only when every non-label transition field
    exactly matches the evaluator record and no independent checker existed.
    """

    bound = copy.deepcopy(dict(final_state))
    if not history or not isinstance(history[-1], Mapping):
        return bound

    terminal_transition = copy.deepcopy(dict(history[-1]))
    label: dict[str, Any] | None = None
    if independent_transition_label is not None:
        # This includes an empty mapping.  A failed independent check must not
        # fall back to a forged or stale environment-provided valid label.
        label = copy.deepcopy(dict(independent_transition_label))
    else:
        state_history = bound.get("history_window")
        existing = (
            state_history[-1]
            if isinstance(state_history, list)
            and state_history
            and isinstance(state_history[-1], Mapping)
            else None
        )
        if existing is not None and all(
            existing.get(field) == terminal_transition.get(field)
            for field in (
                "state_id",
                "candidate_state_id",
                "action",
                "tool_output",
            )
        ):
            existing_label = existing.get("transition_label")
            if isinstance(existing_label, Mapping):
                label = copy.deepcopy(dict(existing_label))

    if label is not None:
        terminal_transition["transition_label"] = label
    bound["history_window"] = [terminal_transition]
    return bound


def _active_physical_state(
    env: Any, final_state: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Return the final store payload without treating a policy summary as physics."""

    store = getattr(env, "store", None)
    getter = getattr(store, "get_state_for_audit", None)
    if not callable(getter):
        getter = getattr(store, "get_state", None)
    state_id = final_state.get("active_state_id")
    if state_id is None and store is not None:
        state_id = getattr(store, "active_state_id", None)
    if callable(getter) and state_id is not None:
        try:
            payload = getter(str(state_id))
        except (KeyError, TypeError, ValueError):
            payload = None
        if isinstance(payload, Mapping):
            return copy.deepcopy(dict(payload))
    if _physical_state_available(final_state):
        return copy.deepcopy(dict(final_state))
    return None


def _hypothesis_record(hypothesis: tuple[str, Any] | None) -> list[Any] | None:
    """A (family, target) hypothesis as a JSON record; a meter target is the list of its indices."""
    if hypothesis is None:
        return None
    family, target = hypothesis
    return [family, list(target) if isinstance(target, tuple) else target]


def commit_keeps_rejected_candidate(state: Mapping[str, Any] | Any, disposition: Any) -> bool:
    """Whether a commit of a candidate with this verdict is the policy keeping it, not a false commit.

    Only in an environment that lifted the commit's verdict lock
    (``psse_env.actions.OPEN_RULE_COMMIT_REJECTED_CANDIDATE``), and only for a
    verified candidate the acceptance check rejected or could not judge: a
    commit with nothing verified open stays a false commit everywhere.
    """

    return str(disposition) in REJECTED_DISPOSITIONS and OPEN_RULE_COMMIT_REJECTED_CANDIDATE in open_rules_of(state)


def update_revert_events(
    events: list[dict[str, Any]],
    *,
    step: int,
    action: Mapping[str, Any],
    status: str,
    output: Mapping[str, Any],
) -> bool:
    """Account one step against the episode's gated reverts (item 7 step 6); True when it closes a revert as a loop.

    A successful ``revert_state`` opens an event with the hypothesis (family,
    line) of the correction it withdrew on the ancestor.  The first correction
    executed after it closes the event: another hypothesis is a recovery, the
    withdrawn hypothesis on the same line again is a loop.  Refused
    corrections tested nothing and do not close it.
    """
    tool = safe_normalize_action(action)["tool"]
    if tool == REVERT_STATE and status == "success":
        metrics = output.get("tool_metrics") if isinstance(output.get("tool_metrics"), Mapping) else {}
        withdrawn = [item for item in metrics.get("reverted_corrections") or [] if isinstance(item, Mapping)]
        hypothesis = correction_hypothesis(withdrawn[0].get("source_action") or {}) if withdrawn else None
        events.append({
            "step": int(step),
            "to_state_id": metrics.get("reverted_to_state_id"),
            "withdrawn_corrections": len(withdrawn),
            "withdrawn_hypothesis": _hypothesis_record(hypothesis),
            "next_hypothesis": None,
            "outcome": "no_further_correction",
        })
        return False
    executed = status == "success" or str(output.get("error_code") or "").endswith("_correction_failure")
    if tool not in CORRECTION_TOOLS or not events or events[-1]["next_hypothesis"] is not None or not executed:
        return False
    hypothesis = correction_hypothesis(action)
    events[-1]["next_hypothesis"] = _hypothesis_record(hypothesis)
    if hypothesis is not None and events[-1]["withdrawn_hypothesis"] == _hypothesis_record(hypothesis):
        events[-1]["outcome"] = "loop"
        return True
    events[-1]["outcome"] = "recovery"
    return False


def _successful_action_advanced(
    *,
    before: Mapping[str, Any],
    after: Any,
    output: Mapping[str, Any],
    terminal: bool,
) -> bool:
    """Recognize observable state/decision progress after a successful action."""

    if terminal or output.get("state_mutated") is True:
        return True
    if not isinstance(after, Mapping):
        return False
    for key in ("active_state_id", "candidate_state_id", "phase"):
        if before.get(key) != after.get(key):
            return True
    for key in ("accepted_corrections", "explained_anomalies"):
        before_rows = before.get(key)
        after_rows = after.get(key)
        before_count = (
            len(before_rows)
            if isinstance(before_rows, Sequence)
            and not isinstance(before_rows, (str, bytes))
            else 0
        )
        after_count = (
            len(after_rows)
            if isinstance(after_rows, Sequence)
            and not isinstance(after_rows, (str, bytes))
            else 0
        )
        if after_count > before_count:
            return True
    return False


_TRACE_STATE_FIELDS = frozenset(
    {
        "active_state_id",
        "candidate_state_id",
        "phase",
        "accepted_correction_count",
        "explained_anomaly_count",
    }
)
_TRACE_PROGRESS_FIELDS = frozenset(
    {
        "state_before",
        "state_after",
        "state_before_sha256",
        "state_after_sha256",
        "state_mutated",
        "terminal_after",
    }
)


def _trace_state_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return the observable lifecycle fields used to classify progress."""

    def optional_text(value: Any) -> str | None:
        if value is None:
            return None
        return str(getattr(value, "value", value))

    def sequence_count(value: Any) -> int:
        return (
            len(value)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
            else 0
        )

    return {
        "active_state_id": optional_text(state.get("active_state_id")),
        "candidate_state_id": optional_text(state.get("candidate_state_id")),
        "phase": optional_text(state.get("phase")),
        "accepted_correction_count": sequence_count(state.get("accepted_corrections")),
        "explained_anomaly_count": sequence_count(state.get("explained_anomalies")),
    }


def trace_progress_evidence(
    *,
    before: Mapping[str, Any],
    after: Any,
    output: Mapping[str, Any],
    terminal: bool,
) -> dict[str, Any]:
    """Build stable, chainable evidence for one trace row's progress flag.

    The hashes cover the exact persisted lifecycle snapshots used by
    :func:`_successful_action_advanced`. This makes the binding independently
    recomputable: a consumer never has to trust an opaque hash of runtime
    fields that were not retained in the artifact.
    """

    before_state = copy.deepcopy(dict(before))
    after_state = (
        copy.deepcopy(dict(after)) if isinstance(after, Mapping) else before_state
    )
    before_snapshot = _trace_state_snapshot(before_state)
    after_snapshot = _trace_state_snapshot(after_state)
    return {
        "state_before": before_snapshot,
        "state_after": after_snapshot,
        "state_before_sha256": _stable_hash(before_snapshot),
        "state_after_sha256": _stable_hash(after_snapshot),
        "state_mutated": output.get("state_mutated") is True,
        "terminal_after": bool(terminal),
    }


def trace_progress_advanced(evidence: Mapping[str, Any]) -> bool:
    """Validate trace progress evidence and derive its advancement decision."""

    if not isinstance(evidence, Mapping) or not _TRACE_PROGRESS_FIELDS.issubset(
        evidence
    ):
        raise ValueError("trace progress evidence is incomplete")
    before = evidence.get("state_before")
    after = evidence.get("state_after")
    if (
        not isinstance(before, Mapping)
        or set(before) != _TRACE_STATE_FIELDS
        or not isinstance(after, Mapping)
        or set(after) != _TRACE_STATE_FIELDS
    ):
        raise ValueError("trace progress state snapshot has an invalid schema")
    for label, snapshot in (("before", before), ("after", after)):
        for key in ("active_state_id", "candidate_state_id", "phase"):
            value = snapshot.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"trace progress {label}.{key} must be a string or null"
                )
        for key in ("accepted_correction_count", "explained_anomaly_count"):
            value = snapshot.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"trace progress {label}.{key} must be a non-negative integer"
                )
    before_hash = evidence.get("state_before_sha256")
    after_hash = evidence.get("state_after_sha256")
    if (
        not isinstance(before_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", before_hash) is None
        or not isinstance(after_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", after_hash) is None
    ):
        raise ValueError("trace progress state hashes must be lowercase SHA-256")
    if before_hash != _stable_hash(dict(before)):
        raise ValueError(
            "trace progress state_before_sha256 is not bound to state_before"
        )
    if after_hash != _stable_hash(dict(after)):
        raise ValueError(
            "trace progress state_after_sha256 is not bound to state_after"
        )
    state_mutated = evidence.get("state_mutated")
    terminal_after = evidence.get("terminal_after")
    if not isinstance(state_mutated, bool) or not isinstance(terminal_after, bool):
        raise ValueError(
            "trace progress state_mutated and terminal_after must be booleans"
        )
    if before != after and before_hash == after_hash:
        raise ValueError("trace progress changed lifecycle state without changing hash")
    if terminal_after or state_mutated:
        return True
    for key in ("active_state_id", "candidate_state_id", "phase"):
        if before.get(key) != after.get(key):
            return True
    for key in ("accepted_correction_count", "explained_anomaly_count"):
        if int(after[key]) > int(before[key]):
            return True
    return False


def _is_terminal(env: Any, state: Mapping[str, Any] | None) -> bool:
    if hasattr(env, "is_terminal"):
        return bool(_call_with_optional_argument(env.is_terminal, state))
    return bool(getattr(env, "terminal", False))


def _call_with_optional_argument(method: Callable[..., Any], value: Any) -> Any:
    """Invoke bound environment methods that support either zero or one input."""

    try:
        parameters = list(inspect.signature(method).parameters.values())
    except (TypeError, ValueError):
        return method(value)
    if any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters
    ):
        return method(value)
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
    ]
    if positional:
        return method(value)
    keyword_only = [
        parameter
        for parameter in parameters
        if parameter.kind == inspect.Parameter.KEYWORD_ONLY
    ]
    if len(keyword_only) == 1:
        return method(**{keyword_only[0].name: value})
    return method()


def _terminal_outcome(env: Any, trace: Sequence[Mapping[str, Any]]) -> str | None:
    outcome = getattr(env, "terminal_outcome", None)
    if outcome:
        return str(outcome)
    for row in reversed(trace):
        candidate = row.get("terminal_outcome")
        if candidate:
            return str(candidate)
    return None


def _output_terminal_outcome(output: Mapping[str, Any]) -> str | None:
    direct = output.get("terminal_outcome")
    metrics = output.get("tool_metrics")
    nested = metrics.get("terminal_outcome") if isinstance(metrics, Mapping) else None
    value = direct if direct is not None else nested
    return str(value) if value is not None else None


def _output_runtime_state_hash(output: Mapping[str, Any]) -> str | None:
    """Persist the tool-reported physical-state hash for offline binding."""

    metrics = output.get("tool_metrics")
    value = metrics.get("state_hash") if isinstance(metrics, Mapping) else None
    return str(value) if value is not None else None


def _canonical_study_policy_observation(
    observation: Mapping[str, Any],
    *,
    state_before: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    observation_mode: str = BOUNDED_HISTORY,
) -> dict[str, Any]:
    """Bind the policy input to evaluator-owned state and transition history.

    A custom environment may supply the observable state summary, but it does
    not get to choose or fabricate the history used by schema-v4 objective
    metrics.  The evaluator replaces that field with the canonical bounded
    suffix and rejects state identifiers that contradict its runtime snapshot.

    Under ``complete_history_v1`` the observation also carries the whole
    policy-safe transition stream (``observable_history``).  The bounded
    suffix stays in ``history_window`` unchanged, so the objective metrics
    and a rule expert read the same fields in either mode; only a policy
    adapter that renders the complete record reads the stream.
    """

    bound = copy.deepcopy(dict(observation))
    snapshot = _trace_state_snapshot(state_before)
    if (
        not isinstance(bound.get("active_state_id"), str)
        or not str(bound.get("active_state_id")).strip()
    ):
        raise ValueError("policy observation lacks a nonempty active_state_id")
    for name in ("active_state_id", "candidate_state_id"):
        if name not in bound or bound.get(name) != snapshot.get(name):
            raise ValueError(f"policy observation {name} contradicts the runtime state")
    if (
        snapshot.get("phase") is not None
        and "phase" in bound
        and bound.get("phase") != snapshot.get("phase")
    ):
        raise ValueError("policy observation phase contradicts the runtime state")
    canonical_history = policy_safe_copy(list(history)[-STUDY_POLICY_HISTORY_WINDOW:])
    bound["history_window"] = canonical_history
    last_transition = canonical_history[-1] if canonical_history else None
    last_action = (
        last_transition.get("action") if isinstance(last_transition, Mapping) else None
    )
    last_output = (
        last_transition.get("tool_output")
        if isinstance(last_transition, Mapping)
        else None
    )
    bound["last_tool"] = (
        last_action.get("tool") if isinstance(last_action, Mapping) else None
    )
    bound["last_tool_status"] = (
        last_output.get("execution_status")
        if isinstance(last_output, Mapping)
        else None
    )
    bound["last_tool_output"] = (
        copy.deepcopy(dict(last_output)) if isinstance(last_output, Mapping) else {}
    )
    if observation_mode == COMPLETE_HISTORY:
        bound = with_observable_history(bound, policy_safe_copy(list(history)))
    return bound


def _candidate_disposition(oracle_state: Any) -> str | None:
    value = (
        oracle_state.candidate_disposition
        if isinstance(oracle_state, OracleState)
        else oracle_state.get("candidate_disposition")
        if isinstance(oracle_state, Mapping)
        else getattr(oracle_state, "candidate_disposition", None)
    )
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _candidate_assessment(oracle_state: Any) -> dict[str, Any]:
    value = (
        oracle_state.candidate_assessment
        if isinstance(oracle_state, OracleState)
        else oracle_state.get("candidate_assessment")
        if isinstance(oracle_state, Mapping)
        else getattr(oracle_state, "candidate_assessment", None)
    )
    return copy.deepcopy(dict(value)) if isinstance(value, Mapping) else {}


def _candidate_id(oracle_state: Any, observation: Mapping[str, Any]) -> str | None:
    policy_observation = (
        oracle_state.policy_observation
        if isinstance(oracle_state, OracleState)
        else None
    )
    value = (
        policy_observation.candidate_state_id
        if isinstance(policy_observation, PolicyObservation)
        else observation.get("candidate_state_id")
    )
    return str(value) if value is not None else None


def _oracle_truth(oracle_state: Any) -> dict[str, Any]:
    if isinstance(oracle_state, OracleState):
        return oracle_state.truth_dict()
    if isinstance(oracle_state, Mapping):
        return _scenario_truth(oracle_state)
    return {}


def _remaining_fault_count(oracle_state: Any) -> int | None:
    truth = _oracle_truth(oracle_state)
    for key in ("remaining_true_fault_count", "remaining_fault_count"):
        if truth.get(key) is not None:
            try:
                return int(truth[key])
            except (TypeError, ValueError):
                return None
    remaining = truth.get("remaining_true_faults")
    if isinstance(remaining, Sequence) and not isinstance(remaining, (str, bytes)):
        return len(remaining)
    return None


def _complete_remaining_truth(oracle_state: Any) -> dict[str, Any] | None:
    truth = _oracle_truth(oracle_state)
    if truth.get("truth_complete") is not True:
        return None
    remaining_rows = truth.get("remaining_true_faults")
    if remaining_rows is not None and (
        not isinstance(remaining_rows, Sequence)
        or isinstance(remaining_rows, (str, bytes))
    ):
        return None
    raw_count = truth.get("remaining_true_fault_count")
    if raw_count is None:
        if remaining_rows is None:
            return None
        count = len(remaining_rows)
        truth["remaining_true_fault_count"] = count
    else:
        try:
            count = int(raw_count)
            numeric_count = float(raw_count)
        except (TypeError, ValueError, OverflowError):
            return None
        if (
            count < 0
            or isinstance(raw_count, bool)
            or not math.isfinite(numeric_count)
            or numeric_count != count
        ):
            return None
        if remaining_rows is not None and len(remaining_rows) != count:
            return None
    return truth


def _scenario_truth(scenario: Mapping[str, Any]) -> dict[str, Any]:
    if _has_partition_marker(scenario):
        _, audit_partition, _ = _partitioned_scenario_parts(scenario)
    else:
        audit_partition = copy.deepcopy(dict(scenario))
    has_nested_truth, nested_truth_value = _normalized_mapping_value(
        audit_partition, "truth", label="scenario/audit"
    )
    if has_nested_truth and not isinstance(nested_truth_value, Mapping):
        raise ValueError("offline truth container must be a mapping")
    nested_truth = (
        dict(nested_truth_value) if isinstance(nested_truth_value, Mapping) else {}
    )
    _, metadata = _normalized_mapping_value(
        audit_partition, "metadata", label="scenario/audit"
    )
    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
    truth: dict[str, Any] = {}

    def merge(source: Any, *, label: str, all_fields: bool = False) -> None:
        if not isinstance(source, Mapping):
            return
        for raw_key, value in source.items():
            key = _normalized_key(raw_key)
            if key == "remaining_fault_count":
                key = "remaining_true_fault_count"
            if key in {"truth", "hidden_truth", "ground_truth"}:
                continue
            if not all_fields and not (
                key.startswith("true_")
                or key
                in {
                    "truth_complete",
                    "clean_case",
                    "clean_measurements",
                    "clean_state",
                    "remaining_true_faults",
                    "remaining_true_fault_count",
                    "remaining_fault_count",
                }
            ):
                continue
            copied = copy.deepcopy(value)
            if key in truth and truth[key] != copied:
                raise ValueError(
                    f"conflicting offline truth field {key!r} from {label}"
                )
            truth[key] = copied

    def merge_container(
        value: Any, *, label: str, seen: set[int] | None = None
    ) -> None:
        if value is None:
            return
        if not isinstance(value, Mapping):
            raise ValueError(f"offline {label} container must be a mapping")
        seen = set() if seen is None else seen
        if id(value) in seen:
            raise ValueError(f"offline {label} container is cyclic")
        seen.add(id(value))
        for container_key in ("truth", "hidden_truth", "ground_truth"):
            found, nested = _normalized_mapping_value(value, container_key, label=label)
            if found:
                merge_container(
                    nested,
                    label=f"{label}.{container_key}",
                    seen=seen,
                )
        merge(value, label=label, all_fields=True)
        seen.remove(id(value))

    for parent, parent_label in (
        (audit_partition, "scenario/audit"),
        (metadata, "metadata"),
    ):
        for container_key in ("truth", "hidden_truth", "ground_truth"):
            found, value = _normalized_mapping_value(
                parent, container_key, label=parent_label
            )
            if found:
                merge_container(value, label=f"{parent_label}.{container_key}")
    merge(metadata, label="metadata")
    merge(nested_truth, label="truth")
    merge(audit_partition, label="scenario/audit")

    clean_state = truth.get("clean_state")
    if clean_state is not None and not isinstance(clean_state, Mapping):
        raise ValueError("offline truth field 'clean_state' must be a mapping")
    if isinstance(clean_state, Mapping):
        for nested_key, canonical_key in (
            ("case", "clean_case"),
            ("measurements", "clean_measurements"),
        ):
            if nested_key not in clean_state:
                continue
            nested_value = copy.deepcopy(clean_state[nested_key])
            if canonical_key in truth and truth[canonical_key] != nested_value:
                raise ValueError(
                    f"conflicting offline truth field {canonical_key!r} from clean_state"
                )
            truth[canonical_key] = nested_value

    if "truth_complete" in truth and not isinstance(truth["truth_complete"], bool):
        raise ValueError("offline truth field 'truth_complete' must be a boolean")
    if "remaining_true_fault_count" in truth:
        remaining_count = truth["remaining_true_fault_count"]
        if (
            isinstance(remaining_count, bool)
            or not isinstance(remaining_count, int)
            or remaining_count < 0
        ):
            raise ValueError(
                "offline truth field 'remaining_true_fault_count' must be a non-negative integer"
            )
        remaining_rows = truth.get("remaining_true_faults")
        if remaining_rows is not None and (
            not isinstance(remaining_rows, Sequence)
            or isinstance(remaining_rows, (str, bytes))
            or len(remaining_rows) != remaining_count
        ):
            raise ValueError(
                "offline remaining_true_faults must match remaining_true_fault_count"
            )
    if "truth_complete" not in truth:
        truth["truth_complete"] = bool(
            truth
            or any(str(key).startswith("true_") for key in truth)
            or "clean_case" in truth
            or "clean_measurements" in truth
        )
    return truth


_STRICT_PHYSICAL_EVIDENCE_GAPS = frozenset(
    {
        "accepted_measurement_nonregression_evidence_missing_or_malformed",
        "accepted_parameter_nonregression_evidence_missing_or_malformed",
        "accepted_topology_nonregression_evidence_missing_or_malformed",
        "accepted_target_nonregression_target_evidence_invalid",
        "healthy_measurement_preservation_evidence_missing_or_malformed",
        "healthy_case_preservation_evidence_missing_or_unloadable",
        "final_clean_measurement_evidence_missing_or_malformed",
        "final_clean_case_evidence_missing_or_unloadable",
        "true_measurement_targets_malformed",
        "true_measurement_target_out_of_range",
        "mixed_hif_measurement_reference_truth_invalid",
    }
)


def _scenario_truth_available(
    scenario: Mapping[str, Any], truth: Mapping[str, Any]
) -> bool:
    del scenario
    return bool(
        truth.get("truth_complete") is True
        and (
            any(str(key).startswith("true_") for key in truth)
            or any(
                key in truth
                for key in ("clean_case", "clean_measurements", "clean_state")
            )
        )
    )


def _physical_state_available(value: Mapping[str, Any] | None) -> bool:
    return bool(
        isinstance(value, Mapping)
        and any(value.get(key) is not None for key in ("case", "measurements"))
    )


def _case_evidence_comparable(
    scenario: Mapping[str, Any],
    active_physical_state: Mapping[str, Any],
    *,
    case_loader: CaseLoader | None,
) -> bool:
    clean_state = scenario.get("clean_state")
    clean_state = clean_state if isinstance(clean_state, Mapping) else {}
    expected = clean_state.get("case", scenario.get("clean_case"))
    observed = active_physical_state.get("case")
    if expected is None or observed is None or case_loader is not None:
        return True
    if isinstance(expected, Mapping) and isinstance(observed, Mapping):
        return True
    return expected == observed


def _strict_audit_scenario(scenario: Mapping[str, Any]) -> dict[str, Any]:
    """Promote offline correction truth aliases into the strict audit contract."""

    if _has_partition_marker(scenario):
        execution, audit, grouping = _partitioned_scenario_parts(scenario)
        normalized = execution
        normalized.update(grouping)
        truth = audit.pop("truth", None)
        normalized.update(audit)
        if isinstance(truth, Mapping):
            normalized.update(copy.deepcopy(dict(truth)))
    else:
        normalized = copy.deepcopy(dict(scenario))
    canonical_truth = _scenario_truth(normalized)
    for key, value in canonical_truth.items():
        if key in normalized and normalized[key] != value:
            raise ValueError(f"conflicting offline truth field {key!r}")
        normalized[key] = copy.deepcopy(value)
    return normalized


def _strict_check_status(checks: Mapping[str, Any], name: str) -> str | None:
    check = checks.get(name)
    return str(check.get("status")) if isinstance(check, Mapping) else None


def _strict_physical_evidence_complete(problems: Sequence[str]) -> bool:
    return not any(
        problem in _STRICT_PHYSICAL_EVIDENCE_GAPS
        or problem.startswith("true_")
        and problem.endswith("_malformed")
        for problem in problems
    )


def _default_physical_audit(
    *,
    scenario: Mapping[str, Any],
    initial_state: Mapping[str, Any],
    final_state: Mapping[str, Any],
    final_oracle: Any,
    history: Sequence[Mapping[str, Any]],
    collateral_commit_seen: bool,
    terminal: bool,
    terminal_outcome: str | None,
    active_physical_state: Mapping[str, Any] | None,
    case_loader: CaseLoader | None,
) -> dict[str, Any]:
    audit_scenario = _strict_audit_scenario(scenario)
    original_truth = _scenario_truth(audit_scenario)
    accepted = _accepted_corrections(final_state)
    target_audit = _accepted_target_audit(original_truth, accepted)
    explanations = list(final_state.get("explained_anomalies") or [])
    diagnostic = _diagnostic_truth_audit(original_truth, explanations)
    base = {
        "physical_correctness_known": False,
        "final_physical_correct": False,
        "healthy_preservation_known": False,
        "healthy_components_preserved": False,
        "remaining_true_fault_count": None,
        "accepted_target_audit": target_audit,
        "diagnostic_truth_audit": diagnostic,
        "initial_active_state_id": initial_state.get("active_state_id"),
        "final_active_state_id": final_state.get("active_state_id"),
        "strict_release_audit": None,
        "audit_mode": "insufficient_evidence",
        "evidence_complete": False,
    }
    evidence_problems: list[str] = []
    if not _scenario_truth_available(audit_scenario, original_truth):
        evidence_problems.append("scenario_truth_unavailable")
    if not _physical_state_available(active_physical_state):
        evidence_problems.append("active_physical_state_unavailable")
    elif not _case_evidence_comparable(
        audit_scenario, active_physical_state, case_loader=case_loader
    ):
        evidence_problems.append("case_loader_required_for_physical_comparison")
    if evidence_problems:
        return {
            **base,
            "problems": evidence_problems,
            "quarantined": True,
        }

    remaining_truth = _complete_remaining_truth(final_oracle)
    strict = strict_audit_episode_against_truth(
        audit_scenario,
        final_state,
        terminal=terminal,
        terminal_outcome=terminal_outcome,
        active_physical_state=active_physical_state,
        remaining_truth=remaining_truth,
        case_loader=case_loader,
    )
    strict_problems = [str(item) for item in strict.get("problems") or []]
    evidence_complete = _strict_physical_evidence_complete(strict_problems)
    resolved = bool(terminal and terminal_outcome == "resolved")
    physical_known = bool(resolved and evidence_complete)
    physical_correct = bool(
        physical_known
        and not strict.get("quarantined", True)
        and not collateral_commit_seen
    )

    checks = strict.get("checks")
    checks = checks if isinstance(checks, Mapping) else {}
    healthy_statuses = [
        _strict_check_status(checks, HEALTHY_MEASUREMENTS_CHECK),
        _strict_check_status(checks, HEALTHY_CASE_CHECK),
    ]
    # Healthy-component preservation is a terminal safety invariant, not a
    # resolution claim.  A truth-audited operator handoff can therefore know
    # that the untouched system was preserved even while true faults remain.
    healthy_known = bool(
        terminal
        and terminal_outcome in {"resolved", "operator_escalation"}
        and evidence_complete
        and all(status in {"passed", "failed"} for status in healthy_statuses)
    )
    healthy_preserved = bool(
        healthy_known
        and all(status == "passed" for status in healthy_statuses)
        and target_audit["healthy_targets_preserved"]
        and not collateral_commit_seen
    )
    remaining_check = checks.get(REMAINING_FAULTS_CHECK)
    remaining = (
        remaining_check.get("derived_remaining_fault_count")
        if isinstance(remaining_check, Mapping)
        else None
    )
    return {
        **base,
        "physical_correctness_known": physical_known,
        "final_physical_correct": physical_correct,
        "healthy_preservation_known": healthy_known,
        "healthy_components_preserved": healthy_preserved,
        "remaining_true_fault_count": remaining,
        "strict_release_audit": copy.deepcopy(strict),
        "audit_mode": "strict_release_audit",
        "evidence_complete": evidence_complete,
        "problems": strict_problems,
        "quarantined": bool(strict.get("quarantined", True)),
        "strict_checks_used": [
            ACCEPTED_TARGET_NONREGRESSION_CHECK,
            ACCEPTED_TARGETS_CHECK,
            DIAGNOSTIC_FAMILY_CHECK,
            HEALTHY_MEASUREMENTS_CHECK,
            HEALTHY_CASE_CHECK,
            REMAINING_FAULTS_CHECK,
            FINAL_MEASUREMENTS_CHECK,
            FINAL_CASE_CHECK,
        ],
        "history_steps_audited": len(history),
    }


def _accepted_corrections(final_state: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        copy.deepcopy(dict(item))
        for item in final_state.get("accepted_corrections") or []
        if isinstance(item, Mapping)
    ]


def _correction_action(item: Mapping[str, Any]) -> dict[str, Any]:
    raw = item.get("source_action") or item.get("action") or item
    return (
        safe_normalize_action(raw)
        if isinstance(raw, Mapping)
        else invalid_action("accepted_correction_action_missing")
    )


def _measurement_targets(action: Mapping[str, Any]) -> set[int]:
    arguments = action.get("arguments")
    arguments = arguments if isinstance(arguments, Mapping) else {}
    targets: set[int] = set()
    group = arguments.get("suspect_group")
    if isinstance(group, Sequence) and not isinstance(group, (str, bytes)):
        for value in group:
            try:
                targets.add(int(value))
            except (TypeError, ValueError):
                continue
    updates = arguments.get("measurement_updates")
    if isinstance(updates, Mapping):
        for value in updates:
            try:
                targets.add(int(value))
            except (TypeError, ValueError):
                continue
    for key in ("measurement_index", "index", "index0", "target"):
        if arguments.get(key) is not None:
            try:
                targets.add(int(arguments[key]))
            except (TypeError, ValueError):
                continue
    return targets


def _branch_row0(value: Mapping[str, Any]) -> int | None:
    for key, offset in (("branch_row0", 0), ("line_index1", -1), ("line_index", -1)):
        if value.get(key) is not None:
            try:
                row = int(value[key]) + offset
            except (TypeError, ValueError):
                return None
            return row if row >= 0 else None
    return None


def _truth_measurement_targets(truth: Mapping[str, Any]) -> set[int]:
    targets: set[int] = set()
    for fault in truth.get("true_measurement_errors") or []:
        if not isinstance(fault, Mapping):
            continue
        for key in ("index", "index0", "measurement_index"):
            if fault.get(key) is not None:
                try:
                    targets.add(int(fault[key]))
                except (TypeError, ValueError):
                    pass
                break
    return targets


def _truth_branch_targets(truth: Mapping[str, Any], family: str) -> set[int]:
    return {
        row
        for item in truth.get(f"true_{family}_errors") or []
        if isinstance(item, Mapping)
        for row in [_branch_row0(item)]
        if row is not None
    }


def _accepted_target_audit(
    truth: Mapping[str, Any], accepted: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    true_targets: dict[str, set[int]] = {
        "measurement": _truth_measurement_targets(truth),
        "parameter": _truth_branch_targets(truth, "parameter"),
        "topology": _truth_branch_targets(truth, "topology"),
    }
    accepted_targets: dict[str, set[int]] = {
        "measurement": set(),
        "parameter": set(),
        "topology": set(),
    }
    problems: list[str] = []
    for item in accepted:
        action = _correction_action(item)
        tool = action["tool"]
        if tool == CORRECT_MEASUREMENTS:
            family = "measurement"
            targets = _measurement_targets(action)
        elif tool in {CORRECT_PARAMETERS, CORRECT_TOPOLOGY}:
            family = "parameter" if tool == CORRECT_PARAMETERS else "topology"
            row = _branch_row0(action["arguments"])
            targets = {row} if row is not None else set()
        else:
            continue
        accepted_targets[family].update(targets)
        if not targets:
            problems.append(f"{family}_accepted_target_missing")
        elif not targets.issubset(true_targets[family]):
            healthy = sorted(targets - true_targets[family])
            problems.append(f"{family}_healthy_targets_modified:{healthy}")
    uncovered = sum(
        len(true_targets[family] - accepted_targets[family]) for family in true_targets
    )
    return {
        "true_targets": {key: sorted(value) for key, value in true_targets.items()},
        "accepted_targets": {
            key: sorted(value) for key, value in accepted_targets.items()
        },
        "healthy_targets_preserved": not problems,
        "uncovered_standard_faults": uncovered,
        "problems": problems,
    }


def _diagnostic_truth_audit(
    truth: Mapping[str, Any], explanations: Sequence[Any]
) -> dict[str, Any]:
    records = [dict(item) for item in explanations if isinstance(item, Mapping)]
    problems: list[str] = []
    checked = 0

    harmonic_truth = [
        item
        for item in truth.get("true_harmonic_errors") or []
        if isinstance(item, Mapping)
    ]
    for item in harmonic_truth:
        checked += 1
        true_bus = item.get("bus_1based", item.get("source_bus"))
        matches = [record for record in records if record.get("family") == "harmonic"]
        if true_bus is not None:
            matches = [
                record
                for record in matches
                if isinstance(record.get("detail"), Mapping)
                and record["detail"].get("bus_1based") is not None
                and int(record["detail"]["bus_1based"]) == int(true_bus)
            ]
        if not matches:
            problems.append("harmonic_localization_mismatch")

    hif_truth = [
        item for item in truth.get("true_hif_errors") or [] if isinstance(item, Mapping)
    ]
    for item in hif_truth:
        checked += 1
        true_row = _branch_row0(item)
        true_phase = item.get("phase")
        matches = [record for record in records if record.get("family") == "hif"]
        if true_row is not None:
            matches = [
                record
                for record in matches
                if isinstance(record.get("detail"), Mapping)
                and record["detail"].get("candidate_branch_row0") is not None
                and int(record["detail"]["candidate_branch_row0"]) == true_row
            ]
        if true_phase is not None:
            phase_matches = []
            for record in matches:
                detail = record.get("detail") or {}
                estimated = detail.get("estimated")
                estimated = estimated if isinstance(estimated, Mapping) else {}
                phase = estimated.get("phase", detail.get("phase"))
                if phase is None or str(phase).upper() == str(true_phase).upper():
                    phase_matches.append(record)
            matches = phase_matches
        if not matches:
            problems.append("hif_localization_mismatch")

    unbalance_keys = (
        "true_three_phase_unbalance_errors",
        "true_unbalance_errors",
        "true_imbalance_errors",
    )
    for key in unbalance_keys:
        for item in truth.get(key) or []:
            checked += 1
            if not any(
                record.get("family") == "three_phase_unbalance" for record in records
            ):
                problems.append("three_phase_unbalance_explanation_missing")

    return {
        "checked_diagnostic_faults": checked,
        "diagnostic_truth_matched": not problems,
        "problems": problems,
    }


def _scenario_groups(scenario: Mapping[str, Any]) -> dict[str, Any]:
    execution = scenario.get("execution")
    execution = execution if isinstance(execution, Mapping) else {}
    grouping = scenario.get("grouping")
    grouping = grouping if isinstance(grouping, Mapping) else {}
    metadata = execution.get("metadata", scenario.get("metadata"))
    metadata = metadata if isinstance(metadata, Mapping) else {}

    def first(*keys: str, default: Any = "unknown") -> Any:
        for key in keys:
            if grouping.get(key) is not None:
                return grouping[key]
            if scenario.get(key) is not None:
                return scenario[key]
            if execution.get(key) is not None:
                return execution[key]
            if metadata.get(key) is not None:
                return metadata[key]
        return default

    cardinality = first("error_cardinality", "cardinality", default=None)
    if cardinality is None:
        truth = _scenario_truth(scenario)
        counted_keys = [
            key
            for key, value in truth.items()
            if key.startswith("true_")
            and key.endswith("_errors")
            and isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
        ]
        cardinality = sum(len(truth[key]) for key in counted_keys)
        if not counted_keys and not truth.get("truth_complete"):
            cardinality = "unknown"
    case = first("case_id", "network_case", "case", "case_path")
    if isinstance(case, Mapping):
        case = case.get("case_id", case.get("case_path", _stable_hash(case)[:12]))
    scenario_id = _scenario_id(scenario, 0)
    return {
        "family": str(first("scenario_family", "error_family", "family")),
        "cardinality": int(cardinality)
        if isinstance(cardinality, (int, float)) and not isinstance(cardinality, bool)
        else str(cardinality),
        "case": str(case),
        "split": str(first("split", "dataset_split")),
        "source_tier": str(first("source_tier", "data_source_tier")),
        "physical_root": str(
            first(
                "physical_root_fingerprint",
                "physical_root",
                "root_scenario_id",
                default=scenario_id,
            )
        ),
    }


def _resolve_cost_label(
    resolver: ToolCostResolver | None,
    *,
    scenario: Mapping[str, Any],
    suite: str,
    step: int,
    observation: Mapping[str, Any],
    action: Mapping[str, Any],
    tool_output: Mapping[str, Any],
    oracle_state: Any,
) -> Mapping[str, Any] | None:
    context = {
        "scenario": copy.deepcopy(dict(scenario)),
        "suite": suite,
        "step": step,
        "observation": copy.deepcopy(dict(observation)),
        "action": copy.deepcopy(dict(action)),
        "tool_output": copy.deepcopy(dict(tool_output)),
        "oracle_state": copy.deepcopy(oracle_state),
    }
    if resolver is not None:
        label = resolver(context)
        if label is not None and not isinstance(label, Mapping):
            raise TypeError("tool_cost_resolver must return a mapping or None.")
        return _canonical_cost_label(label) if isinstance(label, Mapping) else None

    label_scenario: Mapping[str, Any] = scenario
    if _has_partition_marker(scenario):
        _, audit_partition, _ = _partitioned_scenario_parts(scenario)
        label_scenario = audit_partition
    has_source, source = _normalized_mapping_value(
        label_scenario, "evaluation_labels", label="audit cost labels"
    )
    if not has_source:
        has_source, source = _normalized_mapping_value(
            label_scenario, "tool_cost_labels", label="audit cost labels"
        )
    _, label_metadata = _normalized_mapping_value(
        label_scenario, "metadata", label="audit cost labels"
    )
    if not has_source and isinstance(label_metadata, Mapping):
        has_source, source = _normalized_mapping_value(
            label_metadata, "evaluation_labels", label="audit metadata cost labels"
        )
        if not has_source:
            has_source, source = _normalized_mapping_value(
                label_metadata,
                "tool_cost_labels",
                label="audit metadata cost labels",
            )
    direct_label_keys = {
        "action_costs",
        "costs",
        "chosen_cost",
        "action_cost",
        "executed_cost",
        "best_cost",
        "minimum_cost",
        "min_cost",
        "optimal_cost",
        "expert_cost",
        "preferred_action",
    }
    if not has_source and any(
        _normalized_key(key) in direct_label_keys for key in label_scenario
    ):
        source = label_scenario
        has_source = True
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        label = source[step] if step < len(source) else None
    elif isinstance(source, Mapping):
        label = source.get(step, source.get(str(step)))
        if label is None and any(
            _normalized_key(key) in direct_label_keys for key in source
        ):
            label = source
    else:
        label = None
    return _canonical_cost_label(label) if isinstance(label, Mapping) else None


def _canonical_cost_label(label: Mapping[str, Any]) -> dict[str, Any]:
    canonical_keys = {
        "action_costs",
        "costs",
        "chosen_cost",
        "action_cost",
        "executed_cost",
        "cost",
        "best_cost",
        "minimum_cost",
        "min_cost",
        "optimal_cost",
        "expert_cost",
        "preferred_action",
    }
    normalized: dict[str, Any] = {}
    for raw_key, value in label.items():
        candidate = _normalized_key(raw_key)
        key = candidate if candidate in canonical_keys else str(raw_key)
        copied = copy.deepcopy(value)
        if key in normalized and normalized[key] != copied:
            raise ValueError(f"conflicting cost-label field {key!r}")
        normalized[key] = copied
    return normalized


def _tool_regret(
    label: Mapping[str, Any] | None, action: Mapping[str, Any]
) -> float | None:
    if not isinstance(label, Mapping):
        return None

    chosen = _first_number(
        label.get("chosen_cost"),
        label.get("action_cost"),
        label.get("executed_cost"),
        label.get("cost"),
    )
    best = _first_number(
        label.get("best_cost"),
        label.get("minimum_cost"),
        label.get("min_cost"),
        label.get("optimal_cost"),
        label.get("expert_cost"),
    )
    costs = label.get("action_costs", label.get("costs"))
    if isinstance(costs, Mapping):
        numeric_costs = {
            str(key): float(value)
            for key, value in costs.items()
            if _is_finite_number(value)
        }
        signature = action_signature(action)
        tool = str(action.get("tool"))
        chosen = numeric_costs.get(signature, numeric_costs.get(tool, chosen))
        if numeric_costs:
            best = min(numeric_costs.values()) if best is None else best

    if chosen is not None and best is not None:
        return max(0.0, chosen - best)

    preferred = label.get("preferred_action")
    margin = _first_number(label.get("cost_margin"), label.get("margin"))
    if preferred is not None and margin is not None:
        preferred_action = safe_normalize_action(preferred)
        return 0.0 if preferred_action == dict(action) else max(0.0, margin)
    return None


def _first_number(*values: Any) -> float | None:
    for value in values:
        if _is_finite_number(value):
            return float(value)
    return None


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _rate(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


__all__ = [
    "ClosedLoopRolloutEvaluator",
    "DEFAULT_SCORE_WEIGHTS",
    "EVALUATION_SUITES",
    "RECOVERY_STRESS_SUITES",
    "RECOVERY_STRESS_SUITE_TO_STRATUM",
    "EpisodeEvaluation",
    "EvaluationResult",
    "RecoveryMetrics",
    "STUDY_EVALUATION_SCHEMA_VERSION",
    "STUDY_OBJECTIVE_ACTION_ASSESSMENT_CONTRACT",
    "STUDY_OBJECTIVE_EPISODE_EVIDENCE_CONTRACT",
    "STUDY_OBJECTIVE_TOOL_EVIDENCE_CONTRACT",
    "STUDY_POLICY_HISTORY_WINDOW",
    "evaluate_rollout_suites",
    "fingerprint_evaluation_suites",
    "load_evaluation_suites",
    "make_evaluation_result",
    "objective_recovery_action_assessment",
    "objective_tool_evidence",
    "policy_payload_leakage_paths",
    "recovery_score",
    "privileged_execution_paths",
    "strip_offline_truth",
    "summarize_episode_evaluations",
    "trace_progress_advanced",
    "trace_progress_evidence",
    "study_objective_episode_evidence_marker",
    "validate_release_scenario_suites",
]
