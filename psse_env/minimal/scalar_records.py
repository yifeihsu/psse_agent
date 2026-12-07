"""Strict serialization boundary for scalar-return training.

The only terminal supervision in this format is a finite scalar return. Execution
flags describe whether a replay completed normally. Observable tables are typed
separately from supervision. This schema checks field membership, never threshold
values, tool preferences or which action to train. It fails closed on new fields.
"""

from __future__ import annotations

import math
from typing import Mapping

from psse_env.minimal.actions import tool_schemas
from psse_env.minimal.env import (
    CONTRACT,
    ESTIMATE_SUMMARY_KEYS,
    SUBSTATION_SUMMARY_KEYS,
)
from psse_env.minimal.observation import (
    BUS_COLUMNS,
    LINE_COLUMNS,
    METER_COLUMNS,
    BREAKER_COLUMNS,
)

SCALAR_FORK_CONTRACT = "minimal_scalar_forks_v1"


def _fields(*names, **nested):
    return {**dict.fromkeys(names), **nested}


# The schema checks the union of argument keys across the offered interface.
# Action syntax and round-trip checks are performed by the normal renderer.
_ARGUMENTS = _fields(
    *(
        key
        for breakers in (True, False)
        for spec in tool_schemas(breakers=breakers)
        for key in spec["function"]["parameters"]["properties"]
    )
)
_CALL = _fields("tool", arguments=_ARGUMENTS)
_SUB = _fields(
    *SUBSTATION_SUMMARY_KEYS, breakers=[_fields(*BREAKER_COLUMNS, "flip_converged")]
)
_ESTIMATE = _fields(
    *ESTIMATE_SUMMARY_KEYS,
    buses=[_fields(*BUS_COLUMNS)],
    lines=[_fields(*LINE_COLUMNS, "xfmr", "out")],
    meters=[_fields(*METER_COLUMNS, "sigma")],
)
_RESULT = _fields(
    "status",
    "error_code",
    "error_detail",
    "from_version",
    "to_version",
    "modification",
    "version",
    "view",
    "outcome",
    substation=_SUB,
)
_CHANGE = _fields(
    "object",
    "line",
    "meter",
    "breaker",
    "field",
    "before",
    "after",
    "buses_before",
    "buses_after",
    "measurements_before",
    "measurements_after",
)
_OBSERVATION = _fields(
    "contract",
    "breaker_model",
    "current_version",
    budget=_fields("used", "remaining", "limit"),
    versions=[
        _fields("version", "parent", "in_effect", estimate=_ESTIMATE, substation=_SUB)
    ],
    history=[_fields("step", "version", action=_CALL, result=_RESULT)],
    modifications=[
        _fields(
            "id",
            "step",
            "tool",
            "in_effect",
            "from_version",
            "to_version",
            arguments=_ARGUMENTS,
            changes=[_CHANGE],
            report=_fields("affected_planning_buses", "breaker_effect", "iterations"),
        )
    ],
)
_STEP = _fields(
    "step", "status", "state_digest", "prompt_digest", "state_beam_rank", action=_CALL
)
_BRANCH = _fields(
    "state",
    "branch_index",
    "status",
    "executed",
    "noop",
    "natural",
    "return",
    "arguments",
    "sample",
    "beam_rank",
    "state_beam_rank",
    "prefix_canonical",
    "forced_prefix_tokens",
    "forced_prefix_ids",
    "drifted_at",
    "stopped_early",
    "generation_truncated",
    action=_CALL,
)
_RECORD = _fields(
    "contract",
    "scenario_id",
    "states",
    own=_fields("return", "natural", steps=[_STEP]),
    branches=[_BRANCH],
)


def _check(value, schema, path):
    if schema is None:
        # Primitive fields can hold vectors (e.g. meter IDs), never arbitrary maps.
        values = value if isinstance(value, list) else (value,)
        if any(
            item is not None and type(item) not in (str, int, float, bool)
            for item in values
        ):
            raise ValueError(f"{path}: unexpected structured value")
    elif isinstance(schema, list):
        if not isinstance(value, list):
            raise ValueError(f"{path}: expected list")
        for i, item in enumerate(value):
            _check(item, schema[0], f"{path}[{i}]")
    else:
        if not isinstance(value, Mapping) or set(value) - set(schema):
            extra = (
                sorted(set(value) - set(schema))
                if isinstance(value, Mapping)
                else type(value).__name__
            )
            raise ValueError(f"{path}: unexpected fields or type {extra}")
        for key, item in value.items():
            _check(item, schema[key], path + "." + key)


def validate_call(action):
    _check(action, _CALL, "sampled action")


def validate_observation(obs):
    """Accept an exact environment view or its complete-history model wrapper."""
    if not isinstance(obs, Mapping) or obs.get("contract") != CONTRACT:
        raise ValueError("expected minimal environment observation")
    view = dict(obs)
    if "history_record" in view and view.pop("history_record") != {
        "contract": "complete_history_v1"
    }:
        raise ValueError("unexpected history_record")
    if set(view) != set(_OBSERVATION):
        raise ValueError(
            f"unexpected observation inventory: {sorted(set(view) ^ set(_OBSERVATION))}"
        )
    _check(view, _OBSERVATION, "observation")


def _require_return(item):
    v = item.get("return")
    if (
        type(v) not in (int, float)
        or not math.isfinite(v)
        or type(item.get("natural")) is not bool
    ):
        raise ValueError("expected finite scalar return and explicit completion flag")


def validate_payload(payload):
    """Check closed field sets, unique state identities and complete observation inventory."""
    if set(payload) != {"case", "record", "observations"}:
        raise ValueError("unexpected scalar fork payload fields")
    r, obs = payload["record"], payload["observations"]
    if (
        r.get("contract") != SCALAR_FORK_CONTRACT
        or r.get("scenario_id") != payload["case"]
    ):
        raise ValueError("wrong scalar fork contract or case")
    _check(r, _RECORD, "record")
    own = r["own"]
    _require_return(own)
    if r["states"] != len(own["steps"]) or set(obs) != {
        str(i) for i in range(r["states"])
    }:
        raise ValueError("incomplete scalar fork state inventory")
    for i, step in enumerate(own["steps"]):
        if step["step"] != i + 1:
            raise ValueError("wrong scalar fork step index")
        validate_observation(obs[str(i)])
    for j, branch in enumerate(r["branches"]):
        if branch["branch_index"] != j or not 0 <= branch["state"] < r["states"]:
            raise ValueError("invalid scalar fork branch index or state")
        if branch["status"] == "ran":
            _require_return(branch)
            if (
                type(branch.get("executed")) is not bool
                or type(branch.get("noop")) is not bool
            ):
                raise ValueError("missing scalar fork execution flags")
