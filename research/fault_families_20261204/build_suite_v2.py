"""IEEE 14 suites of every class in one form for ``minimal_env_v2``, with the checks each case is put through.

    python -m research.fault_families_20261204.build_suite_v2 --split dev --output-dir output/<name> --workers 24

Classes (``audit.compound.class``; ``psse_env.providers.disturbance_cases.suite_classes``):

* the 14 compound classes of ``minimal_env_v1``;
* ``hif``, ``unbalance``, ``harmonic``: one physical disturbance; ``meter_*``: beside one gross meter error;
* ``rx_hif_same_line``, ``rx_hif_shared_bus``, ``rx_hif_distant``, ``rx_unbalance``, ``rx_harmonic``: beside a
  stale line impedance;
* ``cb_hif``, ``cb_unbalance``, ``cb_harmonic``: beside a breaker whose reported status is wrong;
* ``hif_unbalance``, ``hif_harmonic``, ``unbalance_harmonic``: two disturbances;
* ``no_error``: nothing wrong and no alarm.

Every class is drawn by the compound generator on the true network of the case (stale lines at their true values,
breakers at their true statuses); a disturbance is solved on that network and laid over its telemetry
(``disturbance_cases``).  A fault's line, phase, position and resistance and an unbalanced load's bus and phase
shares are labels read from a corpus file: ``--split`` names the files and the seed, so no label and no draw is
shared between the train, dev and test suites.  Within one suite a label is used at most once per class and may
appear in several classes.

The three-phase model a fault or an unbalanced load is solved in has a reactance to the negative sequence at
every unit and loads of constant impedance (``--three-phase-model``; ``three_phase_cases``).  The phasors and the
spectra of a case are read at every node of the substation model, so the two views have a row for every bus of
the operator's model as it stands, and a load or a source is looked up on the bus that holds it then
(``truth.bus_of_load``).

Every drawn case is put through the true diagnosis in the environment (``truth_pass``).  Two outcomes are kept
apart.  A case whose errors the true diagnosis does repair, by the terminal score, while the estimate still
alarms at the level the generator admits cases at, is not admitted: nothing in it says when the work is done.
It goes to ``not_admitted/`` with its record, never silently away.  A case the true diagnosis cannot repair
with the tools there are stays in the suite, marked ``truth_pass.solved = false``: it is reported as a
failure of every arm and is left out of the solvable set, as in the ``minimal_env_v1`` suites.
For every case the builder also records what the views show of the true object and the size of the prompt
(``gates.jsonl``); with ``--wrong-locations`` whether a wrong location clears the estimate as well; with
``--order-sweep N`` what every order of the true corrections ends in (at most N orders per case); and with
``--null-identity K``, for K cases of every shard, that a disturbance of no size leaves the case's undisturbed
state as it is (``null_identity.jsonl``).

Each shard's result is stored under ``shards/`` as it finishes.  After a failure, ``--resume`` on the same
command reads the stored shards and builds only the others; use it only when the code that makes a case has
not changed in a way that would change the stored shards.  Without ``--resume`` the stored shards are discarded.

Nothing here is read by the environment or by a policy.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LABELS_DIR = REPO_ROOT / "output" / "ff_v2_corpora"
#: Per split: the seed of its draws, the corpus folders its labels are read from (``make_label_corpora.py`` writes
#: them, with the rows named here), and the cases asked per class.
SPLITS: dict[str, dict[str, Any]] = {
    "train": {"seed": 20261205, "hif": "hif69_train_20261205", "unbalance": "unbalance_train_20261205", "per_class": 96,
              "hif_rows": 1200, "unbalance_rows": 1500},
    "dev": {"seed": 20261206, "hif": "hif69_dev_20261206", "unbalance": "unbalance_dev_20261206", "per_class": 24,
            "hif_rows": 400, "unbalance_rows": 500},
    "test": {"seed": 20261207, "hif": "hif69_test_20261207", "unbalance": "unbalance_test_20261207", "per_class": 24,
             "hif_rows": 400, "unbalance_rows": 500},
}
SUITE_CONTRACT = "fault_families_suite_v2"
SHARD_SIZE = 12
PROMPT_SAMPLES = 3
ATTEMPTS_PER_CASE = 30
DISTURBANCE_KINDS = ("hif", "unbalance", "harmonic_source")
LABEL_KIND = {"hif": "hif", "unbalance": "unbalance"}
#: The corrections of the errors a case holds beside its disturbances.
MODEL_TOOLS = ("correct_topology", "correct_parameters", "correct_measurements")


def class_seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def describe(action: Mapping[str, Any]) -> str:
    """One correction as text: the tool and its arguments."""
    arguments = action.get("arguments") or {}
    return f"{action['tool']}(" + ", ".join(f"{key}={arguments[key]}" for key in sorted(arguments)) + ")"


# ---------------------------------------------------------------------------- what a case is put through


def _run(env: Any, envelope: Mapping[str, Any], actions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from psse_env.minimal.scoring import estimator_passes

    env.reset(envelope)
    statuses = []
    for action in actions:
        _observation, result = env.step(action)
        statuses.append(result.get("status"))
    return {"passes": bool(estimator_passes(env.estimate())), "statuses": statuses}


def estimate_record(estimate: Mapping[str, Any], *, alpha: float, residual_limit: float | None) -> dict[str, Any]:
    """An estimate against the environment's test and against the level the generator admits cases at.

    The environment tests the chi-square at 0.05 and the generator admits at 0.01 (``alpha``), so a state
    between the two fails the first and would not alarm at the second; that gap exists in every class.
    """
    from trace_protocol import chi2_threshold
    from psse_env.minimal.scoring import estimator_passes

    if not estimate.get("converged"):
        return {"converged": False, "passes": False, "alarms_at_admission_level": True}
    dof = max(1, int(estimate["chi_square_dof"]))
    limit = float(chi2_threshold(dof, float(alpha)))
    alarms = float(estimate["chi_square"]) >= limit or (
        residual_limit is not None and float(estimate["max_residual"]) >= float(residual_limit))
    return {"converged": True, "chi_square": float(estimate["chi_square"]), "dof": dof,
            "max_residual": float(estimate["max_residual"]), "passes": bool(estimator_passes(estimate)),
            "admission_chi_square_limit": limit, "alarms_at_admission_level": bool(alarms)}


def final_estimate(env: Any, envelope: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], *, alpha: float,
                   residual_limit: float | None) -> dict[str, Any]:
    """The estimate of the state a sequence of actions ends in (``finish`` left out)."""
    env.reset(envelope)
    for action in actions:
        if action["tool"] == "finish":
            break
        env.step(copy.deepcopy(dict(action)))
    return estimate_record(env.estimate(), alpha=alpha, residual_limit=residual_limit)


def performed(built: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The actions of a truth pass as it made them: its looks, each location on the bus that held the load or the
    source then, a correction made again after the disturbance terms were in effect, and ``finish`` last."""
    return [copy.deepcopy(dict(step["action"])) for step in built["steps"]]


def _rank(values: Sequence[float], position: int, *, largest: bool) -> int:
    """1-based rank of one entry; ties count against it."""
    mine = values[position]
    return 1 + sum(1 for index, value in enumerate(values) if index != position and (value >= mine if largest else value <= mine))


#: The columns of the two views that are zero, up to sensor noise, wherever the network is balanced and free of
#: distortion.  Their largest entry per case is recorded, so that the cases a disturbance does not touch can be
#: compared across classes (``gates_v2``, the leak audit).
QUIET_BUS_COLUMNS = ("v0", "v2", "p2", "p0")
QUIET_LINE_COLUMNS = ("s0", "s2", "f0", "f2", "t0", "t2")


def view_ranks(env: Any, envelope: Mapping[str, Any], atoms: Sequence[Mapping[str, Any]],
               first: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Where the true object stands in the columns of the two views at the first state.

    With ``first``, the corrections of the case's other errors: the same after they are applied.  Either table
    has a row for every bus of the operator's model as it stands, and the spectra's one-source fit goes through
    that model's network, so a wrong line or breaker can move both.  A load or a source is looked up on the bus
    that holds it in that model (``row_bus``): after a breaker correction that splits its bus, one of the two.
    """
    from psse_env.minimal import truth
    from psse_env.minimal.actions import VIEW_BREAKERS, VIEW_PHASORS, VIEW_SPECTRA

    env.reset(envelope)
    statuses = []
    if first and env.breakers:
        env.step({"tool": "inspect", "arguments": {"view": VIEW_BREAKERS}})
    for action in first:
        _observation, result = env.step(dict(action))
        statuses.append(result.get("status"))
    env.step({"tool": "inspect", "arguments": {"view": VIEW_PHASORS}})
    observation, _result = env.step({"tool": "inspect", "arguments": {"view": VIEW_SPECTRA}})
    phasors, spectra = observation["views"][VIEW_PHASORS], observation["views"][VIEW_SPECTRA]
    lines, buses, fits = phasors["lines"], phasors["buses"], spectra["buses"]
    scores = [row["fit"] for row in fits if row.get("fit") is not None]
    out: dict[str, Any] = {
        "bus_rows": len(buses),
        "background": {**{f"max_{key}": max(abs(row[key]) for row in buses) for key in QUIET_BUS_COLUMNS},
                       **{f"max_{key}": max(abs(row[key]) for row in lines) for key in QUIET_LINE_COLUMNS},
                       "max_total": max(row["total"] for row in fits),
                       "min_fit": min(scores) if scores else None, "max_fit": max(scores) if scores else None},
    }
    if first:
        out["corrections"] = [describe(action) for action in first]
        out["statuses"] = statuses
    fault_ends = {int(row[key]) for atom in atoms if atom.get("kind") == "hif"
                  for row in lines if row["line"] == int(atom["line_index1"]) for key in ("from", "to")}
    for atom in atoms:
        if atom.get("kind") == "hif":
            position = next(index for index, row in enumerate(lines) if row["line"] == int(atom["line_index1"]))
            row = lines[position]
            phases = [row["sa"], row["sb"], row["sc"]]
            out["hif"] = {"line": row["line"], "phase": atom["phase"], "s0": row["s0"],
                          "line_rank_s0": _rank([item["s0"] for item in lines], position, largest=True),
                          "phase_rank": _rank(phases, "abc".index(str(atom["phase"]).lower()), largest=True),
                          "next_s0": sorted((item["s0"] for index, item in enumerate(lines) if index != position), reverse=True)[0]}
        elif atom.get("kind") == "unbalance":
            holder = truth.bus_of_load(env, int(atom["bus"]))
            position = next((index for index, row in enumerate(buses) if row["bus"] == holder), None)
            out["unbalance"] = {"bus": int(atom["bus"]), "row_bus": holder}
            if position is None:
                continue      # the bus that holds the load has no row: counted by the gates
            signed, zero = [row["p2"] for row in buses], [row["p0"] for row in buses]
            out["unbalance"].update({
                "p2": signed[position], "p0": zero[position], "v2": buses[position]["v2"],
                "bus_rank_p2": _rank(signed, position, largest=True), "bus_rank_p0": _rank(zero, position, largest=True),
                "bus_rank_v2": _rank([row["v2"] for row in buses], position, largest=True),
                "next_p2": sorted((value for index, value in enumerate(signed) if index != position), reverse=True)[0],
                "first_bus_p2": int(buses[int(np.argmax(signed))]["bus"]), "first_bus_p0": int(buses[int(np.argmax(zero))]["bus"])})
            if fault_ends:
                out["unbalance"]["first_bus_p2_at_fault_end"] = out["unbalance"]["first_bus_p2"] in fault_ends
        elif atom.get("kind") == "harmonic_source":
            holder = truth.bus_of_load(env, int(atom["bus"]))
            scored = [(index, row) for index, row in enumerate(fits) if row.get("fit") is not None]
            position = next((rank for rank, (_index, row) in enumerate(scored) if row["bus"] == holder), None)
            values = [row["fit"] for _index, row in scored]
            total_at = next((index for index, row in enumerate(fits) if row["bus"] == holder), None)
            out["harmonic"] = {"bus": int(atom["bus"]), "row_bus": holder,
                               "bus_rank_fit": None if position is None else _rank(values, position, largest=False),
                               "fit": None if position is None else values[position],
                               "next_fit": None if position is None else sorted(value for rank, value in enumerate(values) if rank != position)[0],
                               "first_bus_fit": int(scored[int(np.argmin(values))][1]["bus"]) if scored else None,
                               "bus_rank_total": None if total_at is None else _rank([row["total"] for row in fits], total_at, largest=True)}
    return out


def located_rows(steps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """For every bus a path locates a load or a source at: was it a row of the table the action was chosen on?"""
    out = []
    for step in steps:
        action = step["action"]
        view = {"locate_unbalance": "phasors", "locate_harmonic_source": "spectra"}.get(action["tool"])
        if view is None:
            continue
        shown = ((step.get("observation") or {}).get("views") or {}).get(view)
        bus = int(action["arguments"]["bus"])
        out.append({"tool": action["tool"], "bus": bus,
                    "in_table": None if shown is None else bus in [int(row["bus"]) for row in shown.get("buses") or []]})
    return out


def wrong_locations(env: Any, envelope: Mapping[str, Any], atoms: Sequence[Mapping[str, Any]], case14: Mapping[str, Any]) -> dict[str, Any] | None:
    """Does the estimate clear with the reduction alone, and with the disturbance located somewhere else?

    For a case with one disturbance and nothing else wrong.  Every other bus is tried, or every other line that
    can carry a fault and the two other phases of the true line.
    """
    kinds = [atom.get("kind") for atom in atoms]
    if len(atoms) != 1 or kinds[0] not in DISTURBANCE_KINDS:
        return None
    atom = atoms[0]
    source = "spectra" if kinds[0] == "harmonic_source" else "phasors"
    reduce = {"tool": "reduce_readings", "arguments": {"source": source}}
    branch = np.asarray(case14["branch"], dtype=float)
    if kinds[0] == "hif":
        line, phase = int(atom["line_index1"]), str(atom["phase"]).lower()
        true = {"tool": "locate_hif", "arguments": {"line": line, "phase": phase}}
        others = [{"tool": "locate_hif", "arguments": {"line": line, "phase": other}} for other in "abc" if other != phase]
        others += [{"tool": "locate_hif", "arguments": {"line": row0 + 1, "phase": phase}} for row0 in range(branch.shape[0])
                   if row0 + 1 != line and branch[row0, 8] == 0.0]
    else:
        tool = "locate_unbalance" if kinds[0] == "unbalance" else "locate_harmonic_source"
        true = {"tool": tool, "arguments": {"bus": int(atom["bus"])}}
        others = [{"tool": tool, "arguments": {"bus": bus}} for bus in range(1, branch[:, :2].astype(int).max() + 1) if bus != int(atom["bus"])]
    out: dict[str, Any] = {
        "nothing": _run(env, envelope, [])["passes"],
        "reduction_alone": _run(env, envelope, [reduce])["passes"],
        "true_location": _run(env, envelope, [reduce, true])["passes"],
        "true_location_without_reduction": _run(env, envelope, [true])["passes"],
        "tested": 0, "refused": 0, "also_clear": [],
    }
    for action in others:
        run = _run(env, envelope, [reduce, action])
        if run["statuses"][-1] != "ok":
            out["refused"] += 1
            continue
        out["tested"] += 1
        if run["passes"]:
            out["also_clear"].append(action["arguments"])
    return out


def prompt_sizes(env: Any, envelope: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], keep_text: bool) -> dict[str, Any]:
    """Characters of the prompt at the first state, with both views shown, and at the end of the true diagnosis.

    ``actions``: the truth pass's own (``performed``).  Its end is measured twice, each time with the phasors and
    the spectra shown first: after its corrections alone, and after all of its actions (its looks included) and a
    look at the breakers at the last version.  A prompt holds the tables of the last two versions in full, and
    the breaker table inside the version it was read at, so the second is the largest prompt on that path: the
    three views and two versions' tables.
    """
    from psse_env.minimal import observation as view

    def size(observation: Mapping[str, Any]) -> dict[str, Any]:
        texts = {"system": view.system_prompt(observation), "tools": json.dumps(view.tools(observation), sort_keys=True),
                 "user": view.user_text(observation)}
        entry: dict[str, Any] = {key: len(text) for key, text in texts.items()}
        if keep_text:
            entry["text"] = {"system": texts["system"], "user": texts["user"], "tools": view.tools(observation)}
        return entry

    def both_views() -> Mapping[str, Any]:
        env.reset(envelope)
        env.step({"tool": "inspect", "arguments": {"view": "phasors"}})
        return env.step({"tool": "inspect", "arguments": {"view": "spectra"}})[0]

    def end(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        last = both_views()
        for action in steps:
            if env.done:
                break
            last, _result = env.step(copy.deepcopy(dict(action)))
        return size(last)

    out = {"first": size(env.reset(envelope)), "both_views": size(both_views())}
    acted = [action for action in actions if action["tool"] != "finish"]
    out["after_true_diagnosis_with_both_views"] = end([action for action in acted if action["tool"] != "inspect"])
    breakers = [{"tool": "inspect", "arguments": {"view": "breakers"}}] if env.breakers else []
    out["end_of_true_diagnosis_with_every_view"] = end(acted + breakers)
    return out


def order_sweep(make_env: Any, envelope: Mapping[str, Any], corrections: Sequence[Mapping[str, Any]], limit: int,
                *, alpha: float, residual_limit: float | None) -> list[dict[str, Any]]:
    """What every order of the true corrections ends in, at most ``limit`` orders (the default order first)."""
    from psse_env.minimal import truth

    out = []
    for order in truth.orders(corrections, int(limit)):
        env = make_env()
        built = truth.run_order(env, envelope, order)
        final = estimate_record(env.estimate(), alpha=alpha, residual_limit=residual_limit)
        out.append({"order": [describe(action) for action in order], "tools": [action["tool"] for action in order],
                    "solved": bool(built["solved"]), "estimate_passes": bool(final["passes"]),
                    "alarms_at_admission_level": bool(final["alarms_at_admission_level"]),
                    "failed_corrections": len(built["failed_corrections"]), "actions": len(built["steps"])})
    return out


def null_identity(cases: Any, envelope: Mapping[str, Any]) -> dict[str, Any]:
    """A disturbance of no size on the case's own true network: how far it moves the undisturbed state.

    A fault of a billion per unit at the place of the case's own fault (a drawn one where it has none), an
    unbalanced load with equal phase shares at its own bus, a harmonic source of zero distortion at its own bus.
    """
    from psse_env.providers.disturbance_cases import scene_gap
    from psse_env.providers.scenario_generator import HARMONIC_SOURCE_CANDIDATES, ScenarioRejected

    record = envelope["audit"]["compound"]
    atoms = list(record["atoms"])
    rng = np.random.default_rng(class_seed(cases.seed, f"null:{envelope['execution']['scenario_id']}"))
    out: dict[str, Any] = {"scenario_id": envelope["execution"]["scenario_id"], "class": record["class"]}
    try:
        base = cases.compound_scene(record["load_scale"], [atom for atom in atoms if atom.get("kind") in {"parameter", "breaker"}])
    except ScenarioRejected as rejection:
        return {**out, "refused": rejection.reason}
    fault = next((atom for atom in atoms if atom.get("kind") == "hif"), None)
    load = next((atom for atom in atoms if atom.get("kind") == "unbalance"), None)
    source = next((atom for atom in atoms if atom.get("kind") == "harmonic_source"), None)
    plans = {
        "hif": {"fault": {"branch_row0": int(fault["branch_row0"]) if fault else int(rng.integers(0, 7)),
                          "phase": str(fault["phase"]).upper() if fault else str(rng.choice(["A", "B", "C"])),
                          "position": float(fault["position"]) if fault else float(rng.uniform(0.05, 0.95)), "resistance_pu": 1e9}},
        "unbalance": {"unbalance": {"bus": int(load["bus"]) if load else int(rng.choice([2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14])),
                                    "fractions": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)}},
        "harmonic": {"harmonic": {"bus": int(source["bus"]) if source else int(rng.choice(HARMONIC_SOURCE_CANDIDATES)),
                                  "thd": 0.0, "seed": int(rng.integers(2**31 - 1))}},
    }
    for kind, plan in plans.items():
        try:
            gap = scene_gap(cases.disturbed(base, **plan), base)
        except ScenarioRejected as rejection:
            out[kind] = {"refused": rejection.reason}
            continue
        out[kind] = {"readings": max(value for key, value in gap.items() if not key.startswith(("phasor", "spectra"))),
                     "phasors": max(gap["phasor_voltage"], gap["phasor_current"]), "spectra": gap["spectra"]}
    return out


# ---------------------------------------------------------------------------- workers


def build_shard(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: draw the cases of one shard of one class and put each through the checks."""
    from psse_env.minimal import truth
    from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv
    from psse_env.minimal.kernel import NumericalKernel
    from psse_env.providers.disturbance_cases import MODEL_MACHINES, UniformCases, read_labels, suite_classes
    from research.compound_errors.build_suite import envelope_of

    started = time.perf_counter()
    name, seed = str(payload["class"]), int(payload["seed"])
    cases = UniformCases(seed=seed, derived_case_dir=str(payload["derived_case_dir"]),
                         three_phase_model=str(payload.get("three_phase_model") or MODEL_MACHINES))
    kernel = NumericalKernel(derived_case_dir=str(payload["derived_case_dir"]))
    given: dict[str, int] = {}
    for kind, source in (payload.get("labels") or {}).items():
        rows = read_labels(source["path"], kind, corpus=source["corpus"])
        order = np.random.default_rng(int(source["seed"])).permutation(len(rows))
        cases.labels[kind] = [rows[int(position)] for position in order][int(source["shard"])::int(source["shards"])]
        given[kind] = len(cases.labels[kind])

    def env() -> Any:
        return MinimalDiagnosisEnv(kernel, contract=CONTRACT_V2)

    asked = int(payload["count"])
    roots = cases.cases(suite_classes()[name], asked, first_index=int(payload["first_index"]),
                        attempts_per_case=int(payload.get("attempts_per_case", ATTEMPTS_PER_CASE)))
    alpha, residual_limit = float(cases.generator.chi2_alpha), cases.generator.normalized_residual_threshold
    rows, not_admitted, records, identity = [], [], [], []
    for position, root in enumerate(roots):
        envelope = envelope_of(root)
        compound = envelope["audit"]["compound"]
        atoms = list(compound["atoms"])
        built = truth.build_success(envelope, env())
        score = built["score"]
        acted = performed(built)      # the planned order names a load by its planning bus and holds no second fit
        final = final_estimate(env(), envelope, acted, alpha=alpha, residual_limit=residual_limit)
        admitted = not (bool(built["solved"]) and final["alarms_at_admission_level"])
        record: dict[str, Any] = {
            "scenario_id": envelope["execution"]["scenario_id"], "class": name, "load_scale": compound["load_scale"],
            "source": compound.get("source"),
            "atoms": [{key: atom[key] for key in ("kind", "line_index1", "branch_row0", "phase", "bus", "index", "cb_name", "position",
                                                    "resistance_ohm", "fractions", "thd", "physical_effect", "r_factor", "x_factor")
                       if key in atom} for atom in atoms],
            "relations": [{key: item[key] for key in ("kinds", "relation", "bus_distance") if key in item}
                          for item in compound.get("relations") or [] if "relation" in item],
            "detection": compound.get("detection"),
            "truth_pass": {
                "solved": bool(built["solved"]), "strict": bool(score["strict"]["solved"]),
                "estimator_passes": bool(score["estimator_passes"]), "actions": len(built["steps"]),
                "order": [describe(action) for action in built["order"]], "tools": [action["tool"] for action in built["order"]],
                "orders_tried": built["orders_tried"], "orders_available": built["orders_available"],
                "failed_corrections": [{"action": describe(item["action"]), "error_code": item.get("error_code")}
                                       for item in built["failed_corrections"]],
                "refits": [describe(action) for action in built.get("refits") or []],
                "looks": [str(step["action"]["arguments"].get("view")) for step in built["steps"] if step["action"]["tool"] == "inspect"],
                "skipped_looks": int(built["skipped_looks"]), "located_rows": located_rows(built["steps"]),
                "errors": [{key: item[key] for key in ("kind", "line", "bus", "breaker", "meter", "repaired", "located", "fitted",
                                                        "reduction_in_effect", "position_error", "not_applicable") if key in item}
                           for item in score["physical"]["errors"]],
                "damage": score["physical"]["damage"], "final": final,
            },
            "admitted": admitted,
        }
        disturbances = [atom for atom in atoms if atom.get("kind") in DISTURBANCE_KINDS]
        record["views"] = view_ranks(env(), envelope, disturbances)
        others = [action for action in built["truth_corrections"] if action["tool"] in MODEL_TOOLS]
        if others and disturbances:
            record["views_after_corrections"] = view_ranks(env(), envelope, disturbances, first=others)
        if payload.get("wrong_locations"):
            record["wrong_locations"] = wrong_locations(env(), envelope, atoms, cases.case14)
        if int(payload.get("order_sweep") or 0) > 0 and len(built["truth_corrections"]) > 1:
            record["order_sweep"] = order_sweep(env, envelope, built["truth_corrections"], int(payload["order_sweep"]),
                                                alpha=alpha, residual_limit=residual_limit)
        record["prompt"] = prompt_sizes(env(), envelope, acted, keep_text=position < int(payload.get("prompt_samples", 0)))
        records.append(record)
        if position < int(payload.get("null_identity") or 0):
            identity.append(null_identity(cases, envelope))
        compound["truth_pass"] = {"solved": bool(built["solved"]), "order": record["truth_pass"]["order"],
                                  "estimate_passes": bool(final["passes"])}
        (rows if admitted else not_admitted).append(envelope)
    return {"class": name, "shard": int(payload["shard"]), "seed": seed, "asked": asked, "drawn": len(roots),
            "rows": rows, "not_admitted": not_admitted, "records": records, "null_identity": identity,
            "refused_by_reason": dict(Counter(entry["reason"] for entry in cases.skipped)),
            "labels_given": given, "labels_left": {kind: len(cases.labels[kind]) for kind in given},
            "seconds": round(time.perf_counter() - started, 1)}


def stored_shard(payload: Mapping[str, Any], folder: str, resume: bool) -> dict[str, Any]:
    """One shard's result, written to ``folder`` when it finishes and read from there on a resumed build."""
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    path = Path(folder) / f"{payload['class']}_{int(payload['shard']):03d}_{key}.json"
    if resume and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = json.loads(json.dumps(build_shard(payload)))
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    partial.replace(path)
    return result


def source_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_changes() -> list[str] | None:
    """Tracked files that differ from the commit, and untracked ones: empty when the suite is the commit's."""
    try:
        lines = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sorted(line[3:].strip() for line in lines if line.strip())


def shards_of(name: str, wanted: int, seed: int, derived: str, labels: Mapping[str, Mapping[str, str]],
              options: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The shards of one class: each has its own seed and its own part of the class's order of the labels."""
    from psse_env.providers.disturbance_cases import suite_classes

    kinds = [kind for kind in getattr(suite_classes()[name], "disturbances", ()) if kind in LABEL_KIND]
    count = int(wanted)
    starts = list(range(0, count, SHARD_SIZE))
    out = []
    for shard, start in enumerate(starts):
        out.append({"class": name, "derived_case_dir": derived, "shard": shard, "seed": class_seed(seed, f"{name}#{shard}"),
                    "first_index": 100000 * shard, "count": min(SHARD_SIZE, count - start), **options,
                    "labels": {kind: {**labels[kind], "seed": class_seed(seed, f"{name}:{kind}"), "shard": shard, "shards": len(starts)}
                               for kind in kinds}})
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from psse_env.providers import three_phase_cases
    from psse_env.providers.disturbance_cases import AUXILIARY_ROWS, MODEL_MACHINES, THREE_PHASE_MODELS, read_labels, suite_classes

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split", choices=sorted(SPLITS), default="dev")
    parser.add_argument("--seed", type=int, default=None, help="the seed of the draws (default: the split's)")
    parser.add_argument("--labels-dir", type=Path, default=LABELS_DIR, help="folder of the split's label corpora")
    parser.add_argument("--hif-labels", type=Path, default=None, help="a samples.jsonl of fault labels instead of the split's")
    parser.add_argument("--unbalance-labels", type=Path, default=None, help="a samples.jsonl of load labels instead of the split's")
    parser.add_argument("--per-class", type=int, default=None, help="cases asked per class (default: the split's)")
    parser.add_argument("--plan", default=None, help="JSON object class -> count, instead of --per-class for every class")
    parser.add_argument("--classes", nargs="*", default=None, help="restrict the plan to these classes")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wrong-locations", action="store_true", help="try every other location on the cases with one disturbance")
    parser.add_argument("--order-sweep", type=int, default=0, help="run up to this many orders of the true corrections per case")
    parser.add_argument("--null-identity", type=int, default=0, help="cases per shard checked with disturbances of no size")
    parser.add_argument("--resume", action="store_true", help="keep the shards already stored in the folder by the same command")
    parser.add_argument("--three-phase-model", choices=THREE_PHASE_MODELS, default=MODEL_MACHINES,
                        help="the model a fault or an unbalanced load is solved in (default: machines and impedance loads)")
    args = parser.parse_args(argv)

    split = SPLITS[args.split]
    seed = int(split["seed"] if args.seed is None else args.seed)
    classes = suite_classes()
    plan: dict[str, int] = ({name: int(split["per_class"] if args.per_class is None else args.per_class) for name in classes}
                            if not args.plan else {name: int(count) for name, count in json.loads(args.plan).items()})
    if args.classes is not None:
        plan = {name: plan[name] for name in args.classes}
    unknown = sorted(set(plan) - set(classes))
    if unknown:
        raise SystemExit(f"unknown classes: {unknown}")
    paths = {"hif": args.hif_labels or args.labels_dir / split["hif"] / "samples.jsonl",
             "unbalance": args.unbalance_labels or args.labels_dir / split["unbalance"] / "samples.jsonl"}
    labels = {kind: {"path": str(path.resolve()), "corpus": path.resolve().parent.name} for kind, path in paths.items()}
    pool = {kind: len(read_labels(source["path"], kind)) for kind, source in labels.items()}

    output = args.output_dir
    (output / "suite").mkdir(parents=True, exist_ok=True)
    (output / "not_admitted").mkdir(parents=True, exist_ok=True)
    derived = output / "derived_cases"
    derived.mkdir(parents=True, exist_ok=True)
    shards = output / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        for stale in shards.glob("*.json"):
            stale.unlink()
    options = {"wrong_locations": bool(args.wrong_locations), "order_sweep": int(args.order_sweep),
               "null_identity": int(args.null_identity), "prompt_samples": PROMPT_SAMPLES,
               "three_phase_model": str(args.three_phase_model)}
    payloads = [payload for name, wanted in plan.items() for payload in shards_of(name, wanted, seed, str(derived), labels, options)]
    for payload in payloads:      # prompt texts from the first shard of a class only
        if payload["shard"] != 0:
            payload["prompt_samples"] = 0
    print(f"[suite v2] split {args.split}, seed {seed}: {len(plan)} classes in {len(payloads)} shards, labels {pool}, "
          f"workers {args.workers}", flush=True)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []

    def take(result: Mapping[str, Any]) -> None:
        results.append(dict(result))
        print(json.dumps({key: result[key] for key in ("class", "shard", "asked", "drawn", "seconds", "refused_by_reason")}
                         | {"admitted": len(result["rows"]), "not_admitted": len(result["not_admitted"]),
                            "solvable": sum(bool(row["audit"]["compound"]["truth_pass"]["solved"]) for row in result["rows"])}),
              flush=True)

    failures: list[str] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool_executor:
            futures = [(payload, pool_executor.submit(stored_shard, payload, str(shards), args.resume)) for payload in payloads]
            for payload, future in futures:      # one failed shard does not lose the others
                try:
                    take(future.result())
                except Exception as error:  # reported below, with the build marked as failed
                    failures.append(f"{payload['class']} shard {payload['shard']}: {type(error).__name__}: {error}")
                    print(f"[suite v2] FAILED {failures[-1]}", flush=True)
    else:
        for payload in payloads:
            take(stored_shard(payload, str(shards), args.resume))
    if failures:
        raise SystemExit(f"{len(failures)} shards failed; nothing written but the finished shards. Fix and rerun with --resume.")

    results.sort(key=lambda item: (list(plan).index(item["class"]), item["shard"]))
    by_class: dict[str, dict[str, Any]] = {}
    ids: list[str] = []
    identity_rows: list[dict[str, Any]] = []
    with (output / "gates.jsonl").open("w", encoding="utf-8") as gates, (output / "prompts.jsonl").open("w", encoding="utf-8") as prompts:
        for name in plan:
            mine = [result for result in results if result["class"] == name]
            rows = [row for result in mine for row in result["rows"]]
            left_out = [row for result in mine for row in result["not_admitted"]]
            (output / "suite" / f"{name}.json").write_text(json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
            if left_out:
                (output / "not_admitted" / f"{name}.json").write_text(json.dumps(left_out, sort_keys=True, separators=(",", ":")) + "\n",
                                                                      encoding="utf-8")
            ids += [row["execution"]["scenario_id"] for row in rows + left_out]
            refused: Counter = Counter()
            used: Counter = Counter()
            for result in mine:
                refused.update(result["refused_by_reason"])
                identity_rows += result["null_identity"]
                for kind, given in result["labels_given"].items():
                    used[kind] += int(given) - int(result["labels_left"][kind])
                for record in result["records"]:
                    for stage_name, stage in record["prompt"].items():
                        text = stage.pop("text", None)
                        if text is not None:
                            prompts.write(json.dumps({"scenario_id": record["scenario_id"], "class": name, "stage": stage_name, **text},
                                                     sort_keys=True) + "\n")
                    gates.write(json.dumps(record, sort_keys=True) + "\n")
            by_class[name] = {"asked": sum(result["asked"] for result in mine), "drawn": sum(result["drawn"] for result in mine),
                              "admitted": len(rows), "not_admitted": len(left_out),
                              "solvable": sum(bool(row["audit"]["compound"]["truth_pass"]["solved"]) for row in rows),
                              "refused_by_reason": dict(refused), "labels_taken": dict(used),
                              "seconds": round(sum(result["seconds"] for result in mine), 1)}
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate scenario ids")
    if identity_rows:
        with (output / "null_identity.jsonl").open("w", encoding="utf-8") as stream:
            for row in identity_rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "contract": SUITE_CONTRACT, "split": args.split, "seed": seed, "plan": plan, "classes": by_class,
        "roots": sum(entry["admitted"] for entry in by_class.values()),
        "solvable": sum(entry["solvable"] for entry in by_class.values()),
        "not_admitted": sum(entry["not_admitted"] for entry in by_class.values()),
        "labels": {kind: {"corpus": labels[kind]["corpus"], "rows": pool[kind]} for kind in labels},
        "null_identity_cases": len(identity_rows), "options": options,
        "three_phase_model": {
            "name": str(args.three_phase_model),
            "machine_x2_pu": ({str(bus): value for bus, value in three_phase_cases.MACHINE_X2_PU.items()}
                              if args.three_phase_model == MODEL_MACHINES else None),
            "loads": "constant_impedance" if args.three_phase_model == MODEL_MACHINES else "constant_power",
            "careful_solves": sum(bool(((record.get("source") or {}).get("three_phase") or {}).get("careful_solve"))
                                  for result in results for record in result["records"]),
        },
        "auxiliary_rows": AUXILIARY_ROWS,
        "source_commit": source_commit(), "source_changes": source_changes(),
        "command": ["python -m research.fault_families_20261204.build_suite_v2",
                    *(argv if argv is not None else sys.argv[1:])],
        "total_seconds": round(time.perf_counter() - started, 1),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"roots": manifest["roots"], "solvable": manifest["solvable"], "not_admitted": manifest["not_admitted"],
                      "seconds": manifest["total_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
