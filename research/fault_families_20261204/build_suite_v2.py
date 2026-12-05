"""IEEE 14 suite of every family in one form for ``minimal_env_v2``, with the checks each case is put through.

    python -m research.fault_families_20261204.build_suite_v2 --output-dir output/fault_families_v2_stage1 --workers 16

Classes (``audit.compound.class``):

* the 14 compound classes of ``minimal_env_v1``, drawn by the unchanged generator;
* ``hif`` and ``unbalance`` from the tracked three-phase windows, ``harmonic`` from the harmonic synthesis, each
  alone and beside one gross meter error (``meter_hif``, ``meter_unbalance``, ``meter_harmonic``);
* ``rx_hif_same_line``, ``rx_hif_shared_bus``, ``rx_hif_distant``: a wrong line impedance beside a fault.  The
  operator's table is edited, so the table shows the edit: these cases test mechanics and are marked
  ``mechanics_only``; a training suite needs the three-phase solve with the changed impedance;
* ``no_error``: nothing wrong and no alarm.

Every drawn case is put through the true diagnosis in the environment (``truth_pass``).  Two outcomes are kept
apart.  A case whose errors the true diagnosis does repair, by the terminal score, while the estimate still
alarms at the level the generator admits cases at, is not admitted: nothing in it says when the work is done.
It goes to ``not_admitted/`` with its record, never silently away.  A case the true diagnosis cannot repair
with the tools there are stays in the suite, marked ``truth_pass.solved = false``: it is reported as a
failure of every arm and is left out of the solvable set, as in the ``minimal_env_v1`` suites.
For every case the builder also records what the views show of the true object, whether a wrong location clears
the estimate as well, and the size of the prompt (``gates.jsonl``).  ``--path-audit N`` adds healthy cases through
each generation path at the same load levels (``path_audit.jsonl``, features only): what a case of one path has
that a case of another has not, beyond the disturbance, would name the family.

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
MEASUREMENTS = REPO_ROOT / "artifacts" / "measurements"
HIF_CORPORA = (
    "hif_physical69_main_train_detectable_27x10_20260923opf",
    "hif_physical69_main_train_extra_detectable_77x10_20260923opf",
    "hif_physical69_main_valid_detectable_8x10_20260923opf",
    "hif_physical69_main_valid_extra_detectable_19x10_20260923opf",
)
UNBALANCE_CORPORA = ("out_measurements_imbalance_currents_ybus_detectable_162_20260923opf",)
V1_CLASSES = ("rx2_adjacent", "rx2_distant", "rx_cb_same_line", "rx_cb_shared_bus", "rx_cb_distant", "meter_rx2", "meter_on_rx",
              "rx_cb_meter", "cb2_dangling", "cb2_mixed", "cb2_split", "control_rx", "control_cb", "control_meter")
#: Class -> cases asked for.  ``None``: every tracked window once.
STAGE1_PLAN: dict[str, int | None] = {
    **{name: 8 for name in V1_CLASSES},
    "hif": None, "meter_hif": None, "unbalance": None, "meter_unbalance": None,
    "harmonic": 120, "meter_harmonic": 120,
    "rx_hif_same_line": 30, "rx_hif_shared_bus": 30, "rx_hif_distant": 30,
    "no_error": 100,
}
WINDOW_KIND = {"hif": "high_impedance_fault", "meter_hif": "high_impedance_fault", "unbalance": "three_phase_imbalance",
               "meter_unbalance": "three_phase_imbalance", "rx_hif_same_line": "high_impedance_fault",
               "rx_hif_shared_bus": "high_impedance_fault", "rx_hif_distant": "high_impedance_fault"}
PATHS = ("node_breaker_solve", "three_phase_solve", "harmonic_synthesis")
SUITE_CONTRACT = "fault_families_suite_v2"
SHARD_SIZE = 12
PROMPT_SAMPLES = 3


def class_seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def windows_of(kind: str) -> list[tuple[str, str]]:
    """(corpus, window id) of every tracked window of one kind, in a fixed order."""
    from psse_env.providers.disturbance_cases import read_windows

    corpora = HIF_CORPORA if kind == "high_impedance_fault" else UNBALANCE_CORPORA
    return [(corpus, str(row["id"])) for corpus in corpora for row in read_windows(MEASUREMENTS / corpus / "samples.jsonl", kind)]


def _window_rows(keys: Sequence[tuple[str, str]], kind: str) -> list[tuple[str, dict[str, Any]]]:
    from psse_env.providers.disturbance_cases import read_windows

    wanted: dict[str, set[str]] = {}
    for corpus, name in keys:
        wanted.setdefault(corpus, set()).add(name)
    found = {(corpus, str(row["id"])): row for corpus, names in wanted.items()
             for row in read_windows(MEASUREMENTS / corpus / "samples.jsonl", kind) if str(row["id"]) in names}
    return [(corpus, found[(corpus, name)]) for corpus, name in keys]


def _stale_line(relation: str, faulted_row0: int, case14: Mapping[str, Any], rng: np.random.Generator) -> int | None:
    """A line (not a transformer, with resistance) in the asked relation to the faulted one."""
    branch = np.asarray(case14["branch"], dtype=float)
    lines = [row0 for row0 in range(branch.shape[0]) if branch[row0, 2] > 0.0 and branch[row0, 8] == 0.0]
    ends = {int(branch[faulted_row0, 0]), int(branch[faulted_row0, 1])}
    if relation == "same_line":
        return faulted_row0 if faulted_row0 in lines else None
    shares = [row0 for row0 in lines if row0 != faulted_row0 and ends & {int(branch[row0, 0]), int(branch[row0, 1])}]
    pool = shares if relation == "shared_bus" else [row0 for row0 in lines if row0 != faulted_row0 and row0 not in shares]
    return int(rng.choice(pool)) if pool else None


# ---------------------------------------------------------------------------- what a case is put through


def _run(env: Any, envelope: Mapping[str, Any], actions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from psse_env.minimal.scoring import estimator_passes

    env.reset(envelope)
    statuses = []
    for action in actions:
        _observation, result = env.step(action)
        statuses.append(result.get("status"))
    return {"passes": bool(estimator_passes(env.estimate())), "statuses": statuses}


def final_estimate(env: Any, envelope: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], *, alpha: float,
                   residual_limit: float | None) -> dict[str, Any]:
    """The estimate of the state a sequence ends in: the environment's test, and the generator's admission level.

    The environment tests the chi-square at 0.05 and the generator admits at 0.01 (``alpha``), so a state
    between the two fails the first and would not alarm at the second; that gap exists in every class.
    """
    from trace_protocol import chi2_threshold
    from psse_env.minimal.scoring import estimator_passes

    env.reset(envelope)
    for action in actions:
        if action["tool"] == "finish":
            break
        env.step(action)
    estimate = env.estimate()
    if not estimate.get("converged"):
        return {"converged": False, "passes": False, "alarms_at_admission_level": True}
    dof = max(1, int(estimate["chi_square_dof"]))
    limit = float(chi2_threshold(dof, float(alpha)))
    alarms = float(estimate["chi_square"]) >= limit or (
        residual_limit is not None and float(estimate["max_residual"]) >= float(residual_limit))
    return {"converged": True, "chi_square": float(estimate["chi_square"]), "dof": dof,
            "max_residual": float(estimate["max_residual"]), "passes": bool(estimator_passes(estimate)),
            "admission_chi_square_limit": limit, "alarms_at_admission_level": bool(alarms)}


def _rank(values: Sequence[float], position: int, *, largest: bool) -> int:
    """1-based rank of one entry; ties count against it."""
    mine = values[position]
    return 1 + sum(1 for index, value in enumerate(values) if index != position and (value >= mine if largest else value <= mine))


def view_ranks(env: Any, envelope: Mapping[str, Any], atoms: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Where the true object stands in the columns of the two views at the first state."""
    from psse_env.minimal.actions import VIEW_PHASORS, VIEW_SPECTRA

    env.reset(envelope)
    env.step({"tool": "inspect", "arguments": {"view": VIEW_PHASORS}})
    observation, _result = env.step({"tool": "inspect", "arguments": {"view": VIEW_SPECTRA}})
    phasors, spectra = observation["views"][VIEW_PHASORS], observation["views"][VIEW_SPECTRA]
    lines, buses, fits = phasors["lines"], phasors["buses"], spectra["buses"]
    out: dict[str, Any] = {
        "background": {"max_s0": max(row["s0"] for row in lines), "max_v2": max(row["v2"] for row in buses),
                       "max_abs_p2": max(abs(row["p2"]) for row in buses), "max_total": max(row["total"] for row in fits)},
    }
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
            position = next(index for index, row in enumerate(buses) if row["bus"] == int(atom["bus"]))
            signed = [row["p2"] for row in buses]
            out["unbalance"] = {"bus": int(atom["bus"]), "p2": signed[position], "v2": buses[position]["v2"],
                                "bus_rank_p2": _rank(signed, position, largest=True),
                                "bus_rank_v2": _rank([row["v2"] for row in buses], position, largest=True),
                                "next_p2": sorted((value for index, value in enumerate(signed) if index != position), reverse=True)[0]}
        elif atom.get("kind") == "harmonic_source":
            scored = [(index, row) for index, row in enumerate(fits) if row.get("fit") is not None]
            position = next((rank for rank, (_index, row) in enumerate(scored) if row["bus"] == int(atom["bus"])), None)
            values = [row["fit"] for _index, row in scored]
            out["harmonic"] = {"bus": int(atom["bus"]),
                               "bus_rank_fit": None if position is None else _rank(values, position, largest=False),
                               "fit": None if position is None else values[position],
                               "next_fit": None if position is None else sorted(value for rank, value in enumerate(values) if rank != position)[0],
                               "bus_rank_total": _rank([row["total"] for row in fits],
                                                       next(index for index, row in enumerate(fits) if row["bus"] == int(atom["bus"])), largest=True)}
    return out


def wrong_locations(env: Any, envelope: Mapping[str, Any], atoms: Sequence[Mapping[str, Any]], case14: Mapping[str, Any]) -> dict[str, Any] | None:
    """Does the estimate clear with the reduction alone, and with the disturbance located somewhere else?

    For a case with one disturbance and nothing else wrong.  Every other bus is tried, or every other line that
    can carry a fault and the two other phases of the true line.
    """
    kinds = [atom.get("kind") for atom in atoms]
    if len(atoms) != 1 or kinds[0] not in {"hif", "unbalance", "harmonic_source"}:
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


def prompt_sizes(env: Any, envelope: Mapping[str, Any], order: Sequence[Mapping[str, Any]], keep_text: bool) -> dict[str, Any]:
    """Characters of the prompt at the first state, with both views shown, and at the end of the true diagnosis."""
    from psse_env.minimal import observation as view

    def size(observation: Mapping[str, Any]) -> dict[str, Any]:
        texts = {"system": view.system_prompt(observation), "tools": json.dumps(view.tools(observation), sort_keys=True),
                 "user": view.user_text(observation)}
        entry: dict[str, Any] = {key: len(text) for key, text in texts.items()}
        if keep_text:
            entry["text"] = {"system": texts["system"], "user": texts["user"], "tools": view.tools(observation)}
        return entry

    first = env.reset(envelope)
    out = {"first": size(first)}
    env.step({"tool": "inspect", "arguments": {"view": "phasors"}})
    both, _result = env.step({"tool": "inspect", "arguments": {"view": "spectra"}})
    out["both_views"] = size(both)
    last = both
    for action in order:
        if env.done:
            break
        last, _result = env.step(action)
    out["after_true_diagnosis_with_both_views"] = size(last)
    return out


def path_features(env: Any, envelope: Mapping[str, Any], case14: Mapping[str, Any]) -> dict[str, Any]:
    """What a policy could compute from a case that does not depend on which disturbance it holds.

    Residuals of physical laws on the phasors, the readings beside the phasors, the two estimates, the spread
    of the scans, the spectra, and the formats.  Read from the execution side of the envelope only.
    """
    from pypower.api import ext2int
    from pypower.makeYbus import makeYbus
    from psse_env.minimal.scoring import estimator_passes
    from psse_env.providers.disturbance_cases import NB, NL, phasors_of_rows, positive_sequence

    execution = envelope["execution"]
    metadata = execution["metadata"]
    internal = ext2int(copy.deepcopy(dict(case14)))
    _ybus, yf, yt = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
    branch = np.asarray(case14["branch"], dtype=float)
    lines = branch[:, 8] == 0.0
    sigma = np.asarray(metadata["sigma_z"], dtype=float)
    sigma = np.where(sigma > 0.0, sigma, 1.0)

    def of(draw: Mapping[str, Any], readings: Sequence[float]) -> dict[str, np.ndarray]:
        voltage, i_from, i_to = phasors_of_rows(draw["three_phase_voltages"], draw["three_phase_branch_currents"])
        volts = np.array([positive_sequence(voltage[bus]) for bus in range(1, NB + 1)])
        first_f = np.array([positive_sequence(values) for values in i_from])
        first_t = np.array([positive_sequence(values) for values in i_to])
        gap = np.maximum(np.abs(first_f - np.asarray(yf @ volts).ravel()), np.abs(first_t - np.asarray(yt @ volts).ravel()))
        a2 = np.exp(-2j * np.pi / 3.0)
        v2 = np.array([abs((voltage[bus][0] + a2 * voltage[bus][1] + a2.conjugate() * voltage[bus][2]) / 3.0) for bus in range(1, NB + 1)])
        v0 = np.array([abs(sum(voltage[bus]) / 3.0) for bus in range(1, NB + 1)])
        sums = np.array([abs(sum(a + b for a, b in zip(i_from[row0], i_to[row0])) / 3.0) for row0 in range(NL)])
        z = np.asarray(readings, dtype=float)
        beside = [z[bus] - abs(volts[bus]) for bus in range(NB)]
        for block, (currents, column) in enumerate(((first_f, 0), (first_f, 0), (first_t, 1), (first_t, 1))):
            power = volts[branch[:, column].astype(int) - 1] * currents.conjugate()
            beside.extend(z[3 * NB + block * NL:3 * NB + (block + 1) * NL] - (power.real if block % 2 == 0 else power.imag))
        scaled = np.asarray(beside) / np.r_[sigma[:NB], sigma[3 * NB:]]
        spectra = np.array([complex(row["V_real"], row["V_imag"]) for row in draw["harmonic_measurements"]])
        return {"gap": gap, "v2": v2, "v0": v0, "sums": sums, "beside": scaled, "spectra": np.abs(spectra),
                "angle1": np.array([float(np.angle(volts[0]))]), "volts": np.abs(volts)}

    scans = metadata["parameter_scans"]["z_scans"]
    draws = [of(metadata, execution["measurements"])] + [of(draw, scan) for draw, scan in zip(metadata["auxiliary_scans"], scans)]
    mean = {key: np.mean([draw[key] for draw in draws], axis=0) for key in draws[0]}
    env.reset(envelope)
    estimate = env.estimate()
    observation, _result = env.step({"tool": "inspect", "arguments": {"view": "breakers"}})
    substation = next(entry.get("substation") for entry in observation["versions"] if entry["version"] == 0) or {}
    telemetry = metadata.get("substation_telemetry") or {}
    node_vm = telemetry.get("node_vm") or {}
    scan_array = np.asarray(scans, dtype=float)
    scan_sigma = np.asarray(metadata["parameter_scans"]["sigma_z"], dtype=float)
    voltage_scans = np.array([[row["vln_pu"][0] for row in draw["three_phase_voltages"]] for draw in metadata["auxiliary_scans"]])
    features = {
        "line_gap_max": float(mean["gap"][lines].max()), "line_gap_rms": float(np.sqrt(np.mean(mean["gap"][lines] ** 2))),
        "transformer_gap_max": float(mean["gap"][~lines].max()),
        "snapshot_line_gap_max": float(draws[0]["gap"][lines].max()),
        "v2_max": float(mean["v2"].max()), "v0_max": float(mean["v0"].max()), "sum_current_max": float(mean["sums"].max()),
        "beside_vm_max": float(np.abs(mean["beside"][:NB]).max()), "beside_vm_mean": float(mean["beside"][:NB].mean()),
        "beside_flow_max": float(np.abs(mean["beside"][NB:]).max()), "beside_flow_rms": float(np.sqrt(np.mean(mean["beside"][NB:] ** 2))),
        "spectra_mean": float(mean["spectra"].mean()), "spectra_max": float(mean["spectra"].max()),
        "angle_bus1": float(mean["angle1"][0]), "v1_bus1": float(mean["volts"][0]),
        "chi_square": float(estimate["chi_square"]), "max_residual": float(estimate["max_residual"]),
        "alarmed": float(not estimator_passes(estimate)),
        "substation_chi_square": float(substation.get("chi_square") or 0.0),
        "substation_max_residual": float(substation.get("max_residual") or 0.0),
        "scan_spread": float(np.median((scan_array.std(axis=0, ddof=1) / scan_sigma)[np.asarray(metadata["sigma_z"]) > 0])),
        "phasor_scan_spread": float(np.median(voltage_scans.std(axis=0, ddof=1))),
        "breaker_flow_max": float(max(abs(float(value)) for value in (telemetry.get("cb_p") or {"": 0.0}).values())),
        "node_voltage_count": float(len(node_vm)),
    }
    shape = hashlib.sha256(json.dumps([sorted(metadata), sorted(metadata["three_phase_voltages"][0]),
                                       sorted(metadata["three_phase_branch_currents"][0]), sorted(metadata["harmonic_measurements"][0]),
                                       len(metadata["three_phase_voltages"]), len(metadata["three_phase_branch_currents"]),
                                       len(metadata["harmonic_measurements"]), len(metadata["auxiliary_scans"]),
                                       [type(value).__name__ for value in metadata["three_phase_voltages"][0].values()],
                                       sorted(telemetry), len(execution["measurements"])]).encode("utf-8")).hexdigest()[:12]
    return {"features": features, "beside": [float(value) for value in mean["beside"]],
            "readings": [float(value) for value in execution["measurements"]], "shape": shape}


# ---------------------------------------------------------------------------- workers


def build_shard(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: draw the cases of one shard of one class and put each through the checks."""
    from psse_env.minimal import truth
    from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv
    from psse_env.minimal.kernel import NumericalKernel
    from psse_env.providers.disturbance_cases import UniformCases
    from research.compound_errors.build_suite import envelope_of

    started = time.perf_counter()
    name, seed = str(payload["class"]), int(payload["seed"])
    cases = UniformCases(seed=seed, derived_case_dir=str(payload["derived_case_dir"]))
    kernel = NumericalKernel(derived_case_dir=str(payload["derived_case_dir"]))

    def env() -> Any:
        return MinimalDiagnosisEnv(kernel, contract=CONTRACT_V2)

    roots: list[dict[str, Any]] = []
    asked = int(payload.get("count") or 0)
    if name in V1_CLASSES:
        roots = cases.compound(name, asked)
    elif name in WINDOW_KIND:
        meters = 1 if name.startswith("meter_") else 0
        relation = name[len("rx_hif_"):] if name.startswith("rx_hif_") else None
        for index, (corpus, row) in enumerate(_window_rows(payload["windows"], WINDOW_KIND[name])):
            def make(corpus: str = corpus, row: Mapping[str, Any] = row, index: int = index) -> dict[str, Any]:
                scene = cases.window_scene(row, corpus=corpus)
                stale: list[int] = []
                if relation is not None:
                    chosen = _stale_line(relation, int(row["label"]["branch_row0"]), cases.case14, cases.rng)
                    if chosen is None:
                        from psse_env.providers.scenario_generator import ScenarioRejected

                        raise ScenarioRejected("no_line_in_the_asked_relation", f"{name}: window {row['id']}")
                    stale = [chosen]
                return cases.assemble(scene, name=name, index=int(payload["offset"]) + index, meters=meters, stale_lines=stale)

            root = cases.attempt(make, name)
            if root is not None:
                roots.append(root)
    elif name in {"harmonic", "meter_harmonic", "no_error"}:
        attempts = 0
        while len(roots) < asked and attempts < 8 * asked + 20:
            attempts += 1
            index = int(payload["offset"]) + attempts
            if name == "no_error":
                root = cases.attempt(lambda: cases.assemble(cases.healthy_scene(), name=name, index=index, alarm=False), name)
            else:
                root = cases.attempt(lambda: cases.assemble(cases.harmonic_scene(), name=name, index=index,
                                                            meters=1 if name == "meter_harmonic" else 0), name)
            if root is not None:
                roots.append(root)
    else:
        raise ValueError(f"unknown class {name!r}")

    rows, not_admitted, records = [], [], []
    for position, root in enumerate(roots):
        envelope = envelope_of(root)
        atoms = [atom for atom in envelope["audit"]["compound"]["atoms"]]
        built = truth.build_success(envelope, env())
        score = built["score"]
        final = final_estimate(env(), envelope, built["order"], alpha=float(cases.generator.chi2_alpha),
                               residual_limit=cases.generator.normalized_residual_threshold)
        admitted = not (bool(built["solved"]) and final["alarms_at_admission_level"])
        record: dict[str, Any] = {
            "scenario_id": envelope["execution"]["scenario_id"], "class": name,
            "load_scale": envelope["audit"]["compound"]["load_scale"],
            "source": envelope["audit"]["compound"].get("source") or {"kind": "node_breaker_solve"},
            "atoms": [{key: atom[key] for key in ("kind", "line_index1", "phase", "bus", "index", "cb_name", "position",
                                                    "resistance_ohm", "thd", "physical_effect") if key in atom} for atom in atoms],
            "mechanics_only": bool(envelope["audit"]["compound"].get("mechanics_only")),
            "detection": envelope["audit"]["compound"].get("detection"),
            "truth_pass": {
                "solved": bool(built["solved"]), "strict": bool(score["strict"]["solved"]),
                "estimator_passes": bool(score["estimator_passes"]), "actions": len(built["steps"]),
                "order": [f"{action['tool']}" for action in built["order"]], "orders_tried": built["orders_tried"],
                "failed_corrections": len(built["failed_corrections"]),
                "errors": [{key: item[key] for key in ("kind", "repaired", "located", "fitted", "reduction_in_effect", "position_error")
                            if key in item} for item in score["physical"]["errors"]],
                "damage": score["physical"]["damage"], "final": final,
            },
            "admitted": admitted,
        }
        disturbances = [atom for atom in atoms if atom.get("kind") in {"hif", "unbalance", "harmonic_source"}]
        record["views"] = view_ranks(env(), envelope, disturbances)
        if payload.get("wrong_locations", True):
            record["wrong_locations"] = wrong_locations(env(), envelope, atoms, cases.case14)
        record["prompt"] = prompt_sizes(env(), envelope, built["order"], keep_text=position < int(payload.get("prompt_samples", 0)))
        records.append(record)
        envelope["audit"]["compound"]["truth_pass"] = {"solved": bool(built["solved"]), "order": record["truth_pass"]["order"],
                                                       "estimate_passes": bool(final["passes"])}
        (rows if admitted else not_admitted).append(envelope)
    return {"class": name, "shard": int(payload.get("shard", 0)), "seed": seed, "asked": asked or len(payload.get("windows") or []),
            "drawn": len(roots), "rows": rows, "not_admitted": not_admitted, "records": records,
            "refused_by_reason": dict(Counter(entry["reason"] for entry in cases.skipped)),
            "seconds": round(time.perf_counter() - started, 1)}


def audit_shard(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: healthy cases through each generation path at the same load levels, as features."""
    from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv
    from psse_env.minimal.kernel import NumericalKernel
    from psse_env.providers.disturbance_cases import UniformCases
    from research.compound_errors.build_suite import envelope_of

    started = time.perf_counter()
    cases = UniformCases(seed=int(payload["seed"]), derived_case_dir=str(payload["derived_case_dir"]))
    kernel = NumericalKernel(derived_case_dir=str(payload["derived_case_dir"]))
    out = []
    for index, scale in enumerate(payload["scales"]):
        makers = {"node_breaker_solve": lambda: cases.healthy_scene(scale),
                  "three_phase_solve": lambda: cases.healthy_three_phase_scene(scale),
                  "harmonic_synthesis": lambda: cases.harmonic_scene(source_bus=int(payload["source_buses"][index]), thd=0.0, load_scale=scale)}
        for path in payload["paths"]:
            root = cases.assemble(makers[path](), name=f"audit_{path}", index=int(payload["offset"]) + index, alarm=None)
            envelope = envelope_of(root)
            entry = path_features(MinimalDiagnosisEnv(kernel, contract=CONTRACT_V2), envelope, cases.case14)
            out.append({"path": path, "load_scale": float(scale), "scenario_id": envelope["execution"]["scenario_id"], **entry})
    return {"rows": out, "seconds": round(time.perf_counter() - started, 1)}


def stored_shard(kind: str, payload: Mapping[str, Any], folder: str, resume: bool) -> dict[str, Any]:
    """One shard's result, written to ``folder`` when it finishes and read from there on a resumed build."""
    key = hashlib.sha256(json.dumps([kind, payload], sort_keys=True).encode("utf-8")).hexdigest()[:16]
    path = Path(folder) / f"{kind}_{payload.get('class', 'paths')}_{int(payload['offset']):05d}_{key}.json"
    if resume and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = json.loads(json.dumps((build_shard if kind == "suite" else audit_shard)(payload)))
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    partial.replace(path)
    return result


def source_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def shards_of(name: str, wanted: int | None, seed: int, derived: str, options: Mapping[str, Any]) -> list[dict[str, Any]]:
    common = {"class": name, "derived_case_dir": derived, **options}
    if name in WINDOW_KIND:
        keys = windows_of(WINDOW_KIND[name])
        if wanted is not None:
            order = np.random.default_rng(class_seed(seed, f"{name}:windows")).permutation(len(keys))
            keys = [keys[int(position)] for position in order[:int(wanted)]]
        return [{**common, "shard": shard, "seed": class_seed(seed, f"{name}#{shard}"), "offset": start,
                 "windows": keys[start:start + SHARD_SIZE]} for shard, start in enumerate(range(0, len(keys), SHARD_SIZE))]
    if name in V1_CLASSES:
        return [{**common, "shard": 0, "seed": class_seed(seed, name), "count": int(wanted or 0), "offset": 0}]
    count = int(wanted or 0)
    return [{**common, "shard": shard, "seed": class_seed(seed, f"{name}#{shard}"), "offset": start,
             "count": min(SHARD_SIZE, count - start)} for shard, start in enumerate(range(0, count, SHARD_SIZE))]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--plan", default=None, help="JSON object class -> count (null: every tracked window)")
    parser.add_argument("--classes", nargs="*", default=None, help="restrict the plan to these classes")
    parser.add_argument("--limit", type=int, default=None, help="at most this many cases per class (a quick run)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--path-audit", type=int, default=0, help="healthy cases per generation path for the path audit")
    parser.add_argument("--no-wrong-locations", action="store_true")
    parser.add_argument("--resume", action="store_true", help="keep the shards already stored in the folder by the same command")
    args = parser.parse_args(argv)

    plan: dict[str, int | None] = dict(STAGE1_PLAN) if not args.plan else json.loads(args.plan)
    if args.classes is not None:
        plan = {name: plan[name] for name in args.classes}
    if args.limit is not None:
        plan = {name: (args.limit if count is None else min(int(count), args.limit)) for name, count in plan.items()}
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
    options = {"wrong_locations": not args.no_wrong_locations, "prompt_samples": PROMPT_SAMPLES}
    payloads = [payload for name, wanted in plan.items() for payload in shards_of(name, wanted, args.seed, str(derived), options)]
    for payload in payloads:      # prompt texts from the first shard of a class only
        if payload["shard"] != 0:
            payload["prompt_samples"] = 0
    audits = []
    if args.path_audit:
        rng = np.random.default_rng(class_seed(args.seed, "path_audit"))
        from psse_env.providers.scenario_generator import HARMONIC_SOURCE_CANDIDATES, SYNTHESIZED_LOAD_SCALE_RANGE

        scales = [float(value) for value in rng.uniform(*SYNTHESIZED_LOAD_SCALE_RANGE, size=int(args.path_audit))]
        buses = [int(value) for value in rng.choice(HARMONIC_SOURCE_CANDIDATES, size=int(args.path_audit))]
        audits = [{"seed": class_seed(args.seed, f"path_audit#{shard}"), "derived_case_dir": str(derived), "offset": start, "paths": list(PATHS),
                   "scales": scales[start:start + SHARD_SIZE], "source_buses": buses[start:start + SHARD_SIZE]}
                  for shard, start in enumerate(range(0, len(scales), SHARD_SIZE))]
    print(f"[suite v2] {len(plan)} classes in {len(payloads)} shards, path audit {args.path_audit} per path in {len(audits)} shards, "
          f"seed {args.seed}, workers {args.workers}", flush=True)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    def take(result: Mapping[str, Any]) -> None:
        results.append(dict(result))
        print(json.dumps({key: result[key] for key in ("class", "shard", "asked", "drawn", "seconds", "refused_by_reason")}
                         | {"admitted": len(result["rows"]), "not_admitted": len(result["not_admitted"]),
                            "solvable": sum(bool(row["audit"]["compound"]["truth_pass"]["solved"]) for row in result["rows"])}),
              flush=True)

    failures: list[str] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [(payload, pool.submit(stored_shard, "suite", payload, str(shards), args.resume)) for payload in payloads]
            audit_futures = [(payload, pool.submit(stored_shard, "paths", payload, str(shards), args.resume)) for payload in audits]
            for payload, future in futures + audit_futures:      # one failed shard does not lose the others
                try:
                    result = future.result()
                except Exception as error:  # reported below, with the build marked as failed
                    failures.append(f"{payload.get('class', 'paths')} at {payload['offset']}: {type(error).__name__}: {error}")
                    print(f"[suite v2] FAILED {failures[-1]}", flush=True)
                    continue
                if "class" in payload:
                    take(result)
                else:
                    audit_rows.extend(result["rows"])
    else:
        for payload in payloads:
            take(stored_shard("suite", payload, str(shards), args.resume))
        for payload in audits:
            audit_rows.extend(stored_shard("paths", payload, str(shards), args.resume)["rows"])
    if failures:
        raise SystemExit(f"{len(failures)} shards failed; nothing written but the finished shards. Fix and rerun with --resume.")

    results.sort(key=lambda item: (list(plan).index(item["class"]), item["shard"]))
    by_class: dict[str, dict[str, Any]] = {}
    ids: list[str] = []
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
            for result in mine:
                refused.update(result["refused_by_reason"])
                for record in result["records"]:
                    for stage in record["prompt"].values():
                        text = stage.pop("text", None)
                        if text is not None:
                            prompts.write(json.dumps({"scenario_id": record["scenario_id"], "class": name, **text}, sort_keys=True) + "\n")
                    gates.write(json.dumps(record, sort_keys=True) + "\n")
            by_class[name] = {"asked": sum(result["asked"] for result in mine), "drawn": sum(result["drawn"] for result in mine),
                              "admitted": len(rows), "not_admitted": len(left_out),
                              "solvable": sum(bool(row["audit"]["compound"]["truth_pass"]["solved"]) for row in rows),
                              "refused_by_reason": dict(refused),
                              "seconds": round(sum(result["seconds"] for result in mine), 1)}
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate scenario ids")
    if audit_rows:
        with (output / "path_audit.jsonl").open("w", encoding="utf-8") as stream:
            for row in audit_rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "contract": SUITE_CONTRACT, "seed": int(args.seed), "plan": plan, "classes": by_class,
        "roots": sum(entry["admitted"] for entry in by_class.values()),
        "solvable": sum(entry["solvable"] for entry in by_class.values()),
        "not_admitted": sum(entry["not_admitted"] for entry in by_class.values()),
        "path_audit_rows": len(audit_rows), "corpora": {"hif": list(HIF_CORPORA), "unbalance": list(UNBALANCE_CORPORA)},
        "source_commit": source_commit(), "command": ["python -m research.fault_families_20261204.build_suite_v2",
                                                      *(argv if argv is not None else sys.argv[1:])],
        "total_seconds": round(time.perf_counter() - started, 1),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"roots": manifest["roots"], "solvable": manifest["solvable"], "not_admitted": manifest["not_admitted"],
                      "seconds": manifest["total_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
