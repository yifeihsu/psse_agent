"""IEEE 14 cases of every family in one form, for ``minimal_env_v2``.

The compound suites solve the true network on the 65-node node/breaker model, draw sensor noise on the substation
telemetry and read the operator's vector, its sigmas and its exact channels from that telemetry.  A case with a
high-impedance fault, an unbalanced load or a harmonic source used to come out of a three-phase or a harmonic solve
as a plain 122-entry vector with other sigmas, no exact channel, no substation telemetry and no scans; and the
phasors of a balanced case were rotated from a fit of its noisy readings.  Each of these differences names the
family without any physics.  This module puts every case through one form:

* A ``Scene`` is the noise-free physical state a case is made from, whatever produced it: the node/breaker solve
  of a compound record (``compound_scene``), a window of a tracked three-phase corpus (``window_scene``), the
  harmonic synthesis on an operating point (``harmonic_scene``) or a three-phase solve (``simulated_scene``).
* ``telemetry_of_readings`` turns the noise-free bus-branch readings of a state on the normal breaker map into
  noise-free substation telemetry: node voltages, unit and load meters, terminal flows and breaker flows.  From
  there the noise, the operator's vector, the sigmas, the exact channels and the eight scans are drawn as the
  compound generator draws them (``UniformCases.assemble``).
* Every case carries phase voltages, both-end phase currents and harmonic voltages for its snapshot and for each
  scan, at one sensor sigma, in one row format and one angle reference (``attach_auxiliary``).  The phasors of a
  balanced case are those of its noise-free true state, never a fit of its noisy readings.
* One relation between the two kinds of data.  The node/breaker solve gives every closed breaker a small series
  impedance, so its line currents miss the line equations at the bus voltages by up to 3.4e-3 per unit (34
  sensor sigmas), and its flows differ from those of the plain network by up to 8e-4.  A three-phase solve and
  the harmonic synthesis know no breakers.  Left alone, the fit of the phasors to the line equations names the
  path a case came from.  Here the phasors of every case are those of its true network with ideal breakers (the
  optimal power flow the node/breaker solve is dispatched from), and the readings of every case carry the
  breakers' effect: exactly where the node/breaker solve made them, to first order elsewhere
  (``UniformCases.breaker_effect``).

Nothing here is read by the environment.  These are generator-side routines; the labels they write go to the
audit side of the envelope, and the only fields a policy can reach are measurements.
"""
from __future__ import annotations

import cmath
import copy
import json
import math
import types
import zlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from psse_env.providers.scenario_generator import (
    COMPOUND_FACTOR_RANGES,
    COMPOUND_FAMILY,
    COMPOUND_SCAN_COUNT,
    COMPOUND_SCAN_PSEUDO_SIGMA_CHANNEL,
    HARMONIC_MONITOR_ORDERS,
    HARMONIC_MONITOR_SIGMA_COMPLEX_RMS,
    HARMONIC_SOURCE_CANDIDATES,
    HARMONIC_THD_RANGE,
    PMU_PHASOR_SIGMA_PU,
    Round0ScenarioGenerator,
    ScenarioRejected,
    _canonicalize_synthesized_measurement_vector,
    _canonicalize_telemetry,
)

NB, NL = 14, 20
#: One sensor sigma per rectangular component for every phasor of every case, and for every harmonic voltage.
SENSOR_SIGMA = float(PMU_PHASOR_SIGMA_PU)
SPECTRA_SIGMA = float(HARMONIC_MONITOR_SIGMA_COMPLEX_RMS) / math.sqrt(2.0)
ORDERS = tuple(int(order) for order in HARMONIC_MONITOR_ORDERS)
#: The evidence profile the cases are stored under: it keeps the auxiliary streams and nothing computed from
#: the truth.  The minimal environment hands them to its kernel itself and runs the estimator on SCADA alone.
PROFILE = "wls_gated_diagnostics"
CONTRACT = "uniform_cases_v1"
#: An optimal power flow balances a bus to the solver's tolerance (5e-6 per unit), not exactly.  At a bus with no
#: meter that remainder has no reading to enter and is left out; anything larger is a mistake of the caller.
UNMETERED_INJECTION_LIMIT = 1e-5
#: The generator options of the compound suites (``research.compound_errors.build_suite.GENERATOR_OPTIONS``).
GENERATOR_OPTIONS: dict[str, Any] = {
    "evidence_profile": "scada_only", "admission_mode": "physical", "normalized_residual_threshold": 4.0,
    "min_measurement_error_sigma": 10.0, "validate": True,
}
_A = cmath.exp(2j * math.pi / 3.0)
_PHASES = np.array([1.0 + 0.0j, _A.conjugate(), _A])     # a, b (120 degrees behind), c (120 degrees ahead)


# ------------------------------------------------------------------ phasors and spectra: one format


def balanced(value: complex) -> np.ndarray:
    """The three phase values of a positive-sequence quantity."""
    return complex(value) * _PHASES


def positive_sequence(values: Sequence[complex]) -> complex:
    a, b, c = (complex(value) for value in values)
    return (a + _A * b + _A * _A * c) / 3.0


def _bus_number(value: Any) -> int:
    text = str(value).strip().lower()
    return int(text[1:] if text.startswith("b") else text)


def phasors_of_rows(voltage_rows: Sequence[Mapping[str, Any]], current_rows: Sequence[Mapping[str, Any]],
                    ) -> tuple[dict[int, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Complex phase values of exporter rows: by bus number, and by branch row at the from and the to end."""

    def polar(magnitudes: Any, angles: Any) -> np.ndarray:
        return np.asarray(magnitudes, dtype=float) * np.exp(1j * np.deg2rad(np.asarray(angles, dtype=float)))

    voltage = {_bus_number(row["bus"]): polar(row["vln_pu"], row["ang_deg"]) for row in voltage_rows}
    ends = {int(row["branch_row0"]): (polar(row["i_from_pu"], row["ang_from_deg"]), polar(row["i_to_pu"], row["ang_to_deg"]))
            for row in current_rows}
    if sorted(voltage) != list(range(1, NB + 1)) or sorted(ends) != list(range(NL)):
        raise ValueError("phasor rows must cover the 14 buses and the 20 branches once each")
    return voltage, [ends[row0][0] for row0 in range(NL)], [ends[row0][1] for row0 in range(NL)]


def one_reference(voltage: Mapping[int, np.ndarray], i_from: Sequence[np.ndarray], i_to: Sequence[np.ndarray],
                  ) -> tuple[dict[int, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """The same phasors with the positive-sequence voltage of bus 1 at angle zero.

    A three-phase solve and a rotated balanced state leave bus 1 at slightly different angles; turned to one
    reference, the angle of a stored phasor says nothing about which of the two made it.
    """
    turn = cmath.exp(-1j * cmath.phase(positive_sequence(voltage[1])))
    return ({bus: np.asarray(values, dtype=complex) * turn for bus, values in voltage.items()},
            [np.asarray(values, dtype=complex) * turn for values in i_from],
            [np.asarray(values, dtype=complex) * turn for values in i_to])


def phasor_rows(case: Mapping[str, Any], voltage: Mapping[int, np.ndarray], i_from: Sequence[np.ndarray],
                i_to: Sequence[np.ndarray]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exporter rows of complex phase values: the one emitter of every case's phasors."""
    from psse_env.providers.balanced_phasors import _branch_names, _bus_kv

    kv = _bus_kv(case)
    names = _branch_names(case)
    branch = np.asarray(case["branch"], dtype=float)

    def polar(values: Any) -> tuple[list[float], list[float]]:
        values = np.asarray(values, dtype=complex)
        return [float(abs(value)) for value in values], [float(math.degrees(cmath.phase(value))) for value in values]

    voltage_rows = []
    for bus in range(1, NB + 1):
        magnitudes, angles = polar(voltage[bus])
        voltage_rows.append({"bus": f"b{bus}", "kvbase_ln": kv[bus] / math.sqrt(3.0), "vln_pu": magnitudes, "ang_deg": angles})
    current_rows = []
    for row0 in range(NL):
        from_bus, to_bus = int(branch[row0, 0]), int(branch[row0, 1])
        from_magnitudes, from_angles = polar(i_from[row0])
        to_magnitudes, to_angles = polar(i_to[row0])
        current_rows.append({
            "branch": names[row0], "branch_row0": row0, "from_bus": f"b{from_bus}", "to_bus": f"b{to_bus}",
            "ibase_from_a": 100e6 / (math.sqrt(3.0) * kv[from_bus] * 1e3),
            "ibase_to_a": 100e6 / (math.sqrt(3.0) * kv[to_bus] * 1e3),
            "i_from_pu": from_magnitudes, "ang_from_deg": from_angles, "i_to_pu": to_magnitudes, "ang_to_deg": to_angles,
        })
    return voltage_rows, current_rows


def spectra_rows(spectra: Mapping[int, Sequence[complex]] | None, rng: np.random.Generator) -> list[dict[str, Any]]:
    """One sensor draw of the harmonic voltage at every bus and monitored order (noise alone without ``spectra``)."""
    rows = []
    for bus in range(1, NB + 1):
        for order in ORDERS:
            value = complex(spectra[order][bus - 1]) if spectra else 0j
            rows.append({
                "bus": bus, "h": order,
                "V_real": float(value.real + rng.normal(0.0, SPECTRA_SIGMA)),
                "V_imag": float(value.imag + rng.normal(0.0, SPECTRA_SIGMA)),
                "sigma": SPECTRA_SIGMA, "sigma_semantics": "per_component",
                "sigma_complex_rms": float(HARMONIC_MONITOR_SIGMA_COMPLEX_RMS),
            })
    return rows


# ------------------------------------------------------------------ substation telemetry of a known state


def yard_flows(model: Any, states: Mapping[str, bool], entering: Mapping[str, complex],
               ) -> tuple[dict[str, complex], dict[str, complex]]:
    """Complex power through every closed breaker (``a`` to ``b``) and a potential per node, from what enters each node.

    A closed breaker is the same tiny series impedance everywhere, so inside a connected yard the current
    divides as in a network of equal conductances, and at one voltage so does the complex power: the flows are
    the differences of a potential that solves the yard's Laplacian for the node injections.  The same holds
    for a transducer reading that is linear in the current (harmonic power, phase totals).
    """
    flows = {breaker.name: 0j for breaker in model.breakers}
    potential = {name: 0j for name in model.nodes}
    for group in model.components(dict(states)):
        if len(group) < 2:
            continue
        position = {node: index for index, node in enumerate(group)}
        closed = [breaker for breaker in model.breakers if states[breaker.name] and breaker.a in position]
        laplacian = np.zeros((len(group), len(group)))
        for breaker in closed:
            a, b = position[breaker.a], position[breaker.b]
            laplacian[a, a] += 1.0
            laplacian[b, b] += 1.0
            laplacian[a, b] -= 1.0
            laplacian[b, a] -= 1.0
        injection = np.array([complex(entering.get(node, 0j)) for node in group])
        solved = np.linalg.pinv(laplacian) @ (injection - injection.mean())
        for node, index in position.items():
            potential[node] = complex(solved[index])
        for breaker in closed:
            flows[breaker.name] = complex(solved[position[breaker.a]] - solved[position[breaker.b]])
    return flows, potential


def telemetry_of_readings(model: Any, reference: Mapping[str, Any], template: Mapping[str, Any], readings: Sequence[float],
                          *, meter_nodes: Mapping[int, str], load_reading: Mapping[int, complex] | None = None) -> dict[str, Any]:
    """Noise-free substation telemetry of a state on the normal breaker map, from its noise-free bus-branch readings.

    ``readings`` is the 122-entry vector of the true state (voltage, injection, both-end flows) as its sensors
    read it, disturbance included.  ``template`` is the telemetry of any node/breaker solve on the normal map:
    it fixes the node list, the metered nodes and the dead nodes.  ``reference`` carries the loads of the
    operating point, which split a bus's injection between its unit meter and its load meter
    (``load_reading`` replaces the load meter's reading at a bus, in per unit and signed as an injection).

    A fixed shunt has no meter: it takes what the rest of its bus leaves over.  Node voltages follow the
    breaker flows from the bus's voltage-meter node, as a power flow with the breaker impedance gives them.
    """
    from pypower.idx_bus import BS, GS, PD, QD
    from pypower.idx_gen import GEN_BUS, GEN_STATUS
    from Transmission.ieee14_full_substation import CB_R_PU, CB_X_PU, TELEMETRY_SIGMA
    from Transmission.ieee14_full_topology import BRANCH_PAIRS

    z = np.asarray(readings, dtype=float)
    if z.shape != (3 * NB + 4 * NL,):
        raise ValueError(f"readings must hold {3 * NB + 4 * NL} entries")
    vm, p, q = z[:NB], z[NB:2 * NB], z[2 * NB:3 * NB]
    pf, qf, pt, qt = (z[3 * NB + block * NL:3 * NB + (block + 1) * NL] for block in range(4))
    base = float(reference["baseMVA"])
    ref_bus = np.asarray(reference["bus"], dtype=float)
    ref_gen = np.asarray(reference["gen"], dtype=float)
    unit_buses = {int(row[GEN_BUS]) for row in ref_gen if row[GEN_STATUS] > 0}
    metered = list(template["injection_metered_nodes"])
    dead = {str(node) for node in template.get("dead_nodes") or []}
    states = model.states(None)

    meter = {name: 0j for name in metered}
    for bus in range(1, NB + 1):
        total = complex(p[bus - 1], q[bus - 1])
        unit = model.equipment["gen"][bus] if bus in unit_buses else None
        load = model.equipment["load"][bus] if (ref_bus[bus - 1, PD] != 0 or ref_bus[bus - 1, QD] != 0) else None
        unit = unit if unit in meter else None
        load = load if load in meter else None
        if unit is not None and load is not None and unit != load:
            drawn = -complex(ref_bus[bus - 1, PD], ref_bus[bus - 1, QD]) / base
            drawn = complex((load_reading or {}).get(bus, drawn))
            meter[load] += drawn
            meter[unit] += total - drawn
        elif unit is not None or load is not None:
            meter[unit if unit is not None else load] += total
        elif abs(total) > UNMETERED_INJECTION_LIMIT:
            raise ValueError(f"bus {bus} has an injection of {total} and no meter")

    entering: dict[str, complex] = dict(meter)
    for row0, (from_bus, to_bus) in enumerate(BRANCH_PAIRS):
        near, far = model.terminals[(from_bus, to_bus)], model.terminals[(to_bus, from_bus)]
        entering[near] = entering.get(near, 0j) - complex(pf[row0], qf[row0])
        entering[far] = entering.get(far, 0j) - complex(pt[row0], qt[row0])
    groups = model.components(dict(states))
    group_of = {node: index for index, group in enumerate(groups) for node in group}
    for bus in range(1, NB + 1):
        if ref_bus[bus - 1, GS] != 0 or ref_bus[bus - 1, BS] != 0:
            node = model.equipment["shunt"][bus]
            others = sum(entering.get(member, 0j) for member in groups[group_of[node]] if member != node)
            entering[node] = -others
    flows, potential = yard_flows(model, states, entering)

    node_vm: dict[str, float] = {}
    for name, node in model.nodes.items():
        level = float(vm[node.planning_bus - 1])
        anchor = meter_nodes[node.planning_bus]
        if name in dead:
            node_vm[name] = 0.0
        elif group_of[name] == group_of[anchor] and level > 0.0:
            step = potential[name] - potential[anchor]
            node_vm[name] = level + (CB_R_PU * step.real + CB_X_PU * step.imag) / level
        else:
            node_vm[name] = level
    return {
        "model_id": template["model_id"], "model_fingerprint": template["model_fingerprint"],
        "nodes": list(template["nodes"]), "injection_metered_nodes": metered,
        "node_vm": {name: node_vm[name] for name in template["nodes"]},
        "node_pinj": {name: float(meter[name].real) for name in metered},
        "node_qinj": {name: float(meter[name].imag) for name in metered},
        "branch_pf": [float(value) for value in pf], "branch_qf": [float(value) for value in qf],
        "branch_pt": [float(value) for value in pt], "branch_qt": [float(value) for value in qt],
        "cb_p": {name: (float(flows[name].real) if states[name] else 0.0) for name in template["cb_p"]},
        "cb_q": {name: (float(flows[name].imag) if states[name] else 0.0) for name in template["cb_q"]},
        "sigma": dict(TELEMETRY_SIGMA), "nominal_sensor_sigma": dict(TELEMETRY_SIGMA),
        "measurement_kind": "noiseless_mean", "applied_noise_scale": 0.0, "noise_draw_count": 0,
        "dead_nodes": list(template.get("dead_nodes") or []),
    }


# ------------------------------------------------------------------ scenes


@dataclass
class Scene:
    """The noise-free physical state one case is made from."""

    telemetry: dict[str, Any]                      # noise-free substation telemetry of the true state
    voltage: dict[int, np.ndarray]                 # bus -> the three phase voltages (per unit, bus 1 at angle zero)
    i_from: list[np.ndarray]                       # branch row -> the three phase currents entering at the from end
    i_to: list[np.ndarray]                         # ... and at the to end
    meter_nodes: dict[int, str]                    # the operator's voltage-meter node of each planning bus
    load_scale: float
    spectra: dict[int, np.ndarray] | None = None   # order -> harmonic voltage at each bus (None: no distortion)
    ideal_readings: np.ndarray | None = None       # the 122 readings of the same state with ideal breakers
    truth: dict[str, list[dict[str, Any]]] = field(default_factory=dict)    # disturbance labels (audit side)
    atoms: list[dict[str, Any]] = field(default_factory=list)              # what the audit record lists
    source: dict[str, Any] = field(default_factory=dict)                   # where the state came from


def read_windows(path: Any, scenario: str) -> list[dict[str, Any]]:
    """The rows of one kind in a tracked corpus file."""
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("scenario") == scenario:
                    rows.append(row)
    return rows


class UniformCases:
    """Draws cases of every family in the form of the compound suites, with their auxiliary data."""

    def __init__(self, *, seed: int, derived_case_dir: Any, generator_options: Mapping[str, Any] | None = None,
                 solo_effects: bool = True) -> None:
        from Transmission.ieee14_full_measurements import main_section_nodes
        from Transmission.ieee14_full_substation import operator_model_from_map

        self.seed = int(seed)
        self.generator = Round0ScenarioGenerator(seed=self.seed, derived_case_dir=str(derived_case_dir),
                                                 compound_solo_effects=bool(solo_effects),
                                                 **dict(generator_options or GENERATOR_OPTIONS))
        self.model = self.generator._full_topology_model()
        self.case14 = self.generator._clean_case()
        self.template, info = self.generator._compound_physics(self.generator._scaled_case14(1.0), {}, tag="template")
        self.normal_meter_nodes = main_section_nodes(self.model, info["node_to_bus"], [])
        _case, self.normal_layout = operator_model_from_map(self.case14, self.model, {}, self.normal_meter_nodes)
        self.skipped: list[dict[str, Any]] = []
        self._breaker_effects: dict[float, np.ndarray] = {}

    @property
    def rng(self) -> np.random.Generator:
        return self.generator._rng

    # -------------------------------------------------------------- scenes

    def compound_scene(self, load_scale: float, atoms: Sequence[Mapping[str, Any]]) -> Scene:
        """The true state of a compound record: the generator's own physics, solved again, with its phasors.

        ``atoms`` are the record's atoms (``audit.compound.atoms``); the stale lines' true values and the
        breakers' true statuses define the network.  The readings are the node/breaker solve's.  The phasors
        are those of the same network and dispatch with ideal breakers: the voltage of the section each bus's
        voltage meter sits on and the current each line carries at its two ends.
        """
        from pypower.idx_brch import BR_STATUS, F_BUS, PF, PT, QF, QT, T_BUS
        from pypower.idx_bus import BUS_I, VA, VM
        from Transmission.ieee14_full_measurements import flipped_case, main_section_nodes, operator_measurements
        from Transmission.ieee14_full_substation import solve_node_breaker, substation_telemetry
        from Transmission.ieee14_full_topology import BRANCH_PAIRS

        generator = self.generator
        parameters = [atom for atom in atoms if atom.get("kind") == "parameter"]
        breakers = [atom for atom in atoms if atom.get("kind") == "breaker"]
        true_reference = generator._with_impedances(generator._scaled_case14(float(load_scale)), parameters)
        true_map = {str(atom["cb_name"]): bool(atom["true_cb_closed"]) for atom in breakers}
        truth_case, info, removed = flipped_case(true_reference, dict(true_map), model=self.model)
        if removed["dead_buses"]:
            raise ScenarioRejected("topology_flip_islands_equipment", str(removed))
        dispatch = generator._solve_ac_opf(truth_case)
        if dispatch is None:
            raise ScenarioRejected("opf_diverged", f"load_scale={load_scale}")
        solution, solved_info, solved_removed = solve_node_breaker(self.model, true_reference, dict(true_map), dispatch,
                                                                   info["node_to_bus"])
        if solution is None:
            raise ScenarioRejected("node_breaker_power_flow_diverged", f"load_scale={load_scale}")
        if solved_removed["dead_buses"]:
            raise ScenarioRejected("topology_flip_islands_equipment", str(solved_removed))
        telemetry = substation_telemetry(solution, self.model, true_reference, solved_info, solved_removed)
        meter_nodes = main_section_nodes(self.model, info["node_to_bus"], [])
        bus = np.asarray(dispatch["bus"], dtype=float)
        branch = np.asarray(dispatch["branch"], dtype=float)
        base = float(dispatch["baseMVA"])
        row_of = {int(row[BUS_I]): position for position, row in enumerate(bus)}
        if branch.shape[0] != NL or len(BRANCH_PAIRS) != NL:
            raise ValueError("the contracted case must keep the 20 branch rows")

        def volts(number: int) -> complex:
            row = bus[row_of[int(number)]]
            return complex(row[VM] * cmath.exp(1j * math.radians(row[VA])))

        def at(node: str) -> complex:
            return volts(info["node_to_bus"][node]) if telemetry["node_vm"][node] > 0.0 else 0j

        def current(power: complex, level: complex) -> np.ndarray:
            return balanced((power / level).conjugate()) if abs(level) > 0.0 else np.zeros(3, dtype=complex)

        voltage = {number: balanced(at(meter_nodes[number])) for number in range(1, NB + 1)}
        i_from, i_to = [], []
        for row in branch:
            live = row[BR_STATUS] > 0
            i_from.append(current(complex(row[PF], row[QF]) / base, volts(row[F_BUS])) if live else np.zeros(3, dtype=complex))
            i_to.append(current(complex(row[PT], row[QT]) / base, volts(row[T_BUS])) if live else np.zeros(3, dtype=complex))
        voltage, i_from, i_to = one_reference(voltage, i_from, i_to)
        ideal = operator_measurements(dispatch, true_reference, self.model, info["node_to_bus"], removed["dead_buses"], meter_nodes)
        return Scene(telemetry=telemetry, voltage=voltage, i_from=i_from, i_to=i_to, meter_nodes=dict(meter_nodes),
                     load_scale=float(load_scale), atoms=[copy.deepcopy(dict(atom)) for atom in atoms],
                     ideal_readings=np.asarray(ideal, dtype=float), source={"kind": "node_breaker_solve"})

    def breaker_effect(self, load_scale: float) -> np.ndarray:
        """What the breakers' impedance adds to the 122 readings of the healthy network at one load level.

        The node/breaker solve of the healthy network minus the plain solve it is dispatched from: up to 8e-4
        per unit, on the flows of the lines out of the largest yards.  A state made without breakers gets it
        added; a disturbance moves the flows by a hundredth, so the term it leaves out is a hundred times
        smaller again.
        """
        key = float(load_scale)
        if key not in self._breaker_effects:
            from Transmission.ieee14_full_substation import operator_vector_for_layout

            scene = self.compound_scene(key, [])
            self._breaker_effects[key] = (np.asarray(operator_vector_for_layout(scene.telemetry, self.normal_layout), dtype=float)
                                          - scene.ideal_readings)
        return self._breaker_effects[key]

    def _readings_scene(self, readings: Sequence[float], load_scale: float, voltage_rows: Any, current_rows: Any, **fields: Any) -> Scene:
        """A state made without breakers: its phasors as they are, its readings with the breakers' effect added."""
        reference = self.generator._scaled_case14(float(load_scale))
        load_reading = fields.pop("load_reading", None)
        ideal = np.asarray(readings, dtype=float)
        telemetry = telemetry_of_readings(self.model, reference, self.template, ideal + self.breaker_effect(load_scale),
                                          meter_nodes=self.normal_meter_nodes, load_reading=load_reading)
        voltage, i_from, i_to = one_reference(*phasors_of_rows(voltage_rows, current_rows))
        return Scene(telemetry=telemetry, voltage=voltage, i_from=i_from, i_to=i_to, ideal_readings=ideal,
                     meter_nodes=dict(self.normal_meter_nodes), load_scale=float(load_scale), **fields)

    def window_scene(self, row: Mapping[str, Any], *, corpus: str = "") -> Scene:
        """A window of a tracked three-phase corpus: its noise-free readings and phasors with the disturbance present."""
        label = copy.deepcopy(dict(row.get("label") or {}))
        kind = str(row.get("scenario"))
        source = {"kind": "tracked_corpus_window", "corpus": str(corpus), "window": str(row.get("id")),
                  "operating_point": "ac_opf"}
        if kind == "high_impedance_fault":
            truth = {"true_hif_errors": [label]}
            atoms = [{"kind": "hif", "line_index1": int(label["branch_row0"]) + 1, "branch_row0": int(label["branch_row0"]),
                      "phase": str(label["phase"]).lower(), "position": float(label["split_ratio"]),
                      "resistance_ohm": float(label["resistance_ohm"]), "resistance_pu": float(label["r_hif_pu"])}]
        elif kind == "three_phase_imbalance":
            truth = {"true_unbalance_errors": [label]}
            atoms = [{"kind": "unbalance", "bus": int(label["unbalance_bus"]),
                      "fractions": copy.deepcopy((label.get("load_split") or {}).get("fractions"))}]
        else:
            raise ValueError(f"no scene for a corpus row of kind {kind!r}")
        return self._readings_scene(row["z_clean"], float(row["op_point"]["load_scale"]), row["three_phase_voltages_clean"],
                                    row["three_phase_branch_currents_clean"], truth=truth, atoms=atoms, source=source)

    def harmonic_scene(self, *, source_bus: int | None = None, thd: float | None = None, load_scale: float | None = None) -> Scene:
        """A harmonic source on an optimal-power-flow operating point of the nominal network."""
        from pypower.idx_bus import PD, QD, VA, VM
        from pypower.idx_gen import GEN_BUS, GEN_STATUS, PG, QG
        from psse_env.providers.balanced_phasors import balanced_phasor_rows
        from Transmission.generate_hse_traces import build_trace

        generator = self.generator
        load_scale = generator._draw_load_scale() if load_scale is None else float(load_scale)
        source_bus = int(self.rng.choice(HARMONIC_SOURCE_CANDIDATES)) if source_bus is None else int(source_bus)
        thd = float(self.rng.uniform(*HARMONIC_THD_RANGE)) if thd is None else float(thd)
        reference = generator._scaled_case14(load_scale)
        solution = generator._solve_ac_opf(reference)
        if solution is None:
            raise ScenarioRejected("opf_diverged", f"harmonic load_scale={load_scale:.3f}")
        trace = build_trace(source_bus, thd, int(self.rng.integers(2**31 - 1)), bus=solution["bus"], branch=solution["branch"])
        readings = np.asarray(trace["z_scada_true"], dtype=float)
        bus = np.asarray(solution["bus"], dtype=float)
        base = float(solution["baseMVA"])
        # What the source adds to its bus's injection reading is read by the load meter there.
        fundamental = -complex(bus[source_bus - 1, PD], bus[source_bus - 1, QD]) / base
        for row in np.asarray(solution["gen"], dtype=float):
            if int(row[GEN_BUS]) == source_bus and row[GEN_STATUS] > 0:
                fundamental += complex(row[PG], row[QG]) / base
        added = complex(readings[NB + source_bus - 1], readings[2 * NB + source_bus - 1]) - fundamental
        load_reading = {source_bus: -complex(bus[source_bus - 1, PD], bus[source_bus - 1, QD]) / base + added}
        angles = np.deg2rad(bus[:, VA] - bus[0, VA])
        voltage_rows, current_rows = balanced_phasor_rows({**self.case14, "bus": solution["bus"], "branch": solution["branch"]},
                                                          bus[:, VM], angles)
        spectra = {int(order): np.array([complex(*item["V_complex_true"]) for item in items])
                   for order, items in trace["harmonic_phasors"].items()}
        return self._readings_scene(
            readings, load_scale, voltage_rows, current_rows, load_reading=load_reading, spectra=spectra,
            truth={"true_harmonic_errors": [{"bus_1based": source_bus, "thd_target": thd, "actual_thd": float(trace["actual_thd"]),
                                             "load_scale": load_scale, "operating_point": "ac_opf"}]},
            atoms=[{"kind": "harmonic_source", "bus": source_bus, "thd": float(trace["actual_thd"])}],
            source={"kind": "harmonic_synthesis", "operating_point": "ac_opf"})

    def simulated_scene(self, simulated: Mapping[str, Any], load_scale: float, **fields: Any) -> Scene:
        """A three-phase solve (``three_phase_nlm.hif_parameter_estimator``): its readings and phasors as they are."""
        fields.setdefault("source", {"kind": "three_phase_solve", "operating_point": "ac_opf"})
        return self._readings_scene(simulated["z"], load_scale, simulated["three_phase_voltages"],
                                    simulated["three_phase_branch_currents"], **fields)

    def healthy_scene(self, load_scale: float | None = None) -> Scene:
        """The nominal network with nothing wrong, from the node/breaker solve."""
        load_scale = self.generator._draw_load_scale() if load_scale is None else float(load_scale)
        return self.compound_scene(load_scale, [])

    def healthy_three_phase_scene(self, load_scale: float | None = None) -> Scene:
        """The nominal network with nothing wrong, from the three-phase solve the fault and unbalance windows use."""
        from three_phase_nlm.hif_operating_point import ieee14_opf_operating_point
        from three_phase_nlm.hif_parameter_estimator import _resolve_model_dir, _simulate_base

        load_scale = self.generator._draw_load_scale() if load_scale is None else float(load_scale)
        point = ieee14_opf_operating_point(load_scale)
        simulated = _simulate_base(_resolve_model_dir(None, self.generator.case_path), op_point=point.op_point,
                                   shunt_convention="ybus")
        return self.simulated_scene(simulated, load_scale)

    # -------------------------------------------------------------- cases

    def attach_auxiliary(self, scenario: dict[str, Any], scene: Scene) -> dict[str, Any]:
        """Phasors and spectra for the snapshot and for each scan, drawn from the scene's noise-free values.

        A stream of its own per case: attaching the data shifts no other draw of the generator.
        """
        from psse_env.providers.balanced_phasors import noisy_phasors

        rng = np.random.default_rng([self.seed & 0xFFFFFFFF, zlib.crc32(str(scenario["scenario_id"]).encode("utf-8")), 20261204])
        clean_voltages, clean_currents = phasor_rows(self.case14, scene.voltage, scene.i_from, scene.i_to)

        def draw() -> dict[str, Any]:
            voltages, currents = noisy_phasors(clean_voltages, clean_currents, rng, SENSOR_SIGMA)
            return {"three_phase_voltages": voltages, "three_phase_branch_currents": currents,
                    "harmonic_measurements": spectra_rows(scene.spectra, rng)}

        metadata = scenario["metadata"]
        metadata.update(draw())
        metadata["three_phase_sigma"] = SENSOR_SIGMA
        metadata["branch_current_sigma_pu"] = SENSOR_SIGMA
        metadata["harmonic_orders"] = list(ORDERS)
        metadata["auxiliary_scans"] = [draw() for _scan in metadata["parameter_scans"]["z_scans"]]
        metadata["evidence_profile"] = PROFILE
        return scenario

    def compound(self, name: str, count: int) -> list[dict[str, Any]]:
        """Roots of one compound class, as the compound suites draw them, with the auxiliary data of their true state."""
        rows = self.generator.build_compound({name: int(count)})
        for row in rows:
            self.attach_auxiliary(row, self.compound_scene(row["compound"]["load_scale"], row["compound"]["atoms"]))
        return rows

    def assemble(self, scene: Scene, *, name: str, index: int, meters: int = 0, alarm: bool | None = True,
                 stale_lines: Sequence[int] = (), mechanics_only: bool = False) -> dict[str, Any]:
        """One case of a scene: sensor noise, the operator's vector, eight scans, meter errors, admission by alarm.

        The steps and their order are those of ``Round0ScenarioGenerator._compound_scenario``.  ``alarm`` asks
        the reported model to alarm (and, beside a meter error, the disturbance alone to alarm as well); a case
        with nothing wrong asks the opposite; ``None`` admits either way and records which it was (the path
        audit's populations).  ``stale_lines`` (branch rows) puts wrong values into the
        operator's table for those lines: a model edit, where the compound classes change the true network.
        Such a table shows the edit, so these cases test mechanics and are marked ``mechanics_only``.
        """
        from Transmission.ieee14_full_measurements import MODEL_ID
        from Transmission.ieee14_full_substation import (
            TELEMETRY_SIGMA, add_telemetry_noise, operator_noise_for_layout, operator_vector_for_layout, status_labels,
        )

        generator = self.generator
        rng = self.rng
        tag = f"{name}:{index}"
        layout = self.normal_layout
        if scene.meter_nodes != self.normal_meter_nodes:
            raise ValueError("assemble() draws cases on the normal breaker map")
        telemetry = _canonicalize_telemetry(add_telemetry_noise(scene.telemetry, rng, scale=generator.topology_noise_scale))
        z_clean = _canonicalize_synthesized_measurement_vector(operator_vector_for_layout(telemetry, layout).tolist())
        operator_noise = operator_noise_for_layout(telemetry, layout)
        covariance = np.asarray(operator_noise["measurement_covariance"], dtype=float)
        if not np.array_equal(covariance, np.diag(np.diag(covariance))):
            raise ScenarioRejected("correlated_operator_noise_unsupported", tag)
        sigma = [float(value) for value in operator_noise["measurement_sigma"]]
        structural_zero = [int(position) for position in operator_noise["structural_zero_indices"]]
        noise_options = {"sigma_z": sigma, "exact_measurement_indices": structural_zero}
        z_mean = np.asarray(operator_vector_for_layout(scene.telemetry, layout), dtype=float)
        sigma_array = np.asarray(sigma, dtype=float)
        scans = [_canonicalize_synthesized_measurement_vector((z_mean + rng.normal(0.0, 1.0, size=z_mean.shape[0]) * sigma_array).tolist())
                 for _ in range(COMPOUND_SCAN_COUNT)]
        pseudo_sigma = float(TELEMETRY_SIGMA[COMPOUND_SCAN_PSEUDO_SIGMA_CHANNEL]) * generator.topology_noise_scale
        scan_sigma = [value if value > 0.0 else pseudo_sigma for value in sigma]

        # The operator's table: nominal, or with the stale lines' values put in (mechanics only).
        case = generator.case_path
        parameter_atoms: list[dict[str, Any]] = []
        if stale_lines:
            ppc = copy.deepcopy(dict(self.case14))
            ppc["branch"] = np.array(ppc["branch"], dtype=float, copy=True)
            for row0 in stale_lines:
                nominal_r, nominal_x = float(ppc["branch"][int(row0), 2]), float(ppc["branch"][int(row0), 3])
                r_factor = float(rng.uniform(*COMPOUND_FACTOR_RANGES[int(rng.integers(len(COMPOUND_FACTOR_RANGES)))]))
                x_factor = float(rng.uniform(*COMPOUND_FACTOR_RANGES[int(rng.integers(len(COMPOUND_FACTOR_RANGES)))]))
                ppc["branch"][int(row0), 2] = max(1e-6, nominal_r * r_factor)
                ppc["branch"][int(row0), 3] = max(1e-6, nominal_x * x_factor)
                parameter_atoms.append({
                    "kind": "parameter", "branch_row0": int(row0), "line_index1": int(row0) + 1,
                    "from_bus": int(ppc["branch"][int(row0), 0]), "to_bus": int(ppc["branch"][int(row0), 1]),
                    "clean_r": nominal_r, "clean_x": nominal_x, "reported_r": float(ppc["branch"][int(row0), 2]),
                    "reported_x": float(ppc["branch"][int(row0), 3]), "r_factor": r_factor, "x_factor": x_factor,
                    "by": "operator_table_edit",
                })
            case = generator._derived_case(ppc, "r0_stale")

        spec = types.SimpleNamespace(meter_placement="any")
        z_obs, chosen, meter_atoms, measurement_errors = generator._compound_meter_overlay(
            spec, int(meters), [], [], z_clean, sigma, structural_zero, tag)
        touched = self._disturbed_channels(scene, [atom["branch_row0"] for atom in parameter_atoms])
        for atom in meter_atoms:
            atom["on_faulted_element"] = atom["index"] in touched
            atom["faulted_element_kind"] = touched.get(atom["index"])

        alarmed, reported = generator._compound_detection(case, z_obs, **noise_options)
        detection: dict[str, Any] = {"reported_model": reported}
        if alarm is True and not alarmed:
            raise ScenarioRejected("not_alarmed_on_reported_model", f"{tag}: chi2 {reported['chi_square']:.1f} vs "
                                   f"{reported['chi_square_threshold']:.1f}, max|r| {reported['max_normalized_residual']:.2f}")
        if alarm is False and alarmed:
            raise ScenarioRejected("healthy_case_alarms", f"{tag}: chi2 {reported['chi_square']:.1f} vs "
                                   f"{reported['chi_square_threshold']:.1f}, max|r| {reported['max_normalized_residual']:.2f}")
        if alarm and meters and (scene.truth or parameter_atoms):
            # A disturbance that is silent in the estimate beside a loud meter is outside these suites.
            alone, without_meters = generator._compound_detection(case, z_clean, **noise_options)
            detection["without_meter_errors"] = without_meters
            if not alone:
                raise ScenarioRejected("silent_beside_the_meter_error", tag)

        summary = [*[(atom["kind"], json.dumps(atom, sort_keys=True, default=str)) for atom in scene.atoms],
                   *[("parameter", atom["line_index1"], round(atom["r_factor"], 6), round(atom["x_factor"], 6)) for atom in parameter_atoms],
                   *[("meter", atom["index"], round(atom["offset"], 9)) for atom in meter_atoms]]
        scenario = generator._base_scenario(
            generator._scenario_id(COMPOUND_FAMILY, name, json.dumps(summary), scene.load_scale, index, json.dumps(scene.source, sort_keys=True)),
            case=case, measurements=z_obs, family=COMPOUND_FAMILY, sigma_z=sigma)
        scenario["clean_case"] = generator.case_path
        scenario["clean_measurements"] = list(z_clean)
        scenario["metadata"].update({
            "substation_telemetry": telemetry,
            "reported_breaker_status": status_labels(self.model),
            "operator_voltage_meter_nodes": {str(bus): node for bus, node in scene.meter_nodes.items()},
            "operator_layout": layout,
            "operator_noise": operator_noise,
            "structural_zero_indices": structural_zero,
            "topology_model_id": MODEL_ID,
            "topology_model_fingerprint": generator._full_topology_fingerprint,
            "parameter_scans": {"z_scans": scans, "sigma_z": scan_sigma,
                                "initial_state_strategy": "observed_vm_plus_configured_case_angles_v1"},
        })
        scenario["true_measurement_errors"] = measurement_errors
        scenario["true_parameter_errors"] = [
            {key: atom[key] for key in ("branch_row0", "line_index1", "clean_r", "clean_x", "r_factor", "x_factor", "from_bus", "to_bus")}
            | {"parameter": "rx"} for atom in parameter_atoms]
        scenario["true_topology_errors"] = []
        if scene.truth:
            scenario["hidden_truth"] = copy.deepcopy(scene.truth)
        if parameter_atoms:
            scenario["release_audit"] = {
                "tolerances": {"final_case_abs": max(max(0.02, 0.10 * max(abs(atom["clean_r"]), abs(atom["clean_x"])))
                                                    for atom in parameter_atoms)},
                "tolerance_basis": "multi_scan_parameter_estimator_v2",
            }
        generator._declare_measurement_recovery_tolerance(scenario, chosen)
        scenario["compound"] = {
            "contract": CONTRACT, "class": name, "load_scale": float(scene.load_scale), "operating_point": "ac_opf",
            "atoms": [*copy.deepcopy(scene.atoms), *parameter_atoms, *meter_atoms], "relations": {},
            "meters_on_faulted_elements": sum(1 for atom in meter_atoms if atom["on_faulted_element"]),
            "not_applicable_lines": [], "detection": detection, "solo_effects": [], "parameter_ranking": None,
            "breaker_ranking": None, "operator_bus_count_after_fix": NB, "source": copy.deepcopy(scene.source),
            "mechanics_only": bool(mechanics_only or stale_lines),
        }
        built: list[dict[str, Any]] = []
        generator._record_built(built, COMPOUND_FAMILY, scenario, str(scene.source.get("kind") or "scene"))
        return self.attach_auxiliary(built[0], scene)

    @staticmethod
    def _disturbed_channels(scene: Scene, stale_rows: Sequence[int]) -> dict[int, str]:
        """Operator channels on the elements a disturbance or a stale line sits on (for the audit record only)."""
        touched: dict[int, str] = {}
        for atom in scene.atoms:
            if atom.get("kind") == "hif":
                for block in range(4):
                    touched[3 * NB + block * NL + int(atom["branch_row0"])] = "faulted_line"
            elif atom.get("kind") in {"unbalance", "harmonic_source"}:
                for block in (1, 2):
                    touched[block * NB + int(atom["bus"]) - 1] = f"{atom['kind']}_bus"
        for row0 in stale_rows:
            for block in range(4):
                touched.setdefault(3 * NB + block * NL + int(row0), "parameter_line")
        return touched

    def attempt(self, make: Any, label: str) -> dict[str, Any] | None:
        """One draw; a refusal is recorded with its reason and returns ``None``."""
        try:
            return make()
        except ScenarioRejected as rejection:
            self.skipped.append({"class": label, "reason": rejection.reason, "detail": str(rejection)})
            return None


__all__ = [
    "CONTRACT", "GENERATOR_OPTIONS", "ORDERS", "PROFILE", "SENSOR_SIGMA", "SPECTRA_SIGMA", "Scene", "UniformCases",
    "balanced", "one_reference", "phasor_rows", "phasors_of_rows", "positive_sequence", "read_windows", "spectra_rows",
    "telemetry_of_readings", "yard_flows",
]
