"""IEEE 14 cases of every family in one form, for ``minimal_env_v2``.

The compound suites solve the true network on the 65-node node/breaker model, draw sensor noise on the substation
telemetry and read the operator's vector, its sigmas and its exact channels from that telemetry.  A case with a
high-impedance fault, an unbalanced load or a harmonic source used to come out of a three-phase or a harmonic solve
as a plain 122-entry vector with other sigmas, no exact channel, no substation telemetry and no scans; and the
phasors of a balanced case were rotated from a fit of its noisy readings.  Each of these differences names the
family without any physics.  Here every case is made the same way:

* **One base.**  The true network of a case (stale lines at their true values, breakers at their true statuses)
  is dispatched by an optimal power flow and solved on the node/breaker model, as the compound suites do.  Its
  telemetry is the case's noise-free state without a disturbance, and its phasors are those of the same network
  and dispatch with ideal breakers: exactly balanced.
* **A disturbance is a change laid over the base.**  A fault or an unbalanced load is solved on the same true
  network and dispatch in the three-phase model, once with the disturbance and once without; a harmonic source is
  synthesised on the dispatch, with the source and without.  The difference, bus by bus and line end by line end,
  is added to the base's telemetry (``true_network.overlay_telemetry``) and to its phasors.  The solve without a
  fault keeps the faulted line cut at the fault's place, so the difference is the fault's current alone.  A
  disturbance of size zero therefore leaves the base as it is: no case differs from a healthy one by anything
  but what its disturbance does.
* **One generator.**  Every class, with a disturbance or without, is drawn by the compound generator
  (``Round0ScenarioGenerator._compound_scenario``): sensor noise, the operator's vector, eight scans, meter
  errors, the corrected model and the admission by alarm are its own.  This module only hands it the telemetry
  with the disturbance laid over (``compound_disturbance``) and attaches the phasors and spectra.
* **One form of auxiliary data.**  Every case carries phase voltages, both-end phase currents and harmonic
  voltages for its snapshot and for each scan, at one sensor sigma, in one row format and one angle reference.
  The voltages and the spectra are read wherever the substation model has a voltage reading: one row per node of
  the node/breaker model (65), each with a sensor draw of its own, and the currents of a line end name the node
  of its terminal.  A bus that a breaker error splits therefore has the phasors and the spectra of both its
  sections, as it has their SCADA voltage readings, and the operator's model as it stands says which rows stand
  for its buses (``psse_env.minimal.disturbances``).  The rows are the same for every class.
* **Machines and loads.**  The three-phase solves take every unit as a synchronous machine (its dispatch in the
  positive sequence, a reactance in the negative one, ``three_phase_cases.MACHINE_X2_PU``) and every load as a
  constant impedance that draws its dispatched power at the dispatch's voltage.  ``three_phase_model`` selects
  this or the checked-in model (a stiff source at bus 1 beside units and loads that hold their power in every
  phase), which stays for comparison.

Nothing here is read by the environment.  These are generator-side routines; the labels they write go to the
audit side of the envelope, and the only fields a policy can reach are measurements.
"""
from __future__ import annotations

import cmath
import copy
import json
import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from psse_env.providers.scenario_generator import (
    COMPOUND_BREAKER_EFFECTS,
    COMPOUND_FAMILY,
    CompoundSpec,
    DEFAULT_COMPOUND_CLASSES,
    HARMONIC_MONITOR_ORDERS,
    HARMONIC_MONITOR_SIGMA_COMPLEX_RMS,
    HARMONIC_SOURCE_CANDIDATES,
    HARMONIC_THD_RANGE,
    PMU_PHASOR_SIGMA_PU,
    Round0ScenarioGenerator,
    ScenarioRejected,
)
from psse_env.providers.true_network import (
    TrueReadings,
    bus_names,
    harmonic_footprint,
    no_change,
    overlay_telemetry,
    section_of,
    three_phase_readings,
)

NB, NL = 14, 20
#: One sensor sigma per rectangular component for every phasor of every case, and for every harmonic voltage.
SENSOR_SIGMA = float(PMU_PHASOR_SIGMA_PU)
SPECTRA_SIGMA = float(HARMONIC_MONITOR_SIGMA_COMPLEX_RMS) / math.sqrt(2.0)
ORDERS = tuple(int(order) for order in HARMONIC_MONITOR_ORDERS)
#: The evidence profile the cases are stored under: it keeps the auxiliary streams and nothing computed from
#: the truth.  The minimal environment hands them to its kernel itself and runs the estimator on SCADA alone.
PROFILE = "wls_gated_diagnostics"
CONTRACT = "uniform_cases_v2"
#: The generator options of the compound suites (``research.compound_errors.build_suite.GENERATOR_OPTIONS``).
GENERATOR_OPTIONS: dict[str, Any] = {
    "evidence_profile": "scada_only", "admission_mode": "physical", "normalized_residual_threshold": 4.0,
    "min_measurement_error_sigma": 10.0, "validate": True,
}
#: The three-phase model a disturbance is solved in (``three_phase_cases.solve``): machines and constant-impedance
#: loads, or the checked-in files as they are.
MODEL_MACHINES = "machines_impedance_loads"
MODEL_CHECKED_IN = "checked_in"
THREE_PHASE_MODELS = (MODEL_MACHINES, MODEL_CHECKED_IN)
#: The form of the auxiliary rows a case declares: one voltage row and one spectrum row per node.
AUXILIARY_ROWS = "per_node"
DISTURBANCES = ("hif", "unbalance", "harmonic")
#: Where a fault's line may sit against the stale line of the same case.
FAULT_RELATIONS = ("any", "same_line", "shared_bus", "distant")
#: The corpus rows a fault and an unbalanced load are drawn from, and the label key the truth lists them under.
LABEL_SCENARIOS = {"hif": "high_impedance_fault", "unbalance": "three_phase_imbalance"}
TRUTH_KEYS = {"hif": "true_hif_errors", "unbalance": "true_unbalance_errors", "harmonic": "true_harmonic_errors"}
_A = cmath.exp(2j * math.pi / 3.0)
_PHASES = np.array([1.0 + 0.0j, _A.conjugate(), _A])     # a, b (120 degrees behind), c (120 degrees ahead)


# ------------------------------------------------------------------ phasors and spectra: one format


def balanced(value: complex) -> np.ndarray:
    """The three phase values of a positive-sequence quantity."""
    return complex(value) * _PHASES


def positive_sequence(values: Sequence[complex]) -> complex:
    a, b, c = (complex(value) for value in values)
    return (a + _A * b + _A * _A * c) / 3.0


def named_phasors(voltage_rows: Sequence[Mapping[str, Any]], current_rows: Sequence[Mapping[str, Any]],
                  ) -> tuple[dict[str, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Complex phase values of exporter rows: by bus name of the three-phase model, and by branch row at both ends."""

    def polar(magnitudes: Any, angles: Any) -> np.ndarray:
        return np.asarray(magnitudes, dtype=float) * np.exp(1j * np.deg2rad(np.asarray(angles, dtype=float)))

    by_name = {str(row["bus"]).strip().lower(): polar(row["vln_pu"], row["ang_deg"]) for row in voltage_rows}
    ends = {int(row["branch_row0"]): (polar(row["i_from_pu"], row["ang_from_deg"]), polar(row["i_to_pu"], row["ang_to_deg"]))
            for row in current_rows}
    if sorted(ends) != list(range(NL)):
        raise ValueError("phasor rows must cover the 20 branches once each")
    return by_name, [ends[row0][0] for row0 in range(NL)], [ends[row0][1] for row0 in range(NL)]


def phasors_of_rows(voltage_rows: Sequence[Mapping[str, Any]], current_rows: Sequence[Mapping[str, Any]],
                    rows: Mapping[int, str] | None = None) -> tuple[dict[int, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Complex phase values of exporter rows: by planning bus, and by branch row at the from and the to end.

    ``rows`` names the exporter row that stands for each planning bus (``b4``, or ``b4s`` for the section a
    breaker error cut off); without it every bus is its own row.
    """
    by_name, i_from, i_to = named_phasors(voltage_rows, current_rows)
    rows = {bus: f"b{bus}" for bus in range(1, NB + 1)} if rows is None else {int(bus): str(name).lower() for bus, name in rows.items()}
    if sorted(rows) != list(range(1, NB + 1)) or set(rows.values()) - set(by_name):
        raise ValueError("phasor rows must cover the 14 buses and the 20 branches once each")
    return {bus: by_name[rows[bus]] for bus in range(1, NB + 1)}, i_from, i_to


def one_reference(voltage: Mapping[Any, np.ndarray], i_from: Sequence[np.ndarray], i_to: Sequence[np.ndarray],
                  reference: Any = 1) -> tuple[dict[Any, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """The same phasors with the positive-sequence voltage of bus 1 (the entry ``reference``) at angle zero.

    Two solves leave bus 1 at slightly different angles; turned to one reference, the angle of a stored phasor
    says nothing about which solve made it, and the phasors of two solves can be subtracted.
    """
    turn = cmath.exp(-1j * cmath.phase(positive_sequence(voltage[reference])))
    return ({bus: np.asarray(values, dtype=complex) * turn for bus, values in voltage.items()},
            [np.asarray(values, dtype=complex) * turn for values in i_from],
            [np.asarray(values, dtype=complex) * turn for values in i_to])


def node_phasor_rows(case: Mapping[str, Any], model: Any, voltage: Mapping[str, np.ndarray], i_from: Sequence[np.ndarray],
                     i_to: Sequence[np.ndarray]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rows of complex phase values, the voltages at every node of the substation model: the emitter of a case's phasors.

    A voltage row is a node's (``node``, and ``substation``: the planning bus whose yard the node lies in).  A
    current row is a line's, as before, and names the node of its terminal at each end.
    """
    from psse_env.providers.balanced_phasors import _branch_names, _bus_kv

    kv = _bus_kv(case)
    names = _branch_names(case)
    branch = np.asarray(case["branch"], dtype=float)

    def polar(values: Any) -> tuple[list[float], list[float]]:
        values = np.asarray(values, dtype=complex)
        return [float(abs(value)) for value in values], [float(math.degrees(cmath.phase(value))) for value in values]

    voltage_rows = []
    for node, entry in model.nodes.items():
        planning = int(entry.planning_bus)
        magnitudes, angles = polar(voltage[str(node)])
        voltage_rows.append({"node": str(node), "substation": planning, "kvbase_ln": kv[planning] / math.sqrt(3.0),
                             "vln_pu": magnitudes, "ang_deg": angles})
    current_rows = []
    for row0 in range(NL):
        from_bus, to_bus = int(branch[row0, 0]), int(branch[row0, 1])
        from_magnitudes, from_angles = polar(i_from[row0])
        to_magnitudes, to_angles = polar(i_to[row0])
        current_rows.append({
            "branch": names[row0], "branch_row0": row0, "from_bus": f"b{from_bus}", "to_bus": f"b{to_bus}",
            "from_node": str(model.terminals[(from_bus, to_bus)]), "to_node": str(model.terminals[(to_bus, from_bus)]),
            "ibase_from_a": 100e6 / (math.sqrt(3.0) * kv[from_bus] * 1e3),
            "ibase_to_a": 100e6 / (math.sqrt(3.0) * kv[to_bus] * 1e3),
            "i_from_pu": from_magnitudes, "ang_from_deg": from_angles, "i_to_pu": to_magnitudes, "ang_to_deg": to_angles,
        })
    return voltage_rows, current_rows


def node_spectra_rows(model: Any, spectra: Mapping[int, Mapping[str, complex]] | None, rng: np.random.Generator) -> list[dict[str, Any]]:
    """One sensor draw of the harmonic voltage at every node, all monitored orders in a row (noise alone without ``spectra``)."""
    rows = []
    for node, entry in model.nodes.items():
        values = np.array([complex(spectra[order].get(str(node), 0j)) if spectra else 0j for order in ORDERS], dtype=complex)
        real = values.real + rng.normal(0.0, SPECTRA_SIGMA, len(ORDERS))
        imag = values.imag + rng.normal(0.0, SPECTRA_SIGMA, len(ORDERS))
        rows.append({
            "node": str(node), "substation": int(entry.planning_bus), "h": [int(order) for order in ORDERS],
            "V_real": [float(value) for value in real], "V_imag": [float(value) for value in imag],
            "sigma": SPECTRA_SIGMA, "sigma_semantics": "per_component",
            "sigma_complex_rms": float(HARMONIC_MONITOR_SIGMA_COMPLEX_RMS),
        })
    return rows


def read_labels(path: Any, kind: str, *, corpus: str = "") -> list[dict[str, Any]]:
    """The labels of one kind (``hif`` or ``unbalance``) in a corpus file, each with the window it came from.

    Only the label is used: the fault's line, phase, position and resistance, or the load's bus and phase
    shares.  The case's operating point, network and solve are the generator's own.
    """
    scenario = LABEL_SCENARIOS[kind]
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("scenario") == scenario:
                    rows.append({"kind": kind, "corpus": str(corpus), "window": str(row.get("id")),
                                 "label": copy.deepcopy(dict(row.get("label") or {}))})
    return rows


# ------------------------------------------------------------------ classes


@dataclass(frozen=True)
class DisturbanceSpec(CompoundSpec):
    """A class of cases with physical disturbances, beside the errors of a compound class or alone.

    ``disturbances`` names what the case holds besides its meter, line and breaker errors: any of ``hif``,
    ``unbalance``, ``harmonic``.  ``relation`` places the fault's line against the one stale line.  ``healthy``
    is the class with nothing wrong, whose reported model must not alarm.
    """

    disturbances: tuple[str, ...] = ()
    relation: str = "any"
    healthy: bool = False

    def __post_init__(self) -> None:
        low = int(self.meters[0]) if isinstance(self.meters, (list, tuple)) else int(self.meters)
        errors = low + int(self.parameters) + int(self.breakers)
        kinds = tuple(str(kind) for kind in self.disturbances)
        object.__setattr__(self, "disturbances", kinds)
        if set(kinds) - set(DISTURBANCES) or len(set(kinds)) != len(kinds):
            raise ValueError(f"disturbances must be distinct members of {DISTURBANCES}")
        if self.relation not in FAULT_RELATIONS:
            raise ValueError(f"relation must be one of {FAULT_RELATIONS}")
        if self.relation != "any" and not ("hif" in kinds and self.parameters == 1 and self.breakers == 0):
            raise ValueError("relation places a fault against one stale line")
        if self.healthy and (errors or kinds):
            raise ValueError("a healthy class holds no error and no disturbance")
        if errors:
            super().__post_init__()
        elif not kinds and not self.healthy:
            raise ValueError("a class must hold an error or a disturbance, or be the healthy one")
        else:
            # Nothing for the compound generator to place: only the fields it reads are put in their form.
            if isinstance(self.meters, (list, tuple)):
                object.__setattr__(self, "meters", (int(self.meters[0]), int(self.meters[1])))
            object.__setattr__(self, "breaker_effects", tuple(str(effect) for effect in self.breaker_effects))
            if set(self.breaker_effects) - set(COMPOUND_BREAKER_EFFECTS):
                raise ValueError(f"breaker_effects must be a subset of {COMPOUND_BREAKER_EFFECTS}")

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), "disturbances": list(self.disturbances), "relation": self.relation,
                "healthy": bool(self.healthy)}


#: The classes with a physical disturbance, and the one with nothing wrong.  Stage 1: a disturbance alone, beside a
#: meter error, and a fault beside a stale line in each relation.  Stage 2: an unbalanced load or a source beside a
#: stale line, each disturbance beside a breaker error, and two disturbances.
DISTURBANCE_CLASSES: tuple[DisturbanceSpec, ...] = (
    DisturbanceSpec("hif", disturbances=("hif",)),
    DisturbanceSpec("unbalance", disturbances=("unbalance",)),
    DisturbanceSpec("harmonic", disturbances=("harmonic",)),
    DisturbanceSpec("meter_hif", meters=1, disturbances=("hif",)),
    DisturbanceSpec("meter_unbalance", meters=1, disturbances=("unbalance",)),
    DisturbanceSpec("meter_harmonic", meters=1, disturbances=("harmonic",)),
    DisturbanceSpec("rx_hif_same_line", parameters=1, disturbances=("hif",), relation="same_line"),
    DisturbanceSpec("rx_hif_shared_bus", parameters=1, disturbances=("hif",), relation="shared_bus"),
    DisturbanceSpec("rx_hif_distant", parameters=1, disturbances=("hif",), relation="distant"),
    DisturbanceSpec("rx_unbalance", parameters=1, disturbances=("unbalance",)),
    DisturbanceSpec("rx_harmonic", parameters=1, disturbances=("harmonic",)),
    DisturbanceSpec("cb_hif", breakers=1, disturbances=("hif",)),
    DisturbanceSpec("cb_unbalance", breakers=1, disturbances=("unbalance",)),
    DisturbanceSpec("cb_harmonic", breakers=1, disturbances=("harmonic",)),
    DisturbanceSpec("hif_unbalance", disturbances=("hif", "unbalance")),
    DisturbanceSpec("hif_harmonic", disturbances=("hif", "harmonic")),
    DisturbanceSpec("unbalance_harmonic", disturbances=("unbalance", "harmonic")),
    DisturbanceSpec("no_error", healthy=True),
)


def suite_classes() -> dict[str, CompoundSpec]:
    """Every class of a ``minimal_env_v2`` suite by name: the compound classes of ``v1``, then the ones above."""
    return {spec.name: spec for spec in (*DEFAULT_COMPOUND_CLASSES, *DISTURBANCE_CLASSES)}


# ------------------------------------------------------------------ scenes


@dataclass
class Network:
    """The true network of one case and its dispatch."""

    load_scale: float
    true_reference: dict[str, Any]                 # the planning case at the load level, stale lines at their true values
    true_map: dict[str, bool]                      # the breakers whose true status differs from the normal map
    states: dict[str, bool]                        # every breaker's true status
    node_to_bus: dict[str, int]                    # node -> bus of the contracted true case
    meter_nodes: dict[int, str]                    # the operator's voltage-meter node of each planning bus
    dispatch: dict[str, Any]                       # the optimal power flow of the contracted true case
    parameters: list[dict[str, Any]] = field(default_factory=list)
    breakers: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Scene:
    """The noise-free physical state one case is made from."""

    telemetry: dict[str, Any]                      # noise-free substation telemetry of the true state
    voltage: dict[str, np.ndarray]                 # node -> the three phase voltages (per unit, bus 1 at angle zero)
    i_from: list[np.ndarray]                       # branch row -> the three phase currents entering at the from end
    i_to: list[np.ndarray]                         # ... and at the to end
    network: Network
    spectra: dict[int, dict[str, complex]] | None = None    # order -> harmonic voltage at each node (None: no distortion)
    truth: dict[str, list[dict[str, Any]]] = field(default_factory=dict)    # disturbance labels (audit side)
    atoms: list[dict[str, Any]] = field(default_factory=list)              # the disturbances, as the audit record lists them
    source: dict[str, Any] = field(default_factory=dict)                   # where the state came from

    @property
    def load_scale(self) -> float:
        return float(self.network.load_scale)

    @property
    def meter_nodes(self) -> dict[int, str]:
        return self.network.meter_nodes


def scene_gap(first: Scene, second: Scene) -> dict[str, float]:
    """The largest difference between two scenes of one network: per kind of reading, phasor and spectrum."""

    def numbers(value: Any) -> np.ndarray:
        if isinstance(value, Mapping):
            return np.array([complex(value[key]) for key in sorted(value)], dtype=complex)
        return np.asarray(value, dtype=complex).ravel()

    gap: dict[str, float] = {}
    for key in ("node_vm", "node_pinj", "node_qinj", "branch_pf", "branch_qf", "branch_pt", "branch_qt", "cb_p", "cb_q"):
        a, b = numbers(first.telemetry[key]), numbers(second.telemetry[key])
        gap[key] = float(np.max(np.abs(a - b))) if a.size else 0.0
    gap["phasor_voltage"] = max(float(np.max(np.abs(first.voltage[node] - second.voltage[node]))) for node in first.voltage)
    gap["phasor_current"] = max(float(np.max(np.abs(a - b))) for a, b in zip([*first.i_from, *first.i_to], [*second.i_from, *second.i_to]))
    zeros: dict[int, dict[str, complex]] = {order: {} for order in ORDERS}
    a, b = first.spectra or zeros, second.spectra or zeros
    gap["spectra"] = max((abs(complex(a[order].get(node, 0j)) - complex(b[order].get(node, 0j)))
                          for order in ORDERS for node in set(a[order]) | set(b[order])), default=0.0)
    return gap


class UniformCases:
    """Draws cases of every family in the form of the compound suites, with their auxiliary data."""

    def __init__(self, *, seed: int, derived_case_dir: Any, generator_options: Mapping[str, Any] | None = None,
                 solo_effects: bool = True, three_phase_model: str = MODEL_MACHINES) -> None:
        if three_phase_model not in THREE_PHASE_MODELS:
            raise ValueError(f"three_phase_model must be one of {THREE_PHASE_MODELS}")
        self.three_phase_model = str(three_phase_model)
        self.seed = int(seed)
        self.generator = Round0ScenarioGenerator(seed=self.seed, derived_case_dir=str(derived_case_dir),
                                                 compound_solo_effects=bool(solo_effects),
                                                 **dict(generator_options or GENERATOR_OPTIONS))
        self.model = self.generator._full_topology_model()
        self.case14 = self.generator._clean_case()
        #: Labels still to be used, per kind: a fault or an unbalanced load takes the next one that fits.
        self.labels: dict[str, list[dict[str, Any]]] = {"hif": [], "unbalance": []}
        self.skipped: list[dict[str, Any]] = []
        self._scene: Scene | None = None

    @property
    def rng(self) -> np.random.Generator:
        return self.generator._rng

    # -------------------------------------------------------------- the base: a true network and its balanced state

    def network(self, load_scale: float, atoms: Sequence[Mapping[str, Any]]) -> tuple[Network, dict[str, Any]]:
        """The true network of a compound record's atoms, dispatched and solved: the generator's own physics."""
        generator = self.generator
        parameters = [copy.deepcopy(dict(atom)) for atom in atoms if atom.get("kind") == "parameter"]
        breakers = [copy.deepcopy(dict(atom)) for atom in atoms if atom.get("kind") == "breaker"]
        true_reference = generator._with_impedances(generator._scaled_case14(float(load_scale)), parameters)
        true_map = {str(atom["cb_name"]): bool(atom["true_cb_closed"]) for atom in breakers}
        telemetry, info = generator._compound_physics(true_reference, true_map, tag=f"scene:{load_scale}")
        return self._network(load_scale, true_reference, true_map, info, parameters, breakers), telemetry

    def _network(self, load_scale: float, true_reference: Mapping[str, Any], true_map: Mapping[str, bool], info: Mapping[str, Any],
                 parameters: Sequence[Mapping[str, Any]], breakers: Sequence[Mapping[str, Any]]) -> Network:
        from Transmission.ieee14_full_measurements import flipped_case, main_section_nodes

        truth_case, _info, _removed = flipped_case(true_reference, dict(true_map), model=self.model)
        dispatch = self.generator._solve_ac_opf(truth_case)
        if dispatch is None:
            raise ScenarioRejected("opf_diverged", f"load_scale={load_scale}")
        return Network(load_scale=float(load_scale), true_reference=dict(true_reference), true_map=dict(true_map),
                       states=self.model.states(dict(true_map)), node_to_bus=dict(info["node_to_bus"]),
                       meter_nodes=dict(main_section_nodes(self.model, info["node_to_bus"], [])), dispatch=dispatch,
                       parameters=[copy.deepcopy(dict(atom)) for atom in parameters],
                       breakers=[copy.deepcopy(dict(atom)) for atom in breakers])

    def balanced_scene(self, network: Network, telemetry: Mapping[str, Any]) -> Scene:
        """A true network without a disturbance: its telemetry, and the phasors of its dispatch with ideal breakers.

        The voltage of a node is that of the bus of the true network it lies on (zero where the telemetry has it
        de-energised); the current of a line is what it carries at its two ends.
        """
        from pypower.idx_brch import BR_STATUS, F_BUS, PF, PT, QF, QT, T_BUS
        from pypower.idx_bus import BUS_I, VA, VM

        bus = np.asarray(network.dispatch["bus"], dtype=float)
        branch = np.asarray(network.dispatch["branch"], dtype=float)
        base = float(network.dispatch["baseMVA"])
        row_of = {int(row[BUS_I]): position for position, row in enumerate(bus)}
        if branch.shape[0] != NL:
            raise ValueError("the contracted case must keep the 20 branch rows")

        def volts(number: int) -> complex:
            row = bus[row_of[int(number)]]
            return complex(row[VM] * cmath.exp(1j * math.radians(row[VA])))

        def at(node: str) -> complex:
            return volts(network.node_to_bus[node]) if telemetry["node_vm"][node] > 0.0 else 0j

        def current(power: complex, level: complex) -> np.ndarray:
            return balanced((power / level).conjugate()) if abs(level) > 0.0 else np.zeros(3, dtype=complex)

        voltage = {str(node): balanced(at(node)) for node in self.model.nodes}
        i_from, i_to = [], []
        for row in branch:
            live = row[BR_STATUS] > 0
            i_from.append(current(complex(row[PF], row[QF]) / base, volts(row[F_BUS])) if live else np.zeros(3, dtype=complex))
            i_to.append(current(complex(row[PT], row[QT]) / base, volts(row[T_BUS])) if live else np.zeros(3, dtype=complex))
        voltage, i_from, i_to = one_reference(voltage, i_from, i_to, reference=str(network.meter_nodes[1]))
        return Scene(telemetry=copy.deepcopy(dict(telemetry)), voltage=voltage, i_from=i_from, i_to=i_to, network=network,
                     source={"kind": "node_breaker_solve", "operating_point": "ac_opf"})

    def compound_scene(self, load_scale: float, atoms: Sequence[Mapping[str, Any]]) -> Scene:
        """The true state of a compound record (``audit.compound``: its load level and atoms), solved again."""
        network, telemetry = self.network(load_scale, atoms)
        return self.balanced_scene(network, telemetry)

    # -------------------------------------------------------------- disturbances, laid over the base

    def _section(self, network: Network) -> dict[str, Any] | None:
        """What the case's breaker error cuts off from its bus, for the three-phase model."""
        if not network.breakers:
            return None
        if len(network.breakers) != 1:
            raise ScenarioRejected("three_phase_model_takes_one_breaker_error", str([atom["cb_name"] for atom in network.breakers]))
        name = str(network.breakers[0]["cb_name"])
        entry = next(entry for entry in self.generator._compound_breaker_catalogue() if entry["cb_name"] == name)
        return section_of(entry)

    def _load_levels(self, network: Network) -> dict[int, float]:
        """The dispatch's voltage at the node of every load: where a load's impedance draws its dispatched power."""
        from pypower.idx_bus import BUS_I, PD, QD, VM

        level = {int(row[BUS_I]): float(row[VM]) for row in np.asarray(network.dispatch["bus"], dtype=float)}
        planning = np.asarray(network.true_reference["bus"], dtype=float)
        out: dict[int, float] = {}
        for row in planning:
            bus = int(row[BUS_I])
            number = network.node_to_bus.get(self.model.equipment["load"][bus])
            if number is not None and int(number) in level and level[int(number)] > 0.0:
                out[bus] = level[int(number)]
            elif row[PD] != 0.0 or row[QD] != 0.0:
                raise ScenarioRejected("load_on_no_bus_of_the_true_network", f"bus {bus}")
        return out

    def disturbed(self, scene: Scene, *, fault: Mapping[str, Any] | None = None, unbalance: Mapping[str, Any] | None = None,
                  harmonic: Mapping[str, Any] | None = None) -> Scene:
        """``scene`` with disturbances on its true network: their change of the readings and of the phasors laid over.

        ``fault``: ``branch_row0``, ``phase``, ``position``, ``resistance_pu``.  ``unbalance``: ``bus`` and
        ``fractions`` (phases a, b, c).  ``harmonic``: ``bus``, ``thd`` and ``seed``.  A fault and an unbalanced
        load are solved together, in one three-phase solve.  A harmonic source beside them is synthesised on the
        balanced dispatch: the two changes are added, which leaves out what each does to the other.
        """
        network = scene.network
        numbers = sorted(set(network.node_to_bus.values()))
        delta: TrueReadings = no_change(numbers)
        voltage = {bus: np.array(values, dtype=complex) for bus, values in scene.voltage.items()}
        i_from = [np.array(values, dtype=complex) for values in scene.i_from]
        i_to = [np.array(values, dtype=complex) for values in scene.i_to]
        spectra = None if scene.spectra is None else {order: dict(values) for order, values in scene.spectra.items()}
        detail: dict[str, Any] = {}

        if fault or unbalance:
            from psse_env.providers import three_phase_cases
            from three_phase_nlm.hif_operating_point import OPFDispatchError

            section = self._section(network)
            common = {
                "impedances": [{"branch_row0": int(atom["branch_row0"]), "r": float(atom["clean_r"]), "x": float(atom["clean_x"])}
                               for atom in network.parameters],
                "section": section,
            }
            if self.three_phase_model == MODEL_MACHINES:
                common["machines"] = dict(three_phase_cases.MACHINE_X2_PU)
                common["load_voltages"] = self._load_levels(network)
            level = {"bus": int(unbalance["bus"]), "fractions": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)} if unbalance else None

            def pair(careful: bool) -> tuple[Any, Any]:
                """The network with the disturbance and without it, both solved the same way."""
                return (three_phase_cases.solve(fault=fault, unbalance=unbalance, careful=careful, **common),
                        three_phase_cases.solve(fault={**fault, "open": True} if fault else None, unbalance=level,
                                                careful=careful, **common))

            try:
                common["op_point"] = three_phase_cases.operating_point_of(network.dispatch, network.true_reference, network.load_scale)
                careful = False
                try:
                    with_it, without = pair(careful)
                except RuntimeError as error:
                    # A unit's bus weakly tied to the network (a breaker error beside it): the default iteration
                    # of the units' voltage regulation does not converge there, and a shorter step does.
                    if "did not converge" not in str(error):
                        raise
                    careful = True
                    with_it, without = pair(careful)
            except OPFDispatchError as error:
                raise ScenarioRejected("three_phase_dispatch_unavailable", str(error)) from error
            except RuntimeError as error:
                if "did not converge" not in str(error) and "stays" not in str(error):
                    raise
                raise ScenarioRejected("three_phase_solve_diverged", str(error)) from error
            names = bus_names(self.model, network.node_to_bus, section)
            delta = delta.plus(three_phase_readings(with_it, names).minus(three_phase_readings(without, names)))
            cut = set(section["nodes"]) if section else set()
            # The bus of the three-phase model every node lies on: ``b4``, or ``b4s`` on the section cut off bus 4.
            row_of = {str(node): (f"b{int(entry.planning_bus)}s" if node in cut else f"b{int(entry.planning_bus)}")
                      for node, entry in self.model.nodes.items()}
            reference = row_of[str(network.meter_nodes[1])]
            new = one_reference(*named_phasors(with_it.voltage_rows, with_it.current_rows), reference=reference)
            old = one_reference(*named_phasors(without.voltage_rows, without.current_rows), reference=reference)
            for node in voltage:
                if np.any(np.abs(voltage[node]) > 0.0):         # a de-energised node stays at zero
                    voltage[node] = voltage[node] + new[0][row_of[node]] - old[0][row_of[node]]
            i_from = [values + new[1][row0] - old[1][row0] for row0, values in enumerate(i_from)]
            i_to = [values + new[2][row0] - old[2][row0] for row0, values in enumerate(i_to)]
            detail["three_phase"] = {"source_rounds": [int(with_it.source_rounds), int(without.source_rounds)],
                                     "section_bus": with_it.section_bus, "model": self.three_phase_model,
                                     "careful_solve": bool(careful)}

        if harmonic:
            planning = int(harmonic["bus"])
            number = int(network.node_to_bus[self.model.equipment["load"][planning]])
            change, by_bus, actual = harmonic_footprint(network.dispatch, number, float(harmonic["thd"]), int(harmonic["seed"]))
            delta = delta.plus(change)
            spectra = {int(order): {str(node): complex(values[int(network.node_to_bus[node])]) for node in self.model.nodes
                                    if node in network.node_to_bus and float(scene.telemetry["node_vm"][node]) > 0.0}
                       for order, values in by_bus.items()}
            detail["harmonic"] = {"actual_thd": float(actual)}

        telemetry = overlay_telemetry(self.model, scene.telemetry, network.states, network.node_to_bus, delta,
                                      reference=network.true_reference, meter_nodes=network.meter_nodes)
        return Scene(telemetry=telemetry, voltage=voltage, i_from=i_from, i_to=i_to, network=network, spectra=spectra,
                     truth=copy.deepcopy(scene.truth), atoms=copy.deepcopy(scene.atoms),
                     source={"kind": "true_network_overlay", "operating_point": "ac_opf", **detail})

    # -------------------------------------------------------------- the compound generator's call

    def _take_label(self, kind: str, fits: Any = None) -> dict[str, Any]:
        """The next unused label of ``kind`` that ``fits``; labels passed over stay for later cases."""
        queue = self.labels[kind]
        for position, item in enumerate(queue):
            if fits is None or fits(item["label"]):
                return queue.pop(position)
        raise ScenarioRejected("no_label_fits" if queue else "no_label_left", kind)

    def _fault_fits(self, relation: str, stale_rows: Sequence[int]) -> Any:
        if relation == "any" or not stale_rows:
            return None
        stale = int(stale_rows[0])

        def fits(label: Mapping[str, Any]) -> bool:
            row0 = int(label["branch_row0"])
            distance, _name = self.generator._parameter_pair_relation(row0, stale) if row0 != stale else (0, "same")
            if relation == "same_line":
                return row0 == stale
            if relation == "shared_bus":
                return row0 != stale and distance == 0
            return row0 != stale and distance >= 1

        return fits

    def _disturbance(self, *, spec: Any, tag: str, load_scale: float, true_reference: Mapping[str, Any],
                     true_map: Mapping[str, bool], parameter_atoms: Sequence[Mapping[str, Any]],
                     breaker_atoms: Sequence[Mapping[str, Any]], telemetry_mean: Mapping[str, Any],
                     info: Mapping[str, Any]) -> dict[str, Any]:
        """What the compound generator asks for once the true network of a case is solved (``compound_disturbance``)."""
        kinds = tuple(getattr(spec, "disturbances", ()))
        network = self._network(load_scale, true_reference, true_map, info, parameter_atoms, breaker_atoms)
        scene = self.balanced_scene(network, telemetry_mean)
        plan: dict[str, Any] = {}
        used: list[dict[str, Any]] = []
        if "hif" in kinds:
            item = self._take_label("hif", self._fault_fits(str(getattr(spec, "relation", "any")),
                                                            [int(atom["branch_row0"]) for atom in parameter_atoms]))
            label = item["label"]
            plan["fault"] = {"branch_row0": int(label["branch_row0"]), "phase": str(label["phase"]).upper(),
                             "position": float(label["split_ratio"]), "resistance_pu": float(label["r_hif_pu"])}
            scene.truth.setdefault(TRUTH_KEYS["hif"], []).append(copy.deepcopy(label))
            scene.atoms.append({"kind": "hif", "line_index1": int(label["branch_row0"]) + 1, "branch_row0": int(label["branch_row0"]),
                                "phase": str(label["phase"]).lower(), "position": float(label["split_ratio"]),
                                "resistance_ohm": float(label["resistance_ohm"]), "resistance_pu": float(label["r_hif_pu"])})
            used.append({key: item[key] for key in ("kind", "corpus", "window")})
        if "unbalance" in kinds:
            item = self._take_label("unbalance")
            label = item["label"]
            shares = (label.get("load_split") or {}).get("fractions") or {}
            plan["unbalance"] = {"bus": int(label["unbalance_bus"]), "fractions": tuple(float(shares[phase]) for phase in ("a", "b", "c"))}
            scene.truth.setdefault(TRUTH_KEYS["unbalance"], []).append(copy.deepcopy(label))
            scene.atoms.append({"kind": "unbalance", "bus": int(label["unbalance_bus"]), "fractions": copy.deepcopy(dict(shares))})
            used.append({key: item[key] for key in ("kind", "corpus", "window")})
        if "harmonic" in kinds:
            plan["harmonic"] = {"bus": int(self.rng.choice(HARMONIC_SOURCE_CANDIDATES)), "thd": float(self.rng.uniform(*HARMONIC_THD_RANGE)),
                                "seed": int(self.rng.integers(2**31 - 1))}
        if plan:
            scene = self.disturbed(scene, **plan)
            scene.source["labels"] = used
        if "harmonic" in kinds:
            source = plan["harmonic"]
            actual = float(scene.source["harmonic"]["actual_thd"])
            scene.truth.setdefault(TRUTH_KEYS["harmonic"], []).append({
                "bus_1based": int(source["bus"]), "thd_target": float(source["thd"]), "actual_thd": actual,
                "load_scale": float(load_scale), "operating_point": "ac_opf"})
            scene.atoms.append({"kind": "harmonic_source", "bus": int(source["bus"]), "thd": actual})
        self._scene = scene
        return {"telemetry": scene.telemetry, "healthy": bool(getattr(spec, "healthy", False)), "present": bool(kinds)}

    def _relations(self, record: Mapping[str, Any]) -> list[dict[str, Any]]:
        """How each disturbance sits against each line and breaker error of the same case (for the audit record)."""
        generator = self.generator
        catalogue = {entry["cb_name"]: entry for entry in generator._compound_breaker_catalogue()}
        atoms = list(record["atoms"])
        out = []
        for i, first in enumerate(atoms):
            if first.get("kind") not in {"parameter", "breaker"}:
                continue
            for j, second in enumerate(atoms):
                kind = second.get("kind")
                if kind not in {"hif", "unbalance", "harmonic_source"}:
                    continue
                buses = generator._line_buses(second["branch_row0"]) if kind == "hif" else {int(second["bus"])}
                if first["kind"] == "parameter":
                    others = generator._line_buses(first["branch_row0"])
                    same = kind == "hif" and int(second["branch_row0"]) == int(first["branch_row0"])
                else:
                    entry = catalogue[first["cb_name"]]
                    others = generator._breaker_buses(entry)
                    same = (kind == "hif" and entry.get("effect") == "dangling_line_terminal"
                            and int(entry.get("equivalent_branch_row0", -1)) == int(second["branch_row0"]))
                distance = int(generator._bus_set_distance(buses, others))
                relation = ("same_line" if same else ("shared_bus" if kind == "hif" else "same_bus") if distance == 0
                            else "one_apart" if distance == 1 else "distant")
                out.append({"atoms": [i, j], "kinds": [first["kind"], kind], "bus_distance": distance, "relation": relation})
        return out

    @staticmethod
    def _disturbed_channels(atoms: Sequence[Mapping[str, Any]]) -> dict[int, str]:
        """Operator channels on the element a disturbance sits on (for the audit record only)."""
        touched: dict[int, str] = {}
        for atom in atoms:
            if atom.get("kind") == "hif":
                for block in range(4):
                    touched[3 * NB + block * NL + int(atom["branch_row0"])] = "faulted_line"
            elif atom.get("kind") in {"unbalance", "harmonic_source"}:
                for block in (1, 2):
                    touched[block * NB + int(atom["bus"]) - 1] = f"{atom['kind']}_bus"
        return touched

    # -------------------------------------------------------------- cases

    def attach_auxiliary(self, scenario: dict[str, Any], scene: Scene) -> dict[str, Any]:
        """Phasors and spectra for the snapshot and for each scan, drawn from the scene's noise-free values.

        A stream of its own per case: attaching the data shifts no other draw of the generator.
        """
        from psse_env.providers.balanced_phasors import noisy_phasors

        rng = np.random.default_rng([self.seed & 0xFFFFFFFF, zlib.crc32(str(scenario["scenario_id"]).encode("utf-8")), 20261204])
        clean_voltages, clean_currents = node_phasor_rows(self.case14, self.model, scene.voltage, scene.i_from, scene.i_to)

        def draw() -> dict[str, Any]:
            voltages, currents = noisy_phasors(clean_voltages, clean_currents, rng, SENSOR_SIGMA)
            return {"three_phase_voltages": voltages, "three_phase_branch_currents": currents,
                    "harmonic_measurements": node_spectra_rows(self.model, scene.spectra, rng)}

        metadata = scenario["metadata"]
        metadata.update(draw())
        metadata["auxiliary_rows"] = AUXILIARY_ROWS
        metadata["three_phase_sigma"] = SENSOR_SIGMA
        metadata["branch_current_sigma_pu"] = SENSOR_SIGMA
        metadata["harmonic_orders"] = list(ORDERS)
        metadata["auxiliary_scans"] = [draw() for _scan in metadata["parameter_scans"]["z_scans"]]
        metadata["evidence_profile"] = PROFILE
        return scenario

    def draw(self, spec: CompoundSpec, index: int) -> dict[str, Any]:
        """One case of ``spec``, through the compound generator; a refusal raises ``ScenarioRejected``.

        A class of ``v1`` (a ``CompoundSpec`` without disturbances) is drawn as its unchanged generator draws it:
        the call that lays a disturbance over the telemetry returns it as it is, and draws nothing.
        """
        generator = self.generator
        self._scene = None
        generator.compound_disturbance = self._disturbance
        try:
            scenario = generator._compound_scenario(spec, int(index))
        finally:
            generator.compound_disturbance = None
        scene = self._scene
        record = scenario["compound"]
        record["contract"] = CONTRACT
        record["atoms"] = [*record["atoms"], *copy.deepcopy(scene.atoms)]
        record["relations"] = [*record["relations"], *self._relations(record)]
        record["source"] = copy.deepcopy(scene.source)
        touched = self._disturbed_channels(scene.atoms)
        for atom in record["atoms"]:
            if atom.get("kind") == "meter" and atom["index"] in touched and not atom.get("on_faulted_element"):
                atom["on_faulted_element"] = True
                atom["faulted_element_kind"] = touched[atom["index"]]
        record["meters_on_faulted_elements"] = sum(1 for atom in record["atoms"] if atom.get("kind") == "meter" and atom.get("on_faulted_element"))
        if scene.truth:
            scenario["hidden_truth"] = copy.deepcopy(scene.truth)
        built: list[dict[str, Any]] = []
        generator._record_built(built, COMPOUND_FAMILY, scenario, str(scene.source.get("kind") or "scene"))
        return self.attach_auxiliary(built[0], scene)

    def cases(self, spec: CompoundSpec, count: int, *, first_index: int = 0, attempts_per_case: int = 8) -> list[dict[str, Any]]:
        """Up to ``count`` cases of ``spec``; refusals are recorded with their reason, and the labels may run out."""
        rows: list[dict[str, Any]] = []
        attempts = 0
        while len(rows) < int(count) and attempts < int(count) * int(attempts_per_case):
            attempts += 1
            try:
                rows.append(self.draw(spec, int(first_index) + attempts))
            except ScenarioRejected as rejection:
                self.skipped.append({"class": spec.name, "reason": rejection.reason, "detail": str(rejection)})
                if rejection.reason == "no_label_left":
                    break
        return rows

    def attempt(self, make: Any, label: str) -> dict[str, Any] | None:
        """One draw; a refusal is recorded with its reason and returns ``None``."""
        try:
            return make()
        except ScenarioRejected as rejection:
            self.skipped.append({"class": label, "reason": rejection.reason, "detail": str(rejection)})
            return None


__all__ = [
    "AUXILIARY_ROWS", "CONTRACT", "DISTURBANCES", "DISTURBANCE_CLASSES", "DisturbanceSpec", "GENERATOR_OPTIONS", "MODEL_CHECKED_IN",
    "MODEL_MACHINES", "Network", "ORDERS", "PROFILE", "SENSOR_SIGMA", "SPECTRA_SIGMA", "Scene", "THREE_PHASE_MODELS",
    "UniformCases", "balanced", "named_phasors", "node_phasor_rows", "node_spectra_rows", "one_reference", "phasors_of_rows",
    "positive_sequence", "read_labels", "scene_gap", "suite_classes",
]
