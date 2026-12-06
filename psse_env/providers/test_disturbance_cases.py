"""Cases of every class in one form (``psse_env.providers.disturbance_cases`` and the two modules it stands on).

What these tests hold the generator to:

* a disturbance is a change laid over the case's undisturbed state and nothing else: one of no size leaves that
  state as it is, to the solver's tolerance, on the normal network, beside a stale line and beside a bus split;
* the three-phase model a fault or an unbalanced load is solved in is the case's own true network: without a
  disturbance its readings are the dispatch's, with a stale line, a split bus or a hanging line end in it, and
  with the machines and the loads as the suites model them (a reactance to the negative sequence at every unit,
  loads of constant impedance);
* the phasors and the spectra are read at every node of the substation model, so each section of a split bus has
  its own;
* a class of ``minimal_env_v1`` comes out as the unchanged generator draws it;
* every case has one set of fields in one format, and its truth sits on the audit side only;
* a disturbance that would be silent, and a case that would still alarm without its disturbance, are refused.

The labels of the faults and unbalanced loads are read from the tracked corpora, so the tests need no built suite.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from psse_env.providers import true_network
from psse_env.providers.disturbance_cases import (
    AUXILIARY_ROWS,
    CONTRACT,
    DISTURBANCE_CLASSES,
    DisturbanceSpec,
    GENERATOR_OPTIONS,
    MODEL_CHECKED_IN,
    MODEL_MACHINES,
    NB,
    NL,
    ORDERS,
    PROFILE,
    SENSOR_SIGMA,
    SPECTRA_SIGMA,
    UniformCases,
    node_phasor_rows,
    node_spectra_rows,
    phasors_of_rows,
    positive_sequence,
    read_labels,
    scene_gap,
    suite_classes,
)
from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, ScenarioRejected

REPO = Path(__file__).resolve().parents[2]
MEASUREMENTS = REPO / "artifacts" / "measurements"
HIF_CORPUS = MEASUREMENTS / "hif_physical69_main_valid_detectable_8x10_20260923opf" / "samples.jsonl"
UNBALANCE_CORPUS = MEASUREMENTS / "out_measurements_imbalance_currents_ybus_detectable_162_20260923opf" / "samples.jsonl"
AUXILIARY = ("three_phase_voltages", "three_phase_branch_currents", "harmonic_measurements", "three_phase_sigma",
             "branch_current_sigma_pu", "harmonic_orders", "auxiliary_scans", "auxiliary_rows")
TELEMETRY_KEYS = ("node_vm", "node_pinj", "node_qinj", "branch_pf", "branch_qf", "branch_pt", "branch_qt", "cb_p", "cb_q")
#: Two solves of one network agree to the three-phase solver's tolerance; a disturbance of no size is held to this.
SOLVER_TOLERANCE = 1e-8
NULL_FAULT = {"branch_row0": 2, "phase": "A", "position": 0.4, "resistance_pu": 1e9}
FAULT = {"branch_row0": 2, "phase": "A", "position": 0.4, "resistance_pu": 30.0}
EQUAL_SHARES = {"bus": 9, "fractions": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)}
UNEQUAL_SHARES = {"bus": 9, "fractions": (0.6, 0.25, 0.15)}
#: The three-phase models: the one the suites are built on, and the checked-in one.
MODELS = (MODEL_MACHINES, MODEL_CHECKED_IN)

CASES: UniformCases | None = None
_TEMPORARY: tempfile.TemporaryDirectory | None = None


def setUpModule() -> None:
    global CASES, _TEMPORARY
    _TEMPORARY = tempfile.TemporaryDirectory()
    CASES = UniformCases(seed=20261204, derived_case_dir=_TEMPORARY.name)


def tearDownModule() -> None:
    if _TEMPORARY is not None:
        _TEMPORARY.cleanup()


def _three_phase_available() -> bool:
    try:
        import opendssdirect  # noqa: F401
    except Exception:  # pragma: no cover - an environment without the simulator
        return False
    return True


def _breaker(effect: str, bus: int | None = None) -> dict:
    """A breaker error of the catalogue as the compound record lists it."""
    entry = next(entry for entry in CASES.generator._compound_breaker_catalogue()
                 if entry["effect"] == effect and (bus is None or bus in entry["affected_planning_buses"]))
    return {"kind": "breaker", "cb_name": str(entry["cb_name"]), "true_cb_closed": bool(entry["true_closed"]),
            "physical_effect": str(entry["effect"])}


def _breaker_named(name: str) -> dict:
    entry = next(entry for entry in CASES.generator._compound_breaker_catalogue() if entry["cb_name"] == name)
    return {"kind": "breaker", "cb_name": str(entry["cb_name"]), "true_cb_closed": bool(entry["true_closed"]),
            "physical_effect": str(entry["effect"])}


#: The breaker that leaves the transformer 5-6 hanging at bus 6: the unit at bus 6 is then tied to the network by
#: two long lines, and the default iteration of its voltage regulation does not converge with loads of constant impedance.
WEAK_TIE = "CB_6_T65_B1"


def _stale(row0: int = 3, r_factor: float = 1.4, x_factor: float = 0.7) -> dict:
    branch = np.asarray(CASES.case14["branch"], dtype=float)
    return {"kind": "parameter", "branch_row0": row0, "clean_r": float(branch[row0, 2]) * r_factor,
            "clean_x": float(branch[row0, 3]) * x_factor}


def _gaps(first: dict, second: dict) -> dict[str, float]:
    """The largest difference between two telemetry records of one breaker map, per kind of reading."""
    out = {}
    for key in TELEMETRY_KEYS:
        a, b = first[key], second[key]
        if isinstance(a, dict):
            if list(a) != list(b):
                raise AssertionError(f"{key}: the two records name other objects")
            a, b = list(a.values()), list(b.values())
        out[key] = float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))) if len(a) else 0.0
    return out


def _loaded_cases(seed: int, folder: str) -> UniformCases:
    cases = UniformCases(seed=seed, derived_case_dir=folder)
    cases.labels["hif"] = read_labels(HIF_CORPUS, "hif", corpus="tracked")
    cases.labels["unbalance"] = read_labels(UNBALANCE_CORPUS, "unbalance", corpus="tracked")
    return cases


class TrueNetworkTests(unittest.TestCase):
    """How a change of the true readings reaches the substation telemetry (``true_network``)."""

    def test_no_change_leaves_the_telemetry_as_it_is(self) -> None:
        for atoms in ([], [_breaker("bus_split", 4)], [_breaker("dangling_line_terminal")]):
            network, telemetry = CASES.network(1.0, atoms)
            numbers = sorted(set(network.node_to_bus.values()))
            self.assertEqual(len(numbers), NB + len(atoms))
            laid = true_network.overlay_telemetry(CASES.model, telemetry, network.states, network.node_to_bus,
                                                  true_network.no_change(numbers), reference=network.true_reference,
                                                  meter_nodes=network.meter_nodes)
            self.assertEqual(sorted(laid), sorted(telemetry))
            self.assertEqual(max(_gaps(laid, telemetry).values()), 0.0)

    def test_the_change_between_two_states_laid_over_the_first_gives_the_second(self) -> None:
        # Two true networks on one breaker map: with a line at its nominal and at another impedance.  The change of
        # the dispatch, laid over the first one's node/breaker telemetry, is the second one's node/breaker telemetry
        # up to what the closed breakers themselves lose, which the overlay leaves at the first state's level.
        for atoms in ([], [_breaker("bus_split", 4)]):
            first, before = CASES.network(1.05, atoms)
            second, after = CASES.network(1.05, [*atoms, _stale()])
            change = true_network.dispatch_readings(second.dispatch).minus(true_network.dispatch_readings(first.dispatch))
            laid = true_network.overlay_telemetry(CASES.model, before, first.states, first.node_to_bus, change,
                                                  reference=first.true_reference, meter_nodes=first.meter_nodes)
            size, left = _gaps(after, before), _gaps(laid, after)
            for key in TELEMETRY_KEYS:
                self.assertGreater(size[key], 2e-3, key)                 # the change is there on every kind of reading
                self.assertLess(left[key], 0.01 * size[key], key)        # and the overlay carries it to within 1%

    def test_breaker_flows_close_at_every_node(self) -> None:
        states = CASES.model.states(None)
        group = max(CASES.model.components(dict(states)), key=len)
        rng = np.random.default_rng(5)
        entering = {node: complex(rng.normal(), rng.normal()) for node in group}
        mean = sum(entering.values()) / len(group)
        entering = {node: value - mean for node, value in entering.items()}
        flows, _potential = true_network.yard_flows(CASES.model, states, entering)
        for node in group:
            leaving = sum(flows[breaker.name] for breaker in CASES.model.breakers if states[breaker.name] and breaker.a == node)
            arriving = sum(flows[breaker.name] for breaker in CASES.model.breakers if states[breaker.name] and breaker.b == node)
            self.assertAlmostEqual(abs(leaving - arriving - entering[node]), 0.0, places=10)

    def test_a_change_no_meter_can_read_is_refused(self) -> None:
        network, telemetry = CASES.network(1.0, [])
        numbers = sorted(set(network.node_to_bus.values()))
        change = true_network.no_change(numbers)
        change.injection[int(network.node_to_bus[network.meter_nodes[7]])] = 0.01 + 0j     # bus 7 has no load and no unit
        with self.assertRaises(ValueError):
            true_network.overlay_telemetry(CASES.model, telemetry, network.states, network.node_to_bus, change,
                                           reference=network.true_reference, meter_nodes=network.meter_nodes)

    def test_readings_of_two_networks_are_not_combined(self) -> None:
        with self.assertRaises(ValueError):
            true_network.no_change(range(1, 15)).plus(true_network.no_change(range(1, 16)))


@unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
class ThreePhaseTests(unittest.TestCase):
    """The three-phase solve of a case's true network (``three_phase_cases``)."""

    def _solved(self, atoms: list[dict], model: str = MODEL_CHECKED_IN, **disturbance):
        from psse_env.providers import three_phase_cases

        network, _telemetry = CASES.network(1.05, atoms)
        section = CASES._section(network)
        options = {}
        if model == MODEL_MACHINES:
            options = {"machines": dict(three_phase_cases.MACHINE_X2_PU), "load_voltages": CASES._load_levels(network)}
        state = three_phase_cases.solve(
            op_point=three_phase_cases.operating_point_of(network.dispatch, network.true_reference, network.load_scale),
            section=section, impedances=[{"branch_row0": atom["branch_row0"], "r": atom["clean_r"], "x": atom["clean_x"]}
                                         for atom in network.parameters], **options, **disturbance)
        return network, section, state

    def test_without_a_disturbance_the_readings_are_the_dispatchs(self) -> None:
        for model in MODELS:
            for label, atoms, section_bus in (("normal", [], None), ("stale line", [_stale()], None),
                                              ("split bus", [_breaker("bus_split", 4)], "b4s"),
                                              ("hanging line end", [_breaker("dangling_line_terminal")], None)):
                label = f"{model}, {label}"
                network, section, state = self._solved(atoms, model)
                if section_bus is None and section is not None:
                    section_bus = f"b{section['bus']}s"
                self.assertEqual(state.section_bus, section_bus, label)
                self.assertEqual(len(state.buses), NB + (1 if section else 0), label)
                names = true_network.bus_names(CASES.model, network.node_to_bus, section)
                gap = true_network.three_phase_readings(state, names).minus(true_network.dispatch_readings(network.dispatch))
                self.assertLess(max(abs(value) for value in gap.vm.values()), 1e-6, label)
                self.assertLess(max(abs(value) for value in gap.injection.values()), 1e-5, label)
                self.assertLess(max(abs(value) for value in gap.load.values()), 1e-6, label)
                self.assertLess(float(max(np.max(np.abs(gap.flow_from)), np.max(np.abs(gap.flow_to)))), 1e-5, label)

    def test_a_weakly_tied_unit_needs_the_careful_iteration(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(RuntimeError) as raised:
                self._solved([_breaker_named(WEAK_TIE)], MODEL_MACHINES)
        self.assertIn("did not converge", str(raised.exception))
        network, section, state = self._solved([_breaker_named(WEAK_TIE)], MODEL_MACHINES, careful=True)
        self.assertTrue(state.detail["careful"])
        names = true_network.bus_names(CASES.model, network.node_to_bus, section)
        gap = true_network.three_phase_readings(state, names).minus(true_network.dispatch_readings(network.dispatch))
        self.assertLess(max(abs(value) for value in gap.vm.values()), 1e-6)
        self.assertLess(max(abs(value) for value in gap.injection.values()), 1e-5)
        self.assertLess(float(max(np.max(np.abs(gap.flow_from)), np.max(np.abs(gap.flow_to)))), 1e-5)
        # On a network the default iteration solves, the careful one ends at the same state.
        _network, _section, plain = self._solved([], MODEL_MACHINES, unbalance=UNEQUAL_SHARES)
        _network, _section, careful = self._solved([], MODEL_MACHINES, unbalance=UNEQUAL_SHARES, careful=True)
        self.assertFalse(plain.detail["careful"])
        self.assertLess(float(np.max(np.abs(careful.readings() - plain.readings()))), 1e-5)

    def test_equal_phase_shares_are_the_balanced_load(self) -> None:
        for model in MODELS:
            _network, _section, plain = self._solved([], model)
            _network, _section, equal = self._solved([], model, unbalance=EQUAL_SHARES)
            self.assertLess(float(np.max(np.abs(equal.readings() - plain.readings()))), SOLVER_TOLERANCE, model)

    def test_a_fault_of_no_size_is_the_line_cut_at_its_place(self) -> None:
        for model in MODELS:
            _network, _section, plain = self._solved([], model)
            _network, _section, null = self._solved([], model, fault=NULL_FAULT)
            _network, _section, cut = self._solved([], model, fault={**NULL_FAULT, "open": True})
            self.assertLess(float(np.max(np.abs(null.readings() - cut.readings()))), SOLVER_TOLERANCE, model)
            # Two segments are not one pi section: against the whole line a fault of no size would show.
            self.assertGreater(float(np.max(np.abs(null.readings() - plain.readings()))), 1e-4, model)

    @staticmethod
    def _sequences(values) -> tuple[complex, complex, complex]:
        """Zero-, positive- and negative-sequence parts of three phase values."""
        a = np.exp(2j * np.pi / 3.0)
        va, vb, vc = (complex(value) for value in values)
        return (va + vb + vc) / 3.0, (va + a * vb + a * a * vc) / 3.0, (va + a * a * vb + a * vc) / 3.0

    @staticmethod
    def _arriving(state, bus: int) -> tuple[np.ndarray, np.ndarray]:
        """The phase voltages of ``bus`` and the phase currents its lines bring to it (what its unit and load take)."""
        voltage, i_from, i_to = phasors_of_rows(state.voltage_rows, state.current_rows)
        branch = np.asarray(CASES.case14["branch"], dtype=float)
        arriving = np.zeros(3, dtype=complex)
        for row0 in range(NL):
            if int(branch[row0, 0]) == bus:
                arriving -= i_from[row0]
            if int(branch[row0, 1]) == bus:
                arriving -= i_to[row0]
        return np.asarray(voltage[bus], dtype=complex), arriving

    def _into_the_unit(self, state, bus: int) -> tuple[tuple, tuple]:
        """The same as sequence quantities."""
        voltage, arriving = self._arriving(state, bus)
        return self._sequences(voltage), self._sequences(arriving)

    def test_a_unit_takes_negative_sequence_current_through_its_reactance(self) -> None:
        from psse_env.providers.three_phase_cases import MACHINE_X2_PU

        # Buses 1 and 8 hold a unit and no load, so what their lines bring is what the unit takes.
        _network, _section, state = self._solved([], MODEL_MACHINES, unbalance=UNEQUAL_SHARES)
        for bus in (1, 8):
            (v0, _v1, v2), (i0, _i1, i2) = self._into_the_unit(state, bus)
            self.assertGreater(abs(i2), 1e-3, bus)
            self.assertLess(abs(v2 / i2 - 1j * MACHINE_X2_PU[bus]), 2e-3 * MACHINE_X2_PU[bus], bus)
            if bus != 1:
                self.assertLess(abs(i0), 1e-6, bus)                # no path to ground at a unit but the one at bus 1
        self.assertAlmostEqual(MACHINE_X2_PU[1], 0.2 * 100.0 / 332.4, places=12)
        self.assertEqual({bus: round(value, 6) for bus, value in MACHINE_X2_PU.items() if bus != 1},
                         {2: 0.142857, 3: 0.2, 6: 0.2, 8: 0.2})
        # The checked-in model's bus 1 is a stiff source in every sequence: it holds its negative-sequence voltage at zero.
        _network, _section, plain = self._solved([], MODEL_CHECKED_IN, unbalance=UNEQUAL_SHARES)
        self.assertLess(abs(self._into_the_unit(plain, 1)[0][2]), 1e-5)
        self.assertGreater(abs(self._into_the_unit(state, 1)[0][2]), 1e-4)

    def test_a_load_of_constant_impedance_is_one_admittance_in_every_phase(self) -> None:
        """Bus 14 holds a load and nothing else: with the suites' model its three phases are one admittance."""
        from psse_env.providers import three_phase_cases

        def spread(state) -> float:
            voltage, arriving = self._arriving(state, 14)
            admittance = arriving / voltage
            return float(np.max(np.abs(admittance - admittance.mean())) / abs(admittance.mean()))

        _network, _section, state = self._solved([], MODEL_MACHINES, unbalance=UNEQUAL_SHARES)
        self.assertEqual(state.detail["loads"], "constant_impedance")
        self.assertEqual(sorted(int(bus) for bus in state.detail["machines"]), sorted(three_phase_cases.MACHINE_X2_PU))
        self.assertLess(spread(state), 1e-6)
        _network, _section, plain = self._solved([], MODEL_CHECKED_IN, unbalance=UNEQUAL_SHARES)
        self.assertEqual(plain.detail["loads"], "constant_power")
        self.assertGreater(spread(plain), 1e-3)                      # a load of constant power draws more where it has less voltage

    def test_a_fault_draws_its_current_from_one_phase_of_its_line(self) -> None:
        _network, _section, cut = self._solved([], fault={**FAULT, "open": True})
        _network, _section, fault = self._solved([], fault=FAULT)

        def leaving(state) -> np.ndarray:      # what enters a line at its two ends and does not come out: per branch, per phase
            _voltage, i_from, i_to = phasors_of_rows(state.voltage_rows, state.current_rows)
            return np.array([a + b for a, b in zip(i_from, i_to)])

        change = np.abs(leaving(fault) - leaving(cut))
        row0 = FAULT["branch_row0"]
        self.assertGreater(change[row0, 0], 0.02)                                   # about 1 / 30 per unit, in phase A
        others = np.delete(change, row0, axis=0)
        self.assertLess(max(float(others.max()), float(change[row0, 1:].max())), 0.02 * change[row0, 0])
        # The same holds with the machines and the impedance loads: the fault's current is the line's own.
        with_machines = np.abs(leaving(self._solved([], MODEL_MACHINES, fault=FAULT)[2])
                               - leaving(self._solved([], MODEL_MACHINES, fault={**FAULT, "open": True})[2]))
        self.assertGreater(with_machines[row0, 0], 0.02)
        self.assertLess(max(float(np.delete(with_machines, row0, axis=0).max()), float(with_machines[row0, 1:].max())),
                        0.02 * with_machines[row0, 0])


class SpecTests(unittest.TestCase):
    def test_the_suite_classes_are_the_v1_classes_and_the_new_ones(self) -> None:
        classes = suite_classes()
        self.assertEqual(list(classes)[:len(DEFAULT_COMPOUND_CLASSES)], [spec.name for spec in DEFAULT_COMPOUND_CLASSES])
        self.assertEqual(list(classes)[len(DEFAULT_COMPOUND_CLASSES):], [spec.name for spec in DISTURBANCE_CLASSES])
        self.assertEqual(len(classes), len(DEFAULT_COMPOUND_CLASSES) + len(DISTURBANCE_CLASSES))
        for spec in DEFAULT_COMPOUND_CLASSES:
            self.assertIs(classes[spec.name], spec)
        pairs = {tuple(sorted(spec.disturbances)) for spec in DISTURBANCE_CLASSES if len(spec.disturbances) == 2}
        self.assertEqual(pairs, {("harmonic", "hif"), ("hif", "unbalance"), ("harmonic", "unbalance")})

    def test_a_class_says_what_it_holds(self) -> None:
        spec = DisturbanceSpec("x", parameters=1, disturbances=("hif",), relation="same_line")
        self.assertEqual(spec.as_dict()["disturbances"], ["hif"])
        self.assertEqual(spec.as_dict()["relation"], "same_line")
        self.assertFalse(spec.as_dict()["healthy"])
        for options in ({"disturbances": ("flicker",)}, {"disturbances": ("hif", "hif")},
                        {"disturbances": ("unbalance",), "parameters": 1, "relation": "same_line"},      # no fault to place
                        {"disturbances": ("hif",), "relation": "distant"},                             # no stale line
                        {"disturbances": ("hif",), "relation": "next_door", "parameters": 1},
                        {"healthy": True, "disturbances": ("hif",)}, {"healthy": True, "meters": 1}, {}):
            with self.assertRaises(ValueError, msg=str(options)):
                DisturbanceSpec("x", **options)


class SceneTests(unittest.TestCase):
    """A disturbance laid over a base scene (``UniformCases.disturbed``)."""

    def test_node_rows_read_back_as_they_were_written(self) -> None:
        from psse_env.minimal.disturbances import Auxiliary

        scene = CASES.compound_scene(1.0, [_breaker("bus_split", 4)])
        voltages, currents = node_phasor_rows(CASES.case14, CASES.model, scene.voltage, scene.i_from, scene.i_to)
        self.assertEqual([row["node"] for row in voltages], [str(node) for node in CASES.model.nodes])
        self.assertEqual(len(voltages), len(CASES.model.nodes))
        self.assertEqual([row["substation"] for row in voltages], [int(entry.planning_bus) for entry in CASES.model.nodes.values()])
        read = Auxiliary(voltages, currents)
        self.assertTrue(read.voltages_by_node)
        branch = np.asarray(CASES.case14["branch"], dtype=float)
        for node, values in scene.voltage.items():
            np.testing.assert_allclose(read.voltages[node], values, rtol=0, atol=1e-12)
        for row0 in range(NL):
            np.testing.assert_allclose(read.currents[row0]["i_from"], scene.i_from[row0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(read.currents[row0]["i_to"], scene.i_to[row0], rtol=0, atol=1e-12)
            ends = int(branch[row0, 0]), int(branch[row0, 1])
            self.assertEqual((read.terminal_place(row0, 0), read.terminal_place(row0, 1)),
                             (str(CASES.model.terminals[ends]), str(CASES.model.terminals[ends[::-1]])))
            np.testing.assert_allclose(read.terminal_voltage(row0, 0), scene.voltage[str(CASES.model.terminals[ends])], rtol=0, atol=1e-12)
        self.assertAlmostEqual(float(np.angle(positive_sequence(scene.voltage[scene.meter_nodes[1]]))), 0.0, places=12)

    def test_spectra_rows_hold_every_node_and_every_order(self) -> None:
        from psse_env.minimal.disturbances import Auxiliary

        scene = CASES.disturbed(CASES.compound_scene(1.0, []), harmonic={"bus": 9, "thd": 0.15, "seed": 3})
        rows = node_spectra_rows(CASES.model, scene.spectra, np.random.default_rng(1))
        self.assertEqual([row["node"] for row in rows], [str(node) for node in CASES.model.nodes])
        self.assertEqual({tuple(row["h"]) for row in rows}, {tuple(ORDERS)})
        orders, values, sigma = Auxiliary(spectra=rows).spectra
        self.assertEqual(orders, sorted(ORDERS))
        self.assertEqual(set(sigma.values()), {SPECTRA_SIGMA})
        for order in ORDERS:
            for node, value in scene.spectra[order].items():
                self.assertLess(abs(values[node][order] - value), 6 * SPECTRA_SIGMA)

    def test_each_section_of_a_split_bus_has_its_own_voltage(self) -> None:
        scene = CASES.compound_scene(1.05, [_breaker("bus_split", 4)])
        section = CASES._section(scene.network)
        cut = sorted(str(node) for node in section["nodes"])
        main = str(scene.meter_nodes[4])
        self.assertNotIn(main, cut)
        for node in cut[1:]:                                              # one section, one voltage
            np.testing.assert_allclose(scene.voltage[node], scene.voltage[cut[0]], rtol=0, atol=1e-12)
        self.assertGreater(abs(positive_sequence(scene.voltage[cut[0]]) - positive_sequence(scene.voltage[main])), 1e-4)

    def test_the_phasors_of_a_stale_line_case_are_those_of_the_true_network(self) -> None:
        from pypower.api import ext2int
        from pypower.makeYbus import makeYbus

        scene = CASES.compound_scene(1.05, [_stale()])

        def gap(case: dict) -> float:
            internal = ext2int(copy.deepcopy(case))
            _ybus, yf, yt = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
            volts = np.array([positive_sequence(scene.voltage[scene.meter_nodes[bus]]) for bus in range(1, NB + 1)])
            i_from = np.array([positive_sequence(values) for values in scene.i_from])
            i_to = np.array([positive_sequence(values) for values in scene.i_to])
            return float(max(np.abs(i_from - np.asarray(yf @ volts).ravel()).max(), np.abs(i_to - np.asarray(yt @ volts).ravel()).max()))

        self.assertGreater(gap(CASES.case14), 1e-3)                     # the operator's table is off on the stale line ...
        self.assertLess(gap(scene.network.true_reference), 1e-9)        # ... the true network's is not

    @unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
    def test_a_disturbance_of_no_size_leaves_the_scene_as_it_is(self) -> None:
        bases = {"normal": ([], NULL_FAULT), "stale line": ([_stale(2)], NULL_FAULT),
                 "split bus": ([_breaker("bus_split", 4)], {**NULL_FAULT, "branch_row0": 5})}
        for label, (atoms, fault) in bases.items():
            base = CASES.compound_scene(1.05, atoms)
            for kind, plan in (("fault", {"fault": fault}), ("unbalance", {"unbalance": EQUAL_SHARES}),
                               ("source", {"harmonic": {"bus": 9, "thd": 0.0, "seed": 3}}),
                               ("all three", {"fault": fault, "unbalance": EQUAL_SHARES, "harmonic": {"bus": 9, "thd": 0.0, "seed": 3}})):
                gap = scene_gap(CASES.disturbed(base, **plan), base)
                self.assertLess(max(gap.values()), SOLVER_TOLERANCE, f"{label}, {kind}: {gap}")

    @unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
    def test_each_disturbance_changes_what_its_physics_says(self) -> None:
        base = CASES.compound_scene(1.05, [])
        fault = scene_gap(CASES.disturbed(base, fault=FAULT), base)
        self.assertGreater(fault["phasor_current"], 0.01)
        self.assertGreater(fault["branch_pf"], 5e-3)
        self.assertEqual(fault["spectra"], 0.0)
        load = scene_gap(CASES.disturbed(base, unbalance=UNEQUAL_SHARES), base)
        self.assertGreater(load["phasor_voltage"], 0.01)
        self.assertEqual(load["spectra"], 0.0)
        source = CASES.disturbed(base, harmonic={"bus": 9, "thd": 0.15, "seed": 3})
        gap = scene_gap(source, base)
        self.assertEqual(max(gap["phasor_voltage"], gap["phasor_current"]), 0.0)      # the fundamental is the base's
        self.assertGreater(gap["spectra"], 0.01)
        self.assertGreater(gap["node_vm"], 1e-3)                                      # the true-RMS rise of the readings
        self.assertEqual(sorted(source.spectra), sorted(ORDERS))
        self.assertEqual(sorted(source.spectra[ORDERS[0]]), sorted(str(node) for node in CASES.model.nodes))

    @unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
    def test_a_disturbance_reaches_both_sections_of_a_split_bus(self) -> None:
        """The section a breaker error cut off has the disturbance's footprint in its own phasors and spectra."""
        from psse_env.providers.three_phase_cases import MACHINE_X2_PU  # noqa: F401  (the model the scene is solved in)

        base = CASES.compound_scene(1.05, [_breaker("bus_split", 4)])
        section = CASES._section(base.network)
        cut, main = sorted(str(node) for node in section["nodes"])[0], str(base.meter_nodes[4])
        a = np.exp(2j * np.pi / 3.0)

        def negative(values) -> complex:
            return (values[0] + a * a * values[1] + a * values[2]) / 3.0

        self.assertLess(max(abs(negative(base.voltage[cut])), abs(negative(base.voltage[main]))), 1e-12)
        load = CASES.disturbed(base, unbalance=UNEQUAL_SHARES)
        self.assertGreater(abs(negative(load.voltage[cut])), 1e-3)
        self.assertGreater(abs(negative(load.voltage[main])), 1e-3)
        self.assertGreater(abs(negative(load.voltage[cut]) - negative(load.voltage[main])), 1e-5)     # two buses, two voltages
        source = CASES.disturbed(base, harmonic={"bus": 9, "thd": 0.15, "seed": 3})
        order = ORDERS[0]
        self.assertGreater(abs(source.spectra[order][cut]), 1e-4)
        self.assertGreater(abs(source.spectra[order][cut] - source.spectra[order][main]), 1e-6)

    @unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
    def test_a_pair_that_does_not_converge_is_solved_again_carefully(self) -> None:
        base = CASES.compound_scene(1.05, [_breaker_named(WEAK_TIE)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            null = CASES.disturbed(base, unbalance=EQUAL_SHARES)
            load = CASES.disturbed(base, unbalance=UNEQUAL_SHARES)
            fault = CASES.disturbed(base, fault=NULL_FAULT)
        for scene in (null, load, fault):
            self.assertTrue(scene.source["three_phase"]["careful_solve"])
        # Both solves of a pair are made the same way, so a disturbance of no size still leaves the scene as it is.
        self.assertLess(max(scene_gap(null, base).values()), SOLVER_TOLERANCE)
        self.assertLess(max(scene_gap(fault, base).values()), SOLVER_TOLERANCE)
        self.assertGreater(scene_gap(load, base)["phasor_voltage"], 1e-3)
        plain = CASES.disturbed(CASES.compound_scene(1.05, []), unbalance=UNEQUAL_SHARES)
        self.assertFalse(plain.source["three_phase"]["careful_solve"])

    @unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
    def test_the_checked_in_model_is_still_there_and_is_another(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            old = UniformCases(seed=20261204, derived_case_dir=folder, three_phase_model=MODEL_CHECKED_IN)
            self.assertEqual(CASES.three_phase_model, MODEL_MACHINES)
            with self.assertRaises(ValueError):
                UniformCases(seed=1, derived_case_dir=folder, three_phase_model="other")
            base = old.compound_scene(1.05, [])
            ours = CASES.disturbed(CASES.compound_scene(1.05, []), unbalance=UNEQUAL_SHARES)
            theirs = old.disturbed(base, unbalance=UNEQUAL_SHARES)
            self.assertEqual((ours.source["three_phase"]["model"], theirs.source["three_phase"]["model"]), MODELS)
            # A unit that takes negative-sequence current holds the voltage unbalance down.
            self.assertGreater(scene_gap(theirs, base)["phasor_voltage"], 1.2 * scene_gap(ours, base)["phasor_voltage"])

    @unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
    def test_two_breaker_errors_are_outside_the_three_phase_model(self) -> None:
        base = CASES.compound_scene(1.0, [_breaker("bus_split", 4), _breaker("bus_split", 9)])
        with self.assertRaises(ScenarioRejected) as raised:
            CASES.disturbed(base, fault=FAULT)
        self.assertEqual(raised.exception.reason, "three_phase_model_takes_one_breaker_error")


class LabelTests(unittest.TestCase):
    def test_a_corpus_gives_labels_and_the_windows_they_came_from(self) -> None:
        faults = read_labels(HIF_CORPUS, "hif", corpus="tracked")
        loads = read_labels(UNBALANCE_CORPUS, "unbalance", corpus="tracked")
        self.assertEqual((len(faults), len(loads)), (8, 162))
        self.assertEqual(len({row["window"] for row in faults}), len(faults))
        for row in faults:
            self.assertEqual((row["kind"], row["corpus"]), ("hif", "tracked"))
            self.assertLessEqual({"branch_row0", "phase", "split_ratio", "r_hif_pu", "resistance_ohm"}, set(row["label"]))
        for row in loads:
            self.assertLessEqual({"unbalance_bus", "load_split"}, set(row["label"]))
        self.assertEqual(read_labels(HIF_CORPUS, "unbalance"), [])

    def test_a_label_is_used_once_and_a_class_stops_when_none_is_left(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            cases = _loaded_cases(81, folder)
            cases.labels["hif"] = cases.labels["hif"][:1]
            rows = cases.cases(suite_classes()["hif"], 3, attempts_per_case=5)
            self.assertLessEqual(len(rows), 1)
            self.assertEqual(cases.labels["hif"], [])
            self.assertEqual(cases.skipped[-1]["reason"], "no_label_left")
            self.assertLessEqual(len(cases.skipped), 2)        # the one label's draw, if refused, and the stop

    def test_labels_that_do_not_fit_are_kept_for_later_cases(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            cases = _loaded_cases(82, folder)
            # Faults on a transformer row only: no stale line is drawn there, so none fits the same-line class.
            cases.labels["hif"] = [{**item, "label": {**item["label"], "branch_row0": 7}} for item in cases.labels["hif"]]
            self.assertNotIn(7, cases.generator._compound_lines())
            rows = cases.cases(suite_classes()["rx_hif_same_line"], 1, attempts_per_case=3)
            self.assertEqual(rows, [])
            self.assertEqual([entry["reason"] for entry in cases.skipped], ["no_label_fits"] * 3)
            self.assertEqual(len(cases.labels["hif"]), 8)


class DrawTests(unittest.TestCase):
    """Cases drawn through the compound generator: one form, the truth on the audit side, the admission."""

    NAMES = ("control_rx", "control_cb", "hif", "meter_hif", "unbalance", "harmonic", "hif_harmonic", "cb_harmonic",
             "rx_unbalance", "no_error")

    @classmethod
    def setUpClass(cls) -> None:
        from research.compound_errors.build_suite import envelope_of

        cls.folder = tempfile.mkdtemp(dir=_TEMPORARY.name)
        cls.cases = _loaded_cases(79, cls.folder)
        classes = suite_classes()
        cls.roots = {}
        for name in cls.NAMES:
            rows = cls.cases.cases(classes[name], 1, attempts_per_case=30)
            if not rows:
                raise AssertionError(f"{name}: no case in 30 draws: {Counter(entry['reason'] for entry in cls.cases.skipped)}")
            cls.roots[name] = rows[0]
        cls.envelopes = {name: envelope_of(root) for name, root in cls.roots.items()}

    @staticmethod
    def _shape(value):
        if isinstance(value, dict):
            return {key: DrawTests._shape(item) for key, item in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [len(value), DrawTests._shape(value[0]) if value else None]
        return type(value).__name__

    def test_every_case_has_the_same_fields_in_the_same_format(self) -> None:
        reference = self.roots["control_rx"]["metadata"]
        for name, root in self.roots.items():
            metadata = root["metadata"]
            self.assertEqual(sorted(metadata), sorted(reference), name)
            for key in ("three_phase_voltages", "three_phase_branch_currents", "harmonic_measurements", "auxiliary_scans",
                        "parameter_scans", "substation_telemetry", "operator_noise"):
                self.assertEqual(self._shape(metadata[key]), self._shape(reference[key]), f"{name}: {key}")
            for key in ("three_phase_sigma", "branch_current_sigma_pu", "harmonic_orders", "evidence_profile",
                        "topology_model_fingerprint", "structural_zero_indices"):
                self.assertEqual(metadata[key], reference[key], f"{name}: {key}")
            self.assertEqual(root["scenario_family"], self.roots["control_rx"]["scenario_family"], name)
            self.assertEqual(self._shape(self.envelopes[name]["execution"]), self._shape(self.envelopes["control_rx"]["execution"]), name)
            self.assertEqual(len(metadata["auxiliary_scans"]), len(metadata["parameter_scans"]["z_scans"]), name)
            nodes = [str(node) for node in self.cases.model.nodes]
            self.assertEqual(metadata["auxiliary_rows"], AUXILIARY_ROWS, name)
            for rows in (metadata, *metadata["auxiliary_scans"]):
                self.assertEqual([row["node"] for row in rows["three_phase_voltages"]], nodes, name)
                self.assertEqual([row["node"] for row in rows["harmonic_measurements"]], nodes, name)
                self.assertEqual([row["branch_row0"] for row in rows["three_phase_branch_currents"]], list(range(NL)), name)
                self.assertEqual([(row["from_node"], row["to_node"]) for row in rows["three_phase_branch_currents"]],
                                 [(row["from_node"], row["to_node"]) for row in reference["three_phase_branch_currents"]], name)
            self.assertEqual({tuple(row["h"]) for row in metadata["harmonic_measurements"]}, {tuple(ORDERS)}, name)
            self.assertEqual({row["sigma"] for row in metadata["harmonic_measurements"]}, {SPECTRA_SIGMA}, name)
            self.assertEqual(metadata["three_phase_sigma"], SENSOR_SIGMA, name)

    def test_one_sigma_on_every_channel_of_every_case(self) -> None:
        reference = self.roots["control_rx"]["metadata"]
        for name, root in self.roots.items():
            if "cb" in name:
                continue      # a breaker class reads its vector through the reported map's layout
            self.assertEqual(root["metadata"]["sigma_z"], reference["sigma_z"], name)
            self.assertEqual(root["metadata"]["parameter_scans"]["sigma_z"], reference["parameter_scans"]["sigma_z"], name)

    def test_the_scans_of_a_case_are_draws_about_one_state(self) -> None:
        for name in ("hif", "unbalance", "harmonic", "control_rx"):
            metadata = self.roots[name]["metadata"]
            scans = np.asarray(metadata["parameter_scans"]["z_scans"], dtype=float)
            sigma = np.asarray(metadata["parameter_scans"]["sigma_z"], dtype=float)
            spread = scans.std(axis=0, ddof=1) / sigma
            self.assertLess(abs(float(np.median(spread[np.asarray(metadata["sigma_z"]) > 0])) - 1.0), 0.25, name)
            volts = np.array([[row["vln_pu"][0] for row in scan["three_phase_voltages"]] for scan in metadata["auxiliary_scans"]])
            self.assertLess(abs(float(np.median(volts.std(axis=0, ddof=1))) / SENSOR_SIGMA - 1.0), 0.35, name)

    def test_a_case_without_a_source_shows_sensor_noise_in_its_spectra(self) -> None:
        for name in ("hif", "unbalance", "control_rx", "no_error"):
            rows = [row for scan in self.roots[name]["metadata"]["auxiliary_scans"] for row in scan["harmonic_measurements"]]
            values = np.array([[row["V_real"], row["V_imag"]] for row in rows]).ravel()
            self.assertLess(abs(float(values.std()) / SPECTRA_SIGMA - 1.0), 0.1, name)
            self.assertLess(abs(float(values.mean())) / SPECTRA_SIGMA, 0.15, name)
        rows = self.roots["harmonic"]["metadata"]["harmonic_measurements"]
        self.assertGreater(max(abs(complex(real, imaginary)) for row in rows for real, imaginary in zip(row["V_real"], row["V_imag"])),
                           100 * SPECTRA_SIGMA)

    def test_the_record_names_each_disturbance_and_where_its_label_came_from(self) -> None:
        expected = {"control_rx": [], "control_cb": [], "hif": ["hif"], "meter_hif": ["hif"], "unbalance": ["unbalance"],
                    "harmonic": ["harmonic_source"], "hif_harmonic": ["hif", "harmonic_source"], "cb_harmonic": ["harmonic_source"],
                    "rx_unbalance": ["unbalance"], "no_error": []}
        windows = {row["window"] for row in [*read_labels(HIF_CORPUS, "hif"), *read_labels(UNBALANCE_CORPUS, "unbalance")]}
        for name, kinds in expected.items():
            record = self.envelopes[name]["audit"]["compound"]
            self.assertEqual(record["contract"], CONTRACT, name)
            self.assertEqual(record["class"], name)
            self.assertEqual([atom["kind"] for atom in record["atoms"] if atom["kind"] in {"hif", "unbalance", "harmonic_source"}], kinds, name)
            labels = record["source"].get("labels") or []
            self.assertEqual([item["kind"] for item in labels], [kind for kind in kinds if kind != "harmonic_source"], name)
            self.assertLessEqual({item["window"] for item in labels}, windows, name)
            self.assertEqual(record["source"]["kind"], "true_network_overlay" if kinds else "node_breaker_solve", name)
            self.assertEqual("true_model_without_disturbance" in record["detection"], bool(kinds), name)
            truth = self.roots[name].get("hidden_truth") or {}
            self.assertEqual(sorted(truth), sorted({"hif": "true_hif_errors", "unbalance": "true_unbalance_errors",
                                                    "harmonic_source": "true_harmonic_errors"}[kind] for kind in kinds), name)
        breaker = next(atom for atom in self.envelopes["cb_harmonic"]["audit"]["compound"]["atoms"] if atom["kind"] == "breaker")
        relation = next(item for item in self.envelopes["cb_harmonic"]["audit"]["compound"]["relations"]
                        if item.get("kinds") == ["breaker", "harmonic_source"])
        self.assertIn(relation["relation"], {"same_bus", "one_apart", "distant"}, breaker["cb_name"])

    def test_truth_sits_on_the_audit_side_only(self) -> None:
        for name, envelope in self.envelopes.items():
            execution = json.dumps(envelope["execution"], sort_keys=True, default=str)
            for word in ("true_hif", "true_unbalance", "true_harmonic", "fault_bus", "split_ratio", "thd_target", "actual_thd",
                         "unbalance_bus", "load_split", "high_impedance_fault", "r_hif_pu", "resistance_ohm", "true_network_overlay",
                         "hidden_truth", "compound"):
                self.assertNotIn(word, execution, f"{name}: {word}")
            self.assertEqual(sorted(envelope["execution"]), ["case", "evidence_profile", "measurements", "metadata", "scenario_id"], name)
            self.assertEqual(envelope["execution"]["metadata"]["evidence_profile"], PROFILE)

    def test_a_v1_class_is_drawn_as_the_unchanged_generator_draws_it(self) -> None:
        from psse_env.providers.scenario_generator import Round0ScenarioGenerator

        classes = suite_classes()
        for name in ("control_rx", "rx_cb_shared_bus"):
            with tempfile.TemporaryDirectory() as folder:
                ours = UniformCases(seed=77, derived_case_dir=folder).cases(classes[name], 2)
                theirs = Round0ScenarioGenerator(seed=77, derived_case_dir=folder, compound_solo_effects=True,
                                                 **GENERATOR_OPTIONS).build_compound({name: 2})
                self.assertEqual(len(ours), 2)
                self.assertEqual(len(theirs), 2)
                for row, plain in zip(ours, theirs):
                    stripped = copy.deepcopy(row)
                    for key in AUXILIARY:
                        del stripped["metadata"][key]
                    self.assertEqual(stripped["metadata"].pop("evidence_profile"), PROFILE)
                    self.assertEqual(stripped["compound"].pop("contract"), CONTRACT)
                    self.assertEqual(stripped["compound"].pop("source")["kind"], "node_breaker_solve")
                    expected = copy.deepcopy(plain)
                    expected["metadata"].pop("evidence_profile", None)
                    expected["compound"].pop("contract")
                    self.assertEqual(json.dumps(stripped, sort_keys=True, default=str),
                                     json.dumps(expected, sort_keys=True, default=str), name)

    # ------------------------------------------------------------------ admission

    def _draw(self, name: str, answers: dict[int, bool]) -> ScenarioRejected:
        """One draw of ``name`` whose n-th alarm test answers as ``answers`` says; the refusal it ends in."""
        generator = self.cases.generator
        tested = generator._compound_detection
        calls = {"count": 0}

        def detection(*args, **options):
            calls["count"] += 1
            alarmed, detail = tested(*args, **options)
            return answers.get(calls["count"], alarmed), detail

        generator._compound_detection = detection
        try:
            with self.assertRaises(ScenarioRejected) as raised:
                self.cases.draw(suite_classes()[name], 1)
        finally:
            del generator._compound_detection
        return raised.exception

    def test_the_three_alarm_tests_of_a_case_with_a_disturbance(self) -> None:
        # In the order the generator makes them: the reported model on the readings, the corrected model on the
        # readings without the meter errors, and the corrected model on those readings without the disturbance.
        self.assertEqual(self._draw("harmonic", {1: False}).reason, "compound_not_alarmed_on_reported_model")
        self.assertEqual(self._draw("harmonic", {1: True, 2: False}).reason, "disturbance_silent_beside_the_errors")
        refusal = self._draw("harmonic", {1: True, 2: True, 3: True})
        self.assertEqual(refusal.reason, "compound_true_model_not_clean")
        self.assertIn("without the disturbance", str(refusal))

    def test_a_healthy_case_that_alarms_is_refused(self) -> None:
        self.assertEqual(self._draw("no_error", {1: True}).reason, "healthy_case_alarms")
        self.assertFalse(self.envelopes["no_error"]["audit"]["compound"]["detection"]["reported_model"]["alarmed"])

    @unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
    def test_a_fault_of_no_size_is_no_case(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            cases = _loaded_cases(83, folder)
            cases.labels["hif"] = [{**item, "label": {**item["label"], "r_hif_pu": 1e9, "resistance_ohm": 4.761e10}}
                                   for item in cases.labels["hif"]]
            classes = suite_classes()
            self.assertEqual(cases.cases(classes["hif"], 1, attempts_per_case=3), [])
            alone = Counter(entry["reason"] for entry in cases.skipped)
            self.assertGreaterEqual(alone["compound_not_alarmed_on_reported_model"], 2, alone)
            cases.skipped.clear()
            self.assertEqual(cases.cases(classes["meter_hif"], 1, attempts_per_case=3), [])
            beside = Counter(entry["reason"] for entry in cases.skipped)
            self.assertGreaterEqual(beside["disturbance_silent_beside_the_errors"], 2, beside)


class EnvironmentTests(unittest.TestCase):
    """The cases reset in the ``minimal_env_v2`` environment and the true diagnosis clears them."""

    def test_the_true_diagnosis_clears_a_case_of_each_kind(self) -> None:
        from psse_env.minimal import truth
        from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv
        from psse_env.minimal.kernel import NumericalKernel

        if not hasattr(DrawTests, "envelopes"):
            DrawTests.setUpClass()
        kernel = NumericalKernel(derived_case_dir=DrawTests.folder)
        expected = {"hif": ["reduce_readings", "locate_hif"],
                    "meter_hif": ["reduce_readings", "locate_hif", "correct_measurements"],
                    "unbalance": ["reduce_readings", "locate_unbalance"],
                    "harmonic": ["reduce_readings", "locate_harmonic_source"],
                    "hif_harmonic": ["reduce_readings", "reduce_readings", "locate_hif", "locate_harmonic_source"],
                    "cb_harmonic": ["correct_topology", "reduce_readings", "locate_harmonic_source"],
                    "rx_unbalance": ["correct_parameters", "reduce_readings", "locate_unbalance"],
                    "no_error": [], "control_rx": ["correct_parameters"]}
        for name, tools in expected.items():
            envelope = DrawTests.envelopes[name]
            env = MinimalDiagnosisEnv(kernel, contract=CONTRACT_V2)
            self.assertEqual(sorted(action["tool"] for action in truth.truth_corrections(envelope, disturbances=True)), sorted(tools), name)
            built = truth.build_success(envelope, env)
            if name == "rx_unbalance":
                # The line fit reads the repeated scans, each reduced by the terms of its own phasors: it must run.
                # Whether it recovers the line is the estimator's matter (a share of these cases is not solvable).
                fits = [step for step in built["steps"] if step["action"]["tool"] == "correct_parameters"]
                self.assertTrue(fits and all(step["result"].get("error_code") != "tool_failure" for step in fits), name)
                continue
            self.assertTrue(built["solved"], name)
            self.assertTrue(built["score"]["physical"]["solved"], name)


@unittest.skipUnless(_three_phase_available(), "no three-phase simulator in this environment")
class SplitBusTests(unittest.TestCase):
    """A bus split beside a disturbance: each section has its own rows, and the views follow the operator's model."""

    LOOK = {"tool": "inspect", "arguments": {"view": "phasors"}}
    LOOK_SPECTRA = {"tool": "inspect", "arguments": {"view": "spectra"}}

    @classmethod
    def setUpClass(cls) -> None:
        from psse_env.minimal.kernel import NumericalKernel
        from research.compound_errors.build_suite import envelope_of

        cls.folder = tempfile.mkdtemp(dir=_TEMPORARY.name)
        cls.cases = _loaded_cases(79, cls.folder)
        cls.kernel = NumericalKernel(derived_case_dir=cls.folder)
        cls.envelopes = {}
        for name in ("cb_unbalance", "cb_harmonic"):
            for attempt in range(1, 60):
                rows = cls.cases.cases(suite_classes()[name], 1, first_index=1000 * attempt, attempts_per_case=6)
                if rows and any(atom.get("physical_effect") == "bus_split" for atom in rows[0]["compound"]["atoms"]):
                    cls.envelopes[name] = envelope_of(rows[0])
                    break
            else:
                raise AssertionError(f"{name}: no bus split in 59 draws")

    def _env(self):
        from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv

        return MinimalDiagnosisEnv(self.kernel, contract=CONTRACT_V2)

    def _corrected(self, name: str):
        """The environment of a case after its true breaker correction, with the correction's bus count."""
        from psse_env.minimal import truth

        env = self._env()
        env.reset(self.envelopes[name])
        breaker = next(action for action in truth.truth_corrections(self.envelopes[name], disturbances=True)
                       if action["tool"] == "correct_topology")
        observation, result = env.step(breaker)
        self.assertEqual(result["status"], "ok", name)
        return env, observation

    def test_the_views_have_a_row_for_every_bus_of_the_model_as_it_stands(self) -> None:
        from psse_env.minimal import forks
        from psse_env.minimal import observation as view

        for name in self.envelopes:
            env = self._env()
            first = env.reset(self.envelopes[name])
            self.assertEqual([entry["layout_version"] for entry in first["versions"]], [0], name)
            for look, key in ((self.LOOK, "phasors"), (self.LOOK_SPECTRA, "spectra")):
                observation, result = env.step(look)
                self.assertEqual(result, {"status": "ok", "view": key, "version": 0}, name)
                # The reported map has the bus whole: one row for it, read at its voltage meter.
                self.assertEqual([row["bus"] for row in observation["views"][key]["buses"]], list(range(1, NB + 1)), name)
                self.assertEqual(observation["views"][key]["layout_version"], 0, name)
            env, observation = self._corrected(name)
            self.assertEqual([entry["layout_version"] for entry in observation["versions"]], [0, 1], name)
            for look, key in ((self.LOOK, "phasors"), (self.LOOK_SPECTRA, "spectra")):
                env.step({**look, "arguments": {**look["arguments"], "version": 0}})
                shown = env.observation()
                self.assertTrue(forks.is_noop_inspect(shown, {**look, "arguments": {**look["arguments"], "version": 0}}), name)
                self.assertFalse(forks.is_noop_inspect(shown, look), (name, key))       # the corrected model has another bus
                observation, result = env.step(look)
                self.assertEqual(result, {"status": "ok", "view": key, "version": 1}, name)
                table = observation["views"][key]
                self.assertEqual([row["bus"] for row in table["buses"]], list(range(1, NB + 2)), (name, key))
                self.assertEqual((table["version"], table["layout_version"]), (1, 1), name)
                self.assertTrue(forks.is_noop_inspect(observation, look), name)
            lines = observation["views"]["phasors"]["lines"]
            self.assertEqual(len(lines), NL, name)
            self.assertTrue(any(NB + 1 in (row["from"], row["to"]) for row in lines), name)     # the section's own lines
            text = view.user_text(observation)
            self.assertIn("== Phasors (network model of version 1) ==", text)
            self.assertIn("== Spectra (network model of version 1) ==", text)

    def test_the_reduction_reaches_the_voltage_reading_of_each_section(self) -> None:
        from psse_env.minimal.disturbances import Auxiliary, Layout, phasor_reduction
        from three_phase_nlm.branch_current_analysis import sequence_components

        env, _observation = self._corrected("cb_unbalance")
        layout = Layout(self.kernel.providers, env.final_state())
        self.assertEqual(layout.numbers, list(range(1, NB + 2)))
        auxiliary = Auxiliary.from_metadata(self.envelopes["cb_unbalance"]["execution"]["metadata"])
        self.assertTrue(auxiliary.voltages_by_node and auxiliary.spectra_by_node)
        terms = phasor_reduction(layout, auxiliary)[layout.index["Vm"]]
        split = next(int(entry["planning_buses"][0]) for number, entry in
                     env.final_state()["metadata"]["operator_layout"]["sections"].items() if int(number) == NB + 1)
        self.assertNotEqual(layout.meter_nodes[split], layout.meter_nodes[NB + 1])
        for number in (split, NB + 1):
            values = auxiliary.voltages[layout.meter_nodes[number]]
            _zero, positive, _negative = sequence_components(*values)
            self.assertAlmostEqual(terms[layout.row_of_bus[number]], abs(values[0]) - abs(positive), places=12)
            self.assertGreater(abs(terms[layout.row_of_bus[number]]), 10 * SENSOR_SIGMA)       # the load's footprint is there
        self.assertNotAlmostEqual(terms[layout.row_of_bus[split]], terms[layout.row_of_bus[NB + 1]], places=5)

    def test_the_true_diagnosis_leaves_an_estimate_that_does_not_alarm(self) -> None:
        """What the per-bus rows could not give: after the true diagnosis no reading of the cut-off section alarms."""
        from trace_protocol import chi2_threshold
        from psse_env.minimal import truth

        for name, envelope in self.envelopes.items():
            built = truth.build_success(envelope, self._env())
            self.assertTrue(built["solved"], (name, built["score"]["physical"]))
            env = self._env()
            env.reset(envelope)
            for action in built["order"]:
                self.assertEqual(env.step(action)[1]["status"], "ok", (name, action))
            estimate = env.estimate()
            self.assertTrue(estimate["converged"], name)
            limit = chi2_threshold(max(1, int(estimate["chi_square_dof"])), float(self.cases.generator.chi2_alpha))
            self.assertLess(float(estimate["chi_square"]), float(limit), name)
            self.assertLess(float(estimate["max_residual"]), float(self.cases.generator.normalized_residual_threshold), name)
            located = [step for step in built["steps"] if step["action"]["tool"] in ("locate_unbalance", "locate_harmonic_source")]
            self.assertEqual(len(located), 1, name)
            # The bus named is a row of the table the action was chosen on.
            shown = located[0]["observation"]["views"]["spectra" if name == "cb_harmonic" else "phasors"]
            self.assertIn(located[0]["action"]["arguments"]["bus"], [row["bus"] for row in shown["buses"]], name)
            self.assertEqual(located[0]["action"]["arguments"]["bus"],
                             truth.bus_of_load(env, next(atom["bus"] for atom in envelope["audit"]["compound"]["atoms"]
                                                         if atom["kind"] in ("unbalance", "harmonic_source"))), name)

    def test_a_load_is_located_on_the_bus_that_holds_it(self) -> None:
        from psse_env.minimal import truth

        class Standing:
            """An environment as ``bus_of_load`` reads one: a kernel and a state with a layout."""

            def __init__(self, kernel, node_to_bus) -> None:
                self.kernel = kernel
                self.metadata = {} if node_to_bus is None else {"operator_layout": {"node_to_bus": node_to_bus}}

            def final_state(self) -> dict:
                return {"metadata": self.metadata}

        load_node = self.kernel.providers._node_breaker_model().equipment["load"][4]
        self.assertEqual(truth.bus_of_load(Standing(self.kernel, None), 4), 4)                       # no layout: the bus itself
        self.assertEqual(truth.bus_of_load(Standing(self.kernel, {load_node: 4}), 4), 4)
        self.assertEqual(truth.bus_of_load(Standing(self.kernel, {load_node: 15}), 4), 15)           # on the section cut off
        self.assertEqual(truth.bus_of_load(Standing(self.kernel, {load_node: 15}), 9), 9)            # another substation
        self.assertEqual(truth.bus_of_load(Standing(self.kernel, {load_node: None}), 4), 4)          # a node on no bus
        env, _observation = self._corrected("cb_unbalance")
        layout = env.final_state()["metadata"]["operator_layout"]
        for bus in range(1, NB + 1):
            node = self.kernel.providers._node_breaker_model().equipment["load"][bus]
            self.assertEqual(truth.bus_of_load(env, bus), int(layout["node_to_bus"][node]), bus)
            self.assertEqual(truth.bus_of_load(env, bus, 0), bus)                                    # the reported map

    def test_the_truth_looks_again_where_a_correction_changed_the_buses(self) -> None:
        from psse_env.minimal import truth

        envelope = self.envelopes["cb_unbalance"]
        corrections = truth.truth_corrections(envelope, disturbances=True)
        breaker = next(action for action in corrections if action["tool"] == "correct_topology")
        reduction = next(action for action in corrections if action["tool"] == "reduce_readings")
        location = next(action for action in corrections if action["tool"] == "locate_unbalance")

        def looks(order: list[dict]) -> list[int]:
            built = truth.run_order(self._env(), envelope, order)
            self.assertTrue(built["solved"], order)
            tools = [(step["action"]["tool"], step["action"]["arguments"].get("view")) for step in built["steps"]]
            return [position for position, item in enumerate(tools) if item == ("inspect", "phasors")], [item[0] for item in tools]

        places, tools = looks([breaker, reduction, location])                     # the first order tried: one look
        self.assertEqual(len(places), 1)
        self.assertGreater(places[0], tools.index("correct_topology"))
        places, tools = looks([reduction, breaker, location])                     # the look came before the bus was split
        self.assertEqual(len(places), 2)
        self.assertLess(places[0], tools.index("correct_topology"))
        self.assertEqual(tools[places[1] + 1], "locate_unbalance")

    def test_a_fault_on_a_line_of_a_section_without_load_or_generator_is_cleared(self) -> None:
        """With ``CB_2R3_2R4`` open the lines 2-4 and 2-5 hang on a section of bus 2 that has no load and no unit.

        Its injection is a structural zero, so the located fault's share at that end of its line cannot be an
        injection there: it appears at the buses the section connects to, and the estimate stops alarming.
        """
        from trace_protocol import chi2_threshold
        from psse_env.minimal import truth
        from psse_env.minimal.disturbances import Auxiliary, Layout, compute_terms, model_of, phasor_reduction
        from research.compound_errors.build_suite import envelope_of

        faulted = 3                                                        # the line 2-4
        cases = _loaded_cases(83, self.folder)
        generator = cases.generator
        generator._compound_breakers = [entry for entry in generator._compound_breaker_catalogue()
                                        if entry["cb_name"] == "CB_2R3_2R4"]
        self.assertEqual([entry["effect"] for entry in generator._compound_breakers], ["bus_split"])
        on_the_line = [item for item in cases.labels["hif"] if int(item["label"]["branch_row0"]) == faulted]
        cases.labels["hif"] = sorted(on_the_line, key=lambda item: float(item["label"]["r_hif_pu"]))[:6]    # the strongest
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = cases.cases(suite_classes()["cb_hif"], 1, first_index=5000, attempts_per_case=6)
        self.assertEqual(len(rows), 1, cases.skipped)
        envelope = envelope_of(rows[0])
        built = truth.build_success(envelope, self._env())
        self.assertTrue(built["solved"], built["score"]["physical"])
        env = self._env()
        env.reset(envelope)
        for step in built["steps"][:-1]:
            self.assertEqual(env.step(copy.deepcopy(step["action"]))[1]["status"], "ok", step["action"])
        state = env.final_state()
        layout = Layout(self.kernel.providers, state)
        auxiliary = Auxiliary.from_metadata(envelope["execution"]["metadata"])
        end = layout.ends(faulted)[0]
        self.assertEqual(end, NB + 1)                                      # the corrected model has the line on the new bus
        row = layout.row_of_bus[end]
        injections = [layout.index[name].start + row for name in ("Pinj", "Qinj")]
        self.assertTrue(set(injections) <= set(layout.exact))
        terms = compute_terms(layout, auxiliary, model_of(state["metadata"]), state["measurements"])
        self.assertTrue(terms.hif[0]["ok"])
        effect = terms.total - layout.masked(phasor_reduction(layout, auxiliary))
        self.assertEqual([float(effect[index]) for index in injections], [0.0, 0.0])
        # The share of that end is on the section's other line and on the bus at its far end (2-5, bus 5) instead.
        self.assertGreater(abs(effect[layout.index["Pf"].start + 4]), 0.01)
        self.assertGreater(abs(effect[layout.index["Pinj"].start + layout.row_of_bus[5]]), 0.01)
        self.assertNotEqual(float(effect[layout.index["Vm"].start + row]), 0.0)
        estimate = env.estimate()
        self.assertTrue(estimate["converged"])
        limit = chi2_threshold(max(1, int(estimate["chi_square_dof"])), float(generator.chi2_alpha))
        self.assertLess(float(estimate["chi_square"]), float(limit))
        self.assertLess(float(estimate["max_residual"]), float(generator.normalized_residual_threshold))


if __name__ == "__main__":
    unittest.main()
