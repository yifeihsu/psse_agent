"""Cases of every family in one form (``psse_env.providers.disturbance_cases``).

What these tests hold the generator to: a case says nothing about the path that made it.  The compound classes
come out as the unchanged generator draws them; states made without breakers come out as substation telemetry
of the same form; the phasors of every path satisfy the line equations alike and relate to the readings alike;
and every case has one set of fields in one format.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psse_env.providers import disturbance_cases as cases_module
from psse_env.providers.disturbance_cases import (
    GENERATOR_OPTIONS,
    NB,
    NL,
    ORDERS,
    PROFILE,
    SENSOR_SIGMA,
    UniformCases,
    positive_sequence,
    read_windows,
    telemetry_of_readings,
    yard_flows,
)

REPO = Path(__file__).resolve().parents[2]
MEASUREMENTS = REPO / "artifacts" / "measurements"
HIF_CORPUS = MEASUREMENTS / "hif_physical69_main_valid_detectable_8x10_20260923opf" / "samples.jsonl"
UNBALANCE_CORPUS = MEASUREMENTS / "out_measurements_imbalance_currents_ybus_detectable_162_20260923opf" / "samples.jsonl"
AUXILIARY = ("three_phase_voltages", "three_phase_branch_currents", "harmonic_measurements", "three_phase_sigma",
             "branch_current_sigma_pu", "harmonic_orders", "auxiliary_scans")

CASES: UniformCases | None = None
_TEMPORARY: tempfile.TemporaryDirectory | None = None


def setUpModule() -> None:
    global CASES, _TEMPORARY
    _TEMPORARY = tempfile.TemporaryDirectory()
    CASES = UniformCases(seed=20261204, derived_case_dir=_TEMPORARY.name)


def tearDownModule() -> None:
    if _TEMPORARY is not None:
        _TEMPORARY.cleanup()


def _vector(scene) -> np.ndarray:
    from Transmission.ieee14_full_substation import operator_vector_for_layout

    return np.asarray(operator_vector_for_layout(scene.telemetry, CASES.normal_layout), dtype=float)


def _line_equation_gap(scene) -> float:
    """How far the positive-sequence currents are from the nominal line equations at the bus voltages."""
    from pypower.api import ext2int
    from pypower.makeYbus import makeYbus

    internal = ext2int(copy.deepcopy(CASES.case14))
    _ybus, yf, yt = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
    volts = np.array([positive_sequence(scene.voltage[bus]) for bus in range(1, NB + 1)])
    i_from = np.array([positive_sequence(values) for values in scene.i_from])
    i_to = np.array([positive_sequence(values) for values in scene.i_to])
    return float(max(np.abs(i_from - np.asarray(yf @ volts).ravel()).max(), np.abs(i_to - np.asarray(yt @ volts).ravel()).max()))


def _readings_beside_phasors(scene) -> np.ndarray:
    """The readings minus what the phasors give for the same channels (voltage and both-end flows)."""
    from Transmission.ieee14_full_topology import BRANCH_PAIRS

    readings = _vector(scene)
    volts = {bus: positive_sequence(scene.voltage[bus]) for bus in range(1, NB + 1)}
    out = [readings[bus - 1] - abs(volts[bus]) for bus in range(1, NB + 1)]
    for block, (end, currents) in enumerate((("from", scene.i_from), ("from", scene.i_from), ("to", scene.i_to), ("to", scene.i_to))):
        for row0, (from_bus, to_bus) in enumerate(BRANCH_PAIRS):
            power = volts[from_bus if end == "from" else to_bus] * positive_sequence(currents[row0]).conjugate()
            out.append(readings[3 * NB + block * NL + row0] - (power.real if block % 2 == 0 else power.imag))
    return np.asarray(out)


def _three_phase_available() -> bool:
    try:
        import opendssdirect  # noqa: F401
    except Exception:  # pragma: no cover - an environment without the simulator
        return False
    return True


class TelemetryTests(unittest.TestCase):
    def test_readings_of_a_node_breaker_state_give_its_telemetry_back(self) -> None:
        for scale in (0.85, 1.1):
            exact = CASES.healthy_scene(scale).telemetry
            derived = telemetry_of_readings(CASES.model, CASES.generator._scaled_case14(scale), CASES.template,
                                            _vector(CASES.healthy_scene(scale)), meter_nodes=CASES.normal_meter_nodes)
            self.assertEqual(set(derived), set(exact))
            for key in ("nodes", "injection_metered_nodes", "dead_nodes", "sigma", "model_fingerprint"):
                self.assertEqual(derived[key], exact[key], key)
            for key, limit in (("node_pinj", 1e-12), ("node_qinj", 1e-12), ("node_vm", 1e-7), ("cb_p", 3e-5), ("cb_q", 3e-4)):
                self.assertEqual(list(derived[key]), list(exact[key]), key)
                self.assertLess(max(abs(derived[key][name] - exact[key][name]) for name in exact[key]), limit, key)
            for key in ("branch_pf", "branch_qf", "branch_pt", "branch_qt"):
                np.testing.assert_allclose(derived[key], exact[key], rtol=0, atol=1e-12)

    def test_breaker_flows_close_at_every_node(self) -> None:
        states = CASES.model.states(None)
        group = max(CASES.model.components(dict(states)), key=len)
        rng = np.random.default_rng(5)
        entering = {node: complex(rng.normal(), rng.normal()) for node in group}
        mean = sum(entering.values()) / len(group)
        entering = {node: value - mean for node, value in entering.items()}
        flows, _potential = yard_flows(CASES.model, states, entering)
        for node in group:
            leaving = sum(flows[breaker.name] for breaker in CASES.model.breakers if states[breaker.name] and breaker.a == node)
            arriving = sum(flows[breaker.name] for breaker in CASES.model.breakers if states[breaker.name] and breaker.b == node)
            self.assertAlmostEqual(abs(leaving - arriving - entering[node]), 0.0, places=10)

    def test_a_window_keeps_its_own_readings(self) -> None:
        row = read_windows(HIF_CORPUS, "high_impedance_fault")[0]
        scene = CASES.window_scene(row, corpus="valid")
        np.testing.assert_allclose(scene.ideal_readings, row["z_clean"], rtol=0, atol=0)
        np.testing.assert_allclose(_vector(scene) - CASES.breaker_effect(scene.load_scale), row["z_clean"], rtol=0, atol=1e-12)
        self.assertEqual(scene.atoms[0]["line_index1"], int(row["label"]["branch_row0"]) + 1)
        self.assertEqual(scene.source["window"], row["id"])


class OnePathTests(unittest.TestCase):
    """A healthy state through each path: nothing but the operating point may differ."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scale = 1.05
        cls.scenes = {"node_breaker": CASES.healthy_scene(cls.scale),
                      "harmonic": CASES.harmonic_scene(source_bus=9, thd=0.0, load_scale=cls.scale)}
        if _three_phase_available():
            cls.scenes["three_phase"] = CASES.healthy_three_phase_scene(cls.scale)

    def test_the_phasors_of_every_path_satisfy_the_line_equations(self) -> None:
        for name, scene in self.scenes.items():
            self.assertLess(_line_equation_gap(scene), 1e-9, name)
            self.assertAlmostEqual(float(np.angle(positive_sequence(scene.voltage[1]))), 0.0, places=12, msg=name)

    def test_the_readings_stand_beside_the_phasors_alike(self) -> None:
        base = _readings_beside_phasors(self.scenes["node_breaker"])
        self.assertGreater(np.abs(base).max(), 5e-4)        # the breakers' effect is there ...
        for name, scene in self.scenes.items():             # ... and it is the same on every path
            np.testing.assert_allclose(_readings_beside_phasors(scene), base, rtol=0, atol=2e-6, err_msg=name)

    def test_zero_distortion_is_the_healthy_case(self) -> None:
        healthy, harmonic = self.scenes["node_breaker"], self.scenes["harmonic"]
        np.testing.assert_allclose(_vector(harmonic), _vector(healthy), rtol=0, atol=1e-6)
        for order in ORDERS:
            self.assertLess(np.abs(harmonic.spectra[order]).max(), 1e-12)
        for bus in range(1, NB + 1):
            np.testing.assert_allclose(harmonic.voltage[bus], healthy.voltage[bus], rtol=0, atol=1e-8)

    def test_a_three_phase_solve_is_the_same_state_to_a_fifth_of_a_sensor_sigma(self) -> None:
        if "three_phase" not in self.scenes:
            self.skipTest("no three-phase simulator in this environment")
        healthy, simulated = self.scenes["node_breaker"], self.scenes["three_phase"]
        self.assertLess(np.abs(_vector(simulated) - _vector(healthy)).max(), 5e-4)       # readings: sigma 1e-3 and 1e-2
        self.assertLess(max(abs(abs(positive_sequence(simulated.voltage[bus])) - abs(positive_sequence(healthy.voltage[bus])))
                            for bus in range(1, NB + 1)), 0.2 * SENSOR_SIGMA)


class CompoundTests(unittest.TestCase):
    def test_compound_roots_are_the_unchanged_generators_roots(self) -> None:
        from psse_env.providers.scenario_generator import Round0ScenarioGenerator

        for name in ("control_rx", "control_cb"):
            with tempfile.TemporaryDirectory() as folder:
                ours = UniformCases(seed=77, derived_case_dir=folder).compound(name, 2)
                theirs = Round0ScenarioGenerator(seed=77, derived_case_dir=folder, **GENERATOR_OPTIONS).build_compound({name: 2})
                self.assertEqual(len(ours), 2)
                for row, plain in zip(ours, theirs):
                    stripped = copy.deepcopy(row)
                    for key in AUXILIARY:
                        self.assertIn(key, stripped["metadata"])
                        del stripped["metadata"][key]
                    self.assertEqual(stripped["metadata"].pop("evidence_profile"), PROFILE)
                    expected = copy.deepcopy(plain)
                    expected["metadata"].pop("evidence_profile", None)
                    self.assertEqual(json.dumps(stripped, sort_keys=True, default=str),
                                     json.dumps(expected, sort_keys=True, default=str), name)

    def test_the_phasors_of_a_stale_line_case_are_those_of_the_true_network(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            cases = UniformCases(seed=78, derived_case_dir=folder)
            row = cases.compound("control_rx", 1)[0]
            scene = cases.compound_scene(row["compound"]["load_scale"], row["compound"]["atoms"])
        # Against the nominal table the stale line's current is off; against the true network nothing is.
        self.assertGreater(_line_equation_gap(scene), 1e-3)
        np.testing.assert_allclose(_readings_beside_phasors(scene)[:NB], _vector(scene)[:NB]
                                   - np.array([abs(positive_sequence(scene.voltage[bus])) for bus in range(1, NB + 1)]))
        self.assertLess(np.abs(_readings_beside_phasors(scene)).max(), 2e-3)


class FormTests(unittest.TestCase):
    """One set of fields, one format, one sensor sigma, whatever the family."""

    @classmethod
    def setUpClass(cls) -> None:
        from research.compound_errors.build_suite import envelope_of

        cases = UniformCases(seed=79, derived_case_dir=tempfile.mkdtemp(dir=_TEMPORARY.name))
        fault = read_windows(HIF_CORPUS, "high_impedance_fault")
        unbalance = read_windows(UNBALANCE_CORPUS, "three_phase_imbalance")
        cls.roots = {
            "control_rx": cases.compound("control_rx", 1)[0],
            "control_cb": cases.compound("control_cb", 1)[0],
            "hif": cases.assemble(cases.window_scene(fault[0]), name="hif", index=0),
            "meter_hif": cases.assemble(cases.window_scene(fault[1]), name="meter_hif", index=0, meters=1),
            "unbalance": cases.assemble(cases.window_scene(unbalance[0]), name="unbalance", index=0),
            "harmonic": cases.assemble(cases.harmonic_scene(), name="harmonic", index=0),
            "no_error": cases.assemble(cases.healthy_scene(), name="no_error", index=0, alarm=False),
        }
        cls.envelopes = {name: envelope_of(root) for name, root in cls.roots.items()}
        cls.cases = cases

    @staticmethod
    def _shape(value):
        if isinstance(value, dict):
            return {key: FormTests._shape(item) for key, item in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [len(value), FormTests._shape(value[0]) if value else None]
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
            self.assertEqual(root["scenario_family"], reference and self.roots["control_rx"]["scenario_family"], name)
            self.assertEqual(len(metadata["auxiliary_scans"]), len(metadata["parameter_scans"]["z_scans"]), name)

    def test_one_sigma_on_every_channel_of_every_case(self) -> None:
        reference = self.roots["control_rx"]["metadata"]
        for name, root in self.roots.items():
            if "cb" in name:
                continue      # a breaker class reads its vector through the reported map's layout
            self.assertEqual(root["metadata"]["sigma_z"], reference["sigma_z"], name)
            self.assertEqual(root["metadata"]["parameter_scans"]["sigma_z"], reference["parameter_scans"]["sigma_z"], name)

    def test_the_scans_of_a_case_are_draws_about_one_state(self) -> None:
        for name in ("hif", "harmonic", "control_rx"):
            metadata = self.roots[name]["metadata"]
            scans = np.asarray(metadata["parameter_scans"]["z_scans"], dtype=float)
            sigma = np.asarray(metadata["parameter_scans"]["sigma_z"], dtype=float)
            spread = scans.std(axis=0, ddof=1) / sigma
            self.assertLess(abs(float(np.median(spread[np.asarray(metadata["sigma_z"]) > 0])) - 1.0), 0.25, name)
            volts = np.array([[row["vln_pu"][0] for row in scan["three_phase_voltages"]] for scan in metadata["auxiliary_scans"]])
            self.assertLess(abs(float(np.median(volts.std(axis=0, ddof=1))) / SENSOR_SIGMA - 1.0), 0.35, name)

    def test_truth_sits_on_the_audit_side_only(self) -> None:
        for name, envelope in self.envelopes.items():
            execution = json.dumps(envelope["execution"], sort_keys=True, default=str)
            for word in ("true_hif", "true_unbalance", "true_harmonic", "fault_bus", "split_ratio", "thd_target",
                         "unbalance_bus", "load_split", "high_impedance_fault", "tracked_corpus_window", "mechanics_only"):
                self.assertNotIn(word, execution, f"{name}: {word}")
            self.assertEqual(envelope["audit"]["compound"]["class"], name)
            self.assertEqual(envelope["execution"]["metadata"]["evidence_profile"], PROFILE)

    def test_admission_by_alarm(self) -> None:
        cases = self.cases
        fault = read_windows(HIF_CORPUS, "high_impedance_fault")[0]
        before = len(cases.skipped)
        self.assertIsNone(cases.attempt(lambda: cases.assemble(cases.healthy_scene(1.0), name="hif", index=1), "hif"))
        self.assertEqual(cases.skipped[-1]["reason"], "not_alarmed_on_reported_model")
        self.assertIsNone(cases.attempt(lambda: cases.assemble(cases.window_scene(fault), name="no_error", index=1, alarm=False), "no_error"))
        self.assertEqual(cases.skipped[-1]["reason"], "healthy_case_alarms")
        self.assertEqual(len(cases.skipped), before + 2)
        either = cases.assemble(cases.healthy_scene(1.0), name="audit", index=0, alarm=None)
        self.assertFalse(either["compound"]["detection"]["reported_model"]["alarmed"])


class EnvironmentTests(unittest.TestCase):
    """The cases reset in the ``minimal_env_v2`` environment and the true diagnosis clears them."""

    def test_the_true_diagnosis_clears_a_case_of_each_kind(self) -> None:
        from psse_env.minimal import truth
        from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv
        from psse_env.minimal.kernel import NumericalKernel

        if not hasattr(FormTests, "envelopes"):
            FormTests.setUpClass()
        kernel = NumericalKernel()
        expected = {"hif": ["reduce_readings", "locate_hif"], "meter_hif": ["correct_measurements", "reduce_readings", "locate_hif"],
                    "unbalance": ["reduce_readings", "locate_unbalance"], "harmonic": ["reduce_readings", "locate_harmonic_source"],
                    "no_error": [], "control_rx": ["correct_parameters"]}
        for name, tools in expected.items():
            envelope = FormTests.envelopes[name]
            env = MinimalDiagnosisEnv(kernel, contract=CONTRACT_V2)
            self.assertEqual([action["tool"] for action in truth.truth_corrections(envelope, disturbances=True)], tools, name)
            built = truth.build_success(envelope, env)
            self.assertTrue(built["solved"], name)
            self.assertTrue(built["score"]["physical"]["solved"], name)


if __name__ == "__main__":
    unittest.main()
