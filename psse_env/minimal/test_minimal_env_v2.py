"""``minimal_env_v2`` on cases made from the tracked physical corpora (IEEE 14, bus-branch form).

A window of the tracked high-impedance-fault corpus gives the readings and the phase phasors of a snapshot and of
its repeated scans; a row of the unbalance corpus gives an unbalanced load; the harmonic trace generator gives a
harmonic source.  The cases are assembled here, so the tests do not depend on a stored suite.  What is tested is
the contract: the four actions and two views, their refusals, what the estimate reads, what the two corrections
of ``v1`` read beside a disturbance, the terminal score, the truth-built path and the fork plan.  ``v1`` itself
is covered by ``test_minimal_env.py`` and must not change.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psse_env.minimal import forks, truth
from psse_env.minimal import observation as view
from psse_env.minimal.actions import (
    ERROR_ARGUMENTS,
    ERROR_NO_CHANGE,
    ERROR_TOOL,
    ERROR_UNKNOWN_OBJECT,
    ERROR_UNKNOWN_TOOL,
    TOOLS,
    TOOLS_V2,
    tool_schemas,
)
from psse_env.minimal.env import CONTRACT, CONTRACT_V2, MinimalDiagnosisEnv
from psse_env.minimal.episode import ScriptedPolicy, run_episode
from psse_env.minimal.forks import ARGUMENTS_GIVEN, ForkSettings, fork_case
from psse_env.minimal.kernel import NumericalKernel
from psse_env.minimal.rows import demonstration_rows, validate_row
from psse_env.minimal.scoring import disturbance_truth, score_env

REPO = Path(__file__).resolve().parents[2]
MEASUREMENTS = REPO / "artifacts" / "measurements"
HIF_CORPUS = MEASUREMENTS / "hif_physical69_main_valid_detectable_8x10_20260923opf" / "samples.jsonl"
UNBALANCE_CORPUS = MEASUREMENTS / "out_measurements_imbalance_currents_ybus_detectable_162_20260923opf" / "samples.jsonl"
PMU_SIGMA = 1e-4
ORDERS = (5, 7, 11, 13, 17, 19)
SCANS = 8
ROOTS: dict[str, dict] = {}
KERNEL: NumericalKernel | None = None
_TEMPORARY: tempfile.TemporaryDirectory | None = None

REDUCE_PHASORS = {"tool": "reduce_readings", "arguments": {"source": "phasors"}}
REDUCE_SPECTRA = {"tool": "reduce_readings", "arguments": {"source": "spectra"}}
LOOK_PHASORS = {"tool": "inspect", "arguments": {"view": "phasors"}}
LOOK_SPECTRA = {"tool": "inspect", "arguments": {"view": "spectra"}}
RESOLVED = {"tool": "finish", "arguments": {"outcome": "resolved"}}


def _corpus(path: Path, scenario: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row.get("scenario") == scenario]


def _noise_spectra(rng: np.random.Generator) -> list[dict]:
    """Spectra of a case without a harmonic source: sensor noise at every bus and order."""
    return [{"bus": bus, "h": order, "V_real": float(rng.normal(0.0, PMU_SIGMA)), "V_imag": float(rng.normal(0.0, PMU_SIGMA)),
             "sigma": PMU_SIGMA, "sigma_semantics": "per_component"} for bus in range(1, 15) for order in ORDERS]


def _envelope(name: str, family: str, *, measurements, metadata: dict, clean, truth_rows: dict, case: str = "case14",
              tolerances: dict | None = None, auxiliary_scans: list[dict] | None = None) -> dict:
    """A case as the suites store one: what the environment executes on, and the truth beside it."""
    from psse_env.dagger.suite_builder import partition_release_scenario_v1

    flat = {
        "scenario_id": name, "root_scenario_id": name, "scenario_family": family, "network_case": "case14", "case": case,
        "measurements": [float(value) for value in measurements],
        "metadata": {**metadata, "evidence_profile": "wls_gated_diagnostics"},
        "clean_case": "case14", "clean_measurements": [float(value) for value in clean],
        "hidden_truth": copy.deepcopy(truth_rows),
        "error_cardinality": sum(len(value) for value in truth_rows.values()), "source_tier": "tracked_diagnostic_corpus",
    }
    if auxiliary_scans is not None:
        flat["metadata"]["auxiliary_scans"] = copy.deepcopy(auxiliary_scans)
    if tolerances:
        flat["release_audit"] = {"tolerances": dict(tolerances)}
    return partition_release_scenario_v1(flat, split="test")


def _hif_parts(row: dict, rng: np.random.Generator) -> tuple[dict, list[dict]]:
    """Metadata and per-scan auxiliary data of one fault window: eight of its scans, each with its own phasors."""
    scans = row["scans"][:SCANS]
    metadata = {
        "sigma_z": list(row["sigma_z"]),
        "three_phase_voltages": row["three_phase_voltages"], "three_phase_branch_currents": row["three_phase_branch_currents"],
        "three_phase_sigma": PMU_SIGMA, "branch_current_sigma_pu": PMU_SIGMA,
        "harmonic_measurements": _noise_spectra(rng), "harmonic_orders": list(ORDERS),
        "parameter_scans": {"z_scans": [list(scan["z_obs"]) for scan in scans], "sigma_z": list(row["sigma_z"])},
    }
    auxiliary = [{"three_phase_voltages": scan["three_phase_voltages"],
                  "three_phase_branch_currents": scan["three_phase_branch_currents"],
                  "harmonic_measurements": _noise_spectra(rng)} for scan in scans]
    return metadata, auxiliary


def _stale_case(row0: int, factor: float) -> tuple[str, dict]:
    """The operator's case with one line's reactance off by ``factor``, and the truth row that names it."""
    from mcp_server.matpower_server import _load_python_case
    from psse_env.providers.matpower import _render_matpower_case

    ppc = _load_python_case("case14")
    branch = np.array(ppc["branch"], dtype=float, copy=True)
    clean_r, clean_x = float(branch[row0, 2]), float(branch[row0, 3])
    branch[row0, 3] = clean_x * factor
    path = Path(_TEMPORARY.name) / f"stale_line_{row0 + 1}.m"
    path.write_text(_render_matpower_case({**ppc, "branch": branch}, f"stale_line_{row0 + 1}"), encoding="utf-8")
    return str(path), {"branch_row0": row0, "line_index1": row0 + 1, "parameter": "rx", "clean_r": clean_r, "clean_x": clean_x}


def setUpModule() -> None:
    global KERNEL, _TEMPORARY
    from Harmonics.ieee14_verification import BUS
    from mcp_server.matpower_server import _load_python_case
    from psse_env.providers.balanced_phasors import balanced_phasor_rows, noisy_phasors, true_balanced_state
    from Transmission.generate_hse_traces import build_trace

    _TEMPORARY = tempfile.TemporaryDirectory()
    KERNEL = NumericalKernel(derived_case_dir=Path(_TEMPORARY.name) / "derived")
    rng = np.random.default_rng(20261204)
    case14 = _load_python_case("case14")

    window = _corpus(HIF_CORPUS, "high_impedance_fault")[0]
    label = window["label"]
    metadata, auxiliary = _hif_parts(window, rng)
    ROOTS["hif"] = _envelope("v2_hif", "hif", measurements=window["z_obs"], metadata=metadata, clean=window["z_obs"],
                             truth_rows={"true_hif_errors": [label]}, auxiliary_scans=auxiliary)

    # The same window with one flow meter of the faulted line off by 0.2 pu.
    index = 42 + int(label["branch_row0"])
    observed = list(window["z_obs"])
    observed[index] += 0.2
    ROOTS["meter_hif"] = _envelope(
        "v2_meter_hif", "measurement+hif", measurements=observed, metadata=metadata, clean=window["z_obs"],
        truth_rows={"true_hif_errors": [label], "true_measurement_errors": [
            {"index": index, "channel": "Pf", "observed": observed[index], "clean": float(window["z_obs"][index])}]},
        tolerances={"measurement_abs": 3.0 * math.sqrt(2.0) * float(window["sigma_z"][index])}, auxiliary_scans=auxiliary)

    # The same window with the faulted line's reactance stale in the operator's table: a model edit, which a
    # training suite must not use (the table would show it), and which is enough to test the line fit here.
    stale, line_truth = _stale_case(int(label["branch_row0"]), 1.5)
    ROOTS["rx_hif"] = _envelope(
        "v2_rx_hif", "parameter+hif", measurements=window["z_obs"], metadata=metadata, clean=window["z_obs"], case=stale,
        truth_rows={"true_hif_errors": [label], "true_parameter_errors": [line_truth]},
        tolerances={"final_case_abs": max(0.02, 0.10 * max(abs(line_truth["clean_r"]), abs(line_truth["clean_x"])))},
        auxiliary_scans=auxiliary)
    ROOTS["no_scan_data"] = _envelope(
        "v2_rx_hif_bare", "parameter+hif", measurements=window["z_obs"], metadata=metadata, clean=window["z_obs"], case=stale,
        truth_rows={"true_hif_errors": [label], "true_parameter_errors": [line_truth]})

    load = _corpus(UNBALANCE_CORPUS, "three_phase_imbalance")[0]
    voltages, currents = noisy_phasors(load["three_phase_voltages_clean"], load["three_phase_branch_currents_clean"], rng, PMU_SIGMA)
    ROOTS["unbalance"] = _envelope(
        "v2_unbalance", "three_phase_unbalance", measurements=load["z_obs"], clean=load["z_obs"],
        metadata={"sigma_z": list(load["sigma_z"]), "three_phase_voltages": voltages, "three_phase_branch_currents": currents,
                  "three_phase_sigma": PMU_SIGMA, "branch_current_sigma_pu": PMU_SIGMA,
                  "harmonic_measurements": _noise_spectra(rng), "harmonic_orders": list(ORDERS)},
        truth_rows={"true_unbalance_errors": [load["label"]]})

    trace = build_trace(9, 0.15, 7)
    state = (np.asarray(BUS, dtype=float)[:, 7], np.deg2rad(np.asarray(BUS, dtype=float)[:, 8]))
    voltages, currents = noisy_phasors(*balanced_phasor_rows(case14, *state), rng, PMU_SIGMA)
    spectra = [{"bus": int(item["bus_1based"]), "h": int(order), "V_real": float(item["V_complex_noisy"][0]),
                "V_imag": float(item["V_complex_noisy"][1]), "sigma": float(item["sigma"]),
                "sigma_semantics": item.get("sigma_semantics", "per_component")}
               for order, items in trace["harmonic_phasors"].items() for item in items]
    harmonic = {"sigma_z": list(trace["sigma_z"]), "three_phase_voltages": voltages, "three_phase_branch_currents": currents,
                "three_phase_sigma": PMU_SIGMA, "branch_current_sigma_pu": PMU_SIGMA,
                "harmonic_measurements": spectra, "harmonic_orders": list(ORDERS)}
    ROOTS["harmonic"] = _envelope("v2_harmonic", "harmonic", measurements=trace["z_scada_meas"], metadata=harmonic,
                                  clean=trace["z_scada_meas"], truth_rows={"true_harmonic_errors": [{"bus_1based": 9}]})

    healthy = _corpus(HIF_CORPUS, "no_error")[0]
    voltages, currents = noisy_phasors(*balanced_phasor_rows(case14, *true_balanced_state(case14, healthy["z_true"])), rng, PMU_SIGMA)
    ROOTS["healthy"] = _envelope(
        "v2_healthy", "no_error", measurements=healthy["z_obs"], clean=healthy["z_obs"], truth_rows={},
        metadata={"sigma_z": list(healthy["sigma_z"]), "three_phase_voltages": voltages, "three_phase_branch_currents": currents,
                  "three_phase_sigma": PMU_SIGMA, "branch_current_sigma_pu": PMU_SIGMA,
                  "harmonic_measurements": _noise_spectra(rng), "harmonic_orders": list(ORDERS)})
    bare = copy.deepcopy(ROOTS["healthy"])
    for key in ("three_phase_voltages", "three_phase_branch_currents", "harmonic_measurements"):
        bare["execution"]["metadata"].pop(key)
    bare["execution"]["scenario_id"] = "v2_bare"
    ROOTS["bare"] = bare


def tearDownModule() -> None:
    if _TEMPORARY is not None:
        _TEMPORARY.cleanup()


def _env(**options) -> MinimalDiagnosisEnv:
    return MinimalDiagnosisEnv(KERNEL, contract=CONTRACT_V2, **options)


def _fault(name: str = "hif") -> dict:
    return disturbance_truth(ROOTS[name]["audit"]["truth"])["hif"][0]


def _locate(name: str = "hif", **changes) -> dict:
    fault = _fault(name)
    return {"tool": "locate_hif", "arguments": {"line": fault["line"], "phase": fault["phase"], **changes}}


def _run(name: str, actions: list, **options) -> tuple[MinimalDiagnosisEnv, list[dict]]:
    env = _env(**options)
    env.reset(ROOTS[name])
    return env, [env.step(action)[1] for action in actions]


def _current(env: MinimalDiagnosisEnv) -> dict:
    observation = env.observation()
    return next(entry for entry in observation["versions"] if entry["version"] == observation["current_version"])


class ContractTests(unittest.TestCase):
    def test_ten_tools_in_a_fixed_order_and_six_under_v1(self) -> None:
        env = _env()
        env.reset(ROOTS["hif"])
        self.assertEqual([row["function"]["name"] for row in env.tools()], list(TOOLS_V2))
        self.assertEqual(len(TOOLS_V2), 10)
        old = MinimalDiagnosisEnv(KERNEL)
        old.reset(ROOTS["hif"])
        self.assertEqual([row["function"]["name"] for row in old.tools()], list(TOOLS))
        self.assertEqual(old.tools(), tool_schemas(breakers=False))
        self.assertEqual(old.observation()["contract"], CONTRACT)
        self.assertNotIn("views", old.observation())

    def test_v1_knows_none_of_the_new_calls(self) -> None:
        old = MinimalDiagnosisEnv(KERNEL)
        old.reset(ROOTS["hif"])
        for action in (REDUCE_PHASORS, _locate(), {"tool": "locate_unbalance", "arguments": {"bus": 9}},
                       {"tool": "locate_harmonic_source", "arguments": {"bus": 9}}):
            self.assertEqual(old.step(action)[1]["error_code"], ERROR_UNKNOWN_TOOL, action)
        self.assertEqual(old.step(LOOK_PHASORS)[1]["error_code"], ERROR_ARGUMENTS)
        self.assertEqual(old.standing(), {})

    def test_the_same_tools_on_every_case(self) -> None:
        """The tool list and the first prompt's layout do not depend on what the case holds."""
        lists = set()
        for name in ("hif", "unbalance", "harmonic", "healthy", "bare"):
            env = _env()
            observation = env.reset(ROOTS[name])
            lists.add(json.dumps(view.tools(observation), sort_keys=True))
            self.assertEqual(observation["views"], {}, name)
            self.assertNotIn("== Phasors", view.user_text(observation), name)
        self.assertEqual(len(lists), 1)

    def test_arguments_are_checked_by_form(self) -> None:
        env, results = _run("hif", [
            {"tool": "reduce_readings", "arguments": {"source": "waveforms"}},
            {"tool": "reduce_readings", "arguments": {}},
            {"tool": "locate_hif", "arguments": {"line": 3, "phase": "d"}},
            {"tool": "locate_hif", "arguments": {"line": "3", "phase": "a"}},
            {"tool": "locate_hif", "arguments": {"line": 3}},
            {"tool": "locate_unbalance", "arguments": {"bus": 9, "phase": "a"}},
            {"tool": "locate_harmonic_source", "arguments": {"bus": 2.5}},
        ])
        self.assertEqual([result["error_code"] for result in results], [ERROR_ARGUMENTS] * 7)
        self.assertEqual(env.observation()["current_version"], 0)

    def test_unknown_objects_and_repeated_records(self) -> None:
        env, results = _run("hif", [
            {"tool": "locate_hif", "arguments": {"line": 0, "phase": "a"}},
            {"tool": "locate_hif", "arguments": {"line": 21, "phase": "a"}},
            {"tool": "locate_unbalance", "arguments": {"bus": 99}},
            {"tool": "locate_harmonic_source", "arguments": {"bus": 0}},
            REDUCE_PHASORS, REDUCE_PHASORS, _locate(), _locate(),
            {"tool": "locate_unbalance", "arguments": {"bus": 4}}, {"tool": "locate_unbalance", "arguments": {"bus": 4}},
            {"tool": "locate_harmonic_source", "arguments": {"bus": 4}}, {"tool": "locate_harmonic_source", "arguments": {"bus": 4}},
        ])
        codes = [result.get("error_code") for result in results]
        self.assertEqual(codes[:4], [ERROR_UNKNOWN_OBJECT] * 4)
        self.assertEqual(codes[4:], [None, ERROR_NO_CHANGE] * 4)
        self.assertEqual(env.observation()["current_version"], 4)

    def test_a_tool_that_returns_nothing_is_a_tool_failure(self) -> None:
        transformer = next(row["line"] for row in _run("hif", [LOOK_PHASORS])[0].observation()["views"]["phasors"]["lines"]
                           if row["note"] == "xfmr")
        env, results = _run("hif", [{"tool": "locate_hif", "arguments": {"line": transformer, "phase": "a"}}])
        self.assertEqual(results[0]["error_code"], ERROR_TOOL)
        self.assertIn("hif_fit_failure", results[0]["error_detail"])
        self.assertEqual(env.observation()["current_version"], 0)

    def test_a_case_without_the_data_refuses_by_tool_failure(self) -> None:
        env, results = _run("bare", [LOOK_PHASORS, LOOK_SPECTRA, REDUCE_PHASORS, REDUCE_SPECTRA,
                                     {"tool": "locate_hif", "arguments": {"line": 3, "phase": "a"}},
                                     {"tool": "locate_harmonic_source", "arguments": {"bus": 9}},
                                     {"tool": "locate_unbalance", "arguments": {"bus": 9}}])
        self.assertEqual([result.get("error_code") for result in results], [ERROR_TOOL] * 6 + [None])
        self.assertTrue(all("auxiliary_data_missing" in result["error_detail"] for result in results[:6]))


class ViewTests(unittest.TestCase):
    def test_the_phasor_table_is_whole_and_stays(self) -> None:
        env, results = _run("hif", [LOOK_PHASORS, REDUCE_PHASORS])
        self.assertEqual(results[0], {"status": "ok", "view": "phasors", "version": 0})
        observation = env.observation()
        table = observation["views"]["phasors"]
        self.assertEqual((table["version"], table["layout_version"]), (0, 0))
        self.assertEqual([row["bus"] for row in table["buses"]], list(range(1, 15)))
        self.assertEqual([row["line"] for row in table["lines"]], list(range(1, 21)))
        # A reduction leaves the buses of the network model as they are: the table drawn on version 0 is version 1's.
        self.assertEqual([entry["layout_version"] for entry in observation["versions"]], [0, 0])
        text = view.user_text(observation)
        header = "== Phasors (network model of version 0) =="
        self.assertIn(header, text)
        self.assertLess(text.index(header), text.index("== Version 1"))
        self.assertIn("ok: table of the phasors, on the network model of version 0", text)
        fault = _fault()
        by_line = {row["line"]: row for row in table["lines"]}
        phase_column = "s" + fault["phase"]
        self.assertEqual(max(by_line, key=lambda line: by_line[line]["s0"]), fault["line"])
        self.assertEqual(max(("sa", "sb", "sc"), key=lambda column: by_line[fault["line"]][column]), phase_column)

    def test_the_table_does_not_depend_on_the_angle_reference(self) -> None:
        """Every printed quantity is a magnitude or a power: turning all phasors by one angle changes none."""
        turned = copy.deepcopy(ROOTS["hif"])
        metadata = turned["execution"]["metadata"]
        for row in metadata["three_phase_voltages"]:
            row["ang_deg"] = [angle + 37.0 for angle in row["ang_deg"]]
        for row in metadata["three_phase_branch_currents"]:
            row["ang_from_deg"] = [angle + 37.0 for angle in row["ang_from_deg"]]
            row["ang_to_deg"] = [angle + 37.0 for angle in row["ang_to_deg"]]
        first = _run("hif", [LOOK_PHASORS])[0].observation()["views"]["phasors"]
        env = _env()
        env.reset(turned)
        env.step(LOOK_PHASORS)
        second = env.observation()["views"]["phasors"]
        for kind in ("buses", "lines"):
            for left, right in zip(first[kind], second[kind]):
                for key, value in left.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, right[key], places=9, msg=(kind, key))
                    else:
                        self.assertEqual(value, right[key])

    def test_the_spectra_table_names_the_model_it_was_fitted_on(self) -> None:
        env, results = _run("harmonic", [LOOK_SPECTRA])
        self.assertEqual(results[0], {"status": "ok", "view": "spectra", "version": 0})
        table = env.observation()["views"]["spectra"]
        self.assertEqual((table["version"], table["model_version"]), (0, 0))
        self.assertEqual(table["orders"], list(ORDERS))
        self.assertEqual([row["bus"] for row in table["buses"]], list(range(1, 15)))
        fits = {row["bus"]: row["fit"] for row in table["buses"] if row["fit"] is not None}
        self.assertEqual(min(fits, key=fits.get), 9)
        self.assertEqual([row["bus"] for row in table["buses"] if row["fit"] is None], [1])   # the reference bus
        self.assertIn("== Spectra (network model of version 0) ==", view.user_text(env.observation()))

    def test_a_look_changes_no_estimate(self) -> None:
        env = _env()
        before = env.reset(ROOTS["hif"])["versions"][0]["estimate"]
        env.step(LOOK_PHASORS)
        env.step(LOOK_SPECTRA)
        after = env.observation()
        self.assertEqual(after["versions"][0]["estimate"], before)
        self.assertEqual(len(after["versions"]), 1)
        self.assertEqual(after["modifications"], [])


class TermTests(unittest.TestCase):
    def test_a_fault_is_cleared_by_the_reduction_and_its_location(self) -> None:
        env, results = _run("hif", [REDUCE_PHASORS, _locate()])
        self.assertEqual([result["status"] for result in results], ["ok", "ok"])
        versions = env.observation()["versions"]
        raw, reduced, located = (entry["estimate"] for entry in versions)
        self.assertGreater(raw["chi_square"], raw["chi_square_threshold"])
        self.assertGreater(reduced["chi_square"], reduced["chi_square_threshold"])
        self.assertLess(located["chi_square"], located["chi_square_threshold"])
        self.assertEqual(versions[1]["disturbance_model"], {"reductions": ["phasors"], "hif": [], "unbalance": [], "harmonic_sources": []})
        fault = _fault()
        record = versions[2]["disturbance_model"]["hif"]
        self.assertEqual([(item["line"], item["phase"], item["fitted"]) for item in record], [(fault["line"], fault["phase"], True)])
        self.assertAlmostEqual(record[0]["position"], fault["position"], delta=0.05)
        modification = env.observation()["modifications"][-1]
        self.assertEqual(modification["changes"], [{"object": "hif", "line": fault["line"], "phase": fault["phase"]}])
        self.assertEqual(set(modification["report"]), {"position", "resistance"})
        # No reading and no line was edited: the terms are not a correction of the model or of a meter.
        self.assertEqual(env.final_state()["measurements"], env.initial_state()["measurements"])
        self.assertEqual(env.final_state()["case"], env.initial_state()["case"])

    def test_the_location_is_judged_by_the_estimate(self) -> None:
        fault = _fault()
        wrong_phase = next(phase for phase in ("a", "b", "c") if phase != fault["phase"])
        for action in (_locate(phase=wrong_phase), _locate(line=fault["line"] + 1)):
            env, results = _run("hif", [REDUCE_PHASORS, action])
            if results[1]["status"] == "ok":
                estimate = _current(env)["estimate"]
                self.assertGreater(estimate["chi_square"], estimate["chi_square_threshold"], action)
            else:
                self.assertEqual(results[1]["error_code"], ERROR_TOOL, action)

    def test_undo_takes_the_record_back(self) -> None:
        env, _results = _run("hif", [REDUCE_PHASORS, _locate(), {"tool": "undo", "arguments": {}}])
        observation = env.observation()
        self.assertEqual(observation["current_version"], 1)
        self.assertEqual(_current(env)["disturbance_model"]["hif"], [])
        self.assertEqual(env.standing()["hif"], [])
        self.assertEqual([record["in_effect"] for record in observation["modifications"]], [True, False])
        self.assertEqual(env.step(_locate())[1]["status"], "ok")     # the same location again, as a new version
        self.assertEqual(env.observation()["current_version"], 3)

    def test_an_unbalanced_load_is_cleared_by_the_reduction_alone(self) -> None:
        env, results = _run("unbalance", [REDUCE_PHASORS, {"tool": "locate_unbalance", "arguments": {"bus": 5}}])
        self.assertEqual([result["status"] for result in results], ["ok", "ok"])
        raw, reduced, named = (entry["estimate"] for entry in env.observation()["versions"])
        self.assertLess(reduced["chi_square"], 0.6 * raw["chi_square"])
        # The location is a record: it changes no number, whichever bus is named.
        self.assertEqual({key: named[key] for key in ("chi_square", "max_residual")},
                         {key: reduced[key] for key in ("chi_square", "max_residual")})
        self.assertEqual(env.standing()["unbalance"], [5])

    def test_a_harmonic_source_is_cleared_by_the_reduction_of_the_spectra(self) -> None:
        env, results = _run("harmonic", [REDUCE_PHASORS, REDUCE_SPECTRA, {"tool": "locate_harmonic_source", "arguments": {"bus": 9}}])
        self.assertEqual([result["status"] for result in results], ["ok"] * 3)
        raw, phasors, spectra, located = (entry["estimate"] for entry in env.observation()["versions"])
        self.assertGreater(raw["chi_square"], raw["chi_square_threshold"])
        self.assertGreater(phasors["chi_square"], phasors["chi_square_threshold"])     # the wrong source of data
        self.assertLess(spectra["chi_square"], spectra["chi_square_threshold"])
        self.assertLess(located["chi_square"], located["chi_square_threshold"])
        self.assertEqual(_current(env)["disturbance_model"]["reductions"], ["phasors", "spectra"])

    def test_a_reduction_leaves_a_healthy_case_as_it_is(self) -> None:
        env, results = _run("healthy", [REDUCE_PHASORS, REDUCE_SPECTRA])
        self.assertEqual([result["status"] for result in results], ["ok", "ok"])
        raw, _phasors, both = (entry["estimate"] for entry in env.observation()["versions"])
        self.assertLess(raw["chi_square"], raw["chi_square_threshold"])
        self.assertLess(both["chi_square"], both["chi_square_threshold"])
        self.assertLess(abs(both["chi_square"] - raw["chi_square"]), 0.1 * raw["chi_square_threshold"])

    def test_a_fault_beside_a_bus_without_load_or_generator_leaves_a_state_of_the_unfaulted_model(self) -> None:
        """The fault's share at an end of its line is an injection of the unfaulted model at that end bus.  A bus
        without load or generator has none: its two injection rows are exact zeros, and no term may sit on them."""
        from mcp_server.matpower_server import _load_python_case
        from psse_env.providers.hif_screen import GS, _fit, _h_full, _normalized_residuals, _Operator, _Problem, _ybus_dense
        from psse_env.providers.suspicion_gated import PMU_HIF_FIT_METHOD, balanced_hif_prediction
        from tools.lagrangian_port import _copy_result_to_internal

        internal = _copy_result_to_internal(_load_python_case("case14"))
        operator = _Operator(internal["baseMVA"], internal["bus"], internal["branch"])
        nb, nl = operator.nb, operator.nl
        empty = 6                                                         # bus 7: no load and no generator
        exact = [nb + empty, 2 * nb + empty]
        sigma = np.r_[np.full(nb, 1e-3), np.full(2 * nb + 4 * nl, 1e-2)]
        sigma[exact] = 0.0
        va0 = np.deg2rad(operator.bus[:, 8] - operator.bus[operator.ref, 8])
        vm0 = operator.bus[:, 7]
        beside, away, position, resistance = 14, 3, 0.4, 3.0              # the lines 7-9 and 2-4
        self.assertEqual(sorted(int(bus) for bus in operator.branch[beside, :2]), [empty, 8])

        def receipt(row0: int) -> dict:
            return {"method": PMU_HIF_FIT_METHOD, "success": True, "candidate_branch_row0": row0, "uncertainty": {},
                    "estimated": {"alpha_from_from_bus": position, "r_hif_pu": resistance, "phase": "A"}}

        def effect(readings: np.ndarray, row0: int, empty_ends: bool) -> np.ndarray:
            return np.asarray(balanced_hif_prediction(
                operator.base_mva, operator.bus, operator.branch, readings.tolist(), sigma.tolist(), exact, receipt(row0),
                empty_ends=empty_ends)["measurement_effect"], dtype=float)

        # Readings of the faulted network without noise: a state of the split-line model on the operator's channels.
        unfaulted = _h_full(*_ybus_dense(operator.base_mva, operator.bus, operator.branch), va0, vm0)
        unfaulted[exact] = 0.0
        split = operator.split_model(beside, position)
        split.params = []
        split.bus[nb, GS] = operator.base_mva / (3.0 * resistance)
        state = _fit(split, _Problem(unfaulted, sigma, tuple(exact), nb, operator.ref), [], va0, vm0)
        self.assertTrue(state["success"])
        readings = _h_full(*_ybus_dense(split.base_mva, split.bus, split.branch), state["va"], state["vm"])[split.sel]
        self.assertLess(float(np.max(np.abs(readings[exact]))), 1e-8)
        readings[exact] = 0.0

        before, now = effect(readings, beside, False), effect(readings, beside, True)
        self.assertGreater(abs(before[nb + empty]), 0.02)                 # the share was an injection at the empty bus
        self.assertLess(float(np.max(np.abs(now[exact]))), 1e-9)
        self.assertGreater(abs(now[empty]), 1e-5)                         # the empty bus's voltage channel
        for neighbour in (3, 7):                                          # buses 4 and 8, which bus 7 connects to
            self.assertGreater(abs(now[nb + neighbour]), 1e-3)
            self.assertEqual(before[nb + neighbour], 0.0)
        # The share is moved, not lost: what left the empty bus is at the three buses it connects to.
        moved = sum(now[nb + bus] - before[nb + bus] for bus in (3, 7, 8))
        self.assertAlmostEqual(moved, before[nb + empty], delta=1e-3)

        def misfit(term: np.ndarray) -> float:
            """The largest normalized residual of the unfaulted model on the readings minus ``term`` (exact rows kept)."""
            reduced = readings - term
            reduced[exact] = 0.0
            problem = _Problem(reduced, sigma, tuple(exact), nb, operator.ref)
            fitted = _fit(operator.base_model(), problem, [], va0, vm0)
            self.assertTrue(fitted["success"])
            return float(np.max(_normalized_residuals(operator.base_model(), problem, fitted)))

        self.assertLess(misfit(now), 1e-4)
        self.assertGreater(misfit(before), 1.0)                           # the masked share left a contradiction
        # A fault whose line ends on no empty bus is computed as it was, to the last bit.
        self.assertTrue(np.array_equal(effect(unfaulted, away, False), effect(unfaulted, away, True)))


class CorrectionsBesideADisturbanceTests(unittest.TestCase):
    def test_the_meter_repair_reads_the_reduced_readings_and_writes_the_reading_back(self) -> None:
        root = ROOTS["meter_hif"]
        meter = root["audit"]["truth"]["true_measurement_errors"][0]
        env, results = _run("meter_hif", [REDUCE_PHASORS, _locate("meter_hif"),
                                          {"tool": "correct_measurements", "arguments": {"meters": [meter["index"]]}}, RESOLVED])
        self.assertEqual([result["status"] for result in results], ["ok"] * 4)
        final = env.final_state()["measurements"]
        tolerance = root["audit"]["release_audit"]["tolerances"]["measurement_abs"]
        self.assertAlmostEqual(final[meter["index"]], meter["clean"], delta=tolerance)
        changed = [index for index, (new, old) in enumerate(zip(final, env.initial_state()["measurements"])) if new != old]
        self.assertEqual(changed, [meter["index"]])
        # What the estimate read at that meter is the reading minus the fault's effect there, which is not small.
        shown = next(row for row in _current(env)["estimate"]["meters"] if row["index"] == meter["index"])
        self.assertGreater(abs(final[meter["index"]] - shown["value"]), 3.0 * float(root["execution"]["metadata"]["sigma_z"][meter["index"]]))
        score = score_env(root, env)
        self.assertTrue(score["solved"], score["physical"])
        self.assertTrue(score["strict"]["solved"], score["strict"])

    def test_the_line_fit_reads_every_scan_minus_its_own_terms(self) -> None:
        root = ROOTS["rx_hif"]
        line = root["audit"]["truth"]["true_parameter_errors"][0]
        fit = {"tool": "correct_parameters", "arguments": {"line": line["line_index1"]}}
        env, results = _run("rx_hif", [REDUCE_PHASORS, _locate("rx_hif"), fit, fit, RESOLVED])
        self.assertEqual([result["status"] for result in results[:3]], ["ok"] * 3, results)
        score = score_env(root, env)
        repaired = {error["kind"]: error["repaired"] for error in score["physical"]["errors"]}
        self.assertEqual(repaired, {"line": True, "hif": True}, score["physical"])
        self.assertEqual(score["physical"]["damage"], [])
        # The located fault follows the line table: its fit on the corrected model is not the one on the stale model.
        records = [entry["disturbance_model"]["hif"] for entry in env.observation()["versions"] if entry["disturbance_model"]["hif"]]
        self.assertNotEqual(records[0][0]["position"], records[-1][0]["position"])
        self.assertAlmostEqual(records[-1][0]["position"], _fault("rx_hif")["position"], delta=0.05)

    def test_the_line_fit_refuses_without_the_data_of_the_scans(self) -> None:
        line = ROOTS["no_scan_data"]["audit"]["truth"]["true_parameter_errors"][0]["line_index1"]
        fit = {"tool": "correct_parameters", "arguments": {"line": line}}
        env, results = _run("no_scan_data", [REDUCE_PHASORS, fit])
        self.assertEqual(results[1]["error_code"], ERROR_TOOL)
        self.assertIn("auxiliary_scans_missing", results[1]["error_detail"])
        # With no term in effect the scans are read as they are, as under ``v1``.
        env, results = _run("no_scan_data", [fit])
        self.assertEqual(results[0]["status"], "ok", results[0])

    def test_scans_of_another_layout_are_refused_by_the_fit_itself(self) -> None:
        """A breaker correction that splits or merges a bus leaves the stored scans in the layout before it.

        The fit then refuses them, with a term in effect in the words it uses with none: the call is an answer,
        never an exception (the recovery paths of the 2026-12-07 build met one).
        """
        root = copy.deepcopy(ROOTS["rx_hif"])
        scans = root["execution"]["metadata"]["parameter_scans"]
        scans["z_scans"] = [list(row[:-1]) for row in scans["z_scans"]]
        fit = {"tool": "correct_parameters", "arguments": {"line": root["audit"]["truth"]["true_parameter_errors"][0]["line_index1"]}}
        answers = []
        for actions in ([fit], [REDUCE_PHASORS, _locate("rx_hif"), fit]):
            env = _env()
            env.reset(root)
            results = [env.step(copy.deepcopy(action))[1] for action in actions]
            self.assertEqual([result["status"] for result in results[:-1]], ["ok"] * (len(actions) - 1), results)
            self.assertEqual(results[-1]["error_code"], ERROR_TOOL, results[-1])
            answers.append(results[-1]["error_detail"])
        self.assertIn("parameter scan", answers[0])
        self.assertEqual(answers[0], answers[1])


class ScoringTests(unittest.TestCase):
    def _score(self, name: str, actions: list) -> dict:
        env, _results = _run(name, actions + [RESOLVED])
        return score_env(ROOTS[name], env)

    def test_a_fault_needs_its_location_and_the_reduction_on_the_final_state(self) -> None:
        complete = self._score("hif", [REDUCE_PHASORS, _locate()])
        self.assertTrue(complete["solved"], complete["physical"])
        self.assertTrue(complete["strict"]["solved"], complete["strict"])
        self.assertTrue(complete["estimator_passes"])
        located_only = self._score("hif", [_locate()])
        self.assertFalse(located_only["solved"])
        error = located_only["physical"]["errors"][0]
        self.assertEqual((error["located"], error["fitted"], error["reduction_in_effect"], error["repaired"]), (True, True, False, False))
        self.assertEqual(located_only["physical"]["damage"], [])
        reduced_only = self._score("hif", [REDUCE_PHASORS])
        self.assertFalse(reduced_only["solved"])
        self.assertEqual(reduced_only["physical"]["damage"], [])
        # Order does not matter, and a reduction taken back is not in effect.
        self.assertTrue(self._score("hif", [_locate(), REDUCE_PHASORS])["solved"])
        undone = self._score("hif", [_locate(), REDUCE_PHASORS, {"tool": "undo", "arguments": {}}])
        self.assertFalse(undone["solved"])

    def test_the_skipped_reduction_earns_less_than_the_complete_path(self) -> None:
        from psse_env.minimal.scoring import episode_reward

        complete = episode_reward(self._score("hif", [REDUCE_PHASORS, _locate()]))["total"]
        skipped = episode_reward(self._score("hif", [_locate()]))["total"]
        self.assertGreater(complete, skipped + 0.5)

    def test_a_wrong_phase_or_line_is_damage(self) -> None:
        fault = _fault()
        other = next(phase for phase in ("a", "b", "c") if phase != fault["phase"])
        env, results = _run("unbalance", [REDUCE_PHASORS, {"tool": "locate_unbalance", "arguments": {"bus": 9}},
                                          {"tool": "locate_harmonic_source", "arguments": {"bus": 9}}, RESOLVED])
        score = score_env(ROOTS["unbalance"], env)
        self.assertEqual(score["physical"]["damage"], [{"kind": "false_location", "disturbance": "harmonic_source", "bus": 9}])
        self.assertFalse(score["solved"])
        self.assertTrue(score["physical"]["repaired_all"])
        env, results = _run("hif", [REDUCE_PHASORS, _locate(), _locate(phase=other), RESOLVED])
        if results[2]["status"] == "ok":
            damage = score_env(ROOTS["hif"], env)["physical"]["damage"]
            self.assertEqual(damage, [{"kind": "false_location", "disturbance": "hif", "line": fault["line"], "phase": other}])

    def test_the_position_must_lie_within_the_tolerance(self) -> None:
        root = copy.deepcopy(ROOTS["hif"])
        label = root["audit"]["truth"]["true_hif_errors"][0]
        label["split_ratio"] = float(label["split_ratio"]) + (0.2 if float(label["split_ratio"]) < 0.5 else -0.2)
        env = _env()
        env.reset(root)
        for action in (REDUCE_PHASORS, _locate(), RESOLVED):
            env.step(action)
        score = score_env(root, env)
        error = score["physical"]["errors"][0]
        self.assertFalse(score["solved"])
        self.assertEqual((error["located"], error["fitted"], error["repaired"]), (True, True, False))
        self.assertGreater(error["position_error"], 0.15)
        self.assertFalse(score["strict"]["solved"])                    # the project's audit holds the same tolerance

    def test_an_unbalanced_load_and_a_source_are_named_by_their_bus(self) -> None:
        bus = disturbance_truth(ROOTS["unbalance"]["audit"]["truth"])["unbalance"][0]
        right = self._score("unbalance", [REDUCE_PHASORS, {"tool": "locate_unbalance", "arguments": {"bus": bus}}])
        self.assertTrue(right["solved"], right["physical"])
        self.assertTrue(right["strict"]["solved"], right["strict"])
        wrong = self._score("unbalance", [REDUCE_PHASORS, {"tool": "locate_unbalance", "arguments": {"bus": bus + 1}}])
        self.assertFalse(wrong["solved"])
        self.assertEqual(wrong["physical"]["damage"], [{"kind": "false_location", "disturbance": "unbalance", "bus": bus + 1}])
        named_only = self._score("unbalance", [{"tool": "locate_unbalance", "arguments": {"bus": bus}}])
        self.assertFalse(named_only["solved"])
        source = self._score("harmonic", [REDUCE_SPECTRA, {"tool": "locate_harmonic_source", "arguments": {"bus": 9}}])
        self.assertTrue(source["solved"], source["physical"])
        self.assertTrue(source["strict"]["solved"], source["strict"])
        other_data = self._score("harmonic", [REDUCE_PHASORS, {"tool": "locate_harmonic_source", "arguments": {"bus": 9}}])
        self.assertFalse(other_data["solved"])
        self.assertEqual(other_data["physical"]["damage"], [])

    def test_either_section_of_a_split_bus_names_its_load_or_source(self) -> None:
        from psse_env.minimal.scoring import disturbance_comparison, explanations, section_buses

        truth = {"true_unbalance_errors": [{"unbalance_bus": 4}], "true_harmonic_errors": [{"bus_1based": 9}]}
        final = {"metadata": {"operator_layout": {"sections": {
            **{str(bus): {"planning_buses": [bus]} for bus in range(1, 15)}, "15": {"planning_buses": [4]}}}}}
        planning = section_buses(final)
        self.assertEqual(planning[15], {4})
        self.assertEqual(section_buses({"metadata": {}}), {})

        def compare(unbalance: list, sources: list) -> tuple[list, list]:
            standing = {"reductions": ["phasors", "spectra"], "unbalance": unbalance, "harmonic_sources": sources}
            errors, damage = disturbance_comparison(truth, standing, 0.15, planning)
            return [error["repaired"] for error in errors], damage

        self.assertEqual(compare([4], [9]), ([True, True], []))
        self.assertEqual(compare([15], [9]), ([True, True], []))                    # the other section of bus 4
        self.assertEqual(compare([4, 15], [9]), ([True, True], []))
        repaired, damage = compare([15], [15])
        self.assertEqual(repaired, [True, False])
        self.assertEqual(damage, [{"kind": "false_location", "disturbance": "harmonic_source", "bus": 15}])
        # Without a layout a bus stands for itself, as before.
        errors, damage = disturbance_comparison(truth, {"reductions": ["phasors"], "unbalance": [15]}, 0.15)
        self.assertEqual((errors[0]["repaired"], damage), (False, [{"kind": "false_location", "disturbance": "unbalance", "bus": 15}]))
        rows = explanations({"unbalance": [15], "harmonic_sources": [9]}, planning)
        self.assertEqual(rows, [{"family": "three_phase_unbalance", "detail": {"bus_1based": 4}},
                                {"family": "harmonic", "detail": {"bus_1based": 9}}])

    def test_a_reduction_on_a_healthy_case_costs_its_action_and_no_more(self) -> None:
        from psse_env.minimal.scoring import episode_reward

        plain = self._score("healthy", [])
        reduced = self._score("healthy", [REDUCE_PHASORS, REDUCE_SPECTRA])
        self.assertTrue(plain["solved"] and reduced["solved"])
        self.assertEqual(reduced["physical"]["damage"], [])
        weights_gap = episode_reward(plain)["total"] - episode_reward(reduced)["total"]
        self.assertAlmostEqual(weights_gap, 0.02, places=9)
        named = self._score("healthy", [{"tool": "locate_unbalance", "arguments": {"bus": 9}}])
        self.assertFalse(named["solved"])
        self.assertEqual(named["physical"]["damage"], [{"kind": "false_location", "disturbance": "unbalance", "bus": 9}])

    def test_optional_auxiliary_query_costs_price_looks_without_changing_defaults(self) -> None:
        from psse_env.minimal.scoring import RewardWeights, episode_reward

        looked = self._score("healthy", [LOOK_PHASORS, LOOK_SPECTRA, LOOK_SPECTRA])
        self.assertEqual((looked["cost"]["phasor_queries"], looked["cost"]["spectra_queries"]), (1, 2))
        default_reward = episode_reward(looked)
        self.assertEqual(default_reward["solver_cost"], 0.0)
        priced = episode_reward(looked, RewardWeights(phasor_query_cost=0.02, spectra_query_cost=0.03))
        self.assertAlmostEqual(priced["solver_cost"], 0.08, places=9)
        self.assertAlmostEqual(default_reward["total"] - priced["total"], 0.08, places=9)


class TruthPathTests(unittest.TestCase):
    def test_the_truth_names_reductions_and_locations_only_under_v2(self) -> None:
        for name, root in ROOTS.items():
            self.assertFalse([action for action in truth.truth_corrections(root) if action["tool"] in ("reduce_readings",)], name)
        fault = _fault()
        self.assertEqual(truth.disturbance_actions(ROOTS["hif"]), [REDUCE_PHASORS, _locate()])
        self.assertEqual(truth.disturbance_actions(ROOTS["harmonic"]),
                         [REDUCE_SPECTRA, {"tool": "locate_harmonic_source", "arguments": {"bus": 9}}])
        self.assertEqual(truth.disturbance_actions(ROOTS["healthy"]), [])
        self.assertEqual(truth.truth_corrections(ROOTS["meter_hif"], disturbances=True)[-2:], [REDUCE_PHASORS, _locate("meter_hif")])
        self.assertEqual(fault["phase"], fault["phase"].lower())

    def test_a_built_path_looks_reduces_locates_and_repairs(self) -> None:
        expected = {
            "hif": ["inspect", "reduce_readings", "locate_hif", "finish"],
            "unbalance": ["inspect", "reduce_readings", "locate_unbalance", "finish"],
            "harmonic": ["inspect", "reduce_readings", "locate_harmonic_source", "finish"],
            "meter_hif": ["inspect", "reduce_readings", "locate_hif", "correct_measurements", "finish"],
            "healthy": ["finish"],
        }
        for name, tools in expected.items():
            built = truth.build_success(ROOTS[name], _env())
            self.assertTrue(built["solved"], (name, built["score"]["physical"]))
            self.assertTrue(built["score"]["strict"]["solved"], (name, built["score"]["strict"]))
            self.assertEqual([step["action"]["tool"] for step in built["steps"]], tools, name)
            looks = [step["action"]["arguments"]["view"] for step in built["steps"] if step["action"]["tool"] == "inspect"]
            self.assertEqual(looks, [] if name == "healthy" else ["spectra" if name == "harmonic" else "phasors"], name)
            rows = demonstration_rows(ROOTS[name], built, tag="test")
            self.assertEqual(len(rows), len(tools), name)
            for row in rows:
                validate_row(row)
                self.assertEqual(row["metadata"]["protocol"], CONTRACT_V2)

    def test_a_stale_faulted_line_is_fitted_again_after_the_location(self) -> None:
        built = truth.build_success(ROOTS["rx_hif"], _env())
        self.assertTrue(built["solved"], built["score"]["physical"])
        tools = [step["action"]["tool"] for step in built["steps"]]
        self.assertIn("locate_hif", tools)
        self.assertGreaterEqual(tools.count("correct_parameters"), 1)
        self.assertLess(tools.index("correct_parameters"), tools.index("locate_hif"))

    def test_negative_view_paths_mask_the_quiet_look_and_teach_rejection_or_cross_look(self) -> None:
        # 1. Healthy case with quiet spectra in prefix: zero inspect targets, quiet spectra shown, direct finish.
        healthy_order = truth.build_success(ROOTS["healthy"], _env())["order"]
        built_healthy = truth.build_negative_view(ROOTS["healthy"], _env(), healthy_order, after=0, view="spectra")
        self.assertIsNotNone(built_healthy)
        self.assertTrue(built_healthy["solved"] and built_healthy["score"]["strict"]["solved"])
        self.assertEqual([step["kind"] for step in built_healthy["steps"]], [truth.KIND_PREFIX, truth.KIND_FINISH])
        healthy_rows = demonstration_rows(ROOTS["healthy"], built_healthy, tag="negview0")
        self.assertEqual(len(healthy_rows), 1)
        self.assertEqual(healthy_rows[0]["minimal"]["tool"], "finish")
        self.assertIn("== Spectra (network model of version 0) ==", healthy_rows[0]["messages"][1]["content"])
        validate_row(healthy_rows[0])

        # 2. Harmonic case with quiet phasors in prefix: first target row is inspect("spectra"), zero false unbalance.
        harm_order = truth.build_success(ROOTS["harmonic"], _env())["order"]
        built_harm = truth.build_negative_view(ROOTS["harmonic"], _env(), harm_order, after=0, view="phasors")
        self.assertIsNotNone(built_harm)
        self.assertTrue(built_harm["solved"] and built_harm["score"]["strict"]["solved"])
        harm_rows = demonstration_rows(ROOTS["harmonic"], built_harm, tag="negview0")
        self.assertEqual([row["minimal"]["tool"] for row in harm_rows],
                         ["inspect", "reduce_readings", "locate_harmonic_source", "finish"])
        self.assertEqual(harm_rows[0]["messages"][2]["tool_calls"][0]["function"],
                         {"name": "inspect", "arguments": {"view": "spectra"}})
        self.assertIn("== Phasors (network model of version 0) ==", harm_rows[0]["messages"][1]["content"])
        for row in harm_rows:
            validate_row(row)

        # 3. Post-repair quiet look (after=len(order)): only the final finish("resolved") is supervised.
        hif_order = truth.build_success(ROOTS["hif"], _env())["order"]
        built_post = truth.build_negative_view(ROOTS["hif"], _env(), hif_order, after=len(hif_order), view="spectra")
        self.assertIsNotNone(built_post)
        post_rows = demonstration_rows(ROOTS["hif"], built_post, tag="negview0")
        self.assertEqual([row["minimal"]["tool"] for row in post_rows], ["finish"])
        self.assertIn("== Spectra", post_rows[0]["messages"][1]["content"])

    def test_v2_recovery_paths_undo_false_disturbance_locations_with_view_evidence(self) -> None:
        # False locate_unbalance staged on a harmonic case (G2's failure mode): phasors is shown in prefix, undo is first target.
        harm_order = truth.build_success(ROOTS["harmonic"], _env())["order"]
        built_unb = truth.build_recovery(ROOTS["harmonic"], _env(), harm_order, after=0, family="locate_unbalance")
        self.assertIsNotNone(built_unb)
        self.assertTrue(built_unb["solved"] and built_unb["score"]["strict"]["solved"])
        self.assertEqual(built_unb["injected_error"]["tool"], "locate_unbalance")
        unb_rows = demonstration_rows(ROOTS["harmonic"], built_unb, tag="recovery0")
        self.assertEqual(unb_rows[0]["minimal"]["tool"], "undo")
        prompt_text = unb_rows[0]["messages"][1]["content"]
        self.assertIn("== Phasors", prompt_text)
        self.assertIn("unbalanced load at bus", prompt_text)
        for row in unb_rows:
            validate_row(row)

        # False locate_harmonic_source staged on a quiet spectra view (checkpoint-4864's hallucination): undone cleanly.
        hif_order = truth.build_success(ROOTS["hif"], _env())["order"]
        built_harm = truth.build_recovery(ROOTS["hif"], _env(), hif_order, after=0, family="locate_harmonic_source")
        self.assertIsNotNone(built_harm)
        self.assertTrue(built_harm["solved"] and built_harm["score"]["strict"]["solved"])
        self.assertEqual(built_harm["injected_error"]["tool"], "locate_harmonic_source")
        harm_rows = demonstration_rows(ROOTS["hif"], built_harm, tag="recovery0")
        self.assertEqual(harm_rows[0]["minimal"]["tool"], "undo")
        self.assertIn("== Spectra", harm_rows[0]["messages"][1]["content"])

        # Delayed recovery: false locate_unbalance followed by valid harmonic reduction+location, then undo(version=v_clean) and redo.
        built_delayed = truth.build_recovery(ROOTS["harmonic"], _env(), harm_order, after=0,
                                             family="locate_unbalance", delay=2)
        self.assertIsNotNone(built_delayed)
        self.assertTrue(built_delayed["solved"] and built_delayed["score"]["strict"]["solved"])
        self.assertEqual(built_delayed["recovery_mode"], "delayed")
        self.assertEqual(built_delayed["undo_target_version"], 0)
        delayed_rows = demonstration_rows(ROOTS["harmonic"], built_delayed, tag="recovery_delayed")
        self.assertEqual(delayed_rows[0]["minimal"]["tool"], "undo")
        self.assertEqual(delayed_rows[0]["messages"][2]["tool_calls"][0]["function"],
                         {"name": "undo", "arguments": {"version": 0}})
        self.assertIn("== Phasors", delayed_rows[0]["messages"][1]["content"])
        self.assertIn("== Spectra", delayed_rows[0]["messages"][1]["content"])
        for row in delayed_rows:
            validate_row(row)

    def test_spectra_view_shown_tracks_model_version_and_dual_disturbances_alternate_order(self) -> None:
        env = _env()
        env.reset(ROOTS["harmonic"])
        env.step(LOOK_SPECTRA)
        env.step( LOOK_PHASORS)
        self.assertTrue(truth._view_shown(env.observation(), "spectra"))
        self.assertTrue(truth._view_shown(env.observation(), "phasors"))
        env.step({"tool": "correct_topology", "arguments": {"line": 1, "status": "out"}})
        self.assertFalse(truth._view_shown(env.observation(), "spectra"))
        self.assertTrue(truth._view_shown(env.observation(), "phasors"))

        dual = copy.deepcopy(ROOTS["hif"])
        dual["audit"]["truth"]["true_harmonic_errors"] = [{"bus_1based": 9}]
        leads = set()
        for idx in range(12):
            dual["execution"]["scenario_id"] = f"dual_case_{idx}"
            actions = truth.disturbance_actions(dual, balance_dual_order=True)
            leads.add(actions[0]["arguments"]["source"])
        self.assertEqual(leads, {"phasors", "spectra"})


class _StandIn:
    """A policy that reads the observation alone: a scripted path, and forced calls with fixed arguments."""

    FORCED = {
        "inspect": {"view": "estimate"}, "correct_topology": {"line": 1, "status": "out"}, "correct_parameters": {"line": 2},
        "correct_measurements": {"meters": [61]}, "locate_hif": {"line": 5, "phase": "b"}, "locate_unbalance": {"bus": 4},
        "locate_harmonic_source": {"bus": 4}, "undo": {},
    }

    def __init__(self, path: list[dict]) -> None:
        self.path = copy.deepcopy(path)
        self.forced: list[str] = []
        self.last_action_metrics = {"prompt_tokens": 1}

    def act(self, observation: dict) -> dict:
        step = len(observation["history"])
        return copy.deepcopy(self.path[step]) if step < len(self.path) else copy.deepcopy(RESOLVED)

    def act_forced(self, observation: dict, tool: str) -> dict:
        self.forced.append(tool)
        return {"tool": tool, "arguments": copy.deepcopy(self.FORCED[tool])}


class ForkPlanTests(unittest.TestCase):
    PATH = [LOOK_PHASORS, REDUCE_PHASORS]

    def _branches(self, **settings) -> list[dict]:
        policy = _StandIn(self.PATH + [_locate()])
        record = fork_case(ROOTS["hif"], env_factory=_env, policy=policy, settings=ForkSettings(enabled=True, **settings))
        return record["record"]["branches"]

    @staticmethod
    def _given(branches: list[dict], state: int) -> list[str]:
        return sorted(forks.signature(branch["action"]) for branch in branches
                      if branch["state"] == state and branch["arguments"] == ARGUMENTS_GIVEN)

    def test_every_tool_is_offered_and_four_calls_are_given_whole(self) -> None:
        env = _env()
        self.assertEqual(forks.offered_tools(env.reset(ROOTS["hif"])), list(TOOLS_V2))
        branches = self._branches()
        expected = sorted(forks.signature(call) for call in (
            REDUCE_PHASORS, REDUCE_SPECTRA, LOOK_SPECTRA, RESOLVED, {"tool": "finish", "arguments": {"outcome": "unresolved"}}))
        self.assertEqual(self._given(branches, 0), expected)      # the own call (the look at the phasors) is left out
        forced = sorted(branch["tool"] for branch in branches if branch["state"] == 0 and branch["arguments"] != ARGUMENTS_GIVEN)
        self.assertEqual(forced, sorted(set(TOOLS_V2) - {"inspect", "reduce_readings", "finish"}))
        self.assertTrue(all(branch["status"] == forks.STATUS_RAN for branch in branches if branch["arguments"] == ARGUMENTS_GIVEN))

    def test_a_given_call_that_changes_nothing_is_planned_unless_the_setting_drops_it(self) -> None:
        look, reduce = forks.signature(LOOK_PHASORS), forks.signature(REDUCE_PHASORS)
        kept = self._branches()
        self.assertIn(look, self._given(kept, 1))                  # shown since the first step: a look again
        self.assertIn(reduce, self._given(kept, 2))                # recorded since the second: the environment refuses it
        refused = next(branch for branch in kept if branch["state"] == 2 and forks.signature(branch["action"]) == reduce)
        self.assertFalse(refused["executed"])
        dropped = self._branches(ignore_noop_inspect=True)
        self.assertNotIn(look, self._given(dropped, 1))
        self.assertNotIn(look, self._given(dropped, 2))
        self.assertNotIn(reduce, self._given(dropped, 2))
        self.assertIn(forks.signature(REDUCE_SPECTRA), self._given(dropped, 2))
        self.assertIn(forks.signature(LOOK_SPECTRA), self._given(dropped, 2))
        # Nothing else leaves the plan: the look from the second state on, the reduction from the third.
        fewer = {state: len(self._given(kept, state)) - len(self._given(dropped, state)) for state in range(4)}
        self.assertEqual(fewer, {0: 0, 1: 1, 2: 2, 3: 2})
        self.assertEqual(len(kept) - len(dropped), 5)

    def test_the_two_checks_read_the_observation(self) -> None:
        env = _env()
        first = env.reset(ROOTS["harmonic"])
        self.assertFalse(forks.is_noop_inspect(first, LOOK_SPECTRA))
        self.assertFalse(forks.is_recorded_reduction(first, REDUCE_SPECTRA))
        env.step(LOOK_SPECTRA)
        env.step(REDUCE_SPECTRA)
        shown = env.observation()
        self.assertTrue(forks.is_noop_inspect(shown, LOOK_SPECTRA))          # the reduction left the network model as it was
        self.assertTrue(forks.is_recorded_reduction(shown, REDUCE_SPECTRA))
        self.assertFalse(forks.is_recorded_reduction(shown, REDUCE_PHASORS))
        self.assertFalse(forks.is_noop_inspect(shown, LOOK_PHASORS))
        env.step(LOOK_PHASORS)
        self.assertTrue(forks.is_noop_inspect(env.observation(), LOOK_PHASORS))
        self.assertEqual(env.step({"tool": "correct_topology", "arguments": {"line": 1, "status": "out"}})[1]["status"], "ok")
        changed = env.observation()
        self.assertEqual(changed["current_version"], 2)
        self.assertFalse(forks.is_noop_inspect(changed, LOOK_SPECTRA))        # another network model: the fits are others
        self.assertTrue(forks.is_noop_inspect(changed, {"tool": "inspect", "arguments": {"view": "spectra", "version": 1}}))
        self.assertTrue(forks.is_noop_inspect(changed, LOOK_PHASORS))         # a line out of service: the buses are the same
        self.assertTrue(forks.is_recorded_reduction(changed, REDUCE_SPECTRA))    # the record goes on with the version
        self.assertNotEqual(forks.state_digest(first), forks.state_digest(shown))

    def test_a_phasor_table_is_shown_for_the_buses_it_was_drawn_on(self) -> None:
        """The check reads two fields of the observation: the buses the shown table has and those of the version named."""
        look = {"tool": "inspect", "arguments": {"view": "phasors"}}
        versions = [{"version": 0, "layout_version": 0}, {"version": 1, "layout_version": 0}, {"version": 2, "layout_version": 2}]
        drawn_on_0 = {"contract": CONTRACT_V2, "current_version": 2, "versions": versions,
                      "views": {"phasors": {"version": 1, "layout_version": 0, "buses": [], "lines": []}}}
        self.assertFalse(forks.is_noop_inspect(drawn_on_0, look))             # version 2 has other buses: a look draws another table
        self.assertTrue(forks.is_noop_inspect(drawn_on_0, {**look, "arguments": {"view": "phasors", "version": 1}}))
        self.assertTrue(forks.is_noop_inspect(drawn_on_0, {**look, "arguments": {"view": "phasors", "version": 0}}))
        drawn_on_2 = {**drawn_on_0, "views": {"phasors": {"version": 2, "layout_version": 2, "buses": [], "lines": []}}}
        self.assertTrue(forks.is_noop_inspect(drawn_on_2, look))
        self.assertFalse(forks.is_noop_inspect(drawn_on_2, {**look, "arguments": {"view": "phasors", "version": 0}}))
        self.assertFalse(forks.is_noop_inspect({**drawn_on_0, "views": {}}, look))


class PromptTests(unittest.TestCase):
    def test_the_prompt_lists_what_a_version_records(self) -> None:
        env, _results = _run("hif", [LOOK_PHASORS, REDUCE_PHASORS, _locate(), {"tool": "locate_unbalance", "arguments": {"bus": 4}}])
        observation = env.observation()
        text = view.user_text(observation)
        fault = _fault()
        self.assertEqual(text.count("Disturbance model: "), len(observation["versions"]))     # one line in every version
        self.assertIn("Disturbance model: none.", text)
        self.assertIn(f"fault on line {fault['line']} phase {fault['phase']} (position ", text)
        self.assertIn("unbalanced load at bus 4", text)
        self.assertIn("readings reduced by phasors", text)
        self.assertIn(f"fault recorded on line {fault['line']} phase {fault['phase']}", text)
        self.assertIn("unbalanced load recorded at bus 4", text)
        system = view.system_prompt(observation)
        for name in TOOLS_V2:
            self.assertIn(name, json.dumps(view.tools(observation)))
        self.assertNotEqual(system, view.system_prompt(MinimalDiagnosisEnv(KERNEL).reset(ROOTS["hif"])))

    def test_a_fault_without_a_fit_on_the_current_model_is_shown_as_such(self) -> None:
        """A correction can leave a located fault without a fit (here its line taken out): it then subtracts nothing."""
        fault = _fault()
        out = {"tool": "correct_topology", "arguments": {"line": fault["line"], "status": "out"}}
        env, results = _run("hif", [REDUCE_PHASORS, _locate(), out, RESOLVED])
        self.assertEqual([result["status"] for result in results], ["ok"] * 4)
        entries = env.observation()["versions"]
        self.assertTrue(entries[2]["disturbance_model"]["hif"][0]["fitted"])
        record = entries[3]["disturbance_model"]["hif"][0]
        self.assertEqual(record, {"line": fault["line"], "phase": fault["phase"], "fitted": False})
        text = view.user_text(env.observation())
        self.assertIn(f"fault on line {fault['line']} phase {fault['phase']} (no fit", text)
        self.assertIn(f"fault on line {fault['line']} phase {fault['phase']} (position ", text)     # the version before
        # A record without a fit is no repair of the fault, and the line taken out is damage.
        score = score_env(ROOTS["hif"], env)
        error = score["physical"]["errors"][0]
        self.assertEqual((error["located"], error["fitted"], error["repaired"]), (True, False, False))
        self.assertFalse(score["solved"])
        # The same location on the other lines' statuses keeps its fit: it reads the line's own two ends.
        other = next(line for line in (1, 2, 4) if line != fault["line"])
        env, results = _run("hif", [REDUCE_PHASORS, _locate(), {"tool": "correct_topology", "arguments": {"line": other, "status": "out"}}])
        kept = _current(env)["disturbance_model"]["hif"][0]
        self.assertTrue(kept["fitted"])
        self.assertEqual(kept["position"], entries[2]["disturbance_model"]["hif"][0]["position"])


if __name__ == "__main__":
    unittest.main()
