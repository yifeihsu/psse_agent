"""Tests of the variable-count draw, the partition check and the cluster-by-cluster truth pass.

    python -m pytest research/sparse_errors_20261222/test_sparse_errors.py -q

The cases are IEEE 14 at twenty errors per hundred branches (four errors a
case on average), which builds in seconds; IEEE 118 uses the same code.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from psse_env.minimal import clusters
from psse_env.minimal.clusters import RegionDiagnosisEnv
from psse_env.minimal.env import execution_part
from psse_env.minimal.kernel import NumericalKernel
from psse_env.minimal.scoring import audit_scenario, physical_comparison
from research.sparse_errors_20261222 import cluster_truth, partition_audit
from research.sparse_errors_20261222.generator import (
    BAND,
    FIT_TOLERANCE,
    MAX_COUNT,
    SparseErrorGenerator,
    SparseSpec,
    fit_scale,
    inside_tolerance,
    line_tolerance,
    power_limit,
)

SPEC = SparseSpec.of_density(20)
ROOTS: list[dict] = []
KERNEL: NumericalKernel | None = None


def _generator(seed: int = 11) -> SparseErrorGenerator:
    from research.compound_errors.build_suite import GENERATOR_OPTIONS

    return SparseErrorGenerator(sparse_classes=[SPEC], seed=seed, system="case14",
                                compound_effect_floor=SPEC.band[0], **GENERATOR_OPTIONS)


def setUpModule() -> None:
    global KERNEL
    from research.compound_errors.build_suite import envelope_of

    generator = _generator()
    ROOTS.extend(envelope_of(row) for row in generator.build_sparse({SPEC.name: 4}))
    assert len(ROOTS) == 4, generator.skipped[-3:]
    KERNEL = NumericalKernel()


def _state(root: dict) -> dict:
    execution = execution_part(root)
    return {"case": execution["case"], "measurements": list(execution["measurements"]),
            "metadata": dict(execution.get("metadata") or {})}


class FitScaleTests(unittest.TestCase):
    def test_a_square_law_is_fitted_in_a_few_evaluations(self) -> None:
        calls: list[float] = []

        def evaluate(size: float) -> float:
            calls.append(size)
            return 3.0 * size * size

        fit = fit_scale(evaluate, 12.0, start=0.1, upper=50.0)
        self.assertEqual(fit["status"], "fitted")
        self.assertLessEqual(abs(fit["ratio"] / 12.0 - 1.0), FIT_TOLERANCE)
        self.assertAlmostEqual(fit["size"], 2.0, delta=0.03)
        self.assertEqual(fit["evaluations"], len(calls))
        self.assertLessEqual(len(calls), 4)

    def test_a_curve_that_bends_is_bracketed_and_interpolated(self) -> None:
        fit = fit_scale(lambda size: 40.0 * size ** 2 / (1.0 + size ** 2), 10.0, start=5.0, upper=50.0)
        self.assertEqual(fit["status"], "fitted")
        self.assertLessEqual(abs(fit["ratio"] / 10.0 - 1.0), FIT_TOLERANCE)

    def test_a_target_above_the_ratio_at_the_upper_size_is_out_of_reach(self) -> None:
        fit = fit_scale(lambda size: 10.0 * size ** 2 / (1.0 + size ** 2), 20.0, start=0.5, upper=30.0)
        self.assertEqual(fit["status"], "out_of_reach")
        self.assertEqual(fit["size"], 30.0)

    def test_a_positive_lower_size_is_tried_first(self) -> None:
        sizes: list[float] = []

        def evaluate(size: float) -> float:
            sizes.append(size)
            return size * size

        self.assertEqual(fit_scale(evaluate, 4.0, start=9.0, upper=10.0, lower=3.0)["status"], "below_lower")
        self.assertEqual(sizes, [3.0])
        fit = fit_scale(lambda size: size * size, 49.0, start=1.0, upper=10.0, lower=3.0)
        self.assertEqual(fit["status"], "fitted")
        self.assertGreaterEqual(fit["size"], 3.0)

    def test_a_failed_evaluation_and_a_step_are_reported(self) -> None:
        self.assertEqual(fit_scale(lambda size: None, 2.0, start=1.0, upper=5.0)["status"], "failed")
        self.assertEqual(fit_scale(lambda size: float("nan"), 2.0, start=1.0, upper=5.0)["status"], "failed")
        step = fit_scale(lambda size: 1.0 if size < 2.0 else 9.0, 3.0, start=1.0, upper=5.0)
        self.assertEqual(step["status"], "not_converged")
        with self.assertRaises(ValueError):
            fit_scale(lambda size: size, 1.0, start=1.0, upper=1.0, lower=1.0)


class HelperTests(unittest.TestCase):
    def test_spec_names_checks_and_round_trip(self) -> None:
        self.assertEqual(SparseSpec.of_density(1).name, "sparse_1")
        self.assertEqual(SparseSpec.of_density(0.5).name, "sparse_0.5")
        self.assertEqual(SparseSpec.coerce(json.loads(json.dumps(SPEC.as_dict()))), SPEC)
        self.assertEqual((SPEC.band, SPEC.max_count), (BAND, MAX_COUNT))
        with self.assertRaises(ValueError):
            SparseSpec.of_density(1, band=(2.0, 2.01))

    def test_power_limit_keeps_both_factors_inside_the_limits(self) -> None:
        limit = power_limit(1.3, 0.8)
        self.assertAlmostEqual(limit, math.log(5.0) / math.log(1.3))
        self.assertLessEqual(1.3 ** limit, 5.0 + 1e-9)
        self.assertGreaterEqual(0.8 ** limit, 0.1 - 1e-9)
        with self.assertRaises(ValueError):
            power_limit(1.0)

    def test_the_audit_tolerance_of_a_root_and_a_line_inside_it(self) -> None:
        small = {"clean_r": 0.01, "clean_x": 0.05, "nominal_r": 0.012, "nominal_x": 0.065}
        large = {"clean_r": 0.05, "clean_x": 0.60, "nominal_r": 0.10, "nominal_x": 0.90}
        self.assertAlmostEqual(line_tolerance([small]), 0.02)
        self.assertAlmostEqual(line_tolerance([small, large]), 0.06)
        self.assertTrue(inside_tolerance(small, 0.02))
        self.assertFalse(inside_tolerance(large, 0.06))
        self.assertFalse(inside_tolerance({**small, "nominal_x": 0.0701}, 0.02))


class DrawTests(unittest.TestCase):
    def test_counts_kinds_and_distinct_elements(self) -> None:
        for root in ROOTS:
            compound = root["audit"]["compound"]
            atoms, record = compound["atoms"], compound["sparse"]
            self.assertEqual(compound["class"], SPEC.name)
            self.assertEqual(record["count"], len(atoms))
            self.assertTrue(1 <= len(atoms) <= MAX_COUNT)
            self.assertEqual(sorted(record["drawn_kinds"]), sorted("line" if atom["kind"] == "parameter" else "meter" for atom in atoms))
            elements = [(atom["kind"], atom["line_index1"] if atom["kind"] == "parameter" else atom["index"]) for atom in atoms]
            self.assertEqual(len(set(elements)), len(elements))
            self.assertEqual(sorted(atom["draw_position"] for atom in atoms), list(range(len(atoms))))
            self.assertEqual(root["audit"]["truth"]["true_topology_errors"], [])
            self.assertEqual(len(root["audit"]["truth"]["true_parameter_errors"]) + len(root["audit"]["truth"]["true_measurement_errors"]),
                             len(atoms))

    def test_every_error_is_fitted_to_its_target_inside_the_band(self) -> None:
        for root in ROOTS:
            compound = root["audit"]["compound"]
            for atom, solo in zip(compound["atoms"], compound["solo_effects"]):
                self.assertLessEqual(abs(solo["effect_ratio"] / atom["target_effect_ratio"] - 1.0), FIT_TOLERANCE + 1e-9)
                self.assertTrue(BAND[0] <= solo["effect_ratio"] <= BAND[1], solo["effect_ratio"])

    def test_no_line_error_starts_inside_the_audit_tolerance_and_no_meter_under_the_floor(self) -> None:
        for root in ROOTS:
            compound = root["audit"]["compound"]
            lines = [atom for atom in compound["atoms"] if atom["kind"] == "parameter"]
            if lines:
                tolerance = line_tolerance(lines)
                self.assertAlmostEqual(compound["sparse"]["line_tolerance"], tolerance)
                self.assertTrue(all(not inside_tolerance(atom, tolerance) for atom in lines))
            for atom in compound["atoms"]:
                if atom["kind"] == "meter":
                    self.assertGreaterEqual(atom["sigma_multiple"], 10.0)
                    self.assertIn(atom["channel"], ("Pinj", "Qinj", "Pf", "Qf", "Pt", "Qt"))

    def test_no_bad_meter_sits_on_a_row_whose_residual_the_table_hides(self) -> None:
        hidden = _generator().hidden_meter_rows()
        self.assertEqual(hidden, {14 + 6, 28 + 6})                     # IEEE 14: P and Q injection at bus 7
        for root in ROOTS:
            self.assertEqual(root["audit"]["compound"]["sparse"]["hidden_meter_rows"], sorted(hidden))
            rows = {int(row["index"]): row for row in KERNEL.estimate(_state(root))["meters"]}
            self.assertTrue(all(rows[index]["residual"] is None for index in hidden))
            for atom in root["audit"]["compound"]["atoms"]:
                if atom["kind"] == "meter":
                    self.assertNotIn(atom["index"], hidden)
                    self.assertIsNotNone(rows[atom["index"]]["residual"])

    def test_the_reported_state_alarms_the_truth_does_not_and_the_scans_are_there(self) -> None:
        for root in ROOTS:
            scans = root["execution"]["metadata"]["parameter_scans"]["z_scans"]
            self.assertEqual(len(scans), 8)
            estimate = KERNEL.estimate(_state(root))
            self.assertTrue(estimate["converged"])
            self.assertGreater(estimate["chi_square"], estimate["chi_square_threshold"])
            comparison = physical_comparison(audit_scenario(root), _state(root))
            self.assertFalse(comparison["solved"])
            self.assertTrue(all(not error["repaired"] for error in comparison["errors"]))

    def test_the_same_seed_draws_the_same_cases(self) -> None:
        again = _generator().build_sparse({SPEC.name: 1})
        self.assertEqual(again[0]["compound"]["atoms"], ROOTS[0]["audit"]["compound"]["atoms"])
        other = _generator(seed=12).build_sparse({SPEC.name: 1})
        self.assertNotEqual(other[0]["compound"]["atoms"], ROOTS[0]["audit"]["compound"]["atoms"])


def chain(buses: int = 8, residuals: dict[int, float] | None = None, multipliers: dict[int, float] | None = None) -> dict:
    """A chain of buses; line k joins bus k and k+1; meter b-1 is the injection at bus b, meter n-1+k the flow on line k."""
    residuals, multipliers = residuals or {}, multipliers or {}
    return {
        "converged": True, "buses": [{"bus": bus} for bus in range(1, buses + 1)],
        "lines": [{"line": number, "from": number, "to": number + 1, "lr": multipliers.get(number, 0.3), "lx": 0.1}
                  for number in range(1, buses)],
        "meters": [{"index": bus - 1, "channel": "Pinj", "at": bus, "residual": residuals.get(bus - 1, 0.5)}
                   for bus in range(1, buses + 1)]
        + [{"index": buses - 1 + number, "channel": "Pf", "at": number, "residual": residuals.get(buses - 1 + number, 0.5)}
           for number in range(1, buses)],
    }


class PlacementTests(unittest.TestCase):
    def test_home_inside_and_rank_of_each_error(self) -> None:
        # Cluster 1 around bus 1 (meters 0 and 1 flagged); cluster 2 around line 6 (its flow meter 13 flagged, not its multiplier).
        estimate = chain(residuals={0: 9.0, 1: -5.0, 13: 6.0}, multipliers={6: 2.0, 7: 3.0})
        regions = clusters.partition(estimate)
        self.assertEqual(len(regions), 2)
        errors = [
            {"atom": 0, "kind": "meter", "meter": 1},      # flagged, second by residual in its region
            {"atom": 1, "kind": "line", "line": 6},         # flagged through the flow meter on it
            {"atom": 2, "kind": "meter", "meter": 7},       # not flagged, but cluster 2's region shows bus 8
            {"atom": 3, "kind": "line", "line": 3},         # not flagged and in no region
        ]
        placed = partition_audit.place_errors(estimate, regions, errors)
        self.assertEqual([item["flagged"] for item in placed], [True, True, False, False])
        self.assertEqual([item["home"] for item in placed], [1, 2, None, None])
        self.assertEqual([item["inside"] for item in placed], [[1], [2], [2], []])
        self.assertEqual(placed[0]["rank_home"], 2)
        self.assertEqual(placed[1]["rank_home"], 2)            # line 7's multiplier is larger than line 6's
        self.assertIsNone(placed[2]["rank_home"])
        self.assertEqual(placed[0]["rank_whole"], 3)

    def test_summary_counts_errors_alone_and_clusters_by_their_errors(self) -> None:
        def cluster(number: int, home_of: list[int], shows: list[int], meters: int = 40) -> dict:
            return {"cluster": number, "home_of": home_of, "shows": shows, "meters": meters, "alarm": True, "chars": 1000}

        def error(atom: int, home: int | None, kind: str = "meter", rank: int | None = 1) -> dict:
            return {"atom": atom, "kind": kind, "home": home, "flagged": home is not None,
                    "inside": [] if home is None else [home], "rank_home": rank if home is not None else None}

        records = [
            {"class": "c", "count": 2, "converged": True, "estimator_passes": False, "whole": {"chars": 9000},
             "clusters": [cluster(1, [0], [0]), cluster(2, [1], [1])], "errors": [error(0, 1), error(1, 2, "line", 2)]},
            {"class": "c", "count": 3, "converged": True, "estimator_passes": False, "whole": {"chars": 9000},
             "clusters": [cluster(1, [0, 1, 2], [0, 1, 2], meters=300), cluster(2, [], [])],
             "errors": [error(0, 1), error(1, 1, "line", 4), error(2, 1)]},
            {"class": "c", "count": 1, "converged": True, "estimator_passes": False, "whole": {"chars": 9000},
             "clusters": [cluster(1, [], [0])], "errors": [{**error(0, None), "inside": [1]}]},
        ]
        summary = partition_audit.summarize(records)
        self.assertEqual((summary["cases"], summary["errors"], summary["clusters"]), (3, 6, 5))
        self.assertEqual(summary["errors_alone_at_home"], 2)
        self.assertEqual(summary["errors_flagged"], 5)
        self.assertEqual(summary["errors_inside_a_region"], 6)
        self.assertEqual(summary["clusters_by_errors_at_home"], {"0": 2, "1": 2, "3": 1})
        self.assertEqual(summary["clusters_showing_no_error"], 1)
        self.assertEqual(summary["cases_every_error_alone"], 1)
        self.assertEqual(summary["cases_no_cluster_above_two_errors"], 2)
        self.assertEqual(summary["multi_error_cases"], 2)
        self.assertEqual(summary["share_regions_at_most_256_meters"], 0.8)
        self.assertEqual(summary["rank_at_home"]["line_alone"], {"errors": 1, "top1": 0.0, "top3": 1.0, "top5": 1.0})
        self.assertEqual(summary["rank_at_home"]["line_shared"]["top3"], 0.0)

    def test_the_check_of_a_real_case_places_every_error(self) -> None:
        partition_audit._KERNEL = KERNEL
        record = partition_audit.audit_case(ROOTS[0])
        self.assertTrue(record["converged"])
        self.assertEqual(len(record["errors"]), record["count"])
        self.assertTrue(record["clusters"])
        for item in record["clusters"]:
            self.assertLess(item["chars"], record["whole"]["chars"] + 1)
            self.assertLessEqual(set(item["home_of"]), set(item["shows"]))
        self.assertEqual(sorted(atom for item in record["clusters"] for atom in item["home_of"]),
                         sorted(error["atom"] for error in record["errors"] if error["home"] is not None))
        from research.sparse_errors_20261222 import report

        text = "\n".join(report.partition_tables([record], [SPEC.name]))
        self.assertIn("errors alone in their cluster", text)
        self.assertIn(f"| {SPEC.name} | {record['count']} | 1 |", text)


class ClusterTruthTests(unittest.TestCase):
    def test_a_cut_case_opens_at_the_state_and_holds_only_its_own_errors(self) -> None:
        root = next(item for item in ROOTS if len(item["audit"]["compound"]["atoms"]) >= 2)
        state = _state(root)
        errors = [cluster_truth.element_of(error) for error in partition_audit.errors_of(root)]
        cut = cluster_truth.cut_case(root, state, errors[:1])
        comparison = physical_comparison(audit_scenario(cut), state)
        self.assertEqual(len(comparison["errors"]), 1)
        self.assertFalse(comparison["errors"][0]["repaired"])
        self.assertEqual(comparison["damage"], [])
        nothing = cluster_truth.cut_case(root, state, [])
        empty = physical_comparison(audit_scenario(nothing), state)
        self.assertEqual((empty["errors"], empty["damage"], empty["solved"]), ([], [], True))
        self.assertEqual(cut["execution"]["measurements"], state["measurements"])
        self.assertEqual(sorted(cut["execution"]["metadata"]), sorted(root["execution"]["metadata"]))
        # The case itself is left as it was.
        self.assertEqual(len(physical_comparison(audit_scenario(root), state)["errors"]), len(errors))

    def test_both_passes_score_every_error_and_the_cluster_pass_reads_no_truth_to_choose_a_cluster(self) -> None:
        env = RegionDiagnosisEnv(KERNEL)
        solved_by_both = 0
        for root in ROOTS[:3]:
            count = len(root["audit"]["compound"]["atoms"])
            whole = cluster_truth.whole_pass(root, env)
            by_cluster = cluster_truth.cluster_pass(root, env)
            self.assertEqual((len(whole["errors"]), len(by_cluster["errors"])), (count, count))
            self.assertIn(by_cluster["stop"], ("estimator_passes", "every_cluster_worked", "alarm_without_cluster",
                                               "episode_limit", "estimate_failed"))
            truth = {tuple(cluster_truth.element_of(error)) for error in partition_audit.errors_of(root)}
            for episode in by_cluster["episodes"]:
                self.assertLessEqual({tuple(element) for element in episode["errors_shown"]}, truth)
                self.assertEqual(episode["sequence"][-1]["tool"], "finish")
                self.assertLessEqual(episode["actions"], env.max_actions)
            self.assertEqual(by_cluster["actions"], sum(episode["actions"] for episode in by_cluster["episodes"]))
            if by_cluster["solved"]:
                self.assertTrue(all(error["repaired"] for error in by_cluster["errors"]))
                self.assertEqual(by_cluster["damage"], [])
                self.assertTrue(by_cluster["strict"], by_cluster["strict_reasons"])
            solved_by_both += bool(whole["solved"] and by_cluster["solved"])
        self.assertGreaterEqual(solved_by_both, 1)

    def test_the_second_fit_control_repeats_only_what_is_left(self) -> None:
        root = ROOTS[0]
        env = RegionDiagnosisEnv(KERNEL)
        whole = cluster_truth.whole_pass(root, env)
        again = cluster_truth.whole_refit_pass(root, env, whole["order"])
        if whole["solved"]:
            self.assertEqual(again["refits"], [])
            self.assertEqual(again["sequence"], whole["sequence"])
        self.assertEqual(len(again["errors"]), len(whole["errors"]))

    def test_summary_and_stamp(self) -> None:
        env = RegionDiagnosisEnv(KERNEL)
        records = []
        for root in ROOTS[:2]:
            compound = root["audit"]["compound"]
            records.append({"scenario_id": root["execution"]["scenario_id"], "class": compound["class"],
                            "count": len(compound["atoms"]), "whole": cluster_truth.whole_pass(root, env),
                            "clusters": cluster_truth.cluster_pass(root, env)})
        summary = cluster_truth.summarize(records)
        self.assertEqual(summary["cases"], 2)
        self.assertEqual(summary["whole"]["ran"], 2)
        self.assertEqual(summary["clusters"]["episodes"], sum(len(record["clusters"]["episodes"]) for record in records))
        self.assertEqual(sum(summary["both_passes"][key] for key in ("solved_by_both", "whole_only", "clusters_only", "neither")), 2)
        from research.sparse_errors_20261222 import report

        text = "\n".join(report.truth_tables(records, [SPEC.name]))
        self.assertIn("cluster by cluster", text)
        self.assertIn(f"| {SPEC.name} | 2 |", text)                    # the case-by-case table: two cases
        self.assertTrue(report.passes_at({"chi_square": 80.0, "chi_square_dof": 95, "max_residual": 2.0, "residual_threshold": 4.0}, 0.01))
        self.assertFalse(report.passes_at({"chi_square": 80.0, "chi_square_dof": 95, "max_residual": 4.5, "residual_threshold": 4.0}, 0.01))
        self.assertFalse(report.passes_at({"chi_square": 180.0, "chi_square_dof": 95, "max_residual": 2.0, "residual_threshold": 4.0}, 0.01))
        self.assertFalse(report.passes_at(None, 0.01))
        with tempfile.TemporaryDirectory() as folder:
            suite = Path(folder)
            (suite / "suite").mkdir()
            (suite / "suite" / f"{SPEC.name}.json").write_text(json.dumps(ROOTS[:2]), encoding="utf-8")
            (suite / "manifest.json").write_text(json.dumps({
                "plan": {SPEC.name: 2}, "files": {SPEC.name: {"cases": 2, "path": f"suite/{SPEC.name}.json", "sha256": "old"}}}),
                encoding="utf-8")
            written = cluster_truth.stamp(suite, records)
            self.assertEqual(written["cases_by_class"], {SPEC.name: 2})
            from research.minimal_env.suites import load_suite

            stored = load_suite(suite)
            for root, record in zip(stored, records):
                self.assertEqual(root["audit"]["compound"]["truth_pass"]["solved"], record["whole"]["solved"])
            manifest = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotEqual(manifest["files"][SPEC.name]["sha256"], "old")
            self.assertEqual(manifest["truth_pass"]["solvable_by_class"][SPEC.name],
                             sum(1 for record in records if record["whole"]["solved"]))


if __name__ == "__main__":
    unittest.main()
