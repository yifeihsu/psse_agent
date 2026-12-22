"""Tests of the cluster partition, the regional test and the region view (``psse_env.minimal.clusters``).

    python -m pytest psse_env/minimal/test_clusters.py -q
"""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.stats import chi2

from psse_env.minimal import clusters
from psse_env.minimal import observation as view
from psse_env.minimal.clusters import ClusterSettings, Region, RegionDiagnosisEnv
from psse_env.minimal.env import MinimalDiagnosisEnv, execution_part
from psse_env.minimal.kernel import NumericalKernel

ROOTS: list[dict] = []
KERNEL: NumericalKernel | None = None


def setUpModule() -> None:
    """A few IEEE 14 cases with several errors each, from the variable-count draw."""
    global KERNEL
    from research.compound_errors.build_suite import GENERATOR_OPTIONS, envelope_of
    from research.sparse_errors_20261222.generator import SparseErrorGenerator, SparseSpec

    spec = SparseSpec.of_density(20)
    generator = SparseErrorGenerator(sparse_classes=[spec], seed=11, system="case14",
                                     compound_effect_floor=spec.band[0], **GENERATOR_OPTIONS)
    ROOTS.extend(envelope_of(row) for row in generator.build_sparse({spec.name: 3}))
    assert len(ROOTS) == 3, generator.skipped[-3:]
    KERNEL = NumericalKernel()


def path_estimate(buses: int = 8, *, residuals: dict[int, float] | None = None,
                  multipliers: dict[int, float] | None = None, out: tuple[int, ...] = ()) -> dict:
    """A chain of buses 1..n; line k joins bus k and k+1; meter b-1 is the injection at bus b, meter n-1+k the flow on line k."""
    residuals, multipliers = residuals or {}, multipliers or {}
    lines = [{"line": number, "from": number, "to": number + 1, "lr": multipliers.get(number, 0.3), "lx": 0.1,
              **({"out": True} if number in out else {})} for number in range(1, buses)]
    meters = [{"index": bus - 1, "channel": "Pinj", "at": bus, "residual": residuals.get(bus - 1, 0.5)}
              for bus in range(1, buses + 1)]
    meters += [{"index": buses - 1 + number, "channel": "Pf", "at": number, "residual": residuals.get(buses - 1 + number, -0.5)}
               for number in range(1, buses)]
    return {"converged": True, "chi_square": 50.0, "chi_square_threshold": 20.0, "chi_square_dof": 7, "max_residual": 6.0,
            "residual_threshold": 4.0, "bus_count": buses, "line_count": buses - 1,
            "buses": [{"bus": bus} for bus in range(1, buses + 1)], "lines": lines, "meters": meters}


class PartitionTests(unittest.TestCase):
    def test_flags_far_apart_make_two_clusters_numbered_by_lowest_bus(self) -> None:
        regions = clusters.partition(path_estimate(residuals={7: -6.0, 0: 6.0}))
        self.assertEqual([region.cluster for region in regions], [1, 2])
        first, second = regions
        self.assertEqual((first.core, first.buses, first.lines, first.meters), ((1,), (1, 2), (1,), (0, 1, 8)))
        self.assertEqual((second.core, second.buses, second.lines, second.meters), ((8,), (7, 8), (7,), (6, 7, 14)))
        self.assertEqual((first.flagged_meters, first.flagged_lines), ((0,), ()))

    def test_flags_one_hop_apart_are_one_cluster_and_two_hops_apart_are_not(self) -> None:
        near = clusters.partition(path_estimate(residuals={2: 6.0, 3: 6.0}))
        self.assertEqual(len(near), 1)
        self.assertEqual(near[0].core, (3, 4))
        self.assertEqual(near[0].buses, (2, 3, 4, 5))
        apart = path_estimate(residuals={2: 6.0, 4: 6.0})
        self.assertEqual(len(clusters.partition(apart)), 2)
        self.assertEqual(len(clusters.partition(apart, ClusterSettings(link_hops=2))), 1)

    def test_a_flagged_line_and_a_flagged_flow_meter_touch_both_ends(self) -> None:
        by_line = clusters.partition(path_estimate(multipliers={4: -5.0}))
        self.assertEqual(len(by_line), 1)
        self.assertEqual((by_line[0].core, by_line[0].buses, by_line[0].lines, by_line[0].flagged_lines),
                         ((4, 5), (3, 4, 5, 6), (3, 4, 5), (4,)))
        by_flow = clusters.partition(path_estimate(residuals={9: 4.0}))        # the flow meter on line 2, at the level itself
        self.assertEqual((by_flow[0].core, by_flow[0].flagged_meters), ((2, 3), (9,)))

    def test_the_larger_of_the_two_multipliers_flags_a_line(self) -> None:
        estimate = path_estimate()
        estimate["lines"][2]["lx"] = 4.5
        self.assertEqual(clusters.partition(estimate)[0].flagged_lines, (3,))

    def test_a_line_out_of_service_joins_no_buses(self) -> None:
        estimate = path_estimate(residuals={2: 6.0, 3: 6.0}, out=(3,))
        regions = clusters.partition(estimate)
        self.assertEqual([region.core for region in regions], [(3,), (4,)])
        self.assertEqual((regions[0].buses, regions[0].lines), ((2, 3), (2,)))

    def test_nothing_flagged_or_no_estimate_gives_no_cluster(self) -> None:
        self.assertEqual(clusters.partition(path_estimate()), [])
        self.assertEqual(clusters.partition({"converged": False, "error": "x"}), [])
        self.assertEqual(clusters.partition(path_estimate(residuals={0: 3.99})), [])
        self.assertEqual(clusters.partition(path_estimate(residuals={0: None, 1: float("nan")})), [])

    def test_the_closure_width_is_a_setting(self) -> None:
        estimate = path_estimate(residuals={3: 6.0})
        self.assertEqual(clusters.partition(estimate, ClusterSettings(closure_hops=0))[0].buses, (4,))
        self.assertEqual(clusters.partition(estimate, ClusterSettings(closure_hops=2))[0].buses, (2, 3, 4, 5, 6))

    def test_region_round_trip_and_settings_checks(self) -> None:
        region = clusters.partition(path_estimate(multipliers={4: 5.0}, residuals={0: 6.0}))[1]
        self.assertEqual(Region.from_dict(region.as_dict()), region)
        with self.assertRaises(ValueError):
            ClusterSettings(residual_flag=0.0)
        with self.assertRaises(ValueError):
            ClusterSettings(link_hops=-1)


class RegionalTestTests(unittest.TestCase):
    def details(self, count: int = 6) -> dict:
        residual = np.arange(1.0, count + 1.0)
        residual -= residual.mean()
        return {"rows": np.arange(10, 10 + count), "residual": residual,
                "projector": np.eye(count) - np.ones((count, count)) / count, "dof": count - 1}

    def test_every_row_gives_the_ordinary_chi_square_test(self) -> None:
        details = self.details()
        test = clusters.regional_test(details, range(10, 16), 0.05)
        self.assertAlmostEqual(test["energy"], float(details["residual"] @ details["residual"]))
        self.assertAlmostEqual(test["dof"], 5.0)
        self.assertAlmostEqual(test["mean"], 5.0)
        self.assertAlmostEqual(test["threshold"], float(chi2.ppf(0.95, 5)))
        self.assertEqual(test["rows"], 6)

    def test_a_subset_uses_the_two_moments_of_its_block(self) -> None:
        details = self.details()
        test = clusters.regional_test(details, [10, 12, 99], 0.01)      # meter 99 is not a row of the solve
        first, second = 2 * (1 - 1 / 6), 2 * (1 - 1 / 6) ** 2 + 2 / 36
        self.assertEqual(test["rows"], 2)
        self.assertAlmostEqual(test["mean"], first)
        self.assertAlmostEqual(test["dof"], first * first / second)
        self.assertAlmostEqual(test["threshold"], second / first * float(chi2.ppf(0.99, first * first / second)))
        self.assertAlmostEqual(test["energy"], float(details["residual"][0] ** 2 + details["residual"][2] ** 2))
        self.assertEqual(test["alarm"], test["energy"] >= test["threshold"])

    def test_no_row_and_no_redundancy_never_alarm(self) -> None:
        details = self.details()
        self.assertEqual(clusters.regional_test(details, [], 0.05)["alarm"], False)
        self.assertTrue(math.isinf(clusters.regional_test(details, [99], 0.05)["threshold"]))
        flat = {**details, "projector": np.zeros((6, 6))}
        test = clusters.regional_test(flat, [10, 11], 0.05)
        self.assertTrue(math.isinf(test["threshold"]))
        self.assertFalse(test["alarm"])

    def test_region_estimate_keeps_the_region_rows_and_reads_its_own_test(self) -> None:
        estimate = path_estimate(residuals={0: 6.0, 7: -9.0})
        region = clusters.partition(estimate)[0]
        cut = clusters.region_estimate(estimate, region, {"energy": 41.5, "threshold": 7.25, "dof": 2.6})
        self.assertEqual([row["bus"] for row in cut["buses"]], [1, 2])
        self.assertEqual([row["line"] for row in cut["lines"]], [1])
        self.assertEqual([row["index"] for row in cut["meters"]], [0, 1, 8])
        self.assertEqual((cut["chi_square"], cut["chi_square_threshold"], cut["chi_square_dof"]), (41.5, 7.25, 3))
        self.assertEqual((cut["max_residual"], cut["bus_count"], cut["line_count"]), (6.0, 2, 1))
        self.assertEqual(cut["residual_threshold"], 4.0)


class RegionEnvTests(unittest.TestCase):
    """The region view on IEEE 14 cases with several errors."""

    def state(self, root: dict) -> dict:
        execution = execution_part(root)
        return {"case": execution["case"], "measurements": list(execution["measurements"]),
                "metadata": dict(execution.get("metadata") or {})}

    def found(self, root: dict) -> dict:
        return clusters.clusters_of_state(KERNEL, self.state(root))

    def proper_region(self) -> tuple[dict, dict, clusters.Region, dict]:
        """A case, its partition, and a region that is a proper part of the network with that region's test.

        A cluster of the case where one is smaller than the network; otherwise the region around the first
        cluster's lowest bus (on IEEE 14 the flags of several errors often make one cluster of everything).
        """
        root = ROOTS[0]
        found = self.found(root)
        estimate = found["estimate"]
        state = self.state(root)
        details = clusters.residual_details(KERNEL.providers, state)
        region = next((item for item in found["regions"] if len(item.meters) < len(estimate["meters"])), None)
        if region is None:
            region = clusters.region_of(estimate, found["regions"][0].core[:1], cluster=1)
        self.assertLess(len(region.meters), len(estimate["meters"]))
        return root, found, region, clusters.regional_test(details, region.meters, KERNEL.providers.chi2_alpha)

    def test_every_case_has_a_cluster_and_each_region_shows_its_flags(self) -> None:
        for root in ROOTS:
            found = self.found(root)
            estimate, regions = found["estimate"], found["regions"]
            self.assertTrue(regions)
            flagged = {int(row["index"]) for row in estimate["meters"] if abs(row["residual"] or 0.0) >= 4.0}
            self.assertEqual(flagged, {index for region in regions for index in region.flagged_meters})
            for region, test in zip(regions, found["tests"]):
                self.assertLessEqual(set(region.flagged_meters), set(region.meters))
                self.assertLessEqual(set(region.flagged_lines), set(region.lines))
                self.assertLessEqual(set(region.core), set(region.buses))
                self.assertEqual(test["rows"], len(region.meters))
            cores = [set(region.core) for region in regions]
            self.assertTrue(all(not (a & b) for i, a in enumerate(cores) for b in cores[i + 1:]))

    def test_the_region_of_the_whole_network_reads_the_whole_network_test(self) -> None:
        root = ROOTS[0]
        state = self.state(root)
        estimate = KERNEL.estimate(state)
        everything = clusters.region_of(estimate, [row["bus"] for row in estimate["buses"]])
        self.assertEqual(len(everything.meters), len(estimate["meters"]))
        details = clusters.residual_details(KERNEL.providers, state)
        test = clusters.regional_test(details, everything.meters, KERNEL.providers.chi2_alpha)
        self.assertAlmostEqual(test["energy"] / estimate["chi_square"], 1.0, places=6)
        self.assertAlmostEqual(test["dof"], estimate["chi_square_dof"], places=4)
        self.assertAlmostEqual(test["threshold"] / estimate["chi_square_threshold"], 1.0, places=4)

    def test_an_episode_shows_one_region_in_the_unchanged_format_and_keeps_it(self) -> None:
        root, found, region, expected = self.proper_region()
        env = RegionDiagnosisEnv(KERNEL)
        observation = env.open(root, region)
        first = observation["versions"][0]["estimate"]
        self.assertEqual([row["index"] for row in first["meters"]], list(region.meters))
        self.assertEqual([row["line"] for row in first["lines"]], list(region.lines))
        self.assertEqual([row["bus"] for row in first["buses"]], list(region.buses))
        self.assertEqual((first["bus_count"], first["line_count"]), (len(region.buses), len(region.lines)))
        self.assertAlmostEqual(first["chi_square"], expected["energy"], places=6)
        self.assertAlmostEqual(first["chi_square_threshold"], expected["threshold"], places=6)
        self.assertLess(len(first["meters"]), len(env.whole_estimate()["meters"]))
        self.assertEqual(env.whole_estimate()["chi_square"], found["estimate"]["chi_square"])
        # The same text builder as the whole-network episode, on fewer rows.
        whole = MinimalDiagnosisEnv(KERNEL).reset(root)
        self.assertEqual(view.system_prompt(observation), view.system_prompt(whole))
        self.assertEqual(view.tools(observation), view.tools(whole))
        self.assertLess(len(view.user_text(observation)), len(view.user_text(whole)))
        self.assertEqual(view.user_text(observation).splitlines()[0], view.user_text(whole).splitlines()[0])
        # A correction makes a version of the same region; a meter outside the region can be named.
        outside = next(int(row["index"]) for row in env.whole_estimate()["meters"]
                       if int(row["index"]) not in region.meters and row["channel"] != "Vm")
        observation, result = env.step({"tool": "correct_measurements", "arguments": {"meters": [outside]}})
        self.assertEqual(result["status"], "ok", result)
        second = next(entry for entry in observation["versions"] if entry["version"] == observation["current_version"])["estimate"]
        self.assertEqual([row["index"] for row in second["meters"]], list(region.meters))
        self.assertEqual(env.test()["rows"], len(region.meters))
        self.assertEqual(len(env.whole_estimate()["meters"]), len(env.whole_estimate(0)["meters"]))
        # ``reset`` starts the same episode anew, on the same region.
        again = env.reset(root)
        self.assertEqual([row["index"] for row in again["versions"][0]["estimate"]["meters"]], list(region.meters))
        self.assertEqual(env.modifications_in_effect(), [])

    def test_without_a_region_the_episode_is_the_base_environment(self) -> None:
        root = ROOTS[0]
        plain = MinimalDiagnosisEnv(KERNEL).reset(root)
        same = RegionDiagnosisEnv(KERNEL).open(root, None)
        self.assertEqual(view.user_text(same), view.user_text(plain))

    def test_an_episode_can_open_at_the_state_an_earlier_one_left(self) -> None:
        root, found, region, _ = self.proper_region()
        truth_meters = [int(row["index"]) for row in root["audit"]["truth"]["true_measurement_errors"]]
        env = RegionDiagnosisEnv(KERNEL)
        env.open(root, region)
        target = truth_meters[:1] or [int(next(row["index"] for row in found["estimate"]["meters"] if row["channel"] == "Pf"))]
        _, result = env.step({"tool": "correct_measurements", "arguments": {"meters": target}})
        self.assertEqual(result["status"], "ok", result)
        left, after = env.final_state(), env.whole_estimate()
        later = clusters.clusters_of_state(KERNEL, left)
        self.assertAlmostEqual(later["estimate"]["chi_square"], after["chi_square"], places=6)
        self.assertNotAlmostEqual(after["chi_square"], found["estimate"]["chi_square"], places=3)
        env.open(root, region, left)
        self.assertAlmostEqual(env.whole_estimate()["chi_square"], after["chi_square"], places=6)
        self.assertEqual(env.modifications_in_effect(), [])            # the earlier corrections are the opening state
        self.assertEqual(env.final_state()["measurements"], left["measurements"])
        env.open(root, region)                                          # and without a state, the reported one again
        self.assertAlmostEqual(env.whole_estimate()["chi_square"], found["estimate"]["chi_square"], places=6)

    def test_a_case_with_a_substation_layer_is_refused(self) -> None:
        from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, Round0ScenarioGenerator
        from research.compound_errors.build_suite import GENERATOR_OPTIONS, envelope_of

        generator = Round0ScenarioGenerator(seed=11, **GENERATOR_OPTIONS)
        spec = next(item for item in DEFAULT_COMPOUND_CLASSES if item.name == "cb2_split")
        rows = generator._build_compound_class(spec, 1)
        self.assertTrue(rows, generator.skipped[-3:])
        root = envelope_of(rows[0])
        region = clusters.partition(path_estimate(residuals={0: 6.0}))[0]
        with self.assertRaises(ValueError):
            RegionDiagnosisEnv(KERNEL).open(root, region)
        RegionDiagnosisEnv(KERNEL).open(root, None)                     # the whole network stays available


if __name__ == "__main__":
    unittest.main()
