"""Small genuine evaluation payloads, with deliberately different case orders."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from research.minimal_env import compare_adeg as paired
from research.minimal_env.evaluate import evaluation_payload


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def episode(key, arm, solved):
    damage = int(key == "b" and arm == "E")
    declared = "unresolved" if key == "d" else "resolved"
    tools = ["inspect"] + (["correct_parameters", "undo"] if damage else []) + ["finish"]
    score = dict(solved=solved, strict={"solved": solved and key != "d"},
                 physical=dict(true_errors=1, repaired=int(solved or damage), damaged=damage),
                 declared=declared, success=solved and declared == "resolved", actions=len(tools), tool_errors=0,
                 cost=dict(wls_solves=2, substation_solves=1, parameter_fits=damage, measurement_repairs=0))
    return dict(scenario_id=key, compound_class="mixed" if key < "c" else "single", score=score,
                outcome=declared, steps=[dict(action=dict(tool=t)) for t in tools])


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = {k: dict(truth=k != "f", expert=k in "ab") for k in "abcdef"}
        self.make(20261202)

    def make(self, seed, detailed=True):
        actual = {"start": "ab", "A": "ab", "D": "abc", "E": "acd", "G": "abce"}
        for arm in paired.ARMS:
            run = self.root / f"seed_{seed}" / arm
            for start in (True, False):
                policy = "start" if start else arm
                folder = run / ("baseline" if start else "iteration_002")
                ids = sorted(self.ref, reverse=arm == "G")
                records = [episode(i, policy, i in actual[policy]) for i in ids]
                data = evaluation_payload(records, suite="dev", adapter="shared" if start else str(folder / "adapter"),
                                          settings={"decoding": "greedy"}, reference=self.ref)
                data.update({"baseline": True} if start else {"iteration": 2})
                write(folder / "evaluation.json", data)
                if not start:
                    write(folder / "update_report.json", {"optimizer": {"steps_after": 17}})
                if detailed:
                    for r in records:
                        write(folder / "evaluation/episodes" / (r["scenario_id"] + ".json"), r)

    def compare(self, **kwargs):
        return paired.compare(self.root, self.ref, [20261202], **kwargs)

    def test_primary_new_overlap_and_costs(self):
        out = self.compare()
        self.assertTrue(out["all_at_step_17"])
        result = out["per_seed"]["20261202"]
        self.assertEqual(result["paired"]["GE"]["B0"]["delta"], .5)
        self.assertEqual(result["paired"]["GE"]["U"]["delta"], .2)
        self.assertEqual(result["paired"]["GE"]["U"]["won_ids"], ["b", "e"])
        self.assertEqual(result["paired"]["GE"]["U"]["lost_ids"], ["d"])
        self.assertEqual(result["G_vs_E"], dict(E_new_kept_by_G=["c"], E_new_lost_by_G=["d"],
                                               G_only_new=["e"], share_E_new_kept=.5, new_delta=0,
                                               retention_count_delta=1))
        metrics = result["metrics"]
        m = metrics["U"]["E"]
        self.assertEqual((m["cases"], m["solved"], m["strict_solved"]), (5, 3, 2))
        self.assertEqual((m["new_vs_start"], m["lost_vs_start"]), (2, 1))
        self.assertEqual((m["starting_successes"], m["retention_rate"], m["loss_rate"]), (2, .5, .5))
        self.assertEqual((m["solved_handed_off"], m["false_resolved"], m["damage_cases"]), (1, 2, 1))
        self.assertEqual((m["declaration_coverage"], m["error_among_claims"]), (.8, .5))
        self.assertEqual((m["all_errors_repaired_with_damage"], m["undo"], m["extra_line_fit_calls_vs_start"]),
                         (1, 1, 1))
        self.assertEqual(m["solver_and_error_counts"]["wls_solves"], 10)
        self.assertEqual(metrics["outside_U"]["E"]["false_resolved"], 1)
        self.assertEqual(metrics["all"]["E"]["false_resolved"], 3)
        self.assertEqual(metrics["nonexpert_in_U"]["G"]["new_vs_start"], 2)
        self.assertEqual(metrics["class_in_U/mixed"]["E"]["lost_vs_start"], 1)
        self.assertIsNone(out["across_seeds"]["GE"]["B0"]["ci95"])

    def test_exact_and_paired_cluster_bootstrap(self):
        self.assertAlmostEqual(paired.exact_mcnemar(12, 8), .5034446716308594)
        self.assertEqual(paired.exact_mcnemar(0, 0), 1)
        self.assertEqual(paired.exact_mcnemar(5, 0), .0625)
        # Within each cluster, opposing effects cancel across cases and seeds.
        a = dict(a=1, b=-1, c=1)
        b = dict(a=1, b=-1, c=-1)
        clusters = dict(a=1, b=1, c=2)
        result = paired.aggregate([a, b], set(a), clusters, 200, 1)
        self.assertEqual(result["seed_range"], [-1 / 3, 1 / 3])
        self.assertEqual(result["ci95"], [0, 0])
        self.assertIsNone(paired.aggregate([a], {"a", "b"}, clusters, 20, 1)["ci95"])
        self.assertIsNone(paired.aggregate([a], set(), clusters, 20, 1)["mean"])

    def test_multiple_seed_cli_and_single_cluster(self):
        self.make(20261207)
        ref, clusters, out = (self.root / name for name in ("ref.json", "clusters.json", "out.json"))
        write(ref, self.ref)
        write(clusters, {k: "same" if k in "ab" else k for k in self.ref})
        paired.main(["--runs", str(self.root), "--reference", str(ref), "--seed", "20261202",
                     "--seed", "20261207", "--clusters", str(clusters), "--draws", "200", "--output", str(out)])
        report = paired.read(out)
        self.assertEqual(set(report["per_seed"]), {"20261202", "20261207"})
        self.assertEqual(report["across_seeds"]["GE"]["U"]["clusters"], 4)
        self.assertIsNone(report["across_seeds"]["GE"]["B0"]["ci95"])
        self.assertEqual(report["across_seeds"]["GA"]["U"]["seed_range"], [.4, .4])

    def test_summaries_alone_do_not_invent_stratum_costs_or_steps(self):
        self.make(9, detailed=False)
        (self.root / "seed_9/A/iteration_002/update_report.json").unlink()
        out = paired.compare(self.root, self.ref, [9])
        self.assertFalse(out["all_at_step_17"])
        metrics = out["per_seed"]["9"]["metrics"]
        self.assertEqual(metrics["all"]["G"]["solver_and_error_counts"]["wls_solves"], 12)
        self.assertIsNone(metrics["U"]["G"]["solver_and_error_counts"])

    def test_bad_joins_are_refused(self):
        root = self.root / "seed_20261202/G"
        path = root / "iteration_002/evaluation.json"
        saved = paired.read(path)
        for change in (lambda d: d["episodes"].pop(),
                       lambda d: d["episodes"].append(d["episodes"][0]),
                       lambda d: d.update(suite="other"),
                       lambda d: d.update(iteration=1),
                       lambda d: d.update(adapter="seed_20261202/E/iteration_002/adapter"),
                       lambda d: d["settings"].update(decoding="sample"),
                       lambda d: d["episodes"][0].update(damaged=1, solved=True)):
            bad = paired.read(path)
            change(bad)
            write(path, bad)
            with self.assertRaises(ValueError):
                self.compare()
            write(path, saved)
        with self.assertRaises(ValueError):
            self.compare(clusters={"a": 1})
        with self.assertRaises(ValueError):
            paired.compare(self.root, self.ref, [20261202, 20261202])
        start = root / "baseline/evaluation.json"
        write(start, dict(paired.read(start), adapter="other"))
        with self.assertRaisesRegex(ValueError, "starting adapter"):
            self.compare()

    def test_incomplete_detail_files_and_duplicate_json_keys(self):
        folder = self.root / "seed_20261202/E/iteration_002/evaluation/episodes"
        (folder / "b.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.compare()
        path = self.root / "duplicate.json"
        path.write_text('{"x": true, "x": false}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired.read(path)


if __name__ == "__main__":
    unittest.main()
