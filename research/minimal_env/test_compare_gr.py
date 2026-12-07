"""Synthetic checks on the two-arm protocol, archival screening and paired inference."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from research.minimal_env import (
    audit_gr_screening as audit,
    compare_gr as gr,
    gr_configs,
    paired_training,
)
from research.minimal_env.compare_adeg import read
from research.minimal_env.evaluate import evaluation_payload
from research.minimal_env.test_compare_adeg import episode, write


class ConfigTest(unittest.TestCase):
    def test_shipped_pair_reproduces(self):
        parent = Path(__file__).resolve().parents[1] / "hpc/minimal_gr_20261207"
        runs = "/scratch/yx3882/minimal_gr_20261207/out"
        source = read(gr_configs.TEMPLATE)
        before = copy.deepcopy(source)
        pair = gr_configs.configs(source, runs, 20261202)
        self.assertEqual(source, before)
        self.assertEqual(set(pair), {"A", "G-R"})
        for arm, cfg in pair.items():
            self.assertEqual(read(parent / f"{arm}.json"), cfg)
            self.assertFalse(cfg["focus"])
            self.assertNotIn("truth_sequences", json.dumps(cfg))
        self.assertTrue(pair["G-R"]["forks"]["scalar_only"])
        self.assertEqual(
            pair["G-R"]["scalar_training"]["first_batch_from"], pair["A"]["output_dir"]
        )
        self.assertIsNone(pair["A"]["scalar_training"]["first_batch_from"])
        with tempfile.TemporaryDirectory() as tmp:
            args = [
                "--runs",
                runs,
                "--directory",
                tmp,
                "--seed",
                "7",
                "--initial-returns",
                "scores.json",
            ]
            gr_configs.main(args)
            self.assertEqual(
                read(Path(tmp) / "A.json")["scalar_training"]["initial_returns"],
                "scores.json",
            )
            with self.assertRaisesRegex(SystemExit, "2"):
                gr_configs.main([*args, "--seed", "8"])


class ScreeningTest(unittest.TestCase):
    def test_unclaimed_repair_and_fixed_budget(self):
        def branch(t, value, solved, tool, **extra):
            return dict(
                state=t,
                status="ran",
                executed=True,
                action={"tool": tool},
                solved=solved,
                outcome="resolved" if value >= 0.55 else "unresolved",
                **{"return": value},
                **extra,
            )

        own = dict(
            steps=[dict(action={"tool": "inspect"}) for _ in range(2)],
            outcome="unresolved",
            solved=False,
            **{"return": -0.05},
        )
        r = dict(
            states=2,
            own=own,
            branches=[
                branch(0, 0.4, True, "fit"),
                branch(1, 0.55, True, "fit"),
                branch(1, 0.9, True, "skip", noop=True),
            ],
        )
        c = audit.screen(r, 0.55)
        self.assertEqual(
            (c["alternative_fn"], c["alternative_tp"], c["excluded_noop"]), (1, 1, 1)
        )
        self.assertEqual(c["states_physical_rescue"], 2)
        self.assertEqual(c["states_rescue_kept"], 1)
        self.assertEqual(c["roots_no_retained_rescue"], 0)
        self.assertEqual(c["one_slot_improve_different_state"], 1)
        own["solved"] = True
        own["return"] = 0.4
        c = audit.screen(r, 0.55)
        self.assertEqual(c["states_improve_already_repaired"], 1)
        self.assertEqual(c["states_physical_rescue"], 0)
        r["branches"].append(r["branches"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.screen(r, 0.55)

    def test_archived_totals_reconcile(self):
        report = read(Path(__file__).parent / "fixtures/gr_screening.json")
        counts = report["combined"]
        self.assertEqual(report["threshold"], 0.55)
        self.assertEqual(
            report["exploratory_nonnegative_return"]["states_rescue_kept"],
            counts["states_physical_rescue"],
        )
        self.assertEqual(
            (counts["case_rounds"], counts["unique_scenario_ids"]), (224, 217)
        )
        self.assertEqual(
            counts["alternatives"],
            sum(counts["alternative_" + k] for k in ("tp", "tn", "fp", "fn")),
        )
        self.assertEqual(
            counts["states_scalar_preserve"],
            sum(
                counts["states_preserve_" + k]
                for k in (
                    "with_nonfinish_failure",
                    "only_finish_failures",
                    "without_physical_failure",
                )
            ),
        )
        for key in (
            "alternatives",
            "raw_branches",
            "states_physical_rescue",
            "roots_rescue_kept",
        ):
            self.assertEqual(
                counts[key], report["experiment0"][key] + report["later_control"][key]
            )


class PairedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = {i: dict(truth=i != "f", expert=i in "ab") for i in "abcdef"}
        self.make(1)

    def make(self, seed):
        plans = gr_configs.configs(read(gr_configs.TEMPLATE), str(self.root), seed)
        for arm, cfg in plans.items():
            run = Path(cfg["output_dir"])
            run.mkdir(parents=True)
            paired_training._save(
                run / "paired_config.json",
                dict(contract=paired_training.CONTRACT, config=cfg),
            )
            for j in range(3):
                folder = run / f"iteration_{j:03d}"
                context = dict(
                    arm=arm,
                    common=gr._digest("same" if not j else arm),
                    roots=["x"],
                    cases=gr._digest(j),
                )
                files = {
                    "trajectories/groups/x.jsonl": gr._digest(
                        "shared" if not j else arm
                    )
                }
                paired_training._save(
                    folder / "paired_batch.json", dict(context=context, files=files)
                )
            for base in (True, False):
                adapter = cfg["initial_adapter"] if base else str(folder / "adapter")
                solved = "ab" if base else ("acd" if arm == "A" else "abce")
                ids = sorted(self.ref, reverse=arm == "G-R")
                records = [
                    episode(i, "E" if not base and arm == "A" else "other", i in solved)
                    for i in ids
                ]
                data = evaluation_payload(
                    records,
                    suite=cfg["development_suite"],
                    adapter=adapter,
                    settings=dict(decoding="greedy"),
                    reference=self.ref,
                )
                data.update({"baseline": True} if base else {"iteration": 2})
                write((run / "baseline" if base else folder) / "evaluation.json", data)
            write(
                folder / "update_report.json",
                {"optimizer": {"steps_after": 17}, "integrity": {"ok": True}},
            )

    def test_primary_and_strict(self):
        report = gr.compare(self.root, self.ref, [1])
        self.assertTrue(report["at_primary_endpoint"])
        s = report["per_seed"]["1"]
        self.assertEqual(s["GR_vs_A"]["physical"]["U"]["delta"], 0.2)
        self.assertEqual(s["GR_vs_A"]["strict"]["U"]["delta"], 0.4)
        self.assertEqual(s["GR_vs_A"]["physical"]["hard_in_U"]["delta"], 0)
        self.assertEqual(s["metrics"]["U"]["A"]["physical"]["retention_rate"], 0.5)
        self.assertEqual(s["metrics"]["U"]["A"]["damage_cases"], 1)
        self.assertEqual(s["overlap_in_U"]["physical"]["new_A_only"], ["d"])
        self.assertEqual(s["overlap_in_U"]["physical"]["new_GR_only"], ["e"])
        self.assertEqual(s["overlap_in_U"]["physical"]["new_in_both"], ["c"])
        self.assertIsNone(report["across_seeds"]["physical"]["U"]["ci95"])

    def test_strict_retention_uses_its_own_starting_set(self):
        for arm in ("A", "G-R"):
            path = self.root / "seed_1" / arm / "baseline/evaluation.json"
            data = read(path)
            next(row for row in data["episodes"] if row["scenario_id"] == "b")[
                "strict_solved"
            ] = False
            data["summary"]["totals"]["strict_solved"] -= 1
            write(path, data)
        strict = gr.compare(self.root, self.ref, [1])["per_seed"]["1"]["GR_vs_A"][
            "strict"
        ]
        self.assertEqual(strict["B0"]["cases"], 2)
        self.assertEqual(strict["strict_B0"]["cases"], 1)

    def test_cli_pooling(self):
        self.make(2)
        write(self.root / "ref.json", self.ref)
        write(self.root / "clusters.json", {i: int(i in "ab") for i in self.ref})
        gr.main(
            [
                "--runs",
                str(self.root),
                "--seed",
                "1",
                "--seed",
                "2",
                "--reference",
                str(self.root / "ref.json"),
                "--clusters",
                str(self.root / "clusters.json"),
                "--draws",
                "100",
                "--output",
                str(self.root / "out"),
            ]
        )
        report = read(self.root / "out")
        self.assertEqual(
            report["across_seeds"]["physical"]["U"]["seed_range"], [0.2, 0.2]
        )
        self.assertEqual(report["across_seeds"]["physical"]["U"]["clusters"], 2)
        self.assertIsNone(report["across_seeds"]["physical"]["B0"]["ci95"])

    def test_mismatch(self):
        root = self.root / "seed_1/G-R"
        for name, change in (
            (
                "iteration_000/paired_batch.json",
                lambda b: b["files"].update({"trajectories/groups/x.jsonl": "x"}),
            ),
            (
                "iteration_001/paired_batch.json",
                lambda b: b["context"].update(cases="changed"),
            ),
            ("paired_config.json", lambda b: b["config"].update(temperature=0.8)),
        ):
            path = root / name
            original = read(path)
            bad = paired_training._read(path)
            change(bad)
            paired_training._save(path, bad)
            with self.assertRaises(ValueError):
                gr.compare(self.root, self.ref, [1])
            write(path, original)
        path = root / "iteration_002/update_report.json"
        write(path, dict(optimizer=dict(steps_after=16)))
        with self.assertRaisesRegex(ValueError, "expected 17"):
            gr.compare(self.root, self.ref, [1])
        path = root / "paired_config.json"
        write(path, dict(read(path), sha256="stale"))
        with self.assertRaisesRegex(ValueError, "checksum"):
            gr.compare(self.root, self.ref, [1])


if __name__ == "__main__":
    unittest.main()
