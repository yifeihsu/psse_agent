"""Exercise the screened A audit with temporary Git history and isolated receipts."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.hpc.minimal_gr_b_20261208 import screened_a_audit as a, test_round6_audit as f


class ScreenedA(unittest.TestCase):
    def setUp(self):
        self.g = g = f.AuditTests()
        self.addCleanup(g.doCleanups)
        g.setUp()
        g.src = g.src.rename(g.work/"source_A")
        g.cell = g.src/a.CELL
        self.audit = g.work/"audit/screened_A"
        self.audit.mkdir()
        self.run = g.work/"out/seed_20261202/A"
        self.cfg = g.cell/"A.json"
        g.plan.update(seed=20261202, forks=dict(enabled=True, scalar_only=True))
        g.plan["scalar_training"].update(first_batch_from=None, improve_ratio=.30)
        h = f.blob(g.cell/"G-R.json", g.plan)
        cfg = copy.deepcopy(g.plan)
        cfg["output_dir"] = str(self.run)
        cfg["forks"] = dict(enabled=False)
        cfg["scalar_training"]["arm"] = "A"
        del cfg["scalar_training"]["improve_ratio"]
        f.blob(self.cfg, cfg)
        g.commit()
        pre = a.signed(g.preflight)
        pre["config_sha256"] = h
        for j, item in enumerate(pre["matched_draws"]):
            item["recorded"] = str(g.folder(j)/"roots.json")
            if j >= 3:
                f.blob(g.folder(j)/"roots.json", g.roots[j])
        f.signed(g.preflight, pre)
        self.env = dict(WORK=str(g.work), SRC=str(g.src), CELL=str(g.cell), CFG=str(self.cfg),
                        A_AUDIT=str(self.audit), CUDA_VISIBLE_DEVICES="0", SLURM_JOB_ID="123")
        for ctx in (patch.dict(a.os.environ, self.env), patch.object(a, "BASE", g.original),
                    patch.object(a, "LAUNCH", g.new)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.ctx = a.inputs()
        self.ids = [x["scenario_id"] for x in g.eval["episodes"]]
        self.rt = SimpleNamespace(
            scenario_root=lambda x: x,
            select_iteration_roots=lambda c, suite, j: g.roots[j],
        )

    def receipt(self):
        cfg, audit, run, plan, original, pins = self.ctx
        matches = a.match_draws(self.rt, None, None, original)
        h = f.blob(audit/"driver_check.json", {"ok": True})
        f.signed(audit/"preflight.json", dict(pins, ok=True, target_steps=41, matched_draws=matches,
                                             driver_check_sha256=h, expanded_config=a.digest(plan),
                                             development_ids=self.ids))

    def test_all_six_rounds_without_forks(self):
        self.receipt()
        self.assertEqual(a.state(*self.ctx), (0, "baseline"))
        self.g.run_dir = self.run
        self.g.weights = a.WEIGHTS
        self.g.eval["summary"]["totals"].update(solved=218, strict_solved=218)
        for x in self.g.eval["episodes"][218:]:
            x.update(solved=False, strict_solved=False)
        f.blob(self.run/"baseline/evaluation.json", self.g.eval)
        f.signed(self.run/"paired_config.json", dict(config=a.read(self.cfg)))
        f.signed(self.run/"scalar_index_pin.json", dict(index=self.ctx[-1]["initial_index_sha256"]))
        self.g.complete(6)
        for j in range(6):
            d = self.g.folder(j)
            f.signed(d/"paired_context.json", dict(roots=self.g.roots[j],arm="A",proposals={"enabled":False}))
            report = a.read(d/"update_report.json")
            report["rows"] = dict(supervised_rows=0)
            report["counterfactual"].update(arm="A",counts=a.ZERO,state_counts=a.ZERO,first_batch_from=None)
            f.blob(d/"update_report.json", report)
        self.assertEqual(a.state(*a.inputs()), (6, "rollout"))
        d = self.g.folder(5)
        report["counterfactual"]["weights"] = dict(lambda_I=.1,lambda_P=0)
        f.blob(d/"update_report.json", report)
        with self.assertRaisesRegex(ValueError, "supervision"):
            a.state(*self.ctx)

    def test_decline_extra_config_change_and_output_redirection(self):
        c = a.read(self.cfg)
        c["seed"] += 1
        f.blob(self.cfg, c)
        self.g.commit()
        with self.assertRaisesRegex(ValueError, "config difference"):
            a.inputs()
        c["seed"] -= 1
        c["output_dir"] = self.g.plan["output_dir"]
        f.blob(self.cfg, c)
        self.g.commit()
        with self.assertRaisesRegex(ValueError, "config difference"):
            a.inputs()

    def test_decline_wrong_final_draw_and_receipt_tampering(self):
        self.receipt()
        h = self.ctx[-2]
        Path(h["matched_draws"][-1]["recorded"]).write_text("[]")
        with self.assertRaisesRegex(ValueError, "historical B list"):
            a.match_draws(self.rt, None, None, h)
        (self.audit/"driver_check.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "preflight receipt"):
            a.state(*self.ctx)

    def test_gpu_count_guard(self):
        with patch.dict(a.os.environ, CUDA_VISIBLE_DEVICES="0,1"):
            with self.assertRaisesRegex(ValueError, "one explicit"):
                a.single_gpu()
        with patch.dict(a.sys.modules, torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2))):
            with self.assertRaisesRegex(ValueError, "one visible"):
                a.single_gpu()


if __name__ == "__main__":
    unittest.main()
