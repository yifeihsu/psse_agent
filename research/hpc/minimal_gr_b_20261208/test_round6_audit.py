"""Local read-only audit tests with real Git histories and artificial checkpoint files."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from research.hpc.minimal_gr_b_20261208 import round6_audit as audit


def blob(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signed(path, value):
    blob(path, dict(value, sha256=audit.digest(value)))


class AuditTests(unittest.TestCase):
    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", "-C", str(self.src), *args], text=True
        ).strip()

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.src = self.work / "source"
        self.cell = self.src / audit.CELL
        self.cfg = self.cell / "G-R.json"
        self.run_dir = self.work / "out/seed_20261202/G-R"
        self.preflight = self.work / "audit/preflight.json"
        self.pool, self.index = self.work / "pool", self.work / "index"
        pool_sha = blob(self.pool, {})
        index_sha = blob(self.index, {})
        self.plan = dict(
            initial_adapter="/external/initial", development_suite="/external/dev", development_limit=None,
            output_dir=str(self.run_dir), evaluate_every=1, evaluate_every_iteration=True,
            update=dict(carry_optimizer=True, optimizer_steps=8),
            scalar_training=dict(arm="G-R", historical_pool=str(self.pool), initial_returns=str(self.index)),
        )
        cfg_sha = blob(self.cfg, self.plan)
        for folder in ("psse_env", "research/minimal_env"):
            blob(self.src / folder / "module.py", {})
        self.git("init", "-q")
        self.original = self.commit()
        blob(self.cell / "launcher.py", {})
        self.new = self.commit()
        self.roots = [[f"r{j}_{i}" for i in range(32)] for j in range(6)]
        signed(self.preflight, dict(
            ok=True, commit=self.original, config_sha256=cfg_sha, pool_sha256=pool_sha,
            initial_index_sha256=index_sha, initial_ratio_I=.30, initial_ratio_P=.10,
            matched_draws=[dict(iteration=j, ordered_ids_sha256=audit.digest(roots))
                           for j, roots in enumerate(self.roots)],
        ))
        signed(self.run_dir / "paired_config.json", dict(config=self.plan))
        signed(self.run_dir / "scalar_index_pin.json", dict(index=index_sha))
        self.weights = dict(lambda_I=.30, lambda_P=.10)
        signed(self.run_dir / "calibration.json", dict(
            arm="G-R", version=2, calibration_identity=audit.digest(self.plan), improve_ratio=.30,
            norms=dict(base=1., I=1., P=1.), weights=self.weights,
        ))
        self.eval = dict(
            adapter=self.plan["initial_adapter"], suite=self.plan["development_suite"], settings=dict(decoding="greedy"),
            episodes=[dict(scenario_id=f"case{i}", solved=True, strict_solved=True) for i in range(300)],
            summary=dict(totals=dict(cases=300, solved=300, strict_solved=300)),
        )
        blob(self.run_dir / "baseline/evaluation.json", self.eval)
        self.complete(3)

    def folder(self, j):
        return self.run_dir / f"iteration_{j:03d}"

    def complete(self, count):
        history = []
        adapter, opt = self.plan["initial_adapter"], None
        for j in range(count):
            d = self.folder(j)
            blob(d / "roots.json", self.roots[j])
            signed(d / "paired_context.json", dict(roots=self.roots[j]))
            previous, adapter = adapter, str(d / "adapter")
            blob(d / "update_report.json", dict(
                iteration=j, adapter_in=previous, adapter_out=adapter, integrity=dict(ok=True),
                optimizer=dict(carried_from=opt, steps_before=max(0, 8*j-7), steps_after=8*j+1),
                counterfactual=dict(weights=self.weights),
            ))
            for f in ("adapter/adapter_config.json", "adapter/adapter_model.safetensors", "optimizer.pt"):
                blob(d / f, {})
            opt = str(d / "optimizer.pt")
            blob(d / "evaluation.json", dict(self.eval, iteration=j, adapter=adapter))
            history.append(dict(iteration=j, adapter=adapter))
        blob(self.run_dir / "manifest.json", dict(
            history=history, current_adapter=adapter, iteration=count, phase="rollout",
        ))

    def invoke(self, expected=None):
        env = dict(os.environ, WORK=str(self.work), SRC=str(self.src), CELL=str(self.cell),
                   CFG=str(self.cfg), CUDA_VISIBLE_DEVICES="")
        result = subprocess.run([sys.executable, "-B", audit.__file__, "state"],
                                text=True, env=env, capture_output=True)
        if expected is None:
            self.assertNotEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, expected + "\n")
        return result.stderr

    def mutate(self, path, change):
        old = path.read_bytes()
        try:
            val = json.loads(old)
            change(val)
            blob(path, val)
            self.invoke()
        finally:
            path.write_bytes(old)

    def test_hpc_only_descendant_can_resume_and_finish(self):
        self.assertIn(self.original, self.invoke("3 rollout"))
        self.complete(6)
        self.assertIn("Verified +41", self.invoke("6 rollout"))

    def test_wrong_ancestry_or_modified_code(self):
        self.git("checkout", "-q", "--detach", self.original)
        receipt = audit.signed(self.preflight)
        signed(self.preflight, dict(receipt, commit=self.new))
        self.invoke()
        signed(self.preflight, receipt)
        self.git("checkout", "-q", "--detach", self.new)
        for rel in ("psse_env/module.py", "research/minimal_env/module.py", "research/other.py"):
            path = self.src / rel
            blob(path, "changed")
            if rel != "research/other.py":
                self.invoke()
            self.commit()
            self.invoke()
            # Restore via another commit and require the net diff to be empty.
            if rel == "research/other.py":
                path.unlink()
            else:
                blob(path, {})
            self.commit()
            self.invoke("3 rollout")
        blob(self.src / "psse_env/untracked.py", {})
        self.invoke()

    def test_data_and_calibration_pins(self):
        for path in (self.pool, self.index, self.preflight, self.run_dir / "calibration.json"):
            self.mutate(path, lambda x: x.update(extra=True))
        # Re-sign a wrong weight and ensure the actual calibration is validated.
        path = self.run_dir / "calibration.json"
        c = audit.signed(path)
        c["weights"]["lambda_I"] = .20
        signed(path, c)
        self.invoke()

    def test_incomplete_or_wrong_results(self):
        d = self.folder(2)
        self.mutate(self.run_dir / "manifest.json", lambda m: m.update(iteration=2))
        self.mutate(d / "roots.json", lambda x: x.reverse())
        self.mutate(d / "update_report.json", lambda x: x["integrity"].update(ok=False))
        self.mutate(d / "update_report.json", lambda x: x["optimizer"].update(steps_after=16))
        self.mutate(d / "update_report.json", lambda x: x["optimizer"].update(carried_from="other"))
        self.mutate(d / "evaluation.json", lambda x: x["episodes"].pop())
        self.mutate(d / "evaluation.json", lambda x: x["episodes"][0].update(scenario_id="unknown"))
        (d / "optimizer.pt").write_bytes(b"")
        self.invoke()

    def test_partial_rollout_and_eval(self):
        d = self.folder(3)
        signed(d / "paired_context.json", dict(roots=self.roots[3]))
        self.invoke("3 rollout")
        signed(d / "paired_context.json", dict(roots=self.roots[4]))
        self.invoke()
        self.complete(4)
        path = self.run_dir / "manifest.json"
        m = audit.read(path)
        m["history"].pop()
        m.update(iteration=3, phase="evaluate", current_adapter=m["history"][-1]["adapter"])
        blob(path, m)
        self.invoke("3 evaluate")
        blob(d / "integrity_failure.json", {})
        self.invoke()


if __name__ == "__main__":
    unittest.main()
