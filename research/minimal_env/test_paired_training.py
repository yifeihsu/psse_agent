"""Local driver smoke. Real numerical environment, tiny CPU student, scripted generation.

Training and evaluation deliberately reuse the same two *test fixtures*. Counts here
test plumbing and cannot measure policy quality. No model download or remote job.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from psse_env.rl.integrity import IntegrityError
from psse_env.rl.prompt_digest import prompt_token_digest
from research.minimal_env import (
    adeg_configs,
    compare_adeg,
    paired_training,
    probe_adeg,
    rl_train,
    test_rl_train as fixture,
)

HERE = Path(__file__).resolve().parents[1] / "hpc/minimal_adeg_20261207"


def load(path):
    return json.loads(path.read_bytes())


def tokens(obs, action):
    # Distinct complete calls, even for tools that collide under the older two-token stub.
    raw = hashlib.sha256(json.dumps(action, sort_keys=True).encode()).digest()
    return [1 + x % 10 for x in raw[:5]] + [11]


class Greedy(fixture._Scripted):
    def __init__(self):
        super().__init__(False)
        self.order = []

    def act(self, obs):
        n = len(obs["history"])
        if not n:
            self.order = fixture.REPAIRS[fixture._key(obs)]
            action = {"tool": "inspect", "arguments": {"view": "breakers"}}
        elif len(self.order) > 1 and n <= len(self.order):
            action = self.order[n - 1]
        else:
            action = {"tool": "finish", "arguments": {"outcome": "resolved"}}
        ids, _ = fixture._tokens(fixture.view.user_text(obs))
        self.last_generation = {"prompt_token_digest": prompt_token_digest(ids)}
        return copy.deepcopy(action)

    def act_forced(self, obs, tool):
        if tool == "undo":
            return {"tool": tool, "arguments": {"version": 0}}
        for action in self.order:
            if action["tool"] == tool:
                return copy.deepcopy(action)
        return super().act_forced(obs, tool)


class ConfigurationTests(unittest.TestCase):
    def test_shipped_configs_derive_from_the_same_control_continuation(self):
        source = load(adeg_configs.TEMPLATE)
        plans = adeg_configs.configs(source, "/scratch/yx3882/minimal_adeg_20261207/out", 20261202)
        self.assertEqual(len({cfg["output_dir"] for cfg in plans.values()}), 4)
        for arm, plan in plans.items():
            self.assertEqual(load(HERE / f"{arm}.json"), plan)
            cfg = rl_train.MinimalRLConfig.load(HERE / f"{arm}.json")
            self.assertEqual(cfg.counterfactual["arm"], arm)
            self.assertEqual(cfg.fork_settings().enabled, arm != "A")
            self.assertEqual(cfg.update_settings(0).fresh_optimizer_steps, 1)
            self.assertEqual(cfg.update_settings(1).optimizer_steps, 8)
            self.assertEqual(cfg.focus_settings().failed_per_iteration, 16)
            self.assertEqual(cfg.focus_settings().solved_per_iteration, 16)
            self.assertEqual(cfg.initial_adapter, source["initial_adapter"])
            self.assertEqual(cfg.update, source["update"])
            self.assertEqual(cfg.reward, source["reward"])
        self.assertFalse(rl_train.MinimalRLConfig.load(adeg_configs.TEMPLATE).counterfactual)

    def test_no_mixed_legacy_and_new_supervision(self):
        for section, key, value in [
            ("counterfactual", "arm", "B"),
            ("counterfactual", "eta", 0),
            ("counterfactual", "kappa", float("nan")),
            ("forks", "deterrence_weight", 0.5),
            ("forks", "skip_unbeatable_cases", True),
            ("forks", "save_all_observations", False),
            ("update", "chunk_by", "trajectory"),
        ]:
            cfg = rl_train.MinimalRLConfig.load(HERE / "G.json")
            getattr(cfg, section)[key] = value
            with self.assertRaises(ValueError):
                cfg.validate()

    def test_missing_moments_cannot_silently_restart_or_skip_a_stepped_iteration(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = rl_train.MinimalRLConfig.load(HERE / "G.json")
            cfg.output_dir = folder
            d = rl_train.iteration_dir(cfg, 0)
            d.mkdir()
            (d / "update_report.json").write_text(
                json.dumps({"update": {"optimizer_steps": 1}, "optimizer": {"steps_after": 1}})
            )
            with self.assertRaises(IntegrityError):
                paired_training.verify_optimizer(cfg, 1, None, 0)
            with self.assertRaises(IntegrityError):
                paired_training.verify_optimizer(cfg, 1, d / rl_train.OPTIMIZER_FILE, 2)
            paired_training.verify_optimizer(cfg, 1, d / rl_train.OPTIMIZER_FILE, 1)

    def test_paired_output_cannot_be_reused_by_another_arm_or_legacy_driver(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = rl_train.MinimalRLConfig.load(HERE / "G.json")
            cfg.output_dir = folder
            paired_training.bind_run(cfg)
            paired_training.bind_run(cfg)
            cfg.counterfactual["arm"] = "D"
            with self.assertRaises(IntegrityError):
                paired_training.bind_run(cfg)
            cfg.counterfactual = {}
            with self.assertRaises(IntegrityError):
                paired_training.bind_run(cfg)

    def test_flat_batch_skips_without_a_synthetic_optimizer_step(self):
        # No base signal means no auxiliary-only round, even with preservation enabled.
        with tempfile.TemporaryDirectory() as folder:
            cfg = rl_train.MinimalRLConfig.load(HERE / "A.json")
            cfg.output_dir = folder
            cfg.initial_adapter = str(Path(folder) / "initial")
            Path(cfg.initial_adapter).mkdir()
            (Path(cfg.initial_adapter) / "weights.pt").write_bytes(b"unchanged")
            manifest = rl_train.load_manifest(cfg)
            with patch.object(rl_train, "score_groups", return_value=([], {})), patch.object(
                paired_training, "verify_rollout"
            ), patch.object(rl_train, "load_trainable_model", side_effect=AssertionError):
                report = rl_train.phase_update(cfg, manifest)
            self.assertIsNone(report["update"])
            self.assertEqual((Path(report["adapter_out"]) / "weights.pt").read_bytes(), b"unchanged")


@unittest.skipIf(fixture.torch is None, "requires torch")
class PairedDriverTests(unittest.TestCase):
    def test_four_arms_real_forks_updates_sharing_and_restart(self):
        fixture.setUpModule()
        with (
            tempfile.TemporaryDirectory() as folder,
            fixture._stand_ins({}),
            patch.object(rl_train, "greedy_policy_factory", lambda config, adapter: Greedy),
            patch.object(rl_train, "target_function", lambda *args: tokens),
        ):
            template = fixture._config(folder, baseline_evaluation=True, update_checkpoint_rows=3)
            template.update.update(
                optimizer_steps=2,
                fresh_optimizer_steps=1,
                beta_kl=0.0,
                clip_ratio=0.2,
                dual_clip_ratio=3.0,
                max_row_grad_norm=1.0,
            )
            configs = {
                arm: rl_train.MinimalRLConfig(**cfg)
                for arm, cfg in adeg_configs.configs(asdict(template), folder, 123).items()
            }
            results = {}
            for arm, cfg in configs.items():
                fixture._run(cfg, "baseline")
                if arm == "E":
                    fixture._run(cfg, "rollout", shard=(0, 2))
                rollout = fixture._run(cfg, "rollout")
                self.assertEqual(rollout["groups_sampled"], 1 if arm == "E" else 0)
                if arm != "A":
                    self.assertEqual(rollout["cases_forked"], 1 if arm == "E" else 0)
                dst = rl_train.iteration_dir(cfg, 0)
                if arm == "G":
                    self._interrupt_and_verify(cfg, dst)
                if arm == "E":
                    # A crash after saving the adapter, before the manifest
                    # advances, must not cause a second optimization pass.
                    with patch.object(rl_train.Manifest, "save", side_effect=fixture._Stop):
                        with self.assertRaises(fixture._Stop):
                            fixture._run(cfg, "update")
                    self.assertTrue((dst / "update_checkpoint/state.json").exists())
                result = fixture._run(cfg, "update")
                self.assertFalse((dst / "update_checkpoint").exists())
                if arm == "E":
                    self.assertEqual(result["update"]["resumed_from"]["completed_chunks"], 1)
                results[arm] = result
                self.assertTrue(result["integrity"]["ok"])
                self.assertEqual(result["update"]["optimizer_steps"], 1)
                self.assertEqual(result["rows"]["supervised_rows"], 0)
                expected = {"I": int(arm != "A"), "P": int(arm == "G")}
                self.assertEqual(result["counterfactual"]["counts"], expected)
                self.assertEqual(
                    result["update"]["auxiliary"]["root_chunks"], results["E"]["update"]["auxiliary"]["root_chunks"]
                )
                if arm != "A":
                    self.assertEqual(
                        result["counterfactual"]["correction_digest"],
                        results["E"]["counterfactual"]["correction_digest"],
                    )
                    self.assertEqual(
                        result["counterfactual"]["weights"]["lambda_I"],
                        results["E"]["counterfactual"]["weights"]["lambda_I"],
                    )
                    self.assertTrue((dst / "frozen_targets.json").exists())
                fixture._run(cfg, "evaluate")
                self.assertEqual(rl_train.status(cfg)["iteration"], 1)
            self.assertGreater(results["G"]["counterfactual"]["weights"]["lambda_P"], 0.0)
            self._check_common_probe(configs)
            for arm, cfg in configs.items():
                # No later arm may import another arm's trajectories or rescore with its adapter.
                second = fixture._run(cfg, "rollout")
                self.assertEqual(second["groups_sampled"], 2)
                result = fixture._run(cfg, "update")
                self.assertTrue(result["integrity"]["ok"])
                self.assertEqual(result["optimizer"]["steps_before"], 1)
                self.assertEqual(result["optimizer"]["steps_after"], 3)
                self.assertEqual(result["counterfactual"]["weights"], results[arm]["counterfactual"]["weights"])
                fixture._run(cfg, "evaluate")
            ref = {root["execution"]["scenario_id"]: dict(expert=False, truth=True) for root in fixture.ROOTS}
            result = compare_adeg.compare(Path(folder), ref, [123], iteration=1)
            self.assertEqual(result["observed_optimizer_steps"], [3] * 4)
            self.assertFalse(result["all_at_step_17"])
            changed = copy.deepcopy(configs["G"])
            changed.counterfactual["eta"] = 0.2
            with self.assertRaisesRegex(IntegrityError, "inputs changed"):
                fixture._run(changed, "rollout")

    def _check_common_probe(self, configs):
        cfg = configs["G"]
        student = str(rl_train.iteration_dir(configs["E"], 0) / "adapter")
        model, processor, side = rl_train.load_trainable_model(cfg, student)
        render, tokenize = rl_train.prompt_functions(cfg, student, processor)
        policy = unittest.mock.Mock()
        policy.act.return_value = "outside the archived candidate set"
        probe = probe_adeg.probe(
            cfg,
            0,
            policy,
            model,
            render_prompt=render,
            prompt_token_ids=tokenize,
            render_target=tokens,
            side_inputs=side,
        )
        for kind in ("correction", "protection"):
            self.assertEqual(probe["summary"][kind]["outside"], 1)
        self.assertTrue(all(g["old_endpoint_solved"] is None for g in probe["groups"]))

    def _interrupt_and_verify(self, cfg, dst):
        from psse_env.rl.counterfactual import CounterfactualUpdate

        # The base chunk is checkpointed before the auxiliary callback. A resumed
        # update must not generate any fresh prior scores using its student.
        with patch.object(CounterfactualUpdate, "apply", side_effect=fixture._Stop):
            with self.assertRaises(fixture._Stop):
                fixture._run(cfg, "update")
        frozen = dst / "frozen_scores.json"
        saved = frozen.read_bytes()
        frozen.unlink()
        with self.assertRaisesRegex(IntegrityError, "missing frozen scores"):
            fixture._run(cfg, "update")
        frozen.write_bytes(saved)
        stored = paired_training._read(frozen)
        stored["scores"].clear()
        paired_training._save(frozen, stored)
        with self.assertRaisesRegex(IntegrityError, "cannot rescore"):
            fixture._run(cfg, "update")
        frozen.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
