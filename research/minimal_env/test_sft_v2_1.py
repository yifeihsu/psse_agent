"""Unit tests for fail-closed ``SFT-v2.1`` row auditing, behavioral exit gates, best-eval publication, and cell scripts."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from psse_env.minimal import scoring
from psse_env.minimal.env import CONTRACT_V2
from psse_env.research_models import GEMMA4_12B
from psse_env.sft.gates import GateError
from psse_env.sft.research_cli import ResearchTrainerSettings, _find_best_eval_checkpoint
from research.minimal_env import audit_sft_v2_1, build_sft_v2_1, evaluate

REPO_ROOT = Path(__file__).resolve().parents[2]
CELL_DIR = REPO_ROOT / "research" / "hpc" / "minimal_v2_1_sft_20261220"


def _step(tool: str | None, arguments: dict | None = None, *, ok: bool = True) -> dict:
    return {
        "action": {"tool": tool, "arguments": arguments or {}},
        "result": {"status": "ok"} if ok else {"status": "error", "error_code": "tool_error"},
    }


def _episode(scenario_id: str, cls: str, steps: list[dict], *, solved: bool = True,
             declared: str = "resolved", damage: list[dict] | None = None,
             errors: list[dict] | None = None) -> dict:
    tool_errors = sum(1 for s in steps if s["result"]["status"] != "ok")
    return {
        "scenario_id": scenario_id,
        "compound_class": cls,
        "steps": steps,
        "score": {
            "class": cls,
            "solved": solved,
            "success": bool(solved and declared == "resolved"),
            "declared": declared,
            "tool_errors": tool_errors,
            "physical": {
                "damage": damage or [],
                "damaged": len(damage or []),
                "errors": errors if errors is not None else [],
            },
        },
    }


class V1RewardSchemaIdentityTests(unittest.TestCase):
    def test_default_episode_reward_omits_zero_v2_query_fees_for_v1_byte_identity(self) -> None:
        obs = {"declared": "resolved", "physical": {"solved": True, "damaged": 0}, "solved": True, "actions": 4, "cost": {}}
        reward = scoring.episode_reward(obs)
        self.assertNotIn("phasor_query_cost", reward["weights"])
        self.assertNotIn("spectra_query_cost", reward["weights"])
        priced = scoring.episode_reward(obs, scoring.RewardWeights(spectra_query_cost=0.03))
        self.assertEqual(priced["weights"]["spectra_query_cost"], 0.03)


class BehavioralGateAuditTests(unittest.TestCase):
    def test_retry_metrics_distinguish_consecutive_failures_and_historical_verbatim_repeats(self) -> None:
        steps = [
            _step("correct_parameters", {"line": 4}, ok=False),
            _step("correct_parameters", {"line": 4}, ok=True),
            _step(None, {}, ok=False),
            _step(None, {}, ok=False),
            _step("locate_hif", {"line": 2, "phase": "a"}, ok=False),
            _step("locate_hif", {"line": 2, "phase": "a"}, ok=False),
        ]
        self.assertEqual(audit_sft_v2_1.count_immediate_refused_retries(steps), 2)
        self.assertEqual(audit_sft_v2_1.count_verbatim_repeats_after_refusal(steps), 2)

    def test_gates_fail_closed_on_missing_or_unexposed_forced_runs_and_small_panels(self) -> None:
        clean = [
            _episode("b1", "rx2_adjacent", [_step("correct_parameters", {"line": 2}), _step("finish", {"outcome": "resolved"})]),
            _episode("b2", "no_error", [_step("finish", {"outcome": "resolved"})]),
            _episode("h1", "harmonic", [_step("inspect", {"view": "spectra"}), _step("reduce_readings", {"source": "spectra"}),
                                        _step("locate_harmonic_source", {"bus": 4}), _step("finish", {"outcome": "resolved"})],
                     errors=[{"kind": "harmonic_source", "repaired": True}]),
        ]
        forced = [
            _episode("b1", "rx2_adjacent", [_step("inspect", {"view": "spectra"}), _step("correct_parameters", {"line": 2}),
                                            _step("finish", {"outcome": "resolved"})]),
            _episode("b2", "no_error", [_step("inspect", {"view": "spectra"}), _step("finish", {"outcome": "resolved"})]),
        ]
        # Default min_episodes=128 rejects a 3-episode panel unless min_episodes=3 is explicitly requested.
        self.assertFalse(audit_sft_v2_1.audit_episodes(clean, forced_spectra_records=forced)["passed"])

        report = audit_sft_v2_1.audit_episodes(clean, forced_spectra_records=forced, min_episodes=3)
        self.assertTrue(report["passed"], report)

        # Missing forced records (the G0 0/0 bug) MUST fail Gate 2.
        no_forced = audit_sft_v2_1.audit_episodes(clean, forced_spectra_records=(), min_episodes=3)
        self.assertFalse(no_forced["passed"])
        self.assertFalse(no_forced["gates"]["quiet_view_anti_hallucination"]["passed"])

        # Passing unexposed natural episodes as forced records MUST fail Gate 2.
        fake_forced = audit_sft_v2_1.audit_episodes(clean, forced_spectra_records=clean, min_episodes=3)
        self.assertFalse(fake_forced["passed"])
        self.assertFalse(fake_forced["gates"]["quiet_view_anti_hallucination"]["passed"])

        # Single no_error dummy episode MUST fail all three gates.
        dummy = [_episode("x", "no_error", [])]
        self.assertFalse(audit_sft_v2_1.audit_episodes(dummy)["passed"])

    def test_forced_opening_view_policy_inserts_breakers_then_spectra(self) -> None:
        class Inner:
            last_action_metrics = {"prompt_tokens": 42}

            def act(self, observation):
                return {"tool": "finish", "arguments": {"outcome": "resolved"}}

        wrapped = evaluate.ForcedOpeningViewPolicy(Inner(), "spectra")
        s0 = {"breaker_model": True, "history": [], "views": {}}
        self.assertEqual(wrapped.act(s0), {"tool": "inspect", "arguments": {"view": "breakers"}})
        s1 = {"breaker_model": True, "history": [_step("inspect", {"view": "breakers"})], "views": {}}
        self.assertEqual(wrapped.act(s1), {"tool": "inspect", "arguments": {"view": "spectra"}})
        s2 = {"breaker_model": True, "history": [_step("inspect", {"view": "breakers"}),
                                                 _step("inspect", {"view": "spectra"})], "views": {"spectra": {}}}
        self.assertEqual(wrapped.act(s2), {"tool": "finish", "arguments": {"outcome": "resolved"}})
        self.assertEqual(wrapped.last_action_metrics, {"prompt_tokens": 42})


class RowIntegrityAuditTests(unittest.TestCase):
    @staticmethod
    def _row(example_id: str, scenario_id: str, cls: str, demo: str, kind: str, tool: str, args: dict, *,
             user: str = "state", injected: str | None = None, recovery_mode: str | None = None,
             refusal_category: str | None = None) -> dict:
        minimal: dict = {"class": cls, "demonstration": demo, "kind": kind, "tool": tool, "sequence_solved": True}
        if injected:
            minimal["injected_error"] = {"tool": injected, "arguments": {}}
        if recovery_mode:
            minimal["recovery_mode"] = recovery_mode
        if refusal_category:
            minimal["refusal_category"] = refusal_category
        return {
            "example_id": example_id,
            "scenario_id": scenario_id,
            "physical_root_fingerprint": f"fp_{scenario_id}",
            "tools": [{"function": {"name": "inspect"}}, {"function": {"name": "correct_topology"}}],
            "metadata": {"protocol": CONTRACT_V2, "row_contract": "minimal_sft_row_v1"},
            "minimal": minimal,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": user},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": tool, "arguments": args}}]},
            ],
        }

    def test_audit_rejects_empty_files_legacy_rows_and_prompt_conflicts_and_accepts_full_coverage(self) -> None:
        spec_hdr = build_sft_v2_1.SPECTRA_HEADER + "0) =="
        phas_hdr = build_sft_v2_1.PHASORS_HEADER + "0) =="
        with tempfile.TemporaryDirectory() as folder:
            sel = Path(folder)
            # 1. Empty files MUST fail.
            (sel / "train.jsonl").touch()
            (sel / "validation.jsonl").touch()
            with self.assertRaisesRegex(ValueError, "empty split"):
                build_sft_v2_1.audit_sft_v2_1_rows(sel)

            # 2. Legacy-shaped rows (only success + balanced undo, zero quiet views) MUST fail.
            legacy_train = [
                self._row("c1:success:01", "c1", "harmonic", "success", "correction", "locate_harmonic_source",
                          {"bus": 4}, user=spec_hdr),
                self._row("c2:recovery0:02", "c2", "control_meter", "recovery", "undo", "undo", {},
                          injected="correct_measurements", recovery_mode="immediate"),
            ]
            val_rows = [self._row("v1:success:01", "v1", "hif", "success", "inspect", "inspect", {"view": "phasors"})]
            (sel / "train.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode("utf-8") for r in legacy_train))
            (sel / "validation.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode("utf-8") for r in val_rows))
            with self.assertRaisesRegex(ValueError, "insufficient quiet-spectra prompt coverage"):
                build_sft_v2_1.audit_sft_v2_1_rows(sel)

            # 3. Complete SFT-v2.1 fixture passes all invariants.
            full_train = [
                self._row("c1:success:01", "c1", "cb_harmonic", "success", "correction", "correct_topology",
                          {"breaker": "CB_1", "status": "open"}, user="p_step2"),
                self._row("c1:breakerslast0:03", "c1", "cb_harmonic", "breakers_last", "correction", "correct_topology",
                          {"breaker": "CB_1", "status": "open"}, user="p_diverged_step3"),
                self._row("c2:negview0:02", "c2", "no_error", "negative_view", "finish", "finish",
                          {"outcome": "resolved"}, user=spec_hdr),
                self._row("c3:negview0:05", "c3", "harmonic", "negative_view", "finish", "finish",
                          {"outcome": "resolved"}, user=f"{spec_hdr}\n{phas_hdr}"),
                self._row("c4:recovery0:02", "c4", "no_error", "recovery", "undo", "undo", {},
                          user=spec_hdr, injected="locate_harmonic_source", recovery_mode="immediate"),
                self._row("c5:recovery0:04", "c5", "harmonic", "recovery", "undo", "undo", {"version": 0},
                          user=f"{phas_hdr}\n{spec_hdr}", injected="locate_unbalance", recovery_mode="delayed"),
                self._row("c6:recovery0:02", "c6", "unbalance", "recovery", "undo", "undo", {},
                          user=phas_hdr, injected="locate_hif", recovery_mode="immediate"),
                self._row("c7:refusal0:02", "c7", "rx2_adjacent", "refusal", "correction", "correct_parameters",
                          {"line": 2}, refusal_category="numerical_line_fit_refusal"),
            ]
            (sel / "train.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode("utf-8") for r in full_train))
            audit = build_sft_v2_1.audit_sft_v2_1_rows(sel)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["success_vs_breakers_last_prompt_conflicts"], 0)
            self.assertEqual(audit["unique_recovery_undo_by_mode"], {"delayed": 1, "immediate": 2})

            # 4. Identical-prompt target conflict between success and breakers_last MUST fail.
            conflict = full_train + [
                self._row("c1:breakerslast0:02", "c1", "cb_harmonic", "breakers_last", "inspect", "inspect",
                          {"view": "spectra"}, user="p_step2"),
            ]
            (sel / "train.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode("utf-8") for r in conflict))
            with self.assertRaisesRegex(ValueError, "identical-prompt target conflicts"):
                build_sft_v2_1.audit_sft_v2_1_rows(sel)


class BestEvalCheckpointAndCellTests(unittest.TestCase):
    def test_publish_best_eval_checkpoint_allows_frequent_saves_and_picks_lowest_eval_loss(self) -> None:
        settings = ResearchTrainerSettings(
            model_name=GEMMA4_12B.model_id,
            revision=GEMMA4_12B.revision,
            architecture=GEMMA4_12B.architecture,
            output_dir="out",
            save_steps=8,
            eval_steps=128,
            publish_best_eval_checkpoint=True,
        )
        settings.validate()
        with self.assertRaisesRegex(GateError, "multiple of save_steps"):
            ResearchTrainerSettings(
                model_name=GEMMA4_12B.model_id,
                revision=GEMMA4_12B.revision,
                architecture=GEMMA4_12B.architecture,
                output_dir="out",
                save_steps=40,
                eval_steps=128,
                publish_best_eval_checkpoint=True,
            ).validate()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for step in (128, 256):
                ckpt = out / f"checkpoint-{step}"
                ckpt.mkdir()
                (ckpt / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
                (ckpt / "adapter_model.safetensors").write_bytes(f"w{step}".encode("utf-8"))
            found = _find_best_eval_checkpoint(out, [{"step": 128, "eval_loss": 0.035}, {"step": 256, "eval_loss": 0.14}])
            self.assertIsNotNone(found)
            self.assertEqual((found[0].name, found[1], found[2]), ("checkpoint-128", 128, 0.035))

    def test_sft_v2_1_cell_uses_isolated_work_dir_8_step_saves_v2_4864_start_and_strict_gates(self) -> None:
        scripts = ("cell.env", "stage_row_gate.sbatch", "stage_train.sbatch", "stage_eval.sbatch",
                   "submit_cell.sh", "status_cell.sh", "deploy_from_windows.sh")
        for name in scripts:
            raw = (CELL_DIR / name).read_bytes()
            self.assertNotIn(b"\r", raw, name)
            text = raw.decode("utf-8")
            if name != "deploy_from_windows.sh":
                self.assertNotIn("minimal_rl_20261128", text, name)
        env_text = (CELL_DIR / "cell.env").read_text(encoding="utf-8")
        self.assertIn("WORK=/scratch/yx3882/minimal_v2_1_sft_20261220", env_text)
        self.assertIn("SFT_GPUS=${SFT_GPUS:-2}", env_text)
        self.assertIn("SFT_PRECISION=${SFT_PRECISION:-bf16}", env_text)
        self.assertIn("SFT_SAVE_STEPS=${SFT_SAVE_STEPS:-8}", env_text)
        self.assertIn("SFT_EVAL_STEPS=${SFT_EVAL_STEPS:-128}", env_text)
        self.assertIn("SFT_KEEP_NEWEST=4", env_text)
        self.assertIn("SFT_KEEP_EVERY=$SFT_EVAL_STEPS", env_text)
        self.assertIn("export PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS=1", env_text)
        train_text = (CELL_DIR / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertIn("SAVE_STEPS=$SFT_SAVE_STEPS\n    EVAL_STEPS=$SFT_EVAL_STEPS", train_text)
        self.assertIn("SAVE_STEPS=2\n    EVAL_STEPS=4", train_text)
        self.assertIn('--save-steps "$SAVE_STEPS"', train_text)
        self.assertIn("--publish-best-eval-checkpoint", env_text)
        self.assertIn("v2_4864)", env_text)
        eval_text = (CELL_DIR / "stage_eval.sbatch").read_text(encoding="utf-8")
        self.assertIn("panel128_forced_spectra", eval_text)
        self.assertNotIn("--output \"$EVAL_DIR/sft_v2_1_gates.json\" || true", eval_text)


if __name__ == "__main__":
    unittest.main()
