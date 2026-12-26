"""Unit tests for fail-closed ``SFT-v2.1`` row auditing, behavioral exit gates, best-eval publication, and cell scripts."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from psse_env.minimal import scoring
from psse_env.minimal.env import CONTRACT_V2
from psse_env.research_models import GEMMA4_12B
from psse_env.sft import research_cli
from psse_env.sft.compact_rows import COMPACT_ROWS_ENV, gate_cache_of
from psse_env.sft.gates import GateError
from psse_env.sft.research_cli import ResearchTrainerSettings, _find_best_eval_checkpoint
from research.minimal_env import audit_sft_v2_1, build_sft_v2_1, evaluate, train_sft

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
        self.assertIn("SFT_KEEP_EVERY=${SFT_KEEP_EVERY:-128}", env_text)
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


def _bash(script: str, *, cwd: Path = CELL_DIR) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], cwd=cwd, capture_output=True, text=True, check=False)


@unittest.skipIf(shutil.which("bash") is None, "the cell's scripts are bash")
class CellSpeedTests(unittest.TestCase):
    """What a link of a pass asks the scheduler for, and what it spends outside training (2026-12-25)."""

    def _resolved(self, settings: str, report: str) -> subprocess.CompletedProcess:
        return _bash(f'set -euo pipefail; source ./cell.env; {settings} resolve_start; resolve_training; {report}')

    def test_a_link_asks_for_four_cores_a_card_and_takes_a_two_hour_slot(self) -> None:
        report = 'printf "%s\n" "${TRAIN_SBATCH_ARGS[*]}" "${TRAIN_TIME_ARGS[*]}"'
        found = self._resolved("", report)
        self.assertEqual(found.returncode, 0, found.stderr)
        self.assertEqual(found.stdout.splitlines(),
                         ["--gres=gpu:2 --cpus-per-task=8 --mem=224G", "--time=12:00:00 --time-min=02:00:00"])
        one_card = self._resolved("SFT_GPUS=1; SFT_GRAD_ACCUM=4;", report)
        self.assertEqual(one_card.stdout.splitlines()[0], "--gres=gpu:1 --cpus-per-task=4 --mem=128G", one_card.stderr)
        chosen = self._resolved("SFT_TRAIN_CPUS=12; SFT_TRAIN_MEM_GB=96; SFT_TRAIN_TIME=06:00:00; SFT_TRAIN_TIME_MIN=;", report)
        self.assertEqual(chosen.stdout.splitlines(), ["--gres=gpu:2 --cpus-per-task=12 --mem=96G", "--time=06:00:00"])
        for refused in ("SFT_TRAIN_TIME_MIN=13:00:00;", "SFT_TRAIN_TIME=12h;", "SFT_TRAIN_TIME_MIN=4;", "SFT_TRAIN_CPUS=0;"):
            self.assertEqual(self._resolved(refused, report).returncode, 2, refused)
        header = (CELL_DIR / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --cpus-per-task=8\n", header)
        self.assertIn("#SBATCH --mem=224G\n", header)  # the first start after a change of rows still builds them in memory

    def test_a_full_pass_follows_the_cells_intervals_and_keeps_its_row_tables(self) -> None:
        report = ('printf "%s\n" "${PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS:-unset}" "${PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS:-unset}" '
                  '"${PSSE_SFT_COMPACT_ROW_CACHE:-unset}" "$SFT_KEEP_EVERY"')
        stale = "export PSSE_SFT_COMPACT_ROW_CACHE=/stale PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS=1;"  # as --export=ALL hands them on
        full = self._resolved(stale, report)
        self.assertEqual(full.returncode, 0, full.stderr)
        self.assertEqual(full.stdout.splitlines(),
                         ["1", "1", "/scratch/yx3882/minimal_v2_1_sft_20261220/out/row_gate_cache.compact", "128"])
        smoke = self._resolved(stale + " SFT_MODE=smoke; SFT_START=sft1;", report)
        self.assertEqual(smoke.stdout.splitlines(),
                         ["unset", "unset", "/scratch/yx3882/minimal_v2_1_sft_20261220/out/smoke_sft1/row_gate_cache.compact", "128"])
        off = self._resolved(stale + " SFT_COMPACT_ROWS=0; SFT_EVAL_STEPS=256;", report)
        self.assertEqual(off.stdout.splitlines(), ["1", "1", "unset", "128"])  # validating less often deletes no kept checkpoint
        # Queued links run the batch script they were submitted with: what they must take up is set by cell.env alone.
        train_text = (CELL_DIR / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertNotIn("PSSE_SFT_COMPACT_ROW_CACHE", train_text)
        self.assertNotIn("PSSE_SFT_RESUME", train_text)

    def test_the_link_that_completes_a_pass_cancels_the_waiting_links_but_the_last(self) -> None:
        stubs = ('squeue() { printf "%s\n" 101 102 103 104 "bad line"; }; scancel() { echo "scancel $*"; }; '
                 'export SLURM_JOB_ID=102 SLURM_JOB_NAME=mv21-train-base USER=tester; ')
        with tempfile.TemporaryDirectory() as folder:
            last = Path(folder) / "last_link.txt"
            call = f'set -euo pipefail; source ./cell.env; {stubs} cancel_waiting_links "{last.as_posix()}"'
            nothing_known = _bash(call)
            self.assertEqual((nothing_known.returncode, nothing_known.stdout), (0, ""), nothing_known.stderr)  # no chain recorded
            last.write_text("104\n", encoding="utf-8")
            found = _bash(call)
            self.assertEqual(found.returncode, 0, found.stderr)
            self.assertEqual(found.stdout.splitlines()[-1], "scancel 101 103")  # not itself, not the link the evaluations wait for
            only_last = _bash(call.replace("101 102 103 104", "102 104"))
            self.assertEqual((only_last.returncode, only_last.stdout), (0, ""), only_last.stderr)
            outside_slurm = _bash(call.replace("export SLURM_JOB_ID=102", "export SLURM_JOB_ID="))
            self.assertEqual((outside_slurm.returncode, outside_slurm.stdout), (0, ""), outside_slurm.stderr)
        train_text = (CELL_DIR / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertEqual(train_text.count('if [[ "$MODE" == full ]]; then cancel_waiting_links "$STAGE_DIR/last_link.txt" || true; fi'), 2)
        # The evaluations still wait for the chain's last link, which is why it is spared.
        submit = (CELL_DIR / "submit_cell.sh").read_text(encoding="utf-8")
        self.assertIn('printf \'%s\\n\' "$PASS_LAST" > "$OUT/pass_$START_NAME/last_link.txt"', submit)
        self.assertIn('submit_evals "$PASS_LAST"', submit)

    def _dry_submit(self, folder: Path, settings: str) -> tuple[subprocess.CompletedProcess, list[str]]:
        """Run a copy of submit_cell.sh whose work directory is `folder`, with sbatch, squeue and git stubbed."""
        work = folder / "work"
        cell = work / "source" / "research" / "hpc" / CELL_DIR.name
        cell.mkdir(parents=True, exist_ok=True)
        for name in ("cell.env", "submit_cell.sh", "stage_train.sbatch", "stage_row_gate.sbatch"):
            text = (CELL_DIR / name).read_text(encoding="utf-8")
            (cell / name).write_bytes(text.replace("/scratch/yx3882/minimal_v2_1_sft_20261220", work.as_posix()).encode("utf-8"))
        rows = work / "data" / "rows"
        rows.mkdir(parents=True, exist_ok=True)
        (rows / "train.jsonl").write_bytes(b"x\n" * 54566)
        (rows / "validation.jsonl").write_bytes(b"x\n" * 256)
        training = work / "out" / "pass_base" / "training"
        for step in (1152, 1216, 1280):
            (training / f"checkpoint-{step}").mkdir(parents=True, exist_ok=True)
        (work / "out" / "row_gate.json").write_text("{}", encoding="utf-8")
        calls = folder / "sbatch_calls.txt"
        calls.write_text("", encoding="utf-8")
        script = (
            f'calls="{calls.as_posix()}"; export calls USER=tester SFT_REQUIRE_SMOKE=0; '
            'sbatch() { echo "$*" >> "$calls"; echo "$(( 500 + $(grep -c . "$calls") ))"; }; '
            'squeue() { case " $* " in *" -n "*) echo "${QUEUED:-}";; esac; }; git() { echo abc1234; }; '
            f'export -f sbatch squeue git; {settings} bash "{(cell / "submit_cell.sh").as_posix()}" pass base'
        )
        done = _bash(script, cwd=folder)
        return done, calls.read_text(encoding="utf-8").splitlines()

    def test_a_resubmitted_pass_is_sized_for_what_is_left_and_waits_for_the_link_still_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            # 54,566 rows are 13,642 steps; 1,280 are done; 55 s a kept step; a link of 2 h less a quarter: 108 links and 2 spare.
            done, calls = self._dry_submit(folder, "export QUEUED=27729939 SFT_AFTER_ANY_JOB=27729939;")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("13642 optimizer steps, 1280 done", done.stderr)
            self.assertEqual(len(calls), 110, done.stderr)
            shape = "--gres=gpu:2 --cpus-per-task=8 --mem=224G --time=12:00:00 --time-min=02:00:00 --job-name=mv21-train-base"
            self.assertEqual(calls[0].split(" --export=")[0], f"--parsable --dependency=afterany:27729939 {shape}")
            for index, call in enumerate(calls[1:], start=1):
                self.assertEqual(call.split(" --export=")[0], f"--parsable --dependency=afterany:{500 + index} {shape}")
                self.assertIn("--export=ALL,SFT_MODE=full,SFT_START=base ", call)
            self.assertEqual((folder / "work" / "out" / "pass_base" / "last_link.txt").read_text(encoding="utf-8"), "610\n")
            record = (folder / "work" / "submitted_jobs.txt").read_text(encoding="utf-8")
            self.assertIn("mv21-train-base gpus=2 cpus=8 mem=224G time=12:00:00 time-min=02:00:00 links=501 ", record)
            self.assertIn(" 610 dep=afterany:27729939 source=abc1234", record)

            # A four-hour floor: 51 links and 2 spare.  Links that take only the whole 12 hours: 17 and 2 spare.
            four, calls = self._dry_submit(folder, "export SFT_TRAIN_TIME_MIN=04:00:00;")
            self.assertEqual((four.returncode, len(calls)), (0, 53), four.stderr)
            self.assertIn("--time-min=04:00:00", calls[0])
            whole, calls = self._dry_submit(folder, "export SFT_TRAIN_TIME_MIN=;")
            self.assertEqual((whole.returncode, len(calls)), (0, 19), whole.stderr)
            self.assertNotIn("--time-min", calls[0])
            self.assertNotIn("--dependency", calls[0])
            # Other jobs of the name still refuse a second chain.
            refused, calls = self._dry_submit(folder, 'export QUEUED="27729939"$\'\\n\'"27729940" SFT_AFTER_ANY_JOB=27729939;')
            self.assertEqual((refused.returncode, calls), (2, []), refused.stderr)
            self.assertIn("27729940", refused.stderr)


class RowTablesFollowTheRowGateTests(unittest.TestCase):
    """The trainer's kept row tables (psse_env/sft/compact_rows.py) with this cell's entry point installed."""

    def test_the_kept_tables_are_keyed_by_the_row_gates_key_and_cache_file(self) -> None:
        settings = types.SimpleNamespace(model_name="google/gemma-4-12B-it", revision="0" * 40, max_length=32768,
                                         allow_prompt_truncation=False, batch_size=1)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            train, validation, gate = folder / "train.jsonl", folder / "validation.jsonl", folder / "row_gate_cache.pkl"
            train.write_text('{"row": 1}\n', encoding="utf-8")
            validation.write_text('{"row": 2}\n', encoding="utf-8")

            def plan():
                return research_cli._compact_rows_plan(train_file=train, validation_file=validation, settings=settings,
                                                       smoke_steps=1, reload_canaries=1)

            # As train_sft.install() leaves the trainer, and as stage_train.sbatch and cell.env set the two variables.
            with patch.object(research_cli, "prepare_research_examples", train_sft.prepare_with_gate_cache), \
                    patch.object(research_cli, "normalize_research_rows", train_sft.keep_row_tools), \
                    patch.object(research_cli, "validate_research_splits", train_sft.validate_minimal_splits), \
                    patch.dict(os.environ, {COMPACT_ROWS_ENV: str(folder / "row_gate_cache.compact"),
                                            train_sft.GATE_CACHE_ENV: str(gate)}):
                key_of, gate_file = gate_cache_of(research_cli.prepare_research_examples)
                self.assertIs(key_of, train_sft.gate_cache_key)
                self.assertEqual(gate_file, gate)
                found = plan()
                self.assertEqual(found.root, folder / "row_gate_cache.compact")
                self.assertEqual(found.material["gate_key"], train_sft.gate_cache_key(train, validation, settings))
                self.assertIsNone(found.key())  # until the row gate has written its cache
                gate.write_bytes(b"gated rows")
                first = found.key()
                self.assertEqual(len(first), 64)
                self.assertEqual(plan().key(), first)
                # Deleting the gate's cache and gating again is a new cache file, and so new tables.
                gate.unlink()
                self.assertIsNone(found.key())
                gate.write_bytes(b"the rows, gated again")
                self.assertNotEqual(found.key(), first)
                # Other rows are another gate key.
                train.write_text('{"row": 3}\n', encoding="utf-8")
                self.assertNotEqual(plan().material["gate_key"], found.material["gate_key"])
                # Without the gate's cache file named, the tables have nothing to follow and are not kept.
                os.environ.pop(train_sft.GATE_CACHE_ENV)
                self.assertIsNone(plan())
        train_text = (CELL_DIR / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertIn("export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl", train_text)
        self.assertIn("export MINIMAL_GATE_CACHE=$STAGE_DIR/row_gate_cache.pkl", train_text)
        self.assertEqual(train_sft.GATE_CACHE_ENV, "MINIMAL_GATE_CACHE")


if __name__ == "__main__":
    unittest.main()
