"""The cell of stage C1 (the workplan of 2026-11-28), the accuracy arm added to it on 2026-12-02 and the fork run
from the control's adapter drafted on 2026-12-05: its scripts parse and name files that exist, its configs differ
from stage B's and from each other in the settings named here and nothing else, the stages drive the driver, the
training passes and the adoption of an earlier run's evaluation as intended, and the status reader reads what they
write.

Run on its own (``python -m pytest research/hpc/minimal_rl_20261128/test_cell.py``): it shares its file name with
the other cells' tests, so a run of the whole repository names it with ``--ignore``.  The configs' own settings are
also checked in ``test_cell_20261128.py``.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from research.minimal_env.rl_train import MinimalRLConfig

try:
    import torch
except Exception:  # pragma: no cover - torch is optional for the file checks
    torch = None

CELL = Path(__file__).resolve().parent
REPO = CELL.parents[2]
STAGE_B_CELL = CELL.parent / "minimal_rl_20261122"
SCRIPTS = ("cell.env", "stage_rl.sbatch", "stage_train_pass.sbatch", "submit_cell.sh", "status_cell.sh", "deploy_from_windows.sh")
#: Every run a job of this cell can be asked for, with its config and where it starts.
RUNS = {
    "control_noforks": ("rl_control_noforks.json", "sft"),
    "c1_from_sft": ("rl_stage_c1_from_sft.json", "sft"),
    "c1_from_sft_smoke": ("rl_stage_c1_from_sft_smoke.json", "sft"),
    "c1_from_stageb": ("rl_stage_c1_from_stageb.json", "stageb"),
    "c1_deterrence": ("rl_stage_c1_deterrence.json", "stageb"),
    "c1_deterrence_smoke": ("rl_stage_c1_deterrence_smoke.json", "stageb"),
    "c2_accuracy": ("rl_stage_c2_accuracy.json", "c1best"),
    "c2_accuracy_smoke": ("rl_stage_c2_accuracy_smoke.json", "c1best"),
    "c2_from_control": ("rl_stage_c2_from_control.json", "controlbest"),
    "c2_from_control_smoke": ("rl_stage_c2_from_control_smoke.json", "controlbest"),
}
#: The runs of the workplan's stage C1, which keep stage B's draw and evaluation interval; the accuracy arm and the
#: run from the control change both.
C1_RUNS = tuple(run for run in RUNS if not run.startswith("c2_"))
#: The one run whose fork rows have a floor on the taught branch's return and the beam's rows at earlier states.
FROM_CONTROL_RUNS = ("c2_from_control", "c2_from_control_smoke")
#: That floor.  At the cell's reward an episode that does not end repaired and declared resolved returns under 0.5.
RETURN_FLOOR = 0.55
#: The later arm: a config, and no job.
LATER_CONFIG = "rl_stage_c2_efficiency.json"
GPU_STAGES = ("stage_rl.sbatch", "stage_train_pass.sbatch")
WORK = "/scratch/yx3882/minimal_rl_20261128"
STAGE_B_WORK = "/scratch/yx3882/minimal_rl_20261122"
FOCUS_WORK = "/scratch/yx3882/minimal_rl_20261116"
SFT_WORK = "/scratch/yx3882/minimal_sft_20261115"
#: What another cell made: read in place.
READ_IN_PLACE = ("PASS", "PASS_ADAPTER", "DEV_PASS", "TRAIN_PASS", "STAGE_B", "STAGE_B_ITERATION", "STAGE_B_ADAPTER",
                 "TRUTH_SEQUENCES", "DEV_REFERENCE")


def _settings(path: Path) -> dict[str, str]:
    """``NAME=value`` lines of a shell settings file (no expansion)."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if match:
            found[match.group(1)] = match.group(2)
    return found


def _expanded(path: Path, name: str) -> str:
    """A setting with the earlier settings of its file put in."""
    settings = _settings(path)
    value = settings[name]
    for _ in range(8):
        value = re.sub(r"\$([A-Z_][A-Z0-9_]*)", lambda match: settings.get(match.group(1), match.group(0)), value)
    return value


def _bash_executable() -> str:
    """Prefer Git Bash on Windows so POSIX shells receive C:/... paths without WSL's System32 launcher."""
    if os.name == "nt":
        for candidate in (
            Path("C:/Program Files/Git/bin/bash.exe"),
            Path("C:/Program Files/Git/usr/bin/bash.exe"),
            Path("C:/Program Files (x86)/Git/bin/bash.exe"),
        ):
            if candidate.is_file():
                return str(candidate)
    return shutil.which("bash") or "bash"


BASH = _bash_executable()
ENVIRONMENT = CELL / "cell.env"


def _bash(script: str) -> subprocess.CompletedProcess:
    return subprocess.run([BASH, "-c", script], cwd=CELL, capture_output=True, text=True, check=False)


def _config(name: str, cell: Path = CELL) -> dict:
    return json.loads((cell / name).read_text(encoding="utf-8"))


def _differences(left: dict, right: dict, prefix: str = "") -> dict[str, tuple]:
    """Every leaf at which two configs differ, by dotted name."""
    found: dict[str, tuple] = {}
    for key in sorted(set(left) | set(right)):
        one, other = left.get(key), right.get(key)
        if isinstance(one, dict) and isinstance(other, dict):
            found.update(_differences(one, other, f"{prefix}{key}."))
        elif one != other:
            found[f"{prefix}{key}"] = (one, other)
    return found


class CellFilesTests(unittest.TestCase):
    def test_every_script_parses_and_holds_no_carriage_return(self) -> None:
        for name in SCRIPTS:
            self.assertNotIn(b"\r", (CELL / name).read_bytes(), name)
            checked = subprocess.run([BASH, "-n", name], cwd=CELL, capture_output=True, text=True, check=False)
            self.assertEqual(checked.returncode, 0, f"{name}: {checked.stderr}")
        for name in [config for config, _start in RUNS.values()] + [LATER_CONFIG]:
            self.assertNotIn(b"\r", (CELL / name).read_bytes(), name)
        attributes = (CELL / ".gitattributes").read_text(encoding="utf-8")
        for pattern in ("*.json", "*.sh", "*.sbatch", "*.env"):
            self.assertIn(f"{pattern} text eol=lf", attributes)

    def test_the_scripts_name_this_cell_and_files_that_exist(self) -> None:
        self.assertEqual(_settings(ENVIRONMENT)["WORK"], WORK)
        self.assertNotEqual(WORK, _settings(STAGE_B_CELL / "cell.env")["WORK"])
        self.assertEqual(_expanded(ENVIRONMENT, "CELL"), f"{WORK}/source/research/hpc/{CELL.name}")
        for name in ("stage_rl.sbatch", "stage_train_pass.sbatch", "submit_cell.sh"):
            text = (CELL / name).read_text(encoding="utf-8")
            self.assertIn(f"WORK={WORK}\n", text, name)
            self.assertIn(f'source "$WORK/source/research/hpc/{CELL.name}/cell.env"', text, name)
        self.assertIn(f"WORK={WORK}\n", (CELL / "status_cell.sh").read_text(encoding="utf-8"))
        # The two files every config names are in the repository, and stage B's source holds them at the same place.
        for theirs, own in (("TRUTH_SEQUENCES", "OWN_TRUTH_SEQUENCES"), ("DEV_REFERENCE", "OWN_DEV_REFERENCE")):
            relative = _expanded(ENVIRONMENT, own).replace(f"{WORK}/source/", "")
            self.assertTrue((REPO / relative).is_file(), relative)
            self.assertEqual(_expanded(ENVIRONMENT, theirs), f"{STAGE_B_WORK}/source/{relative}")
        for stage in GPU_STAGES:
            self.assertIn(f"#SBATCH --output={WORK}/logs/%x-%j.out", (CELL / stage).read_text(encoding="utf-8"))

    def test_the_other_cells_are_read_and_never_written_to(self) -> None:
        self.assertEqual(_expanded(ENVIRONMENT, "PASS_ADAPTER"), f"{SFT_WORK}/out/pass_base/training/lora")
        self.assertEqual(_expanded(ENVIRONMENT, "DEV_PASS"), f"{SFT_WORK}/out/eval_dev300_base")
        self.assertEqual(_expanded(ENVIRONMENT, "TRAIN_PASS"), f"{FOCUS_WORK}/out/train_pass")
        self.assertEqual(_expanded(ENVIRONMENT, "STAGE_B_ADAPTER"), f"{STAGE_B_WORK}/out/forks/iteration_005/adapter")
        named = re.compile(r"\$(" + "|".join(READ_IN_PLACE) + r")\b")
        for name in ("stage_rl.sbatch", "stage_train_pass.sbatch", "submit_cell.sh"):
            for line in (CELL / name).read_text(encoding="utf-8").splitlines():
                if named.search(line):
                    self.assertNotRegex(line, r"(^|\s)(rm|mv|cp|mkdir|touch|tee|>)\s", f"{name}: {line}")
        # Everything the cell writes is under its own work directory.
        for name in ("OUT", "LOGS", "TRAIN_PASS_STAGE_B", "DEV_PASS_STAGE_B", "TRAIN_PASS_C1_BEST", "DEV_PASS_C1_BEST",
                     "TRAIN_PASS_CONTROL_BEST", "DEV_PASS_CONTROL_BEST"):
            self.assertTrue(_expanded(ENVIRONMENT, name).startswith(WORK + "/"), name)
        # The adapter the accuracy arm starts from is this cell's own: the first arm's third iteration, read in place
        # and never written to by the stage that passes over the training cases with it.
        self.assertEqual(_expanded(ENVIRONMENT, "C1_BEST_ADAPTER"), f"{WORK}/out/c1_from_sft/iteration_002/adapter")
        passed = (CELL / "stage_train_pass.sbatch").read_text(encoding="utf-8")
        for line in passed.splitlines():
            if re.search(r"\$(OF_ADAPTER|OF_ITERATION)\b", line):
                self.assertNotRegex(line, r"(^|\s)(rm|mv|cp|mkdir|touch|tee|>)\s", line)
        for script in ("status_cell.sh", "deploy_from_windows.sh"):
            self.assertRegex((CELL / script).read_text(encoding="utf-8"), r"C1_BEST_ITERATION=\$(OUT|WORK/out)/c1_from_sft/iteration_002\n", script)
        # So is the adapter the run from the control starts from: the control's fifteenth iteration, its last.
        self.assertEqual(_expanded(ENVIRONMENT, "CONTROL_BEST_ADAPTER"), f"{WORK}/out/control_noforks/iteration_014/adapter")
        self.assertEqual(_expanded(ENVIRONMENT, "TRAIN_PASS_CONTROL_BEST"), f"{WORK}/out/train_pass_control_best")
        self.assertEqual(_expanded(ENVIRONMENT, "DEV_PASS_CONTROL_BEST"), f"{WORK}/out/eval_dev300_control_best")
        for script in ("status_cell.sh", "deploy_from_windows.sh"):
            self.assertRegex((CELL / script).read_text(encoding="utf-8"),
                             r"CONTROL_BEST_ITERATION=\$(OUT|WORK/out)/control_noforks/iteration_014\n", script)
        # The status reader names stage B's iteration as the environment does.
        self.assertIn(f"STAGE_B_ITERATION={_expanded(ENVIRONMENT, 'STAGE_B_ITERATION')}\n", (CELL / "status_cell.sh").read_text(encoding="utf-8"))
        self.assertIn(f"STAGE_B_ITERATION=$STAGE_B/out/forks/{Path(_expanded(ENVIRONMENT, 'STAGE_B_ITERATION')).name}\n",
                      (CELL / "deploy_from_windows.sh").read_text(encoding="utf-8"))

    def test_the_gpu_stages_take_any_large_card_and_may_be_preempted(self) -> None:
        for name in GPU_STAGES:
            text = (CELL / name).read_text(encoding="utf-8")
            self.assertIn("#SBATCH --constraint=a100|h100|h200|rtx6000", text, name)
            self.assertIn("#SBATCH --requeue", text, name)
            self.assertIn("#SBATCH --comment=preemption=yes;requeue=true", text, name)
            self.assertIn("#SBATCH --cpus-per-task=16", text, name)
            self.assertNotIn("--partition", text, name)
            # The same request as stage B's stage, line for line.
            theirs = [line for line in (STAGE_B_CELL / "stage_rl.sbatch").read_text(encoding="utf-8").splitlines()
                      if line.startswith("#SBATCH") and "--job-name" not in line and "--output" not in line]
            mine = [line for line in text.splitlines() if line.startswith("#SBATCH") and "--job-name" not in line and "--output" not in line]
            self.assertEqual(mine, theirs, name)

    def test_the_stages_drive_the_driver_the_evaluation_and_the_adoption(self) -> None:
        stage = (CELL / "stage_rl.sbatch").read_text(encoding="utf-8")
        self.assertIn('DRIVER=("$PY" -m research.minimal_env.rl_train --config "$CFG")', stage)
        self.assertIn("control_noforks) CFG=$CELL/rl_control_noforks.json; START=sft ;;", stage)
        self.assertIn("c1_from_sft|c1_from_sft_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=sft ;;", stage)
        self.assertIn("c1_from_stageb|c1_deterrence|c1_deterrence_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=stageb ;;", stage)
        self.assertIn("c2_accuracy|c2_accuracy_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=c1best; "
                      "TWO_WORKERS_FROM_MIB=$RL_TWO_WORKERS_FROM_MIB_BEAM ;;", stage)
        self.assertIn("c2_from_control|c2_from_control_smoke) CFG=$CELL/rl_stage_$RL_RUN.json; START=controlbest; "
                      "TWO_WORKERS_FROM_MIB=$RL_TWO_WORKERS_FROM_MIB_BEAM ;;", stage)
        # Every start has its own branch of the checks: none falls through to another start's folders.
        self.assertEqual([stage.count(f'[[ "$START" == {start} ]]') for start in ("sft", "stageb", "c1best")], [1, 1, 1])
        self.assertEqual(sorted({start for _config_name, start in RUNS.values()}), ["c1best", "controlbest", "sft", "stageb"])
        self.assertIn("RUN_DIR=$OUT/$RL_RUN", stage)
        for run, (config, _start) in RUNS.items():
            self.assertTrue((CELL / config).is_file(), run)
            self.assertEqual(config, "rl_control_noforks.json" if run == "control_noforks" else f"rl_stage_{run}.json")
        self.assertNotIn("c2_efficiency", stage)  # the later arm has no job
        self.assertNotIn("efficiency", (CELL / "submit_cell.sh").read_text(encoding="utf-8"))
        # One stage passes over the training cases for either adapter, each in folders of its own.
        passed = (CELL / "stage_train_pass.sbatch").read_text(encoding="utf-8")
        self.assertIn('stageb) OF_WHOM="stage B"; OF_ADAPTER=$STAGE_B_ADAPTER; OF_ITERATION=$STAGE_B_ITERATION; '
                      "OF_TRAIN_PASS=$TRAIN_PASS_STAGE_B; OF_DEV_PASS=$DEV_PASS_STAGE_B ;;", passed)
        self.assertIn('c1best) OF_WHOM="the first arm"; OF_ADAPTER=$C1_BEST_ADAPTER; OF_ITERATION=$C1_BEST_ITERATION; '
                      "OF_TRAIN_PASS=$TRAIN_PASS_C1_BEST; OF_DEV_PASS=$DEV_PASS_C1_BEST ;;", passed)
        self.assertIn('controlbest) OF_WHOM="the control"; OF_ADAPTER=$CONTROL_BEST_ADAPTER; OF_ITERATION=$CONTROL_BEST_ITERATION; '
                      "OF_TRAIN_PASS=$TRAIN_PASS_CONTROL_BEST; OF_DEV_PASS=$DEV_PASS_CONTROL_BEST ;;", passed)
        self.assertIn("PASS_OF=${PASS_OF:-stageb}\n", passed)
        self.assertIn('EVALUATE=("$PY" -m research.minimal_env.evaluate --suite "$TRAIN_SUITE" --adapter "$OF_ADAPTER" '
                      '--output-dir "$OF_TRAIN_PASS"', passed)
        self.assertIn('"$PY" -m research.minimal_env.adopt_evaluation --iteration-dir "$OF_ITERATION" --suite "$DEV_SUITE" \\\n'
                      '    --output-dir "$OF_DEV_PASS" --reference "$DEV_REFERENCE"', passed)
        for module, start, end in (("evaluate.py", "EVALUATE=(", 'echo "[train-pass:$PASS_PART] adapter'),
                                   ("adopt_evaluation.py", "research.minimal_env.adopt_evaluation", 'echo "[train-pass:close] development')):
            source = (REPO / "research" / "minimal_env" / module).read_text(encoding="utf-8")
            options = re.findall(r"(--[a-z][a-z-]+)", passed[passed.index(start):passed.index(end)])
            self.assertGreaterEqual(len(options), 4, module)
            for option in options:
                self.assertIn(f'"{option}"', source, option)


class ConfigTests(unittest.TestCase):
    """What each run changes: the control against stage B, the first arm against stage B, each later arm against the
    one before it, and the smokes against their runs."""

    def test_the_control_is_stage_b_with_the_forks_off(self) -> None:
        self.assertEqual(_differences(_config("rl_forks.json", STAGE_B_CELL), _config("rl_control_noforks.json")), {
            "forks.argument_samples": (0, None),
            "forks.enabled": (True, False),
            "forks.ignore_noop_inspect": (True, None),
            "forks.max_consecutive_refused_states": (1, None),
            "forks.min_gain": (0.1, None),
            "forks.own_tool_samples": (2, None),
            "forks.stop_on_refused_call": (True, None),
            "forks.weight": (1.0, None),
            "output_dir": (f"{STAGE_B_WORK}/out/forks", f"{WORK}/out/control_noforks"),
        })
        self.assertFalse(MinimalRLConfig.load(CELL / "rl_control_noforks.json").fork_settings().enabled)

    def test_the_first_arm_is_stage_b_with_the_workplans_settings_and_stage_bs_draw(self) -> None:
        # Stage B's seed (the user's word, 2026-11-30): the settings below are all the arm differs in.
        self.assertEqual(_differences(_config("rl_forks.json", STAGE_B_CELL), _config("rl_stage_c1_from_sft.json")), {
            "forks.own_tool_samples": (2, 0),
            "forks.skip_unbeatable_cases": (None, True),
            "forks.state_beam_size": (None, 0),
            "forks.tool_beam_size": (None, 1),
            "output_dir": (f"{STAGE_B_WORK}/out/forks", f"{WORK}/out/c1_from_sft"),
            "reward.repeat_tool_error": (None, 0.05),
            "reward.repeat_tool_error_cap": (None, 1.0),
            "rows.preservation_multiplicity": (None, "group"),
            "update.dual_clip_ratio": (None, 3.0),
            "update.kl_on_supervised": (None, True),
            "update.supervised_max_seq_logprob": (None, -0.287682),
        })
        config = MinimalRLConfig.load(CELL / "rl_stage_c1_from_sft.json")
        forks = config.fork_settings()
        self.assertEqual((forks.enabled, forks.skip_unbeatable_cases, forks.deterrence_weight), (True, True, 0.0))

    def test_the_first_arm_draws_stage_bs_cases_in_every_iteration(self) -> None:
        from research.minimal_env.rl_train import focused_draw

        stage_b = MinimalRLConfig.load(STAGE_B_CELL / "rl_forks.json")
        arm = MinimalRLConfig.load(CELL / "rl_stage_c1_from_sft.json")
        self.assertEqual((arm.seed, arm.samples_per_root), (stage_b.seed, stage_b.samples_per_root))
        # Both runs draw from one split: the supervised model's pass over the cases a truth-built sequence repairs.
        for key in ("truth_sequences", "evaluation", "failed_per_iteration", "solved_per_iteration"):
            self.assertEqual(arm.focus[key], stage_b.focus[key], key)
        self.assertEqual((arm.initial_adapter, arm.training_suite), (stage_b.initial_adapter, stage_b.training_suite))
        # The draw itself, on a split of the size that pass left (502 unrepaired, 1,591 repaired): the same cases in
        # the same order in each of the nine iterations, and other cases under the seed the arm had before.
        cases = {"failed": [{"scenario_id": f"failed_{index}"} for index in range(502)],
                 "solved": [{"scenario_id": f"solved_{index}"} for index in range(1591)]}
        before = MinimalRLConfig(**{**_config("rl_stage_c1_from_sft.json"), "seed": 20261128})
        for iteration in range(9):
            drawn = focused_draw(arm, cases, iteration)
            self.assertEqual(drawn, focused_draw(stage_b, cases, iteration), iteration)
            self.assertEqual((len(drawn[0]), len(drawn[1])), (20, 12), iteration)
            self.assertNotEqual(drawn, focused_draw(before, cases, iteration), iteration)
        # The smoke's seed follows its run's (the smoke differs from it in size alone).
        self.assertEqual(MinimalRLConfig.load(CELL / "rl_stage_c1_from_sft_smoke.json").seed, arm.seed)

    def test_the_arm_from_stage_b_changes_the_start_the_draw_the_baseline_and_the_rate(self) -> None:
        self.assertEqual(_differences(_config("rl_stage_c1_from_sft.json"), _config("rl_stage_c1_from_stageb.json")), {
            "baseline_from": (f"{SFT_WORK}/out/eval_dev300_base", f"{WORK}/out/eval_dev300_stageb"),
            "focus.evaluation": (f"{FOCUS_WORK}/out/train_pass", f"{WORK}/out/train_pass_stageb"),
            "initial_adapter": (f"{SFT_WORK}/out/pass_base/training/lora", f"{STAGE_B_WORK}/out/forks/iteration_005/adapter"),
            "kl_reference_adapter": (None, f"{SFT_WORK}/out/pass_base/training/lora"),
            "output_dir": (f"{WORK}/out/c1_from_sft", f"{WORK}/out/c1_from_stageb"),
            # The build's seed is kept here: this arm draws from the pass of stage B's adapter, another split, so
            # no seed would give it stage B's cases.
            "seed": (20261122, 20261128),
            "update.learning_rate": (2e-05, 1.5e-05),
        })

    def test_the_deterrence_arm_adds_its_rows_and_forks_every_case(self) -> None:
        self.assertEqual(_differences(_config("rl_stage_c1_from_stageb.json"), _config("rl_stage_c1_deterrence.json")), {
            "forks.deterrence_harm_margin": (None, 0.25),
            "forks.deterrence_min_own_return": (None, 0.5),
            "forks.deterrence_min_prob": (None, 0.05),
            "forks.deterrence_weight": (None, 0.5),
            "forks.skip_unbeatable_cases": (True, False),
            "output_dir": (f"{WORK}/out/c1_from_stageb", f"{WORK}/out/c1_deterrence"),
            "update.deterrence_min_prob": (None, 0.05),
        })

    def test_the_accuracy_arm_is_the_deterrence_arm_from_the_first_arms_adapter_with_a_state_beam(self) -> None:
        # Against the deterrence arm: where it starts and what it is held to, the draw, the baseline, the seed, an
        # evaluation of every iteration, and the runner-up call of every state in the forks.  Nothing else.
        self.assertEqual(_differences(_config("rl_stage_c1_deterrence.json"), _config("rl_stage_c2_accuracy.json")), {
            "baseline_from": (f"{WORK}/out/eval_dev300_stageb", f"{WORK}/out/eval_dev300_c1_best"),
            "evaluate_every": (3, 1),
            "focus.evaluation": (f"{WORK}/out/train_pass_stageb", f"{WORK}/out/train_pass_c1_best"),
            "focus.failed_per_iteration": (20, 16),
            "focus.solved_per_iteration": (12, 16),
            "forks.state_beam_size": (0, 2),
            "initial_adapter": (f"{STAGE_B_WORK}/out/forks/iteration_005/adapter", f"{WORK}/out/c1_from_sft/iteration_002/adapter"),
            # No reference is named: the arm is held to the adapter it starts from, not to the supervised model.
            "kl_reference_adapter": (f"{SFT_WORK}/out/pass_base/training/lora", None),
            "output_dir": (f"{WORK}/out/c1_deterrence", f"{WORK}/out/c2_accuracy"),
            "seed": (20261128, 20261202),
        })
        config = MinimalRLConfig.load(CELL / "rl_stage_c2_accuracy.json")
        self.assertIsNone(config.kl_reference_adapter)
        # C1's reward: no cost on an action or a solver call beyond stage B's, so a second look is not priced.
        self.assertEqual(_config("rl_stage_c2_accuracy.json")["reward"], _config("rl_stage_c1_from_sft.json")["reward"])
        forks = config.fork_settings()
        # The user's decision of 2026-11-23 stands (no fork row for a gain under 0.1); the beam is the state's, of two.
        self.assertEqual((forks.min_gain, forks.min_target_return, forks.state_beam_size, forks.tool_beam_size), (0.1, None, 2, 1))
        self.assertEqual((forks.argument_samples, forks.own_tool_samples), (0, 0))
        self.assertEqual((forks.deterrence_weight, forks.deterrence_harm_margin, forks.deterrence_min_prob), (0.5, 0.25, 0.05))
        focus = config.focus_settings()
        self.assertEqual((focus.failed_per_iteration, focus.solved_per_iteration, config.samples_per_root), (16, 16, 8))
        # Every iteration's adapter is evaluated; three iterations are 17 optimizer steps.
        self.assertEqual([config.evaluated(iteration) for iteration in range(3)], [True, True, True])
        self.assertEqual([config.update_settings(0).fresh_optimizer_steps] + [config.update_settings(n).optimizer_steps for n in (1, 2)], [1, 8, 8])

    def test_the_run_from_the_control_is_the_accuracy_arm_from_the_controls_adapter_with_a_floor_and_early_beam_rows(self) -> None:
        from psse_env.minimal.scoring import RewardWeights

        # Against the accuracy arm: where it starts (and so what it is held to, what it draws by and its baseline), a
        # floor on the return of the branch a fork row teaches, and the beam's rows at earlier states.  Nothing else:
        # the size of the draw, the rate, the KL weight, the beam, the deterrence rows, the reward and the seed are
        # the accuracy arm's.
        self.assertEqual(_differences(_config("rl_stage_c2_accuracy.json"), _config("rl_stage_c2_from_control.json")), {
            "baseline_from": (f"{WORK}/out/eval_dev300_c1_best", f"{WORK}/out/eval_dev300_control_best"),
            "focus.evaluation": (f"{WORK}/out/train_pass_c1_best", f"{WORK}/out/train_pass_control_best"),
            "forks.earlier_beam_rows": (None, True),
            "forks.min_target_return": (None, RETURN_FLOOR),
            "initial_adapter": (f"{WORK}/out/c1_from_sft/iteration_002/adapter", f"{WORK}/out/control_noforks/iteration_014/adapter"),
            "output_dir": (f"{WORK}/out/c2_accuracy", f"{WORK}/out/c2_from_control"),
        })
        config = MinimalRLConfig.load(CELL / "rl_stage_c2_from_control.json")
        # No reference is named: the run is held to the control's adapter, the one it starts from, at the accuracy
        # arm's weight and rate.
        self.assertIsNone(config.kl_reference_adapter)
        update = config.update_settings(0)
        self.assertEqual((update.beta_kl, update.learning_rate), (0.04, 1.5e-05))
        forks = config.fork_settings()
        self.assertEqual((forks.min_gain, forks.min_target_return, forks.state_beam_size, forks.tool_beam_size), (0.1, RETURN_FLOOR, 2, 1))
        self.assertTrue(forks.earlier_beam_rows)
        self.assertEqual((forks.argument_samples, forks.own_tool_samples, forks.skip_unbeatable_cases), (0, 0, False))
        self.assertEqual((forks.deterrence_weight, forks.deterrence_harm_margin, forks.deterrence_min_prob), (0.5, 0.25, 0.05))
        focus = config.focus_settings()
        self.assertEqual((focus.failed_per_iteration, focus.solved_per_iteration, config.samples_per_root), (16, 16, 8))
        # Every iteration's adapter is evaluated; three iterations are 17 optimizer steps.
        self.assertEqual([config.evaluated(iteration) for iteration in range(3)], [True, True, True])
        self.assertEqual([config.update_settings(0).fresh_optimizer_steps] + [config.update_settings(n).optimizer_steps for n in (1, 2)], [1, 8, 8])
        # What the floor means at this run's reward, which is the accuracy arm's.  The return is all the floor reads.
        # An episode that does not end repaired, undamaged and declared resolved returns under it whatever it did
        # (0.5 at most, less its costs); one that does returns above it at any length the run allows, unless refused
        # calls cost it more than the rest of the way down.
        weights = RewardWeights.from_mapping(config.reward)
        self.assertEqual(weights, RewardWeights.from_mapping(_config("rl_stage_c2_accuracy.json")["reward"]))
        self.assertLess(weights.unclaimed_success, RETURN_FLOOR)
        self.assertGreater(weights.success - weights.action_cost * config.max_actions, RETURN_FLOOR)

    def test_the_smokes_differ_from_their_runs_in_size_alone(self) -> None:
        sizes = {"baseline_from", "development_limit", "evaluate_every", "focus.failed_per_iteration", "focus.solved_per_iteration",
                 "output_dir", "samples_per_root", "update.optimizer_steps", "update_checkpoint_rows"}
        for run, drawn in (("c1_from_sft", (3, 1)), ("c1_deterrence", (2, 4))):
            found = _differences(_config(f"rl_stage_{run}.json"), _config(f"rl_stage_{run}_smoke.json"))
            self.assertEqual(set(found), sizes, run)
            self.assertEqual(found["output_dir"][1], f"{WORK}/out/{run}_smoke")
            self.assertEqual((found["development_limit"][1], found["samples_per_root"][1], found["baseline_from"][1]), (8, 2, None))
            self.assertEqual((found["focus.failed_per_iteration"][1], found["focus.solved_per_iteration"][1]), drawn, run)
            # Two iterations: one step while the optimizer is new, then four with it carried; both evaluated.
            smoke = MinimalRLConfig.load(CELL / f"rl_stage_{run}_smoke.json")
            self.assertEqual((smoke.update_settings(1).optimizer_steps, smoke.update_settings(0).fresh_optimizer_steps), (4, 1))
            self.assertEqual([smoke.evaluated(iteration) for iteration in range(2)], [True, True])
        # The deterrence smoke draws repaired cases: a deterrence row needs a greedy episode that ends well.
        self.assertGreaterEqual(_config("rl_stage_c1_deterrence_smoke.json")["focus"]["solved_per_iteration"], 2)
        # The accuracy arm evaluates every iteration itself, so its smoke differs in one setting fewer; it draws
        # unrepaired cases for the beam's fork rows and repaired ones for the deterrence rows.
        found = _differences(_config("rl_stage_c2_accuracy.json"), _config("rl_stage_c2_accuracy_smoke.json"))
        self.assertEqual(set(found), sizes - {"evaluate_every"})
        self.assertEqual(found["output_dir"][1], f"{WORK}/out/c2_accuracy_smoke")
        self.assertEqual((found["development_limit"][1], found["samples_per_root"][1], found["baseline_from"][1]), (8, 2, None))
        self.assertEqual((found["focus.failed_per_iteration"][1], found["focus.solved_per_iteration"][1]), (2, 3))
        smoke = MinimalRLConfig.load(CELL / "rl_stage_c2_accuracy_smoke.json")
        self.assertEqual((smoke.update_settings(1).optimizer_steps, smoke.update_settings(0).fresh_optimizer_steps), (4, 1))
        self.assertEqual([smoke.evaluated(iteration) for iteration in range(2)], [True, True])
        self.assertEqual(smoke.fork_settings().state_beam_size, 2)
        # The smoke of the run from the control differs from its run in the same settings, and keeps its run's floor
        # and early rows; against the accuracy arm's smoke it differs in what its run differs from that arm in (a
        # smoke takes no baseline).
        found = _differences(_config("rl_stage_c2_from_control.json"), _config("rl_stage_c2_from_control_smoke.json"))
        self.assertEqual(set(found), sizes - {"evaluate_every"})
        self.assertEqual(found["output_dir"][1], f"{WORK}/out/c2_from_control_smoke")
        self.assertEqual((found["development_limit"][1], found["samples_per_root"][1], found["baseline_from"][1]), (8, 2, None))
        self.assertEqual((found["focus.failed_per_iteration"][1], found["focus.solved_per_iteration"][1]), (2, 3))
        smoke = MinimalRLConfig.load(CELL / "rl_stage_c2_from_control_smoke.json")
        self.assertEqual((smoke.update_settings(1).optimizer_steps, smoke.update_settings(0).fresh_optimizer_steps), (4, 1))
        self.assertEqual([smoke.evaluated(iteration) for iteration in range(2)], [True, True])
        forks = smoke.fork_settings()
        self.assertEqual((forks.state_beam_size, forks.min_target_return, forks.earlier_beam_rows), (2, RETURN_FLOOR, True))
        self.assertEqual(set(_differences(_config("rl_stage_c2_accuracy_smoke.json"), _config("rl_stage_c2_from_control_smoke.json"))),
                         {"focus.evaluation", "forks.earlier_beam_rows", "forks.min_target_return", "initial_adapter", "output_dir"})

    def test_the_configs_name_the_cells_own_folders_and_the_inputs_read_in_place(self) -> None:
        settings = _settings(ENVIRONMENT)
        for run, (name, start) in RUNS.items():
            config = _config(name)
            MinimalRLConfig.load(CELL / name)
            self.assertEqual(config["output_dir"], f"{_expanded(ENVIRONMENT, 'OUT')}/{run}", name)
            self.assertEqual(config["training_suite"], _expanded(ENVIRONMENT, "TRAIN_SUITE"), name)
            self.assertEqual(config["development_suite"], _expanded(ENVIRONMENT, "DEV_SUITE"), name)
            self.assertEqual(config["reference"], _expanded(ENVIRONMENT, "DEV_REFERENCE"), name)
            self.assertEqual(config["focus"]["truth_sequences"], _expanded(ENVIRONMENT, "TRUTH_SEQUENCES"), name)
            if start == "sft":
                self.assertEqual(config["initial_adapter"], _expanded(ENVIRONMENT, "PASS_ADAPTER"), name)
                self.assertEqual(config["focus"]["evaluation"], _expanded(ENVIRONMENT, "TRAIN_PASS"), name)
                self.assertIn(config["baseline_from"], (None, _expanded(ENVIRONMENT, "DEV_PASS")), name)
                self.assertNotIn("kl_reference_adapter", config, name)  # the KL reference is the starting adapter
            elif start == "c1best":
                # The adapter of the first arm's iteration; drawn by that adapter's own pass; held to that adapter.
                self.assertEqual(config["initial_adapter"], _expanded(ENVIRONMENT, "C1_BEST_ADAPTER"), name)
                self.assertEqual(config["focus"]["evaluation"], _expanded(ENVIRONMENT, "TRAIN_PASS_C1_BEST"), name)
                self.assertIn(config["baseline_from"], (None, _expanded(ENVIRONMENT, "DEV_PASS_C1_BEST")), name)
                self.assertNotIn("kl_reference_adapter", config, name)
            elif start == "controlbest":
                # The adapter of the control's iteration; drawn by that adapter's own pass; held to that adapter.
                self.assertEqual(config["initial_adapter"], _expanded(ENVIRONMENT, "CONTROL_BEST_ADAPTER"), name)
                self.assertEqual(config["focus"]["evaluation"], _expanded(ENVIRONMENT, "TRAIN_PASS_CONTROL_BEST"), name)
                self.assertIn(config["baseline_from"], (None, _expanded(ENVIRONMENT, "DEV_PASS_CONTROL_BEST")), name)
                self.assertNotIn("kl_reference_adapter", config, name)
            else:
                self.assertEqual(start, "stageb", name)
                # The adapter of stage B's iteration; drawn by that adapter's own pass; held to the supervised model.
                self.assertEqual(config["initial_adapter"], _expanded(ENVIRONMENT, "STAGE_B_ADAPTER"), name)
                self.assertEqual(config["focus"]["evaluation"], _expanded(ENVIRONMENT, "TRAIN_PASS_STAGE_B"), name)
                self.assertIn(config["baseline_from"], (None, _expanded(ENVIRONMENT, "DEV_PASS_STAGE_B")), name)
                self.assertEqual(config["kl_reference_adapter"], _expanded(ENVIRONMENT, "PASS_ADAPTER"), name)
            self.assertEqual((config["max_actions"], config["table_versions"], config["max_input_tokens"]),
                             (int(settings["RL_MAX_ACTIONS"]), int(settings["RL_TABLE_VERSIONS"]), int(settings["RL_MAX_INPUT_TOKENS"])), name)
            self.assertEqual(config["model_choice"], settings["MODEL_CHOICE"], name)

    def test_every_run_keeps_what_was_decided_for_stage_b(self) -> None:
        for run, (name, _start) in RUNS.items():
            config = MinimalRLConfig.load(CELL / name)
            update = config.update_settings(0)
            # A new run's optimizer is new: one step in the first update, the optimizer carried after it.
            self.assertEqual((update.fresh_optimizer_steps, update.carry_optimizer, update.loss_normalization, update.chunk_by),
                             (1, True, "dapo", "group"), run)
            self.assertEqual((update.clip_ratio, update.supervised_normalization), (0.2, "groups"), run)
            forks = config.fork_settings()
            if forks.enabled:
                # The user's decision of 2026-11-23: no fork row for a gain under 0.1.
                self.assertGreaterEqual(forks.min_gain, 0.1, run)
                # No sampled call is forced; the accuracy arm and the run from the control decode a beam, the state's.
                self.assertEqual((forks.argument_samples, forks.own_tool_samples, forks.tool_beam_size), (0, 0, 1), run)
                self.assertEqual(forks.state_beam_size, 0 if run in C1_RUNS else 2, run)
                # The run from the control alone has a floor on the taught branch's return and the beam's rows at
                # earlier states: every run before it reads its fork rows as it ran.
                self.assertEqual((forks.min_target_return, forks.earlier_beam_rows),
                                 (RETURN_FLOOR, True) if run in FROM_CONTROL_RUNS else (None, False), run)
            self.assertEqual(config.focus_settings().demonstration_weight, 0.0, run)  # no truth-built example is trained on
            if run in C1_RUNS and not run.endswith("_smoke"):
                focus = config.focus_settings()
                self.assertEqual((focus.failed_per_iteration, focus.solved_per_iteration, config.samples_per_root), (20, 12, 8), run)
                self.assertEqual([config.evaluated(iteration) for iteration in range(9)], [False, False, True] * 3, run)
        # The later arm lowers that gain; it has a config and no job, and waits for the user's word.
        self.assertLess(MinimalRLConfig.load(CELL / LATER_CONFIG).fork_settings().min_gain, 0.1)


class SubmitAndDeployTests(unittest.TestCase):
    def test_the_submit_script_names_every_job_and_what_it_runs(self) -> None:
        submit = (CELL / "submit_cell.sh").read_text(encoding="utf-8")
        self.assertIn('id=$(sbatch --parsable --time=04:00:00 --job-name="mrc-$name" --export="ALL,RL_RUN=$name,RL_TARGET=2" "$CELL/stage_rl.sbatch")', submit)
        self.assertIn('ids=$(chain "mrc-$name" "$links" "ALL,RL_RUN=$name,RL_TARGET=$target")', submit)
        self.assertIn("smoke c1_from_sft_smoke sft\n", submit)
        self.assertIn("smoke c1_deterrence_smoke stageb-smoke\n", submit)
        for run, start, hours in (("control_noforks", "sft", "CONTROL_HOURS"), ("c1_from_sft", "sft", "C1_HOURS"),
                                  ("c1_from_stageb", "stageb", "C1_HOURS"), ("c1_deterrence", "stageb", "C1_HOURS")):
            self.assertIn(f'run {run} {start} "${{2:?how many iterations the run should reach in all}}" "${{3:-}}" "${hours}"', submit)
            self.assertEqual(RUNS[run][1], start, run)
        self.assertIn('--job-name=mrc-train-pass --export="ALL,PASS_PART=$part/$parts" "$CELL/stage_train_pass.sbatch"', submit)
        self.assertIn('--dependency="afterany:$after" --job-name=mrc-train-pass-close --export=ALL,PASS_PART=close "$CELL/stage_train_pass.sbatch"', submit)
        self.assertIn("afterany:$previous", submit)
        self.assertNotIn("--partition", submit)
        self.assertNotIn("--constraint", submit)  # the stages name the cards; nothing is pinned at submission
        for command in ("  c1-smoke)", "  deterrence-smoke)", "  control)", "  c1-sft)", "  c1-stageb)", "  c1-deterrence)", "  train-pass)",
                        "  train-pass-c1)", "  accuracy-smoke)", "  c2-accuracy)", "  train-pass-control)", "  from-control-smoke)",
                        "  c2-from-control)"):
            self.assertIn(command, submit)
        # Both lists of the commands name every one: the list a missing command is answered with and the list an
        # unknown command is.
        commands = sorted(label.strip()[:-1] for label in re.findall(r"(?m)^  [a-z0-9-]+\)", submit))
        self.assertEqual(len(commands), 13)
        lists = [line for line in submit.splitlines() if line.startswith("COMMAND=${1:?") or line.startswith('  *) echo "unknown command')]
        self.assertEqual(len(lists), 2)
        for line in lists:
            first, last = ("?", "}") if line.startswith("COMMAND") else ("(", ")")
            named = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", line[line.index(first) + 1:line.rindex(last)])
            self.assertEqual(sorted(set(named) - {"or"}), commands, line)
        # The accuracy arm: its smoke, its chain, and its training pass, which names the adapter it is of.
        self.assertIn("smoke c2_accuracy_smoke c1best-smoke\n", submit)
        self.assertIn('run c2_accuracy c1best "${2:?how many iterations the run should reach in all}" "${3:-}" "$ACCURACY_HOURS"', submit)
        self.assertEqual(RUNS["c2_accuracy"][1], "c1best")
        self.assertIn('--job-name=mrc-train-pass-c1best --export="ALL,PASS_OF=c1best,PASS_PART=$part/$parts" "$CELL/stage_train_pass.sbatch"', submit)
        self.assertIn('--dependency="afterany:$after" --job-name=mrc-train-pass-c1best-close --export=ALL,PASS_OF=c1best,PASS_PART=close '
                      '"$CELL/stage_train_pass.sbatch"', submit)
        accuracy_pass = submit[submit.index("  train-pass-c1)"):submit.index("  accuracy-smoke)")]
        self.assertIn("c1_best_ready", accuracy_pass)
        self.assertIn('{ echo "the training pass is done already', accuracy_pass)
        for needle in ("c1_best_ready", '"$TRAIN_PASS_C1_BEST/evaluation.json"', '"$DEV_PASS_C1_BEST/evaluation.json"'):
            self.assertIn(needle, submit[submit.index("inputs_ready() {"):submit.index("# Stage B's iteration")], needle)
        # The run from the control: the same three, of the control's adapter, at the accuracy arm's hours.
        self.assertIn("smoke c2_from_control_smoke controlbest-smoke\n", submit)
        self.assertIn('run c2_from_control controlbest "${2:?how many iterations the run should reach in all}" "${3:-}" "$ACCURACY_HOURS"', submit)
        self.assertEqual(RUNS["c2_from_control"][1], "controlbest")
        self.assertIn('--job-name=mrc-train-pass-controlbest --export="ALL,PASS_OF=controlbest,PASS_PART=$part/$parts" "$CELL/stage_train_pass.sbatch"',
                      submit)
        self.assertIn('--dependency="afterany:$after" --job-name=mrc-train-pass-controlbest-close --export=ALL,PASS_OF=controlbest,PASS_PART=close '
                      '"$CELL/stage_train_pass.sbatch"', submit)
        control_pass = submit[submit.index("  train-pass-control)"):submit.index("  from-control-smoke)")]
        self.assertIn("control_best_ready", control_pass)
        self.assertIn('{ echo "the training pass is done already', control_pass)
        for needle in ("control_best_ready", '"$TRAIN_PASS_CONTROL_BEST/evaluation.json"', '"$DEV_PASS_CONTROL_BEST/evaluation.json"'):
            self.assertIn(needle, submit[submit.index("inputs_ready() {"):submit.index("# Stage B's iteration")], needle)
        # Every job waits for what it reads in place, by where its run starts.
        for function in ("run() {", "smoke() {"):
            body = submit[submit.index(function):]
            self.assertIn("inputs_ready", body[:body.index("\n}\n")], function)
        ready = submit[submit.index("inputs_ready() {"):submit.index("# Stage B's iteration")]
        for needle in ('"$PASS/training.done"', "source_files_agree", '"$TRAIN_PASS/evaluation.json"', '"$DEV_PASS/evaluation.json"',
                       "stage_b_ready", '"$TRAIN_PASS_STAGE_B/evaluation.json"', '"$DEV_PASS_STAGE_B/evaluation.json"'):
            self.assertIn(needle, ready, needle)
        # The training pass is submitted once, and reads stage B's adapter and its evaluation.
        passed = submit[submit.index("  train-pass)"):submit.index("  train-pass-c1)")]
        self.assertIn("stage_b_ready", passed)
        self.assertIn('{ echo "the training pass is done already', passed)

    def test_the_link_counts_cover_the_estimated_hours_an_iteration(self) -> None:
        submit = (CELL / "submit_cell.sh").read_text(encoding="utf-8")
        function = next(line for line in submit.splitlines() if line.startswith("run_links() {"))
        self.assertIn("CONTROL_HOURS=8\n", submit)
        self.assertIn("C1_HOURS=10\n", submit)
        self.assertIn("ACCURACY_HOURS=12\n", submit)
        found = _bash(f"{function}; for n in 1 3 9; do run_links $n 8; done; for n in 1 3 9; do run_links $n 10; done; run_links 3 12")
        self.assertEqual(found.returncode, 0, found.stderr)
        self.assertEqual(found.stdout.split(), ["2", "4", "8", "2", "4", "10", "5"])  # 11 h of each link, one spare

    def test_the_deploy_script_submits_nothing_and_names_committed_files(self) -> None:
        deploy = (CELL / "deploy_from_windows.sh").read_text(encoding="utf-8")
        self.assertNotIn("sbatch ", deploy.replace("stage_rl.sbatch", "").replace("stage_train_pass.sbatch", ""))
        listed = deploy[deploy.index("for path in"):deploy.index("; do", deploy.index("for path in"))]
        paths = re.findall(r'"\$CELL_REL/([^"]+)"', listed) + re.findall(r"\s((?:research|psse_env)/[A-Za-z0-9_./]+)", listed)
        self.assertGreaterEqual(len(paths), 18)
        for path in paths:
            target = CELL / path if not path.startswith(("research/", "psse_env/")) else REPO / path
            self.assertTrue(target.is_file(), path)
        for name in sorted({config for config, _start in RUNS.values()}):
            self.assertIn(f'"$CELL_REL/{name}"', deploy)
        self.assertNotIn(LATER_CONFIG, deploy)
        # A command substitution meant for torch inside an ssh command string is expanded on the WSL side.
        for line in deploy.splitlines():
            if "wsl -- ssh" in line:
                self.assertNotIn("\\$(", line, line)
                self.assertNotIn("$USER", line, line)
        # What the deploy asks of the code is there.
        for needle, path in (("kl_reference_adapter", "research/minimal_env/rl_train.py"), ("def deterrence_rows", "research/minimal_env/rl_train.py"),
                             ("skip_unbeatable_cases", "psse_env/minimal/forks.py"), ("def harmful_branches", "psse_env/minimal/forks.py"),
                             ("dual_clip_ratio", "psse_env/rl/update.py"), ("supervised_max_seq_logprob", "psse_env/rl/update.py"),
                             ("kl_on_supervised", "psse_env/rl/update.py"), ("preservation_multiplicity", "psse_env/rl/rows.py"),
                             ("repeat_tool_error", "psse_env/minimal/scoring.py"), ('"--iteration-dir"', "research/minimal_env/adopt_evaluation.py"),
                             ("state_beam_size", "psse_env/minimal/forks.py"), ("def act_candidates", "psse_env/minimal/policy.py"),
                             ("def generate_candidates", "psse_env/dagger/research_policy_factory.py"),
                             ("PASS_OF", f"research/hpc/{CELL.name}/stage_train_pass.sbatch"),
                             # What the run from the control asks beyond the accuracy arm: the floor and the beam's rows
                             # at earlier states where the rows are picked, the row option where the stored forks are
                             # read again at the update, and the pass of the control's adapter.
                             ("min_target_return", "psse_env/minimal/forks.py"), ("earlier_beam_rows", "psse_env/minimal/forks.py"),
                             ("earlier_beam_rows=settings.earlier_beam_rows", "research/minimal_env/rl_train.py"),
                             ("controlbest", f"research/hpc/{CELL.name}/stage_train_pass.sbatch")):
            self.assertIn(needle, (REPO / path).read_text(encoding="utf-8"), needle)
            self.assertIn(needle, deploy, needle)
        self.assertIn("the source is not moved under them", deploy)  # not under a queued or running job of the cell
        self.assertIn('read -r queued beside <<<"$(jobs_of_the_cell "$listed" "${DEPLOY_BESIDE:-}")"', deploy)
        self.assertIn('[[ "$queued" == 0 ]] || { echo "$queued job(s) of this cell are queued or running on torch', deploy)
        # A queue that could not be read is not an empty queue: the list must end with the marker the same call prints.
        self.assertIn('-o %j && echo squeue_answered" || true)', deploy)
        self.assertIn('[[ "$listed" == *squeue_answered* ]] || { echo "squeue gave no answer on torch', deploy)
        self.assertLess(deploy.index("squeue gave no answer"), deploy.index("mkdir -p $WORK/logs"))  # before anything is written there
        # The source is cloned from stage B's and nothing of stage B is written.
        self.assertIn("SOURCE_CELL=${SOURCE_CELL:-/scratch/yx3882/minimal_rl_20261122}", deploy)
        for line in deploy.splitlines():
            if "$STAGE_B" in line or "$SOURCE_CELL" in line:
                self.assertNotRegex(line, r"(^|\s|;)(rm|mv|cp|mkdir|touch|tee)\s+[^;]*\$(STAGE_B|SOURCE_CELL)", line)

    def test_the_deploy_moves_the_source_beside_named_runs_only(self) -> None:
        deploy = (CELL / "deploy_from_windows.sh").read_text(encoding="utf-8")

        def function(name: str) -> str:
            start = deploy.index(f"\n{name}() {{\n") + 1
            return deploy[start:deploy.index("\n}\n", start) + 3]

        # Jobs of the cell by run: those of the named runs may stay, any other stops the deploy.  A name is a whole
        # run's name, and a job of another cell or user is not counted.
        counts = function("jobs_of_the_cell")
        listed = r"mrc-c1_from_sft\nmrc-c1_from_sft\nmrp-forks\nmrc-control_noforks\nmrc-train-pass-c1best\nsqueue_answered"
        for named, expected in (("", "4 0"), ("c1_from_sft", "2 2"), ("c1_from_sft control_noforks", "1 3"), ("c1_from", "4 0"),
                                ("from_sft", "4 0")):
            found = _bash(f"{counts}\njobs_of_the_cell \"$(printf '{listed}')\" \"{named}\"")
            self.assertEqual((found.returncode, found.stdout.strip()), (0, expected), (named, found.stderr))
        found = _bash(f"{counts}\njobs_of_the_cell \"$(printf 'squeue_answered')\" \"c1_from_sft\"")
        self.assertEqual((found.returncode, found.stdout.strip()), (0, "0 0"), found.stderr)
        # What a queued job reads of a change: the settings, its own config, the two compared files and the code;
        # not the stage scripts (the scheduler keeps a job's copy), the other scripts, the tests, another run's
        # config or the notes.
        reads = function("changes_a_job_reads")
        cell = f"research/hpc/{CELL.name}"
        changed = [f"{cell}/README.md", f"{cell}/cell.env", f"{cell}/deploy_from_windows.sh", f"{cell}/rl_stage_c2_accuracy.json",
                   f"{cell}/rl_stage_c1_from_sft.json", f"{cell}/rl_control_noforks.json", f"{cell}/stage_rl.sbatch",
                   f"{cell}/stage_train_pass.sbatch", f"{cell}/status_cell.sh", f"{cell}/submit_cell.sh", f"{cell}/test_cell.py",
                   "research/minimal_env/rl_train.py", "research/minimal_env/test_rl_train.py", "psse_env/minimal/forks.py",
                   "psse_env/minimal/templates/system.txt", "psse_env/rl/test_update.py", "tools/audit.py", "test_top.py",
                   "docs/note.md", "research/hpc/minimal_sft_20261115/dev300_reference.json",
                   "research/hpc/minimal_rl_20261116/train_truth_sequences.json"]
        code = [f"{cell}/cell.env", "research/minimal_env/rl_train.py", "psse_env/minimal/forks.py", "psse_env/minimal/templates/system.txt",
                "tools/audit.py", "research/hpc/minimal_sft_20261115/dev300_reference.json",
                "research/hpc/minimal_rl_20261116/train_truth_sequences.json"]
        for runs, configs in (("c1_from_sft", [f"{cell}/rl_stage_c1_from_sft.json"]), ("control_noforks", [f"{cell}/rl_control_noforks.json"]),
                              ("c1_from_sft control_noforks", [f"{cell}/rl_stage_c1_from_sft.json", f"{cell}/rl_control_noforks.json"])):
            found = _bash(f"CELL_REL={cell}\n{reads}\nchanges_a_job_reads \"$(printf '%s\\n' {' '.join(changed)})\" \"{runs}\"")
            self.assertEqual(found.returncode, 0, found.stderr)
            self.assertEqual(sorted(found.stdout.split()), sorted(code + configs), runs)
        found = _bash(f"CELL_REL={cell}\n{reads}\nchanges_a_job_reads \"\" \"c1_from_sft\"")
        self.assertEqual((found.returncode, found.stdout), (0, ""), found.stderr)
        # Each such file must be named as read before anything is uploaded or moved, and the queue check is unchanged
        # when no run is named.
        check = deploy[deploy.index("if (( beside > 0 )); then"):deploy.index('if [[ "$REMOTE_HEAD" == "$COMMIT" ]]; then')]
        self.assertIn('changed=$(git diff --name-only "$REMOTE_HEAD" "$COMMIT")', check)
        self.assertIn('if [[ " ${DEPLOY_BESIDE_READ:-} " == *" $path "* ]]; then', check)
        self.assertIn('done <<<"$(changes_a_job_reads "$changed" "$DEPLOY_BESIDE")"', check)
        self.assertIn('(( unread == 0 )) || { echo "$unread file(s) a job of $DEPLOY_BESIDE reads differ', check)
        self.assertIn("exit 2; }", check[check.index("(( unread == 0 ))"):])
        self.assertLess(deploy.index("(( unread == 0 ))"), deploy.index("git bundle create"))
        self.assertLess(deploy.index("(( unread == 0 ))"), deploy.index("checkout -q --detach FETCH_HEAD"))


#: A stand-in for the driver, for the stage's control flow alone: it keeps a manifest, records every call and
#: moves the manifest on when a phase is closed (the call without a shard), as the driver does.
STUB_DRIVER = r'''
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
config = json.loads(Path(args[args.index("--config") + 1]).read_text())
run = Path(config["output_dir"])
run.mkdir(parents=True, exist_ok=True)
path = run / "manifest.json"
manifest = json.loads(path.read_text()) if path.is_file() else {"iteration": 0, "phase": "baseline"}
if "--status" in args:
    print(json.dumps(manifest))
    sys.exit(0)
with open(run / "calls.txt", "a") as stream:
    if "--check" in args:
        stream.write("check\n")
        sys.exit(0)
    phase = args[args.index("--phase") + 1]
    shard = args[args.index("--shard") + 1] if "--shard" in args else "close"
    stream.write(f"{manifest['iteration']} {phase} {shard} threads={os.environ.get('OMP_NUM_THREADS')}\n")
if phase != manifest["phase"]:
    sys.exit(f"the run is at {manifest['phase']}, not {phase}")
if shard != "close":
    sys.exit(0)
if phase == "update" and os.environ.get("STUB_FAIL_UPDATE"):
    folder = run / f"iteration_{manifest['iteration']:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "integrity_failure.json").write_text(json.dumps({"failures": ["a stop condition"]}))
    sys.exit(1)
order = ["baseline", "rollout", "update", "evaluate"]
manifest = ({"iteration": manifest["iteration"] + 1, "phase": "rollout"} if phase == "evaluate"
            else {**manifest, "phase": order[order.index(phase) + 1]})
path.write_text(json.dumps(manifest))
'''


#: A stand-in for the evaluation, for the training pass's control flow: it records every call and, on the call
#: without a shard, writes the summary.
STUB_EVALUATE = r'''
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
out = Path(args[args.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
shard = args[args.index("--shard") + 1] if "--shard" in args else "close"
named = {name: args[args.index(name) + 1] for name in ("--suite", "--adapter", "--cases", "--model-choice", "--max-actions",
                                                       "--table-versions", "--reference") if name in args}
with open(out / "calls.txt", "a") as stream:
    stream.write(json.dumps({"shard": shard, "threads": os.environ.get("OMP_NUM_THREADS"), **named}) + "\n")
if os.environ.get("STUB_FAIL_SHARD") == shard:
    sys.exit(1)
if shard == "close":
    (out / "evaluation.json").write_text(json.dumps({"adapter": named.get("--adapter")}))
'''


#: A stand-in for the adoption of stage B's evaluation: it records its call and writes the evaluation.
STUB_ADOPT = r'''
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
named = {name: args[args.index(name) + 1] for name in ("--iteration-dir", "--suite", "--output-dir", "--reference")}
out = Path(named["--output-dir"])
out.mkdir(parents=True, exist_ok=True)
with open(out / "calls.txt", "a") as stream:
    stream.write(json.dumps(named) + "\n")
if os.environ.get("STUB_FAIL_ADOPT"):
    sys.exit("the copied episodes do not summarize to the totals")
(out / "evaluation.json").write_text(json.dumps({"adopted_from": {"iteration_dir": named["--iteration-dir"]}}))
'''


class _CellCopy:
    """A copy of the cell under a temporary work directory, with stubs in the code's place."""

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        base = Path(self.folder.name)
        self.work = base / "work"
        self.passed, self.dev_pass, self.train_pass, self.stage_b = base / "pass_base", base / "eval_dev", base / "train_pass", base / "stage_b"
        self.iteration = self.stage_b / "out" / "forks" / "iteration_005"
        self.train_pass_stage_b, self.dev_pass_stage_b = self.work / "out" / "train_pass_stageb", self.work / "out" / "eval_dev300_stageb"
        # The first arm's iteration the accuracy arm starts from, and what its training pass makes: under the work directory.
        self.c1_best = self.work / "out" / "c1_from_sft" / "iteration_002"
        self.train_pass_c1_best, self.dev_pass_c1_best = self.work / "out" / "train_pass_c1_best", self.work / "out" / "eval_dev300_c1_best"
        # The control's iteration the run from the control starts from, and what its training pass makes: the same.
        self.control_best = self.work / "out" / "control_noforks" / "iteration_014"
        self.train_pass_control_best = self.work / "out" / "train_pass_control_best"
        self.dev_pass_control_best = self.work / "out" / "eval_dev300_control_best"
        cell = self.work / "source" / "research" / "hpc" / CELL.name
        cell.mkdir(parents=True)
        stub = self.work / "source" / "research" / "minimal_env"
        stub.mkdir(parents=True)
        for package in (stub.parent, stub):
            (package / "__init__.py").write_text("", encoding="utf-8")
        (stub / "rl_train.py").write_text(STUB_DRIVER, encoding="utf-8")
        (stub / "evaluate.py").write_text(STUB_EVALUATE, encoding="utf-8")
        (stub / "adopt_evaluation.py").write_text(STUB_ADOPT, encoding="utf-8")
        environment = ENVIRONMENT.read_text(encoding="utf-8")
        for old, new in ((f"WORK={WORK}", f"WORK={self.work.as_posix()}"),
                         (f"PASS={SFT_WORK}/out/pass_base", f"PASS={self.passed.as_posix()}"),
                         (f"DEV_PASS={SFT_WORK}/out/eval_dev300_base", f"DEV_PASS={self.dev_pass.as_posix()}"),
                         (f"TRAIN_PASS={FOCUS_WORK}/out/train_pass", f"TRAIN_PASS={self.train_pass.as_posix()}"),
                         (f"STAGE_B={STAGE_B_WORK}", f"STAGE_B={self.stage_b.as_posix()}"),
                         (f"PY={_settings(ENVIRONMENT)['PY']}", f"PY={Path(sys.executable).as_posix()}")):
            self.assertEqual(environment.count(old + "\n"), 1, old)
            environment = environment.replace(old + "\n", new + "\n")
        (cell / "cell.env").write_text(environment, encoding="utf-8", newline="\n")
        for name in GPU_STAGES:
            text = (CELL / name).read_text(encoding="utf-8")
            self.assertEqual(text.count(f"WORK={WORK}\n"), 1, name)
            (cell / name).write_text(text.replace(f"WORK={WORK}\n", f"WORK={self.work.as_posix()}\n"), encoding="utf-8", newline="\n")
        # The two files the configs name, in this cell's source and in stage B's.
        self.named_files = []
        for source in (self.work / "source", self.stage_b / "source"):
            for relative, content in (("research/hpc/minimal_rl_20261116/train_truth_sequences.json", "{}"),
                                      ("research/hpc/minimal_sft_20261115/dev300_reference.json", '{"case": {}}')):
                (source / relative).parent.mkdir(parents=True, exist_ok=True)
                (source / relative).write_text(content, encoding="utf-8")
                self.named_files.append(source / relative)
        for run, (name, _start) in RUNS.items():
            (cell / name).write_text(json.dumps({"output_dir": (self.work / "out" / run).as_posix()}), encoding="utf-8")
        self.cell = cell
        # No card here: a stand-in that ends at once, so the stage's sampler leaves no process behind.
        self.bin = base / "bin"
        self.bin.mkdir()
        (self.bin / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8", newline="\n")

    def _stage(self, name: str, **environment: str) -> subprocess.CompletedProcess:
        assignments = " ".join(f'{key}="{value}"' for key, value in environment.items())
        script = (f'chmod +x "{self.bin.as_posix()}/nvidia-smi"; PATH="$(cd "{self.bin.as_posix()}" && pwd):$PATH" {assignments} '
                  f'"{BASH}" "{(self.cell / name).as_posix()}"')
        return subprocess.run([BASH, "-c", script], capture_output=True, text=True, check=False)

    def _inputs(self, *, adapter: bool = True, train_pass: bool = True, stage_b_adapter: bool = True, stage_b_evaluation: bool = True,
                train_pass_stage_b: bool = False, dev_pass_stage_b: bool = False, c1_best_adapter: bool = False,
                c1_best_evaluation: bool = False, train_pass_c1_best: bool = False, dev_pass_c1_best: bool = False,
                control_best_adapter: bool = False, control_best_evaluation: bool = False, train_pass_control_best: bool = False,
                dev_pass_control_best: bool = False) -> None:
        """What other cells made (all of it unless a flag says otherwise), what this cell's training passes make, the
        first arm's iteration, which is there once that run has evaluated its third adapter, and the control's, which
        is there once that run has evaluated its fifteenth."""
        (self.passed / "training" / "lora").mkdir(parents=True, exist_ok=True)
        (self.passed / "training.done").write_text("{}", encoding="utf-8")
        (self.iteration / "adapter").mkdir(parents=True, exist_ok=True)
        for wanted, path, content in (
                (adapter, self.passed / "training" / "lora" / "adapter_model.safetensors", "weights"),
                (train_pass, self.train_pass / "evaluation.json", "{}"),
                (True, self.dev_pass / "evaluation.json", "{}"),
                (stage_b_adapter, self.iteration / "adapter" / "adapter_model.safetensors", "weights"),
                (stage_b_evaluation, self.iteration / "evaluation.json", "{}"),
                (train_pass_stage_b, self.train_pass_stage_b / "evaluation.json", "{}"),
                (dev_pass_stage_b, self.dev_pass_stage_b / "evaluation.json", "{}"),
                (c1_best_adapter, self.c1_best / "adapter" / "adapter_model.safetensors", "weights"),
                (c1_best_evaluation, self.c1_best / "evaluation.json", "{}"),
                (train_pass_c1_best, self.train_pass_c1_best / "evaluation.json", "{}"),
                (dev_pass_c1_best, self.dev_pass_c1_best / "evaluation.json", "{}"),
                (control_best_adapter, self.control_best / "adapter" / "adapter_model.safetensors", "weights"),
                (control_best_evaluation, self.control_best / "evaluation.json", "{}"),
                (train_pass_control_best, self.train_pass_control_best / "evaluation.json", "{}"),
                (dev_pass_control_best, self.dev_pass_control_best / "evaluation.json", "{}")):
            if wanted:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            elif path.is_file():
                path.unlink()

    def _calls(self, run: str) -> list[str]:
        return (self.work / "out" / run / "calls.txt").read_text(encoding="utf-8").split("\n")[:-1]

    def _json_calls(self, folder: Path) -> list[dict]:
        return [json.loads(line) for line in (folder / "calls.txt").read_text(encoding="utf-8").splitlines()]


#: Stand-ins for Slurm, for the submit script's control flow: sbatch records its arguments and prints a job id;
#: squeue lists one job under the name STUB_QUEUED names.
STUB_SBATCH = r'''#!/usr/bin/env bash
count=$(wc -l < "$STUB_LOG" 2>/dev/null || echo 0)
echo "$*" >> "$STUB_LOG"
echo "$(( 1000 + count ))"
'''
STUB_SQUEUE = r'''#!/usr/bin/env bash
name=
while (( $# )); do [[ "$1" == -n ]] && name=$2; shift; done
[[ -n "$name" && "$name" == "${STUB_QUEUED:-}" ]] && echo 55
exit 0
'''


class SubmitFlowTests(_CellCopy, unittest.TestCase):
    """The submit script on the copy, with stand-ins for sbatch and squeue: what each command submits, and what it
    refuses until the folders it reads are there."""

    def setUp(self) -> None:
        super().setUp()
        text = (CELL / "submit_cell.sh").read_text(encoding="utf-8")
        self.assertEqual(text.count(f"WORK={WORK}\n"), 1)
        (self.cell / "submit_cell.sh").write_text(text.replace(f"WORK={WORK}\n", f"WORK={self.work.as_posix()}\n"), encoding="utf-8", newline="\n")
        for name, script in (("sbatch", STUB_SBATCH), ("squeue", STUB_SQUEUE),
                             ("python3", f'#!/usr/bin/env bash\nexec "{Path(sys.executable).as_posix()}" "$@"\n')):
            (self.bin / name).write_text(script, encoding="utf-8", newline="\n")
        self.log = Path(self.folder.name) / "sbatch.log"

    def _submit(self, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
        assignments = " ".join(f'{key}="{value}"' for key, value in {"USER": "tester", "STUB_LOG": self.log.as_posix(), **environment}.items())
        script = (f'chmod +x "{self.bin.as_posix()}"/*; PATH="$(cd "{self.bin.as_posix()}" && pwd):$PATH" {assignments} '
                  f'"{BASH}" "{(self.cell / "submit_cell.sh").as_posix()}" {" ".join(arguments)}')
        return subprocess.run([BASH, "-c", script], capture_output=True, text=True, check=False)

    def _submitted(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.is_file() else []

    def test_the_smokes_and_the_training_pass_are_one_submission_each(self) -> None:
        self._inputs()
        stage, passed = (self.cell / "stage_rl.sbatch").as_posix(), (self.cell / "stage_train_pass.sbatch").as_posix()
        done = self._submit("c1-smoke")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(self._submitted(), [
            f"--parsable --time=04:00:00 --job-name=mrc-c1_from_sft_smoke --export=ALL,RL_RUN=c1_from_sft_smoke,RL_TARGET=2 {stage}"])
        # The smoke from stage B waits for the training pass; nothing is submitted for it before.
        waiting = self._submit("deterrence-smoke")
        self.assertEqual(waiting.returncode, 2)
        self.assertIn("submit train-pass first", waiting.stderr)
        self.assertEqual(len(self._submitted()), 1)
        # The training pass: its parts at once, and the closing job after them all.
        done = self._submit("train-pass", "2")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(self._submitted()[1:], [
            f"--parsable --job-name=mrc-train-pass --export=ALL,PASS_PART=0/2 {passed}",
            f"--parsable --job-name=mrc-train-pass --export=ALL,PASS_PART=1/2 {passed}",
            f"--parsable --dependency=afterany:1001:1002 --job-name=mrc-train-pass-close --export=ALL,PASS_PART=close {passed}"])
        record = (self.work / "submitted_jobs.txt").read_text(encoding="utf-8").splitlines()
        self.assertRegex(record[0], r"^mrc-c1_from_sft_smoke job=1000 source=\S* submitted_at=")
        self.assertRegex(record[1], r"^mrc-train-pass parts=1001 1002 close=1003 source=")
        # With the pass there, the smoke goes out without the development evaluation, which it does not take.
        self._inputs(train_pass_stage_b=True)
        done = self._submit("deterrence-smoke")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("--job-name=mrc-c1_deterrence_smoke --export=ALL,RL_RUN=c1_deterrence_smoke,RL_TARGET=2", self._submitted()[-1])
        # A pass that is done is not submitted again; one without stage B's evaluation of the adapter is not started.
        self._inputs(train_pass_stage_b=True, dev_pass_stage_b=True)
        again = self._submit("train-pass")
        self.assertEqual(again.returncode, 2)
        self.assertIn("done already", again.stderr)
        self._inputs(stage_b_evaluation=False)
        self.assertIn("stage B did not evaluate this adapter", self._submit("train-pass").stderr)
        self.assertEqual(len(self._submitted()), 5)

    def test_a_run_is_a_chain_from_its_manifest_and_waits_for_what_it_reads(self) -> None:
        self._inputs()
        stage = (self.cell / "stage_rl.sbatch").as_posix()
        done = self._submit("control", "9")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        links = self._submitted()
        self.assertEqual(len(links), 8)  # nine iterations at eight hours, eleven hours a link, one spare
        self.assertEqual(links[0], f"--parsable --job-name=mrc-control_noforks --export=ALL,RL_RUN=control_noforks,RL_TARGET=9 {stage}")
        for position, link in enumerate(links[1:], start=1):
            self.assertEqual(link, f"--parsable --dependency=afterany:{999 + position} --job-name=mrc-control_noforks "
                                   f"--export=ALL,RL_RUN=control_noforks,RL_TARGET=9 {stage}")
        # A run at iteration 3 goes on to 9: the links are for the six iterations left; LINKS names them outright.
        (self.work / "out" / "c1_from_sft").mkdir(parents=True)
        (self.work / "out" / "c1_from_sft" / "manifest.json").write_text(json.dumps({"iteration": 3, "phase": "rollout"}), encoding="utf-8")
        self.assertEqual(self._submit("c1-sft", "9").returncode, 0)
        self.assertEqual(len(self._submitted()) - 8, 7)
        self.assertIn("mrc-c1_from_sft from=3 target=9 links=", (self.work / "submitted_jobs.txt").read_text(encoding="utf-8"))
        behind = self._submit("c1-sft", "3")
        self.assertEqual(behind.returncode, 2)
        self.assertIn("is at iteration 3 already", behind.stderr)
        # The runs from stage B wait for the training pass and for stage B's evaluation of the adapter.
        before = len(self._submitted())
        self.assertIn("submit train-pass first", self._submit("c1-stageb", "9").stderr)
        self._inputs(train_pass_stage_b=True)
        self.assertIn("the closing job of train-pass writes it", self._submit("c1-deterrence", "9").stderr)
        self.assertEqual(len(self._submitted()), before)
        self._inputs(train_pass_stage_b=True, dev_pass_stage_b=True)
        self.assertEqual(self._submit("c1-stageb", "9").returncode, 0)
        self.assertEqual(len(self._submitted()) - before, 10)  # ten hours an iteration
        self.assertEqual(self._submit("c1-deterrence", "9", "3").returncode, 0)
        self.assertEqual(len(self._submitted()) - before, 13)
        self.assertIn("--job-name=mrc-c1_deterrence --export=ALL,RL_RUN=c1_deterrence,RL_TARGET=9", self._submitted()[-1])
        # A name already queued is refused unless that is lifted; a command the cell does not have is refused.
        before = len(self._submitted())
        queued = self._submit("control", "12", STUB_QUEUED="mrc-control_noforks")
        self.assertEqual(queued.returncode, 2)
        self.assertIn("already queued or running", queued.stderr)
        self.assertEqual(self._submit("control", "12", "1", STUB_QUEUED="mrc-control_noforks", ALLOW_DUPLICATE="1").returncode, 0)
        self.assertEqual(len(self._submitted()) - before, 1)
        for bad in (("c2",), ("c2-efficiency", "9"), ("forks", "9"), ("control", "0"), ("control",), ("c2-accuracy",)):
            self.assertNotEqual(self._submit(*bad).returncode, 0, str(bad))
        self.assertEqual(len(self._submitted()) - before, 1)

    def test_the_accuracy_arm_waits_for_the_first_arms_iteration_its_pass_and_its_evaluation(self) -> None:
        stage, passed = (self.cell / "stage_rl.sbatch").as_posix(), (self.cell / "stage_train_pass.sbatch").as_posix()
        # Before the first arm has evaluated its third adapter there is nothing to pass over and nothing to start from.
        self._inputs()
        early = self._submit("train-pass-c1")
        self.assertEqual(early.returncode, 2)
        self.assertIn("the first arm's iteration is not there", early.stderr)
        self._inputs(c1_best_adapter=True)
        self.assertIn("the first arm did not evaluate this adapter", self._submit("train-pass-c1").stderr)
        self.assertEqual(self._submitted(), [])
        # The pass of that adapter: its parts at once, each told whose pass it is, and the closing job after them.
        self._inputs(c1_best_adapter=True, c1_best_evaluation=True)
        done = self._submit("train-pass-c1", "2")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(self._submitted(), [
            f"--parsable --job-name=mrc-train-pass-c1best --export=ALL,PASS_OF=c1best,PASS_PART=0/2 {passed}",
            f"--parsable --job-name=mrc-train-pass-c1best --export=ALL,PASS_OF=c1best,PASS_PART=1/2 {passed}",
            f"--parsable --dependency=afterany:1000:1001 --job-name=mrc-train-pass-c1best-close --export=ALL,PASS_OF=c1best,PASS_PART=close {passed}"])
        self.assertRegex((self.work / "submitted_jobs.txt").read_text(encoding="utf-8"), r"^mrc-train-pass-c1best parts=1000 1001 close=1002 source=")
        # Neither the smoke nor the run goes out before the pass is there; the run also waits for its baseline.
        for command in (("accuracy-smoke",), ("c2-accuracy", "3")):
            waiting = self._submit(*command)
            self.assertEqual(waiting.returncode, 2, str(command))
            self.assertIn("submit train-pass-c1 first", waiting.stderr, str(command))
        self._inputs(c1_best_adapter=True, c1_best_evaluation=True, train_pass_c1_best=True)
        self.assertIn("the closing job of train-pass-c1 writes it", self._submit("c2-accuracy", "3").stderr)
        self.assertEqual(len(self._submitted()), 3)
        done = self._submit("accuracy-smoke")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(self._submitted()[-1],
                         f"--parsable --time=04:00:00 --job-name=mrc-c2_accuracy_smoke --export=ALL,RL_RUN=c2_accuracy_smoke,RL_TARGET=2 {stage}")
        # Three iterations at twelve hours each: five links, the first without a dependency.
        self._inputs(c1_best_adapter=True, c1_best_evaluation=True, train_pass_c1_best=True, dev_pass_c1_best=True)
        before = len(self._submitted())
        done = self._submit("c2-accuracy", "3")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        links = self._submitted()[before:]
        self.assertEqual(len(links), 5)
        self.assertEqual(links[0], f"--parsable --job-name=mrc-c2_accuracy --export=ALL,RL_RUN=c2_accuracy,RL_TARGET=3 {stage}")
        self.assertTrue(all("--dependency=afterany:" in link and "RL_RUN=c2_accuracy,RL_TARGET=3" in link for link in links[1:]))
        # A pass that is done is not submitted again, and stage B's pass is a command of its own.
        again = self._submit("train-pass-c1")
        self.assertEqual(again.returncode, 2)
        self.assertIn("done already", again.stderr)
        self.assertEqual(len(self._submitted()), before + 5)

    def test_the_run_from_the_control_waits_for_the_controls_iteration_its_pass_and_its_evaluation(self) -> None:
        stage, passed = (self.cell / "stage_rl.sbatch").as_posix(), (self.cell / "stage_train_pass.sbatch").as_posix()
        # Without the control's fifteenth iteration there is nothing to pass over and nothing to start from; what the
        # accuracy arm reads does not stand in for it.
        self._inputs(c1_best_adapter=True, c1_best_evaluation=True, train_pass_c1_best=True, dev_pass_c1_best=True)
        early = self._submit("train-pass-control")
        self.assertEqual(early.returncode, 2)
        self.assertIn("the control's iteration is not there", early.stderr)
        for command in (("from-control-smoke",), ("c2-from-control", "3")):
            self.assertIn("the control's iteration is not there", self._submit(*command).stderr, str(command))
        self._inputs(control_best_adapter=True)
        self.assertIn("the control did not evaluate this adapter", self._submit("train-pass-control").stderr)
        self.assertEqual(self._submitted(), [])
        # The pass of that adapter: its parts at once, each told whose pass it is, and the closing job after them.
        self._inputs(control_best_adapter=True, control_best_evaluation=True)
        done = self._submit("train-pass-control", "2")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(self._submitted(), [
            f"--parsable --job-name=mrc-train-pass-controlbest --export=ALL,PASS_OF=controlbest,PASS_PART=0/2 {passed}",
            f"--parsable --job-name=mrc-train-pass-controlbest --export=ALL,PASS_OF=controlbest,PASS_PART=1/2 {passed}",
            f"--parsable --dependency=afterany:1000:1001 --job-name=mrc-train-pass-controlbest-close "
            f"--export=ALL,PASS_OF=controlbest,PASS_PART=close {passed}"])
        self.assertRegex((self.work / "submitted_jobs.txt").read_text(encoding="utf-8"),
                         r"^mrc-train-pass-controlbest parts=1000 1001 close=1002 source=")
        # Neither the smoke nor the run goes out before the pass is there; the run also waits for its baseline.
        for command in (("from-control-smoke",), ("c2-from-control", "3")):
            waiting = self._submit(*command)
            self.assertEqual(waiting.returncode, 2, str(command))
            self.assertIn("submit train-pass-control first", waiting.stderr, str(command))
        self._inputs(control_best_adapter=True, control_best_evaluation=True, train_pass_control_best=True)
        self.assertIn("the closing job of train-pass-control writes it", self._submit("c2-from-control", "3").stderr)
        self.assertEqual(len(self._submitted()), 3)
        done = self._submit("from-control-smoke")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(self._submitted()[-1], f"--parsable --time=04:00:00 --job-name=mrc-c2_from_control_smoke "
                                                f"--export=ALL,RL_RUN=c2_from_control_smoke,RL_TARGET=2 {stage}")
        # Three iterations at the accuracy arm's twelve hours each: five links, the first without a dependency.
        self._inputs(control_best_adapter=True, control_best_evaluation=True, train_pass_control_best=True, dev_pass_control_best=True)
        before = len(self._submitted())
        done = self._submit("c2-from-control", "3")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        links = self._submitted()[before:]
        self.assertEqual(len(links), 5)
        self.assertEqual(links[0], f"--parsable --job-name=mrc-c2_from_control --export=ALL,RL_RUN=c2_from_control,RL_TARGET=3 {stage}")
        self.assertTrue(all("--dependency=afterany:" in link and "RL_RUN=c2_from_control,RL_TARGET=3" in link for link in links[1:]))
        self.assertIn("mrc-c2_from_control from=0 target=3 links=", (self.work / "submitted_jobs.txt").read_text(encoding="utf-8"))
        # A pass that is done is not submitted again; the run needs its target; and the accuracy arm's commands still
        # wait for the first arm's folders, which the control's do not stand in for.
        again = self._submit("train-pass-control")
        self.assertEqual(again.returncode, 2)
        self.assertIn("done already", again.stderr)
        self.assertNotEqual(self._submit("c2-from-control").returncode, 0)
        self.assertIn("the first arm's iteration is not there", self._submit("c2-accuracy", "3").stderr)
        self.assertEqual(len(self._submitted()), before + 5)


class StageFlowTests(_CellCopy, unittest.TestCase):
    """The stages' shell on the copy of the cell, with stubs in the code's place."""

    def test_the_first_smoke_runs_two_iterations_from_the_manifest(self) -> None:
        self._inputs()
        done = self._stage("stage_rl.sbatch", RL_RUN="c1_from_sft_smoke", RL_TARGET="2", RL_WORKERS="2", SLURM_CPUS_PER_TASK="16")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("mrc-c1_from_sft_smoke-complete", done.stdout)
        calls = self._calls("c1_from_sft_smoke")
        self.assertEqual(calls[0], "check")
        phases = [(line.split()[0], line.split()[1], line.split()[2]) for line in calls[1:]]
        # The baseline once, then both iterations; two shards and the closing call but for the update.
        self.assertEqual([(iteration, phase) for iteration, phase, shard in phases if shard == "close"],
                         [("0", "baseline"), ("0", "rollout"), ("0", "update"), ("0", "evaluate"),
                          ("1", "rollout"), ("1", "update"), ("1", "evaluate")])
        for phase in ("baseline", "rollout", "evaluate"):
            self.assertEqual(sorted({shard for _iteration, name, shard in phases if name == phase}), ["0/2", "1/2", "close"], phase)
        self.assertEqual({line.split()[3] for line in calls[1:] if line.split()[1] == "update"}, {"threads=16"})
        self.assertEqual({line.split()[3] for line in calls[1:] if line.split()[2] in ("0/2", "1/2")}, {"threads=8"})
        again = self._stage("stage_rl.sbatch", RL_RUN="c1_from_sft_smoke", RL_TARGET="2", RL_WORKERS="1")
        self.assertEqual(again.returncode, 0, again.stderr[-2000:])
        self.assertIn("nothing to do", again.stdout)
        self.assertEqual(self._calls("c1_from_sft_smoke"), calls)

    def test_a_run_from_the_supervised_model_waits_for_what_it_reads_in_place(self) -> None:
        early = self._stage("stage_rl.sbatch", RL_RUN="c1_from_sft", RL_TARGET="1", RL_WORKERS="1")
        self.assertEqual(early.returncode, 2)
        self.assertIn("no training receipt", early.stderr)
        self._inputs(adapter=False, train_pass=False)
        self.assertIn("no adapter at", self._stage("stage_rl.sbatch", RL_RUN="control_noforks", RL_TARGET="1", RL_WORKERS="1").stderr)
        self._inputs(train_pass=False)
        missing = self._stage("stage_rl.sbatch", RL_RUN="control_noforks", RL_TARGET="1", RL_WORKERS="1")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("no training pass", missing.stderr)
        self.assertFalse((self.work / "out" / "control_noforks").exists())
        # Stage B's folders are not asked for: nothing of stage B's run is read by a run from the supervised model.
        self._inputs(stage_b_adapter=False, stage_b_evaluation=False)
        ready = self._stage("stage_rl.sbatch", RL_RUN="control_noforks", RL_TARGET="1", RL_WORKERS="1")
        self.assertEqual(ready.returncode, 0, ready.stderr[-2000:])
        self.assertIn("mrc-control_noforks-complete", ready.stdout)
        # A run this cell has no job for, and a target that names no iteration.
        for bad in (dict(RL_RUN="c2_efficiency", RL_TARGET="1"), dict(RL_RUN="forks", RL_TARGET="1"), dict(RL_RUN="c1_from_sft", RL_TARGET="0")):
            self.assertEqual(self._stage("stage_rl.sbatch", **bad).returncode, 2, str(bad))

    def test_a_run_from_stage_b_waits_for_the_adapter_its_pass_and_its_evaluation(self) -> None:
        def stage(run: str) -> subprocess.CompletedProcess:
            return self._stage("stage_rl.sbatch", RL_RUN=run, RL_TARGET="1", RL_WORKERS="1")

        self._inputs(stage_b_adapter=False)
        self.assertIn("stage B's iteration is not there", stage("c1_from_stageb").stderr)
        self._inputs()
        waiting = stage("c1_deterrence")
        self.assertEqual(waiting.returncode, 2)
        self.assertIn("submit train-pass first", waiting.stderr)
        self._inputs(train_pass_stage_b=True)
        waiting = stage("c1_from_stageb")
        self.assertEqual(waiting.returncode, 2)
        self.assertIn("the closing job of train-pass writes it", waiting.stderr)
        self.assertFalse((self.work / "out" / "c1_from_stageb").exists())
        # The smoke evaluates its own eight development cases and does not wait for that evaluation.
        smoke = self._stage("stage_rl.sbatch", RL_RUN="c1_deterrence_smoke", RL_TARGET="2", RL_WORKERS="1")
        self.assertEqual(smoke.returncode, 0, smoke.stderr[-2000:])
        self.assertIn("mrc-c1_deterrence_smoke-complete", smoke.stdout)
        self._inputs(train_pass_stage_b=True, dev_pass_stage_b=True)
        for run in ("c1_from_stageb", "c1_deterrence"):
            done = stage(run)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            self.assertIn(f"mrc-{run}-complete", done.stdout)
            self.assertEqual([line.split()[1] for line in self._calls(run)[1:]], ["baseline", "rollout", "update", "evaluate"])
        # A file the configs name in stage B's source that is not this cell's own stops every run.
        self.named_files[2].write_text('{"another": "file"}', encoding="utf-8")
        refused = self._stage("stage_rl.sbatch", RL_RUN="c1_from_stageb", RL_TARGET="2", RL_WORKERS="1")
        self.assertEqual(refused.returncode, 2)
        self.assertIn("is not the file this cell's source holds", refused.stderr)

    def test_the_accuracy_arm_runs_from_the_first_arms_adapter_and_asks_more_card_memory_of_two_workers(self) -> None:
        def stage(run: str, **environment: str) -> subprocess.CompletedProcess:
            return self._stage("stage_rl.sbatch", RL_RUN=run, RL_TARGET="1", **environment)

        self._inputs()
        self.assertIn("the first arm's iteration is not there", stage("c2_accuracy", RL_WORKERS="1").stderr)
        self._inputs(c1_best_adapter=True)
        waiting = stage("c2_accuracy", RL_WORKERS="1")
        self.assertEqual(waiting.returncode, 2)
        self.assertIn("submit train-pass-c1 first", waiting.stderr)
        self._inputs(c1_best_adapter=True, train_pass_c1_best=True)
        waiting = stage("c2_accuracy", RL_WORKERS="1")
        self.assertEqual(waiting.returncode, 2)
        self.assertIn("the closing job of train-pass-c1 writes it", waiting.stderr)
        self.assertFalse((self.work / "out" / "c2_accuracy").exists())
        # The smoke evaluates its own eight development cases and does not wait for that evaluation.  Stage B's
        # folders are not asked for.
        self._inputs(c1_best_adapter=True, train_pass_c1_best=True, stage_b_adapter=False, stage_b_evaluation=False)
        smoke = self._stage("stage_rl.sbatch", RL_RUN="c2_accuracy_smoke", RL_TARGET="2", RL_WORKERS="1")
        self.assertEqual(smoke.returncode, 0, smoke.stderr[-2000:])
        self.assertIn("mrc-c2_accuracy_smoke-complete", smoke.stdout)
        self._inputs(c1_best_adapter=True, train_pass_c1_best=True, dev_pass_c1_best=True)
        done = stage("c2_accuracy", RL_WORKERS="1")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("mrc-c2_accuracy-complete", done.stdout)
        self.assertEqual([line.split()[1] for line in self._calls("c2_accuracy")[1:]], ["baseline", "rollout", "update", "evaluate"])
        # The worker count, from the card's memory: a run whose forks decode a beam shares a card of 96 GB and not
        # one of 80 GB, where every other run does.
        (self.bin / "nvidia-smi").write_text('#!/usr/bin/env bash\n[[ "$*" == *memory.total*nounits* ]] && echo "${STUB_CARD_MIB:-}"\nexit 0\n',
                                             encoding="utf-8", newline="\n")
        settings = _settings(ENVIRONMENT)
        self.assertLess(int(settings["RL_TWO_WORKERS_FROM_MIB"]), 81920)
        self.assertTrue(81920 < int(settings["RL_TWO_WORKERS_FROM_MIB_BEAM"]) <= 97887)
        for run, card, workers in (("c2_accuracy", "81920", 1), ("c2_accuracy", "97887", 2), ("c1_from_sft", "81920", 2)):
            for name in ("manifest.json", "calls.txt"):  # the stand-in driver's state, so the run starts again
                (self.work / "out" / run / name).unlink(missing_ok=True)
            counted = stage(run, STUB_CARD_MIB=card, SLURM_CPUS_PER_TASK="16")
            self.assertEqual(counted.returncode, 0, counted.stderr[-2000:])
            self.assertIn(f"[rl:{run}] {workers} worker(s) for the rollout, the forks and the evaluations", counted.stdout, (run, card))

    def test_the_training_pass_of_the_first_arms_adapter_keeps_to_folders_of_its_own(self) -> None:
        self._inputs(c1_best_adapter=True, c1_best_evaluation=True)
        before = sorted(path.name for path in self.iteration.iterdir())
        part = self._stage("stage_train_pass.sbatch", PASS_OF="c1best", PASS_PART="0/1", PASS_WORKERS="2", SLURM_CPUS_PER_TASK="16")
        self.assertEqual(part.returncode, 0, part.stderr[-2000:])
        self.assertIn("[train-pass:0/1] of c1best", part.stdout)
        calls = self._json_calls(self.train_pass_c1_best)
        self.assertEqual(sorted(call["shard"] for call in calls), ["0/2", "1/2"])
        for call in calls:
            # The first arm's adapter, on the same training cases as stage B's pass.
            self.assertEqual(call["--adapter"], (self.c1_best / "adapter").as_posix())
            self.assertEqual(call["--cases"], (self.stage_b / "source" / "research/hpc/minimal_rl_20261116/train_truth_sequences.json").as_posix())
        closing = self._stage("stage_train_pass.sbatch", PASS_OF="c1best", PASS_PART="close")
        self.assertEqual(closing.returncode, 0, closing.stderr[-2000:])
        self.assertIn("mrc-train-pass-complete", closing.stdout)
        self.assertTrue((self.train_pass_c1_best / "evaluation.json").is_file())
        # The first arm's evaluation of the adapter, taken from its iteration's folder into a folder of the cell's.
        [adopted] = self._json_calls(self.dev_pass_c1_best)
        self.assertEqual((adopted["--iteration-dir"], adopted["--output-dir"]), (self.c1_best.as_posix(), self.dev_pass_c1_best.as_posix()))
        self.assertTrue((self.dev_pass_c1_best / "evaluation.json").is_file())
        # Nothing was written to the first arm's iteration, and nothing of stage B's pass or folders was touched.
        self.assertEqual(sorted(path.name for path in self.c1_best.iterdir()), ["adapter", "evaluation.json"])
        self.assertEqual(sorted(path.name for path in self.iteration.iterdir()), before)
        self.assertFalse(self.train_pass_stage_b.exists())
        self.assertFalse(self.dev_pass_stage_b.exists())
        # Without the first arm's evaluation there is no baseline to take, and another name is no pass.
        self._inputs(c1_best_adapter=True, c1_best_evaluation=False)
        early = self._stage("stage_train_pass.sbatch", PASS_OF="c1best", PASS_PART="0/1")
        self.assertEqual(early.returncode, 2)
        self.assertIn("the first arm did not evaluate this adapter", early.stderr)
        other = self._stage("stage_train_pass.sbatch", PASS_OF="c2", PASS_PART="0/1")
        self.assertEqual(other.returncode, 2)
        self.assertIn("PASS_OF must be stageb, c1best or controlbest, got c2", other.stderr)

    def test_the_run_from_the_control_runs_from_the_controls_adapter_at_the_beams_card_memory(self) -> None:
        def stage(run: str, **environment: str) -> subprocess.CompletedProcess:
            return self._stage("stage_rl.sbatch", RL_RUN=run, RL_TARGET="1", **environment)

        # What the accuracy arm reads does not stand in for the control's iteration: with all of it there the run waits.
        self._inputs(c1_best_adapter=True, train_pass_c1_best=True, dev_pass_c1_best=True)
        self.assertIn("the control's iteration is not there", stage("c2_from_control", RL_WORKERS="1").stderr)
        self._inputs(control_best_adapter=True)
        waiting = stage("c2_from_control", RL_WORKERS="1")
        self.assertEqual(waiting.returncode, 2)
        self.assertIn("submit train-pass-control first", waiting.stderr)
        self._inputs(control_best_adapter=True, train_pass_control_best=True)
        waiting = stage("c2_from_control", RL_WORKERS="1")
        self.assertEqual(waiting.returncode, 2)
        self.assertIn("the closing job of train-pass-control writes it", waiting.stderr)
        self.assertFalse((self.work / "out" / "c2_from_control").exists())
        # The smoke evaluates its own eight development cases and does not wait for that evaluation.  Neither stage
        # B's folders nor the first arm's are asked for.
        self._inputs(control_best_adapter=True, train_pass_control_best=True, stage_b_adapter=False, stage_b_evaluation=False)
        smoke = self._stage("stage_rl.sbatch", RL_RUN="c2_from_control_smoke", RL_TARGET="2", RL_WORKERS="1")
        self.assertEqual(smoke.returncode, 0, smoke.stderr[-2000:])
        self.assertIn("mrc-c2_from_control_smoke-complete", smoke.stdout)
        self._inputs(control_best_adapter=True, train_pass_control_best=True, dev_pass_control_best=True)
        done = stage("c2_from_control", RL_WORKERS="1")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("mrc-c2_from_control-complete", done.stdout)
        self.assertEqual([line.split()[1] for line in self._calls("c2_from_control")[1:]], ["baseline", "rollout", "update", "evaluate"])
        # The run is written under its own name: the control's run folder holds what was put there and nothing more.
        self.assertEqual(sorted(path.name for path in self.control_best.parent.iterdir()), ["iteration_014"])
        self.assertEqual(sorted(path.name for path in self.control_best.iterdir()), ["adapter"])
        # Its forks decode the state's beam, as the accuracy arm's do: two workers share a card of 96 GB, not one of 80 GB.
        (self.bin / "nvidia-smi").write_text('#!/usr/bin/env bash\n[[ "$*" == *memory.total*nounits* ]] && echo "${STUB_CARD_MIB:-}"\nexit 0\n',
                                             encoding="utf-8", newline="\n")
        for card, workers in (("81920", 1), ("97887", 2)):
            for name in ("manifest.json", "calls.txt"):  # the stand-in driver's state, so the run starts again
                (self.work / "out" / "c2_from_control" / name).unlink(missing_ok=True)
            counted = stage("c2_from_control", STUB_CARD_MIB=card, SLURM_CPUS_PER_TASK="16")
            self.assertEqual(counted.returncode, 0, counted.stderr[-2000:])
            self.assertIn(f"[rl:c2_from_control] {workers} worker(s) for the rollout, the forks and the evaluations", counted.stdout, card)

    def test_the_training_pass_of_the_controls_adapter_keeps_to_folders_of_its_own(self) -> None:
        self._inputs(control_best_adapter=True, control_best_evaluation=True, c1_best_adapter=True, c1_best_evaluation=True)
        before = sorted(path.name for path in self.iteration.iterdir())
        part = self._stage("stage_train_pass.sbatch", PASS_OF="controlbest", PASS_PART="0/1", PASS_WORKERS="2", SLURM_CPUS_PER_TASK="16")
        self.assertEqual(part.returncode, 0, part.stderr[-2000:])
        self.assertIn("[train-pass:0/1] of controlbest", part.stdout)
        calls = self._json_calls(self.train_pass_control_best)
        self.assertEqual(sorted(call["shard"] for call in calls), ["0/2", "1/2"])
        for call in calls:
            # The control's adapter, on the same training cases as the other two passes.
            self.assertEqual(call["--adapter"], (self.control_best / "adapter").as_posix())
            self.assertEqual(call["--cases"], (self.stage_b / "source" / "research/hpc/minimal_rl_20261116/train_truth_sequences.json").as_posix())
        closing = self._stage("stage_train_pass.sbatch", PASS_OF="controlbest", PASS_PART="close")
        self.assertEqual(closing.returncode, 0, closing.stderr[-2000:])
        self.assertIn("mrc-train-pass-complete", closing.stdout)
        self.assertTrue((self.train_pass_control_best / "evaluation.json").is_file())
        # The control's evaluation of the adapter, taken from its iteration's folder into a folder of the cell's.
        [adopted] = self._json_calls(self.dev_pass_control_best)
        self.assertEqual((adopted["--iteration-dir"], adopted["--output-dir"]),
                         (self.control_best.as_posix(), self.dev_pass_control_best.as_posix()))
        self.assertTrue((self.dev_pass_control_best / "evaluation.json").is_file())
        # Nothing was written to the control's iteration, and nothing of the other two passes or their folders was touched.
        self.assertEqual(sorted(path.name for path in self.control_best.iterdir()), ["adapter", "evaluation.json"])
        self.assertEqual(sorted(path.name for path in self.c1_best.iterdir()), ["adapter", "evaluation.json"])
        self.assertEqual(sorted(path.name for path in self.iteration.iterdir()), before)
        for other in (self.train_pass_stage_b, self.dev_pass_stage_b, self.train_pass_c1_best, self.dev_pass_c1_best):
            self.assertFalse(other.exists(), other.name)
        # A later job finds both evaluations and runs nothing.
        calls_before = len(self._json_calls(self.train_pass_control_best))
        for later in ("0/1", "close"):
            self.assertIn("nothing to do", self._stage("stage_train_pass.sbatch", PASS_OF="controlbest", PASS_PART=later).stdout)
        self.assertEqual(len(self._json_calls(self.train_pass_control_best)), calls_before)
        # Without the control's evaluation there is no baseline to take.
        self._inputs(control_best_adapter=True, control_best_evaluation=False)
        early = self._stage("stage_train_pass.sbatch", PASS_OF="controlbest", PASS_PART="0/1")
        self.assertEqual(early.returncode, 2)
        self.assertIn("the control did not evaluate this adapter", early.stderr)

    def test_an_update_that_fails_its_checks_stops_the_run_for_every_later_job(self) -> None:
        self._inputs()
        stopped = self._stage("stage_rl.sbatch", RL_RUN="c1_from_sft", RL_TARGET="1", RL_WORKERS="1", STUB_FAIL_UPDATE="1")
        self.assertEqual(stopped.returncode, 0, stopped.stderr[-2000:])
        self.assertIn("mrc-c1_from_sft-stopped", stopped.stdout)
        calls = self._calls("c1_from_sft")
        later = self._stage("stage_rl.sbatch", RL_RUN="c1_from_sft", RL_TARGET="1", RL_WORKERS="1")
        self.assertIn("failed an integrity check", later.stdout)
        self.assertEqual(self._calls("c1_from_sft"), calls)  # nothing was run

    def test_the_training_pass_runs_its_parts_and_the_closing_job_writes_both_evaluations(self) -> None:
        self._inputs()
        settings = _settings(ENVIRONMENT)
        part = self._stage("stage_train_pass.sbatch", PASS_PART="1/2", PASS_WORKERS="2", SLURM_CPUS_PER_TASK="16")
        self.assertEqual(part.returncode, 0, part.stderr[-2000:])
        self.assertIn("mrc-train-pass-part-done", part.stdout)
        calls = self._json_calls(self.train_pass_stage_b)
        self.assertEqual(sorted(call["shard"] for call in calls), ["2/4", "3/4"])  # the second of two parts: two of four shards
        self.assertEqual({call["threads"] for call in calls}, {"8"})
        for call in calls:
            # Stage B's adapter, on the training cases with a truth-built sequence, under the cell's limits.
            self.assertEqual(call["--adapter"], (self.iteration / "adapter").as_posix())
            self.assertEqual(call["--cases"], (self.stage_b / "source" / "research/hpc/minimal_rl_20261116/train_truth_sequences.json").as_posix())
            # (Git Bash on Windows puts its own root before a /scratch argument; on the cluster the path is as written.)
            self.assertTrue(call["--suite"].endswith(settings["TRAIN_SUITE"]), call["--suite"])
            self.assertEqual((call["--model-choice"], call["--max-actions"], call["--table-versions"]),
                             (settings["MODEL_CHOICE"], settings["RL_MAX_ACTIONS"], settings["RL_TABLE_VERSIONS"]))
            self.assertNotIn("--reference", call)
        self.assertFalse((self.train_pass_stage_b / "evaluation.json").exists())
        self.assertFalse(self.dev_pass_stage_b.exists())

        closing = self._stage("stage_train_pass.sbatch", PASS_PART="close")
        self.assertEqual(closing.returncode, 0, closing.stderr[-2000:])
        self.assertIn("mrc-train-pass-complete", closing.stdout)
        self.assertTrue((self.train_pass_stage_b / "evaluation.json").is_file())
        self.assertEqual(self._json_calls(self.train_pass_stage_b)[-1]["shard"], "close")
        # Stage B's evaluation of the adapter, taken from the iteration's folder into this cell's own.
        [adopted] = self._json_calls(self.dev_pass_stage_b)
        self.assertEqual((adopted["--iteration-dir"], adopted["--output-dir"]), (self.iteration.as_posix(), self.dev_pass_stage_b.as_posix()))
        self.assertEqual(adopted["--reference"], (self.stage_b / "source" / "research/hpc/minimal_sft_20261115/dev300_reference.json").as_posix())
        self.assertTrue(adopted["--suite"].endswith(settings["DEV_SUITE"]), adopted["--suite"])
        self.assertTrue((self.dev_pass_stage_b / "evaluation.json").is_file())
        # Nothing of stage B's was written.
        self.assertEqual(sorted(path.name for path in self.iteration.iterdir()), ["adapter", "evaluation.json"])

        # A later job finds both and runs nothing.
        before = len(self._json_calls(self.train_pass_stage_b))
        for later in ("0/2", "close"):
            self.assertIn("nothing to do", self._stage("stage_train_pass.sbatch", PASS_PART=later).stdout)
        self.assertEqual(len(self._json_calls(self.train_pass_stage_b)), before)
        self.assertEqual(len(self._json_calls(self.dev_pass_stage_b)), 1)

    def test_a_training_pass_that_cannot_finish_says_so(self) -> None:
        # Without stage B's evaluation of the adapter there is no baseline to take: no job starts.
        self._inputs(stage_b_evaluation=False)
        early = self._stage("stage_train_pass.sbatch", PASS_PART="0/1")
        self.assertEqual(early.returncode, 2)
        self.assertIn("stage B did not evaluate this adapter", early.stderr)
        self._inputs()
        # One sequential worker runs a part's two shards one after the other; a failed shard fails the job.
        failed = self._stage("stage_train_pass.sbatch", PASS_PART="0/1", PASS_WORKERS="1", STUB_FAIL_SHARD="1/2")
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual([call["shard"] for call in self._json_calls(self.train_pass_stage_b)], ["0/2", "1/2"])
        for bad in ("2/2", "first", "0/0"):
            self.assertEqual(self._stage("stage_train_pass.sbatch", PASS_PART=bad).returncode, 2, bad)
        # An evaluation of stage B's that the copy does not reproduce stops the closing job before the pass is closed.
        refused = self._stage("stage_train_pass.sbatch", PASS_PART="close", STUB_FAIL_ADOPT="1")
        self.assertNotEqual(refused.returncode, 0)
        self.assertNotIn("mrc-train-pass-complete", refused.stdout)
        self.assertFalse((self.train_pass_stage_b / "evaluation.json").exists())
        # The pass finished and the development evaluation still to write: the closing job writes it alone.
        self._inputs(train_pass_stage_b=True)
        before = len(self._json_calls(self.train_pass_stage_b))
        closing = self._stage("stage_train_pass.sbatch", PASS_PART="close")
        self.assertEqual(closing.returncode, 0, closing.stderr[-2000:])
        self.assertTrue((self.dev_pass_stage_b / "evaluation.json").is_file())
        self.assertEqual(len(self._json_calls(self.train_pass_stage_b)), before)


@unittest.skipIf(torch is None, "torch is not installed")
class ConfigDryRunTests(unittest.TestCase):
    """Every run's own settings through the real driver for three iterations, on the stand-ins of the driver's tests.

    Taken from the run's config as they are: the reward, the rows, the forks, the update, the samples a case, the
    seed, the advantage, the evaluation interval and the checkpoint interval.  Replaced: the paths; the model, a
    tiny one with no reference adapter, so the KL weight is zero and the bound on the first step's distance from
    the sampler is off (the stand-in's sampling record is not the tiny model's); and the size of the draw, one
    unrepaired and one repaired case, with two optimizer steps a batch.
    """

    def _dry_run(self, name: str) -> list[tuple[dict, dict, dict]]:
        from research.minimal_env import test_rl_train as driver_tests

        if not driver_tests.ROOTS:
            driver_tests.setUpModule()
        real = _config(name)
        update = {**real["update"], "beta_kl": 0.0, "max_on_policy_log_ratio": None, "optimizer_steps": 2}
        with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins({}) as rl:
            focus = driver_tests._focus(folder, repaired=(False, True), failed_per_iteration=1, solved_per_iteration=1,
                                        demonstration_weight=real["focus"]["demonstration_weight"])
            config = driver_tests._config(
                folder, focus=focus, forks=real["forks"], rows=real["rows"], reward=real["reward"], update=update,
                samples_per_root=real["samples_per_root"], seed=real["seed"], temperature=real["temperature"],
                advantage_method=real["advantage_method"], advantage_scale=real["advantage_scale"],
                update_checkpoint_rows=real["update_checkpoint_rows"], evaluate_every=real["evaluate_every"],
                evaluate_every_iteration=real["evaluate_every_iteration"], stop_on_integrity_failure=real["stop_on_integrity_failure"],
                baseline_evaluation=real["baseline_evaluation"], max_actions=real["max_actions"], table_versions=real["table_versions"])
            driver_tests._run(config, "baseline")
            reports = []
            for _iteration in range(3):
                reports.append(tuple(driver_tests._run(config, phase) for phase in ("rollout", "update", "evaluate")))
            manifest = rl.load_manifest(config)
        self.assertEqual((manifest.iteration, manifest.phase), (3, "rollout"), name)
        for iteration, (rollout, report, evaluation) in enumerate(reports):
            label = f"{name}, iteration {iteration}"
            self.assertEqual(rollout["store"]["totals"]["episodes"], 2 * real["samples_per_root"], label)
            self.assertEqual((rollout["focus"]["left_unrepaired_by_the_starting_adapter"]["cases"],
                              rollout["focus"]["repaired_by_the_starting_adapter"]["cases"]), (1, 1), label)
            self.assertIsNotNone(report["update"], label)
            self.assertEqual((report["integrity"]["ok"], report["integrity"]["failures"]), (True, []), label)
            # One step while the optimizer is new, then the batch's steps with the optimizer carried.
            self.assertEqual(report["update"]["optimizer_steps"], 1 if iteration == 0 else 2, label)
            self.assertEqual(report["optimizer"]["steps_before"], (0, 1, 3)[iteration], label)
            # One record a step of the distance from the sampler and one of the clip.  The clip's record is where the
            # dual clip counts the tokens it takes out, which is the one the status script reads.
            self.assertEqual(len(report["update"]["on_policy_check"]), report["update"]["optimizer_steps"], label)
            self.assertEqual(len(report["update"]["clip_check"]), report["update"]["optimizer_steps"], label)
            self.assertIn("dual_clipped_tokens", report["update"]["clip_check"][0], label)
            self.assertEqual(report["update"]["settings"]["dual_clip_ratio"], real["update"].get("dual_clip_ratio"), label)
            # Evaluated at the config's interval (every third iteration in the C1 runs), case by case against the baseline.
            if (iteration + 1) % int(real["evaluate_every"]):
                self.assertIn("skipped", evaluation, label)
            else:
                self.assertEqual(evaluation["against_baseline"]["cases_in_both"], 2, label)
        return reports

    def test_the_control_runs_without_a_fork(self) -> None:
        for rollout, report, _evaluation in self._dry_run("rl_control_noforks.json"):
            self.assertNotIn("forks", rollout)
            self.assertNotIn("one_step_forks", report["rows"])
            self.assertEqual(report["rows"]["supervised_rows"], 0)

    def test_the_first_arm_teaches_fork_rows_and_leaves_out_the_cases_no_branch_can_beat(self) -> None:
        for name in ("rl_stage_c1_from_sft.json", "rl_stage_c1_from_stageb.json"):
            reports = self._dry_run(name)
            first_rollout, first_report, _ = reports[0]
            # The starting adapter claims both cases without acting: both are forked and a forced repair is taught.
            self.assertEqual(first_rollout["forks"]["totals"].get("cases_skipped_as_unbeatable", 0), 0, name)
            self.assertGreater(first_report["rows"]["one_step_forks"]["rows"], 0, name)
            self.assertGreater(first_report["update"]["supervised_loss"][0], 0.0, name)
            self.assertNotIn("fork_deterrence", first_report["rows"], name)
            # The adapters after it repair: a greedy episode that ends solved and declared is not forked.
            for rollout, report, _evaluation in reports[1:]:
                self.assertGreaterEqual(rollout["forks"]["totals"]["cases_skipped_as_unbeatable"], 1, name)
                self.assertNotIn("fork_deterrence", report["rows"], name)

    def test_the_deterrence_arm_forks_every_case_and_puts_its_gate_before_the_rows(self) -> None:
        reports = self._dry_run("rl_stage_c1_deterrence.json")
        staged = 0
        for rollout, report, _evaluation in reports:
            self.assertEqual(rollout["forks"]["totals"].get("cases_skipped_as_unbeatable", 0), 0)
            self.assertEqual(rollout["forks"]["cases_forked"], 2)
        for _rollout, report, _evaluation in reports[1:]:
            deterrence = report["rows"]["fork_deterrence"]
            self.assertEqual((deterrence["weight"], deterrence["min_prob"]), (0.5, 0.05))
            self.assertEqual((deterrence["missing_observation"], deterrence["unrenderable"]), (0, 0))
            # Every harmful branch is asked of the model; a row is kept only at a probability of 0.05 or more, one a state.
            self.assertLessEqual(deterrence["rows"], deterrence["candidates"] - deterrence["below_min_prob"])
            staged += deterrence["candidates"]
        self.assertGreater(staged, 0)  # greedy episodes that end well have branches far below them


    def test_the_accuracy_arm_forks_every_case_tries_the_states_runner_up_and_evaluates_every_iteration(self) -> None:
        reports = self._dry_run("rl_stage_c2_accuracy.json")
        staged = beams = 0
        for rollout, report, evaluation in reports:
            totals = rollout["forks"]["totals"]
            # With deterrence rows on, no case is left out of the forks, and every state is asked for its beam.
            self.assertEqual(totals.get("cases_skipped_as_unbeatable", 0), 0)
            self.assertEqual(rollout["forks"]["cases_forked"], 2)
            beams += totals.get("branches_beam", 0)
            self.assertNotIn("skipped", evaluation)
            staged += (report["rows"].get("fork_deterrence") or {}).get("candidates", 0)
        # The stand-in's runner-up (a look at the breakers) is a call no forced branch makes: it runs as a branch.
        self.assertGreater(beams, 0)
        self.assertGreater(staged, 0)
        first_report = reports[0][1]
        self.assertGreater(first_report["rows"]["one_step_forks"]["rows"], 0)  # a forced repair is taught
        # The starting adapter claims both cases without acting.  One forced step repairs one of them; in the other no
        # branch repairs, and the row there is the hand-off in place of the false claim, 0.5 above it.  The run from
        # the control, below, does not teach that row.
        first = first_report["rows"]["one_step_forks"]
        self.assertEqual((first["rows_by_tool"].get("finish"), first["rows_whose_branch_repairs"]), (1, first["rows"] - 1))

    def test_the_run_from_the_control_teaches_the_repair_and_not_the_hand_off(self) -> None:
        reports = self._dry_run("rl_stage_c2_from_control.json")
        staged = beams = 0
        for rollout, report, evaluation in reports:
            totals = rollout["forks"]["totals"]
            # As the accuracy arm: no case is left out of the forks, every state is asked for its beam, and every
            # iteration's adapter is evaluated.
            self.assertEqual(totals.get("cases_skipped_as_unbeatable", 0), 0)
            self.assertEqual(rollout["forks"]["cases_forked"], 2)
            beams += totals.get("branches_beam", 0)
            self.assertNotIn("skipped", evaluation)
            staged += (report["rows"].get("fork_deterrence") or {}).get("candidates", 0)
            # Under the floor no row teaches a branch that does not end repaired and declared: none hands a case off,
            # and every row's branch repairs a case the greedy episode left unrepaired.
            forks = report["rows"]["one_step_forks"]
            self.assertNotIn("finish", forks["rows_by_tool"])
            self.assertEqual(forks["rows_whose_branch_repairs"], forks["rows"])
            # The driver counts the beam's rows and those kept at an earlier state, which the status script prints.
            self.assertLessEqual(forks["rows_from_the_beam_at_an_earlier_state"], forks["rows_from_the_beam"])
            self.assertIn("weight_of_rows_from_the_beam_at_an_earlier_state", forks)
        self.assertGreater(beams, 0)
        self.assertGreater(staged, 0)  # the deterrence rows are untouched by the floor
        # The first update: the forced repair is the one row, at its whole margin over the false claim; the case no
        # branch repairs has no row, and the rollout's own count of the cases with a row says the same.
        first_rollout, first_report, _ = reports[0]
        first = first_report["rows"]["one_step_forks"]
        self.assertEqual((first["rows"], first["cases"], first_rollout["forks"]["totals"]["cases_with_a_better_branch"]), (1, 1, 1))
        self.assertGreater(first["row_weights"]["min"], 1.0)
        self.assertGreater(first_report["update"]["supervised_loss"][0], 0.0)


#: The deterrence arm's settings on the driver's stand-ins: the forks with the deterrence rows (every branch far
#: below a greedy episode that ends well, whatever the tiny model gives it), the dual clip and the cap.
STAND_IN_FORKS = {"enabled": True, "deterrence_weight": 0.5, "deterrence_min_prob": 0.0}
STAND_IN_UPDATE = {"learning_rate": 0.01, "carry_optimizer": True, "chunk_by": "group", "optimizer_steps": 2, "fresh_optimizer_steps": 1,
                   "clip_ratio": 0.2, "clip_reference": "sampler", "dual_clip_ratio": 3.0, "supervised_normalization": "groups",
                   "supervised_max_seq_logprob": -0.287682}


@unittest.skipIf(torch is None, "torch is not installed")
class PreemptionTests(unittest.TestCase):
    """Every job of the cell may be preempted.  An update with deterrence rows that is cut and started again ends at
    the adapter of the update that was not cut: the rows picked before the cut are the rows trained after it."""

    def test_a_cut_update_with_deterrence_rows_resumes_to_the_same_adapter(self) -> None:
        from psse_env.rl.test_update import _Preempted
        from research.minimal_env import test_rl_train as driver_tests
        from research.minimal_env.rl_train import iteration_dir

        if not driver_tests.ROOTS:
            driver_tests.setUpModule()
        tables, selections, cut_after = {}, {}, None
        for preempted in (False, True):
            holder: dict = {}
            with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins(holder) as rl:
                config = driver_tests._config(folder, forks=STAND_IN_FORKS, rows=driver_tests.FOCUS_ROWS, update=STAND_IN_UPDATE)
                # The first iteration's adapter repairs, so the second iteration's greedy episodes end well and its
                # forks find branches to deter.
                for phase in ("rollout", "update", "evaluate", "rollout"):
                    driver_tests._run(config, phase)
                out = iteration_dir(config, 1)
                if preempted:
                    holder["fail_after"] = cut_after
                    with self.assertRaises(_Preempted):
                        driver_tests._run(config, "update")
                    holder["fail_after"] = None
                    # The rows were picked and the first step landed before the cut.
                    self.assertTrue((out / "deterrence_selected.json").is_file())
                    self.assertEqual(json.loads((out / "update_checkpoint" / "state.json").read_text(encoding="utf-8"))["completed_chunks"], 1)
                    self.assertFalse((out / "adapter").exists())
                report = driver_tests._run(config, "update")
                deterrence = report["rows"]["fork_deterrence"]
                self.assertGreater(deterrence["rows"], 0)
                self.assertEqual(report["update"]["optimizer_steps"], 2)
                self.assertTrue(report["integrity"]["ok"], report["integrity"])
                self.assertEqual((report["update"]["resumed_from"] or {}).get("completed_chunks"), 1 if preempted else None)
                self.assertFalse((out / "update_checkpoint").exists())
                if not preempted:
                    # One pass of the model for every harmful branch that renders, when the rows are picked; then
                    # one a row.  The cut falls on the second row of the second step.
                    passes = deterrence["candidates"] - deterrence["missing_observation"] - deterrence["unrenderable"] \
                        - deterrence["prompt_over_the_input_limit"] - deterrence["prompt_truncated_rows_rejected"]
                    cut_after = passes + report["update"]["row_accounting"]["rows_per_step"][0] + 1
                tables[preempted] = torch.load(out / "adapter" / "weights.pt")["table"]
                selections[preempted] = json.loads((out / "deterrence_selected.json").read_text(encoding="utf-8"))
                start = torch.load(iteration_dir(config, 0) / "adapter" / "weights.pt")["table"]
        self.assertEqual(selections[True], selections[False])
        self.assertTrue(torch.allclose(tables[True], tables[False], atol=1e-7))
        self.assertFalse(torch.allclose(tables[True], start, atol=1e-4))


@unittest.skipIf(torch is None, "torch is not installed")
class StatusTests(unittest.TestCase):
    """The status script's readers on what the driver, the evaluation and the adoption write (with the stand-ins of
    the driver's own tests)."""

    def test_the_status_reader_reads_a_run_with_forks_deterrence_rows_and_a_skipped_evaluation(self) -> None:
        from research.minimal_env import adopt_evaluation
        from research.minimal_env import test_rl_train as driver_tests
        from research.minimal_env.rl_train import iteration_dir

        if not driver_tests.ROOTS:
            driver_tests.setUpModule()
        script = (CELL / "status_cell.sh").read_text(encoding="utf-8")
        self.assertIn(f"for run in {' '.join(sorted(RUNS, key=lambda run: (not run.endswith('_smoke'), list(RUNS).index(run))))}; do", script)
        reader = script[script.index("<<'PY'\n") + len("<<'PY'\n"):script.index("\nPY\n")]
        pass_reader = script[script.index("<<'PASSPY'\n") + len("<<'PASSPY'\n"):script.index("\nPASSPY\n")]
        with tempfile.TemporaryDirectory() as folder, driver_tests._stand_ins({}) as rl:
            # Forks with the deterrence rows and the dual clip.  The starting adapter claims every case, so the first
            # iteration has nothing to deter; the adapter it leaves repairs, and the second iteration's forks find
            # branches far below a greedy episode that ends well.
            config = driver_tests._config(folder, forks=STAND_IN_FORKS, rows=driver_tests.FOCUS_ROWS, evaluate_every=2, update=STAND_IN_UPDATE)
            with contextlib.redirect_stdout(io.StringIO()):
                for phase in ("rollout", "update", "evaluate", "rollout", "update", "evaluate"):
                    rl.run_phase(config, phase)
            # The dual clip's count is the clip check's.  The on-policy check holds a counter of the same name that
            # the update never fills, so the two are told apart here: the reader must show the clip check's.
            written = iteration_dir(config, 1) / "update_report.json"
            marked = json.loads(written.read_text(encoding="utf-8"))
            self.assertEqual((len(marked["update"]["clip_check"]), len(marked["update"]["on_policy_check"])), (2, 2))
            for step, (clip, on_policy) in enumerate(zip(marked["update"]["clip_check"], marked["update"]["on_policy_check"])):
                clip["dual_clipped_tokens"], on_policy["dual_clipped_tokens"] = 5 + 2 * step, 0
            written.write_text(json.dumps(marked), encoding="utf-8")
            printed = subprocess.run([sys.executable, "-", config.output_dir], input=reader, capture_output=True, text=True, check=False)
            # A run without a dual clip (the control) and an update without a clip check say so, not zero.
            for change, said in ((lambda update: update["settings"].update(dual_clip_ratio=None), "none (the run has no dual clip)"),
                                 (lambda update: update.update(clip_check=[]), "not recorded (the update holds no clip check)")):
                other = json.loads(json.dumps(marked))
                change(other["update"])
                written.write_text(json.dumps(other), encoding="utf-8")
                again = subprocess.run([sys.executable, "-", config.output_dir], input=reader, capture_output=True, text=True, check=False)
                self.assertEqual(again.returncode, 0, again.stderr)
                self.assertIn(f"update: tokens the dual clip took out of the gradient by step {said}", again.stdout)
            # A report written before the driver counted the beam's rows (every run stored on the cluster before the
            # run from the control) holds no such count: the reader leaves the line out and does not print None.
            older = json.loads(json.dumps(marked))
            for key in ("rows_from_the_beam", "rows_from_the_beam_at_an_earlier_state", "weight_of_rows_from_the_beam_at_an_earlier_state"):
                del older["rows"]["one_step_forks"][key]
            written.write_text(json.dumps(older), encoding="utf-8")
            uncounted = subprocess.run([sys.executable, "-", config.output_dir], input=reader, capture_output=True, text=True, check=False)
            written.write_text(json.dumps(marked), encoding="utf-8")
            # What the runs from stage B read, as the training pass and its closing job leave it under the cell's out.
            out = Path(folder) / "out"
            empty = subprocess.run([sys.executable, "-", str(out)], input=pass_reader, capture_output=True, text=True, check=False)
            ids = [root["execution"]["scenario_id"] for root in driver_tests.ROOTS]
            (out / "train_pass_stageb" / "episodes").mkdir(parents=True)
            (out / "train_pass_stageb" / "episodes" / "one.json").write_text("{}", encoding="utf-8")
            partial = subprocess.run([sys.executable, "-", str(out)], input=pass_reader, capture_output=True, text=True, check=False)
            (out / "train_pass_stageb" / "evaluation.json").write_text(json.dumps({
                "adapter": "the adapter of stage B", "episodes": [{"scenario_id": ids[0], "solved": True}, {"scenario_id": ids[1], "solved": False}]}),
                encoding="utf-8")
            reference = Path(folder) / "reference.json"
            reference.write_text(json.dumps({ids[0]: {"expert": True, "truth": True}, ids[1]: {"expert": False, "truth": False}}), encoding="utf-8")
            second = iteration_dir(config, 1)
            adopt_evaluation.adopt(second, suite=Path(config.development_suite), output_dir=out / "eval_dev300_stageb", reference=reference)
            full = subprocess.run([sys.executable, "-", str(out)], input=pass_reader, capture_output=True, text=True, check=False)
            report = json.loads((second / "update_report.json").read_text(encoding="utf-8"))
        self.assertEqual(printed.returncode, 0, printed.stderr)
        text = printed.stdout
        self.assertIn("at iteration 2, phase rollout;", text)
        first, later = text[text.index("--- iteration_000"):text.index("--- iteration_001")], text[text.index("--- iteration_001"):]
        self.assertRegex(first, r"forks: 2 of 2 cases; greedy episode unrepaired 2, one forced step repairs [12] of them; states 2, branches \d+ "
                                r'\{"ran": \d+\}; cases no branch can beat, not forked: 0')
        self.assertRegex(first, r"fork rows in the update: \d of \d kept branches in \d cases, by tool \{.*\}")
        # The beam's rows, counted by the driver (these stand-in forks decode no beam, so none), and no line for a
        # report without the count.
        for part in (first, later):
            self.assertIn("fork rows from the beam: 0, of them at an earlier state 0 (weight 0.0)", part)
        self.assertEqual(uncounted.returncode, 0, uncounted.stderr)
        self.assertIn("fork rows from the beam: 0, of them", uncounted.stdout[:uncounted.stdout.index("--- iteration_001")])
        self.assertNotIn("fork rows from the beam", uncounted.stdout[uncounted.stdout.index("--- iteration_001"):])
        self.assertRegex(first, r"deterrence rows in the update: 0 of 0 harmful branches; below the probability 0\.0: 0; by tool \{\}; weight 0\.5")
        self.assertRegex(first, r"update: 1 step\(s\) on \d+ rows in .* h; rows per step \[\d+\]")  # one step while the optimizer is new
        self.assertIn("update: tokens the dual clip took out of the gradient by step [0]", first)
        self.assertIn("update: mean |log ratio| to the sampler by step [", first)
        self.assertIn("integrity: ok True; failures []", first)
        self.assertIn("evaluation: skipped (the run evaluates every 2 iterations; the next evaluation is of iteration 1)", first)
        # The second iteration: the greedy episodes end well, harmful branches are found and rows are trained.
        deterrence = report["rows"]["fork_deterrence"]
        self.assertGreater(deterrence["rows"], 0)
        self.assertIn(f"deterrence rows in the update: {deterrence['rows']} of {deterrence['candidates']} harmful branches; "
                      f"below the probability 0.0: 0; by tool {json.dumps(deterrence['rows_by_tool'], sort_keys=True)}; weight 0.5; "
                      f"no stored observation 0, not rendered 0, over the input limit 0", later)
        self.assertRegex(later, r"update: 2 step\(s\) on \d+ rows")
        self.assertIn("update: tokens the dual clip took out of the gradient by step [5, 7]", later)
        self.assertIn("integrity: ok True; failures []", later)
        self.assertRegex(later, r"evaluation: cases 2, solved \d, ")
        self.assertRegex(later, r"solver calls: substation \d+, WLS \d+, parameter fits \d+, measurement repairs \d+")
        # The reader of what the runs from stage B read: before anything is there, mid-pass, and when both are written.
        self.assertEqual((empty.returncode, partial.returncode, full.returncode), (0, 0, 0), empty.stderr + partial.stderr + full.stderr)
        self.assertIn("training pass of stage B's adapter: not started", empty.stdout)
        self.assertIn("stage B's evaluation of the adapter, taken as the baseline: not written yet", empty.stdout)
        # What the accuracy arm reads and what the run from the control reads are listed beside it, each from folders
        # of its own.
        for printed_pass in (empty.stdout, partial.stdout, full.stdout):
            for whose in ("the first arm", "the control"):
                self.assertIn(f"training pass of {whose}'s adapter: not started", printed_pass)
                self.assertIn(f"{whose}'s evaluation of the adapter, taken as the baseline: not written yet", printed_pass)
        self.assertIn("training pass of stage B's adapter: 1 episodes written, no summary yet", partial.stdout)
        self.assertIn("training pass of stage B's adapter: 2 cases, repaired 1, left unrepaired 1; adapter the adapter of stage B", full.stdout)
        self.assertRegex(full.stdout, r"stage B's evaluation of the adapter, taken as the baseline: solved \d of 2 cases, \d of the 1 a truth-built "
                                      r"sequence repairs; adopted from .*iteration_001")


if __name__ == "__main__":
    unittest.main()
