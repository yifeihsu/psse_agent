"""The prompt-format experiment's cell: its comparison, its scripts' wiring, and that it writes into no other cell.

The submission script is run here against stand-ins for ``sbatch``, ``squeue`` and ``git`` (under Git Bash or a
POSIX shell; skipped where neither is found), so the dependencies between its jobs are tested before the cluster
sees them.  Nothing here talks to the cluster.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CELL = Path(__file__).resolve().parent
REPO = CELL.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CELL))

import compare_arms  # noqa: E402

WORK = "/scratch/yx3882/sft_v22_format_20261226"
V21_CELL = REPO / "research" / "hpc" / "minimal_v2_1_sft_20261220"
SCRIPTS = ("cell.env", "stage_rows.sbatch", "stage_train.sbatch", "stage_seal.sbatch", "stage_eval.sbatch", "submit_cell.sh",
           "status_cell.sh", "deploy_from_windows.sh")


def _bash() -> str | None:
    """A POSIX shell that reads Windows paths (Git Bash), or the system's; never the WSL launcher."""
    if os.name != "nt":
        return shutil.which("bash")
    for candidate in (os.environ.get("GIT_BASH"), r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


BASH = _bash()


class Comparison(unittest.TestCase):
    def test_the_exact_test_and_what_it_can_see(self) -> None:
        self.assertIsNone(compare_arms.mcnemar(0, 0))
        self.assertEqual(compare_arms.mcnemar(3, 3), 1.0)
        self.assertAlmostEqual(compare_arms.mcnemar(6, 0), 2 / 64)
        self.assertAlmostEqual(compare_arms.mcnemar(1, 7), 2 * 9 / 256)
        self.assertEqual(compare_arms.smallest_visible_difference(128), 6)
        self.assertEqual(compare_arms.smallest_visible_difference(4), 5)   # four cases cannot show anything

    def test_the_seconds_of_a_step_leave_out_starts_and_validations(self) -> None:
        def sampled(start: float, end: float, appear: dict[float, int], found: int) -> list[tuple[float, int]]:
            """One sample every 20 seconds, as the job writes them: the newest checkpoint at that moment."""
            out, moment = [], start
            while moment <= end:
                out.append((moment, max([found] + [step for at, step in appear.items() if at <= moment])))
                moment += 20.0
            return out

        # The start finds checkpoint 96 (not timed).  104, 112 and 120 appear 360 s apart: 45 s a step.  128 comes
        # after a validation and is left out; 128 -> 136 is timed again.
        samples = sampled(0.0, 2300.0, {400.0: 104, 760.0: 112, 1120.0: 120, 1900.0: 128, 2260.0: 136}, found=96)
        # A new start after a preemption finds 136: 136 -> 144 is not timed, 144 -> 152 is.
        samples += sampled(9000.0, 9800.0, {9400.0: 144, 9760.0: 152}, found=136)
        values = compare_arms.step_seconds(samples, save_steps=8, eval_steps=128)
        self.assertEqual(values, [45.0, 45.0, 45.0, 45.0])
        self.assertEqual(compare_arms.step_seconds([], save_steps=8, eval_steps=128), [])

    def _tree(self, folder: Path, solved: dict[str, dict[str, set[str]]]) -> None:
        cases = {f"r0_{k:02d}": family for k, family in enumerate(["cb2_split"] * 6 + ["control_rx"] * 3 + ["hif_harmonic"] * 3)}
        for index, arm in enumerate(compare_arms.ARMS):
            training = folder / "out" / f"pilot_{arm}" / "training"
            training.mkdir(parents=True)
            history = [{"step": step, "loss": 0.5 - 0.001 * step, "mean_token_accuracy": 0.9, "num_tokens": step * (52000 - 15000 * index)}
                       for step in range(1, 385)]
            history += [{"step": step, "eval_loss": 0.2 - 0.0001 * step - 0.01 * index} for step in (128, 256, 384)]
            (training / "trainer_state.json").write_text(json.dumps({"global_step": 384, "max_steps": 11514, "save_steps": 8,
                                                                     "eval_steps": 128, "log_history": history}), encoding="utf-8")
            (folder / "out" / f"pilot_{arm}" / "pilot.done").write_text(json.dumps({"arm": arm, "attention": "stock", "source_commit": "abc"}),
                                                                        encoding="utf-8")
            logs = folder / "logs"
            logs.mkdir(exist_ok=True)
            seconds = 45 - 15 * index
            (logs / f"progress-train-pilot-{arm}-77.csv").write_text(
                "".join(f"{1000 + 20 * k},{8 * (20 * k // (8 * seconds))}\n" for k in range(200)), encoding="utf-8")
            for name, by_arm in solved.items():
                episodes = [{"scenario_id": case, "class": family, "solved": case in by_arm[arm]} for case, family in cases.items()]
                payload = {"settings": {"prompt_format": arm} if arm != "classic" else {},
                           "summary": {"totals": {"cases": len(cases), "solved": len(by_arm[arm]), "strict_solved": len(by_arm[arm]),
                                                  "false_resolved": 1, "prompt_limit": 0, "damaged_healthy_objects": 2, "tool_errors": 3},
                                       "mean_actions": 5.5, "prompt_tokens": {"median": 11000 - 3000 * index}},
                           "episodes": episodes}
                target = folder / "out" / f"eval_{name}_{arm}"
                target.mkdir(parents=True)
                (target / "evaluation.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_the_arms_are_paired_case_by_case(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            classic = {"r0_00", "r0_01", "r0_02", "r0_06", "r0_09"}
            compact = {"r0_00", "r0_01", "r0_03", "r0_04", "r0_06", "r0_07", "r0_09"}
            self._tree(folder, {"panel128": {"classic": classic, "compact_v1": compact}})
            result = compare_arms.compare(folder / "out", folder / "logs")
            self.assertFalse(result["complete"])                    # two evaluations are not there
            pairs = result["evaluations"]["panel128"]["paired"]
            self.assertEqual({key: pairs["all"][key] for key in ("cases", "both", "classic_only", "compact_only", "neither", "net_for_compact")},
                             {"cases": 12, "both": 4, "classic_only": 1, "compact_only": 3, "neither": 4, "net_for_compact": 2})
            self.assertAlmostEqual(pairs["all"]["exact_two_sided_p"], 2 * 5 / 16)
            self.assertEqual((pairs["conventional compound"]["cases"], pairs["conventional compound"]["classic_only"],
                              pairs["conventional compound"]["compact_only"]), (6, 1, 2))
            self.assertEqual(pairs["with a disturbance"]["both"], 1)
            self.assertEqual((pairs["classic_only_cases"], pairs["compact_only_cases"]), (["r0_02"], ["r0_03", "r0_04", "r0_07"]))
            self.assertIsNone(result["evaluations"]["old300"]["classic"])
            training = result["training"]
            self.assertEqual((training["classic"]["tokens_per_step"], training["compact_v1"]["tokens_per_step"]), (52000, 37000))
            self.assertEqual(training["tokens_per_step_ratio"], round(37000 / 52000, 4))
            self.assertEqual((training["classic"]["seconds_per_step"]["median"], training["compact_v1"]["seconds_per_step"]["median"]), (45.0, 30.0))
            self.assertEqual(training["classic"]["validation_loss"]["384"], 0.2 - 0.0384)
            text = compare_arms.markdown(result)
            self.assertIn("**Not complete.**", text)
            self.assertIn("| all | 12 | 4 | 1 | 3 | 4 | 0.625 | 6 |", text)
            self.assertEqual(compare_arms.main(["--out", str(folder / "out")]), 0)
            self.assertEqual(json.loads((folder / "out" / "comparison" / "comparison.json").read_text(encoding="utf-8")), json.loads(json.dumps(result)))

    def test_an_evaluation_in_the_wrong_format_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self._tree(folder, {"panel128": {"classic": set(), "compact_v1": set()}})
            path = folder / "out" / "eval_panel128_compact_v1" / "evaluation.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["settings"] = {}
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "prompted in classic"):
                compare_arms.compare(folder / "out", folder / "logs")

    def test_the_class_groups(self) -> None:
        self.assertEqual(compare_arms.class_group("rx_cb_meter"), "conventional compound")
        self.assertEqual(compare_arms.class_group("control_cb"), "conventional single and clean")
        self.assertEqual(compare_arms.class_group("no_error"), "conventional single and clean")
        self.assertEqual(compare_arms.class_group("rx_hif_distant"), "with a disturbance")
        self.assertEqual(compare_arms.class_group("meter_unbalance"), "with a disturbance")


class Scripts(unittest.TestCase):
    def text(self, name: str) -> str:
        return (CELL / name).read_text(encoding="utf-8")

    def test_the_files_are_there_with_unix_line_ends(self) -> None:
        for name in SCRIPTS + ("compare_arms.py", "expected_rows.json", "README.md"):
            data = (CELL / name).read_bytes()
            self.assertTrue(data, name)
            self.assertNotIn(b"\r\n", data, name)

    def test_only_this_cells_folder_is_written(self) -> None:
        other = re.compile(r"/scratch/yx3882/[A-Za-z0-9_.-]+")
        # Read by this cell and never written: the conda environment and the model cache, the SFT-v2.1 rows, the two
        # evaluation suites, and (deploy only) the checkout the new clone is made from.
        read_only = {"/scratch/yx3882/.conda", "/scratch/yx3882/.cache", "/scratch/yx3882/minimal_v2_1_sft_20261220",
                     "/scratch/yx3882/v2_probe_20261214", "/scratch/yx3882/compound_rl_20261107"}
        for name in SCRIPTS:
            for found in other.findall(self.text(name)):
                self.assertIn(found, read_only | {WORK}, f"{name} names {found}")
        for name in ("stage_rows.sbatch", "stage_train.sbatch", "stage_seal.sbatch", "stage_eval.sbatch", "submit_cell.sh", "status_cell.sh"):
            self.assertIn(f"WORK={WORK}\n", self.text(name), name)
        # Every write goes under the cell's own variables.
        for name in ("stage_rows.sbatch", "stage_train.sbatch", "stage_eval.sbatch"):
            for line in self.text(name).splitlines():
                for target in re.findall(r"(?:>>?|tee|mkdir -p|rm -r?f|mv -f)\s+\"?(\$[A-Z_]+)", line):
                    self.assertIn(target, {"$LOGS", "$OUT", "$ROWS", "$TRAIN_DIR", "$STAGE_DIR", "$EVAL_DIR", "$FAIL_MARKER",
                                           "$PROGRESS_CSV", "$RECEIPT"}, f"{name}: {line.strip()}")

    def test_the_trainer_is_called_as_the_v2_1_base_pass_calls_it(self) -> None:
        def options(text: str, start: str, end: str) -> dict[str, str]:
            block = text[text.index(start):]
            block = block[: block.index(end)]
            found: dict[str, str] = {}
            for line in block.splitlines():
                match = re.match(r"\s+(--[a-z0-9-]+)(?:\s+([^\s\\]\S*))?\s*\\?$", line)
                if match:
                    found[match.group(1)] = (match.group(2) or "").strip('"')
            return found

        theirs = options((V21_CELL / "stage_train.sbatch").read_text(encoding="utf-8"), '"${TRAIN_COMMAND[@]}" \\', '"$@"')
        ours = options(self.text("stage_train.sbatch"), 'torchrun" --standalone', '"${resume_args[@]}"')
        # What the SFT-v2.1 pass passes through variables, as its base pass on two cards resolves them (its cell.env).
        theirs.update({"--no-load-in-4bit": "", "--optimizer": "adamw_torch_fused", "--tf32": "", "--bf16-full-eval": ""})
        different = {key: (theirs.get(key), ours.get(key)) for key in sorted(set(theirs) | set(ours)) if theirs.get(key) != ours.get(key)}
        self.assertEqual(different, {
            "--learning-rate": ("$START_LEARNING_RATE", "$SFT_LEARNING_RATE"),   # 1e-4 from the base model in both
            "--max-steps": ("$target_steps", "$PASS_STEPS"),                      # the whole pass; the stop is the variable below
            "--output-dir": ("$target_dir", "$TRAIN_DIR"),
            "--reload-canary-pool": (None, "8"),                                  # the reload check may try eight rows
            "--run-name": ("$SFT_RUN_NAME-$MODE-$START_NAME", "$SFT_RUN_NAME-$MODE-$ARM"),
        })
        env = self.text("cell.env")
        theirs_env = (V21_CELL / "cell.env").read_text(encoding="utf-8")
        for setting in ("SFT_SEED=20261107", "TRAIN_MAX_LENGTH=32768", "SFT_KEEP_NEWEST=4", "MODEL_CHOICE=12b", "ENV_CONTRACT=minimal_env_v2",
                        "EVAL_MAX_ACTIONS=16", "EVAL_TABLE_VERSIONS=2", "export PYTHONHASHSEED=0"):
            self.assertIn(setting, env)
            self.assertIn(setting, theirs_env)
        self.assertIn("SFT_LEARNING_RATE=1e-4", env)
        self.assertIn("SFT_LEARNING_RATE_BASE=1e-4", theirs_env)
        train = self.text("stage_train.sbatch")
        self.assertIn("export PSSE_SFT_STOP_AFTER_STEP=$STOP_STEP", train)
        self.assertNotIn("--publish-best-eval-checkpoint", train)   # the adapter evaluated is the one after the last step
        self.assertIn('--prompt-format "$ARM_FORMAT"', self.text("stage_eval.sbatch"))

    def test_gpu_jobs_ask_for_the_wide_pool_and_may_be_preempted(self) -> None:
        for name in ("stage_train.sbatch", "stage_eval.sbatch"):
            text = self.text(name)
            self.assertIn("#SBATCH --constraint=a100|h100|h200|rtx6000|b200\n", text)
            self.assertIn("#SBATCH --comment=preemption=yes;requeue=true\n", text)
            self.assertIn("#SBATCH --account=torch_pr_627_general\n", text)
            self.assertNotIn("--partition", text)
        for name in ("stage_rows.sbatch", "stage_seal.sbatch"):
            self.assertNotIn("--gres", self.text(name))

    def test_the_expected_rows_are_the_local_build(self) -> None:
        expected = json.loads(self.text("expected_rows.json"))
        self.assertEqual(expected["selection"]["kept"], expected["selection"]["protected"] + expected["selection"]["restored"] + expected["selection"]["copies"])
        for both in expected["files"].values():
            self.assertEqual(both["classic"]["rows"], both["compact_v1"]["rows"])
        manifest = REPO / "output" / "sft_v22_format_20261226" / "rows" / "manifest.json"
        if not manifest.is_file():
            self.skipTest("no local build of the rows here")
        built = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(built["source"]["train"]["sha256"], expected["source"]["train_sha256"])
        self.assertEqual({part: built["selection"]["rows"][part] for part in ("protected", "restored", "copies", "kept")},
                         {part: expected["selection"][part] for part in ("protected", "restored", "copies", "kept")})
        for name, both in expected["files"].items():
            for arm, want in both.items():
                self.assertEqual((built["files"][name][arm]["rows"], built["files"][name][arm]["sha256"]), (want["rows"], want["sha256"]), (name, arm))


def sandbox(folder: Path) -> Path:
    """A copy of the cell under ``folder/work`` with its work directory moved there, and stand-ins for the cluster's commands."""
    work = folder / "work"
    cell = work / "source" / "research" / "hpc" / "sft_v22_format_20261226"
    if cell.is_dir():
        return cell
    cell.mkdir(parents=True)
    for name in SCRIPTS:
        text = (CELL / name).read_text(encoding="utf-8").replace(WORK, work.as_posix())
        (cell / name).write_text(text, encoding="utf-8", newline="\n")
    stubs = folder / "bin"
    stubs.mkdir()
    log = (folder / "sbatch.log").as_posix()
    (stubs / "sbatch").write_text(
        "#!/usr/bin/env bash\nname=; for a in \"$@\"; do case \"$a\" in --job-name=*) name=${a#--job-name=};; esac; done\n"
        f"id=$(( 5000 + $(wc -l < {log} 2>/dev/null || echo 0) ))\n"
        f"printf '%s\\t%s\\t%s\\n' \"$id\" \"$name\" \"$*\" >> {log}\necho \"$id\"\n", encoding="utf-8", newline="\n")
    (stubs / "squeue").write_text(
        "#!/usr/bin/env bash\nname=; while (( $# )); do case \"$1\" in -n) name=$2; shift;; esac; shift; done\n"
        f"[[ -n \"$name\" && -s {log} ]] && awk -F'\\t' -v n=\"$name\" '$2 == n {{print $1}}' {log}\nexit 0\n",
        encoding="utf-8", newline="\n")
    (stubs / "git").write_text("#!/usr/bin/env bash\necho abc1234\n", encoding="utf-8", newline="\n")
    source_rows = folder / "v21_rows"
    source_rows.mkdir()
    (source_rows / "train.jsonl").write_text("{}\n", encoding="utf-8")
    suites = folder / "suites"
    suites.mkdir()
    for name in ("panel.json", "old300.json"):
        (suites / name).write_text("[]\n", encoding="utf-8")
    return cell


def stub_path(folder: Path) -> str:
    """Shell text that puts the stand-ins first on PATH (as a POSIX path where the shell is Git Bash)."""
    stubs = (folder / "bin").as_posix()
    return f'stubs=$(cygpath -u "{stubs}" 2>/dev/null || echo "{stubs}"); export PATH="$stubs:$PATH" USER=tester;'


@unittest.skipIf(BASH is None, "no POSIX shell that reads this system's paths")
class Stages(unittest.TestCase):
    """The job scripts up to where they need a card: the settings load, the arm resolves, a finished stage is left alone."""

    def run_stage(self, folder: Path, name: str, **env: str) -> subprocess.CompletedProcess:
        cell = sandbox(folder)
        exports = "".join(f'export {key}="{value}"; ' for key, value in env.items())
        return subprocess.run([BASH, "-c", f'{stub_path(folder)} {exports} bash "{(cell / name).as_posix()}"'],
                              capture_output=True, text=True, timeout=120)

    def test_the_seal_follows_the_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            missing = self.run_stage(folder, "stage_seal.sbatch", FMT_ARM="classic")
            self.assertEqual(missing.returncode, 1, missing.stderr)
            self.assertIn("ended without a receipt", missing.stderr)
            pilot = folder / "work" / "out" / "pilot_classic"
            pilot.mkdir(parents=True)
            (pilot / "pilot.done").write_text('{"arm": "classic"}\n', encoding="utf-8")
            done = self.run_stage(folder, "stage_seal.sbatch", FMT_ARM="classic")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("fmt22-seal-classic-complete", done.stdout)
            unknown = self.run_stage(folder, "stage_seal.sbatch", FMT_ARM="shorter")
            self.assertNotEqual(unknown.returncode, 0)
            self.assertIn("FMT_ARM must be one of classic compact_v1", unknown.stderr)

    def test_a_training_link_leaves_a_finished_or_failed_pilot_alone(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            out = folder / "work" / "out"
            (out / "pilot_compact_v1").mkdir(parents=True)
            (out / "pilot_compact_v1" / "pilot.done").write_text("{}\n", encoding="utf-8")
            done = self.run_stage(folder, "stage_train.sbatch", FMT_ARM="compact_v1")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("prompt format compact_v1", done.stdout)
            self.assertIn("fmt22-train-pilot-compact_v1-complete", done.stdout)
            (out / "smoke_classic").mkdir(parents=True)
            (out / "smoke_classic" / "pilot.failed").write_text("trainer exit 1\n", encoding="utf-8")
            failed = self.run_stage(folder, "stage_train.sbatch", FMT_ARM="classic", FMT_MODE="smoke")
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn("an earlier link failed (trainer exit 1)", failed.stderr)
            rows = self.run_stage(folder, "stage_train.sbatch", FMT_ARM="classic")
            self.assertEqual(rows.returncode, 2, rows.stderr)
            self.assertIn("run the rows stage first", rows.stderr)
            mode = self.run_stage(folder, "stage_train.sbatch", FMT_ARM="classic", FMT_MODE="full")
            self.assertEqual(mode.returncode, 2)
            self.assertIn("FMT_MODE must be pilot or smoke", mode.stderr)

    def test_an_evaluation_waits_for_the_pilots_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            early = self.run_stage(folder, "stage_eval.sbatch", FMT_ARM="classic", EVAL_NAME="old300")
            self.assertEqual(early.returncode, 2, early.stderr)
            self.assertIn("that pilot has not finished", early.stderr)
            unknown = self.run_stage(folder, "stage_eval.sbatch", FMT_ARM="classic", EVAL_NAME="dev")
            self.assertEqual(unknown.returncode, 2)
            self.assertIn("EVAL_NAME must be one of panel128 panel128_forced_spectra old300", unknown.stderr)


@unittest.skipIf(BASH is None, "no POSIX shell that reads this system's paths")
class Submission(unittest.TestCase):
    """``submit_cell.sh`` against stand-ins: which jobs it submits, and what each waits for."""

    def run_submit(self, folder: Path, *arguments: str, env: dict[str, str] | None = None) -> list[dict[str, str]]:
        cell = sandbox(folder)
        log_path = folder / "sbatch.log"
        before = len(log_path.read_text(encoding="utf-8").splitlines()) if log_path.is_file() else 0
        script = (f'{stub_path(folder)} export ROWS_SOURCE="{(folder / "v21_rows").as_posix()}" '
                  f'PANEL128_SUITE="{(folder / "suites" / "panel.json").as_posix()}" OLD300_SUITE="{(folder / "suites" / "old300.json").as_posix()}"; '
                  + "".join(f'export {key}="{value}"; ' for key, value in (env or {}).items())
                  + f'bash "{(cell / "submit_cell.sh").as_posix()}" ' + " ".join(arguments))
        done = subprocess.run([BASH, "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        jobs = []
        for line in log_path.read_text(encoding="utf-8").splitlines()[before:]:
            job, name, options = line.split("\t")
            dependency = re.search(r"--dependency=(\S+)", options)
            exports = re.search(r"--export=(\S+)", options)
            jobs.append({"id": job, "name": name, "after": dependency.group(1) if dependency else "", "exports": exports.group(1),
                         "script": options.split()[-1].rsplit("/", 1)[-1], "options": options})
        return jobs

    def test_everything_from_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            jobs = self.run_submit(Path(name), "all", "2")
            by_name: dict[str, list[dict[str, str]]] = {}
            for job in jobs:
                by_name.setdefault(job["name"], []).append(job)
            rows, = by_name["fmt22-rows"]
            self.assertEqual((rows["after"], rows["script"]), ("", "stage_rows.sbatch"))
            self.assertEqual(len(jobs), 1 + 2 * (1 + 2 + 1 + 3))
            for arm in ("classic", "compact_v1"):
                smoke, = by_name[f"fmt22-smoke-{arm}"]
                self.assertEqual((smoke["after"], smoke["exports"], smoke["script"]),
                                 (f"afterok:{rows['id']}", f"ALL,FMT_ARM={arm},FMT_MODE=smoke", "stage_train.sbatch"))
                first, second = by_name[f"fmt22-train-{arm}"]
                self.assertEqual(first["after"], f"afterok:{rows['id']}:{smoke['id']}")
                self.assertEqual(second["after"], f"afterany:{first['id']}")
                for link in (first, second):
                    self.assertEqual(link["exports"], f"ALL,FMT_ARM={arm},FMT_MODE=pilot")
                    for option in ("--time=12:00:00", "--time-min=02:00:00", "--mem=224G", "--cpus-per-task=8"):
                        self.assertIn(option, link["options"])
                seal, = by_name[f"fmt22-seal-{arm}"]
                self.assertEqual((seal["after"], seal["script"]), (f"afterany:{second['id']}", "stage_seal.sbatch"))
                for evaluation in ("panel128", "panel128_forced_spectra", "old300"):
                    job, = by_name[f"fmt22-eval-{evaluation}-{arm}"]
                    self.assertEqual((job["after"], job["exports"], job["script"]),
                                     (f"afterok:{seal['id']}", f"ALL,FMT_ARM={arm},EVAL_NAME={evaluation}", "stage_eval.sbatch"))
            # A second call finds the jobs queued and refuses to double them.
            again = subprocess.run([BASH, "-c", f'{stub_path(Path(name))} '
                                                f'bash "{(Path(name) / "work/source/research/hpc/sft_v22_format_20261226/submit_cell.sh").as_posix()}" pilot'],
                                   capture_output=True, text=True, timeout=120)
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("already queued", again.stderr)

    def test_a_pilot_after_the_rows_and_the_smoke_waits_for_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self.run_submit(folder, "rows")
            out = folder / "work" / "out"
            for arm in ("classic", "compact_v1"):
                (out / f"row_gate_{arm}.json").write_text("{}\n", encoding="utf-8")
                (out / f"smoke_{arm}").mkdir(parents=True)
                (out / f"smoke_{arm}" / "pilot.done").write_text("{}\n", encoding="utf-8")
            jobs = self.run_submit(folder, "pilot", "3", env={"FMT_ARMS": "compact_v1", "FMT_NO_EVAL": "1", "PILOT_STEPS": "768"})
            self.assertEqual([job["name"] for job in jobs], ["fmt22-train-compact_v1"] * 3 + ["fmt22-seal-compact_v1"])
            self.assertEqual([job["after"] for job in jobs], ["", f"afterany:{jobs[0]['id']}", f"afterany:{jobs[1]['id']}", f"afterany:{jobs[2]['id']}"])
            record = (folder / "work" / "submitted_jobs.txt").read_text(encoding="utf-8")
            self.assertIn("fmt22-train-compact_v1 steps=768", record)
            # With the pilot's receipt in place the evaluations wait for nothing either.
            (out / "pilot_compact_v1" / "pilot.done").write_text("{}\n", encoding="utf-8")
            (folder / "sbatch.log").write_text("", encoding="utf-8")
            evaluations = self.run_submit(folder, "eval", env={"FMT_ARMS": "compact_v1"})
            self.assertEqual([(job["name"], job["after"]) for job in evaluations],
                             [(f"fmt22-eval-{evaluation}-compact_v1", "") for evaluation in ("panel128", "panel128_forced_spectra", "old300")])


if __name__ == "__main__":
    unittest.main()
