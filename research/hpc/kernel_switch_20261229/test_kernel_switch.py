"""The change of the attention kernel of the SFT-v2.2 passes: the rehearsal's report and job script, the switch job,
and the pass cell's own link script across the change, all against that cell's stand-ins.

Nothing here talks to the cluster or loads a model.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SWITCH = "/scratch/yx3882/kernel_switch_20261229"
PASS_WORK = "/scratch/yx3882/sft_v22_20261228"
FILES = ("stage_rehearsal.sbatch", "stage_switch.sbatch", "set_pass_kernel.sh", "submit_rehearsal.sh", "submit_switch.sh",
         "deploy_from_windows.sh", "rehearsal_report.py")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rehearsal_report = _load("kernel_switch_rehearsal_report", HERE / "rehearsal_report.py")
pass_cell = _load("sft_v22_test_cell_for_kernel_switch", REPO / "research" / "hpc" / "sft_v22_20261228" / "test_cell.py")


def _needs_torch(test: unittest.TestCase) -> None:
    try:
        import safetensors.torch  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - the stand-in trainer writes real checkpoint files
        test.skipTest(f"needs torch and safetensors: {exc}")


def stand_in_trainer(*, cards: int) -> str:
    """The pass cell's trainer stand-in with what the change is read from: an optimizer that counts its steps (from
    zero again with STAND_IN_FRESH_OPTIMIZER), an end before the stop (STAND_IN_CUT_AT, as a link out of time), and
    a failure with one kernel (STAND_IN_FAIL_ON_KERNEL)."""
    text = pass_cell.PYTHON_TRAINER
    replacements = [
        ('"state": {}}, folder / "optimizer.pt")',
         '"state": {0: {"step": torch.tensor(float(step - (start if os.environ.get("STAND_IN_FRESH_OPTIMIZER") else 0)))}}}, folder / "optimizer.pt")'),
        ("        checkpoint(step)\n",
         '        checkpoint(step)\n    if os.environ.get("STAND_IN_CUT_AT") == str(step):\n        sys.exit(143)\n'),
        ("began = time.time()\n",
         'began = time.time()\nif os.environ.get("STAND_IN_FAIL_ON_KERNEL") == kernel:\n    sys.exit(7)\n'),
    ]
    if cards == 1:
        replacements.append(("    for rank in (0, 1):\n        torch.save({\"python\": rank}, folder / f\"rng_state_{rank}.pth\")\n",
                             "    torch.save({\"python\": 0}, folder / \"rng_state.pth\")\n"))
    for old, new in replacements:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def install(folder: Path, *, cards: int) -> Path:
    """This cell's files in a copy of the sandbox's source, as its own folder, and the stand-in trainer behind a
    launcher that notes how it was called."""
    work, switch = folder / "work", folder / "switch"
    shutil.copytree(work / "source", switch / "source")
    cell = switch / "source" / "research" / "hpc" / "kernel_switch_20261229"
    cell.mkdir(parents=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8").replace(SWITCH, switch.as_posix()).replace(PASS_WORK, work.as_posix())
        (cell / name).write_text(text, encoding="utf-8", newline="\n")
    stack_bin = folder / "stack" / "venv" / "bin"
    (stack_bin / "python_trainer.py").write_text(stand_in_trainer(cards=cards), encoding="utf-8", newline="\n")
    calls = (folder / "calls.log").as_posix()
    (stack_bin / "torchrun").write_text(
        f'#!/usr/bin/env bash\noptions=; while [[ "$1" == --* ]]; do options+=" $1"; shift; done\n'
        f'echo "launcher$options $1" >> "{calls}"\nshift\nexport STAND_IN_CALLS="{calls}"\n'
        f'exec "{(stack_bin / "python").as_posix()}" "{(stack_bin / "python_trainer.py").as_posix()}" "$@"\n', encoding="utf-8", newline="\n")
    return cell


def rehearsal_sandbox(folder: Path) -> Path:
    """The pass cell's smoke sandbox with the smoke's rows of the main arm, and this cell beside it on one card."""
    pass_cell.smoke_sandbox(folder)
    rows = folder / "work" / "out" / "smoke" / "rows_compact_v1"
    rows.mkdir(parents=True)
    line = json.dumps({"metadata": {"protocol": "minimal_env_v2", "prompt_format": "compact_v1"}}) + "\n"
    (rows / "train.jsonl").write_text(line * 32, encoding="utf-8", newline="\n")
    (rows / "validation.jsonl").write_text(line * 8, encoding="utf-8", newline="\n")
    return install(folder, cards=1)


def pass_sandbox(folder: Path) -> Path:
    """The pass cell's sandbox as a pass of 32 steps on two cards, with this cell beside it."""
    cell = pass_cell.smoke_sandbox(folder)
    settings = cell / "cell.env"
    text = settings.read_text(encoding="utf-8")
    for old, new in (("PASS_STEPS=1600\n", "PASS_STEPS=32\n"), ("TRAIN_ROWS_EXPECTED=6400\n", "TRAIN_ROWS_EXPECTED=128\n")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    settings.write_text(text, encoding="utf-8", newline="\n")
    for arm in ("classic", "compact_v1"):
        line = json.dumps({"metadata": {"protocol": "minimal_env_v2", **({"prompt_format": arm} if arm != "classic" else {})}}) + "\n"
        (folder / "work" / "data" / "rows" / arm / "train.jsonl").write_text(line * 128, encoding="utf-8")
    return install(folder, cards=2)


def _phase(folder: Path, name: str, kernel: str, first_step: int, stop: int, *, losses: list[float] | None = None, ok: bool = True,
           rate_from: int | None = None, calls: dict | None = None, reload_passed: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    own = list(range(first_step, stop + 1))
    losses = losses or [1.0 + step / 100 for step in own]
    offset = first_step if rate_from is None else rate_from
    steps = [{"step": step, "loss": loss, "grad_norm": 40.0 + step, "learning_rate": (offset + index - 1) * 7.8125e-07, "seconds": 30.0}
             for index, (step, loss) in enumerate(zip(own, losses))]
    (folder / f"phase_{name}.json").write_text(json.dumps({
        "ok": ok, "exit_code": 0, "kernel": kernel, "first_step": first_step, "stop": stop, "reached_step": stop, "steps": steps,
        "validation_loss": {str(stop): 1.1}, "seconds_per_step_median": 30.0, "peak_card_mib": {"0": 40000.0},
        "kernel_calls": calls if calls is not None else ({"windowed": 320, "stock": 64} if kernel == "sdpa_windowed" else None),
        "adapter_written": True, "reload_check_passed": reload_passed}), encoding="utf-8")


def _optimizer(checkpoint: Path, step: int) -> None:
    import torch

    checkpoint.mkdir(parents=True, exist_ok=True)
    torch.save({"param_groups": [{"betas": (0.9, 0.99)}], "state": {0: {"step": torch.tensor(float(step))}, 1: {"step": torch.tensor(float(step))}}},
               checkpoint / "optimizer.pt")


class Report(unittest.TestCase):
    def rehearsed(self, out: Path, **resumed) -> None:
        _phase(out / "switched", "first", "stock", 1, 4)
        _phase(out / "switched", "resumed", "sdpa_windowed", 5, 8, **resumed)
        _phase(out / "reference", "reference", "stock", 5, 8)
        (out / "kernel_selfcheck.txt").write_text("self-check passed\n", encoding="utf-8")
        (out / "pass_kernel.txt").write_text("sdpa_windowed\n", encoding="utf-8")
        (out / "cards.txt").write_text("0, Stand-in card, 97887 MiB\n", encoding="utf-8")
        _optimizer(out / "switched" / "training" / "checkpoint-4", 4)
        _optimizer(out / "switched" / "training" / "checkpoint-8", 8)
        _optimizer(out / "reference" / "training" / "checkpoint-8", 8)

    def failed(self, out: Path) -> list[str]:
        self.assertEqual(rehearsal_report.main([str(out)]), 0)
        result = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(result["passed"], (out / "rehearsal.ok").is_file())
        return [entry["check"] for entry in result["checks"] if not entry["holds"]]

    def test_a_change_that_went_through(self) -> None:
        _needs_torch(self)
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            self.rehearsed(out, losses=[1.05, 1.07, 1.06, 1.20])
            smoke = out / "smoke"
            _phase(smoke / "compact_v1_stock", "stock", "stock", 1, 8)
            self.assertEqual(rehearsal_report.main([str(out), "--smoke", str(smoke)]), 0)
            result = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(result["passed"], result["checks"])
            self.assertEqual(len(result["checks"]), 9)
            self.assertEqual(result["adam_steps"], {"at the change": [4], "after the windowed steps": [8], "after the reference's steps": [8]})
            self.assertEqual(result["loss_gap"], {"5": 0.0, "6": 0.01, "7": 0.01, "8": 0.12})
            self.assertIn("every check of the rehearsal holds", (out / "rehearsal.ok").read_text(encoding="utf-8"))
            text = (out / "report.md").read_text(encoding="utf-8")
            for expected in ("## Mechanics: every check holds", "## Loss of a step", "## Gradient norm before clipping",
                             "| 8 |  | 1.200000 | 1.080000 | 0.1200 | 1.080000 |", "| next start | sdpa_windowed | 5 to 8 | 3.125e-06 |",
                             "smoke, two cards: stock", "Card: 0, Stand-in card, 97887 MiB."):
                self.assertIn(expected, text)

    def test_what_takes_the_marker_away(self) -> None:
        _needs_torch(self)
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            # The next start trained with the stock kernel after all: no call was computed over the window.
            self.rehearsed(out, calls={})
            self.assertEqual(self.failed(out), ["that start computed its sliding layers with the windowed kernel, the one the kernel file names"])
            # ... or the kernel file was not the one that named it.
            self.rehearsed(out)
            (out / "pass_kernel.txt").write_text("stock\n", encoding="utf-8")
            self.assertEqual(self.failed(out), ["that start computed its sliding layers with the windowed kernel, the one the kernel file names"])
            # An optimizer that started again: its count is the steps since the change.
            self.rehearsed(out)
            _optimizer(out / "switched" / "training" / "checkpoint-8", 4)
            self.assertEqual(self.failed(out), ["Adam's state was carried over the change (its step count is the pass's)"])
            # A schedule that started again.
            self.rehearsed(out, rate_from=1)
            self.assertEqual(self.failed(out), ["the learning rate goes on along the schedule"])
            # A loss far from the reference's, and a reload check that did not pass.
            self.rehearsed(out, losses=[1.05, 1.06, 1.07, 1.60], reload_passed=False)
            self.assertEqual(self.failed(out), ["its adapter passed the trainer's reload check", "no step's loss is more than 0.5 from the reference's"])
            # A reading that is missing is a failure: no reference, no optimizer, no kernel check.
            self.rehearsed(out)
            (out / "reference" / "phase_reference.json").unlink()
            shutil.rmtree(out / "switched" / "training" / "checkpoint-4")
            (out / "kernel_selfcheck.txt").unlink()
            self.assertEqual(self.failed(out), [
                "the windowed kernel passed its own check on this card",
                "the reference went on from the same checkpoint with the stock kernel",
                "the learning rate goes on along the schedule",
                "Adam's state was carried over the change (its step count is the pass's)",
                "no step's loss is more than 0.5 from the reference's"])
            self.assertFalse((out / "rehearsal.ok").exists())
            self.assertIn("## Mechanics: NOT every check holds", (out / "report.md").read_text(encoding="utf-8"))

    def test_nothing_yet(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            self.assertEqual(rehearsal_report.main([str(out)]), 0)
            self.assertFalse(json.loads((out / "report.json").read_text(encoding="utf-8"))["passed"])
            self.assertFalse((out / "rehearsal.ok").exists())


class Files(unittest.TestCase):
    def test_unix_line_ends_and_what_the_jobs_ask_for(self) -> None:
        for name in FILES + ("README.md",):
            self.assertNotIn(b"\r", (HERE / name).read_bytes(), name)
        rehearsal = (HERE / "stage_rehearsal.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:1\n", rehearsal)
        self.assertIn("#SBATCH --constraint=a100|h100|h200|rtx6000|b200\n", rehearsal)      # the cards the passes ask for
        self.assertIn("#SBATCH --requeue\n#SBATCH --comment=preemption=yes;requeue=true\n", rehearsal)
        self.assertNotIn("--partition", rehearsal)
        switch = (HERE / "stage_switch.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --partition=cpu_short\n", switch)
        self.assertNotIn("--gres", switch)
        # Nothing about a queued job is changed, and nothing is cancelled, by any script of the cell.
        for name in FILES:
            text = (HERE / name).read_text(encoding="utf-8")
            for word in ("scancel", "scontrol", "--hold", "release"):
                self.assertNotIn(word, text, name)

    def test_the_rehearsal_reads_the_pass_cell_and_writes_its_own_folder_only(self) -> None:
        text = (HERE / "stage_rehearsal.sbatch").read_text(encoding="utf-8")
        for line in text.splitlines():
            if PASS_WORK in line and not line.lstrip().startswith("#"):
                self.assertEqual(line.strip(), f"PASS_WORK={PASS_WORK}")                 # read through SMOKE only
        self.assertNotRegex(text, r"(>|>>|rm -rf|mv -f|mkdir -p|cp )\s*\S*\$(SMOKE|PASS_WORK)\b(?!/rows)")
        self.assertIn('KERNEL_FILE=$OUT/pass_kernel.txt', text)                             # its own kernel file
        # The switch job writes two files of the pass cell, both named at its top, and no other.
        switch = (HERE / "stage_switch.sbatch").read_text(encoding="utf-8")
        self.assertIn("FILE=$PASS_WORK/out/pass_kernel.txt\nRECORD=$PASS_WORK/out/kernel_changes.txt\n", switch)
        written = [line for line in switch.splitlines() if not line.lstrip().startswith("#") and ("tee -a" in line or "set_pass_kernel " in line or " > " in line)]
        self.assertEqual(len(written), 2, written)
        self.assertIn('set_pass_kernel "$FILE" "$TO"', written[0])
        self.assertIn('| tee -a "$RECORD"', written[1])


@unittest.skipIf(pass_cell.BASH is None, "no POSIX shell that reads this system's paths")
class Jobs(unittest.TestCase):
    def run_script(self, folder: Path, script: Path, **env: str) -> subprocess.CompletedProcess:
        settings = {"POINTS_TICK_SECONDS": "0.3", **env}
        exports = "".join(f'export {key}="{value}"; ' for key, value in settings.items())
        return subprocess.run([pass_cell.BASH, "-c", f'{pass_cell.stub_path(folder)} {exports} bash "{script.as_posix()}"'],
                              capture_output=True, text=True, timeout=600)

    def own(self, folder: Path, name: str) -> Path:
        return folder / "switch" / "source" / "research" / "hpc" / "kernel_switch_20261229" / name

    def of_the_pass(self, folder: Path, name: str) -> Path:
        return folder / "work" / "source" / "research" / "hpc" / "sft_v22_20261228" / name

    def calls(self, folder: Path, prefix: str) -> list[str]:
        path = folder / "calls.log"
        return [line.replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(prefix)] if path.is_file() else []

    def test_the_rehearsal_changes_the_kernel_between_two_starts_of_one_folder(self) -> None:
        _needs_torch(self)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            rehearsal_sandbox(folder)
            out = folder / "switch" / "out"
            done = self.run_script(folder, self.own(folder, "stage_rehearsal.sbatch"), SLURM_JOB_ID="4400")
            text = done.stdout + done.stderr
            self.assertEqual(done.returncode, 0, text)
            runs, launchers = self.calls(folder, "trainer "), self.calls(folder, "launcher ")
            self.assertEqual(len(runs), 3, text)
            for line, launched in zip(runs, launchers):
                self.assertIn("--standalone --nproc_per_node=1 ", launched)
                self.assertTrue(launched.endswith("switch/source/research/minimal_env/train_sft.py"), launched)
                for option in ("--max-steps 1600", "--gradient-accumulation-steps 4", "--batch-size 1", "--gradient-checkpointing auto",
                               "--save-steps 1", "--eval-steps 4", "--adam-beta2 0.99", "--warmup-steps 128", "--learning-rate 1e-4",
                               "--supervised-logits-only", "--seed 20261107"):
                    self.assertIn(option, line)
                self.assertNotIn("--tf32", line)
            # The first link on the stock kernel; the same folder again from step four on the windowed one; the copy on stock.
            self.assertEqual(["--attn-implementation sdpa_windowed" in line for line in runs], [False, True, False])
            self.assertNotIn("--resume-from-checkpoint", runs[0])
            self.assertIn("switch/out/switched/training --max-length", runs[0])
            self.assertIn("switch/out/switched/training --max-length", runs[1])
            self.assertRegex(runs[1], r"--resume-from-checkpoint \S*switch/out/switched/training/checkpoint-4$")
            self.assertIn("switch/out/reference/training --max-length", runs[2])
            self.assertRegex(runs[2], r"--resume-from-checkpoint \S*switch/out/reference/training/checkpoint-4$")
            # The kernel came from the kernel file both times, through the pass cell's own selection.
            first, second = done.stdout.index("[rehearsal] attention kernel stock"), done.stdout.index("[rehearsal] attention kernel sdpa_windowed")
            self.assertLess(first, second)
            self.assertIn("resuming from the newest complete checkpoint:", done.stdout)
            self.assertEqual((out / "pass_kernel.txt").read_text(encoding="utf-8"), "sdpa_windowed\n")
            self.assertFalse(list(out.glob(".pass_kernel.*")))
            for folder_name, phase, steps in (("switched", "first", [1, 2, 3, 4]), ("switched", "resumed", [5, 6, 7, 8]), ("reference", "reference", [5, 6, 7, 8])):
                record = json.loads((out / folder_name / f"phase_{phase}.json").read_text(encoding="utf-8"))
                self.assertEqual(([step["step"] for step in record["steps"]], record["ok"]), (steps, True), text)
            result = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(result["passed"], result["checks"])
            self.assertEqual(result["adam_steps"]["after the windowed steps"], [8])
            self.assertTrue((out / "rehearsal.ok").is_file())
            self.assertIn("## Mechanics: every check holds", done.stdout)
            self.assertIn("ksw-rehearsal-passed", done.stdout)
            # The pass cell's folder holds what it held: the smoke's rows, and no kernel file of its own.
            self.assertEqual(sorted(path.name for path in (folder / "work" / "out").iterdir()), ["smoke"])
            self.assertEqual(sorted(path.name for path in (folder / "work" / "out" / "smoke").iterdir()), ["rows_compact_v1"])
            # A second start runs nothing again and leaves the marker.
            again = self.run_script(folder, self.own(folder, "stage_rehearsal.sbatch"), SLURM_JOB_ID="4401")
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertEqual(len(self.calls(folder, "trainer ")), 3)
            self.assertTrue((out / "rehearsal.ok").is_file())
            # A next start that was cut at step six starts again from the checkpoint of the change, on the windowed kernel.
            (out / "switched" / "phase_resumed.json").unlink()
            for step in (7, 8):
                shutil.rmtree(out / "switched" / "training" / f"checkpoint-{step}")
            shutil.rmtree(out / "switched" / "training" / "lora")
            third = self.run_script(folder, self.own(folder, "stage_rehearsal.sbatch"), SLURM_JOB_ID="4402")
            self.assertEqual(third.returncode, 0, third.stdout + third.stderr)
            more = self.calls(folder, "trainer ")[3:]
            self.assertEqual(len(more), 1)
            self.assertIn("--attn-implementation sdpa_windowed", more[0])
            self.assertRegex(more[0], r"--resume-from-checkpoint \S*switch/out/switched/training/checkpoint-4$")
            self.assertTrue((out / "rehearsal.ok").is_file())

    def test_a_rehearsal_that_does_not_pass_leaves_no_marker(self) -> None:
        _needs_torch(self)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            rehearsal_sandbox(folder)
            out = folder / "switch" / "out"
            script = self.own(folder, "stage_rehearsal.sbatch")
            # The optimizer does not survive the next start: every run is made, and the report says which check fails.
            fresh = self.run_script(folder, script, STAND_IN_FRESH_OPTIMIZER="1")
            self.assertEqual(fresh.returncode, 1, fresh.stdout + fresh.stderr)
            self.assertEqual(len(self.calls(folder, "trainer ")), 3)
            self.assertIn("ksw-rehearsal-not-passed", fresh.stderr)
            self.assertIn("the rehearsal did not pass: Adam's state was carried over the change", fresh.stderr)
            self.assertFalse((out / "rehearsal.ok").exists())
            self.assertIn("| Adam's state was carried over the change (its step count is the pass's) | NO |", (out / "report.md").read_text(encoding="utf-8"))
            # The trainer fails with the windowed kernel: the reference is still made, and nothing passes.
            shutil.rmtree(out)
            (folder / "calls.log").unlink()
            failed = self.run_script(folder, script, STAND_IN_FAIL_ON_KERNEL="sdpa_windowed")
            self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)
            self.assertIn("resumed: the trainer ended with 7", failed.stdout)
            runs = self.calls(folder, "trainer ")
            self.assertEqual(["--attn-implementation sdpa_windowed" in line for line in runs], [False, True, False])   # the reference after it
            self.assertFalse((out / "rehearsal.ok").exists())
            self.assertFalse(json.loads((out / "switched" / "phase_resumed.json").read_text(encoding="utf-8"))["ok"])
            self.assertTrue(json.loads((out / "reference" / "phase_reference.json").read_text(encoding="utf-8"))["ok"])
            # The kernel's own check fails on the card: nothing is rehearsed.
            shutil.rmtree(out)
            (folder / "calls.log").unlink()
            (folder / "switch" / "source" / "psse_env" / "sft" / "windowed_attention.py").write_text('print("largest difference 0.5: FAILED")\n', encoding="utf-8")
            refused = self.run_script(folder, script)
            self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
            self.assertIn("nothing is rehearsed", refused.stderr)
            self.assertEqual(self.calls(folder, "trainer "), [])
            self.assertFalse((out / "rehearsal.ok").exists())
            # A card too small for a step of four rows.
            small = self.run_script(folder, script, KSW_NEEDED_MIB="120000")
            self.assertEqual(small.returncode, 2)
            self.assertIn("this card has 97887 MiB", small.stderr)

    def test_a_pass_goes_on_with_the_windowed_kernel_after_the_switch(self) -> None:
        _needs_torch(self)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            pass_sandbox(folder)
            out = folder / "work" / "out"
            out.mkdir(parents=True)
            (out / "pass_kernel.txt").write_text("stock\n", encoding="utf-8", newline="\n")
            link, switch = self.of_the_pass(folder, "stage_train.sbatch"), self.own(folder, "stage_switch.sbatch")
            marker = folder / "switch" / "out" / "rehearsal.ok"
            marker.parent.mkdir(parents=True)
            marker.write_text("every check of the rehearsal holds\n", encoding="utf-8")
            # The main arm's first link runs out of time at step 16, on the stock kernel.
            cut = self.run_script(folder, link, V22_ARM="compact_v1", SLURM_JOB_ID="6002", SLURM_JOB_NAME="v22-train-compact_v1", STAND_IN_CUT_AT="16")
            self.assertEqual(cut.returncode, 143, cut.stdout + cut.stderr)
            self.assertIn("[train:compact_v1] attention kernel stock", cut.stdout)
            self.assertFalse((out / "pass_compact_v1" / "pass.failed").exists())
            # While the control has no receipt the switch job changes nothing.
            early = self.run_script(folder, switch, SLURM_JOB_ID="7001")
            self.assertEqual(early.returncode, 2, early.stdout + early.stderr)
            self.assertIn("the control arm (classic) has no receipt yet", early.stderr)
            self.assertEqual((out / "pass_kernel.txt").read_text(encoding="utf-8"), "stock\n")
            # The control trains to its end on the stock kernel.
            control = self.run_script(folder, link, V22_ARM="classic", V22_CONTROL_STEPS="8", SLURM_JOB_ID="6001", SLURM_JOB_NAME="v22-train-classic")
            self.assertEqual(control.returncode, 0, control.stdout + control.stderr)
            self.assertEqual(json.loads((out / "pass_classic" / "pass.done").read_text(encoding="utf-8"))["attention"], "stock")
            # The switch: one line in the kernel file, one line in the record.
            done = self.run_script(folder, switch, SLURM_JOB_ID="7002")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("ksw-switch-complete", done.stdout)
            self.assertEqual((out / "pass_kernel.txt").read_text(encoding="utf-8"), "sdpa_windowed\n")
            self.assertFalse(list(out.glob(".pass_kernel.*")))
            record = (out / "kernel_changes.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(record), 1)
            self.assertIn("stock -> sdpa_windowed, job 7002", record[0])
            self.assertIn("the main arm (compact_v1) had checkpoint 16 as its newest", record[0])
            # The main arm's next link goes on from step 16 with the windowed kernel, to the end of the pass.
            on = self.run_script(folder, link, V22_ARM="compact_v1", SLURM_JOB_ID="6003", SLURM_JOB_NAME="v22-train-compact_v1")
            self.assertEqual(on.returncode, 0, on.stdout + on.stderr)
            self.assertIn("[train:compact_v1] attention kernel sdpa_windowed", on.stdout)
            self.assertRegex(on.stdout.replace("\\", "/"), r"resuming from the newest complete checkpoint: \S*pass_compact_v1/training/checkpoint-16")
            runs = self.calls(folder, "trainer ")
            self.assertEqual(len(runs), 3)
            self.assertEqual(["--attn-implementation sdpa_windowed" in line for line in runs], [False, False, True])
            self.assertEqual(["--resume-from-checkpoint" in line for line in runs], [False, False, True])
            self.assertRegex(runs[2], r"--resume-from-checkpoint \S*pass_compact_v1/training/checkpoint-16$")
            receipt = json.loads((out / "pass_compact_v1" / "pass.done").read_text(encoding="utf-8"))
            self.assertEqual((receipt["attention"], receipt["stopped_after_step"]), ("sdpa_windowed", 32))
            state = json.loads((out / "pass_compact_v1" / "training" / "trainer_state.json").read_text(encoding="utf-8"))
            self.assertEqual([entry["step"] for entry in state["log_history"] if "loss" in entry], list(range(1, 33)))
            # A second run of the switch job finds nothing to do and adds no line.
            again = self.run_script(folder, switch, SLURM_JOB_ID="7003")
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertIn("names sdpa_windowed already: nothing to do", again.stdout)
            self.assertEqual(len((out / "kernel_changes.txt").read_text(encoding="utf-8").splitlines()), 1)

    def test_what_the_switch_job_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            pass_cell.smoke_sandbox(folder)
            install(folder, cards=2)
            out = folder / "work" / "out"
            (out / "pass_classic").mkdir(parents=True)
            (out / "pass_compact_v1").mkdir()
            (out / "pass_kernel.txt").write_text("stock\n", encoding="utf-8", newline="\n")
            (out / "pass_classic" / "pass.done").write_text("{}\n", encoding="utf-8")
            switch = self.own(folder, "stage_switch.sbatch")
            marker = folder / "switch" / "out" / "rehearsal.ok"

            def refused(expected: str) -> None:
                done = self.run_script(folder, switch)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn(expected, done.stderr)
                self.assertIn("the kernel file is left as it is", done.stderr)
                self.assertFalse((out / "kernel_changes.txt").exists())

            refused("the rehearsal has no good record")
            self.assertEqual((out / "pass_kernel.txt").read_text(encoding="utf-8"), "stock\n")
            marker.parent.mkdir(parents=True)
            marker.write_text("ok\n", encoding="utf-8")
            (out / "pass_compact_v1" / "pass.failed").write_text("trainer exit 1\n", encoding="utf-8")
            refused("the main arm's chain has failed")
            (out / "pass_compact_v1" / "pass.failed").unlink()
            (out / "pass_kernel.txt").write_text("dense\n", encoding="utf-8", newline="\n")
            refused("names 'dense', not stock")
            (out / "pass_kernel.txt").write_text("", encoding="utf-8")
            refused("is not there or is empty")
            self.assertEqual((out / "pass_kernel.txt").read_text(encoding="utf-8"), "")
            (out / "pass_kernel.txt").write_text("stock\n", encoding="utf-8", newline="\n")
            done = self.run_script(folder, switch)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertEqual((out / "pass_kernel.txt").read_text(encoding="utf-8"), "sdpa_windowed\n")
            self.assertIn("had checkpoint none as its newest", (out / "kernel_changes.txt").read_text(encoding="utf-8"))

    def test_the_switch_is_queued_behind_the_controls_seal(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            pass_cell.smoke_sandbox(folder)
            install(folder, cards=2)
            out = folder / "work" / "out"
            out.mkdir(parents=True)
            (out / "pass_kernel.txt").write_text("stock\n", encoding="utf-8", newline="\n")
            submit = self.own(folder, "submit_switch.sh")
            log = folder / "sbatch.log"
            none = self.run_script(folder, submit)
            self.assertEqual(none.returncode, 2)
            self.assertIn("the rehearsal has no good record", none.stderr)
            marker = folder / "switch" / "out" / "rehearsal.ok"
            marker.parent.mkdir(parents=True)
            marker.write_text("ok\n", encoding="utf-8")
            no_seal = self.run_script(folder, submit)
            self.assertEqual(no_seal.returncode, 2, no_seal.stdout + no_seal.stderr)
            self.assertIn("expected one v22-seal-classic job in the queue, found: ''", no_seal.stderr)
            self.assertFalse(log.exists())
            log.write_text("4999\tv22-seal-classic\t--dependency=afterany:4998\n", encoding="utf-8", newline="\n")
            done = self.run_script(folder, submit)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            job, job_name, arguments = log.read_text(encoding="utf-8").splitlines()[-1].split("\t")
            self.assertEqual(job_name, "ksw-switch")
            self.assertIn("--dependency=afterok:4999 --kill-on-invalid-dep=yes", arguments)
            self.assertTrue(arguments.replace("\\", "/").endswith("kernel_switch_20261229/stage_switch.sbatch"))
            self.assertIn(f"ksw-switch job={job} waits_for=afterok:4999", done.stdout)
            self.assertIn(f"job={job}", (folder / "switch" / "submitted_jobs.txt").read_text(encoding="utf-8"))
            again = self.run_script(folder, submit)
            self.assertIn("ksw-switch is queued or running already", again.stdout)
            self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 2)
            # A control that has ended already: no job to wait for; and a kernel file that is not stock: nothing queued.
            log.unlink()
            now = self.run_script(folder, submit, KSW_NOW="1")
            self.assertEqual(now.returncode, 0, now.stdout + now.stderr)
            self.assertNotIn("--dependency", log.read_text(encoding="utf-8"))
            self.assertIn("waits_for=nothing", now.stdout)
            log.unlink()
            (out / "pass_kernel.txt").write_text("sdpa_windowed\n", encoding="utf-8", newline="\n")
            changed = self.run_script(folder, submit, KSW_NOW="1")
            self.assertEqual(changed.returncode, 2)
            self.assertIn("does not name stock", changed.stderr)
            # The rehearsal is submitted once, as one job.
            rows = out / "smoke" / "rows_compact_v1"
            rows.mkdir(parents=True)
            (rows / "train.jsonl").write_text("{}\n", encoding="utf-8")
            first = self.run_script(folder, self.own(folder, "submit_rehearsal.sh"))
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            job, job_name, arguments = log.read_text(encoding="utf-8").splitlines()[-1].split("\t")
            self.assertEqual(job_name, "ksw-rehearsal")
            self.assertNotIn("--dependency", arguments)
            second = self.run_script(folder, self.own(folder, "submit_rehearsal.sh"))
            self.assertIn("ksw-rehearsal is queued or running already", second.stdout)


if __name__ == "__main__":
    unittest.main()
