"""The float32 check: its launcher, its report, and its job script against the SFT-v2.2 cell's stand-ins.

Nothing here talks to the cluster or loads a model.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
CHECK = "/scratch/yx3882/float32_check_20261228"
PASS_WORK = "/scratch/yx3882/sft_v22_20261228"
FILES = ("stage_check.sbatch", "submit_check.sh", "deploy_from_windows.sh", "check_report.py", "float32_tools/train_sft.py")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


check_report = _load("float32_check_report", HERE / "check_report.py")
launcher = _load("float32_check_launcher", HERE / "float32_tools" / "train_sft.py")
pass_cell = _load("sft_v22_test_cell", REPO / "research" / "hpc" / "sft_v22_20261228" / "test_cell.py")


class Launcher(unittest.TestCase):
    def torch(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            float32="float32", bfloat16="bfloat16", get_float32_matmul_precision=lambda: "highest",
            backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                                           cudnn=types.SimpleNamespace(allow_tf32=True)))

    def test_float32_where_no_precision_is_asked_for_and_the_asked_one_otherwise(self) -> None:
        seen: list[dict] = []

        class Loader:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                seen.append({"cls": cls, "name": name, **kwargs})
                return types.SimpleNamespace(parameters=lambda: [types.SimpleNamespace(dtype=kwargs.get("dtype"))])

        launcher.load_in_float32(Loader, self.torch())
        Loader.from_pretrained("model", revision="r")
        Loader.from_pretrained("model", dtype="bfloat16")
        self.assertEqual([(call["cls"], call["dtype"]) for call in seen], [(Loader, "float32"), (Loader, "bfloat16")])
        self.assertEqual(seen[0]["revision"], "r")

    def test_the_trainer_names_no_precision_without_bf16(self) -> None:
        # What the launcher relies on: with --no-bf16 (and no 4-bit, no fp16) the trainer's loading call has no dtype.
        text = (REPO / "psse_env" / "sft" / "research_cli.py").read_text(encoding="utf-8")
        start = text.index("def _load_research_base(")
        body = text[start:text.index("\ndef ", start + 10)]
        self.assertEqual(body.count('kwargs["dtype"] ='), 3)                 # 4-bit, bf16, fp16: nothing for float32
        self.assertIn("elif settings.bf16:\n        kwargs[\"dtype\"] = torch.bfloat16", body)
        self.assertIn("from transformers import AutoModelForMultimodalLM", body)   # looked up at the call: the patched class
        self.assertIn('result.add_argument("--no-bf16", action="store_true")', text)
        self.assertIn("bf16=not args.no_bf16 and not args.fp16", text)


def _phase(folder: Path, name: str, losses: list[float], norms: list[float], *, ok: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    steps = [{"step": index + 1, "loss": loss, "grad_norm": norm, "learning_rate": index * 7.8125e-07, "seconds": 20.0}
             for index, (loss, norm) in enumerate(zip(losses, norms))]
    (folder / f"phase_{name}.json").write_text(json.dumps({
        "ok": ok, "exit_code": 0, "reached_step": len(steps), "steps": steps, "validation_loss": {str(len(steps)): losses[-1] + 0.1},
        "seconds_per_step_median": 20.0, "seconds_per_step_of_the_loop": 21.0, "peak_card_mib": {"0": 40000.0},
        "kernel_calls": {"windowed": 80, "stock": 16} if "windowed" in name else None, "reload_check_passed": True}), encoding="utf-8")


class Report(unittest.TestCase):
    def test_the_runs_side_by_side_and_one_against_another(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            _phase(out / "float32_stock", "float32_stock", [1.60, 0.93, 1.20, 1.00], [40.0, 38.0, 42.0, 41.0])
            _phase(out / "float32_windowed", "float32_windowed", [1.60001, 0.93, 1.20002, 1.00], [40.0, 38.0, 42.0, 41.04])
            _phase(out / "bf16_stock", "bf16_stock", [1.62, 0.93, 1.23, 1.02], [536.0, 38.0, 80.0, 395.0])
            # A run that is still training: its newest checkpoint's state is read.
            checkpoint = out / "bf16_windowed" / "training" / "checkpoint-2"
            checkpoint.mkdir(parents=True)
            (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 2, "log_history": [
                {"step": 1, "loss": 1.61, "grad_norm": 56.0, "learning_rate": 0.0, "num_tokens": 40000},
                {"step": 2, "loss": 1.00, "grad_norm": 57.0, "learning_rate": 7.8125e-07, "num_tokens": 78000}]}), encoding="utf-8")
            smoke = out / "smoke"
            _phase(smoke / "compact_v1_stock", "stock", [1.6165, 0.9345, 1.2322, 1.0159], [536.6, 37.9, 80.7, 395.5])
            (out / "cards.txt").write_text("0, Stand-in card, 97887 MiB\n0, Stand-in card, 97887 MiB\n", encoding="utf-8")
            (out / "kernel_selfcheck.txt").write_text("self-check passed\n", encoding="utf-8")
            runs = ["bf16_stock", "bf16_windowed", "float32_stock", "float32_windowed", "bf16_stock_again"]
            self.assertEqual(check_report.main([str(out), "--steps", "4", "--smoke", str(smoke), "--runs", *runs]), 0)
            result = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual([result["runs"][run]["state"] for run in runs],
                             ["ended", "running, 2 of 4 steps logged", "ended", "ended", "no record yet"])
            found = {entry["against"] + ">" + entry["of"]: entry for entry in result["comparisons"]}
            self.assertEqual(sorted(found), ["bf16_stock>bf16_windowed", "float32_stock>bf16_stock", "float32_stock>float32_windowed",
                                             "float32_windowed>bf16_windowed"])
            kernel = found["float32_stock>float32_windowed"]
            self.assertAlmostEqual(kernel["largest_loss_difference"], 2e-5, places=9)
            self.assertAlmostEqual(kernel["largest_grad_norm_ratio"], 41.04 / 41.0, places=9)
            self.assertAlmostEqual(found["float32_stock>bf16_stock"]["grad_norm_ratio"]["1"], 536.0 / 40.0, places=9)
            self.assertEqual(sorted(found["float32_windowed>bf16_windowed"]["loss_difference"]), ["1", "2"])   # the steps both have
            text = (out / "report.md").read_text(encoding="utf-8")
            for expected in ("## Loss of a step", "## Gradient norm before clipping", "smoke, two cards: stock", "| float32 stock | ended | 4 of 4 |",
                             "float32: windowed against stock (the kernel alone)", "Card: 0, Stand-in card, 97887 MiB.", "80 / 16"):
                self.assertIn(expected, text)
            self.assertEqual(result["smoke"]["stock"]["1"]["grad_norm"], 536.6)

    def test_names(self) -> None:
        self.assertEqual([check_report.title_of(name) for name in ("bf16_stock", "float32_windowed", "bf16_stock_again")],
                         ["bf16 stock", "float32 windowed", "bf16 stock again"])


def check_sandbox(folder: Path) -> Path:
    """The SFT-v2.2 cell's smoke sandbox, a copy of its source as the check's own, and the check's files in it."""
    pass_cell.smoke_sandbox(folder)
    work, check = folder / "work", folder / "check"
    shutil.copytree(work / "source", check / "source")
    cell = check / "source" / "research" / "hpc" / "float32_check_20261228"
    for name in FILES:
        target = cell / name
        target.parent.mkdir(parents=True, exist_ok=True)
        text = (HERE / name).read_text(encoding="utf-8").replace(CHECK, check.as_posix()).replace(PASS_WORK, work.as_posix())
        target.write_text(text, encoding="utf-8", newline="\n")
    rows = work / "out" / "smoke" / "rows_compact_v1"
    rows.mkdir(parents=True)
    line = json.dumps({"metadata": {"protocol": "minimal_env_v2", "prompt_format": "compact_v1"}}) + "\n"
    (rows / "train.jsonl").write_text(line * 32, encoding="utf-8", newline="\n")
    (rows / "validation.jsonl").write_text(line * 8, encoding="utf-8", newline="\n")
    # The trainer's stand-in as one process leaves a checkpoint (one random state, not one a rank), and a launcher
    # stand-in that notes which trainer file it was given.
    stack_bin = folder / "stack" / "venv" / "bin"
    trainer = pass_cell.PYTHON_TRAINER.replace(
        "    for rank in (0, 1):\n        torch.save({\"python\": rank}, folder / f\"rng_state_{rank}.pth\")\n",
        "    torch.save({\"python\": 0}, folder / \"rng_state.pth\")\n")
    assert "rng_state.pth" in trainer
    (stack_bin / "python_trainer.py").write_text(trainer, encoding="utf-8", newline="\n")
    calls = (folder / "calls.log").as_posix()
    (stack_bin / "torchrun").write_text(
        f'#!/usr/bin/env bash\noptions=; while [[ "$1" == --* ]]; do options+=" $1"; shift; done\n'
        f'echo "launcher$options $1" >> "{calls}"\nshift\nexport STAND_IN_CALLS="{calls}"\n'
        f'exec "{(stack_bin / "python").as_posix()}" "{(stack_bin / "python_trainer.py").as_posix()}" "$@"\n', encoding="utf-8", newline="\n")
    return cell


@unittest.skipIf(pass_cell.BASH is None, "no POSIX shell that reads this system's paths")
class Job(unittest.TestCase):
    def run_job(self, folder: Path, **env: str) -> subprocess.CompletedProcess:
        cell = folder / "check" / "source" / "research" / "hpc" / "float32_check_20261228"
        exports = "".join(f'export {key}="{value}"; ' for key, value in env.items())
        return subprocess.run([pass_cell.BASH, "-c", f'{pass_cell.stub_path(folder)} {exports} bash "{(cell / "stage_check.sbatch").as_posix()}"'],
                              capture_output=True, text=True, timeout=600)

    def calls(self, folder: Path, prefix: str) -> list[str]:
        path = folder / "calls.log"
        return [line.replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(prefix)] if path.is_file() else []

    def test_the_files_have_unix_line_ends_and_write_into_the_checks_folder_only(self) -> None:
        for name in FILES + ("README.md",):
            self.assertNotIn(b"\r", (HERE / name).read_bytes(), name)
        text = (HERE / "stage_check.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:1\n", text)
        self.assertIn("#SBATCH --constraint=h200|rtx6000|b200\n", text)          # the cards that hold the model in float32
        self.assertIn("#SBATCH --requeue\n#SBATCH --comment=preemption=yes;requeue=true\n", text)
        self.assertNotIn("--partition", text)
        for line in text.splitlines():
            if PASS_WORK in line and not line.lstrip().startswith("#"):
                self.assertEqual(line.strip(), f"PASS_WORK={PASS_WORK}")             # read through SMOKE only, never written
        self.assertNotRegex(text, r"(>|>>|rm -rf|mv -f|mkdir -p|cp )\s*\S*\$(SMOKE|PASS_WORK)\b(?!/rows)")

    def test_five_runs_of_the_passes_trainer_call_on_one_card(self) -> None:
        try:
            import safetensors.torch  # noqa: F401
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - the stand-in trainer writes real checkpoint files
            self.skipTest(f"needs torch and safetensors: {exc}")
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            check_sandbox(folder)
            out = folder / "check" / "out"
            done = self.run_job(folder, SLURM_JOB_ID="4300", F32_STEPS="2")
            text = done.stdout + done.stderr
            self.assertEqual(done.returncode, 0, text)
            runs, launchers = self.calls(folder, "trainer "), self.calls(folder, "launcher ")
            names = ["bf16_stock", "bf16_windowed", "float32_stock", "float32_windowed", "bf16_stock_again"]
            self.assertEqual(len(runs), 5, text)
            self.assertEqual(["--no-bf16" in line for line in runs], [False, False, True, True, False])
            self.assertEqual(["--attn-implementation sdpa_windowed" in line for line in runs], [False, True, False, True, False])
            for line, launched in zip(runs, launchers):
                self.assertIn("--standalone --nproc_per_node=1 ", launched)
                for option in ("--max-steps 1600", "--gradient-accumulation-steps 4", "--batch-size 1", "--gradient-checkpointing on",
                               "--save-steps 1", "--eval-steps 2", "--adam-beta2 0.99", "--warmup-steps 128", "--learning-rate 1e-4",
                               "--supervised-logits-only", "--seed 20261107"):
                    self.assertIn(option, line)
                self.assertNotIn("--resume-from-checkpoint", line)
                self.assertNotIn("--tf32", line)
            # The float32 runs go through the launcher beside this file, the others through the pass's trainer file.
            self.assertEqual([launched.endswith("float32_check_20261228/float32_tools/train_sft.py") for launched in launchers],
                             [False, False, True, True, False])
            self.assertTrue(all(launched.endswith("check/source/research/minimal_env/train_sft.py") for launched in launchers[:2]))
            for run in names:
                record = json.loads((out / run / f"phase_{run}.json").read_text(encoding="utf-8"))
                self.assertTrue(record["ok"], (run, text))
                self.assertEqual([step["step"] for step in record["steps"]], [1, 2])
                self.assertTrue((out / run / "training" / "checkpoint-1").is_dir())          # a checkpoint at every step
            self.assertIn("## Gradient norm before clipping", (out / "report.md").read_text(encoding="utf-8"))
            self.assertIn("f32-check-complete", done.stdout)
            # The rows are this folder's copy; the smoke's folder holds what it held.
            self.assertEqual(sorted(path.name for path in (folder / "check" / "rows" / "compact_v1").iterdir()), ["train.jsonl", "validation.jsonl"])
            self.assertEqual(sorted(path.name for path in (folder / "work" / "out" / "smoke").iterdir()), ["rows_compact_v1"])
            # A second start runs nothing again.
            again = self.run_job(folder, SLURM_JOB_ID="4301", F32_STEPS="2")
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertEqual(again.stdout.count("recorded already"), 5)
            self.assertEqual(len(self.calls(folder, "trainer ")), 5)
            # A run that was cut after its first step goes on from that step's checkpoint.
            cut = out / "float32_windowed"
            (cut / "phase_float32_windowed.json").unlink()
            shutil.rmtree(cut / "training" / "checkpoint-2")
            shutil.rmtree(cut / "training" / "lora")
            (cut / "training" / "trainer_state.json").unlink()
            third = self.run_job(folder, SLURM_JOB_ID="4302", F32_STEPS="2")
            self.assertEqual(third.returncode, 0, third.stdout + third.stderr)
            resumed = self.calls(folder, "trainer ")[5:]
            self.assertEqual(len(resumed), 1)
            self.assertIn("float32_windowed/training/checkpoint-1", resumed[0])
            self.assertIn("--resume-from-checkpoint", resumed[0])
            self.assertIn("--no-bf16", resumed[0])
            self.assertIn("going on from checkpoint-1", third.stdout)
            record = json.loads((cut / "phase_float32_windowed.json").read_text(encoding="utf-8"))
            self.assertEqual(([step["step"] for step in record["steps"]], record["ok"]), ([1, 2], True))

    def test_a_card_too_small_and_a_run_without_a_record(self) -> None:
        try:
            import safetensors.torch  # noqa: F401
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"needs torch and safetensors: {exc}")
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            check_sandbox(folder)
            small = self.run_job(folder, F32_NEEDED_MIB="120000")
            self.assertEqual(small.returncode, 2)
            self.assertIn("this card has 97887 MiB; the float32 runs need 120000", small.stderr)
            self.assertEqual(self.calls(folder, "trainer "), [])
            # A trainer that leaves no adapter: the job goes through every run, writes the report, and ends badly.
            stack_bin = folder / "stack" / "venv" / "bin"
            trainer = (stack_bin / "python_trainer.py").read_text(encoding="utf-8")
            (stack_bin / "python_trainer.py").write_text(trainer.replace('(out / "lora").mkdir(exist_ok=True)', "raise SystemExit(7)"),
                                                         encoding="utf-8", newline="\n")
            failed = self.run_job(folder, F32_STEPS="2", F32_RUNS="bf16_stock float32_stock")
            self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)
            self.assertEqual(len(self.calls(folder, "trainer ")), 2)
            self.assertIn("the trainer ended with 7", failed.stdout)
            self.assertIn("f32-check-incomplete", failed.stdout)
            self.assertIn("bf16_stock has no good record", failed.stderr)
            report = json.loads((folder / "check" / "out" / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["runs"]["bf16_stock"]["state"], "ended without a good record")
            self.assertEqual(sorted(report["runs"]["float32_stock"]["steps"]), ["1", "2"])   # what it logged is still read


if __name__ == "__main__":
    unittest.main()
