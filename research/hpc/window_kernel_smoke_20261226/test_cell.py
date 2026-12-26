"""The timing job's own tools, and that it starts the trainer the way the pass does."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CELL = Path(__file__).resolve().parent
PASS_CELL = CELL.parent / "minimal_v2_1_sft_20261220"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"window_kernel_smoke_{name}", CELL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summarize = _load("summarize")


def _log(seconds: list[float], losses: list[str], *, calls: str | None = None) -> str:
    lines, at = ["     0.500 loading"], 30.0
    for index, (spent, loss) in enumerate(zip(seconds, losses)):
        at += spent
        lines.append(f"{at:10.3f}   6%|6         | {index + 1}/16 [00:45<11:15, 45.00s/it]")
        lines.append(f"{at + 0.01:10.3f} {{'loss': '{loss}', 'grad_norm': '5.369', 'learning_rate': '9.5e-05', "
                     f"'num_tokens': '{55000 * (index + 1)}', 'mean_token_accuracy': '0.9067', 'epoch': '0.06'}}")
    lines.append(f"{at + 5:10.3f} {{'train_runtime': '700.1', 'train_loss': '0.3', 'epoch': '1.0'}}")
    if calls:
        lines.append(f"{at + 9:10.3f} {calls}")
    return "\n".join(lines) + "\n"


class TimingToolsTests(unittest.TestCase):
    def test_stamp_keeps_every_line_with_its_time_and_echoes_only_whole_lines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "trainer.log"
            piped = b"loading\n  0%|          | 0/16 [00:00<?, ?it/s]\r  6%|6    | 1/16 [00:45<11:15, 45.00s/it]\r{'loss': '0.2487'}\nlast"
            done = subprocess.run([sys.executable, "-u", str(CELL / "stamp.py"), str(target)], input=piped,
                                  capture_output=True, check=True)
            stamped = target.read_text(encoding="utf-8").splitlines()
            self.assertEqual([re.sub(r"^\s*\d+\.\d{3} ", "", line).strip() for line in stamped],
                             ["loading", "0%|          | 0/16 [00:00<?, ?it/s]", "6%|6    | 1/16 [00:45<11:15, 45.00s/it]",
                              "{'loss': '0.2487'}", "last"])
            self.assertTrue(all(re.match(r"^\s*\d+\.\d{3} ", line) for line in stamped))
            self.assertEqual(done.stdout.decode().split(), ["loading", "{'loss':", "'0.2487'}"])

    def test_a_run_is_read_from_its_stamps_and_two_runs_are_compared_step_by_step(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            dense_seconds = [70.0, 44.0, 46.0, 40.0]
            windowed_seconds = [60.0, 33.0, 34.5, 30.0]
            for name, seconds, losses, calls in (
                ("dense", dense_seconds, ["1.234", "0.9", "0.71", "0.5"], None),
                ("windowed", windowed_seconds, ["1.234", "0.901", "0.708", "0.5"],
                 "[windowed attention] 3840 calls computed over the window, 0 by the stock function"),
            ):
                folder = out / name
                folder.mkdir()
                (folder / "trainer.log").write_text(_log(seconds, losses, calls=calls), encoding="utf-8")
                (folder / "gpu.csv").write_text("2026/12/26 03:00:00.000, 0, 43000, 99\n2026/12/26 03:00:02.000, 1, 44117, 100\n"
                                                "2026/12/26 03:00:04.000, 0, 41000, 98\n", encoding="utf-8")
                self.assertEqual(summarize.main(["run", str(folder), "--name", name, "--steps", "4"]), 0)
            dense = summarize.read_run(out / "dense")
            self.assertEqual([step["seconds"] for step in dense["steps"]], [None, 44.0, 46.0, 40.0])
            self.assertEqual(dense["peak_card_mib"], {"0": 43000.0, "1": 44117.0})
            self.assertEqual(dense["final"]["train_runtime"], 700.1)
            self.assertEqual(summarize.main(["compare", str(out)]), 0)
            result = summarize.compare(dense, summarize.read_run(out / "windowed"))
            self.assertEqual((result["steps_compared"], result["steps_timed"]), (4, 3))
            self.assertEqual(result["dense_seconds_per_step"], round(130.0 / 3, 2))
            self.assertEqual(result["windowed_seconds_per_step"], 32.5)
            self.assertEqual(result["time_saved_percent"], 25.0)
            self.assertEqual(result["first_step_loss_difference"], 0.0)
            self.assertEqual(result["largest_loss_difference"], 0.002)
            self.assertEqual(result["kernel_calls"]["windowed"], {"windowed": 3840, "stock": 0})
            self.assertIn("Time saved: 25.0% of the step", (out / "result.md").read_text(encoding="utf-8"))
            # A run that was cut short is not taken for a run.
            (out / "dense" / "trainer.log").write_text(_log(dense_seconds[:2], ["1.2", "0.9"]), encoding="utf-8")
            self.assertEqual(summarize.main(["run", str(out / "dense"), "--name", "dense", "--steps", "4"]), 3)

    def test_the_job_starts_the_trainer_as_the_pass_does(self) -> None:
        job = (CELL / "smoke.sbatch").read_text(encoding="utf-8")
        launcher = (PASS_CELL / "stage_train.sbatch").read_text(encoding="utf-8")
        ours = job[job.index('"$TORCHRUN" --standalone'):job.index('"$@" 2>&1')]
        theirs = launcher[launcher.index('"${TRAIN_COMMAND[@]}" \\'):launcher.index('    "$@"\n}')]
        for shared in ("--model-choice \"$MODEL_CHOICE\"", "\"${START_ARGS[@]}\"", "--max-length \"$TRAIN_MAX_LENGTH\"",
                       "--strict-prompt-length", "--supervised-logits-only", "\"${PRECISION_ARGS[@]}\"",
                       "\"${FAST_KERNEL_ARGS[@]}\"", "--batch-size \"$SFT_BATCH_SIZE\"",
                       "--gradient-accumulation-steps \"$SFT_GRAD_ACCUM\"", "--learning-rate \"$START_LEARNING_RATE\"",
                       "--epochs 1", "--logging-steps 1", "--lora-rank 16", "--lora-alpha 16", "--lora-dropout 0",
                       "--smoke-steps 1", "--reload-canaries 1", "--seed \"$SFT_SEED\"", "--report-to none"):
            self.assertIn(shared, ours)
            self.assertIn(shared, theirs)
        self.assertIn("--standalone --nproc_per_node=2", ours)
        self.assertIn("--gradient-checkpointing on", ours)  # the pass's cards have it on; here on any card
        self.assertIn('run_kernel dense\nrun_kernel windowed --attn-implementation sdpa_windowed\n', job)
        # It reads the pass's rows and writes only under its own folder.
        self.assertIn("LIVE_ROWS=$DATA/rows", job)
        self.assertIn("WK=/scratch/yx3882/window_kernel_smoke_20261226", job)
        self.assertNotIn("minimal_v2_1_sft_20261220/out", job)
        for line in job.splitlines():
            if line.startswith("#SBATCH --constraint"):
                self.assertEqual(line, "#SBATCH --constraint=a100|h100|h200|rtx6000|b200")
        self.assertIn("#SBATCH --comment=preemption=yes;requeue=true", job)


if __name__ == "__main__":
    unittest.main()
