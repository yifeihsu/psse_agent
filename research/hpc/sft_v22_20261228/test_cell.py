"""The SFT-v2.2 cell: its report, its helpers, its scripts' wiring, and that it writes into no other cell.

The job scripts are run here against stand-ins for the trainer, the interpreter's folder, ``sbatch``, ``squeue``,
``scontrol``, ``scancel``, ``nvidia-smi`` and ``git`` (under Git Bash or a POSIX shell; skipped where neither is
found), so a whole training link and the dependencies between the jobs are tested before the cluster sees them.
Nothing here talks to the cluster.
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
from unittest.mock import patch

CELL = Path(__file__).resolve().parent
REPO = CELL.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CELL))

import points  # noqa: E402
import report  # noqa: E402
import smoke_report  # noqa: E402

WORK = "/scratch/yx3882/sft_v22_20261228"
STACK = "/scratch/yx3882/gemma4_stack_20261226_cu132"
V21_CELL = REPO / "research" / "hpc" / "minimal_v2_1_sft_20261220"
SCRIPTS = ("cell.env", "stage_rows.sbatch", "stage_smoke.sbatch", "stage_train.sbatch", "stage_gate.sbatch", "stage_seal.sbatch",
           "stage_eval.sbatch", "submit_cell.sh", "status_cell.sh", "deploy_from_windows.sh")
POINTS_OF_THE_PASS = (768, 1536, 3072, 4608, 6144, 7680, 9216, 10752)


def _bash() -> str | None:
    """A POSIX shell that reads Windows paths (Git Bash), or the system's; never the WSL launcher."""
    if os.name != "nt":
        return shutil.which("bash")
    for candidate in (os.environ.get("GIT_BASH"), r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


BASH = _bash()


def _state(step: int, *, validations: tuple[int, ...] = (), tokens_a_step: int = 50000, pass_steps: int = 11514) -> dict:
    history = [{"step": k, "loss": round(0.5 - 0.0001 * k, 4), "grad_norm": 5.0 + (k % 7), "learning_rate": 1e-4 * min(k, 128) / 128,
                "mean_token_accuracy": 0.9, "num_tokens": k * tokens_a_step} for k in range(1, step + 1)]
    history += [{"step": k, "eval_loss": round(0.3 - 0.0001 * k, 4)} for k in validations if k <= step]
    return {"global_step": step, "max_steps": pass_steps, "save_steps": 8, "eval_steps": 256, "log_history": history}


def _checkpoint(training: Path, step: int, payload: bytes = b"weights", **state) -> Path:
    folder = training / f"checkpoint-{step}"
    folder.mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(payload)
    (folder / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    (folder / "trainer_state.json").write_text(json.dumps(_state(step, **state)), encoding="utf-8")
    return folder


class Report(unittest.TestCase):
    def test_the_exact_test_and_what_it_can_see(self) -> None:
        self.assertIsNone(report.mcnemar(0, 0))
        self.assertEqual(report.mcnemar(3, 3), 1.0)
        self.assertAlmostEqual(report.mcnemar(6, 0), 2 / 64)
        self.assertAlmostEqual(report.mcnemar(1, 7), 2 * 9 / 256)
        self.assertEqual(report.smallest_visible_difference(128), 6)
        self.assertEqual(report.smallest_visible_difference(4), 5)   # four cases cannot show anything

    def test_the_seconds_of_a_step_leave_out_starts_and_validations(self) -> None:
        def sampled(start: float, end: float, appear: dict[float, int], found: int) -> list[tuple[float, int]]:
            """One sample every 20 seconds, as the job writes them: the newest checkpoint at that moment."""
            out, moment = [], start
            while moment <= end:
                out.append((moment, max([found] + [step for at, step in appear.items() if at <= moment])))
                moment += 20.0
            return out

        # The start finds checkpoint 224 (not timed).  232, 240 and 248 appear 360 s apart: 45 s a step.  256 comes
        # after a validation and is left out; 256 -> 264 is timed again.
        samples = sampled(0.0, 2300.0, {400.0: 232, 760.0: 240, 1120.0: 248, 1900.0: 256, 2260.0: 264}, found=224)
        # A new start after a preemption finds 264: 264 -> 272 is not timed, 272 -> 280 is.
        samples += sampled(9000.0, 9800.0, {9400.0: 272, 9760.0: 280}, found=264)
        values = report.step_seconds(samples, save_steps=8, eval_steps=256)
        self.assertEqual(values, [45.0, 45.0, 45.0, 45.0])
        self.assertEqual(report.step_seconds([], save_steps=8, eval_steps=256), [])

    def _tree(self, folder: Path, solved: dict[tuple[str, int], set[str]], reference: set[str] | None = None) -> None:
        """Two passes (classic done at 1,536, compact_v1 at step 1,600 of the whole pass) and the evaluations named."""
        cases = {f"r0_{k:02d}": family for k, family in enumerate(["cb2_split"] * 6 + ["control_rx"] * 3 + ["hif_harmonic"] * 3)}
        out, logs = folder / "out", folder / "logs"
        logs.mkdir(parents=True)
        (out / "pass_kernel.txt").parent.mkdir(parents=True)
        (out / "pass_kernel.txt").write_text("sdpa_windowed\n", encoding="utf-8")
        for index, arm in enumerate(report.ARMS):
            training = out / f"pass_{arm}" / "training"
            step = 1536 if arm == "classic" else 1600
            _checkpoint(training, step, validations=(256, 512, 768, 1024, 1280, 1536), tokens_a_step=52000 - 15000 * index)
            if arm == "classic":
                (training / "trainer_state.json").write_text((training / "checkpoint-1536" / "trainer_state.json").read_text(encoding="utf-8"), encoding="utf-8")
                (out / "pass_classic" / "pass.done").write_text(json.dumps(
                    {"arm": arm, "attention": "sdpa_windowed", "source_commit": "abc", "stopped_after_step": 1536,
                     "recipe": "lr=1e-4 beta2=0.99 warmup=128 tf32=0 guard=1", "reload_check_passed": True}), encoding="utf-8")
            else:
                guard = training / "collapse_guard"
                guard.mkdir()
                (guard / "events.jsonl").write_text('{"step": 900}\n', encoding="utf-8")
            seconds = 45 - 15 * index
            (logs / f"progress-train-{arm}-77.csv").write_text(
                "".join(f"{1000 + 20 * k},{8 * (20 * k // (8 * seconds))}\n" for k in range(200)), encoding="utf-8")
        def write(target: Path, done: set[str], prompt_format: str) -> None:
            episodes = [{"scenario_id": case, "class": family, "solved": case in done} for case, family in cases.items()]
            payload = {"settings": {"prompt_format": prompt_format} if prompt_format != "classic" else {},
                       "summary": {"totals": {"cases": len(cases), "solved": len(done), "strict_solved": len(done), "false_resolved": 1,
                                              "prompt_limit": 0, "damaged_healthy_objects": 2, "tool_errors": 3},
                                   "mean_actions": 5.5, "prompt_tokens": {"median": 11000 if prompt_format == "classic" else 8000}},
                       "episodes": episodes}
            target.mkdir(parents=True)
            (target / "evaluation.json").write_text(json.dumps(payload), encoding="utf-8")
        for (arm, step), done in solved.items():
            write(out / "eval" / arm / f"step_{step}" / "panel128", done, arm)
        if reference is not None:
            write(out / "eval" / "ref_sft4864" / "panel128", reference, "classic")

    def test_the_arms_are_paired_at_the_steps_both_were_evaluated_at(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            classic = {"r0_00", "r0_01", "r0_02", "r0_06", "r0_09"}
            compact = {"r0_00", "r0_01", "r0_03", "r0_04", "r0_06", "r0_07", "r0_09"}
            self._tree(folder, {("classic", 768): classic, ("compact_v1", 768): compact, ("compact_v1", 1536): compact | {"r0_02"}},
                       reference={"r0_00", "r0_05"})
            result = report.compare(folder / "out", folder / "logs")
            self.assertEqual(result["finished"], {"classic": True, "compact_v1": False})
            rows = result["evaluations"]["panel128"]
            self.assertEqual([(row["adapter"], row["step"], row["solved"]) for row in rows],
                             [("classic", 768, 5), ("compact_v1", 768, 7), ("compact_v1", 1536, 8), ("reference sft4864", None, 2)])
            self.assertEqual(result["evaluations"]["old300"], [])
            pair, = result["arm_pairs"]                              # step 1,536 has one arm only
            self.assertEqual((pair["evaluation"], pair["step"]), ("panel128", 768))
            pairs = pair["paired"]
            self.assertEqual({key: pairs["all"][key] for key in ("cases", "both", "first_only", "second_only", "neither", "net_for_second")},
                             {"cases": 12, "both": 4, "first_only": 1, "second_only": 3, "neither": 4, "net_for_second": 2})
            self.assertAlmostEqual(pairs["all"]["exact_two_sided_p"], 2 * 5 / 16)
            self.assertEqual((pairs["conventional compound"]["cases"], pairs["conventional compound"]["first_only"],
                              pairs["conventional compound"]["second_only"]), (6, 1, 2))
            self.assertEqual(pairs["with a disturbance"]["both"], 1)
            self.assertEqual((pairs["first_only_cases"], pairs["second_only_cases"]), (["r0_02"], ["r0_03", "r0_04", "r0_07"]))
            against = {(entry["adapter"], entry["step"]): entry["paired"]["all"] for entry in result["reference_pairs"]}
            self.assertEqual(sorted(against), [("classic", 768), ("compact_v1", 768), ("compact_v1", 1536)])
            self.assertEqual((against[("compact_v1", 768)]["first_only"], against[("compact_v1", 768)]["second_only"]), (1, 6))
            training = result["training"]
            self.assertEqual((training["classic"]["steps"], training["compact_v1"]["steps"]), (1536, 1600))
            self.assertEqual((training["classic"]["tokens_per_step"], training["compact_v1"]["tokens_per_step"]), (52000, 37000))
            self.assertEqual(training["tokens_per_step_ratio"], round(37000 / 52000, 4))
            self.assertEqual((training["classic"]["seconds_per_step"]["median"], training["compact_v1"]["seconds_per_step"]["median"]), (45.0, 30.0))
            self.assertEqual(training["classic"]["validation_loss"]["768"], round(0.3 - 0.0768, 4))
            self.assertEqual((training["classic"]["collapse_guard_events"], training["compact_v1"]["collapse_guard_events"]), (0, 1))
            self.assertEqual((training["classic"]["attention"], training["compact_v1"]["attention"]), ("sdpa_windowed", "sdpa_windowed"))
            text = report.markdown(result)
            self.assertIn("classic: pass done, compact_v1: pass not done", text)
            self.assertIn("| all | 12 | 4 | 1 | 3 | 4 | 0.625 | 6 |", text)
            self.assertIn("### panel128: compact_v1 at step 1536 against reference sft4864", text)
            self.assertEqual(report.main(["--out", str(folder / "out")]), 0)
            self.assertEqual(json.loads((folder / "out" / "report" / "report.json").read_text(encoding="utf-8")), json.loads(json.dumps(result)))

    def test_an_evaluation_in_the_wrong_format_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self._tree(folder, {("classic", 768): set(), ("compact_v1", 768): set()})
            path = folder / "out" / "eval" / "compact_v1" / "step_768" / "panel128" / "evaluation.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["settings"] = {}
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "prompted in classic"):
                report.compare(folder / "out", folder / "logs")

    def test_nothing_yet_is_a_report_too(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            result = report.compare(Path(name) / "out", Path(name) / "logs")
            self.assertEqual((result["training"], result["arm_pairs"]), ({"classic": None, "compact_v1": None}, []))
            self.assertIn("pass not done", report.markdown(result))

    def test_the_class_groups(self) -> None:
        self.assertEqual(report.class_group("rx_cb_meter"), "conventional compound")
        self.assertEqual(report.class_group("control_cb"), "conventional single and clean")
        self.assertEqual(report.class_group("no_error"), "conventional single and clean")
        self.assertEqual(report.class_group("rx_hif_distant"), "with a disturbance")
        self.assertEqual(report.class_group("meter_unbalance"), "with a disturbance")


class Points(unittest.TestCase):
    def test_a_point_keeps_a_copy_of_the_adapter_and_its_format(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            checkpoint = _checkpoint(folder / "training", 768, validations=(256, 512, 768))
            point = folder / "points" / "step_768"
            (point / "adapter.tmp-999").mkdir(parents=True)                 # a copy that was cut short
            record = points.snapshot(checkpoint, point, step=768, arm="compact_v1", prompt_format="compact_v1")
            self.assertEqual((point / "adapter" / "adapter_model.safetensors").read_bytes(), b"weights")
            self.assertTrue((point / "adapter" / "adapter_config.json").is_file())
            self.assertFalse(list(point.glob("adapter.tmp-*")))
            self.assertEqual(json.loads((point / "prompt_format.json").read_text(encoding="utf-8")), {"prompt_format": "compact_v1"})
            self.assertEqual((record["step"], record["adapter_sha256"], record["validation_loss"]["768"]),
                             (768, points.sha256(checkpoint / "adapter_model.safetensors"), round(0.3 - 0.0768, 4)))
            from psse_env.minimal.compact_format import resolve_prompt_format
            self.assertEqual(resolve_prompt_format(point / "adapter", None), "compact_v1")   # as the evaluator finds it
            # A second call leaves the first one's work, even after the pass has made that step again.
            (checkpoint / "adapter_model.safetensors").write_bytes(b"other weights")
            self.assertEqual(points.snapshot(checkpoint, point, step=768, arm="compact_v1", prompt_format="compact_v1"), record)
            self.assertEqual((point / "adapter" / "adapter_model.safetensors").read_bytes(), b"weights")
            self.assertEqual(points.verify(folder / "training", folder / "points"),
                             [{"step": 768, "same_as_the_pass": False, "taken_at": record["taken_at"]}])
            shutil.rmtree(checkpoint)
            self.assertIsNone(points.verify(folder / "training", folder / "points")[0]["same_as_the_pass"])

    def test_a_checkpoint_of_another_step_or_without_weights_is_not_copied(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            checkpoint = _checkpoint(folder / "training", 768)
            with self.assertRaisesRegex(SystemExit, "is at step 768, not at 1536"):
                points.snapshot(checkpoint, folder / "p", step=1536, arm="classic", prompt_format="classic")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"")
            with self.assertRaisesRegex(SystemExit, "missing or empty"):
                points.snapshot(checkpoint, folder / "p", step=768, arm="classic", prompt_format="classic")
            self.assertFalse((folder / "p" / "snapshot.json").exists())
            # An adapter folder that is whole but has no record yet (the call was cut between the two) gets its record.
            (checkpoint / "adapter_model.safetensors").write_bytes(b"weights")
            whole = folder / "q" / "adapter"
            whole.mkdir(parents=True)
            (whole / "adapter_model.safetensors").write_bytes(b"weights")
            (whole / "adapter_config.json").write_text("{}", encoding="utf-8")
            record = points.snapshot(checkpoint, folder / "q", step=768, arm="classic", prompt_format="classic")
            self.assertEqual(record["adapter_bytes"], 7)

    def test_the_receipt_says_what_the_pass_ended_as(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            training = Path(name) / "training"
            training.mkdir()
            (training / "trainer_state.json").write_text(json.dumps(_state(1536, validations=(256, 1536))), encoding="utf-8")
            arguments = dict(arm="classic", prompt_format="classic", stop_step=1536, pass_steps=11514, train_rows=46054,
                             source_commit="abc", attention="stock", stack="torch=2.16.0+cu132", recipe="lr=1e-4 beta2=0.99")
            with self.assertRaisesRegex(SystemExit, "no adapter"):
                points.receipt(training, Path(name) / "pass.done", **arguments)
            (training / "lora").mkdir()
            (training / "lora" / "adapter_model.safetensors").write_bytes(b"weights")
            with self.assertRaisesRegex(SystemExit, "ended at step 1536, not at 11514"):
                points.receipt(training, Path(name) / "pass.done", **{**arguments, "stop_step": 11514})
            # The trainer's reload check did not pass: the pass is kept, and the receipt says so.
            (training / "research_run.json").write_text(json.dumps({"passed": False, "reload": {"adapter_reloaded": True}}), encoding="utf-8")
            (training / "collapse_guard").mkdir()
            (training / "collapse_guard" / "events.jsonl").write_text("{}\n{}\n", encoding="utf-8")
            payload = points.receipt(training, Path(name) / "pass.done", **arguments)
            self.assertEqual(json.loads((Path(name) / "pass.done").read_text(encoding="utf-8")), payload)
            self.assertEqual((payload["stopped_after_step"], payload["reload_check_passed"], payload["adapter_reloaded"],
                              payload["collapse_guard_events"], payload["validation_loss"]["1536"], payload["tokens_seen"]),
                             (1536, False, True, 2, round(0.3 - 0.1536, 4), 1536 * 50000))
            self.assertIn('"stopped_after_step": 1536,', (Path(name) / "pass.done").read_text(encoding="utf-8"))   # stage_eval greps this

    def test_the_rows_must_be_of_the_contract_and_the_format(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            row = lambda **metadata: json.dumps({"metadata": {"protocol": "minimal_env_v2", **metadata}}) + "\n"
            (folder / "train.jsonl").write_text(row(prompt_format="compact_v1") * 5 + "\n", encoding="utf-8")
            (folder / "validation.jsonl").write_text(row(prompt_format="compact_v1") * 2, encoding="utf-8")
            self.assertEqual(points.count_rows(folder / "train.jsonl", folder / "validation.jsonl", "minimal_env_v2", "compact_v1"), 5)
            with self.assertRaisesRegex(SystemExit, "written in compact_v1, not in classic"):
                points.count_rows(folder / "train.jsonl", folder / "validation.jsonl", "minimal_env_v2", "classic")
            with self.assertRaisesRegex(SystemExit, "not of minimal_env_v1"):
                points.count_rows(folder / "train.jsonl", folder / "validation.jsonl", "minimal_env_v1", "compact_v1")
            (folder / "validation.jsonl").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "no row"):
                points.count_rows(folder / "train.jsonl", folder / "validation.jsonl", "minimal_env_v2", "compact_v1")


class Smoke(unittest.TestCase):
    """The smoke's report on stand-ins for the trainer's files."""

    def run_of(self, smoke: Path, arm: str, folder: str, name: str, kernel: str, *, first: int = 1, stop: int = 8, seconds: float = 30.0,
               shift: float = 0.0, reached: int | None = None, adapter: bool = True, calls: tuple[int, int] | None = None,
               tables: str | None = "memory-mapped", betas: list[float] | None = (0.9, 0.99), stamped: bool = True) -> dict:
        directory = smoke / f"{arm}_{folder}"
        training = directory / "training"
        training.mkdir(parents=True, exist_ok=True)
        reached = stop if reached is None else reached
        history = [{"step": k, "loss": round(1.0 + 0.01 * k + (shift if k >= first else 0.0), 4), "grad_norm": 40.0 + k,
                    "learning_rate": 1e-4 * k / 128} for k in range(1, reached + 1)]
        history.append({"step": reached, "eval_loss": 1.1})
        own = max(0, reached - first + 1)
        history.append({"step": reached, "train_runtime": seconds * own + 20.0})
        (training / "trainer_state.json").write_text(json.dumps({"global_step": reached, "log_history": history}), encoding="utf-8")
        lines = []
        if tables == "kept":
            lines.append(f"{1.0:10.3f} [compact rows] 32 + 8 rows kept in /x in 1.0 s; later starts memory-map them")
        if tables in ("kept", "memory-mapped"):      # the second rank of a first start reads what the first rank kept
            lines.append(f"{2.0:10.3f} [compact rows] 32 + 8 rows memory-mapped from /x in 0.1 s")
        if tables == "broken":
            lines.append(f"{1.0:10.3f} [compact rows] not kept in /x (TypeError: no such argument); this start trains on the rows it built")
        if stamped:
            lines += [f"{5.0 + seconds * index:10.3f} {{'loss': '1.0', 'grad_norm': '4.0', 'learning_rate': '1e-06'}}" for index in range(own)]
        if calls:
            lines += [f"{999.0:10.3f} [windowed attention] {calls[0]} calls computed over the window, {calls[1]} by the stock function"] * 2
        (directory / f"trainer_{name}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (directory / f"gpu_{name}.csv").write_text("t, 0, 41000, 99\nt, 1, 43000, 98\nt, 0, 39000, 97\n", encoding="utf-8")
        if adapter:
            (training / "lora").mkdir(exist_ok=True)
            (training / "lora" / "adapter_model.safetensors").write_bytes(b"weights")
            (training / "research_run.json").write_text(json.dumps({"passed": True, "reload": {"adapter_reloaded": True}}), encoding="utf-8")
        with patch.object(smoke_report, "saved_betas", return_value=list(betas) if betas else None):
            return smoke_report.phase(directory, arm=arm, name=name, kernel=kernel, stop=stop, exit_code=0, first_step=first)

    def whole(self, smoke: Path, *, windowed: dict | None = None, self_check: str = "passed", resumed_shift: float = 0.002,
              first_shift: float = 0.001, evaluation: int | None = 4) -> None:
        smoke.mkdir(parents=True, exist_ok=True)
        if self_check != "not run":
            (smoke / f"kernel_selfcheck.{'txt' if self_check == 'passed' else 'failed'}").write_text("self-check\n", encoding="utf-8")
        for arm in ("classic", "compact_v1"):
            self.run_of(smoke, arm, "stock", "stock", "stock", tables="kept")
            if self_check == "passed":
                self.run_of(smoke, arm, "windowed", "windowed", "sdpa_windowed", **{"seconds": 18.0, "shift": 0.001, "calls": (640, 128), **(windowed or {})})
        self.run_of(smoke, "compact_v1", "resume", "first", "stock", stop=4, shift=first_shift)
        self.run_of(smoke, "compact_v1", "resume", "resumed", "stock", first=5, shift=resumed_shift)
        self.run_of(smoke, "compact_v1", "resume", "finish", "stock", first=9)
        if evaluation is not None:
            target = smoke / "eval_compact_v1"
            target.mkdir(exist_ok=True)
            (target / "evaluation.json").write_text(json.dumps({"settings": {"prompt_format": "compact_v1"},
                                                                 "summary": {"totals": {"cases": evaluation, "solved": 0, "tool_errors": 1}}}), encoding="utf-8")

    def decide(self, smoke: Path) -> dict:
        return smoke_report.decide(smoke, ("classic", "compact_v1"), resume_arm="compact_v1", beta2=0.99, warmup=128, learning_rate=1e-4,
                                   evaluation=smoke / "eval_compact_v1", evaluation_cases=4)

    ARGUMENTS = ["--arms", "classic", "compact_v1", "--resume-arm", "compact_v1", "--beta2", "0.99", "--warmup", "128", "--learning-rate", "1e-4",
                 "--evaluation-cases", "4"]

    def test_one_run_is_read_from_the_trainers_state_and_the_stamped_log(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            record = self.run_of(Path(name), "compact_v1", "stock", "stock", "stock", tables="kept")
            self.assertTrue(record["ok"])
            self.assertEqual((record["reached_step"], len(record["steps"]), record["seconds_per_step_median"]), (8, 8, 30.0))
            self.assertEqual((record["steps"][0]["seconds"], record["steps"][1]["seconds"]), (None, 30.0))   # nothing marks the first step's start
            self.assertEqual(record["seconds_per_step_of_the_loop"], 32.5)                                   # (8 x 30 + 20) / 8
            self.assertEqual(record["peak_card_mib"], {"0": 41000.0, "1": 43000.0})
            self.assertEqual((record["reload_check_passed"], record["adapter_written"], record["betas"], record["row_tables"]),
                             (True, True, [0.9, 0.99], ["kept", "memory-mapped"]))
            resumed = self.run_of(Path(name), "compact_v1", "resume", "resumed", "stock", first=5)
            self.assertEqual(([step["step"] for step in resumed["steps"]], resumed["ok"]), ([5, 6, 7, 8], True))
            # A start from the last step's own checkpoint trains nothing and must still leave the adapter.
            finish = self.run_of(Path(name), "compact_v1", "resume", "finish", "stock", first=9)
            self.assertEqual((finish["steps"], finish["ok"], finish["seconds_per_step_of_the_loop"]), ([], True, None))
            past = self.run_of(Path(name), "compact_v1", "resume", "finish", "stock", first=9, reached=9)   # it trained one step more
            self.assertFalse(past["ok"])
            short = self.run_of(Path(name), "classic", "stock", "stock", "stock", reached=6)
            self.assertFalse(short["ok"])
            bare = self.run_of(Path(name), "classic", "windowed", "windowed", "sdpa_windowed", adapter=False, calls=(640, 128))
            self.assertEqual((bare["ok"], bare["kernel_calls"]), (False, {"windowed": 1280, "stock": 256}))   # both ranks' lines

    def test_the_windowed_kernel_is_chosen_when_it_agrees_and_is_faster(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            smoke = Path(name)
            self.whole(smoke)
            result = self.decide(smoke)
            self.assertEqual((result["passed"], result["kernel"], result["problems"], result["why_not_windowed"]), (True, "sdpa_windowed", [], []))
            self.assertEqual((result["noise"], result["kernel_bound"]), (0.001, 0.02))            # the floor, well above the noise
            entry = result["arms"]["compact_v1"]
            self.assertEqual((entry["repeat_largest_loss_difference"], entry["resume_largest_loss_difference"], entry["resume_bound"]), (0.001, 0.002, 0.02))
            self.assertEqual((result["arms"]["classic"]["windowed_seconds_ratio"], result["arms"]["classic"]["windowed_seconds_from"]),
                             (0.6, "the steps' own times"))
            self.assertEqual(result["evaluation"], {"cases": 4, "solved": 0, "tool_errors": 1, "prompt_format": "compact_v1"})
            self.assertEqual(smoke_report.main(["decide", str(smoke), *self.ARGUMENTS, "--evaluation", str(smoke / "eval_compact_v1")]), 0)
            self.assertEqual((smoke / "kernel.txt").read_text(encoding="utf-8"), "sdpa_windowed\n")
            self.assertEqual(json.loads((smoke / "smoke.done").read_text(encoding="utf-8"))["kernel"], "sdpa_windowed")
            text = (smoke / "smoke.md").read_text(encoding="utf-8")
            self.assertIn("**Passed.** Kernel for the passes: **sdpa_windowed**.", text)
            self.assertIn("Resumed against unbroken, steps five to eight: 0.002 (bound 0.02)", text)

    def test_the_stock_kernel_is_kept_when_the_windowed_one_was_measured_and_falls_short(self) -> None:
        for change, reason in ((dict(windowed=dict(seconds=29.0)), "takes 0.967 of a stock one"),
                               (dict(windowed=dict(shift=0.03)), "differ from the stock ones by 0.03"),
                               (dict(windowed=dict(calls=(0, 768))), "no attention call was computed over the window"),
                               (dict(windowed=dict(reached=5)), "the windowed run did not reach its last step"),
                               (dict(self_check="failed"), "own check against the stock attention did not pass")):
            with tempfile.TemporaryDirectory() as name:
                smoke = Path(name)
                self.whole(smoke, **change)
                result = self.decide(smoke)
                self.assertEqual((result["passed"], result["kernel"], result["problems"]), (True, "stock", []), change)   # the smoke still passes
                self.assertTrue(any(reason in why for why in result["why_not_windowed"]), result["why_not_windowed"])
                self.assertEqual(smoke_report.main(["decide", str(smoke), *self.ARGUMENTS, "--evaluation", str(smoke / "eval_compact_v1")]), 0)
                self.assertEqual((smoke / "kernel.txt").read_text(encoding="utf-8"), "stock\n")

    def test_a_kernel_that_could_not_be_measured_is_not_settled_by_default(self) -> None:
        for change, reason in ((dict(windowed=dict(calls=None)), "did not say how many attention calls"),
                               (dict(self_check="not run"), "was not run")):
            with tempfile.TemporaryDirectory() as name:
                smoke = Path(name)
                self.whole(smoke, **change)
                (smoke / "kernel.txt").write_text("sdpa_windowed\n", encoding="utf-8")       # an earlier smoke's choice
                result = self.decide(smoke)
                self.assertFalse(result["passed"], change)
                self.assertTrue(any("could not be judged" in problem and reason in problem for problem in result["problems"]), result["problems"])
                self.assertEqual(smoke_report.main(["decide", str(smoke), *self.ARGUMENTS, "--evaluation", str(smoke / "eval_compact_v1")]), 1)
                self.assertFalse((smoke / "smoke.done").exists())
                self.assertFalse((smoke / "kernel.txt").exists())                              # nothing a pass could take for a choice
        # No step's own line in either log: the whole loop's time decides, and says so.
        with tempfile.TemporaryDirectory() as name:
            smoke = Path(name)
            self.whole(smoke, windowed=dict(stamped=False))
            for arm in ("classic", "compact_v1"):
                self.run_of(smoke, arm, "stock", "stock", "stock", tables="kept", stamped=False)
            result = self.decide(smoke)
            self.assertEqual((result["passed"], result["kernel"]), (True, "sdpa_windowed"))
            self.assertEqual((result["arms"]["classic"]["windowed_seconds_ratio"], result["arms"]["classic"]["windowed_seconds_from"]),
                             (round(20.5 / 32.5, 3), "the whole loop's time"))

    def test_a_resume_that_does_not_go_on_as_the_unbroken_run_fails_the_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as name:      # other rows after the resume: losses far from the unbroken run's
            smoke = Path(name)
            self.whole(smoke, resumed_shift=0.5)
            result = self.decide(smoke)
            self.assertFalse(result["passed"])
            self.assertTrue(any("after the resume the losses differ from the unbroken run's by 0.5 (bound 0.02)" in problem for problem in result["problems"]))
        with tempfile.TemporaryDirectory() as name:      # noisy runs widen the bound, but never past the cap
            smoke = Path(name)
            self.whole(smoke, first_shift=0.012, resumed_shift=0.03)
            result = self.decide(smoke)
            self.assertEqual((result["passed"], result["arms"]["compact_v1"]["resume_bound"], result["kernel_bound"]), (True, 0.036, 0.024))
            self.whole(smoke, first_shift=0.04, resumed_shift=0.06)
            result = self.decide(smoke)
            self.assertEqual(result["arms"]["compact_v1"]["resume_bound"], 0.05)
            self.assertTrue(any("by 0.06 (bound 0.05)" in problem for problem in result["problems"]))
            self.whole(smoke, first_shift=0.08, resumed_shift=0.0)
            self.assertTrue(any("two runs of the same four steps differ by 0.08" in problem for problem in self.decide(smoke)["problems"]))
        for missing, problem in (("phase_resumed.json", "compact_v1: the resumed run did not reach its last step with an adapter"),
                                 ("phase_finish.json", "compact_v1: the start from the last step's checkpoint did not reach its last step with an adapter"),
                                 ("phase_first.json", "compact_v1: the run stopped half way did not reach its last step with an adapter")):
            with tempfile.TemporaryDirectory() as name:
                smoke = Path(name)
                self.whole(smoke)
                (smoke / "compact_v1_resume" / missing).unlink()
                self.assertIn(problem, self.decide(smoke)["problems"])

    def test_a_reading_that_is_missing_fails_the_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as name:      # a stock run that stopped short
            smoke = Path(name)
            self.whole(smoke)
            self.run_of(smoke, "classic", "stock", "stock", "stock", reached=5, tables="kept")
            result = self.decide(smoke)
            self.assertIn("classic: the stock run did not reach its last step with an adapter", result["problems"])
            self.assertEqual(smoke_report.main(["decide", str(smoke), *self.ARGUMENTS, "--evaluation", str(smoke / "eval_compact_v1")]), 1)
            self.assertFalse((smoke / "smoke.done").exists())
        with tempfile.TemporaryDirectory() as name:      # the optimizer: another beta2, or none that could be read
            smoke = Path(name)
            self.whole(smoke)
            self.run_of(smoke, "compact_v1", "stock", "stock", "stock", tables="kept", betas=(0.9, 0.999))
            self.run_of(smoke, "classic", "stock", "stock", "stock", tables="kept", betas=None)
            self.assertEqual(self.decide(smoke)["problems"], ["classic stock: the saved optimizer could not be read (no beta2 to check)",
                                                              "compact_v1 stock: the saved optimizer holds beta2 0.999, not 0.99"])
        with tempfile.TemporaryDirectory() as name:      # the row tables: not kept, or never mentioned
            smoke = Path(name)
            self.whole(smoke)
            self.run_of(smoke, "classic", "stock", "stock", "stock", tables="broken")
            self.run_of(smoke, "compact_v1", "stock", "stock", "stock", tables=None)
            problems = self.decide(smoke)["problems"]
            self.assertTrue(any(problem.startswith("classic stock: the row tables: not kept in /x (TypeError") for problem in problems), problems)
            self.assertIn("compact_v1: the stock run said nothing about its row tables (a pass would build them at every start)", problems)
        with tempfile.TemporaryDirectory() as name:      # the evaluation: not written, or of fewer cases
            smoke = Path(name)
            self.whole(smoke, evaluation=None)
            self.assertTrue(any("did not write its result" in problem for problem in self.decide(smoke)["problems"]))
            self.whole(smoke, evaluation=3)
            self.assertTrue(any("did not write its result (cases: 3)" in problem for problem in self.decide(smoke)["problems"]))


class Scripts(unittest.TestCase):
    def text(self, name: str) -> str:
        return (CELL / name).read_text(encoding="utf-8")

    def test_the_files_are_there_with_unix_line_ends(self) -> None:
        for name in SCRIPTS + ("report.py", "points.py", "smoke_report.py", "expected_rows.json", "README.md"):
            data = (CELL / name).read_bytes()
            self.assertTrue(data, name)
            self.assertNotIn(b"\r\n", data, name)
        self.assertTrue((REPO / "research" / "hpc" / "window_kernel_smoke_20261226" / "stamp.py").is_file())   # the smoke times its steps with it

    def test_only_this_cells_folder_is_written(self) -> None:
        other = re.compile(r"/scratch/yx3882/[A-Za-z0-9_.-]+")
        # Read by this cell and never written: the stack and the model cache, the SFT-v2.1 rows, the two evaluation
        # suites and the reference adapter, and (deploy only) the checkout the new clone is made from.
        read_only = {STACK, "/scratch/yx3882/.cache", "/scratch/yx3882/minimal_v2_1_sft_20261220",
                     "/scratch/yx3882/v2_probe_20261214", "/scratch/yx3882/compound_rl_20261107"}
        for name in SCRIPTS:
            for found in other.findall(self.text(name)):
                self.assertIn(found, read_only | {WORK}, f"{name} names {found}")
        for name in ("stage_rows.sbatch", "stage_smoke.sbatch", "stage_train.sbatch", "stage_gate.sbatch", "stage_seal.sbatch", "stage_eval.sbatch",
                     "submit_cell.sh", "status_cell.sh"):
            self.assertIn(f"WORK={WORK}\n", self.text(name), name)
        # Every write goes under the cell's own variables.
        allowed = {"$LOGS", "$OUT", "$ROWS", "$TRAIN_DIR", "$STAGE_DIR", "$EVAL_DIR", "$FAIL_MARKER", "$FAILED_STARTS", "$PROGRESS_CSV", "$RECEIPT", "$SMOKE",
                   "$RESUME", "$EVAL_SMOKE", "$POINTS_DIR", "$DATA", "$dir", "$folder", "$kept", "$beside", "$WORK"}
        for name in ("cell.env", "stage_rows.sbatch", "stage_smoke.sbatch", "stage_train.sbatch", "stage_gate.sbatch", "stage_seal.sbatch",
                     "stage_eval.sbatch"):
            for line in self.text(name).splitlines():
                if line.lstrip().startswith("#"):
                    continue
                for target in re.findall(r"(?:>>?|tee(?: -a)?|mkdir -p|rm -r?f|mv -f)\s+\"?(\$\{?[A-Za-z_]+)", line):
                    self.assertIn(target.replace("{", ""), allowed, f"{name}: {line.strip()}")
        # The libraries' caches too: under the cell, not under the stack's folder or the home directory.
        environment = self.text("cell.env")
        for variable in ("HF_DATASETS_CACHE", "HF_MODULES_CACHE", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            self.assertIn(f'{variable}="$WORK/cache/', environment)

    def test_the_trainer_is_called_as_the_v2_1_base_pass_calls_it_but_for_the_recipe(self) -> None:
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
        ours = options(self.text("cell.env"), '"$TORCHRUN" --standalone', '"$@"')
        # What the SFT-v2.1 pass passes through variables, as its base pass on two cards resolves them (its cell.env).
        theirs.update({"--no-load-in-4bit": "", "--optimizer": "adamw_torch_fused", "--tf32": "", "--bf16-full-eval": ""})
        different = {key: (theirs.get(key), ours.get(key)) for key in sorted(set(theirs) | set(ours)) if theirs.get(key) != ours.get(key)}
        self.assertEqual(different, {
            "--adam-beta2": (None, "$SFT_ADAM_BETA2"),                            # the recipe: 0.99
            "--warmup-steps": (None, "$SFT_WARMUP_STEPS"),                        # the recipe: 128
            "--tf32": ("", None),                                                 # the recipe: off (precision_args, when SFT_TF32=1)
            "--learning-rate": ("$START_LEARNING_RATE", "$SFT_LEARNING_RATE"),   # 1e-4 from the base model in both
            "--max-steps": ("$target_steps", "$max_steps"),                       # the whole pass; the stop is a variable
            "--save-steps": ("$SAVE_STEPS", "$save_steps"), "--eval-steps": ("$EVAL_STEPS", "$eval_steps"),
            "--train": ("$TRAIN_ROWS", "$train"), "--validation": ("$VALIDATION_ROWS", "$validation"),
            "--output-dir": ("$target_dir", "$output_dir"),
            "--reload-canary-pool": (None, "8"),                                  # the reload check may try eight rows
            "--run-name": ("$SFT_RUN_NAME-$MODE-$START_NAME", "$run_name"),
        })
        env = self.text("cell.env")
        theirs_env = (V21_CELL / "cell.env").read_text(encoding="utf-8")
        for setting in ("SFT_SEED=20261107", "TRAIN_MAX_LENGTH=32768", "SFT_KEEP_NEWEST=4", "MODEL_CHOICE=12b", "ENV_CONTRACT=minimal_env_v2",
                        "EVAL_MAX_ACTIONS=16", "EVAL_TABLE_VERSIONS=2", "export PYTHONHASHSEED=0"):
            self.assertIn(setting, env)
            self.assertIn(setting, theirs_env)
        for setting in ("SFT_LEARNING_RATE=${SFT_LEARNING_RATE:-1e-4}", "SFT_ADAM_BETA2=${SFT_ADAM_BETA2:-0.99}", "SFT_WARMUP_STEPS=${SFT_WARMUP_STEPS:-128}",
                        "SFT_TF32=${SFT_TF32:-0}", "SFT_COLLAPSE_GUARD=${SFT_COLLAPSE_GUARD:-1}", "SFT_GPUS=2", "SFT_BATCH_SIZE=1", "SFT_GRAD_ACCUM=2",
                        # On for every card: "auto" turned it off on the B200 cards, and the first link there ran out of memory.
                        "SFT_GRADIENT_CHECKPOINTING=${SFT_GRADIENT_CHECKPOINTING:-on}", "TRAIN_FAILED_STARTS_MAX=${V22_FAILED_STARTS_MAX:-3}",
                        f"STACK={STACK}", "PY=$STACK/venv/bin/python", "TORCHRUN=$STACK/venv/bin/torchrun", "export USE_HUB_KERNELS=0",
                        "export PSSE_SFT_COLLAPSE_GUARD=1", "MAIN_ARM=${V22_MAIN_ARM:-compact_v1}", "CONTROL_STEPS=${V22_CONTROL_STEPS:-1536}"):
            self.assertIn(setting, env)
        self.assertIn("SFT_LEARNING_RATE_BASE=1e-4", theirs_env)
        train = self.text("stage_train.sbatch")
        self.assertIn("export PSSE_SFT_STOP_AFTER_STEP=$ARM_STOP_STEP", train)
        self.assertIn('run_trainer "$TRAIN_DIR" "$TRAIN_ROWS" "$VALIDATION_ROWS" "$PASS_STEPS" "$SFT_SAVE_STEPS" "$SFT_EVAL_STEPS" "$KERNEL"', train)
        for name in ("cell.env", "stage_train.sbatch", "stage_smoke.sbatch"):
            self.assertNotIn("--publish-best-eval-checkpoint", self.text(name))   # the adapter evaluated is the one after the last step
        self.assertIn('--prompt-format "$PROMPT_FORMAT"', self.text("stage_eval.sbatch"))
        # The smoke calls the same function with the schedule of the whole pass.
        self.assertIn('run_trainer "$dir/training" "$SMOKE/rows_$arm/train.jsonl" "$SMOKE/rows_$arm/validation.jsonl" "$PASS_STEPS"', self.text("stage_smoke.sbatch"))

    def test_nothing_about_a_queued_job_is_changed(self) -> None:
        # This cluster refuses a user's hold, release, top, nice and update of a queued job: the cell's jobs wait for
        # one another through dependencies alone.  (A gate puts itself back in the queue; that is not such a change.)
        for name in SCRIPTS:
            text = "\n".join(line for line in self.text(name).splitlines() if not line.lstrip().startswith("#"))
            for refused in ("scontrol release", "scontrol hold", "scontrol uhold", "scontrol update", "scontrol top", "--hold", "--nice"):
                self.assertNotIn(refused, text, name)
        self.assertIn('scontrol requeue "${SLURM_JOB_ID:-0}" ||', self.text("stage_gate.sbatch"))     # and going on if that is refused
        submit = self.text("submit_cell.sh")
        self.assertIn('"${gate:+afterok:$gate}"', submit)
        self.assertIn("--kill-on-invalid-dep=yes", submit)

    def test_gpu_jobs_ask_for_the_wide_pool_and_may_be_preempted(self) -> None:
        for name, cards in (("stage_train.sbatch", "a100|h100|h200|rtx6000|b200"), ("stage_smoke.sbatch", "a100|h100|h200|rtx6000|b200"),
                            ("stage_eval.sbatch", "l40s|a100|rtx6000")):
            text = self.text(name)
            self.assertIn(f"#SBATCH --constraint={cards}\n", text)
            self.assertIn("#SBATCH --comment=preemption=yes;requeue=true\n", text)
            self.assertIn("#SBATCH --requeue\n", text)
            self.assertIn("#SBATCH --account=torch_pr_627_general\n", text)
            self.assertNotIn("--partition", text)
        for name in ("stage_rows.sbatch", "stage_seal.sbatch", "stage_gate.sbatch"):
            self.assertNotIn("--gres", self.text(name))
            # The short CPU partition: jobs start there within seconds; "cs" had 1,358 waiting on 2026-12-28.
            self.assertIn("#SBATCH --partition=cpu_short\n", self.text(name))
            limit = re.search(r"^#SBATCH --time=(\d+):(\d\d):(\d\d)$", self.text(name), re.M)
            self.assertLessEqual(int(limit.group(1)) * 3600 + int(limit.group(2)) * 60 + int(limit.group(3)), 6 * 3600, name)   # its limit
        gate = self.text("stage_gate.sbatch")
        self.assertIn("#SBATCH --time=06:00:00\n", gate)
        self.assertIn("#SBATCH --requeue\n", gate)
        self.assertIn("GATE_REQUEUE_AFTER=${GATE_REQUEUE_AFTER:-18000}", self.text("cell.env"))   # five hours, before the limit

    def test_the_pass_is_laid_out_for_the_expected_rows(self) -> None:
        expected = json.loads(self.text("expected_rows.json"))
        self.assertEqual(expected["selection"]["kept"], expected["selection"]["protected"] + expected["selection"]["restored"] + expected["selection"]["copies"])
        for both in expected["files"].values():
            self.assertEqual(both["classic"]["rows"], both["compact_v1"]["rows"])
        env = self.text("cell.env")
        rows = expected["selection"]["kept"]
        self.assertIn(f"TRAIN_ROWS_EXPECTED={rows}\n", env)
        self.assertIn(f"PASS_STEPS={-(-rows // 4)}\n", env)                # two cards, one row each, two accumulations
        self.assertEqual(-(-rows // 4), 11514)
        points_line = re.search(r'EVAL_POINTS=\$\{V22_EVAL_POINTS:-"([0-9 ]+)"\}', env).group(1)
        self.assertEqual(tuple(int(step) for step in points_line.split()), POINTS_OF_THE_PASS)
        for step in POINTS_OF_THE_PASS:
            self.assertEqual(step % 128, 0)                                  # a checkpoint the pass keeps
            self.assertLess(step + 16, 11514)                                # copied before the pass ends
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
    """A copy of the cell under ``folder/work`` with its work directory and its stack moved there, a pass of 1,600
    steps, and stand-ins for the cluster's commands, the interpreter's folder and the trainer."""
    work = folder / "work"
    cell = work / "source" / "research" / "hpc" / "sft_v22_20261228"
    if cell.is_dir():
        return cell
    cell.mkdir(parents=True)
    stack = folder / "stack"
    for name in SCRIPTS + ("points.py", "report.py", "smoke_report.py"):
        text = (CELL / name).read_text(encoding="utf-8").replace(WORK, work.as_posix()).replace(STACK, stack.as_posix())
        if name == "cell.env":
            assert "PASS_STEPS=11514\n" in text and "TRAIN_ROWS_EXPECTED=46054\n" in text
            text = text.replace("PASS_STEPS=11514\n", "PASS_STEPS=1600\n").replace("TRAIN_ROWS_EXPECTED=46054\n", "TRAIN_ROWS_EXPECTED=6400\n")
        (cell / name).write_text(text, encoding="utf-8", newline="\n")
    stubs = folder / "bin"
    stubs.mkdir()
    log = (folder / "sbatch.log").as_posix()
    calls = (folder / "calls.log").as_posix()
    (stubs / "sbatch").write_text(
        "#!/usr/bin/env bash\nname=; for a in \"$@\"; do case \"$a\" in --job-name=*) name=${a#--job-name=};; esac; done\n"
        "[[ -n \"${SBATCH_REFUSES:-}\" && \"$name\" == \"$SBATCH_REFUSES\" ]] && { echo 'sbatch: error: stand-in refusal' >&2; exit 1; }\n"
        f"id=$(( 5000 + $(wc -l < {log} 2>/dev/null || echo 0) ))\n"
        f"printf '%s\\t%s\\t%s\\n' \"$id\" \"$name\" \"$*\" >> {log}\necho \"$id\"\n", encoding="utf-8", newline="\n")
    (stubs / "squeue").write_text(
        "#!/usr/bin/env bash\nname=; while (( $# )); do case \"$1\" in -n) name=$2; shift;; esac; shift; done\n"
        f"[[ -n \"$name\" && -s {log} ]] && awk -F'\\t' -v n=\"$name\" '$2 == n {{print $1}}' {log}\nexit 0\n",
        encoding="utf-8", newline="\n")
    for name in ("scontrol", "scancel"):
        (stubs / name).write_text(f"#!/usr/bin/env bash\necho \"{name} $*\" >> {calls}\n", encoding="utf-8", newline="\n")
    (stubs / "git").write_text("#!/usr/bin/env bash\necho abc1234\n", encoding="utf-8", newline="\n")
    (stubs / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\ncase \"$*\" in *-l\\ *) exec sleep 600 ;; *uuid*) printf 'GPU-a\\nGPU-b\\n' ;; *) printf 'Stand-in card, 97887 MiB\\n' ;; esac\n",
        encoding="utf-8", newline="\n")
    # The stack: the interpreter is this one (reading the real repository), the launcher a stand-in for the trainer.
    (stack / "venv" / "bin").mkdir(parents=True)
    (stack / "venv" / "bin" / "python").write_text(
        f"#!/usr/bin/env bash\nexport PYTHONPATH=\"{REPO.as_posix()}\"\nexec \"{Path(sys.executable).as_posix()}\" \"$@\"\n", encoding="utf-8", newline="\n")
    (stack / "venv" / "bin" / "torchrun").write_text(TRAINER_STAND_IN.replace("@CALLS@", calls), encoding="utf-8", newline="\n")
    source_rows = folder / "v21_rows"
    source_rows.mkdir()
    (source_rows / "train.jsonl").write_text("{}\n", encoding="utf-8")
    suites = folder / "suites"
    suites.mkdir()
    for name in ("panel.json", "old300.json"):
        (suites / name).write_text("[]\n", encoding="utf-8")
    reference = folder / "reference"
    reference.mkdir()
    (reference / "adapter_model.safetensors").write_bytes(b"reference")
    return cell


#: What the trainer leaves behind, without training: the checkpoints of a few steps on the way to the stop (the
#: evaluation points among them), then the adapter, the state and the report.  It notes how it was called.
TRAINER_STAND_IN = r"""#!/usr/bin/env bash
set -euo pipefail
echo "torchrun $*" >> @CALLS@
[[ -n "${STAND_IN_EXIT_AT_START:-}" ]] && exit "$STAND_IN_EXIT_AT_START"
out=; while (( $# )); do case "$1" in --output-dir) out=$2; shift;; esac; shift; done
stop=${PSSE_SFT_STOP_AFTER_STEP:?}
state() { printf '{"global_step": %s, "max_steps": 1600, "save_steps": 8, "eval_steps": 256, "log_history": [{"step": %s, "loss": 0.2, "num_tokens": 1000}, {"step": 256, "eval_loss": 0.21}]}\n' "$1" "$1"; }
for step in 760 768 776 784 1528 1536 1544 1552 "$stop"; do
  (( step <= stop )) || continue
  mkdir -p "$out/checkpoint-$step"
  printf 'weights of step %s' "$step" > "$out/checkpoint-$step/adapter_model.safetensors"
  echo '{"peft_type": "LORA"}' > "$out/checkpoint-$step/adapter_config.json"
  state "$step" > "$out/checkpoint-$step/trainer_state.json"
  sleep "${STAND_IN_STEP_SECONDS:-0.6}"
done
[[ -n "${STAND_IN_EXIT_BEFORE_ADAPTER:-}" ]] && exit "$STAND_IN_EXIT_BEFORE_ADAPTER"
mkdir -p "$out/lora"
printf 'weights of step %s' "$stop" > "$out/lora/adapter_model.safetensors"
state "$stop" > "$out/trainer_state.json"
echo "{\"passed\": ${STAND_IN_RELOAD_PASSED:-true}, \"reload\": {\"adapter_reloaded\": true}}" > "$out/research_run.json"
exit "${STAND_IN_EXIT:-0}"
"""


#: A stand-in for the trainer that leaves what the real one leaves, in the real formats: complete checkpoints (the
#: checkpoint selection reads them), the trainer's state and log lines, the adapter and the run's report.  For the
#: smoke's dry run.  It trains nothing: step k "loses" 1 + k / 100.
PYTHON_TRAINER = r"""
import json, os, sys, time
from pathlib import Path
import torch
from safetensors.torch import save_file

args = sys.argv[1:]
value = lambda name, default=None: args[args.index(name) + 1] if name in args else default
out = Path(value("--output-dir"))
stop = int(os.environ["PSSE_SFT_STOP_AFTER_STEP"])
save_steps = int(value("--save-steps"))
kernel = value("--attn-implementation", "stock")
resume = value("--resume-from-checkpoint")
with open(os.environ["STAND_IN_CALLS"], "a", encoding="utf-8") as calls:
    calls.write("trainer " + " ".join(args) + "\n")
tables = Path(os.environ["PSSE_SFT_COMPACT_ROW_CACHE"])
if tables.is_dir():
    print("[compact rows] 32 + 8 rows memory-mapped from x in 0.1 s", file=sys.stderr, flush=True)
else:
    tables.mkdir(parents=True)
    print("[compact rows] 32 + 8 rows kept in x in 1.0 s; later starts memory-map them", file=sys.stderr, flush=True)
    print("[compact rows] 32 + 8 rows memory-mapped from x in 0.1 s", file=sys.stderr, flush=True)
start, history = 0, []
if resume:
    state = json.loads((Path(resume) / "trainer_state.json").read_text(encoding="utf-8"))
    start, history = int(state["global_step"]), [entry for entry in state["log_history"] if "train_runtime" not in entry]
began = time.time()

def checkpoint(step):
    folder = out / f"checkpoint-{step}"
    folder.mkdir(parents=True, exist_ok=True)
    save_file({"lora_A": torch.zeros(2, 2)}, str(folder / "adapter_model.safetensors"))
    (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": "google/gemma-4-12B-it"}), encoding="utf-8")
    torch.save({"param_groups": [{"betas": (0.9, float(value("--adam-beta2")))}], "state": {}}, folder / "optimizer.pt")
    torch.save({"last_epoch": step}, folder / "scheduler.pt")
    for rank in (0, 1):
        torch.save({"python": rank}, folder / f"rng_state_{rank}.pth")
    (folder / "trainer_state.json").write_text(json.dumps({"global_step": step, "log_history": history}), encoding="utf-8")

for step in range(start + 1, stop + 1):
    time.sleep(0.02 if kernel == "sdpa_windowed" else 0.06)
    entry = {"step": step, "loss": round(1.0 + step / 100, 4), "grad_norm": 40.0 + step, "learning_rate": 1e-4 * step / 128}
    history.append(entry)
    print({"loss": str(entry["loss"]), "grad_norm": str(entry["grad_norm"]), "learning_rate": str(entry["learning_rate"])}, flush=True)
    if step % save_steps == 0 or step == stop:
        checkpoint(step)
if kernel == "sdpa_windowed":
    for rank in (0, 1):
        print("[windowed attention] 320 calls computed over the window, 64 by the stock function", file=sys.stderr, flush=True)
final = history + [{"step": stop, "eval_loss": 1.1}, {"step": stop, "train_runtime": time.time() - began}]
(out / "trainer_state.json").write_text(json.dumps({"global_step": stop, "log_history": final}), encoding="utf-8")
(out / "lora").mkdir(exist_ok=True)
save_file({"lora_A": torch.zeros(2, 2)}, str(out / "lora" / "adapter_model.safetensors"))
(out / "lora" / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": "google/gemma-4-12B-it"}), encoding="utf-8")
(out / "research_run.json").write_text(json.dumps({"passed": True, "reload": {"adapter_reloaded": True}}), encoding="utf-8")
"""


def smoke_sandbox(folder: Path) -> Path:
    """The sandbox with what the smoke needs besides: the stand-in trainer above behind the launcher, the real step
    stamper, a kernel check that passes, and a cut of the rows."""
    cell = sandbox(folder)
    source = folder / "work" / "source"
    stack_bin = folder / "stack" / "venv" / "bin"
    (stack_bin / "python_trainer.py").write_text(PYTHON_TRAINER, encoding="utf-8", newline="\n")
    (stack_bin / "torchrun").write_text(
        f'#!/usr/bin/env bash\nwhile [[ "$1" == --* ]]; do shift; done\nshift\nexport STAND_IN_CALLS="{(folder / "calls.log").as_posix()}"\n'
        f'exec "{(stack_bin / "python").as_posix()}" "{(stack_bin / "python_trainer.py").as_posix()}" "$@"\n', encoding="utf-8", newline="\n")
    stamp = source / "research" / "hpc" / "window_kernel_smoke_20261226"
    stamp.mkdir(parents=True)
    shutil.copyfile(REPO / "research" / "hpc" / "window_kernel_smoke_20261226" / "stamp.py", stamp / "stamp.py")
    (source / "psse_env" / "sft").mkdir(parents=True)
    (source / "psse_env" / "sft" / "windowed_attention.py").write_text('print("self-check passed")\n', encoding="utf-8")
    tools = source / "research" / "minimal_env"
    tools.mkdir(parents=True)
    (tools / "row_gate.py").write_text(
        "import sys\nfrom pathlib import Path\nargs = sys.argv[1:]\nvalue = lambda name: args[args.index(name) + 1]\n"
        "out = Path(value('--out-dir')); out.mkdir(parents=True, exist_ok=True)\n"
        "for name, count in (('train', '--train-rows'), ('validation', '--validation-rows')):\n"
        "    lines = Path(value('--' + name)).read_text(encoding='utf-8').splitlines()[: int(value(count))]\n"
        "    (out / (name + '.jsonl')).write_text('\\n'.join(lines) + '\\n', encoding='utf-8')\n", encoding="utf-8")
    for arm in ("classic", "compact_v1"):
        rows_for(folder, arm, count=64)
    return cell


def stub_path(folder: Path) -> str:
    """Shell text that puts the stand-ins first on PATH (as a POSIX path where the shell is Git Bash)."""
    stubs = (folder / "bin").as_posix()
    return f'stubs=$(cygpath -u "{stubs}" 2>/dev/null || echo "{stubs}"); export PATH="$stubs:$PATH" USER=tester;'


def rows_for(folder: Path, arm: str, count: int = 6400) -> None:
    rows = folder / "work" / "data" / "rows" / arm
    rows.mkdir(parents=True)
    line = json.dumps({"metadata": {"protocol": "minimal_env_v2", **({"prompt_format": arm} if arm != "classic" else {})}}) + "\n"
    (rows / "train.jsonl").write_text(line * count, encoding="utf-8")
    (rows / "validation.jsonl").write_text(line * 4, encoding="utf-8")


@unittest.skipIf(BASH is None, "no POSIX shell that reads this system's paths")
class Stages(unittest.TestCase):
    """The job scripts against the stand-ins: a whole training link, the gate, and what each script refuses."""

    def command(self, folder: Path, name: str, **env: str) -> list[str]:
        cell = sandbox(folder)
        settings = {"POINTS_TICK_SECONDS": "0.3", "GATE_POLL_SECONDS": "0.2", "GATE_IDLE_CHECKS": "3", **env}
        exports = "".join(f'export {key}="{value}"; ' for key, value in settings.items())
        return [BASH, "-c", f'{stub_path(folder)} {exports} bash "{(cell / name).as_posix()}"']

    def run_stage(self, folder: Path, name: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(self.command(folder, name, **env), capture_output=True, text=True, timeout=300)

    def calls(self, folder: Path) -> list[str]:
        path = folder / "calls.log"
        return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []

    def test_a_link_of_the_control_trains_to_its_stop_and_keeps_the_point_on_its_way(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            rows_for(folder, "classic")
            out = folder / "work" / "out"
            point = out / "points_classic" / "step_768"
            done = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", SLURM_JOB_ID="4242", SLURM_JOB_NAME="v22-train-classic")
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
            self.assertIn("to step 1536 of 1600; lr 1e-4 beta2 0.99 warm-up 128 tf32 0 guard 1", done.stdout)
            self.assertIn("6400 rows -> a pass of 1600 steps, stopped after 1536; save every 8, validate every 256; evaluation points: 768", done.stdout)
            self.assertIn("attention kernel stock", done.stdout)
            self.assertIn("v22-train-classic-complete", done.stdout)
            trainer, = [line for line in self.calls(folder) if line.startswith("torchrun ")]
            for option in ("--adam-beta2 0.99", "--warmup-steps 128", "--learning-rate 1e-4", "--max-steps 1600", "--save-steps 8", "--eval-steps 256",
                           "--optimizer adamw_torch_fused", "--bf16-full-eval", "--nproc_per_node=2", "--run-name v22-sft-20261228-classic",
                           "--gradient-checkpointing on"):
                self.assertIn(option, trainer)
            self.assertIn("[train:classic] card: Stand-in card, 97887 MiB", done.stdout)
            self.assertNotIn("--tf32", trainer)
            self.assertNotIn("--attn-implementation", trainer)
            self.assertNotIn("--resume-from-checkpoint", trainer)
            # The point: the adapter of step 768, copied while the pass was past it.  Nothing in the queue is touched.
            self.assertEqual((point / "adapter" / "adapter_model.safetensors").read_text(encoding="utf-8"), "weights of step 768")
            self.assertEqual(json.loads((point / "snapshot.json").read_text(encoding="utf-8"))["step"], 768)
            self.assertEqual(json.loads((point / "prompt_format.json").read_text(encoding="utf-8")), {"prompt_format": "classic"})
            self.assertIn("[points:classic] step 768: the adapter is copied", done.stdout)
            self.assertFalse([line for line in self.calls(folder) if line.startswith(("scontrol", "scancel"))])
            self.assertFalse((out / "points_classic" / "step_1536").exists())            # the stop is the arm's end, not a point
            receipt = json.loads((out / "pass_classic" / "pass.done").read_text(encoding="utf-8"))
            self.assertEqual((receipt["arm"], receipt["stopped_after_step"], receipt["pass_steps"], receipt["train_rows"], receipt["attention"],
                              receipt["reload_check_passed"], receipt["recipe"]),
                             ("classic", 1536, 1600, 6400, "stock", True, "lr=1e-4 beta2=0.99 warmup=128 tf32=0 guard=1"))
            self.assertEqual((out / "pass_kernel.txt").read_text(encoding="utf-8"), "stock\n")
            self.assertFalse(list(out.glob(".pass_kernel.*")))
            self.assertIn("torch=", (out / "pass_classic" / "stack.txt").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((out / "pass_classic" / "training" / "prompt_format.json").read_text(encoding="utf-8")), {"prompt_format": "classic"})
            progress = (folder / "work" / "logs" / "progress-train-classic-4242.csv").read_text(encoding="utf-8").splitlines()
            self.assertTrue(all(re.fullmatch(r"\d+,\d+", line) for line in progress) and progress)
            # The point's gate, had it been waiting, ends well now; the gate of a step the pass never went by does not.
            gate = self.run_stage(folder, "stage_gate.sbatch", V22_ARM="classic", EVAL_STEP="768")
            self.assertEqual(gate.returncode, 0, gate.stderr)
            self.assertIn("v22-gate-classic-768-complete", gate.stdout)
            never = self.run_stage(folder, "stage_gate.sbatch", V22_ARM="classic", EVAL_STEP="896")
            self.assertEqual(never.returncode, 1, never.stderr)
            self.assertIn("the pass is done and the adapter of step 896 was not copied", never.stderr)
            # A later link of the chain finds the receipt and trains nothing; the other arm may not take another kernel.
            again = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("receipt present; nothing to train", again.stdout)
            self.assertEqual(len([line for line in self.calls(folder) if line.startswith("torchrun ")]), 1)
            rows_for(folder, "compact_v1")
            other = self.run_stage(folder, "stage_train.sbatch", V22_ARM="compact_v1", V22_ATTN="sdpa_windowed")
            self.assertEqual(other.returncode, 2, other.stderr)
            self.assertIn("train with the stock kernel", other.stderr)
            self.assertIn("the attention kernel of the pass could not be settled", (out / "pass_compact_v1" / "pass.failed").read_text(encoding="utf-8"))
            # The evaluation of the control's end finds the adapter through the receipt; of its point, through the copy.
            for step, adapter in (("1536", "pass_classic/training/lora"), ("768", "points_classic/step_768/adapter")):
                found = self.run_stage(folder, "stage_eval.sbatch", V22_ARM="classic", EVAL_STEP=step, EVAL_NAME="panel128",
                                       PANEL128_SUITE=(folder / "suites" / "missing.json").as_posix())
                self.assertIn(f"adapter {(out / adapter).as_posix()}", found.stdout)
                self.assertIn("suite missing", found.stderr)                              # as far as the stand-ins go
            none = self.run_stage(folder, "stage_eval.sbatch", V22_ARM="classic", EVAL_STEP="1024", EVAL_NAME="panel128")
            self.assertEqual(none.returncode, 2)
            self.assertIn("the adapter of step 1024 of classic is not there yet", none.stderr)

    def test_a_link_of_the_main_arm_runs_the_whole_pass_with_the_kernel_the_smoke_chose(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            rows_for(folder, "compact_v1")
            out = folder / "work" / "out"
            # Without a kernel the start ends the chain: every later link would meet the same.
            early = self.run_stage(folder, "stage_train.sbatch", V22_ARM="compact_v1", SLURM_JOB_ID="4240", SLURM_JOB_NAME="v22-train-compact_v1")
            self.assertEqual(early.returncode, 2, early.stderr)
            self.assertIn("the smoke has chosen no kernel yet", early.stderr)
            self.assertIn("the attention kernel of the pass could not be settled, job 4240", (out / "pass_compact_v1" / "pass.failed").read_text(encoding="utf-8"))
            (out / "smoke").mkdir(parents=True)
            (out / "smoke" / "kernel.txt").write_bytes(b"sdpa_windowed\n")
            done = self.run_stage(folder, "stage_train.sbatch", V22_ARM="compact_v1", PRUNE_EVERY_TICKS="1", V22_CLEAR_FAIL="1")
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
            self.assertIn("to step 1600 of 1600", done.stdout)
            # While it trained, the link removed the checkpoints it does not keep: all but the newest four and the multiples of 128.
            left = sorted(int(path.name.split("-")[1]) for path in (out / "pass_compact_v1" / "training").glob("checkpoint-*"))
            self.assertEqual([step for step in left if step % 128 == 0], [768, 1536])
            self.assertNotIn(760, left)
            self.assertIn(1600, left)
            self.assertLessEqual(len(left), 2 + 4)
            self.assertIn("evaluation points: 768 1536", done.stdout)
            trainer, = [line for line in self.calls(folder) if line.startswith("torchrun ")]
            self.assertIn("--attn-implementation sdpa_windowed", trainer)
            for step in (768, 1536):
                point = out / "points_compact_v1" / f"step_{step}"
                self.assertEqual((point / "adapter" / "adapter_model.safetensors").read_text(encoding="utf-8"), f"weights of step {step}")
                self.assertEqual(json.loads((point / "prompt_format.json").read_text(encoding="utf-8")), {"prompt_format": "compact_v1"})
            self.assertEqual(json.loads((out / "pass_compact_v1" / "pass.done").read_text(encoding="utf-8"))["stopped_after_step"], 1600)

    def test_a_run_whose_reload_check_fails_is_kept_and_a_chain_ends_at_the_third_failed_start(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            rows_for(folder, "classic")
            out = folder / "work" / "out"
            done = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", STAND_IN_EXIT="2", STAND_IN_RELOAD_PASSED="false",
                                  STAND_IN_STEP_SECONDS="0.05")
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
            self.assertIn("its reload check did not pass; kept", done.stderr)
            self.assertFalse(json.loads((out / "pass_classic" / "pass.done").read_text(encoding="utf-8"))["reload_check_passed"])
            self.assertFalse((out / "pass_classic" / "pass.failed").exists())
        with tempfile.TemporaryDirectory() as name:      # starts that fail before a checkpoint (2026-12-29: out of memory on B200 cards)
            folder = Path(name)
            sandbox(folder)
            rows_for(folder, "classic")
            out = folder / "work" / "out"
            marker, starts = out / "pass_classic" / "pass.failed", out / "pass_classic" / "failed_starts.txt"
            for attempt, job in ((1, "4243"), (2, "4244")):
                failed = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", STAND_IN_EXIT_AT_START="1",
                                        SLURM_JOB_ID=job, SLURM_JOB_NAME="v22-train-classic", SLURMD_NODENAME="gb002")
                self.assertEqual(failed.returncode, 1, failed.stderr)
                # One such start does not end the chain: no marker, and the next link tries (on other cards, as a rule).
                self.assertFalse(marker.exists())
                self.assertIn(f"start {attempt} of 3 in a row that failed before a new checkpoint: the next link tries again", failed.stderr)
                lines = starts.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), attempt)
                self.assertIn(f"trainer exit 1, job {job}, node gb002, card Stand-in card, 97887 MiB, ", lines[-1])
            self.assertFalse([line for line in self.calls(folder) if line.startswith("scancel")])
            # The third in a row is what every start meets: the chain ends, for a person.
            failed = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", STAND_IN_EXIT_AT_START="1",
                                    SLURM_JOB_ID="4245", SLURM_JOB_NAME="v22-train-classic")
            self.assertEqual(failed.returncode, 1, failed.stderr)
            self.assertIn("trainer exit 1: 3 starts in a row failed before a new checkpoint (newest step 0), job 4245", marker.read_text(encoding="utf-8"))
            self.assertEqual(len(starts.read_text(encoding="utf-8").splitlines()), 3)
            self.assertFalse((out / "pass_classic" / "pass.done").exists())
            later = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock")
            self.assertEqual(later.returncode, 2, later.stderr)
            self.assertIn("an earlier link failed (trainer exit 1", later.stderr)
            # The seal of that chain has no receipt; the gate of a point the pass did not reach ends badly with it.
            sealed = self.run_stage(folder, "stage_seal.sbatch", V22_ARM="classic")
            self.assertEqual(sealed.returncode, 1, sealed.stderr)
            self.assertIn("ended without a receipt", sealed.stderr)
            shutil.rmtree(out / "points_classic" / "step_768", ignore_errors=True)
            gate = self.run_stage(folder, "stage_gate.sbatch", V22_ARM="classic", EVAL_STEP="768")
            self.assertEqual(gate.returncode, 1, gate.stderr)
            self.assertIn("the pass has failed (trainer exit 1", gate.stderr)
            # A person who has looked starts the chain again: the marker and the row of failed starts go together.
            again = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", V22_CLEAR_FAIL="1", STAND_IN_EXIT_AT_START="1")
            self.assertEqual(again.returncode, 1, again.stderr)
            self.assertIn("start 1 of 3 in a row", again.stderr)
            self.assertFalse(marker.exists())
        with tempfile.TemporaryDirectory() as name:      # an error after the link has written checkpoints is no failed start
            folder = Path(name)
            sandbox(folder)
            rows_for(folder, "classic")
            out = folder / "work" / "out"
            marker, starts = out / "pass_classic" / "pass.failed", out / "pass_classic" / "failed_starts.txt"
            first = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", STAND_IN_EXIT_AT_START="1")
            self.assertEqual(first.returncode, 1, first.stderr)
            self.assertEqual(len(starts.read_text(encoding="utf-8").splitlines()), 1)
            failed = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", STAND_IN_EXIT_BEFORE_ADAPTER="1",
                                    STAND_IN_STEP_SECONDS="0.05")
            self.assertEqual(failed.returncode, 1, failed.stderr)
            self.assertIn("the trainer ended with 1 after the checkpoint of step 1536 (the link began at 0): the next link goes on from there", failed.stderr)
            self.assertFalse(marker.exists())
            self.assertFalse(starts.exists())                                          # the row is broken: the pass went on

    def test_checkpoints_that_cannot_be_resumed_from(self) -> None:
        with tempfile.TemporaryDirectory() as name:      # a preemption during the pass's first save: set aside, start again
            folder = Path(name)
            sandbox(folder)
            rows_for(folder, "classic")
            training = folder / "work" / "out" / "pass_classic" / "training"
            (training / "checkpoint-8").mkdir(parents=True)
            (training / "checkpoint-8" / "trainer_state.json").write_text('{"global_step": 8}', encoding="utf-8")
            done = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", STAND_IN_STEP_SECONDS="0.05")
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
            self.assertIn("the first checkpoints (to step 8) were not complete: set aside", done.stdout)
            self.assertEqual(len(list((training / "incomplete").glob("checkpoint-8_*"))), 1)
            self.assertNotIn("--resume-from-checkpoint", [line for line in self.calls(folder) if line.startswith("torchrun ")][0])
        with tempfile.TemporaryDirectory() as name:      # the same far into a pass is for a person
            folder = Path(name)
            sandbox(folder)
            rows_for(folder, "classic")
            pass_dir = folder / "work" / "out" / "pass_classic"
            (pass_dir / "training" / "checkpoint-640").mkdir(parents=True)
            (pass_dir / "training" / "checkpoint-640" / "trainer_state.json").write_text('{"global_step": 640}', encoding="utf-8")
            stopped = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock")
            self.assertEqual(stopped.returncode, 2, stopped.stderr)
            self.assertIn("is complete (the newest is of step 640)", (pass_dir / "pass.failed").read_text(encoding="utf-8"))
            self.assertFalse([line for line in self.calls(folder) if line.startswith("torchrun ")])
            self.assertTrue((pass_dir / "training" / "checkpoint-640").is_dir())

    def test_a_gate_waits_for_the_adapter_while_the_arm_has_a_link(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            out = folder / "work" / "out"
            # No link of the arm in the queue, no receipt: the chain is over, and so is the wait.
            alone = self.run_stage(folder, "stage_gate.sbatch", V22_ARM="classic", EVAL_STEP="768")
            self.assertEqual(alone.returncode, 1, alone.stderr)
            self.assertIn("no link of classic is queued or running and the adapter of step 768 is not copied", alone.stderr)
            # With a link queued it waits, puts itself back in the queue when its time is nearly up, and ends well once
            # the adapter is copied.
            (folder / "sbatch.log").write_bytes(b"6001\tv22-train-classic\t--job-name=v22-train-classic\n")
            waiting = subprocess.Popen(self.command(folder, "stage_gate.sbatch", V22_ARM="classic", EVAL_STEP="768", SLURM_JOB_ID="4250",
                                                    GATE_REQUEUE_AFTER="0"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    waiting.wait(timeout=3)
                point = out / "points_classic" / "step_768"
                point.mkdir(parents=True)
                (point / "snapshot.json").write_text("{}\n", encoding="utf-8")
                stdout, stderr = waiting.communicate(timeout=60)
            finally:
                if waiting.poll() is None:
                    waiting.kill()
            self.assertEqual(waiting.returncode, 0, stderr)
            self.assertIn("the adapter is copied", stdout)
            self.assertIn("scontrol requeue 4250", self.calls(folder))
            unknown = self.run_stage(folder, "stage_gate.sbatch", V22_ARM="classic")
            self.assertNotEqual(unknown.returncode, 0)
            self.assertIn("EVAL_STEP must be an evaluation point of classic", unknown.stderr)

    def test_the_smoke_runs_every_run_and_decides(self) -> None:
        try:
            import safetensors.torch  # noqa: F401
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - the stand-in trainer writes real checkpoint files
            self.skipTest(f"needs torch and safetensors: {exc}")
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            smoke_sandbox(folder)
            smoke = folder / "work" / "out" / "smoke"
            suite = (folder / "suites" / "panel.json").as_posix()
            done = self.run_stage(folder, "stage_smoke.sbatch", SLURM_JOB_ID="4260", CUDA_VISIBLE_DEVICES="0,1", PANEL128_SUITE=suite)
            text = done.stdout + done.stderr
            # Every run of the trainer, in order, each with the pass's schedule and its own kernel and stop.
            runs = [line.replace("\\", "/") for line in self.calls(folder) if line.startswith("trainer ")]
            self.assertEqual(len(runs), 2 * 2 + 3, text)
            self.assertEqual(["sdpa_windowed" in line for line in runs], [False, True, False, True, False, False, False])
            for line in runs:
                for option in ("--max-steps 1600", "--adam-beta2 0.99", "--warmup-steps 128", "--learning-rate 1e-4"):
                    self.assertIn(option, line)
            self.assertNotIn("--resume-from-checkpoint", runs[4])                      # the main arm's run stopped at step four
            self.assertIn("compact_v1_resume/training/checkpoint-4", runs[5])           # resumed from there to step eight
            self.assertIn("compact_v1_resume/training/checkpoint-8", runs[6])           # and started from the last step's own checkpoint
            records = {path.parent.name + "/" + path.stem: json.loads(path.read_text(encoding="utf-8")) for path in smoke.glob("*/phase_*.json")}
            self.assertEqual(sorted(records), ["classic_stock/phase_stock", "classic_windowed/phase_windowed", "compact_v1_resume/phase_finish",
                                               "compact_v1_resume/phase_first", "compact_v1_resume/phase_resumed", "compact_v1_stock/phase_stock",
                                               "compact_v1_windowed/phase_windowed"])
            for key, record in records.items():
                self.assertTrue(record["ok"], (key, text))
                self.assertEqual(record["betas"], [0.9, 0.99], key)                     # read from the saved optimizer
            self.assertEqual([step["step"] for step in records["compact_v1_resume/phase_resumed"]["steps"]], [5, 6, 7, 8])
            self.assertEqual((records["compact_v1_resume/phase_finish"]["steps"], records["compact_v1_resume/phase_finish"]["reached_step"]), ([], 8))
            self.assertEqual(records["classic_stock/phase_stock"]["row_tables"], ["kept", "memory-mapped"])
            self.assertEqual(records["classic_windowed/phase_windowed"]["row_tables"], ["memory-mapped"])
            self.assertEqual(records["classic_windowed/phase_windowed"]["kernel_calls"], {"windowed": 640, "stock": 128})
            self.assertIsNotNone(records["classic_stock/phase_stock"]["seconds_per_step_median"])   # the steps' own lines, stamped
            # The evaluator was called as an evaluation job calls it, found the adapter's format, and stopped at the
            # stand-in suite, which holds no case.  That is the smoke's one problem here.
            self.assertIn("no case to evaluate", (smoke / "eval_compact_v1.log").read_text(encoding="utf-8"))
            result = json.loads((smoke / "smoke.json").read_text(encoding="utf-8"))
            self.assertEqual(len(result["problems"]), 1, result["problems"])
            self.assertIn("the evaluation of 4 cases with the smoke's compact_v1 adapter did not write its result", result["problems"][0])
            self.assertEqual((result["kernel"], result["why_not_windowed"], result["noise"]), ("sdpa_windowed", [], 0.0))
            self.assertEqual(done.returncode, 1, text)
            self.assertFalse((smoke / "smoke.done").exists())
            self.assertFalse((smoke / "kernel.txt").exists())
            # With the evaluation's result there, a second start runs no trainer again and the smoke passes.
            (smoke / "eval_compact_v1" / "evaluation.json").write_text(json.dumps(
                {"settings": {"prompt_format": "compact_v1"}, "summary": {"totals": {"cases": 4, "solved": 0, "tool_errors": 0}}}), encoding="utf-8")
            again = self.run_stage(folder, "stage_smoke.sbatch", SLURM_JOB_ID="4261", CUDA_VISIBLE_DEVICES="0,1", PANEL128_SUITE=suite)
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertEqual(len([line for line in self.calls(folder) if line.startswith("trainer ")]), 7)
            self.assertEqual((smoke / "kernel.txt").read_text(encoding="utf-8"), "sdpa_windowed\n")
            self.assertIn("**Passed.** Kernel for the passes: **sdpa_windowed**.", again.stdout)
            third = self.run_stage(folder, "stage_smoke.sbatch")
            self.assertEqual(third.returncode, 0, third.stderr)
            self.assertIn("passed already", third.stdout)

    def test_what_the_scripts_refuse(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            marker = folder / "work" / "out" / "pass_classic" / "pass.failed"
            rows = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock")
            self.assertEqual(rows.returncode, 2, rows.stderr)
            self.assertIn("run the rows stage first", rows.stderr)
            self.assertIn("rows missing", marker.read_text(encoding="utf-8"))          # the links that wait would meet the same
            unknown = self.run_stage(folder, "stage_train.sbatch", V22_ARM="shorter")
            self.assertNotEqual(unknown.returncode, 0)
            self.assertIn("V22_ARM must be one of classic compact_v1", unknown.stderr)
            rows_for(folder, "classic", count=6000)
            fewer = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", V22_CLEAR_FAIL="1")
            self.assertEqual(fewer.returncode, 2, fewer.stderr)
            self.assertIn("6000 rows at 4 a step are not the pass of 1600 steps", fewer.stderr)
            self.assertIn("6000 rows at 4 a step", marker.read_text(encoding="utf-8"))
            kernel = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="flash", V22_CLEAR_FAIL="1")
            self.assertEqual(kernel.returncode, 2)
            self.assertIn("V22_ATTN must be stock, sdpa_windowed or auto", kernel.stderr)
            points_off = self.run_stage(folder, "stage_train.sbatch", V22_ARM="classic", V22_ATTN="stock", V22_EVAL_POINTS="768 1000")
            self.assertNotEqual(points_off.returncode, 0)
            self.assertIn("evaluation point 1000 is not a multiple of 128", points_off.stderr)
            evaluation = self.run_stage(folder, "stage_eval.sbatch", V22_ARM="classic", EVAL_STEP="768", EVAL_NAME="dev")
            self.assertEqual(evaluation.returncode, 2)
            self.assertIn("EVAL_NAME must be one of panel128 panel128_forced_spectra old300", evaluation.stderr)
            reference = self.run_stage(folder, "stage_eval.sbatch", V22_REFERENCE="g9", EVAL_NAME="panel128")
            self.assertEqual(reference.returncode, 2)
            self.assertIn("no reference adapter named g9", reference.stderr)
            smoke = self.run_stage(folder, "stage_smoke.sbatch")
            self.assertEqual(smoke.returncode, 2, smoke.stderr)
            self.assertIn("run the rows stage first", smoke.stderr)
            seal = self.run_stage(folder, "stage_seal.sbatch", V22_ARM="compact_v1")
            self.assertEqual(seal.returncode, 1, seal.stderr)
            self.assertIn("newest checkpoint: step 0 of 1600", seal.stderr)


@unittest.skipIf(BASH is None, "no POSIX shell that reads this system's paths")
class Submission(unittest.TestCase):
    """``submit_cell.sh`` against stand-ins: which jobs it submits, and what each waits for."""

    def submit(self, folder: Path, *arguments: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        cell = sandbox(folder)
        script = (f'{stub_path(folder)} export ROWS_SOURCE="{(folder / "v21_rows").as_posix()}" '
                  f'PANEL128_SUITE="{(folder / "suites" / "panel.json").as_posix()}" OLD300_SUITE="{(folder / "suites" / "old300.json").as_posix()}" '
                  f'V22_REFERENCES="sft4864={(folder / "reference").as_posix()}"; '
                  + "".join(f'export {key}="{value}"; ' for key, value in (env or {}).items())
                  + f'bash "{(cell / "submit_cell.sh").as_posix()}" ' + " ".join(arguments))
        return subprocess.run([BASH, "-c", script], capture_output=True, text=True, timeout=300)

    def jobs_since(self, folder: Path, before: int) -> list[dict[str, str]]:
        jobs = []
        for line in (folder / "sbatch.log").read_text(encoding="utf-8").splitlines()[before:]:
            job, name, options = line.split("\t")
            dependency = re.search(r"--dependency=(\S+)", options)
            exports = re.search(r"--export=(\S+)", options)
            jobs.append({"id": job, "name": name, "after": dependency.group(1) if dependency else "", "exports": exports.group(1),
                         "script": options.split()[-1].rsplit("/", 1)[-1], "options": options})
        return jobs

    def run_submit(self, folder: Path, *arguments: str, env: dict[str, str] | None = None) -> list[dict[str, str]]:
        log_path = folder / "sbatch.log"
        sandbox(folder)
        before = len(log_path.read_text(encoding="utf-8").splitlines()) if log_path.is_file() else 0
        done = self.submit(folder, *arguments, env=env)
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        return self.jobs_since(folder, before)

    def test_everything_from_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            jobs = self.run_submit(folder, "all", "2", "2")
            by_name: dict[str, list[dict[str, str]]] = {}
            for job in jobs:
                by_name.setdefault(job["name"], []).append(job)
                self.assertNotIn("--hold", job["options"])                        # nothing waits held: this cluster releases no job
            rows, = by_name["v22-rows"]
            self.assertEqual((rows["after"], rows["script"]), ("", "stage_rows.sbatch"))
            smoke, = by_name["v22-smoke"]
            self.assertEqual((smoke["after"], smoke["exports"], smoke["script"]), (f"afterok:{rows['id']}", "ALL", "stage_smoke.sbatch"))
            for evaluation in ("panel128", "panel128_forced_spectra"):            # the reference adapter waits for nothing
                job, = by_name[f"v22-ref-sft4864-{evaluation}"]
                self.assertEqual((job["after"], job["exports"], job["script"]),
                                 ("", f"ALL,V22_REFERENCE=sft4864,EVAL_NAME={evaluation}", "stage_eval.sbatch"))
            # In the stand-in cell a pass has 1,600 steps: the main arm goes by 768 and 1,536, the control by 768.
            points_of = {"compact_v1": (768, 1536), "classic": (768,)}
            ends = {"compact_v1": (1600, ("panel128", "panel128_forced_spectra", "old300")), "classic": (1536, ("panel128", "panel128_forced_spectra"))}
            self.assertEqual(len(jobs), 1 + 1 + 2 + (2 + 1 + 2 + 4 + 4) + (2 + 1 + 1 + 2 + 2))
            for arm in ("classic", "compact_v1"):
                first, second = by_name[f"v22-train-{arm}"]
                self.assertEqual(first["after"], f"afterok:{rows['id']}:{smoke['id']}")
                self.assertEqual(second["after"], f"afterany:{first['id']},afterok:{smoke['id']}")
                for link in (first, second):
                    self.assertEqual((link["exports"], link["script"]), (f"ALL,V22_ARM={arm}", "stage_train.sbatch"))
                    for option in ("--time=12:00:00", "--time-min=02:00:00", "--mem=224G", "--cpus-per-task=8", "--kill-on-invalid-dep=yes"):
                        self.assertIn(option, link["options"])
                seal, = by_name[f"v22-seal-{arm}"]
                self.assertEqual((seal["after"], seal["script"]), (f"afterany:{second['id']}", "stage_seal.sbatch"))
                # Each point: its gate (one after another, so one waits at a time), and its evaluations behind the gate.
                previous = ""
                for step in points_of[arm]:
                    gate, = by_name[f"v22-gate-{arm}-s{step}"]
                    self.assertEqual((gate["after"], gate["exports"], gate["script"]),
                                     (f"afterany:{previous}" if previous else "", f"ALL,V22_ARM={arm},EVAL_STEP={step}", "stage_gate.sbatch"))
                    previous = gate["id"]
                    for evaluation in ("panel128", "panel128_forced_spectra"):
                        job, = by_name[f"v22-eval-{arm}-s{step}-{evaluation}"]
                        self.assertEqual((job["after"], job["exports"], job["script"]),
                                         (f"afterok:{gate['id']}", f"ALL,V22_ARM={arm},EVAL_STEP={step},EVAL_NAME={evaluation}", "stage_eval.sbatch"))
                        self.assertIn("--kill-on-invalid-dep=yes", job["options"])
                stop, evaluations = ends[arm]
                for evaluation in evaluations:
                    first_link, *more = by_name[f"v22-eval-{arm}-s{stop}-{evaluation}"]
                    self.assertEqual((first_link["after"], first_link["exports"]),
                                     (f"afterok:{seal['id']}", f"ALL,V22_ARM={arm},EVAL_STEP={stop},EVAL_NAME={evaluation}"))
                    self.assertIn("--kill-on-invalid-dep=yes", first_link["options"])
                    # The 300 old cases have a second link, which goes on if the first ran out of time.
                    self.assertEqual([job["after"] for job in more], [f"afterany:{first_link['id']},afterok:{seal['id']}"] if evaluation == "old300" else [])
            record = (folder / "work" / "submitted_jobs.txt").read_text(encoding="utf-8")
            self.assertIn("v22-config main=compact_v1 control_steps=1536 pass_steps=1600 lr=1e-4 beta2=0.99 warmup=128 tf32=0 guard=1 attention=auto "
                          "validate_every=256 points=768,1536,3072,4608,6144,7680,9216,10752", record)
            self.assertFalse(list((folder / "work").glob(".submitted_now.*")))
            # A second call finds the jobs queued and refuses to double them.
            again = self.submit(folder, "pass")
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("already queued", again.stderr)

    def test_a_pass_after_the_rows_and_the_smoke_waits_for_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            out = folder / "work" / "out"
            out.mkdir(parents=True)
            for arm in ("classic", "compact_v1"):
                (out / f"row_gate_{arm}.json").write_text("{}\n", encoding="utf-8")
            (out / "smoke").mkdir()
            (out / "smoke" / "smoke.done").write_text('{"kernel": "stock"}\n', encoding="utf-8")
            (out / "smoke" / "kernel.txt").write_bytes(b"stock\n")
            jobs = self.run_submit(folder, "pass", "3", env={"V22_ARMS": "compact_v1", "V22_NO_EVAL": "1"})
            self.assertEqual([job["name"] for job in jobs], ["v22-train-compact_v1"] * 3 + ["v22-seal-compact_v1"])
            self.assertEqual([job["after"] for job in jobs], ["", f"afterany:{jobs[0]['id']}", f"afterany:{jobs[1]['id']}", f"afterany:{jobs[2]['id']}"])
            self.assertIn("v22-train-compact_v1 to_step=1600", (folder / "work" / "submitted_jobs.txt").read_text(encoding="utf-8"))
            # Later: the adapter of step 768 is copied, the pass has its receipt.  What can run now is submitted, and
            # no gate: a point that has no adapter yet (1,536 here) is left to the next call.
            (folder / "sbatch.log").write_text("", encoding="utf-8")
            point = out / "points_compact_v1" / "step_768"
            point.mkdir(parents=True)
            (point / "snapshot.json").write_text("{}\n", encoding="utf-8")
            (out / "pass_compact_v1").mkdir(exist_ok=True)
            (out / "pass_compact_v1" / "pass.done").write_text("{}\n", encoding="utf-8")
            evaluations = self.run_submit(folder, "eval", env={"V22_ARMS": "compact_v1"})
            old300 = [job for job in evaluations if job["name"] == "v22-eval-compact_v1-s1600-old300"]
            self.assertEqual([(job["name"], job["after"]) for job in evaluations],
                             [(f"v22-eval-compact_v1-s768-{evaluation}", "") for evaluation in ("panel128", "panel128_forced_spectra")]
                             + [(f"v22-eval-compact_v1-s1600-{evaluation}", "") for evaluation in ("panel128", "panel128_forced_spectra", "old300")]
                             + [("v22-eval-compact_v1-s1600-old300", f"afterany:{old300[0]['id']}")])

    def test_the_kernel_must_be_known_or_come_from_a_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            out = folder / "work" / "out"
            out.mkdir(parents=True)
            for arm in ("classic", "compact_v1"):
                (out / f"row_gate_{arm}.json").write_text("{}\n", encoding="utf-8")
            refused = self.submit(folder, "pass", env={"V22_REQUIRE_SMOKE": "0"})
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertIn("V22_ATTN=auto takes the smoke's choice, and there is no smoke", refused.stderr)
            self.assertFalse((folder / "sbatch.log").exists())
            named = self.run_submit(folder, "pass", "1", "1", env={"V22_REQUIRE_SMOKE": "0", "V22_ATTN": "stock", "V22_NO_EVAL": "1"})
            self.assertEqual([(job["name"], job["after"]) for job in named[:1]], [("v22-train-classic", "")])
            wrong = self.submit(folder, "pass", env={"V22_ATTN": "flash"})
            self.assertEqual(wrong.returncode, 2)
            self.assertIn("V22_ATTN must be stock, sdpa_windowed or auto", wrong.stderr)

    def test_a_call_that_stops_half_way_says_what_it_submitted(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sandbox(folder)
            # A missing suite is found before anything is submitted.
            early = self.submit(folder, "all", env={"OLD300_SUITE": (folder / "suites" / "none.json").as_posix()})
            self.assertEqual(early.returncode, 2, early.stderr)
            self.assertIn("an evaluation suite is missing", early.stderr)
            self.assertFalse((folder / "sbatch.log").exists())
            # The scheduler refuses one job in the middle: the ones before it are named, with the call that removes them.
            stopped = self.submit(folder, "all", "2", "2", env={"SBATCH_REFUSES": "v22-seal-classic"})
            self.assertNotEqual(stopped.returncode, 0)
            self.assertIn("sbatch refused v22-seal-classic", stopped.stderr)
            submitted = [job["id"] for job in self.jobs_since(folder, 0)]
            self.assertEqual(len(submitted), 1 + 1 + 2 + 2)                         # rows, smoke, the reference's two, the control's two links
            self.assertIn(f"this call stopped with 2 after submitting {len(submitted)} job(s)", stopped.stderr)
            self.assertIn("scancel " + " ".join(submitted), stopped.stderr)
            self.assertFalse(list((folder / "work").glob(".submitted_now.*")))


if __name__ == "__main__":
    unittest.main()
