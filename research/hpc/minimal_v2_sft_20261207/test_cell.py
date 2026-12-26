"""The cell of the supervised pass on rows of ``minimal_env_v2``: its scripts parse and name files that exist, the pass
is the first supervised pass's (research/hpc/minimal_sft_20261115) but for what the second contract changes, the
evaluations run in that contract, and the manifest refuses rows that are not the selection's.

Run on its own (``python -m pytest research/hpc/minimal_v2_sft_20261207/test_cell.py``): it shares its file name
with the other cells' tests, so a run of the whole repository names it with ``--ignore``.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from psse_env.minimal import observation as view
from psse_env.minimal.actions import TOOLS, TOOLS_V2
from psse_env.minimal.env import CONTRACT, CONTRACT_V2, DEFAULT_MAX_ACTIONS, DEFAULT_TABLE_VERSIONS
from psse_env.minimal.rows import ROW_CONTRACT
from research.hpc.minimal_v2_sft_20261207 import rows_manifest
from research.minimal_env import suites
from research.minimal_env.select_rows import SELECTION_CONTRACT

CELL = Path(__file__).resolve().parent
REPO = CELL.parents[2]
FIRST_PASS = CELL.parent / "minimal_sft_20261115"
RL_CELL = CELL.parent / "minimal_rl_20261128"
STAGES = ("stage_row_gate.sbatch", "stage_train.sbatch", "stage_eval.sbatch")
SCRIPTS = ("cell.env", *STAGES, "submit_cell.sh", "status_cell.sh", "deploy_from_windows.sh")
WORK = "/scratch/yx3882/minimal_v2_sft_20261207"
# Another session's run lives there; nothing of this cell may name it.
PROTECTED = "/scratch/yx3882/minimal_rl_20261128"
DEV_SUITE = REPO / "output" / "fault_families_v2_20261206" / "dev"


def _settings(path: Path) -> dict[str, str]:
    """``NAME=value`` lines of a shell settings file (no expansion)."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if match:
            found[match.group(1)] = match.group(2)
    return found


def _trainer_options(stage: str) -> list[str]:
    """The option lines a stage hands the trainer: between the command and the resume arguments."""
    lines = stage.splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip() == '"${TRAIN_COMMAND[@]}" \\')
    end = next(index for index, line in enumerate(lines) if index > start and line.strip() == '"${resume_args[@]}"')
    return [line.strip().removesuffix("\\").strip() for line in lines[start + 1:end]]


def _bash(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], cwd=CELL, capture_output=True, text=True, check=False)


class CellFilesTests(unittest.TestCase):
    def test_every_script_parses_and_holds_no_carriage_return(self) -> None:
        for name in SCRIPTS:
            self.assertNotIn(b"\r", (CELL / name).read_bytes(), name)
            checked = subprocess.run(["bash", "-n", name], cwd=CELL, capture_output=True, text=True, check=False)
            self.assertEqual(checked.returncode, 0, f"{name}: {checked.stderr}")
        for name in ("dev_reference.json", "dev300_reference.json"):
            self.assertNotIn(b"\r", (CELL / name).read_bytes(), name)
        attributes = (CELL / ".gitattributes").read_text(encoding="utf-8")
        for pattern in ("*.json", "*.sh", "*.sbatch", "*.env"):
            self.assertIn(f"{pattern} text eol=lf", attributes)

    def test_the_scripts_name_this_cell_and_files_that_exist(self) -> None:
        self.assertEqual(_settings(CELL / "cell.env")["WORK"], WORK)
        for name in SCRIPTS:
            text = (CELL / name).read_text(encoding="utf-8")
            for path in re.findall(r'\$CELL/([A-Za-z0-9_./]+)', text):
                if path.endswith((".sbatch", ".py", ".env", ".sh", ".json")):
                    self.assertTrue((CELL / path).is_file(), f"{name} names $CELL/{path}")
            for path in re.findall(r'\$TOOLS/([A-Za-z0-9_./]+)', text):
                self.assertTrue((REPO / "research" / "minimal_env" / path).is_file(), f"{name} names $TOOLS/{path}")
            # Only this cell's work directory is written to.
            for found in re.findall(r"^WORK=(\S+)", text, flags=re.MULTILINE):
                self.assertEqual(found, WORK, name)
            if name.endswith(".sbatch"):
                self.assertIn(f"#SBATCH --output={WORK}/logs/%x-%j.out", text, name)
                self.assertRegex(text, r"#SBATCH --job-name=mv2-", name)
                self.assertIn(f'source "$WORK/source/research/hpc/{CELL.name}/cell.env"', text, name)
                self.assertIn("#SBATCH --account=torch_pr_627_general", text, name)
            # No job, log or run of this cell takes a name of another cell.
            for prefix in ("msf-", "ms2-", "mrc", "cec-", "orc-", "cc-clone"):
                self.assertNotIn(prefix, text, name)
        works = {WORK, _settings(FIRST_PASS / "cell.env")["WORK"], _settings(CELL.parent / "minimal_sft_20261121" / "cell.env")["WORK"],
                 _settings(RL_CELL / "cell.env")["WORK"]}
        self.assertEqual(len(works), 4)

    def test_nothing_names_the_directory_of_the_running_fork_arm(self) -> None:
        self.assertEqual(_settings(RL_CELL / "cell.env")["WORK"], PROTECTED)
        for path in CELL.iterdir():
            if path.is_file() and path.name != Path(__file__).name:
                self.assertNotIn(PROTECTED, path.read_text(encoding="utf-8"), path.name)
        # What is read in place lies in other cells' directories, and none of it is written to.
        settings = _settings(CELL / "cell.env")
        self.assertEqual(settings["SFT1_ADAPTER"], f"{_settings(FIRST_PASS / 'cell.env')['WORK']}/out/pass_base/training/lora")
        self.assertEqual(settings["OLD300_SUITE"], _settings(FIRST_PASS / "cell.env")["DEVELOPMENT_SUITE"])
        deploy = (CELL / "deploy_from_windows.sh").read_text(encoding="utf-8")
        self.assertIn('case "$SOURCE_CELL" in *minimal_rl_20261128*)', deploy)  # a clone from there is refused
        self.assertIn("SOURCE_CELL=${SOURCE_CELL:-/scratch/yx3882/minimal_sft_20261115}", deploy)

    def test_gpu_stages_take_any_large_card_and_may_be_preempted(self) -> None:
        cards = {"stage_train.sbatch": "a100|h100|h200|rtx6000|b200",   # training: the user's list of 2026-11-17
                 "stage_eval.sbatch": "a100|h100|h200|rtx6000"}
        for name, constraint in cards.items():
            text = (CELL / name).read_text(encoding="utf-8")
            self.assertIn(f"#SBATCH --constraint={constraint}\n", text, name)
            self.assertIn("#SBATCH --gres=gpu:1", text, name)
            self.assertIn("#SBATCH --requeue", text, name)
            self.assertIn("#SBATCH --comment=preemption=yes;requeue=true", text, name)
            self.assertNotIn("--partition", text, name)
        gate = (CELL / "stage_row_gate.sbatch").read_text(encoding="utf-8")
        self.assertNotIn("--gres", gate)  # the row gate needs no GPU
        self.assertIn("#SBATCH --partition=cs", gate)

    def test_the_stages_call_the_minimal_environments_own_entries(self) -> None:
        train = (CELL / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertIn('TRAIN_COMMAND=("$PY" "$TOOLS/train_sft.py")', train)
        self.assertIn('"$PY" "$TOOLS/row_gate.py" rows', train)
        # Every row is checked to be a row of this cell's contract, and the receipt names it.
        self.assertIn('"$PY" - "$TRAIN_ROWS" "$VALIDATION_ROWS" "$ENV_CONTRACT"', train)
        self.assertIn('if (row.get("metadata") or {}).get("protocol") != ROW_PROTOCOL:', train)
        self.assertIn('"environment_contract": sys.argv[12]', train)
        self.assertIn("print(math.ceil(counts[0] / 4), counts[0])", train)
        gate = (CELL / "stage_row_gate.sbatch").read_text(encoding="utf-8")
        self.assertIn('"$PY" "$TOOLS/row_gate.py" gate', gate)
        # One gate result serves the pass's every restart, whichever start it has.
        self.assertIn("export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl", gate)
        self.assertIn("export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl", train)
        evaluation = (CELL / "stage_eval.sbatch").read_text(encoding="utf-8")
        self.assertIn('"$PY" -m research.minimal_env.evaluate', evaluation)
        self.assertIn('--contract "$ENV_CONTRACT" --reference "$REFERENCE"', evaluation)
        self.assertIn('--shard "$s/$EVAL_WORKERS"', evaluation)
        self.assertNotIn("--load-in-4bit", evaluation)  # bf16, as every evaluation of the minimal environment
        for name in STAGES:
            text = (CELL / name).read_text(encoding="utf-8")
            self.assertNotIn("psse_env.rl.train", text, name)
            self.assertNotIn("train_runtime_tools", text, name)

    def test_the_cell_is_of_the_second_contract(self) -> None:
        self.assertEqual(_settings(CELL / "cell.env")["ENV_CONTRACT"], CONTRACT_V2)
        from research.minimal_env import evaluate, train_sft

        self.assertIn(CONTRACT_V2, train_sft.MINIMAL_PROTOCOLS)
        # The evaluation's entry takes the contract and names it in what it stores only when it is not the first.
        factory = evaluate.environment_factory(max_actions=DEFAULT_MAX_ACTIONS, table_versions=DEFAULT_TABLE_VERSIONS,
                                               contract=CONTRACT_V2)
        self.assertEqual(factory().contract, CONTRACT_V2)
        self.assertEqual(evaluate.environment_factory(max_actions=3, table_versions=None)().contract, CONTRACT)


class StartTests(unittest.TestCase):
    """Where the pass starts decides two trainer settings and where its output goes."""

    def _resolve(self, assignment: str) -> subprocess.CompletedProcess:
        return _bash(f'set -e; source ./cell.env; {assignment} resolve_start; '
                     'printf "%s|%s|%s\\n" "$START_NAME" "$START_LEARNING_RATE" "${START_ARGS[*]}"')

    def test_the_default_is_a_new_lora_on_the_base_model_at_the_first_passs_rate(self) -> None:
        settings = _settings(CELL / "cell.env")
        self.assertEqual(settings["SFT_START_DEFAULT"], "base")
        default = self._resolve("")
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(default.stdout.strip(), "base|1e-4|")
        self.assertEqual(self._resolve("SFT_START=base;").stdout.strip(), "base|1e-4|")
        first = _settings(FIRST_PASS / "cell.env")
        self.assertEqual(settings["SFT_LEARNING_RATE_BASE"], first["SFT_LEARNING_RATE_BASE"])
        self.assertEqual(settings["SFT_LEARNING_RATE_CONTINUE"], first["SFT_LEARNING_RATE_CONTINUE"])

    def test_sft1_continues_the_first_passs_adapter_at_the_continuing_rate(self) -> None:
        settings = _settings(CELL / "cell.env")
        found = self._resolve("SFT_START=sft1;")
        self.assertEqual(found.stdout.strip(), f"sft1|3e-5|--initial-adapter {settings['SFT1_ADAPTER']}")
        stage = (CELL / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertIn('"$START_NAME" "$START_ADAPTER" "$ROWS_MANIFEST"', stage)
        self.assertIn('[[ -s "$START_ADAPTER/adapter_model.safetensors" ]]', stage)
        base = _bash('set -e; source ./cell.env; resolve_start; printf "[%s]\n" "$START_ADAPTER"')
        self.assertEqual(base.stdout.strip(), "[]")

    def test_another_start_is_refused(self) -> None:
        for name in ("r1", "rl", "s0"):
            refused = self._resolve(f"SFT_START={name};")
            self.assertNotEqual(refused.returncode, 0, name)
            self.assertIn("SFT_START must be base or sft1", refused.stderr)

    def test_the_two_starts_keep_their_output_apart(self) -> None:
        train = (CELL / "stage_train.sbatch").read_text(encoding="utf-8")
        self.assertIn("STAGE_DIR=$OUT/pass_$START_NAME", train)
        self.assertIn("STAGE_DIR=$OUT/smoke_$START_NAME", train)
        evaluation = (CELL / "stage_eval.sbatch").read_text(encoding="utf-8")
        self.assertIn("ADAPTER=$PASS_DIR/training/lora", evaluation)
        self.assertIn("EVAL_DIR=$OUT/eval_${EVAL_NAME}_$START_NAME", evaluation)
        # No evaluation of a training that has not finished: the pass's for dev and old300, the smoke's for smoke.
        self.assertIn('[[ -s "$PASS_DIR/training.done" ]]', evaluation)
        self.assertEqual(evaluation.count("PASS_DIR=$OUT/pass_$START_NAME"), 2)
        self.assertEqual(evaluation.count("PASS_DIR=$OUT/smoke_$START_NAME"), 1)


class TrainerSettingsTests(unittest.TestCase):
    def test_the_pass_is_the_first_supervised_pass_but_for_three_settings(self) -> None:
        mine, first = _settings(CELL / "cell.env"), _settings(FIRST_PASS / "cell.env")
        for name in ("SFT_SAVE_STEPS", "SFT_KEEP_NEWEST", "SFT_SEED", "TRAIN_MAX_LENGTH", "MODEL_CHOICE", "MODEL_ID", "PY", "HF_HOME",
                     "SMOKE_TRAIN_ROWS", "SMOKE_VALIDATION_ROWS", "EVAL_MAX_ACTIONS", "EVAL_TABLE_VERSIONS"):
            self.assertEqual(mine[name], first[name], name)
        # The validation view is read half as often, the smoke takes one case of every class, the run has its name.
        self.assertEqual((mine["SFT_EVAL_STEPS"], first["SFT_EVAL_STEPS"]), ("256", "128"))
        self.assertEqual(int(mine["SFT_EVAL_STEPS"]) % int(mine["SFT_SAVE_STEPS"]), 0)
        self.assertEqual((mine["SMOKE_EVAL_ROOTS"], first["SMOKE_EVAL_ROOTS"]), ("32", "8"))
        self.assertNotEqual(mine["SFT_RUN_NAME"], first["SFT_RUN_NAME"])
        options = _trainer_options((CELL / "stage_train.sbatch").read_text(encoding="utf-8"))
        self.assertEqual(options, _trainer_options((FIRST_PASS / "stage_train.sbatch").read_text(encoding="utf-8")))
        self.assertEqual(len(options), 24)
        # A prompt over the limit is refused, never cut; the loss is computed from the target's span.
        self.assertIn("--strict-prompt-length", options)
        self.assertEqual(options[options.index("--strict-prompt-length") + 1], "--supervised-logits-only")
        self.assertIn("--batch-size 1", options)                      # the 12B is not trained on fused batches
        self.assertIn("--gradient-accumulation-steps 4", options)
        from psse_env.sft.research_cli import parser
        self.assertTrue(parser().parse_args(["--train", "t", "--validation", "v", "--output-dir", "o",
                                             "--supervised-logits-only"]).supervised_logits_only)

    def test_the_evaluation_reads_the_prompt_the_rows_were_built_with(self) -> None:
        settings = _settings(CELL / "cell.env")
        self.assertEqual(int(settings["EVAL_MAX_ACTIONS"]), DEFAULT_MAX_ACTIONS)
        self.assertEqual(int(settings["EVAL_TABLE_VERSIONS"]), DEFAULT_TABLE_VERSIONS)
        environment = (CELL / "cell.env").read_text(encoding="utf-8")
        self.assertIn("export RESEARCH_MAX_INPUT_TOKENS=$TRAIN_MAX_LENGTH RESEARCH_MAX_NEW_TOKENS=256", environment)
        self.assertEqual(int(settings["TRAIN_MAX_LENGTH"]), 32768)

    def test_the_number_of_evaluation_processes_follows_the_cards_memory(self) -> None:
        found = _bash('set -e; source ./cell.env; for mib in 0 81559 81920 97887 143771 183359; do eval_workers_for "$mib"; done')
        self.assertEqual(found.returncode, 0, found.stderr)
        # None, an H100, an A100, an RTX PRO 6000, an H200, a B200 (which the evaluation does not ask for).
        self.assertEqual(found.stdout.split(), ["1", "1", "1", "2", "3", "4"])
        evaluation = (CELL / "stage_eval.sbatch").read_text(encoding="utf-8")
        self.assertIn('EVAL_WORKERS=$(eval_workers_for "${gpu_mib:-0}")', evaluation)
        self.assertIn('if [[ -z "${EVAL_WORKERS:-}" ]]; then', evaluation)  # a count given at submission is kept


class SubmitAndDeployTests(unittest.TestCase):
    def test_the_submit_script_names_every_job_and_passes_the_start(self) -> None:
        submit = (CELL / "submit_cell.sh").read_text(encoding="utf-8")
        for job in ("mv2-row-gate", '"mv2-train-$START_NAME"', '"mv2-smoke-$START_NAME"', '"mv2-eval-$name-$START_NAME"',
                    '"mv2-eval-smoke-$START_NAME"'):
            self.assertIn(job, submit)
        self.assertIn('"ALL,SFT_MODE=full,SFT_START=$START_NAME"', submit)
        self.assertIn('"ALL,SFT_MODE=smoke,SFT_START=$START_NAME"', submit)
        self.assertIn('"ALL,EVAL_NAME=$name,SFT_START=$START_NAME"', submit)
        self.assertIn("for name in dev old300; do", submit)
        self.assertIn('--export="ALL,EVAL_NAME=smoke,SFT_START=$START_NAME"', submit)
        self.assertIn("SFT_START=${2:-$SFT_START_DEFAULT}", submit)
        # The pass waits for the row gate; the evaluations for the pass's last link; the evaluation smoke for the
        # training smoke, whose adapter it reads.
        self.assertIn('first="afterok:$gate"', submit)
        self.assertIn('"${after:+afterok:$after}"', submit)
        self.assertIn("afterany:$previous", submit)
        self.assertIn('--dependency="afterok:$id"', submit)
        self.assertNotIn("--partition", submit)
        self.assertNotIn("--constraint", submit)  # the stages name the cards; nothing is pinned at submission
        for command in ("smoke)", "pass)", "eval)", "all)"):
            self.assertIn(command, submit)

    def test_the_link_count_covers_the_pass_at_the_counted_seconds_a_step(self) -> None:
        submit = (CELL / "submit_cell.sh").read_text(encoding="utf-8")
        seconds = int(re.search(r"steps \* (\d+) \+ 39599", submit).group(1))
        self.assertGreaterEqual(seconds, 61)  # no less than the first pass's rate on steps of this size
        function = submit[submit.index("train_links() {"):submit.index("PASS_LAST=")]
        with tempfile.TemporaryDirectory() as folder:
            view_file = Path(folder) / "train.jsonl"
            for rows in (4, 25000):
                view_file.write_text("x\n" * rows, encoding="utf-8")
                found = _bash(f'TRAIN_VIEW="{view_file.as_posix()}"; {function} train_links')
                self.assertEqual(found.returncode, 0, found.stderr)
                steps = (rows + 3) // 4
                self.assertEqual(int(found.stdout.strip()), -(-steps * seconds // 39600) + 1, rows)  # 11 h a link, one spare
                self.assertIn(f"{rows} rows, {steps} optimizer steps", found.stderr)

    def test_the_deploy_script_submits_nothing_and_names_committed_files(self) -> None:
        deploy = (CELL / "deploy_from_windows.sh").read_text(encoding="utf-8")
        self.assertNotIn("sbatch ", deploy.replace("stage_row_gate.sbatch", "").replace("stage_train.sbatch", "").replace("stage_eval.sbatch", ""))
        self.assertNotIn("scancel", deploy)
        listed = deploy[deploy.index("for path in"):deploy.index("; do", deploy.index("for path in"))]
        paths = re.findall(r'"\$CELL_REL/([^"]+)"', listed) + re.findall(r"\s((?:research|psse_env)/[A-Za-z0-9_./]+)", listed)
        self.assertGreaterEqual(len(paths), 16)
        for path in paths:
            target = CELL / path if not path.startswith(("research/", "psse_env/")) else REPO / path
            self.assertTrue(target.is_file(), path)
        # A command substitution meant for torch inside an ssh command string is expanded on the WSL side.
        for line in deploy.splitlines():
            if "wsl -- ssh" in line:
                self.assertNotIn("\\$(", line, line)
        self.assertIn("SELECTION_DIR=${SELECTION_DIR:-$REPO/output/minimal_v2_f3_20261207/selection_train}", deploy)
        self.assertIn("DEV_SUITE_DIR=${DEV_SUITE_DIR:-$REPO/output/fault_families_v2_20261206/dev}", deploy)
        self.assertIn("research.hpc.minimal_v2_sft_20261207.rows_manifest", deploy)
        self.assertIn("out/pass_*/training/checkpoint-*", deploy)  # rows are not replaced under a pass that has started
        # The suite is uploaded only as the one the committed reference describes, and checked file by file on torch.
        self.assertIn('git show "$COMMIT:$CELL_REL/dev_reference.json" | cmp -s - "$PACK_LOCAL/dev_reference.json"', deploy)
        self.assertIn("sha256sum -c --status dev_suite.sha256", deploy)
        # What the deploy checks in the deployed source exists in this one.
        self.assertIn("MINIMAL_PROTOCOLS", (REPO / "research" / "minimal_env" / "train_sft.py").read_text(encoding="utf-8"))
        self.assertIn('"--contract"', (REPO / "research" / "minimal_env" / "evaluate.py").read_text(encoding="utf-8"))

    def test_the_status_script_only_reads(self) -> None:
        status = (CELL / "status_cell.sh").read_text(encoding="utf-8")
        for word in ("sbatch", "scancel", "rm -", "mv ", "mkdir", " > ", ">>"):
            self.assertNotIn(word, status, word)
        for name in ("eval_{name}_{start}", "smoke_base", "pass_sft1", "mv2-"):
            self.assertIn(name, status)


class ReferenceTests(unittest.TestCase):
    def test_the_development_reference_is_the_truth_pass_of_the_767_cases(self) -> None:
        reference = json.loads((CELL / "dev_reference.json").read_text(encoding="utf-8"))
        self.assertEqual(len(reference), 767)
        self.assertEqual(sum(1 for entry in reference.values() if entry["truth"]), 714)
        # No rule expert has been run on these cases: an evaluation's solvable cases are one group.
        self.assertTrue(all(entry["expert"] is None for entry in reference.values()))

    def test_the_reference_is_the_one_the_suite_folder_gives(self) -> None:
        if not suites.is_suite_folder(DEV_SUITE):
            self.skipTest(f"the development suite is not in this checkout ({DEV_SUITE}; output/ is not in git)")
        with tempfile.TemporaryDirectory() as folder:
            written = Path(folder) / "reference.json"
            self.assertEqual(suites.main(["reference", str(DEV_SUITE), str(written)]), 0)
            self.assertEqual(written.read_bytes(), (CELL / "dev_reference.json").read_bytes())

    def test_the_old_reference_is_the_first_passs(self) -> None:
        self.assertEqual((CELL / "dev300_reference.json").read_bytes(), (FIRST_PASS / "dev300_reference.json").read_bytes())
        reference = json.loads((CELL / "dev300_reference.json").read_text(encoding="utf-8"))
        expert = sum(1 for entry in reference.values() if entry["expert"])
        truth_only = sum(1 for entry in reference.values() if not entry["expert"] and entry["truth"])
        neither = sum(1 for entry in reference.values() if not entry["expert"] and not entry["truth"])
        self.assertEqual((expert, truth_only, neither), (184, 63, 53))


def _row(case: str, step: int, tool: str = "finish", arguments: dict | None = None, label: str = "hif") -> dict:
    observation = {"breaker_model": True, "contract": CONTRACT_V2}
    return {
        "example_id": f"{case}:success:{step:02d}", "scenario_id": case, "physical_root_fingerprint": f"root_{case}",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": "call_0", "type": "function", "function": {"name": tool, "arguments": arguments or {"outcome": "resolved"}}}]}],
        "tools": view.tools(observation), "metadata": {"protocol": CONTRACT_V2, "row_contract": ROW_CONTRACT},
        "minimal": {"class": label},
    }


class RowsManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.selection = Path(self.folder.name) / "selection"
        self.selection.mkdir()
        self.train = [_row("a", 1, "reduce_readings", {"source": "phasors"}), _row("a", 2), _row("b", 1, label="cb_hif")]
        self.validation = [_row("c", 1)]
        self._write()

    def _write(self, *, report: dict | None = None, newline: str = "\n") -> None:
        digests = {}
        for name, rows in (("train", self.train), ("validation", self.validation)):
            data = "".join(json.dumps(row, sort_keys=True) + newline for row in rows).encode("utf-8")
            (self.selection / f"{name}.jsonl").write_bytes(data)
            digests[name] = hashlib.sha256(data).hexdigest()
        payload = {"contract": SELECTION_CONTRACT, "train_rows": len(self.train), "validation_rows": len(self.validation),
                   "sha256": digests, "cases": {"taken": 3}, "settings": {"seed": 1}}
        payload.update(report or {})
        (self.selection / "selection_report.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_a_row_carries_the_ten_tools_of_the_second_contract(self) -> None:
        names = [item["function"]["name"] for item in _row("a", 1)["tools"]]
        self.assertEqual(names, list(TOOLS_V2))
        self.assertEqual(len(names), 10)

    def test_the_manifest_describes_the_two_views(self) -> None:
        manifest = rows_manifest.build(self.selection, commit="c" * 40)
        self.assertEqual(manifest["contract"], rows_manifest.MANIFEST_CONTRACT)
        self.assertEqual(manifest["protocol"], CONTRACT_V2)
        self.assertEqual((manifest["views"]["train"]["rows"], manifest["views"]["train"]["cases"]), (3, 2))
        self.assertEqual(manifest["views"]["train"]["actions"], {"finish": 2, "reduce_readings": 1})
        self.assertEqual(manifest["views"]["train"]["cases_by_class"], {"cb_hif": 1, "hif": 1})
        self.assertEqual((manifest["views"]["validation"]["rows"], manifest["views"]["validation"]["cases"]), (1, 1))
        self.assertEqual(manifest["commit"], "c" * 40)
        self.assertIsNone(manifest["demonstrations"])  # their folder is not on this machine
        self.assertEqual(rows_manifest.main(["--selection-dir", str(self.selection), "--commit", "c" * 40,
                                             "--output", str(self.selection / "manifest.json")]), 0)

    def test_the_manifest_records_what_the_demonstrations_were_built_with(self) -> None:
        built = Path(self.folder.name) / "demonstrations"
        built.mkdir()
        settings = {"contract": CONTRACT_V2, "recoveries": 1, "opening_inspection": True}
        (built / "manifest.json").write_text(json.dumps({"contract": "minimal_demonstrations_v1", "cases": 3, "rows": 4,
                                                         "settings": settings, "code": {"head": "h"}}), encoding="utf-8")
        self._write(report={"demonstrations": str(built)})
        manifest = rows_manifest.build(self.selection, commit="c" * 40)
        self.assertEqual(manifest["demonstrations"]["settings"], settings)
        self.assertEqual(manifest["demonstrations"]["code"], {"head": "h"})
        # Demonstrations of the first contract are not this cell's rows, whatever the rows say.
        (built / "manifest.json").write_text(json.dumps({"settings": {"recoveries": 1}}), encoding="utf-8")
        with self.assertRaises(rows_manifest.ManifestError):
            rows_manifest.build(self.selection, commit="c" * 40)

    def test_views_that_are_not_the_selections_are_refused(self) -> None:
        cases = {
            "a row count that differs": lambda: self._write(report={"train_rows": 99}),
            "a checksum that differs": lambda: self._write(report={"sha256": {"train": "0" * 64, "validation": "0" * 64}}),
            "another selection's report": lambda: self._write(report={"contract": "open_rules_selection_v1"}),
            "a carriage return": lambda: self._write(newline="\r\n"),
        }
        for label, tamper in cases.items():
            self._write()
            tamper()
            with self.assertRaises(rows_manifest.ManifestError, msg=label):
                rows_manifest.build(self.selection, commit="c" * 40)
        self._write()
        (self.selection / "selection_report.json").unlink()
        with self.assertRaises(rows_manifest.ManifestError):
            rows_manifest.build(self.selection, commit="c" * 40)

    def test_rows_of_another_interface_or_a_shared_case_are_refused(self) -> None:
        first = _row("a", 1)
        first["metadata"]["protocol"] = CONTRACT
        six = _row("a", 1)
        six["tools"] = [item for item in six["tools"] if item["function"]["name"] in TOOLS]
        unnamed = _row("a", 1)
        unnamed["physical_root_fingerprint"] = ""
        for label, row in (("the first contract", first), ("the six tools of the first contract", six), ("no case", unnamed)):
            self.train = [row]
            self._write()
            with self.assertRaises(rows_manifest.ManifestError, msg=label):
                rows_manifest.build(self.selection, commit="c" * 40)
        self.train, self.validation = [_row("a", 1)], [_row("a", 2)]
        self._write()
        with self.assertRaises(rows_manifest.ManifestError):
            rows_manifest.build(self.selection, commit="c" * 40)
        self.assertEqual(rows_manifest.main(["--selection-dir", str(self.selection), "--commit", "c" * 40,
                                             "--output", str(self.selection / "manifest.json")]), 2)


if __name__ == "__main__":
    unittest.main()
