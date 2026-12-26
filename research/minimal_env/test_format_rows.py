"""The rows of the prompt-format experiment (``research.minimal_env.format_rows``) and the evaluation's format switch.

The rows are made from the hand-made observation of ``psse_env.minimal.test_compact_format``, rendered by the real
renderer: three demonstrations of one case, every row followed by its copy as SFT-v2.1 writes a compound class.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from psse_env.minimal import compact_format as cf
from psse_env.minimal import observation as view
from psse_env.minimal.test_compact_format import observation
from research.minimal_env import evaluate, format_rows

FINISH = ("finish", {"outcome": "resolved"})
LOOK = ("inspect", {"view": "breakers"})
FIT = ("correct_parameters", {"line": 2})
UNDO = ("undo", {})
METERS = ("correct_measurements", {"meters": [4]})
BREAKER = ("correct_topology", {"breaker": "CB_1_A", "status": "open"})


def row(tag: str, step: int, demonstration: str, call: tuple[str, dict], *, state: int, views: bool = False,
        case: str = "r0_a", used: int = 6) -> dict:
    """A training row: ``state`` names the current version's estimate, ``views`` puts the phasors and spectra on screen."""
    obs = observation(views=views)
    obs["versions"][3]["estimate"]["chi_square"] = 1000.0 + state
    obs["budget"]["used"] = used
    tool, arguments = call
    return {
        "example_id": f"{case}:{tag}:{step:02d}", "scenario_id": case, "root_scenario_id": case,
        "physical_root_fingerprint": f"physical_{case}", "network_case": "case14",
        "messages": view.messages(obs) + [view.target_call({"tool": tool, "arguments": arguments})],
        "tools": view.tools(obs),
        "metadata": {"protocol": "minimal_env_v2", "row_contract": "minimal_sft_row_v1"},
        "minimal": {"demonstration": demonstration, "step": step, "tool": tool, "class": "cb2_dangling"},
        "selection": {"class": "cb2_dangling", "contract": "minimal_row_selection_v1", "split": "train"},
    }


#: (name, row, what the selection does with it)
ROWS = [
    ("s1", row("success", 1, "success", LOOK, state=1), "protected"),
    ("s2", row("success", 2, "success", FIT, state=2), "protected"),
    ("s3", row("success", 3, "success", FINISH, state=3), "protected"),
    ("r1", row("recovery0", 4, "recovery", UNDO, state=9), "protected"),            # a recovery's first two decisions
    ("r2", row("recovery0", 5, "recovery", LOOK, state=1, used=8), "protected"),
    ("r3", row("recovery0", 6, "recovery", FIT, state=2, used=9), "dropped"),      # the decision of s2, history apart
    ("r4", row("recovery0", 7, "recovery", FINISH, state=3, views=True), "restored"),  # s3's call with the views on screen
    ("f1", row("refusal0", 2, "refusal", METERS, state=2), "protected"),            # a refusal's first decision
    ("f2", row("refusal0", 3, "refusal", BREAKER, state=4), "protected"),           # a tool kept wherever it stands
    ("f3", row("refusal0", 4, "refusal", FINISH, state=3, views=True, used=9), "dropped"),  # r4's decision again
    ("f4", row("refusal0", 5, "refusal", LOOK, state=5, views=True), "restored"),
]


def lines() -> list[str]:
    """The rows as a v2.1 file: each followed by its copy."""
    out = []
    for _name, item, _fate in ROWS:
        out.append(json.dumps(item, sort_keys=True) + "\n")
        out.append(json.dumps({**item, "example_id": item["example_id"] + ":repeat1"}, sort_keys=True) + "\n")
    return out


class Selection(unittest.TestCase):
    def setUp(self) -> None:
        self.facts = [format_rows.row_facts(json.loads(line)) for line in lines()]
        self.chosen = format_rows.select(self.facts)

    def names(self, indices) -> list[str]:
        return [ROWS[index // 2][0] + ("'" if index % 2 else "") for index in indices]

    def test_the_three_parts(self) -> None:
        self.assertEqual(self.names(self.chosen["protected"]), [name for name, _row, fate in ROWS if fate == "protected"])
        self.assertEqual(self.names(self.chosen["restored"]), ["r4", "f4"])
        self.assertEqual(self.names(self.chosen["copies"]), [name + "'" for name, _row, fate in ROWS if fate != "dropped"])
        self.assertEqual(self.names(self.chosen["kept"]),
                         [name + mark for name, _row, fate in ROWS if fate != "dropped" for mark in ("", "'")])
        self.assertEqual((self.chosen["distinct_rows"], self.chosen["decisions"]), (11, 8))

    def test_a_decision_is_the_state_the_call_and_the_evidence_shown(self) -> None:
        keys = {name: format_rows.decision_key(item) for name, item, _fate in ROWS}
        self.assertEqual(keys["s1"], keys["r2"])       # another history, more actions used: the same decision
        self.assertEqual(keys["s2"], keys["r3"])
        self.assertEqual(keys["r4"], keys["f3"])
        self.assertNotEqual(keys["s3"], keys["r4"])    # the same state and call with the phasors and spectra in view
        self.assertNotEqual(keys["s2"], keys["f1"])    # another call on the same state
        self.assertNotEqual(keys["s1"], keys["f4"])    # another state
        other_case = row("success", 1, "success", LOOK, state=1, case="r0_b")
        self.assertNotEqual(keys["s1"], format_rows.decision_key(other_case))

    def test_every_decision_keeps_a_row(self) -> None:
        kept = {self.facts[index]["decision"] for index in self.chosen["kept"] if not self.facts[index]["copy"]}
        self.assertEqual(kept, {fact["decision"] for fact in self.facts if not fact["copy"]})

    def test_rows_out_of_place_are_refused(self) -> None:
        facts = [dict(fact) for fact in self.facts]
        with self.assertRaisesRegex(ValueError, "a copy must follow"):
            format_rows.select(facts[1:])                       # a copy first
        with self.assertRaisesRegex(ValueError, "a copy must follow"):
            format_rows.select(facts[:2] + [facts[1]] + facts[2:])  # a second copy of one row
        broken = json.loads(lines()[0])
        broken["messages"][1]["content"] += "\n\n== Version 9 (version 0 with modification 9) ==\nEstimate: did not converge."
        with self.assertRaisesRegex(ValueError, "current version"):
            format_rows.decision_key(broken)
        with self.assertRaisesRegex(ValueError, "example id"):
            format_rows.row_facts({**json.loads(lines()[0]), "example_id": "r0_a"})


class Build(unittest.TestCase):
    def build(self, folder: Path, **options) -> dict:
        (folder / "train.jsonl").write_text("".join(lines()), encoding="utf-8", newline="")
        (folder / "validation.jsonl").write_text("".join(lines()[:4:2]), encoding="utf-8", newline="")
        return format_rows.build(folder / "train.jsonl", folder / "validation.jsonl", folder / "rows", **options)

    def test_both_formats_hold_the_same_rows(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            manifest = self.build(folder)
            source = lines()
            kept = [index for index, (_name, _row, fate) in enumerate(ROWS) if fate != "dropped"]
            expected = [source[2 * index + offset] for index in kept for offset in (0, 1)]
            classic = (folder / "rows" / "classic" / "train.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
            self.assertEqual(classic, expected)              # the selected rows, byte for byte
            compact = [json.loads(line) for line in (folder / "rows" / "compact_v1" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(compact), len(expected))
            for line, packed in zip(expected, compact):
                original = json.loads(line)
                self.assertEqual(packed["messages"][:2], cf.compress_messages(original["messages"][:2], cf.COMPACT_V1))
                self.assertEqual(packed["messages"][2], original["messages"][2])   # the target call
                self.assertEqual(packed["tools"], original["tools"])
                self.assertEqual(packed["metadata"], {**original["metadata"], "prompt_format": cf.COMPACT_V1})
                for key in original:
                    if key not in ("messages", "metadata"):
                        self.assertEqual(packed[key], original[key], key)
            # A copy is its source in every format.
            self.assertEqual({**compact[1], "example_id": compact[0]["example_id"]}, compact[0])
            self.assertEqual((folder / "rows" / "kept_examples.txt").read_text(encoding="utf-8").splitlines(),
                             [json.loads(line)["example_id"] for line in expected])
            validation = (folder / "rows" / "classic" / "validation.jsonl").read_text(encoding="utf-8")
            self.assertEqual(validation, "".join(source[:4:2]))  # every validation row
            self.assertEqual(len((folder / "rows" / "compact_v1" / "validation.jsonl").read_text(encoding="utf-8").splitlines()), 2)

            rows = manifest["selection"]["rows"]
            self.assertEqual(rows, {"source": 22, "protected": 7, "restored": 2, "copies": 9, "kept": 18})
            self.assertEqual(manifest["selection"]["distinct_rows"], {"source": 11, "kept": 9})
            self.assertEqual(manifest["selection"]["by_tool"]["restored"], {"finish": 1, "inspect": 1})
            self.assertEqual(manifest["selection"]["by_demonstration"]["kept"], {"recovery": 6, "refusal": 6, "success": 6})
            files = manifest["files"]["train"]
            self.assertEqual(files["classic"]["rows"], files["compact_v1"]["rows"])
            # The tables get shorter (the legend of the units makes the system prompt a little longer).
            self.assertEqual(files["classic"]["prompt_characters"],
                             sum(len(turn["content"]) for line in expected for turn in json.loads(line)["messages"][:2]))
            self.assertEqual(files["compact_v1"]["prompt_characters"],
                             sum(len(turn["content"]) for packed in compact for turn in packed["messages"][:2]))
            self.assertLess(sum(len(packed["messages"][1]["content"]) for packed in compact),
                            sum(len(json.loads(line)["messages"][1]["content"]) for line in expected))
            self.assertEqual(json.loads((folder / "rows" / "manifest.json").read_text(encoding="utf-8")), manifest)

    def test_workers_write_the_same_files(self) -> None:
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            alone = self.build(Path(one), prompt_format=cf.JOINED_SCALED_V1)
            pooled = self.build(Path(two), prompt_format=cf.JOINED_SCALED_V1, workers=2)
            for name in ("train", "validation"):
                for prompt_format in (cf.CLASSIC, cf.JOINED_SCALED_V1):
                    self.assertEqual(alone["files"][name][prompt_format], pooled["files"][name][prompt_format])
            packed = json.loads((Path(one) / "rows" / cf.JOINED_SCALED_V1 / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            # An exact format reads back as the classic row.
            self.assertEqual(cf.restore_user(packed["messages"][1]["content"], cf.JOINED_SCALED_V1), ROWS[0][1]["messages"][1]["content"])

    def test_the_classic_format_is_not_a_second_arm(self) -> None:
        with tempfile.TemporaryDirectory() as name, self.assertRaises(ValueError):
            self.build(Path(name), prompt_format=cf.CLASSIC)


class Evaluation(unittest.TestCase):
    def test_the_evaluation_hands_the_format_to_the_policy(self) -> None:
        from psse_env.minimal import policy as policy_module

        seen: dict = {}

        def factory(adapter, **options):
            seen.update(options, adapter=adapter)
            return "the policy"

        with mock.patch.object(policy_module, "minimal_policy_factory", factory):
            built = evaluate.model_policy_factory("adapter", model_choice="12b", load_in_4bit=False, prompt_format=cf.COMPACT_V1)()
        self.assertEqual((built, seen["prompt_format"], seen["adapter"]), ("the policy", cf.COMPACT_V1, "adapter"))

    def test_a_format_the_adapter_was_not_trained_on_stops_the_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            training = Path(name) / "training"
            (training / "checkpoint-384").mkdir(parents=True)
            cf.write_prompt_format(training, cf.COMPACT_V1)
            arguments = ["--suite", str(Path(name) / "no_suite.json"), "--adapter", str(training / "checkpoint-384"),
                         "--output-dir", str(Path(name) / "out")]
            with self.assertRaisesRegex(SystemExit, "was trained on 'compact_v1' prompts"):
                evaluate.main(arguments + ["--prompt-format", "classic"])
            # Named or not, the recorded format is accepted: the run then gets as far as the missing suite.
            for extra in ([], ["--prompt-format", "compact_v1"]):
                with self.assertRaises((FileNotFoundError, OSError, ValueError)):
                    evaluate.main(arguments + extra)


if __name__ == "__main__":
    unittest.main()
