"""``research.minimal_env.suites``: a suite file and a suite folder are read as the same list of cases."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from research.minimal_env import build_demonstrations, evaluate, suites


def _case(name: str, label: str, solved: bool | None = True) -> dict:
    compound: dict = {"class": label}
    if solved is not None:
        compound["truth_pass"] = {"solved": solved, "order": [], "estimate_passes": True}
    return {"execution": {"scenario_id": name}, "audit": {"compound": compound}, "grouping": {"scenario_family": "compound"}}


class SuiteFolderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        (self.root / "suite").mkdir()
        # The plan's order is not the order of the names.
        self.classes = {"rx": [_case("r1", "rx"), _case("r2", "rx", solved=False)], "hif": [_case("h1", "hif")],
                        "cb": [_case("c1", "cb"), _case("c2", "cb")]}
        for name, rows in self.classes.items():
            (self.root / "suite" / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        (self.root / "manifest.json").write_text(json.dumps({"plan": {"rx": 2, "hif": 1, "cb": 2}}), encoding="utf-8")
        (self.root / "not_admitted").mkdir()
        (self.root / "not_admitted" / "hif.json").write_text(json.dumps([_case("left_out", "hif")]), encoding="utf-8")

    def test_a_folder_is_read_in_the_order_of_its_manifests_plan(self) -> None:
        roots = suites.load_suite(self.root)
        self.assertEqual([suites.case_id(root) for root in roots], ["r1", "r2", "h1", "c1", "c2"])
        self.assertEqual([suites.class_of(root) for root in roots], ["rx", "rx", "hif", "cb", "cb"])
        self.assertTrue(suites.is_suite_folder(self.root))
        self.assertEqual([name for name, _path in suites.suite_files(self.root)], ["rx", "hif", "cb"])
        # A case that was not admitted is not in the suite.
        self.assertNotIn("left_out", [suites.case_id(root) for root in roots])

    def test_the_same_folder_without_its_manifest_is_read_by_class_name(self) -> None:
        (self.root / "manifest.json").unlink()
        self.assertEqual([suites.case_id(root) for root in suites.load_suite(self.root)], ["c1", "c2", "h1", "r1", "r2"])
        # The class files alone, moved out of their folder.
        self.assertEqual([suites.case_id(root) for root in suites.load_suite(self.root / "suite")], ["c1", "c2", "h1", "r1", "r2"])

    def test_named_classes_only(self) -> None:
        self.assertEqual([suites.case_id(root) for root in suites.load_suite(self.root, classes=["cb", "rx"])], ["r1", "r2", "c1", "c2"])

    def test_a_planned_class_without_a_file_is_refused(self) -> None:
        (self.root / "suite" / "hif.json").unlink()
        with self.assertRaises(ValueError):
            suites.load_suite(self.root)

    def test_a_folder_without_class_files_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            self.assertFalse(suites.is_suite_folder(empty))
            with self.assertRaises(ValueError):
                suites.load_suite(empty)

    def test_a_file_is_read_as_before(self) -> None:
        rows = [_case("a", "rx"), _case("b", "cb")]
        for payload in (rows, {"scenarios": rows}, {"roots": rows}):
            path = self.root / "one.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual([suites.case_id(root) for root in suites.load_suite(path)], ["a", "b"])
        self.assertEqual([suites.case_id(root) for root in suites.load_suite(path, classes=["cb"])], ["b"])

    def test_the_tools_read_a_folder_through_the_same_function(self) -> None:
        expected = [suites.case_id(root) for root in suites.load_suite(self.root)]
        self.assertEqual([suites.case_id(root) for root in build_demonstrations.load_suite(self.root)], expected)
        self.assertEqual([suites.case_id(root) for root in evaluate.load_suite(self.root)], expected)
        self.assertEqual(build_demonstrations.class_of(self.classes["hif"][0]), "hif")
        self.assertEqual(evaluate.class_of(self.classes["hif"][0]), "hif")

    def test_the_truth_reference_is_the_builders_record(self) -> None:
        reference = suites.truth_reference(suites.load_suite(self.root))
        self.assertEqual(len(reference), 5)
        self.assertEqual(reference["r2"], {"expert": None, "truth": False})
        self.assertEqual(sum(entry["truth"] for entry in reference.values()), 4)
        # No rule expert was run on these cases, and the reference says so.
        self.assertTrue(all(entry["expert"] is None for entry in reference.values()))
        with self.assertRaises(ValueError):
            suites.truth_reference([_case("x", "rx", solved=None)])
        with self.assertRaises(ValueError):
            suites.truth_reference([_case("x", "rx"), _case("x", "rx")])

    def test_the_command_writes_the_reference_one_case_a_line(self) -> None:
        output = self.root / "reference.json"
        self.assertEqual(suites.main(["reference", str(self.root), str(output)]), 0)
        data = output.read_bytes()
        self.assertNotIn(b"\r", data)
        self.assertEqual(json.loads(data), suites.truth_reference(suites.load_suite(self.root)))
        self.assertEqual(len(data.decode("utf-8").splitlines()), 5 + 2)


if __name__ == "__main__":
    unittest.main()
