"""The reading of the stops where the estimator's test passes, on stored-episode records and probe rows made here.

No case is solved in these tests: the replay itself is ``stopping_states.analyse`` (tested there); what is tested
is which stored episodes are replayed, how equal episodes are grouped, what the tables count, and how a trial
fit is read from the modification it makes.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.minimal_env import evidence_probe, passing_stops

STATE = list(evidence_probe.STATE_COLUMNS)
CANDIDATE = list(evidence_probe.CANDIDATE_COLUMNS)


def _stored(case: str, *, line: int = 4, solved: bool = False, passes: bool = True, status: str = "ok") -> dict:
    """A stored episode of two calls, as ``research.minimal_env.evaluate`` writes it (the fields a replay reads)."""
    return {"scenario_id": case, "compound_class": "rx2_adjacent", "outcome": "resolved",
            "steps": [{"step": 1, "action": {"tool": "correct_parameters", "arguments": {"line": line}},
                       "result": {"status": status, "to_version": 1, "modification": 1}},
                      {"step": 2, "action": {"tool": "finish", "arguments": {"outcome": "resolved"}}, "result": {"status": "ok"}}],
            "score": {"solved": solved, "declared": "resolved", "estimator_passes": passes,
                      "physical": {"true_errors": 2, "repaired": 2 if solved else 1, "damaged": 0}}}


def _evaluation(folder: Path, name: str, suite: str, episodes: list[dict]) -> None:
    (folder / name / "episodes").mkdir(parents=True)
    entries = [{"scenario_id": item["scenario_id"], "solved": item["score"]["solved"]} for item in episodes]
    (folder / name / "evaluation.json").write_text(json.dumps({
        "suite": suite, "settings": {"max_actions": 16, "table_versions": 2}, "episodes": entries}), encoding="utf-8")
    for item in episodes:
        (folder / name / "episodes" / f"{item['scenario_id']}.json").write_text(json.dumps(item), encoding="utf-8")


def _episode(name: str, rng: np.random.Generator, *, kind: str) -> dict:
    """Three states of ten line candidates.  ``kind``: "repaired" (the cue goes at the last state), "visible" (an
    error left that the largest multiplier shows, the test passing), "hidden" (an error left that nothing shows,
    the test passing) or "failing" (an error left, the test failing)."""
    rows = []
    for index in range(3):
        last = index == 2
        left = 0 if kind == "repaired" and last else 1
        cue = left and not (kind == "hidden" and last)
        multiplier = rng.uniform(0.0, 2.0, size=10).astype(np.float32)
        labels = np.zeros(10, dtype=np.int8)
        if left:
            labels[3] = 1
        if cue:
            multiplier[3] = rng.uniform(4.0, 9.0)
        candidates = np.full((10, len(CANDIDATE)), np.nan, dtype=np.float32)
        candidates[:, CANDIDATE.index("kind_line")] = 1.0
        candidates[:, CANDIDATE.index("ln_mult")] = multiplier
        state = np.full(len(STATE), np.nan, dtype=np.float32)
        state[STATE.index("line_m1")] = multiplier.max()
        state[STATE.index("passes")] = 1.0 if last and kind != "failing" else 0.0
        state[STATE.index("breakers_shown")] = 0.0
        rows.append({"state": state, "solved": not left, "errors_left": left, "damaged": 0, "candidates": candidates,
                     "kinds": np.ones(10, dtype=np.int8), "objects": [str(number) for number in range(10)], "labels": labels})
    return evidence_probe.pack_states(name, "x", rows, stop_index=2, episode_solved=kind == "repaired", reproduced=True)


def _record(item: dict, **more: object) -> dict:
    case = item["case"].split("|")[-1]
    left = [] if item["episode_solved"] else [{"kind": "line", "object": "3", "standing": "never corrected"}]
    record = {"case": case, "class": "rx2_adjacent", "declared": "resolved", "actions": ["correct_parameters", "finish"],
              "reproduced": True, "solved": item["episode_solved"]}
    if left:
        record["stop"] = {"errors_left": left, "estimator_passes": True}
        record["continuation"] = {"repairs": True, "undo_needed": False}
    record.update(more)
    return record


class SelectionTests(unittest.TestCase):
    def test_only_complete_evaluations_of_the_suite_are_read_and_equal_episodes_are_grouped(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            suite = "/scratch/somewhere/dev.json"
            first = [_stored("r0_a"), _stored("r0_b", solved=True), _stored("r0_c"), _stored("r0_x")]
            second = [_stored("r0_a"), _stored("r0_b"), _stored("r0_c", status="error"), _stored("r0_x")]
            _evaluation(out, "one", suite, first)
            _evaluation(out, "two", suite, second)
            _evaluation(out, "smoke", suite, first[:1])
            _evaluation(out, "other_suite", "/scratch/somewhere/train.json", first)
            found = passing_stops.evaluation_folders(out, "dev.json", None, minimum_cases=3)
            self.assertEqual([item["name"] for item in found], ["one", "two"])
            selected, counts = passing_stops.select(found, {"r0_a", "r0_b", "r0_c"})
            groups = passing_stops.distinct(selected)
        # r0_x is outside the wanted cases; r0_b is repaired in "one" and unrepaired in "two".
        self.assertEqual(counts["solved_by"], {"r0_a": 0, "r0_b": 1, "r0_c": 0})
        self.assertEqual(counts["by_evaluation"]["one"], {"cases": 3, "solved": 1, "unrepaired": 2, "missing_files": 0})
        self.assertEqual(len(selected), 5)
        by_case = {}
        for group in groups:
            by_case.setdefault(group["case"], []).append(group["evaluations"])
        # The same calls with the same results are one episode; a call refused in one evaluation makes two.
        self.assertEqual(by_case, {"r0_a": [["one", "two"]], "r0_b": [["two"]], "r0_c": [["one"], ["two"]]})

    def test_stacked_probe_files_keep_each_state_with_its_episode_and_candidates(self) -> None:
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for number, names in enumerate((["a", "b"], ["c"])):
                path = Path(folder) / f"probe_{number}.npz"
                evidence_probe.save_packed([_episode(name, rng, kind="visible") for name in names], path)
                paths.append(path)
            parts = [evidence_probe.load(path) for path in paths]
        stacked = passing_stops.concatenate(parts)
        self.assertEqual(list(stacked["episode_case"]), ["a", "b", "c"])
        self.assertEqual(list(stacked["state_episode"]), [0, 0, 0, 1, 1, 1, 2, 2, 2])
        self.assertEqual(int(stacked["cand_state"].max()), 8)
        np.testing.assert_array_equal(stacked["cand_x"][-10:], parts[1]["cand_x"][-10:])


class ReadTests(unittest.TestCase):
    def test_a_passing_stop_with_a_cue_is_flagged_and_one_without_is_not(self) -> None:
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as folder:
            control, pooled = Path(folder) / "control", Path(folder) / "pooled"
            control.mkdir()
            pooled.mkdir()
            kinds = ["repaired", "visible", "failing", "repaired"]
            train = [_episode(f"r0_t{number:03d}", rng, kind=kinds[number % 4]) for number in range(240)]
            development = ([_episode(f"r0_d{number:02d}", rng, kind="repaired") for number in range(6)]
                           + [_episode(f"r0_d{number:02d}", rng, kind="visible") for number in range(6, 10)]
                           + [_episode(f"r0_d{number:02d}", rng, kind="hidden") for number in range(10, 13)]
                           + [_episode("r0_d13", rng, kind="visible")])
            for split, episodes in (("train", train), ("dev", development)):
                evidence_probe.save_packed(episodes, control / f"probe_{split}.npz")
                (control / f"episodes_{split}.jsonl").write_text("".join(json.dumps(_record(item)) + "\n" for item in episodes),
                                                                 encoding="utf-8")
            shared = [(_episode("one|r0_d06", rng, kind="visible"), ["one", "two", "three"]),
                      (_episode("two|r0_d10", rng, kind="hidden"), ["two", "four"])]
            evidence_probe.save_packed([item for item, _names in shared], pooled / "probe_pooled.npz")
            (pooled / "episodes_pooled.jsonl").write_text(
                "".join(json.dumps(_record(item, evaluations=names)) + "\n" for item, names in shared), encoding="utf-8")
            (pooled / "summary_pooled.json").write_text(json.dumps({"solved_by": {"r0_d06": 1, "r0_d10": 0}, "evaluations": 4,
                                                                    "totals": {"episodes": 5}}), encoding="utf-8")
            reference = Path(folder) / "reference.json"
            reference.write_text(json.dumps({f"r0_d{number:02d}": {"truth": number != 13} for number in range(14)}), encoding="utf-8")
            self.assertEqual(passing_stops.main(["read", "--input-dir", str(control), "--pooled", str(pooled),
                                                 "--reference", str(reference)]), 0)
            report = json.loads((pooled / "passing_report.json").read_text(encoding="utf-8"))
        sets = report["sets"]
        # The training pass: every unrepaired stop where the test passes carries the cue.
        self.assertEqual(sets["train"]["state"]["unrepaired, test passes"]["stops"], 60)
        self.assertEqual(sets["train"]["state"]["unrepaired, test fails"]["stops"], 60)
        self.assertEqual(sets["train"]["state"]["repaired, test passes"]["stops"], 120)
        self.assertGreater(sets["train"]["state"]["auc_passing_inspect"], 0.95)
        self.assertGreater(sets["train"]["single_columns"]["line_m1"], 0.95)
        # The development pass: r0_d13 is a case no truth-built sequence repairs and is read apart.
        state = sets["development"]["state"]
        self.assertEqual(state["unrepaired, test passes"]["stops"], 7)
        self.assertEqual(state["repaired, test passes"]["stops"], 6)
        self.assertEqual(sets["development"]["cases_no_sequence_repairs"]["state"]["unrepaired, test passes"]["stops"], 1)
        rows = {row["case"]: row for row in report["rows"]["development"]}
        for number in range(6, 10):
            self.assertGreater(rows[f"r0_d{number:02d}"]["score_inspect"], 0.9)
            self.assertEqual(rows[f"r0_d{number:02d}"]["place_inspect"], 1)
        for number in range(10, 13):
            self.assertLess(rows[f"r0_d{number:02d}"]["score_inspect"], 0.1)
        self.assertFalse(rows["r0_d13"]["solvable"])
        self.assertEqual(sets["development"]["by_standing"]["never corrected"]["object_first_inspect"], 4)
        # No episode made here looks at the breakers, and none leaves a breaker.
        self.assertEqual(sets["train"]["look"]["passing_stops"], 180)
        self.assertEqual(sets["train"]["look"]["passing_stops_with_the_table_shown"], 0)
        self.assertEqual(sets["train"]["look"]["stops_with_a_breaker_left"], 0)
        # The pooled replay: a distinct episode counts once for every evaluation that stored it.
        self.assertEqual(sets["pooled"]["state"]["unrepaired, test passes"]["stops"], 5)
        self.assertEqual(sets["pooled"]["state"]["unrepaired, test passes"]["distinct"], 2)
        cases = {item["case"]: item for item in report["pooled_by_case"]}
        self.assertEqual(cases["r0_d06"]["passing_stops"], 3)
        self.assertEqual(cases["r0_d06"]["object_first_inspect"], 3)
        self.assertEqual(cases["r0_d06"]["repaired_by"], 1)
        self.assertEqual(cases["r0_d10"]["passing_stops"], 2)
        self.assertEqual(cases["r0_d10"]["way_on"], {"from the stop": 2})
        self.assertGreater(cases["r0_d06"]["median_score_inspect"], 0.9)
        self.assertLess(cases["r0_d10"]["median_score_inspect"], 0.1)

    def test_a_breaker_left_is_counted_by_whether_its_table_is_shown_and_whether_it_is_first_by_score(self) -> None:
        def episode(name: str, *, shown: bool, score: float, passes: bool) -> dict:
            # One state: five lines and three breakers; breaker "CB_1" is the error left, the others score 2 and 3.
            candidates = np.full((8, len(CANDIDATE)), np.nan, dtype=np.float32)
            candidates[:5, CANDIDATE.index("kind_line")] = 1.0
            candidates[:5, CANDIDATE.index("ln_mult")] = [1.0, 1.5, 0.5, 0.2, 0.9]
            candidates[5:, CANDIDATE.index("kind_breaker")] = 1.0
            candidates[5:, CANDIDATE.index("br_score")] = [score, 2.0, 3.0]
            labels = np.zeros(8, dtype=np.int8)
            labels[5] = 1
            state = np.full(len(STATE), np.nan, dtype=np.float32)
            state[STATE.index("passes")] = 1.0 if passes else 0.0
            state[STATE.index("breakers_shown")] = 1.0 if shown else 0.0
            kinds = np.asarray([1] * 5 + [2] * 3, dtype=np.int8)
            row = {"state": state, "solved": False, "errors_left": 1, "damaged": 0, "candidates": candidates, "kinds": kinds,
                   "objects": [str(number) for number in range(5)] + ["CB_1", "CB_2", "CB_3"], "labels": labels}
            return evidence_probe.pack_states(name, "x", [row], stop_index=0, episode_solved=False, reproduced=True)

        made = [episode("r0_a", shown=False, score=9.0, passes=True), episode("r0_b", shown=False, score=2.5, passes=True),
                episode("r0_c", shown=True, score=9.0, passes=False), episode("r0_d", shown=False, score=3.0, passes=False)]
        with tempfile.TemporaryDirectory() as folder:
            evidence_probe.save_packed(made, Path(folder) / "probe.npz")
            data = evidence_probe.load(Path(folder) / "probe.npz")
        scores = np.zeros(len(data["cand_label"]))
        placed = passing_stops.placed_objects(data, scores, np.ones(len(data["state_episode"]), dtype=bool))
        # r0_d's breaker ties with another at 3.0: a tie counts against it.
        self.assertEqual([placed[state]["breaker_left_first_by_score"] for state in range(4)], [True, False, True, False])
        records = {item["case"]: {"case": item["case"], "stop": {"errors_left": [{"kind": "breaker", "object": "CB_1",
                                                                                 "standing": "never corrected"}]},
                                  "continuation": {"repairs": True, "undo_needed": item["case"] == "r0_c"}} for item in made}
        rows = passing_stops.stop_rows(data, records, {"inspect": np.zeros(len(data["state_episode"]))}, {"inspect": 0.5}, {"inspect": placed})
        look = passing_stops.look_table(rows)
        self.assertEqual((look["passing_stops"], look["passing_stops_with_the_table_shown"], look["stops_with_a_breaker_left"]), (2, 0, 4))
        self.assertEqual(look["test passes, table not shown"], {"stops": 2, "cases": 2, "breaker_first_by_score": 1,
                                                                "first_and_way_on_from_the_stop": 1, "first_and_way_on_after_an_undo": 0})
        self.assertEqual(look["test fails, table shown"]["first_and_way_on_after_an_undo"], 1)
        self.assertEqual(look["test fails, table not shown"]["breaker_first_by_score"], 0)


class TrialTests(unittest.TestCase):
    def test_lines_are_ranked_by_the_larger_multiplier_and_a_fit_is_read_from_its_changes(self) -> None:
        estimate = {"lines": [{"line": 1, "lr": 0.5, "lx": -3.0}, {"line": 2, "lr": 4.0, "lx": 1.0, "out": True},
                              {"line": 3, "lr": None, "lx": 2.0}, {"line": 4, "lr": -3.0, "lx": 0.1}, {"line": 5, "lr": None, "lx": None}]}
        # A line out of service and a line with no multiplier are not ranked; equal multipliers keep the line order.
        self.assertEqual(passing_stops.line_ranking(estimate), [(1, 3.0), (4, 3.0), (3, 2.0)])
        changes = [{"object": "line", "line": 7, "field": "r", "before": 0.02, "after": 0.01},
                   {"object": "line", "line": 7, "field": "x", "before": 0.10, "after": 0.11},
                   {"object": "line", "line": 9, "field": "x", "before": 0.10, "after": 0.12},
                   {"object": "meter", "meter": 3, "before": 1.0, "after": 2.0}]
        read = passing_stops.shift_of(changes, 7)
        self.assertAlmostEqual(read["r_ratio"], 0.5)
        self.assertAlmostEqual(read["x_ratio"], 1.1)
        self.assertAlmostEqual(read["shift"], math.log(2.0))
        self.assertEqual(read["other_lines_changed"], [9])
        # A line with no series resistance has no ratio to read.
        blank = passing_stops.shift_of([{"object": "line", "line": 2, "field": "r", "before": 0.0, "after": 0.0}], 2)
        self.assertIsNone(blank["r_ratio"])
        self.assertEqual(blank["shift"], 0.0)

    def test_the_trial_tables_count_fits_by_stop_and_line_against_the_healthy_fits_at_repaired_stops(self) -> None:
        def fit(line: int, place: int, *, wrong: bool = False, shift: float = 0.01, chi: float = 100.0, status: str = "ok",
                within: bool = True, solved: bool = False) -> dict:
            trial = {"line": line, "place": place, "multiplier": 3.0 - place, "wrong": wrong, "damaged": False, "status": status,
                     "error_code": None if status == "ok" else "tool_failure"}
            if status == "ok":
                trial.update({"shift": shift, "chi_square": chi, "passes": True, "line_within_tolerance": within, "solved": solved})
            return trial

        def stop(case: str, repaired: bool, left: list[str], trials: list[dict]) -> dict:
            return {"case": case, "stop": {"repaired": repaired, "left": left, "chi_square": 100.0}, "trials": trials}

        records = [stop(f"r0_r{number:02d}", True, [], [fit(1, 1, shift=0.001 * number), fit(2, 2, shift=0.0)]) for number in range(20)]
        records += [stop("r0_a", False, ["line 7"], [fit(7, 1, wrong=True, shift=0.8, chi=90.0, solved=True), fit(2, 2)]),
                    stop("r0_b", False, ["line 8"], [fit(3, 1), fit(8, 2, wrong=True, status="error")]),
                    stop("r0_c", False, ["breaker CB_1", "line_status 4"], [fit(4, 1, shift=0.5, within=False)]),
                    {"case": "r0_d", "skipped": "the estimator's test fails at the stop", "trials": []}]
        tables = passing_stops.trial_tables(records)
        self.assertEqual(tables["stops"], 23)
        self.assertEqual(tables["skipped"], {"the estimator's test fails at the stop": 1})
        cells = tables["by_stop_and_line"]
        self.assertEqual(sorted(cells), ["a line left; healthy line", "a line left; wrong line", "no line left; healthy line",
                                         "repaired; healthy line"])
        self.assertEqual((cells["repaired; healthy line"]["fits"], cells["repaired; healthy line"]["stops"]), (40, 20))
        # The levels flag 5% of the healthy fits at repaired stops: 2 of the 40 here.
        self.assertEqual(cells["repaired; healthy line"]["shift_over_level"], 2)
        wrong = cells["a line left; wrong line"]
        self.assertEqual((wrong["fits"], wrong["refused"], wrong["case_repaired_after"]), (2, 1, 1))
        # A refused fit shows neither a shift nor a fall of the chi-square.
        self.assertEqual((wrong["shift_over_level"], wrong["drop_over_level"]), (1, 1))
        self.assertEqual(cells["a line left; healthy line"]["shift_over_level"], 0)
        # A healthy line's fit that moves it at a stop with a breaker left: over the level, and outside tolerance after.
        self.assertEqual(cells["no line left; healthy line"]["shift_over_level"], 1)
        self.assertEqual(cells["no line left; healthy line"]["line_within_tolerance_after"], 0)
        first = tables["first_line"]
        self.assertEqual((first["repaired"]["fits"], first["a line left"]["fits"], first["no line left"]["fits"]), (20, 2, 1))
        self.assertEqual(first["a line left"]["first_line_is_wrong"], 1)
        self.assertAlmostEqual(tables["auc_wrong_against_healthy_at_repaired_stops"]["shift"], (1.0 + 10.5 / 40) / 2)


if __name__ == "__main__":
    unittest.main()
