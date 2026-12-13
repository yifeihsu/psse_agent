"""The reading of the stored forks at a stop: one generated case forked by the fork tests' stand-in model and
replayed here, and the tables on records made by hand.

The stand-in corrects one breaker of a two-breaker case and claims it; forced to look, it corrects the other.  The
replay must find the stop (the test of the estimate, the breaker left, what a look would show), follow the forced
look and the forced correction to their ends, and catch a record that was changed.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from psse_env.minimal import test_forks as fork_fixtures
from psse_env.minimal.forks import ForkSettings, fork_case
from psse_env.minimal.kernel import NumericalKernel
from research.minimal_env import fork_stops

PROBE_KERNEL: NumericalKernel | None = None


def setUpModule() -> None:
    global PROBE_KERNEL
    fork_fixtures.setUpModule()
    PROBE_KERNEL = NumericalKernel()


def _analyse(root: dict, record: dict) -> dict:
    return fork_stops.analyse(root, json.loads(json.dumps(record)), store="run__iteration_000", kernel=fork_fixtures.KERNEL,
                              probe_kernel=PROBE_KERNEL)


class ReplayTests(unittest.TestCase):
    def test_a_forced_look_and_a_forced_correction_are_followed_to_their_ends(self) -> None:
        root, order = fork_fixtures.ROOTS["cb2_split"], fork_fixtures.ORDERS["cb2_split"]
        model = fork_fixtures._Model(order, stop_after=1)  # it corrects one breaker and claims the case
        record = fork_case(root, env_factory=fork_fixtures._env, policy=model, settings=ForkSettings(enabled=True))["record"]
        out = _analyse(root, record)
        self.assertTrue(out["reproduced"], out.get("mismatches"))
        self.assertEqual([call["tool"] for call in out["own"]["calls"]], ["correct_topology", "finish"])
        stop = out["stop"]
        second = order[1]["arguments"]["breaker"]
        self.assertEqual((stop["repaired"], stop["own_call"]["tool"], stop["actions_used"], stop["breakers_shown"]),
                         (False, "finish", 1, False))
        self.assertEqual(stop["errors_left"], [{"kind": "breaker", "object": second, "standing": "never corrected"}])
        self.assertEqual(fork_stops.stop_kind(out), "a breaker left")
        # Every own call with what the truth says of it, and what the forking run kept to train on at the stop.
        self.assertEqual(out["own"]["steps"], [{"status": "ok", "off_path": None},
                                               {"status": "ok", "off_path": "finishes with an error left"}])
        self.assertEqual([(item["tool"], item["solved"]) for item in out["better_at_the_stop"]], [("correct_topology", True)])
        self.assertEqual(out["better_earlier"], 0)
        self.assertEqual(out["stop_states"], {"last": 1, "equal_from": 1, "read_at": 1})
        # The stored branches that end repaired, by the state they leave the own episode at: here the stop's.
        at_the_stop = {item["tool"] for item in out["repairing"] if item["state"] == 1}
        self.assertTrue({"inspect", "correct_topology"} <= at_the_stop, out["repairing"])
        reach = fork_stops.reach_cell([out])
        self.assertEqual((reach["a branch of the stop ends repaired"], reach["at the stop: inspect"]), (1, 1))
        # The look is computed at the stop whether or not the model looked: the breaker left is in its table.
        self.assertIn(second, stop["look"]["wrong"])
        self.assertEqual(stop["look"]["wrong_first"], stop["look"]["wrong"][second]["place"] == 1)
        branches = {branch["tool"]: branch for branch in out["branches"]}
        self.assertEqual(sorted(branches), ["correct_measurements", "correct_parameters", "correct_topology", "finish", "inspect", "undo"])
        # The forced look: the breaker table of the current version, then the stand-in corrects the breaker left.
        look = branches["inspect"]["replay"]
        self.assertEqual((look["forced"]["view"], look["forced"]["on_current"], look["forced"]["off_path"]), ("breakers", True, None))
        self.assertEqual(look["forced"]["table"]["wrong"], stop["look"]["wrong"])
        self.assertEqual([(step["call"]["tool"], step["status"], step["off_path"]) for step in look["steps"]],
                         [("correct_topology", "ok", None), ("finish", "ok", None)])
        # The errors left and the healthy objects damaged at the state each call of the continuation is made on.
        self.assertEqual([(step["left"], step["damaged"], step["version"]) for step in look["steps"]], [(1, 0, 1), (0, 0, 2)])
        self.assertEqual(look["steps"][0]["breaker_is_the_tables_first"], look["forced"]["table"]["top"] == second)
        self.assertEqual((look["solved"], look["declared"], look["left"], look["mismatches"]), (True, "resolved", 0, []))
        self.assertEqual(fork_stops.call_kind(look["steps"][0]), "breaker: wrong")
        # The forced correction of the breaker left repairs the case and stays in effect.
        direct = branches["correct_topology"]["replay"]
        self.assertEqual((direct["forced"]["off_path"], direct["forced"]["repaired"], direct["forced_in_effect"], direct["solved"]),
                         (None, True, True, True))
        # The other outcome of ``finish`` has no call of the model to replay; a refused call has no continuation.
        self.assertNotIn("replay", branches["finish"])
        self.assertEqual(branches["finish"]["stored"]["declared"], "unresolved")
        fit = branches["correct_parameters"]
        if fit["executed"]:
            self.assertEqual(fit["replay"]["forced"]["of_line"], "healthy")
            self.assertIn("shift", fit["replay"]["forced"])
        # The tables of this one record.
        cell = fork_stops.tables([{**out, "stores": [out["store"]]}], 0.3, 2.0)
        self.assertEqual((cell["records"], cell["stops with stored branches"]), (1, 1))
        name = f"the test {'passes' if stop['estimator_passes'] else 'fails'}; a breaker left"
        self.assertEqual((list(cell["by_stop"]), list(cell["by_stop_and_damage"])), ([name], [name + "; nothing damaged"]))
        looks = cell["by_stop"][name]["look"]
        self.assertEqual((looks["looks"], looks["branch ends repaired"], looks["branch ends with no error left"]), (1, 1, 1))
        shown = "a wrong breaker first" if stop["look"]["wrong_first"] else "a wrong breaker, not first"
        self.assertEqual(list(looks["by what the look showed"]), [shown])
        self.assertEqual(looks["by what the look showed"][shown]["next call"], {"breaker: wrong": 1})
        forced = cell["by_stop"][name]["topology"]
        self.assertEqual((forced["carried out"], forced["the step repairs an error"], forced["still in effect at the end"],
                          forced["branch ends repaired"]), (1, 1, 1, 1))

    def test_a_stop_after_refused_calls_is_read_at_the_latest_forked_state_equal_to_it(self) -> None:
        root, order = fork_fixtures.ROOTS["cb2_split"], fork_fixtures.ORDERS["cb2_split"]

        class _Refused(fork_fixtures._Model):
            def act(self, observation: dict) -> dict:
                if len(observation["history"]) < 3:
                    return {"tool": "correct_topology", "arguments": {"breaker": "CB_NO_SUCH", "status": "open"}}
                return {"tool": "finish", "arguments": {"outcome": "unresolved"}}

        settings = ForkSettings(enabled=True, stop_on_refused_call=True, max_consecutive_refused_states=1)
        record = fork_case(root, env_factory=fork_fixtures._env, policy=_Refused(order), settings=settings)["record"]
        self.assertEqual(sorted({branch["state"] for branch in record["branches"]}), [0, 1])  # the stop, state 3, is not forked
        out = _analyse(root, record)
        self.assertTrue(out["reproduced"], out.get("mismatches"))
        self.assertEqual([step["status"] for step in out["own"]["steps"]], ["error", "error", "error", "ok"])
        # Three refused calls: the states 0 to 3 are one state of the case, and state 1 is the latest of them with forks.
        self.assertEqual(out["stop_states"], {"last": 3, "equal_from": 0, "read_at": 1})
        self.assertEqual(out["stop"]["actions_used"], 3)
        branches = {branch["tool"]: branch for branch in out["branches"]}
        self.assertIn("inspect", branches)
        look = branches["inspect"]["replay"]
        self.assertEqual((look["forced"]["executed"], look["forced"]["view"], look["mismatches"]), (True, "breakers", []))
        self.assertEqual(look["forced"]["table"]["wrong"], out["stop"]["look"]["wrong"])
        # The own call of state 1 is the refused correction, so the other tools are the forced ones; an ``undo`` with
        # no correction in effect is refused and has nothing to replay.
        self.assertEqual(sorted(branches), ["correct_measurements", "correct_parameters", "finish", "inspect", "undo"])
        self.assertEqual((branches["undo"]["executed"], "replay" in branches["undo"]), (False, False))
        # The run's targets and the repairing branches of the states 0 to 3 are the stop's, none is "earlier".
        self.assertEqual(out["better_earlier"], 0)
        self.assertNotIn("only a branch of an earlier state ends repaired", fork_stops.reach_cell([out]))
        cell = fork_stops.tables([{**out, "stores": [out["store"]]}], 0.3, 2.0)
        self.assertEqual((cell["stops with stored branches"], cell["stops read at an earlier state equal to the stop's"]), (1, 1))

    def test_a_changed_record_is_caught(self) -> None:
        root, order = fork_fixtures.ROOTS["control_meter"], fork_fixtures.ORDERS["control_meter"]
        record = fork_case(root, env_factory=fork_fixtures._env, policy=fork_fixtures._Model(order, stop_after=0))["record"]
        self.assertTrue(_analyse(root, record)["reproduced"])
        changed = copy.deepcopy(record)
        changed["own"]["solved"] = True
        out = _analyse(root, changed)
        self.assertFalse(out["reproduced"])
        self.assertIn("solved True -> False", out["mismatches"])
        self.assertNotIn("stop", out)
        unreadable = copy.deepcopy(record)
        unreadable["own"]["steps"][0]["action"] = "not a call"
        self.assertEqual(_analyse(root, unreadable)["skipped"], "an own step is not a call")


def _branch(tool: str, call: dict, steps: list[dict], *, forced: dict, solved: bool, damaged: int = 0, in_effect: bool | None = None,
            declared: str = "resolved") -> dict:
    replay = {"forced": {"executed": True, "off_path": None, **forced}, "steps": steps, "solved": solved, "declared": declared,
              "damaged": damaged, "left": 0 if solved else 1, "mismatches": []}
    if in_effect is not None:
        replay["forced_in_effect"] = in_effect
    return {"tool": tool, "arguments": "own_decoding", "call": {"tool": tool, "arguments": call}, "status": "ran", "executed": True,
            "noop": False, "stopped_early": False, "stored": {"solved": solved}, "continuation": [step["call"] for step in steps],
            "replay": replay}


def _step(tool: str, arguments: dict, *, off_path: str | None = None, status: str = "ok", **more: object) -> dict:
    return {"call": {"tool": tool, "arguments": arguments}, "status": status, "off_path": off_path, **more}


def _record(case: str, *, store: str = "run__iteration_000", repaired: bool, passes: bool = True, left: list[dict] | None = None,
            wrong_lines: list[int] | None = None, branches: list[dict] | None = None, wrong_first: bool | None = None,
            damage: list[dict] | None = None, fitted: list[int] | None = None, place: dict | None = None) -> dict:
    calls = [{"tool": "correct_parameters", "arguments": {"line": line}} for line in fitted or []]
    calls.append({"tool": "finish", "arguments": {"outcome": "resolved"}})
    return {"store": store, "case": case, "reproduced": True, "own": {"solved": repaired, "declared": "resolved", "calls": calls},
            "stop": {"repaired": repaired, "estimator_passes": passes, "errors_left": left or [], "damage": damage or [],
                     "breakers_shown": False, "own_call": calls[-1], "look": {"wrong_first": wrong_first},
                     "lines": {"wrong": wrong_lines or [], "damaged": [item["line"] for item in damage or [] if item["kind"] == "line"],
                               "place": place or {}}},
            "branches": branches or []}


FINISH = _step("finish", {"outcome": "resolved"})
UNDO = _step("undo", {}, off_path="undoes with nothing damaged")


class TableTests(unittest.TestCase):
    def test_a_table_is_read_by_its_scores_and_a_tie_counts_against_the_breaker(self) -> None:
        rows = [{"cb": "CB_A", "score": 2.0}, {"cb": "CB_B", "score": -7.5}, {"cb": "CB_C", "score": 7.5}, {"cb": "CB_D", "score": None}]
        alone = fork_stops.table_reading(rows[:2], {"CB_B"})
        self.assertEqual((alone["top"], alone["top_score"], alone["second_score"], alone["wrong_first"]), ("CB_B", 7.5, 2.0, True))
        tied = fork_stops.table_reading(rows, {"CB_B"})
        self.assertEqual((tied["wrong"]["CB_B"]["place"], tied["wrong_first"], tied["breakers"]), (2, False, 4))
        self.assertIsNone(fork_stops.table_reading(rows, set())["wrong_first"])
        self.assertIsNone(fork_stops.table_reading(None, {"CB_B"}))

    def test_stores_are_grouped_by_the_first_match_and_equal_records_count_once(self) -> None:
        groups = {"start": ["run__iteration_000", "probe"], "later": ["run__iteration_*"]}
        names = ("run__iteration_000", "run__iteration_004", "probe", "other__iteration_000")
        self.assertEqual([fork_stops.group_of(name, groups) for name in names], ["start", "later", "start", None])
        self.assertEqual(fork_stops.group_of("run__iteration_004", None), "run")
        look = _branch("inspect", {"view": "breakers"}, [FINISH], forced={"view": "breakers"}, solved=True)
        records = [_record("r0_a", repaired=True, branches=[look]), _record("r0_a", store="probe", repaired=True, branches=[look]),
                   _record("r0_a", store="run__iteration_002", repaired=True, branches=[look]),
                   {**_record("r0_b", repaired=True), "reproduced": False}, {"store": "probe", "case": "r0_c", "error": "ValueError: x"}]
        # Two stores of one adapter hold the same own episode: it counts once.  Stores of two adapters never merge.
        found = fork_stops.grouped(records, groups, [["run__iteration_000", "probe"]])
        self.assertEqual({name: [(item["case"], item["stores"]) for item in part] for name, part in found.items()},
                         {"start": [("r0_a", ["probe", "run__iteration_000"])], "later": [("r0_a", ["run__iteration_002"])]})
        apart = fork_stops.grouped(records, groups)
        self.assertEqual([(item["case"], item["stores"]) for item in apart["start"]], [("r0_a", ["probe"]), ("r0_a", ["run__iteration_000"])])
        self.assertEqual(fork_stops.adapter_of("probe", [["run__iteration_000", "probe"]]), "probe = run__iteration_000")
        self.assertEqual(fork_stops.adapter_of("run__iteration_002", [["run__iteration_000", "probe"]]), "run__iteration_002")

    def test_the_tables_count_what_followed_a_look_and_a_fit(self) -> None:
        table = {"top": "CB_1", "top_score": 9.0, "wrong": {"CB_1": {"place": 1, "score": 9.0}}, "wrong_first": True}
        healthy = {"top": "CB_7", "top_score": 2.0, "wrong": {}, "wrong_first": None}
        breaker = [{"kind": "breaker", "object": "CB_1", "standing": "never corrected"}]
        line = [{"kind": "line", "object": "7", "standing": "never corrected"}]

        def fit(of_line: str, steps: list[dict], *, shift: float, drop: float, kept: bool, solved: bool, within: bool, line_number: int = 7) -> dict:
            return _branch("correct_parameters", {"line": line_number}, steps, solved=solved, in_effect=kept,
                           forced={"of_line": of_line, "shift": shift, "drop": drop, "passes": True, "line_within_tolerance": within,
                                   "repaired": solved and kept, "line": line_number, "off_path": None if of_line == "wrong" else "x"})

        records = [
            # A breaker left: the look shows it first and the model corrects it; in the second it finishes all the same.
            _record("r0_a", repaired=False, left=breaker, wrong_first=True, branches=[
                _branch("inspect", {"view": "breakers"}, [_step("correct_topology", {"breaker": "CB_1", "status": "open"},
                                                                breaker_is_the_tables_first=True), FINISH],
                        forced={"view": "breakers", "table": table}, solved=True)]),
            _record("r0_b", repaired=False, left=breaker, wrong_first=True, branches=[
                _branch("inspect", {"view": "breakers"}, [FINISH], forced={"view": "breakers", "table": table}, solved=False)]),
            # A line left: one fit of the wrong line that shows a change is kept, one is taken back; a refused one.
            _record("r0_c", repaired=False, left=line, wrong_lines=[7], branches=[
                fit("wrong", [FINISH], shift=1.2, drop=6.0, kept=True, solved=True, within=True)]),
            _record("r0_d", repaired=False, left=line, wrong_lines=[7], branches=[
                fit("wrong", [UNDO, FINISH], shift=1.2, drop=6.0, kept=False, solved=False, within=True)]),
            _record("r0_e", repaired=False, left=line, wrong_lines=[7], fitted=[7], place={"7": 1}, branches=[
                {"tool": "correct_parameters", "arguments": "own_decoding", "call": {"tool": "correct_parameters", "arguments": {"line": 7}},
                 "status": "ran", "executed": False, "noop": False, "stopped_early": True, "stored": {"solved": False}, "continuation": []}]),
            # Repaired finishes: a look changes nothing; a fit of a healthy line is taken back in one and kept in the other.
            _record("r0_f", repaired=True, branches=[
                _branch("inspect", {"view": "breakers"}, [FINISH], forced={"view": "breakers", "table": healthy}, solved=True),
                fit("healthy", [UNDO, FINISH], shift=0.02, drop=0.1, kept=False, solved=True, within=True, line_number=3)]),
            _record("r0_g", repaired=True, branches=[
                _branch("inspect", {"view": "estimate", "version": 0}, [FINISH], forced={"view": "estimate"}, solved=True),
                fit("healthy", [FINISH], shift=0.5, drop=0.3, kept=True, solved=False, within=False, line_number=3)]),
            # The same stop with the test failing is read apart; an episode that ran out of actions is no stop.
            _record("r0_h", repaired=False, passes=False, left=line, wrong_lines=[7]),
        ]
        records[-1]["branches"] = [fit("wrong", [FINISH], shift=1.0, drop=9.0, kept=True, solved=True, within=True)]
        spent = _record("r0_i", repaired=False, left=line)
        spent["stop"]["own_call"] = {"tool": "correct_parameters", "arguments": {"line": 2}}
        members = [{**record, "stores": [record["store"]]} for record in records + [spent]]
        cell = fork_stops.tables(members, shift_level=0.3, drop_level=2.0)
        self.assertEqual((cell["records"], cell["stops (the own episode ends with finish)"], cell["stops with stored branches"]), (9, 8, 8))
        by_stop = cell["by_stop"]
        self.assertEqual(sorted(by_stop), ["the test fails; a line left", "the test passes; a breaker left", "the test passes; a line left",
                                           "the test passes; repaired"])
        look = by_stop["the test passes; a breaker left"]["look"]
        self.assertEqual((look["stops"], look["looks"], look["branch ends repaired"], look["branch ends with no error left"]), (2, 2, 1, 1))
        self.assertEqual(look["by what the look showed"], {"a wrong breaker first": {
            "looks": 2, "branch ends repaired": 1, "branch ends with no error left": 1, "branch ends with a healthy object damaged": 0,
            "branch declares resolved": 2, "calls after the look": 3, "the next call corrects the breaker first in the table": 1,
            "a later call corrects a wrong breaker": 1, "the continuation undoes": 0, "an undo takes back damage": 0,
            "an undo takes back a right correction and no damage": 0,
            "largest score over 5": 2, "next call": {"breaker: wrong": 1, "finish resolved": 1}}})
        self.assertEqual(by_stop["the test passes; a breaker left"]["a wrong breaker would be first in the table"], 2)
        fits = by_stop["the test passes; a line left"]["fit"]
        self.assertEqual((fits["fits"], fits["refused"], fits["accepted"], fits["refused fits of a wrong line"]), (3, 1, 2, 1))
        self.assertEqual((fits["refused, of a line the own episode had fitted"], fits["accepted, of a line the own episode had fitted"],
                          fits["of the line with the largest multiplier"]), (1, 0, 1))
        wrong = fits["wrong line"]
        self.assertEqual((wrong["kept"], wrong["taken back"], wrong["branch ends repaired"]), (1, 1, 1))
        self.assertEqual(wrong["shows a change"], {"fits": 2, "kept": 1, "taken back": 1, "kept and outside tolerance": 0,
                                                   "branch ends repaired": 1})
        self.assertEqual(wrong["next call"], {"finish resolved": 1, "undo": 1})
        repaired = by_stop["the test passes; repaired"]
        self.assertEqual((repaired["look"]["looks"], repaired["look"]["branch ends repaired"]), (2, 2))
        self.assertEqual({name: part["next call"] for name, part in repaired["look"]["by what the look showed"].items()},
                         {"another table": {"finish resolved": 1}, "no wrong breaker": {"finish resolved": 1}})
        healthy_fits = repaired["fit"]["healthy line"]
        self.assertEqual((healthy_fits["kept"], healthy_fits["taken back"], healthy_fits["branch ends repaired"]), (1, 1, 1))
        # A shift over its level with a fall under its level is no change shown: both are asked for.
        self.assertEqual(healthy_fits["shows no change"]["kept and outside tolerance"], 1)
        self.assertEqual(healthy_fits["shows a change"]["fits"], 0)
        self.assertEqual(by_stop["the test fails; a line left"]["fit"]["wrong line"]["kept"], 1)
        # The unrepaired stops are also read by whether a healthy object stands damaged there; the repaired are not.
        self.assertEqual(sorted(cell["by_stop_and_damage"]), ["the test fails; a line left; nothing damaged",
                                                              "the test passes; a breaker left; nothing damaged",
                                                              "the test passes; a line left; nothing damaged"])

    def test_an_undo_is_read_by_what_it_takes_back(self) -> None:
        opened = {"breaker": "CB_1", "status": "open"}
        table = {"top": "CB_1", "top_score": 9.0, "wrong": {"CB_1": {"place": 1, "score": 9.0, "line": 19}}, "wrong_first": True}
        # The breaker is corrected, the undo takes that correction back and nothing else, and it is corrected again.
        loop = _branch("inspect", {"view": "breakers"}, [
            _step("correct_topology", opened, left=1, damaged=1, breaker_is_the_tables_first=True), _step("undo", {}, left=0, damaged=1),
            _step("correct_topology", opened, left=1, damaged=1), {**FINISH, "left": 0, "damaged": 1}],
            forced={"view": "breakers", "table": table}, solved=False, damaged=1)
        loop["replay"]["left"] = 0
        # The undo reaches back past the fit: one error more is left for the moment, and the damage is gone.
        back = _branch("inspect", {"view": "breakers"}, [
            _step("correct_topology", opened, left=1, damaged=1, breaker_is_the_tables_first=True), _step("undo", {"version": 1}, left=0, damaged=1),
            _step("correct_topology", opened, left=1, damaged=0), {**FINISH, "left": 0, "damaged": 0}],
            forced={"view": "breakers", "table": table}, solved=True)
        self.assertEqual((fork_stops.undo_effects(loop["replay"]), fork_stops.undo_effects(back["replay"])), ([(1, 0)], [(1, -1)]))
        self.assertEqual(fork_stops.undo_effects({"steps": [_step("undo", {}, status="error", left=1, damaged=1)], "left": 1, "damaged": 1}), [])
        breaker = [{"kind": "breaker", "object": "CB_1", "standing": "never corrected"}]
        damage = [{"kind": "line", "line": 19}]
        members = [{**_record(case, repaired=False, left=breaker, damage=damage, fitted=[19], wrong_first=True, branches=[branch]),
                    "stores": ["run__iteration_000"]} for case, branch in (("r0_a", loop), ("r0_b", back))]
        for record in members:
            record["stop"]["look"]["wrong"] = table["wrong"]
        stop = fork_stops.tables(members, 0.3, 2.0)["by_stop_and_damage"]["the test passes; a breaker left; a healthy object damaged"]
        self.assertEqual(stop["the line of a wrong breaker stands fitted outside tolerance"], 2)
        shown = stop["look"]["by what the look showed"]["a wrong breaker first"]
        self.assertEqual({key: shown[key] for key in ("looks", "the next call corrects the breaker first in the table", "the continuation undoes",
                                                      "an undo takes back damage", "an undo takes back a right correction and no damage",
                                                      "branch ends repaired", "branch ends with no error left")},
                         {"looks": 2, "the next call corrects the breaker first in the table": 2, "the continuation undoes": 2,
                          "an undo takes back damage": 1, "an undo takes back a right correction and no damage": 1,
                          "branch ends repaired": 1, "branch ends with no error left": 2})

    def test_the_runs_own_targets_at_the_stop_are_counted(self) -> None:
        records = [_record("r0_a", repaired=False), _record("r0_b", repaired=False), _record("r0_c", repaired=False),
                   _record("r0_d", repaired=False)]
        records[0]["better_at_the_stop"] = [{"tool": "inspect", "solved": True}, {"tool": "inspect", "solved": True}]  # at two equal states
        records[1]["better_at_the_stop"] = [{"tool": "finish", "solved": False}]
        records[2]["better_earlier"] = 2
        self.assertEqual(fork_stops.target_cell(records), {"stops with a target at the stop": 2, "target: inspect": 1,
                                                           "target: finish, not repaired": 1,
                                                           "stops with a target at an earlier state only": 1, "stops with no target": 1})

    def test_a_case_is_within_reach_at_the_stop_at_an_earlier_state_or_at_none(self) -> None:
        def record(repairing: list[tuple[int, str]]) -> dict:
            calls = [{"tool": "inspect", "arguments": {"view": "breakers"}}, {"tool": "correct_topology", "arguments": {}},
                     {"tool": "correct_parameters", "arguments": {"line": 15}}, {"tool": "finish", "arguments": {"outcome": "resolved"}}]
            steps = [{"status": "ok", "off_path": None}, {"status": "ok", "off_path": None},
                     {"status": "ok", "off_path": "corrects a healthy object"}, {"status": "ok", "off_path": "finishes with an error left"}]
            return {"own": {"calls": calls, "steps": steps},
                    "repairing": [{"state": state, "tool": tool, "arguments": "own_decoding"} for state, tool in repairing]}

        cell = fork_stops.reach_cell([
            record([(3, "inspect"), (3, "undo"), (1, "inspect")]),  # a branch of the stop repairs: the earlier one is not counted
            record([(2, "inspect"), (2, "correct_topology"), (0, "finish")]),  # one state earlier, in place of the fit of a healthy line
            record([(1, "correct_parameters")]),  # two states earlier, in place of a call on the truth's path
            record([])])
        self.assertEqual(cell, {
            "a branch of the stop ends repaired": 1, "at the stop: inspect": 1, "at the stop: undo": 1,
            "only a branch of an earlier state ends repaired": 2, "earlier: 1 before the stop": 1, "earlier: 2 before the stop": 1,
            "earlier: inspect": 1, "earlier: correct_topology": 1, "earlier: correct_parameters": 1,
            "earlier: in place of correct_parameters, off the truth's path": 1, "earlier: in place of correct_topology": 1,
            "no branch ends repaired": 1})

    def test_a_forced_step_is_read_against_what_the_stop_leaves_and_damages(self) -> None:
        breaker = [{"kind": "breaker", "object": "CB_1", "standing": "never corrected"}]
        damage = [{"kind": "line", "line": 19}]
        back = _branch("undo", {"version": 1}, [_step("correct_topology", {"breaker": "CB_1", "status": "open"}), FINISH],
                       forced={"to_version": 1, "left": 1, "damaged": 0, "repaired": False}, solved=True)
        # The breaker is corrected over the fit that hid it: no error is left, and the fitted line stays outside tolerance.
        over = _branch("correct_topology", {"breaker": "CB_1", "status": "open"}, [FINISH], in_effect=True, damaged=1, solved=False,
                       forced={"left": 0, "damaged": 1, "repaired": False})
        over["replay"]["left"] = 0
        members = [{**_record("r0_a", repaired=False, left=breaker, damage=damage, fitted=[19], branches=[back, over]),
                    "stores": ["run__iteration_000"]}]
        cell = fork_stops.tables(members, 0.3, 2.0)
        self.assertEqual(list(cell["by_stop_and_damage"]), ["the test passes; a breaker left; a healthy object damaged"])
        stop = cell["by_stop"]["the test passes; a breaker left"]
        self.assertEqual(stop["a healthy object damaged at the stop"], 1)
        self.assertEqual({key: stop["undo"][key] for key in ("carried out", "the step takes back damage", "the step repairs an error",
                                                             "branch ends repaired")}, {"carried out": 1, "the step takes back damage": 1,
                                                                                        "the step repairs an error": 0, "branch ends repaired": 1})
        self.assertEqual(stop["undo"]["next call"], {"breaker: wrong": 1})
        ends = ("the step repairs an error", "branch ends repaired", "branch ends with no error left", "branch ends with a healthy object damaged")
        self.assertEqual({key: stop["topology"][key] for key in ends},
                         {"the step repairs an error": 1, "branch ends repaired": 0, "branch ends with no error left": 1,
                          "branch ends with a healthy object damaged": 1})

    def test_only_the_named_stores_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for name in ("run__iteration_000", "run_smoke__iteration_000", "empty"):
                (Path(folder) / name / "cases").mkdir(parents=True)
            for name in ("run__iteration_000", "run_smoke__iteration_000"):
                (Path(folder) / name / "cases" / "r0_a.json").write_text("{}", encoding="utf-8")
            self.assertEqual([name for name, _files in fork_stops.fork_stores(Path(folder))], ["run__iteration_000", "run_smoke__iteration_000"])
            self.assertEqual([name for name, _files in fork_stops.fork_stores(Path(folder), skip=["smoke"])], ["run__iteration_000"])
            self.assertEqual([name for name, _files in fork_stops.fork_stores(Path(folder), only=["run_smoke__iteration_000"])],
                             ["run_smoke__iteration_000"])


class LookTests(unittest.TestCase):
    @staticmethod
    def _steps(*calls: tuple) -> list[dict]:
        return [{"action": {"tool": tool, "arguments": arguments}, "result": result} for tool, arguments, result in calls]

    def test_a_look_after_the_last_change_is_told_from_a_look_before_it(self) -> None:
        look = ("inspect", {"view": "breakers"}, {"status": "ok", "view": "breakers", "version": 0})
        fit = ("correct_parameters", {"line": 4}, {"status": "ok", "from_version": 0, "to_version": 1})
        done = ("finish", {"outcome": "resolved"}, {"status": "ok", "outcome": "resolved"})
        before = fork_stops.look_counts(self._steps(look, fit, done))
        self.assertEqual(before, {"looks": 1, "a second look": 0, "a change": 1, "a look after the last change": 0,
                                  "a look at the breakers after the last change": 0})
        after = fork_stops.look_counts(self._steps(look, fit, ("inspect", {"view": "breakers"},
                                                               {"status": "ok", "view": "breakers", "version": 1}), done))
        self.assertEqual((after["looks"], after["a second look"], after["a look after the last change"],
                          after["a look at the breakers after the last change"]), (2, 1, 1, 1))

    def test_a_look_at_another_version_or_table_and_a_refused_look_do_not_show_the_current_breakers(self) -> None:
        fit = ("correct_parameters", {"line": 4}, {"status": "ok", "from_version": 0, "to_version": 1})
        old = ("inspect", {"view": "breakers", "version": 0}, {"status": "ok", "view": "breakers", "version": 0})
        lines = ("inspect", {"view": "estimate"}, {"status": "ok", "view": "estimate", "version": 1})
        refused = ("inspect", {"view": "breakers", "version": 7}, {"status": "error", "error": "unknown_object"})
        counts = fork_stops.look_counts(self._steps(fit, old, lines, refused))
        self.assertEqual(counts, {"looks": 2, "a second look": 1, "a change": 1, "a look after the last change": 1,
                                  "a look at the breakers after the last change": 0})
        back = ("undo", {}, {"status": "ok", "from_version": 1, "to_version": 0})
        counts = fork_stops.look_counts(self._steps(fit, back, old))
        self.assertEqual(counts["a look at the breakers after the last change"], 1)

    def test_the_stored_evaluations_are_counted_one_by_one(self) -> None:
        look = ("inspect", {"view": "breakers"}, {"status": "ok", "view": "breakers", "version": 0})
        with tempfile.TemporaryDirectory() as folder:
            for name, count in (("run__iteration_000", 2), ("run_smoke__iteration_000", 1)):
                (Path(folder) / name / "episodes").mkdir(parents=True)
                for index in range(count):
                    episode = json.dumps({"steps": self._steps(look, look)})
                    (Path(folder) / name / "episodes" / f"r0_{index}.json").write_text(episode, encoding="utf-8")
            (Path(folder) / "no_episodes").mkdir()
            output = Path(folder) / "looks.json"
            self.assertEqual(fork_stops.main(["looks", "--episodes", folder, "--output", str(output), "--skip", "smoke"]), 0)
            stored = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(stored["evaluations"], {"run__iteration_000": {"a change": 0, "a look after the last change": 0,
                                                                        "a look at the breakers after the last change": 0,
                                                                        "a second look": 2, "episodes": 2, "looks": 4}})


if __name__ == "__main__":
    unittest.main()
