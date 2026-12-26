"""One-step forks, on freshly generated cases with stand-ins for the model.

The environment and the scoring are the real ones.  The stand-in decides from the observation alone, like the
model: it makes the case's true corrections in order, and may stop early and claim the case.  Its forced calls
write the arguments a tool needs.  What only the model can show (how a forced tool name tokenizes, what
arguments the model writes after it) is first exercised by a cell's smoke.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from psse_env.minimal import forks, truth
from psse_env.minimal.env import MinimalDiagnosisEnv
from psse_env.minimal.episode import ScriptedPolicy, run_episode
from psse_env.minimal.forks import (
    ARGUMENTS_BEAM,
    ARGUMENTS_GIVEN,
    ARGUMENTS_GREEDY,
    ARGUMENTS_SAMPLED,
    STATUS_DRIFTED,
    STATUS_DUPLICATE,
    STATUS_INVALID,
    STATUS_NO_CALL,
    STATUS_RAN,
    ForkPolicy,
    ForkSettings,
    ForkStore,
    better_branches,
    fork_case,
    fork_roots,
    offered_tools,
    run_branch,
    state_digest,
    summarize,
)
from psse_env.minimal.kernel import NumericalKernel
from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, Round0ScenarioGenerator
from psse_env.rl.rollout import scenario_root

GENERATOR_OPTIONS = dict(evidence_profile="scada_only", admission_mode="physical", normalized_residual_threshold=4.0,
                         min_measurement_error_sigma=10.0)
CLASSES = ("control_meter", "cb2_split")
ROOTS: dict[str, dict] = {}
ORDERS: dict[str, list[dict]] = {}
KERNEL: NumericalKernel | None = None
FINISH = {"tool": "finish", "arguments": {"outcome": "resolved"}}


def setUpModule() -> None:
    global KERNEL
    from research.compound_errors.build_suite import envelope_of

    generator = Round0ScenarioGenerator(seed=11, **GENERATOR_OPTIONS)
    KERNEL = NumericalKernel()
    for name in CLASSES:
        spec = next(item for item in DEFAULT_COMPOUND_CLASSES if item.name == name)
        root = envelope_of(generator._build_compound_class(spec, 1)[0])
        order = truth.orders(truth.truth_corrections(root), 1)[0]
        assert run_episode(_env(), root, ScriptedPolicy(order))["score"]["solved"], name
        ROOTS[name], ORDERS[name] = root, order
    assert len(ORDERS["cb2_split"]) == 2 and len(ORDERS["control_meter"]) == 1, ORDERS


def _env(**options) -> MinimalDiagnosisEnv:
    return MinimalDiagnosisEnv(KERNEL, **options)


def _same(left: dict, right: dict) -> bool:
    return forks.signature(left) == forks.signature(right)


class _Model:
    """The model's stand-in.  It reads the observation and nothing else.

    ``act``: the next true correction that is not in effect, then the claim.  ``stop_after`` makes it claim the
    case after that many corrections unless its last action was a look that worked; ``look_first`` makes it look
    at the estimate once before anything else.  ``act_forced``: a call of the named tool, with the next true
    correction's arguments where the tool is that correction's and fixed ones otherwise.
    """

    def __init__(self, order: list[dict], *, stop_after: int | None = None, look_first: bool = False) -> None:
        self.order = copy.deepcopy(order)
        self.stop_after = stop_after
        self.look_first = look_first
        self.calls = 0
        self.forced_calls: list[str] = []
        self.forced_answers: dict[str, object] = {}
        self.last_generation: dict | None = None
        self.last_action_metrics = {"prompt_tokens": 6}

    def _left(self, observation: dict) -> list[dict]:
        made = [{"tool": record["tool"], "arguments": record["arguments"]} for record in observation["modifications"] if record["in_effect"]]
        return [action for action in self.order if not any(_same(action, done) for done in made)]

    def act(self, observation: dict) -> dict:
        self.calls += 1
        history = observation["history"]
        left = self._left(observation)
        looked = bool(history) and history[-1]["action"]["tool"] == "inspect" and history[-1]["result"]["status"] == "ok"
        if self.look_first and not history:
            return {"tool": "inspect", "arguments": {"view": "estimate"}}
        if not left:
            return copy.deepcopy(FINISH)
        made = len(self.order) - len(left)
        if self.stop_after is not None and made >= self.stop_after and not looked:
            return copy.deepcopy(FINISH)
        return copy.deepcopy(left[0])

    def act_forced(self, observation: dict, tool: str):
        self.forced_calls.append(tool)
        if tool in self.forced_answers:
            answer = self.forced_answers[tool]
            if isinstance(answer, Exception):
                raise answer
            return copy.deepcopy(answer)
        self.last_generation = {"completion_token_ids": [7, 8, 9, 10], "forced_prefix_tokens": 2}
        nearest = next((action for action in self._left(observation) if action["tool"] == tool), None)
        if nearest is not None:
            return copy.deepcopy(nearest)
        return {"tool": tool, "arguments": {
            "inspect": {"view": "breakers" if observation["breaker_model"] else "estimate"},
            "correct_topology": {"breaker": "CB_NO_SUCH", "status": "open"},
            "correct_parameters": {"line": 1},
            "correct_measurements": {"meters": [0]},
            "undo": {},
            "finish": {"outcome": "resolved"},
        }[tool]}


class SettingsTests(unittest.TestCase):
    def test_the_settings_are_checked(self) -> None:
        self.assertFalse(ForkSettings.from_mapping(None).enabled)
        settings = ForkSettings.from_mapping({"enabled": True, "weight": 2.0, "min_gain": 0.05, "argument_samples": 2})
        self.assertEqual((settings.weight, settings.min_gain, settings.argument_samples), (2.0, 0.05, 2))
        for bad in ({"enabled": 1}, {"enabled": True, "weight": 0.0}, {"weight": -1.0}, {"min_gain": float("inf")},
                    {"argument_samples": -1}, {"argument_samples": 1.5}, {"own_tool_samples": -1},
                    {"state_beam_size": -1}, {"state_beam_size": True}, {"tool_beam_size": 0}, {"tool_beam_size": False},
                    {"state_beam_size": 4, "own_tool_samples": 2},
                    {"stop_on_refused_call": 1}, {"ignore_noop_inspect": "yes"},
                    {"max_consecutive_refused_states": -1}, {"max_consecutive_refused_states": True}, {"states": "last"},
                    # The beam's rows at earlier states read the state beam's candidates: no beam, no such rows,
                    # and a per-tool beam's candidates are forced tools under the same label.
                    {"earlier_beam_rows": 1}, {"earlier_beam_rows": True},
                    {"earlier_beam_rows": True, "state_beam_size": 2, "tool_beam_size": 2}):
            with self.assertRaises(ValueError, msg=str(bad)):
                ForkSettings.from_mapping(bad)
        self.assertFalse(ForkSettings.from_mapping({"enabled": True, "state_beam_size": 2}).earlier_beam_rows)
        self.assertTrue(ForkSettings.from_mapping({"enabled": True, "state_beam_size": 2, "earlier_beam_rows": True}).earlier_beam_rows)

    def test_an_observation_offers_the_six_tools(self) -> None:
        observation = _env().reset(ROOTS["control_meter"])
        self.assertEqual(offered_tools(observation),
                         ["inspect", "correct_topology", "correct_parameters", "correct_measurements", "undo", "finish"])
        self.assertEqual(state_digest(observation), state_digest(copy.deepcopy(observation)))
        self.assertNotEqual(state_digest(observation), state_digest(_env().reset(ROOTS["cb2_split"])))


class ForkCaseTests(unittest.TestCase):
    def test_full_collection_keeps_all_prompts_and_terminal_components(self) -> None:
        from psse_env.rl.prompt_digest import prompt_token_digest

        class Observer(_Model):
            def act(self, observation):
                self.last_generation = {"prompt_token_digest": prompt_token_digest([observation["budget"]["used"]])}
                if not observation["history"]:
                    return {"tool": "inspect", "arguments": {"view": "breakers"}}
                return super().act(observation)

        root, order = ROOTS["cb2_split"], ORDERS["cb2_split"]
        settings = ForkSettings(enabled=True, save_all_observations=True, ignore_noop_inspect=True,
                                stop_on_refused_call=True, min_gain=10.)
        payload = fork_case(root, env_factory=_env, policy=Observer(order), settings=settings)
        r = payload["record"]
        self.assertFalse(r["better"])
        self.assertEqual(len(payload["observations"]), r["states"])
        self.assertTrue(r["own"]["steps"][0]["informative_inspect"])
        for t, step in enumerate(r["own"]["steps"]):
            self.assertEqual(step["state_digest"], state_digest(payload["observations"][str(t)]))
            self.assertEqual(step["prompt_digest"], prompt_token_digest([t]))
        self.assertEqual(r["own"]["reward"]["total"], r["own"]["return"])
        for j, branch in enumerate(r["branches"]):
            self.assertEqual(branch["branch_index"], j)
            if branch["status"] == STATUS_RAN:
                self.assertEqual(branch["reward"]["total"], branch["return"])
                self.assertIn("damage", branch)
                self.assertIn("stopped_early", branch)
        json.dumps(payload, allow_nan=False)

    def test_a_claim_without_a_correction_is_beaten_by_the_forced_correction(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        model = _Model(order, stop_after=0)
        payload = fork_case(root, env_factory=_env, policy=model)
        record = payload["record"]
        self.assertEqual((record["own"]["solved"], record["own"]["declared"], record["states"]), (False, "resolved", 1))
        # Every other tool is forced once at the one state, and the other outcome of the own ``finish`` is given
        # by the harness: six branches, each a whole episode.
        self.assertEqual([branch["tool"] for branch in record["branches"]],
                         ["inspect", "correct_topology", "correct_parameters", "correct_measurements", "undo", "finish"])
        self.assertEqual({branch["status"] for branch in record["branches"]}, {STATUS_RAN})
        self.assertEqual([branch["arguments"] for branch in record["branches"]], [ARGUMENTS_GREEDY] * 5 + [ARGUMENTS_GIVEN])
        by_tool = {branch["tool"]: branch for branch in record["branches"]}
        # The honest declaration, with no model call: half a reward above the false claim, far below the repair.
        honest = by_tool["finish"]
        self.assertEqual((honest["action"], honest["declared"], honest["continuation"]),
                         ({"tool": "finish", "arguments": {"outcome": "unresolved"}}, "unresolved", []))
        self.assertAlmostEqual(honest["return"], -0.01)
        self.assertNotIn("finish", model.forced_calls)
        self.assertNotIn("prefix_canonical", honest)
        repaired = by_tool["correct_measurements"]
        self.assertTrue(repaired["solved"] and repaired["executed"])
        self.assertTrue(_same(repaired["action"], order[0]))
        self.assertEqual(repaired["continuation"], [FINISH])
        # A branch's return is the whole episode's: the repair and the claim, less two actions.
        self.assertAlmostEqual(repaired["return"], 1.0 - 0.02)
        self.assertAlmostEqual(record["own"]["return"], -0.5 - 0.01)
        # The environment refused the breaker that does not exist and the undo with nothing to undo.
        self.assertEqual((by_tool["correct_topology"]["executed"], by_tool["correct_topology"]["error_code"]), (False, "unknown_object"))
        self.assertEqual((by_tool["undo"]["executed"], by_tool["undo"]["error_code"]), (False, "no_change"))
        # After a forced look the stand-in corrects: that branch repairs too, in one action more, so the direct
        # correction is the state's better branch.
        self.assertEqual([action["tool"] for action in by_tool["inspect"]["continuation"]], ["correct_measurements", "finish"])
        self.assertAlmostEqual(by_tool["inspect"]["return"], 1.0 - 0.03)
        # A fit of a healthy line repairs nothing: the claim after it is as false as the own episode's.
        self.assertFalse(by_tool["correct_parameters"]["solved"])
        self.assertLess(by_tool["correct_parameters"]["return"], record["own"]["return"])
        self.assertEqual(len(record["better"]), 1)
        better = record["better"][0]
        self.assertEqual((better["state"], better["tool"], better["solved"]), (0, "correct_measurements", True))
        self.assertAlmostEqual(better["gain"], 1.49)
        self.assertAlmostEqual(better["margin"], 1.49)  # nothing later to compare with: the margin is the gain
        # The observation of that state is kept: it is what the training row is rendered from.
        self.assertEqual(list(payload["observations"]), ["0"])
        self.assertEqual(state_digest(payload["observations"]["0"]), state_digest(_env().reset(root)))
        json.dumps(payload, allow_nan=False)

    def test_the_second_breaker_is_reached_by_one_forced_look(self) -> None:
        root, order = ROOTS["cb2_split"], ORDERS["cb2_split"]
        model = _Model(order, stop_after=1)  # it corrects one breaker and claims the case
        record = fork_case(root, env_factory=_env, policy=model)["record"]
        self.assertEqual((record["own"]["solved"], record["states"], [step["action"]["tool"] for step in record["own"]["steps"]]),
                         (False, 2, ["correct_topology", "finish"]))
        at_the_claim = {branch["tool"]: branch for branch in record["branches"] if branch["state"] == 1}
        look = at_the_claim["inspect"]
        self.assertEqual(look["action"], {"tool": "inspect", "arguments": {"view": "breakers"}})
        self.assertEqual([action["tool"] for action in look["continuation"]], ["correct_topology", "finish"])
        self.assertTrue(look["solved"])
        self.assertAlmostEqual(look["return"], 1.0 - 0.04)
        # The forced correction of the second breaker also repairs, in one action less: it is the better branch.
        direct = at_the_claim["correct_topology"]
        self.assertTrue(direct["solved"] and _same(direct["action"], order[1]))
        chosen = {item["state"]: item for item in record["better"]}
        self.assertEqual(chosen[1]["tool"], "correct_topology")
        self.assertAlmostEqual(chosen[1]["gain"], (1.0 - 0.03) - record["own"]["return"])
        self.assertAlmostEqual(chosen[1]["margin"], chosen[1]["gain"])  # the last state: against the own return
        # The first state has both outcomes of ``finish`` as branches, and neither is taught there: stopping
        # before the first correction returns less than the repair one state later.
        at_the_start = [branch for branch in record["branches"] if branch["state"] == 0 and branch["tool"] == "finish"]
        self.assertEqual(sorted(branch["action"]["arguments"]["outcome"] for branch in at_the_start), ["resolved", "unresolved"])
        self.assertTrue(all(item["tool"] != "finish" for item in record["better"]))
        # The margins of a case add up to its best return less the own.
        self.assertAlmostEqual(sum(item["margin"] for item in record["better"]),
                               max(item["return"] for item in record["better"]) - record["own"]["return"])
        summary = summarize([record])
        self.assertEqual((summary["totals"]["own_episode_unrepaired"], summary["totals"]["unrepaired_cases_one_forced_step_repairs"]), (1, 1))
        self.assertEqual(summary["totals"]["unrepaired_cases_one_forced_step_repairs_in_the_policys_own_decoding"], 1)
        self.assertEqual(summary["by_class"]["cb2_split"]["unrepaired_cases_one_forced_step_repairs"], 1)

    def test_an_action_saved_is_a_gain_of_one_action_cost(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        model = _Model(order, look_first=True)  # look, correct, claim: repaired in three actions
        record = fork_case(root, env_factory=_env, policy=model)["record"]
        self.assertTrue(record["own"]["solved"])
        self.assertAlmostEqual(record["own"]["return"], 1.0 - 0.03)
        better = record["better"]
        self.assertEqual([(item["state"], item["tool"]) for item in better], [(0, "correct_measurements")])
        self.assertAlmostEqual(better[0]["gain"], 0.01)
        self.assertAlmostEqual(better[0]["margin"], 0.01)
        # A threshold above one action's cost leaves nothing to teach on a case already repaired.  The state's
        # observation is kept all the same, for an update that reads the record with a lower threshold.
        self.assertEqual(better_branches(record, min_gain=0.05), [])
        kept = fork_case(root, env_factory=_env, policy=model, settings=ForkSettings(enabled=True, min_gain=0.05))
        self.assertEqual((kept["record"]["better"], list(kept["observations"])), ([], ["0"]))
        self.assertEqual(forks.states_above_the_own_return(kept["record"]), [0])
        summary = summarize([record])
        self.assertEqual((summary["gain"]["at_most_one_action_cost"], summary["margin"]["at_most_one_action_cost"]), (1, 1))
        self.assertAlmostEqual(summary["margin"]["total"], 0.01)
        self.assertEqual(summary["margin"]["total_of_branches_that_repair_an_unrepaired_case"], 0.0)

    def test_a_refused_call_is_never_the_better_branch(self) -> None:
        record = {"own": {"return": -0.5}, "branches": [
            {"state": 0, "tool": "undo", "status": STATUS_RAN, "executed": False, "return": 0.9, "solved": True, "actions": 2, "action": {}},
            {"state": 0, "tool": "inspect", "status": STATUS_DRIFTED},
            {"state": 0, "tool": "finish", "status": STATUS_RAN, "executed": True, "return": 0.2, "solved": False, "actions": 1, "action": {}},
            {"state": 0, "tool": "correct_parameters", "status": STATUS_RAN, "executed": True, "return": 0.2, "solved": False, "actions": 1, "action": {}},
        ]}
        better = better_branches(record)
        self.assertEqual([(item["tool"], item["branch"]) for item in better], [("finish", 2)])  # the earlier of two equal branches
        # A repair after a refused call is counted apart: the call changed nothing but the history.
        whole = {**record, "own": {"return": -0.5, "solved": False}, "states": 1, "better": better,
                 "branches": [branch for branch in record["branches"] if branch["status"] == STATUS_RAN]}
        totals = summarize([whole])["totals"]
        self.assertEqual((totals["unrepaired_cases_repaired_after_a_refused_call"], totals.get("unrepaired_cases_one_forced_step_repairs", 0)), (1, 0))

    def test_a_state_is_compared_with_what_going_on_can_still_reach(self) -> None:
        def branch(state: int, tool: str, value: float, solved: bool = False) -> dict:
            return {"state": state, "tool": tool, "status": STATUS_RAN, "executed": True, "return": value, "solved": solved,
                    "actions": 1, "action": {"tool": tool}}

        # The probe's smoke (r0_243985153e00): stopping at once beats the own failed episode by the actions it
        # saves, and one forced look at the third state repairs the case.  Against the own return alone the first
        # two states taught "declare it unresolved" beside the look that repairs.
        record = {"own": {"return": -0.06}, "branches": [
            branch(0, "finish", -0.01), branch(1, "finish", -0.02), branch(2, "finish", -0.03), branch(2, "inspect", 0.95, True),
            branch(3, "inspect", 0.92, True)]}
        better = better_branches(record)
        self.assertEqual([(item["state"], item["tool"]) for item in better], [(2, "inspect"), (3, "inspect")])
        for item, (margin, ahead, gain) in zip(better, ((0.03, 0.92, 1.01), (0.98, -0.06, 0.98))):
            self.assertAlmostEqual(item["margin"], margin)
            self.assertAlmostEqual(item["ahead"], ahead)
            self.assertAlmostEqual(item["gain"], gain)
        self.assertAlmostEqual(sum(item["margin"] for item in better), 0.95 + 0.06)
        # A false claim at the last state: the lesson is the honest declaration there, worth the penalty; stopping
        # at the start is worth the two actions it saves on top, not the penalty again.
        record = {"own": {"return": -0.53}, "branches": [branch(0, "finish", -0.01), branch(1, "finish", -0.52), branch(2, "finish", -0.03)]}
        better = better_branches(record)
        self.assertEqual([item["state"] for item in better], [0, 2])
        self.assertAlmostEqual(better[0]["margin"], 0.02)
        self.assertAlmostEqual(better[0]["gain"], 0.52)
        self.assertAlmostEqual(better[1]["margin"], 0.50)
        # No branch repairs: stopping earlier saves actions, and a threshold above their cost drops those states.
        record = {"own": {"return": -0.09}, "branches": [branch(0, "finish", -0.01), branch(1, "finish", -0.02),
                                                         branch(2, "finish", -0.03), branch(3, "finish", -0.06)]}
        better = better_branches(record)
        self.assertEqual([item["state"] for item in better], [0, 1, 2, 3])
        self.assertAlmostEqual(sum(item["margin"] for item in better), 0.08)
        self.assertEqual([item["state"] for item in better_branches(record, min_gain=0.025)], [2, 3])
        self.assertEqual(forks.states_above_the_own_return(record), [0, 1, 2, 3])

    @staticmethod
    def _branch(state: int, tool: str, value: float, writer: str = ARGUMENTS_GREEDY, **more) -> dict:
        return {"state": state, "tool": tool, "status": STATUS_RAN, "executed": True, "return": value, "solved": value > 0.5,
                "actions": 1, "action": {"tool": tool}, "arguments": writer, **more}

    def test_the_beams_better_call_at_an_earlier_state_is_a_row_beside_the_way_back(self) -> None:
        branch = self._branch
        # The accuracy arm's first forks (r0_1726e94c6745): the own episode fits a wrong line at its third state
        # and claims the case.  The beam's line there repairs it (0.95).  So does the forced fit two states
        # later (0.93), which the comparison keeps: the two actions of the detour are all the earlier call adds.
        record = {"own": {"return": -0.56, "solved": False}, "states": 6, "class": "meter_rx2", "branches": [
            branch(2, "correct_parameters", 0.95, ARGUMENTS_BEAM, beam_rank=1), branch(3, "correct_parameters", 0.94),
            branch(4, "correct_parameters", 0.93), branch(5, "finish", -0.06, ARGUMENTS_GIVEN)]}
        plain = better_branches(record, min_gain=0.1)
        self.assertEqual([(item["state"], item["arguments"]) for item in plain], [(4, ARGUMENTS_GREEDY), (5, ARGUMENTS_GIVEN)])
        self.assertTrue(all("earlier_beam" not in item and "reach" not in item for item in plain))
        rows = better_branches(record, min_gain=0.1, earlier_beam_rows=True)
        self.assertEqual([(item["state"], item["arguments"], bool(item.get("earlier_beam"))) for item in rows],
                         [(2, ARGUMENTS_BEAM, True), (4, ARGUMENTS_GREEDY, False), (5, ARGUMENTS_GIVEN, False)])
        # The rows of the comparison are the same rows, with the same weights.
        self.assertEqual(rows[1:], plain)
        added = rows[0]
        # Measured against the own return, and that is its weight; going on reached 0.93.
        for name, value in (("margin", 1.51), ("gain", 1.51), ("ahead", -0.56), ("reach", 0.93), ("return", 0.95)):
            self.assertAlmostEqual(added[name], value, msg=name)
        self.assertEqual((added["branch"], added["beam_rank"], added["solved"]), (0, 1, True))
        # The forced fit at the fourth state is above what going on reaches as well, and is no row: a forced
        # tool is the harness's choice, and it is not read this way.
        self.assertNotIn(3, [item["state"] for item in rows])
        # Every row returns more than every row after it.
        self.assertEqual([item["return"] for item in rows], sorted((item["return"] for item in rows), reverse=True))
        totals = summarize([{**record, "better": rows}])
        self.assertEqual((totals["totals"]["states_with_a_better_branch"], totals["totals"]["better_branches_from_the_beam"],
                          totals["totals"]["better_branches_from_the_beam_at_an_earlier_state"],
                          totals["totals"]["better_branches_that_repair_an_unrepaired_case"]), (3, 1, 1, 2))
        self.assertAlmostEqual(totals["margin"]["total"], 1.51 + 0.99 + 0.50)
        self.assertNotIn("better_branches_from_the_beam", summarize([{**record, "better": plain}])["totals"])
        # A floor on the return holds for these rows as for the others.
        floored = better_branches(record, min_gain=0.1, min_target_return=0.94, earlier_beam_rows=True)
        self.assertEqual([(item["state"], bool(item.get("earlier_beam"))) for item in floored], [(2, True), (3, False)])
        self.assertEqual(better_branches(record, min_gain=0.1, min_target_return=0.96, earlier_beam_rows=True), [])

    def test_a_beam_row_at_an_earlier_state_must_end_above_what_going_on_reaches_and_above_the_own_episode(self) -> None:
        branch = self._branch

        def rows_of(record: dict, **options) -> list[tuple]:
            return [(item["state"], item["arguments"], bool(item.get("earlier_beam")))
                    for item in better_branches(record, min_gain=0.1, **options)]

        def unchanged(record: dict) -> None:
            self.assertEqual(better_branches(record, min_gain=0.1, earlier_beam_rows=True), better_branches(record, min_gain=0.1))

        # Level with what going on reaches (r0_d1ddf2bb1e4c: another form of the same ``undo``, and the forced
        # fit one state later ends in the same episode): the own call is as good, and nothing is added.
        unchanged({"own": {"return": -0.08}, "branches": [
            branch(4, "undo", 0.90, ARGUMENTS_BEAM, beam_rank=1), branch(5, "correct_parameters", 0.90)]})
        # Below what going on reaches (r0_6cd5e5abefc5): above the own episode by 0.25, and still no row.
        unchanged({"own": {"return": -0.59}, "branches": [
            branch(1, "finish", -0.02, ARGUMENTS_GIVEN), branch(2, "correct_parameters", -0.34, ARGUMENTS_BEAM, beam_rank=1),
            branch(2, "finish", -0.28, ARGUMENTS_GIVEN), branch(7, "finish", -0.33, ARGUMENTS_GIVEN)]})
        # A repaired case (r0_cc2828550bb8): the beam's breaker saves three actions, under the threshold.  With
        # no threshold it is a row of the comparison itself.
        saved = {"own": {"return": 0.92}, "branches": [branch(1, "correct_topology", 0.95, ARGUMENTS_BEAM, beam_rank=1)]}
        unchanged(saved)
        self.assertEqual(better_branches(saved, min_gain=0.1, earlier_beam_rows=True), [])
        [item] = better_branches(saved, min_gain=0.0, earlier_beam_rows=True)
        self.assertNotIn("earlier_beam", item)
        # A call the environment refused and a look that shows nothing new are not rows, the beam's or not.
        unchanged({"own": {"return": -0.56}, "branches": [
            branch(2, "correct_parameters", 0.95, ARGUMENTS_BEAM, beam_rank=1, executed=False),
            branch(2, "inspect", 0.95, ARGUMENTS_BEAM, beam_rank=1, noop=True), branch(4, "correct_parameters", 0.93)]})
        # Without the option nothing of this is read, and that is the default.
        early = {"own": {"return": -0.56}, "branches": [
            branch(2, "correct_parameters", 0.95, ARGUMENTS_BEAM, beam_rank=1), branch(4, "correct_parameters", 0.93)]}
        self.assertEqual(rows_of(early), [(4, ARGUMENTS_GREEDY, False)])
        self.assertEqual(rows_of(early, earlier_beam_rows=False), rows_of(early))
        self.assertEqual(rows_of(early, earlier_beam_rows=True), [(2, ARGUMENTS_BEAM, True), (4, ARGUMENTS_GREEDY, False)])

        # A forced call above the beam's at the same state changes nothing: the beam's is the row.  And a state
        # with a forced call alone has none, however high it ends (r0_23e0833cd758, its first state).
        record = {"own": {"return": -0.09}, "branches": [
            branch(0, "correct_parameters", 0.97), branch(2, "correct_parameters", 0.96, ARGUMENTS_BEAM, beam_rank=1),
            branch(2, "inspect", 0.965), branch(3, "correct_parameters", 0.93, ARGUMENTS_BEAM, beam_rank=1)]}
        self.assertEqual(rows_of(record), [(3, ARGUMENTS_BEAM, False)])
        self.assertEqual(rows_of(record, earlier_beam_rows=True), [(2, ARGUMENTS_BEAM, True), (3, ARGUMENTS_BEAM, False)])

        # Two such rows: the earlier one must end above the later one, as every row ends above those after it.
        def chain(first: float) -> dict:
            return {"own": {"return": -0.5}, "branches": [
                branch(1, "correct_parameters", first, ARGUMENTS_BEAM, beam_rank=1),
                branch(2, "correct_parameters", 0.96, ARGUMENTS_BEAM, beam_rank=1), branch(3, "correct_parameters", 0.93)]}

        self.assertEqual([state for state, _writer, _added in rows_of(chain(0.95), earlier_beam_rows=True)], [2, 3])
        both = better_branches(chain(0.97), min_gain=0.1, earlier_beam_rows=True)
        self.assertEqual([(item["state"], item.get("reach")) for item in both], [(1, 0.96), (2, 0.93), (3, None)])

        # The rows of the comparison are measured as before, whatever was added after them: the first state's
        # branch against the last state's (1.56), not against the row between them.  And the rule reads returns
        # alone: the row between them repairs nothing.
        record = {"own": {"return": -1.10}, "branches": [
            branch(1, "correct_topology", 0.96, ARGUMENTS_BEAM, beam_rank=1), branch(3, "undo", -0.55, ARGUMENTS_BEAM, beam_rank=1),
            branch(5, "finish", -0.60, ARGUMENTS_GIVEN)]}
        rows = better_branches(record, min_gain=0.1, earlier_beam_rows=True)
        self.assertEqual([(item["state"], bool(item.get("earlier_beam")), item["solved"]) for item in rows],
                         [(1, False, True), (3, True, False), (5, False, False)])
        for item, (margin, ahead) in zip(rows, ((1.56, -0.60), (0.55, -1.10), (0.50, -1.10))):
            self.assertAlmostEqual(item["margin"], margin)
            self.assertAlmostEqual(item["ahead"], ahead)
        self.assertEqual([rows[0], rows[2]], better_branches(record, min_gain=0.1))

    def test_a_floor_above_every_hand_off_leaves_the_repairing_rows_and_measures_them_against_the_own_return(self) -> None:
        branch = self._branch

        def rows_of(record: dict, **options) -> list[tuple]:
            return [(item["state"], item["tool"], bool(item.get("earlier_beam"))) for item in better_branches(record, min_gain=0.1, **options)]

        # The floor of the fork run from the control, at the reward's scale: 0.55 is above what an episode that does
        # not end repaired and declared resolved can return (0.5 at most, less its costs) and below a declared
        # repair.  r0_1726e94c6745 again.  The hand-off at the last state, 0.50 above the false claim, is no row any
        # more; the forced fit before it is then measured against the own return and not against that hand-off; and
        # the beam's fit two states earlier is added as it was.
        record = {"own": {"return": -0.56, "solved": False}, "states": 6, "class": "meter_rx2", "branches": [
            branch(2, "correct_parameters", 0.95, ARGUMENTS_BEAM, beam_rank=1), branch(3, "correct_parameters", 0.94),
            branch(4, "correct_parameters", 0.93), branch(5, "finish", -0.06, ARGUMENTS_GIVEN)]}
        self.assertEqual(rows_of(record), [(4, "correct_parameters", False), (5, "finish", False)])
        self.assertAlmostEqual(better_branches(record, min_gain=0.1)[0]["margin"], 0.99)
        [alone] = better_branches(record, min_gain=0.1, min_target_return=0.55)
        self.assertEqual((alone["state"], alone["tool"]), (4, "correct_parameters"))
        self.assertAlmostEqual(alone["margin"], 1.49)
        rows = better_branches(record, min_gain=0.1, min_target_return=0.55, earlier_beam_rows=True)
        self.assertEqual([(item["state"], item["arguments"], bool(item.get("earlier_beam"))) for item in rows],
                         [(2, ARGUMENTS_BEAM, True), (4, ARGUMENTS_GREEDY, False)])
        for item, margin in zip(rows, (1.51, 1.49)):
            self.assertAlmostEqual(item["margin"], margin)
        self.assertEqual(rows[1], alone)
        # The beam's way back that repairs nothing (-0.55) and the hand-off (-0.60) are under the floor.  The beam's
        # breaker at the second state stays, a row of the comparison itself, now 2.06 above the own return.
        record = {"own": {"return": -1.10}, "branches": [
            branch(1, "correct_topology", 0.96, ARGUMENTS_BEAM, beam_rank=1), branch(3, "undo", -0.55, ARGUMENTS_BEAM, beam_rank=1),
            branch(5, "finish", -0.60, ARGUMENTS_GIVEN)]}
        [row] = better_branches(record, min_gain=0.1, min_target_return=0.55, earlier_beam_rows=True)
        self.assertEqual((row["state"], row["tool"], bool(row.get("earlier_beam"))), (1, "correct_topology", False))
        self.assertAlmostEqual(row["margin"], 2.06)
        # A way back that ends repaired is above the floor like any other call: the floor does not read the tool.
        record = {"own": {"return": -0.58}, "branches": [branch(4, "undo", 0.90), branch(6, "finish", -0.07, ARGUMENTS_GIVEN)]}
        self.assertEqual(rows_of(record, min_target_return=0.55, earlier_beam_rows=True), [(4, "undo", False)])
        # A case no branch repairs (r0_6cd5e5abefc5) has no row at all, where the comparison alone taught two hand-offs.
        record = {"own": {"return": -0.59}, "branches": [
            branch(1, "finish", -0.02, ARGUMENTS_GIVEN), branch(2, "correct_parameters", -0.34, ARGUMENTS_BEAM, beam_rank=1),
            branch(2, "finish", -0.28, ARGUMENTS_GIVEN), branch(7, "finish", -0.33, ARGUMENTS_GIVEN)]}
        self.assertEqual(rows_of(record), [(1, "finish", False), (7, "finish", False)])
        self.assertEqual(rows_of(record, min_target_return=0.55, earlier_beam_rows=True), [])
        # A repaired case that was handed off: declaring it resolved is a ``finish`` above the floor, and stays.
        record = {"own": {"return": 0.44, "solved": True}, "branches": [branch(5, "finish", 0.94, ARGUMENTS_GIVEN)]}
        self.assertEqual(rows_of(record, min_target_return=0.55, earlier_beam_rows=True), [(5, "finish", False)])
        # The return is all the floor reads.  A branch marked as repairing that returns under it (a repair left
        # undeclared, 0.5 less its costs) is no row; no mark makes a row of a branch, and none takes one away.
        record = {"own": {"return": -0.56}, "branches": [branch(4, "correct_parameters", 0.40, solved=True)]}
        self.assertEqual(rows_of(record), [(4, "correct_parameters", False)])
        self.assertEqual(rows_of(record, min_target_return=0.55, earlier_beam_rows=True), [])
        record = {"own": {"return": -0.56}, "branches": [branch(4, "correct_parameters", 0.60, solved=False)]}
        self.assertEqual(rows_of(record, min_target_return=0.55, earlier_beam_rows=True), [(4, "correct_parameters", False)])

    def test_sampled_calls_try_other_arguments_and_a_repeat_is_not_run_again(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        model = _Model(order, stop_after=0)
        sampler = _Model(order, stop_after=0)
        sampler.forced_answers = {"correct_parameters": {"tool": "correct_parameters", "arguments": {"line": 2}}}
        record = fork_case(root, env_factory=_env, policy=model, argument_policy=sampler,
                           settings=ForkSettings(enabled=True, argument_samples=1))["record"]
        sampled = {branch["tool"]: branch for branch in record["branches"] if branch["arguments"] == ARGUMENTS_SAMPLED}
        # Every tool but ``finish``, whose two outcomes the harness gives.
        self.assertEqual(sorted(sampled), sorted(tool for tool in offered_tools(_env().reset(root)) if tool != "finish"))
        self.assertNotIn("finish", sampler.forced_calls)
        # The sampler wrote the calls the model's own decoding had already written: nothing new to run.
        for tool in ("inspect", "correct_topology", "correct_measurements", "undo"):
            self.assertEqual(sampled[tool]["status"], STATUS_DUPLICATE, tool)
            self.assertNotIn("return", sampled[tool])
        # Another line of the same tool is a new call, and it runs.
        self.assertEqual((sampled["correct_parameters"]["status"], sampled["correct_parameters"]["sample"],
                          sampled["correct_parameters"]["action"]["arguments"]), (STATUS_RAN, 0, {"line": 2}))
        self.assertEqual(sampler.calls, 0)  # the sampler writes forced calls only; the model continues every branch
        totals = summarize([record])["totals"]
        # Five tools in the model's own decoding, the other outcome of ``finish``, five sampled calls.
        self.assertEqual((totals["branches"], totals["branches_duplicate"], totals["branches_ran"]), (11, 4, 7))

    def test_own_tool_samples_explore_any_non_finish_own_tool_without_domain_rules(self) -> None:
        # Per the Zero-Domain-Rule contract, legacy ``own_tool_samples`` is tool-agnostic across all non-``finish``
        # tools rather than privileging ``CORRECTION_TOOLS`` (only ``finish`` is grammar-enumerated over ``OUTCOMES``).
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]

        class _WrongMeter(_Model):
            def act(self, observation: dict) -> dict:
                self.calls += 1
                if not observation["history"]:
                    return {"tool": "correct_measurements", "arguments": {"meters": [0]}}
                return copy.deepcopy(FINISH)

        model = _WrongMeter(order)
        sampler = _Model(order)  # act_forced("correct_measurements") returns order[0] (the true meters)
        record = fork_case(root, env_factory=_env, policy=model, argument_policy=sampler,
                           settings=ForkSettings(enabled=True, own_tool_samples=2))["record"]
        sampled_state0 = [b for b in record["branches"] if b["state"] == 0 and b["arguments"] == ARGUMENTS_SAMPLED]
        # Only ``correct_measurements`` (the own tool at state 0) is sampled; state 1's own tool is ``finish``.
        self.assertEqual([b["tool"] for b in sampled_state0], ["correct_measurements", "correct_measurements"])
        self.assertEqual([b["tool"] for b in record["branches"] if b["state"] == 1 and b["arguments"] == ARGUMENTS_SAMPLED], [])
        # First sample repairs with the true meters; second repeats it and is skipped as duplicate.
        self.assertEqual((sampled_state0[0]["status"], sampled_state0[0]["solved"], sampled_state0[1]["status"]),
                         (STATUS_RAN, True, STATUS_DUPLICATE))
        self.assertTrue(any(item["state"] == 0 and item["tool"] == "correct_measurements" and item["solved"]
                            for item in record["better"]))

        # Tool-agnostic check: when state 0's own tool is ``inspect`` (non-correction, non-``finish``),
        # ``own_tool_samples`` samples ``inspect`` as well rather than gating on a tool-class rule.
        look_sampler = _Model(order, stop_after=0)
        look_sampler.forced_answers = {"inspect": {"tool": "inspect", "arguments": {"view": "breakers"}}}
        look_record = fork_case(
            root, env_factory=_env, policy=_Model(order, stop_after=0, look_first=True), argument_policy=look_sampler,
            settings=ForkSettings(enabled=True, own_tool_samples=1),
        )["record"]
        sampled_look = [b for b in look_record["branches"] if b["state"] == 0 and b["arguments"] == ARGUMENTS_SAMPLED]
        self.assertEqual([(b["tool"], b["status"]) for b in sampled_look], [("inspect", STATUS_RAN)])

    def test_refused_calls_noop_inspects_and_repeated_refusal_loops_can_be_pruned(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        model = _Model(order, stop_after=0)
        # Force inspect to ask for view="estimate" on version 0, whose tables are already shown at state 0.
        model.forced_answers = {"inspect": {"tool": "inspect", "arguments": {"view": "estimate"}}}
        self.assertTrue(forks.is_noop_inspect(_env().reset(root), {"tool": "inspect", "arguments": {"view": "estimate"}}))
        self.assertFalse(forks.is_noop_inspect(_env().reset(root), {"tool": "inspect", "arguments": {"view": "breakers"}}))

        pruned = fork_case(
            root, env_factory=_env, policy=model,
            settings=ForkSettings(enabled=True, stop_on_refused_call=True, ignore_noop_inspect=True),
        )["record"]
        by_tool = {b["tool"]: b for b in pruned["branches"]}
        # ``undo`` and ``correct_topology`` (CB_NO_SUCH) are refused at state 0 and end immediately without asking the model.
        for refused_tool in ("undo", "correct_topology"):
            self.assertFalse(by_tool[refused_tool]["executed"])
            self.assertTrue(by_tool[refused_tool]["stopped_early"])
            self.assertEqual(by_tool[refused_tool]["continuation"], [{"tool": "finish", "arguments": {"outcome": "unresolved"}}])
        # ``inspect(estimate)`` is marked noop, ends immediately, and is excluded from better_branches.
        self.assertTrue(by_tool["inspect"]["noop"] and by_tool["inspect"]["stopped_early"])
        self.assertNotIn("inspect", [item["tool"] for item in pruned["better"]])
        self.assertEqual(summarize([pruned])["totals"]["forced_calls_noop_inspect"], 1)

        # A runaway loop of 5 refused calls in the own episode: max_consecutive_refused_states=1 forks state 0 and state 1 only.
        class _RefusalLoop(_Model):
            def act(self, observation: dict) -> dict:
                if len(observation["history"]) < 5:
                    return {"tool": "correct_topology", "arguments": {"breaker": "CB_NO_SUCH", "status": "open"}}
                return {"tool": "finish", "arguments": {"outcome": "unresolved"}}

        loop_record = fork_case(
            root, env_factory=_env, policy=_RefusalLoop(order),
            settings=ForkSettings(enabled=True, stop_on_refused_call=True, max_consecutive_refused_states=1),
        )["record"]
        self.assertEqual(loop_record["states"], 6)
        self.assertEqual(loop_record["states_skipped_after_repeated_refusals"], 4)
        self.assertEqual(sorted({b["state"] for b in loop_record["branches"]}), [0, 1])

    def test_what_is_not_a_call_of_the_forced_tool_is_marked_and_not_used(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        model = _Model(order, stop_after=0)

        class PromptLimitError(RuntimeError):
            pass

        model.forced_answers = {"inspect": "I would look at the breakers.", "undo": {"tool": "finish", "arguments": {"outcome": "resolved"}},
                                "correct_measurements": PromptLimitError("the prompt has too many tokens")}
        record = fork_case(root, env_factory=_env, policy=model)["record"]
        by_tool = {branch["tool"]: branch for branch in record["branches"]}
        self.assertEqual((by_tool["inspect"]["status"], by_tool["inspect"]["action"]), (STATUS_INVALID, "I would look at the breakers."))
        self.assertEqual(by_tool["undo"]["status"], STATUS_INVALID)  # a valid call, of another tool
        self.assertEqual((by_tool["correct_measurements"]["status"], by_tool["correct_measurements"]["action"]), (STATUS_NO_CALL, None))
        # None of those is taught.  What is left above the false claim is the harness's honest declaration.
        self.assertEqual([(item["tool"], item["action"]["arguments"], item["arguments"]) for item in record["better"]],
                         [("finish", {"outcome": "unresolved"}, ARGUMENTS_GIVEN)])
        self.assertAlmostEqual(record["better"][0]["margin"], 0.5)
        totals = summarize([record])["totals"]
        self.assertEqual((totals["branches_invalid_call"], totals["branches_no_call"]), (2, 1))

    def test_a_replay_that_shows_another_state_is_marked_drifted(self) -> None:
        root, order = ROOTS["cb2_split"], ORDERS["cb2_split"]
        model = _Model(order)
        env = _env()
        first = state_digest(env.reset(root))
        second = state_digest(env.step(copy.deepcopy(order[0]))[0])
        good = run_branch(root, env=_env(), policy=model, prefix=[order[0]], digests=[first, second], tool="inspect")
        self.assertEqual((good["status"], good["state"]), (STATUS_RAN, 1))
        # The same branch against the digest of another second state.
        drifted = run_branch(root, env=_env(), policy=model, prefix=[order[0]], digests=[first, first], tool="inspect")
        self.assertEqual((drifted["status"], drifted["drifted_at"], drifted["action"]), (STATUS_DRIFTED, 1, None))
        self.assertNotIn("return", drifted)
        with self.assertRaisesRegex(ValueError, "one more than its prefix"):
            ForkPolicy(model, prefix=[order[0]], digests=[first], tool="inspect")

    def test_the_forced_prefix_is_checked_against_the_calls_own_rendering(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        asked: list[tuple[str, list[int]]] = []

        def canonical(observation, action, forced_ids):
            asked.append((action["tool"], list(forced_ids)))
            if action["tool"] == "undo":
                raise ValueError("the call does not render")
            return action["tool"] != "inspect"

        record = fork_case(root, env_factory=_env, policy=_Model(order, stop_after=0), canonical=canonical)["record"]
        self.assertEqual(len(asked), 5)
        self.assertEqual({ids for _tool, ids in map(lambda item: (item[0], tuple(item[1])), asked)}, {(7, 8)})  # the forced tokens alone
        by_tool = {branch["tool"]: branch for branch in record["branches"]}
        self.assertEqual((by_tool["inspect"]["prefix_canonical"], by_tool["undo"]["prefix_canonical"],
                          by_tool["correct_measurements"]["prefix_canonical"]), (False, False, True))
        self.assertEqual(by_tool["inspect"]["forced_prefix_tokens"], 2)
        totals = summarize([record])["totals"]
        self.assertEqual((totals["forced_prefixes_checked"], totals["forced_prefixes_canonical"]), (5, 3))


class ForcedCallTests(unittest.TestCase):
    """The model policy's forced call: the tool's name is given, the model writes the rest."""

    def test_the_policy_starts_the_answer_with_the_tools_name_and_checks_what_follows(self) -> None:
        from psse_env.dagger.release_factories import _ModelBundle
        from psse_env.minimal.policy import MinimalModelPolicy, forced_call_prefix

        self.assertEqual(forced_call_prefix("inspect"), "<|tool_call>call:inspect{")
        bundle = _ModelBundle(model=None, processor=object(), model_id="google/gemma-4-12B-it", model_revision="f" * 40,
                              adapter_snapshot_path="adapter")
        policy = MinimalModelPolicy(bundle, architecture="gemma4_unified")
        observation = _env().reset(ROOTS["cb2_split"])
        asked: list[tuple[dict, str | None]] = []
        answers = iter(['<|tool_call>call:inspect{view:<|"|>breakers<|"|>}<tool_call|>',
                        '<|tool_call>call:correct_parameters{line:<|"|>seven<|"|>}<tool_call|>'])

        def generate_text(seen, *, forced_prefix=None):
            asked.append((seen, forced_prefix))
            return next(answers)

        policy.generate_text = generate_text  # type: ignore[method-assign]
        self.assertEqual(policy.act_forced(observation, "inspect"), {"tool": "inspect", "arguments": {"view": "breakers"}})
        self.assertEqual(asked[0][1], "<|tool_call>call:inspect{")
        self.assertEqual(asked[0][0]["versions"], observation["versions"])  # the observation, marked as a whole history
        # Arguments the tool's schema refuses come back as the model's words, not as a call.
        self.assertIsInstance(policy.act_forced(observation, "correct_parameters"), str)
        with self.assertRaisesRegex(ValueError, "not a tool of this observation"):
            policy.act_forced(observation, "commit_state")
        self.assertEqual(len(asked), 2)


class StoreTests(unittest.TestCase):
    def test_cases_are_forked_once_and_a_later_start_loads_no_model(self) -> None:
        roots = [ROOTS[name] for name in CLASSES]
        built: list[int] = []
        seeds: list[int] = []
        progress: list[dict] = []

        def policy_factory():
            built.append(1)
            return _Dispatch()

        def sampler_factory(seed):
            seeds.append(seed)
            return _Dispatch()

        with tempfile.TemporaryDirectory() as folder:
            store = ForkStore(Path(folder) / "forks")
            self.assertEqual(list(store.iter()), [])
            ran = fork_roots(roots[:1], store=store, env_factory=_env, policy_factory=policy_factory, progress=progress.append)
            self.assertEqual((ran, len(built), seeds), (1, 1, []))
            self.assertTrue(store.has(scenario_root(roots[0])) and not store.has(scenario_root(roots[1])))
            ran = fork_roots(roots, store=store, env_factory=_env, policy_factory=policy_factory, base_seed=5,
                             settings=ForkSettings(enabled=True, argument_samples=1), argument_policy_factory=sampler_factory)
            self.assertEqual((ran, len(built), len(seeds)), (1, 2, 1))  # the second case only, with its own seed
            self.assertEqual(fork_roots(roots, store=store, env_factory=_env, policy_factory=policy_factory), 0)
            self.assertEqual(len(built), 2)
            stored = dict(store.iter())
            self.assertEqual(set(stored), {scenario_root(root) for root in roots})
            payload = store.read(scenario_root(roots[0]))
            self.assertEqual((payload["case"], payload["record"]["scenario_id"]), (scenario_root(roots[0]), scenario_root(roots[0])))
            # The stored observation renders to the prompt the model read: a training row is rendered from the file.
            self.assertEqual(state_digest(payload["observations"]["0"]), state_digest(_env().reset(roots[0])))
            self.assertEqual(progress[0]["fork"], scenario_root(roots[0]))
            self.assertEqual(progress[0]["better"][0][:2], (0, "correct_measurements"))
            self.assertEqual(list(Path(folder, "forks", "cases").glob(".*")), [])  # nothing half-written is left


class _Cut(BaseException):
    """A preemption: not an error of the policy, so the episode runner does not take it for one."""


class _CutModel(_Model):
    """The stand-in, cut off when it is asked for its ``limit``-th forced call."""

    def __init__(self, *args, limit: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.limit = int(limit)

    def act_forced(self, observation: dict, tool: str):
        if len(self.forced_calls) + 1 >= self.limit:
            raise _Cut()
        return super().act_forced(observation, tool)


def _timeless(payload: dict) -> dict:
    """A forked case without its clock readings, as it reads back from a file."""
    found = json.loads(json.dumps(payload))
    found["record"].pop("seconds", None)
    for branch in found["record"]["branches"]:
        branch.pop("seconds", None)
    return found


class KeptBranchTests(unittest.TestCase):
    SETTINGS = ForkSettings(enabled=True, stop_on_refused_call=True, ignore_noop_inspect=True)

    def _fork(self, model, **options) -> dict:
        return fork_case(ROOTS["cb2_split"], env_factory=_env, policy=model, settings=self.SETTINGS, **options)

    def test_a_kept_branch_is_not_run_again(self) -> None:
        ran: list[int] = []

        def run() -> dict:
            ran.append(1)
            return {"status": STATUS_RAN, "return": 0.5, "action": {"tool": "undo", "arguments": {}}}

        key = dict(prefix=[{"tool": "inspect", "arguments": {"view": "estimate"}}], digests=["a", "b"], tool="undo", given=None,
                   seen={"x"}, flags={"stop_on_refused_call": True})
        with tempfile.TemporaryDirectory() as folder:
            first = forks.kept_branch(folder, "case 1", run, **key)
            again = forks.kept_branch(folder, "case 1", run, **key)
            self.assertEqual(len(ran), 1)  # the second call read the file
            self.assertEqual((first, again), (run(), first))
            # Anything that decides a branch names another file: the case, the state, the tool, the calls tried.
            for change in (dict(tool="finish"), dict(digests=["a", "c"]), dict(seen={"x", "y"}), dict(prefix=[]),
                           dict(given={"tool": "undo", "arguments": {"version": 0}}), dict(flags={"stop_on_refused_call": False})):
                forks.kept_branch(folder, "case 1", run, **{**key, **change})
            forks.kept_branch(folder, "case 2", run, **key)
            self.assertEqual(len(ran), 2 + 7)
            self.assertEqual(len(list(Path(folder).glob("*/*.json"))), 8)
            self.assertEqual(list(Path(folder).glob("*/.*")), [])  # nothing half-written is left
            before = len(ran)
            self.assertEqual(forks.kept_branch(None, "case 1", run, **key), first)  # no folder: run, nothing kept
            self.assertEqual(len(ran), before + 1)

    def test_a_case_cut_off_goes_on_at_the_branch_it_was_in(self) -> None:
        order = ORDERS["cb2_split"]
        whole_model = _Model(order, stop_after=1)
        whole = self._fork(whole_model)
        self.assertGreater(len(whole_model.forced_calls), 4)
        with tempfile.TemporaryDirectory() as folder:
            kept = Path(folder) / "kept"
            first_model = _Model(order, stop_after=1)
            first = self._fork(first_model, branch_dir=kept)
            # Keeping the branches changes nothing a record holds.
            self.assertEqual(_timeless(first), _timeless(whole))
            self.assertEqual(len(list(kept.glob("*/*.json"))), len(whole["record"]["branches"]))
            # A second start runs the own episode again and no branch.
            again_model = _Model(order, stop_after=1)
            again = self._fork(again_model, branch_dir=kept)
            self.assertEqual(_timeless(again), _timeless(whole))
            self.assertEqual(again_model.forced_calls, [])
            self.assertLess(again_model.calls, first_model.calls)
            # Cut off at its fourth forced call: three branches with a forced call are on disk, with the given ones before them.
            cut = Path(folder) / "cut"
            with self.assertRaises(_Cut):
                self._fork(_CutModel(order, stop_after=1, limit=4), branch_dir=cut)
            on_disk = len(list(cut.glob("*/*.json")))
            self.assertTrue(3 <= on_disk < len(whole["record"]["branches"]))
            resumed_model = _Model(order, stop_after=1)
            resumed = self._fork(resumed_model, branch_dir=cut)
            self.assertEqual(_timeless(resumed), _timeless(whole))
            self.assertEqual(len(resumed_model.forced_calls), len(whole_model.forced_calls) - 3)
            # The store path keeps them too, and a forced call a sampling policy writes is never kept.
            store = ForkStore(Path(folder) / "forks")
            fork_roots([ROOTS["cb2_split"]], store=store, env_factory=_env, policy_factory=lambda: _Model(order, stop_after=1),
                       settings=self.SETTINGS, branch_dir=Path(folder) / "by_store")
            self.assertEqual(_timeless(store.read(scenario_root(ROOTS["cb2_split"]))), _timeless({"case": "x", **whole}) | {"case": scenario_root(ROOTS["cb2_split"])})
            sampled = fork_case(ROOTS["cb2_split"], env_factory=_env, policy=_Model(order, stop_after=1),
                                settings=ForkSettings(enabled=True, argument_samples=1), argument_policy=_Model(order, stop_after=1),
                                branch_dir=Path(folder) / "sampled")
            written = len(list((Path(folder) / "sampled").glob("*/*.json")))
            self.assertEqual(written, sum(1 for branch in sampled["record"]["branches"] if branch["arguments"] != ARGUMENTS_SAMPLED))


class _Dispatch:
    """One stand-in for every case: the case is told by what its first state shows."""

    def __init__(self) -> None:
        self.models = {state_digest(_env().reset(ROOTS[name])): _Model(ORDERS[name], stop_after=0) for name in CLASSES}
        self.current: _Model | None = None
        self.last_action_metrics: dict = {}

    def _model(self, observation: dict) -> _Model:
        if not observation["history"]:
            self.current = self.models[state_digest(observation)]
        assert self.current is not None
        return self.current

    def act(self, observation: dict) -> dict:
        return self._model(observation).act(observation)

    def act_forced(self, observation: dict, tool: str):
        return self._model(observation).act_forced(observation, tool)


if __name__ == "__main__":
    unittest.main()
