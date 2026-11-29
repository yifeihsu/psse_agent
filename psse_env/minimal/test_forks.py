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
                    {"stop_on_refused_call": 1}, {"ignore_noop_inspect": "yes"},
                    {"max_consecutive_refused_states": -1}, {"max_consecutive_refused_states": True}, {"states": "last"},
                    {"harm_gap": 0.0}, {"harm_gap": -0.25}, {"harm_gap": True}, {"harm_gap": float("inf")},
                    {"harm_weight": -1.0}, {"harm_gap": 0.25, "harm_weight": 0.0}):
            with self.assertRaises(ValueError, msg=str(bad)):
                ForkSettings.from_mapping(bad)
        # Without a gap there are no worse-branch rows, whatever the weight; and none without forks.
        self.assertEqual((settings.harm_gap, settings.harm_weight, settings.worse_rows), (None, 1.0, False))
        lowering = ForkSettings.from_mapping({"enabled": True, "harm_gap": 0.25, "harm_weight": 2.0})
        self.assertEqual((lowering.harm_gap, lowering.harm_weight, lowering.worse_rows), (0.25, 2.0, True))
        self.assertFalse(ForkSettings.from_mapping({"harm_gap": 0.25}).worse_rows)

    def test_an_observation_offers_the_six_tools(self) -> None:
        observation = _env().reset(ROOTS["control_meter"])
        self.assertEqual(offered_tools(observation),
                         ["inspect", "correct_topology", "correct_parameters", "correct_measurements", "undo", "finish"])
        self.assertEqual(state_digest(observation), state_digest(copy.deepcopy(observation)))
        self.assertNotEqual(state_digest(observation), state_digest(_env().reset(ROOTS["cb2_split"])))


class ForkCaseTests(unittest.TestCase):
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

    def test_own_tool_samples_explore_other_correction_targets_without_sampling_other_tools(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        # The own episode tries a wrong meter correction ([0]) and then finishes; own_tool_samples=2 draws the true meters.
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
        # Only ``correct_measurements`` (the own correction tool at state 0) is sampled; state 1's own tool is ``finish``.
        self.assertEqual([b["tool"] for b in sampled_state0], ["correct_measurements", "correct_measurements"])
        self.assertEqual([b["tool"] for b in record["branches"] if b["state"] == 1 and b["arguments"] == ARGUMENTS_SAMPLED], [])
        # First sample repairs with the true meters; second repeats it and is skipped as duplicate.
        self.assertEqual((sampled_state0[0]["status"], sampled_state0[0]["solved"], sampled_state0[1]["status"]),
                         (STATUS_RAN, True, STATUS_DUPLICATE))
        self.assertTrue(any(item["state"] == 0 and item["tool"] == "correct_measurements" and item["solved"]
                            for item in record["better"]))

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


class _GivesUpAfterAnUndo(_Model):
    """The stand-in that repairs and claims, but claims at once when its last call was an ``undo``: what a forced
    ``undo`` after the repair turns into a false claim."""

    def act(self, observation: dict) -> dict:
        history = observation["history"]
        if history and history[-1]["action"]["tool"] == "undo" and history[-1]["result"]["status"] == "ok":
            self.calls += 1
            return copy.deepcopy(FINISH)
        return super().act(observation)


class WorseBranchTests(unittest.TestCase):
    """The branches that did worse than the own episode: what the update lowers (RL plan of 2026-11-28, section 4.1)."""

    def _fork(self, **settings) -> dict:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        model = _GivesUpAfterAnUndo(order)
        # Its forced look asks for the estimate's tables, which every state here already shows.
        model.forced_answers = {"inspect": {"tool": "inspect", "arguments": {"view": "estimate"}}}
        return fork_case(root, env_factory=_env, policy=model,
                         settings=ForkSettings(enabled=True, stop_on_refused_call=True, ignore_noop_inspect=True, **settings))

    def test_a_forced_undo_that_costs_a_solved_case_is_a_worse_branch_and_no_fork_row(self) -> None:
        payload = self._fork(harm_gap=0.25)
        record = payload["record"]
        # The own episode repairs the meter and claims the case: nothing can do better, so there is no fork row.
        self.assertEqual((record["own"]["solved"], record["own"]["declared"], record["states"]), (True, "resolved", 2))
        self.assertAlmostEqual(record["own"]["return"], 1.0 - 0.02)
        self.assertEqual(record["better"], [])
        worse = forks.worse_branches(record, 0.25)
        by_call = {(item["state"], forks.call_label(item)): item for item in worse}
        # After the repair a forced undo takes it back, and the stand-in then claims a case that is no longer repaired.
        undo = by_call[(1, "undo")]
        self.assertEqual((undo["action"], undo["solved"], undo["arguments"]), ({"tool": "undo", "arguments": {}}, False, ARGUMENTS_GREEDY))
        self.assertAlmostEqual(undo["return"], -0.5 - 0.03)
        self.assertAlmostEqual(undo["gap"], (1.0 - 0.02) - (-0.5 - 0.03))
        self.assertEqual(record["branches"][undo["branch"]]["tool"], "undo")
        # Declaring the repaired case unresolved there costs half a reward; both outcomes of ``finish`` before the
        # repair cost more.  The harness gave those calls.
        self.assertAlmostEqual(by_call[(1, "finish:unresolved")]["gap"], 0.5)
        self.assertAlmostEqual(by_call[(0, "finish:unresolved")]["gap"], (1.0 - 0.02) - (-0.01))
        self.assertAlmostEqual(by_call[(0, "finish:resolved")]["gap"], (1.0 - 0.02) - (-0.5 - 0.01))
        self.assertTrue(all(by_call[key]["arguments"] == ARGUMENTS_GIVEN for key in by_call if key[1].startswith("finish")))
        # A needless fit of a healthy line, before the repair or after it, leaves that line damaged.
        for state in (0, 1):
            self.assertFalse(by_call[(state, "correct_parameters")]["solved"])
            self.assertGreater(by_call[(state, "correct_parameters")]["gap"], 1.0)
        # What is not one: a call the environment refused, a look at tables already shown, and a branch that only took
        # more actions (a forced repair of a healthy meter after the true repair still ends solved and declared, one
        # action later).  The first two end low because the harness stops them, not because of what the call did.
        branches = record["branches"]
        listed = {item["branch"] for item in worse}
        refused = [index for index, branch in enumerate(branches) if branch["status"] == STATUS_RAN and not branch["executed"]]
        noop = [index for index, branch in enumerate(branches) if branch.get("noop")]
        within = [index for index, branch in enumerate(branches) if branch["status"] == STATUS_RAN and branch["executed"]
                  and not branch.get("noop") and record["own"]["return"] - branch["return"] < 0.25]
        self.assertTrue(refused and noop and within, (refused, noop, within))
        self.assertTrue(any(record["own"]["return"] - branches[index]["return"] >= 0.25 for index in refused + noop))
        self.assertFalse(listed & set(refused + noop + within))
        self.assertTrue(any(branches[index]["solved"] and branches[index]["actions"] == 3 for index in within))
        # Every carried-out branch is on one side of the gap or the other, and the order is the branches'.
        carried = [index for index, branch in enumerate(branches)
                   if branch["status"] == STATUS_RAN and branch["executed"] and not branch.get("noop")]
        self.assertEqual(sorted(listed | set(within)), carried)
        self.assertEqual([item["branch"] for item in worse], sorted(listed))
        # A smaller gap takes the branches that only cost actions as well; a larger one drops the half reward.
        self.assertEqual({item["branch"] for item in forks.worse_branches(record, 0.005)}, set(carried))
        self.assertNotIn((1, "finish:unresolved"), {(item["state"], forks.call_label(item)) for item in forks.worse_branches(record, 0.75)})

    def test_what_counts_as_worse_is_read_from_the_returns_alone(self) -> None:
        record = self._fork(harm_gap=0.25)["record"]
        # The scorer's flags are kept on a record for the counts.  Turned over, they change nothing that is selected.
        flipped = copy.deepcopy(record)
        flipped["own"]["solved"] = not flipped["own"]["solved"]
        flipped["own"]["declared"] = "unresolved"
        for branch in flipped["branches"]:
            if "solved" in branch:
                branch["solved"] = not branch["solved"]

        def selected(items: list[dict]) -> list[tuple]:
            return [(item["state"], item["branch"], item["tool"], round(item["gap"], 9)) for item in items]

        self.assertEqual(selected(forks.worse_branches(flipped, 0.25)), selected(forks.worse_branches(record, 0.25)))
        self.assertTrue(selected(forks.worse_branches(record, 0.25)))

    def test_the_observation_of_a_state_with_only_worse_branches_is_kept(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        # Today's forks keep the observations of the states with a branch above the own return: here none.
        plain = self._fork()
        self.assertEqual((plain["record"]["better"], plain["observations"]), ([], {}))
        self.assertEqual((plain["record"]["settings"]["harm_gap"], plain["record"]["settings"]["harm_weight"]), (None, 1.0))
        payload = self._fork(harm_gap=0.25)
        self.assertEqual(sorted(payload["observations"]), ["0", "1"])
        # Each is what the model read there: the first state, and the state after the repair.
        env = _env()
        first = env.reset(root)
        second, _result = env.step(copy.deepcopy(order[0]))
        self.assertEqual(state_digest(payload["observations"]["0"]), state_digest(first))
        self.assertEqual(state_digest(payload["observations"]["1"]), state_digest(second))
        self.assertEqual(payload["observations"]["1"]["history"][0]["action"], order[0])
        # The two records hold the same branches: the gap changes what is kept beside them, not what is run.
        self.assertEqual([(branch["state"], branch["tool"], branch["status"]) for branch in plain["record"]["branches"]],
                         [(branch["state"], branch["tool"], branch["status"]) for branch in payload["record"]["branches"]])
        json.dumps(payload, allow_nan=False)

    def test_the_summary_counts_them_for_the_cases_forked_with_a_gap(self) -> None:
        plain = self._fork()["record"]
        self.assertNotIn("worse_branches", summarize([plain]))
        record = self._fork(harm_gap=0.25)["record"]
        found = summarize([record])["worse_branches"]
        worse = forks.worse_branches(record, 0.25)
        self.assertEqual((found["harm_gap"], found["cases"], found["cases_with_a_worse_branch"], found["branches"]), (0.25, 1, 1, len(worse)))
        self.assertEqual(found["states_with_a_worse_branch"], 2)
        # The own episode ends solved and declared, so every one of them is a call that cost a solved case.
        self.assertEqual(found["branches_on_own_episodes_solved_and_declared"], len(worse))
        self.assertEqual(found["branches_whose_call_the_harness_gave"], 3)
        self.assertEqual((found["by_call"]["undo"], found["by_call"]["finish:unresolved"], found["by_call"]["finish:resolved"]), (1, 2, 1))
        self.assertAlmostEqual(found["gap"]["total"], sum(item["gap"] for item in worse))
        self.assertAlmostEqual(found["gap"]["min"], min(item["gap"] for item in worse))
        # A record forked without a gap is left out of the count, also beside one that has it.
        both = summarize([plain, record])["worse_branches"]
        self.assertEqual((both["cases"], both["branches"]), (1, len(worse)))

    def test_a_false_claim_has_worse_branches_only_where_a_call_did_damage(self) -> None:
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        record = fork_case(root, env_factory=_env, policy=_Model(order, stop_after=0),
                           settings=ForkSettings(enabled=True, harm_gap=0.25))["record"]
        # The own episode is the false claim itself (-0.51): a branch is 0.25 below it only if it damaged something.
        self.assertAlmostEqual(record["own"]["return"], -0.5 - 0.01)
        for item in forks.worse_branches(record, 0.25):
            self.assertLessEqual(item["return"], -0.5 - 0.01 - 0.25 + 1e-9)
            self.assertFalse(item["solved"])
        # The fork rows are what they were: the repair, as the one better branch.
        self.assertEqual([(item["state"], item["tool"]) for item in record["better"]], [(0, "correct_measurements")])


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
