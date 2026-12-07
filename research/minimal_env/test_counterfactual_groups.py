"""Selection, rendering and archive integrity checks, without a model or GPU."""
from __future__ import annotations

import math
import tempfile
import unittest

from psse_env.minimal.actions import FINISH, INSPECT
from psse_env.minimal.forks import FORK_CONTRACT, ForkStore, informative_inspect, state_digest
from psse_env.rl.prompt_digest import prompt_token_digest
from research.minimal_env.counterfactual_groups import build_groups


def call(tool, **arguments):
    return dict(tool=tool, arguments=arguments)


def fit(line):
    return call("correct_parameters", line=line)


def branch(t, action, solved, **extra):
    return {**dict(state=t, tool=action["tool"], action=action, status="ran", executed=True,
                   outcome="resolved", solved=solved, arguments="own_decoding"), "return": 1. if solved else -.5, **extra}


def ids(t):
    return [12, t + 1]


def example(success=False):
    look = call(INSPECT, view="breakers")
    finish = call(FINISH, outcome="resolved")
    steps = [dict(step=i + 1, action=a, status="ok" if i != 1 or success else "error",
                  prompt_digest=prompt_token_digest(ids(i))) for i, a in enumerate((look, fit(6), finish))]
    obs = {}
    for i, step in enumerate(steps):
        v = dict(version=0, estimate={"meters": []})
        if i:
            v["substation"] = {"breakers": []}
        o = dict(contract="minimal_env_v1", breaker_model=True, current_version=0, versions=[v], history=[],
                 modifications=[], budget=dict(used=i, remaining=16-i, limit=16))
        step.update(state_digest=state_digest(o), informative_inspect=informative_inspect(o, step))
        obs[str(i)] = o
    b = [branch(0, fit(3), True), branch(1, fit(2), True), branch(1, fit(7), False),
         branch(1, finish, False), branch(2, fit(4), True), branch(2, fit(8), False)]
    for j, item in enumerate(b):
        item["branch_index"] = j
    own = dict(steps=steps, solved=success, outcome="resolved", **{"return": 1. if success else -.5})
    r = dict(contract=FORK_CONTRACT, scenario_id="x", settings=dict(save_all_observations=True),
             own=own, branches=b, states=3, better=[], harmful=[])
    return dict(record=r, observations=obs)


def target(view, action):
    assert view["history_record"]["contract"] == "complete_history_v1"
    assert "solved" not in view
    return [70, action["arguments"].get("line", 80 if action["tool"] == FINISH else 90), 99]


class Groups(unittest.TestCase):
    def build(self, payload, arm="G", **kwargs):
        with tempfile.TemporaryDirectory() as d:
            store = ForkStore(d)
            store.write("x", payload)
            options = dict(render_prompt=lambda v: v["budget"]["used"], prompt_token_ids=lambda i: (ids(i), 2),
                           render_target=target, score=lambda r: -2., max_length=8, required_side_inputs=["token_type_ids"])
            return build_groups(store, arm=arm, roots=["x"], **{**options, **kwargs})

    def test_early_correction_retains_real_refusal_and_failed_alternatives(self):
        p = example()
        d, rd = self.build(p, "D")
        e, _ = self.build(p, "E")
        g, _ = self.build(p)
        self.assertEqual(e, g)
        self.assertEqual(e[0].rows, d[0].rows)
        self.assertEqual(rd["counts"]["correction_states"], 2)
        self.assertEqual(rd["counts"]["scored_calls"], 4)
        self.assertEqual(rd["cases"][0]["states"][0]["branch_indices"], [-1, 1, 2, 3])
        self.assertEqual(d[0].state, 1)
        self.assertEqual(d[0].targets(), (0., 1., 0., 0.))
        self.assertTrue(all(v > 0 for v in e[0].targets()))
        row = d[0].rows[0]
        self.assertEqual(row.input_ids, ids(1) + [70, 6, 99])
        self.assertTrue(row.prompt_digest_matches)
        self.assertEqual(row.side_inputs["token_type_ids"], [0]*5)

    def test_protect_excludes_alternative_finish_but_keeps_original_and_ranks_log_odds(self):
        p = example(True)
        self.assertEqual(self.build(p, "E")[0], [])
        g, report = self.build(p)
        self.assertEqual(g[0].state, 1)  # earlier of two equal masses
        self.assertEqual(report["cases"][0]["states"][0]["branch_indices"], [-1, 1, 2])
        self.assertAlmostEqual(report["cases"][0]["states"][0]["failure_mass"], 1/3)
        # Both probabilities underflow in double. The second state is still riskier.
        def score(row):
            return (-1000. + row.step) if row.input_ids[-2] in (7, 8) else -2.
        g, _ = self.build(p, score=score)
        self.assertEqual(g[0].state, 2)
        self.assertEqual(g[0].rows[0].input_ids[-2], 80)

    def test_branch_filters_and_forced_prefix(self):
        for flags in [dict(executed=False), dict(stopped_early=True), dict(noop=True), dict(status="drifted"),
                      dict(outcome="prompt_limit"), dict(generation_truncated=True), dict(policy_errors=["failure"]),
                      dict(prefix_canonical=False), dict(forced_prefix_tokens=1, forced_prefix_ids=[12])]:
            with self.subTest(flags=flags):
                p = example()
                p["record"]["branches"][1].update(flags)
                self.assertEqual(self.build(p)[0][0].state, 2)
        p = example()
        p["record"]["branches"][1].update(forced_prefix_tokens=1, forced_prefix_ids=[70], outcome="budget_exhausted")
        self.assertEqual(self.build(p)[0][0].state, 1)
        p["record"]["own"]["generation_truncated"] = True
        self.assertEqual(self.build(p)[0], [])

    def test_dedup_and_conflicting_repeats(self):
        p = example()
        b = p["record"]["branches"]
        b.append(dict(b[1], branch_index=len(b), arguments="beam", beam_rank=1))
        g, report = self.build(p)
        self.assertEqual(len(g[0].rows), 4)
        self.assertIn("beam:1", report["cases"][0]["states"][0]["sources"][1])
        b[-1]["solved"] = False
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            self.build(p)

    def test_digest_truncation_and_no_fabricated_score(self):
        p = example()
        self.assertEqual(self.build(p, max_length=4)[0], [])
        self.assertEqual(self.build(p, prompt_token_ids=lambda i: (ids(i), 3))[0], [])
        with self.assertRaisesRegex(ValueError, "invalid frozen"):
            self.build(p, score=lambda r: math.nan)
        with self.assertRaisesRegex(ValueError, "token digest"):
            self.build(p, prompt_token_ids=lambda i: ([777, 888], 2))
        p["observations"]["1"]["budget"]["used"] = 7
        with self.assertRaisesRegex(ValueError, "observation mismatch"):
            self.build(p)

    def test_legacy_sparse_states_only_if_selection_unaffected(self):
        for missing, success, selected in [(0, False, False), (1, False, False), (2, False, True),
                                           (1, True, False), (2, True, False), (0, True, True)]:
            with self.subTest(missing=missing, success=success):
                p = example(success)
                del p["observations"][str(missing)]
                with self.assertRaisesRegex(ValueError, "observation inventory"):
                    self.build(p)
                p["record"]["settings"] = {}
                with self.assertRaisesRegex(ValueError, "allow_legacy"):
                    self.build(p)
                g, _ = self.build(p, allow_legacy=True)
                self.assertEqual(bool(g), selected)

    def test_inspection_must_be_informative_and_successful(self):
        p = example()
        step = p["record"]["own"]["steps"][0]
        before = p["observations"]["0"]
        self.assertFalse(informative_inspect(before, step, before))
        self.assertTrue(informative_inspect(before, step, p["observations"]["1"]))
        step.update(action=call(INSPECT, view="estimate"), informative_inspect=False)
        self.assertEqual(self.build(p)[0], [])
        step.update(action=call(INSPECT, view="breakers"), status="error")
        self.assertEqual(self.build(p)[0], [])

    def test_flip_visibility_depends_only_on_whether_evidence_appeared(self):
        def obs(value):
            return {"current_version": 0, "versions": [{"version": 0, "substation": {
                "breakers": [{"cb": "b", "flip_chi_square": value}]}}]}

        step = {"action": call(INSPECT, view="breakers", flip=["b"]), "status": "ok"}
        self.assertFalse(informative_inspect(obs(None), step, obs(None)))
        self.assertTrue(informative_inspect(obs(None), step, obs(0.0)))
        self.assertTrue(informative_inspect(obs(None), step, obs(1e8)))
        self.assertFalse(informative_inspect(obs(0.0), step, obs(1e8)))

    def test_unrenderable_original_cannot_be_replaced(self):
        def render(view, action):
            if action == fit(6):
                raise ValueError("invalid call")
            return target(view, action)
        groups, report = self.build(example(), render_target=render)
        self.assertEqual(groups[0].state, 2)
        self.assertEqual(report["excluded"]["own_unrenderable"], 1)
