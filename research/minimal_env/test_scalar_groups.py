"""Scalar-only storage, observability, invariance and full-call grouping tests."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from unittest.mock import patch

from psse_env.minimal import forks
from psse_env.minimal.scalar_records import (
    SCALAR_FORK_CONTRACT,
    validate_observation,
    validate_payload,
)
from psse_env.rl.prompt_digest import prompt_token_digest
from research.minimal_env.check_scalar_archive import project
from research.minimal_env.scalar_groups import build_groups


def action(tool, **arguments):
    return dict(tool=tool, arguments=arguments)


def obs(t=0):
    return dict(
        contract="minimal_env_v1",
        breaker_model=True,
        current_version=0,
        budget=dict(used=t, limit=16, remaining=16 - t),
        history=[],
        modifications=[],
        versions=[dict(version=0, parent=None, estimate={"meters": []})],
    )


def prompt(t):
    return [17, t + 1]


def payload(own=-0.3):
    record = dict(
        contract=SCALAR_FORK_CONTRACT,
        scenario_id="x",
        states=2,
        own={"return": own, "natural": True, "steps": []},
        branches=[],
    )
    result = dict(record=record, observations={})
    for t in range(2):
        o = obs(t)
        result["observations"][str(t)] = o
        record["own"]["steps"].append(
            dict(
                step=t + 1,
                action=action("fit", line=77),
                status="error",
                prompt_digest=prompt_token_digest(prompt(t)),
                state_digest=forks.state_digest(o),
            )
        )
        for value, a in (
            (0.55, action("finish", outcome="resolved")),
            (-0.7, action("try", line=88)),
        ):
            record["branches"].append(
                {
                    "branch_index": len(record["branches"]),
                    "state": t,
                    "status": "ran",
                    "action": a,
                    "executed": True,
                    "natural": True,
                    "noop": False,
                    "return": value,
                }
            )
    return result


def target(o, a):
    assert o["history_record"] == {"contract": "complete_history_v1"}
    return [55, a["arguments"].get("line", 12), 99]


def groups(raw, **options):
    with tempfile.TemporaryDirectory() as folder:
        store = forks.ForkStore(folder)
        store.write("x", raw)
        opts = dict(
            render_prompt=lambda o: o["budget"]["used"],
            prompt_token_ids=lambda t: (prompt(t), 2),
            render_target=target,
            score=lambda r: -r.input_ids[-2] / 20,
            max_length=8,
            required_side_inputs=["token_type_ids"],
        )
        return build_groups(store, **{**opts, **options})


class ScalarGroups(unittest.TestCase):
    def test_all_states_original_refusal_complete_candidates_and_neutral_tools(self):
        for value, role in [(-0.3, "improve"), (0.55, "preserve")]:
            raw = payload(value)
            gs, report = groups(raw)
            self.assertEqual([g.state for g in gs], [0, 1])
            self.assertEqual([g.kind for g in gs], [role, role])
            self.assertEqual(report["counts"][role + "_roots"], 1)
            self.assertEqual(report["counts"]["scored_calls"], 6)
            self.assertEqual(gs[0].returns, (value, 0.55, -0.7))
            self.assertEqual(gs[0].rows[0].input_ids, [17, 1, 55, 77, 99])
            self.assertEqual(gs[0].rows[0].side_inputs, {"token_type_ids": [0] * 5})
            # A bijective change of names preserving signatures, returns and
            # scoring cannot change either eligibility or the training target.
            for s in raw["record"]["own"]["steps"]:
                s["action"]["tool"] = "finish"
            for b in raw["record"]["branches"]:
                b["action"]["tool"] = (
                    "inspect" if b["action"]["tool"] == "finish" else "other"
                )
            self.assertEqual(gs, groups(raw)[0])

    def test_unusable_alternatives_and_nonflat_threshold(self):
        for field, value in (
            ("noop", True),
            ("executed", False),
            ("natural", False),
            ("stopped_early", True),
            ("generation_truncated", True),
            ("status", "drifted"),
            ("prefix_canonical", False),
        ):
            with self.subTest(field=field):
                raw = payload()
                raw["record"]["branches"][0][field] = value
                self.assertEqual([g.state for g in groups(raw)[0]], [1])
        raw = payload(0.55)
        raw["record"]["branches"][1]["return"] = 0.55
        self.assertEqual([g.state for g in groups(raw)[0]], [1])
        raw["record"]["own"]["natural"] = False
        self.assertEqual(groups(raw)[0], [])

    def test_integrity_duplicate_and_prefix_checks(self):
        raw = payload()
        b = raw["record"]["branches"]
        b.append(dict(b[0], branch_index=4, arguments="beam", beam_rank=1))
        gs, report = groups(raw)
        self.assertEqual(len(gs[0].rows), 3)
        self.assertIn("beam:1", report["cases"][0]["states"][0]["sources"][1])
        b[-1]["return"] = 0.61
        with self.assertRaisesRegex(ValueError, "conflicting"):
            groups(raw)
        b.pop()
        b[0].update(forced_prefix_tokens=1, forced_prefix_ids=[3])
        self.assertEqual([g.state for g in groups(raw)[0]], [1])
        self.assertEqual(groups(raw, max_length=4)[0], [])
        with self.assertRaises(ValueError):
            groups(raw, score=lambda _: math.nan)
        with self.assertRaisesRegex(ValueError, "digest"):
            groups(raw, prompt_token_ids=lambda _: ([17, 123], 2))
        raw["observations"]["1"]["budget"]["used"] = 5
        with self.assertRaisesRegex(ValueError, "changed visible"):
            groups(raw)

    def test_closed_contract_rejects_extra_fields_at_each_boundary(self):
        validate_payload(dict(case="x", **payload()))
        validate_observation(
            dict(obs(), history_record=dict(contract="complete_history_v1"))
        )
        for path, name in (
            ([], "audit"),
            (["record"], "class"),
            (["record", "own"], "solved"),
            (["record", "branches", 0], "strict_solved"),
            (["record", "branches", 0, "action", "arguments"], "foreign"),
            (["observations", "0", "versions", 0, "estimate"], "hidden_label"),
        ):
            with self.subTest(path=path):
                raw = payload()
                obj = raw
                for part in path:
                    obj = obj[part]
                obj[name] = True
                with self.assertRaisesRegex(ValueError, "unexpected"):
                    groups(raw)

    def test_historical_projection_ignores_label_flips_and_deletions(self):
        raw = payload()["record"]
        for b in [raw["own"], *raw["branches"]]:
            b.update(
                outcome="resolved", solved=True, strict_solved=False, damage=["private"]
            )
        initial = project(raw)
        for b in [raw["own"], *raw["branches"]]:
            b.update(solved=False, strict_solved=True, damage=[])
        self.assertEqual(project(raw), initial)
        for b in [raw["own"], *raw["branches"]]:
            for key in ("solved", "strict_solved", "damage"):
                del b[key]
        self.assertEqual(project(raw), initial)

    def test_collection_progress_and_training_never_read_audit_after_scoring(self):
        class Model:
            last_generation = {"prompt_token_digest": prompt_token_digest(prompt(0))}

            def act(self, observation):
                return action("finish", outcome="unresolved")

            def act_forced(self, observation, tool):
                return action(
                    tool, line=20 + forks.offered_tools(observation).index(tool)
                )

        cfg = forks.ForkSettings(
            enabled=True,
            scalar_only=True,
            save_all_observations=True,
            ignore_noop_inspect=True,
            stop_on_refused_call=True,
        )
        records, computed = [], []
        for label in (True, False, None):

            def episode(env, root, policy, **kwargs):
                del env, root, kwargs
                a = policy.act(obs())
                total = -0.1 if a.get("arguments") == {"outcome": "unresolved"} else 0.9
                result = dict(
                    scenario_id="x",
                    outcome="resolved",
                    reward={"total": total},
                    steps=[dict(step=1, action=a, result=dict(status="ok"))],
                )
                if label is not None:
                    result["score"] = dict(solved=label, strict_solved=not label)
                return result

            def forbidden(*args, **kwargs):
                raise AssertionError("legacy selector or audit reader reached")

            with (
                tempfile.TemporaryDirectory() as folder,
                patch.object(forks, "run_episode", episode),
                patch.multiple(
                    forks,
                    class_of=forbidden,
                    better_branches=forbidden,
                    harmful_branches=forbidden,
                    states_above_the_own_return=forbidden,
                    informative_inspect=forbidden,
                ),
            ):
                events = []
                store = forks.ForkStore(folder)
                forks.fork_roots(
                    [{"scenario_id": "x"}],
                    store=store,
                    env_factory=object,
                    policy_factory=Model,
                    settings=cfg,
                    progress=events.append,
                )
                p = store.read("x")
                validate_payload(p)
                summary = forks.summarize([p["record"]])
                records.append(json.dumps([p, events, summary], sort_keys=True))
                del p["case"]

                def render(o, a):
                    if a["tool"] == "finish":
                        return [1 if a["arguments"]["outcome"] == "resolved" else 2]
                    return target(o, a)

                computed.append(groups(p, render_target=render))
        self.assertEqual(len(set(records)), 1)
        self.assertEqual(computed[0], computed[1])
        self.assertEqual(computed[1], computed[2])
        self.assertEqual(len(computed[0][0]), 1)
