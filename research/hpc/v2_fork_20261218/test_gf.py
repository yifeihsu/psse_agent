"""Tests of the GF arm.  PYTHONPATH: this folder, the probe's code folder, the repository root (or the probe's source).

The probe's code (``train_v2.py``, ``metrics.py``, ``test_train_v2.py``) belongs to another cell and is not in
this repository: every test here is skipped where it cannot be imported.  The two-round dry run also needs the
probe's data, named by ``V2_PROBE_DATA`` (``rltrain.json`` and ``rlval.json``: the 64 training and the 128
development cases).  It runs the real environment of the second contract on those cases with a twelve-token
stand-in for the model, beside a G0 run of the same stand-in.  Nothing is downloaded and no cluster is reached.
"""
import contextlib
import copy
import io
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    import train_v2 as t
    import test_train_v2 as toy
    import metrics as mt
except ImportError as exc:  # the probe's code or the model stack is absent
    raise unittest.SkipTest(f"the probe's code is not importable: {exc}")

import gf_eval as e
import gf_train as g
from psse_env.rl.rows import build_step_row
from psse_env.rl.test_update import _Preempted, _TinyLM

fk, rt, u = g.fk, g.rt, g.u
DATA = Path(os.environ["V2_PROBE_DATA"]) if os.environ.get("V2_PROBE_DATA") else None

RESOLVED = {"tool": "finish", "arguments": {"outcome": "resolved"}}
UNRESOLVED = {"tool": "finish", "arguments": {"outcome": "unresolved"}}
#: The stand-in's forced calls: fixed arguments, as in ``psse_env/minimal/test_minimal_env_v2.py``.
FORCED = {
    "inspect": {"view": "estimate"}, "correct_topology": {"line": 1, "status": "out"}, "correct_parameters": {"line": 2},
    "correct_measurements": {"meters": [61]}, "locate_hif": {"line": 5, "phase": "b"}, "locate_unbalance": {"bus": 4},
    "locate_harmonic_source": {"bus": 4}, "undo": {},
}
#: One token per call of the stand-in: ``finish`` has two (1 resolved, 2 unresolved, as the probe's toy sampler has).
TOKEN = {"reduce_readings": 0, "inspect": 4, "correct_topology": 5, "correct_parameters": 6, "correct_measurements": 7,
         "locate_hif": 8, "locate_unbalance": 9, "locate_harmonic_source": 10, "undo": 11}
TOOL = {token: tool for tool, token in TOKEN.items()}


def token_of(action):
    if action["tool"] == "finish":
        return 1 if action["arguments"]["outcome"] == "resolved" else 2
    return TOKEN[action["tool"]]


def target(observation, action):
    return [token_of(action)]


def prompts(*args):
    return (lambda observation: "x"), (lambda text: ([3], 1))


class Greedy:
    """The stand-in decoding greedily: its first call is the token its table ranks first after the prompt, and it
    then stops, declaring what the table prefers.  A forced call takes the fixed arguments."""

    def __init__(self, adapter):
        self.row = toy.load_model(adapter).table.detach()[3]
        self.last_action_metrics = {"prompt_tokens": 1}

    def _finish(self):
        return copy.deepcopy(RESOLVED if float(self.row[1]) >= float(self.row[2]) else UNRESOLVED)

    def act(self, observation):
        token = int(torch.argmax(self.row))
        if observation["history"] or token not in TOOL:
            return self._finish()
        tool = TOOL[token]
        arguments = {"source": "phasors"} if tool == "reduce_readings" else copy.deepcopy(FORCED[tool])
        return {"tool": tool, "arguments": arguments}

    def act_forced(self, observation, tool):
        return {"tool": tool, "arguments": copy.deepcopy(FORCED[tool])}


def stand_ins():
    return patch.multiple(
        rt, sampling_policy_factory=toy.sample, greedy_policy_factory=lambda cfg, adapter: (lambda: Greedy(adapter)),
        load_trainable_model=toy.load, prompt_functions=prompts, save_trained_adapter=toy.save,
        target_function=lambda *args: target)


def fake_probe(home, data=None):
    """A folder laid out as the probe's: its data, its frozen adapter and G0's sealed plan."""
    probe = home / "probe"
    if data is None:
        toy.tiny_data(probe / "data", "rltrain", 64)
        toy.tiny_data(probe / "data", "rlval", 128)
    else:
        (probe / "data").mkdir(parents=True)
        for name in ("rltrain.json", "rlval.json"):  # copied: the folder named may be another cell's, and is only read
            shutil.copyfile(data / name, probe / "data" / name)
    toy.save(_TinyLM(), probe / "frozen")
    out = probe / "rl" / "G0"
    cfg = t.prepare(out, probe / "data" / "rltrain.json", probe / "data" / "rlval.json", probe / "frozen")
    plan = t.load(out)[1]
    t.seal(probe / "data" / "protocol.json", {"ids": {"rltrain": plan["draws"][0] + plan["draws"][1], "rlval": plan["panel"]}})
    return probe, cfg, plan


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)


class PlanTests(Folder):
    def test_the_plan_is_g0s_with_the_declared_differences(self):
        probe, _cfg0, plan0 = fake_probe(self.home)
        out = self.home / "gf" / "rl" / g.ARM
        cfg, result = g.check_base(out, probe)
        self.assertTrue(result["forks"]["enabled"])
        self.assertEqual(result["environment"]["contract"], "minimal_env_v2")
        mine, theirs = g.read(out / "v2_plan.json"), plan0
        self.assertEqual((mine["draws"], mine["panel"]), (theirs["draws"], theirs["panel"]))
        ours, base = mine["source"], theirs["source"]
        self.assertEqual({name for name in base if ours[name] != base[name]}, {"config"})
        self.assertEqual(set(ours) - set(base), {"arm"})
        differing = {name for name in base["config"] if ours["config"][name] != base["config"][name]}
        self.assertEqual(differing, {"forks", "update", "output_dir"})
        self.assertEqual(ours["config"]["forks"], g.FORKS)
        update, before = ours["config"]["update"], base["config"]["update"]
        self.assertEqual({name: update[name] for name in update if name not in before}, g.SUPERVISED)
        self.assertEqual({name: update[name] for name in before}, before)
        self.assertEqual(g.load(out)[1], mine)
        self.assertEqual(cfg.fork_settings().min_gain, 0.1)
        # Anything else than the declared differences is refused, at the plan and at every later load.
        with patch.dict(g.FORKS, {"min_gain": 0.2}):
            with self.assertRaises(ValueError):
                g.matched(out, probe)
            with self.assertRaises(ValueError):
                g.load(out)
        with patch.dict(g.SUPERVISED, {"kl_on_supervised": False}), self.assertRaises(ValueError):
            g.load(out)
        forked = copy.deepcopy(plan0)
        forked["source"]["config"]["forks"] = {"enabled": True}
        with self.assertRaises(ValueError):
            g.declared(forked, out)
        ids = g.read(probe / "data" / "protocol.json")
        (probe / "data" / "protocol.json").write_text(json.dumps({"ids": {**ids["ids"], "rlval": ids["ids"]["rlval"][::-1]}}))
        with self.assertRaises(ValueError):
            g.matched(out, probe)

    def test_the_first_round_needs_g0s_samples(self):
        probe, _cfg0, _plan0 = fake_probe(self.home)
        out = self.home / "gf" / "rl" / g.ARM
        cfg, _result = g.check_base(out, probe)
        plan = g.load(out)[1]
        with self.assertRaisesRegex(ValueError, "share G0's first-round samples first"):
            g.phase(cfg, plan, "rollout", 0, (0, 2), probe)
        with self.assertRaises(FileNotFoundError):  # G0 has sealed no first round yet
            g.share(out, probe)


def _row(root, sample, *, supervised=False, token=4):
    return build_step_row(root=root, sample_index=sample, step=1, advantage=0.0 if supervised else (0.5 if sample % 2 else -0.5),
                          prompt_ids=[3], completion_ids=[token], max_length=8,
                          lifecycle_term=0.4 if supervised else 0.0, supervised=supervised)


class DealTests(unittest.TestCase):
    def setUp(self):
        self.settings = u.UpdateSettings(chunk_by="group", optimizer_steps=2, seed=7, **g.SUPERVISED)
        self.sampled = [_row(root, sample) for root in "abcd" for sample in (0, 1)]
        self.forks = [_row(root, fk.FORK_SAMPLE, supervised=True, token=5) for root in ("b", "d", "z", "y", "x")]

    def test_the_sampled_rows_keep_their_deal_and_a_fork_row_joins_its_case(self):
        rows = self.sampled + self.forks
        n = len(self.sampled)
        native = u._group_chunks(self.sampled, self.settings)
        chunks, receipt = g.deal(u._group_chunks, rows, self.settings)
        self.assertEqual([[j for j in chunk if j < n] for chunk in chunks], native)
        self.assertEqual(sorted(sum(chunks, [])), list(range(len(rows))))
        for j in range(n, len(rows)):
            holder = next(position for position, chunk in enumerate(chunks) if j in chunk)
            with_it = {rows[k].root for k in chunks[holder] if k < n}
            if rows[j].root in "abcd":
                self.assertIn(rows[j].root, with_it)
        # Forked cases with no sampled row go to the steps in turn, after the deal.
        self.assertEqual(receipt["forked_cases_without_a_sampled_row"], ["z", "y", "x"])
        self.assertEqual([next(p for p, chunk in enumerate(chunks) if n + k in chunk) for k in (2, 3, 4)], [0, 1, 0])
        self.assertEqual((receipt["sampled_rows"], receipt["fork_rows"], receipt["steps"]), (n, 5, 2))
        self.assertEqual(receipt["batch_digest"], u.batch_digest(self.sampled))
        self.assertEqual(receipt["plan_digest"], u.plan_digest(native))
        self.assertEqual(sum(receipt["fork_rows_per_step"]), 5)
        self.assertEqual(sum(step["sampled"] for step in receipt["kl_tokens_per_step"]), n)
        self.assertEqual(sum(step["forks"] for step in receipt["kl_tokens_per_step"]), 5)
        # Without fork rows the deal is the native one and the digests are the update's own.
        alone, plain = g.deal(u._group_chunks, self.sampled, self.settings)
        self.assertEqual(alone, native)
        self.assertEqual((plain["fork_rows"], plain["batch_digest"]), (0, receipt["batch_digest"]))

    def test_dealt_with_the_forks_the_sampled_rows_would_move(self):
        """Why the forks' rows are added after the deal: one more group in the shuffle moves the others."""
        moved = 0
        for seed in range(20):
            settings = u.UpdateSettings(chunk_by="group", optimizer_steps=2, seed=seed, **g.SUPERVISED)
            rows = self.sampled + self.forks
            n = len(self.sampled)
            together = [[j for j in chunk if j < n] for chunk in u._group_chunks(rows, settings)]
            moved += int(together != u._group_chunks(self.sampled, settings))
            kept, _receipt = g.deal(u._group_chunks, rows, settings)
            self.assertEqual([[j for j in chunk if j < n] for chunk in kept], u._group_chunks(self.sampled, settings))
        self.assertGreater(moved, 0)

    def test_other_rows_and_other_settings_are_refused(self):
        with self.assertRaises(ValueError):  # the update reads supervised rows otherwise than declared
            g.deal(u._group_chunks, self.sampled + self.forks, u.UpdateSettings(chunk_by="group", optimizer_steps=2))
        with self.assertRaises(ValueError):  # dealt by trajectory, a group is split
            g.deal(u._chunks, self.sampled + self.forks, u.UpdateSettings(optimizer_steps=2, **g.SUPERVISED))
        with self.assertRaises(ValueError):  # a supervised row that is not a fork's
            g.deal(u._group_chunks, self.sampled + [_row("b", -1, supervised=True)], self.settings)
        with self.assertRaises(ValueError):  # a sampled row after the forks' rows
            g.deal(u._group_chunks, self.sampled + self.forks + [_row("e", 0)], self.settings)


def _record():
    def branch(tool, value, solved, **more):
        return {"state": 0, "tool": tool, "status": fk.STATUS_RAN, "action": {"tool": tool, "arguments": {}}, "executed": True,
                "error_code": None, "return": value, "solved": solved, "strict_solved": solved, "declared": "resolved",
                "actions": 2, "outcome": "resolved", "continuation": [], "seconds": 0.1, "arguments": fk.ARGUMENTS_GREEDY, **more}

    record = {
        "contract": fk.FORK_CONTRACT, "scenario_id": "case", "class": "hif", "settings": {},
        "own": {"return": -0.51, "solved": False, "strict_solved": False, "declared": "resolved", "actions": 1,
                "outcome": "resolved", "steps": []},
        "states": 1, "seconds": {"own": 0.1, "total": 1.0},
        "branches": [branch("finish", -0.01, False, declared="unresolved", arguments=fk.ARGUMENTS_GIVEN),
                     branch("locate_hif", 0.97, True),
                     {"state": 0, "tool": "undo", "status": fk.STATUS_INVALID, "action": None, "arguments": fk.ARGUMENTS_GREEDY}],
    }
    record["better"] = fk.better_branches(record, 0.1)
    return record


class ScalarTests(Folder):
    def test_the_kept_record_holds_no_truth_and_selects_the_same_rows(self):
        record = _record()
        payload = {"record": record, "observations": {"0": {"contract": "minimal_env_v2"}}}
        before = copy.deepcopy(payload)
        kept, whole = g.scalar_payload(payload)
        self.assertEqual(payload, before)
        self.assertEqual(whole, record)
        self.assertFalse(g.is_scalar(whole))
        self.assertTrue(g.is_scalar(kept["record"]))
        self.assertEqual(kept["observations"], payload["observations"])
        self.assertEqual(kept["record"]["class"], "unknown")
        self.assertNotIn(True, [part.get(name) for part in [kept["record"]["own"], *kept["record"]["branches"],
                                                           *kept["record"]["better"]] for name in g.TRUTH_FIELDS])

        def chosen(source):
            return [(item["state"], item["tool"], item["return"], item["margin"]) for item in fk.better_branches(source, 0.1)]

        self.assertEqual(chosen(kept["record"]), chosen(whole))
        self.assertEqual(chosen(whole), [(0, "locate_hif", 0.97, 0.97 + 0.51)])
        # Everything but the truth fields and the class is the record the fork code wrote.
        for part, source in zip([kept["record"]["own"], *kept["record"]["branches"]], [whole["own"], *whole["branches"]]):
            self.assertEqual({k: v for k, v in part.items() if k not in g.TRUTH_FIELDS},
                             {k: v for k, v in source.items() if k not in g.TRUTH_FIELDS})

    def test_the_whole_record_goes_to_the_audit_folder_only(self):
        record = _record()
        root = {"execution": {"scenario_id": "case"}}
        made = g.scalar_fork_case(lambda case, **options: {"record": copy.deepcopy(record), "observations": {}},
                                  self.home / "fork_audit")(root, settings=None)
        self.assertTrue(g.is_scalar(made["record"]))
        self.assertEqual(g.read(self.home / "fork_audit" / "case.json"), {"case": "case", "record": record})

    def test_the_summary_drops_the_counts_a_scalar_record_cannot_give(self):
        kept, whole = g.scalar_payload({"record": _record()})
        read = fk.summarize([whole])
        self.assertEqual(read["totals"]["unrepaired_cases_one_forced_step_repairs"], 1)
        summary = g.scalar_summary(fk.summarize([kept["record"]]))
        self.assertFalse(set(g.TRUTH_TOTALS) & set(summary["totals"]))
        self.assertNotIn("by_class", summary)
        self.assertNotIn("first_repairing_branch_by_tool", summary)
        self.assertNotIn("total_of_branches_that_repair_an_unrepaired_case", summary["margin"])
        self.assertEqual(summary["totals"]["states_with_a_better_branch"], read["totals"]["states_with_a_better_branch"])
        self.assertEqual(summary["margin"]["total"], read["margin"]["total"])


class KeptBranchTests(Folder):
    def test_a_finished_branch_is_not_run_again(self):
        ran = []

        def original(root, **options):
            ran.append(options["tool"])
            return {"state": len(options["prefix"]), "tool": options["tool"], "status": fk.STATUS_RAN, "action": {"tool": options["tool"], "arguments": {}},
                    "return": 0.25, "solved": True, "continuation": [("finish", 1)], "seconds": {"episode": 2.0}}

        root = {"execution": {"scenario_id": "case"}}
        run = g.kept_branches(original, self.home / "branches")
        options = dict(env=None, policy=None, prefix=[{"tool": "inspect", "arguments": {"view": "estimate"}}], digests=["a", "b"],
                       tool="undo", weights=None, forced_policy=None, seen={"x"}, given=None, stop_on_refused_call=True,
                       ignore_noop_inspect=True)
        first = run(root, **options)
        self.assertEqual(run(root, **options), first)
        self.assertEqual(g.kept_branches(original, self.home / "branches")(root, **options), first)  # another start of the job
        self.assertEqual(ran, ["undo"])
        self.assertEqual(first["continuation"], [["finish", 1]])  # as it reads back, kept or new
        # Anything that decides the branch names another one: the tried calls, the states before, the call given.
        for change in ({"seen": {"x", "y"}}, {"digests": ["a", "c"]}, {"prefix": [None]}, {"tool": "finish", "given": dict(RESOLVED)},
                       {"stop_on_refused_call": False}):
            run(root, **{**options, **change})
        run({"execution": {"scenario_id": "other"}}, **options)
        self.assertEqual(len(ran), 7)
        self.assertEqual(len(list((self.home / "branches").glob("*/*.json"))), 7)
        with self.assertRaises(ValueError):
            run(root, **{**options, "forced_policy": object()})


class OtherArmTests(Folder):
    def test_an_arm_of_another_cell_is_read_by_its_manifest(self):
        folder = self.home / "rl" / "G2"
        self.assertEqual(e.finished_plain(folder), (None, "no manifest"))
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({"iteration": 1, "phase": "evaluate"}))
        self.assertEqual(e.finished_plain(folder), (None, "the run is at round 1, phase evaluate"))
        (folder / "manifest.json").write_text(json.dumps({"iteration": 2, "phase": "rollout"}))
        self.assertEqual(e.finished_plain(folder), (folder / "iteration_001" / "evaluation" / "episodes", None))


class _Cut(BaseException):
    """A stop the episode runner does not turn into an invalid call: the job was preempted."""


@unittest.skipUnless(DATA is not None and (DATA / "rltrain.json").is_file() and (DATA / "rlval.json").is_file(),
                     "V2_PROBE_DATA does not name the probe's data (rltrain.json, rlval.json)")
class DryRun(Folder):
    """Both rounds of G0 and of GF on the probe's 64 + 128 cases, in the real environment, with the stand-in model."""

    def test_two_rounds_beside_g0(self):
        started = time.perf_counter()
        probe, cfg0, plan0 = fake_probe(self.home, DATA)
        home = self.home / "gf"
        out = home / "rl" / g.ARM
        with stand_ins(), contextlib.redirect_stdout(io.StringIO()):
            # G0, as the probe runs it: the reference arm.
            for it in (0, 1):
                for part in (0, 1):
                    t.phase(cfg0, plan0, "rollout", it, (part, 2))
                t.phase(cfg0, plan0, "rollout", it)
                t.phase(cfg0, plan0, "update", it)
                if it == 1:
                    for part in (0, 1):
                        t.phase(cfg0, plan0, "evaluate", it, (part, 2))
                t.phase(cfg0, plan0, "evaluate", it)
            with t.runtime(cfg0):  # the starting adapter on the development cases, as the supervised cell's evaluation
                rt.greedy_evaluation(cfg0, adapter=str(probe / "frozen"), out=self.home / "sft", shard=None, head={"baseline": True})
            sft = self.home / "sft" / "evaluation"  # the folder that holds episodes/, as the supervised cell's does

            # GF: the plan, G0's first-round samples, the forks, the update.
            cfg, _result = g.check_base(out, probe)
            plan = g.load(out)[1]
            self.assertEqual(g.share(out, probe)["groups"], 32)
            first = rt.iteration_dir(cfg, 0)
            with self.assertRaisesRegex(ValueError, "finish all fork shards first"):
                g.phase(cfg, plan, "rollout", 0, None, probe)
            # A fork shard cut off in the middle of a case goes on at the branch it was in.
            finished, branch = [], fk.run_branch

            def counted(root, **options):
                if cut["after"] is not None and len(finished) >= cut["after"]:
                    raise _Cut()
                result = branch(root, **options)
                finished.append((rt.scenario_root(root), len(options["prefix"]), options["tool"], json.dumps(options.get("given"), sort_keys=True),
                                 tuple(sorted(options.get("seen") or ()))))
                return result

            cut = {"after": 7}
            with patch.object(fk, "run_branch", counted):
                with self.assertRaises(_Cut):
                    g.phase(cfg, plan, "rollout", 0, (0, 2), probe)
                self.assertEqual(len(finished), 7)
                self.assertEqual(g.branches_measured(cfg, 0)["branches"], 7)
                self.assertFalse(fk.ForkStore(first / "forks").has(finished[-1][0]))
                cut["after"] = None
                for part in (0, 1):
                    g.phase(cfg, plan, "rollout", 0, (part, 2), probe)
            self.assertEqual(len(finished), len(set(finished)))  # no branch ran twice
            g.phase(cfg, plan, "rollout", 0, None, probe)
            self.assertEqual(g.read(first / "groups.json"), g.read(probe / "rl" / "G0" / "iteration_000" / "groups.json"))
            self.assertEqual(g.read(first / "forks.json")["weights"], t.weights(probe / "frozen"))

            def interrupted(*args, **options):
                model, processor, side = toy.load(*args, **options)
                model.fail_after = 85
                return model, processor, side

            with patch.object(rt, "load_trainable_model", interrupted), self.assertRaises(_Preempted):
                g.phase(cfg, plan, "update", 0, None, probe)
            self.assertEqual(rt.load_manifest(cfg).phase, "update")
            g.phase(cfg, plan, "update", 0, None, probe)
            g.phase(cfg, plan, "evaluate", 0, None, probe)
            for part in (0, 1):
                g.phase(cfg, plan, "rollout", 1, (part, 2), probe)
            g.phase(cfg, plan, "rollout", 1, None, probe)
            g.phase(cfg, plan, "update", 1, None, probe)
            for part in (0, 1):
                g.phase(cfg, plan, "evaluate", 1, (part, 2), probe)
            g.phase(cfg, plan, "evaluate", 1, None, probe)
            self.assertEqual(g.status(out), "2 rollout")
            comparison = e.compare(probe, home, g2_home=self.home / "absent", sft=sft)
            audit = e.audit(home)

        # The first update: G0's batch and deal, and the forks' rows beside them.
        receipt = g.read(first / "onpolicy.json")
        theirs = g.read(probe / "rl" / "G0" / "iteration_000" / "update_report.json")["update"]
        report = g.read(first / "update_report.json")
        self.assertTrue(receipt["sampled_rows_are_g0s"])
        self.assertEqual(receipt["batch_digest"], theirs["batch_digest"])
        self.assertEqual(receipt["sampled_rows"], theirs["rows"])
        self.assertGreater(receipt["fork_rows"], 0)
        self.assertEqual(report["update"]["supervised_rows"], receipt["fork_rows"])
        self.assertEqual(report["update"]["rows"], theirs["rows"] + receipt["fork_rows"])
        self.assertIsNotNone(report["update"]["resumed_from"])
        self.assertTrue(report["integrity"]["ok"])
        self.assertEqual(report["optimizer"]["steps_after"], 1)
        taught = report["rows"]["one_step_forks"]
        self.assertEqual((taught["rows"], taught["truth_counts"]), (receipt["fork_rows"], g.NOT_RECORDED))
        self.assertIsNone(taught["rows_whose_branch_repairs"])
        second = g.read(rt.iteration_dir(cfg, 1) / "update_report.json")
        self.assertEqual((second["optimizer"]["steps_before"], second["optimizer"]["steps_after"]), (1, 9))
        self.assertEqual(g.read(rt.iteration_dir(cfg, 1) / "onpolicy.json")["steps"], 8)
        self.assertNotEqual(t.weights(rt.iteration_dir(cfg, 1) / "adapter"), t.weights(probe / "rl" / "G0" / "iteration_001" / "adapter"))

        # The trainer's fork records are scalar-only; the whole ones are in the audit folder, case for case.
        for it in (0, 1):
            store = fk.ForkStore(rt.iteration_dir(cfg, it) / "forks")
            records = dict(store.iter())
            self.assertEqual(sorted(records), sorted(plan["draws"][it]))
            self.assertTrue(all(g.is_scalar(payload["record"]) for payload in records.values()))
            self.assertEqual(len(list(g.audit_dir(cfg, it).glob("*.json"))), 32)
            summary = g.read(rt.iteration_dir(cfg, it) / "rollout_summary.json")
            self.assertEqual(summary["store"]["episodes"], 256)
            self.assertEqual(summary["forks"]["cases_forked"], 32)
            self.assertFalse(set(g.TRUTH_TOTALS) & set(summary["forks"]["totals"]))
            read = audit[f"iteration_{it:03d}"]
            self.assertEqual((read["cases_drawn"], read["cases_read"]), (32, 32))
            self.assertEqual(read["totals"]["own_episode_repaired"] + read["totals"]["own_episode_unrepaired"], 32)
            self.assertEqual(read["totals"]["branches"], summary["forks"]["totals"]["branches"])
            self.assertEqual(len(read["by_class"]), 32)
        shown = g.forks_read(cfg, 0)
        self.assertEqual((shown["cases"], len(shown["rows"])), (32, receipt["fork_rows"]))
        self.assertEqual(shown["branches_measured"], shown["branches"])  # every branch of the round was kept as it finished
        self.assertEqual(shown["branches_measured"], len(finished))
        self.assertEqual(shown["measured"]["by_status"], shown["branches_by_status"])

        # The comparison: the probe's measures on the 128 cases, the arms that have not run left out.
        self.assertEqual(comparison["arms"], ["SFT", "G0", g.ARM])
        self.assertEqual(sorted(comparison["arms_left_out"]), ["G1", "G2"])
        self.assertEqual(sorted(comparison["comparisons"]), sorted(["G0_vs_SFT", "GF_vs_SFT", "GF_vs_G0"]))
        self.assertEqual({row["episodes"] for row in comparison["summaries"].values()}, {128})
        self.assertEqual(sum(comparison["cases_per_class"].values()), 128)
        self.assertIsNone(comparison["the_probes_sealed_comparison_reproduced"])
        sealed = {"summaries": {arm: e.plain(comparison["summaries"][arm]) for arm in ("SFT", "G0")},
                  "comparisons": {"G0_vs_SFT": e.plain(comparison["comparisons"]["G0_vs_SFT"])}, "decision": "intervention"}
        (probe / "out").mkdir()
        (probe / "out" / "rl_paired.json").write_text(json.dumps(sealed))
        reference = self.home / "reference.json"
        reference.write_text(json.dumps({case: {"truth": index % 4 != 0} for index, case in enumerate(plan["panel"])}))
        with contextlib.redirect_stdout(io.StringIO()):
            again = e.compare(probe, home, g2_home=self.home / "absent", sft=sft, reference=reference)
        self.assertEqual(again["the_probes_sealed_comparison_reproduced"]["arms"], ["SFT", "G0"])
        self.assertEqual(again["summaries"], comparison["summaries"])
        self.assertEqual(again["solvable"]["cases_a_truth_built_sequence_repairs"], 96)
        for arm, row in again["summaries"].items():
            self.assertEqual(again["solvable"]["solved"][arm] + again["solvable"]["solved_outside"][arm], row["physical"])
        self.assertIn("GF_vs_G0", e._table(again))
        # The other arms.  G1 and G2 have trainers and plans of their own: each is read by its manifest and its
        # episodes.  One that has not finished, or whose folder does not hold the cases, is left out with the reason
        # and stops nothing.
        g0_episodes = probe / "rl" / "G0" / "iteration_001" / "evaluation" / "episodes"
        other = self.home / "g2" / "rl" / "G2"
        shutil.copytree(g0_episodes, other / "iteration_001" / "evaluation" / "episodes")
        (other / "v2_plan.json").write_text(json.dumps({"a plan": "of another cell"}))
        (other / "manifest.json").write_text(json.dumps({"iteration": 1, "phase": "evaluate"}))

        def compared():
            with contextlib.redirect_stdout(io.StringIO()):
                return e.compare(probe, home, g2_home=self.home / "g2", sft=sft)

        early = compared()
        self.assertEqual(early["arms"], ["SFT", "G0", g.ARM])
        self.assertEqual(early["arms_left_out"], {"G1": "no manifest", "G2": "the run is at round 1, phase evaluate"})
        (other / "manifest.json").write_text(json.dumps({"iteration": 2, "phase": "rollout"}))
        one = other / "iteration_001" / "evaluation" / "episodes" / f"{plan['panel'][0]}.json"
        kept = one.read_bytes()
        one.unlink()
        self.assertIn("not readable here: ValueError", compared()["arms_left_out"]["G2"])
        one.write_bytes(kept)
        wide = compared()
        self.assertEqual((wide["arms"], wide["arms_read_by_their_manifest_alone"]), (["SFT", "G0", "G2", g.ARM], ["G2"]))
        self.assertEqual(wide["comparisons"]["G2_vs_G0"]["net"], 0)  # the copy of G0's episodes
        self.assertEqual(wide["comparisons"]["GF_vs_G2"], wide["comparisons"]["GF_vs_G0"])
        self.assertEqual(wide["summaries"]["G0"], comparison["summaries"]["G0"])
        self.assertIn("G2", e._table(wide))
        # G1 is in the probe's sealed comparison once the probe has compared it: its numbers there must come out
        # again from the files read here, or G1 is left out.
        first = probe / "rl" / "G1"
        shutil.copytree(g0_episodes, first / "iteration_001" / "evaluation" / "episodes")
        (first / "manifest.json").write_text(json.dumps({"iteration": 2, "phase": "rollout"}))
        self.assertEqual(compared()["arms"], ["SFT", "G0", "G1", "G2", g.ARM])  # the sealed file does not hold G1 yet
        sealed["summaries"]["G1"] = e.plain(comparison["summaries"]["G0"])
        sealed["comparisons"]["G1_vs_G0"] = e.plain(wide["comparisons"]["G2_vs_G0"])
        (probe / "out" / "rl_paired.json").write_text(json.dumps(sealed))
        whole = compared()
        self.assertEqual(whole["the_probes_sealed_comparison_reproduced"]["arms"], ["SFT", "G0", "G1"])
        self.assertEqual(whole["the_probes_sealed_comparison_reproduced"]["comparisons"], ["G0_vs_SFT", "G1_vs_G0"])
        self.assertEqual(whole["arms_read_by_their_manifest_alone"], ["G1", "G2"])
        sealed["comparisons"]["G1_vs_G0"]["net"] += 1
        (probe / "out" / "rl_paired.json").write_text(json.dumps(sealed))
        apart = compared()
        self.assertEqual(apart["arms"], ["SFT", "G0", "G2", g.ARM])
        self.assertEqual(apart["arms_left_out"], {"G1": "the probe's sealed comparison G1_vs_G0 is not reproduced"})
        del sealed["summaries"]["G1"], sealed["comparisons"]["G1_vs_G0"]
        sealed["summaries"]["G0"]["physical"] += 1
        (probe / "out" / "rl_paired.json").write_text(json.dumps(sealed))
        with self.assertRaisesRegex(ValueError, "sealed summary of G0 is not reproduced"):
            e.compare(probe, home, g2_home=self.home / "absent", sft=sft)
        print(json.dumps({"dry_run_seconds": round(time.perf_counter() - started, 1),
                          "first_update": {k: receipt[k] for k in ("sampled_rows", "fork_rows", "fork_rows_per_step", "kl_tokens_per_step")},
                          "second_update": {k: g.read(rt.iteration_dir(cfg, 1) / "onpolicy.json")[k]
                                            for k in ("sampled_rows", "fork_rows", "fork_rows_per_step")},
                          "forks_round_0": {k: shown[k] for k in ("cases_with_branches", "cases_skipped_as_unbeatable", "states",
                                                                   "branches", "branches_by_status", "forced_calls_refused", "seconds",
                                                                   "own_episode_calls", "measured")},
                          "rows_by_tool": taught["rows_by_tool"],
                          "solved_of_128": {arm: row["physical"] for arm, row in comparison["summaries"].items()},
                          "GF_vs_G0": {k: comparison["comparisons"]["GF_vs_G0"][k] for k in ("wins", "losses", "net")}}))


if __name__ == "__main__":
    unittest.main()
