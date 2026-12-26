"""GF: G0 with one-step forks.  One more arm of the V2 probe study, in a folder of its own.

G0 (``train_v2.py`` of the probe cell ``v2_probe_20261214``) is two on-policy rounds from the supervised adapter
of the second contract on 64 fixed training cases, read on 128 fixed development cases after 9 optimizer steps.
GF is that run with the one-step forks of ``psse_env.minimal.forks`` switched on, as the fork arm of the first
contract ran them (``research/hpc/minimal_rl_20261128/rl_stage_c1_from_stageb.json``).  In every round the
current adapter's greedy episode on each of the round's 32 cases is run once and, at every state of it, every
other tool is forced and the episode continued.  A state whose best branch returns more than going on can still
reach gives one supervised row, weighted by that margin, beside the round's sampled rows.

What is G0's, to the letter.  The runtime (the probe's ``source``), the driver wrapper (``train_v2.py``: the
scalar-only sampler, the two fixed draws, the scoring), the data, the starting adapter, the seed, every setting
of the sampled rows and of the update, and the first round's 256 sampled episodes, which are copied from G0 file
by file and checked against its sealed digests (``share``).  In the first update the sampled rows are G0's batch,
row for row, dealt to the optimizer step as G0 dealt them: the two digests G0's update report holds are required
to be this arm's (``deal``, ``treatment``).  In the second round each arm samples from its own adapter, so there
the rows are not G0's and only the procedure is: the sampled rows are dealt as they would be without the forks.

What differs, and is declared.  ``FORKS`` and ``SUPERVISED``, both taken from the earlier fork arm.  Three of the
four update settings are read by supervised rows alone (how they are normalized, bounded and capped).  The
fourth, ``kl_on_supervised``, holds the forks' rows to the reference too, and by that adds their tokens to the
count the KL term of every row of the step is divided by: the receipt of every update (``onpolicy.json``) holds
both counts per step.  The plan this file seals is G0's plan with those entries replaced, and ``matched`` refuses
anything else.

Scalar-only fork records.  G0's sampler drops every audit field when an episode closes: a stored trajectory
holds its steps and the scalar return.  The forks keep that boundary here.  A fork record as the trainer stores
it holds returns, calls and statuses.  The repaired flags and the case's class, which ``fork_case`` also writes,
go to ``fork_audit/`` under the run's folder: no update reads it, and ``gf_eval.py audit`` reads it afterwards.
Which rows are kept is decided on returns alone, as it always was (``psse_env.minimal.forks.better_branches``).

Forks that go on after a preemption.  Under the second contract the forks of one case take hours (every other
tool at every state of an episode of about ten calls, each continued to its end), and the fork code stores a
case only when all its branches are done.  Here every finished branch is kept as a file (``kept_branches``,
under ``fork_audit``, since a branch as the fork code writes it holds the repaired flags), and a case that was
cut off goes on at the branch it was in.  A kept branch is handed back to the fork code exactly as an unbroken
run would hold it in memory; nothing else reads those files but the smoke's count of seconds.

Use with PYTHONPATH = this folder, the probe's ``code`` and the probe's ``source``, and with the environment
variables ``V`` (the probe's folder: read only) and ``GF`` (this arm's folder).  Rollout phases and the second
evaluation are sharded: run every shard, then close the phase unsharded.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence
from unittest.mock import patch

import train_v2 as t
from psse_env.minimal import forks as fk
from psse_env.rl import update as u

rt = t.rt
require, read, seal, sha = t.require, t.read, t.seal, t.sha

ARM = "GF"
#: The forks of the first contract's fork arm: every other tool at every state, the policy's own decoding for the
#: arguments, the calls that are few (``finish``, the two reductions, the two auxiliary looks) given whole.
FORKS: dict[str, Any] = {
    "enabled": True, "weight": 1.0, "min_gain": 0.1, "argument_samples": 0, "own_tool_samples": 0,
    "state_beam_size": 0, "tool_beam_size": 1, "stop_on_refused_call": True, "ignore_noop_inspect": True,
    "max_consecutive_refused_states": 1, "skip_unbeatable_cases": True,
}
#: How that arm's update read its supervised rows: one weight per case of the step, the per-row bound scaled by
#: the row's weight, the KL penalty on them too, and no push once the call's probability is over 0.75.
SUPERVISED: dict[str, Any] = {
    "supervised_normalization": "groups", "scale_supervised_row_bound": True, "kl_on_supervised": True,
    "supervised_max_seq_logprob": -0.287682,
}
#: What the fork code writes from the hidden truth beside a return: whether the episode or the branch repaired.
TRUTH_FIELDS = ("solved", "strict_solved")
#: The totals of ``psse_env.minimal.forks.summarize`` that count those flags.
TRUTH_TOTALS = (
    "own_episode_repaired", "own_episode_unrepaired", "unrepaired_cases_one_forced_step_repairs",
    "unrepaired_cases_one_forced_step_repairs_in_the_policys_own_decoding",
    "unrepaired_cases_repaired_after_a_refused_call", "better_branches_that_repair_an_unrepaired_case",
)
NOT_RECORDED = "not in the trainer's records (scalar-only): read fork_audit with gf_eval.py audit"


# ------------------------------------------------------------------ the plan


def config(out: Path, train: Any, val: Any, adapter: Any, seed: int = 20261214) -> Any:
    """G0's config with the forks on and the supervised rows read as the earlier fork arm read them."""
    base = t.config(out, train, val, adapter, seed)
    require(base.forks == {"enabled": False} and not set(SUPERVISED) & set(base.update),
            "G0's config already sets what this arm declares")
    cfg = replace(base, forks=dict(FORKS), update={**base.update, **SUPERVISED})
    cfg.validate()
    return cfg


def provenance(cfg: Any) -> dict[str, Any]:
    return dict(t.provenance(cfg), arm=sha(__file__))


def prepare(out: Path, train: Path, val: Path, adapter: Path, seed: int = 20261214) -> Any:
    """Seal the arm's plan: the draws and the panel as ``train_v2.prepare`` takes them, under this arm's config."""
    cfg = config(out, train, val, adapter, seed)
    require(not out.exists() or (out / "v2_plan.json").exists() or not any(out.iterdir()), "refuse unrelated output")
    roots = rt.load_suite(train)
    draws = [[rt.scenario_root(x) for x in t.draw(cfg, roots, it)] for it in (0, 1)]
    panel = [rt.scenario_root(x) for x in rt.load_suite(val)]
    require(len(panel) == 128 and len(set(sum(draws, []) + panel)) == 192, "wrong size or overlapping suites")
    require(all(rt.scenario_root(x) == x["execution"]["scenario_id"] for x in roots), "invalid root key")
    seal(out / "v2_plan.json", dict(source=provenance(cfg), draws=draws, panel=panel))
    return cfg


def load(out: Path) -> tuple[Any, dict[str, Any]]:
    plan = read(out / "v2_plan.json")
    q = plan["source"]["config"]
    cfg = config(out, q["training_suite"], q["development_suite"], q["initial_adapter"], q["seed"])
    require(provenance(cfg) == plan["source"], "GF source changed")
    return cfg, plan


def declared(g0_plan: Mapping[str, Any], out: Path) -> dict[str, Any]:
    """G0's plan as this arm's plan must read: the declared entries replaced, and nothing else."""
    plan = copy.deepcopy(dict(g0_plan))
    cfg = plan["source"]["config"]
    require(cfg["forks"] == {"enabled": False} and not set(SUPERVISED) & set(cfg["update"]),
            "G0's plan is not a run without forks")
    cfg["output_dir"] = str(out)
    cfg["forks"] = dict(FORKS)
    cfg["update"] = {**cfg["update"], **SUPERVISED}
    plan["source"]["arm"] = sha(__file__)
    return plan


def matched(out: Path, probe: Path) -> dict[str, Any]:
    """Refuse a plan that is not G0's with the declared differences, on the probe's ordered case ids."""
    mine = read(out / "v2_plan.json")
    require(mine == declared(read(probe / "rl" / "G0" / "v2_plan.json"), out),
            "the plan is not G0's with the declared differences")
    ids = read(probe / "data" / "protocol.json")["ids"]
    require(mine["draws"][0] + mine["draws"][1] == ids["rltrain"], "unmatched training ids")
    require(mine["panel"] == ids["rlval"], "unmatched development ids")
    return mine


def check_base(out: Path, probe: Path) -> tuple[Any, dict[str, Any]]:
    cfg = prepare(out, probe / "data" / "rltrain.json", probe / "data" / "rlval.json", probe / "frozen")
    matched(out, probe)
    result = t.check(cfg)
    require(result["ok"] and (result.get("forks") or {}).get("enabled") is True, "the driver's preflight failed")
    return cfg, result


# ------------------------------------------------------------------ the first round's samples


def share(out: Path, probe: Path) -> dict[str, Any]:
    """Copy G0's 32 first-round group files, each checked against the digest G0 sealed.  The phase is not closed
    here: the forks of the same cases are still to be made."""
    cfg, plan = load(out)
    source = probe / "rl" / "G0" / "iteration_000"
    sealed = read(source / "groups.json")
    require(sealed["iteration"] == 0 and sorted(sealed["groups"]) == sorted(plan["draws"][0])
            and sealed["weights"] == t.weights(cfg.initial_adapter), "G0's first round is not this arm's first round")
    theirs = rt.TrajectoryStore(source / "trajectories")
    mine = rt.TrajectoryStore(rt.iteration_dir(cfg, 0) / "trajectories")
    for root, digest in sealed["groups"].items():
        require(sha(theirs._path(root)) == digest, f"G0's samples of {root} changed")
        target = mine._path(root)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part")
            shutil.copyfile(theirs._path(root), partial)
            os.replace(partial, target)
        require(sha(target) == digest, f"the copy of {root} is not G0's file")
    receipt = {"from": str(source), "groups_json": sha(source / "groups.json"), "groups": len(sealed["groups"])}
    seal(out / "shared.json", receipt)
    return receipt


# ------------------------------------------------------------------ scalar-only fork records


def scalar_payload(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A forked case as the trainer keeps it, and the record as the fork code wrote it (for the offline audit).

    The kept record loses nothing a row is chosen or rendered from: returns, calls, statuses, the states'
    observations.  The repaired flags are set to null and the class to ``unknown``.
    """
    whole = copy.deepcopy(dict(payload["record"]))
    kept = copy.deepcopy(whole)
    kept["class"] = "unknown"
    for part in [kept["own"], *kept.get("branches", []), *kept.get("better", []), *kept.get("harmful", [])]:
        for name in TRUTH_FIELDS:
            if name in part:
                part[name] = None
    return {**dict(payload), "record": kept}, whole


def is_scalar(record: Mapping[str, Any]) -> bool:
    parts = [record["own"], *record.get("branches", []), *record.get("better", []), *record.get("harmful", [])]
    return record.get("class") == "unknown" and all(part.get(name) is None for part in parts for name in TRUTH_FIELDS)


def scalar_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """``psse_env.minimal.forks.summarize`` of scalar-only records, without the counts those records cannot give."""
    kept = dict(summary)
    kept["totals"] = {name: value for name, value in summary["totals"].items() if name not in TRUTH_TOTALS}
    kept["margin"] = {name: value for name, value in summary["margin"].items()
                      if name != "total_of_branches_that_repair_an_unrepaired_case"}
    for name in ("first_repairing_branch_by_tool", "by_class"):
        kept.pop(name, None)
    kept["truth_counts"] = NOT_RECORDED
    return kept


def audit_dir(cfg: Any, it: int) -> Path:
    return Path(cfg.output_dir) / "fork_audit" / f"iteration_{int(it):03d}"


def scalar_fork_case(original: Callable[..., dict[str, Any]], directory: Path) -> Callable[..., dict[str, Any]]:
    """``fork_case`` for the trainer: the whole record goes to ``directory``, the scalar one to the caller."""

    def fork_case(root: Mapping[str, Any], **options: Any) -> dict[str, Any]:
        kept, whole = scalar_payload(original(root, **options))
        case = rt.scenario_root(root)
        path = directory / f"{fk._safe_name(case)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        partial.write_text(json.dumps({"case": case, "record": whole}, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
        os.replace(partial, path)
        return kept

    return fork_case


def branch_dir(cfg: Any, it: int) -> Path:
    return audit_dir(cfg, it) / "branches"


def kept_branches(original: Callable[..., dict[str, Any]], directory: Path) -> Callable[..., dict[str, Any]]:
    """``run_branch`` that keeps every branch it finishes under ``directory`` and hands a kept one back unrun.

    A branch is named by all that decides it: the case, the calls before its state and the digests of the states
    up to it (an own episode that came out differently shares only the common prefix), the forced tool or the
    whole call given, the calls already tried at the state, and the two settings ``run_branch`` reads.  A branch
    is returned as it reads back from its file, kept or new, so a run that was cut off and one that was not hold
    the same values.
    """

    def run_branch(root: Mapping[str, Any], **options: Any) -> dict[str, Any]:
        require(options.get("forced_policy") is None, "a sampled forced call is not kept: the arm samples none")
        case = rt.scenario_root(root)
        named = {"case": case, "prefix": list(options["prefix"]), "digests": [str(value) for value in options["digests"]],
                 "tool": str(options["tool"]), "given": options.get("given"), "seen": sorted(options.get("seen") or ()),
                 "stop_on_refused_call": bool(options.get("stop_on_refused_call")),
                 "ignore_noop_inspect": bool(options.get("ignore_noop_inspect"))}
        key = hashlib.sha256(json.dumps(named, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:40]
        path = directory / fk._safe_name(case) / f"{key}.json"
        if not path.is_file():
            branch = original(root, **options)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            partial.write_text(json.dumps({"case": case, "state": len(named["prefix"]), "tool": named["tool"], "branch": branch},
                                          allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            os.replace(partial, path)
        return read(path)["branch"]

    return run_branch


# ------------------------------------------------------------------ the update's rows


def deal(native: Callable[..., list[list[int]]], rows: Sequence[Any], settings: Any) -> tuple[list[list[int]], dict[str, Any]]:
    """The sampled rows dealt to the optimizer steps as they are without the forks; each fork row then joins the
    step that holds its case.

    Dealt together, a forked case with no sampled row in the batch would be one more group in the shuffle and
    every group would land elsewhere.  Such a case's rows go to the steps in turn, after the deal.  The receipt
    holds the digest of the sampled rows and of their deal: in the first round both are G0's.
    """
    require(settings.chunk_by == "group", "the arm deals whole groups, as G0 does")
    require(all(getattr(settings, name) == value for name, value in SUPERVISED.items()),
            "the update does not read supervised rows as the arm declares")
    n = next((j for j, row in enumerate(rows) if row.supervised), len(rows))
    require(not any(row.supervised or row.lifecycle_term for row in rows[:n]), "unexpected supervision in the sampled rows")
    require(all(row.supervised and row.sample_index == fk.FORK_SAMPLE and not getattr(row, "deterrence", False)
                for row in rows[n:]), "the rows after the sampled ones are not the forks' rows")
    sampled = list(rows[:n])
    chunks = [list(chunk) for chunk in native(sampled, settings)]
    require(chunks and sorted(sum(chunks, [])) == list(range(n)), "the sampled rows are not dealt once each")
    receipt: dict[str, Any] = {"sampled_rows": n, "batch_digest": u.batch_digest(sampled),
                               "plan_digest": u.plan_digest(chunks), "steps": len(chunks)}
    home: dict[str, int] = {}
    for position, chunk in enumerate(chunks):
        for j in chunk:
            require(home.setdefault(rows[j].root, position) == position, "a group's sampled rows are in two steps")
    without: list[str] = []
    for j in range(n, len(rows)):
        root = rows[j].root
        if root not in home:
            home[root] = len(without) % len(chunks)
            without.append(root)
        chunks[home[root]].append(j)
    require(sorted(sum(chunks, [])) == list(range(len(rows))), "a row is missing from the deal")

    def tokens(chunk: Sequence[int], forks: bool) -> int:
        return sum(int(rows[j].multiplicity) * int(rows[j].completion_tokens) for j in chunk if (j >= n) == forks)

    receipt.update(
        fork_rows=len(rows) - n, fork_rows_per_step=[sum(1 for j in chunk if j >= n) for chunk in chunks],
        forked_cases_without_a_sampled_row=without,
        # The KL term of a step is divided by both counts together (``kl_on_supervised``); G0's by the first alone.
        kl_tokens_per_step=[{"sampled": tokens(chunk, False), "forks": tokens(chunk, True)} for chunk in chunks])
    return chunks, receipt


@contextmanager
def treatment(cfg: Any, it: int, op: str, probe: Path | None = None) -> Iterator[None]:
    """What the arm adds to a phase of the driver.  A rollout keeps scalar-only fork records and every finished
    branch; an update checks its rows and deals them (``deal``), and in the first round requires the sampled rows
    to be G0's batch."""
    folder = rt.iteration_dir(cfg, it)
    if op == "rollout":
        summary = rt.fork_summary
        with patch.object(fk, "fork_case", scalar_fork_case(fk.fork_case, audit_dir(cfg, it))), patch.object(
                fk, "run_branch", kept_branches(fk.run_branch, branch_dir(cfg, it))), patch.object(
                rt, "fork_summary", lambda store, drawn: scalar_summary(summary(store, drawn))):
            yield
        return
    if op != "update":
        yield
        return
    build, taught, chunk = rt.build_rows, rt.fork_rows, u._group_chunks

    def sampled_rows(groups: Any, **options: Any) -> tuple[list[Any], dict[str, Any]]:
        rows, report = build(groups, **options)
        require(not any(row.supervised or row.lifecycle_term for row in rows), "expected the sampled rows alone")
        return rows, report

    def fork_rows(payloads: Sequence[Mapping[str, Any]], **options: Any) -> tuple[list[Any], dict[str, Any]]:
        require(all(is_scalar(payload["record"]) for payload in payloads), "a fork record holds a truth field")
        rows, report = taught(payloads, **options)
        report = dict(report, rows_whose_branch_repairs=None, weight_of_rows_whose_branch_repairs=None,
                      truth_counts=NOT_RECORDED)
        return rows, report

    def chunks(rows: Sequence[Any], settings: Any) -> list[list[int]]:
        dealt, receipt = deal(chunk, rows, settings)
        receipt["iteration"] = int(it)
        if it == 0 and probe is not None:
            theirs = read(probe / "rl" / "G0" / "iteration_000" / "update_report.json")["update"]
            require(theirs["batch_digest"] == receipt["batch_digest"]
                    and theirs["row_accounting"]["plan_digest"] == receipt["plan_digest"],
                    "the first update's sampled rows or their deal are not G0's")
            receipt["sampled_rows_are_g0s"] = True
        seal(folder / "onpolicy.json", receipt)
        return dealt

    with patch.object(rt, "build_rows", sampled_rows), patch.object(rt, "fork_rows", fork_rows), patch.object(
            u, "_group_chunks", chunks):
        yield


# ------------------------------------------------------------------ the phases


def fork_digest(cfg: Any, plan: Mapping[str, Any], it: int) -> dict[str, Any]:
    """The round's fork files, as the update must find them: one per drawn case, scalar-only, made under the
    arm's settings."""
    folder = rt.iteration_dir(cfg, it)
    store = fk.ForkStore(folder / "forks")
    drawn = plan["draws"][it]
    require(all(store.has(case) for case in drawn), "finish all fork shards first")
    settings = asdict(cfg.fork_settings())
    for case in drawn:
        record = store.read(case)["record"]
        require(record["scenario_id"] == case and record["settings"] == settings and is_scalar(record),
                f"the fork record of {case} is not this arm's")
    adapter = Path(cfg.initial_adapter) if it == 0 else rt.iteration_dir(cfg, 0) / "adapter"
    return dict(weights=t.weights(adapter), iteration=int(it), forks={case: sha(store._path(case)) for case in drawn})


def phase(cfg: Any, plan: Mapping[str, Any], op: str, it: int, shard: tuple[int, int] | None = None,
          probe: Path | None = None) -> None:
    """A phase of G0's driver wrapper with the arm's treatment around it."""
    require(it in (0, 1), "the arm has two rounds")
    folder = rt.iteration_dir(cfg, it)
    if op == "rollout" and it == 0:
        # The first round's samples are G0's.  A shard that found a group missing would draw its own.
        groups = rt.TrajectoryStore(folder / "trajectories")
        require(all(groups.has_group(case, int(cfg.samples_per_root)) for case in plan["draws"][0])
                and (Path(cfg.output_dir) / "shared.json").is_file(), "share G0's first-round samples first")
    if op == "update":
        require(read(folder / "forks.json") == fork_digest(cfg, plan, it), "the forks changed after the rollout closed")
    elif op == "rollout" and shard is None:
        seal(folder / "forks.json", fork_digest(cfg, plan, it))
    with treatment(cfg, it, op, probe):
        t.phase(cfg, plan, op, it, shard)
    if op == "rollout" and shard is None and it == 0 and probe is not None:
        require(read(folder / "groups.json") == read(probe / "rl" / "G0" / "iteration_000" / "groups.json"),
                "the first round closed on other samples than G0's")
    if op == "update":
        report = read(folder / "update_report.json")
        receipt = read(folder / "onpolicy.json")
        require(report["update"]["supervised_rows"] == receipt["fork_rows"], "the update did not train the forks' rows the receipt names")
        # The update's own digest covers every row: it is the sampled rows' digest exactly when no fork row was added.
        require((report["update"]["batch_digest"] == receipt["batch_digest"]) == (receipt["fork_rows"] == 0),
                "the update's batch is not the receipt's sampled rows and forks' rows")
        require(it != 0 or probe is None or receipt.get("sampled_rows_are_g0s") is True, "the pairing with G0 was not checked")


def status(out: Path) -> str:
    cfg, _plan = load(out)
    manifest = rt.load_manifest(cfg)
    return f"{manifest.iteration} {manifest.phase}"


def branches_measured(cfg: Any, it: int) -> dict[str, Any]:
    """Every branch kept so far, of finished cases and of one that is under way: how many, and how long they took.
    Statuses, calls and seconds only."""
    paths = sorted(branch_dir(cfg, it).glob("*/*.json"))
    kept = [read(path)["branch"] for path in paths]
    ran = [branch for branch in kept if branch["status"] == fk.STATUS_RAN]
    seconds = [float((branch.get("seconds") or {}).get("episode") or 0.0) for branch in ran]
    calls = [len(branch.get("continuation") or []) for branch in ran]
    return {
        "cases": len({path.parent.name for path in paths}), "branches": len(kept),
        "by_status": dict(sorted(Counter(branch["status"] for branch in kept).items())),
        "forced_calls_refused": sum(1 for branch in ran if not branch.get("executed")),
        "ended_at_the_forced_call": sum(1 for branch in ran if not branch.get("continuation")),
        "calls_after_the_forced_one": {"mean": round(sum(calls) / len(calls), 2), "most": max(calls)} if calls else None,
        "seconds": {"all": round(sum(seconds), 1), "mean": round(sum(seconds) / len(seconds), 1),
                    "longest": round(max(seconds), 1)} if seconds else None,
    }


def forks_read(cfg: Any, it: int) -> dict[str, Any]:
    """What the forks of a round found so far, from the trainer's scalar-only records: counts and seconds."""
    store = fk.ForkStore(rt.iteration_dir(cfg, it) / "forks")
    records = [payload["record"] for _case, payload in store.iter()]
    branches = [branch for record in records for branch in record["branches"]]
    ran = [branch for branch in branches if branch["status"] == fk.STATUS_RAN]
    seconds = sum(float(record["seconds"]["total"]) for record in records)
    forked = [record for record in records if record["branches"]]
    measured = branches_measured(cfg, it)
    return {
        "branches_measured": measured["branches"], "measured": measured,
        "iteration": int(it), "cases": len(records), "cases_with_branches": len(forked),
        "cases_skipped_as_unbeatable": sum(1 for record in records if record.get("skipped_unbeatable")),
        "states": sum(int(record["states"]) for record in forked), "branches": len(branches),
        "branches_by_status": dict(sorted(Counter(branch["status"] for branch in branches).items())),
        "branches_by_arguments": dict(sorted(Counter(str(branch.get("arguments")) for branch in branches).items())),
        "forced_calls_refused": sum(1 for branch in ran if not branch.get("executed")),
        "forced_prefixes": {"checked": sum(1 for branch in branches if "prefix_canonical" in branch),
                            "canonical": sum(1 for branch in branches if branch.get("prefix_canonical"))},
        # Of the stint that finished each case: a case that went on after a preemption counts its last stint alone.
        "seconds": round(seconds, 1),
        "own_episode_calls": {"mean": round(sum(int(record["own"]["actions"]) for record in records) / len(records), 2),
                              "of_cases_with_branches": round(sum(int(record["own"]["actions"]) for record in forked) / len(forked), 2)
                              if forked else None} if records else None,
        "rows": [{"case": record["scenario_id"], "state": item["state"], "tool": item["tool"], "margin": round(float(item["margin"]), 4)}
                 for record in records for item in record.get("better", [])],
        "summary": scalar_summary(fk.summarize(records)) if records else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("op", choices=("prepare", "share", "status", "rollout", "update", "evaluate", "forks"))
    parser.add_argument("--iteration", type=int, choices=(0, 1))
    parser.add_argument("--shard")
    args = parser.parse_args()
    probe = Path(os.environ["V"]).resolve()
    out = (Path(os.environ["GF"]) / "rl" / ARM).resolve()
    if args.op == "prepare":
        _cfg, result = check_base(out, probe)
        print(json.dumps(result))
        return
    if args.op == "share":
        print(json.dumps(share(out, probe)))
        return
    if args.op == "status":
        print(status(out))
        return
    cfg, plan = load(out)
    matched(out, probe)
    require(args.iteration is not None, "name the round with --iteration")
    if args.op == "forks":
        print(json.dumps(forks_read(cfg, args.iteration), indent=1))
        return
    shard = rt.parse_shard(args.shard)
    if args.op == "update" or shard is not None:
        import torch

        require(torch.cuda.device_count() == 1, "each GPU worker must see exactly one device")
    phase(cfg, plan, args.op, args.iteration, shard, probe)


if __name__ == "__main__":
    main()
