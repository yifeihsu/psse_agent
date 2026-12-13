"""What a forced step did at the state a model stopped on: the stored one-step forks, read with the truth beside them.

    python -m research.minimal_env.fork_stops replay --suite SUITE.json [SUITE.json ...] --forks DIR \\
        --output STOPS.jsonl [--only NAME ...] [--skip TEXT ...] [--workers N] [--limit N]
    python -m research.minimal_env.fork_stops read --input STOPS.jsonl [--groups GROUPS.json] [--output REPORT.json] \\
        [--shift-level S] [--drop-level D]
    python -m research.minimal_env.fork_stops looks --episodes DIR --output LOOKS.json [--skip TEXT ...] [--min-episodes N]

A run of the RL driver with forks (``research.minimal_env.rl_train``, ``psse_env.minimal.forks``) stores, for
every case it draws, the current adapter's greedy episode and, at every state of that episode, one branch per
other tool: the tool is forced, the model writes the arguments itself and then goes on greedily.  The branches at
the episode's last state are therefore stored answers to a question the evaluations cannot ask: had this adapter
been made to look at the breakers (or to fit a line, or to undo) where it finished, what would it have done with
what it then read?

``replay`` reads a folder of fork stores (``DIR/<store>/cases/<case>.json``, each ``{"case", "record"}`` as
``ForkStore`` writes them; the stored observations are not needed).  For every record it replays the own episode
in ``MinimalDiagnosisEnv`` and checks each call's result and the episode's outcome against the record; a record
that does not reproduce is reported and read no further.  At the state the last call was chosen on (the stop) the
truth says what is left and what is damaged (``scoring.physical_comparison``), the estimate says whether its test
passes, and the substation estimate is computed whether or not the model had looked.  Then every branch of that
state that ran is replayed (the calls before the stop, the forced call, the stored continuation) and labelled:

* a forced ``inspect``: which table of which version it asked for, and, where it is the breaker table of the
  current version, the breaker with the largest score and where a breaker the truth says is wrong stands in it;
* a forced ``correct_parameters``: whether the fitted line is one the truth says is wrong, what the fit shows (R
  and X after over before, the fall of the chi-square) and whether the line is within tolerance after;
* a forced ``undo``: the version it goes back to, and the errors left and healthy objects damaged after it;
* every forced correction: whether it is still in effect when the branch ends;
* every call of the continuation: the version, the errors left and the healthy objects damaged at the state it is
  made on, and whether it is on the truth's path (``stopping_states.off_path``);
* the branch's end: repaired or not, what is left and damaged, and what was declared.

A refused call changes nothing but the history and the count of actions, so a stop that follows refused calls is
the same state of the case as the states before them.  A run that does not fork a state after repeated refusals
(its setting ``max_consecutive_refused_states``) holds that stop's branches at the latest of those states it did
fork, and they are read there (``stop_states``).

A record also keeps what the run that stored it took as the better branch of the stop (``better_at_the_stop``:
that run's training target there, under its own settings) and every stored branch that ends repaired with the
state it leaves the own episode at (``repairing``), so that ``read`` can say whether a case is within reach of one
forced step at its stop, only at an earlier state, or at none.  A store that keeps a forced call and its return
without the calls that followed (the contract ``minimal_scalar_forks_v1``) cannot be read this way: its records
are counted and left out.

``read`` counts those records.  The stops are split by what the truth says of them (repaired; a breaker, a line
or a meter left) and by whether the estimator's test passes there, and the unrepaired ones also by whether a
healthy object stands damaged.  The stores are grouped by ``GROUPS.json``: ``{"groups": {group: [store name or
prefix*, ...]}, "same_adapter": [[store, ...], ...]}``.  The first matching group wins and a store that matches
none is left out; without the file a store's group is its name up to ``__iteration_``.  Stores listed together
under ``same_adapter`` forked one adapter (two runs from the same start): an own episode that two of them hold for
the same case counts once.  A fit "shows a change" when its shift and the fall of the chi-square are both over the
levels given (the defaults are the levels ``passing_stops trial`` found to flag 5% of the fits of healthy lines at
repaired finishes of the control's training pass).

``looks`` reads stored evaluations instead (``DIR/<evaluation>/episodes/<case>.json``, the episodes as an
evaluation writes them) and counts, per evaluation, how often the adapter looks by itself: the looks carried out,
the episodes with a second one, and the episodes with a look after their last carried-out correction or ``undo``
(of any table, and of the breakers of the version the episode ends on).  No truth is read for it.

A forced step is an intervention of the harness and the truth is the scorer: this is a measurement on recorded
cases, like the forks themselves.  Nothing here reaches a prompt or a training row, and nothing here is a rule
for a model, a controller or a screen.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.minimal_env import passing_stops  # noqa: E402
from research.minimal_env import stopping_states  # noqa: E402
from research.minimal_env.stopping_states import (  # noqa: E402
    CORRECT_MEASUREMENTS,
    CORRECT_PARAMETERS,
    CORRECT_TOPOLOGY,
    FINISH,
    INSPECT,
    UNDO,
    VIEW_BREAKERS,
)

FORK_STOPS_CONTRACT = "minimal_fork_stops_v1"
CORRECTIONS = (CORRECT_TOPOLOGY, CORRECT_PARAMETERS, CORRECT_MEASUREMENTS)
#: The levels of ``passing_stops trial`` on the control adapter's training pass (cell README, section 15): the
#: shift and the fall of the chi-square that 5% of the fits of healthy lines at repaired finishes exceed.
DEFAULT_SHIFT_LEVEL = 0.284
DEFAULT_DROP_LEVEL = 2.198
#: What a stop leaves, in the order a stop with several kinds is named by.
KIND_ORDER = ("breaker", "line", "meter", "line_status")
STATUS_RAN = "ran"


# ------------------------------------------------------------------ what a table shows


def table_reading(rows: Sequence[Mapping[str, Any]] | None, wrong: set[str]) -> dict[str, Any] | None:
    """A breaker table by its scores: the breaker with the largest one, and where each breaker of ``wrong`` stands.

    A place is one more than the number of other breakers scored as high or higher, so a breaker is first only
    where it stands alone at the top.  ``wrong_first`` is ``None`` where the table holds no breaker of ``wrong``.
    """
    if not rows:
        return None
    scored = sorted(((str(row.get("cb")), abs(float(row["score"])) if row.get("score") is not None else -1.0) for row in rows),
                    key=lambda item: (-item[1], item[0]))
    values = [value for _name, value in scored]
    line_of = {str(row.get("cb")): row.get("line") for row in rows}
    places = {name: {"place": sum(1 for value in values if value >= score), "score": score, "line": line_of.get(name)}
              for name, score in scored if name in wrong}
    return {"breakers": len(scored), "top": scored[0][0], "top_score": scored[0][1],
            "second_score": scored[1][1] if len(scored) > 1 else None, "wrong": places,
            "wrong_first": any(item["place"] == 1 for item in places.values()) if places else None}


def _left(physical: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {stopping_states.error_object(error) for error in physical["errors"] if not error["repaired"]}


def _damaged_lines(physical: Mapping[str, Any]) -> set[int]:
    return {int(item["line"]) for item in physical["damage"] if item["kind"] == "line"}


def stop_labels(env: Any, observation: Mapping[str, Any], scenario: Mapping[str, Any], probe_kernel: Any) -> dict[str, Any]:
    """The state a last call is chosen on: the estimate's test, what the truth says is left, and what one look
    at the breakers of the current version would show (computed here, whether or not the model looked)."""
    from psse_env.minimal.scoring import estimator_passes

    estimate = env.estimate()
    state = env.final_state()
    physical = stopping_states.physical_comparison(scenario, state)
    left = [error for error in physical["errors"] if not error["repaired"]]
    modifications = observation["modifications"]
    ranking = passing_stops.line_ranking(estimate) if estimate.get("converged") else []
    place = {line: index for index, (line, _value) in enumerate(ranking, 1)}
    wrong_lines = sorted(int(error["line"]) for error in left if error["kind"] == "line")
    substation = probe_kernel.substation(state)
    table = substation.get("breakers") if substation.get("ok") and substation.get("converged") else None
    look = table_reading(table, {str(error["breaker"]) for error in left if error["kind"] == "breaker"})
    if look is not None and substation.get("chi_square_threshold"):
        look["chi_ratio"] = float(substation["chi_square"]) / float(substation["chi_square_threshold"])
    return {
        "version": int(observation["current_version"]), "actions_used": int(observation["budget"]["used"]),
        "estimator_passes": bool(estimator_passes(estimate)), "converged": bool(estimate.get("converged")),
        "chi_square": estimate.get("chi_square"), "chi_square_threshold": estimate.get("chi_square_threshold"),
        "max_residual": estimate.get("max_residual"), "repaired": bool(physical["solved"]),
        "errors_left": [{"kind": stopping_states.error_object(error)[0], "object": stopping_states.error_object(error)[1],
                         "standing": stopping_states.error_standing(error, modifications)} for error in left],
        "damage": [{key: value for key, value in item.items() if key in ("kind", "meter", "line")} for item in physical["damage"]],
        "breakers_shown": bool(stopping_states._breakers_shown(observation)), "look": look,
        "lines": {"place": {str(line): index for line, index in place.items()},
                  "multiplier": {str(line): round(float(value), 4) for line, value in ranking},
                  "wrong": wrong_lines, "damaged": sorted(_damaged_lines(physical))},
    }


# ------------------------------------------------------------------ one branch


def _brief(call: Any) -> Any:
    if isinstance(call, Mapping):
        return {"tool": call.get("tool"), "arguments": copy.deepcopy(dict(call.get("arguments") or {}))}
    return None if call is None else str(call)[:200]


def branch_labels(root: Mapping[str, Any], scenario: Mapping[str, Any], prefix: Sequence[Any], branch: Mapping[str, Any],
                  stop: Mapping[str, Any], *, kernel: Any, max_actions: int, table_versions: int | None) -> dict[str, Any]:
    """One stored branch of the stop: what it holds, and, where it ran a call the model wrote, its replay with the
    truth (see the module docstring).  ``finish`` and a branch that ended at its forced call are not replayed."""
    from psse_env.minimal.scoring import estimator_passes, score_env

    forced = branch.get("action")
    continuation = list(branch.get("continuation") or [])
    out: dict[str, Any] = {
        "tool": str(branch.get("tool")), "arguments": branch.get("arguments"), "call": _brief(forced), "status": branch.get("status"),
        "executed": branch.get("executed"), "noop": bool(branch.get("noop")), "stopped_early": bool(branch.get("stopped_early")),
        "stored": {key: branch.get(key) for key in ("solved", "declared", "return", "actions", "error_code") if key in branch},
        "continuation": [_brief(call) for call in continuation],
    }
    for key in ("beam_rank", "state_beam_rank"):
        if key in branch:
            out[key] = branch[key]
    if branch.get("status") != STATUS_RAN or not isinstance(forced, Mapping):
        return out
    if forced.get("tool") == FINISH or out["noop"] or (out["stopped_early"] and not branch.get("executed")):
        return out
    env = stopping_states.MinimalDiagnosisEnv(kernel, max_actions=max_actions, table_versions=table_versions)
    stopping_states._run(env, root, prefix)
    if env.done:
        return {**out, "replay": "the calls before the stop end the episode"}
    before = stopping_states.physical_comparison(scenario, env.final_state())
    version = int(env.observation()["current_version"])
    observation, result = env.step(copy.deepcopy(dict(forced)))
    executed = result.get("status") == "ok"
    mismatches = [] if bool(branch.get("executed")) == executed else [f"forced call executed {branch.get('executed')!r} -> {executed!r}"]
    tool = str(forced.get("tool"))
    arguments = forced.get("arguments") or {}
    read: dict[str, Any] = {"executed": executed, "error_code": result.get("error_code"), "error_detail": result.get("error_detail"),
                            "off_path": stopping_states.off_path(forced, before, scenario)}
    wrong_breakers = {name for kind, name in _left(before) if kind == "breaker"}
    after = stopping_states.physical_comparison(scenario, env.final_state())
    if executed and tool == INSPECT:
        asked = int(arguments.get("version", version))
        read.update({"view": arguments.get("view"), "version": asked, "on_current": asked == version,
                     "flips": list(arguments.get("flip") or [])})
        if arguments.get("view") == VIEW_BREAKERS and asked == version:
            entry = next(item for item in observation["versions"] if int(item["version"]) == asked)
            read["table"] = table_reading((entry.get("substation") or {}).get("breakers"), wrong_breakers)
    elif executed and tool in CORRECTIONS:
        estimate = env.estimate()
        read.update({"modification": result.get("modification"), "passes": bool(estimator_passes(estimate)),
                     "chi_square": estimate.get("chi_square"), "repaired": bool(after["solved"]),
                     "left": int(after["true_errors"]) - int(after["repaired"]), "damaged": int(after["damaged"])})
        if stop.get("chi_square") is not None and estimate.get("chi_square") is not None:
            read["drop"] = float(stop["chi_square"]) - float(estimate["chi_square"])
        if tool == CORRECT_PARAMETERS:
            line = int(arguments["line"])
            wrong_after = {int(name) for kind, name in _left(after) if kind == "line"}
            read.update(passing_stops.shift_of(observation["modifications"][-1]["changes"], line))
            read.update({"line": line, "place": ((stop.get("lines") or {}).get("place") or {}).get(str(line)),
                         "of_line": "wrong" if ("line", str(line)) in _left(before) else
                         "damaged" if line in _damaged_lines(before) else "healthy",
                         "line_within_tolerance": line not in wrong_after and line not in _damaged_lines(after)})
    elif executed and tool == UNDO:
        read.update({"to_version": result.get("to_version"), "repaired": bool(after["solved"]),
                     "left": int(after["true_errors"]) - int(after["repaired"]), "damaged": int(after["damaged"])})
    steps: list[dict[str, Any]] = []
    for call in continuation:
        if env.done:
            break
        physical = stopping_states.physical_comparison(scenario, env.final_state())
        named = (call.get("arguments") or {}).get("breaker") if isinstance(call, Mapping) else None
        at_version = int(env.store.current)
        _observation, outcome = env.step(copy.deepcopy(call))
        # ``left`` and ``damaged`` are the errors left and the healthy objects damaged at the state the call is made on.
        steps.append({"call": _brief(call), "status": outcome.get("status"), "version": at_version,
                      "left": int(physical["true_errors"]) - int(physical["repaired"]), "damaged": int(physical["damaged"]),
                      "off_path": stopping_states.off_path(call, physical, scenario) if isinstance(call, Mapping) else "unreadable",
                      **({"breaker_is_the_tables_first": named == (read.get("table") or {}).get("top")}
                         if named is not None and read.get("table") else {})})
    score = score_env(root, env)
    out["replay"] = {"forced": read, "steps": steps, "solved": bool(score["solved"]), "declared": score.get("declared"),
                     "estimator_passes": bool(score.get("estimator_passes")),
                     "left": int(score["physical"]["true_errors"]) - int(score["physical"]["repaired"]),
                     "damaged": int(score["physical"]["damaged"]), "ended": bool(env.done)}
    if read.get("modification") is not None:
        out["replay"]["forced_in_effect"] = any(int(record["id"]) == int(read["modification"]) for record in env.modifications_in_effect())
    for key in ("solved", "declared"):
        if key in branch and branch.get(key) != score.get(key):
            mismatches.append(f"{key} {branch.get(key)!r} -> {score.get(key)!r}")
    if len(steps) != len(continuation):
        mismatches.append(f"{len(steps)} calls of the continuation replayed of {len(continuation)}")
    out["replay"]["mismatches"] = mismatches
    return out


# ------------------------------------------------------------------ one record


def analyse(root: Mapping[str, Any], record: Mapping[str, Any], *, store: str, kernel: Any, probe_kernel: Any,
            max_actions: int = stopping_states.DEFAULT_MAX_ACTIONS,
            table_versions: int | None = stopping_states.DEFAULT_TABLE_VERSIONS) -> dict[str, Any]:
    """One fork record: its own episode replayed, its stop labelled, the branches of the stop replayed."""
    from psse_env.minimal.scoring import score_env

    started = time.perf_counter()
    scenario = stopping_states.audit_scenario(root)
    own = record["own"]
    stored_steps = list(own.get("steps") or [])
    calls = [copy.deepcopy(step.get("action")) for step in stored_steps]
    last = len(calls) - 1
    better = [item for item in record.get("better") or [] if isinstance(item, Mapping)]
    out: dict[str, Any] = {
        "contract": FORK_STOPS_CONTRACT, "store": store, "case": str(record["scenario_id"]), "class": record.get("class"),
        "own": {"solved": bool(own.get("solved")), "declared": own.get("declared"), "return": own.get("return"), "calls": calls},
        "states": int(record.get("states") or 0), "branches_stored": len(record.get("branches") or []),
        # What the run that stored the record kept as the better branch of a state (its training target), under its
        # own settings, at every state.
        "better": [{key: item.get(key) for key in ("state", "tool", "arguments", "gain", "margin", "return", "solved")} for item in better],
        # Every stored branch that ends repaired, with the state of the own episode it leaves (the record's own
        # flags, nothing replayed): a case out of reach of one forced step at its stop may be within reach of one
        # at an earlier state.
        "repairing": [{"state": int(branch.get("state", -1)), "tool": str(branch.get("tool")), "arguments": branch.get("arguments")}
                      for branch in record.get("branches") or [] if branch.get("solved")],
        "settings": {key: value for key, value in (record.get("settings") or {}).items()
                     if key in ("min_gain", "min_target_return", "deterrence_weight", "state_beam_size", "stop_on_refused_call",
                                "ignore_noop_inspect", "max_consecutive_refused_states", "skip_unbeatable_cases")},
    }
    if not calls or any(not isinstance(call, Mapping) or not call.get("tool") for call in calls):
        return {**out, "skipped": "an own step is not a call"}
    env = stopping_states.MinimalDiagnosisEnv(kernel, max_actions=max_actions, table_versions=table_versions)
    observation = env.reset(root)
    stop: dict[str, Any] | None = None
    results: list[dict[str, Any]] = []
    paths: list[Any] = []
    for index, call in enumerate(calls):
        if env.done:
            break
        if index == last:
            stop = stop_labels(env, observation, scenario, probe_kernel)
        paths.append(stopping_states.off_path(call, stopping_states.physical_comparison(scenario, env.final_state()), scenario))
        observation, result = env.step(copy.deepcopy(call))
        results.append(result)
    # Every own call with what the truth says of it at its state (``None``: on the truth's path).
    out["own"]["steps"] = [{"status": result.get("status"), "off_path": path} for result, path in zip(results, paths)]
    score = score_env(root, env)
    mismatches: list[str] = []
    if len(results) != len(calls):
        mismatches.append(f"{len(results)} calls replayed of {len(calls)}")
    for stored, result in zip(stored_steps, results):
        for key in ("status", "error_code"):
            if stored.get(key) != result.get(key):
                mismatches.append(f"step {stored.get('step')}: {key} {stored.get(key)!r} -> {result.get(key)!r}")
    for key in ("solved", "declared"):
        if own.get(key) != score.get(key):
            mismatches.append(f"{key} {own.get(key)!r} -> {score.get(key)!r}")
    out["reproduced"] = not mismatches
    out["mismatches"] = mismatches[:8]
    if mismatches or stop is None:
        return out
    stop["own_call"] = _brief(calls[last])
    out["stop"] = stop
    # A refused call changes nothing but the history and the count of actions, so the states from ``equal_from`` to
    # the last are one state of the case.  A run may leave the later ones of them unforked (its setting
    # ``max_consecutive_refused_states``): the stop's branches are read at the latest of them that is forked.
    equal_from = last
    while equal_from > 0 and results[equal_from - 1].get("status") != "ok":
        equal_from -= 1
    forked = {int(branch.get("state", -1)) for branch in record.get("branches") or []}
    read_at = max((state for state in forked if equal_from <= state <= last), default=last)
    out["stop_states"] = {"last": last, "equal_from": equal_from, "read_at": read_at}
    out["better_at_the_stop"] = [item for item in out["better"] if int(item.get("state", -1)) >= equal_from]
    out["better_earlier"] = sum(1 for item in out["better"] if int(item.get("state", -1)) < equal_from)
    at_stop = [branch for branch in record.get("branches") or [] if int(branch.get("state", -1)) == read_at]
    out["branches"] = [branch_labels(root, scenario, calls[:read_at], branch, stop, kernel=kernel, max_actions=max_actions,
                                     table_versions=table_versions) for branch in at_stop]
    out["seconds"] = round(time.perf_counter() - started, 2)
    return out


def _work(task: tuple[Mapping[str, Any], Mapping[str, Any], str]) -> dict[str, Any]:
    root, record, store = task
    try:
        return analyse(root, record, store=store, kernel=stopping_states._WORKER["kernel"],
                       probe_kernel=stopping_states._WORKER["probe_kernel"], max_actions=stopping_states._WORKER["max_actions"],
                       table_versions=stopping_states._WORKER["table_versions"])
    except Exception as exc:  # one record's failure is reported, never the whole pass's
        import traceback

        return {"contract": FORK_STOPS_CONTRACT, "store": store, "case": str(record.get("scenario_id")),
                "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def fork_stores(directory: Path, only: Sequence[str] | None = None, skip: Sequence[str] | None = None) -> list[tuple[str, list[Path]]]:
    """The fork stores of ``directory`` (``<store>/cases/*.json``), by name; ``skip`` drops the names that contain
    one of its texts."""
    found = []
    for folder in sorted(path for path in Path(directory).iterdir() if (path / "cases").is_dir()):
        if only and folder.name not in only:
            continue
        if any(text in folder.name for text in skip or []):
            continue
        files = sorted((folder / "cases").glob("*.json"))
        if files:
            found.append((folder.name, files))
    return found


def replay(args: argparse.Namespace) -> int:
    started = time.time()
    stores = fork_stores(args.forks, args.only, args.skip)
    if not stores:
        raise SystemExit(f"{args.forks} holds no fork store")
    items: list[tuple[str, dict[str, Any]]] = []
    unreadable: Counter = Counter()
    for name, files in stores:
        for path in files:
            record = json.loads(path.read_text(encoding="utf-8")).get("record") or {}
            # A store of another build may keep the forced calls without what followed them: nothing to read here.
            if "solved" not in (record.get("own") or {}) or any("tool" not in branch for branch in record.get("branches") or []):
                unreadable[name] += 1
                continue
            items.append((name, record))
    if args.limit is not None:
        items = items[: int(args.limit)]
    wanted = {str(record["scenario_id"]) for _name, record in items}
    roots: dict[str, dict[str, Any]] = {}
    for suite in args.suite:
        roots.update(stopping_states.load_roots(suite, wanted - set(roots)))
    absent = sorted(wanted - set(roots))
    if absent:
        raise SystemExit(f"{len(absent)} cases are in none of the suites (first: {absent[0]})")
    print(f"[fork-stops] {len(stores)} stores, {len(items)} records of {len(wanted)} cases"
          f"{f', {sum(unreadable.values())} records without continuations left out' if unreadable else ''}; "
          f"suites read in {time.time() - started:.0f} s", flush=True)
    tasks = [(roots[str(record["scenario_id"])], record, name) for name, record in items]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    totals: Counter = Counter()
    table_versions = int(args.table_versions) or None
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        def take(result: Mapping[str, Any]) -> None:
            stream.write(json.dumps(result, sort_keys=True) + "\n")
            stream.flush()
            totals["records"] += 1
            if result.get("error"):
                totals["errors"] += 1
            elif result.get("skipped"):
                totals["skipped"] += 1
            elif not result.get("reproduced"):
                totals["own episode not reproduced"] += 1
            else:
                totals["own episode reproduced"] += 1
                for branch in result.get("branches") or []:
                    totals["branches of the stop"] += 1
                    replayed = branch.get("replay")
                    if isinstance(replayed, Mapping):
                        totals["branches replayed"] += 1
                        totals["branches replayed as stored"] += int(not replayed["mismatches"])
            if totals["records"] % 50 == 0 or totals["records"] == len(tasks):
                print(f"[fork-stops] {totals['records']}/{len(tasks)} records, {time.time() - started:.0f} s", flush=True)

        if int(args.workers) <= 1:
            stopping_states._init_worker(args.max_actions, table_versions)
            for task in tasks:
                take(_work(task))
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(int(args.workers), initializer=stopping_states._init_worker,
                              initargs=(args.max_actions, table_versions)) as pool:
                for result in pool.imap_unordered(_work, tasks, chunksize=1):
                    take(result)
    summary = {"contract": FORK_STOPS_CONTRACT, "forks": str(args.forks), "suites": [str(suite) for suite in args.suite],
               "stores": {name: len(files) for name, files in stores}, "left_out_without_continuations": dict(unreadable),
               "totals": dict(sorted(totals.items())), "seconds": round(time.time() - started, 1)}
    _write_json(args.output.with_suffix(".summary.json"), summary)
    print(json.dumps(summary["totals"], sort_keys=True))
    return 0


# ------------------------------------------------------------------ read


def group_of(store: str, groups: Mapping[str, Sequence[str]] | None) -> str | None:
    """The group of a store: the first of ``groups`` with a matching name or ``prefix*``; ``None`` leaves it out.
    Without ``groups`` a store's group is its name up to ``__iteration_``."""
    if groups is None:
        return store.split("__iteration_")[0]
    for name, patterns in groups.items():
        for pattern in patterns:
            if store == pattern or (pattern.endswith("*") and store.startswith(pattern[:-1])):
                return str(name)
    return None


def stop_kind(record: Mapping[str, Any]) -> str:
    """What the truth says of a stop: repaired, or the first kind of ``KIND_ORDER`` among the errors left."""
    stop = record["stop"]
    if stop["repaired"]:
        return "repaired"
    kinds = {error["kind"] for error in stop["errors_left"]}
    for kind in KIND_ORDER:
        if kind in kinds:
            return f"a {kind.replace('_', ' ')} left"
    return "damage only"


def call_kind(step: Mapping[str, Any] | None) -> str:
    """A call of a continuation in the words of the tables: the tool, and for a correction whether the truth says
    its object is wrong."""
    if step is None:
        return "no call"
    call = step.get("call")
    if not isinstance(call, Mapping):
        return "unreadable"
    tool = call.get("tool")
    if tool == FINISH:
        return f"finish {(call.get('arguments') or {}).get('outcome')}"
    if tool in CORRECTIONS:
        name = {CORRECT_TOPOLOGY: "breaker", CORRECT_PARAMETERS: "line", CORRECT_MEASUREMENTS: "meters"}[tool]
        if step.get("status") != "ok":
            return f"{name}: refused"
        path = step.get("off_path")
        return f"{name}: {'wrong' if path is None else 'healthy' if path == stopping_states.OFF_HEALTHY else 'wrong, bad status'}"
    return str(tool)


def adapter_of(store: str, same_adapter: Sequence[Sequence[str]] = ()) -> str:
    """A name for the adapter a store forked: the store's own, or one name for all the stores of a ``same_adapter``
    list (stores of two runs that forked one adapter)."""
    for names in same_adapter:
        if store in names:
            return " = ".join(sorted(str(name) for name in names))
    return store


def grouped(records: Sequence[Mapping[str, Any]], groups: Mapping[str, Sequence[str]] | None,
            same_adapter: Sequence[Sequence[str]] = ()) -> dict[str, list[dict[str, Any]]]:
    """The reproduced records by group.  Records of one adapter with the same case and the same own episode count
    once: the first by store name is kept, and ``stores`` names every store that held one."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for record in sorted(records, key=lambda item: (str(item.get("store")), str(item.get("case")))):
        if record.get("error") or record.get("skipped") or not record.get("reproduced") or "stop" not in record:
            continue
        group = group_of(str(record["store"]), groups)
        if group is None:
            continue
        cell = out.setdefault(group, {})
        key = json.dumps([adapter_of(str(record["store"]), same_adapter), record["case"], record["own"]["calls"]], sort_keys=True)
        if key not in cell:
            cell[key] = {**record, "stores": []}
        cell[key]["stores"].append(record["store"])
    return {group: list(cell.values()) for group, cell in out.items()}


def _branch(record: Mapping[str, Any], tool: str, arguments: str = "own_decoding") -> dict[str, Any] | None:
    for branch in record.get("branches") or []:
        if branch.get("tool") == tool and branch.get("arguments") == arguments:
            return branch
    return None


def undo_effects(replayed: Mapping[str, Any]) -> list[tuple[int, int]]:
    """For every ``undo`` a continuation carried out: the change in the errors left and in the healthy objects
    damaged (after less before).  A fall of the second is damage taken back; a rise of the first with the second
    unchanged is a right correction taken back and nothing else."""
    steps = list(replayed.get("steps") or [])
    effects = []
    for index, step in enumerate(steps):
        call = step.get("call")
        if not isinstance(call, Mapping) or call.get("tool") != UNDO or step.get("status") != "ok" or "left" not in step:
            continue
        after = steps[index + 1] if index + 1 < len(steps) else replayed
        if "left" in after:
            effects.append((int(after["left"]) - int(step["left"]), int(after["damaged"]) - int(step["damaged"])))
    return effects


def look_shows(table: Mapping[str, Any] | None) -> str:
    """What a forced look showed of the breakers the truth says are wrong at the stop."""
    if table is None:
        return "another table"
    if table.get("wrong_first") is None:
        return "no wrong breaker"
    return "a wrong breaker first" if table["wrong_first"] else "a wrong breaker, not first"


def look_cell(members: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The forced looks of a set of stops: what the table showed, what the model did next, how the branch ended."""
    cell: Counter = Counter()
    shows: dict[str, dict[str, Any]] = {}
    for record in members:
        cell["stops"] += 1
        branch = _branch(record, INSPECT)
        if branch is None:
            cell["no forced look stored"] += 1
            continue
        replayed = branch.get("replay")
        if branch.get("noop"):
            cell["the look asks for tables already shown"] += 1
            continue
        if not isinstance(replayed, Mapping) or not replayed["forced"].get("executed"):
            cell["the look did not run"] += 1
            continue
        table = replayed["forced"].get("table")
        first = replayed["steps"][0] if replayed["steps"] else None
        kind = call_kind(first)
        part = shows.setdefault(look_shows(table), {"counts": Counter(), "next call": Counter()})
        for counts in (cell, part["counts"]):
            counts["looks"] += 1
            counts["branch ends repaired"] += int(bool(replayed["solved"]))
            counts["branch ends with no error left"] += int(int(replayed["left"]) == 0)
            counts["branch ends with a healthy object damaged"] += int(int(replayed["damaged"]) > 0)
            counts["branch declares resolved"] += int(replayed.get("declared") == "resolved")
            counts["calls after the look"] += len(replayed["steps"])
            counts["the next call corrects the breaker first in the table"] += int(
                kind.startswith("breaker") and (first or {}).get("status") == "ok" and bool((first or {}).get("breaker_is_the_tables_first")))
            counts["a later call corrects a wrong breaker"] += int(any(call_kind(step) == "breaker: wrong" for step in replayed["steps"]))
            effects = undo_effects(replayed)
            counts["the continuation undoes"] += int(bool(effects))
            counts["an undo takes back damage"] += int(any(damaged < 0 for _left, damaged in effects))
            counts["an undo takes back a right correction and no damage"] += int(any(left > 0 and damaged == 0 for left, damaged in effects))
            if table is not None:
                counts["largest score over 5"] += int(float(table["top_score"]) > 5.0)
        part["next call"][kind] += 1
    return {**dict(cell), "by what the look showed": {name: {**dict(part["counts"]), "next call": dict(part["next call"].most_common())}
                                                      for name, part in sorted(shows.items())}}


def fit_rows(members: Sequence[Mapping[str, Any]], shift_level: float, drop_level: float) -> list[dict[str, Any]]:
    """One row per forced fit that ran: the line, what the fit showed, what the model did next and how it ended."""
    rows = []
    for record in members:
        branch = _branch(record, CORRECT_PARAMETERS)
        if branch is None or branch.get("status") != STATUS_RAN:
            continue
        replayed = branch.get("replay")
        line = (branch.get("call") or {}).get("arguments", {}).get("line")
        earlier = [call["arguments"].get("line") for call in record["own"]["calls"] if call.get("tool") == CORRECT_PARAMETERS]
        row: dict[str, Any] = {"case": record["case"], "stores": record.get("stores") or [record["store"]], "kind": stop_kind(record),
                               "passes": bool(record["stop"]["estimator_passes"]), "own_solved": bool(record["own"]["solved"]),
                               "line": line, "accepted": False, "fitted_before": line in earlier,
                               "place": ((record["stop"].get("lines") or {}).get("place") or {}).get(str(line))}
        if isinstance(replayed, Mapping) and replayed["forced"].get("executed"):
            forced = replayed["forced"]
            first = replayed["steps"][0] if replayed["steps"] else None
            row.update({"accepted": True, "of_line": forced.get("of_line"), "shift": float(forced.get("shift") or 0.0),
                        "drop": float(forced.get("drop") or 0.0), "passes_after": bool(forced.get("passes")),
                        "line_within_tolerance": bool(forced.get("line_within_tolerance")), "repaired_by_the_fit": bool(forced.get("repaired")),
                        "next": call_kind(first), "kept": bool(replayed.get("forced_in_effect")), "solved": bool(replayed["solved"]),
                        "damaged": int(replayed["damaged"])})
            row["shows"] = row["shift"] > float(shift_level) and row["drop"] > float(drop_level)
        else:
            lines = record["stop"].get("lines") or {}
            row.update({"of_line": "wrong" if row["line"] in (lines.get("wrong") or []) else
                        "damaged" if row["line"] in (lines.get("damaged") or []) else "healthy",
                        "solved": bool((branch.get("stored") or {}).get("solved"))})
        rows.append(row)
    return rows


def fit_cell(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    accepted = [row for row in rows if row["accepted"]]
    cell: dict[str, Any] = {"fits": len(rows), "refused": len(rows) - len(accepted), "accepted": len(accepted),
                            "refused, of a line the own episode had fitted": sum(1 for row in rows if not row["accepted"] and row["fitted_before"]),
                            "accepted, of a line the own episode had fitted": sum(1 for row in accepted if row["fitted_before"]),
                            "of the line with the largest multiplier": sum(1 for row in rows if row["place"] == 1)}
    for of_line in ("wrong", "damaged", "healthy"):
        members = [row for row in accepted if row["of_line"] == of_line]
        if not members:
            continue
        item: dict[str, Any] = {"fits": len(members), "kept": sum(1 for row in members if row["kept"]),
                                "taken back": sum(1 for row in members if not row["kept"]),
                                "line within tolerance after the fit": sum(1 for row in members if row["line_within_tolerance"]),
                                "case repaired by the fit": sum(1 for row in members if row["repaired_by_the_fit"]),
                                "branch ends repaired": sum(1 for row in members if row["solved"]),
                                "next call": dict(Counter(row["next"] for row in members).most_common())}
        for shows in (True, False):
            part = [row for row in members if row["shows"] == shows]
            item["shows a change" if shows else "shows no change"] = {
                "fits": len(part), "kept": sum(1 for row in part if row["kept"]),
                "taken back": sum(1 for row in part if not row["kept"]),
                "kept and outside tolerance": sum(1 for row in part if row["kept"] and not row["line_within_tolerance"]),
                "branch ends repaired": sum(1 for row in part if row["solved"])}
        cell[f"{of_line} line"] = item
    cell["refused fits of a wrong line"] = sum(1 for row in rows if not row["accepted"] and row["of_line"] == "wrong")
    cell["branch ends repaired"] = sum(1 for row in rows if row["solved"])
    return cell


def other_cell(members: Sequence[Mapping[str, Any]], tool: str) -> dict[str, Any]:
    """A forced tool other than the look and the fit: what the forced step changed (against the stop's errors left
    and healthy objects damaged), whether it stayed in effect, and how the branch ended."""
    cell: Counter = Counter()
    nexts: Counter = Counter()
    for record in members:
        branch = _branch(record, tool)
        if branch is None or branch.get("status") != STATUS_RAN:
            continue
        cell["forced"] += 1
        replayed = branch.get("replay")
        if not isinstance(replayed, Mapping) or not replayed["forced"].get("executed"):
            cell["refused"] += 1
            continue
        forced = replayed["forced"]
        left, damaged = len(record["stop"]["errors_left"]), len(record["stop"]["damage"])
        cell["carried out"] += 1
        cell["on the truth's path"] += int(forced.get("off_path") is None)
        if "left" in forced:
            cell["the step repairs an error"] += int(int(forced["left"]) < left)
            cell["the step takes back a right correction"] += int(int(forced["left"]) > left)
            cell["the step damages a healthy object"] += int(int(forced["damaged"]) > damaged)
            cell["the step takes back damage"] += int(int(forced["damaged"]) < damaged)
        cell["still in effect at the end"] += int(bool(replayed.get("forced_in_effect")))
        cell["branch ends repaired"] += int(bool(replayed["solved"]))
        cell["branch ends with no error left"] += int(int(replayed["left"]) == 0)
        cell["branch ends with a healthy object damaged"] += int(int(replayed["damaged"]) > 0)
        nexts[call_kind(replayed["steps"][0] if replayed["steps"] else None)] += 1
    return {**dict(cell), "next call": dict(nexts.most_common())}


UNREPAIRED_KINDS = ("a breaker left", "a line left", "a meter left", "a line status left")
STOP_KINDS = ("repaired",) + UNREPAIRED_KINDS + ("damage only",)


def hidden_by_a_fit(record: Mapping[str, Any]) -> bool:
    """A stop where the line of a breaker left wrong stands fitted outside tolerance: the fit took the breaker's place."""
    lines = {item.get("line") for item in ((record["stop"].get("look") or {}).get("wrong") or {}).values()}
    return any(item["kind"] == "line" and item.get("line") in lines for item in record["stop"]["damage"])


def target_cell(part: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the run that stored the records kept to train on at these stops (its better branch of the last state)."""
    cell: Counter = Counter()
    for record in part:
        at_the_stop = record.get("better_at_the_stop") or []
        if at_the_stop:
            cell["stops with a target at the stop"] += 1
            for tool, solved in sorted({(str(item.get("tool")), bool(item.get("solved"))) for item in at_the_stop}):
                cell[f"target: {tool}" + ("" if solved else ", not repaired")] += 1
        elif int(record.get("better_earlier") or 0) > 0:
            cell["stops with a target at an earlier state only"] += 1
        else:
            cell["stops with no target"] += 1
    return dict(cell)


def reach_cell(part: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Where in the own episode one stored branch ends repaired: at the stop, only at an earlier state, at none.

    For a stop within reach from an earlier state only, the latest such state says how late the case could still
    be turned: how many states before the stop it is, the tools of its repairing branches, and the own call it
    stands in place of (with whether the truth says that call is off its path).
    """
    cell: Counter = Counter()
    for record in part:
        last = len(record["own"]["calls"]) - 1
        first = int((record.get("stop_states") or {}).get("equal_from", last))  # the stop's state, from its first own call on
        repairing = [item for item in record.get("repairing") or [] if 0 <= int(item["state"]) <= last]
        at_the_stop = {str(item["tool"]) for item in repairing if int(item["state"]) >= first}
        if at_the_stop:
            cell["a branch of the stop ends repaired"] += 1
            for tool in at_the_stop:
                cell[f"at the stop: {tool}"] += 1
        elif repairing:
            latest = max(int(item["state"]) for item in repairing)
            cell["only a branch of an earlier state ends repaired"] += 1
            cell[f"earlier: {first - latest} before the stop"] += 1
            for tool in {str(item["tool"]) for item in repairing if int(item["state"]) == latest}:
                cell[f"earlier: {tool}"] += 1
            own, step = record["own"]["calls"][latest], record["own"]["steps"][latest]
            cell[f"earlier: in place of {own.get('tool')}" + ("" if step.get("off_path") is None else ", off the truth's path")] += 1
        else:
            cell["no branch ends repaired"] += 1
    return dict(sorted(cell.items()))


def stop_cell(part: Sequence[Mapping[str, Any]], shift_level: float, drop_level: float) -> dict[str, Any]:
    """The tables of one set of stops."""
    return {"stops": len(part), "cases": len({record["case"] for record in part}),
            "declared resolved": sum(1 for record in part if record["own"]["declared"] == "resolved"),
            "table shown at the stop": sum(1 for record in part if record["stop"]["breakers_shown"]),
            "a healthy object damaged at the stop": sum(1 for record in part if record["stop"]["damage"]),
            "a wrong breaker would be first in the table": sum(1 for record in part if (record["stop"].get("look") or {}).get("wrong_first")),
            "the line of a wrong breaker stands fitted outside tolerance": sum(1 for record in part if hidden_by_a_fit(record)),
            "targets": target_cell(part), "reach": reach_cell(part),
            "look": look_cell(part), "fit": fit_cell(fit_rows(part, shift_level, drop_level)),
            "topology": other_cell(part, CORRECT_TOPOLOGY), "measurements": other_cell(part, CORRECT_MEASUREMENTS),
            "undo": other_cell(part, UNDO)}


def _read_earlier(record: Mapping[str, Any]) -> bool:
    states = record.get("stop_states") or {}
    return int(states.get("read_at", 0)) < int(states.get("last", 0))


def tables(members: Sequence[Mapping[str, Any]], shift_level: float, drop_level: float) -> dict[str, Any]:
    """Every table of one group: its stops by the test and by what the truth says of them (``by_stop``), and the
    unrepaired ones also by whether a healthy object stands damaged at the stop (``by_stop_and_damage``)."""
    finished = [record for record in members if (record["stop"].get("own_call") or {}).get("tool") == FINISH]
    forked = [record for record in finished if record.get("branches")]
    out: dict[str, Any] = {"records": len(members), "stops (the own episode ends with finish)": len(finished),
                           "stops with stored branches": len(forked), "cases": len({record["case"] for record in forked}),
                           "stops read at an earlier state equal to the stop's": sum(1 for record in forked if _read_earlier(record)),
                           "breaker table of the current version shown at the stop": sum(1 for record in forked if record["stop"]["breakers_shown"]),
                           "by_stop": {}, "by_stop_and_damage": {}}
    for passes in (True, False):
        for kind in STOP_KINDS:
            part = [record for record in forked if bool(record["stop"]["estimator_passes"]) == passes and stop_kind(record) == kind]
            if not part:
                continue
            name = f"the test {'passes' if passes else 'fails'}; {kind}"
            out["by_stop"][name] = stop_cell(part, shift_level, drop_level)
            if kind not in UNREPAIRED_KINDS:
                continue
            for damaged in (False, True):
                sub = [record for record in part if bool(record["stop"]["damage"]) == damaged]
                if sub:
                    out["by_stop_and_damage"][f"{name}; {'a healthy object damaged' if damaged else 'nothing damaged'}"] = stop_cell(
                        sub, shift_level, drop_level)
    return out


def read(args: argparse.Namespace) -> int:
    records = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    layout = json.loads(Path(args.groups).read_text(encoding="utf-8")) if args.groups is not None else {}
    groups, same_adapter = layout.get("groups"), list(layout.get("same_adapter") or [])
    totals: Counter = Counter()
    for record in records:
        totals["records"] += 1
        totals["errors" if record.get("error") else "skipped" if record.get("skipped") else
               "reproduced" if record.get("reproduced") else "not reproduced"] += 1
        for branch in record.get("branches") or []:
            replayed = branch.get("replay")
            if isinstance(replayed, Mapping):
                totals["branches replayed"] += 1
                totals["branches replayed as stored"] += int(not replayed["mismatches"])
    members = grouped(records, groups, same_adapter)
    report: dict[str, Any] = {"contract": FORK_STOPS_CONTRACT, "input": str(args.input), "groups_file": str(args.groups) if args.groups else None,
                              "same_adapter": same_adapter,
                              "levels": {"shift": float(args.shift_level), "drop": float(args.drop_level)}, "totals": dict(sorted(totals.items())),
                              "groups": {name: {"stores": sorted({store for record in part for store in record["stores"]}),
                                                "records held by more than one store": sum(1 for record in part if len(record["stores"]) > 1),
                                                **tables(part, args.shift_level, args.drop_level)}
                                         for name, part in members.items()}}
    _write_json(args.output or Path(args.input).with_suffix(".report.json"), report)
    print(json.dumps({"totals": report["totals"], "groups": {name: {key: cell[key] for key in ("records", "stops with stored branches", "cases")}
                                                              for name, cell in report["groups"].items()}}, sort_keys=True))
    return 0


# ------------------------------------------------------------------ looks in stored evaluations


def look_counts(steps: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """One stored episode's looks: how many were carried out, and whether one follows the last carried-out
    correction or ``undo`` (of any table, and of the breakers of the version the episode ends on)."""
    current = 0
    looks: list[tuple[int, bool]] = []  # (index of the call, the breaker table of the then current version)
    last_change: int | None = None
    for index, step in enumerate(steps):
        action, result = step.get("action"), step.get("result") or {}
        if not isinstance(action, Mapping) or result.get("status") != "ok":
            continue
        tool = action.get("tool")
        if tool == INSPECT:
            arguments = action.get("arguments") or {}
            shown = int(result.get("version", arguments.get("version", current)))
            looks.append((index, arguments.get("view") == VIEW_BREAKERS and shown == current))
        elif tool in CORRECTIONS or tool == UNDO:
            last_change = index
            current = int(result.get("to_version", current))
    after = [breakers for index, breakers in looks if last_change is not None and index > last_change]
    return {"looks": len(looks), "a second look": int(len(looks) >= 2), "a change": int(last_change is not None),
            "a look after the last change": int(bool(after)), "a look at the breakers after the last change": int(any(after))}


def looks(args: argparse.Namespace) -> int:
    """Count the looks of every stored evaluation under ``--episodes`` (``<evaluation>/episodes/<case>.json``)."""
    rows: dict[str, dict[str, int]] = {}
    for folder in sorted(path for path in Path(args.episodes).iterdir() if (path / "episodes").is_dir()):
        if any(text in folder.name for text in args.skip or []):
            continue
        totals: Counter = Counter()
        for path in sorted((folder / "episodes").glob("*.json")):
            episode = json.loads(path.read_text(encoding="utf-8"))
            totals["episodes"] += 1
            totals.update(look_counts(episode.get("steps") or []))
        if totals["episodes"] >= int(args.min_episodes):
            rows[folder.name] = dict(sorted(totals.items()))
            print(f"[fork-stops] {folder.name}: {json.dumps(rows[folder.name], sort_keys=True)}", flush=True)
    _write_json(args.output, {"contract": FORK_STOPS_CONTRACT, "episodes": str(args.episodes), "evaluations": rows})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("replay", help="replay the own episodes of stored fork records and the branches of their stops")
    first.add_argument("--suite", required=True, type=Path, nargs="+", help="the suites the forked cases come from")
    first.add_argument("--forks", required=True, type=Path, help="a folder of <store>/cases/<case>.json")
    first.add_argument("--output", required=True, type=Path, help="one record per line; a .summary.json is written beside it")
    first.add_argument("--only", nargs="*", default=None, help="keep these stores (folder names)")
    first.add_argument("--skip", nargs="*", default=None, help="leave out the stores whose name contains one of these texts")
    first.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    first.add_argument("--max-actions", type=int, default=stopping_states.DEFAULT_MAX_ACTIONS)
    first.add_argument("--table-versions", type=int, default=stopping_states.DEFAULT_TABLE_VERSIONS)
    first.add_argument("--limit", type=int, default=None)
    first.set_defaults(run=replay)
    second = commands.add_parser("read", help="count what the forced looks and fits of the stops did")
    second.add_argument("--input", required=True, type=Path, help="the file the replay command wrote")
    second.add_argument("--groups", type=Path, default=None,
                        help='{"groups": {group: [store name or prefix*, ...]}, "same_adapter": [[store, ...], ...]}')
    second.add_argument("--output", type=Path, default=None)
    second.add_argument("--shift-level", type=float, default=DEFAULT_SHIFT_LEVEL)
    second.add_argument("--drop-level", type=float, default=DEFAULT_DROP_LEVEL)
    second.set_defaults(run=read)
    third = commands.add_parser("looks", help="count the looks in stored evaluation episodes")
    third.add_argument("--episodes", required=True, type=Path, help="a folder of <evaluation>/episodes/<case>.json")
    third.add_argument("--output", required=True, type=Path)
    third.add_argument("--skip", nargs="*", default=None, help="leave out the evaluations whose name contains one of these texts")
    third.add_argument("--min-episodes", type=int, default=1, help="leave out an evaluation with fewer stored episodes")
    third.set_defaults(run=looks)
    args = parser.parse_args(argv)
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
