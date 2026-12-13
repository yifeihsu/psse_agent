"""When the estimator's test passes at a stop, does the evidence still say the case is unrepaired?

    python -m research.minimal_env.passing_stops replay --suite DEV.json --evaluations DIR --reference REF.json \\
        --output-dir OUT [--workers N] [--only NAME ...]
    python -m research.minimal_env.passing_stops read --input-dir CONTROL [--pooled OUT] [--reference REF.json] \\
        [--output REPORT.json]
    python -m research.minimal_env.passing_stops trial --suite SUITE.json (--episodes PASS | --evaluations DIR) \\
        --output TRIALS.jsonl [--reference REF.json] [--top 3] [--repaired N] [--workers N]

A policy that finishes when the estimator's test passes cannot repair a case whose last error leaves that test
passing, unless something else it reads still shows the error.  This module measures that on stored episodes.

``replay`` reads a folder of stored evaluations of one suite (``DIR/<name>/evaluation.json`` with
``DIR/<name>/episodes/<case>.json``, as ``research.minimal_env.evaluate`` and the RL driver store them) and
replays, through ``stopping_states.analyse``, every episode that leaves unrepaired a case a truth-built sequence
repairs (the reference's ``truth``).  Evaluations often store the same episode of a case (the same calls with
the same results and score); such episodes are replayed once and the record names every evaluation that holds
them.  It writes ``episodes_pooled.jsonl`` (the records of ``stopping_states`` with ``evaluations``),
``probe_pooled.npz`` (the evidence-probe rows; an episode is named ``<first evaluation>|<case>``) and
``summary_pooled.json`` (per evaluation and per case: how many evaluations repair the case, how many leave it
with the estimator's test passing).

``read`` fits the probes of ``evidence_probe`` on one adapter's training pass (``CONTROL/probe_train.npz``, out
of fold) and reads them at three sets of stops: the training pass itself, that adapter's development pass
(``CONTROL/probe_dev.npz``) and the pooled replay.  A stop is flagged where the state probe's score is over the
threshold that flags 5% of the repaired finishes of the training pass.  The tables split the stops by whether
the estimator's test passes there, because a stop where it fails is already separated by the test itself.  With
a reference, the development stops of the cases no truth-built sequence repairs are read apart.  The ``look``
table counts what one ``inspect`` more would put in front of the model: at how many stops the breaker table of
the current version is shown, and at how many unrepaired stops a breaker the truth says is wrong has the largest
score of that table.

``trial`` measures what one ``correct_parameters`` more would show at a stop where the test passes.  The calls
before the stored ``finish`` are replayed; then each of the ``--top`` lines with the largest multipliers, and
every line the truth says is outside tolerance, is fitted from that state and the fit undone.  A trial keeps what
the model would read (the call's status, R and X after over before, the estimate after) and what the truth says
(was the line wrong, is it within tolerance after, is the case repaired after).  ``--episodes`` reads one stored
pass (every stop where the stored score says the test passes; ``--repaired`` keeps at most that many repaired
finishes), ``--evaluations`` the unrepaired episodes of every stored evaluation, equal episodes once.  The fit
reads the repeated scans, which no table of the estimate shows, so it can show an error the stop does not.

The probes read hand-made columns of the observation and nothing that names an object.  A flag says the evidence
carries the error for this suite's cases; no flag says only that these columns do not show it.  The trial fits
are a measurement with the truth beside it, not a policy: which line to fit, and whether to keep the fit, stay
the model's decisions.  Nothing here reaches a prompt or a training row.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.minimal_env import evidence_probe  # noqa: E402
from research.minimal_env import stopping_states  # noqa: E402

PASSING_CONTRACT = "minimal_passing_stops_v1"
#: The readings of the state probe: the substation table where the observation shows it or computed everywhere,
#: without and with the counts of the episode so far.
STATE_READINGS = (("shown", False), ("shown", True), ("inspect", False), ("inspect", True))
CANDIDATE_READINGS = ("shown", "inspect")
#: Columns read alone at the stops where the test passes (their AUC for "unrepaired"), and kept in every row.
SINGLE_COLUMNS = ("chi_ratio", "max_residual", "meter_r1", "line_m1", "breaker_s1", "sub_chi_ratio", "last_mod_chi_drop",
                  "edit_max_factor")
DAMAGE_ONLY = "damage only"


def reading_name(reading: str, counts: bool) -> str:
    return f"{reading}{'_counts' if counts else ''}"


# ------------------------------------------------------------------ replay


def solvable_cases(reference: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """The cases a truth-built sequence repairs."""
    return {str(case) for case, known in reference.items() if known.get("truth")}


def evaluation_folders(directory: Path, suite_name: str, only: Sequence[str] | None = None,
                       minimum_cases: int = 1) -> list[dict[str, Any]]:
    """The stored evaluations of ``directory`` that ran over the suite named ``suite_name`` and hold at least
    ``minimum_cases`` episodes (a smoke run's few cases and an iteration that was not evaluated are left out)."""
    found = []
    for folder in sorted(path for path in Path(directory).iterdir() if (path / "evaluation.json").is_file()):
        if only and folder.name not in only:
            continue
        payload = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        if Path(str(payload.get("suite") or "").replace("\\", "/")).name != suite_name:
            continue
        if len(payload.get("episodes") or []) < int(minimum_cases):
            continue
        settings = payload.get("settings") or {}
        found.append({"name": folder.name, "folder": folder, "episodes": payload.get("episodes") or [],
                      "max_actions": int(settings.get("max_actions") or stopping_states.DEFAULT_MAX_ACTIONS),
                      "table_versions": settings.get("table_versions", stopping_states.DEFAULT_TABLE_VERSIONS)})
    return found


def select(evaluations: Sequence[Mapping[str, Any]], wanted: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The unrepaired episodes of the wanted cases, and the counts by evaluation and by case."""
    tasks: list[dict[str, Any]] = []
    by_evaluation: dict[str, dict[str, int]] = {}
    solved_by: Counter = Counter()
    for item in evaluations:
        entries = {str(entry["scenario_id"]): entry for entry in item["episodes"] if "scenario_id" in entry}
        cell = {"cases": len(wanted & set(entries)), "solved": 0, "unrepaired": 0, "missing_files": 0}
        for case in sorted(wanted & set(entries)):
            if entries[case].get("solved"):
                cell["solved"] += 1
                solved_by[case] += 1
                continue
            cell["unrepaired"] += 1
            path = Path(item["folder"]) / "episodes" / f"{case}.json"
            if not path.is_file():
                cell["missing_files"] += 1
                continue
            tasks.append({"evaluation": item["name"], "case": case, "path": path,
                          "max_actions": item["max_actions"], "table_versions": item["table_versions"]})
        by_evaluation[item["name"]] = cell
    return tasks, {"by_evaluation": by_evaluation, "solved_by": {case: int(solved_by[case]) for case in sorted(wanted)},
                   "evaluations": len(evaluations)}


def episode_key(record: Mapping[str, Any], max_actions: int, table_versions: Any) -> str:
    """What a replay reads of a stored episode and checks against it: two episodes with one key replay alike."""
    steps = record.get("steps") or []
    score = record.get("score") or {}
    return json.dumps([
        str(record.get("scenario_id")), int(max_actions), table_versions, stopping_states.stored_actions(record),
        [[(step.get("result") or {}).get(key) for key in ("status", "error_code", "to_version", "modification")] for step in steps],
        [score.get(key) for key in stopping_states.REPRODUCED_FIELDS],
        [(score.get("physical") or {}).get(key) for key in ("true_errors", "repaired", "damaged")],
        record.get("outcome"), record.get("compound_class"),
    ], sort_keys=True)


def distinct(selected: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The selected episodes grouped by ``episode_key``: one entry per distinct episode, with its evaluations."""
    groups: dict[str, dict[str, Any]] = {}
    for item in selected:
        record = json.loads(Path(item["path"]).read_text(encoding="utf-8"))
        key = episode_key(record, item["max_actions"], item["table_versions"])
        if key not in groups:
            groups[key] = {"case": item["case"], "record": record, "evaluations": [], "max_actions": item["max_actions"],
                           "table_versions": item["table_versions"]}
        groups[key]["evaluations"].append(item["evaluation"])
    return list(groups.values())


def _replay_work(task: tuple[Mapping[str, Any], Mapping[str, Any], list[str], int, int | None]) -> dict[str, Any]:
    root, record, names, max_actions, table_versions = task
    case = str(record.get("scenario_id"))
    try:
        result = stopping_states.analyse(root, record, split="dev", kernel=stopping_states._WORKER["kernel"],
                                         probe_kernel=stopping_states._WORKER["probe_kernel"],
                                         max_actions=int(max_actions), table_versions=table_versions)
    except Exception as exc:  # one episode's failure is reported, never the whole pass's
        import traceback

        return {"record": {"contract": stopping_states.STOPPING_CONTRACT, "case": case, "evaluations": list(names),
                           "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}, "probe": None}
    result["record"]["evaluations"] = list(names)
    result["probe"]["case"] = f"{names[0]}|{case}"
    return {"record": result["record"], "probe": result["probe"]}


def replay(args: argparse.Namespace) -> int:
    started = time.time()
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    wanted = solvable_cases(reference)
    evaluations = evaluation_folders(args.evaluations, Path(args.suite).name, args.only, args.minimum_cases)
    if not evaluations:
        raise SystemExit(f"{args.evaluations} holds no evaluation of {Path(args.suite).name}")
    selected, counts = select(evaluations, wanted)
    groups = distinct(selected)
    if args.limit is not None:
        groups = groups[: int(args.limit)]
    roots = stopping_states.load_roots(args.suite, {item["case"] for item in groups})
    absent = sorted({item["case"] for item in groups} - set(roots))
    if absent:
        raise SystemExit(f"{len(absent)} cases are not in {args.suite} (first: {absent[0]})")
    print(f"[passing-stops] {len(evaluations)} evaluations, {len(selected)} unrepaired episodes of {len(wanted)} cases, "
          f"{len(groups)} distinct; suite read in {time.time() - started:.0f} s", flush=True)
    tasks = [(roots[item["case"]], item["record"], item["evaluations"], item["max_actions"],
              (int(item["table_versions"]) or None) if item["table_versions"] is not None else None) for item in groups]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []
    with (args.output_dir / "episodes_pooled.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        def take(result: Mapping[str, Any]) -> None:
            records.append(result["record"])
            stream.write(json.dumps(result["record"], sort_keys=True) + "\n")
            stream.flush()
            if result["probe"] is not None:
                probes.append(result["probe"])
            if len(records) % 50 == 0 or len(records) == len(tasks):
                print(f"[passing-stops] {len(records)}/{len(tasks)} episodes, {time.time() - started:.0f} s", flush=True)

        if int(args.workers) <= 1:
            stopping_states._init_worker(stopping_states.DEFAULT_MAX_ACTIONS, stopping_states.DEFAULT_TABLE_VERSIONS)
            for task in tasks:
                take(_replay_work(task))
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(int(args.workers), initializer=stopping_states._init_worker,
                              initargs=(stopping_states.DEFAULT_MAX_ACTIONS, stopping_states.DEFAULT_TABLE_VERSIONS)) as pool:
                for result in pool.imap_unordered(_replay_work, tasks, chunksize=1):
                    take(result)
    evidence_probe.save_packed(probes, args.output_dir / "probe_pooled.npz")
    passing: Counter = Counter()
    unrepaired: Counter = Counter()
    totals: Counter = Counter()
    for record in records:
        weight = len(record.get("evaluations") or [])
        totals["distinct episodes"] += 1
        totals["episodes"] += weight
        if record.get("error"):
            totals["errors"] += weight
        elif not record.get("reproduced"):
            totals["not_reproduced"] += weight
        elif record.get("stop") is not None:
            totals["reproduced"] += weight
            unrepaired[record["case"]] += weight
            if record["stop"]["estimator_passes"]:
                totals["test passes at the stop"] += weight
                totals["distinct episodes with the test passing at the stop"] += 1
                passing[record["case"]] += weight
    summary = {"contract": PASSING_CONTRACT, "suite": str(args.suite), "evaluations_dir": str(args.evaluations),
               "reference": str(args.reference), "seconds": round(time.time() - started, 1), "totals": dict(sorted(totals.items())),
               **counts, "unrepaired_in": {case: int(value) for case, value in sorted(unrepaired.items())},
               "passing_in": {case: int(value) for case, value in sorted(passing.items())}}
    (args.output_dir / "summary_pooled.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"totals": summary["totals"], "cases_with_a_passing_unrepaired_stop": len(passing),
                      "cases_no_evaluation_repairs": sum(1 for value in summary["solved_by"].values() if value == 0)}, sort_keys=True))
    return 0


# ------------------------------------------------------------------ read


def concatenate(parts: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Packed probe files stacked into one: the states and the candidates point at the stacked numbering."""
    pieces: dict[str, list[np.ndarray]] = defaultdict(list)
    episodes = states = 0
    for part in parts:
        for key, value in part.items():
            if key in ("columns_state", "columns_candidate"):
                continue
            if key == "state_episode":
                value = value + episodes
            elif key == "cand_state":
                value = value + states
            pieces[key].append(value)
        episodes += len(part["episode_case"])
        states += len(part["state_x"])
    out = {key: np.concatenate(values) for key, values in pieces.items()}
    out["columns_state"], out["columns_candidate"] = parts[0]["columns_state"], parts[0]["columns_candidate"]
    return out


def primary_standing(stop: Mapping[str, Any] | None) -> str:
    """What an unrepaired stop leaves, by its errors' standings (``stopping_states.summarize``'s order)."""
    left = (stop or {}).get("errors_left") or []
    for name in (stopping_states.NEVER_CORRECTED, stopping_states.UNDONE, stopping_states.CORRECTED_NOT_REPAIRED):
        if any(error["standing"] == name for error in left):
            return name
    return DAMAGE_ONLY


def way_on(record: Mapping[str, Any]) -> str:
    """Whether the truth-built continuation repairs the case from the stop, after an undo, or not at all."""
    item = record.get("continuation")
    if item is None:
        return "not searched"
    if not item.get("repairs"):
        return "none found"
    return "after an undo" if item.get("undo_needed") else "from the stop"


def placed_objects(data: Mapping[str, np.ndarray], scores: np.ndarray, states: np.ndarray) -> dict[int, dict[str, Any]]:
    """At each state of ``states``: the best-placed object the truth says is still wrong, among all candidates.

    Unlike ``evidence_probe.places`` a tie counts against the object: ``place`` is one more than the number of
    other candidates scored as high or higher, so an object is first only where it stands alone at the top (a
    probe that scores every candidate of a flat state alike places none of them first).  ``place_by_first_statistic``
    is the same count within the object's kind by the kind's first statistic, read off the computed tables.
    ``breaker_left_first_by_score`` says whether a breaker the truth says is wrong has the largest score of the
    computed breaker table, alone (``None`` where no breaker is left).
    """
    order = np.argsort(data["cand_state"], kind="stable")
    sorted_states = data["cand_state"][order]
    columns = list(evidence_probe.CANDIDATE_COLUMNS)
    out: dict[int, dict[str, Any]] = {}
    for state in np.flatnonzero(states):
        low, high = np.searchsorted(sorted_states, [state, state + 1])
        members = order[low:high]
        if not len(members):
            continue
        labels = data["cand_label"][members] == 1
        if not labels.any():
            continue
        values = scores[members]
        kinds = data["cand_kind"][members]
        breakers = kinds == evidence_probe.KINDS.index("breaker")
        breaker_scores = np.nan_to_num(data["cand_x"][members, columns.index(evidence_probe.FIRST_STATISTIC["breaker"])], nan=-1.0)
        breaker_first = (bool(any((breaker_scores[breakers] >= breaker_scores[position]).sum() == 1
                                  for position in np.flatnonzero(labels & breakers))) if (labels & breakers).any() else None)
        best: dict[str, Any] | None = None
        for position in np.flatnonzero(labels):
            same = kinds == kinds[position]
            kind = evidence_probe.KINDS[int(kinds[position])]
            statistic = np.nan_to_num(data["cand_x"][members, columns.index(evidence_probe.FIRST_STATISTIC[kind])], nan=-1.0)
            item = {"state": int(state), "kind": kind, "object": str(data["cand_object"][members[position]]),
                    "place": int((values >= values[position]).sum()), "ties": int((values == values[position]).sum()) - 1,
                    "place_within_kind": int((values[same] >= values[position]).sum()),
                    "place_by_first_statistic": int((statistic[same] >= statistic[position]).sum()),
                    "statistic": float(statistic[position]), "candidates": int(len(members))}
            if best is None or item["place"] < best["place"]:
                best = item
        if best is not None:
            out[int(state)] = {**best, "breaker_left_first_by_score": breaker_first}
    return out


def stop_rows(data: Mapping[str, np.ndarray], records: Mapping[str, Mapping[str, Any]], scores: Mapping[str, np.ndarray],
              thresholds: Mapping[str, float], placed: Mapping[str, Mapping[int, Mapping[str, Any]]],
              solvable: set[str] | None = None) -> list[dict[str, Any]]:
    """One row per stop of a reproduced episode: what the truth says there and what each reading gives.

    ``weight`` is the number of stored episodes the row stands for (the evaluations of a pooled record)."""
    columns = list(evidence_probe.STATE_COLUMNS)
    passes_column = columns.index("passes")
    rows = []
    for state in np.flatnonzero(data["state_is_stop"]):
        episode = int(data["state_episode"][state])
        if not bool(data["episode_reproduced"][episode]):
            continue
        name = str(data["episode_case"][episode])
        record = records.get(name) or {}
        case = name.split("|")[-1]
        solved_episode = bool(data["episode_solved"][episode])
        row: dict[str, Any] = {
            "episode": name, "case": case, "evaluations": list(record.get("evaluations") or []),
            "weight": max(1, len(record.get("evaluations") or [])), "solvable": solvable is None or case in solvable,
            "state": int(state), "repaired": solved_episode and bool(data["state_solved"][state]), "solved_episode": solved_episode,
            "passes": bool(data["state_x"][state, passes_column] > 0.5), "left": int(data["state_left"][state]),
            "breakers_shown": bool(data["state_x"][state, columns.index("breakers_shown")] > 0.5),
            "damaged": int(data["state_damaged"][state]), "class": record.get("class"), "declared": record.get("declared"),
            "actions": record.get("actions"),
        }
        for column in SINGLE_COLUMNS:
            value = float(data["state_x"][state, columns.index(column)])
            row[column] = None if math.isnan(value) else value
        if not solved_episode:
            row["standing"] = primary_standing(record.get("stop"))
            row["way_on"] = way_on(record)
            row["objects_left"] = [f"{error['kind']} {error['object']} ({error['standing']})"
                                   for error in (record.get("stop") or {}).get("errors_left") or []]
        for reading, values in scores.items():
            row[f"score_{reading}"] = float(values[state])
            row[f"flag_{reading}"] = bool(values[state] > thresholds[reading])
        for reading, found in placed.items():
            item = found.get(int(state))
            if item is not None:
                row[f"place_{reading}"] = int(item["place"])
                row[f"place_within_kind_{reading}"] = int(item["place_within_kind"])
                row[f"place_by_first_statistic_{reading}"] = int(item["place_by_first_statistic"])
                row[f"placed_object_{reading}"] = f"{item['kind']} {item['object']}"
                row[f"placed_statistic_{reading}"] = float(item["statistic"])
                row[f"candidates_{reading}"] = int(item["candidates"])
                row["breaker_left_first_by_score"] = item["breaker_left_first_by_score"]
        rows.append(row)
    return rows


def weight(rows: Sequence[Mapping[str, Any]]) -> int:
    return int(sum(int(row.get("weight", 1)) for row in rows))


def _auc(positive: Sequence[float | None], negative: Sequence[float | None]) -> float | None:
    positive = [value for value in positive if value is not None and not math.isnan(value)]
    negative = [value for value in negative if value is not None and not math.isnan(value)]
    return evidence_probe._auc(positive, negative)


def _flags(members: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {f"flagged_{reading_name(reading, counts)}": weight([row for row in members if row.get(f"flag_{reading_name(reading, counts)}")])
            for reading, counts in STATE_READINGS}


def state_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The stops by what the truth says and whether the test passes: how many each reading flags, and the AUC of
    each reading among the stops where the test passes (unrepaired against repaired)."""
    groups = {"unrepaired, test passes": [row for row in rows if not row["solved_episode"] and row["passes"]],
              "unrepaired, test fails": [row for row in rows if not row["solved_episode"] and not row["passes"]],
              "repaired, test passes": [row for row in rows if row["repaired"] and row["passes"]],
              "repaired, test fails": [row for row in rows if row["repaired"] and not row["passes"]]}
    out: dict[str, Any] = {name: {"stops": weight(members), "distinct": len(members), "cases": len({row["case"] for row in members}),
                                  **_flags(members)} for name, members in groups.items()}
    for reading, counts in STATE_READINGS:
        key = reading_name(reading, counts)
        out[f"auc_passing_{key}"] = _auc([row[f"score_{key}"] for row in groups["unrepaired, test passes"]],
                                         [row[f"score_{key}"] for row in groups["repaired, test passes"]])
    return out


def breakdown(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    """The unrepaired stops where the test passes, split by ``field``: flags and the place of the object left."""
    members = [row for row in rows if not row["solved_episode"] and row["passes"]]
    out: dict[str, dict[str, Any]] = {}
    for value in sorted({str(row.get(field)) for row in members}):
        group = [row for row in members if str(row.get(field)) == value]
        cell: dict[str, Any] = {"stops": weight(group), "distinct": len(group), "cases": len({row["case"] for row in group}), **_flags(group)}
        for reading in CANDIDATE_READINGS:
            placed = [row for row in group if f"place_{reading}" in row]
            cell[f"object_placed_{reading}"] = weight(placed)
            cell[f"object_first_{reading}"] = weight([row for row in placed if row[f"place_{reading}"] == 1])
            cell[f"object_top3_{reading}"] = weight([row for row in placed if row[f"place_{reading}"] <= 3])
            cell[f"object_first_in_kind_by_statistic_{reading}"] = weight([row for row in placed if row[f"place_by_first_statistic_{reading}"] == 1])
        out[value] = cell
    return out


def look_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Whether the breaker table of the current version is in front of the model when it stops.

    Over the stops where the test passes: how many show that table.  Over the unrepaired stops that leave a
    breaker: how many show it, and at how many the breaker left has the largest score of the table, computed
    here whether or not the model looked, split by where the truth-built continuation starts.
    """
    passing = [row for row in rows if row["passes"]]
    left = [row for row in rows if not row["solved_episode"] and row.get("breaker_left_first_by_score") is not None]
    out: dict[str, Any] = {"passing_stops": weight(passing),
                           "passing_stops_with_the_table_shown": weight([row for row in passing if row["breakers_shown"]]),
                           "stops_with_a_breaker_left": weight(left), "cases_with_a_breaker_left": len({row["case"] for row in left})}
    for passes in (True, False):
        for shown in (False, True):
            group = [row for row in left if row["passes"] == passes and row["breakers_shown"] == shown]
            first = [row for row in group if row["breaker_left_first_by_score"]]
            out[f"test {'passes' if passes else 'fails'}, table {'shown' if shown else 'not shown'}"] = {
                "stops": weight(group), "cases": len({row["case"] for row in group}), "breaker_first_by_score": weight(first),
                "first_and_way_on_from_the_stop": weight([row for row in first if row.get("way_on") == "from the stop"]),
                "first_and_way_on_after_an_undo": weight([row for row in first if row.get("way_on") == "after an undo"])}
    return out


def single_columns(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Each column of ``SINGLE_COLUMNS`` read alone at the stops where the test passes: its AUC for "unrepaired"."""
    return {name: _auc([row[name] for row in rows if not row["solved_episode"] and row["passes"]],
                       [row[name] for row in rows if row["repaired"] and row["passes"]]) for name in SINGLE_COLUMNS}


def by_case(rows: Sequence[Mapping[str, Any]], solved_by: Mapping[str, int], evaluations: int) -> list[dict[str, Any]]:
    """The pooled stops by case: how many evaluations leave it with the test passing, and what the readings give."""
    out = []
    for case in sorted({row["case"] for row in rows}):
        members = [row for row in rows if row["case"] == case and not row["solved_episode"]]
        passing = [row for row in members if row["passes"]]
        if not members:
            continue

        def spread(field: str) -> dict[str, int]:
            found: Counter = Counter()
            for row in passing:
                value = row.get(field)
                found["; ".join(value) if isinstance(value, list) else str(value)] += int(row["weight"])
            return dict(found.most_common(4))

        cell: dict[str, Any] = {"case": case, "class": members[0].get("class"), "repaired_by": int(solved_by.get(case, 0)),
                                "evaluations": int(evaluations), "unrepaired_stops": weight(members), "passing_stops": weight(passing),
                                "distinct_passing_stops": len(passing), "standings": spread("standing"), "way_on": spread("way_on"),
                                "objects_left": spread("objects_left"), **_flags(passing)}
        for reading, counts in STATE_READINGS:
            key = reading_name(reading, counts)
            values = [row[f"score_{key}"] for row in passing for _ in range(int(row["weight"]))]
            cell[f"median_score_{key}"] = float(np.median(values)) if values else None
        for reading in CANDIDATE_READINGS:
            placed = [row for row in passing if f"place_{reading}" in row]
            cell[f"object_first_{reading}"] = weight([row for row in placed if row[f"place_{reading}"] == 1])
            cell[f"object_top3_{reading}"] = weight([row for row in placed if row[f"place_{reading}"] <= 3])
            places = [row[f"place_{reading}"] for row in placed for _ in range(int(row["weight"]))]
            cell[f"median_place_{reading}"] = float(np.median(places)) if places else None
        out.append(cell)
    return out


def tables(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every table of one set of stops: the cases a truth-built sequence repairs, and the others apart."""
    solvable = [row for row in rows if row["solvable"]]
    others = [row for row in rows if not row["solvable"]]
    out: dict[str, Any] = {
        "stops": weight(solvable), "state": state_table(solvable), "single_columns": single_columns(solvable),
        "look": look_table(solvable),
        "by_standing": breakdown(solvable, "standing"), "by_way_on": breakdown(solvable, "way_on"),
        "by_class": breakdown(solvable, "class"), "by_declared": breakdown(solvable, "declared")}
    if others:
        out["cases_no_sequence_repairs"] = {"stops": weight(others), "state": state_table(others),
                                            "by_declared": breakdown(others, "declared"), "by_class": breakdown(others, "class")}
    return out


def read(args: argparse.Namespace) -> int:
    started = time.time()
    train = evidence_probe.load(args.input_dir / f"probe_{args.train}.npz")
    development = evidence_probe.load(args.input_dir / f"probe_{args.evaluate}.npz")
    solvable = solvable_cases(json.loads(Path(args.reference).read_text(encoding="utf-8"))) if args.reference is not None else None
    pooled = evidence_probe.load(args.pooled / "probe_pooled.npz") if args.pooled is not None else None
    evaluated = concatenate([development] + ([pooled] if pooled is not None else []))
    first_pooled_episode = len(development["episode_case"])

    def records_of(path: Path, pooled_names: bool) -> dict[str, dict[str, Any]]:
        out = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if not record.get("error"):
                out[(f"{record['evaluations'][0]}|" if pooled_names else "") + str(record["case"])] = record
        return out

    train_records = records_of(args.input_dir / f"episodes_{args.train}.jsonl", False)
    evaluated_records = records_of(args.input_dir / f"episodes_{args.evaluate}.jsonl", False)
    summary_pooled: dict[str, Any] = {}
    if pooled is not None:
        evaluated_records.update(records_of(args.pooled / "episodes_pooled.jsonl", True))
        summary_pooled = json.loads((args.pooled / "summary_pooled.json").read_text(encoding="utf-8"))

    scores_train: dict[str, np.ndarray] = {}
    scores_evaluated: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    for reading, counts in STATE_READINGS:
        result = evidence_probe.state_probe(train, evaluated, reading=reading, counts=counts)
        key = reading_name(reading, counts)
        scores_train[key], scores_evaluated[key], thresholds[key] = result["scores_train"], result["scores_evaluate"], result["threshold"]
        print(f"[passing-stops] state probe {key}: threshold {result['threshold']:.4f}, {time.time() - started:.0f} s", flush=True)
    placed_train: dict[str, dict[int, dict[str, Any]]] = {}
    placed_evaluated: dict[str, dict[int, dict[str, Any]]] = {}
    candidate_auc: dict[str, Any] = {}
    for reading in CANDIDATE_READINGS:
        result = evidence_probe.candidate_probe(train, evaluated, reading=reading)
        candidate_auc[reading] = {"train": result["train_auc"], "evaluated": result["evaluate_auc"]}
        for data, values, target in ((train, result["scores_train"], placed_train), (evaluated, result["scores_evaluate"], placed_evaluated)):
            failed, _finished = evidence_probe._stops(data)
            target[reading] = placed_objects(data, values, failed)
        print(f"[passing-stops] candidate probe {reading}: {time.time() - started:.0f} s", flush=True)

    rows_train = stop_rows(train, train_records, scores_train, thresholds, placed_train)
    rows_evaluated = stop_rows(evaluated, evaluated_records, scores_evaluated, thresholds, placed_evaluated, solvable)
    rows_development = [row for row in rows_evaluated if int(evaluated["state_episode"][row["state"]]) < first_pooled_episode]
    rows_pooled = [row for row in rows_evaluated if int(evaluated["state_episode"][row["state"]]) >= first_pooled_episode]
    report: dict[str, Any] = {
        "contract": PASSING_CONTRACT, "input_dir": str(args.input_dir), "pooled": str(args.pooled) if args.pooled else None,
        "reference": str(args.reference) if args.reference else None, "thresholds": thresholds, "candidate_auc": candidate_auc,
        "false_alarms": 0.05, "seconds": None, "sets": {}}
    for name, rows in (("train", rows_train), ("development", rows_development), ("pooled", rows_pooled)):
        if rows:
            report["sets"][name] = tables(rows)
    if rows_pooled:
        report["pooled_by_case"] = by_case(rows_pooled, summary_pooled.get("solved_by") or {}, int(summary_pooled.get("evaluations") or 0))
        report["pooled_totals"] = summary_pooled.get("totals")
    report["rows"] = {"train": rows_train, "development": rows_development, "pooled": rows_pooled}
    report["seconds"] = round(time.time() - started, 1)
    output = args.output or (args.pooled or args.input_dir) / "passing_report.json"
    output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for name, cell in report["sets"].items():
        print(json.dumps({"set": name, "state": cell["state"]}, sort_keys=True), flush=True)
    return 0


# ------------------------------------------------------------------ one more correction

TRIAL_CONTRACT = "minimal_trial_fits_v1"
#: Share of the fits of healthy lines at repaired finishes a level may flag.
TRIAL_FALSE_ALARMS = 0.05


def line_ranking(estimate: Mapping[str, Any]) -> list[tuple[int, float]]:
    """The lines in service of an estimate with the larger of their two normalized multipliers, the largest first."""
    found = []
    for row in estimate.get("lines") or []:
        values = [abs(float(row[key])) for key in ("lr", "lx") if row.get(key) is not None]
        if values and not row.get("out"):
            found.append((int(row["line"]), max(values)))
    return sorted(found, key=lambda item: (-item[1], item[0]))


def shift_of(changes: Sequence[Mapping[str, Any]], line: int) -> dict[str, Any]:
    """What a fit's modification shows of ``line``: R and X after over before, the larger |log| of the two, and
    the other lines it changed."""
    ratios: dict[str, float | None] = {}
    for change in changes:
        if change.get("object") == "line" and int(change["line"]) == int(line) and change.get("field") in ("r", "x"):
            before, after = change.get("before"), change.get("after")
            usable = before not in (None, 0) and after is not None and float(after) / float(before) > 0
            ratios[str(change["field"])] = float(after) / float(before) if usable else None
    logs = [abs(math.log(value)) for value in ratios.values() if value]
    others = sorted({int(change["line"]) for change in changes if change.get("object") == "line" and int(change["line"]) != int(line)})
    return {"r_ratio": ratios.get("r"), "x_ratio": ratios.get("x"), "shift": max(logs) if logs else 0.0, "other_lines_changed": others}


def trial_fits(root: Mapping[str, Any], record: Mapping[str, Any], *, kernel: Any, table_versions: int | None,
               top: int) -> dict[str, Any]:
    """At the stop of a stored episode where the estimator's test passes: what one more ``correct_parameters`` shows.

    The calls before the episode's ``finish`` are replayed.  From that state each of the ``top`` lines with the
    largest multipliers, and every line the truth says is outside tolerance there, is fitted and the fit undone.
    A trial keeps what the model would read (the call's status, R and X after over before, the estimate after)
    and what the truth says (was the line wrong, is it within tolerance after, is the case repaired after).
    """
    from psse_env.minimal.scoring import estimator_passes

    scenario = stopping_states.audit_scenario(root)
    score = record.get("score") or {}
    out: dict[str, Any] = {"contract": TRIAL_CONTRACT, "case": str(record["scenario_id"]), "solved": bool(score.get("solved")),
                           "class": record.get("compound_class") or score.get("class"), "declared": score.get("declared"), "trials": []}
    actions = stopping_states.stored_actions(record)
    if not actions or not isinstance(actions[-1], Mapping) or actions[-1].get("tool") != stopping_states.FINISH:
        return {**out, "skipped": "the episode does not end with finish"}
    env = stopping_states.MinimalDiagnosisEnv(kernel, max_actions=stopping_states.CONTINUATION_ACTIONS, table_versions=table_versions)
    results = stopping_states._run(env, root, actions[:-1])
    stored = (record.get("steps") or [])[: len(results)]
    if len(results) != len(actions) - 1 or any((before.get("result") or {}).get(key) != result.get(key)
                                               for before, result in zip(stored, results)
                                               for key in ("status", "error_code", "to_version", "modification")):
        return {**out, "skipped": "the calls before finish do not replay as stored"}
    estimate = env.estimate()
    out["passes"] = bool(estimator_passes(estimate))
    if not out["passes"]:
        return {**out, "skipped": "the estimator's test fails at the stop"}

    def lines_off(physical: Mapping[str, Any]) -> tuple[set[int], set[int]]:
        return ({int(error["line"]) for error in physical["errors"] if error["kind"] == "line" and not error["repaired"]},
                {int(item["line"]) for item in physical["damage"] if item["kind"] == "line"})

    physical = stopping_states.physical_comparison(scenario, env.final_state())
    wrong, damaged = lines_off(physical)
    ranking = line_ranking(estimate)
    place = {line: index for index, (line, _value) in enumerate(ranking, 1)}
    multiplier = dict(ranking)
    out["stop"] = {"repaired": bool(physical["solved"]), "damaged": int(physical["damaged"]),
                   "left": [" ".join(stopping_states.error_object(error)) for error in physical["errors"] if not error["repaired"]],
                   "chi_square": estimate.get("chi_square"), "chi_square_threshold": estimate.get("chi_square_threshold"),
                   "max_residual": estimate.get("max_residual"), "lines": len(ranking)}
    store = env.store
    assert store is not None
    base = store.current
    chosen = [line for line, _value in ranking[: int(top)]]
    chosen += sorted(line for line in (wrong | damaged) if line not in chosen and line in place)
    for line in chosen:
        observation, result = env.step({"tool": stopping_states.CORRECT_PARAMETERS, "arguments": {"line": int(line)}})
        trial: dict[str, Any] = {"line": int(line), "place": place[line], "multiplier": multiplier[line], "wrong": line in wrong,
                                 "damaged": line in damaged, "status": result.get("status"), "error_code": result.get("error_code")}
        if result.get("status") == "ok":
            after = env.estimate()
            now = stopping_states.physical_comparison(scenario, env.final_state())
            wrong_now, damaged_now = lines_off(now)
            trial.update(shift_of(observation["modifications"][-1]["changes"], line))
            trial.update({"converged": bool(after.get("converged")), "chi_square": after.get("chi_square"),
                          "max_residual": after.get("max_residual"), "passes": bool(estimator_passes(after)),
                          "line_within_tolerance": line not in wrong_now and line not in damaged_now, "solved": bool(now["solved"]),
                          "left": int(now["true_errors"]) - int(now["repaired"]), "damaged_after": int(now["damaged"])})
            env.step({"tool": stopping_states.UNDO, "arguments": {}})
            if store.current != base:
                raise RuntimeError(f"the undo of the trial fit of line {line} did not return to version {base}")
        out["trials"].append(trial)
    return out


def _trial_work(task: tuple[Mapping[str, Any], Mapping[str, Any], list[str], int | None, int]) -> dict[str, Any]:
    root, record, names, table_versions, top = task
    try:
        out = trial_fits(root, record, kernel=stopping_states._WORKER["kernel"], table_versions=table_versions, top=top)
    except Exception as exc:  # one episode's failure is reported, never the whole pass's
        import traceback

        out = {"contract": TRIAL_CONTRACT, "case": str(record.get("scenario_id")), "trials": [],
               "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
    out["evaluations"] = list(names)
    return out


def _quantiles(values: Sequence[float]) -> list[float] | None:
    return [round(float(value), 4) for value in np.percentile(list(values), [50, 90, 95])] if values else None


def trial_tables(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The trial fits by what the truth says of the stop and of the fitted line.

    A stop is ``repaired``, has ``a line left`` (the truth says a line's parameters are still wrong) or ``no line
    left`` (a breaker, a meter or damage only).  A fitted line is ``wrong``, ``healthy`` or ``damaged`` (a healthy
    line the episode left outside tolerance).  ``shift`` is the larger |log| of R and X after over before, as the
    modification shows it, and ``drop`` the fall of the chi-square; a refused fit shows neither and counts as zero.
    The levels flag ``TRIAL_FALSE_ALARMS`` of the fits of healthy lines at repaired stops.  ``first_line`` reads
    only the fit of the line with the largest multiplier, one per stop.
    """
    rows = []
    for index, record in enumerate(records):
        if record.get("skipped") or record.get("error"):
            continue
        stop = record["stop"]
        kind = "repaired" if stop["repaired"] else ("a line left" if any(name.startswith("line ") for name in stop["left"]) else "no line left")
        for trial in record["trials"]:
            accepted = trial.get("status") == "ok"
            rows.append({**trial, "stop": kind, "stop_id": index, "case": record["case"], "accepted": accepted,
                         "of_line": "wrong" if trial["wrong"] else "damaged" if trial["damaged"] else "healthy",
                         "shift": float(trial.get("shift") or 0.0) if accepted else 0.0,
                         "drop": float(stop["chi_square"]) - float(trial["chi_square"])
                         if accepted and trial.get("chi_square") is not None and stop.get("chi_square") is not None else 0.0})
    reference = [row for row in rows if row["stop"] == "repaired" and row["of_line"] == "healthy"]
    levels = {name: float(np.quantile([row[name] for row in reference], 1.0 - TRIAL_FALSE_ALARMS)) if reference else None
              for name in ("shift", "drop")}

    def cell(members: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        accepted = [row for row in members if row["accepted"]]
        out: dict[str, Any] = {"fits": len(members), "stops": len({row["stop_id"] for row in members}),
                               "refused": len(members) - len(accepted), "shift_50_90_95": _quantiles([row["shift"] for row in accepted]),
                               "drop_50_90_95": _quantiles([row["drop"] for row in accepted]),
                               "line_within_tolerance_after": sum(1 for row in accepted if row.get("line_within_tolerance")),
                               "case_repaired_after": sum(1 for row in accepted if row.get("solved")),
                               "test_passes_after": sum(1 for row in accepted if row.get("passes"))}
        for name, level in levels.items():
            out[f"{name}_over_level"] = sum(1 for row in members if level is not None and row[name] > level)
        return out

    wrong = [row for row in rows if row["of_line"] == "wrong"]
    out: dict[str, Any] = {
        "stops": sum(1 for record in records if not record.get("skipped") and not record.get("error")),
        "skipped": dict(Counter(str(record.get("skipped") or "error") for record in records if record.get("skipped") or record.get("error"))),
        "levels": levels, "false_alarms": TRIAL_FALSE_ALARMS,
        "auc_wrong_against_healthy_at_repaired_stops": {name: _auc([row[name] for row in wrong], [row[name] for row in reference])
                                                        for name in ("shift", "drop")},
        "by_stop_and_line": {f"{stop}; {of_line} line": cell([row for row in rows if row["stop"] == stop and row["of_line"] == of_line])
                             for stop in ("repaired", "a line left", "no line left") for of_line in ("healthy", "wrong", "damaged")
                             if any(row["stop"] == stop and row["of_line"] == of_line for row in rows)},
        "first_line": {stop: {**cell([row for row in rows if row["stop"] == stop and row["place"] == 1]),
                              "first_line_is_wrong": sum(1 for row in rows if row["stop"] == stop and row["place"] == 1 and row["wrong"])}
                       for stop in ("repaired", "a line left", "no line left") if any(row["stop"] == stop for row in rows)},
    }
    return out


def trial(args: argparse.Namespace) -> int:
    started = time.time()
    solvable = solvable_cases(json.loads(Path(args.reference).read_text(encoding="utf-8"))) if args.reference is not None else None
    if (args.episodes is None) == (args.evaluations is None):
        raise SystemExit("give one of --episodes (one stored pass) and --evaluations (a folder of stored evaluations)")
    groups: list[dict[str, Any]] = []
    if args.episodes is not None:
        settings = (json.loads((args.episodes / "evaluation.json").read_text(encoding="utf-8")).get("settings") or {}
                    if (args.episodes / "evaluation.json").is_file() else {})
        repaired: list[dict[str, Any]] = []
        for record in stopping_states.load_episodes(args.episodes):
            score = record.get("score") or {}
            if not score.get("estimator_passes"):
                continue
            item = {"case": str(record["scenario_id"]), "record": record, "evaluations": [args.episodes.name],
                    "table_versions": settings.get("table_versions", stopping_states.DEFAULT_TABLE_VERSIONS)}
            (repaired if score.get("solved") else groups).append(item)
        if args.repaired is not None:
            import hashlib

            repaired = sorted(repaired, key=lambda item: hashlib.sha1(item["case"].encode("utf-8")).hexdigest())[: int(args.repaired)]
        groups += repaired
    else:
        if solvable is None:
            raise SystemExit("--evaluations needs --reference")
        evaluations = evaluation_folders(args.evaluations, Path(args.suite).name, args.only, args.minimum_cases)
        selected, _counts = select(evaluations, solvable)
        groups = [item for item in distinct(selected) if (item["record"].get("score") or {}).get("estimator_passes")]
    if args.limit is not None:
        groups = groups[: int(args.limit)]
    roots = stopping_states.load_roots(args.suite, {item["case"] for item in groups})
    absent = sorted({item["case"] for item in groups} - set(roots))
    if absent:
        raise SystemExit(f"{len(absent)} cases are not in {args.suite} (first: {absent[0]})")
    print(f"[trial-fits] {len(groups)} stops where the stored score says the test passes; suite read in {time.time() - started:.0f} s",
          flush=True)
    tasks = [(roots[item["case"]], item["record"], item["evaluations"],
              (int(item["table_versions"]) or None) if item["table_versions"] is not None else None, int(args.top)) for item in groups]
    records: list[dict[str, Any]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        def take(result: Mapping[str, Any]) -> None:
            records.append(dict(result))
            stream.write(json.dumps(result, sort_keys=True) + "\n")
            stream.flush()
            if len(records) % 50 == 0 or len(records) == len(tasks):
                print(f"[trial-fits] {len(records)}/{len(tasks)} stops, {time.time() - started:.0f} s", flush=True)

        if int(args.workers) <= 1:
            stopping_states._init_worker(stopping_states.DEFAULT_MAX_ACTIONS, stopping_states.DEFAULT_TABLE_VERSIONS)
            for task in tasks:
                take(_trial_work(task))
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(int(args.workers), initializer=stopping_states._init_worker,
                              initargs=(stopping_states.DEFAULT_MAX_ACTIONS, stopping_states.DEFAULT_TABLE_VERSIONS)) as pool:
                for result in pool.imap_unordered(_trial_work, tasks, chunksize=1):
                    take(result)
    summary = {"contract": TRIAL_CONTRACT, "suite": str(args.suite), "source": str(args.episodes or args.evaluations), "top": int(args.top),
               "seconds": round(time.time() - started, 1), "all": trial_tables(records)}
    if solvable is not None:
        summary["cases_a_sequence_repairs"] = trial_tables([record for record in records if record["case"] in solvable])
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: summary["all"][key] for key in ("stops", "skipped", "levels", "first_line")}, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("replay", help="replay the unrepaired episodes of every stored evaluation of a suite")
    first.add_argument("--suite", required=True, type=Path)
    first.add_argument("--evaluations", required=True, type=Path, help="a folder of <name>/evaluation.json and <name>/episodes")
    first.add_argument("--reference", required=True, type=Path, help="{case: {truth: bool}}: the cases a truth-built sequence repairs")
    first.add_argument("--output-dir", required=True, type=Path)
    first.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    first.add_argument("--only", nargs="*", default=None, help="keep these evaluations (folder names)")
    first.add_argument("--minimum-cases", type=int, default=290, help="leave out evaluations with fewer episodes (smoke runs)")
    first.add_argument("--limit", type=int, default=None)
    first.set_defaults(run=replay)
    second = commands.add_parser("read", help="fit the probes on a training pass and read them at the stops")
    second.add_argument("--input-dir", required=True, type=Path, help="the folder stopping_states wrote for one adapter's two passes")
    second.add_argument("--train", default="train")
    second.add_argument("--evaluate", default="dev")
    second.add_argument("--pooled", type=Path, default=None, help="the folder the replay command wrote")
    second.add_argument("--reference", type=Path, default=None, help="{case: {truth: bool}}: read the other development cases apart")
    second.add_argument("--output", type=Path, default=None)
    second.set_defaults(run=read)
    third = commands.add_parser("trial", help="at the stops where the test passes, fit the lines with the largest multipliers")
    third.add_argument("--suite", required=True, type=Path)
    third.add_argument("--episodes", type=Path, default=None, help="one stored pass: a folder with episodes/<case>.json")
    third.add_argument("--evaluations", type=Path, default=None, help="a folder of stored evaluations: their unrepaired episodes")
    third.add_argument("--reference", type=Path, default=None, help="{case: {truth: bool}}: the cases a truth-built sequence repairs")
    third.add_argument("--output", required=True, type=Path, help="the trials, one stop per line; a .summary.json is written beside it")
    third.add_argument("--top", type=int, default=3, help="lines fitted at each stop, by the largest multiplier")
    third.add_argument("--repaired", type=int, default=None, help="with --episodes: at most this many repaired finishes")
    third.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    third.add_argument("--only", nargs="*", default=None, help="with --evaluations: keep these evaluations (folder names)")
    third.add_argument("--minimum-cases", type=int, default=290, help="with --evaluations: leave out evaluations with fewer episodes")
    third.add_argument("--limit", type=int, default=None)
    third.set_defaults(run=trial)
    args = parser.parse_args(argv)
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
