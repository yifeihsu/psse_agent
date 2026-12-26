"""Demonstrations built from the truth, executed through the minimal environment.

These are privileged policies: they read the scenario's audit part to know
which breaker, line and meters are wrong.  They are used to make training
data and reference numbers, never to act at run time.  Everything a
demonstration records is what the environment actually returned when the
action ran here; nothing is edited out of an older trace.

**Success paths** (``build_success``).  The truth names the corrections: each
wrong breaker, each faulted line, the bad meters as one group.  For a case
whose errors do not interact the sequence is direct: breakers, then lines,
then meters, one action each, then ``finish``.  Only when that order does not
end in a state both audits call repaired are other orders tried
(``max_orders``), and a correction whose tool fails is tried once more after
the others.  A case no order repairs keeps its first order's run and ends
``finish unresolved``: a limit of the correction tools, reported as a failure.

An ``inspect`` of the breakers is inserted where the demonstrated decision
needs evidence the state does not show by itself: before a breaker
correction on a version whose breakers have not been inspected, and, with
``opening_inspection``, once at the start of every case with a breaker
model, so that looking at the breakers is not a decision the truth made for
the student.

**Look rules** (``looks``).  Under that first rule (``needed``) a
demonstration looks again after a breaker correction only when another
breaker correction follows, so in the first build the look after the first
of two breakers was the truth's decision (300 of 300 two-breaker cases, none
of the 1,000 others), and the supervised model, which cannot see that
decision's reason, mostly did not look (the stopping-state diagnostic of
2026-11-20).  ``every_version`` looks before every action on a version whose
breakers have not been looked at, ``finish`` included: a demonstration then
acts only on versions whose breaker table it has seen, and looking is never
a decision the truth makes.  ``after_breakers`` is the cheaper middle way:
``needed``, and a look after every breaker correction and before ``finish``.
A look yields to the action budget (``skipped_looks`` counts it).

**Refusal paths** (``build_refusal``).  The true corrections up to the first
breaker correction (none when the case has no breaker error), then, on the
version the student has not looked at, the call the supervised model most
often had refused there: a fit of the healthy line with the largest
multiplier (``plausible_errors``).  Kept only when the tool refuses it; the
refused call is context, never a target, and the rows begin with the step
after it, under the look rule.

**Breakers-last paths** (``build_breakers_last``).  For a case with a
breaker error and another one, the same true corrections with the breakers
last: the state where the lines or meters are corrected and a breaker is
still wrong, which the supervised model reaches by correcting what it sees
first, is then in the demonstrations, with the look that shows the breaker.
A line fitted on the wrong topology is fitted wrong, so once the breakers
are right the true objects still unrepaired are corrected once more.  Kept
only when the path repairs the case by both audits.

**Recovery paths** (``build_recovery``).  A demonstration that never errs
cannot teach undoing.  A recovery path replays the first ``after`` true
corrections, applies one correction to a healthy component, and then shows
the way back: ``undo``, the remaining true corrections, ``finish``.  Only
the steps from the ``undo`` on are training targets; the erroneous action is
context, never a target.  ``plausible_errors`` proposes the healthy component
a reader of the evidence would most easily mistake: the healthy meter with
the largest normalized residual, the healthy line with the largest
multiplier, the healthy breaker with the largest score.  That choice
simulates a student's mistake; recovery paths from a trained model's own
failed episodes can replace it once such episodes exist.

**Stopping.**  Every path ends with ``finish`` on the state the truth says
is repaired (or not), so the data holds as many stop decisions as cases, and
a recovery path with ``after`` equal to the number of true corrections is a
wrong correction made after everything was already right.

**Physical disturbances** (an environment of ``minimal_env_v2``).  For every
true fault, unbalanced load and harmonic source the truth adds its location,
and once per data source the reduction of the readings that removes its
footprint (``phasors`` for a fault or an unbalanced load, ``spectra`` for a
harmonic source).  The default order is breakers, reductions, locations,
lines, meters; the order search is the one above.  Two decisions of such a
path are the truth's and rest on nothing the student has seen: to look at a
view (before the first reduction or location that reads that data, and never
on a case without a disturbance), and so, on the first estimate, which family
the case holds.  After the look the reduction and the location follow from a
table the student is shown.  A view has a row for every bus of the network
model it was drawn on, so the look is made again where a breaker correction
has since split or merged a bus (in the first order tried the breakers come
first, and there is one look).  A load or a source is located by the bus that
holds it in the operator's model as it stands (``bus_of_load``): after a
breaker correction that splits its bus that is one of the two sections, and
the tables of that model show both.  When the queue ends with a true line or
meter still unrepaired, their corrections run once more (at most twice): a
line fitted before the fault on it was located is fitted on readings that
still held the fault's effect.  A case without a disturbance gets the path
it has under ``v1``.
"""
from __future__ import annotations

import copy
import itertools
import math
import random
import zlib
from typing import Any, Mapping, Sequence

from psse_env.minimal.actions import (
    CORRECT_MEASUREMENTS,
    CORRECT_PARAMETERS,
    CORRECT_TOPOLOGY,
    DISTURBANCE_TOOLS,
    ERROR_TOOL,
    FINISH,
    INSPECT,
    LOCATE_HARMONIC_SOURCE,
    LOCATE_HIF,
    LOCATE_UNBALANCE,
    OUTCOME_RESOLVED,
    OUTCOME_UNRESOLVED,
    REDUCE_READINGS,
    UNDO,
    VIEW_BREAKERS,
    VIEW_PHASORS,
    VIEW_SPECTRA,
)
from psse_env.minimal.env import CONTRACT, CONTRACT_V2, MinimalDiagnosisEnv
from psse_env.minimal.scoring import audit_scenario, disturbance_truth, physical_comparison, score_env, section_buses

DEMONSTRATION_CONTRACT = "minimal_truth_demonstration_v1"
#: The default order of a success path.  The three tools of ``v1`` keep their order among themselves; under ``v2``
#: line fits run after reading reductions and before fault locations so a faulted stale line is fitted first.
FAMILY_ORDER = {CORRECT_TOPOLOGY: 0, REDUCE_READINGS: 1, CORRECT_PARAMETERS: 2,
                LOCATE_HIF: 3, LOCATE_UNBALANCE: 3, LOCATE_HARMONIC_SOURCE: 3, CORRECT_MEASUREMENTS: 4}
LOCATION_TOOLS = (LOCATE_HIF, LOCATE_UNBALANCE, LOCATE_HARMONIC_SOURCE)
#: The data a reduction or a location reads, which is the view a demonstration looks at before the first of them.
VIEW_OF_TOOL = {LOCATE_HIF: VIEW_PHASORS, LOCATE_UNBALANCE: VIEW_PHASORS, LOCATE_HARMONIC_SOURCE: VIEW_SPECTRA}
#: How often the corrections of true lines and meters still unrepaired run again beside a disturbance.
DISTURBANCE_REFIT_ROUNDS = 2
KIND_INSPECT, KIND_CORRECTION, KIND_UNDO, KIND_FINISH = "inspect", "correction", "undo", "finish"
KIND_PREFIX, KIND_ERROR, KIND_REFUSED = "prefix", "injected_error", "refused_call"
#: Step kinds that are training targets.  The replayed prefix repeats the success path, the injected error is wrong
#: and the refused call is the student's mistake the path answers.
TARGET_KINDS = (KIND_INSPECT, KIND_CORRECTION, KIND_UNDO, KIND_FINISH)
REPRESENTABLE_FLIPS = frozenset({"dangling_line_terminal", "reconnect_line_terminal", "bus_split", "merge"})
#: The look rules (module docstring, "Look rules").  ``needed`` is the first build's and the default.
LOOK_NEEDED, LOOK_AFTER_BREAKERS, LOOK_EVERY_VERSION = "needed", "after_breakers", "every_version"
LOOK_RULES = (LOOK_NEEDED, LOOK_AFTER_BREAKERS, LOOK_EVERY_VERSION)
INSPECT_BREAKERS = {"tool": INSPECT, "arguments": {"view": VIEW_BREAKERS}}


def _scenario_id(root: Mapping[str, Any]) -> str:
    execution = root.get("execution") if isinstance(root.get("execution"), Mapping) else root
    return str((execution or {}).get("scenario_id") or (execution or {}).get("id") or "")


def disturbance_actions(root: Mapping[str, Any], *, balance_dual_order: bool = False) -> list[dict[str, Any]]:
    """The reductions and locations the truth names (``minimal_env_v2``): each source once, then each object.

    With ``balance_dual_order`` on a dual-disturbance case (both phasor and harmonic disturbances present), the
    deterministic parity of ``scenario_id`` alternates whether ``phasors`` or ``spectra`` leads so supervised
    demonstrations do not always open ``phasors`` first on dual disturbances.
    """
    truth = disturbance_truth(audit_scenario(root))
    has_phasors = bool(truth["hif"] or truth["unbalance"])
    has_spectra = bool(truth["harmonic_sources"])
    spectra_first = bool(balance_dual_order and has_phasors and has_spectra
                         and (zlib.crc32(_scenario_id(root).encode("utf-8")) & 1))
    phasor_red = [{"tool": REDUCE_READINGS, "arguments": {"source": VIEW_PHASORS}}] if has_phasors else []
    spectra_red = [{"tool": REDUCE_READINGS, "arguments": {"source": VIEW_SPECTRA}}] if has_spectra else []
    phasor_loc: list[dict[str, Any]] = [
        {"tool": LOCATE_HIF, "arguments": {"line": int(item["line"]), "phase": str(item["phase"])}}
        for item in sorted(truth["hif"], key=lambda item: (item["line"], item["phase"]))
    ] + [{"tool": LOCATE_UNBALANCE, "arguments": {"bus": int(bus)}} for bus in truth["unbalance"]]
    spectra_loc = [{"tool": LOCATE_HARMONIC_SOURCE, "arguments": {"bus": int(bus)}} for bus in truth["harmonic_sources"]]
    if spectra_first:
        return spectra_red + phasor_red + spectra_loc + phasor_loc
    return phasor_red + spectra_red + phasor_loc + spectra_loc


def quiet_views_of(root: Mapping[str, Any]) -> list[str]:
    """The auxiliary views of ``minimal_env_v2`` whose disturbance families are absent from ``root``'s truth."""
    truth = disturbance_truth(audit_scenario(root))
    out: list[str] = []
    if not (truth["hif"] or truth["unbalance"]):
        out.append(VIEW_PHASORS)
    if not truth["harmonic_sources"]:
        out.append(VIEW_SPECTRA)
    return out


def bus_of_load(env: MinimalDiagnosisEnv, planning_bus: int, version: int | None = None) -> int:
    """The bus of the operator's model of a version (the current one) that holds the load of a planning bus.

    The planning bus itself, unless a breaker correction that splits or merges buses has stored a layout whose
    sections put the load's node on another bus.  Read from the state's layout: a privileged reading, for the
    demonstrations and the offline checks.
    """
    state = env.final_state() if version is None else env.store.state(int(version))  # type: ignore[union-attr]
    layout = (state.get("metadata") or {}).get("operator_layout")
    node_to_bus = layout.get("node_to_bus") if isinstance(layout, Mapping) else None
    if not isinstance(node_to_bus, Mapping):
        return int(planning_bus)
    node = env.kernel.providers._node_breaker_model().equipment["load"].get(int(planning_bus))
    number = node_to_bus.get(node) if node is not None else None
    return int(planning_bus) if number is None else int(number)


def _bound(run: "_Run", action: Mapping[str, Any]) -> dict[str, Any]:
    """``action`` with a located load or source named by the bus that holds it now (module docstring)."""
    out = copy.deepcopy(dict(action))
    if out.get("tool") in (LOCATE_UNBALANCE, LOCATE_HARMONIC_SOURCE):
        out["arguments"]["bus"] = bus_of_load(run.env, int(out["arguments"]["bus"]))
    return out


def truth_corrections(root: Mapping[str, Any], *, disturbances: bool = False,
                      balance_dual_order: bool = False) -> list[dict[str, Any]]:
    """The corrections the truth names, as actions of the minimal interface, breakers first.

    With ``disturbances`` (an environment of ``minimal_env_v2``) the reductions and locations of the true
    physical disturbances follow them.
    """
    if disturbances:
        return truth_corrections(root) + disturbance_actions(root, balance_dual_order=balance_dual_order)
    scenario = audit_scenario(root)
    from psse_env.dagger.release_audit import _not_applicable_parameter_targets

    isolated = {int(target[1]) + 1 for target in _not_applicable_parameter_targets(scenario) if target[0] == "branch_row0"}
    actions: list[dict[str, Any]] = []
    for item in sorted(scenario.get("true_topology_errors") or [], key=lambda row: str(row.get("cb_name") or row.get("line_index1"))):
        if item.get("cb_name"):
            actions.append({"tool": CORRECT_TOPOLOGY, "arguments": {
                "breaker": str(item["cb_name"]), "status": "closed" if item.get("true_cb_closed") else "open"}})
        else:
            line = int(item["line_index1"]) if item.get("line_index1") is not None else int(item["branch_row0"]) + 1
            actions.append({"tool": CORRECT_TOPOLOGY, "arguments": {
                "line": line, "status": "in" if float(item.get("expected_status", 1)) > 0 else "out"}})
    for item in sorted(scenario.get("true_parameter_errors") or [], key=lambda row: int(row["line_index1"])):
        if int(item["line_index1"]) not in isolated:  # an isolated line carries no current: nothing can estimate it
            actions.append({"tool": CORRECT_PARAMETERS, "arguments": {"line": int(item["line_index1"])}})
    meters = sorted(int(item["index"]) for item in scenario.get("true_measurement_errors") or [] if item.get("index") is not None)
    if meters:
        actions.append({"tool": CORRECT_MEASUREMENTS, "arguments": {"meters": meters}})
    return actions


def orders(corrections: Sequence[Mapping[str, Any]], limit: int) -> list[list[dict[str, Any]]]:
    """Breakers, lines, meters; then every other order, at most ``limit`` in all."""
    first = sorted((copy.deepcopy(dict(action)) for action in corrections), key=lambda action: FAMILY_ORDER[action["tool"]])
    out: list[list[dict[str, Any]]] = []
    for permutation in itertools.permutations(range(len(first))):
        out.append([copy.deepcopy(first[index]) for index in permutation])
        if len(out) >= max(1, int(limit)):
            break
    return out


def _signature(action: Mapping[str, Any]) -> str:
    return f"{action['tool']}:{sorted((action.get('arguments') or {}).items())}"


def _breakers_shown(observation: Mapping[str, Any]) -> bool:
    current = int(observation["current_version"])
    return any(int(entry["version"]) == current and "substation" in entry for entry in observation["versions"])


def _is_breaker_correction(action: Mapping[str, Any] | None) -> bool:
    return bool(action) and action.get("tool") == CORRECT_TOPOLOGY and "breaker" in (action.get("arguments") or {})


def _check_looks(looks: str) -> str:
    if looks not in LOOK_RULES:
        raise ValueError(f"looks must be one of {LOOK_RULES}, got {looks!r}")
    return looks


class _Run:
    """One scripted run: steps with the observation each action was chosen on."""

    def __init__(self, env: MinimalDiagnosisEnv, root: Mapping[str, Any], *, looks: str = LOOK_NEEDED) -> None:
        self.env = env
        self.root = root
        self.looks = _check_looks(looks)
        self.scenario = audit_scenario(root)
        self.observation = env.reset(root)
        self.steps: list[dict[str, Any]] = []
        #: The last accepted correction or ``undo``: the change that made the current version.
        self.last_change: dict[str, Any] | None = None
        self.skipped_looks = 0

    def act(self, action: Mapping[str, Any], kind: str) -> dict[str, Any]:
        before = self.observation
        self.observation, result = self.env.step(copy.deepcopy(dict(action)))
        self.steps.append({"step": self.env.steps, "kind": kind, "action": self.env.history()[-1]["action"],
                           "result": result, "observation": before})
        if result.get("status") == "ok" and action.get("tool") in (
                CORRECT_TOPOLOGY, CORRECT_PARAMETERS, CORRECT_MEASUREMENTS, UNDO, *DISTURBANCE_TOOLS):
            self.last_change = copy.deepcopy(dict(action))
        return result

    def comparison(self) -> dict[str, Any]:
        """The current state against the truth, with what it records of physical disturbances."""
        return physical_comparison(self.scenario, self.env.final_state(), self.env.standing())

    def solved(self) -> bool:
        return bool(self.comparison()["solved"])

    def room(self, reserve: int = 1) -> bool:
        """Whether an action can still be taken with ``reserve`` actions left for what must follow."""
        return not self.env.done and self.env.max_actions - self.env.steps > reserve


def _look(run: _Run, before: Mapping[str, Any], kind: str) -> bool:
    """Inspect the breakers before the action ``before`` where the run's look rule asks for it; whether it looked.

    Under ``needed`` the caller's loop holds the budget check, as in the first build; under the other rules a look
    needs room for itself, the action and, before a correction, the ``finish`` after it.
    """
    if not run.env.breakers or run.env.done or _breakers_shown(run.observation):
        return False
    if run.looks == LOOK_EVERY_VERSION:
        due = True
    else:
        due = _is_breaker_correction(before)
        if run.looks == LOOK_AFTER_BREAKERS:
            due = due or before.get("tool") == FINISH or _is_breaker_correction(run.last_change)
    if not due:
        return False
    if run.looks != LOOK_NEEDED and not run.room(reserve=1 if before.get("tool") == FINISH else 2):
        run.skipped_looks += 1
        return False
    run.act(INSPECT_BREAKERS, kind)
    return True


def _view_of(action: Mapping[str, Any]) -> str | None:
    """The view whose data a reduction or a location reads; ``None`` for every other action."""
    if action.get("tool") == REDUCE_READINGS:
        return str((action.get("arguments") or {}).get("source"))
    return VIEW_OF_TOOL.get(str(action.get("tool")))


def _view_shown(observation: Mapping[str, Any], view: str) -> bool:
    """Whether the table of ``view`` in the prompt matches the current network model (or bus layout for phasors)."""
    shown = (observation.get("views") or {}).get(view)
    if not isinstance(shown, Mapping):
        return False
    current = next((entry for entry in observation.get("versions") or []
                    if entry.get("version") == observation.get("current_version")), {})
    if view == VIEW_SPECTRA and shown.get("model_version") is not None and current.get("model_version") is not None:
        return shown.get("model_version") == current.get("model_version")
    return shown.get("layout_version") == current.get("layout_version")


def _look_auxiliary(run: _Run, before: Mapping[str, Any], kind: str) -> bool:
    """``v2``: look at the phasors or the spectra before a reduction or location that reads them.

    Once, unless a breaker correction has since given the network model other buses than the table shown has:
    the bus a location names is then a row of a table the student is shown.
    """
    view = _view_of(before)
    if view is None or run.env.done or _view_shown(run.observation, view):
        return False
    if not run.room(reserve=2):
        run.skipped_looks += 1
        return False
    return run.act({"tool": INSPECT, "arguments": {"view": view}}, kind).get("status") == "ok"


def _apply_corrections(run: _Run, queue: Sequence[Mapping[str, Any]], *, kind: str, inspect_kind: str,
                       retry: bool = True) -> list[dict[str, Any]]:
    """Run the corrections in order, inspecting the breakers first where the look rule asks for it.

    Returns the corrections whose tool failed, with the error.  A failed
    correction is tried once more after the others.
    """
    pending = [copy.deepcopy(dict(action)) for action in queue]
    again: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    tried: set[str] = set()
    while (pending or again) and run.room():
        source = pending if pending else again
        action = source[0]
        if _look(run, action, inspect_kind):
            continue
        if _look_auxiliary(run, action, inspect_kind):
            continue
        source.pop(0)
        result = run.act(_bound(run, action), kind)
        if result.get("status") != "ok":
            failed.append({"action": action, "error_code": result.get("error_code"), "error_detail": result.get("error_detail")})
            if retry and _signature(action) not in tried:
                tried.add(_signature(action))
                again.append(action)
    return failed


def _finish(run: _Run) -> None:
    if run.env.done:
        return
    _look(run, {"tool": FINISH, "arguments": {}}, KIND_INSPECT)
    if not run.env.done:
        run.act({"tool": FINISH, "arguments": {"outcome": OUTCOME_RESOLVED if run.solved() else OUTCOME_UNRESOLVED}}, KIND_FINISH)


def _record(run: _Run, *, demonstration: str, order: Sequence[Mapping[str, Any]], failed: Sequence[Mapping[str, Any]],
            **extra: Any) -> dict[str, Any]:
    score = score_env(run.root, run.env)
    return {"contract": DEMONSTRATION_CONTRACT, "demonstration": demonstration, "scenario_id": run.env.scenario_id,
            "class": score.get("class"), "order": [copy.deepcopy(dict(action)) for action in order],
            "failed_corrections": [copy.deepcopy(dict(item)) for item in failed], "steps": run.steps, "score": score,
            "solved": bool(score["solved"]), "looks": run.looks, "skipped_looks": run.skipped_looks, **extra}


def _apply_v2_refits(run: _Run, order: Sequence[Mapping[str, Any]], *, kind: str,
                     inspect_kind: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Re-run any true lines or meters still outside tolerance once disturbance terms are in effect."""
    refits: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    if any(action.get("tool") in DISTURBANCE_TOOLS for action in order):
        for _ in range(DISTURBANCE_REFIT_ROUNDS):
            again = _refits(run) if not run.env.done else []
            if not again or not run.room(reserve=len(again)):
                break
            refits += again
            failed += _apply_corrections(run, again, kind=kind, inspect_kind=inspect_kind, retry=False)
    return refits, failed


def run_order(env: MinimalDiagnosisEnv, root: Mapping[str, Any], order: Sequence[Mapping[str, Any]], *,
              opening_inspection: bool = True, looks: str = LOOK_NEEDED, demonstration: str = "success") -> dict[str, Any]:
    """One success-path run in the given order."""
    run = _Run(env, root, looks=looks)
    if opening_inspection and env.breakers:
        run.act(INSPECT_BREAKERS, KIND_INSPECT)
    failed = _apply_corrections(run, order, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    refits, refit_failed = _apply_v2_refits(run, order, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    failed += refit_failed
    _finish(run)
    built = _record(run, demonstration=demonstration, order=order, failed=failed)
    if refits:
        built["refits"] = refits
    return built


def _tidied(order: Sequence[Mapping[str, Any]], built: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """The order without the targets whose tool never worked, the ones that needed a second attempt last."""
    failed = {_signature(item["action"]) for item in built["failed_corrections"]}
    if not failed:
        return None
    worked = {_signature(step["action"]) for step in built["steps"]
              if step["kind"] == KIND_CORRECTION and step["result"].get("status") == "ok"}
    tidy = ([copy.deepcopy(dict(action)) for action in order if _signature(action) not in failed]
            + [copy.deepcopy(dict(action)) for action in order if _signature(action) in failed & worked])
    return tidy if [_signature(a) for a in tidy] != [_signature(a) for a in order] else None


def build_success(root: Mapping[str, Any], env: MinimalDiagnosisEnv, *, max_orders: int = 6,
                  opening_inspection: bool = True, looks: str = LOOK_NEEDED) -> dict[str, Any]:
    """The case's success path: the first order that ends repaired, else the first order's run."""
    _check_looks(looks)
    is_v2 = getattr(env, "contract", None) == CONTRACT_V2
    corrections = truth_corrections(root, disturbances=is_v2, balance_dual_order=is_v2)
    kept: dict[str, Any] | None = None
    runs: list[dict[str, Any]] = []

    def rank(built: Mapping[str, Any]) -> int:
        """2: repaired by both audits; 1: by the object-level one alone; 0: not repaired."""
        return int(bool(built["solved"])) + int(bool(built["solved"]) and bool(built["score"]["strict"]["solved"]))

    def note(built: Mapping[str, Any], **extra: Any) -> None:
        runs.append({"order": built["order"], "solved": built["solved"], "strict_solved": bool(built["score"]["strict"]["solved"]),
                     "actions": len(built["steps"]), "failed_corrections": len(built["failed_corrections"]), **extra})

    for order in orders(corrections, max_orders):
        built = run_order(env, root, order, opening_inspection=opening_inspection, looks=looks)
        note(built)
        if kept is None or rank(built) > rank(kept):
            kept = built
        if rank(built) == 2:
            break
    assert kept is not None
    tidied = False
    if kept["solved"]:
        tidy = _tidied(kept["order"], kept)
        if tidy is not None:
            again = run_order(env, root, tidy, opening_inspection=opening_inspection, looks=looks)
            note(again, tidied=True)
            if rank(again) >= rank(kept) and len(again["failed_corrections"]) < len(kept["failed_corrections"]):
                kept, tidied = again, True
    return {**kept, "truth_corrections": corrections, "runs": runs, "tidied": tidied,
            "orders_tried": sum(1 for item in runs if not item.get("tidied")),
            "orders_available": math.factorial(len(corrections))}


def _current(observation: Mapping[str, Any]) -> Mapping[str, Any]:
    current = int(observation["current_version"])
    return next(entry for entry in observation["versions"] if int(entry["version"]) == current)


def _plausible_hif_calls(root: Mapping[str, Any], observation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Non-true ``locate_hif`` calls ranked by zero-sequence and phase differential current in a shown phasor view."""
    if observation.get("contract") != CONTRACT_V2 or not _view_shown(observation, VIEW_PHASORS):
        return []
    scenario = audit_scenario(root)
    dt = disturbance_truth(scenario)
    true_hif = {(int(item["line"]), str(item["phase"]).lower()) for item in dt["hif"]}
    entry = _current(observation)
    recorded_hif = {(int(item["line"]), str(item["phase"]).lower())
                    for item in ((entry.get("disturbance_model") or {}).get("hif") or [])}
    phasor_lines = (((observation.get("views") or {}).get(VIEW_PHASORS) or {}).get("lines") or [])
    scored: list[tuple[tuple[float, float, int, str], dict[str, Any]]] = []
    for row in phasor_lines:
        if row.get("line") is None:
            continue
        note = str(row.get("note") or "")
        if row.get("xfmr") or row.get("out") or "xfmr" in note or "out" in note:
            continue
        line = int(row["line"])
        s0 = float(row.get("s0") or 0.0)
        for phase in ("a", "b", "c"):
            if (line, phase) in true_hif or (line, phase) in recorded_hif:
                continue
            sp = float(row.get(f"s{phase}") or 0.0)
            scored.append(((s0, sp, -line, phase), {"tool": LOCATE_HIF, "arguments": {"line": line, "phase": phase}}))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [call for _, call in scored]


def _plausible_line_fits(root: Mapping[str, Any], observation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Healthy in-service lines ranked by largest normalized Lagrange multiplier ``max(|lr|, |lx|)``."""
    scenario = audit_scenario(root)
    true_lines = {int(item["line_index1"]) for item in scenario.get("true_parameter_errors") or []}
    true_lines |= {int(item["line_index1"]) for item in scenario.get("true_topology_errors") or []
                   if item.get("line_index1") is not None}
    estimate = _current(observation)["estimate"]
    lines = [row for row in estimate.get("lines") or [] if int(row["line"]) not in true_lines and not row.get("out")
             and row.get("lr") is not None and row.get("lx") is not None]
    lines.sort(key=lambda row: max(abs(float(row["lr"])), abs(float(row["lx"]))), reverse=True)
    return [{"tool": CORRECT_PARAMETERS, "arguments": {"line": int(row["line"])}} for row in lines]


def classify_refusal(action: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    """Classify a refused tool call into numerical solver rejection vs. post-split scan-shape incompatibility."""
    detail = str(result.get("error_detail") or "")
    code = str(result.get("error_code") or "")
    tool = str(action.get("tool") or "")
    if ("parameter scan" in detail and "must contain" in detail) or "ValueError:" in detail:
        return "scan_dimension_mismatch"
    if tool == CORRECT_PARAMETERS and (code == ERROR_TOOL or "parameter_correction_failure" in detail):
        return "numerical_line_fit_refusal"
    if tool == LOCATE_HIF and "hif_fit_failure" in detail:
        return "numerical_hif_fit_refusal"
    return "other_refusal"


def plausible_errors(root: Mapping[str, Any], observation: Mapping[str, Any], *,
                     planning: Mapping[int, set[int]] | None = None) -> list[dict[str, Any]]:
    """Corrections on healthy components (and under ``v2`` false disturbance locations) easiest to mistake."""
    scenario = audit_scenario(root)
    true_meters = {int(item["index"]) for item in scenario.get("true_measurement_errors") or [] if item.get("index") is not None}
    true_lines = {int(item["line_index1"]) for item in scenario.get("true_parameter_errors") or []}
    true_lines |= {int(item["line_index1"]) for item in scenario.get("true_topology_errors") or [] if item.get("line_index1") is not None}
    true_breakers = {str(item["cb_name"]) for item in scenario.get("true_topology_errors") or [] if item.get("cb_name")}
    entry = _current(observation)
    estimate = entry["estimate"]
    out: list[dict[str, Any]] = []
    meters = [row for row in estimate.get("meters") or [] if row.get("residual") is not None and int(row["index"]) not in true_meters]
    if meters:
        worst = max(meters, key=lambda row: abs(float(row["residual"])))
        out.append({"tool": CORRECT_MEASUREMENTS, "arguments": {"meters": [int(worst["index"])]}})
    lines = [row for row in estimate.get("lines") or [] if int(row["line"]) not in true_lines and not row.get("out")
             and row.get("lr") is not None and row.get("lx") is not None]
    if lines:
        worst = max(lines, key=lambda row: max(abs(float(row["lr"])), abs(float(row["lx"]))))
        out.append({"tool": CORRECT_PARAMETERS, "arguments": {"line": int(worst["line"])}})
    breakers = [row for row in (entry.get("substation") or {}).get("breakers") or []
                if str(row["cb"]) not in true_breakers and row.get("flip_effect") in REPRESENTABLE_FLIPS
                and row.get("score") is not None and int(row.get("line") or 0) not in true_lines]
    if breakers:
        worst = max(breakers, key=lambda row: abs(float(row["score"])))
        out.append({"tool": CORRECT_TOPOLOGY, "arguments": {
            "breaker": str(worst["cb"]), "status": "open" if str(worst["status"]) == "closed" else "closed"}})
    if observation.get("contract") != CONTRACT_V2:
        return out
    dt = disturbance_truth(scenario)
    disturbance_model = entry.get("disturbance_model") or {}

    def is_true_bus(bus: int, targets: set[int]) -> bool:
        mapped = set((planning or {}).get(int(bus)) or [int(bus)])
        return bool(mapped & targets)

    if _view_shown(observation, VIEW_PHASORS):
        recorded_unb = {int(bus) for bus in (disturbance_model.get("unbalance") or [])}
        true_unb = set(dt["unbalance"])
        phasor_buses = (((observation.get("views") or {}).get(VIEW_PHASORS) or {}).get("buses") or [])
        unb_rows = [row for row in phasor_buses if row.get("bus") is not None
                    and int(row["bus"]) not in recorded_unb and not is_true_bus(int(row["bus"]), true_unb)]
        if unb_rows:
            worst_unb = min(unb_rows, key=lambda row: (float(row.get("p2") or 0.0),
                                                       -abs(float(row.get("v2") or 0.0)), int(row["bus"])))
            out.append({"tool": LOCATE_UNBALANCE, "arguments": {"bus": int(worst_unb["bus"])}})
        hif_calls = _plausible_hif_calls(root, observation)
        if hif_calls:
            out.append(hif_calls[0])
    if _view_shown(observation, VIEW_SPECTRA):
        recorded_harm = {int(bus) for bus in (disturbance_model.get("harmonic_sources") or [])}
        true_harm = set(dt["harmonic_sources"])
        spectra_buses = (((observation.get("views") or {}).get(VIEW_SPECTRA) or {}).get("buses") or [])
        harm_rows = [row for row in spectra_buses if row.get("bus") is not None
                     and int(row["bus"]) not in recorded_harm and not is_true_bus(int(row["bus"]), true_harm)]
        if harm_rows:
            if true_harm:
                # On a true harmonic case the classic trap is picking the highest-THD resonance bus (e.g. capacitor bus).
                worst_harm = max(harm_rows, key=lambda row: (float(row.get("total") or 0.0), -int(row["bus"])))
            else:
                # On a quiet spectra table the classic hallucination is picking the non-reference bus with smallest fit.
                with_fit = [row for row in harm_rows if row.get("fit") is not None]
                worst_harm = (min(with_fit, key=lambda row: (float(row["fit"]), int(row["bus"]))) if with_fit
                              else max(harm_rows, key=lambda row: (float(row.get("total") or 0.0), -int(row["bus"]))))
            out.append({"tool": LOCATE_HARMONIC_SOURCE, "arguments": {"bus": int(worst_harm["bus"])}})
    return out


def _stage_recovery_run(root: Mapping[str, Any], env: MinimalDiagnosisEnv, order: Sequence[Mapping[str, Any]], *,
                        after: int, candidate_error: Mapping[str, Any] | None, family: str | None,
                        delay: int = 0, opening_inspection: bool, looks: str) -> dict[str, Any] | None:
    run = _Run(env, root, looks=looks)
    if opening_inspection and env.breakers:
        run.act(INSPECT_BREAKERS, KIND_PREFIX)
    prefix, rest = list(order[: int(after)]), list(order[int(after):])
    if _apply_corrections(run, prefix, kind=KIND_PREFIX, inspect_kind=KIND_PREFIX, retry=False) or run.env.done:
        return None
    if int(after) == len(order) and getattr(env, "contract", None) == CONTRACT_V2:
        _, refit_failed = _apply_v2_refits(run, order, kind=KIND_PREFIX, inspect_kind=KIND_PREFIX)
        if refit_failed or run.env.done:
            return None
    breaker_error = (candidate_error is None and family == CORRECT_TOPOLOGY) or (
        candidate_error is not None and candidate_error["tool"] == CORRECT_TOPOLOGY and "breaker" in candidate_error["arguments"])
    looked_before = (looks == LOOK_EVERY_VERSION
                     or (looks == LOOK_AFTER_BREAKERS and _is_breaker_correction(run.last_change)))
    if (breaker_error or looked_before) and env.breakers and not _breakers_shown(run.observation):
        run.act(INSPECT_BREAKERS, KIND_PREFIX)
    target_tool = str(candidate_error["tool"]) if candidate_error is not None else family
    needed_view = VIEW_OF_TOOL.get(str(target_tool)) if getattr(env, "contract", None) == CONTRACT_V2 else None
    if needed_view is not None and not _view_shown(run.observation, needed_view):
        if not run.room(reserve=3) or run.act({"tool": INSPECT, "arguments": {"view": needed_view}},
                                              KIND_PREFIX).get("status") != "ok":
            return None
    error = candidate_error
    if error is None:
        planning = section_buses(run.env.final_state()) if getattr(env, "contract", None) == CONTRACT_V2 else None
        candidates = [item for item in plausible_errors(root, run.observation, planning=planning)
                      if family in (None, item["tool"])]
        if not candidates:
            return None
        error = candidates[0]
    clean_version = int(run.observation["current_version"])
    span = max(0, int(delay))
    if span > 0 and span > len(rest):
        return None
    reserve = (2 + len(rest) + span) if looks == LOOK_NEEDED else (2 * len(rest) + 2 * span + 3)
    if not run.room(reserve=reserve) or run.act(error, KIND_ERROR).get("status") != "ok":
        return None
    err_version = int(run.observation["current_version"])
    if span > 0:
        intervening = list(rest[:span])
        if _apply_corrections(run, intervening, kind=KIND_PREFIX, inspect_kind=KIND_PREFIX, retry=False) or run.env.done:
            return None
        if int(run.observation["current_version"]) <= err_version:
            return None
        undo: dict[str, Any] = {"tool": UNDO, "arguments": {"version": clean_version}}
    else:
        undo = {"tool": UNDO, "arguments": {}}
    _look(run, undo, KIND_INSPECT)
    if run.act(undo, KIND_UNDO).get("status") != "ok":
        return None
    failed = _apply_corrections(run, rest, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    refits, refit_failed = _apply_v2_refits(run, order, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    failed += refit_failed
    _finish(run)
    extra: dict[str, Any] = {}
    if refits:
        extra["refits"] = refits
    if getattr(env, "contract", None) == CONTRACT_V2 or span > 0:
        extra["recovery_mode"] = "delayed" if span > 0 else "immediate"
        if span > 0:
            extra["undo_target_version"] = clean_version
    return _record(run, demonstration="recovery", order=order, failed=failed, after=int(after),
                   injected_error=copy.deepcopy(dict(error)), **extra)


def build_recovery(root: Mapping[str, Any], env: MinimalDiagnosisEnv, order: Sequence[Mapping[str, Any]], *,
                   after: int, family: str | None = None, error: Mapping[str, Any] | None = None,
                   delay: int = 0, opening_inspection: bool = True,
                   looks: str = LOOK_NEEDED) -> dict[str, Any] | None:
    """A recovery path: ``after`` true corrections, one wrong action, then immediate ``undo()`` or delayed
    ``undo(version=v_clean)`` after ``delay`` valid actions, followed by the remaining true corrections.
    """
    if error is None and family == LOCATE_HIF and getattr(env, "contract", None) == CONTRACT_V2:
        probe = _Run(env, root, looks=looks)
        if opening_inspection and env.breakers:
            probe.act(INSPECT_BREAKERS, KIND_PREFIX)
        if _apply_corrections(probe, list(order[: int(after)]), kind=KIND_PREFIX, inspect_kind=KIND_PREFIX,
                              retry=False) or probe.env.done:
            return None
        if not _view_shown(probe.observation, VIEW_PHASORS):
            if not probe.room(reserve=3) or probe.act({"tool": INSPECT, "arguments": {"view": VIEW_PHASORS}},
                                                      KIND_PREFIX).get("status") != "ok":
                return None
        for call in _plausible_hif_calls(root, probe.observation)[:6]:
            built = _stage_recovery_run(root, env, order, after=after, candidate_error=call, family=family,
                                        delay=delay, opening_inspection=opening_inspection, looks=looks)
            if built is not None:
                return built
        return None
    return _stage_recovery_run(root, env, order, after=after, candidate_error=error, family=family,
                               delay=delay, opening_inspection=opening_inspection, looks=looks)


def _stage_refusal_run(root: Mapping[str, Any], env: MinimalDiagnosisEnv, order: Sequence[Mapping[str, Any]], *,
                       after: int, candidate_error: Mapping[str, Any] | None, require_phasors: bool,
                       allow_structural_refusal: bool, require_solved: bool,
                       opening_inspection: bool, looks: str) -> dict[str, Any] | None:
    run = _Run(env, root, looks=looks)
    if opening_inspection and env.breakers:
        run.act(INSPECT_BREAKERS, KIND_PREFIX)
    prefix, rest = list(order[:after]), list(order[after:])
    if _apply_corrections(run, prefix, kind=KIND_PREFIX, inspect_kind=KIND_PREFIX, retry=False) or run.env.done:
        return None
    if require_phasors and not _view_shown(run.observation, VIEW_PHASORS):
        if not run.room(reserve=2 * len(rest) + 3) or run.act(
                {"tool": INSPECT, "arguments": {"view": VIEW_PHASORS}}, KIND_PREFIX).get("status") != "ok":
            return None
    error = candidate_error
    if error is None:
        candidates = [item for item in plausible_errors(root, run.observation) if item["tool"] == CORRECT_PARAMETERS]
        if not candidates:
            return None
        error = candidates[0]
    if not run.room(reserve=2 * len(rest) + 2):
        return None
    result = run.act(error, KIND_REFUSED)
    if result.get("status") == "ok":
        return None
    category = classify_refusal(error, result)
    if not allow_structural_refusal and category == "scan_dimension_mismatch":
        return None
    failed = _apply_corrections(run, rest, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    refits, refit_failed = _apply_v2_refits(run, order, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    failed += refit_failed
    _finish(run)
    extra = {"refits": refits} if refits else {}
    built = _record(run, demonstration="refusal", order=order, failed=failed, after=after,
                    refused_call=copy.deepcopy(dict(error)),
                    refusal={"error_code": result.get("error_code"),
                             "error_detail": str(result.get("error_detail") or "")[:200],
                             "category": category}, **extra)
    if require_solved and not (built["solved"] and built["score"]["strict"]["solved"]):
        return None
    return built


def build_refusal(root: Mapping[str, Any], env: MinimalDiagnosisEnv, order: Sequence[Mapping[str, Any]], *,
                  error: Mapping[str, Any] | None = None, opening_inspection: bool = True,
                  looks: str = LOOK_NEEDED, allow_structural_refusal: bool = False) -> dict[str, Any] | None:
    """A refusal path: the true corrections up to the first breaker correction, a call the tool refuses, the rest.

    Under ``minimal_env_v2`` post-split scan-dimension ``ValueError`` refusals are rejected unless
    ``allow_structural_refusal`` is set (staging before the split or trying other healthy lines / ``locate_hif``
    instead), and the sequence must end repaired by both audits.
    """
    is_v2 = getattr(env, "contract", None) == CONTRACT_V2
    first = next((index for index, action in enumerate(order) if _is_breaker_correction(action)), None)
    after = 0 if first is None else first + 1
    if error is not None or not is_v2:
        return _stage_refusal_run(root, env, order, after=after, candidate_error=error, require_phasors=False,
                                  allow_structural_refusal=True if not is_v2 else allow_structural_refusal,
                                  require_solved=False, opening_inspection=opening_inspection, looks=looks)
    # Under v2, try staging a numerical healthy-line fit refusal at ``after`` (and at ``0`` when ``after > 0`` split a bus).
    cut_points = [after] + ([0] if after > 0 else [])
    for cut in cut_points:
        probe = _Run(env, root, looks=looks)
        if opening_inspection and env.breakers:
            probe.act(INSPECT_BREAKERS, KIND_PREFIX)
        if _apply_corrections(probe, list(order[:cut]), kind=KIND_PREFIX, inspect_kind=KIND_PREFIX,
                              retry=False) or probe.env.done:
            continue
        for call in _plausible_line_fits(root, probe.observation)[:4]:
            built = _stage_refusal_run(root, env, order, after=cut, candidate_error=call, require_phasors=False,
                                       allow_structural_refusal=allow_structural_refusal, require_solved=True,
                                       opening_inspection=opening_inspection, looks=looks)
            if built is not None:
                return built
    # Fallback: stage a numerical locate_hif refusal on an unfaulted line with phasors shown in prefix.
    probe = _Run(env, root, looks=looks)
    if opening_inspection and env.breakers:
        probe.act(INSPECT_BREAKERS, KIND_PREFIX)
    if _apply_corrections(probe, list(order[:after]), kind=KIND_PREFIX, inspect_kind=KIND_PREFIX,
                          retry=False) or probe.env.done:
        return None
    if not _view_shown(probe.observation, VIEW_PHASORS):
        if not probe.room(reserve=3) or probe.act({"tool": INSPECT, "arguments": {"view": VIEW_PHASORS}},
                                                  KIND_PREFIX).get("status") != "ok":
            return None
    for call in _plausible_hif_calls(root, probe.observation)[:6]:
        built = _stage_refusal_run(root, env, order, after=after, candidate_error=call, require_phasors=True,
                                   allow_structural_refusal=allow_structural_refusal, require_solved=True,
                                   opening_inspection=opening_inspection, looks=looks)
        if built is not None:
            return built
    return None


def breakers_last(order: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The same corrections with breaker corrections moved after reductions/repairs (and before ``v2`` locations)."""
    before = [copy.deepcopy(dict(action)) for action in order
              if not _is_breaker_correction(action) and action.get("tool") not in LOCATION_TOOLS]
    breakers = [copy.deepcopy(dict(action)) for action in order if _is_breaker_correction(action)]
    locations = [copy.deepcopy(dict(action)) for action in order if action.get("tool") in LOCATION_TOOLS]
    return before + breakers + locations


def _refits(run: _Run) -> list[dict[str, Any]]:
    """The corrections of the true lines and meters the current state still leaves unrepaired, to run once more."""
    left = [error for error in run.comparison()["errors"] if not error["repaired"]]
    out = [{"tool": CORRECT_PARAMETERS, "arguments": {"line": int(error["line"])}}
           for error in sorted((error for error in left if error["kind"] == "line"), key=lambda error: int(error["line"]))]
    meters = sorted(int(error["meter"]) for error in left if error["kind"] == "meter")
    if meters:
        out.append({"tool": CORRECT_MEASUREMENTS, "arguments": {"meters": meters}})
    return out


def build_breakers_last(root: Mapping[str, Any], env: MinimalDiagnosisEnv, order: Sequence[Mapping[str, Any]], *,
                        opening_inspection: bool = True, looks: str = LOOK_NEEDED,
                        mask_divergence: bool | None = None) -> dict[str, Any] | None:
    """A breakers-last path (module docstring), or ``None`` when the case lacks a breaker error or another one, the
    order already has its breakers last, or the path does not repair the case by both audits.

    With ``mask_divergence`` (on by default under ``minimal_env_v2``), the opening inspection and the initial
    non-breaker step that departs from ``build_success`` are marked ``KIND_PREFIX`` so ``breakers_last`` never emits a
    conflicting supervised target on the exact same prompt as ``build_success``, teaching only how to complete the
    diagnosis after entering the non-breaker-first state.
    """
    if not any(_is_breaker_correction(action) for action in order) or all(_is_breaker_correction(action) for action in order):
        return None
    alternative = breakers_last(order)
    if [_signature(action) for action in alternative] == [_signature(action) for action in order]:
        return None
    if mask_divergence is None:
        mask_divergence = getattr(env, "contract", None) == CONTRACT_V2
    run = _Run(env, root, looks=looks)
    if opening_inspection and env.breakers:
        run.act(INSPECT_BREAKERS, KIND_PREFIX if mask_divergence else KIND_INSPECT)
    if mask_divergence:
        div = next((idx for idx, (alt_act, ord_act) in enumerate(zip(alternative, order))
                    if _signature(alt_act) != _signature(ord_act)), 0)
        if _apply_corrections(run, alternative[: div + 1], kind=KIND_PREFIX, inspect_kind=KIND_PREFIX,
                              retry=False) or run.env.done:
            return None
        failed = _apply_corrections(run, alternative[div + 1 :], kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    else:
        failed = _apply_corrections(run, alternative, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    refits: list[dict[str, Any]] = []
    rounds = DISTURBANCE_REFIT_ROUNDS if any(action.get("tool") in DISTURBANCE_TOOLS for action in alternative) else 1
    for _ in range(rounds):
        again = _refits(run) if not run.env.done else []
        if not again or not run.room(reserve=len(again)):
            break
        refits += again
        failed += _apply_corrections(run, again, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT, retry=False)
    _finish(run)
    built = _record(run, demonstration="breakers_last", order=alternative, failed=failed, refits=refits)
    if not (built["solved"] and built["score"]["strict"]["solved"]):
        return None
    return built


def negative_view_plan(root: Mapping[str, Any], order: Sequence[Mapping[str, Any]], *, seed: int,
                       count: int = 1) -> list[dict[str, Any]]:
    """Where and which quiet auxiliary view to place as unsupervised ``KIND_PREFIX`` context under ``v2``."""
    if int(count) <= 0:
        return []
    views = list(quiet_views_of(root))
    if not views:
        return []
    rng = random.Random(f"negview:{int(seed)}:{_scenario_id(root)}")
    rng.shuffle(views)
    chosen_views = [views[index % len(views)] for index in range(min(int(count), len(views)))]
    plan: list[dict[str, Any]] = []
    total = len(order)
    has_location = any(action.get("tool") in LOCATION_TOOLS for action in order)
    for view_name in chosen_views:
        if total == 0:
            after = 0
        else:
            draw = rng.random()
            # On disturbance cases give 40% share to ``after == total`` so the model sees matched preservation examples
            # (valid recorded location + newly opened quiet second view -> ``finish("resolved")`` instead of ``undo``).
            opening_cut = 0.45 if has_location else 0.55
            terminal_cut = 0.85 if has_location else 0.80
            if draw < opening_cut:
                after = 0
            elif draw < terminal_cut or total == 1:
                after = total
            else:
                after = rng.randint(1, total - 1)
        plan.append({"after": after, "view": view_name})
    return plan


def build_negative_view(root: Mapping[str, Any], env: MinimalDiagnosisEnv, order: Sequence[Mapping[str, Any]], *,
                        after: int = 0, view: str | None = None, opening_inspection: bool = True,
                        looks: str = LOOK_NEEDED) -> dict[str, Any] | None:
    """An unsupervised look at a quiet auxiliary view (``KIND_PREFIX``), followed by supervised target decisions.

    Because the look at ``view`` is ``KIND_PREFIX`` (never a training target), this path injects zero gradient
    toward unconditional querying on the pre-look state while teaching the model to read a quiet ``phasors`` or
    ``spectra`` table without fabricating a reduction or location (and, when the case holds a disturbance in the
    *other* auxiliary stream, to query that other stream next).
    """
    if getattr(env, "contract", None) != CONTRACT_V2:
        return None
    quiet = quiet_views_of(root)
    if not quiet:
        return None
    target_view = quiet[0] if view is None else str(view)
    if target_view not in quiet:
        return None
    run = _Run(env, root, looks=looks)
    if opening_inspection and env.breakers:
        run.act(INSPECT_BREAKERS, KIND_PREFIX)
    cut = max(0, min(int(after), len(order)))
    prefix, rest = list(order[:cut]), list(order[cut:])
    if _apply_corrections(run, prefix, kind=KIND_PREFIX, inspect_kind=KIND_PREFIX, retry=False) or run.env.done:
        return None
    prefix_refits: list[dict[str, Any]] = []
    if cut == len(order):
        prefix_refits, refit_failed = _apply_v2_refits(run, order, kind=KIND_PREFIX, inspect_kind=KIND_PREFIX)
        if refit_failed or run.env.done:
            return None
    if _view_shown(run.observation, target_view):
        return None
    reserve = (1 + len(rest)) if looks == LOOK_NEEDED else (2 * len(rest) + 2)
    if not run.room(reserve=reserve):
        return None
    looked = run.act({"tool": INSPECT, "arguments": {"view": target_view}}, KIND_PREFIX)
    if looked.get("status") != "ok":
        return None
    failed = _apply_corrections(run, rest, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
    refits: list[dict[str, Any]] = list(prefix_refits)
    if cut < len(order):
        more_refits, refit_failed = _apply_v2_refits(run, order, kind=KIND_CORRECTION, inspect_kind=KIND_INSPECT)
        refits += more_refits
        failed += refit_failed
    _finish(run)
    extra = {"refits": refits} if refits else {}
    built = _record(run, demonstration="negative_view", order=order, failed=failed, after=cut,
                    negative_view=target_view, **extra)
    if not (built["solved"] and built["score"]["strict"]["solved"]):
        return None
    return built


def recovery_plan(root: Mapping[str, Any], order: Sequence[Mapping[str, Any]], *, seed: int, count: int = 1,
                  contract: str = CONTRACT) -> list[dict[str, Any]]:
    """Where and in which family to stage the errors of a case's recovery paths, drawn from the case's own seed."""
    scenario_id = _scenario_id(root)
    rng = random.Random(f"{int(seed)}:{scenario_id}")
    if contract != CONTRACT_V2:
        families = [CORRECT_MEASUREMENTS, CORRECT_PARAMETERS, CORRECT_TOPOLOGY]
        return [{"after": rng.randint(0, len(order)), "family": rng.choice(families)} for _ in range(int(count))]
    families = [CORRECT_MEASUREMENTS, CORRECT_PARAMETERS, CORRECT_TOPOLOGY,
                LOCATE_UNBALANCE, LOCATE_HARMONIC_SOURCE, LOCATE_HIF]
    plan = []
    for _ in range(int(count)):
        delayed = len(order) > 0 and rng.random() < 0.45
        if delayed:
            after = rng.randint(0, len(order) - 1)
            delay = 2 if (order[after].get("tool") == REDUCE_READINGS and after + 1 < len(order)) else 1
        else:
            after = rng.randint(0, len(order))
            delay = 0
        candidates = list(families)
        rng.shuffle(candidates)
        plan.append({"after": after, "delay": delay, "family": candidates[0], "fallbacks": candidates[1:]})
    return plan


__all__ = [
    "DEMONSTRATION_CONTRACT", "KIND_CORRECTION", "KIND_ERROR", "KIND_FINISH", "KIND_INSPECT", "KIND_PREFIX", "KIND_REFUSED",
    "KIND_UNDO", "LOOK_AFTER_BREAKERS", "LOOK_EVERY_VERSION", "LOOK_NEEDED", "LOOK_RULES", "TARGET_KINDS",
    "breakers_last", "build_breakers_last", "build_negative_view", "build_recovery", "build_refusal", "build_success",
    "bus_of_load", "classify_refusal", "disturbance_actions", "negative_view_plan", "orders", "plausible_errors",
    "quiet_views_of", "recovery_plan", "run_order", "truth_corrections",
]
