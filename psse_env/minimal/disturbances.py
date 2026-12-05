"""Physical disturbances in ``minimal_env_v2``: what a version records, and what the kernel computes from it.

A high-impedance fault, an unbalanced load and a harmonic source are not errors of the operator's model or of a
meter, so no correction of the model or of a reading removes them.  A version of the state therefore carries a
*disturbance model*: the reductions of the readings the model asked for and the objects it located.  From that
record and the auxiliary data of the case (phase phasors and harmonic spectra) the kernel computes *terms*: what
each measurement holds beside balanced fundamental power flow.  The estimate, the meter repair and the line fit
then read every measurement minus the terms.  A term never edits a reading or the line table, so the object-level
comparison of meters, lines and breakers with the clean case is what it was.

What is computed, and from what (``research/fault_families_20261204`` holds the study behind each choice):

``reduce_readings("phasors")``
    From the phase phasors: phase-a minus positive-sequence voltage magnitude on every voltage channel, and the
    negative- and zero-sequence power ``V2 I2* + V0 I0*`` on every power channel (per line terminal; a bus's
    injection is the sum over the terminals the operator's model connects to it).
``reduce_readings("spectra")``
    From the harmonic spectra: true-RMS minus fundamental voltage on every voltage channel, and the harmonic
    power the watt/var transducer reads in the flows, with harmonic branch currents from the operator's line
    table.
``locate_hif(line, phase)``
    The two-terminal estimate of a shunt fault on that line and phase from the phasors and the operator's line
    table (position and resistance), and the effect of that fault on every channel: the prediction of the
    split-line model minus the unfaulted model, fitted on the readings already reduced by the other terms.
``locate_unbalance(bus)``
    A record.  It changes no number.
``locate_harmonic_source(bus)``
    A record, and the harmonic power injected at that bus on its two injection channels.

Every term is recomputed from the operator's model as it stands, so it follows a line fit or a breaker correction.
No term touches a channel the noise declaration calls exact (a structural zero).  Nothing here ranks, selects or
refuses on the size of any quantity: a reduction is carried out whatever the phasors show, and a location is
refused only when its numerical routine returns no result (a transformer has no two-terminal estimate; the
estimate has no positive resistance; the prediction's state fit does not converge).

The two views are complete tables of fixed transforms of the auxiliary data (``phasor_view``, ``spectra_view``):
no row is left out, nothing is flagged, and no printed quantity depends on the angle reference.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

SOURCE_PHASORS = "phasors"
SOURCE_SPECTRA = "spectra"
SOURCES = (SOURCE_PHASORS, SOURCE_SPECTRA)
PHASES = ("a", "b", "c")
#: The key of the record on a version's metadata.
MODEL_KEY = "disturbance_model"
#: The metadata fields of an execution part that hold the auxiliary data of the snapshot, and the list that
#: holds the same three fields once per repeated scan (aligned with ``parameter_scans.z_scans``).
VOLTAGES_KEY = "three_phase_voltages"
CURRENTS_KEY = "three_phase_branch_currents"
SPECTRA_KEY = "harmonic_measurements"
SCANS_KEY = "auxiliary_scans"
PMU_FIT_METHOD = "pmu_two_terminal_snapshot"

PHASOR_BUS_COLUMNS = ("bus", "va", "vb", "vc", "v0", "v1", "v2", "p2", "p0")
PHASOR_LINE_COLUMNS = ("line", "from", "to", "sa", "sb", "sc", "s0", "s2", "f0", "f1", "f2", "t0", "t1", "t2", "note")


class DisturbanceError(RuntimeError):
    """A request the numerical routines cannot carry out; ``code`` names the routine's reason."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


# ------------------------------------------------------------------ the record on a version


def empty_model() -> dict[str, Any]:
    return {"reductions": [], "hif": [], "unbalance": [], "harmonic_sources": []}


def model_of(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """The disturbance model a version's metadata records, in canonical form (empty when it records none)."""
    raw = (metadata or {}).get(MODEL_KEY)
    out = empty_model()
    if not isinstance(raw, Mapping):
        return out
    out["reductions"] = [source for source in SOURCES if source in (raw.get("reductions") or [])]
    out["hif"] = sorted(({"line": int(item["line"]), "phase": str(item["phase"]).lower()} for item in raw.get("hif") or []),
                        key=lambda item: (item["line"], item["phase"]))
    out["unbalance"] = sorted({int(bus) for bus in raw.get("unbalance") or []})
    out["harmonic_sources"] = sorted({int(bus) for bus in raw.get("harmonic_sources") or []})
    return out


def is_empty(model: Mapping[str, Any]) -> bool:
    return not (model["reductions"] or model["hif"] or model["unbalance"] or model["harmonic_sources"])


def has_reduction(model: Mapping[str, Any], source: str) -> bool:
    return source in model["reductions"]


def has_hif(model: Mapping[str, Any], line: int, phase: str) -> bool:
    return any(item["line"] == int(line) and item["phase"] == str(phase).lower() for item in model["hif"])


def with_reduction(model: Mapping[str, Any], source: str) -> dict[str, Any]:
    out = copy.deepcopy(dict(model))
    out["reductions"] = [name for name in SOURCES if name in set(model["reductions"]) | {source}]
    return out


def with_hif(model: Mapping[str, Any], line: int, phase: str) -> dict[str, Any]:
    out = copy.deepcopy(dict(model))
    out["hif"] = sorted(out["hif"] + [{"line": int(line), "phase": str(phase).lower()}],
                        key=lambda item: (item["line"], item["phase"]))
    return out


def with_unbalance(model: Mapping[str, Any], bus: int) -> dict[str, Any]:
    out = copy.deepcopy(dict(model))
    out["unbalance"] = sorted(set(out["unbalance"]) | {int(bus)})
    return out


def with_harmonic_source(model: Mapping[str, Any], bus: int) -> dict[str, Any]:
    out = copy.deepcopy(dict(model))
    out["harmonic_sources"] = sorted(set(out["harmonic_sources"]) | {int(bus)})
    return out


def model_changes(before: Mapping[str, Any] | None, after: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """What the disturbance model of ``after`` records beyond that of ``before``, one record per entry."""
    old, new = model_of(before), model_of(after)
    changes: list[dict[str, Any]] = []
    for source in new["reductions"]:
        if source not in old["reductions"]:
            changes.append({"object": "reduction", "source": source})
    for item in new["hif"]:
        if item not in old["hif"]:
            changes.append({"object": "hif", "line": item["line"], "phase": item["phase"]})
    for bus in new["unbalance"]:
        if bus not in old["unbalance"]:
            changes.append({"object": "unbalance", "bus": bus})
    for bus in new["harmonic_sources"]:
        if bus not in old["harmonic_sources"]:
            changes.append({"object": "harmonic_source", "bus": bus})
    return changes


# ------------------------------------------------------------------ the auxiliary data of a case


class Auxiliary:
    """The phase phasors and harmonic spectra of one snapshot, and of each repeated scan where the case has them.

    The environment takes them from the execution part before the evidence profile's sanitizer runs (under
    ``scada_only`` it removes them, because no tool of ``v1`` may read them) and hands them to the kernel only
    for the terms and the two views.  The truth of a case is never in these fields.
    """

    def __init__(self, voltages: Any = None, currents: Any = None, spectra: Any = None,
                 scans: Sequence["Auxiliary"] | None = None) -> None:
        self.voltage_rows = list(voltages or [])
        self.current_rows = list(currents or [])
        self.spectra_rows = list(spectra or [])
        self.scans = None if scans is None else list(scans)
        self._voltages: dict[int, list[complex]] | None = None
        self._currents: dict[int, dict[str, Any]] | None = None

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any] | None) -> "Auxiliary":
        metadata = metadata or {}
        scans = metadata.get(SCANS_KEY)
        parsed = None
        if isinstance(scans, Sequence) and not isinstance(scans, (str, bytes)):
            parsed = [cls(item.get(VOLTAGES_KEY), item.get(CURRENTS_KEY), item.get(SPECTRA_KEY))
                      for item in scans if isinstance(item, Mapping)]
        return cls(copy.deepcopy(metadata.get(VOLTAGES_KEY)), copy.deepcopy(metadata.get(CURRENTS_KEY)),
                   copy.deepcopy(metadata.get(SPECTRA_KEY)), parsed)

    @property
    def has_phasors(self) -> bool:
        return bool(self.voltage_rows) and bool(self.current_rows)

    @property
    def has_spectra(self) -> bool:
        return bool(self.spectra_rows)

    def has(self, source: str) -> bool:
        return self.has_phasors if source == SOURCE_PHASORS else self.has_spectra

    @property
    def voltages(self) -> dict[int, list[complex]]:
        if self._voltages is None:
            from three_phase_nlm.branch_current_analysis import voltage_rows_to_phasors

            self._voltages = voltage_rows_to_phasors(self.voltage_rows)
        return self._voltages

    @property
    def currents(self) -> dict[int, dict[str, Any]]:
        if self._currents is None:
            from three_phase_nlm.branch_current_analysis import branch_current_rows_to_phasors

            self._currents = branch_current_rows_to_phasors(self.current_rows)
        return self._currents


# ------------------------------------------------------------------ the operator's model as it stands


class Layout:
    """The operator's case of a state and the layout of its measurement vector, in the forms the routines take."""

    def __init__(self, providers: Any, state: Mapping[str, Any]) -> None:
        from psse_env.providers.matpower import _load_python_case, measurement_index_map

        prepared = providers._evidence_state(dict(state))
        self.case_path = providers._case_path(prepared)
        self.ppc = _load_python_case(self.case_path)
        self.bus = np.asarray(self.ppc["bus"], dtype=float)
        self.branch = np.asarray(self.ppc["branch"], dtype=float)
        self.base_mva = float(self.ppc["baseMVA"])
        self.nb, self.nl = int(self.bus.shape[0]), int(self.branch.shape[0])
        self.count = len(prepared.get("measurements") or [])
        self.index = measurement_index_map(self.nb, self.nl)
        noise = providers._noise_options(prepared, self.count)
        self.sigma = np.asarray(providers._declared_scada_sigma(noise, self.nb, self.count), dtype=float)
        self.exact = sorted(int(index) for index in noise.get("exact_measurement_indices") or [])
        self.numbers = [int(round(float(value))) for value in self.bus[:, 0]]
        self.row_of_bus = {number: row for row, number in enumerate(self.numbers)}
        self.residual_threshold = providers.normalized_residual_threshold
        self._internal: Mapping[str, Any] | None = None

    @property
    def internal(self) -> Mapping[str, Any]:
        if self._internal is None:
            from tools.lagrangian_port import _copy_result_to_internal

            self._internal = _copy_result_to_internal(self.ppc)
        return self._internal

    @property
    def slack_row(self) -> int:
        rows = np.flatnonzero(self.bus[:, 1].astype(int) == 3)
        return int(rows[0]) if rows.size else 0

    def in_service(self, row0: int) -> bool:
        return self.branch.shape[1] <= 10 or float(self.branch[row0, 10]) > 0.0

    def ends(self, row0: int) -> tuple[int, int]:
        return int(round(float(self.branch[row0, 0]))), int(round(float(self.branch[row0, 1])))

    def is_transformer(self, row0: int) -> bool:
        return float(self.branch[row0, 8]) != 0.0 or float(self.branch[row0, 9]) != 0.0

    def masked(self, shift: np.ndarray) -> np.ndarray:
        """No term on a channel declared exact."""
        out = np.array(shift, dtype=float)
        for index in self.exact:
            if 0 <= index < out.size:
                out[index] = 0.0
        return out


# ------------------------------------------------------------------ the terms


def phasor_reduction(layout: Layout, auxiliary: Auxiliary) -> np.ndarray:
    """What the phasors show is not positive sequence in each reading (module docstring)."""
    from psse_env.providers.suspicion_gated import phase_voltage_offsets
    from three_phase_nlm.branch_current_analysis import sequence_components

    shift = np.zeros(layout.count)
    shift[layout.index["Vm"]] = phase_voltage_offsets(auxiliary.voltage_rows, layout.bus)
    sequences = {number: sequence_components(*values) for number, values in auxiliary.voltages.items()}
    net = np.zeros(layout.nb, dtype=complex)
    for row0, item in auxiliary.currents.items():
        row0 = int(row0)
        if not 0 <= row0 < layout.nl:
            continue
        model_ends = layout.ends(row0)
        for side, (bus_key, current_key, p_name, q_name) in enumerate(
                (("from_bus", "i_from", "Pf", "Qf"), ("to_bus", "i_to", "Pt", "Qt"))):
            # The voltage of a terminal is the one measured at the bus the phasor row names; the injection it
            # adds to is that of the bus the operator's model connects the terminal to.
            sequence = sequences.get(int(item[bus_key]))
            if sequence is None:
                continue
            v0, _v1, v2 = sequence
            i0, _i1, i2 = sequence_components(*item[current_key])
            power = v2 * np.conj(i2) + v0 * np.conj(i0)
            shift[layout.index[p_name].start + row0] = power.real
            shift[layout.index[q_name].start + row0] = power.imag
            bus_row = layout.row_of_bus.get(model_ends[side])
            if bus_row is not None and layout.in_service(row0):
                net[bus_row] += power
    shift[layout.index["Pinj"]] = net.real
    shift[layout.index["Qinj"]] = net.imag
    return shift


def spectra_by_order(layout: Layout, auxiliary: Auxiliary) -> tuple[list[int], dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Measured harmonic voltages by order in the operator's bus order; which buses have them; their sigma.

    The sigma is per component: a row that declares the RMS of the complex error is divided by ``sqrt(2)``, as
    the harmonic estimation entry does.
    """
    rows = auxiliary.spectra_rows
    orders = sorted({int(row["h"]) for row in rows})
    measured = {order: np.zeros(layout.nb, dtype=complex) for order in orders}
    have = np.zeros(layout.nb, dtype=bool)
    sigma = np.full(layout.nb, 1e-4)
    for row in rows:
        position = layout.row_of_bus.get(int(row["bus"]))
        if position is None:
            continue
        measured[int(row["h"])][position] = complex(float(row["V_real"]), float(row["V_imag"]))
        have[position] = True
        value = float(row.get("sigma", 1e-4))
        if row.get("sigma_semantics", "per_component") == "complex_rms":
            value /= math.sqrt(2.0)
        sigma[position] = value
    return orders, measured, have, sigma


def spectra_reduction(layout: Layout, auxiliary: Auxiliary, z: np.ndarray) -> np.ndarray:
    """What the spectra show is not fundamental in each reading (module docstring)."""
    from Harmonics.ieee14_verification import LegacyAnalogWattVarTransducer, branch_terminal_currents_both

    orders, measured, have, _sigma = spectra_by_order(layout, auxiliary)
    shift = np.zeros(layout.count)
    total = np.zeros(layout.nb)
    for order in orders:
        total += np.abs(measured[order]) ** 2
    vm = np.asarray(z, dtype=float)[layout.index["Vm"]]
    shift[layout.index["Vm"]] = vm - np.sqrt(np.maximum(vm ** 2 - total, 0.0))
    meter = LegacyAnalogWattVarTransducer()
    for order in orders:
        voltages = measured[order]
        i_from, i_to = branch_terminal_currents_both(voltages, layout.branch[:, :13], order, bus=layout.bus)
        for row0 in range(layout.nl):
            from_number, to_number = layout.ends(row0)
            f, t = layout.row_of_bus.get(from_number), layout.row_of_bus.get(to_number)
            if f is None or t is None or not (have[f] and have[t]) or not layout.in_service(row0):
                continue  # a line with an end the spectra do not cover has no harmonic current to compute
            for bus_row, current, p_name, q_name in ((f, i_from[row0], "Pf", "Qf"), (t, i_to[row0], "Pt", "Qt")):
                p, q = meter.measure_PQ_pu({order: voltages[bus_row]}, {order: current})
                shift[layout.index[p_name].start + row0] += p
                shift[layout.index[q_name].start + row0] += q
    return shift


def harmonic_injection(layout: Layout, auxiliary: Auxiliary, bus: int) -> np.ndarray:
    """The harmonic power a source at ``bus`` injects, on that bus's two injection channels."""
    from Harmonics import hse_utils
    from Harmonics.ieee14_verification import LegacyAnalogWattVarTransducer

    shift = np.zeros(layout.count)
    row = layout.row_of_bus.get(int(bus))
    if row is None:
        return shift
    orders, measured, _have, _sigma = spectra_by_order(layout, auxiliary)
    meter = LegacyAnalogWattVarTransducer()
    for order in orders:
        admittance = hse_utils.build_ybus_harmonic(layout.bus, layout.branch, layout.base_mva, order)
        voltages = measured[order]
        injected = (admittance @ voltages)[row]
        p, q = meter.measure_PQ_pu({order: voltages[row]}, {order: injected})
        shift[layout.index["Pinj"].start + row] += p
        shift[layout.index["Qinj"].start + row] += q
    return shift


def hif_fit(layout: Layout, auxiliary: Auxiliary, line: int, phase: str) -> dict[str, Any]:
    """The two-terminal estimate of a fault on the named line and phase with the operator's line table.

    ``{"ok": True, "position", "resistance"}`` or ``{"ok": False, "reason"}``.  The reasons are the routine's own:
    it has no estimate for a transformer or a line without phasors, and an estimate with a position outside the
    line or without a positive resistance is not a shunt fault on that line.
    """
    from three_phase_nlm.branch_current_analysis import line_parameters_from_case, two_terminal_hif_estimate

    row0 = int(line) - 1
    estimate = two_terminal_hif_estimate(auxiliary.voltage_rows, auxiliary.current_rows, branch_row0=row0,
                                         phase=str(phase).upper(), line_parameters=line_parameters_from_case(layout.ppc))
    if estimate is None:
        return {"ok": False, "reason": "no two-terminal estimate on this line"}
    position, resistance = float(estimate["alpha_from_from_bus"]), float(estimate["r_hif_pu"])
    if not (0.0 < position < 1.0) or not (math.isfinite(resistance) and resistance > 0.0):
        return {"ok": False, "reason": "the two-terminal estimate has no position inside the line with a positive resistance"}
    return {"ok": True, "position": position, "resistance": resistance}


def hif_effect(layout: Layout, auxiliary: Auxiliary, line: int, phase: str, reduced: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
    """The located fault's effect on every channel, fitted on the readings ``reduced`` by the other terms."""
    from psse_env.providers.suspicion_gated import balanced_hif_prediction

    fit = hif_fit(layout, auxiliary, line, phase)
    if not fit["ok"]:
        return None, fit
    receipt = {"method": PMU_FIT_METHOD, "success": True, "candidate_branch_row0": int(line) - 1,
               "estimated": {"alpha_from_from_bus": fit["position"], "r_hif_pu": fit["resistance"],
                             "phase": str(phase).upper()},
               "uncertainty": {}}
    internal = layout.internal
    try:
        prediction = balanced_hif_prediction(
            internal["baseMVA"], internal["bus"], internal["branch"], np.asarray(reduced, dtype=float).tolist(),
            layout.sigma.tolist(), layout.exact, receipt, voltage_offsets=None,
            normalized_residual_threshold=float(layout.residual_threshold or 4.0))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, IndexError) as exc:
        return None, {"ok": False, "reason": f"the fault's effect could not be computed ({exc})"}
    return np.asarray(prediction["measurement_effect"], dtype=float), fit


@dataclass
class Terms:
    """The terms of one state: their sum, and what each located fault's fit returned."""

    total: np.ndarray
    hif: list[dict[str, Any]] = field(default_factory=list)

    def standing(self) -> dict[str, Any]:
        """The located faults with their fits, for the observation and for scoring."""
        return {"hif": copy.deepcopy(self.hif)}


def compute_terms(layout: Layout, auxiliary: Auxiliary, model: Mapping[str, Any], z: Sequence[float]) -> Terms:
    """The sum of the terms the disturbance model asks for, on the operator's model as it stands.

    A recorded reduction or source whose data the auxiliary set does not hold adds nothing.  A located fault whose
    fit returns nothing on this model adds nothing and says so (``ok`` false, with the routine's reason).
    """
    readings = np.asarray(z, dtype=float)
    total = np.zeros(layout.count)
    if is_empty(model):
        return Terms(total=total)
    if has_reduction(model, SOURCE_PHASORS) and auxiliary.has_phasors:
        total += layout.masked(phasor_reduction(layout, auxiliary))
    if has_reduction(model, SOURCE_SPECTRA) and auxiliary.has_spectra:
        total += layout.masked(spectra_reduction(layout, auxiliary, readings))
    if auxiliary.has_spectra:
        for bus in model["harmonic_sources"]:
            total += layout.masked(harmonic_injection(layout, auxiliary, bus))
    fits: list[dict[str, Any]] = []
    if model["hif"]:
        reduced = readings - total
        effects = []
        for item in model["hif"]:
            if not auxiliary.has_phasors:
                fits.append({**item, "ok": False, "reason": "no phasors"})
                continue
            effect, fit = hif_effect(layout, auxiliary, item["line"], item["phase"], reduced)
            fits.append({**item, **fit})
            if effect is not None:
                effects.append(layout.masked(effect))
        for effect in effects:
            total += effect
    return Terms(total=total, hif=fits)


def reduced_state(state: Mapping[str, Any], terms: Terms) -> dict[str, Any]:
    """The state the estimator and the meter repair read: every measurement minus the terms."""
    out = dict(state)
    out["measurements"] = (np.asarray(state["measurements"], dtype=float) - terms.total).tolist()
    return out


def reduced_scans(providers: Any, state: Mapping[str, Any], auxiliary: Auxiliary, model: Mapping[str, Any]) -> dict[str, Any]:
    """The state the line fit reads: the snapshot and every repeated scan minus the terms of its own data.

    A located fault that has no fit on the snapshot subtracts nothing there, and so nothing on the scans.
    ``DisturbanceError`` when a term is in effect and the case does not hold the auxiliary data of every scan, or
    when a located fault that has a fit on the snapshot has none on a scan.
    """
    snapshot = compute_terms(Layout(providers, state), auxiliary, model, state["measurements"])
    out = reduced_state(state, snapshot)
    if is_empty(model):
        return out
    metadata = copy.deepcopy(dict(state.get("metadata") or {}))
    scans = metadata.get("parameter_scans")
    rows = scans.get("z_scans") if isinstance(scans, Mapping) else None
    if not rows:
        return out  # no scans: the fit fails for its own reason
    if auxiliary.scans is None or len(auxiliary.scans) != len(rows):
        raise DisturbanceError("auxiliary_scans_missing",
                               "the case holds no phasors and spectra for the repeated scans")
    scan_model = {**model, "hif": [item for item in snapshot.hif if item.get("ok")]}
    reduced = []
    for position, row in enumerate(rows):
        scan_state = {**state, "measurements": [float(value) for value in row]}
        terms = compute_terms(Layout(providers, scan_state), auxiliary.scans[position], scan_model, row)
        missing = [item for item in terms.hif if not item.get("ok")]
        if missing:
            raise DisturbanceError("located_fault_has_no_fit_on_a_scan",
                                   f"line {missing[0]['line']} phase {missing[0]['phase']}, scan {position + 1}")
        reduced.append((np.asarray(row, dtype=float) - terms.total).tolist())
    metadata["parameter_scans"] = {**scans, "z_scans": reduced}
    out["metadata"] = metadata
    return out


# ------------------------------------------------------------------ the views


def phasor_view(layout: Layout, auxiliary: Auxiliary) -> dict[str, Any]:
    """Every bus and every line of the phasor set as fixed transforms (magnitudes and signed sequence power)."""
    from three_phase_nlm.branch_current_analysis import sequence_components

    voltages, currents = auxiliary.voltages, auxiliary.currents
    leaving = {number: [0j, 0j, 0j] for number in voltages}
    for item in currents.values():
        for bus_key, current_key in (("from_bus", "i_from"), ("to_bus", "i_to")):
            number = int(item[bus_key])
            if number in leaving:
                leaving[number] = [a + b for a, b in zip(leaving[number], item[current_key])]
    buses = []
    for number in sorted(voltages):
        values = voltages[number]
        v0, v1, v2 = sequence_components(*values)
        i0, _i1, i2 = sequence_components(*leaving[number])
        buses.append({"bus": int(number), "va": abs(values[0]), "vb": abs(values[1]), "vc": abs(values[2]),
                      "v0": abs(v0), "v1": abs(v1), "v2": abs(v2),
                      "p2": float((v2 * np.conj(i2)).real), "p0": float((v0 * np.conj(i0)).real)})
    lines = []
    for row0 in sorted(currents):
        item = currents[row0]
        sums = [a + b for a, b in zip(item["i_from"], item["i_to"])]
        s0, _s1, s2 = sequence_components(*sums)
        f0, f1, f2 = sequence_components(*item["i_from"])
        t0, t1, t2 = sequence_components(*item["i_to"])
        note = "xfmr" if 0 <= int(row0) < layout.nl and layout.is_transformer(int(row0)) else None
        lines.append({"line": int(row0) + 1, "from": int(item["from_bus"]), "to": int(item["to_bus"]),
                      "sa": abs(sums[0]), "sb": abs(sums[1]), "sc": abs(sums[2]), "s0": abs(s0), "s2": abs(s2),
                      "f0": abs(f0), "f1": abs(f1), "f2": abs(f2), "t0": abs(t0), "t1": abs(t1), "t2": abs(t2),
                      "note": note})
    return {"buses": buses, "lines": lines}


def spectra_view(layout: Layout, auxiliary: Auxiliary) -> dict[str, Any]:
    """Every bus's harmonic voltage magnitudes, their total, and the residual of the one-source fit at that bus.

    The fit is the single-source scan's: for every bus but the reference, the weighted sum of squared residuals
    of the measured harmonic voltages when one source at that bus is fitted through the operator's harmonic
    network.  The whole scan is returned, in bus order.
    """
    from Harmonics import hse_utils

    orders, measured, have, sigma = spectra_by_order(layout, auxiliary)
    rows = [row for row in range(layout.nb) if have[row]]
    by_order = {order: (rows, measured[order][rows], sigma[rows]) for order in orders}
    _best, ranking, _source, _fitted = hse_utils.harmonic_source_hse_single_source_scan(
        layout.bus, layout.branch, layout.base_mva, orders, by_order, slack_bus=layout.slack_row)
    fit = {int(item["bus_1based"]): float(item["score"]) for item in ranking}
    buses = []
    for row in rows:
        number = layout.numbers[row]
        entry: dict[str, Any] = {"bus": number}
        for order in orders:
            entry[f"h{order}"] = float(abs(measured[order][row]))
        entry["total"] = float(math.sqrt(sum(abs(measured[order][row]) ** 2 for order in orders)))
        entry["fit"] = fit.get(number)
        buses.append(entry)
    return {"orders": orders, "buses": buses}


def spectra_columns(orders: Sequence[int]) -> tuple[str, ...]:
    return ("bus", *[f"h{int(order)}" for order in orders], "total", "fit")


__all__ = [
    "Auxiliary", "CURRENTS_KEY", "DisturbanceError", "Layout", "MODEL_KEY", "PHASES", "PHASOR_BUS_COLUMNS",
    "PHASOR_LINE_COLUMNS", "SCANS_KEY", "SOURCES", "SOURCE_PHASORS", "SOURCE_SPECTRA", "SPECTRA_KEY", "Terms",
    "VOLTAGES_KEY", "compute_terms", "empty_model", "harmonic_injection", "has_hif", "has_reduction", "hif_effect",
    "hif_fit", "is_empty", "model_changes", "model_of", "phasor_reduction", "phasor_view", "reduced_scans",
    "reduced_state", "spectra_by_order", "spectra_columns", "spectra_reduction", "spectra_view", "with_harmonic_source",
    "with_hif", "with_reduction", "with_unbalance",
]
