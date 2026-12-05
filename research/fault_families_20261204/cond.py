"""Study helpers (truth-side, offline): the corrections a located physical disturbance would apply to the SCADA vector.

Nothing here is part of the environment.  Each function reads what a case's execution part carries (SCADA vector,
operator's case, phase phasors, harmonic voltages) and returns the vector to subtract from the measurements before the
unchanged state estimator runs.  The numerical routines are the repository's own:

* HIF: ``two_terminal_hif_estimate`` on a named line and phase, then ``balanced_hif_prediction`` (split-line shunt
  ``G = 1 / (3 r)``) with the phase-a voltage offsets, exactly as ``MatpowerDeploymentProviders`` calls them under
  the suspicion-gated profiles.
* Unbalance: the part of each reading that is not positive-sequence, from the phasors: ``|V_a| - |V_1|`` on voltage
  channels and ``V_2 I_2* + V_0 I_0*`` on power channels (flows at each terminal, injections by Kirchhoff's law).
* Harmonic source: true-RMS minus fundamental on voltage channels and the harmonic part of the legacy watt/var
  transducer on power channels, from harmonic voltages that are either the measured ones or the single-source fit at
  a named bus (``harmonic_source_hse_single_source_scan`` restricted to that bus).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from Harmonics import hse_utils
from Harmonics.ieee14_verification import LegacyAnalogWattVarTransducer, branch_terminal_currents_both
from psse_env.providers.matpower import _load_python_case, measurement_index_map
from psse_env.providers.suspicion_gated import balanced_hif_prediction, phase_voltage_offsets
from three_phase_nlm.branch_current_analysis import (
    PHASES,
    branch_current_rows_to_phasors,
    sequence_components,
    two_terminal_hif_estimate,
    voltage_rows_to_phasors,
)
from tools.lagrangian_port import _copy_result_to_internal

PMU_FIT_METHOD = "pmu_two_terminal_snapshot"


class Case:
    """What one root's execution part holds, in the forms the routines take."""

    def __init__(self, providers: Any, state: Mapping[str, Any]) -> None:
        self.state = dict(state)
        self.metadata = dict(state.get("metadata") or {})
        self.z = np.asarray(state["measurements"], dtype=float)
        self.case_path = providers._case_path(self.state)
        self.ppc = _load_python_case(self.case_path)
        self.bus = np.asarray(self.ppc["bus"], dtype=float)
        self.branch = np.asarray(self.ppc["branch"], dtype=float)
        self.base_mva = float(self.ppc["baseMVA"])
        self.nb, self.nl = int(self.bus.shape[0]), int(self.branch.shape[0])
        self.index = measurement_index_map(self.nb, self.nl)
        self.noise = providers._noise_options(self.state, len(self.z))
        self.sigma = np.asarray(providers._declared_scada_sigma(self.noise, self.nb, len(self.z)), dtype=float)
        self.exact = list(self.noise.get("exact_measurement_indices") or [])
        self.voltage_rows = self.metadata.get("three_phase_voltages") or []
        self.current_rows = self.metadata.get("three_phase_branch_currents") or []
        self.voltages = voltage_rows_to_phasors(self.voltage_rows)
        self.currents = branch_current_rows_to_phasors(self.current_rows)
        self.bus_numbers = [int(value) for value in self.bus[:, 0]]
        self.row_of_bus = {number: row for row, number in enumerate(self.bus_numbers)}
        self._internal = None
        #: The line table the two-terminal estimate reads; ``None`` is the routine's IEEE 14 table.  A study that
        #: gives the operator a stale line passes ``line_parameters_from_case`` of that model.
        self.line_parameters = None

    @property
    def internal(self) -> Mapping[str, Any]:
        if self._internal is None:
            self._internal = _copy_result_to_internal(self.ppc)
        return self._internal

    # ------------------------------------------------------------------ HIF

    def hif_fit(self, row0: int, phase: str) -> dict[str, Any]:
        """Two-terminal estimate on a named line and phase: position, resistance, or why there is none."""
        estimate = two_terminal_hif_estimate(self.voltage_rows, self.current_rows, branch_row0=int(row0), phase=str(phase),
                                             line_parameters=self.line_parameters)
        if estimate is None:
            return {"ok": False, "reason": "no_estimate"}
        alpha, resistance = float(estimate["alpha_from_from_bus"]), float(estimate["r_hif_pu"])
        out = {"alpha": alpha, "r_hif_pu": resistance, "consistency_ratio": float(estimate.get("consistency_ratio", math.nan))}
        if not (0.0 < alpha < 1.0) or not (math.isfinite(resistance) and resistance > 0.0):
            return {"ok": False, "reason": "outside_line_or_nonpositive_resistance", **out}
        return {"ok": True, **out}

    def hif_effect(self, row0: int, phase: str, *, z: np.ndarray | None = None,
                   voltage_offsets: bool = True) -> tuple[np.ndarray | None, dict[str, Any]]:
        """The fitted fault's effect on every SCADA channel (prediction minus the unfaulted model), or ``None``."""
        fit = self.hif_fit(row0, phase)
        if not fit["ok"]:
            return None, fit
        receipt = {"method": PMU_FIT_METHOD, "success": True, "candidate_branch_row0": int(row0),
                   "estimated": {"alpha_from_from_bus": fit["alpha"], "r_hif_pu": fit["r_hif_pu"], "phase": str(phase)},
                   "uncertainty": {}}
        offsets = phase_voltage_offsets(self.voltage_rows, self.bus) if voltage_offsets else None
        internal = self.internal
        try:
            prediction = balanced_hif_prediction(
                internal["baseMVA"], internal["bus"], internal["branch"], (self.z if z is None else z).tolist(),
                self.sigma.tolist(), self.exact, receipt, voltage_offsets=offsets, normalized_residual_threshold=4.0)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return None, {**fit, "ok": False, "reason": f"prediction_failed: {exc}"}
        return np.asarray(prediction["measurement_effect"], dtype=float), {
            **fit, "set_aside": list(prediction["state_fit_set_aside_indices"])}

    # ------------------------------------------------------------ unbalance

    def sequence_voltages(self) -> dict[int, tuple[complex, complex, complex]]:
        return {number: sequence_components(*values) for number, values in self.voltages.items()}

    def phase_a_offsets(self) -> np.ndarray:
        """``|V_a| - |V_1|`` on the voltage channels, zero elsewhere."""
        shift = np.zeros(len(self.z))
        shift[self.index["Vm"]] = phase_voltage_offsets(self.voltage_rows, self.bus)
        return shift

    def non_positive_sequence_power(self) -> np.ndarray:
        """``V_2 I_2* + V_0 I_0*`` on every power channel (three-phase total minus positive-sequence power)."""
        shift = np.zeros(len(self.z))
        sequences = self.sequence_voltages()
        net = {number: 0.0 + 0.0j for number in self.bus_numbers}
        for row0, item in self.currents.items():
            if not 0 <= int(row0) < self.nl:
                continue
            for side, key, p_name, q_name in (("from_bus", "i_from", "Pf", "Qf"), ("to_bus", "i_to", "Pt", "Qt")):
                number = int(item[side])
                if number not in sequences:
                    continue
                v0, _v1, v2 = sequences[number]
                i0, _i1, i2 = sequence_components(*item[key])
                power = v2 * np.conj(i2) + v0 * np.conj(i0)
                shift[self.index[p_name].start + int(row0)] = power.real
                shift[self.index[q_name].start + int(row0)] = power.imag
                net[number] = net.get(number, 0.0) + power
        for number, power in net.items():
            row = self.row_of_bus.get(number)
            if row is None:
                continue
            shift[self.index["Pinj"].start + row] = power.real
            shift[self.index["Qinj"].start + row] = power.imag
        return shift

    def phase_power_check(self) -> dict[str, float]:
        """Largest gap between a SCADA flow reading and the three-phase power of the terminal phasors (a convention check)."""
        worst_p = worst_q = 0.0
        for row0, item in self.currents.items():
            if not 0 <= int(row0) < self.nl:
                continue
            for side, key, p_name, q_name in (("from_bus", "i_from", "Pf", "Qf"), ("to_bus", "i_to", "Pt", "Qt")):
                values = self.voltages.get(int(item[side]))
                if values is None:
                    continue
                power = sum(v * np.conj(i) for v, i in zip(values, item[key])) / 3.0
                worst_p = max(worst_p, abs(power.real - self.z[self.index[p_name].start + int(row0)]))
                worst_q = max(worst_q, abs(power.imag - self.z[self.index[q_name].start + int(row0)]))
        return {"max_abs_p_gap": worst_p, "max_abs_q_gap": worst_q}

    def bus_phase_powers(self) -> dict[int, list[complex]]:
        """Per bus, the power each phase delivers to the bus's own elements: ``V_ph * conj(-sum of line currents)``."""
        leaving = {number: [0j, 0j, 0j] for number in self.bus_numbers}
        for row0, item in self.currents.items():
            for side, key in (("from_bus", "i_from"), ("to_bus", "i_to")):
                number = int(item[side])
                if number in leaving:
                    leaving[number] = [a + b for a, b in zip(leaving[number], item[key])]
        return {number: [v * np.conj(-i) for v, i in zip(self.voltages[number], leaving[number])]
                for number in self.bus_numbers if number in self.voltages}

    def bus_sequence_current_leaving(self) -> dict[int, tuple[float, float, float]]:
        """Per bus, the zero-, positive- and negative-sequence magnitude of the sum of the line currents leaving it."""
        leaving = {number: [0j, 0j, 0j] for number in self.bus_numbers}
        for row0, item in self.currents.items():
            for side, key in (("from_bus", "i_from"), ("to_bus", "i_to")):
                number = int(item[side])
                if number in leaving:
                    leaving[number] = [a + b for a, b in zip(leaving[number], item[key])]
        return {number: tuple(abs(value) for value in sequence_components(*values)) for number, values in leaving.items()}

    # ------------------------------------------------------------- harmonic

    def spectra(self) -> tuple[list[int], dict[int, np.ndarray]]:
        """Measured harmonic voltages by order, in the operator's bus order."""
        rows = self.metadata.get("harmonic_measurements") or []
        orders = sorted({int(row["h"]) for row in rows})
        measured = {order: np.zeros(self.nb, dtype=complex) for order in orders}
        for row in rows:
            position = self.row_of_bus.get(int(row["bus"]))
            if position is not None:
                measured[int(row["h"])][position] = complex(float(row["V_real"]), float(row["V_imag"]))
        return orders, measured

    def slack_row(self) -> int:
        rows = np.flatnonzero(self.bus[:, 1].astype(int) == 3)
        return int(rows[0]) if rows.size else 0

    def harmonic_scan(self) -> list[dict[str, float]]:
        """The single-source scan over every bus but the reference: ``[{bus_1based, score}]``, best first."""
        orders, measured = self.spectra()
        sigma = float((self.metadata.get("harmonic_measurements") or [{"sigma": 1e-4}])[0].get("sigma", 1e-4))
        by_order = {order: (list(range(self.nb)), measured[order], np.full(self.nb, sigma)) for order in orders}
        _best, ranking, _source, _fitted = hse_utils.harmonic_source_hse_single_source_scan(
            self.bus, self.branch, self.base_mva, orders, by_order, slack_bus=self.slack_row())
        return ranking

    def harmonic_fit(self, bus_1based: int) -> dict[int, np.ndarray]:
        """Harmonic voltages of the single-source fit with the source at the named bus."""
        orders, measured = self.spectra()
        sigma = float((self.metadata.get("harmonic_measurements") or [{"sigma": 1e-4}])[0].get("sigma", 1e-4))
        by_order = {order: (list(range(self.nb)), measured[order], np.full(self.nb, sigma)) for order in orders}
        _best, _ranking, _source, fitted = hse_utils.harmonic_source_hse_single_source_scan(
            self.bus, self.branch, self.base_mva, orders, by_order, slack_bus=self.slack_row(),
            candidate_buses_1based=[int(bus_1based)])
        return {order: np.asarray(fitted[order], dtype=complex) for order in orders if order in fitted}

    def harmonic_shift(self, voltages_by_order: Mapping[int, np.ndarray], *, source_bus_1based: int | None = None,
                       flows: bool = True) -> np.ndarray:
        """What harmonic voltages add to each SCADA reading under the generator's transducer model.

        Voltage channels: true-RMS minus fundamental, with the fundamental taken as
        ``sqrt(reading^2 - sum |V_h|^2)``.  Flow channels: the transducer's reading of the harmonic branch currents
        the operator's harmonic line model gives.  Injection channels: the same for the current injected at the
        named source bus (the generator model injects harmonic current at the source only).
        """
        shift = np.zeros(len(self.z))
        orders = sorted(int(order) for order in voltages_by_order)
        total = np.zeros(self.nb)
        for order in orders:
            total += np.abs(voltages_by_order[order]) ** 2
        vm = self.z[self.index["Vm"]]
        shift[self.index["Vm"]] = vm - np.sqrt(np.maximum(vm ** 2 - total, 0.0))
        if not flows:
            return shift
        meter = LegacyAnalogWattVarTransducer()
        for order in orders:
            voltages = voltages_by_order[order]
            i_from, i_to = branch_terminal_currents_both(voltages, self.branch[:, :13], order, bus=self.bus)
            for row0 in range(self.nl):
                f = self.row_of_bus[int(self.branch[row0, 0])]
                t = self.row_of_bus[int(self.branch[row0, 1])]
                for bus_row, current, p_name, q_name in ((f, i_from[row0], "Pf", "Qf"), (t, i_to[row0], "Pt", "Qt")):
                    p, q = meter.measure_PQ_pu({order: voltages[bus_row]}, {order: current})
                    shift[self.index[p_name].start + row0] += p
                    shift[self.index[q_name].start + row0] += q
            if source_bus_1based is not None:
                admittance = hse_utils.build_ybus_harmonic(self.bus, self.branch, self.base_mva, order)
                row = self.row_of_bus[int(source_bus_1based)]
                injected = (admittance @ voltages)[row]
                p, q = meter.measure_PQ_pu({order: voltages[row]}, {order: injected})
                shift[self.index["Pinj"].start + row] += p
                shift[self.index["Qinj"].start + row] += q
        return shift


def passes(estimate: Mapping[str, Any]) -> bool:
    """Both tests of an estimate are below their thresholds (``scoring.estimator_passes``)."""
    if not estimate.get("converged"):
        return False
    ok = float(estimate["chi_square"]) < float(estimate["chi_square_threshold"])
    if estimate.get("residual_threshold") is not None:
        ok = ok and float(estimate["max_residual"]) < float(estimate["residual_threshold"])
    return bool(ok)


def brief(estimate: Mapping[str, Any]) -> dict[str, Any]:
    if not estimate.get("converged"):
        return {"converged": False, "passes": False}
    worst = max((row for row in estimate["meters"] if row.get("residual") is not None),
                key=lambda row: abs(float(row["residual"])), default=None)
    return {"converged": True, "passes": passes(estimate), "chi_square": round(float(estimate["chi_square"]), 2),
            "threshold": round(float(estimate["chi_square_threshold"]), 2), "max_residual": round(float(estimate["max_residual"]), 3),
            "worst_meter": None if worst is None else [int(worst["index"]), str(worst["channel"]), int(worst["at"])]}


__all__ = ["Case", "PHASES", "brief", "passes"]
