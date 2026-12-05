"""The harmonic tools look a bus up by its number.

``build_ybus_harmonic`` resolved branch endpoints through the bus table while the terminal currents, the trace
generator and the single-source scan still took a bus number as a 1-based row.  The two agree on the stored case14
and on an operator model that only appends buses; they disagree as soon as a rendering drops or merges a number, or
on a system numbered otherwise.  These tests hold the network fixed and change only its numbers or its row order.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from Harmonics import hse_utils
from Harmonics.ieee14_verification import (
    BASE_MVA, BRANCH, BUS, LegacyAnalogWattVarTransducer, branch_terminal_currents, branch_terminal_currents_both,
    scada_line_flow_measurements,
)
from Transmission.generate_hse_traces import build_trace

ORDERS = [5, 7, 11, 13, 17, 19]
NUMBERS = [101 + 7 * position for position in range(14)]


def _renumbered(numbers=NUMBERS):
    """case14 with the bus in row ``i`` carrying ``numbers[i]``; rows and branches in the stored order."""
    bus, branch = BUS.copy(), BRANCH.copy()
    new_of = {int(old): int(new) for old, new in zip(BUS[:, 0], numbers)}
    bus[:, 0] = [new_of[int(old)] for old in BUS[:, 0]]
    branch[:, 0] = [new_of[int(old)] for old in BRANCH[:, 0]]
    branch[:, 1] = [new_of[int(old)] for old in BRANCH[:, 1]]
    return bus, branch, new_of


def _spectra(trace, key="V_complex_noisy"):
    by_order = {}
    for order in ORDERS:
        rows = trace["harmonic_phasors"][str(order)]
        by_order[order] = (list(range(len(rows))), np.array([complex(*row[key]) for row in rows]),
                           np.full(len(rows), float(rows[0]["sigma"])))
    return by_order


def test_bus_table_changes_nothing_on_the_stored_case():
    rng = np.random.default_rng(3)
    voltage = rng.normal(size=14) + 1j * rng.normal(size=14)
    for order in (1, 5, 13):
        legacy_from, legacy_to = branch_terminal_currents_both(voltage, BRANCH, order)
        mapped_from, mapped_to = branch_terminal_currents_both(voltage, BRANCH, order, bus=BUS)
        np.testing.assert_array_equal(legacy_from, mapped_from)
        np.testing.assert_array_equal(legacy_to, mapped_to)
        np.testing.assert_array_equal(branch_terminal_currents(voltage, BRANCH, order),
                                      branch_terminal_currents(voltage, BRANCH, order, bus=BUS))


def test_trace_is_the_same_network_under_other_bus_numbers():
    bus, branch, new_of = _renumbered()
    stored = build_trace(9, 0.05, 11)
    other = build_trace(new_of[9], 0.05, 11, bus=bus, branch=branch)
    np.testing.assert_array_equal(other["z_scada_true"], stored["z_scada_true"])
    np.testing.assert_array_equal(other["z_scada_meas"], stored["z_scada_meas"])
    for order in ORDERS:
        rows, stored_rows = other["harmonic_phasors"][str(order)], stored["harmonic_phasors"][str(order)]
        assert [row["bus_1based"] for row in rows] == NUMBERS
        assert [row["V_complex_noisy"] for row in rows] == [row["V_complex_noisy"] for row in stored_rows]
    assert (other["physical_severity"]["maximum_voltage_thd_bus_1based"]
            == new_of[stored["physical_severity"]["maximum_voltage_thd_bus_1based"]])
    with pytest.raises(ValueError):
        build_trace(9, 0.05, 11, bus=bus, branch=branch)   # 9 is no bus of the renumbered case


def test_trace_follows_the_rows_when_the_bus_table_is_reordered():
    order = [0] + list(range(13, 0, -1))                    # the reference stays first, the rest reversed
    bus = BUS[order].copy()
    stored = build_trace(9, 0.05, 11)
    other = build_trace(9, 0.05, 11, bus=bus, branch=BRANCH)
    stored_z, other_z = np.asarray(stored["z_scada_true"]), np.asarray(other["z_scada_true"])
    for block in range(3):                                   # voltage, active and reactive injection: by bus row
        np.testing.assert_allclose(other_z[14 * block:14 * (block + 1)], stored_z[14 * block:14 * (block + 1)][order],
                                   rtol=0, atol=1e-11)
    np.testing.assert_allclose(other_z[42:], stored_z[42:], rtol=0, atol=1e-11)   # flows: by branch row
    for harmonic in ORDERS:
        rows, stored_rows = other["harmonic_phasors"][str(harmonic)], stored["harmonic_phasors"][str(harmonic)]
        assert [row["bus_1based"] for row in rows] == [int(BUS[position, 0]) for position in order]
        np.testing.assert_allclose([row["V_complex_true"] for row in rows],
                                   [stored_rows[position]["V_complex_true"] for position in order],
                                   rtol=0, atol=1e-12)


def test_flow_measurements_follow_the_rows_when_the_bus_table_is_reordered():
    order = [0] + list(range(13, 0, -1))
    rng = np.random.default_rng(5)
    voltage = {1: rng.normal(size=14) + 1j * rng.normal(size=14), 5: 0.01 * (rng.normal(size=14) + 1j)}
    rows = list(range(BRANCH.shape[0]))
    stored = scada_line_flow_measurements(BUS, BRANCH, [1, 5], voltage, LegacyAnalogWattVarTransducer(), rows,
                                          BASE_MVA, rng=np.random.default_rng(1))
    other = scada_line_flow_measurements(BUS[order], BRANCH, [1, 5], {h: v[order] for h, v in voltage.items()},
                                         LegacyAnalogWattVarTransducer(), rows, BASE_MVA,
                                         rng=np.random.default_rng(1))
    assert len(stored) == len(other) == BRANCH.shape[0]
    for stored_row, other_row in zip(stored, other):
        assert stored_row.keys() == other_row.keys()
        for key, value in stored_row.items():
            if isinstance(value, float):
                assert other_row[key] == pytest.approx(value, abs=1e-12)
            else:
                assert other_row[key] == value


def test_scan_names_the_source_by_its_bus_number():
    bus, branch, new_of = _renumbered()
    trace = build_trace(new_of[9], 0.05, 11, bus=bus, branch=branch)
    spectra = _spectra(trace)
    best, ranking, source, fitted = hse_utils.harmonic_source_hse_single_source_scan(
        bus, branch, BASE_MVA, ORDERS, spectra, slack_bus=0)
    assert best == new_of[9]
    assert ranking[0]["bus_1based"] == new_of[9]
    assert {row["bus_1based"] for row in ranking} == set(NUMBERS) - {new_of[1]}
    stored_best, stored_ranking, stored_source, stored_fitted = hse_utils.harmonic_source_hse_single_source_scan(
        BUS, BRANCH, BASE_MVA, ORDERS, _spectra(build_trace(9, 0.05, 11)), slack_bus=0)
    assert stored_best == 9
    assert [(new_of[row["bus_1based"]], row["score"]) for row in stored_ranking] \
        == [(row["bus_1based"], row["score"]) for row in ranking]
    for order in ORDERS:
        assert source[order] == stored_source[order]
        np.testing.assert_array_equal(fitted[order], stored_fitted[order])

    one, ranking_one, _source, _fitted = hse_utils.harmonic_source_hse_single_source_scan(
        bus, branch, BASE_MVA, ORDERS, spectra, slack_bus=0, candidate_buses_1based=[new_of[4]])
    assert one == new_of[4]
    assert [row["bus_1based"] for row in ranking_one] == [new_of[4]]
    none, ranking_none, _source, _fitted = hse_utils.harmonic_source_hse_single_source_scan(
        bus, branch, BASE_MVA, ORDERS, spectra, slack_bus=0, candidate_buses_1based=[4])
    assert none is None and ranking_none == []            # 4 is no bus of the renumbered case


def test_harmonic_estimation_entry_reads_bus_numbers_from_the_case():
    from mcp_server.matpower_server import _load_python_case, _run_hse_logic
    from psse_env.providers.matpower import _render_matpower_case

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    ppc = _load_python_case(os.path.join(repo_root, "mcp_server", "case14.m"))
    bus = np.asarray(ppc["bus"], dtype=float)
    new_of = {int(old): int(new) for old, new in zip(bus[:, 0], NUMBERS)}
    model = {key: (value.copy() if hasattr(value, "copy") else value) for key, value in ppc.items()}
    model["bus"] = np.asarray(model["bus"], dtype=float)
    model["branch"] = np.asarray(model["branch"], dtype=float)
    model["gen"] = np.asarray(model["gen"], dtype=float)
    model["bus"][:, 0] = [new_of[int(old)] for old in bus[:, 0]]
    for column in (0, 1):
        model["branch"][:, column] = [new_of[int(old)] for old in np.asarray(ppc["branch"], dtype=float)[:, column]]
    model["gen"][:, 0] = [new_of[int(old)] for old in np.asarray(ppc["gen"], dtype=float)[:, 0]]

    trace = build_trace(new_of[9], 0.05, 11, bus=model["bus"], branch=model["branch"])
    measurements = [{"h": int(order), "bus": row["bus_1based"], "V_real": row["V_complex_noisy"][0],
                     "V_imag": row["V_complex_noisy"][1], "sigma": row["sigma"]}
                    for order, rows in trace["harmonic_phasors"].items() for row in rows]
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "renumbered.m")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(_render_matpower_case(model, "renumbered"))
        payload = _run_hse_logic(path, measurements, ORDERS, 0)
        assert payload["success"], payload.get("error")
        assert payload["best_candidate_bus_1based"] == new_of[9]
        assert set(payload["estimated_thd_percent"]) == {str(number) for number in NUMBERS}
        unknown = _run_hse_logic(path, [dict(measurements[0], bus=9)], ORDERS, 0)
        assert not unknown["success"]
        assert "bus 9" in str(unknown.get("error"))
