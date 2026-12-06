"""Where the negative-sequence current of an unbalanced load returns in the three-phase model: forecast and measurement.

    python -m research.fault_families_20261204.generator_model_check [--labels SAMPLES.jsonl] [--cases 120]

The same unbalanced loads (labels of a corpus file, on the healthy network at the label's load level) are solved
in three models:

- ``checked_in``, the model of the first build: a stiff source at bus 1 and four ``Generator`` elements (buses 2,
  3, 6, 8) that inject the same power in every phase, loads of constant power.  Such a unit answers a
  negative-sequence voltage with no negative-sequence current, so the whole negative-sequence current of an
  unbalanced load returns through bus 1, across the network.
- ``machines``: a reactance to the negative sequence at each of the five units (0.2 per unit on the unit's
  rating, ``three_phase_cases.MACHINE_X2_PU``), loads of constant power.  One of the two changes alone.
- ``machines_impedance_loads``, the model the suites are built in: the same units, loads of constant impedance.

Printed for each model, from the solved phasors alone:

1. The share of the load's negative-sequence current that the elements of bus 1, of the four other unit buses and
   of all remaining buses take (the sum over the line ends of a bus is what its own elements inject).
2. The negative-sequence voltage: the largest of a case, where it sits, and against the checked-in model's.
3. The load's bus among the fourteen by the three columns a policy can read it from: the negative-sequence
   voltage, the signed negative-sequence power leaving the bus and the signed zero-sequence power (no sensor
   noise here: what the model itself gives).
4. The zero-sequence voltage, and how far a bus's phase-a magnitude (what its SCADA meter reads) lies from its
   positive-sequence magnitude.

And the forecast the first build made before the machines were built: a what-if on the checked-in solve, the
load's current into the same linear negative-sequence network with a reactance at the unit buses in place of the
stiff source (every other element as the solve left it).  It is printed beside the measurement, for the
reactances it was made with and for the ones built.

The first build's version of this script counted the load's bus behind by negative-sequence power in 15 to 20
of 120 what-if cases.  That count was wrong: it compared the bus's power with the same product computed a
second way, and a difference in the last bit made the bus rank behind itself.  The what-if, counted on one
array as it is here, has the load's bus first in every case, as the solves do.

Nothing here is read by the environment or by a policy.
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACKED = REPO_ROOT / "artifacts" / "measurements" / "out_measurements_imbalance_currents_ybus_detectable_162_20260923opf" / "samples.jsonl"
MACHINE_BUSES = (1, 2, 3, 6, 8)
#: The forecast's two settings (the first build): 0.2 per unit on 100 MVA at each unit, and on these ratings, MVA.
FORECAST_RATING_MVA = {1: 350.0, 2: 150.0, 3: 50.0, 6: 50.0, 8: 50.0}
X2_PU = 0.2
MODELS = ("checked_in", "machines", "machines_impedance_loads")
_A = cmath.exp(2j * math.pi / 3.0)


def sequences(values: Sequence[complex]) -> tuple[complex, complex, complex]:
    """Zero, positive and negative sequence of three phase values."""
    a, b, c = (complex(value) for value in values)
    return (a + b + c) / 3.0, (a + _A * b + _A * _A * c) / 3.0, (a + _A * _A * b + _A * c) / 3.0


def measure(state: Any, bus: int, branch: np.ndarray, buses: int) -> dict[str, Any]:
    """What one solve gives at the buses: sequence voltages, the sequence currents leaving on the lines."""
    from psse_env.providers.disturbance_cases import phasors_of_rows

    voltage, i_from, i_to = phasors_of_rows(state.voltage_rows, state.current_rows)
    v = np.array([sequences(voltage[number]) for number in range(1, buses + 1)])
    leaving = np.zeros((buses, 3), dtype=complex)
    for row0 in range(branch.shape[0]):
        leaving[int(branch[row0, 0]) - 1] += np.array(sequences(i_from[row0]))
        leaving[int(branch[row0, 1]) - 1] += np.array(sequences(i_to[row0]))
    at = bus - 1
    p2, p0 = (v[:, 2] * np.conj(leaving[:, 2])).real, (v[:, 0] * np.conj(leaving[:, 0])).real
    own = float(abs(leaving[at, 2]))
    others = [number for number in range(1, buses + 1) if number != bus]
    return {
        "v": v, "leaving": leaving,
        "record": {
            "i2": own, "p2": float(p2[at]), "p0": float(p0[at]),
            "taken_at_bus_1": float(abs(leaving[0, 2]) / own) if bus != 1 else float("nan"),
            "taken_at_other_units": float(sum(abs(leaving[number - 1, 2]) for number in MACHINE_BUSES[1:] if number != bus) / own),
            "taken_elsewhere": float(sum(abs(leaving[number - 1, 2]) for number in others if number not in MACHINE_BUSES) / own),
            "v2_max": float(np.max(np.abs(v[:, 2]))), "v2_at_bus": float(abs(v[at, 2])), "v2_top": int(np.argmax(np.abs(v[:, 2]))) + 1,
            "v2_rank": int(1 + np.sum(np.abs(v[:, 2]) > abs(v[at, 2]))),
            "p2_rank": int(1 + np.sum(p2 > p2[at])), "p0_rank": int(1 + np.sum(p0 > p0[at])),
            "v0_max": float(np.max(np.abs(v[:, 0]))), "v0_at_bus": float(abs(v[at, 0])),
            "phase_a_gap": float(np.max(np.abs(np.array([abs(voltage[number][0]) for number in range(1, buses + 1)]) - np.abs(v[:, 1])))),
        },
    }


def forecast(v2: np.ndarray, injected: np.ndarray, ynet: np.ndarray, at: int, reactance: Mapping[int, float]) -> dict[str, Any]:
    """The what-if of the first build: the solved load current into the network with reactances at the unit buses."""
    own = np.where(np.abs(v2) > 0, -injected / v2, 0.0)      # what every bus's own elements are, as solved
    own[at] = 0.0                                              # the load's bus: its whole injection is the source
    own[0] = 0.0                                               # the stiff source gives way to the slack machine
    for number, value in reactance.items():
        own[number - 1] += 1.0 / (1j * value)
    source = np.zeros(len(v2), dtype=complex)
    source[at] = injected[at]
    changed = np.linalg.solve(ynet + np.diag(own), source)
    leaving = source - own * changed
    power = (changed * np.conj(leaving)).real
    return {"v2_max": float(np.max(np.abs(changed))), "v2_at_bus": float(abs(changed[at])),
            "v2_rank": int(1 + np.sum(np.abs(changed) > abs(changed[at]))), "p2": float(power[at]),
            "p2_rank": int(1 + np.sum(power > power[at]))}


def main(argv: Sequence[str] | None = None) -> int:
    from pypower.api import ext2int
    from pypower.makeYbus import makeYbus
    from psse_env.providers import three_phase_cases
    from psse_env.providers.disturbance_cases import NB, SENSOR_SIGMA, UniformCases, read_labels

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=TRACKED)
    parser.add_argument("--cases", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    built = dict(three_phase_cases.MACHINE_X2_PU)
    settings = {"0.2 per unit on 100 MVA at every unit": {number: X2_PU for number in MACHINE_BUSES},
                f"0.2 per unit on the ratings {FORECAST_RATING_MVA} MVA": {number: X2_PU * 100.0 / FORECAST_RATING_MVA[number] for number in MACHINE_BUSES},
                "the reactances built": built}
    labels = read_labels(args.labels, "unbalance")
    rng = np.random.default_rng(args.seed)
    labels = [labels[int(position)] for position in rng.permutation(len(labels))[:args.cases]]
    rows: list[dict[str, Any]] = []
    refused: Counter = Counter()
    with tempfile.TemporaryDirectory() as folder:
        cases = UniformCases(seed=args.seed, derived_case_dir=folder)
        branch = np.asarray(cases.case14["branch"], dtype=float)
        networks: dict[float, Any] = {}
        for item in labels:
            label = item["label"]
            bus = int(label["unbalance_bus"])
            shares = tuple(float(label["load_split"]["fractions"][phase]) for phase in ("a", "b", "c"))
            scale = round(float(label.get("load_scale") or (label.get("op_point") or {}).get("load_scale") or 1.0), 3)
            if scale not in networks:
                network, _telemetry = cases.network(scale, [])
                internal = ext2int({key: (np.array(value, dtype=float) if key in {"bus", "branch", "gen"} else value)
                                    for key, value in network.true_reference.items() if key in {"bus", "branch", "gen", "baseMVA", "version"}})
                internal["bus"][:, [4, 5]] = 0.0          # lines and transformers only: no bus shunt
                ybus, _yf, _yt = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
                networks[scale] = (three_phase_cases.operating_point_of(network.dispatch, network.true_reference, scale),
                                   cases._load_levels(network), np.asarray(ybus.todense()))
            op_point, levels, ynet = networks[scale]
            options = {"checked_in": {}, "machines": {"machines": built},
                       "machines_impedance_loads": {"machines": built, "load_voltages": levels}}
            record: dict[str, Any] = {"bus": bus, "scale": scale, "spread": float(max(shares) - min(shares))}
            try:
                solved = {name: measure(three_phase_cases.solve(op_point=op_point, unbalance={"bus": bus, "fractions": shares}, **options[name]),
                                        bus, branch, NB) for name in MODELS}
            except RuntimeError as error:
                refused[str(error)[:60]] += 1
                continue
            for name in MODELS:
                record[name] = solved[name]["record"]
            first = solved["checked_in"]
            v2, injected = first["v"][:, 2], first["leaving"][:, 2]
            # the forecast rests on the network being linear in the negative sequence: the residual of the line equations
            record["residual"] = float(np.max(np.abs(ynet @ v2 - injected)) / np.max(np.abs(injected)))
            record["forecast"] = {name: forecast(v2, injected, ynet, bus - 1, reactance) for name, reactance in settings.items()}
            rows.append(record)

    count = len(rows)
    out = [f"{count} unbalanced loads solved in each of the three models (labels of {args.labels.parent.name}), buses "
           f"{dict(sorted(Counter(row['bus'] for row in rows).items()))}" + (f"; refused: {dict(refused)}" if refused else ""),
           f"reactance of each unit to the negative sequence, per unit of 100 MVA: { {bus: round(value, 4) for bus, value in built.items()} }", ""]

    def median(name: str, key: str) -> float:
        return float(np.nanmedian([row[name][key] for row in rows]))

    for name in MODELS:
        ratio = [row[name]["v2_max"] / row["checked_in"]["v2_max"] for row in rows]
        at_bus = [row[name]["v2_at_bus"] / row["checked_in"]["v2_at_bus"] for row in rows]
        out += [f"model {name}",
                f"   the load's negative-sequence current, taken by the elements of bus 1: median share {median(name, 'taken_at_bus_1'):.3f}; "
                f"of the unit buses 2, 3, 6 and 8 together: {median(name, 'taken_at_other_units'):.3f}; of all other buses: "
                f"{median(name, 'taken_elsewhere'):.3f} (sums of magnitudes: they need not add to one)",
                f"   largest negative-sequence voltage of a case: median {median(name, 'v2_max'):.5f} per unit "
                f"({median(name, 'v2_max') / SENSOR_SIGMA:.1f} phasor sigmas); against the checked-in model's: median factor "
                f"{np.median(ratio):.3f} (quartiles {np.quantile(ratio, 0.25):.3f} to {np.quantile(ratio, 0.75):.3f}); at the load's bus: "
                f"median factor {np.median(at_bus):.3f}",
                f"   the load's bus is first of the fourteen by negative-sequence voltage in {sum(row[name]['v2_rank'] == 1 for row in rows)} of "
                f"{count} cases, by signed negative-sequence power in {sum(row[name]['p2_rank'] == 1 for row in rows)}, by signed "
                f"zero-sequence power in {sum(row[name]['p0_rank'] == 1 for row in rows)}",
                f"   where the largest negative-sequence voltage sits otherwise: "
                f"{dict(sorted(Counter(row[name]['v2_top'] for row in rows if row[name]['v2_rank'] != 1).items()))}",
                f"   signed negative-sequence power leaving the load's bus: median {median(name, 'p2'):.3e} per unit; zero-sequence: "
                f"{median(name, 'p0'):.3e}",
                f"   largest zero-sequence voltage of a case: median {median(name, 'v0_max'):.4f} per unit; largest difference between a "
                f"bus's phase-a magnitude and its positive-sequence magnitude: median {median(name, 'phase_a_gap'):.4f} per unit "
                f"({median(name, 'phase_a_gap') / 1e-3:.1f} sigmas of a voltage reading)",
                "   by bus (cases; median factor of the largest voltage; load's bus first by voltage, by negative-sequence power, by "
                "zero-sequence power): "
                + "; ".join(f"{bus}: {len(items)}; {np.median([row[name]['v2_max'] / row['checked_in']['v2_max'] for row in items]):.3f}; "
                            f"{sum(row[name]['v2_rank'] == 1 for row in items)}, {sum(row[name]['p2_rank'] == 1 for row in items)}, "
                            f"{sum(row[name]['p0_rank'] == 1 for row in items)}"
                            for bus, items in sorted({bus: [row for row in rows if row["bus"] == bus] for bus in {row["bus"] for row in rows}}.items())),
                ""]
    out += ["the forecast of the first build (a what-if on the checked-in solve; the measurement is the model `machines`, which changes "
            "the units alone, and `machines_impedance_loads`, which is built)",
            f"   line equations of the positive-sequence network on the solved negative-sequence quantities: largest residual "
            f"{max(row['residual'] for row in rows):.1e} of the largest injection"]
    for name in settings:
        ratio = [row["forecast"][name]["v2_max"] / row["checked_in"]["v2_max"] for row in rows]
        out.append(f"   with {name}: largest negative-sequence voltage at a median factor of {np.median(ratio):.3f} "
                   f"(quartiles {np.quantile(ratio, 0.25):.3f} to {np.quantile(ratio, 0.75):.3f}); the load's bus first by voltage in "
                   f"{sum(row['forecast'][name]['v2_rank'] == 1 for row in rows)} of {count} cases, by signed negative-sequence power in "
                   f"{sum(row['forecast'][name]['p2_rank'] == 1 for row in rows)}")
    behind = [row for row in rows if row["forecast"]["the reactances built"]["p2_rank"] != 1]
    out += [f"   of the {len(behind)} cases the forecast with the built reactances puts behind by power, the solve of `machines` has "
            f"the load's bus first in {sum(row['machines']['p2_rank'] == 1 for row in behind)} and of `machines_impedance_loads` in "
            f"{sum(row['machines_impedance_loads']['p2_rank'] == 1 for row in behind)}", ""]
    text = "\n".join(out)
    target = Path(__file__).resolve().parent / "results" / "generator_model_check.txt"
    target.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    # one load per line
    (target.with_suffix(".json")).write_text("[\n" + ",\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n]\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
