"""Where the negative-sequence current of an unbalanced load returns in the three-phase model, and what a machine would change.

    python -m research.fault_families_20261204.generator_model_check [--labels SAMPLES.jsonl] [--cases 90]

The three-phase IEEE 14 model has a stiff source at bus 1 and four ``Generator`` elements (buses 2, 3, 6, 8) that
inject the same power in every phase.  Such an element answers a negative-sequence voltage with no
negative-sequence current, so in this model the whole negative-sequence current of an unbalanced load returns
through bus 1, across the network.  A synchronous machine is a small negative-sequence reactance and would take
most of it nearby.  This script measures the first statement on solved cases and estimates the second:

1. *As the model is.*  For each unbalanced load (labels of a corpus file, on the healthy network at the label's
   load level): the negative-sequence current injected at every bus (the sum over the line ends there), the share
   of the load's current that returns at bus 1, and the negative-sequence voltage of every bus.
2. *The network is linear in the negative sequence.*  The injected currents and the voltages of the solve must
   satisfy the line equations of the positive-sequence network (no transformer here shifts the phase).  The
   residual is printed; everything below rests on it.
3. *With machines.*  The same load current into the same network, with a negative-sequence reactance at the five
   machine buses in place of the stiff source and of the constant-power generators.  Two settings: 0.2 per unit on
   100 MVA at each, and 0.2 per unit on each machine's own rating.  Printed: how much smaller the
   negative-sequence voltages become, where the largest one sits, and what is left of the signed negative-sequence
   power at the load's bus (the column the unbalanced bus is read from).

It changes nothing: the alternative model is a what-if on the solved currents, not a second simulation.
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
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACKED = REPO_ROOT / "artifacts" / "measurements" / "out_measurements_imbalance_currents_ybus_detectable_162_20260923opf" / "samples.jsonl"
MACHINE_BUSES = (1, 2, 3, 6, 8)
#: Ratings assumed for the second setting, MVA: the slack unit, the unit at bus 2, three condensers.
RATING_MVA = {1: 350.0, 2: 150.0, 3: 50.0, 6: 50.0, 8: 50.0}
X2_PU = 0.2
_A = cmath.exp(2j * math.pi / 3.0)


def negative_sequence(values: Sequence[complex]) -> complex:
    a, b, c = (complex(value) for value in values)
    return (a + _A * _A * b + _A * c) / 3.0


def main(argv: Sequence[str] | None = None) -> int:
    from pypower.api import ext2int
    from pypower.makeYbus import makeYbus
    from psse_env.providers import three_phase_cases
    from psse_env.providers.disturbance_cases import NB, SENSOR_SIGMA, UniformCases, phasors_of_rows, read_labels

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=TRACKED)
    parser.add_argument("--cases", type=int, default=90)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    labels = read_labels(args.labels, "unbalance")
    rng = np.random.default_rng(args.seed)
    labels = [labels[int(position)] for position in rng.permutation(len(labels))[:args.cases]]
    with tempfile.TemporaryDirectory() as folder:
        cases = UniformCases(seed=args.seed, derived_case_dir=folder)
        rows: list[dict[str, Any]] = []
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
                networks[scale] = (network, three_phase_cases.operating_point_of(network.dispatch, network.true_reference, scale),
                                   np.asarray(ybus.todense()))
            network, op_point, ynet = networks[scale]
            try:
                state = three_phase_cases.solve(op_point=op_point, unbalance={"bus": bus, "fractions": shares})
            except RuntimeError:
                continue
            voltage, i_from, i_to = phasors_of_rows(state.voltage_rows, state.current_rows)
            v2 = np.array([negative_sequence(voltage[number]) for number in range(1, NB + 1)])
            v0 = np.array([sum(voltage[number]) / 3.0 for number in range(1, NB + 1)])
            v1 = np.array([(voltage[number][0] + _A * voltage[number][1] + _A * _A * voltage[number][2]) / 3.0 for number in range(1, NB + 1)])
            phase_a = np.array([abs(voltage[number][0]) for number in range(1, NB + 1)]) - np.abs(v1)
            injected = np.zeros(NB, dtype=complex)
            branch = np.asarray(cases.case14["branch"], dtype=float)
            for row0 in range(branch.shape[0]):
                injected[int(branch[row0, 0]) - 1] += negative_sequence(i_from[row0])
                injected[int(branch[row0, 1]) - 1] += negative_sequence(i_to[row0])
            at = bus - 1
            residual = float(np.max(np.abs(ynet @ v2 - injected)) / np.max(np.abs(injected)))
            # what every bus's own elements are to the negative sequence, as solved: current absorbed per volt
            own = np.where(np.abs(v2) > 0, -injected / v2, 0.0)
            own[at] = 0.0                                  # the load's bus: its whole injection is the source
            record: dict[str, Any] = {
                "bus": bus, "scale": scale, "spread": float(max(shares) - min(shares)), "residual": residual,
                "source_share": float(abs(injected[0]) / abs(injected[at])) if bus != 1 else float("nan"),
                "other_share": float(sum(abs(injected[b]) for b in range(1, NB) if b != at) / abs(injected[at])),
                "v2_max": float(np.max(np.abs(v2))), "v2_at_bus": float(abs(v2[at])),
                "v2_top": int(np.argmax(np.abs(v2))) + 1, "v2_rank": int(1 + np.sum(np.abs(v2) > abs(v2[at]))),
                "p2": float((v2[at] * np.conj(injected[at])).real), "i2": float(abs(injected[at])),
                "v0_max": float(np.max(np.abs(v0))), "phase_a_gap": float(np.max(np.abs(phase_a))),
            }
            for name, reactance in (("uniform", {number: X2_PU for number in MACHINE_BUSES}),
                                    ("rated", {number: X2_PU * 100.0 / RATING_MVA[number] for number in MACHINE_BUSES})):
                shunt = own.copy()
                shunt[0] = 0.0                              # the stiff source gives way to the slack machine
                for number, value in reactance.items():
                    shunt[number - 1] += 1.0 / (1j * value)
                source = np.zeros(NB, dtype=complex)
                source[at] = injected[at]
                changed = np.linalg.solve(ynet + np.diag(shunt), source)
                leaving = source - shunt * changed          # what goes out on the lines of each bus
                record[name] = {
                    "v2_max": float(np.max(np.abs(changed))), "v2_at_bus": float(abs(changed[at])),
                    "v2_top": int(np.argmax(np.abs(changed))) + 1, "v2_rank": int(1 + np.sum(np.abs(changed) > abs(changed[at]))),
                    "p2": float((changed[at] * np.conj(leaving[at])).real),
                    "p2_rank": int(1 + np.sum((changed * np.conj(leaving)).real > (changed[at] * np.conj(leaving[at])).real)),
                }
            rows.append(record)

    out = [f"{len(rows)} unbalanced loads solved (labels of {args.labels.parent.name}), buses {dict(sorted(Counter(row['bus'] for row in rows).items()))}", ""]
    out += ["1. as the model is",
            f"   line equations of the positive-sequence network on the solved negative-sequence quantities: "
            f"largest residual {max(row['residual'] for row in rows):.1e} of the largest injection",
            f"   share of the load's negative-sequence current that returns at bus 1: median "
            f"{np.nanmedian([row['source_share'] for row in rows]):.3f}, smallest {np.nanmin([row['source_share'] for row in rows]):.3f}",
            f"   sum of what every other bus's elements take: median {np.median([row['other_share'] for row in rows]):.3f}, "
            f"largest {max(row['other_share'] for row in rows):.3f}",
            f"   largest negative-sequence voltage of a case: median {np.median([row['v2_max'] for row in rows]):.4f} per unit "
            f"({np.median([row['v2_max'] for row in rows]) / SENSOR_SIGMA:.0f} phasor sigmas); it sits at the load's bus in "
            f"{sum(row['v2_rank'] == 1 for row in rows)} of {len(rows)} cases",
            f"   where it sits otherwise: {dict(Counter(row['v2_top'] for row in rows if row['v2_rank'] != 1))}",
            f"   largest zero-sequence voltage of a case: median {np.median([row['v0_max'] for row in rows]):.4f} per unit; largest "
            f"difference between a bus's phase-a magnitude (what its SCADA meter reads) and its positive-sequence magnitude: "
            f"median {np.median([row['phase_a_gap'] for row in rows]):.4f} per unit "
            f"({np.median([row['phase_a_gap'] for row in rows]) / 1e-3:.1f} sigmas of a voltage reading)", ""]
    for name, text in (("uniform", f"X2 = {X2_PU} per unit on 100 MVA at buses {MACHINE_BUSES}"),
                       ("rated", f"X2 = {X2_PU} per unit on each machine's rating {RATING_MVA} MVA")):
        ratio = [row[name]["v2_max"] / row["v2_max"] for row in rows]
        at_bus = [row[name]["v2_at_bus"] / row["v2_at_bus"] for row in rows]
        power = [row[name]["p2"] / row["p2"] for row in rows]
        out += [f"2. with machines, {text}",
                f"   largest negative-sequence voltage against the model's: median factor {np.median(ratio):.3f} "
                f"(quartiles {np.quantile(ratio, 0.25):.3f} to {np.quantile(ratio, 0.75):.3f}); "
                f"median {np.median([row[name]['v2_max'] for row in rows]):.5f} per unit "
                f"({np.median([row[name]['v2_max'] for row in rows]) / SENSOR_SIGMA:.1f} phasor sigmas)",
                f"   at the load's bus: median factor {np.median(at_bus):.3f}; the load's bus has the largest in "
                f"{sum(row[name]['v2_rank'] == 1 for row in rows)} of {len(rows)} cases",
                f"   signed negative-sequence power leaving the load's bus: median factor {np.median(power):.3f}; "
                f"it is the largest of the network in {sum(row[name]['p2_rank'] == 1 for row in rows)} of {len(rows)} cases",
                "   by bus (cases, median factor of the largest voltage, load's bus first by voltage, by power): "
                + "; ".join(f"{bus}: {len(items)}, {np.median([row[name]['v2_max'] / row['v2_max'] for row in items]):.3f}, "
                            f"{sum(row[name]['v2_rank'] == 1 for row in items)}, {sum(row[name]['p2_rank'] == 1 for row in items)}"
                            for bus, items in sorted({bus: [row for row in rows if row["bus"] == bus] for bus in {row["bus"] for row in rows}}.items())),
                ""]
    text = "\n".join(out)
    target = Path(__file__).resolve().parent / "results" / "generator_model_check.txt"
    target.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    (target.with_suffix(".json")).write_text(json.dumps(rows, indent=0) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
