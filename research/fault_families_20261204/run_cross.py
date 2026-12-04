"""Truth-side study, second part: a balanced error beside an unbalanced load or a harmonic source, and the two
ways of handling the sequence correction of the readings.

    python run_cross.py REPO STUDY_DIR OUT.jsonl SHARD N_SHARDS MODE

MODE
  meter      a gross error on one power meter of every unbalance and harmonic study root (10 to 30 sigma, as the
             generator draws it beside an HIF); the family's reduction of the readings and the meter repair in both
             orders.  The repaired reading is compared with the reading before the error (tolerance 3*sqrt(2)*sigma).
  stale      every harmonic study root with one stale R or X in the operator's model: does the single-source scan
             still rank the source first, and is the line the visible remainder once the readings are reduced?
  separate   the sequence correction as a step of its own: an HIF located by its shunt alone on top of it (HIF
             roots, the true object), and every line and phase named as an HIF on the unbalance roots.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys

import numpy as np

repo, study, out_path, shard, shards, mode = sys.argv[1:7]
sys.path.insert(0, repo)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import cond  # noqa: E402
from psse_env.minimal.env import MinimalDiagnosisEnv  # noqa: E402
from psse_env.minimal.kernel import NumericalKernel  # noqa: E402
from psse_env.providers.matpower import _load_python_case  # noqa: E402
from psse_env.providers.scenario_generator import _render_matpower_case  # noqa: E402

kernel = NumericalKernel(derived_case_dir=f"{study}/derived")
derived = f"{study}/derived_pairs"
os.makedirs(derived, exist_ok=True)
roots = json.load(open(f"{study}/study_physical/suite.json", encoding="utf-8"))


def mine(rows):
    return [row for position, row in enumerate(rows) if position % int(shards) == int(shard)]


def estimate(state, z=None):
    current = dict(state)
    if z is not None:
        current["measurements"] = [float(value) for value in z]
    return kernel.estimate(current)


def masked(case, shift):
    out = np.array(shift, dtype=float)
    for index in case.exact:
        out[int(index)] = 0.0
    return out


def meter_rank(est, index):
    rows = sorted((row for row in est.get("meters") or [] if row.get("residual") is not None),
                  key=lambda row: -abs(float(row["residual"])))
    return next((rank for rank, row in enumerate(rows, start=1) if int(row["index"]) == int(index)), None)


def rng_of(text):
    return np.random.default_rng(int(hashlib.sha256(str(text).encode()).hexdigest()[:12], 16))


def reduction(case, family):
    if family == "three_phase_unbalance":
        return masked(case, case.phase_a_offsets() + case.non_positive_sequence_power())
    _orders, measured = case.spectra()
    return masked(case, case.harmonic_shift(measured, flows=True))


def run_meter(handle):
    for root in mine([r for r in roots if r["grouping"]["scenario_family"] in ("three_phase_unbalance", "harmonic")]):
        family = root["grouping"]["scenario_family"]
        ex = root["execution"]
        base = cond.Case(kernel.providers, {"case": ex["case"], "measurements": ex["measurements"], "metadata": ex["metadata"]})
        rng = rng_of("meter:" + ex["scenario_id"])
        channels = [i for i in range(base.nb, len(base.z)) if i not in set(int(v) for v in base.exact)]
        index = int(rng.choice(channels))
        size = float(rng.uniform(10.0, 30.0)) * (1.0 if rng.integers(2) else -1.0)
        bad = base.z.copy()
        bad[index] += size * base.sigma[index]
        tolerance = 3.0 * math.sqrt(2.0) * float(base.sigma[index])
        rooted = copy.deepcopy(root)
        rooted["execution"]["measurements"] = bad.tolist()
        case = cond.Case(kernel.providers, {"case": ex["case"], "measurements": bad.tolist(), "metadata": ex["metadata"]})
        shift = reduction(case, family)
        raw = estimate({"case": ex["case"], "measurements": bad.tolist(), "metadata": ex["metadata"]})
        record = {"kind": "meter", "family": family, "id": ex["scenario_id"], "index": index, "size_sigma": size,
                  "reduction_at_meter_sigma": abs(float(shift[index])) / float(base.sigma[index]),
                  "raw": cond.brief(raw), "rank_raw": meter_rank(raw, index)}
        # order 1: reduce the readings, then repair the meter
        first = copy.deepcopy(rooted)
        first["execution"]["measurements"] = (bad - shift).tolist()
        env1 = MinimalDiagnosisEnv(kernel)
        env1.reset(first)
        before = env1.estimate()
        record["reduced"] = cond.brief(before)
        record["rank_reduced"] = meter_rank(before, index)
        _obs, result = env1.step({"tool": "correct_measurements", "arguments": {"meters": [index]}})
        record["reduce_then_repair"] = {"status": result.get("status"), "error": result.get("error_detail")}
        if result.get("status") == "ok":
            final = np.asarray(env1.final_state()["measurements"], dtype=float)
            physical = float(final[index] + shift[index])
            record["reduce_then_repair"].update({
                "estimate": cond.brief(env1.estimate()), "error_sigma": abs(physical - float(base.z[index])) / float(base.sigma[index]),
                "within_tolerance": bool(abs(physical - float(base.z[index])) <= tolerance)})
        # order 2: repair the meter on the readings as they are, then reduce
        env2 = MinimalDiagnosisEnv(kernel)
        env2.reset(rooted)
        _obs, result = env2.step({"tool": "correct_measurements", "arguments": {"meters": [index]}})
        record["repair_then_reduce"] = {"status": result.get("status"), "error": result.get("error_detail")}
        if result.get("status") == "ok":
            state2 = env2.final_state()
            repaired = np.asarray(state2["measurements"], dtype=float)
            case2 = cond.Case(kernel.providers, {**state2, "metadata": ex["metadata"]})
            record["repair_then_reduce"].update({
                "estimate_before_reduction": cond.brief(env2.estimate()),
                "estimate": cond.brief(estimate(state2, repaired - reduction(case2, family))),
                "error_sigma": abs(float(repaired[index]) - float(base.z[index])) / float(base.sigma[index]),
                "within_tolerance": bool(abs(float(repaired[index]) - float(base.z[index])) <= tolerance)})
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()


def run_stale(handle):
    nominal = _load_python_case("case14")
    branch0 = np.asarray(nominal["branch"], dtype=float)
    for root in mine([r for r in roots if r["grouping"]["scenario_family"] == "harmonic"]):
        ex = root["execution"]
        bus = int(root["audit"]["truth"]["true_harmonic_errors"][0]["bus_1based"])
        rng = rng_of("stale:" + ex["scenario_id"])
        target = int(rng.integers(branch0.shape[0]))
        which = int(rng.integers(2))
        factor = float(np.exp(rng.uniform(math.log(1.5), math.log(3.0))))
        if rng.integers(2):
            factor = 1.0 / factor
        stale = copy.deepcopy(nominal)
        stale_branch = branch0.copy()
        stale_branch[target, 2 + which] *= factor
        stale["branch"] = stale_branch
        text = _render_matpower_case(stale, f"derived_harmstale_{ex['scenario_id']}")
        path = os.path.join(derived, f"harmstale_{hashlib.sha256(text.encode()).hexdigest()[:12]}.m")
        if not os.path.isfile(path):
            with open(path, "w", encoding="utf-8") as out:
                out.write(text)
        state = {"case": path, "measurements": ex["measurements"], "metadata": ex["metadata"]}
        case = cond.Case(kernel.providers, state)
        ranking = case.harmonic_scan()
        order = [int(item["bus_1based"]) for item in ranking]
        shift = reduction(case, "harmonic")
        raw, reduced = estimate(state), estimate(state, case.z - shift)

        def line_rank(est):
            ranked = sorted(est.get("lines") or [], key=lambda row: -max(abs(float(row.get(key) or 0.0)) for key in ("lr", "lx")))
            return next((rank for rank, row in enumerate(ranked, start=1) if int(row["line"]) == target + 1), None)

        record = {"kind": "stale", "id": ex["scenario_id"], "bus": bus, "line": target + 1, "transformer": bool(branch0[target, 8] != 0.0),
                  "stale": "r" if which == 0 else "x", "factor": factor,
                  "scan_rank": order.index(bus) + 1 if bus in order else None,
                  "scan_ratio": float(ranking[1]["score"]) / max(float(ranking[0]["score"]), 1e-12),
                  "raw": cond.brief(raw), "reduced": cond.brief(reduced),
                  "line_rank_raw": line_rank(raw) if raw.get("converged") else None,
                  "line_rank_reduced": line_rank(reduced) if reduced.get("converged") else None}
        # the same reduction with the right model: what the stale line changes in the reduction itself
        right = cond.Case(kernel.providers, {"case": ex["case"], "measurements": ex["measurements"], "metadata": ex["metadata"]})
        record["reduction_change_sigma"] = float(np.max(np.abs(shift - reduction(right, "harmonic")) / case.sigma))
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()


def run_separate(handle):
    for root in mine([r for r in roots if r["grouping"]["scenario_family"] in ("hif", "three_phase_unbalance")]):
        family = root["grouping"]["scenario_family"]
        ex = root["execution"]
        state = {"case": ex["case"], "measurements": ex["measurements"], "metadata": ex["metadata"]}
        case = cond.Case(kernel.providers, state)
        sequence = masked(case, case.phase_a_offsets() + case.non_positive_sequence_power())
        after_sequence = cond.brief(estimate(state, case.z - sequence))
        record = {"kind": "separate", "family": family, "id": ex["scenario_id"], "raw": cond.brief(estimate(state)),
                  "after_sequence": after_sequence}
        if family == "hif":
            label = root["audit"]["truth"]["true_hif_errors"][0]
            row0, phase = int(label["branch_row0"]), str(label["phase"]).upper()
            shunt, info = case.hif_effect(row0, phase, voltage_offsets=False)
            record["fit"] = info
            if shunt is not None:
                record["sequence_plus_shunt"] = cond.brief(estimate(state, case.z - sequence - masked(case, shunt)))
                # the fit of the shunt on the readings already reduced (the tool would see those)
                shunt2, _info = case.hif_effect(row0, phase, z=case.z - sequence, voltage_offsets=False)
                if shunt2 is not None:
                    record["sequence_plus_shunt_fitted_on_reduced"] = cond.brief(estimate(state, case.z - sequence - masked(case, shunt2)))
        else:
            tally = {"tried": 0, "accepted": 0, "passes": 0, "verdict_changed": 0, "resistance_below_100": 0, "resistance_below_10": 0}
            for row0 in sorted(case.currents):
                for phase in cond.PHASES:
                    tally["tried"] += 1
                    shunt, info = case.hif_effect(int(row0), phase, z=case.z - sequence, voltage_offsets=False)
                    if shunt is None:
                        continue
                    tally["accepted"] += 1
                    tally["resistance_below_100"] += int(info["r_hif_pu"] < 100.0)
                    tally["resistance_below_10"] += int(info["r_hif_pu"] < 10.0)
                    after = cond.brief(estimate(state, case.z - sequence - masked(case, shunt)))
                    tally["passes"] += int(after["passes"])
                    tally["verdict_changed"] += int(after["passes"] != after_sequence["passes"])
            record["hif_named"] = tally
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()


with open(out_path, "w", encoding="utf-8") as handle:
    {"meter": run_meter, "stale": run_stale, "separate": run_separate}[mode](handle)
print(f"shard {shard} {mode} done", flush=True)
