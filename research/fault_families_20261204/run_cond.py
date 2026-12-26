"""Truth-side study: what each physical family's correction does to the unchanged state estimate.

    python run_cond.py REPO STUDY_DIR SUITE.json OUT.jsonl SHARD N_SHARDS

Per case: the estimate as it is; after each family's correction at the true object; after the same correction at
every other object (does the estimate tell a wrong location from the right one?); the rank of the true object in
simple transforms of the phasors and in the single-source scan.  Nothing is written outside OUT.jsonl and the
study folder's derived cases.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

repo, study, suite_path, out_path, shard, shards = sys.argv[1:7]
sys.path.insert(0, repo)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import cond  # noqa: E402
from psse_env.minimal.env import MinimalDiagnosisEnv  # noqa: E402
from psse_env.minimal.kernel import NumericalKernel  # noqa: E402
from three_phase_nlm.branch_current_analysis import sequence_components  # noqa: E402

kernel = NumericalKernel(derived_case_dir=f"{study}/derived")
roots = json.load(open(suite_path, encoding="utf-8"))
roots = [root for position, root in enumerate(roots) if position % int(shards) == int(shard)]


def estimate(state, z=None):
    current = dict(state)
    if z is not None:
        current["measurements"] = [float(value) for value in z]
    return kernel.estimate(current)


def masked(case, shift):
    """A correction never touches a channel declared exact (a structural zero)."""
    out = np.array(shift, dtype=float)
    for index in case.exact:
        out[int(index)] = 0.0
    return out


def rank_of(values: dict, target, *, largest=True) -> int | None:
    if target not in values:
        return None
    order = sorted(values, key=lambda key: -values[key] if largest else values[key])
    return order.index(target) + 1


with open(out_path, "w", encoding="utf-8") as handle:
    for number, root in enumerate(roots):
        started = time.perf_counter()
        family = root["grouping"]["scenario_family"]
        truth = root["audit"]["truth"]
        env = MinimalDiagnosisEnv(kernel)
        env.reset(root)
        state = env.final_state()
        case = cond.Case(kernel.providers, {**state, "metadata": root["execution"]["metadata"]})
        record = {"id": root["execution"]["scenario_id"], "family": family, "raw": cond.brief(estimate(state))}
        z = case.z

        # --- transforms of the phasors: where the true object sits
        zero_sum, phase_dev = {}, {}
        for row0, item in case.currents.items():
            sums = [a + b for a, b in zip(item["i_from"], item["i_to"])]
            zero, positive, negative = sequence_components(*sums)
            zero_sum[int(row0)] = abs(zero)
            balanced = [positive, positive * np.exp(-2j * np.pi / 3), positive * np.exp(2j * np.pi / 3)]
            phase_dev[int(row0)] = [abs(value - part) for value, part in zip(sums, balanced)]
        sequences = case.sequence_voltages()
        v2 = {bus: abs(seq[2]) for bus, seq in sequences.items()}
        leaving = case.bus_sequence_current_leaving()
        i2_leaving = {bus: seq[2] for bus, seq in leaving.items()}
        powers = case.bus_phase_powers()
        spread = {bus: float(max(abs(p - np.mean(values)) for p in values)) for bus, values in powers.items()}
        record["levels"] = {"max_zero_sum": max(zero_sum.values()), "max_v2": max(v2.values()),
                            "max_i2_leaving": max(i2_leaving.values()), "max_phase_power_spread": max(spread.values()),
                            "v2_bus1": v2.get(case.bus_numbers[case.slack_row()])}

        # --- bus-independent corrections
        offsets = masked(case, case.phase_a_offsets())
        power = masked(case, case.non_positive_sequence_power())
        orders, measured = case.spectra()
        rms = masked(case, case.harmonic_shift(measured, flows=False))
        rms_flows = masked(case, case.harmonic_shift(measured, flows=True))
        record["after_voltage_offsets"] = cond.brief(estimate(state, z - offsets))
        record["after_sequence_correction"] = cond.brief(estimate(state, z - offsets - power))
        record["after_rms"] = cond.brief(estimate(state, z - rms))
        record["after_rms_flows"] = cond.brief(estimate(state, z - rms_flows))
        record["after_all_bus_independent"] = cond.brief(estimate(state, z - offsets - power - rms_flows))
        noisy = np.asarray(case.sigma) > 0.0  # a channel declared exact has no sigma to measure a shift by
        record["sizes"] = {"max_offset_sigma": float(np.max(np.abs(offsets[noisy]) / case.sigma[noisy])),
                           "max_power_sigma": float(np.max(np.abs(power[noisy]) / case.sigma[noisy])),
                           "max_rms_sigma": float(np.max(np.abs(rms[noisy]) / case.sigma[noisy])),
                           "max_harmonic_flow_sigma": float(np.max(np.abs((rms_flows - rms)[noisy]) / case.sigma[noisy]))}

        # --- unbalance: readability
        if truth.get("true_unbalance_errors"):
            label = truth["true_unbalance_errors"][0]
            text = str((label.get("load_split") or {}).get("bus") or label.get("unbalance_bus") or "")
            bus = int("".join(ch for ch in text if ch.isdigit()))
            record["unbalance"] = {"bus": bus, "rank_v2": rank_of(v2, bus), "rank_i2_leaving": rank_of(i2_leaving, bus),
                                   "rank_phase_power_spread": rank_of(spread, bus),
                                   "spread_ratio_first_to_second": (lambda s: s[0] / max(s[1], 1e-12))(sorted(spread.values(), reverse=True))}

        # --- harmonic: scan, and the fit at each bus
        ranking = case.harmonic_scan()
        scores = {int(item["bus_1based"]): float(item["score"]) for item in ranking}
        record["scan"] = {"best": int(ranking[0]["bus_1based"]), "best_score": float(ranking[0]["score"]),
                          "second_score": float(ranking[1]["score"])}
        if truth.get("true_harmonic_errors"):
            bus = int(truth["true_harmonic_errors"][0]["bus_1based"])
            thd = {b: float(np.sqrt(sum(abs(measured[o][case.row_of_bus[b]]) ** 2 for o in orders))) for b in case.bus_numbers}
            item = {"bus": bus, "scan_rank": rank_of(scores, bus, largest=False), "rank_distortion": rank_of(thd, bus),
                    "max_distortion_bus": max(thd, key=thd.get),
                    "after_measured_with_injection": cond.brief(estimate(
                        state, z - masked(case, case.harmonic_shift(measured, source_bus_1based=bus))))}
            by_bus = {}
            for candidate in sorted(scores):
                fitted = case.harmonic_fit(candidate)
                by_bus[candidate] = cond.brief(estimate(
                    state, z - masked(case, case.harmonic_shift(fitted, source_bus_1based=candidate))))
            item["fit_at_true"] = by_bus[bus]
            item["wrong_buses"] = len(by_bus) - 1
            item["wrong_buses_passing"] = sorted(b for b, value in by_bus.items() if b != bus and value["passes"])
            item["chi_by_bus"] = {b: value.get("chi_square") for b, value in by_bus.items()}
            record["harmonic"] = item

        # --- HIF: the true object, then every line and phase
        true_hif = None
        if truth.get("true_hif_errors"):
            label = truth["true_hif_errors"][0]
            true_hif = (int(label["branch_row0"]), str(label["phase"]).upper())
            effect, info = case.hif_effect(*true_hif)
            item = {"line": true_hif[0] + 1, "phase": true_hif[1], "fit": info,
                    "truth_alpha": label.get("split_ratio"), "truth_r_pu": label.get("r_hif_pu"),
                    "rank_zero_sum": rank_of(zero_sum, true_hif[0]),
                    "phase_by_deviation": cond.PHASES[int(np.argmax(phase_dev[true_hif[0]]))]}
            if effect is not None:
                item["after"] = cond.brief(estimate(state, z - masked(case, effect)))
                no_offsets, _ = case.hif_effect(*true_hif, voltage_offsets=False)
                if no_offsets is not None:
                    item["after_without_voltage_offsets"] = cond.brief(estimate(state, z - masked(case, no_offsets)))
            record["hif"] = item
        candidates = {"fit_ok": 0, "passing": [], "tried": 0, "lower_chi": 0}
        base_chi = record["raw"].get("chi_square")
        for row0 in sorted(case.currents):
            for phase in cond.PHASES:
                if true_hif == (int(row0), phase):
                    continue
                candidates["tried"] += 1
                effect, info = case.hif_effect(int(row0), phase)
                if effect is None:
                    continue
                candidates["fit_ok"] += 1
                after = cond.brief(estimate(state, z - masked(case, effect)))
                if after["passes"]:
                    candidates["passing"].append([int(row0) + 1, phase, round(info["r_hif_pu"], 2), after["chi_square"]])
                if after.get("chi_square") is not None and base_chi is not None and after["chi_square"] < base_chi - 1.0:
                    candidates["lower_chi"] += 1
        record["hif_other_candidates"] = candidates
        record["seconds"] = round(time.perf_counter() - started, 2)
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()
        if (number + 1) % 10 == 0:
            print(f"shard {shard}: {number + 1} of {len(roots)}", flush=True)
print(f"shard {shard} done: {len(roots)} cases", flush=True)
