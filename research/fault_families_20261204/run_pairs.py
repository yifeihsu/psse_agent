"""Truth-side study of pairs with an HIF: a meter repair and a line fit beside a located fault, in both orders.

    python run_pairs.py REPO STUDY_DIR OUT.jsonl SHARD N_SHARDS [meter|line|both]

``meter``: the study suite's measurement+hif cases (a meter error overlaid on an HIF window).
``line``: built here from the tracked HIF windows: the operator's model gets a stale R or X on one line (the faulted
line, a line sharing a bus with it, a line sharing none), the window's first eight scans serve the line fit.
The environment and its tools run unchanged; the fault's effect is subtracted from the vectors they are handed.
"""
from __future__ import annotations

import copy
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

repo, study, out_path, shard, shards = sys.argv[1:6]
mode = sys.argv[6] if len(sys.argv) > 6 else "both"
sys.path.insert(0, repo)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import cond  # noqa: E402
from psse_env.minimal.env import MinimalDiagnosisEnv  # noqa: E402
from psse_env.minimal.kernel import NumericalKernel  # noqa: E402
from psse_env.providers.matpower import _load_python_case  # noqa: E402
from psse_env.providers.scenario_generator import _render_matpower_case  # noqa: E402
from three_phase_nlm.branch_current_analysis import line_parameters_from_case  # noqa: E402

kernel = NumericalKernel(derived_case_dir=f"{study}/derived")
derived = f"{study}/derived_pairs"
os.makedirs(derived, exist_ok=True)


def estimate(state, z=None):
    current = dict(state)
    if z is not None:
        current["measurements"] = [float(value) for value in z]
    return kernel.estimate(current)


def meter_rank(est, index):
    rows = sorted((row for row in est.get("meters") or [] if row.get("residual") is not None),
                  key=lambda row: -abs(float(row["residual"])))
    for rank, row in enumerate(rows, start=1):
        if int(row["index"]) == int(index):
            return rank
    return None


def run_meter(handle):
    roots = json.load(open(f"{study}/study_physical/suite.json", encoding="utf-8"))
    roots = [root for root in roots if root["grouping"]["scenario_family"] == "measurement+hif"]
    roots = [root for position, root in enumerate(roots) if position % int(shards) == int(shard)]
    for root in roots:
        truth = root["audit"]["truth"]
        label = truth["true_hif_errors"][0]
        row0, phase = int(label["branch_row0"]), str(label["phase"]).upper()
        errors = truth["true_measurement_errors"]
        indices = [int(item["index"]) for item in errors]
        env = MinimalDiagnosisEnv(kernel)
        env.reset(root)
        state = env.final_state()
        metadata = root["execution"]["metadata"]
        case = cond.Case(kernel.providers, {**state, "metadata": metadata})
        declared = ((root["audit"].get("release_audit") or {}).get("tolerances") or {}).get("measurement_abs")
        record = {"kind": "meter+hif", "id": root["execution"]["scenario_id"], "meters": indices, "line": row0 + 1,
                  "declared_tolerance": declared, "raw": cond.brief(estimate(state)),
                  "true_meter_rank_raw": [meter_rank(estimate(state), index) for index in indices]}
        tolerance = [float(declared) if declared else 3.0 * math.sqrt(2.0) * float(case.sigma[index]) for index in indices]
        # order 1: locate the fault, then repair the meter on the conditioned vector
        effect, info = case.hif_effect(row0, phase)
        record["fit"] = info
        if effect is not None:
            conditioned = copy.deepcopy(root)
            conditioned["execution"]["measurements"] = (case.z - effect).tolist()
            env1 = MinimalDiagnosisEnv(kernel)
            env1.reset(conditioned)
            before = env1.estimate()
            record["located"] = cond.brief(before)
            record["true_meter_rank_located"] = [meter_rank(before, index) for index in indices]
            _obs, result = env1.step({"tool": "correct_measurements", "arguments": {"meters": indices}})
            record["repair_after_locate"] = {"status": result.get("status"), "error": result.get("error_detail")}
            if result.get("status") == "ok":
                final = np.asarray(env1.final_state()["measurements"], dtype=float)
                physical = [float(final[index] + effect[index]) for index in indices]
                record["repair_after_locate"].update({
                    "estimate": cond.brief(env1.estimate()),
                    "error_sigma": [abs(value - float(item["clean"])) / float(case.sigma[index])
                                    for value, item, index in zip(physical, errors, indices)],
                    "within_tolerance": all(abs(value - float(item["clean"])) <= tol
                                            for value, item, tol in zip(physical, errors, tolerance)),
                    "effect_at_meter_sigma": [abs(float(effect[index])) / float(case.sigma[index]) for index in indices]})
        # order 2: repair the meter on the vector as it is, then locate the fault
        env2 = MinimalDiagnosisEnv(kernel)
        env2.reset(root)
        _obs, result = env2.step({"tool": "correct_measurements", "arguments": {"meters": indices}})
        record["repair_first"] = {"status": result.get("status"), "error": result.get("error_detail")}
        if result.get("status") == "ok":
            repaired_state = env2.final_state()
            repaired = np.asarray(repaired_state["measurements"], dtype=float)
            record["repair_first"].update({
                "estimate": cond.brief(env2.estimate()),
                "error_sigma": [abs(float(repaired[index]) - float(item["clean"])) / float(case.sigma[index])
                                for item, index in zip(errors, indices)],
                "within_tolerance": all(abs(float(repaired[index]) - float(item["clean"])) <= tol
                                        for item, index, tol in zip(errors, indices, tolerance))})
            case2 = cond.Case(kernel.providers, {**repaired_state, "metadata": metadata})
            effect2, _info = case2.hif_effect(row0, phase)
            if effect2 is not None:
                record["repair_first"]["then_located"] = cond.brief(estimate(repaired_state, repaired - effect2))
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()


def write_case(ppc, tag):
    text = _render_matpower_case(ppc, f"derived_{tag}")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    path = os.path.join(derived, f"{tag}_{digest}.m")
    if not os.path.isfile(path):
        with open(path, "w", encoding="utf-8") as out:
            out.write(text)
    return path


def scan_state(path, scan, sigma):
    return {"case": path, "measurements": [float(v) for v in scan["z_obs"]],
            "metadata": {"sigma_z": list(sigma), "three_phase_voltages": scan["three_phase_voltages"],
                         "three_phase_branch_currents": scan["three_phase_branch_currents"]}}


def effects(path, scans, sigma, row0, phase):
    """The located fault's effect on each scan, with the operator's model at ``path``."""
    table = line_parameters_from_case(_load_python_case(path))
    out = []
    for scan in scans:
        case = cond.Case(kernel.providers, scan_state(path, scan, sigma))
        case.line_parameters = table
        effect, info = case.hif_effect(row0, phase)
        if effect is None:
            return None, info
        out.append(effect)
    return out, info


def line_values(path, row0):
    branch = np.asarray(_load_python_case(path)["branch"], dtype=float)
    return float(branch[row0, 2]), float(branch[row0, 3])


def run_line(handle):
    windows = []
    for path in sorted(glob.glob(os.path.join(repo, "artifacts", "measurements", "hif_physical69_main_*_20260923opf", "samples.jsonl"))):
        with open(path, encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row.get("scenario") != "no_error":
                    windows.append(row)
    windows = [row for position, row in enumerate(windows) if position % int(shards) == int(shard)]
    nominal = _load_python_case("case14")
    branch0 = np.asarray(nominal["branch"], dtype=float)
    lines = [row0 for row0 in range(branch0.shape[0]) if float(branch0[row0, 8]) == 0.0]
    ends = {row0: {int(branch0[row0, 0]), int(branch0[row0, 1])} for row0 in range(branch0.shape[0])}
    for window in windows:
        label = window["label"]
        fault, phase = int(label["branch_row0"]), str(label["phase"]).upper()
        sigma = [float(v) for v in window["sigma_z"]]
        scans = window["scans"][:8]
        rng = np.random.default_rng(int(hashlib.sha256(str(window["id"]).encode()).hexdigest()[:12], 16))
        adjacent = [row0 for row0 in lines if row0 != fault and ends[row0] & ends[fault]]
        distant = [row0 for row0 in lines if row0 != fault and not ends[row0] & ends[fault]]
        for relation, pool in (("same", [fault]), ("adjacent", adjacent), ("distant", distant)):
            target = int(rng.choice(pool))
            which = int(rng.integers(2))  # 0: R is stale, 1: X is stale
            factor = float(np.exp(rng.uniform(math.log(1.5), math.log(3.0))))
            if rng.integers(2):
                factor = 1.0 / factor
            stale = copy.deepcopy(nominal)
            stale_branch = np.asarray(stale["branch"], dtype=float).copy()
            stale_branch[target, 2 + which] *= factor
            stale["branch"] = stale_branch
            path = write_case(stale, f"rxhif_{window['id']}_{relation}")
            clean_r, clean_x = float(branch0[target, 2]), float(branch0[target, 3])
            tolerance = max(0.02, 0.10 * max(abs(clean_r), abs(clean_x)))
            record = {"kind": "rx+hif", "id": window["id"], "relation": relation, "fault_line": fault + 1,
                      "line": target + 1, "stale": "r" if which == 0 else "x", "factor": factor, "tolerance": tolerance}
            raw_state = {"case": path, "measurements": [float(v) for v in scans[0]["z_obs"]],
                         "metadata": {"sigma_z": sigma, "parameter_scans": {
                             "z_scans": [[float(v) for v in scan["z_obs"]] for scan in scans], "sigma_z": sigma,
                             "initial_state_strategy": "observed_vm_plus_configured_case_angles_v1"}},
                         "scenario_id": f"rxhif_{window['id']}_{relation}"}
            record["raw"] = cond.brief(estimate(raw_state))

            def within(case_path):
                r, x = line_values(case_path, target)
                return {"r": r, "x": x, "clean": [clean_r, clean_x],
                        "within_tolerance": bool(abs(r - clean_r) <= tolerance and abs(x - clean_x) <= tolerance)}

            # order 1: locate the fault (with the stale model), then fit the line on conditioned scans
            located, info = effects(path, scans, sigma, fault, phase)
            record["fit_stale_model"] = info
            if located is not None:
                state1 = copy.deepcopy(raw_state)
                state1["measurements"] = (np.asarray(raw_state["measurements"]) - located[0]).tolist()
                state1["metadata"]["parameter_scans"]["z_scans"] = [
                    (np.asarray(scan["z_obs"], dtype=float) - effect).tolist() for scan, effect in zip(scans, located)]
                env1 = MinimalDiagnosisEnv(kernel)
                env1.reset(state1)
                record["located"] = cond.brief(env1.estimate())
                lines_table = env1.estimate().get("lines") or []
                ranked = sorted(lines_table, key=lambda row: -max(abs(float(row.get(key) or 0.0)) for key in ("lr", "lx")))
                record["line_rank_by_multiplier_located"] = next(
                    (rank for rank, row in enumerate(ranked, start=1) if int(row["line"]) == target + 1), None)
                _obs, result = env1.step({"tool": "correct_parameters", "arguments": {"line": target + 1}})
                record["fit_after_locate"] = {"status": result.get("status"), "error": result.get("error_detail")}
                if result.get("status") == "ok":
                    final = env1.final_state()
                    record["fit_after_locate"].update(within(final["case"]))
                    record["fit_after_locate"]["estimate_same_effect"] = cond.brief(env1.estimate())
                    again, info2 = effects(final["case"], scans[:1], sigma, fault, phase)
                    if again is not None:
                        record["fit_after_locate"]["estimate_effect_recomputed"] = cond.brief(estimate(
                            {**final, "measurements": (np.asarray(raw_state["measurements"]) - again[0]).tolist()}))
                        record["fit_after_locate"]["fit_corrected_model"] = info2
            # order 2: fit the line on the scans as they are, then locate the fault
            env2 = MinimalDiagnosisEnv(kernel)
            env2.reset(copy.deepcopy(raw_state))
            ranked = sorted(env2.estimate().get("lines") or [],
                            key=lambda row: -max(abs(float(row.get(key) or 0.0)) for key in ("lr", "lx")))
            record["line_rank_by_multiplier_raw"] = next(
                (rank for rank, row in enumerate(ranked, start=1) if int(row["line"]) == target + 1), None)
            _obs, result = env2.step({"tool": "correct_parameters", "arguments": {"line": target + 1}})
            record["fit_first"] = {"status": result.get("status"), "error": result.get("error_detail")}
            if result.get("status") == "ok":
                final = env2.final_state()
                record["fit_first"].update(within(final["case"]))
                record["fit_first"]["estimate"] = cond.brief(env2.estimate())
                again, _info = effects(final["case"], scans[:1], sigma, fault, phase)
                if again is not None:
                    record["fit_first"]["then_located"] = cond.brief(estimate(
                        {**final, "measurements": (np.asarray(raw_state["measurements"]) - again[0]).tolist()}))
            handle.write(json.dumps(record, default=str) + "\n")
            handle.flush()


with open(out_path, "w", encoding="utf-8") as handle:
    if mode in ("meter", "both"):
        run_meter(handle)
    if mode in ("line", "both"):
        run_line(handle)
print(f"shard {shard} done", flush=True)
