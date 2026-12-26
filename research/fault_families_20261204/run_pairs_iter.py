"""A stale line that is also the faulted line: does repeating the line fit, with the fault's effect recomputed from
the corrected model each time, converge?

    python run_pairs_iter.py REPO STUDY_DIR OUT.jsonl SHARD N_SHARDS

The same 131 cases as the ``same`` relation of run_pairs.py (same draws).  Two starts: locate first (the fault's
effect computed with the stale model), or fit first (on the scans as they are).  After every fit the effect is
recomputed with the model as it then stands, which is what a location kept as a standing term would do.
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


def scan_state(path, scan, sigma):
    return {"case": path, "measurements": [float(v) for v in scan["z_obs"]],
            "metadata": {"sigma_z": list(sigma), "three_phase_voltages": scan["three_phase_voltages"],
                         "three_phase_branch_currents": scan["three_phase_branch_currents"]}}


def effects(path, scans, sigma, row0, phase):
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


def fit(path, scans, sigma, located, target, tag):
    """One line fit with the model at ``path`` on the scans, the located effect subtracted when there is one."""
    vectors = [np.asarray(scan["z_obs"], dtype=float) - (0.0 if located is None else located[k]) for k, scan in enumerate(scans)]
    state = {"case": path, "measurements": vectors[0].tolist(),
             "metadata": {"sigma_z": sigma, "parameter_scans": {
                 "z_scans": [vector.tolist() for vector in vectors], "sigma_z": sigma,
                 "initial_state_strategy": "observed_vm_plus_configured_case_angles_v1"}},
             "scenario_id": tag}
    env = MinimalDiagnosisEnv(kernel)
    env.reset(state)
    _obs, result = env.step({"tool": "correct_parameters", "arguments": {"line": target + 1}})
    if result.get("status") != "ok":
        return None, str(result.get("error_detail"))
    return env.final_state()["case"], None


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

with open(out_path, "w", encoding="utf-8") as handle:
    for window in windows:
        label = window["label"]
        fault, phase = int(label["branch_row0"]), str(label["phase"]).upper()
        sigma = [float(v) for v in window["sigma_z"]]
        scans = window["scans"][:8]
        rng = np.random.default_rng(int(hashlib.sha256(str(window["id"]).encode()).hexdigest()[:12], 16))
        target = int(rng.choice([fault]))
        which = int(rng.integers(2))
        factor = float(np.exp(rng.uniform(math.log(1.5), math.log(3.0))))
        if rng.integers(2):
            factor = 1.0 / factor
        stale = copy.deepcopy(nominal)
        stale_branch = branch0.copy()
        stale_branch[target, 2 + which] *= factor
        stale["branch"] = stale_branch
        text = _render_matpower_case(stale, f"derived_rxhif_{window['id']}_same")
        path0 = os.path.join(derived, f"rxhif_{window['id']}_same_{hashlib.sha256(text.encode()).hexdigest()[:12]}.m")
        if not os.path.isfile(path0):
            with open(path0, "w", encoding="utf-8") as out:
                out.write(text)
        clean_r, clean_x = float(branch0[target, 2]), float(branch0[target, 3])
        tolerance = max(0.02, 0.10 * max(abs(clean_r), abs(clean_x)))
        record = {"id": window["id"], "line": target + 1, "stale": "r" if which == 0 else "x", "factor": factor, "tolerance": tolerance}

        def state_of(path):
            branch = np.asarray(_load_python_case(path)["branch"], dtype=float)
            r, x = float(branch[target, 2]), float(branch[target, 3])
            item = {"r": r, "x": x, "within_tolerance": bool(abs(r - clean_r) <= tolerance and abs(x - clean_x) <= tolerance)}
            located, info = effects(path, scans[:1], sigma, fault, phase)
            item["fit_ok"] = located is not None
            if located is not None:
                est = kernel.estimate({"case": path, "measurements": (np.asarray(scans[0]["z_obs"], dtype=float) - located[0]).tolist(),
                                       "metadata": {"sigma_z": sigma}})
                item["estimate"] = cond.brief(est)
                item["alpha"], item["r_hif_pu"] = info.get("alpha"), info.get("r_hif_pu")
            return item

        for start in ("locate_first", "fit_first"):
            path, trail = path0, []
            for step in range(4):
                if start == "fit_first" and step == 0:
                    located = None
                else:
                    located, _info = effects(path, scans, sigma, fault, phase)
                    if located is None:
                        trail.append({"stopped": "fault fit not accepted"})
                        break
                path, error = fit(path, scans, sigma, located, target, f"iter_{window['id']}_{start}_{step}")
                if path is None:
                    trail.append({"stopped": error})
                    break
                trail.append(state_of(path))
            record[start] = trail
        record["truth"] = {"alpha": label.get("split_ratio"), "r_hif_pu": label.get("r_hif_pu")}
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()
print(f"shard {shard} done", flush=True)
