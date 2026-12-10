"""Read-only continuation checks. The only stdout is the manifest iteration and phase."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys


CELL = Path("research/hpc/minimal_gr_b_20261208")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def signed(path):
    obj = read(path)
    require(obj.pop("sha256", None) == digest(obj), f"checksum mismatch at {path}")
    return obj


def inside(path, root):
    path = Path(path).resolve(strict=True)
    require(path.is_relative_to(root), f"path outside the experiment: {path}")
    return path


def check_file(path, expected, root):
    actual = hashlib.sha256(inside(path, root).read_bytes()).hexdigest()
    require(actual == expected, f"file hash mismatch at {path}")


def check_source(src, original):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(src), *args])

    require(bool(re.fullmatch("[0-9a-f]{40}", original)), "invalid original commit")
    git("merge-base", "--is-ancestor", original, "HEAD")
    git("diff", "--quiet", "--no-ext-diff", original, "HEAD", "--", "psse_env", "research/minimal_env")
    changed = git("diff", "--name-only", "--no-renames", "-z", original, "HEAD", "--").split(b"\0")
    require(all(not name or name.startswith(CELL.as_posix().encode() + b"/") for name in changed),
            "changes outside the continuation launch directory")
    git("diff", "--quiet", "--no-ext-diff", "HEAD", "--")
    git("diff", "--quiet", "--cached", "HEAD", "--")
    extra = git("ls-files", "--others", "--exclude-standard", "--", "psse_env", "research/minimal_env")
    require(not extra, "untracked core source files")
    return git("rev-parse", "HEAD").decode().strip()


def checked_ids(ev, path):
    rows = ev["episodes"]
    ids = {row["scenario_id"] for row in rows}
    require(len(rows) == len(ids) == 300 and all(isinstance(k, str) and k for k in ids),
            f"expected 300 distinct evaluation IDs in {path}")
    totals = ev["summary"]["totals"]
    require(totals["cases"] == 300, f"wrong evaluation total in {path}")
    for key in ("solved", "strict_solved"):
        require(all(type(row[key]) is bool for row in rows) and totals[key] == sum(row[key] for row in rows),
                f"inconsistent {key} in {path}")
    return ids


def check_calibration(run, preflight):
    cal = signed(run / "calibration.json")
    paired = signed(run / "paired_config.json")
    require(cal["arm"] == "G-R" and cal["version"] == 2
            and cal["calibration_identity"] == digest(paired["config"])
            and cal["improve_ratio"] == preflight["initial_ratio_I"], "changed calibration identity")
    norms = cal["norms"]
    require(all(math.isfinite(norms[k]) and norms[k] > 0 for k in ("base", "I", "P")),
            "invalid calibration norms")
    expected = {"lambda_" + k: preflight["initial_ratio_" + k] * norms["base"] / norms[k]
                for k in ("I", "P")}
    require(cal["weights"] == expected, "changed frozen calibration weights")
    return expected


def check_order(roots, matched, j):
    require(matched["iteration"] == j and len(roots) == len(set(roots)) == 32
            and digest(roots) == matched["ordered_ids_sha256"], f"draw mismatch at iteration {j}")


def audit(work, src, cell, cfg):
    expected_run = Path(work) / "out/seed_20261202/G-R"
    work = Path(work).resolve(strict=True)
    src = inside(src, work)
    require(inside(cell, work) == src / CELL and inside(cfg, work) == src / CELL / "G-R.json",
            "unexpected cell or config path")
    preflight = signed(work / "audit/preflight.json")
    require(preflight["ok"] is True and len(preflight["matched_draws"]) == 6, "invalid original preflight")
    head = check_source(src, preflight["commit"])
    check_file(cfg, preflight["config_sha256"], work)
    plan = read(Path(cfg))
    scalar = plan["scalar_training"]
    check_file(scalar["historical_pool"], preflight["pool_sha256"], work)
    check_file(scalar["initial_returns"], preflight["initial_index_sha256"], work)
    require(plan["evaluate_every_iteration"] and plan["evaluate_every"] == 1
            and plan["development_limit"] is None and plan["update"]["carry_optimizer"]
            and plan["update"]["optimizer_steps"] == 8 and scalar["arm"] == "G-R",
            "expected full dev evaluation and carried optimizer")
    run = Path(plan["output_dir"])
    inside(run, work)
    require(run == expected_run, "wrong run directory")
    require(not list(run.glob("iteration_*/integrity_failure.json")), "training integrity stop marker present")
    require(signed(run / "scalar_index_pin.json")["index"] == preflight["initial_index_sha256"],
            "changed scalar index pin")
    weights = check_calibration(run, preflight)
    m = read(run / "manifest.json")
    it, phase = m["iteration"], m["phase"]
    require(type(it) is int and 3 <= it <= 6 and phase in ("rollout", "update", "evaluate")
            and (it < 6 or phase == "rollout"), "invalid continuation state")
    require(len(m["history"]) == it, "manifest history length mismatch")
    baseline_path = run / "baseline/evaluation.json"
    baseline = read(baseline_path)
    ids = checked_ids(baseline, baseline_path)
    require(baseline["adapter"] == plan["initial_adapter"] and baseline["suite"] == plan["development_suite"],
            "wrong baseline")
    prev_adapter, prev_opt = plan["initial_adapter"], None
    # At evaluate, the just-written update must pass before evaluation starts.
    for j in range(it + int(phase == "evaluate")):
        folder = run / f"iteration_{j:03d}"
        check_order(read(folder / "roots.json"), preflight["matched_draws"][j], j)
        report = read(folder / "update_report.json")
        expected = 1 + 8 * j
        optimizer = report["optimizer"]
        adapter = folder / "adapter"
        require(report["integrity"]["ok"] is True and report["iteration"] == j
                and report["adapter_in"] == prev_adapter and report["adapter_out"] == str(adapter)
                and report["counterfactual"]["weights"] == weights
                and optimizer["steps_before"] == (expected - 8 if j else 0)
                and optimizer["steps_after"] == expected and optimizer["carried_from"] == prev_opt,
                f"update, calibration or optimizer continuity failed at {folder}")
        for path in (adapter / "adapter_config.json", adapter / "adapter_model.safetensors", folder / "optimizer.pt"):
            require(path.is_file() and path.stat().st_size > 0, f"missing or empty checkpoint file {path}")
        if j == it:
            break
        file = folder / "evaluation.json"
        ev = read(file)
        require(checked_ids(ev, file) == ids and ev["iteration"] == j and ev["suite"] == baseline["suite"]
                and ev["settings"] == baseline["settings"] and ev["adapter"] == str(adapter)
                and m["history"][j]["iteration"] == j and m["history"][j]["adapter"] == str(adapter),
                f"evaluation or history mismatch at {folder}")
        prev_adapter, prev_opt = str(adapter), str(folder / "optimizer.pt")
        totals = ev["summary"]["totals"]
        print(f"Verified +{expected} dev300 physical={totals['solved']} strict={totals['strict_solved']}",
              file=sys.stderr)
    require(m["current_adapter"] == prev_adapter, "wrong current adapter")
    if it < 6:
        current = run / f"iteration_{it:03d}"
        context = current / "paired_context.json"
        if context.exists() or phase != "rollout":
            check_order(signed(context)["roots"], preflight["matched_draws"][it], it)
        if phase != "rollout":
            check_order(read(current / "roots.json"), preflight["matched_draws"][it], it)
    print(f"Verified source {head} against ancestor {preflight['commit']}, config and sampling hashes unchanged",
          file=sys.stderr)
    return it, phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["state"])
    parser.parse_args()
    try:
        print(*audit(*(os.environ[k] for k in ("WORK", "SRC", "CELL", "CFG"))))
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Continuation audit failed: {exc}") from exc


if __name__ == "__main__":
    main()
