"""Isolated screened A validation. 'state' prints only '<iteration> <phase>' on stdout."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from research.hpc.minimal_gr_b_20261208.round6_audit import (
    CELL, check_file, check_order, check_source, checked_ids, digest, inside, read, require, signed,
)

BASE = "20f1829a2024b9ce13fce5c80dc79a14a51fc0f9"
LAUNCH = "ffed3a6e88f8361aae187c9629a98dee57ce4949"
ZERO = {"I": 0, "P": 0}
WEIGHTS = {"lambda_I": 0.0, "lambda_P": 0.0}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    work, src, cell, cfg, audit = (Path(os.environ[k]) for k in ("WORK", "SRC", "CELL", "CFG", "A_AUDIT"))
    run = work / "out/seed_20261202/A"
    require(src == work/"source_A" and cell == src/CELL and cfg == cell/"A.json"
            and audit == work/"audit/screened_A", "expected isolated screened A paths")
    for path in (src, cell, cfg, audit, run):
        require(path.resolve() == work.resolve()/path.relative_to(work), f"redirected path {path}")
    shared = work/"audit/preflight.json"
    original = signed(shared)
    require(original["ok"] is True and original["commit"] == BASE and len(original["matched_draws"]) == 6,
            "invalid screened G-R preflight")
    head = check_source(src, BASE)
    require(check_source(src, LAUNCH) == head, "unexpected launcher ancestry")
    control = cell/"G-R.json"
    check_file(control, original["config_sha256"], work.resolve())
    expected = copy.deepcopy(read(control))
    expected["output_dir"] = str(run)
    expected["forks"] = {"enabled": False}
    scalar = expected["scalar_training"]
    scalar["arm"] = "A"
    del scalar["improve_ratio"]
    require(digest(read(cfg)) == digest(expected) and scalar["first_batch_from"] is None
            and expected["seed"] == 20261202, "unexpected config difference from screened G-R")
    check_file(scalar["historical_pool"], original["pool_sha256"], work.resolve())
    check_file(scalar["initial_returns"], original["initial_index_sha256"], work.resolve())
    pins = dict(commit=head, config_sha256=sha(cfg), reference_config_sha256=sha(control),
                original_preflight_sha256=sha(shared), pool_sha256=original["pool_sha256"],
                initial_index_sha256=original["initial_index_sha256"])
    return cfg, audit, run, expected, original, pins


def single_gpu():
    token = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(token and "," not in token, "precheck requires one explicit CUDA device")
    import torch

    count = torch.cuda.device_count()
    require(count == 1, f"expected one visible GPU, got {count}")
    props = torch.cuda.get_device_properties(0)
    gpu = dict(device_count=count, visible=token, name=props.name, uuid=str(getattr(props, "uuid", "")))
    print(json.dumps(dict(event="screened_A_check", **gpu)), file=sys.stderr, flush=True)
    return gpu


def driver_check(cfg):
    cmd = [sys.executable, "-m", "research.minimal_env.rl_train", "--config", str(cfg), "--check"]
    check = json.loads(subprocess.check_output(cmd, text=True))
    st, draw = check["scalar_training"], check["scalar_draw"]
    require(check["ok"] is True and not check["problems"] and "forks" not in check
            and check["training_cases"] == 2550 and check["development_cases"] == 300
            and check["episodes_per_iteration"] == 256 and check["cases_drawn_for_the_first_iteration"] == 32
            and check["evaluate_every"] == 1 and st["arm"] == "A" and st["first_batch_from"] is None
            and draw["sampling"] == "privileged_historical_B"
            and [draw[k] for k in ("eligible", "failed", "solved", "drawn_failed", "drawn_solved")]
            == [2093, 309, 1784, 16, 16], "screened A driver check failed")
    return check


def match_draws(rt, c, suite, original):
    matches = []
    for j, item in enumerate(original["matched_draws"]):
        ids = [rt.scenario_root(x) for x in rt.select_iteration_roots(c, suite, j)]
        check_order(ids, item, j)
        require(ids == read(Path(item["recorded"])), f"historical B list changed in round {j}")
        matches.append(dict(item, ordered_ids=ids, step=1+8*j))
    return matches


def preflight(cfg, audit, run, plan, original, pins):
    from research.minimal_env import rl_train as rt, paired_training as pt

    require(not run.exists() or not any(run.iterdir()), "preflight expects a new screened A run")
    gpu = single_gpu()
    check = driver_check(cfg)
    c = rt.MinimalRLConfig.load(cfg)
    c.validate()
    require(not c.fork_settings().enabled and not c.focus and not c.counterfactual,
            "unexpected auxiliary supervision")
    ids = sorted(rt.evaluate.case_id(x) for x in rt.development_roots(c))
    require(len(set(ids)) == len(ids) == 300, "expected all 300 distinct dev IDs")
    matches = match_draws(rt, c, rt.load_suite(c.training_suite), original)
    # Bind the exact expanded configuration the driver will store at baseline.
    report = dict(pins, ok=True, job=os.environ["SLURM_JOB_ID"], gpu=gpu, target_steps=41,
                  scheduled_rounds=6, seed=c.seed, output_dir=str(run), arm="A", forks=False,
                  matched_draws=matches, development_ids=ids, expanded_config=digest(c.as_dict()))
    path = audit/"driver_check.json"
    if path.exists():
        require(read(path) == check, "existing driver check differs")
    else:
        with path.open("x") as f:
            json.dump(check, f, indent=2)
            f.write("\n")
    report["driver_check_sha256"] = sha(path)
    # On preemption after publication, keep the first successful device record.
    dst = audit/"preflight.json"
    if dst.exists():
        prior = signed(dst)
        report.update(job=prior["job"], gpu=prior["gpu"])
    pt._save(dst, report, immutable=True)
    print(json.dumps(dict(ok=True, commit=pins["commit"], matched_rounds=len(matches),
                          positions=sum(len(x["ordered_ids"]) for x in matches), gpu=gpu)))


def check_update(folder, j, previous):
    report = read(folder/"update_report.json")
    opt, aux = report["optimizer"], report["counterfactual"]
    adapter = folder/"adapter"
    prev_opt = str(folder.parent/f"iteration_{j-1:03d}"/"optimizer.pt") if j else None
    require(report["iteration"] == j and report["integrity"]["ok"] is True
            and report["adapter_in"] == previous and report["adapter_out"] == str(adapter)
            and opt["steps_before"] == (8*j-7 if j else 0) and opt["steps_after"] == 1+8*j
            and opt["carried_from"] == prev_opt, f"invalid optimizer or update in {folder}")
    require(aux["arm"] == "A" and aux["weights"] == WEIGHTS and aux["counts"] == aux["state_counts"] == ZERO
            and aux["first_batch_from"] is None and report["rows"]["supervised_rows"] == 0,
            f"unexpected auxiliary supervision in {folder}")
    for path in (adapter/"adapter_config.json", adapter/"adapter_model.safetensors", folder/"optimizer.pt"):
        require(path.is_file() and path.stat().st_size > 0, f"missing or empty {path}")
    return str(adapter)


def state(cfg, audit, run, plan, original, pins):
    receipt = signed(audit/"preflight.json")
    require(receipt["ok"] is True and all(receipt[k] == v for k, v in pins.items())
            and receipt["target_steps"] == 41 and len(receipt["matched_draws"]) == 6
            and receipt["driver_check_sha256"] == sha(audit/"driver_check.json"), "invalid A preflight receipt")
    require(not (run/"calibration.json").exists() and not list(run.glob("iteration_*/integrity_failure.json")),
            "unexpected calibration or integrity stop marker")
    if not (run/"manifest.json").exists():
        require(not list(run.glob("iteration_*")), "missing screened A manifest")
        return 0, "baseline"
    m = read(run/"manifest.json")
    it, phase = m["iteration"], m["phase"]
    require(type(it) is int and 0 <= it <= 6 and phase in ("rollout", "update", "evaluate")
            and (it < 6 or phase == "rollout") and len(m["history"]) == it, "invalid screened A state")
    require(digest(signed(run/"paired_config.json")["config"]) == receipt["expanded_config"],
            "changed training config")
    if it or phase != "rollout" or (run/"scalar_index_pin.json").exists():
        require(signed(run/"scalar_index_pin.json")["index"] == pins["initial_index_sha256"], "wrong index")
    baseline = run/"baseline/evaluation.json"
    base = read(baseline)
    ids = set(receipt["development_ids"])
    previous = plan["initial_adapter"]
    require(len(ids) == 300 and checked_ids(base, baseline) == ids and base["adapter"] == previous
            and base["suite"] == plan["development_suite"] and base["summary"]["totals"]["solved"] == 218,
            "wrong Control baseline")
    for j in range(min(it+1, 6)):
        folder = run/f"iteration_{j:03d}"
        require(not any((folder/f).exists() for f in ("forks", "frozen_scores.json", "frozen_targets.json")),
                f"unexpected fork files in {folder}")
        context = folder/"paired_context.json"
        if context.exists() or j < it or phase != "rollout":
            ctx = signed(context)
            require(ctx["arm"] == "A" and ctx["proposals"]["enabled"] is False, "wrong collection protocol")
            check_order(ctx["roots"], original["matched_draws"][j], j)
        if j == it and phase == "rollout":
            break
        roots = read(folder/"roots.json")
        check_order(roots, original["matched_draws"][j], j)
        require(roots == receipt["matched_draws"][j]["ordered_ids"], "ordered screened draw changed")
        if j == it and phase == "update":
            break
        adapter = check_update(folder, j, previous)
        if j == it:
            break
        path = folder/"evaluation.json"
        ev = read(path)
        require(checked_ids(ev, path) == ids and ev["iteration"] == j and ev["adapter"] == adapter
                and ev["suite"] == base["suite"] and ev["settings"] == base["settings"]
                and m["history"][j]["iteration"] == j and m["history"][j]["adapter"] == adapter,
                f"invalid dev300 evaluation at {path}")
        t = ev["summary"]["totals"]
        print(f"Verified +{1+8*j} dev300 physical={t['solved']} strict={t['strict_solved']}", file=sys.stderr)
        previous = adapter
    require(m["current_adapter"] == previous, "wrong active screened A adapter")
    return it, phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "recheck", "state"))
    args = parser.parse_args()
    ctx = inputs()
    if args.action == "preflight":
        preflight(*ctx)
        return
    it, phase = state(*ctx)
    if args.action == "recheck":
        single_gpu()
        check = driver_check(ctx[0])
        require(check["run_is_at"] == dict(iteration=it, phase=phase), "driver and manifest disagree")
    print(it, phase)


if __name__ == "__main__":
    main()
