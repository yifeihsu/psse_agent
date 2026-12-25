"""One GPU per allocation. A rollout or evaluation can share it between processes."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

from design import ROOT, ARMS, RANGES, check, read, save, sha, steps, pin_model
import evidence
import l40s
from research.hpc.r1_ab_20261220 import devices

HERE = Path(__file__).resolve().parent
BASE = [sys.executable, "-B", str(HERE/"runner.py")]


def load(arm):
    from research.minimal_env import rl_train as rt
    check(arm in ARMS, "unknown arm")
    spec = read(ROOT/"protocol.json")
    path = ROOT/(arm+".json")
    check(sha(path) == spec["files"][str(path)], "config changed")
    cfg = rt.MinimalRLConfig.load(path)
    check(cfg.scalar_training["ordered_draws"] == spec["draws"][arm]
          and Path(cfg.output_dir) == ROOT/"runs"/arm, "arm mismatch")
    return cfg


def cursor(arm):
    path = ROOT/"runs"/arm/"manifest.json"
    if path.exists():
        m = read(path)
        return m["iteration"],m["phase"]
    return 0,"rollout"


def boot(arm):
    from research.minimal_env import rl_train as rt, paired_training as pt
    from handoff import inherit, import_first
    pin_model()
    spec = read(ROOT/"protocol.json")
    for p,h in spec["files"].items():
        check(sha(p) == h, "input changed "+p)
    cfg = load(arm)
    pt.bind_run(cfg)
    start, end = RANGES[arm]
    if start:
        for i in range(start):
            evidence.accepted("shared8",i)
        inherit(load("shared8"),cfg)
    m = rt.load_manifest(cfg)
    check(start <= m.iteration <= end and len(m.history) == m.iteration and
          m.phase in ("rollout","update","evaluate") and
          (m.iteration < end or m.phase == "rollout"), "wrong manifest")
    if arm == "wide4" and (m.iteration,m.phase) == (0,"rollout"):
        result = import_first(load("shared8"),cfg)
        check(result["shared"] == 128, "shared sample budget")
        print("INSTALLED_SHARED",result["shared"],flush=True)
    if m.iteration:
        prev = "shared8" if m.iteration == start else arm
        check(Path(m.current_adapter) == evidence.location(prev,m.iteration-1)/"adapter", "current model path")
    else:
        check(m.current_adapter == cfg.initial_adapter, "wrong initialization")
    if m.phase == "update":
        pt.verify_rollout(cfg,m)
    if m.phase == "evaluate":
        evidence.audit_update(arm,m.iteration,evidence.location(arm,m.iteration))
    print("CHECKPOINT_OK",arm,m.iteration,m.phase,flush=True)


def phase(arm, i, operation, mode):
    gpu = None
    if mode != "close":
        import torch
        gpu = devices.verify_worker(torch)
    else:
        check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU finalizer required")
    from research.minimal_env import rl_train as rt
    from psse_env.rl.train import parse_shard
    cfg = load(arm)
    spec = read(ROOT/"protocol.json")
    start,end = RANGES[arm]
    m = rt.load_manifest(cfg)
    check(start <= i < end and (m.iteration,m.phase) == (i,operation), "cursor changed")
    d = rt.iteration_dir(cfg,i)
    check(not d.is_symlink() and d.resolve().parent == Path(cfg.output_dir).resolve(), "unsafe run directory")
    if i:
        last_arm = "shared8" if i == start else arm
        prior = read(evidence.report_path(last_arm,i-1))
        check(prior["update"]["model"] == sha(Path(m.current_adapter)/"adapter_model.safetensors"),
              "current adapter changed")
        if operation == "update":
            check(prior["update"]["optimizer"] == sha(rt.iteration_dir(cfg,i-1)/"optimizer.pt"),
                  "Adam state changed")
    if mode == "close":
        check(operation in ("rollout","evaluate"), "wrong CPU phase")
        is_eval = operation == "evaluate"
        path = d/("evaluation/episodes" if is_eval else "trajectories/groups")
        keys = spec["dev"] if is_eval else spec["draws"][arm][i]
        check(set(keys) == {f.stem for f in path.glob("*.json" if is_eval else "*.jsonl")},
              "partial shards cannot advance the cursor")
    if operation == "update":
        check(mode == "single" and read(d/"roots.json") == spec["draws"][arm][i],
              "unsharded update requires exact group order")
    else:
        check(mode != "single", "invalid collection mode")
    shard = None if mode in ("close","single") else parse_shard(mode)
    with l40s.guard(gpu, arm, i, operation):
        result = rt.run_phase(cfg, operation, shard=shard, progress=rt._print_progress)
    if operation == "update":
        check(result["integrity"]["ok"] and result["optimizer"]["steps_after"] == steps(i), "update integrity")
        evidence.audit_update(arm,i,d)
    elif operation == "rollout" and mode == "close":
        evidence.audit_groups(arm,i,d,spec["draws"][arm][i])


def cpu(*args):
    subprocess.run(BASE + list(map(str,args)),env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)


def collect(gpus,arm,i,op):
    check(op in ("rollout","update","evaluate") and len(gpus)==1, "one GPU required")
    args = BASE+["phase",arm,str(i),op]
    single = op == "update"
    label = f"{arm}-{i}-{op}"
    only_one = single or l40s.is_l40s(gpus[0].name)
    try:
        devices.shards(gpus, lambda j,n:args+["single" if single else f"{j}/{n}"],
                       env={"GR_MAX_WORKERS_PER_GPU":"1"} if only_one else None,
                       log_dir=ROOT/"logs",label=label)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == l40s.EXIT and l40s.is_l40s(gpus[0].name):
            raise SystemExit(l40s.EXIT) from exc
        raise
    if not single:
        cpu("phase",arm,i,op,"close")
    expected = dict(rollout=(i,"update"),update=(i,"evaluate"),evaluate=(i+1,"rollout"))[op]
    check(cursor(arm) == expected, "phase did not advance")


def run(arm):
    start, end = RANGES[arm]
    gpus = devices.reserve(1)
    cpu("boot",arm)
    verified = start
    asked = False
    while True:
        i, op = cursor(arm)
        check(start <= i <= end, "out of range")
        while verified < i:
            if not evidence.report_path(arm,verified).is_file():
                evidence.audit_round(arm,verified)
            evidence.accepted(arm,verified)
            evidence.pairing(arm,verified)
            verified += 1
        # Let S1-wide collect as soon as the first shared rollout has been sealed.
        # The CPU accounting job repeats the idempotent release if needed.
        if arm == "shared8" and (i or op != "rollout") and not asked:
            requested = subprocess.run([sys.executable,"-B",str(HERE/"submit.py"),"wide",
                                        os.environ["SLURM_JOB_ID"],sha(ROOT/"protocol.json")])
            print("WIDE_RELEASE_STATUS",requested.returncode,flush=True)
            asked = True
        if i == end:
            check(op == "rollout", "not fully evaluated")
            break
        print(time.strftime("%F %T"),"begin",arm,i,op,flush=True)
        collect(gpus,arm,i,op)
        print(time.strftime("%F %T"),"end",arm,i,op,flush=True)
    receipt = dict(arm=arm, ready=end, protocol=sha(ROOT/"protocol.json"),
                   reports=[evidence.accepted(arm,j) for j in range(start,end)])
    save(ROOT/"reports"/arm/"complete.json",receipt)
    print("ARM_COMPLETE",arm,steps(end-1),flush=True)


if __name__ == "__main__":
    op,arm,*args = sys.argv[1:]
    if op == "run":
        run(arm)
    elif op == "boot":
        boot(arm)
    elif op == "phase":
        phase(arm,int(args[0]),*args[1:])
    else:
        raise ValueError(op)
