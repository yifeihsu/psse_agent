"""Only these two explicit, verifiable handoffs share training artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

from design import check, read, save, sha, rid
from psse_env.rl.rollout import TrajectoryStore
from research.minimal_env import paired_training as pt, rl_train as rt, scalar_training as st


def core(cfg):
    data = cfg.as_dict()
    for k in ("output_dir", "samples_per_root"):
        data.pop(k)
    for k in ("low_per_iteration", "high_per_iteration", "ordered_draws"):
        data["scalar_training"].pop(k)
    return data


def compatible(src, dest):
    check(st.settings(src).arm == st.settings(dest).arm == "A" and core(src) == core(dest),
          "different adapter, seed, model, objective or data")
    check(Path(src.output_dir).resolve() != Path(dest.output_dir).resolve(), "same output")
    pt.bind_run(src)
    pt.bind_run(dest)


def import_first(src, dest):
    """Install only indices 0..3 for the shared roots before starting any wide worker."""
    compatible(src, dest)
    m = rt.load_manifest(dest)
    check(m.iteration == 0 and m.phase == "rollout" and m.current_adapter == src.initial_adapter, "late import")
    k = dest.samples_per_root
    check((src.samples_per_root, k) == (8, 4), "wrong S1 budget")
    source = rt.iteration_dir(src, 0)
    target = rt.iteration_dir(dest, 0)
    sm = SimpleNamespace(iteration=0, current_adapter=src.initial_adapter)
    pt.verify_rollout(src, sm)
    suite = rt.load_suite(src.training_suite)
    common, _ = st.draw(src, suite, 0)
    drawn, _ = st.draw(dest, suite, 0)
    check(len(drawn) == 2*len(common) and drawn[:len(common)] == common, "wrong overlap")
    src_batch = pt._read(source/"paired_batch.json")
    context = src_batch["context"]
    check(context["roots"] == list(map(rid, common)) and
          context["cases"] == pt.digest([x["execution"] for x in common]), "source roster mismatch")
    pt.prepare_rollout(dest, m, drawn, common)
    left = TrajectoryStore(source/"trajectories")
    right = TrajectoryStore(target/"trajectories")
    hashes = {}
    for case in common:
        key = rid(case)
        f, g = left._path(key), right._path(key)
        raw = f.read_bytes().splitlines(keepends=True)
        check(len(raw) == 8 and [json.loads(x)["sample_index"] for x in raw] == list(range(8)), "shuffled records")
        body = b"".join(raw[:k])
        if not g.is_file():
            g.parent.mkdir(parents=True, exist_ok=True)
            tmp = g.with_suffix(".import.tmp")
            tmp.write_bytes(body)
            tmp.replace(g)
        check(g.read_bytes() == body, "shared samples changed")
        pt.bind_member(target, g)
        hashes[key] = sha(g)
    result = dict(source=sha(source/"paired_batch.json"), indices=list(range(k)), shared=len(hashes)*k, hashes=hashes)
    save(target/"import.json", result)
    return result


def copy_once(src, dest):
    expected = sha(src)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(src, temp)
            check(sha(temp) == expected, "checkpoint changed while copying")
            os.replace(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
    check(sha(dest) == expected, "stale checkpoint copy")
    return expected


def inherit(src, dest, expected_steps=9):
    """Keep the two parent rounds canonical. Copy only Adam state and its required reports."""
    compatible(src, dest)
    check(src.samples_per_root == dest.samples_per_root == 8 and
          st.settings(src).ordered_draws == st.settings(dest).ordered_draws[:2], "different common path")
    old = Path(src.output_dir)
    new = Path(dest.output_dir)
    m = rt.load_manifest(src)
    check((m.iteration, m.phase) == (2, "rollout") and len(m.history) == 2 and
          Path(m.current_adapter) == rt.iteration_dir(src,1)/"adapter", "common checkpoint incomplete")
    files = {}
    for i in range(2):
        parent = rt.iteration_dir(src, i)
        child = rt.iteration_dir(dest, i)
        check(not child.is_symlink() and not (child/"trajectories").exists(), "unexpected branch activity")
        u = read(parent/"update_report.json")
        check(u["integrity"]["ok"] and u["optimizer"]["steps_after"] == (1 if not i else expected_steps)
              and read(parent/"roots.json") == st.settings(src).ordered_draws[i], "bad parent update")
        for filename in ("optimizer.pt", "update_report.json"):
            files[f"{i}/{filename}"] = copy_once(parent/filename, child/filename)
        files[f"{i}/evaluation.json"] = sha(parent/"evaluation.json")
    record = dict(source=str(old), parent_manifest=sha(old/"manifest.json"),
                  model=pt._adapter(m.current_adapter), step=expected_steps, files=files)
    save(new/"parent.json", record)
    if not (new/"manifest.json").exists():
        m.save(new/"manifest.json")
    current = rt.load_manifest(dest)
    check(current.iteration >= 2 and current.history[:2] == m.history, "incomplete inheritance")
    if current.iteration == 2:
        check(current.current_adapter == m.current_adapter, "wrong fork point")
        pt.verify_optimizer(dest, 2, rt._carried_optimizer_file(dest, 2), expected_steps)
    return record
