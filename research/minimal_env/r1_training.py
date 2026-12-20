"""Bounded R1 interventions and durable scalar-margin supervision."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from psse_env.minimal.actions import CORRECTION_TOOLS, FINISH, UNDO
from psse_env.minimal.forks import ARGUMENTS_BEAM, ARGUMENTS_GIVEN, ARGUMENTS_GREEDY, ForkStore
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.recovery_margin import VERSION, THRESHOLD, MARGIN, RATIO, MarginUpdate, terms
from psse_env.rl.train import iteration_dir
from research.minimal_env import paired_training as pt
from research.minimal_env.scalar_groups import build_groups


class RecoveryPlanner:
    """Probe the first two decisions after an attempted repair or rollback.

    The prefix includes execution feedback but no terminal labels. A model
    that stops before any repair also gets a challenge at that stop.
    """
    def __init__(self):
        self.visits = 0

    def visit(self, obs, own):
        if self.visits >= 2 or not isinstance(own, dict):
            return False
        history = obs["history"]
        last = (history[-1].get("action") or {}) if history else {}
        if last.get("tool") not in (*CORRECTION_TOOLS, UNDO) and own.get("tool") != FINISH:
            return False
        self.visits += 1
        return True

    def select(self, obs, own, plan):
        # Keep only one spelling per undo destination. Tool arguments for other
        # interventions are inferred by the policy, without any target list.
        selected = []
        current = obs["current_version"]
        parent = next(v["parent"] for v in obs["versions"] if v["version"] == current)
        if parent is not None and own["tool"] != UNDO:
            action = {"tool": UNDO, "arguments": {"version": parent}}
            selected.append((UNDO, ARGUMENTS_GIVEN, None, None, action, None))
        beam = [p for p in plan if p[1] == ARGUMENTS_BEAM and p[0] in CORRECTION_TOOLS]
        if beam:
            selected.append(beam[0])
        finish = [p for p in plan if p[0] == FINISH and p[4]
                  and p[4]["arguments"].get("outcome") == "resolved"]
        forced = [p for p in plan if p[0] in CORRECTION_TOOLS and p[1] == ARGUMENTS_GREEDY
                  and not any(x[0] == p[0] for x in selected)]
        # Give the policy both a fresh repair and the option to keep the current
        # version. A stop with no previous edit tests all three repair families.
        ordered = (finish + forced) if current and not beam else (forced[:1] + finish + forced[1:])
        return (selected + ordered)[:3]


def labels(groups):
    """Ignore failures without a remedy and successful ties. No soft imitation."""
    result = []
    for g in groups:
        if min(g.returns) < THRESHOLD <= max(g.returns):
            result.append(g)
    return result


def calibration(config, iteration, out, fingerprint):
    path = Path(config.output_dir) / "r1_calibration.json"
    run = pt.digest([VERSION, config.as_dict(), RATIO, MARGIN])
    def load():
        if not path.exists():
            return None
        rec = pt._read(path)
        if (rec["run"] != run or not 0 <= rec["iteration"] <= iteration
                or (rec["iteration"] == iteration and rec["frozen"] != fingerprint)
                or not all(math.isfinite(rec[k]) and rec[k] > 0. for k in ("base", "aux", "initial"))
                or rec["initial"] != RATIO * rec["base"] / rec["aux"]):
            raise IntegrityError("R1 calibration identity or coefficient changed")
        return rec["initial"]

    def freeze(value, index, b, c):
        pt._save(path, dict(run=run, iteration=iteration, frozen=fingerprint, chunk=index,
                           initial=value, base=b, aux=c), immutable=True)
        return load()

    expected = []
    if iteration:
        previous = iteration_dir(config, iteration-1)
        steps = json.loads((previous / "update_report.json").read_bytes())["update"]["auxiliary"]["steps"]
        expected.extend(steps)
    state = out / "update_checkpoint" / "state.json"
    if state.exists():
        expected.extend(json.loads(state.read_bytes())["auxiliary_steps"])
    saved = load()
    for step in expected:
        initial = step["result"]["initial_multiplier"]
        if initial is not None and initial != saved:
            raise IntegrityError("missing or changed R1 calibration from an earlier step")
    return load, freeze


def prepare_margin(config, manifest, model, roots, identity, *, resuming, **render):
    """Use the same audited full-action tokenizer, scalar records and sampler as G-R."""
    out = iteration_dir(config, manifest.iteration)
    batch = pt._read(out / "paired_batch.json")
    if manifest.iteration == 0:
        initial = Path(config.scalar_training["first_batch_from"]) / "iteration_000"
        a = pt._read(initial / "paired_batch.json")
        files = {k: v for k,v in batch["files"].items() if k.startswith("trajectories/")}
        if files != a["files"] or len(files) != len(roots):
            raise IntegrityError("R1 initial trajectories differ from A")
    cache = pt.FrozenScores(out / "r1_scores.json", identity, model, readonly=resuming)
    training = model.training
    model.eval()
    try:
        groups, selection = build_groups(ForkStore(out / "forks"), roots=roots, score=cache,
                                         max_length=config.max_length, threshold=THRESHOLD, **render)
        cache.flush()
    finally:
        model.train(training)
    active = labels(groups)
    records = []
    for g in active:
        records.append(dict(root=g.root, state=g.state, kind=g.kind, returns=g.returns,
                            old_scores=g.old_logps, initial=terms(g.returns, g.old_logps),
                            tensor_digest=pt.digest(g.record())))
    frozen = dict(version=VERSION, batch=identity, score_hash=pt.digest(cache.scores),
                  threshold=THRESHOLD, margin=MARGIN, ratio=RATIO, groups=records, selection=selection)
    path = out / "r1_targets.json"
    if resuming and not path.is_file():
        raise IntegrityError("missing R1 target receipt during resume")
    pt._save(path, frozen, immutable=True)
    fingerprint = pt.digest(frozen)
    read, save = calibration(config, manifest.iteration, out, fingerprint)
    updater = MarginUpdate(roots, active, identity=fingerprint, read_initial=read, save_initial=save)
    return updater, dict(arm="R1-B", version=VERSION, batch=identity, frozen=fingerprint,
                         threshold=THRESHOLD, counts=dict(updater.counts),
                         state_counts=dict(Counter(g.kind for g in active)), excluded=selection["excluded"],
                         same_side_excluded=len(groups)-len(active), selection=selection["counts"])
