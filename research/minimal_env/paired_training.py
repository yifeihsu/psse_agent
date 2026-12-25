"""Opt-in experiment plumbing for the minimal driver.

The first batch may be imported from E. All later calls are collected by
the current arm. The frozen score cache is keyed on the *rendered* tensors.
On update resume a missing frozen score is fatal: the loaded model may
already be a partially updated student.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from psse_env.minimal.forks import ForkStore
from psse_env.rl.checkpoint_files import publish
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.rollout import TrajectoryStore, sample_seed, scenario_root
from psse_env.rl.train import OPTIMIZER_FILE, iteration_dir

CONTRACT = "minimal_paired_v1"


@dataclass(frozen=True)
class Settings:
    arm: str
    eta: float = 0.5
    kappa: float = math.log(2)
    # Directory of E's run (not its config or its iteration directory).
    first_batch_from: str | None = None
    # For controlled ablations. Otherwise use first-batch norm calibration.
    weights: dict[str, float] | None = None


def settings(config) -> Settings:
    try:
        s = Settings(**config.counterfactual)
    except TypeError as exc:
        raise ValueError(f"invalid counterfactual configuration: {exc}") from exc
    if s.arm not in ("A", "D", "E", "G"):
        raise ValueError("counterfactual.arm must be A, D, E or G")
    for name in ("eta", "kappa"):
        v = getattr(s, name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0 < v < math.inf):
            raise ValueError(f"counterfactual.{name} must be finite and positive")
    if s.first_batch_from is not None:
        if not isinstance(s.first_batch_from, str) or not s.first_batch_from.strip() or s.arm == "E":
            raise ValueError("first_batch_from must name E's output directory for A, D or G")
        if Path(s.first_batch_from).resolve() == Path(config.output_dir).resolve():
            raise ValueError("first_batch_from cannot be this run")
    if s.weights is not None:
        if (
            s.arm == "A"
            or s.first_batch_from
            or not isinstance(s.weights, dict)
            or set(s.weights) != {"lambda_I", "lambda_P"}
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not (0 <= v < math.inf)
                for v in s.weights.values()
            )
            or (s.arm != "G" and s.weights["lambda_P"])
        ):
            raise ValueError("explicit weights require a standalone D/E/G arm, with lambda_P zero outside G")
    forks = config.fork_settings()
    if forks.enabled != (s.arm != "A"):
        raise ValueError("enable fork collection for D/E/G only")
    if forks.enabled and (
        not forks.save_all_observations
        or forks.skip_unbeatable_cases
        or forks.deterrence_weight
        or forks.earlier_beam_rows
        or forks.min_target_return is not None
    ):
        raise ValueError(
            "paired forks require save_all_observations and no legacy skip, floor, early rows or deterrence"
        )
    if config.focus_settings().examples or config.update_settings(0).chunk_by != "group":
        raise ValueError("paired runs require group chunks and no demonstrations")
    if config.temperature != 1 or config.advantage_method != "grpo" or config.advantage_scale != "none":
        raise ValueError("paired runs use temperature 1 and unscaled GRPO")
    return s


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _adapter(directory: str) -> dict:
    d = Path(directory)
    files = {
        p.name: _file(p)
        for p in sorted(d.iterdir())
        if p.is_file() and (p.suffix in (".safetensors", ".bin", ".pt") or p.name == "adapter_config.json")
    }
    if not files:
        raise IntegrityError(f"no adapter files at {d}")
    return files


def _read(path: Path) -> dict:
    if not path.is_file():
        raise IntegrityError(f"missing paired training record: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.pop("sha256", None) != digest(payload):
        raise IntegrityError(f"paired training checksum mismatch: {path}")
    return payload


def _save(path: Path, obj: dict, *, immutable=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({**obj, "sha256": digest(obj)}, sort_keys=True, allow_nan=False), encoding="utf-8")
    try:
        if immutable:
            # Multiple rollout shards may concurrently publish the same identity.
            try:
                os.link(tmp, path)
            except FileExistsError:
                if digest(_read(path)) != digest(obj):
                    raise IntegrityError(f"paired inputs changed: {path}")
        else:
            publish(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def bind_run(config) -> None:
    """Prevent switching arms mid-run or taking a legacy manifest as a paired run."""
    folder = Path(config.output_dir)
    marker = folder / "paired_config.json"
    if not (config.counterfactual or config.scalar_training):
        if marker.exists():
            raise IntegrityError("cannot use a paired output directory with a legacy configuration")
        return
    if not marker.exists() and ((folder / "manifest.json").exists() or (folder / "iteration_000").exists()):
        raise IntegrityError("paired training needs a new output directory or an existing paired run")
    _save(marker, {"contract": CONTRACT, "config": config.as_dict()}, immutable=True)


def _paths(folder, root, forks):
    yield TrajectoryStore(folder / "trajectories")._path(root)
    if forks:
        yield ForkStore(folder / "forks")._path(root)


def _fingerprint(config, manifest):
    # Pairing is meaningful only for identical models, draws, prompts, rewards and base updates.
    common = config.as_dict()
    if config.scalar_training:
        scalar = asdict(_protocol(config))
        for key in ("arm", "first_batch_from", "weights", "improve_ratio"):
            scalar.pop(key)
        # Keep the original A/G-R batch fingerprints byte-compatible.
        if scalar["ordered_draws"] is None:
            scalar.pop("ordered_draws")
        if scalar["historical_pool"] is None:
            scalar.pop("historical_pool")
            scalar.pop("historical_pool_sha256")
        common["scalar_training"] = scalar
        common["initial_returns_digest"] = _file(Path(scalar["initial_returns"]))
    for key in ("output_dir", "counterfactual", "forks"):
        common.pop(key)
    return digest(
        dict(
            contract=CONTRACT,
            common=common,
            base=config.base_model,
            revision=config.base_revision,
            weights=_adapter(manifest.current_adapter),
            iteration=manifest.iteration,
        )
    )


def _protocol(config):
    if config.scalar_training:
        from research.minimal_env.scalar_training import settings as scalar_settings

        return scalar_settings(config)
    return settings(config)


def prepare_rollout(config, manifest, drawn, mine):
    s = _protocol(config)
    out = iteration_dir(config, manifest.iteration)
    roots = [scenario_root(x) for x in drawn]
    if not roots or len(set(roots)) != len(roots):
        raise IntegrityError("empty or duplicate paired roots")
    proposals = asdict(config.fork_settings())
    if not config.scalar_training:
        proposals.pop("scalar_only", None)
    context = dict(
        arm=s.arm,
        common=_fingerprint(config, manifest),
        roots=roots,
        cases=digest([r["execution"] for r in drawn] if config.scalar_training else drawn),
        proposals=proposals,
        eta=s.eta,
    )
    _save(out / "paired_context.json", context, immutable=True)
    if config.scalar_training:
        _save(
            Path(config.output_dir) / "scalar_index_pin.json", {"index": _file(Path(s.initial_returns))}, immutable=True
        )
        for case in mine:
            for path in _paths(out, scenario_root(case), s.arm != "A"):
                recover_member(out, path)
    if manifest.iteration or not s.first_batch_from:
        return
    src = Path(s.first_batch_from) / "iteration_000"
    first = _read(src / "paired_batch.json")
    base = first["context"]
    source_arm = "A" if config.scalar_training else "E"
    copy_forks = not config.scalar_training and s.arm != "A"
    if (
        base["arm"] != source_arm
        or any(base[k] != context[k] for k in ("common", "roots", "cases"))
        or (copy_forks and any(base[k] != context[k] for k in ("proposals", "eta")))
    ):
        raise IntegrityError(f"{source_arm} first batch does not match the requested starting model, cases or settings")
    for case in mine:
        for dst in _paths(out, scenario_root(case), copy_forks):
            name = dst.relative_to(out).as_posix()
            expected = first["files"][name]
            if dst.exists():
                if _file(dst) != expected:
                    raise IntegrityError(f"existing first batch differs from {source_arm}: {name}")
                if config.scalar_training:
                    bind_member(out, dst)
                continue
            data = (src / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise IntegrityError(f"changed {source_arm} batch file: {name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
            tmp.write_bytes(data)
            publish(tmp, dst)
            if config.scalar_training:
                bind_member(out, dst)


def recover_member(out, path):
    """A crash between writing a file and its receipt must trigger recollection."""
    receipt = out / "provenance" / path.relative_to(out).with_suffix(".json")
    if receipt.exists():
        bind_member(out, path, verify=True)
    elif path.is_file():
        if out.resolve() not in path.resolve().parents:
            raise IntegrityError(f"unbound file outside the current rollout: {path}")
        # Keep the orphan outside the store's glob. Never bless it as this policy's output.
        path.rename(path.with_name(path.name + ".unsealed-" + uuid.uuid4().hex))


def bind_member(out, path, *, verify=False):
    """Bind a scalar file at collection/import time, before a shard or optimizer can reuse it."""
    relative = path.relative_to(out)
    receipt = out / "provenance" / relative.with_suffix(".json")
    expected = dict(context=digest(_read(out / "paired_context.json")), file=_file(path))
    if verify:
        if _read(receipt) != expected:
            raise IntegrityError(f"stale or changed scalar rollout: {relative}")
    else:
        _save(receipt, expected, immutable=True)


def _batch(config, manifest):
    out = iteration_dir(config, manifest.iteration)
    c = _read(out / "paired_context.json")
    if c["common"] != _fingerprint(config, manifest) or c["arm"] != _protocol(config).arm:
        raise IntegrityError("paired rollout identity changed")
    roots = json.loads((out / "roots.json").read_text(encoding="utf-8"))
    store = TrajectoryStore(out / "trajectories")
    if roots != c["roots"] or sorted(roots) != sorted(store.roots()):
        raise IntegrityError("paired root schedule differs from the stored trajectories")
    names = {}
    for root in roots:
        trajectories = store.read_group(root)
        if config.scalar_training:
            from research.minimal_env.scalar_training import validate_trajectory

            raw = [
                json.loads(line) for line in store._path(root).read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            if raw != [t.as_dict() for t in trajectories]:
                raise IntegrityError("unknown or altered scalar trajectory fields")
            for trajectory in trajectories:
                validate_trajectory(trajectory)
        if sorted(t.sample_index for t in trajectories) != list(range(config.samples_per_root)) or any(
            t.root != root
            or not t.pairing_ok
            or t.episode_seed != sample_seed(config.seed + manifest.iteration, root, t.sample_index)
            for t in trajectories
        ):
            raise IntegrityError(f"incomplete or mismatched paired samples: {root}")
        if c["arm"] != "A":
            payload = ForkStore(out / "forks").read(root)
            if config.scalar_training:
                from psse_env.minimal.scalar_records import validate_payload

                validate_payload(payload)
            record = payload["record"]
            adapter = record.get("continuation_policy", {}).get("adapter_snapshot_path")
            if adapter and Path(adapter).resolve() != Path(manifest.current_adapter).resolve():
                raise IntegrityError(f"wrong greedy continuation adapter for {root}")
        for path in _paths(out, root, c["arm"] != "A"):
            if config.scalar_training:
                bind_member(out, path, verify=True)
            names[path.relative_to(out).as_posix()] = _file(path)
    return {"context": c, "files": names}


def seal_rollout(config, manifest):
    batch = _batch(config, manifest)
    _save(iteration_dir(config, manifest.iteration) / "paired_batch.json", batch, immutable=True)
    return digest(batch)


def verify_rollout(config, manifest):
    out = iteration_dir(config, manifest.iteration)
    if _read(out / "paired_batch.json") != _batch(config, manifest):
        raise IntegrityError("paired training files changed after rollout")


def verify_optimizer(config, iteration, carried, state_steps):
    """Do not silently fall back to earlier Adam moments after losing a file."""
    for i in range(iteration - 1, -1, -1):
        folder = iteration_dir(config, i)
        report = json.loads((folder / "update_report.json").read_text(encoding="utf-8"))
        if report["update"] is not None:
            if carried != folder / OPTIMIZER_FILE or state_steps != report["optimizer"]["steps_after"]:
                raise IntegrityError(f"missing or mismatched paired optimizer from iteration {i}")
            return
    if carried is not None:
        raise IntegrityError("unexpected optimizer before the first paired step")


class FrozenScores:
    """Cache sequence sums before optimizer step one, including interrupted preparation."""

    def __init__(self, path, identity, model, *, readonly, initial=None):
        self.path, self.identity, self.model, self.readonly = path, identity, model, readonly
        if path.exists():
            payload = _read(path)
            if payload["identity"] != identity:
                raise IntegrityError("frozen scorer identity changed")
            self.scores = payload["scores"]
        elif readonly:
            raise IntegrityError("missing frozen scores on resume")
        else:
            self.scores = dict(initial or {})
        self.pending = 0

    def flush(self):
        if not self.readonly:
            _save(self.path, dict(identity=self.identity, scores=self.scores))
        self.pending = 0

    def __call__(self, row):
        key = digest([row.model_record(), row.completion_tokens])
        if key not in self.scores:
            if self.readonly:
                raise IntegrityError("cannot rescore a frozen candidate with a resumed student")
            import torch
            from psse_env.rl.update import completion_logprobs

            with torch.no_grad():
                score = float(completion_logprobs(self.model, row).float().sum().item())
            if not math.isfinite(score):
                raise IntegrityError("nonfinite frozen log probability")
            self.scores[key] = score
            self.pending += 1
            if self.pending >= 16:
                self.flush()
        return self.scores[key]


def _correction_digest(groups):
    """D/E/G must differ only in the target on the imported repair positions."""
    from dataclasses import replace

    return digest([digest(replace(g, kind="soft").record()) for g in groups if g.kind != "protect"])


def prepare_update(config, manifest, model, *, render_prompt, prompt_token_ids, render_target, side_inputs, resuming):
    from psse_env.rl.counterfactual import CounterfactualUpdate, read_calibration
    from research.minimal_env.counterfactual_groups import build_groups

    s = settings(config)
    out = iteration_dir(config, manifest.iteration)
    batch = _read(out / "paired_batch.json")
    roots = batch["context"]["roots"]
    identity = digest(batch)
    calibration_id = digest(config.as_dict())
    calibration = Path(config.output_dir) / "calibration.json"
    groups, selection = [], {}
    shared_i = None
    if s.arm != "A":
        initial, expected = None, None
        if s.first_batch_from:
            # Copy the coefficient into the first frozen record. Later iterations
            # depend only on this run's own artifacts, never on E's new policy.
            if manifest.iteration:
                shared_i = read_calibration(calibration)["shared_lambda_i"]
                if shared_i is None:
                    raise IntegrityError("missing shared E coefficient")
            else:
                src = Path(s.first_batch_from) / "iteration_000"
                report = json.loads((src / "update_report.json").read_text(encoding="utf-8"))
                if not report["integrity"]["ok"] or not report["integrity"]["applied"]:
                    raise IntegrityError("E must finish its first update successfully before D/G")
                teacher = report["counterfactual"]
                original = _read(src / "paired_batch.json")
                if teacher["arm"] != "E" or teacher["batch"] != digest(original) or original["files"] != batch["files"]:
                    raise IntegrityError("E update does not describe this first batch")
                cache = _read(src / "frozen_scores.json")
                if cache["identity"] != teacher["batch"] or digest(cache["scores"]) != teacher["scores_digest"]:
                    raise IntegrityError("E frozen scores changed")
                shared_i = teacher["weights"]["lambda_I"]
                calibration_e = read_calibration(src.parent / "calibration.json")
                if (
                    calibration_e["arm"] != "E"
                    or calibration_e["weights"] != teacher["weights"]
                    or calibration_e["initial_digest"] != report["update"]["auxiliary"]["digest"]
                ):
                    raise IntegrityError("E calibration disagrees with its first update")
                expected = teacher["correction_digest"]
                initial = cache["scores"]

        scores = FrozenScores(out / "frozen_scores.json", identity, model, readonly=resuming, initial=initial)
        # Before any update the loaded adapter is the rollout policy. On a
        # resumed update only verified, cached full-call sums are accessible.
        training = model.training
        model.eval()
        try:
            groups, selection = build_groups(
                ForkStore(out / "forks"),
                arm=s.arm,
                roots=roots,
                render_prompt=render_prompt,
                prompt_token_ids=prompt_token_ids,
                render_target=render_target,
                score=scores,
                max_length=config.max_length,
                required_side_inputs=side_inputs,
                eta=s.eta,
                kappa=s.kappa,
            )
            scores.flush()
        finally:
            model.train(training)
        if expected is not None and _correction_digest(groups) != expected:
            raise IntegrityError("first-batch correction positions, labels or rendered tokens differ from E")
        # Persist compact target records with a full tensor hash. Re-rendering
        # must reproduce them exactly, even after an interrupted optimizer step.
        targets = []
        for g in groups:
            record = g.record()
            checksum = digest(record)
            del record["rows"]
            targets.append(dict(record, tensor_record_digest=checksum))
        frozen = dict(
            batch=identity,
            selection=selection,
            groups=targets,
            shared_lambda_i=shared_i,
            scores_digest=digest(scores.scores),
        )
        path = out / "frozen_targets.json"
        if resuming and not path.exists():
            raise IntegrityError("missing frozen candidate targets on resume")
        _save(path, frozen, immutable=True)

    auxiliary = CounterfactualUpdate(
        roots,
        groups,
        arm=s.arm,
        weights=s.weights,
        calibration_path=calibration,
        identity=identity,
        calibration_identity=calibration_id,
        allow_calibration=manifest.iteration == 0,
        shared_lambda_i=shared_i,
    )
    details = dict(
        arm=s.arm,
        batch=identity,
        correction_digest=_correction_digest(groups),
        scores_digest=digest(scores.scores) if s.arm != "A" else None,
        counts=auxiliary.counts,
        selection=selection.get("counts", {}),
        excluded=selection.get("excluded", {}),
        first_batch_from=s.first_batch_from if not manifest.iteration else None,
    )
    return auxiliary, details
