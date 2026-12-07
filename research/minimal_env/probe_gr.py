"""Compare an A or G-R student on the same frozen G-R training states.

Each decoded call is unrestricted. A matched call inherits only the archived
scalar return with the original continuation. This does not roll out the student.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from psse_env.minimal.forks import ForkStore, signature
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.scalar_counterfactual import group_terms
from psse_env.rl.train import iteration_dir
from psse_env.rl.update import completion_logprobs
from psse_env.sft.training import infer_required_side_input_names
from research.minimal_env import paired_training as paired, rl_train, scalar_training
from research.minimal_env.scalar_groups import build_groups


def _means(rows, keys):
    by_root = defaultdict(list)
    for row in rows:
        by_root[row["root"]].append(row)
    return {
        "states": len(rows),
        "roots": len(by_root),
        "per_state": {k: mean(row[k] for row in rows) if rows else None for k in keys},
        "per_root": {
            k: mean(mean(row[k] for row in items) for items in by_root.values()) if rows else None for k in keys
        },
    }


def summarize(rows):
    inside = [r for r in rows if not r["outside"]]
    return dict(
        changed=sum(r["changed"] for r in rows),
        outside=len(rows) - len(inside),
        changed_inside=sum(r["changed"] for r in inside),
        all_states=_means(
            rows,
            ("changed", "outside", "prior_ce", "student_ce", "prior_expected_return", "student_expected_return"),
        ),
        matched_only=_means(inside, ("original_return", "greedy_old_return", "paired_delta")),
    )


def probe(config, iteration, policy, model, *, render_prompt, prompt_token_ids, render_target, side_inputs):
    import torch

    cfg = scalar_training.settings(config)
    if cfg.arm != "G-R" or iteration < 0:
        raise ValueError("use the common G-R source configuration and a nonnegative iteration")
    out = iteration_dir(config, iteration)
    store = ForkStore(out / "forks")
    batch = paired._read(out / "paired_batch.json")
    frozen = paired._read(out / "frozen_targets.json")
    if batch["context"]["arm"] != "G-R" or frozen["batch"] != paired.digest(batch):
        raise IntegrityError("G-R probe batch differs from the frozen targets")
    roots = batch["context"]["roots"]
    for root in roots:
        path = store._path(root)
        if paired._file(path) != batch["files"].get(path.relative_to(out).as_posix()):
            raise IntegrityError(f"changed G-R fork file for {root}")
    scores = paired.FrozenScores(out / "frozen_scores.json", frozen["batch"], model, readonly=True)
    if paired.digest(scores.scores) != frozen["scores_digest"]:
        raise IntegrityError("G-R frozen candidate scores changed")
    groups, selection = build_groups(
        store,
        roots=roots,
        render_prompt=render_prompt,
        prompt_token_ids=prompt_token_ids,
        render_target=render_target,
        score=scores,
        max_length=config.max_length,
        required_side_inputs=side_inputs,
        eta=cfg.eta,
        threshold=cfg.threshold,
    )
    targets = []
    for group in groups:
        record = group.record()
        checksum = paired.digest(record)
        del record["rows"]
        targets.append(dict(record, tensor_record_digest=checksum))
    if paired.digest(selection) != paired.digest(frozen["selection"]) or paired.digest(targets) != paired.digest(
        frozen["groups"]
    ):
        raise IntegrityError("probe did not reproduce the original prompts, labels and candidate tensors")

    states = {(case["root"], s["state"]): s for case in selection["cases"] for s in case["states"]}
    rows = []
    current_root, observations = None, None
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for g, frozen_group in zip(groups, targets):
                if g.root != current_root:
                    observations = store.read(g.root)["observations"]
                    current_root = g.root
                metadata = states[g.root, g.state]
                # No candidate list, old score or return enters free generation.
                greedy = policy.act(observations[str(g.state)])
                generation = policy.last_generation or {}
                if (
                    generation.get("prompt_token_digest") != metadata["prompt_digest"]
                    or generation.get("forced_prefix_tokens", 0)
                    or (generation.get("generation") or {}).get("do_sample", False)
                ):
                    raise IntegrityError(f"{g.root}:{g.state}: expected unrestricted greedy decoding on the same prompt")
                indices = {signature(action): i for i, action in enumerate(metadata["actions"])}
                idx = indices.get(signature(greedy))
                old = group_terms(g, g.old_logps)
                student = group_terms(g, [float(completion_logprobs(model, row).sum()) for row in g.rows])
                rows.append(
                    dict(
                        root=g.root,
                        state=g.state,
                        kind=g.kind,
                        prompt_digest=metadata["prompt_digest"],
                        tensor_record_digest=frozen_group["tensor_record_digest"],
                        actions=metadata["actions"],
                        returns=list(g.returns),
                        prior=old["student"],
                        target=student["target"],
                        student=student["student"],
                        log_candidate_mass=student["log_candidate_mass"],
                        prior_ce=old["loss"],
                        student_ce=student["loss"],
                        prior_expected_return=math.fsum(p*v for p, v in zip(old["student"], g.returns)),
                        student_expected_return=math.fsum(p*v for p, v in zip(student["student"], g.returns)),
                        greedy=greedy,
                        greedy_index=idx,
                        changed=idx != 0,
                        outside=idx is None,
                        original_return=g.returns[0],
                        greedy_old_return=g.returns[idx] if idx is not None else None,
                        paired_delta=g.returns[idx]-g.returns[0] if idx is not None else None,
                    )
                )
    finally:
        model.train(training)
    return dict(
        contract="minimal_gr_probe_v1",
        frozen_batch=frozen["batch"],
        frozen_targets_digest=paired.digest(frozen),
        iteration=iteration,
        interpretation=(
            "Training states only. CE and expected return normalize within the frozen candidate set. "
            "Matched free calls use the old continuation. Outside calls count as changes and have unknown returns. "
            "Matched means compare to the original on that same subset, which can vary by student. "
            "Per-root means weight contributing roots equally."
        ),
        summary={kind: summarize([r for r in rows if r["kind"] == kind]) for kind in ("improve", "preserve")},
        groups=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gr-config", type=Path, required=True, help="G-R source of frozen training states")
    parser.add_argument("--iteration", type=int, default=0, help="zero-based G-R collection round")
    parser.add_argument("--adapter", required=True, help="A or G-R student adapter directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = rl_train.MinimalRLConfig.load(args.gr_config)
    rl_train.apply_prompt_limits(config)
    policy = rl_train.greedy_policy_factory(config, args.adapter)()
    model, processor = policy._bundle.model, policy._bundle.processor
    render, tokenize = rl_train.prompt_functions(config, args.adapter, processor)
    result = probe(
        config,
        args.iteration,
        policy,
        model,
        render_prompt=render,
        prompt_token_ids=tokenize,
        render_target=rl_train.target_function(config, args.adapter, processor),
        side_inputs=infer_required_side_input_names(model, processor, config.base_model),
    )
    paired._save(args.output, dict(result, adapter=args.adapter, adapter_files=paired._adapter(args.adapter)))


if __name__ == "__main__":
    main()
