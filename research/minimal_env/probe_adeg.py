"""Score any student on G's frozen training positions, including unconstrained greedy calls.

The old branch endpoints below are labels for one intervention with the old
continuation. They do not evaluate the new policy's own trajectory. Use the
separate greedy development evaluation for that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from psse_env.minimal.forks import ForkStore, signature
from psse_env.rl.counterfactual import group_terms
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.train import iteration_dir
from psse_env.rl.update import completion_logprobs
from psse_env.sft.training import infer_required_side_input_names
from research.minimal_env import paired_training as paired, rl_train
from research.minimal_env.counterfactual_groups import build_groups


def probe(config, iteration, policy, model, *, render_prompt, prompt_token_ids, render_target, side_inputs):
    import torch

    cfg = paired.settings(config)
    if cfg.arm != "G":
        raise ValueError("use G as the common source of both groups")
    out = iteration_dir(config, iteration)
    store = ForkStore(out / "forks")
    batch = paired._read(out / "paired_batch.json")
    frozen = paired._read(out / "frozen_targets.json")
    if frozen["batch"] != paired.digest(batch):
        raise IntegrityError("probe batch differs from the frozen targets")
    scores = paired.FrozenScores(out / "frozen_scores.json", frozen["batch"], model, readonly=True)
    if paired.digest(scores.scores) != frozen["scores_digest"]:
        raise IntegrityError("the old score cache changed")
    groups, selection = build_groups(
        store,
        arm="G",
        roots=batch["context"]["roots"],
        render_prompt=render_prompt,
        prompt_token_ids=prompt_token_ids,
        render_target=render_target,
        score=scores,
        max_length=config.max_length,
        required_side_inputs=side_inputs,
        eta=cfg.eta,
        kappa=cfg.kappa,
    )
    if paired.digest(selection) != paired.digest(frozen["selection"]) or [
        paired.digest(g.record()) for g in groups
    ] != [x["tensor_record_digest"] for x in frozen["groups"]]:
        raise IntegrityError("probe failed to reproduce the original positions and token sequences")
    cases = {c["root"]: c for c in selection["cases"]}
    rows = []
    model.eval()
    for group in groups:
        meta = next(s for s in cases[group.root]["states"] if s["state"] == group.state)
        actions = list(map(signature, meta["actions"]))
        obs = store.read(group.root)["observations"][str(group.state)]
        # Only the pre-action observation enters decoding, never a candidate list or endpoint.
        greedy = policy.act(obs)
        idx = actions.index(signature(greedy)) if signature(greedy) in actions else None
        with torch.no_grad():
            logps = [float(completion_logprobs(model, row).float().sum().item()) for row in group.rows]
        rows.append(
            dict(
                **group_terms(group, logps),
                greedy=greedy,
                greedy_index=idx,
                outside=idx is None,
                keeps_original=idx == 0,
                old_endpoint_solved=group.solved[idx] if idx is not None else None,
            )
        )
    summary = {}
    for label, kind in (("correction", "soft"), ("protection", "protect")):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            summary[label] = dict(
                groups=len(sub),
                outside=sum(r["outside"] for r in sub),
                keeps_original=sum(r["keeps_original"] for r in sub),
                matches_old_success=sum(r["old_endpoint_solved"] is True for r in sub),
                top_old_success=sum(r["top_solved"] for r in sub),
                old_failure_mass=mean(r["old_failure_mass"] for r in sub),
                student_failure_mass=mean(r["failure_mass"] for r in sub),
                mean_loss=mean(r["loss"] for r in sub),
            )
    return dict(
        contract="minimal_adeg_probe_v1",
        frozen_batch=frozen["batch"],
        iteration=iteration,
        interpretation="Training prompts and old suffix labels only. Outside actions have unknown endpoints.",
        summary=summary,
        groups=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g-config", type=Path, required=True)
    p.add_argument("--iteration", type=int, default=0, help="zero-based G position collection round")
    p.add_argument("--adapter", required=True, help="student adapter to inspect")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    config = rl_train.MinimalRLConfig.load(args.g_config)
    rl_train.apply_prompt_limits(config)
    policy = rl_train.greedy_policy_factory(config, args.adapter)()
    model, proc = policy._bundle.model, policy._bundle.processor
    render, tokenize = rl_train.prompt_functions(config, args.adapter, proc)
    result = probe(
        config,
        args.iteration,
        policy,
        model,
        render_prompt=render,
        prompt_token_ids=tokenize,
        render_target=rl_train.target_function(config, args.adapter, proc),
        side_inputs=infer_required_side_input_names(model, proc, config.base_model),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(result, adapter=args.adapter), indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
