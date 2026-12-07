"""Offline replay of scalar state selection on Experiment 0 archives.

Run from the checkout with --raw <archive root containing c2_accuracy and
c2_from_control>, --scores <Experiment 0 scores directory>, and either
--processor <local original processor> or --tokenizer-files <Gemma tokenizer
directory>. Every included prompt digest and completion ID sequence must
match the 12B scoring archive. The model itself is not loaded.

These old batches used a different case sampler and skipped some refusal-loop
states. The original files do not record all generation-limit flags, forced
prefix IDs or rollout-time token hashes. We check natural ends as far as the
legacy records permit, require their canonical-prefix checks, and compare
re-rendered calls with scoring-time tokens. Missing original observations
or incomplete sets of scores exclude that state. This is a numerical replay
on historical proposals, never a source of trainable scalar records.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from psse_env.minimal.actions import OUTCOMES
from psse_env.minimal.env import OUTCOME_BUDGET
from psse_env.minimal.forks import ForkStore, signature, state_digest
from psse_env.minimal.scalar_records import validate_observation
from psse_env.rl.scalar_counterfactual import group_terms, scalar_role
from research.minimal_env.scalar_groups import candidates_at, exclusion, state_group

BATCHES = {
    "control0": (
        "c2_from_control/iteration_000",
        "control_noforks/iteration_014/adapter",
    ),
    "accuracy0": ("c2_accuracy/iteration_000", "c1_from_sft/iteration_002/adapter"),
    "accuracy1": ("c2_accuracy/iteration_001", "c2_accuracy/iteration_000/adapter"),
    "accuracy2": ("c2_accuracy/iteration_002", "c2_accuracy/iteration_001/adapter"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project(raw):
    """Explicit one-way legacy projection. Never copy class, audits or old row choices."""
    own = raw["own"]
    natural = (*OUTCOMES, OUTCOME_BUDGET)
    base = {
        "return": own["return"],
        "natural": own.get("outcome") in natural,
        "steps": [{"action": s["action"]} for s in own["steps"]],
    }
    branches = []
    for j, b in enumerate(raw["branches"]):
        if b["status"] != "ran":
            continue
        item = {
            key: b[key]
            for key in (
                "state",
                "status",
                "action",
                "arguments",
                "executed",
                "return",
                "noop",
                "beam_rank",
                "state_beam_rank",
                "drifted_at",
                "stopped_early",
                "generation_truncated",
            )
            if key in b
        }
        item.update(
            branch_index=j,
            noop=bool(b.get("noop")),
            natural=b.get("outcome") in natural,
            prefix_canonical=b.get(
                "prefix_canonical", not b.get("forced_prefix_tokens")
            ),
        )
        branches.append(item)
    return base, branches


def renderer(processor, tokenizer_files):
    from research.minimal_env import rl_train as rt

    config = rt.MinimalRLConfig(
        output_dir="unused",
        training_suite="unused",
        initial_adapter="unused",
        max_input_tokens=32768,
    )
    rt.apply_prompt_limits(config)
    hashes = {}
    if tokenizer_files:
        from transformers import PreTrainedTokenizerFast

        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            hashes[name] = hashlib.sha256(
                (tokenizer_files / name).read_bytes()
            ).hexdigest()
        cfg = json.loads((tokenizer_files / "tokenizer_config.json").read_bytes())
        proc = PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_files / "tokenizer.json"),
            chat_template=(tokenizer_files / "chat_template.jinja").read_text(
                encoding="utf-8"
            ),
            **{name: cfg[name] for name in ("bos_token", "eos_token", "pad_token")},
        )
    else:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(str(processor), local_files_only=True)
    render, tokens = rt.prompt_functions(config, config.initial_adapter, proc)
    return dict(
        render_prompt=render,
        prompt_token_ids=tokens,
        render_target=rt.target_function(config, config.initial_adapter, proc),
    ), hashes


def verify_state(case, t, observation, own, candidates, records, callbacks):
    """Use all candidates or reject the comparison. Never fill a missing score."""
    validate_observation(observation)
    sha = records[0]["prompt_sha256"]
    frozen = {}
    for c, s in zip(candidates, records):
        suffix = tuple(s["completion_ids"])
        require(
            signature(s["action"]) == signature(c["action"])
            and s["prompt_sha256"] == sha
            and s["observation_source"] == "saved",
            f"{case}:{t}: action or observation changed",
        )
        require(
            len(suffix) == len(s["token_logps"])
            and suffix not in frozen
            and math.isclose(math.fsum(s["token_logps"]), s["logp_sum"], abs_tol=1e-9),
            f"{case}:{t}: invalid completed sequence",
        )
        frozen[suffix] = s["logp_sum"]

    def score(row):
        return frozen[tuple(row.input_ids[-row.completion_tokens :])]

    step = dict(state_digest=state_digest(observation), prompt_digest=sha)
    excluded = Counter()
    result = state_group(
        case,
        t,
        step,
        observation,
        candidates,
        score=score,
        max_length=32768,
        threshold=0.55,
        eta=0.5,
        required_side_inputs=(),
        excluded=excluded,
        **callbacks,
    )
    require(
        result is not None and not excluded,
        f"{case}:{t}: archived candidate set changed {excluded}",
    )
    g, _ = result
    terms = group_terms(g, g.old_logps)
    before, after = terms["prior"], terms["target"]

    def top_return(p):
        return g.returns[max(range(len(p)), key=p.__getitem__)]

    return dict(
        case=case,
        state=t,
        kind=g.kind,
        calls=len(g.rows),
        top_before=top_return(before),
        top_after=top_return(after),
        expected_change=math.fsum(
            (a - b) * v for a, b, v in zip(after, before, g.returns)
        ),
        target_hash=hashlib.sha256(
            json.dumps([g.old_logps, g.returns, after]).encode()
        ).hexdigest(),
    )


def replay(raw, scores, name, callbacks):
    relative, adapter = BATCHES[name]
    path = scores / (name + ".jsonl")
    index = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = json.loads(line)
        key = s["case"], s["state"], s["branch_index"]
        require(
            key not in index
            and s["adapter"].endswith("/" + adapter)
            and s["fork_store"].endswith("/" + relative + "/forks"),
            f"unexpected score origin {key}",
        )
        index[key] = s
    counts, excluded = Counter(), Counter()
    selected = []
    for case, payload in ForkStore(raw / relative / "forks").iter():
        counts["roots"] += 1
        own, branches = project(payload["record"])
        obs = payload["observations"]
        counts["states"] += len(own["steps"])
        counts["absent_original_views"] += len(own["steps"]) - len(obs)
        counts["old_guard_skips"] += payload["record"].get(
            "states_skipped_after_repeated_refusals", 0
        )
        if not own["natural"]:
            excluded["incomplete_own"] += 1
            continue
        by_state = defaultdict(list)
        for b in branches:
            if exclusion(b) is None:
                by_state[b["state"]].append(b)
        roles = set()
        for t in range(len(own["steps"])):
            cs = candidates_at(own, t, by_state[t], excluded)
            role = scalar_role([c["value"] for c in cs])
            if role is None:
                continue
            counts["eligible_before_provenance"] += 1
            rows = [index.get((case, t, c["index"])) for c in cs]
            if str(t) not in obs:
                excluded["missing_original_observation"] += 1
                continue
            if not all(s and s["status"] == "ok" for s in rows):
                excluded["missing_frozen_score"] += 1
                continue
            check = verify_state(case, t, obs[str(t)], own, cs, rows, callbacks)
            selected.append(check)
            require(
                check["kind"] == role and check["expected_change"] >= -1e-10,
                "inconsistent local target",
            )
            counts[role + "_groups"] += 1
            counts[role + "_calls"] += len(cs)
            counts[role + "_prior_top_at_threshold"] += int(check["top_before"] >= 0.55)
            counts[role + "_target_top_at_threshold"] += int(check["top_after"] >= 0.55)
            roles.add(role)
        for role in roles:
            counts[role + "_roots"] += 1
    require(counts["roots"] == 32, f"{name}: expected 32 archived roots")
    return dict(
        batch=name,
        scores_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        counts=dict(counts),
        excluded_eligible=dict(excluded),
        selected_sha256=hashlib.sha256(json.dumps(selected).encode()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--batch", choices=BATCHES, action="append")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--processor", type=Path)
    source.add_argument("--tokenizer-files", type=Path)
    args = parser.parse_args()
    callbacks, hashes = renderer(args.processor, args.tokenizer_files)
    runs = [
        replay(args.raw, args.scores, name, callbacks) for name in args.batch or BATCHES
    ]
    counts = sum((Counter(r["counts"]) for r in runs), Counter())
    print(
        json.dumps(
            dict(
                scope="Legacy training proposals only. Re-rendered against scoring-time token hashes. "
                "Rollout digests, generation limits and forced prefix IDs are incompletely archived. "
                "No missing observations were inferred, no logits recomputed and no model updated.",
                threshold=0.55,
                eta=0.5,
                tokenizer_hashes=hashes,
                original_processor_supplied=bool(args.processor),
                batches=runs,
                totals=dict(counts),
            ),
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
