"""Construct full-call groups from closed scalar-return records.

The execution layer supplies the validity flags. Selection never ranks tools,
objects or positions. Every eligible state in a root contributes one group.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any, Callable, Sequence

from psse_env.minimal.forks import (
    FORK_SAMPLE,
    STATUS_RAN,
    ForkStore,
    signature,
    state_digest,
)
from psse_env.minimal.policy import MinimalModelPolicy, PromptLimitError
from psse_env.minimal.scalar_records import validate_payload
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.rl.rows import TrainingRow, build_step_row
from psse_env.rl.scalar_counterfactual import DEFAULT_ETA, ScalarGroup, scalar_role


def exclusion(branch):
    """An intervened call must execute and have an unaltered natural suffix."""
    if branch["status"] != STATUS_RAN:
        return branch["status"]
    if branch.get("drifted_at") is not None:
        return "drifted"
    if not branch["executed"]:
        return "refused"
    if branch["noop"]:
        return "noop"
    if (
        not branch["natural"]
        or branch.get("stopped_early")
        or branch.get("generation_truncated")
    ):
        return "incomplete"
    if branch.get("prefix_canonical") is False:
        return "prefix"
    return None


def candidates_at(own, t, alternatives, excluded):
    """Use stable original order and retain all writers for duplicates."""
    entries = {}
    for item in [own["steps"][t], *alternatives]:
        j = item.get("branch_index", -1)
        action = item["action"]
        v = float(own["return"] if j == -1 else item["return"])
        sources = [item.get("arguments", "own")]
        if "state_beam_rank" in item or "beam_rank" in item:
            sources.append(
                "beam:" + str(item.get("state_beam_rank", item.get("beam_rank")))
            )
        key = signature(action)
        if key in entries:
            if abs(entries[key]["value"] - v) > 1e-9:
                raise ValueError("duplicate intervention has conflicting returns")
            entries[key]["sources"] = sorted(set(entries[key]["sources"] + sources))
            excluded["duplicate"] += 1
            continue
        entries[key] = dict(
            index=j,
            action=action,
            value=v,
            sources=sources,
            prefix=item.get("forced_prefix_ids", []),
            prefix_count=item.get("forced_prefix_tokens", 0),
        )
    return list(entries.values())


def state_group(
    root,
    t,
    step,
    observation,
    candidates,
    *,
    render_prompt,
    prompt_token_ids,
    render_target,
    max_length,
    required_side_inputs,
    threshold,
    eta,
    score,
    excluded,
):
    """Render the common prompt and each full call, including its template boundary."""
    if state_digest(observation) != step["state_digest"]:
        raise ValueError(f"{root}:{t}: changed visible state")
    view = MinimalModelPolicy._whole(observation)
    try:
        prompt, original = prompt_token_ids(render_prompt(view))
    except PromptLimitError:
        excluded["prompt_limit"] += 1
        return None
    ids = list(map(int, prompt))
    if not ids or len(ids) != original or len(ids) >= max_length:
        excluded["prompt_limit"] += 1
        return None
    sha = prompt_token_digest(ids)
    if sha != step.get("prompt_digest"):
        raise ValueError(f"{root}:{t}: missing or changed prompt token digest")
    rows, kept = [], []
    for c in candidates:
        a = c["action"]
        try:
            suffix = list(map(int, render_target(view, a))) if a.get("tool") else []
        except ValueError:
            suffix = []
        n = c["prefix_count"]
        reason = None
        if not suffix:
            reason = "unrenderable"
        elif len(ids) + len(suffix) > max_length:
            reason = "would_truncate"
        elif n != len(c["prefix"]) or suffix[:n] != c["prefix"]:
            reason = "prefix"
        if reason:
            if c["index"] == -1:
                excluded["own_" + reason] += 1
                return None
            excluded[reason] += 1
            continue
        # These rows are model-input containers only. No independent token loss.
        rows.append(
            build_step_row(
                root=root,
                sample_index=FORK_SAMPLE + 3,
                step=t + 1,
                advantage=0.0,
                prompt_ids=ids,
                completion_ids=suffix,
                max_length=max_length,
                required_side_inputs=required_side_inputs,
                prompt_digest=sha,
                supervised=True,
                lifecycle_term=1.0,
            )
        )
        kept.append(c)
    if scalar_role([c["value"] for c in kept], threshold) is None:
        excluded["ineligible_after_render"] += 1
        return None
    group = ScalarGroup(
        root=root,
        state=t,
        rows=rows,
        returns=[c["value"] for c in kept],
        old_logps=[float(score(row)) for row in rows],
        eta=eta,
        threshold=threshold,
    )
    return group, dict(
        state=t,
        kind=group.kind,
        prompt_digest=sha,
        branch_indices=[c["index"] for c in kept],
        actions=[c["action"] for c in kept],
        sources=[c["sources"] for c in kept],
    )


def build_groups(
    store: ForkStore,
    *,
    render_prompt: Callable,
    prompt_token_ids: Callable,
    render_target: Callable,
    score: Callable[[TrainingRow], float],
    max_length: int,
    required_side_inputs: Sequence[str] = (),
    eta: float = DEFAULT_ETA,
    threshold: float = 0.55,
    roots: Sequence[str] | None = None,
) -> tuple[list[ScalarGroup], dict[str, Any]]:
    """Strict training path. Missing scores, malformed stores or digest mismatches are errors.

    score is the iteration-input policy's sum over the complete canonical call.
    The own action is a valid baseline even after a refusal if the policy really
    continued. A pre-render eligibility check saves work: removing alternatives
    cannot turn an ineligible state into an eligible one.
    """
    if (
        max_length < 2
        or not math.isfinite(eta)
        or eta <= 0
        or not math.isfinite(threshold)
    ):
        raise ValueError("invalid context length, temperature or threshold")
    if roots is not None and len(roots) != len(set(roots)):
        raise ValueError("duplicate planned roots")
    payloads = (
        store.iter() if roots is None else ((root, store.read(root)) for root in roots)
    )
    groups, reports = [], []
    counts = Counter(
        roots=0,
        states=0,
        improve_groups=0,
        preserve_groups=0,
        improve_roots=0,
        preserve_roots=0,
        scored_calls=0,
    )
    seen = set()
    excluded = Counter()
    for root, payload in payloads:
        validate_payload(payload)
        if root != payload["case"] or root in seen:
            raise ValueError("unexpected or duplicate root")
        seen.add(root)
        record, obs = payload["record"], payload["observations"]
        own = record["own"]
        report = dict(root=root, own_return=own["return"], states=[])
        reports.append(report)
        counts["roots"] += 1
        counts["states"] += record["states"]
        if not own["natural"]:
            excluded["incomplete_own"] += 1
            continue
        by_state = defaultdict(list)
        for branch in record["branches"]:
            reason = exclusion(branch)
            if reason is not None:
                excluded[reason] += 1
            else:
                by_state[branch["state"]].append(branch)
        for t, step in enumerate(own["steps"]):
            candidates = candidates_at(own, t, by_state[t], excluded)
            role = scalar_role([c["value"] for c in candidates], threshold)
            if role is None:
                excluded["ineligible_state"] += 1
                continue
            result = state_group(
                root,
                t,
                step,
                obs[str(t)],
                candidates,
                render_prompt=render_prompt,
                prompt_token_ids=prompt_token_ids,
                render_target=render_target,
                max_length=max_length,
                required_side_inputs=required_side_inputs,
                threshold=threshold,
                eta=eta,
                score=score,
                excluded=excluded,
            )
            if result is None:
                continue
            group, metadata = result
            groups.append(group)
            if not report["states"]:
                counts[role + "_roots"] += 1
            counts[role + "_groups"] += 1
            counts["scored_calls"] += len(group.rows)
            report["states"].append(metadata)
    return groups, dict(counts=dict(counts), excluded=dict(excluded), cases=reports)
