"""Build D/E correction and G protection groups directly from a raw ForkStore.

The caller supplies the generation prompt renderer, a round-tripping canonical
target renderer and a frozen full-call scorer. The first row is always the real
greedy action. These TrainingRows are containers for model inputs only and
must never be passed to the token-level policy or legacy supervised losses.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Callable, Mapping, Sequence

from psse_env.minimal.actions import FINISH, INSPECT, OUTCOMES
from psse_env.minimal.env import OUTCOME_BUDGET
from psse_env.minimal.forks import (
    FORK_CONTRACT, FORK_SAMPLE, STATUS_RAN, ForkStore, informative_inspect,
    is_noop_inspect, signature, state_digest,
)
from psse_env.minimal.policy import MinimalModelPolicy, PromptLimitError
from psse_env.rl.counterfactual import CandidateGroup, group_terms
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.rl.rows import TrainingRow, build_step_row


def _invalid_end(item):
    if item.get("stopped_early"):
        return "artificial_stop"
    if item.get("generation_truncated"):
        return "truncated_generation"
    if item.get("policy_errors"):
        return "policy_error"
    if item.get("outcome") not in (*OUTCOMES, OUTCOME_BUDGET):
        return "incomplete_suffix"
    if type(item.get("solved")) is not bool or not math.isfinite(item["return"]):
        raise ValueError("invalid terminal label or return")
    return None


def _exclude(branch, protective):
    if branch.get("status") != STATUS_RAN:
        return branch.get("status") or "missing_status"
    if branch.get("drifted_at") is not None:
        return "drifted"
    if not branch.get("executed"):
        return "refused_alternative"
    if branch.get("noop"):
        return "noop"
    if branch.get("prefix_canonical") is False:
        return "noncanonical_prefix"
    if protective and branch["tool"] == FINISH:
        return "extra_finish"
    return _invalid_end(branch)


def _sources(item, own):
    sources = ["own" if own else item["arguments"]]
    if "state_beam_rank" in item or "beam_rank" in item:
        sources.append("beam:" + str(item.get("state_beam_rank", item.get("beam_rank"))))
    return sources


def _logsum(xs):
    z = max(xs)
    return z + math.log(math.fsum(math.exp(v - z) for v in xs))


def _odds_score(group):
    # Maximize log odds instead of a rounded probability, including far tails.
    return (_logsum([z for z, s in zip(group.old_logps, group.solved) if not s])
            - _logsum([z for z, s in zip(group.old_logps, group.solved) if s]))


def _inspect_bounds(steps, observations):
    """Earliest possible and earliest established informative inspection.

    A missing old observation can make a successful inspection ambiguous.
    It matters only if an opportunity lies between the two possible cutoffs.
    """
    unknown = []
    for t, step in enumerate(steps):
        a = step["action"]
        if step["status"] != "ok" or not isinstance(a, Mapping) or a.get("tool") != INSPECT:
            continue
        following = observations.get(str(t + 1))
        if str(t) not in observations or (t + 1 < len(steps) and following is None):
            unknown.append(t)
        elif informative_inspect(observations[str(t)], step, following):
            return min(unknown + [t]), t
    return min(unknown, default=len(steps)), None


def _validate(case, payload, allow_legacy):
    r, obs = payload["record"], payload["observations"]
    steps = r["own"]["steps"]
    full = r["settings"].get("save_all_observations", False)
    if payload["case"] != case or r["scenario_id"] != case or r["contract"] != FORK_CONTRACT:
        raise ValueError(f"{case}: unexpected case or ForkStore contract")
    if not full and not allow_legacy:
        raise ValueError(f"{case}: sparse legacy ForkStore requires explicit allow_legacy")
    if r.get("skipped_unbeatable"):
        raise ValueError(f"{case}: high-return cases must be forked")
    states = {str(i) for i in range(len(steps))}
    if r["states"] != len(steps) or not set(obs) <= states or (full and set(obs) != states):
        raise ValueError(f"{case}: inconsistent observation inventory")
    for t, step in enumerate(steps):
        if step["step"] != t + 1:
            raise ValueError(f"{case}: own step index changed")
        if full:
            o = obs[str(t)]
            if (state_digest(o) != step["state_digest"]
                    or informative_inspect(o, step, obs.get(str(t + 1))) != step["informative_inspect"]):
                raise ValueError(f"{case}:{t}: archived observation mismatch")
    for j, b in enumerate(r["branches"]):
        if not 0 <= b["state"] < len(steps) or (full and b["branch_index"] != j):
            raise ValueError(f"{case}: invalid branch index or state")
    return full


def _render(case, t, observation, own, alternatives, *, render_prompt, prompt_token_ids,
            render_target, required_side_inputs, max_length, full, excluded):
    """Return ordered canonical comparisons. Never replace a missing own row."""
    step = own["steps"][t]
    view = MinimalModelPolicy._whole(observation)
    try:
        ids, original = prompt_token_ids(render_prompt(view))
    except PromptLimitError:
        excluded["prompt_limit"] += 1
        return None
    ids = list(map(int, ids))
    if not ids or len(ids) != original or len(ids) >= max_length:
        excluded["prompt_limit"] += 1
        return None
    digest = prompt_token_digest(ids)
    expected = step.get("prompt_digest")
    if (full or expected is not None) and expected != digest:
        raise ValueError(f"{case}:{t}: prompt token digest missing or changed")
    rows, values, labels, indices, actions, sources = [], [], [], [], [], []
    seen = {}
    for j, item in [(-1, own), *alternatives]:
        first = j == -1
        entry = step if first else item
        action = entry["action"]
        error = None
        if not isinstance(action, Mapping) or not action.get("tool"):
            error = "unrenderable"
        elif not first and action["tool"] != item["tool"]:
            raise ValueError(f"{case}:{t}: recorded tool and action disagree")
        elif not first and is_noop_inspect(observation, action):
            error = "noop"
        else:
            try:
                completion = list(map(int, render_target(view, action)))
            except ValueError:
                completion = []
            prefix = entry.get("forced_prefix_ids", [])
            if not completion:
                error = "unrenderable"
            elif len(completion) + len(ids) > max_length:
                error = "would_truncate"
            elif ((full and len(prefix) != entry.get("forced_prefix_tokens", 0))
                  or prefix != completion[:len(prefix)]):
                error = "noncanonical_prefix"
        if error:
            excluded[("own_" if first else "") + error] += 1
            if first:
                return None
            continue
        sig = signature(action)
        if sig in seen:
            k = seen[sig]
            if (labels[k] != item["solved"] or abs(values[k] - item["return"]) > 1e-9
                    or rows[k].input_ids[len(ids):] != completion):
                raise ValueError(f"{case}:{t}: conflicting duplicate intervention")
            sources[k] = sorted(set(sources[k] + _sources(entry, first)))
            excluded["duplicate_call"] += 1
            continue
        seen[sig] = len(rows)
        # The sentinel weight satisfies the TrainingRow contract; the group
        # updater uses its own distribution and never reads lifecycle_term.
        rows.append(build_step_row(root=case, sample_index=FORK_SAMPLE + 2, step=t + 1, advantage=0.,
                                   prompt_ids=ids, completion_ids=completion, max_length=max_length,
                                   required_side_inputs=required_side_inputs, prompt_digest=expected,
                                   supervised=True, lifecycle_term=1.))
        values.append(float(item["return"]))
        labels.append(item["solved"])
        indices.append(j)
        actions.append(action)
        sources.append(_sources(entry, first))
    if len(set(labels)) != 2:
        excluded["single_label_after_render"] += 1
        return None
    metadata = dict(state=t, prompt_digest=digest, branch_indices=indices, actions=actions,
                    sources=sources, returns=values, solved=labels, own_status=step["status"])
    return rows, metadata


def build_groups(store: ForkStore, *, arm: str, render_prompt: Callable, prompt_token_ids: Callable,
                 render_target: Callable, score: Callable[[TrainingRow], float], max_length: int,
                 required_side_inputs: Sequence[str] = (), eta: float = .5, kappa: float = math.log(2.),
                 roots: Sequence[str] | None = None, allow_legacy: bool = False
                 ) -> tuple[list[CandidateGroup], dict[str, Any]]:
    """Select one group per eligible root in plan order, without using legacy rows.

    score must return the frozen sum over ALL canonical completion tokens.
    A missing score is an error. An old missing observation that could change
    the selection excludes the root. No candidate receives an imputed value.
    """
    if arm not in ("D", "E", "G") or max_length < 2 or not all(math.isfinite(x) and x > 0 for x in (eta, kappa)):
        raise ValueError("invalid arm, context length or target parameters")
    if roots is not None and len(set(roots)) != len(roots):
        raise ValueError("duplicate planned roots")
    payloads = store.iter() if roots is None else ((case, store.read(case)) for case in roots)
    counts = Counter(roots=0, correction_states=0, protection_states=0, correction_groups=0,
                     protection_groups=0, scored_calls=0)
    excluded = Counter()
    groups, cases = [], []
    for case, payload in payloads:
        full = _validate(case, payload, allow_legacy)
        record, obs = payload["record"], payload["observations"]
        own = record["own"]
        protective = own["solved"]
        lower, first = _inspect_bounds(own["steps"], obs)
        audit = dict(root=case, own_solved=protective, first_inspect=first, legacy=not full,
                     missing_observations=len(own["steps"]) - len(obs), states=[], selected_state=None)
        cases.append(audit)
        counts["roots"] += 1
        counts["own_solved" if protective else "own_failed"] += 1
        invalid = _invalid_end(own)
        if invalid or (protective and arm != "G"):
            audit["reason"] = "own_" + invalid if invalid else "protection_disabled"
            excluded[audit["reason"]] += 1
            continue
        by_state = defaultdict(list)
        for j, branch in enumerate(record["branches"]):
            error = _exclude(branch, protective)
            if error:
                excluded[error] += 1
            else:
                by_state[branch["state"]].append((j, branch))
        best, best_odds, unresolved = None, -math.inf, []
        for t, alternatives in sorted(by_state.items()):
            if not any(b["solved"] != protective for _, b in alternatives):
                continue
            if not protective and t <= lower:
                continue
            if str(t) not in obs or (not protective and (first is None or t <= first)):
                unresolved.append(t)
                continue
            rendered = _render(case, t, obs[str(t)], own, alternatives, render_prompt=render_prompt,
                               prompt_token_ids=prompt_token_ids, render_target=render_target,
                               required_side_inputs=required_side_inputs, max_length=max_length,
                               full=full, excluded=excluded)
            if rendered is None:
                continue
            rows, metadata = rendered
            audit["states"].append(metadata)
            counts["protection_states" if protective else "correction_states"] += 1
            # Later correction opportunities are audited but cannot displace
            # the first one. Protection needs scores for every eligible state.
            if not protective and best is not None:
                continue
            logps = [float(score(row)) for row in rows]
            counts["scored_calls"] += len(rows)
            if not all(math.isfinite(x) and x <= 0.0 for x in logps):
                raise ValueError(f"{case}:{t}: invalid frozen full-call log probabilities")
            group = CandidateGroup(root=case, state=t, kind="protect" if protective else ("hard" if arm == "D" else "soft"),
                                   rows=rows, old_logps=logps, returns=metadata["returns"], solved=metadata["solved"],
                                   eta=eta, kappa=kappa)
            terms = group_terms(group, logps)
            metadata.update(old_logps=logps, failure_mass=terms["old_failure_mass"],
                            log_candidate_mass=terms["log_candidate_mass"])
            if protective:
                odds = _odds_score(group)
                metadata.update(target_failure_mass=terms["target_failure_mass"], failure_log_odds=odds)
                if odds <= best_odds:
                    continue
                best_odds = odds
            best = group
        audit["uncertain_states"] = unresolved
        if unresolved and (protective or best is None or min(unresolved) < best.state):
            audit["reason"] = "missing_decisive_observation"
        elif best is None:
            audit["reason"] = ("no_informative_inspect" if not protective and first is None else "no_comparable_state")
        else:
            groups.append(best)
            counts["protection_groups" if protective else "correction_groups"] += 1
            audit.update(reason="selected", selected_state=best.state, kind=best.kind, targets=list(best.targets()))
            continue
        excluded[audit["reason"]] += 1
    return groups, dict(arm=arm, counts=dict(counts), excluded=dict(excluded), cases=cases)
