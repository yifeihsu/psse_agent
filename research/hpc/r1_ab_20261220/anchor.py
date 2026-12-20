"""Frozen-policy probes on a historical decision. One scorer owns one greedy adapter.

The caller provides the exact archived observation and an ordered list of calls.
Scores use the canonical supervised serialization, including its template boundary.
They are unnormalized sequence log probabilities at temperature one. Greedy is a
separate free decode from the full tool set, never an argmax over the supplied calls.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from psse_env.minimal.forks import signature, state_digest
from psse_env.minimal.policy import minimal_policy_factory
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.rl.rows import build_step_row
from psse_env.rl.update import completion_logprobs
from psse_env.sft.training import infer_required_side_input_names
from research.minimal_env import rl_train as rt


class AnchorScorer:
    def __init__(self, adapter: str, *, model_choice: str = "12b",
                 max_input_tokens: int = 32768, max_length: int = 32768):
        cfg = rt.MinimalRLConfig(
            output_dir="(read only)", training_suite="(not read)", initial_adapter=str(adapter),
            model_choice=model_choice, load_in_4bit=False, local_files_only=True, max_actions=16,
            table_versions=2, temperature=1., max_input_tokens=max_input_tokens, max_length=max_length)
        cfg.validate()
        self.limits = rt.apply_prompt_limits(cfg)
        self.policy = minimal_policy_factory(
            str(adapter), base_model=cfg.base_model, base_revision=cfg.base_revision,
            architecture=cfg.architecture, load_in_4bit=False, local_files_only=True, cache=False)
        bundle = self.policy._bundle
        self.model = bundle.model
        self.model.eval()
        self.model.requires_grad_(False)
        self._side = infer_required_side_input_names(self.model, bundle.processor, cfg.base_model)
        self._render, self._ids = rt.prompt_functions(cfg, str(adapter), bundle.processor)
        self._target = rt.target_function(cfg, str(adapter), bundle.processor)

    def score(self, observation: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], *,
              greedy: bool = True, expected_prompt_digest: str | None = None,
              expected_state_digest: str | None = None) -> dict[str, Any]:
        import torch

        state_sha = state_digest(observation)
        if expected_state_digest is not None and state_sha != expected_state_digest:
            raise ValueError("visible state digest mismatch")
        view = rt.model_view(observation)
        prompt, original = self._ids(self._render(view))
        prompt = list(map(int, prompt))
        if not prompt or original != len(prompt) or original > self.limits["usable_complete_history_tokens"]:
            raise ValueError("anchor prompt would truncate or exceed greedy input limit")
        prompt_sha = prompt_token_digest(prompt)
        if expected_prompt_digest is not None and prompt_sha != expected_prompt_digest:
            raise ValueError("prompt token digest mismatch")
        rows, signatures = [], []
        for action in actions:
            if not isinstance(action, Mapping) or not action.get("tool"):
                raise ValueError("candidate must be a structured tool call")
            suffix = list(map(int, self._target(view, action)))
            if not suffix or len(suffix) > self.limits["max_new_tokens"]:
                raise ValueError("empty or over-budget target")
            row = build_step_row(
                root="r0b", sample_index=0, step=1, advantage=0., prompt_ids=prompt,
                completion_ids=suffix, max_length=self.limits["max_length"],
                required_side_inputs=self._side, prompt_digest=prompt_sha)
            if row.prompt_truncated or not row.prompt_digest_matches:
                raise ValueError("anchor full call would truncate or change prompt")
            rows.append(row)
            signatures.append(signature(action))

        scores, chosen, hit_limit = [], None, False
        with torch.no_grad():
            if greedy:
                chosen = self.policy.act(observation)
                rec = self.policy.last_generation
                if (not rec or rec.get("prompt_token_digest") != prompt_sha
                        or rec.get("prompt_tokens") != original or rec.get("original_prompt_tokens") != original
                        or rec.get("forced_prefix_tokens") or rec.get("generation", {}).get("do_sample")):
                    raise RuntimeError("greedy call was not a free decode of the scored prompt")
                hit_limit = bool(self.policy.last_action_metrics.get("hit_max_new_tokens"))
            for row in rows:
                values = completion_logprobs(self.model, row, use_logits_to_keep=True, temperature=1.)
                if values.ndim != 1 or values.numel() != row.completion_tokens:
                    raise RuntimeError("missing token log probabilities")
                total = float(values.float().sum().item())
                if not math.isfinite(total) or total > 0:
                    raise ValueError("invalid sequence log probability")
                scores.append(total)
        return dict(scores=scores, signatures=signatures,
                    completion_tokens=[r.completion_tokens for r in rows],
                    greedy=chosen, greedy_hit_limit=hit_limit,
                    greedy_signature=signature(chosen) if greedy and not hit_limit else None,
                    prompt_digest=prompt_sha, state_digest=state_sha, prompt_tokens=original)
