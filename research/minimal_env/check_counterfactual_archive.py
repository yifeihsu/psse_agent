"""Verify Stage C control iteration 0 selection and labels with archived frozen scores.

python -m research.minimal_env.check_counterfactual_archive --fork-store PATH --scores control0.jsonl

This numerical check loads the real saved observations, calls, canonical completion
IDs, physical labels and original complete-call scores. The score archive saves
a prompt token digest, not the prompt token IDs. In default offline mode its
digest bytes are lookup keys in the prompt slot. These temporary rows are
NEVER saved, trained on, or presented as re-tokenized prompts. With --processor
and the original local processor one can also verify prompt hashes, canonical
round trips and completion IDs with the training code. --tokenizer-files can
instead use local Gemma tokenizer assets when the full processor is unavailable.
In both cases every rendered digest and completion must match the 12B archive.
No mode recomputes model logits. The CLI prints a JSON verification record.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from psse_env.minimal.forks import ForkStore, signature, state_digest
from psse_env.rl.counterfactual import group_terms
from psse_env.rl.prompt_digest import prompt_token_digest
from research.minimal_env.counterfactual_groups import build_groups


def require(condition, message):
    if not condition:
        raise ValueError(message)


class ArchivedScores:
    def __init__(self, store, scores, processor, tokenizer_files):
        indexed, adapters = {}, set()
        for line in scores.read_text(encoding="utf-8").splitlines():
            s = json.loads(line)
            key = s["case"], s["state"], s["branch_index"]
            require(s["status"] == "ok" and key not in indexed, f"missing or duplicate score {key}")
            require(math.isclose(math.fsum(s["token_logps"]), s["logp_sum"], abs_tol=1e-9),
                    f"frozen sum mismatch {key}")
            require(len(s["token_logps"]) == len(s["completion_ids"]), f"token count mismatch {key}")
            indexed[key] = s
            adapters.add(s["adapter"])
        require(len(adapters) == 1 and adapters.pop().replace(chr(92), "/").endswith(
            "/control_noforks/iteration_014/adapter"), "unexpected generating adapter")
        self.prompts, self.calls, self.values = {}, {}, {}
        self.retokenize = bool(processor or tokenizer_files)
        self.checked = set()
        self.rendered_prompts, self.rendered_calls = {}, set()
        self.tokenizer_hashes = {}
        self.raw_hashes = {}
        for case, payload in store.iter():
            self.raw_hashes[case] = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
            r = payload["record"]
            for raw_t, obs in payload["observations"].items():
                t = int(raw_t)
                visible = state_digest(obs)
                own = indexed[case, t, -1]
                sha = own["prompt_sha256"]
                require(self.prompts.setdefault(visible, sha) == sha, "one visible prompt has different archived IDs")
                calls = [(-1, r["own"]["steps"][t]["action"])]
                calls.extend((j, b["action"]) for j, b in enumerate(r["branches"])
                             if b["state"] == t and b["status"] == "ran" and b.get("executed") and not b.get("noop"))
                for j, action in calls:
                    s = indexed[case, t, j]
                    require(s["observation_source"] == "saved" and s["prompt_sha256"] == sha
                            and signature(s["action"]) == signature(action), f"archive join mismatch {case}:{t}:{j}")
                    require(s["prompt_tokens"] + len(s["completion_ids"]) <= 32768, "oversized archived call")
                    key = visible, signature(action)
                    ids = tuple(s["completion_ids"])
                    require(self.calls.setdefault(key, ids) == ids, "canonical completion mismatch")
                    self.values[case, t, sha, ids] = s["logp_sum"]
        if self.retokenize:
            from research.minimal_env import rl_train as rt
            config = rt.MinimalRLConfig.load(
                Path(__file__).parents[1] / "hpc/minimal_rl_20261128/rl_stage_c2_from_control.json")
            rt.apply_prompt_limits(config)
            if tokenizer_files:
                from transformers import PreTrainedTokenizerFast

                self.tokenizer_hashes = {name: hashlib.sha256((tokenizer_files / name).read_bytes()).hexdigest()
                                         for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
                cfg = json.loads((tokenizer_files / "tokenizer_config.json").read_bytes())
                proc = PreTrainedTokenizerFast(
                    tokenizer_file=str(tokenizer_files / "tokenizer.json"),
                    chat_template=(tokenizer_files / "chat_template.jinja").read_text(encoding="utf-8"),
                    **{name: cfg[name] for name in ("bos_token", "eos_token", "pad_token")},
                )
            else:
                from transformers import AutoProcessor
                proc = AutoProcessor.from_pretrained(str(processor), local_files_only=True)
            self.render, self.tokens = rt.prompt_functions(config, config.initial_adapter, proc)
            self.target = rt.target_function(config, config.initial_adapter, proc)

    def prompt(self, observation):
        return observation

    def tokenize(self, observation):
        expected = self.prompts[state_digest(observation)]
        if not self.retokenize:
            ids = list(bytes.fromhex(expected))
            return ids, len(ids)
        if expected not in self.rendered_prompts:
            ids, original = self.tokens(self.render(observation))
            require(prompt_token_digest(ids) == expected and original == len(ids), "prompt digest changed")
            self.rendered_prompts[expected] = ids, original
        return self.rendered_prompts[expected]

    def completion(self, observation, action):
        key = state_digest(observation), signature(action)
        ids = self.calls[key]
        if self.retokenize and key not in self.rendered_calls:
            try:
                actual = self.target(observation, action)
            except ValueError as exc:
                raise RuntimeError("archived completion no longer renders") from exc
            if tuple(actual) != ids:
                raise RuntimeError("canonical completion changed")
            self.rendered_calls.add(key)
        return ids

    def score(self, row):
        n = row.completion_tokens
        prompt = row.input_ids[:-n]
        sha = prompt_token_digest(prompt) if self.retokenize else bytes(prompt).hex()
        key = row.root, row.step - 1, sha, tuple(row.input_ids[-n:])
        self.checked.add(key)
        return self.values[key]


def check(store, scores, processor=None, tokenizer_files=None):
    archive = ArchivedScores(store, scores, processor, tokenizer_files)
    data = {}
    for arm in ("D", "E", "G"):
        data[arm] = build_groups(store, arm=arm, render_prompt=archive.prompt, prompt_token_ids=archive.tokenize,
                                 render_target=archive.completion, score=archive.score, max_length=32768,
                                 allow_legacy=True)
    hard, soft = data["D"][0], data["E"][0]
    groups, report = data["G"]
    correction = [g for g in groups if g.kind == "soft"]
    protection = [g for g in groups if g.kind == "protect"]
    require(soft == correction == [replace(g, kind="soft") for g in hard],
            "D/E/G correction positions, inputs or frozen scores differ")
    require(all(g.solved[g.targets().index(1.)] for g in hard), "hard target selected a failure")
    counts = report["counts"]
    for key, expected in dict(roots=32, own_failed=16, own_solved=16, correction_states=36, correction_groups=12,
                              protection_states=27, protection_groups=9).items():
        require(counts[key] == expected, f"unexpected {key}: {counts[key]}")
    require(not report["excluded"].get("missing_decisive_observation"), "incomplete comparison")
    def top(x):
        return max(range(len(x)), key=x.__getitem__)

    before = sum(g.solved[top(g.old_logps)] for g in correction)
    after = sum(g.solved[top(g.targets())] for g in correction)
    require((before, after) == (1, 8), "unexpected correction rankings")
    checks = [group_terms(g, g.old_logps) for g in protection]
    u = mean(x["old_failure_mass"] for x in checks)
    v = mean(x["target_failure_mass"] for x in checks)
    require(abs(u - .1324) < .00005 and abs(v - .0740) < .00005, "unexpected protection masses")
    selected = []
    for c in report["cases"]:
        if c["selected_state"] is None:
            continue
        s = next(s for s in c["states"] if s["state"] == c["selected_state"])
        selected.append(dict(root=c["root"], kind=c["kind"], state=s["state"], original=s["actions"][0],
                             original_status=s["own_status"], branches=s["branch_indices"]))
    refused = sum(x["kind"] == "soft" and x["original_status"] != "ok" for x in selected)
    finish = sum(x["kind"] == "protect" and x["original"]["tool"] == "finish" for x in selected)
    require((refused, finish) == (2, 1), "own refusals or finish dropped")
    return dict(check="archived Control iteration 0 labels only", original_processor_supplied=bool(processor),
                prompt_representation="retokenized" if archive.retokenize else "digest lookup key only",
                tokenizer_hashes=archive.tokenizer_hashes, checked_prompt_hashes=len(archive.rendered_prompts),
                checked_completion_sequences=len(archive.rendered_calls),
                scores_sha256=hashlib.sha256(scores.read_bytes()).hexdigest(),
                fork_payloads_sha256=hashlib.sha256(json.dumps(archive.raw_hashes, sort_keys=True).encode()).hexdigest(),
                counts=counts, unique_archived_scores_used=len(archive.checked), old_top_success=before,
                soft_top_success=after, mean_u=u, mean_v=v, refused_own=refused, protected_finish=finish,
                missing_observations=sum(c["missing_observations"] for c in report["cases"]),
                excluded=report["excluded"], selected=selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fork-store", required=True, type=Path)
    p.add_argument("--scores", required=True, type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--processor", type=Path, help="Optional original local Gemma processor")
    source.add_argument("--tokenizer-files", type=Path, help="Directory with tokenizer.json, tokenizer_config.json and chat_template.jinja")
    args = p.parse_args()
    print(json.dumps(check(ForkStore(args.fork_store), args.scores, args.processor, args.tokenizer_files),
                     indent=2, sort_keys=True))
