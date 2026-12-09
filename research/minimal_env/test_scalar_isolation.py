"""Adversarial non-interference tests. Keep observable inputs and total rewards fixed."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from psse_env.minimal import forks
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.prompt_digest import prompt_token_digest
from research.minimal_env import initial_returns, paired_training as paired, rl_train as rt, scalar_training
from research.minimal_env import test_rl_train as fixture
from research.minimal_env.test_scalar_driver import config_pair, tokens
from research.minimal_env.test_scalar_groups import obs, action


class Actor:
    def __init__(self, which="resolved"):
        self.which = which
        self.last_generation = None

    def act(self, o):
        a = action("finish", outcome=self.which)
        prompt, _ = fixture._tokens(fixture.view.user_text(o))
        ids = tokens(o, a)
        self.last_generation = dict(
            call_index=1,
            model_observation=o,
            prompt_tokens=len(prompt),
            original_prompt_tokens=len(prompt),
            prompt_token_digest=prompt_token_digest(prompt),
            completion_token_ids=ids,
            completion_token_probabilities=[0.25] * len(ids),
            text=json.dumps(a),
        )
        return a

    def act_forced(self, o, tool):
        return action(tool, line=2)


def run_twin(folder, label, *, historical=False):
    folder.mkdir()
    template = fixture._config(str(folder), development_suite=None, baseline_evaluation=False)
    suite = [
        dict(execution=dict(scenario_id=k), audit=dict(hidden=label), grouping=dict(scenario_family=str(label)))
        for k in ("a", "b")
    ]
    Path(template.training_suite).write_text(json.dumps(suite))
    from dataclasses import asdict

    pair = config_pair(folder, asdict(template))
    if historical:
        pool = folder / "pool.json"
        # Deliberately reverse the scalar split. Only case sampling may depend
        # on this assignment. The actual returns still determine state roles.
        pool.write_text(json.dumps({"failed": ["a"], "solved": ["b"]}))
        pair["G-R"].scalar_training.update(
            historical_pool=str(pool), historical_pool_sha256=paired._file(pool),
            first_batch_from=None, improve_ratio=0.30,
        )
    for c in pair.values():
        if c.forks["enabled"]:
            c.forks["state_beam_size"] = 0
        c.validate()

    def terminal(env, root, policy, **kwargs):
        # Simulate the scoring boundary. Neither these extra reward components
        # nor the hidden class/endpoint may affect the indexed strata or learner.
        o = obs()
        o["budget"]["remaining"] = 15 if root["execution"]["scenario_id"] == "a" else 16
        a = policy.act(o)
        high = (root["execution"]["scenario_id"] == "a") == (a == action("finish", outcome="resolved"))
        ep = dict(
            scenario_id=root["execution"]["scenario_id"],
            outcome="resolved",
            reward={"total": 0.92 if high else -0.02, "private_component": label},
            steps=[dict(step=1, action=a, result={"status": "ok"})],
        )
        if label is not None:
            ep["score"] = dict(solved=label, strict={"solved": not label}, damage=label, truth=label)
        return ep

    def sample(config, adapter):
        phases = iter(["resolved", "unresolved"] * 2)
        return lambda seed: Actor(next(phases))

    gradients = []
    original_step = fixture.torch.optim.AdamW.step

    def capture_step(optimizer, *args, **kwargs):
        gradients.append([None if p.grad is None else p.grad.detach().cpu().tolist()
                          for block in optimizer.param_groups for p in block["params"]])
        return original_step(optimizer, *args, **kwargs)

    output = {"gradients": gradients}
    with (
        fixture._stand_ins({}),
        patch.object(fixture.torch.optim.AdamW, "step", capture_step),
        patch.multiple(
            rt,
            environment=lambda _: object(),
            sampling_policy_factory=sample,
            greedy_policy_factory=lambda *_: Actor,
            target_function=lambda *_: tokens,
        ),
        patch.object(initial_returns, "run_episode", terminal),
        patch.object(scalar_training, "run_episode", terminal),
        patch.object(forks, "run_episode", terminal),
    ):
        initial_returns.build(pair["A"])
        output["index"] = paired._read(Path(pair["A"].scalar_training["initial_returns"]))
        for arm, c in pair.items():
            info = fixture._run(c, "rollout")
            d = rt.iteration_dir(c, 0)
            report = fixture._run(c, "update")
            step = report["update"]["auxiliary"]["steps"][0]["result"]
            model = fixture.torch.load(d / "adapter/weights.pt", weights_only=True)
            output[arm] = dict(
                draw=info["scalar_draw"],
                files=paired._read(d / "paired_batch.json")["files"],
                groups=step["groups"],
                norms=step["norms"],
                weights=step["weights"],
                student={k: v.tolist() for k, v in model.items()},
            )
            if arm == "G-R":
                assert {g["kind"] for g in step["groups"]} == {"improve", "preserve"}
                if historical:
                    assert info["scalar_draw"]["sampling"] == "privileged_historical_B"
                    assert json.loads((d / "roots.json").read_text()) == ["a", "b"]
                    assert {g["root"]: g["kind"] for g in step["groups"]} == {"a": "preserve", "b": "improve"}
                    assert step["weighted_norm_ratios"] == pytest.approx({"I": 0.30, "P": 0.10})
                path = next((d / "forks/cases").glob("*.json"))
                path.write_bytes(path.read_bytes() + b" ")
                with pytest.raises(IntegrityError, match="stale or changed"):
                    paired.verify_rollout(c, rt.load_manifest(c))
        # Archival provenance is allowed to reject inconsistent scorer files.
        # This check is outside the learner and never supplies the labels.
        Path(template.training_suite).write_text(json.dumps(suite) + " ")
        with pytest.raises(IntegrityError, match="scoring sources"):
            initial_returns.check_source(pair["A"])
    assert len(gradients) == 2 and all(any(g is not None for g in step) for step in gradients)
    return output


@pytest.mark.skipif(fixture.torch is None, reason="requires torch")
def test_flipped_or_absent_private_labels_do_not_change_any_training_output(tmp_path):
    expected = run_twin(tmp_path / "one", True)
    assert expected == run_twin(tmp_path / "two", False)
    assert expected == run_twin(tmp_path / "three", None)


@pytest.mark.skipif(fixture.torch is None, reason="requires torch")
def test_privileged_draw_still_uses_only_returns_after_sampling(tmp_path, monkeypatch):
    from research.minimal_env import historical_pool

    monkeypatch.setattr(historical_pool, "SIZES", {"failed": 1, "solved": 1})
    monkeypatch.setattr(rt, "focus_cases", lambda *a: pytest.fail("runtime loaded legacy supervision"))
    expected = run_twin(tmp_path / "one", True, historical=True)
    assert expected == run_twin(tmp_path / "two", False, historical=True)
    assert expected == run_twin(tmp_path / "three", None, historical=True)


@pytest.mark.parametrize("name", ["forks/cases/r.json", "trajectories/groups/r.jsonl"])
def test_orphan_is_preserved_and_recollected_not_relabelled(tmp_path, name):
    paired._save(tmp_path / "paired_context.json", dict(arm="G-R"))
    file = tmp_path / name
    file.parent.mkdir(parents=True)
    file.write_text("stale")
    paired.recover_member(tmp_path, file)
    assert not file.exists()
    assert next(file.parent.glob("*.unsealed-*")).read_text() == "stale"
    file.write_text("new")
    paired.bind_member(tmp_path, file)
    paired.recover_member(tmp_path, file)
    file.write_text("wrong")
    with pytest.raises(IntegrityError, match="stale"):
        paired.recover_member(tmp_path, file)


def test_sampled_action_cannot_smuggle_private_fields():
    from psse_env.rl.rollout import StepRecord, Trajectory

    s = StepRecord(
        1, obs(), 1, 1, [1], "text", action("finish", outcome="resolved"), "finish", "success", None, [0.9], "digest"
    )
    t = Trajectory("r", "unstratified", 0, 123, [s], dict(total=0.6), {}, True, contract=scalar_training.CONTRACT)
    scalar_training.validate_trajectory(t)
    s.action["arguments"]["hidden_label"] = True
    with pytest.raises(ValueError, match="unexpected"):
        scalar_training.validate_trajectory(t)
