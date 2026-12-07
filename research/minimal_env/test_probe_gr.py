"""Probe the exact cache produced by scalar_training.prepare_update without external weights."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from psse_env.minimal.forks import ForkStore
from psse_env.rl import test_update as tiny
from psse_env.rl.integrity import IntegrityError
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.rl.train import iteration_dir
from research.minimal_env import paired_training as paired
from research.minimal_env import probe_gr, rl_train, scalar_training
from research.minimal_env.test_scalar_groups import action, obs, payload, prompt, target


class FreePolicy:
    def __init__(self, calls, digest=None):
        self.calls = calls
        self.digest = digest

    def act(self, observation):
        state = observation["budget"]["used"]
        assert observation == obs(state)
        self.last_generation = {"prompt_token_digest": self.digest or prompt_token_digest(prompt(state))}
        return self.calls[state]


@pytest.fixture
def frozen(tmp_path):
    pytest.importorskip("torch")

    class Model(tiny._TinyLM):
        vocab = 100

    path = Path(__file__).resolve().parents[1] / "hpc/minimal_gr_20261207/G-R.json"
    cfg = rl_train.MinimalRLConfig.load(path)
    cfg.output_dir = str(tmp_path)
    out = iteration_dir(cfg, 0)
    store = ForkStore(out / "forks")
    store.write("x", payload())
    fork_path = store._path("x")
    paired._save(
        out / "paired_batch.json",
        dict(context=dict(arm="G-R", roots=["x"]),
             files={fork_path.relative_to(out).as_posix(): paired._file(fork_path)}),
    )
    kwargs = dict(
        render_prompt=lambda o: o["budget"]["used"],
        prompt_token_ids=lambda t: (prompt(t), 2),
        render_target=target,
        side_inputs=["token_type_ids"],
    )
    scalar_training.prepare_update(cfg, SimpleNamespace(iteration=0), Model(), **kwargs, resuming=False)
    return cfg, out, Model, kwargs


def test_common_states_unrestricted_changes_and_missing_returns(frozen):
    cfg, out, model, kwargs = frozen
    before = {p: p.read_bytes() for p in out.rglob("*.json")}
    first = FreePolicy([action("finish", outcome="resolved"), action("fit", line=912)])
    original = model()
    a = probe_gr.probe(cfg, 0, first, original, **kwargs)
    assert original.training
    second = FreePolicy([action("fit", line=77), "unparseable"])
    b = probe_gr.probe(cfg, 0, second, model(seed=2), **kwargs)
    assert before == {p: p.read_bytes() for p in out.rglob("*.json")}
    assert a["frozen_targets_digest"] == b["frozen_targets_digest"]
    assert a["groups"][0]["tensor_record_digest"] == b["groups"][0]["tensor_record_digest"]
    assert a["groups"][0]["prior_ce"] == pytest.approx(a["groups"][0]["student_ce"])
    assert b["groups"][0]["prior_ce"] != pytest.approx(b["groups"][0]["student_ce"])
    stats = a["summary"]["improve"]
    assert (stats["changed"], stats["outside"], stats["changed_inside"]) == (2, 1, 1)
    assert stats["matched_only"]["states"] == 1
    assert stats["matched_only"]["per_root"]["greedy_old_return"] == .55
    assert stats["matched_only"]["per_root"]["paired_delta"] == pytest.approx(.85)
    assert a["groups"][1]["greedy_old_return"] is None
    assert b["summary"]["improve"]["changed"] == 1
    assert b["summary"]["improve"]["matched_only"]["per_state"]["paired_delta"] == 0
    assert a["summary"]["preserve"]["matched_only"]["per_state"]["paired_delta"] is None
    json.dumps(a, allow_nan=False)


def test_prompt_and_frozen_tensor_identity(frozen):
    cfg, out, model, kwargs = frozen
    with pytest.raises(IntegrityError, match="same prompt"):
        probe_gr.probe(cfg, 0, FreePolicy([{}, {}], digest="wrong"), model(), **kwargs)
    path = out / "frozen_targets.json"
    record = paired._read(path)
    record["groups"][0]["tensor_record_digest"] = "changed"
    paired._save(path, record)
    with pytest.raises(IntegrityError, match="candidate tensors"):
        probe_gr.probe(cfg, 0, FreePolicy([]), model(), **kwargs)


def test_changed_fork_rejected_before_decoding(frozen):
    cfg, out, model, kwargs = frozen
    store = ForkStore(out / "forks")
    store._path("x").write_text("{}")
    with pytest.raises(IntegrityError, match="changed G-R fork"):
        probe_gr.probe(cfg, 0, FreePolicy([]), model(), **kwargs)


def test_root_and_state_weighting_are_distinct():
    def row(root, changed):
        return dict(root=root, changed=changed, outside=changed, prior_ce=0., student_ce=0.,
                    prior_expected_return=0., student_expected_return=0.,
                    original_return=.8, greedy_old_return=.8, paired_delta=0.)
    report = probe_gr.summarize([row("a", True), row("a", True), row("b", False)])
    assert report["all_states"]["per_root"]["outside"] == .5
    assert report["all_states"]["per_state"]["outside"] == pytest.approx(2/3)
    assert report["matched_only"]["roots"] == 1
