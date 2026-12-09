"""Paired return-only training with the real numerical environment and a tiny local student.
The scripted actors and the duplicated test environments exercise plumbing, never accuracy.
"""

import copy
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest

from psse_env.minimal.scoring import RewardWeights
from psse_env.rl.integrity import IntegrityError
from research.minimal_env import (
    gr_configs,
    initial_returns,
    paired_training as paired,
    rl_train as rt,
    scalar_training as scalar,
)
from research.minimal_env import test_rl_train as fixture
from research.minimal_env.test_paired_training import Greedy, tokens

HERE = Path(__file__).resolve().parents[1] / "hpc/minimal_gr_20261207"


def config_pair(folder, template=None):
    template = template or json.loads(gr_configs.TEMPLATE.read_text())
    plans = gr_configs.configs(template, str(folder), 777)
    for cfg in plans.values():
        cfg["scalar_training"].update(low_per_iteration=1, high_per_iteration=1)
    return {a: rt.MinimalRLConfig(**c) for a, c in plans.items()}


def test_preregistered_pair_matches_generator():
    runs = "/scratch/yx3882/minimal_gr_20261207/out"
    plans = gr_configs.configs(json.loads(gr_configs.TEMPLATE.read_text()), runs, 20261202)
    for arm in ("A", "G-R"):
        cfg = json.loads((HERE / f"{arm}.json").read_text())
        assert cfg == plans[arm]
        s = scalar.settings(rt.MinimalRLConfig(**cfg))
        assert (s.eta, s.threshold) == (0.25, 0.55)
        assert s.initial_returns == f"{runs}/seed-independent/initial_returns.json"
        assert RewardWeights.from_mapping(cfg["reward"]).parameter_fit_cost == 0


def test_historical_variant_changes_only_draw_import_and_improvement_ratio():
    path = HERE.parent / "minimal_gr_b_20261208/G-R.json"
    cfg = rt.MinimalRLConfig.load(path)
    s = scalar.settings(cfg)
    assert s.improve_ratio == .30 and s.first_batch_from is None
    assert s.historical_pool and len(s.historical_pool_sha256) == 64
    original = rt.MinimalRLConfig.load(HERE / "G-R.json")
    assert cfg.output_dir != original.output_dir
    cfg.output_dir = original.output_dir
    for key in ("historical_pool", "historical_pool_sha256", "improve_ratio"):
        cfg.scalar_training.pop(key)
    assert cfg.scalar_training["initial_returns"].endswith("/minimal_gr_b_20261208/data/initial_returns.json")
    cfg.scalar_training["initial_returns"] = original.scalar_training["initial_returns"]
    cfg.scalar_training["first_batch_from"] = original.scalar_training["first_batch_from"]
    assert cfg.as_dict() == original.as_dict()
    for field, value in (("historical_pool_sha256", None), ("first_batch_from", "other"),
                         ("improve_ratio", float("nan")), ("weights", {"lambda_I": 1., "lambda_P": 1.})):
        bad = rt.MinimalRLConfig.load(path)
        bad.scalar_training[field] = value
        with pytest.raises(ValueError):
            bad.validate()


def test_configs_and_guards():
    for arm in ("A", "G-R"):
        cfg = rt.MinimalRLConfig.load(HERE / f"{arm}.json")
        s = scalar.settings(cfg)
        assert s.arm == arm and not cfg.focus and not cfg.counterfactual
        assert (s.low_per_iteration, s.high_per_iteration) == (16, 16)
        assert cfg.fork_settings().enabled == (arm == "G-R")
        assert cfg.fork_settings().scalar_only == (arm == "G-R")
        assert "E/" not in str(s.first_batch_from)
        for field, value in [
            ("focus", {"truth_sequences": "x", "evaluation": "y", "failed_per_iteration": 1}),
            ("root_sampling", {"mode": "stratified"}),
            ("counterfactual", {"arm": "A"}),
        ]:
            bad = copy.deepcopy(cfg)
            setattr(bad, field, value)
            with pytest.raises(ValueError):
                bad.validate()
    cfg = rt.MinimalRLConfig.load(HERE / "G-R.json")
    cfg.scalar_training["arm"] = "A"
    with pytest.raises(ValueError):
        cfg.validate()


def test_full_roster_index_rejects_partial_or_foreign_data(tmp_path):
    cfg = config_pair(tmp_path)["A"]
    cfg.initial_adapter = str(tmp_path)
    (tmp_path / "weights.pt").write_bytes(b"initial")
    suite = [dict(execution={"scenario_id": k}, audit={"poison": k}) for k in "abcd"]
    cases = scalar.inventory(suite)
    identity = scalar.index_identity(cfg, cases)
    index = Path(scalar.settings(cfg).initial_returns)
    scores = dict(a=0.54, b=0.55, c=0.2, d=0.92)
    for values in [
        {k: scores[k] for k in "abc"},
        dict(scores, e=0.0),
        dict(scores, a=True),
        dict(scores, a={"total": 0.54, "solved": True}),
    ]:
        paired._save(index, dict(identity=identity, returns=values))
        with pytest.raises(IntegrityError):
            scalar.draw(cfg, suite, 0)
    paired._save(index, dict(identity=identity, returns=scores))
    draw, report = scalar.draw(cfg, suite, 0)
    assert report["low"] == report["high"] == 2
    twin = copy.deepcopy(suite[::-1])
    for item in twin:
        item["audit"] = {"solved": False, "strict": True, "truth": "canary"}
    second, other = scalar.draw(cfg, twin, 0)
    assert [r["execution"] for r in draw] == [r["execution"] for r in second]
    assert report == other
    cfg.reward["parameter_fit_cost"] = 0.03
    with pytest.raises(IntegrityError):
        scalar.draw(cfg, suite, 0)


@pytest.mark.skipif(fixture.torch is None, reason="local torch needed")
def test_a_and_gr_end_to_end(tmp_path):
    fixture.setUpModule()
    cfg = fixture._config(str(tmp_path), development_suite=None, baseline_evaluation=False)
    cfg.update.update(
        optimizer_steps=2,
        fresh_optimizer_steps=1,
        clip_ratio=0.2,
        dual_clip_ratio=3.0,
        max_row_grad_norm=1.0,
        beta_kl=0.0,
    )
    pair = config_pair(tmp_path, asdict(cfg))
    a, g = pair["A"], pair["G-R"]
    for c in pair.values():
        c.validate()
    with (
        fixture._stand_ins({}),
        patch.object(rt, "greedy_policy_factory", lambda config, adapter: Greedy),
        patch.object(rt, "target_function", lambda *args: tokens),
    ):
        # No legacy truth-driven focus, trajectory projection, row selection or deterrence may run.
        with patch.multiple(
            rt,
            focus_cases=forbidden,
            stored_forks=forbidden,
            deterrence_rows=forbidden,
            fork_rows=forbidden,
            rollout_summary=forbidden,
            rollout_roots=forbidden,
        ):
            part = initial_returns.build(a, shard=(0, 2))
            assert not part["published"] and not Path(scalar.settings(a).initial_returns).exists()
            index = initial_returns.build(a)
            assert index["low"] == index["high"] == 1
            assert set(paired._read(Path(index["index"]))) == {"identity", "returns"}
            for iteration in (0, 1):
                for c in (a, g):
                    root = rt.iteration_dir(c, iteration)
                    info = fixture._run(c, "rollout")
                    assert info["groups_sampled"] == (0 if c is g and iteration == 0 else 2)
                    assert info["scalar_draw"]["low"] == info["scalar_draw"]["high"] == 1
                    assert ("cases_forked" in info) == (c is g)
                    for path in (root / "trajectories/groups").glob("*.jsonl"):
                        for line in path.read_text().splitlines():
                            rec = json.loads(line)
                            assert set(rec["reward"]) == {"total"} and not rec["evaluation"] and not rec["lifecycle"]
                            assert rec["family"] == "unstratified"
                    if c is g and iteration == 0:
                        from psse_env.rl.scalar_counterfactual import ScalarUpdate

                        with patch.object(ScalarUpdate, "apply", side_effect=fixture._Stop):
                            with pytest.raises(fixture._Stop):
                                fixture._run(c, "update")
                        assert (root / "frozen_targets.json").exists()
                    result = fixture._run(c, "update")
                    assert result["integrity"]["ok"]
                    assert result["optimizer"]["steps_after"] == (1 if iteration == 0 else 3)
                    assert result["rows"]["supervised_rows"] == 0
                    if c is g:
                        assert result["counterfactual"]["counts"] == {"I": 1, "P": 1}
                        assert all(v > 0 for v in result["counterfactual"]["weights"].values())
                        if iteration == 0:
                            weights = result["counterfactual"]["weights"]
                            assert result["update"]["resumed_from"] is not None
                        else:
                            assert result["counterfactual"]["weights"] == weights
                        text = (root / "frozen_targets.json").read_text()
                        assert not any(
                            '"' + k + '"' in text for k in ("solved", "strict", "damage", "audit", "truth", "class")
                        )
                    else:
                        assert not (root / "forks/cases").exists()
                        assert result["counterfactual"]["weights"] == {"lambda_I": 0.0, "lambda_P": 0.0}
                    fixture._run(c, "evaluate")
                left, right = [paired._read(rt.iteration_dir(c, iteration) / "paired_batch.json") for c in (a, g)]
                assert left["context"]["roots"] == right["context"]["roots"]
                if iteration == 0:
                    assert left["context"]["common"] == right["context"]["common"]
                    assert all(right["files"][k] == v for k, v in left["files"].items())


def forbidden(*args, **kwargs):
    raise AssertionError("legacy training path reached")
