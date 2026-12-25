"""Data and optimizer checks. No local policy outcome is an accuracy estimate."""
import copy
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
from design import PLAN, SEED, read, rid, sha
import rosters
from scoring_pass import shard
from prepare import training_config
from handoff import import_first, inherit, core
from research.minimal_env import (rl_train as rt, paired_training as pt, scalar_training as st,
                                   initial_returns, test_rl_train as fixture)
from research.minimal_env.test_paired_training import Greedy
from research.minimal_env.test_scalar_driver import config_pair
from psse_env.rl.integrity import IntegrityError


def population():
    family, values = {}, {}
    for f, n in PLAN.items():
        for j in range(n):
            k = f"{f}-{j}"
            family[k] = f
            values[k] = (-.55 + .01*(j%3)) if j % 5 == 0 else (.55 + .01*(j%42))
    return family, values


def test_balanced_and_independent():
    f, v = population()
    p = rosters.build(f, v)
    assert p == rosters.build(dict(reversed(list(f.items()))), dict(reversed(list(v.items()))))
    rows = p["draws"]
    assert all(sum(map(len, rows[k])) == (128 if k=="wide4" else 64 if k=="shared8" else 256) for k in rows)
    assert len(set(sum(rows["repeat8"],[]))) == 64
    assert len(set(sum(rows["wide4"],[]))) == 128
    assert sum(len(row)*8 for row in rows["fresh8"]) == 2048
    assert all(sum(g.values()) == 32 for g in p["quota"].values())
    assert all(len(set(sum(rows[k],[])))==len(sum(rows[k],[])) for k in ("shared8","wide4","fresh8"))
    corrupt = copy.deepcopy(rows)
    corrupt["fresh8"][6][0] = rows["fresh8"][0][0]
    with pytest.raises(RuntimeError):
        rosters.validate(corrupt, f, v)
    with pytest.raises(rosters.Shortage):
        rosters.build(f, {k:.55 for k in f})
    # >=128 cases can still have insufficient capacity when split by family.
    with pytest.raises(rosters.Shortage):
        rosters.quotas({k:10 for k in PLAN}, "low")
    with pytest.raises(RuntimeError):
        rosters.build(f, {**v, next(iter(f)):True})


def test_index_resume_across_different_devices():
    for counts in itertools.product(range(1,5), repeat=4):
        all_parts = []
        for p, n in enumerate(counts):
            ids = []
            for j in range(n):
                a, b = shard(p,4,j,n)
                ids.extend(range(a,1063,b))
            assert sorted(ids) == list(range(p,1063,4))
            all_parts.extend(ids)
        assert sorted(all_parts) == list(range(1063))


def test_scalar_schedule_pinning_and_legacy_compatibility(tmp_path):
    cfg = config_pair(tmp_path)["A"]
    cfg.initial_adapter = str(tmp_path)
    (tmp_path/"weights.pt").write_bytes(b"initial")
    roots = [dict(execution={"scenario_id": k}, audit={"truth": k}) for k in "abcd"]
    index = Path(st.settings(cfg).initial_returns)
    pt._save(index, dict(identity=st.index_identity(cfg,st.inventory(roots)), returns=dict(a=-.5,b=.55,c=.54,d=.99)))
    legacy = pt._fingerprint(cfg,rt.load_manifest(cfg))
    cfg.scalar_training["ordered_draws"] = None
    assert pt._fingerprint(cfg,rt.load_manifest(cfg)) == legacy
    cfg.scalar_training["ordered_draws"] = [["a","b"],["c","d"]]
    for x in roots:
        x["audit"] = {"truth": object()}
    assert list(map(rid,st.draw(cfg, roots[::-1], 0)[0])) == ["a","b"]
    assert list(map(rid,st.draw(cfg, roots[::-1], 1)[0])) == ["c","d"]
    assert pt._fingerprint(cfg,rt.load_manifest(cfg)) != legacy
    with pytest.raises(IntegrityError):
        st.draw(cfg,roots,2)
    pt.bind_run(cfg)
    for bad in ([["a","x"]],[["a","c"]],[["a","b","c"]],[["a","b"],["x","z"]]):
        cfg.scalar_training["ordered_draws"] = bad
        with pytest.raises(IntegrityError):
            st.draw(cfg,roots,0)
    cfg.scalar_training["ordered_draws"] = [["c","b"]]
    with pytest.raises(IntegrityError):
        pt.bind_run(cfg)
    cfg.scalar_training["ordered_draws"] = [["a","a"]]
    with pytest.raises(ValueError):
        st.settings(cfg)


def test_config_control(tmp_path):
    template = asdict(fixture._config(str(tmp_path), development_suite=None, baseline_evaluation=False))
    plan = rosters.build(*population())
    configs = {a:rt.MinimalRLConfig(**training_config(template,tmp_path,a,d)) for a,d in plan["draws"].items()}
    for a,c in configs.items():
        c.validate()
        assert core(c) == core(configs["shared8"])
        assert c.seed == SEED and c.evaluated(0) is False  # fixture has no dev suite
        assert not c.fork_settings().enabled and st.settings(c).arm == "A"
        assert (st.settings(c).low_per_iteration+st.settings(c).high_per_iteration)*c.samples_per_root==256


@pytest.mark.skipif(fixture.torch is None,reason="torch required")
def test_paired_import_and_branch_resume(tmp_path):
    fixture.setUpModule()
    cfg = fixture._config(str(tmp_path), baseline_evaluation=False)
    cfg.update.update(optimizer_steps=2, fresh_optimizer_steps=1, clip_ratio=.2, dual_clip_ratio=3.,
                      max_row_grad_norm=1., beta_kl=0.)
    base = config_pair(tmp_path, asdict(cfg))["A"]
    rows = {}
    for block in range(4):
        for j, root in enumerate(fixture.ROOTS):
            r = copy.deepcopy(root)
            k = f"case{block}_{j}"
            r["execution"]["scenario_id"] = k
            rows[k] = r
    train = tmp_path/"train.json"
    train.write_text(json.dumps(list(rows.values())))
    base.training_suite = str(train)
    state = {}
    with fixture._stand_ins(state),patch.object(rt,"greedy_policy_factory",lambda config,adapter:Greedy):
        index = initial_returns.build(base)
        assert index["low"] == index["high"] == 4
        groups = [list(rows)[i:i+2] for i in range(0,8,2)]
        def new(name, schedules, k):
            c = copy.deepcopy(base)
            c.output_dir = str(tmp_path/name)
            c.samples_per_root = k
            n = len(schedules[0])//2
            c.scalar_training.update(ordered_draws=schedules,low_per_iteration=n,high_per_iteration=n)
            c.validate()
            return c
        shared = new("common",groups[:2],8)
        wide = new("wide",[groups[0]+groups[2],groups[1]+groups[3]],4)
        for i in (0,1):
            info = fixture._run(shared,"rollout")
            assert info["groups_sampled"] == 2
            if not i:
                witness = import_first(shared, wide)
                assert witness["shared"] == 8 and witness == import_first(shared,wide)
                got = fixture._run(wide,"rollout")
                assert got["groups_sampled"] == 2
                pt.verify_rollout(wide, rt.load_manifest(wide))
                for key,h in witness["hashes"].items():
                    target = rt.iteration_dir(wide,0)/"trajectories/groups"/(key+".jsonl")
                    origin = rt.iteration_dir(shared,0)/"trajectories/groups"/(key+".jsonl")
                    assert sha(target) == h and target.read_bytes() == b"".join(origin.read_bytes().splitlines(keepends=True)[:4])
            else:
                assert fixture._run(wide,"rollout")["groups_sampled"] == 4
            for c in (shared, wide):
                update = fixture._run(c,"update")
                assert update["optimizer"]["steps_after"] == 1+2*i and update["rows"]["supervised_rows"]==0
                fixture._run(c,"evaluate")
        left = new("repeat",groups[:2]*2,8)
        right = new("fresh",groups,8)
        for branch in (left, right):
            receipt = inherit(shared, branch, expected_steps=3)
            assert receipt == inherit(shared,branch,expected_steps=3)
            assert rt.load_manifest(branch).iteration == 2
            assert fixture._run(branch,"rollout")["groups_sampled"] == 2
            with patch.object(rt,"load_trainable_model",side_effect=fixture._Stop):
                with pytest.raises(fixture._Stop):
                    fixture._run(branch,"update")
            result = fixture._run(branch,"update")
            assert result["optimizer"]["steps_before"] == 3 and result["optimizer"]["steps_after"] == 5
            assert result["optimizer"]["continuity_since_iteration"] == 0
            fixture._run(branch,"evaluate")
        assert rt.load_manifest(shared).iteration == 2
        assert read(Path(left.output_dir)/"parent.json")==read(Path(right.output_dir)/"parent.json")
        assert read(rt.iteration_dir(left,2)/"roots.json")!=read(rt.iteration_dir(right,2)/"roots.json")
        (rt.iteration_dir(left,1)/"optimizer.pt").write_bytes(b"broken")
        with pytest.raises(RuntimeError,match="stale"):
            inherit(shared,left,expected_steps=3)
