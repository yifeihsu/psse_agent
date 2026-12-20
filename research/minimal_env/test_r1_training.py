"""Actual paired driver, numerical kernel and two updates using tiny scripted policies."""
from pathlib import Path
import json
from dataclasses import asdict
from unittest.mock import patch

import pytest

from psse_env.rl.integrity import IntegrityError
from psse_env.rl.recovery_margin import MarginUpdate, RATIO
from research.minimal_env import rl_train as rt, paired_training as pt, initial_returns
from research.minimal_env import test_rl_train as fixture
from research.minimal_env.r1_training import RecoveryPlanner
from research.minimal_env.test_paired_training import Greedy, tokens
from research.minimal_env.test_scalar_driver import config_pair, forbidden


def test_r1_budgets_and_deduplicates_undo():
    planner = RecoveryPlanner()
    line = dict(tool="correct_parameters", arguments={"line": 9})
    obs = dict(history=[dict(action=line)], current_version=2, versions=[dict(version=2, parent=1)])
    assert not planner.visit(dict(history=[]),line)
    assert planner.visit(obs,line)
    p = [(t,"own_decoding",None,None,None,None)
         for t in ("undo","correct_measurements","correct_topology","inspect")]
    p.append(("finish","given",None,None,dict(tool="finish",arguments={"outcome":"resolved"}),None))
    out = planner.select(obs,line,p)
    assert len(out)==3 and out[0][4]==dict(tool="undo",arguments={"version":1})
    assert sum(t[0]=="undo" for t in out)==1
    assert not any(t[0]=="undo" for t in planner.select(obs,dict(tool="undo",arguments={}),p))
    assert planner.visit(obs,line) and not planner.visit(obs,line)


def clone_case(r,n):
    i=r["execution"]["scenario_id"]
    return json.loads(json.dumps(r).replace(i,i+"_"+str(n)))


def test_r1_pair_full_driver_and_restart(tmp_path):
    pytest.importorskip("torch")
    fixture.setUpModule()
    cfg=fixture._config(str(tmp_path), baseline_evaluation=False)
    dev=tmp_path/"validation.json"
    dev.write_text(json.dumps([clone_case(r,9)for r in fixture.ROOTS]))
    cfg.development_suite=str(dev)
    Path(cfg.training_suite).write_text(json.dumps([clone_case(r,i)for i in range(4)for r in fixture.ROOTS]))
    cfg.update.update(optimizer_steps=8, fresh_optimizer_steps=1, clip_ratio=.2,
                      dual_clip_ratio=3., max_row_grad_norm=1., beta_kl=0.)
    pair=config_pair(tmp_path,asdict(cfg))
    a,b=pair["A"],pair["G-R"]
    b.scalar_training.update(arm="R1-B")
    for x in (a,b):
        x.scalar_training.update(low_per_iteration=4,high_per_iteration=4)
        x.evaluate_every=1
        x.validate()
    with (fixture._stand_ins({}),patch.object(rt,"greedy_policy_factory",lambda c,ad:Greedy),
          patch.object(rt,"target_function",lambda *args:tokens),
          patch.multiple(rt,focus_cases=forbidden,stored_forks=forbidden,deterrence_rows=forbidden,
                         fork_rows=forbidden,rollout_summary=forbidden,rollout_roots=forbidden)):
        index=initial_returns.build(a)
        assert index["low"]==index["high"]==4
        for it in [0,1]:
            for x in (a,b):
                d=rt.iteration_dir(x,it)
                for s in [(0,2),(1,2)]:
                    v=fixture._run(x,"rollout",shard=s)
                    assert v["groups_sampled"]==(0 if x is b and not it else 4)
                fixture._run(x,"rollout")
                if x is b and not it:
                    with patch.object(MarginUpdate,"apply",side_effect=fixture._Stop):
                        with pytest.raises(fixture._Stop):fixture._run(x,"update")
                    assert (d/"r1_targets.json").exists()
                    scores=d/"r1_scores.json"
                    original=scores.read_bytes()
                    scores.write_text("{}")
                    with pytest.raises(IntegrityError):fixture._run(x,"update")
                    scores.write_bytes(original)
                u=fixture._run(x,"update")
                assert u["integrity"]["ok"] and u["rows"]["supervised_rows"]==0
                assert u["optimizer"]["steps_after"]==1+8*it
                if x is b:
                    if not it:assert u["update"]["resumed_from"] is not None
                    assert u["counterfactual"]["arm"]=="R1-B"
                    assert u["counterfactual"]["counts"]["improve"]>0
                    assert not any('"'+k+'"' in (d/"r1_targets.json").read_text()
                                   for k in ("strict","solved","damage","audit","truth","class"))
                    steps=[z["result"]for z in u["update"]["auxiliary"]["steps"]]
                    assert all(0<=z["ratio"]<=RATIO+1e-8 for z in steps)
                    assert any(z["ratio"]>0 for z in steps)
                else:
                    assert not (d/"forks").exists()
                for s in [(0,2),(1,2)]:
                    fixture._run(x,"evaluate",shard=s)
                fixture._run(x,"evaluate")
                assert len(json.loads((d/"evaluation.json").read_bytes())["episodes"])==len(fixture.ROOTS)
            left,right=[pt._read(rt.iteration_dir(x,it)/"paired_batch.json") for x in (a,b)]
            assert left["context"]["roots"]==right["context"]["roots"]
            if not it:
                assert left["context"]["common"]==right["context"]["common"]
                assert all(right["files"][k]==v for k,v in left["files"].items())
    for x in (a,b):
        m=rt.load_manifest(x)
        assert (m.iteration,m.phase)==(2,"rollout")
