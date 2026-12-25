"""Exercise the runner, evidence checks, preemption and dependency handling with no Slurm calls."""
import subprocess

import pytest
import design
from design import save
import runner
import submit
import evidence
from research.hpc.r1_ab_20261220 import devices


def test_one_gpu_sharding_and_barrier(monkeypatch,tmp_path):
    monkeypatch.setattr(runner,"ROOT",tmp_path)
    seen = []
    close = []
    state = ["rollout"]
    gpu = devices.GPU("GPU-00000000-0000-0000-0000-000000000000","H200",141000,3)
    gpus = [gpu]
    def record(gpus,argv,count,**kw):
        assert not kw["distributed"] and len(gpus)==1
        seen.extend(argv(i,count)[-1] for i in range(count))
        if argv(0,count)[-2] == "update":
            state[0]="evaluate"
    def final(op,arm,i,mode,tag):
        assert tag == "close" and mode == "rollout"
        state[0]="update"
        close.append(op)
    monkeypatch.setattr(runner,"cpu",final)
    monkeypatch.setattr(devices,"_run",record)
    monkeypatch.setattr(runner,"cursor",lambda arm:(0,state[0]))
    runner.collect(gpus,"shared8",0,"rollout")
    runner.collect(gpus,"shared8",0,"update")
    assert seen == ["0/3","1/3","2/3","single"] and close == ["phase"]
    def fail(*a,**k):
        raise subprocess.CalledProcessError(1,"bad shard")
    monkeypatch.setattr(devices,"_run",fail)
    with pytest.raises(subprocess.CalledProcessError):
        runner.collect(gpus,"shared8",0,"evaluate")
    assert close == ["phase"]
    with pytest.raises(RuntimeError):
        runner.collect([gpu,gpu],"wide4",0,"update")


def test_single_card_chain_and_requeue(tmp_path,monkeypatch):
    j = tmp_path/"jobs"
    j.mkdir()
    for mod in (submit,evidence):
        monkeypatch.setattr(mod,"ROOT",tmp_path)
    monkeypatch.setattr(submit,"J",j)
    (tmp_path/"SHA256SUMS").write_text("test")
    commands=[]
    def fake(cmd,**kwargs):
        assert cmd[0]=="sbatch" and not any(v.startswith("--partition") for v in cmd)
        assert "--requeue" in cmd and "--account=torch_pr_627_general" in cmd
        commands.append(cmd)
        return str(310+len(commands))
    monkeypatch.setattr(submit.subprocess,"check_output",fake)
    submit.pair("shared8",0,"sig")
    submit.pair("shared8",0,"sig")
    assert len(commands)==2 and "--gres=gpu:1" in commands[0]
    assert "--constraint=a100|h100|h200|rtx6000|b200|l40s" in commands[0]
    assert "--dependency=afterany:311" in commands[1] and all("--gres" not in a for a in commands[1])
    assert commands[0][-4:]==["train","shared8","0","sig"]
    assert commands[1][-5:]==["verify","shared8","0","311","sig"]
    monkeypatch.setattr(submit,"output",lambda args:
        "311|PREEMPTED|0:0|1000|ga123|0|2026-12-20\n311|TIMEOUT|0:0|5000|ga124|1|2026-12-21")
    submit.verify("shared8",0,"311","sig")
    assert len(commands)==4 and submit.job_id("shared8-1")=="313"
    assert design.read(j/"terminal-shared8-0.json")["reason"]=="scheduler_timeout"
    monkeypatch.setattr(submit,"output",lambda args:"313|FAILED|1:0|100|ga124|0|2026-12-22")
    with pytest.raises(RuntimeError,match="not a scheduler failure"):
        submit.verify("shared8",1,"313","sig")
    assert len(commands)==4
    with pytest.raises(RuntimeError,match="limit"):
        submit.pair("repeat8",14,"sig")
    with pytest.raises(RuntimeError):
        submit.wide("999","sig")


def test_verified_common_releases_independent_branches_once(monkeypatch,tmp_path):
    for mod in (submit,evidence):
        monkeypatch.setattr(mod,"ROOT",tmp_path)
    j = tmp_path/"jobs"
    j.mkdir()
    (j/"shared8-0.id").write_text("1")
    monkeypatch.setattr(submit,"J",j)
    (tmp_path/"SHA256SUMS").write_text("test")
    ids = [f"c{t}" for t in range(32)]
    save(tmp_path/"protocol.json",dict(draws=dict(shared8=[ids])))
    batch = dict(context=dict(roots=ids),files={k:k for k in ids})
    save(evidence.location("shared8",0)/"paired_batch.json",dict(batch,sha256=design.digest(batch)))
    calls = []
    def fake(cmd,**kw):
        calls.append(cmd)
        return str(len(calls)+100)
    monkeypatch.setattr(submit.subprocess,"check_output",fake)
    monkeypatch.setattr(evidence,"accepted",lambda a,i:str(i))
    marker = tmp_path/"reports/shared8/complete.json"
    save(marker,dict(arm="shared8",ready=2,protocol="sig",reports=["0","1"]))
    save(tmp_path/"runs/shared8/manifest.json",dict(iteration=2,phase="rollout"))
    submit.wide("1","sig")
    assert len(calls)==2
    submit.finish("shared8","1",0,"sig")
    submit.finish("shared8","1",0,"sig")
    assert len(calls)==6 and [c[-3] for c in calls[::2]]==["wide4","repeat8","fresh8"]


def test_panel_and_exact_test():
    dev = [str(x)for x in range(306)]
    rows = [dict(scenario_id=x,actions=["finish"],solved=True,strict_solved=True,damaged=0,
                 declared="resolved",reward=.97,**{"class":"control_rx"}) for x in dev]
    obj = dict(episodes=rows,settings=dict(decoding="greedy",max_actions=16),summary=dict(totals=dict(solved=306)))
    data,t = evidence.panel(obj,dev)
    assert t["strict"]==306 and evidence.compare(data,data)["physical"]["exact_p"]==1.
    assert evidence.paired(dict.fromkeys(dev[:6],1),dict.fromkeys(dev[:6],0))["exact_p"]==.03125
    rows.pop()
    with pytest.raises(RuntimeError):
        evidence.panel(obj,dev)
