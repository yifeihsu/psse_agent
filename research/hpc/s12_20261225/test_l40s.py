"""Hardware gates. Never convert a failed GPU inference into an ordinary model action."""
from types import SimpleNamespace
import subprocess
import pytest

import design
import l40s
import runner
import submit
from research.hpc.r1_ab_20261220 import devices

GPU = devices.GPU("GPU-00000000-0000-0000-0000-000000000000","NVIDIA L40S",46068,1)


def model(on="cuda"):
    return SimpleNamespace(parameters=lambda:iter([SimpleNamespace(device=SimpleNamespace(type=on,index=0))]))


def test_label_and_single_worker(monkeypatch):
    assert l40s.CONSTRAINT=="a100|h100|h200|rtx6000|b200|l40s"
    assert l40s.is_l40s("NVIDIA L40S") and not l40s.is_l40s("NVIDIA L40")
    assert not l40s.is_l40s("L40S2")
    jobs=[]
    def record(gpus, argv, count, **kw):
        assert not kw["distributed"] and kw["env"]["GR_MAX_WORKERS_PER_GPU"]=="1"
        jobs.append([argv(i,count)[-1] for i in range(count)])
    monkeypatch.setattr(devices,"_run",record)
    monkeypatch.setattr(runner,"cpu",lambda *a:None)
    for p,cursor in [("rollout",(0,"update")),("update",(0,"evaluate")),("evaluate",(1,"rollout"))]:
        monkeypatch.setattr(runner,"cursor",lambda arm:cursor)
        runner.collect([GPU],"wide4",0,p)
    assert jobs==[["0/1"],["single"],["0/1"]]
    def failed(*a,**kw):
        raise subprocess.CalledProcessError(86,["fixture"])
    monkeypatch.setattr(devices,"_run",failed)
    with pytest.raises(SystemExit) as exc:
        runner.collect([GPU],"wide4",0,"rollout")
    assert exc.value.code==86


def test_no_device_exception_in_episodes_or_cpu_offload():
    from psse_env.minimal.policy import PromptLimitError
    class Policy:
        def __init__(self):
            self._bundle=SimpleNamespace(model=model())
        def act(self,obs):
            if obs=="oom":
                raise RuntimeError("CUDA out of memory. Tried to allocate ...")
            if obs=="kernel":
                raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
            if obs in ("device_memory","input_limit"):
                self._last_action_metrics={"prompt_limit_reason":obs}
                raise PromptLimitError("test too long")
            if obs=="invalid":
                raise ValueError("invalid action")
            return obs
    driver=SimpleNamespace(load_trainable_model=lambda:(model(),"processor",()))
    old_act=Policy.act
    old_model=driver.load_trainable_model
    with l40s.protect_calls(Policy,driver):
        original={"history":[]}
        assert Policy().act(original) is original
        assert driver.load_trainable_model()[1]=="processor"
        for reason in ("oom","kernel","device_memory"):
            with pytest.raises(l40s.CapacityStop):
                try:
                    Policy().act(reason)
                except Exception:
                    pytest.fail("device failure was treated as an invalid policy action")
        with pytest.raises(ValueError):
            Policy().act("invalid")
        with pytest.raises(PromptLimitError):
            Policy().act("input_limit")
        with pytest.raises(l40s.CapacityStop,match="offload"):
            l40s.resident(model("cpu"))
    assert Policy.act is old_act and driver.load_trainable_model is old_model
    assert not l40s.reason(RuntimeError("out of memory on the CPU"))
    assert not l40s.reason(RuntimeError("unexpected optimizer state"))


def test_canary_pass_and_failure(tmp_path,monkeypatch):
    import torch
    monkeypatch.setattr(l40s,"ROOT",tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID","73")
    monkeypatch.setenv("SLURM_RESTART_COUNT","2")
    monkeypatch.setattr(torch.cuda,"is_bf16_supported",lambda:True)
    monkeypatch.setattr(torch.cuda,"max_memory_allocated",lambda:4096)
    monkeypatch.setattr(torch.cuda,"max_memory_reserved",lambda:4096)
    with l40s.guard(GPU,"wide4",1,"rollout"):
        pass
    with pytest.raises(ValueError):
        with l40s.guard(GPU,"wide4",1,"update"):
            raise ValueError("invalid receipt")
    assert not l40s.failure_path("73","2").exists()
    with pytest.raises(SystemExit) as exc:
        with l40s.guard(GPU,"wide4",1,"update"):
            raise torch.cuda.OutOfMemoryError("fixture")
    assert exc.value.code==86
    rec=design.read(l40s.failure_path("73","2"))
    assert rec["reason"]=="cuda_oom" and l40s.verified(rec,"73","2","wide4")
    assert not l40s.verified(rec,"73","1","wide4")
    assert not l40s.verified(rec,"73","2","shared8")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        with l40s.guard(devices.GPU(GPU.uuid,"NVIDIA H200",140000,0),"shared8",0,"update"):
            raise torch.cuda.OutOfMemoryError("fixture")


def test_scheduler_requires_specific_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(submit,"ROOT",tmp_path)
    monkeypatch.setattr(l40s,"ROOT",tmp_path)
    monkeypatch.setattr(submit,"J",tmp_path/"jobs")
    (tmp_path/"audit").mkdir()
    (tmp_path/"SHA256SUMS").write_text("fixture")
    sent=[]
    def fake(cmd,**kw):
        sent.append(cmd)
        return str(len(sent))
    monkeypatch.setattr(submit.subprocess,"check_output",fake)
    monkeypatch.setattr(submit,"account",lambda job:[job,"FAILED","86:0","80","gl017","2","start"])
    submit.pair("fresh8",0,"sig")
    (tmp_path/"audit/1-2.started").touch()
    marker=dict(job="1",restart="2",gpu=GPU.name,reason="cuda_oom",arm="fresh8",iteration=2,operation="update")
    design.save(l40s.failure_path("1","2"),marker)
    submit.verify("fresh8",0,"1","sig")
    assert len(sent)==4 and "--constraint="+devices.CONSTRAINT in sent[2]
    assert all("l40s" not in v for v in sent[2])
    assert design.read(submit.J/"no-l40s.json")==marker
    submit.pair("fresh8",0,"sig")
    assert len(sent)==4
    submit.pair("repeat8",0,"sig")
    assert "--constraint="+devices.CONSTRAINT in sent[4]
    with pytest.raises(RuntimeError,match="not a scheduler"):
        submit.verify("repeat8",0,"5","sig")
    assert len(sent)==6
