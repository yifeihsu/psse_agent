"""Protocol, phase driver and input checks. Only the paired R1 directory is writable."""
from __future__ import annotations

import os
import sys
import subprocess
from pathlib import Path

from design import ROOT, PREVIOUS, PARENT, A41, PREVIOUS_SHA, ARMS, STEPS, SEED, check, read, save, sha, schedule
from research.minimal_env import gr_configs, initial_returns, paired_training as pt, rl_train as rt, scalar_training as st
from psse_env.rl.recovery_margin import RATIO, MARGIN, THRESHOLD, VERSION
from psse_env.minimal.scoring import RewardWeights

HERE=Path(__file__).resolve().parent
VAL_INFO_SHA="6f595c4809e50f18dcde99aa69d473c2777f857bb2a0e52b1143527b8060e3fb"
def paths(arm):
    check(arm in ARMS, "unknown arm")
    return ROOT/(arm+".json"), ROOT/"runs"/arm


def config_objects(parent,base):
    src=dict(parent,training_suite=str(base/"data/train.json"),evaluate_every=1,
             evaluate_every_iteration=True,baseline_evaluation=False,baseline_from=None)
    ref=gr_configs.configs(src,str(base),SEED,str(base/"data/returns.json"))
    a,b=ref["A"],ref["G-R"]
    a["output_dir"]=str(base/"runs"/ARMS[0])
    b["output_dir"]=str(base/"runs"/ARMS[1])
    b["scalar_training"].update(arm="R1-B",first_batch_from=a["output_dir"])
    return {ARMS[0]:a,ARMS[1]:b}


def prepare():
    check(not (ROOT/"jobs"/"pair-0.id").exists(),"already launched")
    check(sha(PREVIOUS/"protocol.json")==PREVIOUS_SHA,"source protocol mismatch")
    spec=read(PREVIOUS/"protocol.json")
    check(sha(PREVIOUS/"base.json")==spec["configs"]["base"],"base config")
    base=read(PREVIOUS/"base.json")
    old=rt.MinimalRLConfig.load(PREVIOUS/"base.json")
    check(sha(old.training_suite)==spec["train_sha"] and sha(old.development_suite)==spec["val_sha"],"suite hash")
    check(sha(PARENT/"data/val.info")==VAL_INFO_SHA,"dev order receipt")
    check(sha(PREVIOUS/"returns.json")==spec["index_sha"],"return hash")
    initial=Path(old.initial_adapter)
    for file,h in zip(("adapter_config.json","adapter_model.safetensors"),spec["adapter"]):
        check(sha(A41/file)==sha(initial/file)==h,"A41 mismatch")
    check(initial==PARENT/"frozen/A41" and old.samples_per_root==8 and old.max_actions==16,"start or budget")
    check(RewardWeights.from_mapping(old.reward).parameter_fit_cost==0,"unexpected intervention cost")
    check(old.update_settings(0).fresh_optimizer_steps==1 and old.update_settings(1).optimizer_steps==8,"steps")
    original=rt.load_suite(old.training_suite)
    initial_returns.check_source(old,original)
    src=pt._read(PREVIOUS/"returns.json")
    check(src["identity"]==st.index_identity(old,st.inventory(original)),"wrong initial index")
    expected=read(HERE/"draws.json")
    check(schedule(spec,src["returns"])==expected,"local roster differs from remote")
    pool={k:v for k,v in src["returns"].items()if k not in expected["excluded"]}
    subset=[z for z in original if z["execution"]["scenario_id"] in pool]
    del original
    check(len(subset)==len(pool)==1398,"incorrect training pool")
    train=ROOT/"data/train.json"
    save(train,subset)
    val=[r["execution"]["scenario_id"]for r in rt.development_roots(old)]
    check(len(set(val))==len(val)==306 and not set(val)&set(pool),"train/dev overlap")
    check(val==[e[0]for e in read(PARENT/"data/val.info")["keys"]],"validation order")
    configs=config_objects(base,ROOT)
    common=[]
    files=[train,Path(old.development_suite),initial/"adapter_model.safetensors",initial/"adapter_config.json"]
    for arm,c in configs.items():
        path,folder=paths(arm)
        save(path,c)
        cfg=rt.MinimalRLConfig.load(path)
        cfg.validate()
        dest=Path(cfg.scalar_training["initial_returns"])
        if arm==ARMS[0]:
            identity=st.index_identity(cfg,st.inventory(subset))
            pt._save(dest,dict(identity=identity,returns=pool),immutable=True)
            stamp=dest.with_name(dest.name+".source.json")
            pt._save(stamp,dict(index=sha(dest),source=initial_returns.source_stamp(cfg)),immutable=True)
            files.extend([dest,stamp])
        files.append(path)
        audit=rt.check(cfg)
        check(audit["ok"],audit)
        save(ROOT/"audit"/(arm+".check.json"),audit)
        pt.bind_run(cfg)
        m=rt.load_manifest(cfg)
        check((m.iteration,m.phase)==(0,"rollout") and Path(m.current_adapter)==initial,"unexpected start")
        common.append(pt._fingerprint(cfg,m))
        for j in range(2):
            drawn,meta=st.draw(cfg,subset,j)
            check([r["execution"]["scenario_id"]for r in drawn]==expected["draws"][j],"wrong draw")
            check(meta["low"]==64 and meta["high"]==1334,"wrong strata")
    check(common[0]==common[1],"non-treatment settings differ")
    protocol=dict(expected,arms=list(ARMS),steps=list(STEPS),files={str(p):sha(p)for p in files},
                  dev=val,version=VERSION,margin=MARGIN,gradient_cap=RATIO,threshold=THRESHOLD,
                  commit=(ROOT/"COMMIT").read_text().strip(),common=common[0],rounds=2)
    save(ROOT/"protocol.json",protocol)
    print("PREPARED",common[0],sha(ROOT/"protocol.json"),len(val),flush=True)


def cfg_for(arm):
    spec=read(ROOT/"protocol.json")
    path,run=paths(arm)
    check(sha(path)==spec["files"][str(path)],"config changed")
    cfg=rt.MinimalRLConfig.load(path)
    check(Path(cfg.output_dir)==run and (arm=="R1-A")== (st.settings(cfg).arm=="A"),"wrong target")
    check(spec["commit"]==(ROOT/"COMMIT").read_text().strip(),"wrong source")
    return cfg


def batch_receipt(i):
    spec=read(ROOT/"protocol.json")
    left,right=[pt._read(paths(k)[1]/f"iteration_{i:03d}"/"paired_batch.json")for k in ARMS]
    check(left["context"]["roots"]==right["context"]["roots"]==spec["draws"][i],"mismatched cases")
    check(left["context"]["arm"]=="A" and right["context"]["arm"]=="R1-B","wrong arm")
    check(len(left["files"])==32 and len(right["files"])==64,"batch size")
    if i==0:
        check(left["context"]["common"]==right["context"]["common"]==spec["common"],"starting weights")
        check(all(right["files"].get(k)==v for k,v in left["files"].items()),"shared sample mismatch")
    result=dict(draw=spec["draws"][i],first_identical=i==0,examples=256,hashes=[pt.digest(z)for z in (left,right)])
    save(ROOT/"audit"/f"batch{i}.json",result)
    return result


def validate_runtime():
    spec=read(ROOT/"protocol.json")
    for f,h in spec["files"].items():
        check(h==sha(f),f"changed input {f}")
    for arm in ARMS:
        cfg=cfg_for(arm)
        m=rt.load_manifest(cfg)
        check((m.phase in ("rollout","update","evaluate") and m.iteration in (0,1)) or
              (m.iteration,m.phase)==(2,"rollout"),"bad manifest")
        if m.iteration:
            d=rt.iteration_dir(cfg,m.iteration-1)
            check((d/"optimizer.pt").is_file() and Path(m.current_adapter)==d/"adapter","missing carried state")
        if m.phase=="update":pt.verify_rollout(cfg,m)
        print("cursor",arm,m.iteration,m.phase,flush=True)


def phase(op,arm,it,shard=None):
    cfg=cfg_for(arm)
    m=rt.load_manifest(cfg)
    check(it in (0,1) and (m.iteration,m.phase)==(it,op),"manifest drift")
    d=rt.iteration_dir(cfg,it)
    spec=read(ROOT/"protocol.json")
    if op=="update":
        check(shard is None,"single GPU updates")
        check((ROOT/"audit"/f"batch{it}.json").is_file(),"joint receipt needed")
        if not it:check(pt._fingerprint(cfg,m)==spec["common"],"starting fingerprint changed")
    if op in ("evaluate","rollout") and shard is None:
        eval_mode=op=="evaluate"
        path=d/("evaluation/episodes"if eval_mode else "trajectories/groups")
        keys=spec["dev"]if eval_mode else spec["draws"][it]
        check(set(keys)=={f.stem for f in path.glob("*.json"if eval_mode else "*.jsonl")},"partial shards")
        if arm=="R1-B"and not eval_mode:
            check(set(keys)=={f.stem for f in (d/"forks/cases").glob("*.json")},"partial interventions")
    result=rt.run_phase(cfg,op,shard=shard,progress=rt._print_progress)
    if shard is None and op=="update":
        check(result["integrity"]["ok"] and result["optimizer"]["steps_after"]==STEPS[it],"update failed")
        check(result["rows"]["supervised_rows"]==0 and (d/"optimizer.pt").is_file(),"unexpected rows or state")
        check((d/"adapter/adapter_model.safetensors").is_file(),"no checkpoint")
    if shard is None and op=="evaluate":
        ev=read(d/"evaluation.json")
        check([v["scenario_id"]for v in ev["episodes"]]==spec["dev"],"partial eval")
        check(all(len(e["actions"])<=16 for e in ev["episodes"]),"episode overflow")
    print("FINISHED",arm,op,it,shard,flush=True)


def main(args):
    op=args[0]
    if op=="prepare":return prepare()
    if op=="validate":return validate_runtime()
    if op=="joint":return batch_receipt(int(args[1]))
    op,arm,it,part=args
    it=int(it)
    if part!="finish":
        import torch,devices
        gpu=devices.verify_worker(torch)
        print("training process",op,arm,it,gpu,flush=True)
    if op=="probe":
        from probe import worker
        return worker(cfg_for(arm),arm,it,*rt.parse_shard(part))
    return phase(op,arm,it,None if part in ("finish","single")else rt.parse_shard(part))


if __name__=="__main__":
    main(sys.argv[1:])
