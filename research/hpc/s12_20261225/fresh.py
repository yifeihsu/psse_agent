"""CPU-only generation, reference screening and overlap checks. No optimizer inputs from truth."""
from __future__ import annotations
import os,sys,tempfile,collections,concurrent.futures,time
from pathlib import Path

from design import ROOT,E2,PLAN,GEN_SEED,check,digest,identity,read,rid,save,sha
from research.compound_errors.build_suite import GENERATOR_OPTIONS,class_seed,envelope_of
from psse_env.minimal.env import MinimalDiagnosisEnv,execution_part
from psse_env.minimal.kernel import NumericalKernel
from psse_env.minimal.truth import build_success
from psse_env.providers.scenario_generator import Round0ScenarioGenerator

def tasks(wave=0,smoke=False):
    check(wave>=0,"wave")
    out=[]
    for family,n in PLAN.items():
        count=1 if smoke else (n if wave==0 else n//2)
        for j in range(0,count,8):
            seed=class_seed(GEN_SEED+wave,("smoke-"if smoke else "main-")+family+"-"+str(j//8))
            out.append([family,j//8,min(count-j,8),seed])
    check(len({t[-1]for t in out})==len(out),"seed collision")
    return out

def generate(args):
    folder,task=args
    name,k,n,seed=task
    path=folder/f"{name}-{k:03d}.json"
    if not path.exists():
        with tempfile.TemporaryDirectory(prefix="s12draw_")as tmp:
            g=Round0ScenarioGenerator(seed=seed,derived_case_dir=tmp,compound_only=True,compound_solo_effects=False,**GENERATOR_OPTIONS)
            spec=next(x for x in g.compound_classes if x.name==name)
            cases=[envelope_of(r)for r in g._build_compound_class(spec,n)]
            check(len(cases)==n,(task,len(cases),g.skipped[-3:]))
        with tempfile.TemporaryDirectory(prefix="s12gate_")as tmp:
            env=MinimalDiagnosisEnv(kernel=NumericalKernel(derived_case_dir=tmp),max_actions=16,table_versions=2)
            passed=[]
            for x in cases:
                check(execution_part(x)["scenario_id"]==rid(x)and x["audit"]["compound"]["class"]==name,"case")
                check(len(x["execution"]["metadata"]["parameter_scans"]["z_scans"])==8,"scans")
                result=build_success(x,env,max_orders=6,opening_inspection=True)
                # Historical prefilter only. Never persist the reference actions.
                if result["solved"] and all(v["result"]["status"]=="ok"for v in result["steps"]):
                    check(len(result["steps"])<=16,"reference overflow")
                    passed.append(rid(x))
            save(path,dict(job=task,roots=cases,eligible=passed,
                           rejected=dict(collections.Counter(z["reason"] for z in g.skipped))))
    p=read(path)
    check(p["job"]==task and len(p["roots"])==n,"case receipt mismatch")
    return len(p["eligible"])

def history(base):
    old=read(base/"old.json")
    check(set(old)=={"train","dev300"} and old["train"]["count"]==2550 and old["dev300"]["count"]==300,"original suites")
    check(sha(base/"old.json")=="79ac069cab49738cb2dda334eb1e8592918ffe5bde99f6a680a47fda58014c13","old keys changed")
    for f in sorted(base.glob("*.info")):
        z=read(f)
        if z["group"]=="fit6":
            check(z["keys"]==read(base/"nat0.info")["keys"],"unexpected fit6 source")
            continue
        old[z["group"]]=z
    check(set(old)>={"nat0","nat1","hard0","hard1","hard2","val","hold"},"missing independent panels")
    check(old["val"]["count"]==306,"validation IDs")
    return old

def exclusions(hist):
    used=[set()for _ in range(4)]
    for name,v in hist.items():
        check(len(v["keys"])==v["count"],name+" count")
        for row in v["keys"]:
            check(len(row)==4,"identity width")
            for bucket,key in zip(used,row):bucket.add(key)
    return used

def generate_all(base,wave,nworkers,part=0,parts=1,smoke=False):
    ts=tasks(wave,smoke)[part::parts]
    check(0<=part<parts and ts,"bad CPU shard")
    folder=base/"blocks"/str(wave)
    folder.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=nworkers)as pool:
        futures=[pool.submit(generate,(folder,task))for task in ts]
        passed=0
        for j,f in enumerate(concurrent.futures.as_completed(futures),1):
            passed+=f.result()
            if j%5==0 or j==len(ts):
                print("wave",wave,"part",part,j,len(ts),"kept",passed,"seconds",round(time.monotonic()-start),flush=True)

def consolidate(base,hist,wave,smoke=False):
    old=history(hist)
    if (base/"additional.json").is_file():old.update(read(base/"additional.json"))
    used=exclusions(old)
    initial=list(map(len,used))
    accepted=[];ledger=[];drops=collections.Counter();seeds=set()
    for w in range(wave+1):
        for job in tasks(w,smoke):
            name,k,n,seed=job
            check(seed not in seeds,"duplicate generator seed");seeds.add(seed)
            p=read(base/"blocks"/str(w)/f"{name}-{k:03d}.json")
            check(p["job"]==job and len(p["roots"])==n,"wrong generation task")
            check(set(p["eligible"])<={rid(x)for x in p["roots"]},"unknown accepted id")
            for x in p["roots"]:
                keys=identity(x)
                reasons=[label for key,bucket,label in zip(keys,used,("id","physics","measurements","scans"))if key in bucket]
                for key,bucket in zip(keys,used):bucket.add(key)
                if reasons:drops.update(reasons)
                passes=rid(x)in p["eligible"]
                ledger.append(dict(wave=w,family=name,keys=keys,duplicate=reasons,screen=passes))
                if passes and not reasons:accepted.append(x)
    keys=[identity(z)for z in accepted]
    check(all(len(set(c))==len(accepted)for c in zip(*keys)),"duplicate in committed index")
    report=dict(wave=wave,history={k:v["count"]for k,v in old.items()},distinct_history=initial,
        generated=len(ledger),passed_screen=sum(t["screen"]for t in ledger),dedup_dropped=dict(drops),
        size=len(accepted),counts=dict(collections.Counter(x["audit"]["compound"]["class"] for x in accepted)),
        keys=keys,ledger_sha=digest(ledger))
    f=base/f"eligible{wave}.json";save(f,accepted);report["sha"]=sha(f)
    save(base/f"ledger{wave}.json",ledger)
    save(base/f"receipt{wave}.json",report)
    print({k:v for k,v in report.items()if k!="keys"},flush=True)
    return report

if __name__=='__main__':
    op=sys.argv[1]
    if op=="smoke":
        p=Path(sys.argv[2])
        generate_all(p,0,int(sys.argv[4]),smoke=True)
        q=consolidate(p,Path(sys.argv[3]),0,smoke=True)
        check(q["generated"]==14 and not q["dedup_dropped"] and q["size"]>0,"smoke")
    elif op=="generate":
        generate_all(ROOT/"data",int(sys.argv[2]),int(os.environ["SLURM_CPUS_PER_TASK"]),int(sys.argv[3]),int(sys.argv[4]))
    elif op=="seal":
        consolidate(ROOT/"data",E2/"data",int(sys.argv[2]))
    else:raise ValueError(op)
