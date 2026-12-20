"""Frozen diagnostic probes after both training runs. No policy changes."""
from pathlib import Path
import sys

from design import ARMS, ROOT, STEPS, check, read, save, sha
from report import sealed


def groups(i):
    folder=ROOT/"runs"/"R1-B"/f"iteration_{i:03d}"
    frozen=sealed(folder/"r1_targets.json")
    meta={(c["root"],s["state"]):s for c in frozen["selection"]["cases"] for s in c["states"]}
    for g in frozen["groups"]:
        yield g,meta[g["root"],g["state"]]


def tasks(i):
    draws=read(ROOT/"protocol.json")["draws"]
    result=[("episode",k,j,None) for j in range(i+1) for k in draws[j]]
    result.extend(("anchor",g["root"]+"-"+str(g["state"]),j,(g,m))
                  for j in range(i+1) for g,m in groups(j))
    return result


def directory(arm,i):
    return ROOT/"diagnostic"/arm/f"step_{STEPS[i]}"


def worker(cfg,arm,i,index,n):
    from anchor import AnchorScorer
    from psse_env.minimal.episode import compact,run_episode
    from psse_env.minimal.scoring import RewardWeights
    from research.minimal_env import rl_train as rt
    work=tasks(i)[index::n]
    out=directory(arm,i)
    pending=[q for q in work if not(out/q[0]/(q[1]+".json")).exists()]
    if not pending:return
    path=rt.iteration_dir(cfg,i)/"adapter"
    weight_hash=sha(path/"adapter_model.safetensors")
    check(weight_hash==read(ROOT/"reports"/f"step_{STEPS[i]}.json")["details"][arm]["model"],"diagnostic adapter changed")
    model=AnchorScorer(str(path))
    roots={r["execution"]["scenario_id"]:r for r in rt.load_suite(cfg.training_suite)}
    for k,(kind,name,j,item)in enumerate(pending):
        if kind=="episode":
            result=compact(run_episode(rt.environment(cfg),roots[name],model.policy,
                                       weights=RewardWeights.from_mapping(cfg.reward),keep_observations=False))
            check(result["scenario_id"]==name and len(result["steps"])<=16
                  and all(not s.get("policy_error")for s in result["steps"]),"bad diagnostic episode")
            # Wall-clock metadata is not part of the measurements.
            result=dict(physical=result["score"]["solved"],strict=result["score"]["strict"]["solved"],
                        total=result["reward"]["total"],actions=[q["action"]for q in result["steps"]])
        else:
            g,m=item
            r=read(ROOT/"runs"/"R1-B"/f"iteration_{j:03d}"/"forks/cases"/(g["root"]+".json"))
            step=r["record"]["own"]["steps"][g["state"]]
            result=model.score(r["observations"][str(g["state"])],m["actions"],
                               expected_prompt_digest=m["prompt_digest"],expected_state_digest=step["state_digest"])
        save(out/kind/(name+".json"),dict(kind=kind,name=name,iteration=i,source=j,model=weight_hash,result=result))
        if k%10==0:print("probe",arm,i,index,k,len(pending),flush=True)


def verify(arm,i):
    from psse_env.minimal.forks import signature
    from psse_env.rl.recovery_margin import terms
    model=read(ROOT/"reports"/f"step_{STEPS[i]}.json")["details"][arm]["model"]
    out=directory(arm,i)
    cases,anchors={},[]
    for kind,name,j,item in tasks(i):
        payload=read(out/kind/(name+".json"))
        check(payload["model"]==model and payload["kind"]==kind and payload["name"]==name and
              payload["source"]==j and payload["iteration"]==i,"stale diagnostic")
        r=payload["result"]
        if kind=="episode":
            cases[name]=dict(draw=j,adopted=False,reached=False,**r)
            continue
        g,m=item
        own=read(ROOT/"runs"/"R1-B"/f"iteration_{j:03d}"/"forks/cases"/(g["root"]+".json"))["record"]["own"]
        check(r["prompt_digest"]==m["prompt_digest"] and r["signatures"]==[signature(x)for x in m["actions"]],"different prompt")
        winners={sig for sig,v in zip(r["signatures"],g["returns"]) if v>=.55}
        t=g["state"]
        case=cases[g["root"]]
        reached=len(case["actions"])>t and case["actions"][:t]==[x["action"] for x in own["steps"][:t]]
        adopted=reached and signature(case["actions"][t])in winners
        case["reached"]|=reached
        case["adopted"]|=adopted
        new=terms(g["returns"],r["scores"])
        anchors.append(dict(root=g["root"],draw=j,state=t,kind=g["kind"],reached=reached,
          adopted=adopted,greedy_high=r["greedy_signature"]in winners,after_gap=new["gap"],
          before_B_gap=g["initial"]["gap"],before_B_high=own["return"]>=.55))
    check(len(cases)==32*(i+1),"partial probe")
    # B supplies the frozen prompts. A at +9 is a cross-policy comparison.
    # Do not label the difference from B's pre-score a learning gain for A.
    summary=dict(model=model,arm=arm,step=STEPS[i],cases=cases,anchors=anchors)
    save(out/"summary.json",summary)
    save(ROOT/"audit"/f"{arm}-probe-{i}.ok",dict(model=model,cases=len(cases),anchors=len(anchors),
                                                summary=sha(out/"summary.json")))
    return summary


def close():
    import report
    from run_pair import cursor
    check(all(cursor(a)==(2,"rollout")for a in ARMS),"training incomplete")
    receipts=[]
    for i in range(2):
        report.round_report(i)
        for a in ARMS:
            verify(a,i)
            receipts.append(read(ROOT/"audit"/f"{a}-probe-{i}.ok"))
    save(ROOT/"reports/complete.json",dict(arms=list(ARMS),steps=list(STEPS),dev_per_arm_step=306,
                   reports=[sha(ROOT/"reports"/f"step_{step}.json")for step in STEPS],diagnostics=receipts))


if __name__=="__main__":
    if sys.argv[1]=="verify":verify(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="complete":close()
    else:raise ValueError(sys.argv)
