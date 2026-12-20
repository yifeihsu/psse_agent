"""Audit the paired experiment. This program is never imported for gradient computation."""
import math
from pathlib import Path
from collections import Counter
from design import ARMS, STEPS, ROOT, read, save, sha, check


def sealed(path):
    import hashlib,json
    x=read(path)
    h=x.pop("sha256",None)
    check(h==hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest(),path)
    return x


def paired(left,right):
    ids=list(left)
    check(set(right)==set(ids),"mismatched case IDs")
    wins=[i for i in ids if left[i] and not right[i]]
    losses=[i for i in ids if right[i] and not left[i]]
    n=len(wins)+len(losses)
    p=min(1.,2*sum(math.comb(n,j)for j in range(min(len(wins),len(losses))+1))/2**n)
    return dict(n=len(ids),wins=wins,losses=losses,net=len(wins)-len(losses),p_two_sided=p)


def evaluation(rows,ids):
    check(len(ids)==306 and len(set(ids))==306 and [v["scenario_id"]for v in rows]==ids,"dev306 missing")
    check(all(len(r["actions"])<=16 and type(r["solved"]) is bool and type(r["strict_solved"]) is bool
              and math.isfinite(r["reward"]) for r in rows),"invalid evaluation")
    return {r["scenario_id"]:dict(physical=int(r["solved"]),strict=int(r["strict_solved"]),
                  false_claim=int(not r["solved"]and r["declared"]=="resolved"),
                  damage=int(r["damaged"]>0),handoff=int(r["declared"]=="unresolved"),
                  undo=r["actions"].count("undo"),fits=r["actions"].count("correct_parameters"),
                  calls=len(r["actions"]),reward=r["reward"],family=r["class"])for r in rows}


def audit_arm(arm,i,spec):
    run=ROOT/"runs"/arm
    d=run/f"iteration_{i:03d}"
    draw=spec["draws"][i]
    check(read(d/"roots.json")==draw and len(draw)==len(set(draw))==32,"case order")
    b=sealed(d/"paired_batch.json")
    check(b["context"]["roots"]==draw,"batch ID drift")
    for rel,h in b["files"].items():
        check((d/rel).resolve().is_relative_to(d.resolve()) and sha(d/rel)==h,"batch integrity")
    files=[d/"trajectories/groups"/(k+".jsonl")for k in draw]
    check(all(len(p.read_bytes().splitlines())==8 for p in files),"rollout count")
    u=read(d/"update_report.json")
    initial=read(ROOT/(arm+".json"))["initial_adapter"]
    expected=run/f"iteration_{i-1:03d}"/"adapter" if i else Path(initial)
    check(Path(u["adapter_in"])==expected and Path(u["adapter_out"])==d/"adapter","adapter lineage")
    check(u["integrity"]["ok"] and u["optimizer"]["steps_before"]==(0 if not i else 1)
          and u["optimizer"]["steps_after"]==STEPS[i] and (d/"optimizer.pt").stat().st_size>0,"Adam continuity")
    check(u["rows"]["supervised_rows"]==0,"supervised row contamination")
    aux=u["update"]["auxiliary"]
    steps=aux["steps"]
    check(len(steps)==(8 if i else 1) and all(v["stepped"]for v in steps),"missing steps")
    details=[]
    if arm==ARMS[1]:
        frozen=sealed(d/"r1_targets.json")
        check(u["counterfactual"]["arm"]==arm and frozen["version"]==spec["version"],"margin method")
        total=0
        for p in (d/"forks/cases").glob("*.json"):
            z=read(p)["record"]
            counts=Counter(x["state"]for x in z["branches"]if x["status"]=="ran")
            check(len(counts)<=2 and max(counts.values(),default=0)<=3,"extra branch probes")
            total+=sum(counts.values())
        for step in steps:
            x=step["result"]
            check(x["arm"]==arm and 0<=x["ratio"]<=spec["gradient_cap"]+1.e-8,"auxiliary bound")
            details.append({k:x[k] for k in ("chunk_index","base_norm","auxiliary_norm","multiplier","ratio","active","cosine")})
        check(sum(len(z["result"]["groups"])for z in steps)==len(frozen["groups"]),"unused targets")
    else:
        check(not (d/"forks/cases").exists() and u["counterfactual"]["arm"]=="A","control treatment")
        total=0
    ev=read(d/"evaluation.json")
    check(Path(ev["adapter"])==d/"adapter" and ev["iteration"]==i and ev["settings"]["decoding"]=="greedy","wrong evaluation")
    data=evaluation(ev["episodes"],spec["dev"])
    check(set(p.stem for p in (d/"evaluation/episodes").glob("*.json"))==set(data),"episode set")
    for key in data:
        ep=read(d/"evaluation/episodes"/(key+".json"))
        check(ep["scenario_id"]==key and ep["score"]["solved"]==data[key]["physical"]
              and ep["score"]["strict"]["solved"]==data[key]["strict"],"evaluation row mismatch")
        check(all(not t.get("policy_error")for t in ep["steps"]),"inference error "+key)
    stats={k:sum(r[k]for r in data.values())for k in ("physical","strict","damage","handoff","false_claim","undo","fits")}
    check(stats["physical"]==ev["summary"]["totals"]["solved"],"total mismatch")
    stats["mean_calls"]=sum(r["calls"] for r in data.values())/len(data)
    stats["mean_reward"]=math.fsum(r["reward"]for r in data.values())/len(data)
    return data,dict(totals=stats,model=sha(d/"adapter/adapter_model.safetensors"),optimizer=sha(d/"optimizer.pt"),
                     eval_sha=sha(d/"evaluation.json"),training_seconds=u["update"]["seconds"],
                     step=STEPS[i],probes=total,aux=details,root_chunks=aux["root_chunks"],
                     base_inputs=aux["base_inputs_digest"],row_count=u["update"]["rows"])


def round_report(i):
    spec=read(ROOT/"protocol.json")
    data,details={},{}
    for arm in ARMS:
        data[arm],details[arm]=audit_arm(arm,i,spec)
    a,b=ARMS
    if not i:
        check(details[a]["base_inputs"]==details[b]["base_inputs"],"first gradient rows differ")
        check(details[a]["root_chunks"]==details[b]["root_chunks"],"first block order")
        check(read(ROOT/"audit/batch0.json")["first_identical"],"missing common trajectories")
    def compare(metric):
        return paired(*[{k:v[metric]for k,v in data[arm].items()}for arm in (b,a)])
    check(all(data[a][i]["family"]==data[b][i]["family"]for i in spec["dev"]),"fault labels changed")
    cases=[dict(id=k,**{arm:data[arm][k]for arm in ARMS})for k in spec["dev"]]
    result=dict(iteration=i,step=STEPS[i],details=details,B_vs_A={k:compare(k) for k in
                ("physical","strict","damage","false_claim","handoff")},cases=cases)
    save(ROOT/"reports"/f"step_{STEPS[i]}.json",result)
    print("PAIRED",STEPS[i],{k:v["totals"]for k,v in details.items()},result["B_vs_A"]["physical"],flush=True)


if __name__=="__main__":
    import sys
    round_report(int(sys.argv[1]))
