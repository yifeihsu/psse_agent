"""Read-only evaluation and training audit; no inputs here steer the policy."""
from __future__ import annotations
from collections import Counter
import json
import math
from pathlib import Path

from design import ROOT, ARMS, RANGES, REFERENCE, A41, THRESHOLD, check, read, save, sha, digest, steps


def paired(left, right):
    """Candidate (left) minus reference (right), two-sided exact McNemar."""
    check(len(left) > 0 and set(left) == set(right), "different panels")
    up = sorted(k for k in left if left[k] and not right[k])
    down = sorted(k for k in left if right[k] and not left[k])
    n = len(up) + len(down)
    p = min(1., 2*sum(math.comb(n,k) for k in range(min(len(up),len(down))+1))/2**n)
    return dict(n=len(left), up=up, down=down, net=len(up)-len(down), exact_p=p)


def compare(left, right):
    return {name:paired({k:v[name] for k,v in left.items()}, {k:v[name] for k,v in right.items()})
            for name in ("physical","strict","false_claim","damage")}


def panel(obj, dev):
    rows = obj["episodes"]
    check(len(dev) == len(set(dev)) == 306 and [r["scenario_id"] for r in rows] == dev,
          "incomplete or shuffled dev306")
    check(obj["settings"]["decoding"] == "greedy" and obj["settings"]["max_actions"] == 16 and
          all(len(r["actions"]) <= 16 and type(r["solved"]) is bool and type(r["strict_solved"]) is bool
              and math.isfinite(r["reward"]) for r in rows), "evaluation settings")
    data = {r["scenario_id"]:dict(physical=int(r["solved"]),strict=int(r["strict_solved"]),
              false_claim=int(not r["solved"] and r["declared"] == "resolved"), damage=int(r["damaged"]>0),
              handoff=int(r["declared"]=="unresolved"), undo=r["actions"].count("undo"),
              fits=r["actions"].count("correct_parameters"), calls=len(r["actions"]),
              reward=r["reward"], family=r["class"]) for r in rows}
    totals = {m:sum(r[m] for r in data.values()) for m in
              ("physical","strict","false_claim","damage","handoff","undo","fits","calls")}
    totals["mean_calls"] = totals["calls"]/len(dev)
    totals["mean_reward"] = math.fsum(r["reward"] for r in data.values())/len(dev)
    check(totals["physical"] == obj["summary"]["totals"]["solved"], "physical success mismatch")
    return data, totals


def signed(path):
    value = read(path)
    stamp = value.pop("sha256",None)
    check(stamp == digest(value), "unsigned record "+str(path))
    return value


def location(arm, i):
    return ROOT/"runs"/arm/f"iteration_{i:03d}"


def report_path(arm, i):
    return ROOT/"reports"/arm/f"step_{steps(i)}.json"


def audit_update(arm, i, folder):
    u = read(folder/"update_report.json")
    a = "shared8" if i == 2 and arm in ("repeat8", "fresh8") else arm
    parent = A41 if not i else location(a,i-1)/"adapter"
    check(u["iteration"] == i and Path(u["adapter_in"]) == parent and
          Path(u["adapter_out"]) == folder/"adapter", "adapter lineage")
    before = steps(i-1) if i else 0
    opt = u["optimizer"]
    check(u["integrity"]["ok"] and opt["steps_before"] == before and opt["steps_after"] == steps(i)
          and (folder/"optimizer.pt").stat().st_size > 0, "optimizer continuity")
    if i:
        check(opt["continuity_since_iteration"] == 0 and
              Path(opt["carried_from"]) == location(arm,i-1)/"optimizer.pt", "Adam state reset")
    check(u["rows"]["supervised_rows"] == 0 and u["counterfactual"]["arm"] == "A"
          and u["counterfactual"]["weights"] == {"lambda_I":0.,"lambda_P":0.}
          and not (folder/"forks/cases").exists(), "extra supervision")
    tr = u["update"]
    check(len(tr["auxiliary"]["steps"]) == steps(i)-before and
          all(s["stepped"] for s in tr["auxiliary"]["steps"]), "incomplete optimizer steps")
    check(u["scores"]["episodes"] == 256, "invalid training budget")
    return dict(model=sha(folder/"adapter/adapter_model.safetensors"), optimizer=sha(folder/"optimizer.pt"),
                before=before, after=steps(i), scores=u["scores"], rows=tr["rows"], kl=tr["kl"],
                completion_tokens=tr["completion_tokens"], update_seconds=tr["seconds"],
                row_counts={k:u["rows"].get(k,0) for k in ("informative_groups","preservation_groups","policy_rows",
                                                          "preservation_rows","shared_steps_merged")})


def audit_groups(arm, i, d, roots):
    batch = signed(d/"paired_batch.json")
    check(read(d/"roots.json") == roots == batch["context"]["roots"] and batch["context"]["arm"] == "A",
          "different cases")
    k = 4 if arm == "wide4" else 8
    check(len(roots) == len(set(roots)) == 256//k and
          set(batch["files"]) == {f"trajectories/groups/{x}.jsonl" for x in roots}, "group keys")
    imported = {}
    if arm == "wide4" and i == 0:
        receipt = read(d/"import.json")
        imported = receipt["hashes"]
        check(receipt["shared"] == 128 and set(imported) == set(roots[:32]) and
              receipt["source"] == sha(location("shared8",0)/"paired_batch.json"), "incorrect first batch")
    out = {}
    for key in roots:
        rel = f"trajectories/groups/{key}.jsonl"
        f = d/rel
        check(sha(f) == batch["files"][rel], "invalid rollout digest")
        raw = f.read_bytes().splitlines(keepends=True)
        if key in imported:
            check(imported[key] == batch["files"][rel] and
                  raw == (location("shared8",0)/rel).read_bytes().splitlines(keepends=True)[:4],
                  "first-four trajectories differ")
        rows = [json.loads(line) for line in raw]
        check([r["sample_index"] for r in rows] == list(range(k)) and
              all(r["root"] == key and r["pairing_ok"] and set(r["reward"]) == {"total"} and
                  not r["evaluation"] and not r["lifecycle"] and r["family"] == "unstratified"
                  and len(r["steps"]) <= 16 for r in rows), "bad rollout")
        vals = [v["reward"]["total"] for v in rows]
        signals = [t for v in rows for t in v["steps"]]
        out[key] = dict(returns=vals, mixed=min(vals)<THRESHOLD<=max(vals), calls=len(signals),
                        high=sum(x >= THRESHOLD for x in vals),
                        prompt_tokens=sum(int(t["prompt_tokens"] or 0) for t in signals),
                        answer_tokens=sum(len(t["completion_token_ids"]) for t in signals),
                        tools=dict(Counter(t["tool"] for t in signals)))
    return out


def audit_round(arm, i):
    check(arm in ARMS and RANGES[arm][0] <= i < RANGES[arm][1], "invalid round")
    d = location(arm,i)
    spec = read(ROOT/"protocol.json")
    dev = spec["dev"]
    ev = read(d/"evaluation.json")
    check(Path(ev["adapter"]) == d/"adapter" and ev["iteration"] == i, "wrong adapter")
    data, totals = panel(ev,dev)
    baseline, _ = panel(read(REFERENCE),dev)
    p = d/"evaluation/episodes"
    check({f.stem for f in p.glob("*.json")} == set(dev), "missing episode records")
    for key,row in data.items():
        ep = read(p/(key+".json"))
        check(ep["scenario_id"] == key and ep["score"]["solved"] == row["physical"]
              and ep["score"]["strict"]["solved"] == row["strict"] and row["family"]==baseline[key]["family"]
              and all(not t.get("policy_error") for t in ep["steps"]), "bad episode "+key)
    update = audit_update(arm,i,d)
    groups = audit_groups(arm,i,d,spec["draws"][arm][i])
    report = dict(arm=arm, iteration=i, step=steps(i), eval_sha=sha(d/"evaluation.json"),
                  update_sha=sha(d/"update_report.json"), protocol=sha(ROOT/"protocol.json"),
                  totals=totals, update=update, training=groups, cases=data, versus_A41=compare(data,baseline))
    save(report_path(arm,i), report)
    print("ROUND_ACCEPTED", arm, steps(i), totals, flush=True)
    return report


def pairing(arm, i):
    if arm == "wide4" or arm == "shared8":
        candidate, ref = "wide4", "shared8"
    else:
        candidate, ref = "fresh8", "repeat8"
    p, q = report_path(candidate,i), report_path(ref,i)
    if p.is_file() and q.is_file():
        left, right = read(p), read(q)
        check(left["protocol"] == right["protocol"] == sha(ROOT/"protocol.json"), "different protocols")
        out = dict(step=steps(i), candidate=candidate, reference=ref, left=sha(p), right=sha(q),
                   paired=compare(left["cases"],right["cases"]))
        save(ROOT/"reports"/f"{candidate}_vs_{ref}_{steps(i)}.json", out)
        print("PAIRED", candidate, ref, steps(i), out["paired"]["physical"], flush=True)


def accepted(arm, i):
    p = report_path(arm, i)
    d = location(arm, i)
    rec = read(p)
    check(rec["arm"] == arm and rec["step"] == steps(i) and rec["iteration"] == i and
          len(rec["cases"]) == 306 and rec["protocol"] == sha(ROOT/"protocol.json")
          and rec["update_sha"] == sha(d/"update_report.json") and rec["eval_sha"] == sha(d/"evaluation.json")
          and rec["update"]["model"] == sha(d/"adapter/adapter_model.safetensors") and
          rec["update"]["optimizer"] == sha(d/"optimizer.pt"), "stale round")
    return sha(p)
