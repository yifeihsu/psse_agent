"""Single-card stage releases and bounded Slurm recovery for S1/S2."""
from pathlib import Path
import os
import subprocess
import sys
import time

from design import ROOT, ARMS, RANGES, check, save, read, sha
from research.hpc.r1_ab_20261220 import fault
from research.hpc.r1_ab_20261220.devices import CONSTRAINT
import evidence
import l40s

J = ROOT/"jobs"
HERE = Path(__file__).resolve().parent
GPU = ["--gres=gpu:1","--cpus-per-task=16","--mem=128G","--time=11:45:00","--time-min=03:00:00",
       "--constraint="+CONSTRAINT,"--comment=preemption=yes;requeue=true"]
CPU = ["--cpus-per-task=2","--mem=16G","--time=00:25:00"]


def output(args):
    return subprocess.check_output(args,text=True,timeout=60).strip()


def account(job):
    check(job.isdigit(),"not a Slurm job ID")
    for _ in range(8):
        rows = output(["sacct","-D","-X","-P","-n","-j",job,
                       "-o","JobID,State,ExitCode,ElapsedRaw,NodeList,Restarts,Start"])
        rows = [r.split("|") for r in rows.splitlines() if r.startswith(job+"|")]
        if rows:
            z = max(rows,key=lambda t:(int(t[5]),t[6]))
            if z[1] not in ("RUNNING","COMPLETING","PENDING","REQUEUED","REQUEUE_HOLD","SUSPENDED"):
                return z
        time.sleep(5)
    raise RuntimeError("terminal accounting unavailable "+job)


def job_id(label):
    value = (J/(label+".id")).read_text().strip()
    check(value.isdigit(), label)
    return value


def add(label, name, options, *args):
    # The parent and the accounting task can both reach release after a restart.
    # Never submit a second job for an already recorded logical stage.
    dest = J/(label+".id")
    receipt = J/(label+".json")
    cmd = ["sbatch","--parsable","--account=torch_pr_627_general","--nodes=1","--ntasks=1",
           "--open-mode=append","--requeue","--kill-on-invalid-dep=yes","--chdir="+str(ROOT),
           "--output="+str(ROOT/"logs"/(label+"-%j.log")),"--job-name=s12-"+name,*options,
           str(HERE/"entry.sh"),sha(ROOT/"SHA256SUMS"),*map(str,args)]
    if receipt.is_file():
        obj = read(receipt)
        check(obj["command"] == cmd and obj["id"].isdigit(), "different launch for "+label)
        result = obj["id"]
    else:
        check(not dest.exists(), "missing submission receipt "+label)
        clean = {k:v for k,v in os.environ.items() if not k.startswith(
            ("SLURM_","SLURMD_","SBATCH_","CUDA_VISIBLE","GR_ALLOCATED","GRPO_","TORCHELASTIC_"))
            and k not in ("TMPDIR","TEMP","TMP","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR")}
        result = subprocess.check_output(cmd,text=True,timeout=100,env=clean).strip().split(";")[0]
        check(result.isdigit(), "bad sbatch result "+result)
        save(receipt,dict(id=result,command=cmd))
        print("SUBMITTED",label,result,flush=True)
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        tmp.write_text(result+"\n")
        tmp.replace(dest)
    check(job_id(label) == result, "job record mismatch "+label)
    return result


def verify_protocol(protocol):
    check(sha(ROOT/"protocol.json") == protocol, "protocol changed")
    spec = read(ROOT/"protocol.json")
    check(spec["commit"] == (ROOT/"COMMIT").read_text().strip(), "wrong training revision")
    check(spec["per_iteration"] == 256 and len(spec["dev"]) == 306, "budget mismatch")
    check(read(ROOT/"audit/ready.json") == dict(protocol=protocol,
          checks={a:sha(ROOT/"audit"/(a+".driver-check.log")) for a in ARMS}), "unverified preflight")


def pair(arm, attempt, protocol):
    check(arm in ARMS and 0 <= attempt < (6 if not RANGES[arm][0] else 14), "recovery limit")
    label = f"{arm}-{attempt}"
    options = GPU
    previous = J/(label+".json")
    if previous.exists():
        # Repeating a release must respect the originally registered request.
        include = "--constraint="+l40s.CONSTRAINT in read(previous)["command"]
    else:
        include = not (J/"no-l40s.json").exists()
    if include:
        options = ["--constraint="+l40s.CONSTRAINT if arg.startswith("--constraint=") else arg for arg in GPU]
    job = add(label,arm,options,"train",arm,attempt,protocol)
    add("verify-"+label,"verify",CPU+["--dependency=afterany:"+job],"verify",arm,attempt,job,protocol)


def wide(job, protocol):
    check(any(p.read_text().strip() == job for p in J.glob("shared8-*.id")), "unknown common job")
    spec = read(ROOT/"protocol.json")
    root = evidence.location("shared8",0)
    b = evidence.signed(root/"paired_batch.json")
    check(b["context"]["roots"] == spec["draws"]["shared8"][0] and len(b["files"]) == 32, "first batch incomplete")
    pair("wide4",0,protocol)


def finish(arm,job,attempt,protocol):
    lo,hi = RANGES[arm]
    marker = ROOT/"reports"/arm/"complete.json"
    hashes = [evidence.accepted(arm,i) for i in range(lo,hi)]
    check(read(marker) == dict(arm=arm,ready=hi,protocol=protocol,reports=hashes), "incomplete arm")
    m = read(ROOT/"runs"/arm/"manifest.json")
    check(m["iteration"] == hi and m["phase"] == "rollout", "incorrect final cursor")
    save(J/(arm+".accepted.json"),dict(job=job,attempt=attempt,result=sha(marker)))
    if arm == "shared8":
        wide(job, protocol)
        for branch in ("repeat8","fresh8"):
            pair(branch,0,protocol)
    print("ACCEPTED",arm,job,flush=True)
    if all((J/(a+".accepted.json")).is_file() for a in ARMS):
        pairs = []
        for name in ("wide4","fresh8"):
            for i in range(*RANGES[name]):
                evidence.pairing(name,i)
                ref = "shared8" if name == "wide4" else "repeat8"
                path = ROOT/"reports"/f"{name}_vs_{ref}_{1+8*i}.json"
                pairs.append(sha(path))
        save(ROOT/"reports/complete.json",dict(protocol=protocol,pairs=pairs,
              accepted={k:sha(J/(k+".accepted.json")) for k in ARMS}))
        print("S12_VALIDATED",flush=True)


def verify(arm,n,job,protocol):
    attempt = int(n)
    label = f"{arm}-{attempt}"
    check(arm in ARMS and job_id(label) == job, "invalid parent")
    z = account(job)
    print("ACCOUNT",z,flush=True)
    _,state,code,elapsed,node,restart,start = z
    if state == "COMPLETED" and code == "0:0":
        finish(arm,job,attempt,protocol)
        return
    marker = ROOT/"audit"/(job+"-"+restart)
    reject = marker.with_suffix(".rejected").exists()
    started = marker.with_suffix(".started").exists()
    path = ROOT/"logs"/f"{label}-{job}.log"
    info = ""
    if state == "FAILED" and code == "0:53" and fault.valid_host(node):
        info = output(["scontrol","show","node","-o",node])
    retry, reason = fault.classify(state,code,int(elapsed),node,started,
                                    path.is_file() and path.stat().st_size>0,info)
    if reject and not started and code == "88:0":
        retry,reason = True,"host guard"
    marker40 = l40s.failure_path(job,restart)
    if state=="FAILED" and code==f"{l40s.EXIT}:0" and started and marker40.is_file():
        evidence40 = read(marker40)
        check("--constraint="+l40s.CONSTRAINT in read(J/(label+".json"))["command"]
              and l40s.verified(evidence40,job,restart,arm), "invalid L40S receipt")
        if not (J/"no-l40s.json").exists():
            save(J/"no-l40s.json",evidence40)
        retry, reason = True, "l40s_"+evidence40["reason"]
    save(J/("terminal-"+label+".json"),dict(job=job,status=z,retry=retry,reason=reason))
    check(retry, "not a scheduler failure: "+str(z))
    if fault.valid_host(node) and (reject or code=="0:53" or state == "NODE_FAIL"):
        (ROOT/"denied"/node).touch()
    pair(arm,attempt+1,protocol)


def main(op,*args):
    import fcntl
    os.chdir(ROOT)
    with (J/"submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],check=True)
        if op == "prepare":
            wave = int(args[0])
            index = job_id("indexseal-"+str(wave))
            dependencies = [] if (ROOT/f"audit/scored{wave}.json").exists() else ["--dependency=afterok:"+index]
            add(f"prepare6-{wave}","prepare",["--cpus-per-task=6","--mem=48G","--time=00:50:00",
                *dependencies],"prepare",wave)
        elif op == "launch":
            protocol = sha(ROOT/"protocol.json")
            verify_protocol(protocol)
            check(str(read(ROOT/"protocol.json")["wave"]) == args[0], "unexpected generation wave")
            pair("shared8",0,protocol)
        elif op in ("wide","verify"):
            verify_protocol(args[-1])
            (wide if op=="wide" else verify)(*args)
        else:
            raise ValueError(op)


if __name__ == "__main__":
    main(*sys.argv[1:])
