"""Bounded Slurm recovery for one R1 pair. Each generation has a single CPU accounting check."""
from __future__ import annotations
from pathlib import Path
import os
import subprocess
import sys
import time

from design import ROOT, ARMS, STEPS, check, read, sha, save
from devices import CONSTRAINT
import fault

J=ROOT/"jobs"
HERE=Path(__file__).resolve().parent


def output(args):
    return subprocess.check_output(args,text=True,timeout=60).strip()


def account(job):
    check(job.isdigit(),"bad job")
    for _ in range(6):
        lines=output(["sacct","-D","-X","-P","-n","-j",job,"-o","JobID,State,ExitCode,ElapsedRaw,NodeList,Restarts,Start"])
        rows=[line.split("|") for line in lines.splitlines() if line.startswith(job+"|")]
        if rows:
            z=max(rows,key=lambda row:(int(row[5]),row[6]))
            if z[1] not in ("RUNNING","PENDING","COMPLETING","REQUEUED"):
                return z
        time.sleep(5)
    raise RuntimeError("missing latest terminal accounting record: "+job)


def add(label,stage,options,*extra):
    dest=J/(label+".id")
    check(not dest.exists(),"already submitted "+label)
    cmd=["sbatch","--parsable","--account=torch_pr_627_general","--ntasks=1","--nodes=1",
        "--open-mode=append","--requeue","--kill-on-invalid-dep=yes","--chdir="+str(ROOT),
        "--output="+str(ROOT/"logs"/(label+"-%j.log")),"--job-name=r1-"+stage,*options,
        str(HERE/"entry.sh"),stage,sha(ROOT/"SHA256SUMS"),*map(str,extra)]
    clean={k:v for k,v in os.environ.items()if not k.startswith(("SLURM_","SLURMD_","SBATCH_","CUDA_VISIBLE","GR_ALLOCATED"))}
    result=subprocess.check_output(cmd,text=True,env=clean,timeout=90).strip().split(";")[0]
    check(result.isdigit(),result)
    dest.write_text(result+"\n")
    save(J/(label+".json"),dict(id=result,command=cmd))
    print("submitted",label,result,flush=True)
    return result


def pair(n,protocol):
    check(0<=n<=3,"maximum automatic recovery count reached")
    check(sha(ROOT/"protocol.json")==protocol,"protocol mismatch")
    job=add("pair-"+str(n),"pair",["--gres=gpu:2","--cpus-per-task=24","--mem=192G","--time=11:45:00",
           "--constraint="+CONSTRAINT,"--comment=preemption=yes;requeue=true"],n,protocol)
    add("watch-"+str(n),"watch",["--cpus-per-task=2","--mem=16G","--time=00:25:00","--dependency=afterany:"+job],n,job,protocol)


def watch(generation,job,protocol):
    n=int(generation)
    check((J/f"pair-{n}.id").read_text().strip()==job and sha(ROOT/"protocol.json")==protocol,"parent mismatch")
    z=account(job)
    _,state,code,elapsed,node,restart,start=z
    print("terminal",z,flush=True)
    if state=="COMPLETED"and code=="0:0":
        completed=read(ROOT/"reports/complete.json")
        check(completed["steps"]==list(STEPS) and completed["arms"]==list(ARMS)
              and completed["reports"]==[sha(ROOT/"reports"/f"step_{i}.json") for i in STEPS]
              and len(completed["diagnostics"])==4,"missing sealed outputs")
        save(J/"accepted.json",dict(job=job,generation=n,result=sha(ROOT/"reports/complete.json")))
        print("R1_ACCEPTED",job,flush=True)
        return
    stem=job+"-"+restart
    reject=ROOT/"audit"/(stem+".rejected")
    started=(ROOT/"audit"/(stem+".started")).exists()
    path=ROOT/"logs"/f"pair-{n}-{job}.log"
    info=""
    if state=="FAILED" and code=="0:53" and fault.valid_host(node):
        info=output(["scontrol","show","node","-o",node])
    retry,reason=fault.classify(state,code,int(elapsed),node,started,path.is_file() and path.stat().st_size>0,info)
    if reject.exists() and not started and code=="88:0":
        retry,reason=True,"host guard"
    save(J/f"terminal-{n}.json",dict(job=job,status=z,retry=retry,reason=reason))
    check(retry,"application or other non-retryable failure: "+str(z))
    if fault.valid_host(node) and (reject.exists() or code=="0:53" or state=="NODE_FAIL"):
        (ROOT/"denied"/node).touch()
    pair(n+1,protocol)


def main(op,*args):
    import fcntl
    os.chdir(ROOT)
    with (J/"submit.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],check=True)
        if op=="prepare":
            add("prepare",op,["--cpus-per-task=6","--mem=48G","--time=00:40:00"])
        elif op=="launch":
            prep=(J/"prepare.id").read_text().strip()
            check(account(prep)[1:3]==["COMPLETED","0:0"],"preflight incomplete")
            subprocess.run(["sha256sum","-c","--quiet","audit/prepare.sha256"],check=True)
            for arm in ARMS:
                check(read(ROOT/"audit"/(arm+".driver-check.log"))["ok"],"driver check failed")
            pair(0,sha(ROOT/"protocol.json"))
        elif op=="watch":
            watch(*args)
        else:raise ValueError(op)


if __name__=="__main__":
    main(*sys.argv[1:])
