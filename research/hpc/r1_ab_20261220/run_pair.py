"""Two independent single-GPU updates. Shared collection and evaluation use both GPUs."""
from pathlib import Path
import os
import subprocess
import sys
import time
import devices
from design import ARMS, ROOT, STEPS, check, read, save, sha

HERE = Path(__file__).resolve().parent
CMD=[sys.executable,"-B",str(HERE/"experiment.py")]
LOG=ROOT/"logs"


def cursor(arm):
    p=ROOT/"runs"/arm/"manifest.json"
    if not p.is_file():
        return 0,"rollout"
    m=read(p)
    return m["iteration"],m["phase"]


def run_cpu(*args):
    subprocess.run([*CMD,*map(str,args)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)


def group(gpus,arm,op,i):
    if op!="probe" and cursor(arm)!=(i,op):
        return
    if op=="probe" and (ROOT/"audit"/f"{arm}-probe-{i}.ok").exists():
        return
    phase=f"{arm}-{op}-{i}"
    print(time.strftime("%F %T"),"begin",phase,flush=True)
    devices.shards(gpus,lambda j,n: [*CMD,op,arm,str(i),f"{j}/{n}"],log_dir=LOG,
                   label=phase,beam=(op=="rollout"and arm=="R1-B"))
    if op=="probe":
        subprocess.run([sys.executable,"-B",str(HERE/"probe.py"),"verify",arm,str(i)],check=True)
    else:
        run_cpu(op,arm,i,"finish")
        check(cursor(arm)!=(i,op),"phase did not advance")
    print(time.strftime("%F %T"),"finished",phase,flush=True)


def update(gpus,i):
    pending=[a for a in ARMS if cursor(a)==(i,"update")]
    if not pending:
        return
    check(len(gpus)==2,"requires two GPUs")
    # On a requeue, never run a completed update twice. If one update has
    # finished, its GPU can evaluate the completed arm during the other update.
    def job(j,n):
        arm=ARMS[j]
        if arm in pending:
            return [*CMD,"update",arm,str(i),"single"]
        check(cursor(arm)==(i,"evaluate"),"unexpected parallel stage")
        # A 0/2 warm start exhausts every even index, so the later
        # round-robin shards leave GPU 0 completely idle. Five is coprime
        # to the supported 2/4/6/8 shard counts and covers both parities.
        return [*CMD,"evaluate",arm,str(i),"0/5"]
    devices.shards(gpus,job,log_dir=LOG,label=f"paired-update-{i}",
                   env={"GR_MAX_WORKERS_PER_GPU":"1"})
    check(all(cursor(a)==(i,"evaluate") for a in ARMS),"update barrier failed")


def main():
    gpus=devices.reserve(2)
    run_cpu("validate")
    for i,step in enumerate(STEPS):
        marker=ROOT/"reports"/f"step_{step}.json"
        if marker.exists():
            check(all(cursor(a)[0]>i for a in ARMS),"stale phase report")
            continue
        check(all(cursor(a)[0]in (i,i+1) for a in ARMS),"unexpected paired resume")
        for arm in ARMS:
            group(gpus,arm,"rollout",i)
        run_cpu("joint",i)
        update(gpus,i)
        for arm in ARMS:
            group(gpus,arm,"evaluate",i)
        check(all(cursor(a)==(i+1,"rollout")for a in ARMS),"incomplete evaluation")
        subprocess.run([sys.executable,"-B",str(HERE/"report.py"),str(i)],check=True)
    check(all(cursor(a)==(2,"rollout")for a in ARMS),"wrong final phase")
    # Post-training only. No target, greedy response or diagnostic ever feeds
    # back into training. Publish both evaluations before running these probes.
    for i in range(2):
        for arm in ARMS:
            group(gpus,arm,"probe",i)
    subprocess.run([sys.executable,"-B",str(HERE/"probe.py"),"complete"],check=True)
    print("R1_VALIDATED",sha(ROOT/"reports/complete.json"),flush=True)


if __name__=="__main__":
    main()
