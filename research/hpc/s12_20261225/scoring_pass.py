"""Lock A41, score disjoint shards, publish only complete, signed returns.
The training code does not depend on the number of scoring allocations.
"""
from pathlib import Path
import sys
from design import (ROOT, A41, DEV, TEMPLATE, THRESHOLD, SEED, check, sha, save,
                    read, pin_model, rid, identity, digest)

def shard(part,parts,worker,n):
    # Worker count may change on requeue. Preserve each allocation's residue.
    check(0<=part<parts and 0<=worker<n,"invalid worker index")
    return part+worker*parts,parts*n

def index_config(base,root,wave):
    return dict(base,seed=SEED,evaluate_every=1,evaluate_every_iteration=True,
                training_suite=str(root/f"data/eligible{wave}.json"),
                output_dir=str(root/f"audit/initial{wave}"),
                scalar_training=dict(base["scalar_training"],
                                     initial_returns=str(root/f"data/initial{wave}.json")))

def audit_dataset(root,wave):
    receipt=read(root/f"data/receipt{wave}.json")
    ledger=read(root/f"data/ledger{wave}.json")
    data=root/f"data/eligible{wave}.json"
    check(receipt["wave"]==wave and sha(data)==receipt["sha"] and
          digest(ledger)==receipt["ledger_sha"],"dataset seal mismatch")
    check(len(ledger)==receipt["generated"]==1280+wave*640,"wrong generation budget")
    keys=[z["keys"] for z in ledger if z["screen"] and not z["duplicate"]]
    check(len(keys)==receipt["size"] and keys==receipt["keys"] and
          keys==[identity(x) for x in read(data)],"invalid eligible keys")
    check(all(len(set(col))==len(keys) for col in zip(*keys)),"duplicate case")
    return receipt

def prepare(wave):
    from research.minimal_env import rl_train as rt, paired_training as pt, scalar_training as st
    from psse_env.minimal.scoring import RewardWeights
    pin_model()
    receipt=audit_dataset(ROOT,wave)
    file=ROOT/f"index{wave}.json"
    save(file,index_config(read(TEMPLATE),ROOT,wave))
    cfg=rt.MinimalRLConfig.load(file)
    cfg.validate()
    check(Path(cfg.development_suite)==DEV and Path(cfg.initial_adapter)==A41 and
          cfg.max_actions==16 and cfg.samples_per_root==8 and
          RewardWeights.from_mapping(cfg.reward).parameter_fit_cost==0 and
          st.settings(cfg).threshold==THRESHOLD,"wrong initial policy")
    ids=[r[0]for r in receipt["keys"]]
    dev=list(map(rid,rt.development_roots(cfg)))
    check(len(set(dev))==len(dev)==306 and not set(ids).intersection(dev),"dev contamination")
    check(set(st.inventory(rt.load_suite(cfg.training_suite)))==set(ids),"suite loader")
    if wave:
        # Previous wave's predictions carry over only for byte-identical cases
        # and identical scoring settings, and only after full integrity checks.
        from research.minimal_env import initial_returns as ir
        old=rt.MinimalRLConfig.load(ROOT/f"index{wave-1}.json")
        check(read(ROOT/f"index{wave-1}.json")==index_config(read(TEMPLATE),ROOT,wave-1),"old config")
        previous=st.inventory(rt.load_suite(old.training_suite))
        ir.check_source(old,list(previous.values()))
        obj=pt._read(Path(st.settings(old).initial_returns))
        check(obj["identity"]==st.index_identity(old,previous) and set(obj["returns"])==set(previous),"old index")
        current=st.inventory(rt.load_suite(cfg.training_suite))
        new=st.index_identity(cfg,current)
        dest=ROOT/f"data/initial{wave}.json.parts"
        for k,v in obj["returns"].items():
            check(st.finite(v)and previous[k]==current[k],"old case changed")
            pt._save(dest/(pt.digest(k)+".json"),dict(identity=new,root=k,total=v),immutable=True)
    save(ROOT/f"audit/index{wave}.json",dict(config=sha(file),receipt=sha(ROOT/f"data/receipt{wave}.json"),
                                           data=receipt["sha"],count=len(ids)))
    print("SCORING_READY",wave,len(ids),sha(file),flush=True)

def config(wave):
    from research.minimal_env import rl_train as rt
    pin_model()
    p=ROOT/f"index{wave}.json"
    a=read(ROOT/f"audit/index{wave}.json")
    check(a["config"]==sha(p) and read(p)==index_config(read(TEMPLATE),ROOT,wave)
          and a["data"]==sha(ROOT/f"data/eligible{wave}.json")
          and a["receipt"]==sha(ROOT/f"data/receipt{wave}.json"),"inputs changed")
    cfg=rt.MinimalRLConfig.load(p)
    cfg.validate()
    return cfg

def main(op,wave,*extra):
    from research.hpc.r1_ab_20261220 import devices
    if op=="prepare":
        prepare(wave)
    elif op=="score":
        gpus=devices.reserve(1)
        part,parts=extra
        devices.shards(gpus,lambda i,n:[sys.executable,"-B",str(Path(__file__).resolve()),"worker",
                       str(wave),*map(str,shard(part,parts,i,n))],
                       label=f"initial-{wave}-{part}",log_dir=ROOT/"logs")
        save(ROOT/f"audit/shard-{wave}-{part}.json",dict(part=part,parts=parts,wave=wave,
                                                         config=sha(ROOT/f"index{wave}.json")))
    elif op=="worker":
        import torch
        devices.verify_worker(torch)
        from research.minimal_env import initial_returns as ir, rl_train as rt
        cfg=config(wave)
        print(ir.build(cfg,tuple(extra),rt._print_progress),flush=True)
    elif op=="seal":
        from research.minimal_env import initial_returns as ir, paired_training as pt, scalar_training as st
        cfg=config(wave)
        receipt=audit_dataset(ROOT,wave)
        for part in range(extra[0]):
            check(read(ROOT/f"audit/shard-{wave}-{part}.json")==dict(part=part,parts=extra[0],wave=wave,
                       config=sha(ROOT/f"index{wave}.json")),"incomplete group")
        parts=ROOT/f"data/initial{wave}.json.parts"
        check(all((parts/(pt.digest(row[0])+".json")).is_file()for row in receipt["keys"]),"missing scalar")
        result=ir.build(cfg)
        ir.check_source(cfg)
        check(result["total"]==receipt["size"] and result["published"],"incomplete index")
        save(ROOT/f"audit/scored{wave}.json",dict(result,index=sha(st.settings(cfg).initial_returns)))
        print("SCORING_COMPLETE",result,flush=True)
    else:
        raise ValueError(op)

if __name__=="__main__":
    main(sys.argv[1],*map(int,sys.argv[2:]))
