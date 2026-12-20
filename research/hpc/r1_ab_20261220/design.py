"""Freeze a fresh scalar draw before any rollout. E2 IDs have historical pool screening."""
from pathlib import Path
import hashlib
import json
import math
import random

ROOT = Path("/scratch/yx3882/r1_ab_20261220")
PARENT = Path("/scratch/yx3882/diagnostic_e2_20261213")
PREVIOUS = PARENT / "rl"
PREVIOUS_SHA = "b1904be87cb76ff01e4336095a3435f7e55689b33ec9e52bfe8df8a20f984537"
A41 = Path("/scratch/yx3882/minimal_gr_b_20261208/out/seed_20261202/A/iteration_005/adapter")
SEED = 20261220
ARMS = ("R1-A", "R1-B")
STEPS = (1, 9)


def check(ok, msg):
    if not ok:
        raise RuntimeError(str(msg))


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
    if p.exists():
        check(p.read_bytes()==raw,"receipt changed "+str(p))
    else:
        tmp = p.with_suffix(p.suffix+".part")
        tmp.write_bytes(raw)
        tmp.replace(p)


def schedule(previous, returns):
    excluded = sum(previous["draws"], [])
    check(len(excluded)==len(set(excluded))==64 and set(excluded)<=returns.keys(),"old training IDs")
    check(len(returns)==1462 and all(type(x) in (int,float) and math.isfinite(x)for x in returns.values()),"invalid A41 index")
    pool = sorted(set(returns)-set(excluded))
    low = [i for i in pool if returns[i] < .55]
    high = [i for i in pool if returns[i] >= .55]
    check((len(low),len(high))==(64,1334),"unexpected remaining strata")
    for j,group in enumerate((low,high)):
        random.Random(SEED+j).shuffle(group)
    draws = [low[k:k+16]+high[k:k+16] for k in (0,16)]
    return dict(seed=SEED,draws=draws,excluded=excluded,low=len(low),high=len(high),
                initial_model=previous["adapter"],source=PREVIOUS_SHA)


def offline(src, r0, dst):
    check(sha(src/"protocol.json")==PREVIOUS_SHA,"previous protocol mismatch")
    previous = read(src/"protocol.json")
    check(sha(src/"returns.json")==previous["index_sha"],"index changed")
    plan = schedule(previous,read(src/"returns.json")["returns"])
    ids = sum(plan["draws"],[])
    dev = {r[0]for r in read(src.parent/"data/val.info")["keys"]}
    check(len(ids)==len(set(ids))==64 and len(dev)==306 and not dev.intersection(ids),"draw or dev")
    check(not set(sum(read(r0)["draws"],[])).intersection(ids),"R0 overlap")
    save(dst,plan)
    print("local roster verified",len(ids),len(dev),sha(dst))


if __name__=="__main__":
    import sys
    offline(*map(Path,sys.argv[1:]))
