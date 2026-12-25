"""Common immutable inputs for the S1/S2 pilot."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

BASE = Path("/scratch/yx3882")
ROOT = BASE / "s12_20261225"
E2 = BASE / "diagnostic_e2_20261213"
PREV = BASE / "r1_ab_20261220"
A41 = E2 / "frozen/A41"
ORIGINAL = BASE / "minimal_gr_b_20261208/out/seed_20261202/A/iteration_005/adapter"
WEIGHTS = {"adapter_model.safetensors":"729a78fdb4030aa4210668f5786a9a25a6e52c18c1695ff9ffef38ba6f6c7c4a",
           "adapter_config.json":"5006dc54c4e7e472b653a71b150befc820ee64de0559b7aa88da535207750720"}
DEV = E2 / "data/val.json"
DEV_SHA = "a9b54275a00d487f1d9239444ba4d1746e6d2b3c13b070c9d718c164dfec42af"
REFERENCE = E2 / "rl/assessment/val/A41/evaluation.json"
REFERENCE_SHA = "6d3bac405fc0d452071889a28389f0bc3cdb189e024ea414f20393fadea31f3c"
TEMPLATE = E2 / "rl/base.json"
TEMPLATE_SHA = "a3f9d940035d15c627ad9b3169f0817012d38528fe85fa93aae1f0b81ba71a9a"
SEED = 20261225
THRESHOLD = .55
GEN_SEED = 2026122500
PLAN = dict(rx2_adjacent=160,rx2_distant=144,rx_cb_same_line=72,rx_cb_shared_bus=96,
            rx_cb_distant=120,meter_rx2=136,meter_on_rx=72,rx_cb_meter=160,
            cb2_dangling=64,cb2_mixed=48,cb2_split=56,control_rx=48,control_cb=40,control_meter=64)
ARMS = ("shared8","wide4","repeat8","fresh8")
RANGES = {"shared8":(0,2),"wide4":(0,2),"repeat8":(2,8),"fresh8":(2,8)}

def check(condition,message):
    if not condition:raise RuntimeError(str(message))

def rid(z):
    return z["execution"]["scenario_id"]

def raw(z):
    return json.dumps(z,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def digest(z):
    return hashlib.sha256(raw(z)).hexdigest()

def sha(p):
    with Path(p).open("rb")as f:
        h=hashlib.sha256()
        for x in iter(lambda:f.read(1024*1024),b""):h.update(x)
        return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def save(path,value):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(raw(value)+b"\n")
    try:
        try:os.link(tmp,path)
        except FileExistsError:check(sha(path)==sha(tmp),"mismatched immutable input "+str(path))
    finally:tmp.unlink(missing_ok=True)

def identity(x):
    """Version-compatible fingerprints from E2. Do not expose labels to the actor."""
    c=x["audit"]["compound"];t=x["audit"]["truth"];ex=x["execution"]
    pars=sorted((v["branch_row0"],round(v["clean_r"],9),round(v["clean_x"],9))for v in t["true_parameter_errors"])
    cb=sorted((v["cb_name"],v["true_cb_closed"])for v in t["true_topology_errors"])
    met=sorted((v["index"],round(v["observed"]-v["clean"],9))for v in t["true_measurement_errors"])
    return [rid(x),digest((round(c["load_scale"],10),pars,cb,met)),digest(ex["measurements"]),digest(ex["metadata"]["parameter_scans"]["z_scans"])]

def steps(i):
    return 1+8*i

def pin_model():
    for fn,h in WEIGHTS.items():
        check(sha(A41/fn)==sha(ORIGINAL/fn)==h,"Screened A41 adapter mismatch: "+fn)
    for p,h in ((TEMPLATE,TEMPLATE_SHA),(DEV,DEV_SHA),(REFERENCE,REFERENCE_SHA)):
        check(sha(p)==h,"baseline drift: "+str(p))
