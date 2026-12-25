"""One-time local inventory. Keep the input case objects off the cluster."""
import gzip
import json
from pathlib import Path
import sys
from design import identity,save,read,sha,check

def inventory(ops,dest,smoke):
    output={}
    for folder,groups in [("v2_probe_20261214",("probe","rltrain","rlval")),("v2_g3_20261219",("extra","online"))]:
        for g in groups:
            f=ops/folder/"data"/(g+".json.gz")
            with gzip.open(f) as stream:
                rows=json.load(stream)
            output[folder+"-"+g]=dict(count=len(rows),keys=[identity(x) for x in rows],source=sha(f))
    test=read(smoke/"ledger0.json")
    output["s12-smoke"]=dict(count=len(test),keys=[z["keys"] for z in test])
    check(sum(z["count"] for z in output.values())==718,"archive count")
    save(dest,output)
    print("inventoried", {k:v["count"] for k,v in output.items()},sha(dest))

if __name__=="__main__":
    inventory(*map(Path,sys.argv[1:]))
