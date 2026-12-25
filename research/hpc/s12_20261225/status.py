"""One read-only snapshot for the existing PSSE watcher. Never submits or retries."""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess

from design import ROOT, RANGES, read, steps, sha


def command(*args):
    return subprocess.check_output(args, text=True, timeout=75).strip().splitlines()


def snapshot(root=ROOT, live=True):
    when = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    result = dict(asof=when, jobs={}, stages={}, index={}, reports={})
    for p in sorted((root/"jobs").glob("*.id")):
        job = p.read_text().strip()
        if job.isdigit():
            result["jobs"][p.stem] = job
    if live and result["jobs"]:
        ids = ",".join(sorted(set(result["jobs"].values())))
        # Query the live queue by user, then match recorded IDs. squeue -j errors
        # on installations which drop completed jobs from slurmctld quickly.
        queue = command("squeue","--me","-h","-o","%i|%j|%T|%M|%R|%S")
        result["queue"] = [s for s in queue if s.split("|")[0].split("_")[0] in set(result["jobs"].values())]
        result["accounting"] = command("sacct","-X","-D","-nP","-j",ids,"-o",
                                       "JobID,JobName,State,ExitCode,ElapsedRaw,Restarts,Start,End,NodeList,AllocTRES")
    for p in sorted((root/"data").glob("receipt[0-9]*.json")):
        x = read(p)
        wave = str(x["wave"])
        audit = root/f"audit/scored{wave}.json"
        parts = root/f"data/initial{wave}.json.parts"
        result["index"][wave] = dict(raw=x["generated"], eligible=x["size"], overlap=x["dedup_dropped"],
            scored=sum(f.name!="identity.json" for f in parts.glob("*.json") if not f.name.startswith(".")),
            published=read(audit) if audit.exists() else None)
    fallback = root/"jobs/no-l40s.json"
    if fallback.is_file():
        result["fallback"] = read(fallback)
    protocol = root/"protocol.json"
    if protocol.is_file():
        code = sha(protocol)
        result["protocol"] = code
        result["ready"] = (root/"audit/ready.json").is_file()
        for arm,(start,end) in RANGES.items():
            base = root/"runs"/arm
            file = base/"manifest.json"
            info = result["stages"][arm] = dict(start=start,end=end,accepted=(root/f"jobs/{arm}.accepted.json").exists())
            if file.is_file():
                m = read(file)
                i = m["iteration"]
                info.update(iteration=i,phase=m["phase"])
            elif not start:
                i = 0
                info.update(iteration=i,phase="rollout")
            else:
                info.update(phase="awaiting_handoff")
                continue
            if i < end:
                d = base/f"iteration_{i:03d}"
                info.update(target=steps(i),groups=len(list((d/"trajectories/groups").glob("*.jsonl"))),
                            evaluated=len(list((d/"evaluation/episodes").glob("*.json"))))
            for j in range(start,min(i,end)):
                rep = root/f"reports/{arm}/step_{steps(j)}.json"
                if rep.exists():
                    rec = read(rep)
                    if (rec["protocol"] == code and rec["update"]["after"] == steps(j)
                            and rec["arm"] == arm and len(rec["cases"]) == 306):
                        result["reports"][f"{arm}+{steps(j)}"] = rec["totals"]
        result["complete"] = (root/"reports/complete.json").exists()
    return result


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--brief",action="store_true")
    cli.add_argument("--files-only",action="store_true")
    args=cli.parse_args()
    data=snapshot(live=not args.files_only)
    if args.brief:
        for k in ("accounting","jobs"):
            data.pop(k,None)
    print(json.dumps(data,sort_keys=True))
