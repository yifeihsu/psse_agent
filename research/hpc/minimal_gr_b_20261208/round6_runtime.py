"""Run one audited phase, or record device-level evidence for this allocation."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import dual_gpu


def query(kind, fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    return [[v.strip() for v in row] for row in csv.reader(output.splitlines()) if row]


def sample(assigned):
    devices = {
        uuid: dict(name=name, used_mib=int(used), total_mib=int(total), utilization_pct=util)
        for uuid, name, used, total, util in query("gpu", "uuid,name,memory.used,memory.total,utilization.gpu")
        if uuid in assigned
    }
    if set(devices) != set(assigned):
        raise RuntimeError("allocated GPUs disappeared from the telemetry inventory")
    processes = [
        dict(uuid=uuid, pid=int(pid), used_mib=memory)
        for uuid, pid, memory in query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
        if uuid in assigned
    ]
    return dict(devices=devices, processes=processes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["discover", "monitor", "phase"])
    parser.add_argument("iteration", type=int, nargs="?")
    parser.add_argument("phase", nargs="?")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("the coordinator must start with CUDA hidden")
    folder = Path(os.environ["ROUND6_ATTEMPT"])
    path = folder / "allocation.json"
    if args.action == "discover":
        allocation = dual_gpu.discover()
        with path.open("x") as stream:
            json.dump(asdict(allocation), stream, indent=2)
        return
    record = json.loads(path.read_text())
    allocation = dual_gpu.Allocation(tuple(record["devices"]), record["memory_mib"], tuple(record["uuids"]))
    if args.action == "phase":
        if args.iteration not in (3, 4, 5) or not args.phase:
            parser.error("phase requires iteration 3, 4 or 5 and a phase name")
        dual_gpu.run_phase(allocation, Path(os.environ["CFG"]), args.iteration, args.phase, folder)
        return
    with (folder / "gpu.jsonl").open("a") as stream:
        while True:
            row = dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            try:
                row.update(sample(allocation.uuids))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                row["error"] = str(exc)
            print(json.dumps(row), file=stream, flush=True)
            time.sleep(20)


if __name__ == "__main__":
    main()
