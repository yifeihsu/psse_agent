"""Dispatch Screened A via the same isolated GPU workers as the screened G-R run."""

import argparse
import json
import os
from pathlib import Path

import dual_gpu


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("recheck", "phase"))
    p.add_argument("iteration", nargs="?", type=int)
    p.add_argument("phase", nargs="?")
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("coordinator must start with CUDA hidden")
    folder = Path(os.environ["ROUND6_ATTEMPT"])
    if folder.parent.resolve() != Path(os.environ["A_AUDIT"]).resolve():
        p.error("use an isolated Screened A attempt directory")
    data = json.loads((folder / "allocation.json").read_text())
    devices = dual_gpu.Allocation(tuple(data["devices"]), data["memory_mib"], tuple(data["uuids"]))
    if args.action == "recheck":
        dual_gpu.run_preflight(devices, Path(__file__).with_name("screened_a_audit.py"), action="recheck")
        return
    if args.iteration not in range(6):
        p.error("expected round index 0 through 5")
    dual_gpu.run_phase(devices, Path(os.environ["CFG"]), args.iteration, args.phase, folder, beam=False)


if __name__ == "__main__":
    main()
