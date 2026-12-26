"""The label corpora of the three splits (``build_suite_v2.SPLITS``): the faults and unbalanced loads a suite draws.

    python -m research.fault_families_20261204.make_label_corpora [--output-dir output/ff_v2_corpora] [--splits train dev test]

Runs the repository's two corpus generators once per split, with the split's seed.  A suite uses only the labels of
these files: a fault's line, phase, position and resistance, and a load's bus and phase shares.  The operating
point, network, solve and noise of every case are the suite generator's own.  The faults are 100 to 1000 ohm on the
seven 69 kV lines: the range in which a fault alarms the estimator on this system (13.8 kV faults of that size do
not).  The splits share no seed, so they share no label.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from research.fault_families_20261204.build_suite_v2 import LABELS_DIR, REPO_ROOT, SPLITS

FAULT_OPTIONS = ("--n-no-error", "0", "--resistance-units", "ohm", "--r-hif-ohm-bands", "100:200,200:500,500:1000",
                 "--voltage-stratum", "69kv", "--shunt-convention", "ybus", "--scans-per-window", "1", "--dispatch-mode", "opf",
                 "--three-phase-noise-pu", "1e-4", "--branch-current-noise-pu", "1e-4")
LOAD_OPTIONS = ("--n-no-error", "0")


def commands(output: Path, splits: Sequence[str]) -> list[list[str]]:
    out = []
    for name in splits:
        split = SPLITS[name]
        out.append([sys.executable, "Transmission/generate_measurements_hif_ieee14.py", "--out", str(output / split["hif"]),
                    "--n-hif", str(split["hif_rows"]), "--seed", str(split["seed"]), *FAULT_OPTIONS])
        out.append([sys.executable, "Transmission/generate_measurements_imbalance.py", "--out", str(output / split["unbalance"]),
                    "--n-imbalance", str(split["unbalance_rows"]), "--seed", str(split["seed"]), *LOAD_OPTIONS])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=LABELS_DIR)
    parser.add_argument("--splits", nargs="*", default=sorted(SPLITS), choices=sorted(SPLITS))
    parser.add_argument("--print", action="store_true", help="print the commands and run nothing")
    args = parser.parse_args(argv)
    todo = commands(args.output_dir, args.splits)
    if args.print:
        for command in todo:
            print(" ".join(command))
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    running = [(command, subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
               for command in todo]
    failed = 0
    for command, process in running:
        _stdout, stderr = process.communicate()
        target = Path(command[command.index("--out") + 1])
        rows = sum(1 for _line in (target / "samples.jsonl").open(encoding="utf-8")) if (target / "samples.jsonl").is_file() else 0
        print(f"{target.name}: exit {process.returncode}, {rows} rows")
        if process.returncode != 0:
            failed += 1
            sys.stderr.write(stderr[-2000:])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
