"""Materialize matched A/D/E/G input files. This command never runs a phase."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

from research.minimal_env.rl_train import MinimalRLConfig

TEMPLATE = Path(__file__).resolve().parents[1] / "hpc/minimal_rl_20261128/rl_stage_c2_from_control.json"


def configs(template: dict, runs: str, seed: int) -> dict[str, dict]:
    """E publishes the common first batch and coefficient. Use forward slashes across hosts."""
    base = runs.rstrip("/\\") + f"/seed_{seed}"
    result = {}
    for arm in "EADG":
        cfg = copy.deepcopy(template)
        cfg.update(output_dir=f"{base}/{arm}", seed=seed, counterfactual=dict(arm=arm, eta=0.5, kappa=math.log(2)))
        if arm != "E":
            cfg["counterfactual"]["first_batch_from"] = f"{base}/E"
        cfg["forks"] = (
            {"enabled": False}
            if arm == "A"
            else dict(
                enabled=True,
                save_all_observations=True,
                skip_unbeatable_cases=False,
                state_beam_size=2,
                tool_beam_size=1,
                stop_on_refused_call=True,
                ignore_noop_inspect=True,
                max_consecutive_refused_states=1,
                deterrence_weight=0.0,
            )
        )
        MinimalRLConfig(**cfg).validate()
        result[arm] = cfg
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template", type=Path, default=TEMPLATE, help="C2-style config with input paths for the target host"
    )
    parser.add_argument("--runs", required=True, help="parent of independent seed/arm output folders")
    parser.add_argument("--directory", required=True, type=Path, help="directory for four JSON files")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    plans = configs(json.loads(args.template.read_text(encoding="utf-8")), args.runs, args.seed)
    args.directory.mkdir(parents=True, exist_ok=True)
    for arm, cfg in plans.items():
        path = args.directory / f"{arm}.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != cfg:
            parser.error(f"refusing to replace a different configuration: {path}")
    for arm, cfg in plans.items():
        path = args.directory / f"{arm}.json"
        if not path.exists():
            path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"{path} -> {cfg['output_dir']}")


if __name__ == "__main__":
    main()
