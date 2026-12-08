"""Write a new matched A / G-R pair from a C2 template. No rollout or submission."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from psse_env.rl.scalar_counterfactual import DEFAULT_ETA

TEMPLATE = (
    Path(__file__).resolve().parents[1]
    / "hpc/minimal_rl_20261128/rl_stage_c2_from_control.json"
)


def configs(
    template: dict, runs: str, seed: int, initial_returns: str | None = None
) -> dict[str, dict]:
    root = runs.rstrip("/\\")
    base = f"{root}/seed_{seed}"
    result = {}
    for arm in ("A", "G-R"):
        cfg = copy.deepcopy(template)
        cfg.pop("counterfactual", None)
        cfg.update(output_dir=f"{base}/{arm}", seed=seed, focus={})
        cfg["scalar_training"] = dict(
            arm=arm,
            threshold=0.55,
            eta=DEFAULT_ETA,
            low_per_iteration=16,
            high_per_iteration=16,
            initial_returns=initial_returns
            or f"{root}/seed-independent/initial_returns.json",
            first_batch_from=None if arm == "A" else f"{base}/A",
        )
        cfg["forks"] = (
            dict(enabled=False)
            if arm == "A"
            else dict(
                enabled=True,
                scalar_only=True,
                save_all_observations=True,
                skip_unbeatable_cases=False,
                state_beam_size=2,
                tool_beam_size=1,
                stop_on_refused_call=True,
                ignore_noop_inspect=True,
                max_consecutive_refused_states=None,
                deterrence_weight=0.0,
            )
        )
        result[arm] = cfg
    return result


def main(argv=None):
    from research.minimal_env.rl_train import MinimalRLConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument(
        "--runs", required=True, help="output parent on the training host"
    )
    parser.add_argument(
        "--initial-returns", help="default RUNS/seed-independent/initial_returns.json"
    )
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(argv)
    plans = configs(
        json.loads(args.template.read_text(encoding="utf-8")),
        args.runs,
        args.seed,
        args.initial_returns,
    )
    for arm, cfg in plans.items():
        MinimalRLConfig(**cfg).validate()
        path = args.directory / f"{arm}.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != cfg:
            parser.error(f"refusing to replace a different configuration: {path}")
    args.directory.mkdir(parents=True, exist_ok=True)
    for arm, cfg in plans.items():
        path = args.directory / f"{arm}.json"
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(cfg, indent=2, allow_nan=False) + "\n")
        print(f"{path} -> {cfg['output_dir']}")


if __name__ == "__main__":
    main()
