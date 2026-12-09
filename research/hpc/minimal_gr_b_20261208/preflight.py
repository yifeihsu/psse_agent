"""Verify B's recorded order through the actual scalar driver before training."""
import json
import os
from pathlib import Path
import subprocess

from psse_env.minimal.scoring import RewardWeights
from research.minimal_env import initial_returns, paired_training as pt, rl_train as rt, scalar_training as st


def read(path):
    return json.loads(path.read_text())


def main():
    if not __debug__:
        raise RuntimeError("run verification without Python optimization")
    work = Path(os.environ["WORK"])
    cfg = Path(os.environ["CFG"])
    audit = work / "audit"
    roster = read(audit / "roster_check.json")
    check = read(audit / "driver_check.json")
    b = Path("/scratch/yx3882/minimal_rl_20261128/out/c2_from_control")
    c = rt.MinimalRLConfig.load(cfg)
    s = st.settings(c)
    assert check["ok"] and not check["problems"] and not Path(c.output_dir).exists()
    assert (check["training_cases"], check["development_cases"]) == (2550, 300)
    assert check["cases_drawn_for_the_first_iteration"] == 32 and check["episodes_per_iteration"] == 256
    assert check["scalar_draw"]["sampling"] == "privileged_historical_B"
    assert c.seed == 20261202 and (s.eta, s.threshold, s.improve_ratio) == (.25, .55, .30)
    assert s.weights is None and s.first_batch_from is None and not c.focus and not c.counterfactual
    assert c.fork_settings().scalar_only and RewardWeights.from_mapping(c.reward).parameter_fit_cost == 0
    assert roster["sha256"] == s.historical_pool_sha256 == pt._file(Path(s.historical_pool))
    assert roster["counts"] == {"failed": 309, "solved": 1784} and roster["matching_rounds"] == 6
    assert check["initial_adapter"] == read(b / "baseline/evaluation.json")["adapter"]
    suite = rt.load_suite(c.training_suite)
    initial_returns.check_source(c, suite)
    index_hash = pt._file(Path(s.initial_returns))
    assert index_hash == "2e75b8c84acb138d67f46f2e8406bc952680ca101d5a0bb66efeaf103d9548fb"
    draws = []
    for j in range(6):
        ids = [x["execution"]["scenario_id"] for x in rt.select_iteration_roots(c, suite, j)]
        recorded = b / f"iteration_{j:03d}" / "roots.json"
        assert len(set(ids)) == len(ids) == 32 and ids == read(recorded)
        draws.append(dict(iteration=j, ordered_ids_sha256=pt.digest(ids), recorded=str(recorded)))
    report = dict(ok=True, job=os.environ["SLURM_JOB_ID"],
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  config_sha256=pt._file(cfg), initial_index_sha256=index_hash,
                  pool_sha256=s.historical_pool_sha256, information="privileged sampling only",
                  eligible=2093, historical_counts=roster["counts"], matched_draws=draws,
                  scheduled_rounds=3, target_steps=17, seed=c.seed, eta=s.eta,
                  threshold=s.threshold, initial_ratio_I=s.improve_ratio, initial_ratio_P=.10,
                  first_batch_from=None)
    pt._save(audit / "preflight.json", report, immutable=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
