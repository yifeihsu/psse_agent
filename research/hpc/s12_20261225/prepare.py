"""Freeze the sampled population, paired rosters and the exact driver inputs."""
from pathlib import Path
import sys

from design import (A41, DEV, ROOT, REFERENCE, TEMPLATE, SEED, THRESHOLD, ARMS, RANGES,
                    check, read, save, sha, digest, rid, pin_model, steps)
import rosters
import scoring_pass


def training_config(base, root, arm, draws):
    count = 4 if arm == "wide4" else 8
    per = 128 // count
    # A fixed cap of 24 cases would quietly change the share of trajectories
    # eligible for the base KL term when K changes. Keep all constant groups.
    rows = dict(base["rows"], preservation_max_groups=None)
    return dict(base, seed=SEED, samples_per_root=count, rows=rows,
                training_suite=str(root/"data/train.json"), output_dir=str(root/"runs"/arm),
                evaluate_every_iteration=True, evaluate_every=1,
                baseline_evaluation=False, baseline_from=None, update_checkpoint_rows=16,
                scalar_training=dict(arm="A", low_per_iteration=per, high_per_iteration=per,
                                     initial_returns=str(root/"data/returns.json"),
                                     threshold=THRESHOLD, eta=.25, ordered_draws=draws))


def select(wave):
    from research.minimal_env import (initial_returns as ir, rl_train as rt,
                                       paired_training as pt, scalar_training as st)
    cfg = scoring_pass.config(wave)
    receipt = scoring_pass.audit_dataset(ROOT, wave)
    source = Path(st.settings(cfg).initial_returns)
    a = read(ROOT/f"audit/scored{wave}.json")
    check(sha(source) == a["index"] and a["total"] == receipt["size"], "index seal")
    suite = rt.load_suite(cfg.training_suite)
    ir.check_source(cfg, suite)
    cases = st.inventory(suite)
    obj = pt._read(source)
    check(obj["identity"] == st.index_identity(cfg, cases), "starting scores do not match inputs")
    family = {k: v["audit"]["compound"]["class"] for k, v in cases.items()}
    scores = obj["returns"]
    check(set(scores) == set(family) and all(st.finite(v) for v in scores.values()), "invalid full scores")
    from collections import Counter
    counts = {band: Counter(family[k] for k, v in scores.items() if (v < THRESHOLD) == low)
              for band, low in (("low", True), ("high", False))}
    supply = {b: dict(total=sum(c.values()), families=dict(c),
                      quartets=sum(n//4 for n in c.values())) for b, c in counts.items()}
    save(ROOT/f"audit/supply{wave}.json", dict(index=sha(source), **supply))
    print("AVAILABLE", supply, flush=True)
    plan = rosters.build(family, scores)
    selected = sorted(k for row in plan["draws"]["fresh8"] for k in row)
    sample = [cases[k] for k in selected]
    check(len(selected) == len(set(selected)) == 256, "missing fresh IDs")
    save(ROOT/"data/train.json", sample)
    save(ROOT/"audit/rosters.json", dict(plan, wave=wave, index_sha=a["index"], seed=SEED,
         receipt=sha(ROOT/f"data/receipt{wave}.json"),
         selected={k:dict(family=family[k], initial=scores[k]) for k in selected}))
    return plan, sample, {k:scores[k] for k in selected}


def prepare(wave):
    from research.minimal_env import (initial_returns as ir, rl_train as rt,
                                      paired_training as pt, scalar_training as st)
    from psse_env.minimal.scoring import RewardWeights
    pin_model()
    check(not any((ROOT/"runs"/a/"manifest.json").exists() for a in ARMS), "already started")
    plan, sample, values = select(wave)
    dev = list(map(rid, rt.load_suite(DEV)))
    ref = read(REFERENCE)
    check(len(dev) == len(set(dev)) == 306 and not set(dev) & set(values), "invalid validation set")
    check([x["scenario_id"] for x in ref["episodes"]] == dev and ref["settings"]["decoding"] == "greedy"
          and sum(x["solved"] for x in ref["episodes"]) == 211, "A41 pairing")
    files = [ROOT/"data/train.json", ROOT/"audit/rosters.json", DEV, REFERENCE, TEMPLATE,
             A41/"adapter_config.json", A41/"adapter_model.safetensors", ROOT/"COMMIT"]
    norms = []
    for arm in ARMS:
        cfg_file = ROOT/(arm+".json")
        draws = plan["draws"][arm]
        obj = training_config(read(TEMPLATE), ROOT, arm, draws)
        save(cfg_file, obj)
        files.append(cfg_file)
        cfg = rt.MinimalRLConfig.load(cfg_file)
        s = st.settings(cfg)
        t = cfg.update_settings(0)
        check(s.arm == "A" and not cfg.fork_settings().enabled and not cfg.focus and t.carry_optimizer
              and t.fresh_optimizer_steps == 1 and t.optimizer_steps == 8 and cfg.max_actions == 16
              and cfg.initial_adapter == str(A41) and not cfg.development_limit and s.threshold == .55
              and RewardWeights.from_mapping(cfg.reward).parameter_fit_cost == 0, "changed treatment")
        common = cfg.as_dict()
        for k in ("samples_per_root","output_dir"):
            common.pop(k)
        for k in ("low_per_iteration","high_per_iteration","ordered_draws"):
            common["scalar_training"].pop(k)
        norms.append(digest(common))
        if arm == "shared8":
            path = Path(s.initial_returns)
            stamp = path.with_name(path.name+".source.json")
            pt._save(path, dict(identity=st.index_identity(cfg, st.inventory(sample)), returns=values), immutable=True)
            pt._save(stamp, dict(index=sha(path), source=ir.source_stamp(cfg)), immutable=True)
            files += [path,stamp]
        info = rt.check(cfg)
        check(info["ok"], info)
        save(ROOT/"audit"/(arm+".check.json"), info)
        pt.bind_run(cfg)
        for i, row in enumerate(draws):
            chosen, meta = st.draw(cfg, sample, i)
            check(list(map(rid, chosen)) == row and meta["low"] == meta["high"] == 128 and cfg.evaluated(i)
                  and len(chosen)*cfg.samples_per_root == 256, "bad draw/budget")
    check(len(set(norms)) == 1, "non-treatment config mismatch")
    protocol = dict(seed=SEED, wave=wave, dev=dev, reference=str(REFERENCE),
        initial=str(A41), commit=(ROOT/"COMMIT").read_text().strip(), common=norms[0],
        files={str(p):sha(p) for p in files}, draws=plan["draws"], ranges=RANGES,
        steps=[steps(i) for i in range(8)], per_iteration=256,
        first_import=128, single_card=True, objective="scalar A GRPO", threshold=THRESHOLD)
    save(ROOT/"protocol.json", protocol)
    print("ROSTERS_LOCKED", sha(ROOT/"protocol.json"), plan["counts"], flush=True)


if __name__ == "__main__":
    prepare(int(sys.argv[1]))
