"""SCADA noise of the three IEEE 14 corpora against the declared sigma (0.001 on voltage, 0.01 on power channels).

    python noise_check.py REPO

Reading minus the noise-free value of the same snapshot: ``z_obs - z_true`` on the balanced corpus (its rows carry no
disturbance), ``z_obs - z_clean`` on the HIF windows and the unbalance snapshots (the sensor mean with the
disturbance present).
"""
import glob
import json
import os
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
from psse_env.providers import scenario_generator as sg  # noqa: E402
from psse_env.providers.matpower import measurement_index_map  # noqa: E402

index = measurement_index_map(14, 20)
groups = (("Vm", np.arange(122)[index["Vm"]], 0.001), ("Pinj", np.arange(122)[index["Pinj"]], 0.01),
          ("Qinj", np.arange(122)[index["Qinj"]], 0.01),
          ("flows", np.r_[index["Pf"], index["Qf"], index["Pt"], index["Qt"]], 0.01))


def report(name, pairs):
    delta = np.array([np.asarray(z, float) - np.asarray(mean, float) for z, mean in pairs])
    print(f"{name:22s} n {len(pairs):5d} | " + " | ".join(
        f"{key} {np.std(delta[:, cols]) / sigma:.3f}" for key, cols, sigma in groups) + "   (noise std over declared sigma)")


generator = sg.Round0ScenarioGenerator(system="case14", seed=1, source_partition=None, validate=False)
report("balanced corpus", [(row["z_obs"], row["z_true"]) for row in generator._corpus()["no_error"]])
pairs = []
for path in sorted(glob.glob(os.path.join(repo, "artifacts", "measurements", "hif_physical69_main_*_20260923opf", "samples.jsonl"))):
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        if row.get("scenario") != "no_error":
            pairs += [(scan["z_obs"], scan["z_clean"]) for scan in row["scans"] if scan.get("z_clean") is not None]
report("HIF windows, all scans", pairs)
path = str(sg.PHYSICAL_IMBALANCE_SAMPLE_PATH)
path = path if os.path.isabs(path) else os.path.join(repo, path)
rows = [json.loads(line) for line in open(path, encoding="utf-8")]
report("unbalance snapshots", [(row["z_obs"], row["z_clean"]) for row in rows if row.get("z_clean") is not None])
