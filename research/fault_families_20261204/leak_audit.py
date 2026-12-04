"""Do the auxiliary data tell the simulator path?  OpenDSS healthy windows against rotated healthy windows.

    python leak_audit.py REPO STUDY_DIR SUITE.json [MORE_SUITES...]

Every disturbance window of the present suites comes from a three-phase OpenDSS solve and every other root gets
phasors rotated from its balanced state.  If the two paths differ in anything but the disturbance, that difference
names the family.  The generator's control family (a healthy OpenDSS solve) isolates the path.  Features are
residuals of physical laws, so they do not depend on the operating point.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

repo, study = sys.argv[1:3]
sys.path.insert(0, repo)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import cond  # noqa: E402
from psse_env.minimal.kernel import NumericalKernel  # noqa: E402
from pypower.makeYbus import makeYbus  # noqa: E402
from three_phase_nlm.branch_current_analysis import sequence_components  # noqa: E402

kernel = NumericalKernel(derived_case_dir=f"{study}/derived")
rows = []
formats = defaultdict(Counter)
metadata_keys = defaultdict(Counter)
for suite in sys.argv[3:]:
    for root in json.load(open(suite, encoding="utf-8")):
        family = root["grouping"]["scenario_family"]
        ex = root["execution"]
        case = cond.Case(kernel.providers, {"case": ex["case"], "measurements": ex["measurements"], "metadata": ex["metadata"]})
        voltage_keys = tuple(sorted(case.voltage_rows[0]))
        current_keys = tuple(sorted(case.current_rows[0]))
        types = tuple(sorted((key, type(value).__name__) for key, value in case.voltage_rows[0].items()))
        ctypes = tuple(sorted((key, type(value).__name__) for key, value in case.current_rows[0].items()))
        formats[family][(voltage_keys, current_keys, types, ctypes, len(case.voltage_rows), len(case.current_rows))] += 1
        metadata_keys[family][tuple(sorted(case.metadata))] += 1
        sequences = case.sequence_voltages()
        v1 = np.array([sequences[number][1] for number in case.bus_numbers])
        internal = case.internal
        _ybus, yf, yt = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
        pred_f, pred_t = np.asarray(yf @ v1).ravel(), np.asarray(yt @ v1).ravel()
        line_res, xfmr_res, zero_sum, neg_i = [], [], [], []
        for row0, item in case.currents.items():
            i_from = sequence_components(*item["i_from"])
            i_to = sequence_components(*item["i_to"])
            gap = max(abs(i_from[1] - pred_f[int(row0)]), abs(i_to[1] - pred_t[int(row0)]))
            (xfmr_res if float(case.branch[int(row0), 8]) != 0.0 else line_res).append(gap)
            zero_sum.append(abs(sequence_components(*[a + b for a, b in zip(item["i_from"], item["i_to"])])[0]))
            neg_i.append(max(abs(i_from[2]), abs(i_to[2])))
        check = case.phase_power_check()
        vm = case.z[case.index["Vm"]]
        angle_ref = float(np.angle(case.voltages[case.bus_numbers[case.slack_row()]][0], deg=True))
        rows.append({
            "family": family,
            "line_current_gap": max(line_res), "transformer_current_gap": max(xfmr_res) if xfmr_res else 0.0,
            "line_current_gap_rms": float(np.sqrt(np.mean(np.square(line_res)))),
            "max_v2": max(abs(seq[2]) for seq in sequences.values()), "max_v0": max(abs(seq[0]) for seq in sequences.values()),
            "max_zero_sum": max(zero_sum), "max_i2": max(neg_i),
            "p_gap_sigma": check["max_abs_p_gap"] / 0.01, "q_gap_sigma": check["max_abs_q_gap"] / 0.01,
            "vm_gap_sigma": float(np.max(np.abs(vm - np.abs(v1)))) / 0.001,
            "vm_gap_signed_mean_sigma": float(np.mean(vm - np.abs(v1))) / 0.001,
            "reference_angle_deg": angle_ref,
            "z": [float(value) for value in case.z],
        })

families = sorted({row["family"] for row in rows})
print("format variants per family (one entry means one format):")
all_formats = set()
for family in families:
    print("  ", family, {index: count for index, count in enumerate(formats[family].values())})
    all_formats |= set(formats[family])
print("   distinct formats across families:", len(all_formats))
if len(all_formats) > 1:
    for item in all_formats:
        print("     ", item)
every_key = set().union(*[set(keys) for family in families for keys in metadata_keys[family]])
for family in families:
    always = set.intersection(*[set(keys) for keys in metadata_keys[family]])
    print(f"   metadata keys of {family} that some other family lacks or has:", sorted(every_key - always) or "none missing",
          "| variants", len(metadata_keys[family]))


def auc(a, b):
    """Probability that a value from ``a`` exceeds one from ``b`` (0.5 = not separable)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    greater = (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()
    return float(greater / (len(a) * len(b)))


features = [key for key in rows[0] if key not in ("family", "z")]
print("\nfeature: median by family, and how well it separates the first family from each other (AUC, 0.5 = cannot)")
base = families[0]
for name in features:
    by = {family: [row[name] for row in rows if row["family"] == family] for family in families}
    line = f"  {name:28s}" + " | ".join(f"{family} {np.median(by[family]):.4g}" for family in families)
    line += " || " + " ".join(f"AUC vs {family}: {auc(by[family], by[base]):.3f}" for family in families[1:])
    print(line)

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import cross_val_score

    for other in families[1:]:
        pair = [row for row in rows if row["family"] in (base, other)]
        y = np.array([row["family"] == other for row in pair], dtype=int)
        x_features = np.array([[row[name] for name in features] for row in pair])
        x_scada = np.array([row["z"] for row in pair])
        phasor_only = [name for name in features if not name.endswith("_sigma")]
        x_phasors = np.array([[row[name] for name in phasor_only] for row in pair])
        for label, x in (("all features", x_features), ("phasor-only features (no SCADA reading enters)", x_phasors),
                         ("SCADA vector alone", x_scada)):
            scores = cross_val_score(GradientBoostingClassifier(random_state=0), x, y, cv=5, scoring="roc_auc")
            print(f"\n5-fold classifier, {base} vs {other}, {label}: AUC {scores.mean():.3f} (+- {scores.std():.3f})")
except ImportError:
    print("scikit-learn not available: no classifier read")
