"""Unbalance: where the true bus sits in signed sequence-power columns (every bus kept, the reference bus too).

Negative- and zero-sequence power leaving a bus into its lines, S = V_s * conj(sum of line currents leaving, s).
An unbalanced load turns positive-sequence power into the other two and sends it into the network; every other
element absorbs it; an ideal source holds V_2 = 0 and so exchanges none.
"""
import json, sys, statistics
import numpy as np
from collections import Counter
repo, sp = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from psse_env.minimal.kernel import NumericalKernel
from three_phase_nlm.branch_current_analysis import sequence_components
import cond
kernel = NumericalKernel(derived_case_dir=sp + "/derived")
suite = json.load(open(f"{sp}/study_physical/suite.json", encoding="utf-8"))
controls = json.load(open(f"{sp}/study_controls/suite.json", encoding="utf-8"))

def columns(case):
    leaving = {n: [0j, 0j, 0j] for n in case.bus_numbers}
    for row0, item in case.currents.items():
        for side, key in (("from_bus", "i_from"), ("to_bus", "i_to")):
            n = int(item[side])
            if n in leaving:
                leaving[n] = [a + b for a, b in zip(leaving[n], item[key])]
    seq_v = case.sequence_voltages()
    out = {}
    for n in case.bus_numbers:
        i0, i1, i2 = sequence_components(*leaving[n])
        v0, v1, v2 = seq_v[n]
        out[n] = {"p2": (v2 * np.conj(i2)).real, "p0": (v0 * np.conj(i0)).real, "p20": (v2 * np.conj(i2) + v0 * np.conj(i0)).real,
                  "i2": abs(i2), "i0": abs(i0), "v2": abs(v2)}
    return out

rank = {key: Counter() for key in ("p2", "p0", "p20")}
magnitude_rank = {key: Counter() for key in ("i2", "v2")}           # unsigned columns, every bus kept
magnitude_rank_no_reference = {key: Counter() for key in ("i2",)}   # the same with the reference bus left out
ratio = []; signs = Counter(); top_level = []
for r in suite:
    if r["grouping"]["scenario_family"] != "three_phase_unbalance":
        continue
    ex = r["execution"]
    c = cond.Case(kernel.providers, {"case": ex["case"], "measurements": ex["measurements"], "metadata": ex["metadata"]})
    label = r["audit"]["truth"]["true_unbalance_errors"][0]
    bus = int("".join(ch for ch in str(label["load_split"]["bus"]) if ch.isdigit()))
    cols = columns(c)
    for key in rank:
        order = sorted(cols, key=lambda n: -cols[n][key])      # most power sent into the network first
        rank[key][order.index(bus) + 1] += 1
    reference = c.bus_numbers[c.slack_row()]
    for key in magnitude_rank:
        order = sorted(cols, key=lambda n: -cols[n][key])
        magnitude_rank[key][order.index(bus) + 1] += 1
    for key in magnitude_rank_no_reference:
        order = [n for n in sorted(cols, key=lambda n: -cols[n][key]) if n != reference]
        magnitude_rank_no_reference[key][order.index(bus) + 1] += 1
    order = sorted(cols, key=lambda n: -cols[n]["p2"])
    ratio.append(cols[order[0]]["p2"] / max(abs(cols[order[1]]["p2"]), 1e-12))
    signs[(cols[bus]["p2"] > 0, sum(1 for n in cols if n != bus and cols[n]["p2"] > 3e-7))] += 1
    top_level.append(cols[bus]["p2"])
print("unbalance cases: rank of the true bus by sequence power sent into the network (all 14 buses kept)")
for key, name in (("p2", "negative-sequence"), ("p0", "zero-sequence"), ("p20", "both")):
    print(f"   {name:18s}", dict(sorted(rank[key].items())))
print("   unsigned columns, every bus kept: negative-sequence current leaving the bus", dict(sorted(magnitude_rank["i2"].items())),
      "| negative-sequence voltage", dict(sorted(magnitude_rank["v2"].items())))
print("   negative-sequence current leaving the bus, reference bus left out:", dict(sorted(magnitude_rank_no_reference["i2"].items())))
print("   negative-sequence power of the true bus, pu: median %.2e min %.2e | ratio to the next bus's magnitude: median %.1f min %.1f" % (statistics.median(top_level), min(top_level), statistics.median(ratio), min(ratio)))
print("   (true bus sends, number of other buses that send more than 3e-7):", dict(signs))
# level on other families: the largest value of the column
for name, rows in (("hif", [r for r in suite if r["grouping"]["scenario_family"] == "hif"][:40]),
                   ("harmonic", [r for r in suite if r["grouping"]["scenario_family"] == "harmonic"][:30]),
                   ("no_error", [r for r in controls if r["grouping"]["scenario_family"] == "no_error"])):
    tops = []
    for r in rows:
        ex = r["execution"]
        c = cond.Case(kernel.providers, {"case": ex["case"], "measurements": ex["measurements"], "metadata": ex["metadata"]})
        cols = columns(c)
        tops.append(max(cols[n]["p2"] for n in cols))
    print(f"   largest negative-sequence power sent, {name}: median {statistics.median(tops):.2e} max {max(tops):.2e}")
