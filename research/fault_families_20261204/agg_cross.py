import glob, json, sys, statistics
from collections import Counter, defaultdict
sp = sys.argv[1]
rows = [json.loads(line) for path in sorted(glob.glob(f"{sp}/out/cross_*.jsonl")) for line in open(path, encoding="utf-8")]
med = lambda v: round(statistics.median(v), 3) if v else None

print("== a meter error beside an unbalanced load or a harmonic source")
for family in ("three_phase_unbalance", "harmonic"):
    r = [x for x in rows if x["kind"] == "meter" and x["family"] == family]
    if not r: continue
    a = [x["reduce_then_repair"] for x in r]; b = [x["repair_then_reduce"] for x in r]
    ok_a = [x for x in a if x.get("status") == "ok"]; ok_b = [x for x in b if x.get("status") == "ok"]
    print(f" {family}: n {len(r)} | true meter has the largest residual: as it is {sum(x['rank_raw'] == 1 for x in r)}, after the reduction {sum(x['rank_reduced'] == 1 for x in r)}"
          f" | estimate passes after the reduction alone {sum(x['reduced']['passes'] for x in r)} | reduction at the meter, sigma: median {med([x['reduction_at_meter_sigma'] for x in r])} max {round(max(x['reduction_at_meter_sigma'] for x in r), 2)}")
    print(f"    reduce -> repair: ran {len(ok_a)} | reading within tolerance {sum(x['within_tolerance'] for x in ok_a)} | estimate passes {sum(x['estimate']['passes'] for x in ok_a)} | both {sum(x['within_tolerance'] and x['estimate']['passes'] for x in ok_a)} | error sigma median {med([x['error_sigma'] for x in ok_a])} max {round(max(x['error_sigma'] for x in ok_a), 2)}")
    print(f"    repair -> reduce: ran {len(ok_b)} | reading within tolerance {sum(x['within_tolerance'] for x in ok_b)} | estimate passes {sum(x['estimate']['passes'] for x in ok_b)} | both {sum(x['within_tolerance'] and x['estimate']['passes'] for x in ok_b)} | error sigma median {med([x['error_sigma'] for x in ok_b])} max {round(max(x['error_sigma'] for x in ok_b), 2)} | passes before the reduction {sum(x['estimate_before_reduction']['passes'] for x in ok_b)}")
    bad = [x for x in a if x.get("status") != "ok"] + [x for x in b if x.get("status") != "ok"]
    if bad: print("    not ok:", Counter(str(x.get("error"))[:80] for x in bad))

print("\n== harmonic source with one stale R or X in the operator's model")
r = [x for x in rows if x["kind"] == "stale"]
if r:
    print(f" n {len(r)} | scan ranks the source first {sum(x['scan_rank'] == 1 for x in r)} | second/best score ratio: median {med([x['scan_ratio'] for x in r])} min {round(min(x['scan_ratio'] for x in r), 2)}")
    print(f" estimate passes: as it is {sum(x['raw']['passes'] for x in r)} | after the reduction {sum(x['reduced']['passes'] for x in r)}")
    print(f" stale line first by multiplier: as it is {sum(x['line_rank_raw'] == 1 for x in r)} | after the reduction {sum(x['line_rank_reduced'] == 1 for x in r)} | within the first three after the reduction {sum((x['line_rank_reduced'] or 99) <= 3 for x in r)}")
    print(f" what the stale line changes in the reduction, sigma: median {med([x['reduction_change_sigma'] for x in r])} max {round(max(x['reduction_change_sigma'] for x in r), 2)}")
    bad = [x for x in r if x['scan_rank'] != 1]
    print(" scan misses:", [(x['bus'], x['scan_rank'], x['line'], x['stale'], round(x['factor'], 2)) for x in bad][:12])
    lines = [x for x in r if not x["transformer"]]; xf = [x for x in r if x["transformer"]]
    print(f" lines {len(lines)}: scan first {sum(x['scan_rank'] == 1 for x in lines)} | transformers {len(xf)}: scan first {sum(x['scan_rank'] == 1 for x in xf)}")

print("\n== the sequence correction as a step of its own")
r = [x for x in rows if x["kind"] == "separate" and x["family"] == "hif"]
if r:
    print(f" HIF, n {len(r)}: passes after the sequence correction alone {sum(x['after_sequence']['passes'] for x in r)} | with the fault's shunt added {sum(x.get('sequence_plus_shunt', {}).get('passes', False) for x in r)} | shunt fitted on the reduced readings {sum(x.get('sequence_plus_shunt_fitted_on_reduced', {}).get('passes', False) for x in r)}")
    print("   chi-square medians: after sequence", med([x['after_sequence']['chi_square'] for x in r]), "| with shunt", med([x['sequence_plus_shunt']['chi_square'] for x in r if 'sequence_plus_shunt' in x]))
r = [x for x in rows if x["kind"] == "separate" and x["family"] == "three_phase_unbalance"]
if r:
    t = Counter()
    for x in r:
        t.update(x["hif_named"])
    passing = sum(x['after_sequence']['passes'] for x in r)
    print(f" unbalance, n {len(r)}: passes after the sequence correction alone {passing}")
    print(f"   every line and phase named as an HIF on top of it: tried {t['tried']} | fit accepted {t['accepted']} | estimate passes {t['passes']} | verdict differs from the correction alone {t['verdict_changed']} | fitted resistance below 100 pu {t['resistance_below_100']}, below 10 pu {t['resistance_below_10']}")
    print(f"   cases with at least one named HIF that changes the verdict: {sum(x['hif_named']['verdict_changed'] > 0 for x in r)}")
