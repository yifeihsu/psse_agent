import glob, json, statistics, sys
from collections import Counter, defaultdict
sp = sys.argv[1]
rows = []
for p in sorted(glob.glob(f"{sp}/out/physical_*.jsonl")) + sorted(glob.glob(f"{sp}/out/controls_*.jsonl")):
    rows += [json.loads(line) for line in open(p, encoding="utf-8")]
by = defaultdict(list)
for r in rows: by[r["family"]].append(r)
def share(items, key):
    vals = [bool((r.get(key) or {}).get("passes")) for r in items]
    return f"{sum(vals)}/{len(vals)}"
def med(vals):
    vals = [v for v in vals if v is not None]
    return None if not vals else round(statistics.median(vals), 2)
order = ["hif", "measurement+hif", "three_phase_unbalance", "harmonic", "no_error", "measurement", "multi_measurement", "parameter", "topology"]
print("cases:", {f: len(by[f]) for f in order}, "| seconds median", med([r["seconds"] for r in rows]))
print("\n== estimator passes (both tests) after each bus-independent correction")
print(f"{'family':24s} {'raw':>8s} {'Vm offs':>8s} {'+power':>8s} {'rms':>8s} {'rms+flow':>9s} {'all':>8s}")
for f in order:
    it = by[f]
    print(f"{f:24s} {share(it,'raw'):>8s} {share(it,'after_voltage_offsets'):>8s} {share(it,'after_sequence_correction'):>8s} {share(it,'after_rms'):>8s} {share(it,'after_rms_flows'):>9s} {share(it,'after_all_bus_independent'):>8s}")
print("\n== chi-square medians (dof 95, threshold 118.75)")
for f in order:
    it = by[f]
    print(f"{f:24s} raw {med([r['raw'].get('chi_square') for r in it])} | offsets {med([r['after_voltage_offsets'].get('chi_square') for r in it])} | +power {med([r['after_sequence_correction'].get('chi_square') for r in it])} | rms {med([r['after_rms'].get('chi_square') for r in it])} | rms+flows {med([r['after_rms_flows'].get('chi_square') for r in it])}")
print("\n== sizes of the corrections, in sigmas of the channel (median / max over cases)")
for f in order:
    it = by[f]
    s = lambda k: (med([r['sizes'][k] for r in it]), round(max(r['sizes'][k] for r in it), 2))
    print(f"{f:24s} offsets {s('max_offset_sigma')} | non-positive-sequence power {s('max_power_sigma')} | rms {s('max_rms_sigma')} | harmonic flow power {s('max_harmonic_flow_sigma')}")
print("\n== levels (median / max): max zero-seq of two-terminal sum, max V2, V2 at bus 1, max I2 leaving, max phase power spread")
for f in order:
    it = by[f]
    s = lambda k: (float(f"{statistics.median([r['levels'][k] for r in it]):.3g}"), float(f"{max(r['levels'][k] for r in it):.3g}"))
    print(f"{f:24s} zero_sum {s('max_zero_sum')} | v2 {s('max_v2')} | v2_bus1 {s('v2_bus1')} | i2 {s('max_i2_leaving')} | spread {s('max_phase_power_spread')}")

print("\n== HIF at the true line and phase")
for f in ("hif", "measurement+hif"):
    it = by[f]
    ok = [r for r in it if r["hif"]["fit"].get("ok")]
    print(f, "| fit ok", f"{len(ok)}/{len(it)}", "| estimator passes after", f"{sum(1 for r in ok if r['hif'].get('after',{}).get('passes'))}/{len(it)}",
          "| without voltage offsets", f"{sum(1 for r in ok if r['hif'].get('after_without_voltage_offsets',{}).get('passes'))}/{len(it)}",
          "| chi median after", med([r['hif'].get('after',{}).get('chi_square') for r in ok]),
          "| rank of true line by zero-seq sum == 1:", f"{sum(1 for r in it if r['hif']['rank_zero_sum']==1)}/{len(it)}",
          "| phase by deviation right:", f"{sum(1 for r in it if r['hif']['phase_by_deviation']==r['hif']['phase'])}/{len(it)}")
    da = [abs(r['hif']['fit']['alpha'] - r['hif']['truth_alpha']) for r in ok]
    dr = [abs(r['hif']['fit']['r_hif_pu'] / r['hif']['truth_r_pu'] - 1) for r in ok]
    print("    |alpha error| median/max", round(statistics.median(da), 4), round(max(da), 4), "| relative resistance error median/max", round(statistics.median(dr), 5), round(max(dr), 4))
    notok = [r['hif']['fit'] for r in it if not r["hif"]["fit"].get("ok")]
    if notok: print("    not ok:", notok[:5])
    fails = [(r['id'], r['hif'].get('after')) for r in ok if not r['hif'].get('after',{}).get('passes')]
    print("    failing after:", len(fails), [(x[1].get('chi_square'), x[1].get('max_residual'), x[1].get('worst_meter')) for x in fails][:12])
print("\n== HIF at every other line and phase (wrong candidates)")
for f in order:
    it = by[f]
    tried = sum(r['hif_other_candidates']['tried'] for r in it)
    fit_ok = sum(r['hif_other_candidates']['fit_ok'] for r in it)
    passing_cases = [r for r in it if r['hif_other_candidates']['passing']]
    passing = sum(len(r['hif_other_candidates']['passing']) for r in it)
    lower = sum(r['hif_other_candidates']['lower_chi'] for r in it)
    print(f"{f:24s} tried {tried} | fit accepted {fit_ok} ({fit_ok/max(tried,1):.0%}) | candidates after which the estimator passes {passing} in {len(passing_cases)}/{len(it)} cases | lower chi-square {lower}")
    if f in ("hif", "three_phase_unbalance") and passing_cases:
        ex = passing_cases[0]
        print("      example:", ex.get('hif', {}).get('line'), ex.get('hif', {}).get('phase'), ex['hif_other_candidates']['passing'][:6])
# same-line other phase vs other line, for hif cases
same_line = other_line = 0; cases_same = cases_other = 0
for r in by["hif"]:
    line = r["hif"]["line"]
    sl = [c for c in r['hif_other_candidates']['passing'] if c[0] == line]
    ol = [c for c in r['hif_other_candidates']['passing'] if c[0] != line]
    same_line += len(sl); other_line += len(ol); cases_same += bool(sl); cases_other += bool(ol)
print("   hif cases: passing wrong candidates on the true line (other phase)", same_line, "in", cases_same, "cases; on another line", other_line, "in", cases_other, "cases")
rr = [c[2] for r in by["three_phase_unbalance"] for c in r['hif_other_candidates']['passing']]
if rr: print("   unbalance cases: fitted resistance (pu) of passing HIF candidates: median", round(statistics.median(rr), 1), "min", round(min(rr), 2), "| share above 100 pu:", round(sum(1 for v in rr if v > 100) / len(rr), 3))
rr = [c[2] for r in by["hif"] for c in r['hif_other_candidates']['passing']]
if rr: print("   hif cases: fitted resistance (pu) of passing wrong candidates: median", round(statistics.median(rr), 1), "min", round(min(rr), 2))

print("\n== unbalance: rank of the true bus")
it = by["three_phase_unbalance"]
for k in ("rank_v2", "rank_i2_leaving", "rank_phase_power_spread"):
    c = Counter(r["unbalance"][k] for r in it)
    print("  ", k, "first:", c.get(1, 0), "second:", c.get(2, 0), "third or lower:", sum(v for kk, v in c.items() if kk and kk > 2), "of", len(it))
print("   spread ratio first/second: median", med([r['unbalance']['spread_ratio_first_to_second'] for r in it]), "min", round(min(r['unbalance']['spread_ratio_first_to_second'] for r in it), 2))
print("   by bus (rank by phase power spread == 1):", {b: f"{sum(1 for r in it if r['unbalance']['bus']==b and r['unbalance']['rank_phase_power_spread']==1)}/{sum(1 for r in it if r['unbalance']['bus']==b)}" for b in sorted({r['unbalance']['bus'] for r in it})})

print("\n== harmonic")
it = by["harmonic"]
print("   scan rank of the true bus == 1:", sum(1 for r in it if r['harmonic']['scan_rank'] == 1), "of", len(it), "| largest-distortion bus is the source:", sum(1 for r in it if r['harmonic']['rank_distortion'] == 1),
      "| bus of largest distortion:", dict(Counter(r['harmonic']['max_distortion_bus'] for r in it).most_common(6)))
print("   score ratio second/best: median", med([r['scan']['second_score'] / max(r['scan']['best_score'], 1e-9) for r in it]), "min", round(min(r['scan']['second_score'] / max(r['scan']['best_score'], 1e-9) for r in it), 1))
print("   estimator passes: rms only", share(it, 'after_rms'), "| rms + flows", share(it, 'after_rms_flows'),
      "| measured + source injection", f"{sum(1 for r in it if r['harmonic']['after_measured_with_injection']['passes'])}/{len(it)}",
      "| fit at true bus", f"{sum(1 for r in it if r['harmonic']['fit_at_true']['passes'])}/{len(it)}")
wrong = sum(r['harmonic']['wrong_buses'] for r in it); wp = sum(len(r['harmonic']['wrong_buses_passing']) for r in it)
print("   fit at a wrong bus: estimator passes for", wp, "of", wrong, "wrong buses;", sum(1 for r in it if r['harmonic']['wrong_buses_passing']), "of", len(it), "cases have at least one;",
      "cases where every wrong bus fails and the true one passes:", sum(1 for r in it if r['harmonic']['fit_at_true']['passes'] and not r['harmonic']['wrong_buses_passing']))
print("   chi-square at true bus is the smallest of all buses:", sum(1 for r in it if min(r['harmonic']['chi_by_bus'], key=lambda b: r['harmonic']['chi_by_bus'][b] if r['harmonic']['chi_by_bus'][b] is not None else 1e99) == str(r['harmonic']['bus'])), "of", len(it))
print("   by source bus: rms+flows passes", {b: f"{sum(1 for r in it if r['harmonic']['bus']==b and r['after_rms_flows']['passes'])}/{sum(1 for r in it if r['harmonic']['bus']==b)}" for b in sorted({r['harmonic']['bus'] for r in it})})
print("   scan on non-harmonic cases: best score median", med([r['scan']['best_score'] for f in order if f != 'harmonic' for r in by[f]]), "second/best median", med([r['scan']['second_score'] / max(r['scan']['best_score'], 1e-9) for f in order if f != 'harmonic' for r in by[f]]))
print("   scan on harmonic cases: best score median", med([r['scan']['best_score'] for r in it]))
json.dump({"n": len(rows)}, open(f"{sp}/out/agg_marker.json", "w"))
