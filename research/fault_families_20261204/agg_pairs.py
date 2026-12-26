import glob, json, statistics, sys
from collections import Counter, defaultdict
sp = sys.argv[1]
rows = []
for p in sorted(glob.glob(f"{sp}/out/pairs_*.jsonl")):
    rows += [json.loads(line) for line in open(p, encoding="utf-8")]
med = lambda v: None if not [x for x in v if x is not None] else round(statistics.median([x for x in v if x is not None]), 3)
meter = [r for r in rows if r["kind"] == "meter+hif"]
print("== meter + HIF:", len(meter), "cases | meters per case:", dict(Counter(len(r["meters"]) for r in meter)), "| declared tolerance:", dict(Counter(round(r["declared_tolerance"], 4) if r["declared_tolerance"] else None for r in meter)))
print("   true meter has the largest residual: as it is", sum(1 for r in meter if r["true_meter_rank_raw"] == [1]), "| after the fault is located", sum(1 for r in meter if r.get("true_meter_rank_located") == [1]), "of", len(meter))
a = [r for r in meter if r.get("repair_after_locate", {}).get("status") == "ok"]
print("   order locate -> repair: repair ran", len(a), "| reading within tolerance", sum(1 for r in a if r["repair_after_locate"]["within_tolerance"]), "| estimator passes", sum(1 for r in a if r["repair_after_locate"]["estimate"]["passes"]),
      "| both", sum(1 for r in a if r["repair_after_locate"]["within_tolerance"] and r["repair_after_locate"]["estimate"]["passes"]),
      "| error median (sigma)", med([r["repair_after_locate"]["error_sigma"][0] for r in a]), "max", round(max(r["repair_after_locate"]["error_sigma"][0] for r in a), 2),
      "| fault effect at the meter, sigma: median", med([r["repair_after_locate"]["effect_at_meter_sigma"][0] for r in a]), "max", round(max(r["repair_after_locate"]["effect_at_meter_sigma"][0] for r in a), 2))
print("   not ok:", [(r["repair_after_locate"]) for r in meter if r.get("repair_after_locate", {}).get("status") != "ok"][:4])
b = [r for r in meter if r.get("repair_first", {}).get("status") == "ok"]
print("   order repair -> locate: repair ran", len(b), "| reading within tolerance", sum(1 for r in b if r["repair_first"]["within_tolerance"]),
      "| estimator passes after the repair alone", sum(1 for r in b if r["repair_first"]["estimate"]["passes"]),
      "| passes once the fault is located", sum(1 for r in b if r["repair_first"].get("then_located", {}).get("passes")),
      "| both reading and estimate", sum(1 for r in b if r["repair_first"]["within_tolerance"] and r["repair_first"].get("then_located", {}).get("passes")),
      "| error median (sigma)", med([r["repair_first"]["error_sigma"][0] for r in b]), "max", round(max(r["repair_first"]["error_sigma"][0] for r in b), 2))
line = [r for r in rows if r["kind"] == "rx+hif"]
print("\n== line + HIF:", len(line), "cases")
for rel in ("same", "adjacent", "distant"):
    it = [r for r in line if r["relation"] == rel]
    if not it: continue
    loc = [r for r in it if "located" in r]
    visible = [r for r in loc if not r["located"]["passes"]]
    a = [r for r in it if r.get("fit_after_locate", {}).get("status") == "ok"]
    b = [r for r in it if r.get("fit_first", {}).get("status") == "ok"]
    print(f"  {rel:9s} n {len(it)} | fault fit accepted with the stale model {len(loc)} | line error visible once the fault is located {len(visible)} | true line first by multiplier: located {sum(1 for r in loc if r.get('line_rank_by_multiplier_located') == 1)}, as it is {sum(1 for r in it if r.get('line_rank_by_multiplier_raw') == 1)}")
    print(f"            locate -> fit: ran {len(a)} | R and X within tolerance {sum(1 for r in a if r['fit_after_locate']['within_tolerance'])} | estimator passes (effect recomputed) {sum(1 for r in a if r['fit_after_locate'].get('estimate_effect_recomputed', {}).get('passes'))} | both {sum(1 for r in a if r['fit_after_locate']['within_tolerance'] and r['fit_after_locate'].get('estimate_effect_recomputed', {}).get('passes'))} | passes with the first effect kept {sum(1 for r in a if r['fit_after_locate']['estimate_same_effect']['passes'])}")
    print(f"            fit -> locate: ran {len(b)} | R and X within tolerance {sum(1 for r in b if r['fit_first']['within_tolerance'])} | estimator passes once located {sum(1 for r in b if r['fit_first'].get('then_located', {}).get('passes'))} | both {sum(1 for r in b if r['fit_first']['within_tolerance'] and r['fit_first'].get('then_located', {}).get('passes'))}")
    # among visible cases only
    av = [r for r in a if not r["located"]["passes"]]
    print(f"            among the {len(av)} with a visible line error: locate -> fit both {sum(1 for r in av if r['fit_after_locate']['within_tolerance'] and r['fit_after_locate'].get('estimate_effect_recomputed', {}).get('passes'))}; fit -> locate both {sum(1 for r in av if r.get('fit_first', {}).get('status') == 'ok' and r['fit_first']['within_tolerance'] and r['fit_first'].get('then_located', {}).get('passes'))}")
    errs = [(r.get("fit_after_locate") or {}).get("error") for r in it if r.get("fit_after_locate", {}).get("status") not in ("ok", None)]
    if errs: print("            fit errors:", Counter(str(e)[:70] for e in errs).most_common(3))
    nf = [r["fit_stale_model"] for r in it if "located" not in r]
    if nf: print("            fault fit not accepted:", nf[:3])
