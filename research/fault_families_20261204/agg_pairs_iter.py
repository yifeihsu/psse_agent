"""Aggregate run_pairs_iter.py:  python agg_pairs_iter.py STUDY_DIR"""
import glob, json, statistics, sys
from collections import Counter
sp = sys.argv[1]
rows = [json.loads(line) for path in sorted(glob.glob(f"{sp}/out/iter_*.jsonl")) for line in open(path, encoding="utf-8")]
print("== a stale line that is also the faulted line:", len(rows), "cases; after each line fit the fault's effect is recomputed from the model as it stands")
for start in ("locate_first", "fit_first"):
    print(f" start: {start}")
    for step in range(4):
        items = [row[start][step] for row in rows if len(row[start]) > step]
        done = [item for item in items if "stopped" not in item]
        stopped = Counter(str(item.get("stopped"))[:60] for item in items if "stopped" in item)
        both = sum(1 for item in done if item["within_tolerance"] and item.get("estimate", {}).get("passes"))
        print(f"   after fit {step + 1}: reached {len(done)} | R and X within tolerance {sum(item['within_tolerance'] for item in done)}"
              f" | estimate passes {sum(1 for item in done if item.get('estimate', {}).get('passes'))} | both {both}"
              + (f" | stopped: {dict(stopped)}" if stopped else ""))
    # fault position after the last fit against the truth
    errors = []
    for row in rows:
        last = [item for item in row[start] if "stopped" not in item and item.get("alpha") is not None]
        if last and row["truth"].get("alpha") is not None:
            errors.append(abs(float(last[-1]["alpha"]) - float(row["truth"]["alpha"])))
    if errors:
        print(f"   fault position error after the last fit: median {statistics.median(errors):.4f} max {max(errors):.4f}")
    first = [abs(float(row[start][0]["alpha"]) - float(row["truth"]["alpha"])) for row in rows
             if row[start] and "stopped" not in row[start][0] and row[start][0].get("alpha") is not None and row["truth"].get("alpha") is not None]
    if first:
        print(f"   fault position error after the first fit: median {statistics.median(first):.4f} max {max(first):.4f}")
