"""The tables of the README from the stored outputs (2026-12-22).

    python -m research.sparse_errors_20261222.report --root output/sparse_errors_20261222 \\
        --output research/sparse_errors_20261222/results

Reads ``suite/manifest.json`` and ``suite/atoms.jsonl``, ``partition/records.jsonl``
and ``truth/records.jsonl`` under ``--root`` and prints the tables as Markdown.
With ``--output`` it also stores them (``tables.md``) beside copies of the
manifest and of the two summaries, which are small enough to keep in the
repository.  It computes nothing the records do not hold.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: The level the generator admits cases at; the environment's own test is at 0.05.
ADMISSION_ALPHA = 0.01


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return out


def share(count: int, total: int) -> str:
    return f"{count} of {total} ({100.0 * count / total:.1f}%)" if total else "0 of 0"


def percent(count: int, total: int) -> str:
    return f"{100.0 * count / total:.0f}%" if total else "n/a"


def quantile(values: Sequence[float], q: float) -> float:
    import numpy as np

    return float(np.percentile(np.asarray(values, dtype=float), q)) if len(values) else float("nan")


def passes_at(final: Mapping[str, Any] | None, alpha: float) -> bool:
    """Whether a final whole-network estimate passes both tests with the chi-square test read at ``alpha``."""
    from scipy.stats import chi2

    if not final:
        return False
    passes = float(final["chi_square"]) < float(chi2.ppf(1.0 - alpha, int(final["chi_square_dof"])))
    if final.get("residual_threshold") is not None:
        passes = passes and float(final["max_residual"]) < float(final["residual_threshold"])
    return bool(passes)


def best_whole(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The whole-network pass with second fits: the control run where there is one, else the plain pass itself."""
    again = record.get("whole_refit")
    return again if again is not None and "error" not in again else record["whole"]


def suite_tables(manifest: Mapping[str, Any], atoms: Sequence[Mapping[str, Any]]) -> list[str]:
    out = ["## Suite", ""]
    rows = []
    for name in manifest["plan"]:
        mine = [row for row in atoms if row["class"] == name]
        errors = [atom for row in mine for atom in row["atoms"]]
        lines = [atom for atom in errors if atom["kind"] == "parameter"]
        counts = Counter(len(row["atoms"]) for row in mine)
        results = [result for result in manifest["shard_results"] if result["class"] == name]
        attempts = sum(result["attempts"] for result in results)
        refusals: Counter = Counter()
        skips: Counter = Counter()
        for result in results:
            refusals.update(result["element_refusals"])
            skips.update(result["skipped_by_reason"])
        rows.append([
            name, len(mine), len(errors), f"{len(errors) / len(mine):.2f}", len(lines), len(errors) - len(lines),
            " ".join(f"{count}:{counts[count]}" for count in sorted(counts)), attempts,
            ", ".join(f"{reason} {count}" for reason, count in sorted(skips.items())) or "none",
            ", ".join(f"{reason} {count}" for reason, count in sorted(refusals.items())) or "none",
            len({atom["line_index1"] for atom in lines}),
        ])
    out += table(["class", "cases", "errors", "errors per case", "line errors", "bad meters", "cases by error count",
                  "cases drawn", "cases refused", "elements refused", "distinct lines with an error"], rows)
    return out + [""]


def partition_tables(records: Sequence[Mapping[str, Any]], classes: Sequence[str]) -> list[str]:
    from research.sparse_errors_20261222.partition_audit import summarize

    out = ["## Partition at the reported state", ""]
    cells = {name: summarize([record for record in records if record["class"] == name]) for name in classes}

    def row(label: str, value: Callable[[Mapping[str, Any]], Any]) -> list[Any]:
        return [label, *[value(cells[name]) for name in classes]]

    def ranks(cell: Mapping[str, Any], key: str) -> str:
        item = cell["rank_at_home"].get(key)
        return "none" if not item else (f"{100 * item['top1']:.0f} / {100 * item['top3']:.0f} / {100 * item['top5']:.0f}%"
                                        f" of {item['errors']}")

    def by_size(cell: Mapping[str, Any]) -> str:
        shares = cell["share_of_error_clusters_by_errors_at_home"]
        return " / ".join(f"{100 * shares.get(key, 0.0):.0f}" for key in ("1", "2", "3", "4+")) + "%"

    out += table(["", *classes], [
        row("cases", lambda c: c["cases"]),
        row("errors", lambda c: c["errors"]),
        row("clusters", lambda c: c["clusters"]),
        row("clusters per case, mean (max)", lambda c: f"{c['clusters_per_case']['mean']:.2f} ({c['clusters_per_case']['max']:.0f})"),
        row("errors the estimate flags on their own element", lambda c: share(c["errors_flagged"], c["errors"])),
        row("errors some region shows", lambda c: share(c["errors_inside_a_region"], c["errors"])),
        row("errors alone in their cluster", lambda c: share(c["errors_alone_at_home"], c["errors"])),
        row("clusters holding 1 / 2 / 3 / 4+ errors", by_size),
        row("clusters holding no error", lambda c: f"{c['clusters_without_error_at_home']} ({c['clusters_without_error_at_home_per_case']:.3f} a case)"),
        row("clusters whose region shows no error", lambda c: c["clusters_showing_no_error"]),
        row("clusters whose own test alarms", lambda c: share(c["clusters_with_regional_alarm"], c["clusters"])),
        row("cases with every error alone", lambda c: share(c["cases_every_error_alone"], c["cases"])),
        row("cases with no cluster above two errors", lambda c: share(c["cases_no_cluster_above_two_errors"], c["cases"])),
        row("cases of two errors or more with every error alone",
            lambda c: share(c["multi_error_cases_every_error_alone"], c["multi_error_cases"])),
        row("meters in a region, median / 90th / max",
            lambda c: f"{c['region_meters']['p50']:.0f} / {c['region_meters']['p90']:.0f} / {c['region_meters']['max']:.0f}"),
        row("regions of at most 256 meters", lambda c: f"{100 * c['share_regions_at_most_256_meters']:.0f}%"),
        row("characters of a region's tables, median / 90th / max",
            lambda c: f"{c['region_chars']['p50']:.0f} / {c['region_chars']['p90']:.0f} / {c['region_chars']['max']:.0f}"),
        row("characters of the whole network's tables, median", lambda c: f"{c['whole_chars']['p50']:.0f}"),
        row("true line in the top 1 / 3 / 5 of its region, alone", lambda c: ranks(c, "line_alone")),
        row("true line in the top 1 / 3 / 5, cluster shared", lambda c: ranks(c, "line_shared")),
        row("bad meter in the top 1 / 3 / 5 of its region, alone", lambda c: ranks(c, "meter_alone")),
        row("bad meter in the top 1 / 3 / 5, cluster shared", lambda c: ranks(c, "meter_shared")),
    ])
    out += ["", "By number of errors in the case:", ""]
    rows = []
    for name in classes:
        mine = [record for record in records if record["class"] == name and record.get("converged")]
        for count in sorted({record["count"] for record in mine}):
            cell = summarize([record for record in mine if record["count"] == count])
            largest = [max(cluster["meters"] for cluster in record["clusters"]) for record in mine
                       if record["count"] == count and record["clusters"]]
            rows.append([name, count, cell["cases"], cell["cases_every_error_alone"], cell["cases_no_cluster_above_two_errors"],
                         f"{cell['clusters_per_case']['mean']:.2f}", f"{quantile(largest, 50):.0f}"])
    out += table(["class", "errors", "cases", "every error alone", "no cluster above two errors", "clusters per case",
                  "largest region, median meters"], rows)
    return out + [""]


def truth_tables(records: Sequence[Mapping[str, Any]], classes: Sequence[str]) -> list[str]:
    out = ["## Truth-built sequences", ""]
    usable = [record for record in records if all(name in record and "error" not in record[name] for name in ("whole", "clusters"))]
    failed = len(records) - len(usable)
    if failed:
        out += [f"{failed} of {len(records)} cases have a pass that did not run; they are left out below.", ""]

    def cell(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        whole = [record["whole"] for record in group]
        refit = [best_whole(record) for record in group]
        clusters = [record["clusters"] for record in group]

        def solved(items: Sequence[Mapping[str, Any]]) -> int:
            return sum(1 for item in items if item["solved"])

        def quiet(items: Sequence[Mapping[str, Any]], alpha: float | None) -> int:
            return sum(1 for item in items if item["solved"] and (item["estimator_passes"] if alpha is None
                                                                  else passes_at(item.get("final"), alpha)))

        return {
            "cases": len(group), "errors": sum(record["count"] for record in group),
            "whole": solved(whole), "refit": solved(refit), "clusters": solved(clusters),
            "whole_quiet": quiet(whole, None), "refit_quiet": quiet(refit, None), "clusters_quiet": quiet(clusters, None),
            "whole_quiet_01": quiet(whole, ADMISSION_ALPHA), "refit_quiet_01": quiet(refit, ADMISSION_ALPHA),
            "clusters_quiet_01": quiet(clusters, ADMISSION_ALPHA),
            "whole_errors": sum(1 for item in whole for error in item["errors"] if error["repaired"]),
            "refit_errors": sum(1 for item in refit for error in item["errors"] if error["repaired"]),
            "clusters_errors": sum(1 for item in clusters for error in item["errors"] if error["repaired"]),
            "whole_damage": sum(1 for item in whole if item["damage"]), "refit_damage": sum(1 for item in refit if item["damage"]),
            "clusters_damage": sum(1 for item in clusters if item["damage"]),
            "whole_actions": sum(item["actions"] for item in whole) / max(len(group), 1),
            "refit_actions": sum(item["actions"] for item in refit) / max(len(group), 1),
            "clusters_actions": sum(item["actions"] for item in clusters) / max(len(group), 1),
            "episodes": sum(len(item["episodes"]) for item in clusters) / max(len(group), 1),
            "both": sum(1 for record in group if best_whole(record)["solved"] and record["clusters"]["solved"]),
            "whole_only": sum(1 for record in group if best_whole(record)["solved"] and not record["clusters"]["solved"]),
            "clusters_only": sum(1 for record in group if not best_whole(record)["solved"] and record["clusters"]["solved"]),
            "neither": sum(1 for record in group if not best_whole(record)["solved"] and not record["clusters"]["solved"]),
            "any": sum(1 for record in group if record["whole"]["solved"] or best_whole(record)["solved"] or record["clusters"]["solved"]),
        }

    by_class = {name: cell([record for record in usable if record["class"] == name]) for name in classes}
    rows = []
    for name in classes:
        c = by_class[name]
        for label, key in (("whole network, one fit a line", "whole"), ("whole network, second fits", "refit"),
                           ("cluster by cluster", "clusters")):
            rows.append([name, label, share(c[key], c["cases"]), share(c[f"{key}_errors"], c["errors"]),
                         share(c[f"{key}_quiet"], c[key]), share(c[f"{key}_quiet_01"], c[key]), c[f"{key}_damage"],
                         f"{c[f'{key}_actions']:.2f}"])
    out += table(["class", "pass", "cases solved", "errors repaired", "solved and the estimator passes (0.05)",
                  "solved and the estimator passes (0.01)", "cases with damage", "actions a case"], rows)
    out += ["", "Whole network with second fits against cluster by cluster, case by case:", ""]
    out += table(["class", "cases", "both", "whole network only", "cluster by cluster only", "neither", "solved by any pass",
                  "episodes a case"],
                 [[name, by_class[name]["cases"], by_class[name]["both"], by_class[name]["whole_only"], by_class[name]["clusters_only"],
                   by_class[name]["neither"], by_class[name]["any"], f"{by_class[name]['episodes']:.2f}"] for name in classes])
    out += ["", "By number of errors in the case:", ""]
    rows = []
    for name in classes:
        mine = [record for record in usable if record["class"] == name]
        for count in sorted({record["count"] for record in mine}):
            c = cell([record for record in mine if record["count"] == count])
            rows.append([name, count, c["cases"], c["whole"], c["refit"], c["clusters"], c["any"], f"{c['episodes']:.2f}",
                         f"{c['clusters_actions']:.1f}"])
    out += table(["class", "errors", "cases", "whole network", "with second fits", "cluster by cluster", "any pass",
                  "episodes a case", "actions a case (clusters)"], rows)
    out += ["", "Where the cluster-by-cluster loop stopped:", ""]
    stops = sorted({record["clusters"]["stop"] for record in usable})
    out += table(["class", *[f"{stop} (solved)" for stop in stops]],
                 [[name, *[f"{sum(1 for r in usable if r['class'] == name and r['clusters']['stop'] == stop)} "
                           f"({sum(1 for r in usable if r['class'] == name and r['clusters']['stop'] == stop and r['clusters']['solved'])})"
                           for stop in stops]] for name in classes])
    out += ["", "Episodes by the number of unrepaired true errors their region shows.  An episode is counted here when",
            "every error it shows is shown for the first time in the case; the later episodes that show an error again",
            "(a line whose fit did not repair it) are counted in the last column of the first row of their class.", ""]
    rows = []
    for name in classes:
        firsts: list[dict[str, Any]] = []
        repeats = empty = 0
        for record in usable:
            if record["class"] != name:
                continue
            seen: set[tuple[str, int]] = set()
            for episode in record["clusters"]["episodes"]:
                shown = {(str(kind), int(number)) for kind, number in episode["errors_shown"]}
                if not shown:
                    empty += 1
                elif shown & seen:
                    repeats += 1
                else:
                    firsts.append(episode)
                seen |= shown
        for position, shown in enumerate(sorted({min(len(episode["errors_shown"]), 4) for episode in firsts})):
            mine = [episode for episode in firsts if min(len(episode["errors_shown"]), 4) == shown]
            rows.append([name, "4+" if shown == 4 else shown, len(mine), share(sum(1 for e in mine if e["solved"]), len(mine)),
                         share(sum(1 for e in mine if e["solved"] and e["region_passes_after"]), len(mine)),
                         f"{quantile([e['region']['meters'] for e in mine], 50):.0f}",
                         f"{sum(e['actions'] for e in mine) / len(mine):.2f}",
                         f"{repeats} again, {empty} with no error" if position == 0 else ""])
    out += table(["class", "errors shown", "episodes", "repaired all it shows", "and the region then passes its test",
                  "region meters, median", "actions an episode", "other episodes"], rows)
    never = [(record["class"], len(record["clusters"]["errors_never_shown"])) for record in usable
             if record["clusters"]["errors_never_shown"]]
    out += ["", "Errors no episode's region ever showed: "
            + ", ".join(f"{name} {sum(count for cls, count in never if cls == name)} in "
                        f"{sum(1 for cls, _ in never if cls == name)} cases" for name in classes) + ".", ""]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest = json.loads((args.root / "suite" / "manifest.json").read_text(encoding="utf-8"))
    classes = [str(name) for name in manifest["plan"]]
    lines = ["# Tables (written by `research/sparse_errors_20261222/report.py`)", ""]
    lines += suite_tables(manifest, read_jsonl(args.root / "suite" / "atoms.jsonl"))
    partition = args.root / "partition" / "records.jsonl"
    if partition.exists():
        lines += partition_tables(read_jsonl(partition), classes)
    truth = args.root / "truth" / "records.jsonl"
    if truth.exists():
        lines += truth_tables(read_jsonl(truth), classes)
    text = "\n".join(lines) + "\n"
    print(text)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "tables.md").write_bytes(text.encode("utf-8"))
        for source, name in ((args.root / "suite" / "manifest.json", "suite_manifest.json"),
                             (args.root / "partition" / "summary.json", "partition_summary.json"),
                             (args.root / "truth" / "summary.json", "truth_summary.json")):
            if source.exists():
                shutil.copyfile(source, args.output / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
