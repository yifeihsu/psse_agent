"""Draw a study population of IEEE 14 roots with the existing generator (nothing in the repository changes).

    python build_study_suite.py REPO OUT_DIR PLAN_JSON [SEED]

Every root comes out under ``classifier_gated_diagnostics``, so each carries phase voltages, both-end phase
currents and harmonic voltages at one sensor sigma, as the stored all-family suites do.  The physical corpora are
the tracked 20260923opf ones, all windows (no train/evaluation partition: this is a truth-side study, not a
training set).
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

repo, out_dir, plan_json = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261204
sys.path.insert(0, repo)

from psse_env.dagger.suite_builder import partition_release_scenario_v1  # noqa: E402
from psse_env.providers import scenario_generator as sg  # noqa: E402

out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
plan = {str(k): int(v) for k, v in json.loads(plan_json).items()}
started = time.perf_counter()
generator = sg.Round0ScenarioGenerator(
    system="case14", seed=seed, source_partition=None,
    hif_sample_paths=list(sg.PHYSICAL_HIF_SAMPLE_PATHS), imbalance_sample_path=sg.PHYSICAL_IMBALANCE_SAMPLE_PATH,
    evidence_profile="classifier_gated_diagnostics", normalized_residual_threshold=4.0, hif_max_scans=10,
    derived_case_dir=out / "derived_cases",
    waveform_signature_mode={"hif": "discovered", "three_phase_unbalance": "discovered", "harmonic": "discovered"},
)
scenarios = generator.build(plan)
envelopes = [partition_release_scenario_v1(row, split="study") for row in scenarios]
(out / "suite.json").write_text(json.dumps(envelopes), encoding="utf-8")
report = generator.report()
(out / "generator_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
families = Counter(row["grouping"]["scenario_family"] for row in envelopes)
print(json.dumps({"built": dict(sorted(families.items())), "skipped": report.get("skipped_by_reason"),
                  "seconds": round(time.perf_counter() - started)}, indent=1))
