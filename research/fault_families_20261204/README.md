# New error types on IEEE 14: feasibility study (2026-12-04)

A truth-side study made before any change to `psse_env/minimal`: what an HIF, an unbalanced load and a harmonic
source do to the unchanged state estimate on IEEE 14, what clears each of them, what the estimate can and cannot
judge, where each object can be read in the auxiliary data, and how a meter repair or a line fit behaves beside
one. The findings are in `docs/fault_families_feasibility_20261204.md`; the design they lead to is section 3 of
`docs/fault_scalability_workplan_20261204.md`.

Nothing here is part of the environment, and nothing here is a proposed rule: every object named in these scripts
(faulted line, unbalanced bus, source bus, bad meter, stale line) comes from the labels. The scripts call the
repository's own numerical routines and write only to the scratch folder they are given.

| File | What it does |
|---|---|
| `cond.py` | The terms a located disturbance subtracts from the SCADA vector, assembled from existing routines: sequence correction, harmonic correction, the fitted HIF's effect, the source's injection |
| `build_study_suite.py` | Draws a study population with the existing generator (`classifier_gated_diagnostics`, tracked `20260923opf` corpora, every window) |
| `run_cond.py`, `agg_cond.py` | Per case: the estimate as it is, after each correction, with the true object located, and with every other line and phase or bus named instead; where the true object sits in simple transforms of the phasors and in the single-source scan |
| `run_pairs.py`, `agg_pairs.py` | A meter repair and a line fit beside a located HIF, in both orders |
| `run_pairs_iter.py`, `agg_pairs_iter.py` | A stale line that is also the faulted line: repeated fits with the fault's effect recomputed |
| `run_cross.py`, `agg_cross.py` | A meter error beside an unbalanced load or a harmonic source; a harmonic source with a stale line in the model; the sequence correction as a step of its own |
| `unbalance_power.py` | Rank of the unbalanced bus in signed and unsigned sequence columns |
| `leak_audit.py`, `phasor_state_check.py` | Do the auxiliary data tell a three-phase solve from a rotated balanced state on healthy cases, and why |
| `noise_check.py` | SCADA noise of the three corpora against the declared sigma |
| `results/` | The aggregates as printed on 2026-12-04 |

Commands are in section 5 of the findings note. The study populations are drawn by seed and are not stored.

## Suites of `minimal_env_v2` and their gates (added with the build, 2026-12-04)

These three scripts are not part of the study: they build and verify the suites of the `v2` environment
(`docs/fault_scalability_workplan_20261204.md`, section 9). The truth enters them as it does a truth-built
sequence: offline, to admit a case and to count what the true diagnosis repairs.

| File | What it does |
|---|---|
| `build_suite_v2.py` | Draws every class through the uniform case generator (`psse_env/providers/disturbance_cases.py`), runs the truth-built sequence of each case in the `v2` environment and applies the admission rule; writes the suite, the cases not admitted, one gate record per drawn case, sampled prompts and the healthy cases of the path audit. Shards are stored as they finish (`--resume`) |
| `gates_v2.py` | The gate report of a built suite: admission and solvable share per class, the rank of the true object in each view, whether the estimate tells a right location from a wrong one, prompt size, the path audit, one form |
| `count_tokens_v2.py` | Tokens of the sampled prompts through the chat template; needs an environment with the Gemma tokenizer and is run on the suite's folder before the gate report |

```
python -m research.fault_families_20261204.build_suite_v2 --output-dir output/<name> --workers 24 --path-audit 200
<python with the tokenizer> -m research.fault_families_20261204.count_tokens_v2 output/<name> <tokenizer folder>
python -m research.fault_families_20261204.gates_v2 output/<name>
```
