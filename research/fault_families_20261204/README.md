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

## Suites of `minimal_env_v2` and their gates (2026-12-04 to 12-06)

These scripts are not part of the study: they build and verify the suites of the `v2` environment
(`docs/fault_scalability_workplan_20261204.md`, section 9). The truth enters them as it does a truth-built
sequence: offline, to admit a case and to count what the true diagnosis repairs.

The suites were built twice. The first build (section 9.2 of the workplan) solved a fault or an unbalanced load
in the checked-in three-phase model and stored one phasor and one spectrum row per bus. The second (section 9.3)
solves them in a model with a reactance to the negative sequence at every unit and loads of constant impedance,
and stores a row per node of the substation model, so that both views have a row for every bus of the
operator's network model as it stands. `--three-phase-model checked_in` selects the first model again; the row
form is the second's in either case.

| File | What it does |
|---|---|
| `make_label_corpora.py` | Runs the repository's two corpus generators once per split (train, dev, test), each with the split's seed: the faults (100 to 1000 ohm on the seven 69 kV lines) and the unbalanced loads a suite draws. A suite uses only their labels |
| `build_suite_v2.py` | Draws the 32 classes (the 14 compound classes of `v1`, 17 with a physical disturbance, one with nothing wrong) through the compound generator on each case's true network (`psse_env/providers/disturbance_cases.py`), runs the truth-built sequence of each case in the `v2` environment and applies the admission rule to the estimate that sequence ends on. Writes the suite, the cases not admitted, one gate record per drawn case and sampled prompts; with its options also what a wrong location does to the estimate, what every order of the true corrections ends in, and the check that a disturbance of no size leaves a case's undisturbed state as it is. `--split` names the seed and the label corpora. Shards are stored as they finish (`--resume`) |
| `gates_v2.py` | The gate report of a built suite: admission and solvable share per class and by where a disturbance sits against the other error, the rank of the true object in each view at the first state and after the case's other errors are corrected, whether every bus the true diagnosis names is a row of the table shown at that step, whether the estimate tells a right location from a wrong one, prompt size, the leak audit (a disturbance of no size, the view columns a disturbance does not touch compared across classes and by a classifier, one form), coverage, the order sweep, and what the splits share. It also reads a folder of the first build |
| `count_tokens_v2.py` | Tokens of the sampled prompts through the chat template; needs an environment with the Gemma tokenizer and is run on the suite's folder before the gate report |
| `generator_model_check.py` | A measurement, not a gate: where the negative-sequence current of an unbalanced load returns in the checked-in model, in the model with machine reactances and in the built one (machine reactances and loads of constant impedance), where the load's bus stands in the columns a policy reads it from, and the first build's forecast beside it. Result in `results/generator_model_check.txt` |

```
python -m research.fault_families_20261204.make_label_corpora
python -m research.fault_families_20261204.build_suite_v2 --split train --output-dir output/<name>/train --workers 24 --null-identity 2
python -m research.fault_families_20261204.build_suite_v2 --split dev --output-dir output/<name>/dev --workers 24 --wrong-locations --order-sweep 24 --null-identity 12
python -m research.fault_families_20261204.build_suite_v2 --split test --output-dir output/<name>/test --workers 24 --null-identity 12
<python with the tokenizer> research/fault_families_20261204/count_tokens_v2.py output/<name>/dev <tokenizer folder>
python -m research.fault_families_20261204.gates_v2 output/<name>/dev --other output/<name>/train output/<name>/test
```

The suites and the label corpora are under `output/`, which the repository does not track; the commands above
rebuild them from the seeds.
