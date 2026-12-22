# Fault families and IEEE 118 in the minimal environment: architecture and experiment workplan (2026-12-04)

**Status (2026-12-07): F1 and F2 on IEEE 14 are built and gated on this machine (approved 2026-12-04, with the
recommendations on decisions 1 to 5 and no training before the F2 corpora). The two decisions F2 left were taken on
2026-12-05 ("Rebuild with both"), and the three suites are rebuilt with machine reactances, loads of constant
impedance and auxiliary rows per section of the substation model. Section 9 holds the records: 9.1 for F1, 9.2 for
F2's first build, 9.3 for the rebuild, its verification gates and what it found, 9.4 for the preparation of F3's
supervised pass ("Yes, prepare F3", in answer to the report of 9.3): the demonstration rows of the train suite and
the cell, checked on this machine. The suites of 9.3 are the ones for F3. The cell was then deployed to its own
directory and its smoke run ("Yes, deploy and smoke", 2026-12-07): both smoke jobs completed and found no defect
(9.4). The pass from the base model, with its row gate and its two evaluations, was submitted the same day at
18:31 UTC ("Yes, submit"); there is no result yet. No other cluster action was taken. Sections 1 to 8 are the
proposal as it was signed; changes made in the build are marked in place.** Branch `claude/psse-agent-fault-scalability-4fcd65`, started at `b1c830b`
(`claude/minimal-rl-c1-cell-20261129`).

**Revision of 2026-12-04, after the first reading.** The direction given was: IEEE 14 and the new error types
first, IEEE 118 after. So (a) the order of work is turned round (sections 5 to 7); (b) the open problems of the
fault families were measured on IEEE 14 before any change to the environment
(`docs/fault_families_feasibility_20261204.md`, scripts and printed results in
`research/fault_families_20261204/`), and section 3 is rewritten on those numbers; (c) section 4 (IEEE 118)
stands as it was and waits.

The audit was read-only. The measurements ran existing code on this machine and wrote to a scratch folder. No
cluster action was taken; the worktree `c1-cell-20261129` and `/scratch/yx3882/minimal_rl_20261128` were not
touched.

Sections: 1 constraints, 2 audit, 3 design for the fault families on IEEE 14, 4 design for IEEE 118 (deferred),
5 experiments, 6 phases and cost, 7 decisions that need a word, 8 what RL is expected to learn and the risks,
9 build record (9.4: the supervised pass of F3, prepared).

## 1. What is asked, and what binds it

Two extensions of `psse_env/minimal` (contract `minimal_env_v1`) and of its one-step-fork RL:

- **A, fault families.** High-impedance faults (HIF), three-phase unbalance and harmonic sources, alone and
  together with the three families the environment has (topology, line parameters, measurements). **First, on
  IEEE 14.**
- **B, scale.** IEEE 118: zero-shot transfer of the IEEE 14 adapters, adaptation on IEEE 118, the rule expert as
  the baseline. **After A.**

Binding, as stated in the request:

1. No domain rule and no truth anywhere in observations, tool preconditions, action execution or fork selection:
   no tool gated on a residual, unbalance or distortion level, no prescribed order, no fuzzy name matching, no
   hidden truth flag read during a rollout or a fork's row selection. Truth enters only the offline scoring
   (`scoring.py`) and the offline truth-built sequences.
2. The live worktree and the live cluster directory are not modified, and every cluster action waits for an
   explicit word.

Standing directions that also apply: no hand rules in demonstrations (2026-11-21), the estimator's output shown
whole (2026-11-15), auxiliary data never revealing the family by its availability (2026-09-25), results counted
against the cases a truth-built sequence repairs (2026-11-18), impossible cases reported as failures (2026-10-28).

## 2. Audit

### 2.1 The minimal environment and fork RL as they stand

Six actions (`inspect`, `correct_topology`, `correct_parameters`, `correct_measurements`, `undo`, `finish`), a
form-only execution contract (six refusal codes), saved versions, 16 actions, tables of the last two versions in
the prompt. The kernel runs the profile `scada_only`, under which a case's auxiliary streams are removed before the
environment sees it (`env.reset` calls `sanitize_execution_for_profile`). Scoring compares the final state with the
clean one object by object; the reward is outcome minus false claim, damage, action and refusal costs
(`RewardWeights`: 1.0, 0.5, 0.25 per object up to 0.5, 0.01, 0.02).

Reference numbers on the 300 development cases of IEEE 14, of which a truth-built sequence repairs 247: rule expert
184, supervised model 198, best RL adapter 215 (`c1_from_sft/iteration_002`: one-step forks, 17 optimizer steps).

### 2.2 HIF, unbalance and harmonic sources

| Piece | Exists (legacy environment) | Missing for the minimal environment |
|---|---|---|
| Generation | HIF and unbalance replayed from OpenDSS corpora, harmonic sources synthesized in process (six-pulse source, distortion 10 to 20% at its bus, orders 5 to 19); `measurement+hif` by overlaying a meter error on an HIF case | Every other pair with a physical disturbance. The compound generator has three atoms: meter, line, breaker |
| Auxiliary data | Under the suspicion and classifier profiles every case carries phase voltages, both-end phase currents and harmonic voltages at one sensor sigma (1e-4 pu in the stored suites) | The minimal kernel strips them. Format and metadata are not uniform across families (section 2.5) |
| Estimators | Pure numpy and independent of the system: two-terminal HIF estimate on a named line and phase (`two_terminal_hif_estimate`), the HIF's effect on every SCADA channel (`balanced_hif_prediction`), sequence components and unbalance source (`branch_current_analysis`), single-source harmonic scan over all buses (`harmonic_source_hse_single_source_scan`) | None is called by `psse_env/minimal`. The legacy tool payloads cannot be shown as they are: they carry thresholds and family names |
| Conditioning | HIF only: the fitted fault's effect is subtracted from the measurements before the estimate; then only a meter repair is allowed, on a rule-filtered list. Every other correction is refused under a waveform signature (`process_validity.py:388-404`) | Line or breaker corrections on a conditioned state exist nowhere. Unbalance and harmonic sources are only localized |
| Truth | `true_hif_errors` (line, phase, position, resistance), `true_unbalance_errors` (bus, phase shares), `true_harmonic_errors` (bus, distortion) | `scoring.py` reads meters, lines and breakers only; `truth.py` builds three kinds of correction |
| Legacy scoring | An explanation matches when the bus is equal (harmonic, unbalance) or the line and phase are equal and the position is within 0.15 (HIF); resistance is not checked; an unexplained hand-off on such a case is credited | A single terminal score over repairs and locations |
| Rule expert | Ladders for the three families; 159 of 160 on the IEEE 14 all-family suite, 119 of 124 on IEEE 118 | Its translation into minimal actions covers three correction tools |

### 2.3 IEEE 118

| Piece | Exists | Missing |
|---|---|---|
| Registry | 118 buses, 186 branches, 1,098 meters; the balanced families plus `harmonic`, `hif`, `measurement+hif`, `three_phase_unbalance` | `topology`: there is no node-breaker model, and no generator writes a line-status error |
| Three-phase model | OpenDSS exporter with a Newton fallback, corpus builder (`research/classifier_triage/ieee118_dataset.py`), 124-case nine-family suite | Corpora and model folders are outside the checkout; HIF windows hold one scan (a line fit reads eight) |
| Compound suites | Six classes without breakers: a 1,250-case training suite and two 625-case draws on this machine | Classes with a topology error; any physical disturbance |
| Minimal environment | Takes the case from the root; without breaker metadata it offers `correct_topology(line, status)` | Untested there. One version's tables exceed the prompt limit (section 2.4). No paged view. The cells unset the setting that makes the line fit fast |
| Rule expert | 456 of 625 on the six classes (legacy interface, 40 actions; 424 at 16) | No replay into the minimal environment |
| Truth-built sequences | The builder accepts a bus-branch case | No pass has run: the solvable set is unknown (a sample: section 2.4) |

### 2.4 Measurements made for this plan

Prompt size (Gemma 4 tokenizer) and numerical time, truth-built corrections run through `MinimalDiagnosisEnv`:

| | IEEE 14 (14 cases) | IEEE 118 (10 cases) |
|---|---|---|
| Rows: buses / lines / meters | 14 / 20 / 122 | 118 / 186 / 1,098 |
| Tokens of one version's tables | 442 / 1,077 / 2,408 | 3,780 / 9,966 / 23,509 |
| User turn, first state | 4,072 | 37,378 |
| User turn after the corrections, two versions shown | 8,659 (largest 10,842) | 75,091 (largest 75,223) |
| State estimate | 0.05 s | 0.74 s |
| Meter repair step | 0.08 s | 1.35 s |
| Line fit step | 0.49 s (largest 1.23) | 1.47 s (largest 2.71) with `PSSE_MULTI_SCAN_RCOND=sparse_symmetric`; **57 and 87 s** with the default |
| Breaker inspection | 1.74 s | none (no breaker model) |
| Tool time of an episode | 1.5 to 3.4 s | 2.1 to 5.2 s |

The cells allow 32,768 input tokens and a longer prompt ends the episode, so IEEE 118 does not run as it is. The two
line fits compared under both settings returned the same R and X to every printed digit.

Truth-built success path on 240 IEEE 118 training cases (40 per class), the builder unchanged, the fast line-fit
setting on:

| Class | Repaired | | Class | Repaired |
|---|---|---|---|---|
| control_meter | 40 of 40 | | meter_rx2 | 32 of 40 |
| control_rx | 37 of 40 | | rx2_adjacent | 36 of 40 |
| meter_on_rx | 38 of 40 | | rx2_distant | 38 of 40 |

221 of 240. The rule expert's 456 of 625 is another draw and another interface, so the two are not a paired
comparison; its 11 of 75 on `meter_on_rx` is the largest difference.

Where the true objects sit when a table is ordered by the row's largest absolute normalized value (the same 240
cases, first state; a read with the truth, not a proposed rule):

| | Median rank | Largest rank | Inside the first |
|---|---|---|---|
| True meters (152 ranked) | 2 | 48 | 16: 97.4%; 64: 100% |
| True lines (320) | 1 | 28 | 20: 98.4%; 24: 99.7%; 32: 100% |

Every true object is inside the first 24 lines and 128 meters in 237 of the 240 cases. A view around the bus of
the largest meter residual would not do the same: 78% of the true lines lie within three hops of it.

Auxiliary tables, measured on the stored all-family suites (160 cases on IEEE 14, 124 on IEEE 118):

| Table (tokens) | IEEE 14 | IEEE 118 |
|---|---|---|
| Phase voltages, magnitude and angle | 650 | 5,420 |
| The same with sequence magnitudes | 1,026 | 8,560 |
| Both-end phase currents with sequence magnitudes | 3,187 | 29,487 |
| Sequence magnitudes of the currents only | 1,152 | 10,599 |
| Harmonic magnitudes per bus, six orders and total | 745 | 6,172 |

How readable they are (truth-side read of the raw tables; a first read on 16 to 24 cases per family, since
repeated on 131, 162 and 120 IEEE 14 cases in the feasibility study, whose numbers section 3 uses):

- **HIF.** The true line is the one with the largest zero-sequence part of its two terminal currents' sum in 24
  of 24 cases on each system, and the largest phase deviation names the faulted phase in 24 of 24.
- **Unbalance.** The true bus has the largest negative-sequence voltage in 13 of 16 cases (IEEE 14) and 9 of 16
  (IEEE 118), and is first or second by the negative-sequence current leaving it in 16 of 16 on both. These
  corpora carry the network-wide background of trap 3 in section 2.5, so the read may change with a better
  generator model.
- **Harmonic source.** The source is the bus of largest distortion in 1 of 16 cases (IEEE 14) and 5 of 16
  (IEEE 118). Raw spectra do not locate it; the single-source scan does that in the legacy environment.
- **Levels.** Distortion at the worst bus is 13 to 45% on harmonic cases and 0.03 to 0.05% elsewhere.
  The largest negative-sequence voltage is 0.3 to 11% of the positive on HIF and unbalance cases and 0.01 to
  0.03% elsewhere.
- **Positive-sequence footprint.** All 48 HIF, unbalance and harmonic cases of the IEEE 14 suite and all 48 of the
  IEEE 118 suite fail at least one of the estimator's two tests at the first state (the suites admit detectable
  disturbances only). The median harmonic or unbalance case has 3 to 7 voltage meters with a normalized residual
  above 3, the median meter case none, the median line or breaker case 1 to 4.

### 2.5 Traps found

1. **The stored IEEE 118 phasors name the family by their format.** On HIF and unbalance cases bus 1's phase-a
   angle lies between +9.5 and +19.9 degrees, branches are named `Line.br_0001` and bus ids are integers; on every
   other family the angle lies between -14.3 and -10.6 degrees, branches are `Line.1-2` and ids are strings. A raw
   table would let a learner separate the families without any physics. IEEE 14 shows none of this.
2. **Family-only metadata.** `hif_runtime`, `hif_scan_window`, `nlm_diagnostic` (computed with the true fault),
   `noise_contract` and `measurement_convention` (HIF and unbalance cases), `slack_bus` (harmonic cases off
   IEEE 14), `sigma_complex_rms` (absent on harmonic cases), `parameter_scans` (parameter families only, in the
   all-family suites).
3. **Two simulators.** Balanced families get exactly balanced phasors rotated from their true state; HIF and
   unbalance cases get what OpenDSS produced. Any systematic difference between the two is a family label. The
   study of 2026-09-26 found two such features on IEEE 14: a negative-sequence background over the whole network
   in the unbalance corpus (its generators do not hold phase voltage) and the harmonic model's resonance at the
   bus-9 capacitor. A learner shown phasors and spectra will find features of this kind first. Measured since
   (feasibility study): the largest distortion is at bus 9 in 96 of 120 harmonic cases and at bus 3 in the other
   24, whatever the source; the reference bus is an ideal source, so it tops every unsigned unbalance column;
   and the rotated phasors are not those of the true state (trap 10).
4. **Small physical populations on IEEE 14.** 131 detectable HIF windows, all on lines 1 to 7, 113 of them in the
   100 to 200 ohm band; 162 unbalance rows on 9 buses. Suites of the present size would repeat windows many times
   and teach "an HIF is on lines 1 to 7".
5. **The line fit's default setting.** 57 to 87 s per call on IEEE 118; both minimal cells run
   `unset PSSE_MULTI_SCAN_RCOND`.
6. **Healthy IEEE 118 snapshots fail the estimator's tests 8.5% of the time**
   (`docs/ieee118_opendss_model_20260925.md`), almost all through the largest-residual test over 1,098 channels.
7. **Line-status flips are a known failure.** Without a breaker channel the rule expert committed a wrong outage
   on 32 of the 625 IEEE 118 cases and all 32 failed; the minimal environment offers the same call with no table
   behind it.
8. **The rule expert cannot act on the new pairs.** Its controller refuses line and breaker corrections under a
   waveform signature and hands `measurement+hif` cases off; its legacy audit credits that hand-off.
9. **Numerical tools carry constants.** The kernel already passes a normalized-residual level of 4.0 to the meter
   repair; the HIF prediction sets meters aside at the same level. They are inside the estimators, not in
   observations or preconditions, and are listed so that nobody is surprised.
10. **Phasors of balanced cases follow the SCADA noise.** The generator rotates them from a fit of the case's
    `clean_measurements`, which on the balanced families is the noisy vector. They are therefore the estimate of
    the readings, not the true state: readings and phasors disagree by the estimate's own chi-square (median
    96.4) where a three-phase solve gives 125.3. A classifier tells the two generation paths apart at AUC 0.93 on
    healthy IEEE 14 cases, and at 0.55 once no SCADA reading enters its features.

### 2.6 Where the request and the record differ

- The request attributes 215 of 247 to the stack with the state beam of two and `earlier_beam_rows`. The cell's
  README records 215 for `c1_from_sft/iteration_002`, without the beam. The beam arm (`c2_accuracy`) read 212
  after its first step, and `earlier_beam_rows` is drafted at `7b952b6`, off and not deployed. This plan takes
  `iteration_002` as "the fork RL adapter".
- The direction of 2026-11-15 ("no top-k cut, no ranking") and a paged table on IEEE 118 pull in opposite
  directions. Section 4.1 keeps every row reachable, but the first page is an ordered cut.
- The rule of 2026-09-25 (three-phase data only on an HIF suspicion, spectra only on a harmonic one) was a gate,
  and its reason was not to flood the operator with three-phase data. Under constraint 1 the model decides and
  the data exist on every case. With a look priced at one action, the policy the reward favours may be to look
  often; the rate of looks on cases without a physical disturbance is therefore a number to report.
- "Topology" on IEEE 118 can only mean line status. The IEEE 14 adapters learned the breaker form of the call.

## 3. Design for the fault families on IEEE 14 (contract `minimal_env_v2`)

`v2` is a superset. `v1` stays byte for byte what it is, so the live cell, the stored results and the existing
adapters are unaffected. The tool list is fixed by a run's configuration and is the same on every case.

This section was rewritten after the feasibility study (`docs/fault_families_feasibility_20261204.md`): 724
IEEE 14 cases of every family, 393 cases with a stale line beside an HIF and 240 healthy cases for the path
audit, all read with the truth and with the estimator unchanged. Every number below is from it. What differs
from the first version is marked **(changed)**.

### 3.1 Actions

Four new actions. Each changes the state, makes a version and can be undone.

| Action | Arguments | What the kernel does |
|---|---|---|
| `reduce_readings` **(changed: new)** | `source`: `phasors` or `spectra` | From then on the estimate, the meter repair and the line fit read the measurements minus what that source shows is not balanced fundamental. With `phasors`: phase-a minus positive-sequence voltage, and the negative- and zero-sequence power. With `spectra`: true-RMS minus fundamental voltage, and the harmonic power in the flows. No object is named |
| `locate_hif` | `line`, `phase` (a, b, c) | Two-terminal estimate on that line and phase; records the location; from then on the estimate also subtracts the fitted fault's effect, recomputed from the model as it stands |
| `locate_unbalance` | `bus` | Records the location. No numerical effect **(changed)** |
| `locate_harmonic_source` | `bus` | Records the location; adds the harmonic power the source injects at that bus (two channels) |

**Why the reduction of the readings is a step of its own (changed).** The first version put the phase-voltage
correction inside `locate_unbalance` and, as the legacy provider does, inside the HIF's effect. An HIF needs
it (77 of 131 cases pass with the fault's shunt alone, 122 with it), and by itself it clears an unbalance case
(138 of 162; 154 with the power part). Bundled, almost any HIF location therefore clears an unbalance case:
3,558 wrong locations in 139 of 162 cases, with fitted resistances of thousands of pu. The estimate would
appear to confirm a fault on a line where there is none. As a step of its own the reduction clears the
unbalance case, leaves an HIF case failing until the right line and phase are named (0, then 123 of 131), and
a named HIF on an unbalance case changes the estimate's verdict 3 times in 4,171. The harmonic side is the
same: the reduction clears 113 of 120 whichever bus is named afterwards, so the bus must not look like the
thing that cleared it.

**Why a location is a standing term.** The fault's effect depends on the line table. When the faulted line is
itself stale, one line fit leaves the pair unsolved in 37 of 131 cases (location first) or 22 (fit first); with
the effect recomputed after every fit, a second and third fit bring it to 121 or 122, the level of an HIF
alone. So the term follows the model, and a line may be fitted again.

**Refusals** stay form codes: wrong type or value, unknown object, the same location or reduction already
recorded, the numerical tool failing. For `locate_hif` the last is frequent and is geometry, not a level: on
58% of the wrong lines and phases tried the two-terminal estimate has no position inside the line or no
positive resistance. No action requires a view to have been looked at or any quantity to exceed any level.
`finish` keeps its two outcomes.

**Why three locations and not one with a `kind` argument.** The forks force every other tool at every state,
so three tools make the forks try each family at each state. That is the exploration the frozen student lacked
on IEEE 118 (it never asked for spectra: harmonic 0 of 16). The price is more branches per state (section 4.3).

### 3.2 Views

Two views join `estimate` and `breakers`. Both are complete tables of fixed transforms of the measurements: no
threshold, no flag, no candidate list, no row left out (on IEEE 118 paged as in section 4.1). Neither is shown
unless asked for; once asked for it stays in the prompt, since measurements do not change.

- `phasors`. Per bus: the three phase magnitudes, the zero-, positive- and negative-sequence magnitudes, and the
  negative- and zero-sequence active power the bus sends into its lines, signed **(changed)**. Per line: for
  each phase the magnitude of the sum of the two terminal currents, and the sequence magnitudes at each
  terminal. No angle is printed, and none of these quantities depends on the angle reference.
- `spectra`. Per bus: the magnitude at each order, the total, and the residual of the single-source fit with the
  source at that bus (the scan's output for every bus).

What each column allows, read with the truth:

| Object | Column | True object first |
|---|---|---|
| Faulted line | zero-sequence part of the two-terminal current sum | 131 of 131 |
| Faulted phase | per-phase two-terminal current sum | 131 of 131 |
| Unbalanced bus | negative-sequence voltage | 137 of 162 |
| | negative-sequence current leaving the bus, unsigned | 0 of 162: the reference bus is first in every case |
| | negative-sequence power sent into the lines, signed | 162 of 162; the next bus sends at most 1/12 of it |
| Harmonic source | total distortion | 23 of 120 (bus 9 in 96 cases, bus 3 in 24) |
| | single-source residual | 120 of 120; also with a stale line in the model (120 of 120) |

The signed power column is the change. The reference bus is an ideal source in the three-phase model and
supplies the unbalanced current, so an unsigned column would teach "the answer is the second row, never
bus 1". A source that holds its voltage balanced exchanges no negative-sequence power, so the signed column
has no such artifact. It is a fixed transform like the others, but it is a product of two measured quantities
that I chose after seeing the numbers; whether it belongs in a view is decision 2.

The single-source residual is this sharp because the generator and the scan share one harmonic network
(lines, transformers and shunts only, current injected at the source only). That is a property of the
simulation and has to be said wherever the harmonic rows are reported.

Size on IEEE 14 in the environment's number format: about 3,000 tokens for `phasors` (2,900 measured for the
first version, plus the new column) and 1,300 for `spectra`, so a prompt with both shown grows from about
8,700 to about 13,000 tokens. The forks give each view as a whole call, as they do the outcomes of `finish`.

### 3.3 What the estimate judges, and what only the terminal score judges

| Family | What clears it from the estimate | Cases that then pass both tests | Does the estimate judge the named object? | Scored at the end |
|---|---|---|---|---|
| HIF | `reduce_readings(phasors)` and `locate_hif` | 123 of 131 | Yes: 0 of 3,256 fitted wrong lines or phases pass, the right line with a wrong phase included | line and phase |
| Unbalance | `reduce_readings(phasors)` | 154 of 162 | No: nothing depends on the bus | bus |
| Harmonic source | `reduce_readings(spectra)`; the location adds two channels | 113, and 115 of 120 with the location | No: a fit at a wrong bus passes for 653 of 1,440 wrong buses | bus |

The cases that still fail sit at the two tests' own false-alarm rate (5 to 7%) and leave the suites at
admission (section 3.6). Neither reduction changes a balanced case: it moves a reading by 0.3 sigma at most
and never changes whether a meter, line or breaker case passes.

So an HIF behaves like a correction: the model can try, read the new estimate and undo. An unbalance or a
harmonic source is cleared by the reduction and named from the view, and the name is confirmed only by the
terminal score.

A balanced error beside a disturbance ("both" = the object repaired within the generator's tolerance and the
estimate passing at the end):

| Pair | Cases | Disturbance accounted for first | Balanced repair first |
|---|---|---|---|
| Meter beside an HIF | 131 | 123 | 117 |
| Meter beside an unbalanced load | 162 | 154 | 150 |
| Meter beside a harmonic source | 120 | 113 | 102 |
| Stale line that is the faulted line, one fit | 131 | 94 | 109 |
| The same after three fits | 131 | 121 | 122 |
| Stale line sharing a bus with the faulted line | 131 | 120 | 117 |
| Stale line elsewhere (64 of them visible at all) | 131 | 87 | 77 |

With the disturbance accounted for, the bad meter has the largest residual in 131, 158 and 119 cases (128,
134 and 90 as the readings are). With a harmonic source and a stale line, the scan still ranks the source
first, and the stale line is first by its multipliers in 87 of 120 cases once the readings are reduced (44 as
they are). Not measured: a breaker error beside a disturbance, and a line fit beside an unbalanced load or a
harmonic source, for which today's cases carry no scans.

New numerical work, all in the kernel and all prototyped outside it
(`research/fault_families_20261204/cond.py`):

1. The terms on a version: two reductions and the located fault, recomputed from the model as it stands. They
   are never an edit of the readings or of the line table, so the object-level audit of lines, meters and
   breakers is unchanged.
2. The meter repair on the reduced vector, writing back the physical reading: the repaired value plus the
   terms at that meter. The fault's effect at a meter reaches 10.6 sigma.
3. The line fit with the terms subtracted scan by scan, which needs each scan's own phasors and spectra.
4. No term on a channel declared exact. Without this guard the breaker cases diverged.

### 3.4 Scoring

One terminal score for every family, no intermediate term:

- A physical disturbance counts as handled when the final state's located set holds its object (line and phase,
  or bus; exact match) and the reduction of the readings that belongs to it is in effect on that state: `phasors`
  for a fault or an unbalanced load, `spectra` for a harmonic source. For a fault the two-terminal fit must also
  return a position within 0.15 of the true one, and a fault whose line the model has taken out of service has
  no fit and is not handled. **(changed in the build, 2026-12-04)** Before this change a case with one
  disturbance scored solved without the reduction and one action cheaper, which would have trained a policy to
  declare `resolved` on an estimate that still fails.
- A location with no true disturbance behind it is damage, at the weight of a damaged healthy object (0.25 each,
  0.5 in all).
- A reduction of the readings on a case without that disturbance changes no object and is not damage. It costs
  an action. **(changed: new)**
- A meter repaired beside a disturbance is compared with the reading before the error, at the tolerance the
  generator already declares for `measurement+hif` (3·sqrt(2) sigma), not with a fault-free reference.
  **(changed)**
- `solved` is every true error repaired or located and nothing damaged. The reward formula does not change.
  Whether the estimate passes at the end is recorded, as today, and not scored.
- The fault's position and resistance come from the kernel's fit, not from the model. The position is scored at
  the legacy audit's tolerance of 0.15, so that the two read-outs agree on a fault on a stale line; the
  resistance is reported and not scored. **(changed in the build)**
- A case with no error is repaired by `finish` alone; anything else is damage or cost.

### 3.5 Truth-built sequences, demonstrations, rule expert

- `truth.py` gains the three locations with the true object and the two reductions. The order search it already
  has (up to six orders, the first that ends repaired) decides the order. The study says what to expect: the
  reduction before a meter repair, and a second fit on a stale line that is also the faulted one. Which order
  works, per class, is a result to report.
- **Two things in a demonstration are decided by the truth and by nothing the student sees.** When to look: a
  view once, before the first reduction or location that reads that data (as built; the first version said
  before the first location), and never on a case without a disturbance. When to
  reduce: on a case with a disturbance, because otherwise the demonstration would declare `resolved` on an
  estimate that still fails, against everything `v1` taught; and never elsewhere. In the admitted suites the
  estimate carries a footprint the student can read, but a supervised student may still look or reduce too
  rarely. Teaching both is left to the forks, which force each view and each reduction at every state. A uniform
  opening look or reduction would be a hand rule taught through demonstrations, and I do not propose it.
- The rule expert runs under its own profile on the same roots and its episodes are translated mechanically:
  accepted explanations become locations. They are replayed in the minimal environment and scored by the same
  function. Its legacy-audit count is reported beside it, since hand-offs it was credited for earn nothing here,
  and on the new pairs it fails by construction (trap 8).

### 3.6 Suites and identifiability

1. **Uniform cases.** Every case carries eight scans, and every scan its own phase voltages, both-end currents
   and spectra, at one sigma, in one format and one angle reference, with no family-only field
   (`noise_contract` among them). On IEEE 14 also the substation telemetry.
2. **Phasors from the true state.** The phasors of a balanced case are rotated from its noise-free state, not
   from a fit of its noisy readings (trap 10). The path audit (`research/fault_families_20261204/leak_audit.py`)
   is the gate: on healthy cases a classifier must not tell a three-phase solve from a rotated state, with SCADA
   readings among its features and without. Today it does, at AUC 0.93.
   **(changed in the build: F2 has one generation path and no rotated state, so there is nothing left for a
   path audit to compare; the gate is the leak audit of section 9.2.)**
3. **References and admission.** Each case carries the noise-free readings with the disturbance present and the
   reading before any meter error. A case whose estimate still fails after the true diagnosis is not admitted
   (5 to 7% per family in the study), as the balanced families already do; the count is reported per class.
   **(changed in the build: "fails" is read at the generator's level, and a case the true diagnosis cannot
   repair stays in the suite; section 9.1.)**
   Each atom alone is admitted at an effect ratio of at least 1.5, as today. Disturbances that are silent in
   SCADA are outside the main suites.
4. **Classes, in two stages.**
   *Stage 1, no new simulation* (present corpora, overlays and model edits): each disturbance alone;
   `meter+hif`, `meter+unbalance`, `meter+harmonic`; `rx+hif` on the faulted line, on a line sharing a bus and
   on a line elsewhere; the classes `v1` has; a no-error class.
   *Stage 2, new simulation:* `rx+unbalance` and `rx+harmonic` (scan windows for both); `cb+hif`,
   `cb+unbalance`, `cb+harmonic` (substation telemetry derived from the three-phase solve); two disturbances in
   one case.
   Pairs on the same object are classes of their own and are reported even if they turn out unsolvable.
5. **Populations.** Today: 131 HIF windows on lines 1 to 7, unbalanced loads at 9 buses, harmonic sources at 10.
   Stage 1 can be built and verified on them. A training suite needs more windows over every line and bus the
   admission allows (OpenDSS runs on this machine, `opendssdirect` 0.9.4), after a review of the generator model
   of the three-phase network (trap 3). The number of distinct windows per class is reported with every suite.
   **(changed in the build: a corpus holds labels, not solved windows, and each label is solved on the case's
   own true network: 1,200 faults and 1,500 unbalanced loads for training, 400 and 500 for each of
   development and test. The review of the generator model ends in a decision; section 9.2.)**
6. **Verification.** The truth pass in the `v2` environment gives the solvable share per class, which is the
   denominator of every later table. Two more reads on the suite itself: the rank of the true object in each
   view, and how often a wrong location also clears the estimate.
7. **Splits.** Training, development and a test suite that is read once. Physical windows are split by window,
   so that none appears on both sides.

## 4. Design for IEEE 118

*Deferred until the fault families run on IEEE 14 (direction of 2026-12-04). The section is as first written,
but for the branch count that closes 4.3.*

### 4.1 A prompt of the same size at any system size

- **Pages.** At most 16 buses, 24 lines and 128 meters per table, which is not less than IEEE 14's 14, 20 and 122,
  so IEEE 14 prompts stay byte for byte as they are and the existing adapters remain valid there.
- **Order.** Every table by the row's largest absolute normalized entry: a meter's residual, a line's multipliers
  and flow residuals, a bus's three meter residuals. These are columns the tables already have, and the legend
  states the order. Inside a page rows print in case order, as today, under one line that says how many rows of
  how many are shown; a whole table gets no such line.
- **Navigation.** `inspect` takes a table and a page number, or a bus and one or two hops, which returns the
  rows of all three tables for that neighbourhood. Nothing is withheld; no value decides what may be shown.
- **Size.** About 4,600 tokens per version on IEEE 118 against 3,900 on IEEE 14 (from the measured row sizes).
- **Support.** Section 2.4: the first page holds every true object in 237 of 240 cases at the first state. The
  build reports the same read along whole truth-built sequences.
- **The same paging applies to `phasors`, `spectra` and, on a future system with one, the breaker table.**

Alternative kept as a reference arm only: whole tables of the current version. 37,000 tokens a step, one worker a
card, about four times the cost, and no adapter has seen a table of 1,098 rows.

### 4.2 Topology without a breaker model

`correct_topology(line, status)` is the bus-branch form of the same tool; a correction followed by `undo` is the
trial that `flip` gives for breakers. No IEEE 118 suite holds a status error. Proposal: add a line-status family to
the bus-branch generator (single errors and pairs with a meter or a line, admitted at the effect floor, never
islanding) after the scale study on the six existing classes. Zero-shot on that family from adapters that learned
the breaker form is not a like-for-like transfer and will be reported as such. A node-breaker model of IEEE 118 is
not proposed.

### 4.3 Throughput

Recorded on IEEE 14 (first fork rollout of `c2_accuracy`): 32 cases, 163 states, 1,023 branches, 21.1 s a branch,
675 s a case. Every branch replays its prefix through the environment, so its tools run again.

On IEEE 118 with paged prompts the model's time per branch is unchanged. A correction costs 1.4 to 1.5 s against
0.06 to 0.5 s. A branch that replays three corrections and runs three more spends about 9 s in tools, so a branch
takes 25 to 30 s and a case 800 to 960 s (my arithmetic). Under the default line-fit setting the same branch takes
minutes while the card idles, which the cluster's low-utilization rule punishes.

1. **`PSSE_MULTI_SCAN_RCOND=sparse_symmetric` in every IEEE 118 run.** The switch exists, defers to the dense
   computation near the guard's floor, was checked on 169 gain matrices (`docs/compound_errors_ieee118_20261028.md`)
   and returned identical fits on the two cases compared here.
2. **A result cache in the kernel**, keyed by the state's digest and the call. A replayed prefix then costs
   nothing, also across the eight samples of a case. The replays are already checked by digest, so this changes no
   result; a rollout with and without it must give identical records.
3. **A scalar bound per state.** Today `skip_unbeatable_cases` skips a whole case. Per state: a branch forked
   after `i` actions can return at most `max_episode_reward` for `i + 2` actions (`i + 1` for a forced `finish`);
   when that does not exceed what going on can still reach by `min_gain`, it cannot become a row. With deterrence
   on, it is still skipped only if the policy's own probability of the forced tool is below `deterrence_min_prob`.
   This reads returns, weights and the policy's probabilities, nothing else. It saves little on failed episodes,
   whose return is far below any ceiling; its use is on solved ones, half of each iteration's cases.
4. **Shared prompt across the forced calls of one state**: an engineering option to measure before building.

The `v2` tool set raises the branches per state from 6.3 to about 12 (three locations, two reductions of the
readings, two views; my arithmetic), so fork time per case about doubles on either system. The result cache of
item 2 therefore pays on IEEE 14 as well.

## 5. Experiments

Every count is against the cases a truth-built sequence repairs, with the full suite's count beside it.
Comparisons are paired on the same roots. The order follows the direction of 2026-12-04: the IEEE 14 rows first.

| Arm | Contract | Trained on | Evaluated on | Question |
|---|---|---|---|---|
| Truth-built sequences | v2 | | new IEEE 14 suite | solvable set per class |
| Rule expert, translated | v2 | | the same | baseline on the same roots and score |
| Supervised, all families | v2 | new IEEE 14 suite | new IEEE 14 suite; the old 300 | families |
| Fork RL, all families | v2 | the same | the same | families |
| *After the IEEE 14 families:* | | | | |
| Truth-built sequences, rule expert | v1, paged | | IEEE 118, six classes | solvable set, baseline |
| Supervised IEEE 14 adapter (198) | v1, paged | IEEE 14 | IEEE 118, six classes | zero-shot |
| Fork RL IEEE 14 adapter (215) | v1, paged | IEEE 14 | the same | zero-shot |
| The same adapter, whole tables | v1 | | a subset | what paging changes |
| Supervised on IEEE 118 | v1, paged | 1,250 IEEE 118 cases | IEEE 118 and IEEE 14 | adaptation, and its cost on IEEE 14 |
| Fork RL on IEEE 118 | v1, paged | the same | the same | adaptation |
| All-family adapter, zero-shot | v2, paged | | new IEEE 118 suite | families and scale |
| Supervised and fork RL on IEEE 118 | v2, paged | new IEEE 118 suite | the same | adaptation |

The old 300 development cases have 21 stored evaluations, so the paper's final rows come from test suites read
once. The two 625-case IEEE 118 draws serve as development and test for the scale study.

## 6. Phases, gates and cost

| Phase | Where | Content | Gate before the next |
|---|---|---|---|
| F0, done | this machine | Feasibility study on IEEE 14: what clears each family, what the estimate judges, the views, the pairs, the path audit | |
| F1, built (section 9.1; the expert translation is not) | this machine | `v2`: terms on a version, the four actions, the two views, scoring, truth builder, expert translation. Generator: uniform cases, phasors from the true state, references, admission, the stage-1 classes | `v1` prompts and results identical byte for byte; path audit passes; solvable share per class; rank of the true object in each view; prompt size |
| F2, built (section 9.2) | this machine | New corpora (scan windows for unbalance and harmonic cases, more HIF windows), the stage-2 classes, training, development and test suites | The same gates on the larger suites; in the build the path audit became the leak audit, and two decisions are open (section 9.2) |
| F3 | cluster | Supervised and fork RL on IEEE 14, all families | On the old cases, paired, not worse than the adapter at 215 |
| S0 | this machine | Paged observation and `inspect` arguments; line-fit setting and result cache; truth pass and expert replay on IEEE 118 | IEEE 14 prompts identical byte for byte; IEEE 118 prompts under 16,000 tokens; solvable set per class |
| S1 | cluster | Zero-shot rows on IEEE 118, with truth and expert | A read that decides where adaptation starts |
| S2 | cluster | Supervised and fork RL adaptation on IEEE 118 | |
| S3 | both | IEEE 118 corpora with eight scans, suites, zero-shot and adaptation under `v2`; the line-status family | |
| T | cluster | Test suites, once | |

F1 and F2 need no cluster. Every cluster phase waits for an explicit word.

Card time, from the recorded rates (my arithmetic): evaluation 1.6 card-hours per 300 cases; the supervised pass
50 for 14,823 rows; a fork RL arm of nine iterations 72 under `v1`, and about twice that under `v2`, whose states
have about twice the branches.

| Item | Card-hours |
|---|---|
| F3: supervised (45 to 90) and one fork RL arm (135 to 155), all families on IEEE 14 | 180 to 245 |
| S1: three zero-shot rows on 625 cases, one whole-table reference | about 25 |
| S2: supervised (about 15) and one fork RL arm (about 95) on IEEE 118 | about 110 |
| S3: zero-shot and one adaptation arm on IEEE 118, all families | 110 to 140 |
| T | about 30 |

About 460 to 550 card-hours for one arm of each kind, of which 180 to 245 for the IEEE 14 families; repeats and
seeds come on top.

## 7. Decisions that need a word

After the direction of 2026-12-04: decision 8 is settled (IEEE 14 and the new error types first), and
decisions 6 and 7 belong to IEEE 118 and wait. The others are restated on the measurements; each gives what I
recommend and the alternative.

1. **Physical disturbances as actions (changed).** Three reversible locations, and the reduction of the readings
   as an action of its own with two sources; `finish` unchanged. Alternative A: the reduction inside the
   locations, as first proposed and as the legacy provider does for an HIF; measured, a false HIF location then
   clears 139 of 162 unbalance cases. Alternative B: a diagnosis inside `finish`, which gives no conditioning
   and cannot be forked as whole calls.
2. **Views (changed).** `phasors` and `spectra` as complete tables of fixed transforms, with the signed
   sequence-power column and the single-source residual. Alternative: unsigned columns only, in which the
   unbalanced bus is first in 137 of 162 cases by voltage and in none by current; or raw phasors and spectra,
   which leave the sum of two phasors to the model and a harmonic source that cannot be read.
3. **Looking and reducing.** No gate; each costs one action; demonstrations show a look and a reduction only on
   cases with a disturbance, which is the truth deciding; forks enumerate both. Alternatives: a higher price,
   or a uniform opening look and reduction in the demonstrations (a hand rule).
4. **Scoring.** Exact line and phase, exact bus; a false location is damage; a reduction is not scored; a meter
   beside a disturbance is compared with the reading before the error; position and resistance reported, not
   scored; the rule expert translated under the same score, with its legacy count beside it.
5. **Suites (changed).** Stage 1 from the present corpora, stage 2 after new simulations; uniform cases with
   auxiliary data on every scan; phasors of balanced cases from the true state; admission by the true diagnosis;
   the path audit as a gate. To settle: whether training may start on the present populations (131 fault windows
   on 7 lines, unbalance at 9 buses, sources at 10) or waits for the new corpora. I recommend it waits: a suite
   of the present populations teaches where the disturbances are.
6. **Paging.** With IEEE 118.
7. **Line status on IEEE 118.** With IEEE 118.
8. **Order of work.** Settled: fault families on IEEE 14 first.
9. **Throughput defaults.** The result cache now also for IEEE 14, since `v2` about doubles the branches per
   state; the per-state bound. The sparse line-fit setting concerns IEEE 118.
10. **Cluster.** Nothing is needed for F1 and F2. F3 needs a new directory, and, if it is to start from a `v1`
    adapter and not from the base model, a read-only copy of that adapter's folder; one of the two candidates
    lies inside the protected directory, so that copy needs its own word.

## 8. What RL is expected to learn, and the risks

- **When to look and when to reduce.** Demonstrations show both only where the truth says a disturbance is;
  supervised training cannot teach the decision, the forks can.
- **Which family.** The first estimate does not say. After `reduce_readings(phasors)` an unbalance case passes and
  an HIF case does not; after `reduce_readings(spectra)` a harmonic case passes and nothing else changes.
- **Which object, when the estimate does not judge it.** The unbalanced bus and the harmonic source are read from
  a table and confirmed only by the terminal score.
- **Restraint.** On an unbalance case a named HIF changes nothing in the estimate, so nothing but the terminal
  score discourages it.
- **Order in a pair.** The disturbance first for a meter; the fit first, and a second fit, on a stale line that is
  also the faulted one.
- **When to stop on a healthy case that fails the tests.** 8.5% of healthy IEEE 118 snapshots do.
- Risk: single disturbances may be too easy to carry a claim. Each is one column of one view (131 of 131, 162
  of 162, 120 of 120 with the truth). If the supervised student already solves those classes, the fork arm can
  only gain on when to look, on the pairs and on restraint. That is a result either way, but "RL beats
  supervised on the new families" should not be promised. **(F2: still so. Every admitted case with one
  disturbance alone is repaired by the true diagnosis and has its object first in its column; section 9.2.)**
- Risk: the harmonic rows are as sharp as they are because one network model generates the spectra and fits
  them. The paper has to say so. **(F2: the fit goes through the operator's model, so beside a model error it
  is less sharp until the model is corrected; section 9.2, finding 2.)**
- Risk: the breaker pairs are unmeasured, and substation telemetry derived from a three-phase solve is new work.
  **(measured in section 9.2: beside a disturbance a hanging line end is admitted in 285 of 286 cases, a bus
  split in 76 of 146.)**
- Risk: the populations are small (section 3.6, item 5); new corpora may change the admitted share and the
  reads of section 3.2. **(they did: section 9.2, the views table and findings 1 and 2.)**
- Risk: after the generator repair the path audit may still fail for a reason not yet seen; then every case
  must come from one three-phase solve. **(F2 took another way out: one base, and a disturbance as the
  difference of two solves laid over it; section 9.2.)**
- Risk: zero-shot on IEEE 118 may be low for reasons of format (a page header and non-contiguous bus numbers the
  adapters never saw). The whole-table arm and the first adaptation steps tell format from substance.

## 9. Build record

### 9.1 F1: `minimal_env_v2` and the stage-1 suite (2026-12-04)

Built on this machine. No cluster action; the live worktree and the live cluster directory were not touched.

| Part | Where |
|---|---|
| Contract switch (`minimal_env_v1` stays the default), ten tools, the views `phasors` and `spectra`, the terms on a version | `psse_env/minimal/{actions,env,kernel,disturbances,versions,observation,rows}.py` |
| Terminal score and truth-built sequences for the three disturbances | `psse_env/minimal/{scoring,truth}.py` |
| Forks: both reductions and a look at each auxiliary view as given calls | `psse_env/minimal/forks.py` |
| One case form from three generation paths (node/breaker solve, three-phase solve, harmonic synthesis) | `psse_env/providers/disturbance_cases.py` |
| Suite builder with admission, the gate report, the token count | `research/fault_families_20261204/{build_suite_v2,gates_v2,count_tokens_v2}.py` |
| Harmonic routines find a bus's row in the bus table, not from its number | `Harmonics/{hse_utils,ieee14_verification}.py`, `Transmission/generate_hse_traces.py`, `mcp_server/matpower_server.py` |
| Tests | `psse_env/minimal/test_minimal_env_v2.py` (34), `psse_env/providers/test_disturbance_cases.py` (15), `tests/test_harmonic_bus_numbering.py` (6) |

**Three suggestions that came with the approval.**

1. *Score a disturbance only with its reduction in effect, and score the fault's position.* Sound, and adopted
   (section 3.4). As first written, a case with one disturbance scored solved without the reduction, one action
   cheaper, on an estimate that still fails. The flag form is built: the location on the final state, the
   reduction that belongs to it in effect there, and for a fault a fit within 0.15 of the true position. The
   form offered as equivalent, comparing the final reduced readings with a clean positive-sequence reference,
   is not built: it would make the named bus irrelevant for an unbalanced load and a harmonic source (the
   reduction alone would satisfy it), and a clean reference belongs to another operating state.
2. *Bus rows in the harmonic routines.* Sound, and done, in six places and not two. The premise was narrower
   than stated: on IEEE 14 as numbered nothing mis-indexed. It matters from stage 2 on, because the true
   network of a breaker case is a contracted case whose buses are renumbered.
3. *Fork pruning and visibility.* Sound, and done. With `ignore_noop_inspect` (off by default, as before) a
   given look at a view the prompt already shows and a given reduction the current version already records are
   left out of a state's plan; both are read from the observation, nothing from the estimate or the truth.
   Every version in the prompt carries one line, `Disturbance model:`, with its reductions and locations, and a
   recorded fault's fitted position and resistance or `no fit`.

**Gates.** Suite `output/fault_families_v2_stage1_20261204` (seed 20261204; not tracked), report
`gates_report.md` in it.

- *`v1` identity.* 28 stored `v1` cases, the export of `34abceb` against the working tree, once under hash
  seed 0 and once under hash seed 1: prompts (system, tools, user) at every state, a scripted episode and an episode of
  refused calls (the new tools' names among them) with scores and rewards, truth-built sequences,
  demonstration rows, the recovery, refusal and breakers-last paths, and forks with and without the no-op
  setting. Identical in every digest. 13 module files on that path differ from the base.
- *Tests.* 125 pass (the three new files with the existing `test_minimal_env.py` and `test_forks.py`).
- *Admission and solvable share.* 1,120 cases drawn, 12 not admitted, 1,108 admitted, 1,079 of them repaired
  by the true diagnosis. Every admitted case with a physical disturbance is repaired (811 of 811; the
  mechanics-only classes left out). Of the 29 not repaired, 27 keep a line the fit does not recover (16 in
  `v1` classes, 11 with a stale line beside a fault) and 2 a fault on a stale line whose fitted position is
  off; they stay as failures of every arm.

  | Class | Drawn | Not admitted | Admitted | Repaired by the true diagnosis | Of these, final estimate fails the environment's test |
  |---|---|---|---|---|---|
  | `hif` | 128 | 0 | 128 | 128 | 7 |
  | `unbalance` | 160 | 0 | 160 | 160 | 9 |
  | `harmonic` | 120 | 0 | 120 | 120 | 8 |
  | `meter_hif` | 129 | 4 | 125 | 125 | 4 |
  | `meter_unbalance` | 162 | 3 | 159 | 159 | 5 |
  | `meter_harmonic` | 120 | 1 | 119 | 119 | 3 |
  | `rx_hif_same_line`, mechanics only | 30 | 3 | 27 | 25 | 5 |
  | `rx_hif_shared_bus`, mechanics only | 30 | 0 | 30 | 28 | 0 |
  | `rx_hif_distant`, mechanics only | 29 | 1 | 28 | 19 | 2 |
  | `no_error` | 100 | 0 | 100 | 100 | 4 |
  | the 14 classes of `v1`, 8 each | 112 | 0 | 112 | 96 | 4 |

  Refused at the draw, before any count above: 12 single disturbances that do not alarm (6 harmonic, 3 fault,
  2 unbalance, 1 fault beside a stale line) and 7 that are silent beside the meter error. The true path takes
  5 actions for a single disturbance, 6 beside a meter error, 2 for `no_error` (medians).
- *The true object in each view.* Faulted line first by `s0` in 338 of 338 cases (0.1008 against 0.0003183 for
  the best other line), the phase first in 338 of 338. Unbalanced bus first by signed `p2` in 319 of 319
  (0.0005946 against 1.803e-05); by `v2` in 271 of 319. Harmonic source first by `fit` in 239 of 239 (145
  against 7.2e+05); by `total` in 35 of 239.
- *Does the estimate judge the location* (single-disturbance cases; every other line and phase, or bus, named
  instead). Fault: 16 of 1,111 wrong locations also clear the estimate (1.4%, in 2 of 128 cases). Unbalanced
  load: 1,963 of 2,080 (94.4%). Harmonic source: 1,456 of 1,560 (93.3%). As section 3.3 says: for these two
  only the view and the terminal score tell the bus.
- *Prompt size.* Tokens of the whole rendered prompt, median and largest of 216 sampled prompts: 6,236 and
  6,336 at the first state; 11,443 and 11,585 with both views; 15,834 and 16,189 at the end of a true
  diagnosis with both views. Section 3.2 expected about 13,000.
- *Path audit.* 200 healthy cases per path at the same load levels, one format. A gradient-boosted classifier
  (area under the curve, 0.5 = cannot tell) tells no pair of paths apart on the 122 readings (0.477 to 0.498)
  or on readings minus phasors (0.471 to 0.502), and not harmonic synthesis from the node/breaker path on
  anything (0.504 with everything together). The two pairs with the three-phase path sit a little above the
  level of meaningless labels on the summary features (0.590 +- 0.062 and 0.549 +- 0.037, against 0.510 +-
  0.026 and 0.523 +- 0.018) and with everything together (0.545 and 0.536 against 0.513 and 0.498). One
  feature carries it: the positive-sequence voltage of bus 1 in the phasors (0.331 as a single feature).
  **This gate is not clean yet;** the cause and the repair are in item 2 below.
- *One form.* One set of fields and formats over the 1,108 admitted cases; load levels alike in every class.

**What differs from the plan as written, and what was found.**

1. *Admission.* The environment tests the chi-square at 0.05 (118.8 at 95 degrees of freedom); the generator
   admits at 0.01 (130.0). So 4 to 5% of repaired or healthy cases end on an estimate that fails the
   environment's test, in every class, the classes of `v1` included (51 of the 1,079 here), and the "5 to 7%
   per family" of section 3.3 was mostly this gap. As built: a case is not admitted when the true diagnosis
   repairs every error and the final estimate still alarms at the generator's level (12 of 1,120). A case the
   true diagnosis cannot repair is kept and marked, as `v1` suites do, so that results are read against the
   solvable set with the full count beside it.
2. *Two tells between the paths, both in the generator, neither in the estimator.* (a) The node/breaker path
   solves the network with breaker impedances and the other two did not; healthy cases were separable until
   every path's readings carried that effect. (b) The three-phase model's source has a finite short-circuit
   level and leaves bus 1 about 1e-5 pu under the dispatch's 1.06, which a balanced solve holds exactly. The
   repair is to regulate the source inside the three-phase solve and to replay every window through it,
   which is how F2 generates (measured in a prototype: with the source regulated a healthy three-phase state
   agrees with the dispatch to 5e-8 pu in voltage and 1.3e-6 in power).
3. *A stale line beside a fault* is an edit of the line table in stage 1, enough to verify the terms and the
   order of actions, not a case to train on. Stage 2 replaces it with a true changed impedance in the
   three-phase solve.
4. *`v1` prints one cell by set order.* After a bus split at bus 2, `_breaker_effect` in
   `psse_env/providers/matpower.py` breaks a tie by the order of a set, so one cell of the breakers table
   depends on the interpreter's hash seed. It was there before this work and is not changed: the repair is one
   line, and it changes `v1` text. The identity gate compares under one fixed seed at a time.
5. *Populations.* Faults on the 13.8 kV lines at 100 to 1,000 ohm do not alarm (0 of 45 windows drawn), so
   fault windows stay on the seven 69 kV lines; a lower resistance range there is a choice still open.
6. *Demonstrations* look at a view before the first reduction or location that reads it (section 3.5).

Open, for F2: phasors and spectra after a bus split (which section a bus's row stands for); the review of the
three-phase generator model (the unbalance windows carry a negative-sequence background); `no_error` drawn
through all three paths, not only the node/breaker path.

### 9.2 F2: one generator for every class, the three suites and their gates (2026-12-05)

Built on this machine. No cluster action; the live worktree and the live cluster directory were not touched.
Code at `62a853f`. Suites `output/fault_families_v2_20261205/{train,dev,test}` (not tracked), each with its
`gates_report.md` and `gates_summary.json`. No policy has been run on any of them; the test suite's own gates
were read, as they must be before it is fixed.

| Part | Where |
|---|---|
| Readings of a true network, and a change laid over substation telemetry | `psse_env/providers/true_network.py` |
| Three-phase solve of a true network (stale lines, one breaker error, a fault, unequal phase shares), its source regulated to the dispatch | `psse_env/providers/three_phase_cases.py` |
| The 32 classes from one generator; fault and load labels from corpus files | `psse_env/providers/disturbance_cases.py` |
| The compound generator's hook for a disturbance, and its three alarm tests | `psse_env/providers/scenario_generator.py` |
| A load or a source named after a bus split | `psse_env/minimal/scoring.py` |
| Label corpora, suite builder, gate report, token count | `research/fault_families_20261204/{make_label_corpora,build_suite_v2,gates_v2,count_tokens_v2}.py` |
| The return path of negative-sequence current in the three-phase model, measured | `research/fault_families_20261204/generator_model_check.py`, `results/generator_model_check.txt` |
| Tests | `psse_env/providers/test_disturbance_cases.py` (30), `psse_env/minimal/test_minimal_env_v2.py` (35) |

**How a case is made (changed from F1).** F1 made a case by one of three paths, and its path audit was not
clean. F2 has one path.

- *One base.* The true network of the case (stale lines at their true values, breakers at their true statuses)
  is dispatched by an optimal power flow and solved on the node/breaker model, as the `v1` suites do. Its
  phasors are those of the same dispatch, exactly balanced, and it has no distortion.
- *A disturbance is a difference.* A fault or an unbalanced load is solved on that network and dispatch in the
  three-phase model, once with it and once without. The solve without a fault keeps the line cut at the fault's
  place, so the difference is the fault's current alone. A harmonic source is synthesised with the source and
  with zero distortion. The difference is laid over the base's substation telemetry, phasors and spectra. A
  change that no meter of the substation model could read raises an error and is never dropped silently (none
  occurred in the builds).
- *One generator.* Every class is drawn by the compound generator: sensor noise, the operator's vector, eight
  scans, meter errors, the corrected model and the admission are its own for every class. With no disturbance
  asked for it is the `v1` generator unchanged.
- *One form.* Every case carries phase voltages, both-end phase currents and harmonic voltages for its snapshot
  and for each of its eight scans, at one sigma (1e-4 per unit), in one format and one angle reference, with the
  substation telemetry and the scans every `v1` case has.

Of what section 9.1 left open: the two tells between the paths (its item 2) are gone with the paths;
`no_error` is drawn like every other class; the negative-sequence background of the old unbalance windows is
gone (a case without a three-phase disturbance has exactly balanced phasors under its sensor noise), and the
review of the three-phase model is finding 5 below; after a bus split a planning bus's row is that of the
section its voltage meter sits on, which leaves finding 4.

**Admission.** The generator admits a case with a disturbance on three alarm tests at its own level
(chi-square at 0.01, or a normalized residual of 4): the reported model with the readings as observed must
alarm; the corrected model must still alarm with the disturbance in the readings; and it must be clean with the
disturbance's footprint taken out. The second test keeps out a disturbance that is silent beside the other
error, which the other correction alone would "repair". The builder then runs the true diagnosis in the
environment. A case whose every error is repaired by the terminal score while the estimate still alarms at the
generator's level is not admitted, since nothing in it says when the work is done; a case the true diagnosis
cannot repair stays in the suite as a failure of every arm (section 9.1, item 1).

**Classes.** 32: the 14 of `v1`; `hif`, `unbalance`, `harmonic`; `meter_hif`, `meter_unbalance`,
`meter_harmonic`; `rx_hif_same_line`, `rx_hif_shared_bus`, `rx_hif_distant`, `rx_unbalance`, `rx_harmonic`;
`cb_hif`, `cb_unbalance`, `cb_harmonic`; `hif_unbalance`, `hif_harmonic`, `unbalance_harmonic`; `no_error`. The
stale line beside a fault is now a true changed impedance in the three-phase solve (section 9.1, item 3).

**Splits.** A fault's line, phase, position and resistance and an unbalanced load's bus and phase shares are
labels read from corpus files; each label is solved on the case's own network, so a corpus holds no solved
window. Each split has its own seed and its own corpora. Faults sit on the seven 69 kV lines at 100 to 1,000
ohm, unbalanced loads at the 11 load buses, harmonic sources at 10 buses with 10 to 20% distortion (drawn by
the generator). The sizes (96, 24 and 24 cases asked per class) are parameters of the builder. A build of 3,072
cases takes 37 minutes on 16 workers, and the dev build gave the same counts twice, shard by shard.

| | train | dev | test |
|---|---|---|---|
| Seed | 20261205 | 20261206 | 20261207 |
| Fault labels, load labels in the corpus | 1,200, 1,500 | 400, 500 | 400, 500 |
| Refused at the draw | 2,154 | 551 | 546 |
| Drawn | 3,072 | 768 | 768 |
| Not admitted | 69 | 14 | 18 |
| Admitted | 3,003 | 754 | 750 |
| Repaired by the true diagnosis (solvable) | 2,769 (92.2%) | 703 (93.2%) | 701 (93.5%) |

Refused at the draw, in train by reason: the corrected model does not alarm with the disturbance 714; the
corrected model is not clean (without the disturbance's footprint, where there is one) 570; no unused label
fits the place asked for 400; the reported model does not alarm 341; the dispatch does not converge 97; the
three-phase solve does not converge 14; a breaker error would island equipment 14; a healthy case alarms 4.

**Gates.**

- *`v1` identity.* At `62a853f`: 28 stored `v1` cases under hash seeds 0 and 1, identical in every digest
  (prompts at every state, scripted and refused episodes with scores and rewards, truth-built sequences,
  demonstration rows, the recovery, refusal and breakers-last paths, forks); 14 module files on that path differ
  from the base. The generator: 28 `v1` roots, two per class, drawn by this tree and by the base are identical
  byte for byte.
- *Tests.* 148 pass: 35 and 30 in the two files above, 13 in `tests/test_harmonic_bus_numbering.py` and
  `tests/test_hif_operating_point_regulation.py`, 70 in `test_minimal_env.py` and `test_forks.py`.
- *Admission and solvable share, by kind of class* (admitted of drawn; solvable of admitted).

  | Kind of class | Classes | train | dev | test |
  |---|---|---|---|---|
  | Errors of `v1` only | 14 | 1,341 of 1,344; 1,161 (86.6%) | 336 of 336; 295 (87.8%) | 332 of 336; 299 (90.1%) |
  | One disturbance alone | 3 | 288 of 288; 288 | 72 of 72; 72 | 71 of 72; 71 |
  | A disturbance beside a meter error | 3 | 288 of 288; 288 | 72 of 72; 72 | 72 of 72; 72 |
  | A disturbance beside a stale line | 5 | 463 of 480; 413 (89.2%) | 118 of 120; 108 (91.5%) | 118 of 120; 104 (88.1%) |
  | A disturbance beside a breaker error | 3 | 240 of 288; 236 (98.3%) | 60 of 72; 60 | 61 of 72; 59 (96.7%) |
  | Two disturbances | 3 | 287 of 288; 287 | 72 of 72; 72 | 72 of 72; 72 |
  | Nothing wrong | 1 | 96 of 96; 96 | 24 of 24; 24 | 24 of 24; 24 |

  The new classes one by one (train; drawn, not admitted, solvable of admitted): `hif` 96, 0, 96 of 96;
  `unbalance` 96, 0, 96 of 96; `harmonic` 96, 0, 96 of 96; `meter_hif`, `meter_unbalance`, `meter_harmonic` 96,
  0, 96 of 96 each; `rx_hif_same_line` 96, 16, 73 of 80; `rx_hif_shared_bus` 96, 0, 95 of 96; `rx_hif_distant`
  96, 1, 81 of 95; `rx_unbalance` 96, 0, 77 of 96; `rx_harmonic` 96, 0, 87 of 96; `cb_hif` 96, 6, 86 of 90;
  `cb_unbalance` 96, 20, 76 of 76; `cb_harmonic` 96, 22, 74 of 74; `hif_unbalance` 96, 0, 96 of 96;
  `hif_harmonic` 96, 0, 96 of 96; `unbalance_harmonic` 96, 1, 95 of 95; `no_error` 96, 0, 96 of 96. Of the 234
  admitted train cases the true diagnosis does not repair, 223 keep a line the fit does not recover (as in
  `v1`: `control_rx` alone is 84 of 96) and 11 a fault whose fitted position is off by more than 0.15 (7 on a
  stale line, 4 at the bus of a breaker error). The true path takes 5 actions for one disturbance, 6 beside
  another error, 6 for a fault with an unbalanced load (one reduction serves both), 8 for either with a
  harmonic source, 2 for `no_error` (medians). About 5% of the repaired
  cases end on an estimate that fails the environment's test at 0.05 (145 of 2,769; 37 of 703; 33 of 701), the
  gap of section 9.1, item 1.
- *The true object in each view* (first state of every admitted case with the disturbance; ties count against).

  | True object first in its column | train | dev | test |
  |---|---|---|---|
  | Faulted line by `s0` | 745 of 745 | 188 of 188 | 187 of 187 |
  | Faulted phase | 745 of 745 | 188 of 188 | 187 of 187 |
  | Unbalanced bus by signed `p2` | 535 of 555 (96.4%) | 132 of 138 (95.7%) | 134 of 137 (97.8%) |
  | Unbalanced bus by `v2` | 439 of 555 (79.1%) | 103 of 138 | 103 of 137 |
  | Harmonic source by `fit` | 532 of 553 (96.2%) | 135 of 140 (96.4%) | 136 of 142 (95.8%) |
  | Harmonic source by `total` | 101 of 553 (18.3%) | 23 of 140 | 22 of 142 |

  Every miss of the unbalanced bus is in `hif_unbalance` (finding 1); the misses of the harmonic source are
  beside a breaker error or a stale line (finding 2).
- *Does the estimate judge the location* (dev, the three classes with one disturbance alone, every other line
  and phase or bus named instead). Fault: 0 of 203 wrong locations also clear the estimate; the true location
  with its reduction clears 22 of 24, without the reduction 13. Unbalanced load and harmonic source: the
  reduction alone clears 23 of 24, and 299 of 312 wrong buses clear as well (95.8%) in each. As in F1: for
  these two only the view and the terminal score tell the bus.
- *Prompt size.* Tokens of the whole rendered prompt over 288 sampled prompts per split, the three splits'
  medians and the largest of any split: 6,238 to 6,239 and 6,340 at the first state; 11,387 to 11,395 and
  11,595 with both views; 15,863 to 15,875 and 16,198 at the end of a true diagnosis with both views. The
  cells allow 32,768. [That last stage left the breaker table out; section 9.3 has the stage with every view.]
- *Leak audit.* Does a case say which class it is by anything but the physics of what it holds? Four checks,
  all passed in every split.

  | | train | dev | test |
  |---|---|---|---|
  | a. A disturbance of no size: cases, largest change (per unit) | 512, 3.4e-9 | 768, 6.9e-9 | 768, 2.1e-9 |
  | b. Quiet columns of the phasor view: largest z among 19 classes, p | 2.85, 0.53 | 2.96, 0.39 | 3.05, 0.32 |
  | b. Quiet columns of the spectra view: largest z among 26 classes, p | 2.01, 0.91 | 3.06, 0.10 | 2.56, 0.43 |
  | c. Classifier on the phasor columns: AUC; with shuffled labels | 0.506; 0.496 +- 0.013 | 0.435; 0.502 +- 0.024 | 0.510; 0.474 +- 0.047 |
  | c. Classifier on the spectra columns: AUC; with shuffled labels | 0.500; 0.502 +- 0.015 | 0.538; 0.495 +- 0.025 | 0.526; 0.508 +- 0.014 |
  | d. Distinct forms (field sets and formats) | 1 | 1 | 1 |

  (a) On the case's own true network, with its stale lines and its breaker error: a fault of a billion per unit
  at the place of the case's own fault (a drawn place where it has none), an unbalanced load with equal phase
  shares, a harmonic source of zero distortion. Every substation reading, phasor and spectrum must come back;
  the limit is 1e-8, the three-phase solver's tolerance. The three-phase part does not run on the classes with
  two breaker errors, which that model does not take (48 of the 512 train cases, 72 of 768 in dev and in test),
  and on one train case whose own network does not solve in it. This replaces the path audit of F1 and is
  stronger than a classifier: a case made with the three-phase machinery and a disturbance of no size is the
  case made without it. (b) The columns that are zero up to sensor noise where the network is balanced and free
  of distortion (ten of the phasor view, three of the spectra view; the largest entry per case), in the classes
  without the disturbance that touches them: each class against all the others, and the largest difference of
  a view read against 2,000 shuffles of the class labels (p; the check fails under 0.01). Of the 268
  comparisons none is beyond 4 standard deviations and at most one per split is beyond 3. (c) A
  gradient-boosted classifier on the same columns, new classes against `v1` classes, beside the same classifier
  on shuffled labels. (d) One set of fields and formats over every admitted case of the split.
- *Coverage.* Every one of the 7 lines, 11 load buses and 10 source buses has admitted cases in every split.
  The fewest in train: line 7 with 81 of 745 faults; bus 5 with 14 of 555 unbalanced loads (buses 2 and 5, the
  neighbours of the source bus, and the small loads at 11 and 12 are the rare ones: 26, 14, 25 and 27); bus 9
  with 44 of 553 sources. In train stale lines sit on 15 lines and breaker errors on 34 breakers. The load
  level of no class differs from the others' beyond 3 standard deviations in any split.
- *Splits.* No scenario id, label, corpus or seed is shared between two splits. Train uses 525 distinct fault
  labels in 768 uses and 462 load labels in 576 uses (a label is used at most once per class).

**What was found.**

1. *Two disturbances in one case.* In `hif_unbalance` the signed `p2` column puts the unbalanced bus first in
   76 of 96 cases (train; 18 of 24 and 21 of 24 in dev and test). In the other 20 the fault is the stronger one
   (146 against 274 ohm, medians): its negative-sequence field turns the load's own `p2` negative (19 of 20).
   In all 20 the signed `p0` column has the bus first. The table holds the answer, but not in the column that
   carries it everywhere else. [On the rebuilt model `p0` fails as well in some cases: section 9.3, finding 1.]
2. *A harmonic source beside a wrong model.* The spectra's fit goes through the operator's network. Beside a
   breaker error the source is first by `fit` in 59 of 74 cases at the first state and in 73 of 74 after the
   breaker is corrected (dev 16 and 20 of 20, test 19 and 22 of 22); beside a stale line in 90 of 96, and in 92
   after the line is fitted. So the spectra are worth a second look after the model is corrected, and a line
   fit asked for before the reduction is refused in 28 of these 96 cases.
3. *Orders* (dev, every order of the true corrections, up to 24 per case). In the 12 classes with a disturbance
   and no stale line every order ends repaired (2,232 of 2,232). The order decides in 53 of 634 cases, all with
   a stale line: 44 in classes of `v1`, 8 in `rx_hif_same_line`, 1 in `rx_unbalance`. With a fault on the stale
   line itself the fit must come before the fault's location: in the 8 cases of that class where the order
   decides, 24 of 24 orders with the fit first solve and 3 of 24 with the location first. The truth pass's
   first order (breakers, reductions, locations, lines, meters) has the location first, fails in 7 of the 8,
   and its search finds another; 33 of the 73 solvable train cases of the class are solved that way. Which
   order the demonstrations show there is a choice for F3.
4. *A bus split beside a disturbance.* The auxiliary data hold one phasor row and one spectrum per planning
   bus, measured where its voltage meter sits. After a bus split the cut-off section has a SCADA voltage
   reading of its own, and no row from which the disturbance's footprint on it could be reduced. Of the 146
   such cases drawn in the three splits, 70 are not admitted: the true diagnosis repairs them and the estimate
   still alarms. A breaker error that leaves a line hanging does not have this (285 of 286 admitted). In the
   score, either of the two buses a split bus has in the operator's model names the load or the source of that
   substation. **This is a conflict of the data form with the family, and its resolution needs a word** (below).
   [Resolved by the rebuild: section 9.3, finding 4.]
5. *The three-phase model* (trap 3; `generator_model_check.py` on 120 unbalanced loads of the dev labels, not
   filtered by admission). As a leak the trap is closed by the overlay. As physics it is not: every generator
   holds the same power in each phase, so the stiff source at bus 1 is the only sink of negative-sequence
   current, and the other buses' elements add to the load's current instead of taking it (0.35 of it, median).
   The largest negative-sequence voltage is 0.0091 per unit (median) and sits at the load's bus in 66 of 120
   cases. With a machine reactance of 0.2 per unit at the five machine buses, as a what-if on the solved
   currents, the negative-sequence voltage is 0.61 to 0.70 of the model's, the signed `p2` of the load's bus
   falls to about 0.4 of the model's, and it is the largest of the network in 100 to 105 of the 120 loads. A
   fault does not depend on this (its current is set by its resistance, and it is read from `s0`); an
   unbalanced load's footprint and its read do. **This also needs a word** (below). [The count of 100 to 105
   was wrong, an error of the check script: it is 120 of 120. Section 9.3, corrections.]
6. *Smaller ones.* Beside a three-phase disturbance a harmonic source's change is added to it, which leaves
   out what each does to the other. Some breaker errors do not solve in the three-phase model (14 refused draws
   in train, in `cb_hif` and `cb_unbalance`). Beside a stale line an unbalanced load leaves the line unrecovered
   more often (77 of 96 solvable against 84 of 96 for the line alone).
7. *For the RL side.* Four of these are decisions of a policy and not limits of the estimator: which column to
   read for an unbalanced bus when a fault is present (finding 1); looking at the spectra again after a model
   correction (finding 2); the fit before the location on a faulted stale line (finding 3); and naming an
   unbalanced bus or a harmonic source, where the estimate gives no sign of a wrong choice and only the view
   and the terminal score do. None of them is put into the environment or the demonstrations as a rule.

**Two decisions before the suites are fixed for training.** [Taken on 2026-12-05: (b) and (b). Section 9.3 is
the rebuild. Two statements under decision 2 did not hold: the label corpora were kept, and the count of 100 to
105 was wrong.]

1. *The split bus's second voltage reading.* (a) Keep the form, count these cases as not admitted and say so:
   about half of the bus splits beside a disturbance, 1.5% of the cases drawn. (b) Auxiliary rows per section:
   phasors and spectra wherever the substation model has a voltage reading, shown by the sections of the
   operator's model as it stands, for every case of every class. It is the faithful form, and a change of the
   case form, the kernel and the views, with a rebuild.
2. *The three-phase generator model.* (a) Keep it and state it in the paper as the model. (b) Machines as a
   reactance to the negative sequence (and a look at the load model) before the suites are fixed: new label
   corpora and a rebuild. The unbalanced bus would then no longer be first by `p2` in every case without a
   fault (100 to 105 of 120 loads in the what-if, before admission), and fewer unbalanced loads would alarm.

My recommendation is (b) and (b), together and before F3, if the unbalance classes and the bus split are to
carry claims in the paper: both end in one rebuild of the suites (about an hour and a half of this machine,
after one to two days of local work for each by my estimate), and training on suites that change later costs
far more than that. If they are to be reported as they are, (a) and (a) need nothing more.

**Not built.** The rule expert's translation to `v2` (`psse_env/minimal/expert.py` is still
`rule_expert_to_minimal_v1`; section 3.5): it is a baseline row of the result tables, not a part of the
suites or their gates. The demonstration rows of the train suite and the cell for F3 belong to F3 and wait for
a word, as every cluster action does.

### 9.3 F2 rebuilt: machine reactances, impedance loads, and rows per section (2026-12-06)

The two decisions of section 9.2 were taken on 2026-12-05, in the user's words "Rebuild with both": (b) and
(b). Built on this machine. No cluster action; the live worktree and the live cluster directory were not
touched. Code at `50973f8`. Suites `output/fault_families_v2_20261206/{train,dev,test}` (not tracked), each with
its `gates_report.md` and `gates_summary.json`; the three reports are copied to
`research/fault_families_20261204/results/gates_v2_20261206_{train,dev,test}.md`. The first build's suites stay
at `output/fault_families_v2_20261205` for comparison; they are not the ones to train on. No policy has been run
on any of them.

| Part | Where |
|---|---|
| Machine reactances, loads of constant impedance, the careful iteration of a solve | `psse_env/providers/three_phase_cases.py` |
| Phasors and spectra stored per node of the substation model; the choice of the three-phase model | `psse_env/providers/disturbance_cases.py` |
| Reductions and views by the buses of the operator's model as it stands | `psse_env/minimal/disturbances.py`, `env.py`, `observation.py`, `forks.py` |
| A located load or source named by the bus that holds it; a second look after the buses change | `psse_env/minimal/truth.py` |
| A located fault beside a bus without load or generator | `psse_env/providers/suspicion_gated.py`, `psse_env/minimal/disturbances.py` |
| Builder, gate report, token count; the model measured beside the first build's forecast | `research/fault_families_20261204/{build_suite_v2,gates_v2,count_tokens_v2,generator_model_check}.py` |
| Tests | `psse_env/providers/test_disturbance_cases.py` (44), `psse_env/minimal/test_minimal_env_v2.py` (37) |

**The three-phase model (decision 2).**

- *Units.* Each of the five units is to the three sequences what a synchronous machine is: its dispatched power
  and regulated voltage in the positive sequence, a reactance in the negative sequence, no path in the zero
  sequence. The reactance is 0.2 per unit on the unit's own rating, taken as its largest active output in the
  case file (332.4, 140, 100, 100 and 100 MW), so 0.0602, 0.1429, 0.2, 0.2 and 0.2 per unit on 100 MVA at buses
  1, 2, 3, 6 and 8. Both numbers are assumptions: the case file gives no machine data.
- *Loads.* Every load is a constant impedance, wye-grounded, that draws its dispatched power at the voltage the
  dispatch gives its bus: a passive element, the same admittance to every sequence. The first build's loads
  held their power in every phase, as its units did.
- *The zero sequence is not a faithful model, and was not one before.* Every line and transformer passes it as
  it passes the positive sequence, every load is a path to ground, the four units at buses 2, 3, 6 and 8 are
  not, and bus 1 is a solid ground. The columns `v0` and `p0` rest on that. A fault's own column does not:
  `s0` is the fault's current, set by its resistance.
- *Measured in the tests.* A unit takes negative-sequence current through its reactance (voltage over current
  within 0.2% of the reactance at buses 1 and 8, and no zero-sequence current at bus 8); a load is one
  admittance in every phase; a balanced solve of the new model agrees with the dispatch as the old one did
  (voltage within 1.2e-7 per unit, injection within 2.0e-6) and with the old model's balanced solve within
  7.9e-8; a fault of no size and a load with equal shares leave every reading as it was.
- *The solver's iteration.* A unit holds its voltage by an iteration on its reactive power. With loads of
  constant impedance that iteration does not converge where a breaker error leaves a unit's bus weakly tied (a
  hanging line or transformer end at a unit's bus, some bus splits). Such a pair of solves is solved again with
  half the step and half the tolerance (`careful`), the with and the without alike, and the case records it.
  Measured on all 36 breaker errors at two load levels: every network the dispatch accepts then converges, and
  a disturbance of no size changes at most 1.1e-9 per unit (limit 1e-8). The first build refused such draws
  (`three_phase_solve_diverged`).
- *Against the first model* (`generator_model_check.py`, `results/generator_model_check.txt`: the 120
  unbalanced loads of the dev labels solved in each model, not filtered by admission). Of the load's
  negative-sequence current (median shares, by magnitude), the first model sends 1.31 through bus 1, 0.09
  through the unit buses 2, 3, 6 and 8 and 0.26 through all others: the other buses add to the load's current.
  The built model sends 0.22 through bus 1, 0.77 through the four unit buses and 0.07 through the others. The
  largest negative-sequence voltage of a case falls from 0.0091 to 0.0045 per unit (factor 0.54, quartiles 0.48
  to 0.63; 0.61 with the units changed alone) and sits at the load's bus in 96 of 120 cases against 66. The
  signed `p2` at the load's bus falls from 9.9e-5 to 3.8e-5 per unit. What a single-phase voltage reading sees
  of the unbalance falls from 5.8 to 4.2 of its sigmas (median of the largest per case). By signed `p2` and by
  signed `p0` the load's bus is first in 120 of 120 in each model.
- *The first model stays.* `--three-phase-model checked_in` builds with it; the old rule expert's own windows
  still compile it.

**Rows per section (decision 1).**

- *The case.* Every case of every class holds the phase voltages at each of the 65 nodes of the substation
  model, the both-end phase currents of the 20 lines with the nodes they end on, and the harmonic voltages at
  the 65 nodes, for its snapshot and for each of its eight scans, at one sigma. The first build held 14 rows,
  one per planning bus.
- *Reductions.* A bus of the operator's network model reads its voltage at the voltage meter of its section, and
  a line end at its own terminal node. So the section a bus split cuts off has its own phasor and spectrum, and
  the footprint a disturbance leaves on its SCADA reading can be reduced.
- *Views.* The phasor and the spectra table have one row for every bus of the operator's model as it stands:
  14 rows on the reported model, 15 after a breaker correction that splits a bus. A bus's `p2` and `p0` sum the
  currents of the line ends that model connects to it, and a line's `from` and `to` are that model's. Each table
  says the version whose model it was drawn on, in its heading and in the result of the look. A table is not
  drawn again by itself: after a correction that changes the buses, the table in the prompt is the old one
  until the policy looks again.
- *Forks.* A repeated look at the phasors is a no-op only while the named version's model has the buses the
  shown table was drawn on (`layout_version`, the first version of the lineage with the same sections); for
  the spectra the model's lines count as well, as before.
- *Truth pass.* A located load or source is named by the bus that holds it in the operator's model at that
  step (after a split, possibly the new bus), and a view is looked at again before a reduction or a location
  that reads it if a breaker correction has changed the buses since the table was drawn. With the breakers
  corrected first, as the default order has them, that is still one look per view. The terminal score is
  unchanged: either bus of a split substation names its load or source.
- *What a policy sees of the true network.* Nothing more than before. The rows of nodes the operator's model
  merges into one bus are not shown: a bus has one row, read at its meter. The case form is the same in every
  class (gate 5d).

**A located fault beside a bus without load or generator (found by the rebuild's own admission; fixed at
`50973f8`).**

- *What the first pass showed.* The test suite was first rebuilt at `110ee9d`. Of its 24 `cb_hif` draws, 7 hold
  a bus split, and 2 of the 7 were not admitted. Neither was a draw at the edge: after the true diagnosis the
  estimate stood at a chi-square of 165.6 against the admission limit of 131.1 with a largest residual of 4.43,
  and at 112.5 with a largest residual of 4.29. Both hold a fault of 134 to 137 ohm on a line of substation 2
  (2-4 and 2-5) with a breaker of that substation's ring open in truth (`CB_2R3_2R4`, `CB_2R4_2R5`), which
  leaves the faulted line on a section with no load and no unit. The other 5 have the fault's line on no such
  section, and all 5 were admitted.
- *Cause.* A located fault's term is the split-line model's prediction minus the unfaulted model's at the same
  voltages. That puts the fault's share at each end of its line on the end bus's injection: to the unfaulted
  model, the power the fault draws through an end is a load at that bus. A bus without load or generator has no
  injection reading. Its two injection rows are structural zeros, the estimator holds them as equalities, and
  no term is laid on such a row. So the share at that end was dropped (6.4 MW in the first case), and the
  readings minus the terms were no state of the operator's model. The readings were not at fault: every line
  end's reading agrees with the three-phase power of its phasors within noise, at the split bus as elsewhere.
- *Why it was not seen before.* The reported IEEE 14 model has one bus without load or generator, bus 7, and
  no line a fault is drawn on ends there. Only a bus split makes another. The first build had 12 such cases (3
  not admitted, 5 admitted with the fault's position misfitted, 4 repaired), and they were read as part of the
  split bus's missing rows (finding 4 of section 9.2).
- *The change.* For a fault with such an end, the unfaulted model takes the voltage of the empty bus (and of
  empty buses joined to it) from its own zero-injection equations, with every other bus at its fitted voltage.
  The share then appears where the network puts it: on the empty bus's other lines, as an injection at the
  buses they lead to, and on the empty bus's voltage channel. The exact rows stay zero. It uses the operator's
  admittances and the fit the location already made; no size is tested and nothing is selected or refused.
- *Checked.* On a synthetic fault beside bus 7 the share that sat on bus 7 (0.0749 per unit) is at buses 4, 8
  and 9 (0.0179, 0.0223 and 0.0347), and the unfaulted model fits the readings minus the effect to 1e-12 where
  the dropped share left a normalized residual of 3.1. A generated case with `CB_2R3_2R4` open and a fault on
  the line 2-4 ends on an estimate that does not alarm, and fails every assertion of its test with the change
  switched off. The two cases above end at chi-square 105.9 and 97.3 with largest residuals 3.25 and 2.98.
- *In the suites.* A fault's line ends on such a section in 7, 1 and 2 cases of train, dev and test (of the 36,
  5 and 7 faults beside a bus split; the breakers are `CB_2R3_2R4`, `CB_2R4_2R5`, `CB_4_N1_N2` and
  `CB_4_N2_B2`). All 10 are admitted and repaired, on final chi-squares of 0.55 to 0.81 of the limit and
  largest residuals of 2.38 to 3.61.
- *What it leaves alone.* A fault whose line has no empty end is computed as before, to the last bit (tested).
  The routine is shared with the older pipeline, where the option is off.

**What did not change.** The 32 classes, the splits and their seeds, the admission rule, the compound
generator, the leak audit. The label corpora are the first build's: a label is a drawn place and size (a
fault's line, phase, position and resistance; a load's bus and phase shares) and holds no solved window, so the
three-phase model does not enter it. Section 9.2 said the rebuild would need new corpora; it did not.

**Corrections to section 9.2.**

1. *The forecast for `p2` was wrong.* Finding 5 and decision 2 said that with machine reactances the load's
   bus would be first by signed `p2` in 100 to 105 of 120 loads. That count came from an error of the check
   script: it compared a bus's value with its own value computed a second way, and a difference in the last
   bit put the bus behind itself in 15 to 20 cases. With the comparison made on one array, the same what-if
   has the load's bus first in 120 of 120, and so do the solves of all three models (below). The forecast for
   the size of the footprint was right: it is smaller, and fewer unbalanced loads alarm.
2. *The largest prompt was understated.* The 16,198 tokens "at the end of a true diagnosis with both views"
   left the breaker table out: the replay that measured it held no look at the breakers. The fourth stage
   below has every view.
3. *The estimate a case is admitted on.* The first build's builder replayed the truth pass's planned order to
   get that estimate. The planned order names a load by its planning bus and holds neither a second correction
   nor a look. The rebuild takes the estimate from the truth pass's own actions as it made them.

**Splits.** Seeds, corpora and the sizes asked are the first build's. The three builds ran side by side on this
machine in 25 minutes (test), 55 (dev, with its wrong-location and order sweeps) and 60 (train); a train folder
is 3.3 GB against 2.0 GB, for the rows per node. Of the 3,072 train cases 2,887 are the first build's draws
(same id): all 96 of every class of `v1` and of every class without a fault or an unbalanced load, 73 to 96 of
the others, and 50 and 55 of `cb_unbalance` and `cb_hif`. The test suite was built twice, before and after the
change for the empty end: the same 768 ids, and identical cases but for the two that change concerns.

| | train | dev | test |
|---|---|---|---|
| Seed | 20261205 | 20261206 | 20261207 |
| Refused at the draw | 2,422 | 647 | 637 |
| Drawn | 3,072 | 768 | 768 |
| Not admitted | 8 | 1 | 6 |
| Admitted | 3,064 | 767 | 762 |
| Repaired by the true diagnosis (solvable) | 2,843 (92.8%) | 714 (93.1%) | 715 (93.8%) |
| First build: not admitted; admitted; solvable | 69; 3,003; 2,769 | 14; 754; 703 | 18; 750; 701 |

Refused at the draw, in train by reason (first build in brackets): the corrected model does not alarm with the
disturbance 885 [714]; the corrected model is not clean 618 [570]; the reported model does not alarm 410 [341];
no unused label fits the place asked for 394 [400]; the dispatch does not converge 97 [97]; a breaker error
would island equipment 14 [14]; a healthy case alarms 4 [4]; the three-phase solve does not converge 0 [14].
The rise is in the classes with an unbalanced load, whose footprint is smaller (finding 5): for 96 cases drawn,
`unbalance` 165 refused [127], `meter_unbalance` 154 [109], `rx_unbalance` 174 [115], `cb_unbalance` 279 [156].

The 15 cases not admitted: 10 at the edge (chi-square within 2% of the limit, or largest residual within 0.1 of
4); 3 in classes of `v1` where two fits leave more (`rx2_adjacent` twice, `meter_rx2`); a fault on its own
stale line (`rx_hif_same_line`, chi-square 1.08 of the limit); and a harmonic source beside a hanging line end
(finding 6). Seven of the 15 are in classes of `v1` and are the first build's.

**Gates.**

- *`v1` identity.* At `50973f8`: 28 stored `v1` cases under hash seeds 0 and 1, identical in every digest
  (prompts at every state, scripted and refused episodes with scores and rewards, truth-built sequences,
  demonstration rows, the recovery, refusal and breakers-last paths, forks); 15 module files on that path differ
  from the base. The generator: 28 `v1` roots, two per class, drawn by this tree and by the base are identical
  byte for byte.
- *Tests.* 192 pass: 37 and 44 in the two files above; 83 in `tests/test_harmonic_bus_numbering.py`,
  `tests/test_hif_operating_point_regulation.py`, `test_minimal_env.py` and `test_forks.py`; 28 in the older
  pipeline's tests that run the routine the empty-end change touches (`tests/test_hif_screen.py`,
  `tests/test_hif_screen_offline_fields.py`, `tests/test_suspicion_gated_contract.py`,
  `psse_env/oracle/test_hypothesis_ledger.py`, `psse_env/oracle/test_voltage_meter_spectra_first.py`).
- *Admission and solvable share, by kind of class* (admitted of drawn; solvable of admitted).

  | Kind of class | Classes | train | dev | test |
  |---|---|---|---|---|
  | Errors of `v1` only | 14 | 1,341 of 1,344; 1,161 (86.6%) | 336 of 336; 295 (87.8%) | 332 of 336; 299 (90.1%) |
  | One disturbance alone | 3 | 288 of 288; 288 | 72 of 72; 72 | 72 of 72; 72 |
  | A disturbance beside a meter error | 3 | 287 of 288; 287 | 72 of 72; 72 | 71 of 72; 71 |
  | A disturbance beside a stale line | 5 | 477 of 480; 436 (91.4%) | 120 of 120; 108 (90.0%) | 119 of 120; 105 (88.2%) |
  | A disturbance beside a breaker error | 3 | 287 of 288; 287 | 71 of 72; 71 | 72 of 72; 72 |
  | Two disturbances | 3 | 288 of 288; 288 | 72 of 72; 72 | 72 of 72; 72 |
  | Nothing wrong | 1 | 96 of 96; 96 | 24 of 24; 24 | 24 of 24; 24 |

  The classes of `v1` have the first build's counts, class by class. Beside a breaker error the first build
  admitted 240, 60 and 61 and repaired 236, 60 and 59; beside a stale line it admitted 463, 118 and 118 and
  repaired 413, 108 and 104.

  The new classes one by one (train; drawn, not admitted, solvable of admitted; the first build's in brackets
  where they differ): `hif`, `unbalance`, `harmonic` 96, 0, 96 of 96 each; `meter_hif` 96, 1, 95 of 95 [0, 96 of
  96]; `meter_unbalance`, `meter_harmonic` 96, 0, 96 of 96; `rx_hif_same_line` 96, 1, 87 of 95 [16, 73 of 80];
  `rx_hif_shared_bus` 96, 0, 95 of 96; `rx_hif_distant` 96, 2, 82 of 94 [1, 81 of 95]; `rx_unbalance` 96, 0, 85
  of 96 [77 of 96]; `rx_harmonic` 96, 0, 87 of 96; `cb_hif` 96, 0, 96 of 96 [6, 86 of 90]; `cb_unbalance` 96, 0,
  96 of 96 [20, 76 of 76]; `cb_harmonic` 96, 1, 95 of 95 [22, 74 of 74]; `hif_unbalance`, `hif_harmonic` 96, 0,
  96 of 96; `unbalance_harmonic` 96, 0, 96 of 96 [1, 95 of 95]; `no_error` 96, 0, 96 of 96.

  In `rx_hif_same_line` the change is the admission estimate and not the physics (correction 3): the first
  build's 16 cases not admitted are in the rebuild under the same ids, their truth pass fits the line a second
  time after the fault is located, the replay of the planned order left that out, and 15 of the 16 are admitted
  now.

  Of the 221 admitted train cases the true diagnosis does not repair, 213 keep a line the fit does not recover
  (181 one line, 28 two, 4 a line and a meter; as in `v1`: `control_rx` alone is 84 of 96) and 8 a fault whose
  fitted position is off by more than 0.15, each on its own stale line. The first build had 11 of these, 4 of
  them at the bus of a breaker error; those are gone with the rows per section and the change for the empty
  end. Dev: 53, of which 51 a line and 2 a fault on its stale line; test: 47, all a line. The true path takes
  as many actions as before (medians: 5 for
  one disturbance, 6 beside another error, 6 for a fault with an unbalanced load, 8 for either with a harmonic
  source, 2 for `no_error`). About 5% of the repaired cases end on an estimate that fails the environment's test
  at 0.05 (143 of 2,843; 42 of 714; 33 of 715).
- *The true object in each view* (first state of every admitted case with the disturbance; ties count against).

  | True object first in its column | train | dev | test |
  |---|---|---|---|
  | Faulted line by `s0` | 764 of 764 | 191 of 191 | 191 of 191 |
  | Faulted phase | 764 of 764 | 191 of 191 | 191 of 191 |
  | Unbalanced bus by signed `p2` | 555 of 576 (96.4%) | 137 of 144 (95.1%) | 139 of 143 (97.2%) |
  | Unbalanced bus by signed `p0` | 558 of 576 (96.9%) | 139 of 144 (96.5%) | 137 of 143 (95.8%) |
  | Unbalanced bus by `v2` | 548 of 576 (95.1%) | 136 of 144 (94.4%) | 136 of 143 (95.1%) |
  | Harmonic source by `fit` | 549 of 575 (95.5%) | 138 of 144 (95.8%) | 137 of 144 (95.1%) |
  | Harmonic source by `total` | 104 of 575 (18.1%) | 24 of 144 | 24 of 144 |

  Every miss of the unbalanced bus by `p2` or `p0` is in `hif_unbalance` (finding 1); the misses of the
  harmonic source are beside a breaker error or a stale line (finding 2). By `v2` the first build had the bus
  first in 439 of 555 (79.1%), 103 of 138 and 103 of 137.
- *The views after a correction.* A breaker correction that splits a bus gives both tables a row more: 103, 23
  and 19 cases, and the load or the source then sits on a bus of another number than its planning bus in 7, 1
  and 0 of them. The true diagnosis names a bus 1,151, 288 and 287 times, each time a row of the table shown at
  that step. No case looks at a view a second time: the default order corrects the breakers first.
- *Does the estimate judge the location* (dev, the three classes with one disturbance alone, every other line
  and phase or bus named instead). Fault: 0 of 193 wrong locations also clear the estimate; the true location
  with its reduction clears 22 of 24, without the reduction 20 (13 in the first build). Unbalanced load and
  harmonic source: the reduction alone clears 23 of 24, and 299 of 312 wrong buses clear as well (95.8%) in
  each, as before. For these two only the view and the terminal score tell the bus.
- *Prompt size.* Tokens of the whole rendered prompt over 384 sampled prompts per split, the three splits'
  medians and the largest of any split: 6,270 to 6,275 and 6,374 at the first state; 11,445 to 11,458 and 11,628
  with both views; 15,910 to 15,929 and 16,430 at the end of a true diagnosis with both views; 18,631 to 18,645
  and 21,421 at the end of a true diagnosis with the phasors, the spectra and the breaker table of two versions
  in the prompt. The cells allow 32,768.
- *Leak audit.* The four checks of section 9.2, all passed in every split.

  | | train | dev | test |
  |---|---|---|---|
  | a. A disturbance of no size: cases, largest change (per unit) | 512, 1.1e-9 | 768, 1.1e-9 | 768, 1.1e-9 |
  | b. Quiet columns of the phasor view: largest z among 19 classes, p | 2.73, 0.69 | 3.11, 0.25 | 2.26, 0.99 |
  | b. Quiet columns of the spectra view: largest z among 26 classes, p | 3.06, 0.12 | 2.52, 0.47 | 2.08, 0.87 |
  | c. Classifier on the phasor columns: AUC; with shuffled labels | 0.512; 0.501 +- 0.015 | 0.503; 0.509 +- 0.043 | 0.486; 0.500 +- 0.038 |
  | c. Classifier on the spectra columns: AUC; with shuffled labels | 0.493; 0.501 +- 0.012 | 0.484; 0.487 +- 0.026 | 0.485; 0.498 +- 0.031 |
  | d. Distinct forms (field sets and formats) | 1 | 1 | 1 |

  (a) The three-phase part is left out only for the classes with two breaker errors (48 of 512, 72 of 768, 72
  of 768); no case's own network fails to solve in it (one did in the first build's train sample). (b) Of the
  268 comparisons one per split at most is beyond 3 standard deviations (1, 1, 0) and none beyond 4. (d) The
  form is one although the rows are per node: every case of every class has the same 65 and 20 rows.
- *Coverage.* Every one of the 7 lines, 11 load buses and 10 source buses has admitted cases in every split.
  The fewest in train: line 7 with 87 of 764 faults; bus 5 with 13 of 576 unbalanced loads (buses 2, 5, 11 and
  12 are the rare ones: 18, 13, 19 and 25; bus 2 holds a unit and had 26); bus 9 with 48 of 575 sources. The
  fewest in dev and test: 22 and 19 faults on line 3, 3 and 5 loads at bus 11, 10 and 4 sources at bus 10. In
  train stale lines sit on 15 lines and breaker errors on 34 breakers (24 with a hanging end in 917 cases, 10
  with a bus split in 425). The load level of no class differs from the others' beyond 3 standard deviations
  in any split.
- *Splits.* No scenario id, label, corpus or seed is shared between two splits. Train uses 515 distinct fault
  labels in 768 uses and 449 load labels in 576 uses (a label is used at most once per class).

**What was found.**

1. *Two disturbances in one case.* In `hif_unbalance` the signed `p2` column puts the unbalanced bus first in
   75 of 96 cases (train; 17 of 24 and 20 of 24 in dev and test) and the signed `p0` column in 78 (19 and 18).
   Where `p2` fails, the fault is the stronger one (129 against 194 ohm, medians, in train) and the load's own
   `p2` is negative (21 of 21); where `p0` fails, the load's own `p0` is negative (17 of 18). One of the two
   columns has the bus first in 96 of 96, 24 of 24 and 22 of 24. In two test cases neither has: the bus is 14th
   and 9th of 14 by `p2`, 9th and 11th by `p0`, 3rd and 2nd by `v2` (faults of 128 and 190 ohm). The first
   build's statement that `p0` has the bus wherever `p2` fails was true of its model and is not true of this
   one. All 144 cases of the class are repaired by the true diagnosis, which takes the bus from the truth;
   whether a policy can read it from the table in those two is not known.
2. *A harmonic source beside a wrong model.* As before. Beside a breaker error the source is first by `fit` in
   75 of 95 cases at the first state and in 94 of 95 after the breaker is corrected (dev 19 and 24 of 24, test
   20 and 24 of 24); beside a stale line in 90 of 96, and in 92 after the line is fitted (dev 23 and 24, test
   21 and 23 of 24), and a line fit asked for before the reduction is refused in 28 of these 96 cases (8 and 7
   of 24). New: the phasor table is drawn on the model's sections as well, so after a breaker correction that
   splits a bus both tables are out of date, and the bus to name can be one the old table does not have (5 of
   the 25 such train cases of `cb_unbalance`, 2 of the 42 of `cb_harmonic`).
3. *Orders* (dev, every order of the true corrections, up to 24 per case). In the 12 classes with a disturbance
   and no stale line every order ends repaired (2,298 of 2,298). The order decides in 54 of 647 cases, all with
   a stale line: 44 in classes of `v1`, 9 in `rx_hif_same_line`, 1 in `rx_unbalance`. With a fault on the stale
   line itself the fit must come before the fault's location: in the 9 cases of that class where the order
   decides, 27 of 27 orders with the fit first solve and 0 of 27 with the location first. The truth pass's
   first order (breakers, reductions, locations, lines, meters) has the location first, fails in all 9, and its
   search finds another; 30 of the 87 solvable train cases of the class are solved that way (9 of 22 in dev, 7
   of 24 in test). Which order the demonstrations show there is still a choice for F3.
4. *A bus split beside a disturbance: resolved.* All 145 such cases drawn in the three splits are admitted and
   repaired (103, 23 and 19). In the first build 70 of 146 were not admitted. Ten of the 145 have the fault's
   line on a section without load or unit (the change above). A breaker error that leaves a line hanging: 285
   of 287 admitted (285 of 286 before).
5. *Fewer unbalanced loads alarm.* With the units taking the negative sequence, an unbalanced load alone alarms
   the reported model at a chi-square of 1.23, 1.36 and 1.18 times the threshold (medians of the admitted cases
   of `unbalance`; 1.71, 1.96 and 1.55 in the first build), and for the 96, 24 and 24 cases of that class 161,
   41 and 47 draws were refused for not alarming (125, 23 and 24). The loads admitted are not more unequal than
   before (largest minus smallest phase share 0.41, 0.41 and 0.39; 0.39, 0.42 and 0.39). In the view the load's
   bus is first by `p2` in every case without a fault (480 of 480, 120 of 120, 119 of 119), and by `v2` in 95%
   where it was 75 to 79%. A fault alone is as it was (1.41, 1.34 and 1.32 against 1.40, 1.38 and 1.32).
6. *A line left hanging is not in the operator's model.* After the correction of a breaker error that leaves a
   line hanging at one end the operator's model has the line out of service, as in `v1`. The true network keeps
   it energised from the other end. Its charging is then a reading no state of the model explains (about 5
   MVAr on the lines 1-2, 1-5 and 2-3, 5 sigmas), and the generator refuses the draw unless noise hides it: the
   34 admitted cases of the three splits with one of these lines hanging read 2.5 to 4.0 sigmas at the live
   end, every one of the same sign. That is `v1`'s and unchanged. What the families add: a harmonic source
   drives harmonic current into such a line (the open end of line 1-5 stands at three times the harmonic
   voltage of bus 5 at the 11th harmonic), the reduction goes through the operator's model, where the line is
   out, and that part stays in the reading. One train case is not admitted for it (`cb_harmonic`,
   `CB_1_B1_N1`, a residual of 4.78 at the live end of line 1-5); no admitted case with a harmonic source has
   one of these three lines hanging. The faithful form is the line in service with a bus at its open end. That
   is a change of `v1`'s network model, and it was not made.
7. *Smaller ones.* Beside a three-phase disturbance a harmonic source's change is added to it, which leaves out
   what each does to the other. No draw is refused any more because the three-phase solve does not converge
   (14, 4 and 5 before): 15, 7 and 1 cases were solved with the careful iteration, all beside a breaker error at
   substation 6 or 1 (`CB_6_T65_B1` 13, `CB_6_B1_B2` 9, `CB_1_N4_B2` 1). Beside a stale line an unbalanced load
   leaves the line unrecovered as often as the line alone in train and more often in test (85 of 96, 21 of 24
   and 17 of 24 solvable against 84 of 96, 23 of 24 and 23 of 23 for `control_rx`).
8. *For the RL side.* The four decisions of section 9.2 stand as decisions of a policy, two of them changed.
   Which column names an unbalanced bus beside a fault is now `p2` or `p0`, and neither always (finding 1). And
   a look at a view is good for the model it was drawn on: after a breaker correction that splits a bus, the
   table in the prompt is the old one (finding 2). The truth pass looks again in that case, but with its default
   order it never has to, so the demonstrations hold no second look unless F3 chooses an order that makes one.
   The other two are as they were: the fit before the location on a faulted stale line (finding 3), and naming
   an unbalanced bus or a harmonic source, where 299 of 312 wrong buses clear the estimate as well. None of
   them is put into the environment or the demonstrations as a rule.

**Where the suites stand.** Both decisions are built, and the suites of this section are the ones for F3:
3,064, 767 and 762 cases, of which the true diagnosis repairs 2,843, 714 and 715. Results on them are read as
solved of the solvable cases, with the count of the whole suite beside it. F3 (the demonstration rows of the
train suite, the cell, training) and every cluster action wait for a word.

**Not built.** The rule expert's translation to `v2` (`psse_env/minimal/expert.py` is still
`rule_expert_to_minimal_v1`; section 3.5): a baseline row of the result tables, not a part of the suites or
their gates. Its rules for a fault and an unbalanced load were set on the first three-phase model, so on these
suites they need a check before that row is read. The hanging line as a line in service (finding 6). A faithful
zero sequence.

### 9.4 F3, the supervised pass: rows and cell prepared, deployed and smoked (2026-12-07)

Asked for in answer to the report of 9.3 ("Yes, prepare F3": the demonstration rows of the train suite and the
training cell, on this machine, every cluster action held). The cell is `research/hpc/minimal_v2_sft_20261207`; its
README has the tables. The preparation made no call to the cluster. **On "Yes, deploy and smoke" the cell was
deployed at `79b29e6` and its two smoke jobs were run ("Deploy and smoke" below). On "Yes, submit" the pass and
its evaluations were submitted ("Submission of the pass" below).**

**Code.**

| What | Where |
|---|---|
| Suite folders read by the builder, the evaluation and the row gate; the contract as an option of each; rows of either contract accepted by the trainer entry | `research/minimal_env/{suites,build_demonstrations,evaluate,train_sft,row_gate}.py` (`a1b1c16`) |
| A defect of the environment found by the build, fixed with a test | `psse_env/minimal/disturbances.py`, `reduced_scans` (`3ee24e4`) |
| The cell: stages, submission, status, deploy, rows manifest, the two references, 25 tests | `research/hpc/minimal_v2_sft_20261207/` |

**The defect.** The first build of the rows stopped at case 288 of 3,064. A breaker correction that splits or
merges a bus changes the layout of the readings (122 to 125 channels in the case found); the stored repeated
scans keep the layout they were read in; with a reduction or a location in effect a line fit then raised
`ValueError` inside `env.step` and did not answer. Without a term in effect the same call was already the refusal
`tool_failure` ("parameter scan 0 must contain 125 finite values"). The scans of another layout are now left as
they are, so the fit refuses in the same words in both states. A model can make that call, and an exception in a
step ends an evaluation shard, so the fix is for the cluster and not only for the build. After it, 1,536 episodes
of random calls of all ten tools on 384 development cases (20,008 steps, 6,278 refused) raised nothing; the same
probe on the code before the fix raised in 7 of 160 episodes, all in classes with a breaker error (`cb_harmonic`
4, `cb2_split` 2, `cb_unbalance` 1; a random episode can hold a reduction in any class).

**The rows** (`output/minimal_v2_f3_20261207/`, built at `3ee24e4` with nothing uncommitted).

- 3,064 cases, 5,659 sequences, 24,288 rows. The success paths repair 2,843 cases: the suite's truth pass, case
  by case and action count by action count, in all 3,064. The first order repairs 2,784, another order 59; 221
  are repaired by none. 2,595 recovery paths, 2,559 of them ending repaired. No healthy object damaged, no look
  skipped, no view looked at twice.
- Selection with the first pass's settings: 2,872 training cases (88 to 90 a class) and 192 held out; 22,518
  training rows (14,400 of success paths, 8,118 of recovery paths, 2,402 of them `undo`) and 256 validation rows.
- The trainer's row gate on every row, on this machine, with a sibling Gemma 4 model's tokenizer and chat
  template: all rows render with their ten tools and tokenize, every call reads back, nothing is cut. Tokens a
  row: median 13,031, 95% 16,964, longest 19,088 (limit 32,768; the first pass's longest was 15,237). 277.8
  million tokens in the training view against about 145 million in the first pass.
- No prompt holds a case's id, a truth field's name or a path; all rows share one system prompt and one tool
  list; the first prompt has one layout in the 32 classes. The wrong call of a recovery path is never a target.

**What the rows show** (the choices are listed in the cell's README, each the user's to change): the truth pass
as it is. One look at each view a case's own disturbances need and on no other case; the truth pass's order;
one wrong correction of the first contract's kinds per recovery path and none of a location; no refusal paths,
no second looks, no rule of any kind for looking, reducing or ordering.

**Dry runs of the cell's steps.** The smoke cuts, the training stage's row count (5,630 optimizer steps), the row
gate on the smoke rows (the smoke meets the longest row), the rows manifest, and the evaluation call with the
stage's arguments and a policy that replays the true sequences, in two shards and then the summary: 29 of the 29
solvable smoke cases solved, read back by the status script. Not run, because they need the cluster: the deploy
script, the stages under Slurm, a forward pass.

**Cost (my arithmetic from the first pass's measured rates).** The pass: about 80 to 105 card-hours, against 45
to 90 in section 6, because a row is a quarter longer and there are half as many rows again. Without the
recovery paths: 14,400 rows, about 48 to 63 card-hours, and no `undo` among the targets. The two evaluations:
10 to 15 process-hours for the 767 development cases and about 3 for the old 300. The smoke's own rates, below,
give the same figures.

**Deploy and smoke (2026-12-07, on "Yes, deploy and smoke"; the cell's README has the tables).** The cell went to
`/scratch/yx3882/minimal_v2_sft_20261207` at `79b29e6`: source, rows and development suite read back whole by
their checksums, the scripts parse, 93 source files compile under the jobs' Python. Two jobs were submitted, both
from the base model, and both completed on an RTX PRO 6000 without a traceback or a preemption.

- *Training smoke* (job 25905751, 9 minutes). The row gate with the 12B's own tokenizer passes its 232 rows and
  counts 4 tokens a row more than the sibling tokenizer (longest 19,092). Two optimizer steps: loss 1.56 then 1.26,
  validation 1.53 on 32 rows; the loss is taken on the supervised span only (41 calls kept, none refused); 1.28 ms
  a token, which is the first pass's rate on that card; 39.5 GB of card at the most, on the longest row. The
  adapter saves, loads again and generates a call that parses; the stage names the checkpoint a restart would
  resume from.
- *Evaluation smoke* (job 25905752, 46 minutes, two processes on one card): that adapter on one development case of
  every class, under `minimal_env_v2`. 32 episodes written, scored and summarized against the reference. 512
  generated steps on prompts of 6,243 to 21,165 tokens (limit 32,768), 10.2 s a step for each of the two
  processes, 71.4 GB of card for the two, utilization 96%. Eight calls refused, all ordinary: five breaker calls
  without an effect on the operator's model, two line fits the solver did not complete (the same answer when
  replayed on this machine), one call written without its string marks. An adapter of two steps is the base
  model: it looked 477 times in 512 calls and never called `finish`, so the three cases found repaired at the end
  (`no_error`, and two where the audit finds every error repaired after its one correction) are not a result.
- *What the smoke changes.* Nothing in the code or the settings. The cost in measured terms: the pass is about 104
  card-hours on RTX PRO 6000s and about 80 on H200s, before preemptions; the 767 development cases are about 11
  hours of one evaluation process if the adapter takes the true sequences' 5.14 actions a case, and 35 if it took
  all 16 on every case.

**Submission of the pass (2026-12-07, 18:31 UTC, on "Yes, submit" in answer to the smoke's report).**
`submit_cell.sh all base`, as smoked: the base model at 1e-4 and the rows with their recovery paths. The row gate
`mv2-row-gate` 25918166 (it started on a CPU node 27 s later); the pass `mv2-train-base` in 13 links, 25918168 to
25918171 and 25918173 to 25918181, the first if the gate ends well and each next when the one before it ends;
`mv2-eval-dev-base` 25918182 to 25918184 and `mv2-eval-old300-base` 25918185 and 25918186, each chain starting if
the pass's last link ends well. Results will be recorded here and in the cell's README.

**The pass at step 5,424 of 5,630 (read 2026-12-12, 19:20 UTC; the numbers are in the cell's README).** Five
links have run in 46 stints with 42 preemptions; two links ended at their 12-hour limit and two were cancelled by
root on RTX PRO 6000 nodes for a reason not known (card utilization 89 to 97%). No evaluation has run.

- *The training went wrong at step 193.* The loss was 0.12 over steps 65 to 192, jumped (1.81 at step 200, 2.08
  at step 320) and has stayed between 0.16 and 0.28 a block of 512 steps since step 513, with gradient norms near
  0.2 where they had been 39 to 57. Validation at step 5,376: loss 0.164, token accuracy 0.925; the first
  supervised pass ended at 0.0445 and 0.9885. The adapter's weights have the ordinary size. I expect this adapter
  to solve clearly fewer cases than a pass that trains as the first one did; the evaluation will say how many.
- *A second cell trains the same rows on two cards* (`/scratch/yx3882/minimal_v2_sft_fast_20261209`, jobs
  `mv2f-*`; not made by this session, reviewed on the user's request). It is at step 4,288 with validation loss
  0.041 at step 4,096. It took the same four rows at every step as this pass (same seed, same sampler; checked on
  the tokens a step) and differs in the base model's precision (bf16 against 4-bit), the optimizer's kernel and
  TF32 as well as in the second card, so the difference between the two trainings cannot be put on one of them.
  Its code is `79b29e6` with 17 files changed and not committed; a later revision of the change sits uncommitted
  in this worktree.
- *The pass was not read from 2026-12-08 04:42 UTC to this read*: the job watch ended with the app and was not
  set again, so the loss was not looked at for four days.

**The pass's end (2026-12-13, 02:42 UTC; the numbers are in the cell's README).** Link 25918173 took step 5,630
in its twenty-second stint; the receipt and the adapter are written and the reload check passed. The pass cost
119.0 card-hours in 53 stints with 48 preemptions (estimate: about 104 before preemptions). The last validation,
at step 5,630, reads loss 0.162 and token accuracy 0.926, as at step 5,376 (0.164 and 0.925): nothing came back
in the last 250 steps, and this is the adapter expected to be weak. Six links waited to find the receipt and exit
before the two evaluations; at 03:00 UTC the account cancelled them and the queued evaluations and submitted the
evaluations anew without the dependency (`mv2-eval-old300-base` 26446502 and 26446503, `mv2-eval-dev-base`
26446504 to 26446506; not done by this session; the cell's own stage and source, unchanged). The second cell is
at step 4,416 of 5,630, with validation loss 0.050 at step 4,352. On the user's word ("Yes, set it") the field
`save_steps` in that checkpoint's `trainer_state.json` was set from 64 to 16 at 03:07 UTC, so that the pass's
next start saves every 16 steps as its `cell.env` has asked since 12-12; a loop on this machine repeats the
same edit on any newer checkpoint a running stint still writes with 64 (the cell's README has the checks).

**Open before a submission** (as they stood before it; the submission settled 1 to 3).

1. *The word for the pass and its evaluations.* Given on 2026-12-07.
2. *Where the pass starts*: the base model at 1e-4 (the cell's default and the choice made for the first pass) or
   the first supervised pass's adapter at 3e-5. An RL adapter as the start needs a copy out of the RL cell's
   directory, which needs its own word (decision 10). Submitted from the base model; a second pass from the first
   pass's adapter would keep its output apart and is not submitted.
3. *With or without the recovery paths* (the cost above). I recommend with: the first pass was trained that way.
   Submitted with them.
4. *The gate on the old cases* (still open: it is how the result will be read). They hold no phasors and no spectra, so a look, a reduction or a location is a
   refused call there, which no row shows; and this pass has 1,257 training cases of the 14 old classes where the
   first pass had 2,398. The supervised adapter may read below the first pass's 198 of 247 on them; the gate (not
   worse than 215) is the phase's, with the fork RL. The 336 development cases of the old classes inside the new
   suite (295 solvable) are the comparison without the difference in what a case holds.

**The fork RL arm of F3: the trainer takes the contract (2026-12-18, commit `d0882af`); its cell is not built.**
`research/minimal_env/rl_train.py` made every environment in the first contract. A config now names the contract
(`contract`, default the first, so the earlier runs read as they did) and, optionally, the folder the numerical
tools keep their derived network files in (`derived_case_dir`). Rollouts, forks, truth-built replays and
evaluations are made in that environment; a run's records name the contract only when it is not the first, as
`research/minimal_env/evaluate.py` does; and a stored evaluation made in another contract is refused as a run's
baseline and as the pass a focused run draws by. Nothing else in the driver depended on the contract: the prompt,
the tool list and the rendered targets come from the observation, the reward from `psse_env/minimal/scoring.py`,
and the forks have read the contract since F1 (`psse_env/minimal/forks.py`). Four tests; the module's 38 pass on
an export of the staged tree.

What the arm would start from was read on 2026-12-18 (the supervised cell's README has the table): the second
supervised cell's `checkpoint-4864` solves 330 of the 714 solvable development cases and 117 of the 247 solvable
old cases, so the gate of item 4 above (not worse than 215 on the old cases) stands 98 cases away and is RL's to
close. Two costs were also read there and change the cell's design: that adapter's greedy pass over the 767
development cases wrote its episodes over 14.7 hours, so a run cannot read all of them every few iterations, and
the pass over the 2,843 training cases a truth-built sequence repairs, which the earlier cells draw by, would
take about four times that at the same rate (my arithmetic; the number of processes behind the 14.7 hours was
not read).

**The fork RL arm, matched to the probes: built locally (2026-12-19), not deployed.** Other sessions run small
matched probes from a frozen copy of that adapter (cell `v2_probe_20261214`: two on-policy rounds on 64 fixed
training cases, one optimizer step and then eight, read on 128 development cases; G0 alone, G1 with supervised
rows from forced looks, G2 with matched pairs of decisions after a look). Asked on 2026-12-18 whether the fork
arm is built at full scale or as one more arm matched to those, the user chose the matched arm. It is
`research/hpc/v2_fork_20261218` (arm GF; its README has the design, the checks and the cost): G0 with the
one-step forks of the first contract's fork arm switched on, G0's first-round samples copied and its first
update's sampled batch required row for row, the fork records kept scalar-only as G0's sampler keeps its
episodes, and every finished branch kept so that a preempted case goes on where it was. Checked locally by its
tests (a dry run of both rounds on the real 64 + 128 cases with a toy model, against the probe's runtime commit
`79b29e6`) and by the whole job chain against a stand-in of the cluster folders. Nothing of it is on the cluster.

What the probes read so far (2026-12-19, of the 118 of the 128 panel cases a truth-built sequence repairs): the
starting adapter 55, G0 52, G1 58; G1 against G0 gained 15 and lost 9 (exact p 0.31), so one pass does not part
arms closer than about ten cases. What GF would cost, from the starting adapter's stored episodes: 60% of the
cases forked, about 1.8 process-hours a forked case, about 35 process-hours of forks a round and about 95 in all
against about 30 for G0 (my arithmetic; a one-hour smoke on one card measures a branch's real cost first).

**Why RL gains so little on the second contract (2026-12-21; read from stored episodes, nothing was run).** Asked
after the supervised pass and the probes ended. Counts are physical repairs. "Start" is `checkpoint-4864`.

| Panel | Start | G0 (GRPO) | G1 | G2 |
| --- | --- | --- | --- | --- |
| 128 development cases (118 solvable) | 55 | 52 | 58 | 65 |
| 256 further development cases (235 solvable) | 100 | | | 115 |
| 127 newly simulated cases | 54 | 51 | | 61 |

G2 against the start over the three panels: 241 against 209 of 511, gained 51, lost 19, +6.3 points (95% +3.1 to
+9.4). G0 against the start: 103 against 109 of 255, gained 12, lost 18 (95% -6.6 to +1.8). The offline preference
arms solve 48 / 37 / 51 (Edge after 9 / 41 / 81 steps), 52 (Path) and 51 (Balanced) of the 128. On the first
contract, R1-A's first iteration reads 212 of 306 against its start's 211.

Where the start fails, one cause per case, chosen by what would have been enough to make the final state right (384
failures of the 714 solvable development cases): a disturbance view never opened, or an invented disturbance as the
only defect, 189 (49%); wrong, missing or endlessly refused line, breaker and meter corrections 150 (39%); a stop
with an error left although the test passes 45 (12%).

1. **Looking always ends in locating, and the demonstrations of section 9.4 taught it.** All 5,659 open a
   disturbance view only where that fault is present (1,112 looks at spectra, 2,394 at phasors, none on a clean
   table), so no row shows a clean table being turned down. In 2,048 samples of the start on 256 of its training
   cases, a clean spectra table was followed by an attempt to locate in 392 of 392 looks (0 solved) and a clean
   phasor table in 516 of 519 (32 solved). Within the same case, placing a disturbance that is not there lowers the
   solved share by 0.40 (standard error 0.05, 74 cases without a disturbance). The tables do separate: over the 767
   development cases the largest spectral total at a node is at most 4.6e-4 without a harmonic and at least 0.108
   with one; the largest zero- or negative-sequence line current is at most 2.7e-4 without HIF and unbalance, at
   least 2.8e-3 with an unbalance and 1.1e-2 with an HIF.
2. **GRPO cannot repair that from its own samples.** A refusal to locate is not sampled, so the only lever left is
   to look less: a look at a clean spectra table earns -0.48 against the case's mean, and in G0's two rounds -0.47
   and -0.69. 66% of all negative credit falls on samples with an invented disturbance, and 44% on looks at clean
   spectra, which the greedy policy did not make on any of those cases. The same samples hide the right work: 243
   repaired every true fault and still failed, 235 of them for an invented disturbance, and 47% of the right
   corrections (1,370 of 2,923) get negative credit. G2 opens the spectra because supervised rows made it (17 of 24
   harmonic cases against 3), and in the first rollouts from it 74 of 80 looks at clean spectra still end in an
   attempt to locate.
3. **The start also lost the first contract's skill, before any RL.** On the same 300 old cases it solves 117 where
   the first contract's model one RL step after its supervised pass solves 202 (gained 9, lost 94). The call after
   the breaker look is right by the truth in 49% against 95%, with 76 wrong breaker flips against 11, and loops of
   refused calls in 71 against 10. It solves 102 of the 256 training cases, so this is not a gap between training
   and development cases. The validation loss did not show it (0.0354 here, 0.0445 there). No arm changed it:
   failures by corrections are 26 / 25 / 26 / 27 of 118 for the start, G0, G1 and G2, and 78 against 77 of 353 for
   the start and G2 over both development panels. Not separable from what is stored: fewer old-type cases (1,257
   against 2,398), one pass over more classes, or the pass's three loss excursions.
4. **The probes were too short, and the panel too small, to show GRPO working.** At the first contract's pace (20 of
   247 in 113 steps) nine steps are worth 0.8 of 128 cases; one 128-case pass resolves about nine cases, 767 cases
   about 22 (2.9 points). Of the 256 probe cases 80 were never solved in eight samples and 22 always, which leaves
   154 with a solved and an unsolved sample to compare.
5. **Smaller.** The return rises without repairs: G0 gains 3.39 over the 128 cases from fewer false claims (+3.00),
   less damage (+1.50), fewer refused calls (+1.24) and fewer calls (+0.65), and loses 3.00 on repairs. The offline
   preference arms add refused calls (Edge 304 / 415 / 316 against the start's 216). The six update reports of G0,
   G1 and G2 show no failure, no dropped row and samples that match the trained policy; no defect of the update was
   found.

What this says about the next step: RL from this start measures the start. The corrected pass of the other session
(`minimal_v2_1_sft_20261220`, queued) adds clean tables and recoveries, which is cause 1; it repeats old compound
rows but adds no old-type cases, so cause 3 has to be read, not assumed. Two readings show it before any RL: the
share of right second calls on the 300 old cases (49% now, 95% on the first contract), and the share of clean tables
turned down after a look.

**Added on 2026-12-22 (UTC): the start of the next pass, and one cause that gains weight.** Read from the cluster and
the row files when the user asked why the pass should not start from the base model.

- *Resuming on two cards was faulty.* The smoke of `minimal_v2_1_sft_20261220` (job 27446965) compares a run of four
  steps with one resumed at step 2: losses 0.690 and 0.726 at steps 3 and 4 without the restart, 9.258 and 9.361
  after it; validation loss 0.807 against 9.427. The first training link then ran out of host memory (224 GB). The
  other session's `6e53e21` loads the adapter through the CPU and shrinks the rows in memory, and the cell is queued
  again from the base model. The loading is not the cause (next paragraph). Since 04:36 UTC training waits for the
  smoke: 27560843 runs after 27545723 succeeds, and the stage itself refuses to start before the smoke has passed
  (`4587707`).
- *The pass behind `checkpoint-4864` had the same fault* (next paragraph). So damage inside the pass, the third of the
  causes that point 3 above leaves unseparated, gains weight. How much of the lost skill it explains is not shown.
- *Rows of old-type cases:* 14,823 from 2,398 cases in the first contract's pass, 7,727 from 1,257 cases in the last
  one, 26,819 from the same 1,257 in the corrected one, repeats counted. The last pass failed on its own training
  cases as often as on new ones, which speaks for too little or damaged training more than for too few cases.
- *Reading.* The base model stays the start. Continuing the first contract's adapter, which I had recommended, is the
  fallback if the corrected pass still reads low on the 300 old cases; that adapter has never been run under the
  second contract's prompt and tools.

**Found on 2026-12-22 (UTC): why a start on two cards can go wrong.** The user asked whether the other session's
explanation holds: both processes load the adapter through GPU 0, the copy from GPU to GPU damages Rank 1's weights,
and loading through the CPU cures it. It does not hold. The fault is in the model's position tables, not in the adapter.

- *The mechanism.* The rotary embedding keeps one table of frequencies for the 40 sliding-window layers and one for the
  8 full-attention layers. Transformers 5.10.4 registers them in the order of `set(config.layer_types)`
  (`gemma4_unified/modeling_gemma4_unified.py`, lines 197 and 219). The order of a set of strings differs from process
  to process unless `PYTHONHASHSEED` is fixed, and neither two-card cell fixes it (ten fresh processes on the cluster:
  six one way, four the other). DDP copies Rank 0's buffers to Rank 1 by position, when it wraps the model and before
  each forward pass. Where the two orders differ, Rank 1 reads wrong tables for the life of the process. One start in
  two is right, one in four has the sliding table wrong, one in four both. Rank 0, the saved file and every one-process
  job (the evaluations, the RL arms, the first contract's pass) are not touched. The library's main branch now reads
  `sorted(set(config.layer_types))`.
- *Reproduced on the CPU of this machine,* with the library's table code and the real DDP. 24 starts at the model's
  table sizes: 11 right, 6 with the sliding table wrong, 7 with both; Rank 0 right and the adapters equal in all 24. A
  small trained model started 24 times from one file: Rank 0 reads 0.0038 each time, Rank 1 reads 0.0048 (15 starts),
  0.0054 (4) or 3.23 (5). With `PYTHONHASHSEED=0` in both processes all 12 starts are right.
- *It fits the logs.* Eight starts computed steps from `checkpoint-4096` and read three levels, 4, 2 and 2 of them, and
  a level repeats across H200 and RTX PRO 6000 nodes. Rank 0's accuracy at the first step equals the earlier stint's in
  all 28 restarts. In the smoke's resumed run Rank 1 must have read about 17.8.
- *Why it is not the adapter.* DDP overwrites Rank 1's adapter with Rank 0's when it wraps the model. In a two-process
  Trainer run, noise written into Rank 1's adapter right after the load left the resumed losses unchanged. The damage
  from GPU to GPU was never tested (27541640 was cancelled before it started), and 3 of the 7 restarts that came back
  at least twice as high ran on H200 nodes, not on `gr*`.
- *So `6e53e21` leaves the fault in.* The smoke compares two starts, which land in the same state three times in eight,
  and each training start is wrong one time in two. The repair is `export PYTHONHASHSEED=0` in `cell_environment` of the
  cell's `cell.env`. The smoke's limit of 0.005 is also tight for the second step after a restart: 5 of 16 matching
  restarts of the December pass differ by more there (4 of the 5 from one checkpoint), and none of 17 at the first step.
- *What it means for `checkpoint-4864`.* By loss level its 4,864 steps fall into eight stretches, each different from
  the next, so at least 640 steps ran with wrong tables on Rank 1, and 3,584 if the first stretch (steps 1 to 3,072) was
  one of them. The second reading is the more natural one but is not shown: the start after that stretch does not read
  higher on the 24 steps both computed (mean 0.037 against 0.043), as a state new to the adapter should.
- *What it does not explain:* the turns inside a stint at steps 881, 3,165 and 5,142. Rank 0's accuracy falls with the
  first two at once (0.15 at step 884, 0 at step 3,178) and in the validation reading after the third, and the one-card
  pass collapsed at step 193. These are the adapter itself.
- *Not checked:* the real model's loss in each wrong state. One forward pass of the base model on the first rows in each
  of the three states would show it, and which state the first stretch ran in. It needs one card and the user's word.

**Not built.** The full-scale cell of the fork RL (the draw over the training suite, the reading set, the
configs). Decisions 9 and 10. The rule expert's translation (section 9.3).
