# Fault families and IEEE 118 in the minimal environment: architecture and experiment workplan (2026-12-04)

**Status (2026-12-04, after sign-off): F1 and F2 on IEEE 14 are approved, with the recommendations on
decisions 1 to 5 and no training before the F2 corpora. F1 is built: section 9 holds its record, the
verification gates and what differs from sections 3 and 6 as written. Sections 1 to 8 are the proposal as it
was signed; changes made in the build are marked in place.** Branch
`claude/psse-agent-fault-scalability-4fcd65`, started at `b1c830b` (`claude/minimal-rl-c1-cell-20261129`).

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
9 build record.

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
| F1 | this machine | `v2`: terms on a version, the four actions, the two views, scoring, truth builder, expert translation. Generator: uniform cases, phasors from the true state, references, admission, the stage-1 classes | `v1` prompts and results identical byte for byte; path audit passes; solvable share per class; rank of the true object in each view; prompt size |
| F2 | this machine | New corpora (scan windows for unbalance and harmonic cases, more HIF windows), the stage-2 classes, training, development and test suites | The same gates on the larger suites |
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
  supervised on the new families" should not be promised.
- Risk: the harmonic rows are as sharp as they are because one network model generates the spectra and fits
  them. The paper has to say so.
- Risk: the breaker pairs are unmeasured, and substation telemetry derived from a three-phase solve is new work.
- Risk: the populations are small (section 3.6, item 5); new corpora may change the admitted share and the
  reads of section 3.2.
- Risk: after the generator repair the path audit may still fail for a reason not yet seen; then every case
  must come from one three-phase solve.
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
