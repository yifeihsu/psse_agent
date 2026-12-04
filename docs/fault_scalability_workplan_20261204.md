# Fault families and IEEE 118 in the minimal environment: architecture and experiment workplan (2026-12-04)

**Status: a proposal for sign-off. Nothing in it is built.** Branch `claude/psse-agent-fault-scalability-4fcd65`,
started at `b1c830b` (`claude/minimal-rl-c1-cell-20261129`). The audit behind it was read-only. The measurements of
section 2.4 ran existing code on stored suites on this machine and wrote to a scratch folder only. No cluster
action was taken; the worktree `c1-cell-20261129` and `/scratch/yx3882/minimal_rl_20261128` were not touched.

Sections: 1 constraints, 2 audit, 3 design for the fault families, 4 design for IEEE 118, 5 experiments,
6 phases and cost, 7 decisions that need a word, 8 what RL is expected to learn and the risks.

## 1. What is asked, and what binds it

Two extensions of `psse_env/minimal` (contract `minimal_env_v1`) and of its one-step-fork RL:

- **A, fault families.** High-impedance faults (HIF), three-phase unbalance and harmonic sources, alone and
  together with the three families the environment has (topology, line parameters, measurements).
- **B, scale.** IEEE 118: zero-shot transfer of the IEEE 14 adapters, adaptation on IEEE 118, the rule expert as
  the baseline.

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

How readable they are (truth-side read of the raw tables):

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
   bus-9 capacitor. A learner shown phasors and spectra will find features of this kind first.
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

## 3. Design for the fault families (contract `minimal_env_v2`)

`v2` is a superset. `v1` stays byte for byte what it is, so the live cell, the stored results and the existing
adapters are unaffected. The tool list is fixed by a run's configuration and is the same on every case.

### 3.1 Actions

Three new actions, one per physical family. Each changes the state, makes a version and can be undone.

| Action | Arguments | What the kernel does |
|---|---|---|
| `locate_hif` | `line`, `phase` (a, b, c) | Two-terminal estimate on that line and phase; records the location; from then on the estimate subtracts the fitted fault's effect from the measurements |
| `locate_unbalance` | `bus` | Records the location; the estimate reads positive-sequence voltage magnitudes in place of phase-a ones |
| `locate_harmonic_source` | `bus` | Single-source fit at that bus; records the location; the estimate reads fundamental values in place of true-RMS ones |

Refusals stay the six form codes: wrong type or value, unknown object, the same location already recorded, the
numerical tool failing (for example a fault position outside the line). No action requires a view to have been
looked at or any quantity to exceed any level. `finish` keeps its two outcomes.

Why three tools and not one with a `kind` argument: the forks force every other tool at every state, so three
tools make the forks try each family at each state. That is the exploration the frozen student lacked on IEEE 118
(it never asked for spectra: harmonic 0 of 16). The price is three more branches per state (section 4.3).

### 3.2 Views

Two views join `estimate` and `breakers`. Both are complete tables of fixed transforms of the measurements: no
threshold, no flag, no candidate list, no row left out (on IEEE 118 paged as in section 4.1). Neither is shown
unless asked for; once asked for it stays in the prompt, since measurements do not change.

- `phasors`. Per bus: the three phase magnitudes and the zero-, positive- and negative-sequence magnitudes. Per
  line: for each phase the magnitude of the sum of the two terminal currents, and the sequence magnitudes at each
  terminal. No angle is printed, and none of these quantities depends on the angle reference.
- `spectra`. Per bus: the magnitude at each order, the total, and the residual of the single-source fit with the
  source at that bus (the scan's output for every bus, which is what locates a source; the raw magnitudes do not).

Measured on IEEE 14 in the environment's number format (six significant digits): 2,900 tokens for `phasors` and
1,300 for `spectra`, so a prompt with both shown grows from about 8,700 to about 12,900 tokens. The forks give each
view as a whole call, as they do the outcomes of `finish`; a model-written forced `inspect` would only explore
the view the model already prefers.

### 3.3 What can be conditioned, and what is only named

| Family | Conditioning in the loop | Does the estimate judge the named object? | Scored at the end |
|---|---|---|---|
| HIF | Yes, and it exists: the effect of the fitted fault on every channel | Yes: a wrong line or phase fits badly and leaves the footprint | line and phase |
| Unbalance | Voltage channel only (phase-a to positive-sequence), from the phasors; the helper exists | No: the correction is the same whichever bus is named | bus |
| Harmonic source | Voltage channel from the spectra; the harmonic power in P and Q from the fit at the named bus is new work and may be below the noise | Hardly | bus |

So an HIF behaves like a correction: the model can try, read the new estimate and undo. An unbalance or a harmonic
source is cleared from the estimate by its action, so that a meter, line or breaker error beside it can be
repaired, but the bus itself is judged only by the terminal score. The model has to read it from the view.

New numerical work, all in the kernel: (a) line and breaker corrections on a conditioned state (the multi-scan
line fit must subtract the effect scan by scan); (b) the meter repair on a conditioned state without the legacy
candidate filter, writing back the physical reading; (c) the harmonic correction of the RMS channels. Conditioning
is kept as a term on the version, never as an edit of the line table, so the object-level audit of lines, meters
and breakers is unchanged.

### 3.4 Scoring

One terminal score for every family, no intermediate term:

- A physical disturbance counts as handled when the final state's located set holds its object: line and phase,
  or bus. Exact match.
- A location with no true disturbance behind it is damage, at the weight of a damaged healthy object (0.25 each,
  0.5 in all).
- `solved` is every true error repaired or located and nothing damaged. The reward formula does not change.
- The fault's position and resistance come from the kernel's fit, not from the model. They are reported per case
  and not scored. The legacy audit, with its 0.15 tolerance on position, stays as the second read-out it is today.
- A case with no error is repaired by `finish` alone; anything else is damage or cost. IEEE 118 makes this class
  necessary (trap 6).

### 3.5 Truth-built sequences, demonstrations, rule expert

- `truth.py` gains the three locate actions with the true object. The order search it already has (up to six
  orders, the first that ends repaired) decides whether a location has to come before a repair. Which order
  works, per class, is a result to report.
- Demonstrations look at a view once, before the first location that needs it, and never on a case without a
  physical disturbance. **That is the truth deciding when to look.** In the admitted suites the estimate carries a
  footprint the student can read (section 2.4), but a supervised student may still look too rarely, above all on
  IEEE 118, where the footprints differ. Teaching the look is left to the forks. A uniform opening look would be a
  hand rule taught through demonstrations, and I do not propose it.
- The rule expert runs under its own profile on the same roots and its episodes are translated mechanically:
  accepted explanations become locate actions. They are replayed in the minimal environment and scored by the same
  function. Its legacy-audit count is reported beside it, since hand-offs it was credited for earn nothing here,
  and on the new pairs it fails by construction (trap 8).

### 3.6 Suites and identifiability

1. **Uniform cases.** Every case carries eight scans, phase voltages, both-end currents and spectra at one sigma,
   in one format and one angle reference, and no family-only field. On IEEE 14 also the substation telemetry.
2. **One source for the physical layer, or a proven equivalence.** Either every case's phasors come from the same
   three-phase solve (with or without a disturbance), or the present mixture stays and a leak audit shows that a
   classifier fed only the auxiliary tables cannot tell healthy corpus rows from synthesized ones. The audit is a
   gate either way.
3. **New corpora.** More HIF windows over every line the admission allows, more unbalance buses, eight scans per
   window on both systems. Before they are built, the generator model of the three-phase network is reviewed
   (the negative-sequence background of trap 3). OpenDSS runs on this machine (`opendssdirect` 0.9.4).
4. **Composition.** A meter error is an overlay on the measurements, a line or breaker error an edit of the
   operator's model; neither changes the physics, so both compose with a stored physical window that has the
   scans. Two physical disturbances in one case need a joint simulation and are left out at first.
5. **Admission.** Each atom alone at an effect ratio of at least 1.5, as the bus-branch compounds are admitted
   today. Disturbances that are silent in SCADA are outside the main suites.
6. **Classes.** Controls for each of the six atoms and a no-error class; the requested pairs `meter+hif`,
   `rx+hif`, `cb+unbalance` (IEEE 14), `meter+harmonic`; and `meter+unbalance`, `rx+unbalance`, `rx+harmonic`,
   `cb+hif` (IEEE 14). Pairs on the same object (a meter or a line error on the faulted line) form classes of
   their own and are reported even if they turn out unsolvable.
7. **Verification.** The truth pass in the `v2` environment gives the solvable share per class, which is the
   denominator of every later table. Two more reads: how often a location on a neighbouring line or bus also
   clears the estimate, and the rank of the true object in each view.
8. **Splits.** Training, development and a test suite that is read once. Physical windows are split by window, so
   that none appears on both sides.

## 4. Design for IEEE 118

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

The `v2` tool set raises the branches per state from 6.3 to about 10 (three locate tools, two views), so fork
time per case grows by about half to three quarters on either system.

## 5. Experiments

Every count is against the cases a truth-built sequence repairs, with the full suite's count beside it.
Comparisons are paired on the same roots.

| Arm | Contract | Trained on | Evaluated on | Question |
|---|---|---|---|---|
| Truth-built sequences | both | | every suite | solvable set |
| Rule expert, translated | both | | every suite | baseline on the same roots and score |
| Supervised IEEE 14 adapter (198) | v1, paged | IEEE 14 | IEEE 118, six classes | zero-shot |
| Fork RL IEEE 14 adapter (215) | v1, paged | IEEE 14 | the same | zero-shot |
| The same adapter, whole tables | v1 | | a subset | what paging changes |
| Supervised on IEEE 118 | v1, paged | 1,250 IEEE 118 cases | IEEE 118 and IEEE 14 | adaptation, and its cost on IEEE 14 |
| Fork RL on IEEE 118 | v1, paged | the same | the same | adaptation |
| Supervised, all families | v2 | new IEEE 14 suite | new IEEE 14 suite; the old 300 | families |
| Fork RL, all families | v2 | the same | the same | families |
| All-family adapter, zero-shot | v2, paged | | new IEEE 118 suite | families and scale |
| Supervised and fork RL on IEEE 118 | v2, paged | new IEEE 118 suite | the same | adaptation |

The old 300 development cases have 19 stored evaluations, so the paper's final rows come from test suites read
once. The two 625-case IEEE 118 draws serve as development and test for the scale study.

## 6. Phases, gates and cost

| Phase | Where | Content | Gate before the next |
|---|---|---|---|
| 0 | this machine | Paged observation and `inspect` arguments; line-fit setting and result cache; truth pass and expert replay on IEEE 118 | IEEE 14 prompts identical byte for byte; IEEE 118 prompts under 16,000 tokens; solvable set per class |
| 1 | cluster | Zero-shot rows on IEEE 118, with truth and expert | A read that decides where adaptation starts |
| 2 | cluster | Supervised and fork RL adaptation on IEEE 118 | |
| 3 | this machine, beside 1 and 2 | `v2`: views, locate actions, kernel conditioning, scoring, truth builder, expert translation; corpora and suites for IEEE 14 | Leak audit passes; solvable share per class; no change to `v1` |
| 4 | cluster | Supervised and fork RL on IEEE 14, all families | On the old cases, paired, not worse than the adapter at 215 |
| 5 | both | IEEE 118 corpora with eight scans, suites, zero-shot and adaptation under `v2`; the line-status family | |
| 6 | cluster | Test suites, once | |

Card time, from the recorded rates (my arithmetic): evaluation 1.6 card-hours per 300 cases; the supervised pass
50 for 14,823 rows; a fork RL arm of nine iterations 72.

| Item | Card-hours |
|---|---|
| Phase 1: three zero-shot rows on 625 cases, one whole-table reference | about 25 |
| Phase 2: supervised (about 15) and one fork RL arm (about 95) on IEEE 118 | about 110 |
| Phase 4: supervised (45 to 90) and one fork RL arm (115 to 130), all families | 160 to 220 |
| Phase 5: zero-shot and one adaptation arm on IEEE 118, all families | 110 to 140 |
| Phase 6 | about 30 |

About 450 to 550 card-hours for one arm of each kind; repeats and seeds come on top. A new cluster directory and
read-only copies of two adapter folders are needed from phase 1. One of them lies inside the protected directory,
so that copy needs its own word.

## 7. Decisions that need a word

Each is stated with what I recommend and the alternative.

1. **Physical disturbances as actions.** Three reversible locate actions with conditioning, `finish` unchanged.
   Alternative: a diagnosis inside `finish`, which gives no conditioning and cannot be forked as whole calls.
2. **Views.** `phasors` and `spectra` as complete tables of fixed transforms, the single-source scan included.
   Alternative: raw phasors and spectra only, which leaves the sum of two phasors to the model and a harmonic
   source that cannot be read.
3. **Looking.** No gate; a look costs one action; demonstrations look only before a location; forks enumerate the
   views. Alternatives: a higher price for a look, or a uniform opening look in the demonstrations.
4. **Scoring.** Exact line and phase, exact bus; a false location is damage; position and resistance reported, not
   scored; the rule expert translated under the same score, with its legacy count beside it.
5. **Suites.** Uniform cases, new corpora, the leak audit as a gate, the class list of section 3.6, admission at
   the effect floor. To settle: one physical source for every case, or the present mixture with the audit.
6. **Paging.** Pages of 16, 24 and 128 in the stated order, byte-identical on IEEE 14, in spite of the direction
   of 2026-11-15. Alternative: whole tables.
7. **Line status on IEEE 118.** Build the family in phase 5. Alternative: leave topology out of the IEEE 118
   claims.
8. **Order of work.** Scale first under `v1` (phases 0 to 2), families beside it (phase 3).
9. **Throughput defaults.** The sparse line-fit setting, the result cache, the per-state bound.
10. **Cluster.** A new directory for this phase and copies of the two adapters, one of them out of the protected
    directory. Nothing is asked for now; phase 0 needs no cluster.

## 8. What RL is expected to learn, and the risks

- **When to look.** Supervised training cannot teach it where the footprint differs from IEEE 14's; the forks can.
- **Which object, when the estimate does not judge it.** The unbalance bus and the harmonic source are read from a
  table and confirmed only by the terminal score.
- **When to stop on a healthy case that fails the tests.** 8.5% of healthy IEEE 118 snapshots do.
- **Location before or after repair** in a pair.
- Risk: the conditioned line fit may not separate a line error from a fault on the same or a neighbouring line.
  Those classes are reported as they come out.
- Risk: the leak audit may fail for the mixed sources; then every case must come from one three-phase solve, which
  also means deriving the IEEE 14 substation telemetry from that solve.
- Risk: zero-shot on IEEE 118 may be low for reasons of format (a page header and non-contiguous bus numbers the
  adapters never saw). The whole-table arm and the first adaptation steps tell format from substance.
