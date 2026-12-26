# New error types on IEEE 14: what was measured before any change to the environment (2026-12-04)

**Status: a truth-side study. Nothing in `psse_env/` changed and no cluster action was taken.** It follows the
direction of 2026-12-04: IEEE 14 and the new error types first, IEEE 118 after. The scripts are in
`research/fault_families_20261204/`; they call the repository's own numerical routines and write to a scratch
folder. The design that follows from the numbers is in section 3 of `docs/fault_scalability_workplan_20261204.md`.

"Truth-side" means that every object named below (the faulted line, the unbalanced bus, the source bus, the bad
meter, the stale line) is taken from the labels. These are reads of what the data allow, not proposed rules.

## 1. Answers in short

| Challenge | Answer | Evidence |
|---|---|---|
| Can the unchanged estimator still be the judge once a physical disturbance is accounted for? | Yes, for all three families. What remains is the tests' own false-alarm rate | HIF 123 of 131, unbalance 154 of 162, harmonic source 115 of 120 pass both tests, with chi-square medians at the 95 degrees of freedom |
| Does the estimate tell a right location from a wrong one? | HIF: yes. Unbalance and harmonic source: no | 0 of 3,256 fitted wrong lines or phases pass on HIF cases. The unbalance correction does not depend on the bus. A harmonic fit at a wrong bus still passes for 653 of 1,440 wrong buses |
| Can the bus then be read from the data? | Yes, in one column each | Unbalanced bus: first of 14 by negative-sequence power sent into the network in 162 of 162. Harmonic source: first in the single-source scan in 120 of 120 |
| Do the families get mixed up? | Only if the phase-voltage correction is bundled with the HIF location: then a location on almost any line clears an unbalance case | 3,558 wrong HIF locations in 139 of 162 unbalance cases pass when bundled; with the correction as its own step a named HIF changes the estimate's verdict 3 times in 4,171 |
| Can a meter be repaired beside a disturbance? | Yes, in both orders; better with the disturbance accounted for first | Reading and estimate both right: HIF 123 against 117 of 131, unbalance 154 against 150 of 162, harmonic 113 against 102 of 120 |
| Can a line be fitted beside an HIF? | Yes. On the faulted line itself one fit is not enough; two or three are | Faulted line: 94 of 131 after one fit, 121 after three; a line sharing a bus 120; a line elsewhere 87 (only 64 of those errors are visible at all) |
| Do the present data name the family by anything but physics? | One construction does, and it is repairable in the generator | Phasors of balanced cases are computed from the estimate of the noisy readings, not from the true state: a classifier tells the two generation paths apart at AUC 0.93 on healthy cases, 0.55 once no SCADA reading enters |

Not measured here: a breaker error beside a disturbance, a line fit beside an unbalanced load or a harmonic
source (those cases carry no scans today), two disturbances in one case, and all of it on IEEE 118.

## 2. Population and method

- **Cases.** 724 IEEE 14 cases drawn with the existing generator under `classifier_gated_diagnostics` from the
  tracked `20260923opf` corpora, every window used: 131 HIF, 131 `measurement+hif`, 162 unbalance, 120 harmonic
  source (21 more draws were rejected as not detectable), and as controls 30 no-error, 40 meter, 30 two-meter,
  40 line and 40 breaker cases. Every case carries phase voltages at each bus, phase currents at both ends of
  each line and harmonic voltages at each bus, at one sensor sigma of 1e-4 pu.
- **Line beside an HIF.** 393 cases built from the 131 tracked HIF windows: the operator's model gets one stale R
  or X (a factor between 1.5 and 3, either way) on the faulted line, on a line sharing a bus with it, or on a
  line sharing none. The window's first eight scans serve the line fit. These draws are not admitted by
  visibility, so some line errors are too small to see.
- **Path audit.** 120 healthy windows from a three-phase OpenDSS solve (the generator's control family) and 120
  healthy cases whose phasors are rotated from a balanced state.
- **Estimator.** `NumericalKernel.estimate`, unchanged: chi-square threshold 118.75 at 95 degrees of freedom and
  the largest normalized residual against 4. "Passes" means both tests. On no-error cases 29 of 30 pass.
- **Corrections.** Each is a vector subtracted from the readings before the estimate runs. All are computed from
  the auxiliary data with routines the repository has; `cond.py` only assembles them. No correction touches a
  channel declared exact (the first run without that guard made breaker cases diverge).
  - *Sequence correction* (from the phasors, no object named): `|V_a| - |V_1|` on voltage channels and
    `V_2 I_2* + V_0 I_0*` on power channels, the part of each reading that is not positive-sequence.
  - *Harmonic correction* (from the spectra, no object named): true-RMS minus fundamental on voltage channels and
    the legacy watt/var transducer's reading of the harmonic branch currents on flow channels.
  - *HIF location* (a line and a phase): `two_terminal_hif_estimate` for position and resistance, then
    `balanced_hif_prediction` for the effect of that shunt on every channel.
  - *Harmonic source* (a bus): the transducer's reading of the current injected at that bus, on its two
    injection channels.

## 3. Results

### 3.1 Each family can be cleared from the estimate

Cases that pass both tests:

| Family | As it is | Phase-voltage part | Full sequence correction | RMS part | Full harmonic correction | With the object located |
|---|---|---|---|---|---|---|
| HIF (131) | 0 | 0 | 0 | 0 | 0 | 123 |
| Unbalance (162) | 0 | 138 | 154 | 0 | 0 | 154 |
| Harmonic source (120) | 0 | 0 | 0 | 104 | 113 | 115 |
| No error (30) | 29 | 29 | 29 | 29 | 29 | |
| Meter, two meters, line, breaker (150) | 0 | 0 | 0 | 0 | 0 | |

Chi-square medians: unbalance 256.5, then 95.3; harmonic source 341.0, then 97.0; HIF 208.7, 192.9 after the
sequence correction, 94.6 with the fault's shunt. The cases that still fail sit just above a threshold (HIF:
chi-square 119 to 133 or a largest residual of 4.0 to 4.7), which is what the two tests do to healthy data about
5% of the time. The balanced suites remove such cases at admission; a new suite needs the same step.

Size of the corrections in sigmas of the channel (median and largest over cases): HIF phase-voltage part 4.6
and 17.4; unbalance phase-voltage part 24.6 and 101.6, power part 0.4 and 12.2; harmonic RMS part 25.9 and
88.7, flow part 0.8 and 3.5. On every balanced family each correction is 0.3 sigma or less (sensor noise), and
none changes whether a balanced case passes. The last column adds the term that depends on the object: the
fault's shunt, or the source's injection; an unbalanced bus adds none.

### 3.2 What the estimate judges

- **HIF.** At the true line and phase the two-terminal estimate is accepted in 131 of 131; position error
  0.002 of the line (median; largest 0.033), resistance error 0.03% (largest 0.24%). At every other line and
  phase: 7,729 tried, 3,256 accepted by the fit, **none** makes the estimate pass, including the right line with
  a wrong phase. The meter error of `measurement+hif` stays visible after the location (0 of 131 pass), as it
  should.
- **Unbalance.** The correction is computed from the phasors of the whole network and is the same whichever bus
  is named. The estimate cannot judge the bus.
- **Harmonic source.** With the source at the true bus 115 of 120 pass. With the single-source fit at a wrong
  bus the estimate still passes for 653 of 1,440 wrong buses; 111 of 120 cases have at least one such bus, and
  the chi-square is smallest at the true bus in only 73 of 120. The estimate does not judge the bus.

### 3.3 The phase-voltage correction must not ride on the HIF location

An HIF needs the phase-voltage part: with the shunt alone 77 of 131 pass, with it 122 (123 with the full
sequence correction). The legacy provider therefore applies it together with the fitted shunt. Measured both
ways:

| | Bundled with the HIF location | A step of its own |
|---|---|---|
| HIF cases, true line and phase | 122 of 131 pass | 0 pass after the correction alone, 123 once the shunt is added |
| Unbalance cases | every line and phase named as an HIF: 9,720 tried, 4,171 accepted, **3,558 pass, in 139 of 162 cases** | 154 pass after the correction alone; a named HIF on top changes the verdict in 3 of 4,171 |

Bundled, the estimate appears to confirm an HIF on a line where there is none, because the correction that
comes with the location is the one that clears the unbalance. The fitted resistance of those false locations
has a median of 3,918 pu, a shunt with no effect (a real fault in this corpus is a few pu). As a step of its
own, the correction clears an unbalance case and leaves an HIF case failing until the right line and phase
are named. The reverse confusion does not occur: the sequence correction never clears an HIF case, and neither
correction clears a meter, line or breaker case.

### 3.4 Where the object can be read

| Family | Column | True object is first | Margin |
|---|---|---|---|
| HIF, line | zero-sequence part of the sum of the two terminal currents | 131 of 131 | 0.10 pu (median) against 0.002 on unbalance cases and 0.0002 elsewhere |
| HIF, phase | per-phase deviation of that sum | 131 of 131 | |
| Unbalance | negative-sequence voltage magnitude | 137 of 162 | |
| Unbalance | negative-sequence current leaving the bus | 0 of 162: second in all, behind the reference bus | first in 162 of 162 with the reference bus left out |
| Unbalance | negative-sequence power the bus sends into its lines (signed) | 162 of 162, all 14 buses kept | the next bus sends at most 1/12 of it (median 1/37) |
| Harmonic source | total distortion | 23 of 120 (bus 9 in 96 cases, bus 3 in 24) | |
| Harmonic source | residual of the single-source fit at each bus | 120 of 120 | next bus 641 times worse at least; flat (ratio 1.01) on cases without a source |

Two remarks. The reference bus is an ideal source in the three-phase model: it holds its voltage balanced and
supplies whatever unbalanced current the load draws, so by current or by per-phase power spread it always
comes first. The signed power column has no such artifact, because a source that holds `V_2 = 0` exchanges no
negative-sequence power. And the harmonic scan is this sharp because the generator and the scan share one
harmonic network (lines, transformers and shunts only, current injected at the source only); it is a property
of the simulation, not evidence about a real network. The largest distortion sits at the bus-9 capacitor
whatever the source.

### 3.5 A meter, a line and a disturbance in one case

**Meter.** A gross error of 10 to 30 sigma on one power meter (`measurement+hif` as the generator builds it;
the same overlay drawn here on unbalance and harmonic cases). "Both" means the repaired reading is within the
generator's tolerance of the reading before the error (3·sqrt(2) sigma) and the estimate passes at the end.

| Beside | Cases | True meter has the largest residual: as it is, then with the disturbance accounted for | Disturbance first, then repair: both | Repair first: both |
|---|---|---|---|---|
| HIF | 131 | 128, then 131 | 123 (reading 131, estimate 123) | 117 (reading 126, estimate 118) |
| Unbalance | 162 | 134, then 158 | 154 (reading 162, estimate 154) | 150 (reading 159, estimate 152) |
| Harmonic source | 120 | 90, then 119 | 113 (reading 119, estimate 114) | 102 (reading 111, estimate 103) |

The repair runs on the corrected vector and the physical reading is the repaired value plus the correction at
that meter. The fault's effect at the meter reaches 10.6 sigma, so writing the corrected value back as the
reading would be wrong.

**Line beside an HIF.** "Both" means R and X within the generator's tolerance (`max(0.02, 0.10·max(|R|,|X|))`)
and the estimate passing with the fault's effect recomputed from the corrected model.

| Stale line | Cases | Line error visible once the fault is located | Locate, then fit: both | Fit, then locate: both |
|---|---|---|---|---|
| The faulted line | 131 | 120 | 94 | 109 |
| A line sharing a bus | 131 | 124 | 120 | 117 |
| A line sharing none | 131 | 64 | 87 | 77 |

On the faulted line the first fit is biased either way, because the two-terminal estimate reads the line's own
parameters: after one fit the fault's position is still off by 0.10 of the line (median) when the location came
first and by 0.05 when the fit came first. Repeating the fit, with the fault's effect recomputed from the model
as it then stands, converges:

| Start | After fit 1 | Fit 2 | Fit 3 | Fit 4 |
|---|---|---|---|---|
| Locate first | 94 | 117 | 121 | 121 |
| Fit first | 109 | 120 | 122 | 122 |

That is the level of an HIF alone (122 or 123 of 131); the position error ends at 0.016 (median). In 3 of the
393 cases the conditioned fit did not converge with the stale model.

**Harmonic source with a stale line** (120 cases, the line drawn without admission): the scan still ranks the
source first in 120 of 120 (once almost tied, ratio 1.03); the stale line is first by its multipliers in 44
cases as it is and in 87 once the readings are corrected; the stale line changes the correction itself by
0.05 sigma (median; largest 2.6).

### 3.6 What the present generator does not yet give a new suite

1. **A reference for the terminal score.** `clean_measurements` means "fault removed" on HIF and unbalance
   cases and "noise-free with the distortion" on harmonic ones, and those cases declare no meter tolerance. The
   corpora hold what is needed: the noise-free readings with the disturbance present (`z_clean`), and for a
   meter beside a disturbance the reading before the error, as `measurement+hif` already declares it.
2. **Admission.** A case whose estimate still fails after the true diagnosis (5 to 7% per family here) has to be
   removed or counted apart, as `corrected_configuration_still_anomalous` does for the balanced families.
3. **Scans.** A line fit reads several scans. The HIF windows hold ten, with at least the spread of operating
   points the line family uses (noise-free flows vary by 0.0065 pu from scan to scan, median), but the generator
   drops them under these profiles. The unbalance corpus holds single snapshots and harmonic cases are built
   without scans.
4. **Phasors of balanced cases follow the SCADA noise.** `_attach_true_state_phasors` fits the case's
   `clean_measurements`, which on these families is the noisy vector, so the phasors are the estimate of the
   readings, not the true state. On healthy cases the readings then disagree with the phasors by a sum of
   squares of 96.4 (the estimate's own chi-square, correlation 0.999), against 125.3 for windows from a
   three-phase solve (122 channels of independent noise). A classifier on such features tells the two paths
   apart at AUC 0.93; on features that use no SCADA reading it reaches 0.55, and on the SCADA vector alone it
   does no better than chance. The repair is to rotate from the noise-free state (the corpus rows hold `z_true`).
   SCADA noise itself is at the declared sigma in all three corpora (0.99 to 1.01 by channel type).
5. **A metadata key.** `noise_contract` is present only on cases from a three-phase solve. The phasor and
   current rows themselves have one format across families on IEEE 14.
6. **Populations.** Faults on lines 1 to 7 only, unbalanced loads at 9 buses, harmonic sources at 10. Unchanged
   from the plan's trap 4.

## 4. What this says about the design

Stated here in one place; the plan's section 3 carries it out.

- The estimator stays as it is. Auxiliary data enter as terms subtracted from the readings, kept on the state
  beside the readings, never written into them.
- Two corrections name no object (sequence, harmonic) and one location carries physics of its own (the HIF
  shunt, and for a harmonic source its injection). The phase-voltage part belongs to the first group, not to the
  HIF location.
- A located fault is a standing term recomputed from the model as it stands, so that a later line correction
  moves it, and a line may be fitted more than once.
- The unbalanced bus and the harmonic source are read from a view and confirmed only by the terminal score. A
  view column in which the reference bus always comes first would teach "never bus 1"; the signed power column
  avoids that.
- Order is something to learn, not to prescribe: disturbance first helps a meter repair, fit first helps a
  stale line that is also the faulted one, and that pair needs a second fit.

## 5. Reproduce

All commands from the repository root; `STUDY` is any scratch folder, `F=research/fault_families_20261204`.

```
python $F/build_study_suite.py . $STUDY/study_physical '{"hif":131,"measurement+hif":131,"three_phase_unbalance":162,"harmonic":120}' 20261204
python $F/build_study_suite.py . $STUDY/study_controls '{"no_error":30,"measurement":40,"multi_measurement":30,"parameter":40,"topology":40}' 20261205
python $F/build_study_suite.py . $STUDY/study_opendss_healthy '{"telemetry_no_disturbance":120,"no_error":120}' 20261206
python $F/run_cond.py . $STUDY $STUDY/study_physical/suite.json $STUDY/out/physical_0.jsonl 0 1     # sections 3.1 to 3.4
python $F/run_cond.py . $STUDY $STUDY/study_controls/suite.json $STUDY/out/controls_0.jsonl 0 1
python $F/agg_cond.py $STUDY
python $F/run_pairs.py . $STUDY $STUDY/out/pairs_0.jsonl 0 1 both                                   # meter and line beside an HIF
python $F/agg_pairs.py $STUDY
python $F/run_pairs_iter.py . $STUDY $STUDY/out/iter_0.jsonl 0 1                                    # repeated fits on the faulted line
python $F/agg_pairs_iter.py $STUDY
python $F/run_cross.py . $STUDY $STUDY/out/cross_meter_0.jsonl 0 1 meter                            # also: stale, separate
python $F/agg_cross.py $STUDY
python $F/unbalance_power.py . $STUDY                                                               # the unbalance columns
python $F/leak_audit.py . $STUDY $STUDY/study_opendss_healthy/suite.json                            # the path audit
python $F/phasor_state_check.py . $STUDY $STUDY/study_opendss_healthy/suite.json
python $F/noise_check.py .                                                                          # SCADA noise against the declared sigma
```

The last two arguments of the `run_*` scripts are a shard and a number of shards; the study ran them in up to
six processes (about 1.2 s a case for `run_cond.py`). The aggregates as printed are in
`research/fault_families_20261204/results/`.
