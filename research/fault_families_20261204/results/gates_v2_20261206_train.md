# Verification gates: train

Split `train`, seed 20261205, source commit `50973f8724c9576f1dc165e1f4f0681afbfe3630`.  3072 cases drawn in 32 classes, 3064 admitted (2843 of them repaired by the true diagnosis), 8 not admitted.

Three-phase model `machines_impedance_loads`: loads of constant impedance; units with a reactance to the negative sequence, in per unit of 100 MVA: bus 1 0.0602, bus 2 0.1429, bus 3 0.2000, bus 6 0.2000, bus 8 0.2000.  Phasor and spectrum rows: `per_node`.

| gate | result | what was found |
|---|---|---|
| 1. admission | counts | 3064 admitted of 3072 drawn, 2843 solvable |
| 2. views | counts | true object first in its column: faulted line by s0 764 of 764 (100.0%); unbalanced bus by p2 555 of 576 (96.4%); unbalanced bus by p0 558 of 576 (96.9%); source bus by fit 549 of 575 (95.5%) |
| 2b. located bus in the shown table | PASS | 1151 of 1151 buses the true diagnosis names are rows of the table shown at that step |
| 4. prompt size | counts | largest prompt 21276 tokens |
| 5a. disturbance of no size | PASS | largest change 1.1e-09 per unit over 512 cases (limit 1e-08) |
| 5b. columns a disturbance does not touch | PASS | phasors: largest z 2.73 over 19 classes, p 0.69 against shuffled class labels; spectra: largest z 3.06 over 26 classes, p 0.12 against shuffled class labels (fails under 0.01) |
| 5c. classifier on those columns | PASS | phasors: AUC 0.512 against 0.501 +- 0.015 with shuffled labels; spectra: AUC 0.493 against 0.501 +- 0.012 with shuffled labels |
| 5d. one form | PASS | 1 distinct form over 3064 cases |
| 6. coverage | PASS | every line and bus the labels name, and every source bus, has a case |
| 8. splits | PASS | no case, label, corpus or seed shared with dev, test |

`counts`: a gate that reports numbers and has no pass mark.

## 1. Admission and solvable share per class

Refused at the draw: the generator's own admission (the reported model must alarm; with a disturbance the corrected model must still alarm with it and be clean without it).  Not admitted: the true diagnosis repairs every error by the terminal score and the estimate still alarms at the generator's level (chi-square at 0.01, or a normalized residual of 4).  Solvable: the true diagnosis repairs every error; the other admitted cases stay in the suite as failures of every arm.  The environment tests the chi-square at 0.05, so some repaired cases end on an estimate that fails its test; the column counts them.

| class | asked | refused at the draw | drawn | not admitted | admitted | solvable | of these, estimate fails the environment's test at the end | actions of that path (median) | not repaired: what stayed wrong |
|---|---|---|---|---|---|---|---|---|---|
| cb2_dangling | 96 | compound_true_model_not_clean 121, opf_diverged 12, topology_flip_islands_equipment 4 | 96 | 0 | 96 | 96 of 96 (100.0%) | 6 | 5 | none |
| cb2_mixed | 96 | compound_true_model_not_clean 52, opf_diverged 29, topology_flip_islands_equipment 4 | 96 | 0 | 96 | 96 of 96 (100.0%) | 3 | 5 | none |
| cb2_split | 96 | compound_true_model_not_clean 2, opf_diverged 36, topology_flip_islands_equipment 6 | 96 | 0 | 96 | 96 of 96 (100.0%) | 3 | 5 | none |
| cb_harmonic | 96 | compound_true_model_not_clean 26, disturbance_silent_beside_the_errors 8, opf_diverged 1 | 96 | 1 | 95 | 95 of 95 (100.0%) | 2 | 6 | none |
| cb_hif | 96 | compound_not_alarmed_on_reported_model 1, compound_true_model_not_clean 56, disturbance_silent_beside_the_errors 72, opf_diverged 6 | 96 | 0 | 96 | 96 of 96 (100.0%) | 8 | 6 | none |
| cb_unbalance | 96 | compound_not_alarmed_on_reported_model 7, compound_true_model_not_clean 99, disturbance_silent_beside_the_errors 167, opf_diverged 6 | 96 | 0 | 96 | 96 of 96 (100.0%) | 7 | 6 | none |
| control_cb | 96 | compound_not_alarmed_on_reported_model 2, compound_true_model_not_clean 29, opf_diverged 3 | 96 | 0 | 96 | 96 of 96 (100.0%) | 8 | 3 | none |
| control_meter | 96 | none | 96 | 0 | 96 | 96 of 96 (100.0%) | 0 | 3 | none |
| control_rx | 96 | compound_not_alarmed_on_reported_model 14, compound_true_model_not_clean 3 | 96 | 0 | 96 | 84 of 96 (87.5%) | 5 | 3 | line: 12 |
| harmonic | 96 | compound_not_alarmed_on_reported_model 10 | 96 | 0 | 96 | 96 of 96 (100.0%) | 6 | 5 | none |
| hif | 96 | compound_not_alarmed_on_reported_model 114, compound_true_model_not_clean 1 | 96 | 0 | 96 | 96 of 96 (100.0%) | 3 | 5 | none |
| hif_harmonic | 96 | compound_not_alarmed_on_reported_model 2 | 96 | 0 | 96 | 96 of 96 (100.0%) | 6 | 8 | none |
| hif_unbalance | 96 | compound_not_alarmed_on_reported_model 47, compound_true_model_not_clean 1 | 96 | 0 | 96 | 96 of 96 (100.0%) | 6 | 6 | none |
| meter_harmonic | 96 | compound_true_model_not_clean 3, disturbance_silent_beside_the_errors 5 | 96 | 0 | 96 | 96 of 96 (100.0%) | 5 | 6 | none |
| meter_hif | 96 | compound_true_model_not_clean 4, disturbance_silent_beside_the_errors 106 | 96 | 1 | 95 | 95 of 95 (100.0%) | 3 | 6 | none |
| meter_on_rx | 96 | compound_true_model_not_clean 3 | 96 | 0 | 96 | 78 of 96 (81.2%) | 5 | 4 | line: 16; line, meter: 2 |
| meter_rx2 | 96 | compound_true_model_not_clean 2 | 96 | 0 | 96 | 60 of 96 (62.5%) | 3 | 5 | line: 27; line, line: 7; line, meter: 2 |
| meter_unbalance | 96 | compound_true_model_not_clean 4, disturbance_silent_beside_the_errors 150 | 96 | 0 | 96 | 96 of 96 (100.0%) | 7 | 6 | none |
| no_error | 96 | healthy_case_alarms 4 | 96 | 0 | 96 | 96 of 96 (100.0%) | 3 | 2 | none |
| rx2_adjacent | 96 | compound_not_alarmed_on_reported_model 3 | 96 | 2 | 94 | 56 of 94 (59.6%) | 2 | 4 | line, line: 20; line: 18 |
| rx2_distant | 96 | compound_not_alarmed_on_reported_model 2 | 96 | 0 | 96 | 72 of 96 (75.0%) | 4 | 4 | line: 23; line, line: 1 |
| rx_cb_distant | 96 | compound_true_model_not_clean 63, opf_diverged 1 | 96 | 0 | 96 | 85 of 96 (88.5%) | 4 | 4 | line: 11 |
| rx_cb_meter | 96 | compound_true_model_not_clean 32, opf_diverged 2 | 96 | 0 | 96 | 82 of 96 (85.4%) | 5 | 5 | line: 14 |
| rx_cb_same_line | 96 | compound_not_alarmed_on_reported_model 3, compound_true_model_not_clean 54 | 96 | 0 | 96 | 96 of 96 (100.0%) | 2 | 3 | none |
| rx_cb_shared_bus | 96 | compound_not_alarmed_on_reported_model 1, compound_true_model_not_clean 43, opf_diverged 1 | 96 | 1 | 95 | 68 of 95 (71.6%) | 4 | 4 | line: 27 |
| rx_harmonic | 96 | compound_not_alarmed_on_reported_model 4, compound_true_model_not_clean 2, disturbance_silent_beside_the_errors 7 | 96 | 0 | 96 | 87 of 96 (90.6%) | 3 | 6 | line: 9 |
| rx_hif_distant | 96 | compound_not_alarmed_on_reported_model 11, compound_true_model_not_clean 4, disturbance_silent_beside_the_errors 59 | 96 | 2 | 94 | 82 of 94 (87.2%) | 7 | 6 | line: 12 |
| rx_hif_same_line | 96 | compound_true_model_not_clean 2, disturbance_silent_beside_the_errors 86, no_label_fits 232 | 96 | 1 | 95 | 87 of 95 (91.6%) | 10 | 6 | hif: 8 |
| rx_hif_shared_bus | 96 | compound_true_model_not_clean 4, disturbance_silent_beside_the_errors 77, no_label_fits 162 | 96 | 0 | 96 | 95 of 96 (99.0%) | 4 | 6 | line: 1 |
| rx_unbalance | 96 | compound_not_alarmed_on_reported_model 23, compound_true_model_not_clean 3, disturbance_silent_beside_the_errors 148 | 96 | 0 | 96 | 85 of 96 (88.5%) | 4 | 6 | line: 11 |
| unbalance | 96 | compound_not_alarmed_on_reported_model 161, compound_true_model_not_clean 4 | 96 | 0 | 96 | 96 of 96 (100.0%) | 3 | 5 | none |
| unbalance_harmonic | 96 | compound_not_alarmed_on_reported_model 5, compound_true_model_not_clean 1 | 96 | 0 | 96 | 96 of 96 (100.0%) | 2 | 8 | none |

| kind of class | classes | asked | refused at the draw | drawn | not admitted | admitted | solvable |
|---|---|---|---|---|---|---|---|
| errors of v1 only | 14 | 1344 | 527 | 1344 | 3 | 1341 | 1161 of 1341 (86.6%) |
| one disturbance alone | 3 | 288 | 290 | 288 | 0 | 288 | 288 of 288 (100.0%) |
| a disturbance beside a meter error | 3 | 288 | 272 | 288 | 1 | 287 | 287 of 287 (100.0%) |
| a disturbance beside a stale line | 5 | 480 | 824 | 480 | 3 | 477 | 436 of 477 (91.4%) |
| a disturbance beside a breaker error | 3 | 288 | 449 | 288 | 1 | 287 | 287 of 287 (100.0%) |
| two disturbances | 3 | 288 | 56 | 288 | 0 | 288 | 288 of 288 (100.0%) |
| nothing wrong | 1 | 96 | 4 | 96 | 0 | 96 | 96 of 96 (100.0%) |
| all | 32 | 3072 | 2422 | 3072 | 8 | 3064 | 2843 of 3064 (92.8%) |

Three-phase solves: 1248 cases drawn hold a fault or an unbalanced load; 15 of them were solved with the careful iteration of the units' voltage regulation (the default one did not converge): by class cb_hif 11, cb_unbalance 4; by the breaker error beside it CB_6_B1_B2 7, CB_6_T65_B1 8.

Where a disturbance sits against the other error of its case (cases drawn; a bus split and a hanging line end are the two effects of a breaker error):

| class | the other error | relation | drawn | not admitted | admitted | solvable |
|---|---|---|---|---|---|---|
| rx_hif_same_line | stale line | same line | 96 | 1 | 95 | 87 of 95 (91.6%) |
| rx_hif_shared_bus | stale line | shared bus | 96 | 0 | 96 | 95 of 96 (99.0%) |
| rx_hif_distant | stale line | distant | 37 | 1 | 36 | 27 of 36 (75.0%) |
| rx_hif_distant | stale line | one apart | 59 | 1 | 58 | 55 of 58 (94.8%) |
| rx_unbalance | stale line | distant | 48 | 0 | 48 | 42 of 48 (87.5%) |
| rx_unbalance | stale line | one apart | 31 | 0 | 31 | 29 of 31 (93.5%) |
| rx_unbalance | stale line | same bus | 17 | 0 | 17 | 14 of 17 (82.4%) |
| rx_harmonic | stale line | distant | 62 | 0 | 62 | 56 of 62 (90.3%) |
| rx_harmonic | stale line | one apart | 20 | 0 | 20 | 18 of 20 (90.0%) |
| rx_harmonic | stale line | same bus | 14 | 0 | 14 | 13 of 14 (92.9%) |
| cb_hif | bus split | distant | 12 | 0 | 12 | 12 of 12 (100.0%) |
| cb_hif | bus split | one apart | 14 | 0 | 14 | 14 of 14 (100.0%) |
| cb_hif | bus split | shared bus | 10 | 0 | 10 | 10 of 10 (100.0%) |
| cb_hif | dangling line terminal | distant | 32 | 0 | 32 | 32 of 32 (100.0%) |
| cb_hif | dangling line terminal | one apart | 22 | 0 | 22 | 22 of 22 (100.0%) |
| cb_hif | dangling line terminal | shared bus | 6 | 0 | 6 | 6 of 6 (100.0%) |
| cb_unbalance | bus split | distant | 15 | 0 | 15 | 15 of 15 (100.0%) |
| cb_unbalance | bus split | one apart | 5 | 0 | 5 | 5 of 5 (100.0%) |
| cb_unbalance | bus split | same bus | 5 | 0 | 5 | 5 of 5 (100.0%) |
| cb_unbalance | dangling line terminal | distant | 49 | 0 | 49 | 49 of 49 (100.0%) |
| cb_unbalance | dangling line terminal | one apart | 16 | 0 | 16 | 16 of 16 (100.0%) |
| cb_unbalance | dangling line terminal | same bus | 6 | 0 | 6 | 6 of 6 (100.0%) |
| cb_harmonic | bus split | distant | 28 | 0 | 28 | 28 of 28 (100.0%) |
| cb_harmonic | bus split | one apart | 11 | 0 | 11 | 11 of 11 (100.0%) |
| cb_harmonic | bus split | same bus | 3 | 0 | 3 | 3 of 3 (100.0%) |
| cb_harmonic | dangling line terminal | distant | 28 | 0 | 28 | 28 of 28 (100.0%) |
| cb_harmonic | dangling line terminal | one apart | 20 | 1 | 19 | 19 of 19 (100.0%) |
| cb_harmonic | dangling line terminal | same bus | 6 | 0 | 6 | 6 of 6 (100.0%) |

## 2. The true object in each view

Rank 1 means the true object has the extreme value of the column among all objects of the case; ties count against it.  First state of every admitted case that holds the disturbance.

| disturbance | column | cases | rank 1 | rank 2 or 3 | worse | value at the true object (median) | best other object (median) |
|---|---|---|---|---|---|---|---|
| hif | s0 of the line | 764 | 764 of 764 (100.0%) | 0 | 0 | 0.09154 | 0.0002767 |
| hif | largest of sa, sb, sc on the line | 764 | 764 of 764 (100.0%) | 0 | 0 |  |  |
| unbalance | p2 of the bus | 576 | 555 of 576 (96.4%) | 0 | 21 | 0.0001967 | 5.467e-07 |
| unbalance | p0 of the bus | 576 | 558 of 576 (96.9%) | 2 | 16 | 0.0004105 |  |
| unbalance | v2 of the bus | 576 | 548 of 576 (95.1%) | 10 | 18 | 0.01169 |  |
| harmonic | fit of the bus (smallest) | 575 | 549 of 575 (95.5%) | 17 | 9 | 154 | 7.789e+05 |
| harmonic | total of the bus | 575 | 104 of 575 (18.1%) | 74 | 397 |  |  |

The same by class, for the columns that carry the object (rank 1 of cases):

| class | faulted line by s0 | unbalanced bus by p2 | unbalanced bus by p0 | source bus by fit |
|---|---|---|---|---|
| cb_harmonic |  |  |  | 75 of 95 (78.9%) |
| cb_hif | 96 of 96 (100.0%) |  |  |  |
| cb_unbalance |  | 96 of 96 (100.0%) | 96 of 96 (100.0%) |  |
| harmonic |  |  |  | 96 of 96 (100.0%) |
| hif | 96 of 96 (100.0%) |  |  |  |
| hif_harmonic | 96 of 96 (100.0%) |  |  | 96 of 96 (100.0%) |
| hif_unbalance | 96 of 96 (100.0%) | 75 of 96 (78.1%) | 78 of 96 (81.2%) |  |
| meter_harmonic |  |  |  | 96 of 96 (100.0%) |
| meter_hif | 95 of 95 (100.0%) |  |  |  |
| meter_unbalance |  | 96 of 96 (100.0%) | 96 of 96 (100.0%) |  |
| rx_harmonic |  |  |  | 90 of 96 (93.8%) |
| rx_hif_distant | 94 of 94 (100.0%) |  |  |  |
| rx_hif_same_line | 95 of 95 (100.0%) |  |  |  |
| rx_hif_shared_bus | 96 of 96 (100.0%) |  |  |  |
| rx_unbalance |  | 96 of 96 (100.0%) | 96 of 96 (100.0%) |  |
| unbalance |  | 96 of 96 (100.0%) | 96 of 96 (100.0%) |  |
| unbalance_harmonic |  | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 96 of 96 (100.0%) |

Unbalanced bus not first by `p2`: 21 cases ({'hif_unbalance': 21}); 21 of them also hold a fault, and in 3 of these the first bus is an end of the faulted line.  By `p0` the bus is first in 21 of these 21.

Unbalanced bus first by `p2` and by `p0`: 537 of 576 (93.2%); by one of the two: 576 of 576 (100.0%); by neither: 0.

Both tables are drawn on the operator's network model as it stands: a row for every bus of that model, the currents summed over the lines that end on a bus in it, and the spectra's fit through its network.  The true object first in its column at the first state, and after the case's other errors are corrected with the tools (the true corrections of breakers, lines and meters, each as its tool performs it on the readings as they are).  A breaker correction that splits a bus gives the tables a bus more; the load or the source is then looked up on the bus that holds it.

| class | column | cases | first at the first state | first after the corrections | tables with another number of buses after | object on a bus of another number after | corrections that failed |
|---|---|---|---|---|---|---|---|
| cb_harmonic | source bus by fit | 95 | 75 of 95 (78.9%) | 94 of 95 (98.9%) | 42 | 2 | 0 |
| cb_hif | faulted line by s0 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 36 |  | 0 |
| cb_unbalance | unbalanced bus by p2 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 25 | 5 | 0 |
| cb_unbalance | unbalanced bus by p0 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 25 | 5 | 0 |
| meter_harmonic | source bus by fit | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 0 | 0 | 0 |
| meter_hif | faulted line by s0 | 95 | 95 of 95 (100.0%) | 95 of 95 (100.0%) | 0 |  | 0 |
| meter_unbalance | unbalanced bus by p2 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 0 | 0 | 0 |
| meter_unbalance | unbalanced bus by p0 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 0 | 0 | 0 |
| rx_harmonic | source bus by fit | 96 | 90 of 96 (93.8%) | 92 of 96 (95.8%) | 0 | 0 | 28 |
| rx_hif_distant | faulted line by s0 | 94 | 94 of 94 (100.0%) | 94 of 94 (100.0%) | 0 |  | 8 |
| rx_hif_same_line | faulted line by s0 | 95 | 95 of 95 (100.0%) | 95 of 95 (100.0%) | 0 |  | 3 |
| rx_hif_shared_bus | faulted line by s0 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 0 |  | 2 |
| rx_unbalance | unbalanced bus by p2 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 0 | 0 | 12 |
| rx_unbalance | unbalanced bus by p0 | 96 | 96 of 96 (100.0%) | 96 of 96 (100.0%) | 0 | 0 | 12 |

The true diagnosis's own path: 1151 locations of a load or a source.  The bus named is a row of the table shown at that step in 1151; in 7 the load or the source sits on a bus of another number than its planning bus.  Cases that look at a view a second time because a breaker correction changed the buses in between: none; looks left out for lack of actions: 0.

## 3. Does the estimate tell a right location from a wrong one?

Not run for this folder (`--wrong-locations`).

## 4. Prompt size

Characters of the user message (system prompt and tool list are fixed).  The last stage, where the folder has it: the true diagnosis's own actions, its looks included, with the phasors and the spectra shown first and the breakers read at the last version, so that the three views and two versions' tables are in the prompt (the stage before it leaves the breaker table out).

| stage | median | largest | system | tools |
|---|---|---|---|---|
| first | 4717 | 4838 | 4619 to 4619 | 6156 to 6156 |
| both views | 10145 | 10343 | 4619 to 4619 | 6156 to 6156 |
| after true diagnosis with both views | 16154 | 17685 | 4619 to 4619 | 6156 to 6156 |
| end of true diagnosis with every view | 20910 | 25096 | 4619 to 4619 | 6156 to 6156 |

Tokens of the whole rendered prompt (system, tools and user through the chat template; GemmaTokenizer of unsloth/gemma-4-E2B-it), 384 sampled prompts:

| stage | median | largest | characters per token |
|---|---|---|---|
| after true diagnosis with both views | 15923 | 16430 | 1.64 |
| both views | 11453 | 11628 | 1.76 |
| end of true diagnosis with every view | 18645 | 21276 | 1.65 |
| first | 6270 | 6344 | 2.35 |

## 5. Leak audit

Every class is drawn by one generator on one model, and a disturbance enters a case only as the difference of two solves of the case's own true network, laid over its undisturbed state.  So a case can differ from one without the disturbance only by what the disturbance does.  The four checks below test that.

### 5a. A disturbance of no size

512 cases of 32 classes.  On the case's own true network (its stale lines, its breaker error): a fault of a billion per unit at the place of its own fault (a drawn place where it has none), an unbalanced load with equal phase shares, a harmonic source of zero distortion.  Largest change of the undisturbed state, in per unit:

| disturbance of no size | cases solved | substation readings | phasors | spectra | refused (reason: cases) |
|---|---|---|---|---|---|
| hif | 464 | 5.0e-10 | 1.1e-09 | 0.0e+00 | three_phase_model_takes_one_breaker_error: 48 |
| unbalance | 464 | 0.0e+00 | 2.5e-16 | 0.0e+00 | three_phase_model_takes_one_breaker_error: 48 |
| harmonic | 512 | 0.0e+00 | 0.0e+00 | 0.0e+00 | none |

Largest change by kind of class: errors of v1 only 1.1e-09 (224 cases); one disturbance alone 9.8e-10 (48 cases); a disturbance beside a meter error 9.8e-10 (48 cases); a disturbance beside a stale line 9.3e-10 (80 cases); a disturbance beside a breaker error 9.1e-10 (48 cases); two disturbances 9.0e-10 (48 cases); nothing wrong 9.8e-10 (16 cases).

### 5b. The columns a disturbance does not touch

A fault or an unbalanced load shows in the sequence columns of the phasor view and a harmonic source in the spectra view.  In every class without them these columns hold sensor noise alone, so their largest entry per case must be distributed alike in every such class.  Each class is compared with all the other classes of the same reference set (AUC: probability that a case of the class shows the larger value; 0.5 is no difference; z: its distance from 0.5 in standard deviations of two samples of one distribution).  Among some twenty classes the largest z is near 2 by chance, so it is read against the same statistic with the class labels shuffled (2000 times): p is the share of shuffles that give a largest z at least as large.

| view | column | classes compared | cases | smallest AUC (class) | largest AUC (class) | largest abs z | shuffled labels: 95% point | p |
|---|---|---|---|---|---|---|---|---|
| phasors | max_v0 | 19 | 1820 | 0.441 (meter_harmonic) | 0.562 (rx_harmonic) | 2.04 | 2.99 | 0.549 |
| phasors | max_v2 | 19 | 1820 | 0.435 (rx_cb_same_line) | 0.583 (cb_harmonic) | 2.73 | 3.01 | 0.124 |
| phasors | max_p2 | 19 | 1820 | 0.462 (control_meter) | 0.541 (meter_harmonic) | 1.35 | 2.97 | 0.969 |
| phasors | max_p0 | 19 | 1820 | 0.459 (rx_cb_shared_bus) | 0.564 (control_cb) | 2.12 | 3.04 | 0.488 |
| phasors | max_s0 | 19 | 1820 | 0.433 (rx2_distant) | 0.547 (rx_cb_distant) | 2.21 | 2.97 | 0.398 |
| phasors | max_s2 | 19 | 1820 | 0.453 (control_cb) | 0.561 (control_rx) | 2.03 | 2.98 | 0.541 |
| phasors | max_f0 | 19 | 1820 | 0.458 (rx_harmonic) | 0.541 (rx_cb_shared_bus) | 1.40 | 2.96 | 0.966 |
| phasors | max_f2 | 19 | 1820 | 0.437 (control_cb) | 0.579 (rx_cb_distant) | 2.61 | 2.95 | 0.148 |
| phasors | max_t0 | 19 | 1820 | 0.447 (meter_on_rx) | 0.546 (cb2_dangling) | 1.76 | 2.99 | 0.774 |
| phasors | max_t2 | 19 | 1820 | 0.441 (cb2_split) | 0.553 (control_rx) | 1.96 | 2.96 | 0.602 |
| phasors | every column | 19 | 1820 | | | 2.73 | 3.62 | 0.689 |
| spectra | max_total | 26 | 2489 | 0.407 (meter_hif) | 0.578 (meter_rx2) | 3.06 | 3.02 | 0.047 |
| spectra | min_fit | 26 | 2489 | 0.435 (rx_hif_same_line) | 0.565 (hif_unbalance) | 2.17 | 3.12 | 0.547 |
| spectra | max_fit | 26 | 2489 | 0.427 (rx_hif_same_line) | 0.563 (hif_unbalance) | 2.42 | 3.09 | 0.343 |
| spectra | every column | 26 | 2489 | | | 3.06 | 3.29 | 0.118 |

268 class-against-rest comparisons in all: 1 beyond 3 standard deviations, 0 beyond 4.

### 5c. A classifier on those columns

Gradient-boosted classifier, five folds three times: can the columns of a view tell the new classes of its reference set from the `v1` classes?  The last column is the same classifier on the same labels in a shuffled order.

| view | new classes (cases) | v1 classes (cases) | AUC | spread over folds | shuffled labels |
|---|---|---|---|---|---|
| phasors | cb_harmonic, harmonic, meter_harmonic, no_error, rx_harmonic (479) | 1341 | 0.512 | 0.029 | 0.501 +- 0.015 |
| spectra | cb_hif, cb_unbalance, hif, hif_unbalance, meter_hif, meter_unbalance, no_error, rx_hif_distant, rx_hif_same_line, rx_hif_shared_bus, rx_unbalance, unbalance (1148) | 1341 | 0.493 | 0.020 | 0.501 +- 0.012 |

### 5d. One form

Field sets and formats over the 3064 admitted cases: 1 distinct (758667a3cf2a).

## 6. Coverage

Admitted cases per object (object: cases).

- fault: line: 1: 129, 2: 123, 3: 112, 4: 104, 5: 99, 6: 110, 7: 87 (the labels name 7 of them; all have cases)
- fault: phase: a: 269, b: 243, c: 252
- unbalanced load: bus: 2: 18, 3: 120, 4: 67, 5: 13, 6: 43, 9: 78, 10: 54, 11: 19, 12: 25, 13: 68, 14: 71 (the labels name 11 of them; all have cases)
- harmonic source: bus: 2: 54, 3: 51, 4: 55, 5: 51, 9: 48, 10: 75, 11: 65, 12: 57, 13: 56, 14: 63 (the labels name 10 of them; all have cases)
- stale line: 1: 142, 2: 113, 3: 117, 4: 138, 5: 111, 6: 126, 7: 121, 11: 105, 12: 105, 13: 96, 16: 71, 17: 101, 18: 71, 19: 96, 20: 111
- breaker with a hanging line end: 24 breakers, 917 cases
- breaker with a bus split: 10 breakers, 425 cases
- bad meter: kind of reading: flow: 607, injection: 154

Distinct places per class (fault lines, unbalanced buses, source buses):

| class | fault lines | unbalanced buses | source buses |
|---|---|---|---|
| cb_harmonic |  |  | 10 |
| cb_hif | 7 |  |  |
| cb_unbalance |  | 9 |  |
| harmonic |  |  | 10 |
| hif | 7 |  |  |
| hif_harmonic | 7 |  | 10 |
| hif_unbalance | 7 | 11 |  |
| meter_harmonic |  |  | 10 |
| meter_hif | 7 |  |  |
| meter_unbalance |  | 10 |  |
| rx_harmonic |  |  | 10 |
| rx_hif_distant | 7 |  |  |
| rx_hif_same_line | 7 |  |  |
| rx_hif_shared_bus | 7 |  |  |
| rx_unbalance |  | 8 |  |
| unbalance |  | 10 |  |
| unbalance_harmonic |  | 11 | 10 |

Load level per class (the admission selects on it; it must not name the class):

| class | cases | smallest | quartile | median | quartile | largest |
|---|---|---|---|---|---|---|
| cb2_dangling | 96 | 0.801 | 0.962 | 1.036 | 1.145 | 1.247 |
| cb2_mixed | 96 | 0.808 | 0.904 | 0.982 | 1.149 | 1.246 |
| cb2_split | 96 | 0.802 | 0.884 | 0.985 | 1.085 | 1.234 |
| cb_harmonic | 95 | 0.803 | 0.903 | 0.985 | 1.098 | 1.241 |
| cb_hif | 96 | 0.806 | 0.893 | 1.016 | 1.121 | 1.246 |
| cb_unbalance | 96 | 0.809 | 0.913 | 1.086 | 1.163 | 1.247 |
| control_cb | 96 | 0.808 | 0.909 | 0.986 | 1.120 | 1.247 |
| control_meter | 96 | 0.813 | 0.918 | 1.033 | 1.151 | 1.250 |
| control_rx | 96 | 0.802 | 0.923 | 1.044 | 1.136 | 1.247 |
| harmonic | 96 | 0.805 | 0.917 | 1.011 | 1.108 | 1.212 |
| hif | 96 | 0.801 | 0.903 | 0.998 | 1.099 | 1.249 |
| hif_harmonic | 96 | 0.804 | 0.941 | 1.036 | 1.141 | 1.249 |
| hif_unbalance | 96 | 0.801 | 0.905 | 1.011 | 1.112 | 1.246 |
| meter_harmonic | 96 | 0.802 | 0.905 | 1.026 | 1.157 | 1.247 |
| meter_hif | 95 | 0.802 | 0.891 | 1.022 | 1.107 | 1.242 |
| meter_on_rx | 96 | 0.804 | 0.942 | 1.075 | 1.158 | 1.244 |
| meter_rx2 | 96 | 0.802 | 0.928 | 1.026 | 1.136 | 1.250 |
| meter_unbalance | 96 | 0.804 | 0.926 | 1.045 | 1.156 | 1.250 |
| no_error | 96 | 0.802 | 0.919 | 1.013 | 1.102 | 1.247 |
| rx2_adjacent | 94 | 0.803 | 0.910 | 1.028 | 1.164 | 1.248 |
| rx2_distant | 96 | 0.803 | 0.926 | 1.041 | 1.161 | 1.244 |
| rx_cb_distant | 96 | 0.808 | 0.908 | 1.033 | 1.134 | 1.243 |
| rx_cb_meter | 96 | 0.801 | 0.935 | 1.022 | 1.120 | 1.246 |
| rx_cb_same_line | 96 | 0.803 | 0.886 | 1.037 | 1.143 | 1.249 |
| rx_cb_shared_bus | 95 | 0.803 | 0.908 | 1.037 | 1.130 | 1.243 |
| rx_harmonic | 96 | 0.810 | 0.940 | 1.025 | 1.124 | 1.250 |
| rx_hif_distant | 94 | 0.824 | 0.922 | 1.048 | 1.160 | 1.242 |
| rx_hif_same_line | 95 | 0.808 | 0.919 | 1.043 | 1.129 | 1.246 |
| rx_hif_shared_bus | 96 | 0.802 | 0.915 | 1.001 | 1.129 | 1.249 |
| rx_unbalance | 96 | 0.803 | 0.921 | 1.046 | 1.145 | 1.248 |
| unbalance | 96 | 0.802 | 0.892 | 1.013 | 1.157 | 1.249 |
| unbalance_harmonic | 96 | 0.802 | 0.910 | 1.006 | 1.144 | 1.246 |

Load level of a class against all others (AUC, 0.5 is no difference): no class lies beyond 3 standard deviations.

## 7. Orders of the true corrections

Not run for this folder (`--order-sweep`).

## 8. Splits

- against `dev` (dev, seed 20261206, 768 cases drawn): 0 shared scenario ids, 0 shared labels of 964 used here, 0 shared label corpora.
- against `test` (test, seed 20261207, 768 cases drawn): 0 shared scenario ids, 0 shared labels of 964 used here, 0 shared label corpora.

Labels used in this folder (a label is used at most once per class and may appear in several classes): hif: 768 uses of 515 labels; unbalance: 576 uses of 449 labels.

