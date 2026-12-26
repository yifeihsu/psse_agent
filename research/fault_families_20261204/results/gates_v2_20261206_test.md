# Verification gates: test

Split `test`, seed 20261207, source commit `50973f8724c9576f1dc165e1f4f0681afbfe3630`.  768 cases drawn in 32 classes, 762 admitted (715 of them repaired by the true diagnosis), 6 not admitted.

Three-phase model `machines_impedance_loads`: loads of constant impedance; units with a reactance to the negative sequence, in per unit of 100 MVA: bus 1 0.0602, bus 2 0.1429, bus 3 0.2000, bus 6 0.2000, bus 8 0.2000.  Phasor and spectrum rows: `per_node`.

| gate | result | what was found |
|---|---|---|
| 1. admission | counts | 762 admitted of 768 drawn, 715 solvable |
| 2. views | counts | true object first in its column: faulted line by s0 191 of 191 (100.0%); unbalanced bus by p2 139 of 143 (97.2%); unbalanced bus by p0 137 of 143 (95.8%); source bus by fit 137 of 144 (95.1%) |
| 2b. located bus in the shown table | PASS | 287 of 287 buses the true diagnosis names are rows of the table shown at that step |
| 4. prompt size | counts | largest prompt 21385 tokens |
| 5a. disturbance of no size | PASS | largest change 1.1e-09 per unit over 768 cases (limit 1e-08) |
| 5b. columns a disturbance does not touch | PASS | phasors: largest z 2.26 over 19 classes, p 0.99 against shuffled class labels; spectra: largest z 2.08 over 26 classes, p 0.87 against shuffled class labels (fails under 0.01) |
| 5c. classifier on those columns | PASS | phasors: AUC 0.486 against 0.500 +- 0.038 with shuffled labels; spectra: AUC 0.485 against 0.498 +- 0.031 with shuffled labels |
| 5d. one form | PASS | 1 distinct form over 762 cases |
| 6. coverage | PASS | every line and bus the labels name, and every source bus, has a case |
| 8. splits | PASS | no case, label, corpus or seed shared with train, dev |

`counts`: a gate that reports numbers and has no pass mark.

## 1. Admission and solvable share per class

Refused at the draw: the generator's own admission (the reported model must alarm; with a disturbance the corrected model must still alarm with it and be clean without it).  Not admitted: the true diagnosis repairs every error by the terminal score and the estimate still alarms at the generator's level (chi-square at 0.01, or a normalized residual of 4).  Solvable: the true diagnosis repairs every error; the other admitted cases stay in the suite as failures of every arm.  The environment tests the chi-square at 0.05, so some repaired cases end on an estimate that fails its test; the column counts them.

| class | asked | refused at the draw | drawn | not admitted | admitted | solvable | of these, estimate fails the environment's test at the end | actions of that path (median) | not repaired: what stayed wrong |
|---|---|---|---|---|---|---|---|---|---|
| cb2_dangling | 24 | compound_true_model_not_clean 24, opf_diverged 1 | 24 | 0 | 24 | 24 of 24 (100.0%) | 3 | 5 | none |
| cb2_mixed | 24 | compound_true_model_not_clean 7, opf_diverged 6, topology_flip_islands_equipment 1 | 24 | 0 | 24 | 24 of 24 (100.0%) | 1 | 5 | none |
| cb2_split | 24 | compound_true_model_not_clean 1, opf_diverged 7 | 24 | 0 | 24 | 24 of 24 (100.0%) | 1 | 5 | none |
| cb_harmonic | 24 | compound_true_model_not_clean 10, disturbance_silent_beside_the_errors 1, opf_diverged 2 | 24 | 0 | 24 | 24 of 24 (100.0%) | 1 | 6 | none |
| cb_hif | 24 | compound_true_model_not_clean 13, disturbance_silent_beside_the_errors 25, opf_diverged 1 | 24 | 0 | 24 | 24 of 24 (100.0%) | 0 | 6 | none |
| cb_unbalance | 24 | compound_true_model_not_clean 25, disturbance_silent_beside_the_errors 46, opf_diverged 3 | 24 | 0 | 24 | 24 of 24 (100.0%) | 2 | 6 | none |
| control_cb | 24 | compound_not_alarmed_on_reported_model 2, compound_true_model_not_clean 11, opf_diverged 6 | 24 | 0 | 24 | 24 of 24 (100.0%) | 2 | 3 | none |
| control_meter | 24 | compound_true_model_not_clean 2 | 24 | 0 | 24 | 24 of 24 (100.0%) | 2 | 3 | none |
| control_rx | 24 | compound_not_alarmed_on_reported_model 3, compound_true_model_not_clean 1 | 24 | 1 | 23 | 23 of 23 (100.0%) | 0 | 3 | none |
| harmonic | 24 | compound_not_alarmed_on_reported_model 1, compound_true_model_not_clean 1 | 24 | 0 | 24 | 24 of 24 (100.0%) | 0 | 5 | none |
| hif | 24 | compound_not_alarmed_on_reported_model 16 | 24 | 0 | 24 | 24 of 24 (100.0%) | 2 | 5 | none |
| hif_harmonic | 24 | compound_true_model_not_clean 1 | 24 | 0 | 24 | 24 of 24 (100.0%) | 2 | 8 | none |
| hif_unbalance | 24 | compound_not_alarmed_on_reported_model 9 | 24 | 0 | 24 | 24 of 24 (100.0%) | 0 | 6 | none |
| meter_harmonic | 24 | disturbance_silent_beside_the_errors 2 | 24 | 0 | 24 | 24 of 24 (100.0%) | 2 | 6 | none |
| meter_hif | 24 | disturbance_silent_beside_the_errors 16 | 24 | 0 | 24 | 24 of 24 (100.0%) | 0 | 6 | none |
| meter_on_rx | 24 | none | 24 | 1 | 23 | 18 of 23 (78.3%) | 1 | 4 | line: 5 |
| meter_rx2 | 24 | none | 24 | 1 | 23 | 16 of 23 (69.6%) | 0 | 5 | line: 6; line, line: 1 |
| meter_unbalance | 24 | compound_true_model_not_clean 1, disturbance_silent_beside_the_errors 57 | 24 | 1 | 23 | 23 of 23 (100.0%) | 1 | 6 | none |
| no_error | 24 | healthy_case_alarms 1 | 24 | 0 | 24 | 24 of 24 (100.0%) | 0 | 2 | none |
| rx2_adjacent | 24 | none | 24 | 1 | 23 | 14 of 23 (60.9%) | 0 | 4 | line: 6; line, line: 3 |
| rx2_distant | 24 | none | 24 | 0 | 24 | 19 of 24 (79.2%) | 0 | 4 | line: 4; line, line: 1 |
| rx_cb_distant | 24 | compound_true_model_not_clean 13 | 24 | 0 | 24 | 21 of 24 (87.5%) | 0 | 4 | line: 3 |
| rx_cb_meter | 24 | compound_true_model_not_clean 13 | 24 | 0 | 24 | 22 of 24 (91.7%) | 4 | 5 | line: 2 |
| rx_cb_same_line | 24 | compound_true_model_not_clean 21 | 24 | 0 | 24 | 24 of 24 (100.0%) | 1 | 3 | none |
| rx_cb_shared_bus | 24 | compound_true_model_not_clean 11 | 24 | 0 | 24 | 22 of 24 (91.7%) | 1 | 4 | line: 2 |
| rx_harmonic | 24 | compound_true_model_not_clean 2, disturbance_silent_beside_the_errors 1 | 24 | 0 | 24 | 21 of 24 (87.5%) | 0 | 6 | line: 3 |
| rx_hif_distant | 24 | compound_not_alarmed_on_reported_model 4, disturbance_silent_beside_the_errors 23 | 24 | 0 | 24 | 20 of 24 (83.3%) | 1 | 6 | line: 4 |
| rx_hif_same_line | 24 | disturbance_silent_beside_the_errors 16, no_label_fits 52 | 24 | 0 | 24 | 24 of 24 (100.0%) | 0 | 6 | none |
| rx_hif_shared_bus | 24 | disturbance_silent_beside_the_errors 28, no_label_fits 46 | 24 | 1 | 23 | 23 of 23 (100.0%) | 3 | 6 | none |
| rx_unbalance | 24 | compound_not_alarmed_on_reported_model 7, compound_true_model_not_clean 4, disturbance_silent_beside_the_errors 45 | 24 | 0 | 24 | 17 of 24 (70.8%) | 0 | 6 | line: 7 |
| unbalance | 24 | compound_not_alarmed_on_reported_model 47, compound_true_model_not_clean 1 | 24 | 0 | 24 | 24 of 24 (100.0%) | 1 | 5 | none |
| unbalance_harmonic | 24 | none | 24 | 0 | 24 | 24 of 24 (100.0%) | 2 | 8 | none |

| kind of class | classes | asked | refused at the draw | drawn | not admitted | admitted | solvable |
|---|---|---|---|---|---|---|---|
| errors of v1 only | 14 | 336 | 130 | 336 | 4 | 332 | 299 of 332 (90.1%) |
| one disturbance alone | 3 | 72 | 66 | 72 | 0 | 72 | 72 of 72 (100.0%) |
| a disturbance beside a meter error | 3 | 72 | 76 | 72 | 1 | 71 | 71 of 71 (100.0%) |
| a disturbance beside a stale line | 5 | 120 | 228 | 120 | 1 | 119 | 105 of 119 (88.2%) |
| a disturbance beside a breaker error | 3 | 72 | 126 | 72 | 0 | 72 | 72 of 72 (100.0%) |
| two disturbances | 3 | 72 | 10 | 72 | 0 | 72 | 72 of 72 (100.0%) |
| nothing wrong | 1 | 24 | 1 | 24 | 0 | 24 | 24 of 24 (100.0%) |
| all | 32 | 768 | 637 | 768 | 6 | 762 | 715 of 762 (93.8%) |

Three-phase solves: 312 cases drawn hold a fault or an unbalanced load; 1 of them were solved with the careful iteration of the units' voltage regulation (the default one did not converge): by class cb_unbalance 1; by the breaker error beside it CB_6_T65_B1 1.

Where a disturbance sits against the other error of its case (cases drawn; a bus split and a hanging line end are the two effects of a breaker error):

| class | the other error | relation | drawn | not admitted | admitted | solvable |
|---|---|---|---|---|---|---|
| rx_hif_same_line | stale line | same line | 24 | 0 | 24 | 24 of 24 (100.0%) |
| rx_hif_shared_bus | stale line | shared bus | 24 | 1 | 23 | 23 of 23 (100.0%) |
| rx_hif_distant | stale line | distant | 8 | 0 | 8 | 6 of 8 (75.0%) |
| rx_hif_distant | stale line | one apart | 16 | 0 | 16 | 14 of 16 (87.5%) |
| rx_unbalance | stale line | distant | 11 | 0 | 11 | 8 of 11 (72.7%) |
| rx_unbalance | stale line | one apart | 7 | 0 | 7 | 5 of 7 (71.4%) |
| rx_unbalance | stale line | same bus | 6 | 0 | 6 | 4 of 6 (66.7%) |
| rx_harmonic | stale line | distant | 11 | 0 | 11 | 9 of 11 (81.8%) |
| rx_harmonic | stale line | one apart | 7 | 0 | 7 | 7 of 7 (100.0%) |
| rx_harmonic | stale line | same bus | 6 | 0 | 6 | 5 of 6 (83.3%) |
| cb_hif | bus split | distant | 1 | 0 | 1 | 1 of 1 (100.0%) |
| cb_hif | bus split | one apart | 3 | 0 | 3 | 3 of 3 (100.0%) |
| cb_hif | bus split | shared bus | 3 | 0 | 3 | 3 of 3 (100.0%) |
| cb_hif | dangling line terminal | distant | 10 | 0 | 10 | 10 of 10 (100.0%) |
| cb_hif | dangling line terminal | one apart | 5 | 0 | 5 | 5 of 5 (100.0%) |
| cb_hif | dangling line terminal | shared bus | 2 | 0 | 2 | 2 of 2 (100.0%) |
| cb_unbalance | bus split | distant | 4 | 0 | 4 | 4 of 4 (100.0%) |
| cb_unbalance | bus split | one apart | 3 | 0 | 3 | 3 of 3 (100.0%) |
| cb_unbalance | dangling line terminal | distant | 13 | 0 | 13 | 13 of 13 (100.0%) |
| cb_unbalance | dangling line terminal | one apart | 2 | 0 | 2 | 2 of 2 (100.0%) |
| cb_unbalance | dangling line terminal | same bus | 2 | 0 | 2 | 2 of 2 (100.0%) |
| cb_harmonic | bus split | distant | 3 | 0 | 3 | 3 of 3 (100.0%) |
| cb_harmonic | bus split | same bus | 2 | 0 | 2 | 2 of 2 (100.0%) |
| cb_harmonic | dangling line terminal | distant | 14 | 0 | 14 | 14 of 14 (100.0%) |
| cb_harmonic | dangling line terminal | one apart | 5 | 0 | 5 | 5 of 5 (100.0%) |

## 2. The true object in each view

Rank 1 means the true object has the extreme value of the column among all objects of the case; ties count against it.  First state of every admitted case that holds the disturbance.

| disturbance | column | cases | rank 1 | rank 2 or 3 | worse | value at the true object (median) | best other object (median) |
|---|---|---|---|---|---|---|---|
| hif | s0 of the line | 191 | 191 of 191 (100.0%) | 0 | 0 | 0.08871 | 0.0002795 |
| hif | largest of sa, sb, sc on the line | 191 | 191 of 191 (100.0%) | 0 | 0 |  |  |
| unbalance | p2 of the bus | 143 | 139 of 143 (97.2%) | 0 | 4 | 0.0001681 | 5.03e-07 |
| unbalance | p0 of the bus | 143 | 137 of 143 (95.8%) | 0 | 6 | 0.0003757 |  |
| unbalance | v2 of the bus | 143 | 136 of 143 (95.1%) | 4 | 3 | 0.01096 |  |
| harmonic | fit of the bus (smallest) | 144 | 137 of 144 (95.1%) | 4 | 3 | 156.1 | 8.725e+05 |
| harmonic | total of the bus | 144 | 24 of 144 (16.7%) | 5 | 115 |  |  |

The same by class, for the columns that carry the object (rank 1 of cases):

| class | faulted line by s0 | unbalanced bus by p2 | unbalanced bus by p0 | source bus by fit |
|---|---|---|---|---|
| cb_harmonic |  |  |  | 20 of 24 (83.3%) |
| cb_hif | 24 of 24 (100.0%) |  |  |  |
| cb_unbalance |  | 24 of 24 (100.0%) | 24 of 24 (100.0%) |  |
| harmonic |  |  |  | 24 of 24 (100.0%) |
| hif | 24 of 24 (100.0%) |  |  |  |
| hif_harmonic | 24 of 24 (100.0%) |  |  | 24 of 24 (100.0%) |
| hif_unbalance | 24 of 24 (100.0%) | 20 of 24 (83.3%) | 18 of 24 (75.0%) |  |
| meter_harmonic |  |  |  | 24 of 24 (100.0%) |
| meter_hif | 24 of 24 (100.0%) |  |  |  |
| meter_unbalance |  | 23 of 23 (100.0%) | 23 of 23 (100.0%) |  |
| rx_harmonic |  |  |  | 21 of 24 (87.5%) |
| rx_hif_distant | 24 of 24 (100.0%) |  |  |  |
| rx_hif_same_line | 24 of 24 (100.0%) |  |  |  |
| rx_hif_shared_bus | 23 of 23 (100.0%) |  |  |  |
| rx_unbalance |  | 24 of 24 (100.0%) | 24 of 24 (100.0%) |  |
| unbalance |  | 24 of 24 (100.0%) | 24 of 24 (100.0%) |  |
| unbalance_harmonic |  | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 24 of 24 (100.0%) |

Unbalanced bus not first by `p2`: 4 cases ({'hif_unbalance': 4}); 4 of them also hold a fault, and in 0 of these the first bus is an end of the faulted line.  By `p0` the bus is first in 2 of these 4.

Unbalanced bus first by `p2` and by `p0`: 135 of 143 (94.4%); by one of the two: 141 of 143 (98.6%); by neither: 2.

Both tables are drawn on the operator's network model as it stands: a row for every bus of that model, the currents summed over the lines that end on a bus in it, and the spectra's fit through its network.  The true object first in its column at the first state, and after the case's other errors are corrected with the tools (the true corrections of breakers, lines and meters, each as its tool performs it on the readings as they are).  A breaker correction that splits a bus gives the tables a bus more; the load or the source is then looked up on the bus that holds it.

| class | column | cases | first at the first state | first after the corrections | tables with another number of buses after | object on a bus of another number after | corrections that failed |
|---|---|---|---|---|---|---|---|
| cb_harmonic | source bus by fit | 24 | 20 of 24 (83.3%) | 24 of 24 (100.0%) | 5 | 0 | 0 |
| cb_hif | faulted line by s0 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 7 |  | 0 |
| cb_unbalance | unbalanced bus by p2 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 7 | 0 | 0 |
| cb_unbalance | unbalanced bus by p0 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 7 | 0 | 0 |
| meter_harmonic | source bus by fit | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 0 | 0 | 0 |
| meter_hif | faulted line by s0 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 0 |  | 0 |
| meter_unbalance | unbalanced bus by p2 | 23 | 23 of 23 (100.0%) | 23 of 23 (100.0%) | 0 | 0 | 0 |
| meter_unbalance | unbalanced bus by p0 | 23 | 23 of 23 (100.0%) | 23 of 23 (100.0%) | 0 | 0 | 0 |
| rx_harmonic | source bus by fit | 24 | 21 of 24 (87.5%) | 23 of 24 (95.8%) | 0 | 0 | 7 |
| rx_hif_distant | faulted line by s0 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 0 |  | 2 |
| rx_hif_same_line | faulted line by s0 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 0 |  | 1 |
| rx_hif_shared_bus | faulted line by s0 | 23 | 23 of 23 (100.0%) | 23 of 23 (100.0%) | 0 |  | 1 |
| rx_unbalance | unbalanced bus by p2 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 0 | 0 | 8 |
| rx_unbalance | unbalanced bus by p0 | 24 | 24 of 24 (100.0%) | 24 of 24 (100.0%) | 0 | 0 | 8 |

The true diagnosis's own path: 287 locations of a load or a source.  The bus named is a row of the table shown at that step in 287; in 0 the load or the source sits on a bus of another number than its planning bus.  Cases that look at a view a second time because a breaker correction changed the buses in between: none; looks left out for lack of actions: 0.

## 3. Does the estimate tell a right location from a wrong one?

Not run for this folder (`--wrong-locations`).

## 4. Prompt size

Characters of the user message (system prompt and tool list are fixed).  The last stage, where the folder has it: the true diagnosis's own actions, its looks included, with the phasors and the spectra shown first and the breakers read at the last version, so that the three views and two versions' tables are in the prompt (the stage before it leaves the breaker table out).

| stage | median | largest | system | tools |
|---|---|---|---|---|
| first | 4718 | 4822 | 4619 to 4619 | 6156 to 6156 |
| both views | 10135 | 10341 | 4619 to 4619 | 6156 to 6156 |
| after true diagnosis with both views | 16156 | 17675 | 4619 to 4619 | 6156 to 6156 |
| end of true diagnosis with every view | 20896 | 25092 | 4619 to 4619 | 6156 to 6156 |

Tokens of the whole rendered prompt (system, tools and user through the chat template; GemmaTokenizer of unsloth/gemma-4-E2B-it), 384 sampled prompts:

| stage | median | largest | characters per token |
|---|---|---|---|
| after true diagnosis with both views | 15929 | 16196 | 1.64 |
| both views | 11445 | 11619 | 1.76 |
| end of true diagnosis with every view | 18634 | 21385 | 1.65 |
| first | 6275 | 6354 | 2.35 |

## 5. Leak audit

Every class is drawn by one generator on one model, and a disturbance enters a case only as the difference of two solves of the case's own true network, laid over its undisturbed state.  So a case can differ from one without the disturbance only by what the disturbance does.  The four checks below test that.

### 5a. A disturbance of no size

768 cases of 32 classes.  On the case's own true network (its stale lines, its breaker error): a fault of a billion per unit at the place of its own fault (a drawn place where it has none), an unbalanced load with equal phase shares, a harmonic source of zero distortion.  Largest change of the undisturbed state, in per unit:

| disturbance of no size | cases solved | substation readings | phasors | spectra | refused (reason: cases) |
|---|---|---|---|---|---|
| hif | 696 | 8.5e-10 | 1.1e-09 | 0.0e+00 | three_phase_model_takes_one_breaker_error: 72 |
| unbalance | 696 | 0.0e+00 | 2.5e-16 | 0.0e+00 | three_phase_model_takes_one_breaker_error: 72 |
| harmonic | 768 | 0.0e+00 | 0.0e+00 | 0.0e+00 | none |

Largest change by kind of class: errors of v1 only 1.0e-09 (336 cases); one disturbance alone 9.4e-10 (72 cases); a disturbance beside a meter error 9.8e-10 (72 cases); a disturbance beside a stale line 9.9e-10 (120 cases); a disturbance beside a breaker error 1.1e-09 (72 cases); two disturbances 9.9e-10 (72 cases); nothing wrong 9.7e-10 (24 cases).

### 5b. The columns a disturbance does not touch

A fault or an unbalanced load shows in the sequence columns of the phasor view and a harmonic source in the spectra view.  In every class without them these columns hold sensor noise alone, so their largest entry per case must be distributed alike in every such class.  Each class is compared with all the other classes of the same reference set (AUC: probability that a case of the class shows the larger value; 0.5 is no difference; z: its distance from 0.5 in standard deviations of two samples of one distribution).  Among some twenty classes the largest z is near 2 by chance, so it is read against the same statistic with the class labels shuffled (2000 times): p is the share of shuffles that give a largest z at least as large.

| view | column | classes compared | cases | smallest AUC (class) | largest AUC (class) | largest abs z | shuffled labels: 95% point | p |
|---|---|---|---|---|---|---|---|---|
| phasors | max_v0 | 19 | 452 | 0.392 (meter_harmonic) | 0.562 (rx_harmonic) | 1.78 | 2.96 | 0.770 |
| phasors | max_v2 | 19 | 452 | 0.408 (rx_cb_shared_bus) | 0.634 (no_error) | 2.21 | 2.92 | 0.392 |
| phasors | max_p2 | 19 | 452 | 0.381 (rx_cb_distant) | 0.623 (rx2_adjacent) | 1.99 | 2.95 | 0.582 |
| phasors | max_p0 | 19 | 452 | 0.360 (meter_rx2) | 0.602 (rx_cb_distant) | 2.26 | 3.01 | 0.350 |
| phasors | max_s0 | 19 | 452 | 0.424 (rx2_distant) | 0.566 (control_rx) | 1.25 | 2.94 | 0.990 |
| phasors | max_s2 | 19 | 452 | 0.369 (rx_cb_distant) | 0.564 (cb2_split) | 2.16 | 2.95 | 0.443 |
| phasors | max_f0 | 19 | 452 | 0.369 (control_rx) | 0.621 (no_error) | 2.12 | 2.96 | 0.484 |
| phasors | max_f2 | 19 | 452 | 0.378 (rx_cb_distant) | 0.625 (meter_rx2) | 2.02 | 2.98 | 0.582 |
| phasors | max_t0 | 19 | 452 | 0.394 (cb2_dangling) | 0.609 (cb_harmonic) | 1.80 | 2.93 | 0.759 |
| phasors | max_t2 | 19 | 452 | 0.396 (rx_cb_shared_bus) | 0.600 (cb2_split) | 1.71 | 2.99 | 0.829 |
| phasors | every column | 19 | 452 | | | 2.26 | 3.59 | 0.989 |
| spectra | max_total | 26 | 618 | 0.372 (meter_rx2) | 0.620 (rx_cb_same_line) | 2.08 | 3.01 | 0.634 |
| spectra | min_fit | 26 | 618 | 0.399 (meter_rx2) | 0.584 (meter_unbalance) | 1.65 | 3.07 | 0.935 |
| spectra | max_fit | 26 | 618 | 0.428 (rx_hif_same_line) | 0.590 (meter_unbalance) | 1.47 | 3.06 | 0.981 |
| spectra | every column | 26 | 618 | | | 2.08 | 3.25 | 0.867 |

268 class-against-rest comparisons in all: 0 beyond 3 standard deviations, 0 beyond 4.

### 5c. A classifier on those columns

Gradient-boosted classifier, five folds three times: can the columns of a view tell the new classes of its reference set from the `v1` classes?  The last column is the same classifier on the same labels in a shuffled order.

| view | new classes (cases) | v1 classes (cases) | AUC | spread over folds | shuffled labels |
|---|---|---|---|---|---|
| phasors | cb_harmonic, harmonic, meter_harmonic, no_error, rx_harmonic (120) | 332 | 0.486 | 0.065 | 0.500 +- 0.038 |
| spectra | cb_hif, cb_unbalance, hif, hif_unbalance, meter_hif, meter_unbalance, no_error, rx_hif_distant, rx_hif_same_line, rx_hif_shared_bus, rx_unbalance, unbalance (286) | 332 | 0.485 | 0.045 | 0.498 +- 0.031 |

### 5d. One form

Field sets and formats over the 762 admitted cases: 1 distinct (758667a3cf2a).

## 6. Coverage

Admitted cases per object (object: cases).

- fault: line: 1: 23, 2: 28, 3: 19, 4: 34, 5: 30, 6: 29, 7: 28 (the labels name 7 of them; all have cases)
- fault: phase: a: 62, b: 64, c: 65
- unbalanced load: bus: 2: 6, 3: 26, 4: 12, 5: 5, 6: 10, 9: 21, 10: 12, 11: 5, 12: 10, 13: 11, 14: 25 (the labels name 11 of them; all have cases)
- harmonic source: bus: 2: 19, 3: 9, 4: 17, 5: 17, 9: 13, 10: 4, 11: 17, 12: 16, 13: 18, 14: 14 (the labels name 10 of them; all have cases)
- stale line: 1: 34, 2: 26, 3: 41, 4: 23, 5: 27, 6: 29, 7: 32, 11: 25, 12: 31, 13: 29, 16: 18, 17: 19, 18: 19, 19: 23, 20: 25
- breaker with a hanging line end: 21 breakers, 238 cases
- breaker with a bus split: 9 breakers, 98 cases
- bad meter: kind of reading: flow: 148, injection: 38

Distinct places per class (fault lines, unbalanced buses, source buses):

| class | fault lines | unbalanced buses | source buses |
|---|---|---|---|
| cb_harmonic |  |  | 8 |
| cb_hif | 7 |  |  |
| cb_unbalance |  | 7 |  |
| harmonic |  |  | 9 |
| hif | 6 |  |  |
| hif_harmonic | 7 |  | 10 |
| hif_unbalance | 7 | 11 |  |
| meter_harmonic |  |  | 10 |
| meter_hif | 7 |  |  |
| meter_unbalance |  | 9 |  |
| rx_harmonic |  |  | 9 |
| rx_hif_distant | 7 |  |  |
| rx_hif_same_line | 7 |  |  |
| rx_hif_shared_bus | 7 |  |  |
| rx_unbalance |  | 9 |  |
| unbalance |  | 8 |  |
| unbalance_harmonic |  | 11 | 10 |

Load level per class (the admission selects on it; it must not name the class):

| class | cases | smallest | quartile | median | quartile | largest |
|---|---|---|---|---|---|---|
| cb2_dangling | 24 | 0.811 | 0.973 | 1.060 | 1.158 | 1.245 |
| cb2_mixed | 24 | 0.810 | 0.884 | 0.974 | 1.105 | 1.200 |
| cb2_split | 24 | 0.812 | 0.919 | 1.015 | 1.064 | 1.217 |
| cb_harmonic | 24 | 0.827 | 0.900 | 0.996 | 1.121 | 1.246 |
| cb_hif | 24 | 0.811 | 0.903 | 0.997 | 1.148 | 1.248 |
| cb_unbalance | 24 | 0.814 | 0.915 | 1.005 | 1.187 | 1.242 |
| control_cb | 24 | 0.813 | 0.916 | 1.003 | 1.070 | 1.225 |
| control_meter | 24 | 0.805 | 0.875 | 0.977 | 1.138 | 1.244 |
| control_rx | 23 | 0.809 | 0.937 | 1.021 | 1.150 | 1.189 |
| harmonic | 24 | 0.810 | 0.897 | 1.016 | 1.094 | 1.220 |
| hif | 24 | 0.840 | 0.922 | 1.074 | 1.168 | 1.248 |
| hif_harmonic | 24 | 0.826 | 0.959 | 1.132 | 1.175 | 1.216 |
| hif_unbalance | 24 | 0.819 | 0.888 | 1.027 | 1.161 | 1.238 |
| meter_harmonic | 24 | 0.809 | 0.886 | 0.989 | 1.115 | 1.240 |
| meter_hif | 24 | 0.818 | 0.966 | 1.031 | 1.143 | 1.247 |
| meter_on_rx | 23 | 0.847 | 0.934 | 0.996 | 1.113 | 1.217 |
| meter_rx2 | 23 | 0.808 | 0.927 | 1.082 | 1.110 | 1.239 |
| meter_unbalance | 23 | 0.818 | 0.970 | 1.006 | 1.143 | 1.249 |
| no_error | 24 | 0.803 | 0.962 | 1.053 | 1.094 | 1.243 |
| rx2_adjacent | 23 | 0.821 | 0.986 | 1.025 | 1.141 | 1.222 |
| rx2_distant | 24 | 0.806 | 0.958 | 1.029 | 1.111 | 1.238 |
| rx_cb_distant | 24 | 0.845 | 1.027 | 1.096 | 1.154 | 1.222 |
| rx_cb_meter | 24 | 0.827 | 0.934 | 1.014 | 1.115 | 1.232 |
| rx_cb_same_line | 24 | 0.801 | 0.908 | 1.050 | 1.135 | 1.244 |
| rx_cb_shared_bus | 24 | 0.833 | 0.898 | 0.996 | 1.150 | 1.236 |
| rx_harmonic | 24 | 0.802 | 0.976 | 1.030 | 1.129 | 1.241 |
| rx_hif_distant | 24 | 0.809 | 0.936 | 1.059 | 1.113 | 1.241 |
| rx_hif_same_line | 24 | 0.842 | 0.914 | 1.049 | 1.156 | 1.245 |
| rx_hif_shared_bus | 23 | 0.809 | 0.874 | 1.034 | 1.078 | 1.243 |
| rx_unbalance | 24 | 0.822 | 0.952 | 1.071 | 1.126 | 1.249 |
| unbalance | 24 | 0.856 | 0.921 | 1.032 | 1.109 | 1.230 |
| unbalance_harmonic | 24 | 0.828 | 0.919 | 0.995 | 1.155 | 1.239 |

Load level of a class against all others (AUC, 0.5 is no difference): no class lies beyond 3 standard deviations.

## 7. Orders of the true corrections

Not run for this folder (`--order-sweep`).

## 8. Splits

- against `train` (train, seed 20261205, 3072 cases drawn): 0 shared scenario ids, 0 shared labels of 263 used here, 0 shared label corpora.
- against `dev` (dev, seed 20261206, 768 cases drawn): 0 shared scenario ids, 0 shared labels of 263 used here, 0 shared label corpora.

Labels used in this folder (a label is used at most once per class and may appear in several classes): hif: 192 uses of 145 labels; unbalance: 144 uses of 118 labels.

