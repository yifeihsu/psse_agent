# Tables (written by `research/sparse_errors_20261222/report.py`)

## Suite

| class | cases | errors | errors per case | line errors | bad meters | cases by error count | cases drawn | cases refused | elements refused | distinct lines with an error |
|---|---|---|---|---|---|---|---|---|---|---|
| sparse_1 | 300 | 629 | 2.10 | 320 | 309 | 1:115 2:97 3:54 4:18 5:11 6:4 7:1 | 328 | compound_true_model_not_clean 26, sparse_no_element_reaches_target 2 | line:inside_audit_tolerance 184, line:solve_failed 3, line:target_out_of_reach 370 | 123 |
| sparse_2 | 300 | 1114 | 3.71 | 562 | 552 | 1:24 2:68 3:63 4:50 5:52 6:14 7:17 8:7 9:4 10:1 | 326 | compound_true_model_not_clean 16, sparse_no_element_reaches_target 10 | line:inside_audit_tolerance 508, line:target_out_of_reach 608 | 137 |

## Partition at the reported state

|  | sparse_1 | sparse_2 |
|---|---|---|
| cases | 300 | 300 |
| errors | 629 | 1114 |
| clusters | 498 | 689 |
| clusters per case, mean (max) | 1.66 (5) | 2.30 (6) |
| errors the estimate flags on their own element | 629 of 629 (100.0%) | 1112 of 1114 (99.8%) |
| errors some region shows | 629 of 629 (100.0%) | 1114 of 1114 (100.0%) |
| errors alone in their cluster | 369 of 629 (58.7%) | 428 of 1114 (38.4%) |
| clusters holding 1 / 2 / 3 / 4+ errors | 77 / 18 / 5 / 1% | 64 / 21 / 9 / 7% |
| clusters holding no error | 16 (0.053 a case) | 18 (0.060 a case) |
| clusters whose region shows no error | 16 | 17 |
| clusters whose own test alarms | 490 of 498 (98.4%) | 680 of 689 (98.7%) |
| cases with every error alone | 196 of 300 (65.3%) | 100 of 300 (33.3%) |
| cases with no cluster above two errors | 272 of 300 (90.7%) | 204 of 300 (68.0%) |
| cases of two errors or more with every error alone | 81 of 185 (43.8%) | 76 of 276 (27.5%) |
| meters in a region, median / 90th / max | 116 / 266 / 603 | 131 / 304 / 885 |
| regions of at most 256 meters | 89% | 85% |
| characters of a region's tables, median / 90th / max | 4598 / 10034 / 22276 | 5073 / 11657 / 33044 |
| characters of the whole network's tables, median | 40710 | 40715 |
| true line in the top 1 / 3 / 5 of its region, alone | 90 / 99 / 100% of 189 | 92 / 100 / 100% of 189 |
| true line in the top 1 / 3 / 5, cluster shared | 63 / 86 / 93% of 131 | 48 / 75 / 87% of 371 |
| bad meter in the top 1 / 3 / 5 of its region, alone | 100 / 100 / 100% of 180 | 100 / 100 / 100% of 239 |
| bad meter in the top 1 / 3 / 5, cluster shared | 65 / 95 / 99% of 129 | 59 / 91 / 98% of 313 |

By number of errors in the case:

| class | errors | cases | every error alone | no cluster above two errors | clusters per case | largest region, median meters |
|---|---|---|---|---|---|---|
| sparse_1 | 1 | 115 | 115 | 115 | 1.03 | 107 |
| sparse_1 | 2 | 97 | 61 | 97 | 1.69 | 157 |
| sparse_1 | 3 | 54 | 19 | 42 | 2.17 | 220 |
| sparse_1 | 4 | 18 | 1 | 14 | 2.72 | 208 |
| sparse_1 | 5 | 11 | 0 | 3 | 3.09 | 252 |
| sparse_1 | 6 | 4 | 0 | 1 | 3.00 | 306 |
| sparse_1 | 7 | 1 | 0 | 0 | 4.00 | 187 |
| sparse_2 | 1 | 24 | 24 | 24 | 1.00 | 120 |
| sparse_2 | 2 | 68 | 48 | 68 | 1.75 | 159 |
| sparse_2 | 3 | 63 | 18 | 55 | 2.17 | 201 |
| sparse_2 | 4 | 50 | 7 | 28 | 2.60 | 214 |
| sparse_2 | 5 | 52 | 3 | 23 | 3.04 | 250 |
| sparse_2 | 6 | 14 | 0 | 2 | 2.57 | 332 |
| sparse_2 | 7 | 17 | 0 | 4 | 3.47 | 278 |
| sparse_2 | 8 | 7 | 0 | 0 | 2.00 | 513 |
| sparse_2 | 9 | 4 | 0 | 0 | 2.25 | 552 |
| sparse_2 | 10 | 1 | 0 | 0 | 3.00 | 481 |

## Truth-built sequences

| class | pass | cases solved | errors repaired | solved and the estimator passes (0.05) | solved and the estimator passes (0.01) | cases with damage | actions a case |
|---|---|---|---|---|---|---|---|
| sparse_1 | whole network, one fit a line | 286 of 300 (95.3%) | 613 of 629 (97.5%) | 278 of 286 (97.2%) | 285 of 286 (99.7%) | 0 | 2.78 |
| sparse_1 | whole network, second fits | 287 of 300 (95.7%) | 615 of 629 (97.8%) | 279 of 287 (97.2%) | 286 of 287 (99.7%) | 0 | 2.88 |
| sparse_1 | cluster by cluster | 286 of 300 (95.3%) | 614 of 629 (97.6%) | 278 of 286 (97.2%) | 285 of 286 (99.7%) | 0 | 3.80 |
| sparse_2 | whole network, one fit a line | 279 of 300 (93.0%) | 1088 of 1114 (97.7%) | 265 of 279 (95.0%) | 275 of 279 (98.6%) | 0 | 3.79 |
| sparse_2 | whole network, second fits | 281 of 300 (93.7%) | 1092 of 1114 (98.0%) | 267 of 281 (95.0%) | 277 of 281 (98.6%) | 0 | 3.95 |
| sparse_2 | cluster by cluster | 281 of 300 (93.7%) | 1092 of 1114 (98.0%) | 268 of 281 (95.4%) | 278 of 281 (98.9%) | 0 | 5.84 |

Whole network with second fits against cluster by cluster, case by case:

| class | cases | both | whole network only | cluster by cluster only | neither | solved by any pass | episodes a case |
|---|---|---|---|---|---|---|---|
| sparse_1 | 300 | 286 | 1 | 0 | 13 | 287 | 1.70 |
| sparse_2 | 300 | 280 | 1 | 1 | 18 | 282 | 2.33 |

By number of errors in the case:

| class | errors | cases | whole network | with second fits | cluster by cluster | any pass | episodes a case | actions a case (clusters) |
|---|---|---|---|---|---|---|---|---|
| sparse_1 | 1 | 115 | 111 | 111 | 111 | 111 | 1.00 | 2.0 |
| sparse_1 | 2 | 97 | 96 | 96 | 96 | 96 | 1.63 | 3.6 |
| sparse_1 | 3 | 54 | 49 | 50 | 49 | 50 | 2.15 | 5.0 |
| sparse_1 | 4 | 18 | 17 | 17 | 17 | 17 | 2.67 | 6.2 |
| sparse_1 | 5 | 11 | 8 | 8 | 8 | 8 | 5.18 | 12.6 |
| sparse_1 | 6 | 4 | 4 | 4 | 4 | 4 | 2.75 | 7.8 |
| sparse_1 | 7 | 1 | 1 | 1 | 1 | 1 | 4.00 | 10.0 |
| sparse_2 | 1 | 24 | 23 | 23 | 23 | 23 | 1.00 | 2.0 |
| sparse_2 | 2 | 68 | 66 | 66 | 66 | 66 | 1.75 | 3.8 |
| sparse_2 | 3 | 63 | 60 | 60 | 60 | 60 | 2.22 | 5.2 |
| sparse_2 | 4 | 50 | 47 | 48 | 48 | 48 | 2.64 | 6.4 |
| sparse_2 | 5 | 52 | 46 | 47 | 46 | 47 | 3.04 | 7.8 |
| sparse_2 | 6 | 14 | 11 | 11 | 11 | 11 | 2.79 | 8.8 |
| sparse_2 | 7 | 17 | 16 | 16 | 16 | 16 | 3.59 | 9.7 |
| sparse_2 | 8 | 7 | 6 | 6 | 6 | 6 | 2.14 | 8.7 |
| sparse_2 | 9 | 4 | 3 | 3 | 4 | 4 | 2.25 | 9.5 |
| sparse_2 | 10 | 1 | 1 | 1 | 1 | 1 | 3.00 | 9.0 |

Where the cluster-by-cluster loop stopped:

| class | alarm_without_cluster (solved) | episode_limit (solved) | estimator_passes (solved) | every_cluster_worked (solved) |
|---|---|---|---|---|
| sparse_1 | 7 (7) | 1 (0) | 282 (278) | 10 (1) |
| sparse_2 | 10 (9) | 0 (0) | 272 (268) | 18 (4) |

Episodes by the number of unrepaired true errors their region shows.  An episode is counted here when
every error it shows is shown for the first time in the case; the later episodes that show an error again
(a line whose fit did not repair it) are counted in the last column of the first row of their class.

| class | errors shown | episodes | repaired all it shows | and the region then passes its test | region meters, median | actions an episode | other episodes |
|---|---|---|---|---|---|---|---|
| sparse_1 | 1 | 369 | 360 of 369 (97.6%) | 336 of 369 (91.1%) | 104 | 2.02 | 26 again, 1 with no error |
| sparse_1 | 2 | 85 | 82 of 85 (96.5%) | 81 of 85 (95.3%) | 203 | 2.80 |  |
| sparse_1 | 3 | 25 | 23 of 25 (92.0%) | 23 of 25 (92.0%) | 333 | 3.36 |  |
| sparse_1 | 4+ | 3 | 3 of 3 (100.0%) | 2 of 3 (66.7%) | 385 | 5.33 |  |
| sparse_2 | 1 | 428 | 424 of 428 (99.1%) | 403 of 428 (94.2%) | 100 | 2.01 | 22 again, 7 with no error |
| sparse_2 | 2 | 139 | 128 of 139 (92.1%) | 122 of 139 (87.8%) | 180 | 2.81 |  |
| sparse_2 | 3 | 58 | 58 of 58 (100.0%) | 52 of 58 (89.7%) | 264 | 3.50 |  |
| sparse_2 | 4+ | 46 | 42 of 46 (91.3%) | 39 of 46 (84.8%) | 438 | 4.93 |  |

Errors no episode's region ever showed: sparse_1 0 in 0 cases, sparse_2 2 in 1 cases.

