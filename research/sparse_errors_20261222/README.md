# Sparse errors on IEEE 118: suite, clusters and truth-built sequences (step 1, 2026-12-22)

The question was whether a larger system can be handled by first grouping what the estimate flags into
clusters and then running the existing diagnosis on one cluster at a time. This folder is the first step:
no model, no GPU, nothing on the cluster. It builds

1. a suite of IEEE 118 cases in which the number of errors is itself drawn (1 and 2 errors per hundred
   branches on average, 300 cases each);
2. the cluster partition and a view of the minimal environment that shows one cluster's region in the place
   of the whole network (`psse_env/minimal/clusters.py`);
3. a check of the partition on the suite's real solves;
4. truth-built sequences on the whole network and cluster by cluster, which give the solvable ceiling.

Section 3 has the results. Section 4 lists the choices that are mine and the points where the design departs
from earlier decisions. Section 5 says what is not covered.

| File | What it does |
|---|---|
| `generator.py` | `SparseErrorGenerator`: the variable-count draw on top of the compound study's bus-branch root (the base generator is not edited) |
| `build_suite.py` | Builds the suites in shards, in the folder layout `research.minimal_env.suites` reads |
| `partition_audit.py` | Per case at the reported state: clusters, each cluster's test, and where every injected error fell |
| `cluster_truth.py` | The truth-built passes: whole network, whole network with second fits, cluster by cluster; `--stamp-from` records the first as `truth_pass` in the suite |
| `report.py` | The tables of `results/tables.md` from the stored outputs |
| `test_sparse_errors.py` | Tests on small IEEE 14 cases (the same code path) |
| `results/` | `tables.md`, the suite's manifest and the two summaries, as produced on 2026-12-22 |
| `psse_env/minimal/clusters.py`, `test_clusters.py` | The partition, the regional test and `RegionDiagnosisEnv` |

The truth enters as it does everywhere else in the minimal environment: offline, to draw and admit a case, to
score, and to choose the corrections of a truth-built sequence. The partition and the region view read one
estimate's tables and nothing else.

## 1. The suite

`python -m research.sparse_errors_20261222.build_suite --output-dir output/sparse_errors_20261222/suite --system case118 --densities 1 2 --roots 300 --seed 20261222 --shards 14 --workers 28`
(18 minutes on 28 processes; `output/` is not tracked, the seed rebuilds it; the manifest's `source_commit` is
the branch's base, because the suite was built before this code was committed).

A case is drawn as follows.

- **How many errors.** N is Poisson with mean density x 186 / 100 (1.86 and 3.72), redrawn until it is between
  1 and 10.
- **Which kind.** A bad meter or a line whose R and X are wrong, with equal chance. There is no line-status
  error in this version (IEEE 118 has no breaker model here).
- **Where.** Uniform over the eligible elements, distinct, with no placement rule: two errors may share a bus,
  and a bad meter may sit on a line whose parameters are wrong. A bad meter is a P or Q injection or flow.
- **How large.** Each error gets a target effect ratio drawn log-uniform between 1.5 and 20 (the
  effect-targeted band), and its size is fitted until the error alone, without noise, has that ratio within 2%.
  The target is drawn once per error; when an element cannot reach it, another element is drawn (up to 12).
- Everything after the draw is the compound study's bus-branch case unchanged: the true network's own AC OPF,
  one noise draw, eight scans, the reported model must alarm and the true model must not.

| | 1 per 100 branches (`sparse_1`) | 2 per 100 branches (`sparse_2`) |
|---|---|---|
| cases | 300 | 300 |
| errors | 629 (2.10 a case) | 1,114 (3.71 a case) |
| line errors / bad meters | 320 / 309 | 562 / 552 |
| cases with 1 / 2 / 3 / 4 / 5 / 6+ errors | 115 / 97 / 54 / 18 / 11 / 5 | 24 / 68 / 63 / 50 / 52 / 43 |
| cases drawn to get 300 | 328 | 326 |
| cases refused: true model alarms on its own noise | 26 | 16 |
| cases refused: no element reaches an error's target | 2 | 10 |

Three things in the draw are worth knowing before reading any result.

**Most drawn lines are refused.** Of 2,555 line draws, 882 were accepted (35%), 978 could not reach their
target with R and X factors between 0.1 and 5, and 692 would have left a line error inside the audit's own
tolerance (next paragraph); 3 did not solve. The lines that carry errors are therefore a selected subset: 146
of the 186 lines carry an error somewhere in the 600 cases. No meter was refused.

**The audit's line tolerance is one number per case.** A line counts as repaired when its R and X are within
max(0.02, 10% of the larger of |R| and |X|) of the truth, and the audit takes the largest such tolerance over
the case's line errors for all of them. A small line error beside a large line is then "repaired" before
anything is corrected. In the stored suites this is 72 of 1,025 line errors on IEEE 118 (2026-10-29), with 7 of
625 cases in which every line error starts inside the tolerance, and 61 of 1,025 on the IEEE 14 bus-branch
suite (no such case). This generator refuses a line that would put any line error of the case inside the
case's tolerance, so here a repaired line is always a corrected line.

**Sixteen meter rows show no residual.** The estimate's table prints no residual for the P and Q injection
at a bus with no load, shunt or generator: it calls those rows structural. On IEEE 118 these are buses 9, 30,
38, 63, 64, 68, 71 and 81. The estimator of the bus-branch suites still weights the same rows as ordinary
noisy meters, so a bad meter drawn there could not be seen on its own row. The first build of this suite put
19 of 861 bad meters there; the generator now leaves those rows out, and the suite was rebuilt. The stored
IEEE 118 compound suite of 2026-10-29 has one such meter (1 of 326). Whether these rows should be exact
constraints on IEEE 118, as on the IEEE 14 node-breaker model, is not decided here.

## 2. Clusters, regions and the regional test

`psse_env/minimal/clusters.py`. The constants are those of the October separability probe
(`research/compound_errors/sparse_probe.py`); nothing was tuned on this suite.

- A **flag** is a meter whose normalized residual is at least 4 in size, or a line whose normalized multiplier
  (the larger of the R and the X one) is at least 4.
- A flag touches the bus of its meter or the two ends of its line. Two flags are **linked** when a bus of one is
  within one branch of a bus of the other. A **cluster** is a connected set of flags.
- A cluster's **region** is the buses its flags touch plus every bus one branch away, the lines with both ends
  among those buses, and the meters on those buses and lines.
- The region's **test** is the chi-square test read on the region's meters only: the whitened residual energy
  on those rows against a threshold from the first two moments of the matching block of the residual
  projector. On the whole network it is the ordinary test (checked: same energy, degrees of freedom and
  threshold).

`RegionDiagnosisEnv` is the minimal environment with one change: every version's tables are cut to the
region's rows, and the region's test stands where the whole network's stood. The six actions, their checks
and what they change are untouched, the prompt is produced by the same code, and a correction acts on the
whole network. The region is fixed when the episode opens. An episode can open at the state an earlier one
left, which is how a case is worked one cluster after another.

A region is a window on the whole network's estimate, not a network of its own. At its edge a bus's injection
includes flows on lines the region does not show.

## 3. Results

All numbers are from the suite of section 1; `results/tables.md` has every table.

### 3.1 The partition on real solves

One estimate per case at the reported state (84 seconds for the 600 cases on 28 processes).

| | 1 per 100 branches | 2 per 100 branches | October probe (linearized), 1 / 2 |
|---|---|---|---|
| clusters a case, mean (most) | 1.66 (5) | 2.30 (6) | |
| errors the estimate flags on their own element | 629 of 629 | 1,112 of 1,114 | 99.9 to 100% |
| errors some region shows | 629 of 629 | 1,114 of 1,114 | |
| errors alone in their cluster | 369 of 629 (58.7%) | 428 of 1,114 (38.4%) | 59% / 35% with noise |
| clusters holding 1 / 2 / 3 / 4+ errors | 77 / 18 / 5 / 1% | 64 / 21 / 9 / 7% | 79 / 16 / 4 / 1 and 63 / 19 / 10 / 8 |
| clusters holding no error | 16 (0.053 a case) | 18 (0.060 a case) | 0.059 / 0.053 a solve |
| cases with every error alone | 196 of 300 (65.3%) | 100 of 300 (33.3%) | |
| cases with no cluster above two errors | 272 of 300 (90.7%) | 204 of 300 (68.0%) | 91% / 61% |
| meters in a region: median / 90th percentile / largest | 116 / 266 / 603 | 131 / 304 / 885 | median 116 / 132 |
| regions of at most 256 meters | 89% | 85% | 90% / 83% |
| true line first / in the top 3 / in the top 5 of its region, error alone | 90 / 99 / 100% | 92 / 100 / 100% | 88 to 90 / 100 / 100 |
| the same, cluster shared with other errors | 63 / 86 / 93% | 48 / 75 / 87% | 51 / 82 / 93 and 40 / 72 / 85 |
| bad meter first / top 3 / top 5, error alone | 100 / 100 / 100% | 100 / 100 / 100% | |
| the same, cluster shared | 65 / 95 / 99% | 59 / 91 / 98% | |

The real nonlinear solves agree with the October probe's linearized estimates on every line where both exist.
(The probe also drew line-status errors and clipped a zero count to one, so the two populations are close, not
identical.)

What it means for working cluster by cluster:

- **Nothing falls outside.** Every one of the 1,743 errors lies in some cluster's region, and all but two are
  flagged on their own element.
- **Separation depends on the number of errors, as expected.** Two errors are in two clusters in 109 of 165
  cases. Three are all apart in 37 of 117. From five errors on, a case almost never separates fully (3 of 111
  cases), and clusters then hold three errors or more: among the clusters that hold an error, 6% hold three or
  more at 1 per 100 branches and 16% at 2 per 100.
- **A shared cluster is where the ranking gets worse.** Alone in its cluster, the true line has the largest
  normalized multiplier of its region nine times in ten and is always in the top five. In a shared cluster it
  is first about half the time (63% and 48%) and in the top five 93% and 87% of the time.
- **A few clusters hold no error** (34 of 1,187): flags that an error's smearing raises two branches or more
  away from every error. Half of them (16 of 33 whose region shows no error) still fail their own test.
- **A region is about the size of IEEE 14.** The median region has 14 to 16 buses, 19 to 20 lines and 116 to
  131 meters; IEEE 14 has 14, 20 and 122. Half of the regions are no larger than IEEE 14's whole table, 84 to
  87% are no larger than twice that.

Prompt size, measured with the Gemma 4 tokenizer on 48 regions of 24 cases: the opening user turn of a region
episode has a median of 5,360 tokens (90th percentile 12,374), against 37,400 for the whole network, at about
34 tokens per meter row. By that rate, with two versions of the tables in the prompt (the environment's
default after the first correction), 85% and 82% of all regions stay under 16,384 tokens and 99% and 97%
under 32,768. This is an estimate from the row rate, not a count on every region.

### 3.2 Truth-built sequences: the solvable ceiling

Three privileged passes per case, all through the environment and all scored by its two audits, all or
nothing (20 minutes for the 600 cases on 30 processes).

- **Whole network, one fit a line.** `truth.build_success` exactly as on IEEE 14: one fit per true line, the
  true meters as one group, `finish`; up to six orders. This is the pass recorded in the suite as `truth_pass`.
- **Whole network, second fits.** Where the first pass leaves a case unrepaired, the same order runs again and
  the true objects still unrepaired are corrected once more (at most twice, inside the same 16 actions).
- **Cluster by cluster.** A fixed loop: estimate and partition the current state; among the clusters not yet
  worked, open the one whose test exceeds its mean the most; run one episode of `RegionDiagnosisEnv` on its
  region with the corrections of the true errors that region shows; carry the final state on; stop when the
  whole network's estimate passes, when every cluster has been worked since the state last changed, or after 24
  episodes. The loop reads the estimate only. The truth chooses the corrections inside an episode.

| | 1 per 100 branches | 2 per 100 branches |
|---|---|---|
| whole network, one fit a line | 286 of 300 (95.3%) | 279 of 300 (93.0%) |
| whole network, second fits | 287 of 300 (95.7%) | 281 of 300 (93.7%) |
| cluster by cluster | 286 of 300 (95.3%) | 281 of 300 (93.7%) |
| solved by at least one pass | 287 | 282 |
| second fits and clusters: both / whole network only / clusters only / neither | 286 / 1 / 0 / 13 | 280 / 1 / 1 / 18 |
| errors repaired, cluster by cluster | 614 of 629 (97.6%) | 1,092 of 1,114 (98.0%) |
| cases with a healthy object damaged, any pass | 0 | 0 |
| episodes a case, cluster by cluster | 1.70 | 2.33 |
| actions a case: whole network / cluster by cluster | 2.78 / 3.80 | 3.79 / 5.84 |

By number of errors (cases; whole network with second fits; cluster by cluster):

| errors in the case | 1 per 100: cases | second fits | clusters | 2 per 100: cases | second fits | clusters |
|---|---|---|---|---|---|---|
| 1 | 115 | 111 | 111 | 24 | 23 | 23 |
| 2 | 97 | 96 | 96 | 68 | 66 | 66 |
| 3 | 54 | 50 | 49 | 63 | 60 | 60 |
| 4 | 18 | 17 | 17 | 50 | 48 | 48 |
| 5 | 11 | 8 | 8 | 52 | 47 | 46 |
| 6 to 10 | 5 | 5 | 5 | 43 | 37 | 38 |

What the passes say:

- **Working one cluster at a time loses nothing a truth-built sequence can reach.** The cluster-by-cluster pass
  repairs the same cases as the whole network with second fits, to within one case each way at either density
  (286 and 287 of 300; 281 and 281 of 300). The same errors are left in 31 of the 34 cases either pass leaves
  unrepaired.
- **The ceiling is about 95% and 93%, and it is set by line fits.** Of the 37 errors the cluster pass leaves,
  36 are lines whose fit does not land inside the audit's tolerance even when the truth names the line; one is
  a meter. In 29 of the 33 unsolved cases exactly one error is left. No pass damaged a healthy object.
- **A cluster with several errors is not harder for the truth.** Counting an episode when every error it shows
  is new to the case: with one error shown 784 of 797 episodes repair it (98.4%), with two 210 of 224 (93.8%),
  with three 81 of 83, with four or more 45 of 49. What a shared cluster makes harder is finding the objects
  (section 3.1), which a truth-built sequence does not have to do.
- **The gain of the second fit is small here.** It adds one case at 1 per 100 and two at 2 per 100. The cluster
  loop gets the same effect without asking for it: a line fitted beside other errors and left unrepaired shows
  up again in a later episode (48 of the 1,209 episodes show an error again).
- **The estimator does not always say when the work is done.** Among the cases the cluster pass repairs, the
  whole network's estimate still alarms at the environment's level (0.05) in 8 of 286 and 13 of 281: mostly a
  chi-square a little over its threshold with no residual at 4 (the loop then stops with nothing flagged, 17
  cases, 16 of them repaired). At the level the generator admits cases at (0.01) it is 1 of 286 and 3 of 281.
  In the other direction, in 8 of the 33 unsolved cases the estimate passes both tests while an error is still
  outside the tolerance (a line in seven, a re-estimated meter in one).
- **One case shows two errors hiding each other.** In `r0_d59f7b4ac551` (five errors) two wrong lines, 70 and
  81, are not flagged at the start (largest multipliers 3.0 and 0.65), and once the other three errors are
  repaired the estimate passes both tests with the two lines still wrong. The cluster whose region held them
  at the start dissolved when its neighbours were repaired, so no episode showed them; the whole-network
  pass, which does fit both lines, does not bring them inside the tolerance either. This is 1 case of 600.
- **The loop itself can run on.** One case used all 24 episodes: a line whose every new fit moves its values
  without bringing them inside the tolerance, so the state keeps changing and the clusters reopen.

## 4. Choices that are mine, and where they depart from earlier decisions

Defaults I set without asking; each is easy to change and rebuild.

- Error kinds: bad meter and line R/X only; equal chance; no line-status error.
- Densities 1 and 2 per hundred branches, 300 cases each, at most 10 errors a case, seed 20261222.
- The target is drawn first and the element redrawn, so the targets stay log-uniform and the elements do not
  (35% of drawn lines are accepted).
- Lines inside the audit tolerance and the sixteen residual-less meter rows are left out (section 1).
- The partition constants are the October probe's (flags at 4, one-hop link, one-hop closure).
- The regional test uses the environment's level, 0.05.
- `truth_pass.solved` in the suite is the whole-network pass with one fit a line, the definition used on
  IEEE 14. The other two passes are recorded beside it (`solved_with_second_fits`,
  `solved_cluster_by_cluster`).

Departures, stated plainly:

- **The region is chosen by a fixed rule, and it hides rows.** The direction of 2026-11-15 was to show the
  estimator's output whole and add no rule-filtered list. A region is exactly a rule-filtered list. It is what
  makes one cluster the size of IEEE 14, and it is the rule of the October probe, not one tuned here; but it
  is a departure, and the alternative that keeps the direction is to let the model choose where to look (an
  argument of `inspect`), which changes the action contract and was not built.
- **The loop over clusters is a controller.** The minimal environment has none. Which cluster to open next,
  when to stop, and what to declare when a region alarms and shows nothing wrong are decisions; here a fixed
  rule takes them. These are candidates for learning rather than rules: cluster order, stopping, and declining
  a region.
- **Nothing here is a candidate set that earns credit.** The ranks of section 3.1 are a read-out. A case is
  solved only when every error is repaired and nothing is damaged.

## 5. Not covered

- No model has been run. The numbers are a partition check and a truth ceiling; they say what a perfect
  choice of objects reaches, not what the IEEE 14 adapter does on a region.
- Line-status errors, breakers and bus splits (IEEE 118 has no substation model here), and the HIF, unbalance
  and harmonic families.
- Each case carries the parameter scans but no substation telemetry: the node-breaker model exists for IEEE 14
  only, so the convention that every suite carries both is met in part.
- Full metering only (1,098 meters). A sparser meter set changes both the flags and the regions.
- A region is fixed for its episode. Widening it, or moving to a neighbouring region inside an episode, is
  not built.
- The regional test's level is nominal. The region is drawn where the residuals are large, so on the state it
  was drawn from the test alarms more often than its level says (98% of clusters alarm, including half of
  those that hold no error).

## 6. Related work in the main checkout

Another session's study of the same proposal sits untracked in the main checkout
(`docs/cluster_diagnosis_20261222_zh.md`, `research/compound_errors/cluster_*.py`). It works in the older
transactional environment on the stored IEEE 118 compound suite of 2026-10-29 (fixed classes of two or three
errors): a read-only cluster context with ranked hypotheses, and a replay with the verifier. Its figures, as
that note reports them: 262 of 625 cases have more than one cluster; the first localization is right in 477
cases with clusters against 435 without; the cluster replay passes the strict audit in 429 cases against the
historical expert's 441. Nothing here uses or changes those files.

## 7. Commands

```
python -m research.sparse_errors_20261222.partition_audit --suite output/sparse_errors_20261222/suite --output output/sparse_errors_20261222/partition --workers 28
python -m research.sparse_errors_20261222.cluster_truth   --suite output/sparse_errors_20261222/suite --output output/sparse_errors_20261222/truth --workers 30
python -m research.sparse_errors_20261222.cluster_truth   --suite output/sparse_errors_20261222/suite --output output/sparse_errors_20261222/truth --stamp-from output/sparse_errors_20261222/truth/records.jsonl
python -m research.sparse_errors_20261222.report --root output/sparse_errors_20261222 --output research/sparse_errors_20261222/results
python -m pytest psse_env/minimal/test_clusters.py research/sparse_errors_20261222/test_sparse_errors.py -q
```

Set `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1` for the parallel runs.
