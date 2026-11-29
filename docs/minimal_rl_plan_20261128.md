# RL plan for the minimal environment, 2026-11-28: stage C, reduced

**Status (2026-11-29, 02:20 UTC): a plan only. Nothing in it is built, deployed or submitted, and every cluster
action in it needs the user's word.** It was written on the user's "Yes, write it", after my review of
`docs/minimal_rl_accuracy_efficiency_workplan_20261128.md` (another session's workplan for stage C; that file
stays in the worktree as it is). The review's verdict was "not as written": the workplan's baseline is right, but
its step potential, its contrastive loss with harm pairs, its eight-fold preservation weight and its efficiency
stage would not do what it says (section 7). This plan is the reduced version. The readings made for it (section
2) changed three points of the list I gave the user in the review and corrected one number; section 8 names them.

Stage B (`mrp-forks`, cell `research/hpc/minimal_rl_20261122`, source 600049b, another session's run) is still
going: at the last read it was in the update of iteration 7 (iterations run from 0 to 8), so its third
evaluation, after 65 optimizer steps, does not exist yet.

Background: `docs/minimal_rl_plan_20261122.md` (stages A and B), `research/hpc/minimal_rl_20261122/README.md`
(what was run and read), `docs/minimal_env_20261115.md` (the environment and every earlier result),
`research/hpc/minimal_candidates_20261125/README.md` (what the model ranks first where it stops).

## 1. Where the results stand

Solved of the 247 development cases that a truth-built sequence repairs, one greedy pass each:

| Policy | Optimizer steps | Solved of 247 | Against the supervised model | Mean actions |
| --- | --- | --- | --- | --- |
| Rule expert | | 184 | | 6.53 |
| Supervised model (the start of every RL run) | 0 | 198 | | 4.45 |
| Stage A: more steps, no forks | 17 / 41 / 65 | 205 / 198 / 187 | gained 20 / 19 / 15, lost 13 / 19 / 26 | 4.45 / 4.69 / 4.87 |
| Stage B: one-step forks, stabilized update | 17 / 41 | 208 / 213 | gained 18 / 24, lost 8 / 9 (p = 0.076 / 0.014) | 4.97 / 5.22 |
| Truth-built sequences | | 247 | | 4.24 |

Stage B after 41 steps is the first result here that the suite can tell from the supervised model, and it is
the better of two readings of one run. Against the rule expert it gains 45 cases and loses 16 (p = 0.0003). By
the old audit it solves 211. 34 solvable cases are still unsolved, 9 of them cases the supervised model solved.

## 2. What stage B's records show

Read on the cluster without changing anything (2026-11-28 07:15 UTC and 2026-11-29 about 02:00 UTC) and from
the local episode records. Iteration k's rollout samples the adapter that k updates have produced: 0, 1, 9, 17,
25, 33, 41 and 49 optimizer steps for k = 0 to 7. "Repaired cases" are the 12 cases of each iteration that the
supervised model's training pass repaired, "unrepaired cases" the 20 it left; "solved and declared" is an episode
whose return lies above the reward of an unclaimed repair (0.5), which only a repaired case declared resolved
can reach.

### 2.1 The run gains, then turns

| Iteration | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Optimizer steps behind the sampled adapter | 0 | 1 | 9 | 17 | 25 | 33 | 41 | 49 |
| Sampled episodes solved, of 256 | 99 | 96 | 140 | 154 | 162 | 164 | 146 | 134 |
| Mean reward of the sampled episodes | 0.06 | 0.01 | 0.31 | 0.38 | 0.44 | 0.43 | 0.31 | 0.23 |
| Mean actions of the sampled episodes | 5.45 | 4.98 | 5.18 | 5.68 | 5.12 | 5.82 | 6.56 | 7.64 |
| Sampled steps with every token above 0.99 | 44% | 43% | 27% | 21% | 22% | 19% | 15% | 12% |
| Repaired cases: sampled episodes solved and declared, of 96 | 90 | 85 | 89 | 84 | 89 | 85 | 71 | 51 |
| Repaired cases: sampled episodes with an `undo`, of 96 | 7 | 15 | 25 | 23 | 24 | 24 | 48 | 62 |
| Repaired cases: greedy episode solved and declared, of 12 | 12 | 12 | 12 | 11 | 12 | 12 | 12 | 9 |
| Unrepaired cases: greedy episode solved and declared, of 20 | 0 | 0 | 5 | 10 | 9 | 10 | 8 | 12 |
| Unrepaired cases: sampled episodes with an `undo`, of 160 | 32 | 28 | 41 | 82 | 62 | 75 | 93 | 115 |
| Fork rows the update got | 27 | 29 | 23 | 14 | 14 | 13 | 19 | 16 |

The sampled episodes improve through iteration 5 and fall in iterations 6 and 7. The adapter after 41 steps, the
one that solves 213 development cases, already samples worse on the repaired cases (71 of 96, against 84 to 90
before). The adapter after 49 steps is worse again in its samples (51) and in its greedy episodes: it no longer
solves 3 of the 12 repaired cases, and in all three it makes a correction, calls `undo`, fits other lines and
claims the case resolved. The KL to the supervised model rose from 0.08 to 0.18 a step in iteration 3 to 0.15
to 0.24 in iteration 6. Each iteration draws other cases, so single differences between neighbouring columns mean
little; the fall from 85 to 71 to 51 with the `undo` share rising from 24 to 48 to 62 does.

**A prediction, written before the third evaluation exists.** If these readings mean what I take them to mean,
the adapter after 65 steps solves fewer than 213 development cases. If it solves 213 or more, the reading is
wrong for greedy episodes and the stop rule of section 4.2 is not adopted as written.

The development losses at 41 steps have the same shape. Six of the nine lost cases add a fit of a healthy line;
in three of them (all `control_meter`) the model repairs the meter, calls `undo(0)`, fits a healthy line and
repairs the meter again. Two are refused calls sent 13 and 15 times. Stage A lost its cases the same way (added
`correct_parameters` and `correct_measurements` calls in cases solved in few actions) and it had no forks, so the
drift is not the forks' alone.

### 2.2 What the fork rows teach, and what they leave out

The 155 fork rows of iterations 0 to 7, by the call they teach and by whether the estimate of the state they
teach it on passes both of its tests (rows, with their summed weight in brackets; the estimate is read from the
stored observations for this table only, nothing in training reads it):

| Taught call | The state's estimate fails | The state's estimate passes |
| --- | --- | --- |
| `undo` | 32 (32.9) | 2 (2.5) |
| `correct_topology` | 17 (17.9) | 2 (2.5) |
| `inspect` | 15 (16.2) | 1 (1.5) |
| `correct_parameters` | 11 (11.5) | 10 (14.6) |
| `correct_measurements` | 3 (3.3) | 0 |
| `finish` unresolved | 25 (8.5) | 34 (16.5) |
| `finish` resolved | 1 (1.3) | 2 (1.5) |

49 rows, 29% of the weight (37.6 of 130.7), teach a call other than "resolved" on a state whose estimate passes:
declare it unresolved (34), fit a line (10), and five others. Each is right on its case: there the model's own
episode did worse, mostly by a false claim. But a fork row exists only where the own episode did worse than a
branch. On a state whose estimate passes and where the claim was right, the own episode wins, no branch is kept and
no row is written. So the rows say 49 times "do not claim it here" and never "the claim was right here", although
it is right in most such states: the supervised model's training pass ended 174 of its 502 unrepaired cases on a
claim with a passing estimate, beside 1,591 repaired cases, so roughly one such claim in ten is false.
(Preservation rows, which hold the model to its start on cases all eight samples treat alike, fell from 54 to 0 by
iteration 5, because every group then has a reward spread.)

### 2.3 What needless calls cost, measured and unused

Every iteration also forces every other tool at every state of the episodes that end well. Those branches are
run, scored and discarded. Over iterations 0 to 7, on own episodes that end solved and declared:

| Forced call | Carried out | Still solved and declared | At least 0.25 below the own return | Mean return below the own |
| --- | --- | --- | --- | --- |
| `finish` unresolved at the last state | 146 | 0 | 146 | 0.50 |
| `undo` | 324 | 246 | 78 | 0.35 |
| `correct_parameters` | 356 | 266 | 90 | 0.40 |
| `correct_topology` | 243 | 164 | 79 | 0.50 |
| `correct_measurements` | 611 | 531 | 80 | 0.20 |
| `inspect` | 294 | 271 | 23 | 0.12 |

A needless correction on a case that was going to be solved costs 0.2 to 0.5 of return on average, a needless
`undo` 0.35, declaring a repaired case unresolved 0.5. These are the outcomes that would stand against the 49
rows of 2.2, at the same kind of state.

The sampled episodes show the same cost only loosely, because an `undo` also follows a mistake: on the repaired
cases 64% of the 228 sampled episodes with an `undo` end solved and declared (7.1 actions) against 92% of the 540
without (4.1 actions); on the unrepaired cases 19% of 528 against 37% of 752.

### 2.4 Where the compute goes

Card time by phase, counted from the job's GPU samples (one a minute while it held a card, so time lost to
preemption and repeated after it is included):

| Iteration | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rollout phase (sampling and forks), card-minutes | 239 | 212 | 239 | 292 | 237 | 272 | 407 | 407 |
| Update, card-minutes | 109 | 125 | 147 | 229 | 156 | 296 | 311 | running |
| Evaluation, card-minutes | | | 91 | | | 99 | | |
| Forks, hours summed over the two workers | 4.3 | 4.0 | 4.8 | 5.8 | 4.4 | 5.2 | 7.1 | 5.3 |

Iterations 0 to 6 with two evaluations took 57.7 card-hours, 8.2 an iteration; the run stood at 67.8 at the read.
Two worker processes share a card in the rollout phase, so the forks cost about half their summed hours in card
time: 2.0 to 3.5 card-hours, about a third of an iteration. **In the review I gave the fork time as 4.0 to 5.75
GPU-hours an iteration. That is the workers' summed time, not card time.** Stage A for comparison: rollouts of 74
to 120 card-minutes (no forks), updates of 219 to 468 (its rows were not merged), 67.5 card-hours for nine
iterations.

### 2.5 Smaller readings

- **States no branch can beat.** A branch through state s has at least s + 1 actions, so its return is at most
  the success reward less s + 1 action costs. Where that bound is not more than `min_gain` above the own return,
  no branch of the state can become a row. That holds for 29% of the forked states in iteration 0 and 50 to 61%
  from iteration 2 on, and for 28% to 63% of the branch time. None of the 155 rows sits at such a state.
- **Sampled calls of the own tool** (`own_tool_samples`): through iteration 5, 835 of 934 repeated a call already
  tried at the state, and 2 of the 120 rows came from a sampled branch.
- **The unrepaired pool goes stale.** From iteration 3 on about half of the 20 unrepaired cases drawn are already
  solved by the greedy episode (the table of 2.1). A case comes up once in 25 iterations (502 cases, 20 a draw).
- **Refused calls repeated five times or more**: 3 development episodes for the supervised model, 4 after 17
  steps, 5 after 41.
- **Where the extra actions are** (development suite, supervised model against 41 steps): the 189 cases both
  solve, 4.10 to 4.48 actions (48 longer, 4 shorter); the 24 gained, 4.71 to 5.67; the 9 lost, 5.22 to 9.44; the
  78 neither solves, 5.12 to 6.41. Every episode of both models opens with a look at the breakers. Episodes with
  an `undo`: 27, 67, 85 of 300 (supervised, 17 steps, 41 steps); with a look after a correction: 23, 50, 74.
- **What fewer actions could be at most.** 147 of the 300 development cases have no breaker error (the workplan
  says 165). The truth-built sequences take 4.24 actions and 3,015 substation solves. With the opening look only
  where a breaker is wrong, which only the truth can tell them, they take 3.75 actions and 1,692 solves.

## 3. Reading (mine)

1. **Both stages gain and then lose**, stage A after 17 steps, stage B in its own rollouts after 41. What is lost
   is cases that were solved in few actions, and the way they are lost is going on after the repair.
2. **At a state that looks finished the training signal is one-sided.** Rows are written where a claim was false
   and never where it was right (2.2), and the sampled episodes of 12 repaired cases an iteration did not hold
   against that. The model cannot tell most of those states apart, so it drifts toward not finishing on any of
   them, and the sampled policy grows less certain everywhere (44% to 12% of steps with every token above 0.99).
3. **The outcomes that would balance it are already measured** (2.3). Stage B pays about a third of each
   iteration for the forks and uses the branches that did better than the model. The branches that did worse say
   what a needless `undo`, a needless fit or a needless "unresolved" costs, on cases of the kind the model loses.
4. **A run that turns should stop.** The table of 2.1 shows the turn two iterations before the next development
   evaluation would, on 96 episodes an iteration that the run samples anyway.

So stage C1 adds one term that reads the worse branches (4.1) and one stop rule (4.2), and tests the term where
the decline is already on record (5.1).

## 4. Stage C1: what is built

### 4.1 The worse-branch term

What the workplan and my review called deterrence, in a form that follows from the readings above.

**What becomes a row.** Every branch of an iteration's fork records that ran, was carried out by the
environment, is not a look at tables already shown, and whose return lies at least `forks.harm_gap` below the
return of the model's own episode. The row is the branch's forced call on the prompt of its state, rendered as a
fork row is. Its weight is `forks.harm_weight` times the gap. A state may have a fork row (its best branch) and
worse-branch rows at once.

**The term.** With π the probability the model gives the whole call on that prompt (the product of its token
probabilities at the update's temperature) and N the call's tokens:

    loss = weight × π / N

N keeps it in the units of the fork rows, which weigh the mean token log-probability. The row is a supervised
row in every other respect: the same normalization by cases in the step, the same scaled row bound, no sampling
record, outside the KL term, the clip and the on-policy check.

**Why the probability and not its logarithm.** The gradient is `weight × π` times the mean score of the call's
tokens. It vanishes where the model never makes the call and is largest where it has started to make it. A
log-probability term has no such limit: it would keep pushing down calls the model already never makes, which is
what the workplan's harm pairs would have done 249 times of 461 with "resolved" at a state before the repair.
Formally the term is the part of the expected policy gradient over the forked calls, Σ π(a|s) A(s,a) ∇log π(a|s),
that belongs to the calls whose advantage is at or below minus the gap.

**Why the weight is the gap, with no factor.** A fork row weighs what its call gained on a case; this term
weighs what the call lost on another. At states the model cannot tell apart, the two meet in the same units, and
the call's probability settles near where it pays as often as it costs. Worked on 2.2 and 2.3: about 4 rows an
iteration say "declare it unresolved" on a passing estimate with weight about 0.5, and about 18 last states an
iteration say that declaring it unresolved there lost 0.5. The pull up is 4 × 0.5 × (1 − π), the pull down 18 ×
0.5 × π(1 − π); they balance at π of about 0.23, close to the share of such states where the claim is false, and
below one half, so the greedy episode still claims the repair. Without the term nothing stops π before it
passes one half. This is arithmetic on two counts, not a measurement.

**Settings.** `forks.harm_gap` (none: no such rows, as today) and `forks.harm_weight` (1.0). For C1: 0.25 and
1.0. 0.25 is the smallest outcome term of the reward (one damaged object), so a branch counts as worse when an
outcome differs, not when it only took more actions.

**How many rows.** On stage B's records: calls the model wrote that end at least 0.25 below, 39 to 99 an iteration
(19 to 69 on own episodes that end well, 20 to 33 on the others), and about 150 an iteration of the two `finish`
outcomes the harness gives on the episodes that end well alone, nearly all of them with π near zero. A row whose
term is below 1e-6 takes its forward pass, contributes no gradient and is counted. My estimate: 20 to 45
card-minutes an iteration.

**What it needs in the code.**

- `psse_env/minimal/forks.py`: the two settings; `worse_branches(record, harm_gap)` beside `better_branches`;
  `fork_case` keeps the observation of every state with such a branch (today only of states with a branch above
  the own return); the counts in `summarize`.
- `psse_env/rl/rows.py`: a row kind for it (`TrainingRow.worse_branch`), refused together with a sampling record
  or an advantage, like a supervised row.
- `psse_env/rl/update.py`: the term in the supervised branch; the kind in `row_kind`, so the batch digest and the
  row accounting tell it apart; the report of the rows' summed weight, of Σ weight × π at the update and of the
  rows below 1e-6.
- `research/minimal_env/rl_train.py`: the rows built beside `fork_rows`, counted in the update report by tool.

### 4.2 A stop rule on a signal the run already has

After an iteration's rollout phase closes, the driver counts the sampled episodes of the repaired cases that end
solved and declared (96 an iteration with 12 cases and 8 samples). Below `focus.stop_share` of them the run does
not go on: it writes a marker beside the rollout summary, as an update that fails its integrity checks does, and
every later phase refuses until the marker is removed on the user's word. The adapter that was sampled is then
the run's last; if it has no development evaluation it gets one.

With a share of 0.8 (fewer than 77 of 96), stage B would have stopped at iteration 6, on the adapter that solves
213, and would not have spent the update of iteration 6 and iterations 7 and 8 (about 30 card-hours). The series so
far is 90, 85, 89, 84, 89, 85, 71, 51: the lowest value before the turn is 7 above the line. Whether the line is
right is the question the third evaluation answers (2.1), and the user's decision (D3).

### 4.3 Small changes, built with the term and off by default

- **Dual clip** (`update.dual_clip_ratio`, 3.0). Where a sampled token with a negative advantage has become more
  than three times as probable as when it was sampled, today's clipped term pushes it back with a gradient that
  grows with the ratio. With the dual clip that token's term is constant. A row's gradient is already bounded at
  1.0, so I expect little; the update reports how many tokens it touched.
- **A cost for a refused call sent again** (`reward.repeat_tool_error`, 0.05): each refused call that repeats one
  already refused on the same version costs that much more. The tools compute the same thing on the same state,
  so such a call is refused again. It is read from the action, the version and the status alone, in
  `psse_env/minimal/scoring.py`; no environment change. The supervised model already has such loops, so this is
  no promise that they go.
- **No sampled calls of the own tool** (`forks.own_tool_samples` 0): a setting, no code change.
- **`RewardWeights` refuses a negative weight**: the bound of 2.5 and every reading of a return as "solved and
  declared" assume the costs are costs.

### 4.4 Read-outs in every evaluation summary

`research/minimal_env/evaluate.py` already counts tool errors and the solves of every kind. Added, from the
episodes alone: the opening call; episodes with an `undo`; episodes with a look at the breakers after a
correction; episodes with a refused call sent five times or more; mean actions of the solved and of the unsolved
episodes; and, in the comparison with the baseline, mean actions before and after on the cases both solve.

### 4.5 Settings

| Setting | Stage B | Arm B (5.1) | Arm S (5.2) |
| --- | --- | --- | --- |
| Start | supervised model | stage B's adapter after 41 steps, as a branch of its run | supervised model |
| `forks.harm_gap` / `forks.harm_weight` | none | 0.25 / 1.0 | 0.25 / 1.0 |
| `focus.stop_share` | none | none (it starts below the line) | 0.8 |
| `update.dual_clip_ratio` | none | none | 3.0 |
| `reward.repeat_tool_error` | 0 | 0 | 0.05 |
| `forks.own_tool_samples` | 2 | 2 | 0 |

Unchanged in both arms: the draw (20 unrepaired and 12 repaired cases, seed 20261122, so both arms draw stage
B's cases), 8 samples at temperature 1, 8 optimizer steps an update dealt by case, learning rate 2e-5, the clip
of 0.2 against the sampler, the KL term to the supervised model (0.04), merged shared steps, the fork rows and
`forks.min_gain` 0.1, the reward's other weights, truth-built examples off, an evaluation every third iteration.

### 4.6 Local tests (stand-ins for the model, the real environment and scoring)

- The term's gradient is zero at π = 0, equals `weight × π / N` times the score at a known π, and has the sign
  that lowers the call; with both settings unset the rows, the digest and the update are those of today.
- A stand-in whose forced `undo` damages a solved case gives one worse-branch row at that state and no fork row;
  a refused call, a no-op look and a branch within the gap give none.
- The observation of a state with only worse branches is stored and renders the prompt the model read there.
- An update of sampled rows, fork rows and worse-branch rows passes the integrity checks, each row in one step,
  and resumes from a checkpoint to the same weights.
- The stop rule: a rollout below the share writes the marker and the update refuses; at or above it nothing
  changes; with the share unset the driver is today's.
- The dual clip: zero gradient at a ratio of 4 with a negative advantage, today's gradient at a ratio of 1 and
  for every positive advantage.
- The repeated-call cost: a call refused three times on one version costs twice the weight, the same call
  refused on two versions costs nothing more, and the default leaves every stored reward as it is.

## 5. The runs

Each is a separate decision of the user's. A new cell (`research/hpc/minimal_rl_20261128`) with its own source
folder holds them, so stage B's source is not moved while it runs.

### 5.1 Arm B: the term alone, where the decline is on record

Stage B's run is branched at iteration 6: a new output folder with a copy of its manifest set to iteration 6, its
baseline, and iteration 5's adapter and optimizer state. The config is stage B's with the worse-branch term
switched on and nothing else changed. It runs iterations 6, 7 and 8 and the evaluation after iteration 8.

Why this first: it draws the cases stage B drew in those iterations, from the same adapter and the same
optimizer state, and stage B's own iterations 6 to 8 are the run without the term, already paid for. It needs
no new training pass, because the starting adapter of the run, and with it the KL reference and the pools, stays
the supervised model.

Read, in this order: the repaired cases' sampled episodes solved and declared at iterations 7 and 8 against
stage B's (51 at iteration 7; the same 12 cases, the same seeds); their episodes with an `undo` (62); the greedy
episodes of the 12 (9); the mean actions of the samples (7.64); then the development evaluation after 65 steps
against stage B's third, case by case.

Its first rollout repeats stage B's iteration 6 (the same adapter and seeds), about 6.8 card-hours that a copy
of stage B's samples and fork records would save. I would not copy them: the stored fork records hold no
observation for the states the new rows are built on.

### 5.2 Arm S: from the supervised model

The full setting of 4.5 from iteration 0, nine iterations unless the stop rule ends it, evaluations after 17, 41
and 65 steps. It is read against stage B at the same step counts, case by case. Its first rollout repeats stage
B's first (same adapter, cases and seeds), so the two runs part at the first update.

### 5.3 A control without forks (optional)

Stage B's config with the forks off, from the supervised model, nine iterations. It is the only way to learn
what the forks add: stage A and stage B differ in the forks, the clip, the rate, the draw and the merged steps at
once, and stage A reached 205 at 17 steps without forks. The new code is not needed for it.

### 5.4 The smoke

One small iteration of arm S on the supervised model (3 unrepaired and 1 repaired case, 2 samples, 8 development
cases). It has to show: worse-branch rows built and rendered (none refused), their Σ weight × π and the count
below 1e-6, a finite loss, the update's peak memory, integrity ok, and the stop rule's reading written.

### 5.5 Cost (my estimates from the measured rates of 2.4)

| Run | Iterations | Card-hours | Basis |
| --- | --- | --- | --- |
| Smoke | 1 small | under 1 | stage B's smoke held a card for 33 minutes |
| Arm B | 3 and one evaluation | 35 to 42 | stage B's iteration 6 took 12.0 card-hours; the new rows add 0.3 to 0.75 an iteration |
| Arm S | up to 9, three evaluations | 60 to 95 | stage B: 57.7 for iterations 0 to 6 |
| Control | 9, three evaluations | 45 to 55 | stage A's rollouts (1.2 to 2.0 card-hours), stage B's updates (1.8 to 5.2) |

Arm B and arm S together: 95 to 137 card-hours. Stage A took 67.5; stage B will have taken about 90.

## 6. Kept for later, with what was measured for it

- **Forks only where a row is possible, and more unrepaired cases.** Skipping the states of 2.5 loses no fork row
  on any of stage B's 256 case records and saves 28% to 63% of the branch time; the time could fork further
  unrepaired cases without sampling them, about twice the repairing rows from iteration 3 on (my estimate). Not in
  C1, because the branches it skips are the ones the worse-branch term reads, and because more rows of the kind of
  2.2 without their counterweight is what the run does not need. Once the term is shown to hold a run, this is the
  next step for accuracy.
- **Fewer actions, as its own arm.** Three levers, all on outcomes: a lower `forks.harm_gap` (at the cost of one
  action every needless call on a solved case becomes a row, 400 to 600 more an iteration by stage B's counts);
  fork rows for branches that still end solved and declared but sooner (on stage B's records a threshold of 0.015
  for such branches adds 7 to 21 rows an iteration with a summed weight of 0.2 to 0.5, against 10 to 27 for the
  rows of today, so at 0.01 an action one weighs about 0.03 against about 0.9 for a repairing row); and the action
  cost itself, which sets what a saved action is worth against a repair (today 100 actions for one repair). That
  exchange rate is the user's decision (D7). The references to read it against are measured: 4.24 actions for the
  truth-built sequences, 4.45 for the supervised model, 5.22 for stage B, 6.53 for the rule expert, and 3.75 as the
  floor that needs the truth. A first target I would set: stage B's solved cases at the supervised model's 4.45
  actions.
- **Not taken:** a learning rate that falls over the run, and a larger KL weight. Both slow every movement, the
  gains with the losses; the term of 4.1 acts where a loss was measured. If arm B shows the term does not hold
  the run, these are next.

## 7. Not built from the workplan, and why

| Part of the workplan | Why not |
| --- | --- |
| Step potential and return-to-go advantage | Its return-to-go is the episode reward less half the repair progress already made. The repairing step keeps today's advantage; every step after a repair loses credit, right or wrong. With seven of eight samples repairing and finishing and one undoing and damaging, "resolved" goes from +1.56 to -1.80, and a step all eight share after a repair from exactly 0 to -3.84, which undoes what merging shared steps was added for. |
| Preservation rows weighted eight times | The rows it weights are gone by iteration 5 (54, 26, 18, 4, 9, 0). |
| Contrastive loss with harm pairs | One pair a state, the worst branch: 461 pairs against 120 fork rows in iterations 0 to 5, at 3 times their weight, 249 of them pushing down "resolved" before the repair and 30 concerning `undo`. Its margin is defined on the mean token log-probability and read as the call's odds: as a mean it never binds, as odds a call at 0.0003 reaches 0.04 when the gradient has halved. Section 4.1 keeps its aim. |
| Cap and KL on fork rows | The cap is on the mean token log-probability, so log 0.85 stops at a call probability of 0.12 for a 13-token call. |
| Beam candidates, depth 2 | Beam search copies the 10 to 15 thousand token prompt once a beam and two workers already fill the card; depth 2 teaches the first of two steps without the second. |
| Online frontier | A case comes up once in 25 iterations, so a nine-iteration run never draws one twice. |
| Stage C2 as written | Its gates (3.80 actions, 1,450 substation solves) sit at or below what truth-informed sequences take (3.75 and 1,692), and `min_gain` 0.02 brings back the action-saving rows the user removed on 2026-11-23. |
| Its test list | Six of the eleven test paths do not exist (tests sit beside the modules), and its string check fails on the present tree (`flip_chi_square` in `is_noop_inspect`, and two modules of the old environment). |

## 8. Order, and the decisions that are the user's

What changed against the list I gave in the review:

- **The fork time** is 2.0 to 3.5 card-hours an iteration, about a third; I had quoted the workers' summed hours.
- **Skipping what cannot become a row** is exact and measured, and it is not in C1 (section 6): the worse
  branches turned out to be worth reading.
- **Deterrence** was the fifth point and a pair of calls. It is now the centre of C1 and a term on one call's
  probability, because of sections 2.1 to 2.3.
- **Refreshing the unrepaired pool by a new training pass** is not needed: arm B keeps stage B's start.
- **New:** the stop rule, and arm B as a branch of stage B's run.

Recommended order:

1. Read stage B's third evaluation when it is written; it settles D3 and D4. No action.
2. Build sections 4.1 to 4.4 locally with the tests of 4.6, and prepare the cell. No cluster action.
3. On the user's word: deploy, the smoke.
4. On the user's word: arm B and arm S (the user decided on 2026-11-28, in the other session, that both starts
   run in parallel), and the control if wanted.
5. Read arm B's iteration 7 rollout first: it is the earliest test of the term, about 20 card-hours in.

| | Question | My recommendation |
| --- | --- | --- |
| D1 | Build 4.1 to 4.4 now? | Yes |
| D2 | `forks.harm_gap` 0.25 and `forks.harm_weight` 1.0? | Yes: the gap is the reward's smallest outcome term, and the weight leaves both sides in the reward's units |
| D3 | The stop rule in arm S at 0.8? | Yes if stage B's third evaluation is below 213; otherwise write the reading and do not stop on it |
| D4 | Arm B from iteration 5's adapter (41 steps)? | Yes, unless the third evaluation is above 213 |
| D5 | The dual clip and the repeated-call cost in arm S? | Yes. Leave them out if arm S should differ from stage B by the term alone |
| D6 | The control without forks? | Yes if the forks' share is to be claimed anywhere; it costs 45 to 55 card-hours |
| D7 | What a saved action is worth (section 6)? | After C1's first evaluations |

## 9. What I will not do

- Write a decision rule into demonstrations, a controller or a verifier, or pick fork states or forked tools by
  hand. The new term reads the returns of branches at every state and over every tool, the model's own
  probabilities and nothing else.
- Branch at evaluation or deployment: an evaluated episode stays one greedy pass.
- Lower `forks.min_gain` below 0.1, pay for a partial repair, or count a case as solved by anything but the
  audit, without the user's word.
- Set a gate that asks for "resolved" on a failing estimate. One of the two repaired cases stage B declares
  unresolved (`r0_02d0e946f124`) ends on a failing estimate.
- Change, commit or remove the other session's workplan.
- Deploy, submit, cancel or copy a run on the cluster without the user's word, or pin a card type.

## 10. How a result is read

- Solved of the 247, with the cases gained and lost against the supervised model's 198 and against stage B at
  the same step count. What the suite can tell in a paired comparison: 10 gained with 2 lost (p = 0.039), 12
  with 3 (0.035), 13 with 4 (0.049). Against stage B's 213 that is about 220 or more, so a small gain will not
  show there.
- The training-side series of 2.1, every iteration: the repaired cases' sampled episodes solved and declared,
  their episodes with an `undo`, their greedy episodes, the mean actions. In arm B these compare case by case
  with stage B's.
- The worse-branch rows: how many, their summed weight, Σ weight × π (it should fall if the term works), and
  which calls carry it.
- The read-outs of 4.4, beside every evaluation: mean actions on the cases both models solve, episodes with an
  `undo`, looks after a correction, repeated refused calls, false claims, cases declared unresolved.
- Card-hours by phase, counted as in 2.4.

## 11. Not checked

- The worse-branch term has never run. Its balance at 0.23 is arithmetic on stage B's counts; whether it holds a
  run is arm B's question.
- Whether the sampled episodes' turn in iterations 6 and 7 shows in greedy development episodes: the prediction
  of 2.1.
- Every cost in 5.5 is an estimate from measured rates; the row estimate of 4.1 has no measurement behind it.
- That a branch of stage B's run continues cleanly: what the carried optimizer and the run's history read from
  the earlier iterations' folders is to be checked when the cell is prepared.
- The update's memory with the new rows (one forward pass each, as a fork row).
- The estimate columns of 2.2 are my reading of the stored observations (both tests below their thresholds on
  the current version). Every one of the 155 rows had its observation stored, but the reading was not
  cross-checked against the scorer's own flag.
- The share "one claim in ten" of 2.2 is from the supervised model's training pass by its endings, not a count
  of states.
- Stage B's numbers after iteration 7's rollout: its update was running at the read.
