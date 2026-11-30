# Minimal RL Streamlined Stage C Cell (`minimal_rl_20261128`)

**Status: RUNNING since 2026-11-30, 02:53 UTC, on the user's word: the first-arm run `mrc-c1_from_sft` to nine
iterations (ten links, jobs 25135796 to 25135805). The training pass of stage B's adapter (`mrc-train-pass`,
jobs 25135862 to 25135866) is COMPLETE since 2026-11-30, 05:05 UTC: the runs from stage B have what they read.
The deterrence smoke (`mrc-c1_deterrence_smoke`, job 25154254) is SUBMITTED since 2026-11-30, 06:00 UTC, on the
user's word; the two runs from stage B are not submitted. The source on the cluster is at 64c23b8 (redeployed
2026-11-30 with stage B's seed in the first arm). The control is left unsubmitted for now** (section 10). The first smoke
(job 25123218) ran to its end on 2026-11-30 and shows every point section 5 lists for it.
The configs and the code they need are the build of branch `claude/minimal-rl-wave1-20261128` (c450174), which the
user chose as the base of stage C1 on 2026-11-29 ("Other session's build"). Branch
`claude/minimal-rl-c1-cell-20261129` is that build plus what a cell needs to run: the job scripts, two smokes, the
tests, one path corrected in two configs and one line moved back in the generation code (section 2). Every
further submission needs the user's word.

The plan and its reasons are in `docs/minimal_rl_accuracy_efficiency_workplan_20261128.md`. Stage B is
`research/hpc/minimal_rl_20261122` (`mrp-forks`), now complete: 208 of the 247 solvable development cases after 17
optimizer steps, 213 after 41 and 208 after 65 (the supervised model: 198; section 10).

## 1. Arms Prepared

1. **`rl_control_noforks.json`** — Exact Stage B config (`lr=2e-5`, `clip_ratio=0.2`, `20/12` draw, `merge_shared_steps=true`) with `forks.enabled: false`, isolating how much of Stage B's gain (`198 -> 213` at step 41) comes from stabilized GRPO alone versus one-step lookahead forks.
2. **`rl_stage_c1_from_sft.json`** — Cold-starts from Supervised SFT (`198/247`), adding:
   - `update.dual_clip_ratio: 3.0`, `kl_on_supervised: true`, `supervised_max_seq_logprob: -0.287682` (`log(0.75)` on full call joint probability),
   - `reward.repeat_tool_error: 0.05` (cap `1.0`),
   - `forks.own_tool_samples: 0` (eliminating the ~90% duplicate branches), `forks.skip_unbeatable_cases: true` (skipping cases where `max_episode_reward - own_return <= min_gain`, saving ~60% of fork GPU-hours with zero truth-boolean access).
3. **`rl_stage_c1_from_stageb.json`** — Parallel warm-start arm from `mrp-forks` best evaluated adapter (`iteration_005` `213/247` or `iteration_008` once complete), paired with a greedy pass over `train_truth_sequences.json` (`out/train_pass_stageb`) to refresh the 502-case failed pool and `kl_reference_adapter` anchored to SFT (`pass_base`).
4. **`rl_stage_c1_deterrence.json`** — Optional probability-gated deterrence arm (`deterrence_weight: 0.5`, `deterrence_harm_margin: 0.25`, `deterrence_min_prob: 0.05`), penalizing harmful branches via sequence unlikelihood **only** where the current policy itself assigns joint call probability $\ge 5\%$.
5. **`rl_stage_c2_efficiency.json`** — Subsequent efficiency arm warm-started from `Stage C1` best adapter, turning on deterministic solver-count costs (`action_cost: 0.02`, `substation_solve_cost: 0.003`, `parameter_fit_cost: 0.005`, `wls_solve_cost: 0.002`) with `forks.min_gain: 0.02` and scalar return floor `forks.min_target_return: 0.55` (excluding failed/unresolved shortcuts purely by scalar reward, evaluated against the measured oracle references of `3.75` actions and `1,692` substation solves on `dev300`).

The fifth arm has a config and **no job**: it starts from a stage C1 result that does not exist yet, and its
`forks.min_gain` of 0.02 is below the 0.1 the user set on 2026-11-23.

## 2. What was added to make the cell runnable (2026-11-29)

| File | What it does |
| --- | --- |
| `cell.env` | Paths and the job environment. Everything another cell made is read in place. |
| `stage_rl.sbatch` | One run of the driver, phase by phase from its manifest, as stage B's stage does. `RL_RUN` names the run. |
| `stage_train_pass.sbatch` | What the two runs from stage B read: stage B's adapter, greedy, on the 2,093 training cases a truth-built sequence repairs; and stage B's own evaluation of that adapter as their baseline. |
| `submit_cell.sh`, `status_cell.sh`, `deploy_from_windows.sh` | Submission (chains of 12-hour links), a read-only status, and the deploy, which submits nothing. |
| `rl_stage_c1_from_sft_smoke.json`, `rl_stage_c1_deterrence_smoke.json` | Two small iterations of the first arm and of the deterrence arm. They differ from their runs in size alone. |
| `research/minimal_env/adopt_evaluation.py` | Writes an evaluation the driver made inside a run in the form a run's `baseline_from` reads. |
| `test_cell.py` | 28 tests of the files above (section 8). `test_cell_20261128.py` is the build's own and is unchanged. |

**One path was corrected in two configs.** `rl_stage_c1_from_stageb.json` and `rl_stage_c1_deterrence.json` named
`.../out/forks/iteration_005/evaluation` as `baseline_from`. The driver reads a baseline only from a folder in the
form of `research.minimal_env.evaluate` (`evaluation.json` beside `episodes/`, with that module's settings). An
iteration's folder is not in that form, and the folder named holds no `evaluation.json`, so each run would have
evaluated stage B's adapter a second time (about 1.5 card-hours each) and compared its results with that second
evaluation, not with the one that gave 213. Now the closing job of the training pass copies stage B's 300
episodes, checks that they give the totals stage B recorded, and writes `out/eval_dev300_stageb`; both configs
name that folder. Nothing is evaluated twice. No other setting of any config was changed then.

**The first arm has stage B's seed (the user's word, 2026-11-30).** `rl_stage_c1_from_sft.json` and its smoke had
the build's seed, 20261128; they now have 20261122. A config has one seed: the driver draws each iteration's cases
with it and seeds the sampled episodes, the preservation draw and the update from it. The arm reads the split
stage B read (the supervised model's pass over the training cases), and the code of the draw has not changed since
stage B's commit, so the arm draws stage B's cases in every iteration; `test_cell.py` draws nine iterations under
both configs. The arms from stage B keep 20261128: they draw from the pass of stage B's adapter, another split,
where no seed gives stage B's cases.

**One line of the build's code was moved back.** The build split `generate_text` in
`psse_env/dagger/research_policy_factory.py` into a shared helper, for its candidate decoding. Every rollout,
fork and evaluation generates through that function, whether or not candidates are decoded. Compared line by
line, the function before and its two halves now are the same lines, except that the sampling setting was read
before the prompt is rendered. A policy object is not affected; an existing test of the renderers
(`psse_env/dagger/test_scada_policy_tools.py`), which builds a bare object, failed in three subtests. The setting
is read where it was read before.

**What the configs still read from stage B's source.** Every config names the truth-built sequences and the
development reference under `/scratch/yx3882/minimal_rl_20261122/source`, as stage B's own config does. Both
files are in this cell's source too; every stage compares the two copies before it starts and stops if they
differ.

## 3. What each run changes

`test_cell.py` asserts these differences leaf by leaf.

| Run (`RL_RUN`) | Against | Differs in |
| --- | --- | --- |
| `control_noforks` | stage B | forks off. Same seed, so the same cases are drawn. |
| `c1_from_sft` | stage B | dual clip 3.0; the cap `log 0.75` on a taught call; the KL term on supervised rows; group multiplicity of the preservation rows; `repeat_tool_error` 0.05; `own_tool_samples` 2 to 0; no forks of a case no branch can beat. Same seed (since 2026-11-30), so the same cases are drawn. |
| `c1_from_stageb` | `c1_from_sft` | starts from stage B's adapter after 41 steps; draws by that adapter's own pass over the training cases, with the build's seed (20261128); baseline is stage B's evaluation of it (213); KL reference stays the supervised model; learning rate 2e-5 to 1.5e-5. |
| `c1_deterrence` | `c1_from_stageb` | deterrence rows (weight 0.5, branches at least 0.25 below a greedy return of at least 0.5, call probability at least 0.05, one a state); every case is forked. |

Every run keeps stage B's draw of 20 unrepaired and 12 repaired cases by 8 samples, eight optimizer steps a batch
(one in the first update, whose optimizer is new), the carried optimizer, the clip of 0.2 against the sampler, an
evaluation every third iteration, and `forks.min_gain` 0.1.

## 4. The order of work

Each step on the user's word. The commands run from this branch's checkout.

1. Start the WSL SSH master (`scripts/start_torch_ssh_master.ps1`), then deploy:
   `bash research/hpc/minimal_rl_20261128/deploy_from_windows.sh <commit40>`. It submits nothing and prints
   whether each folder the cell reads in place is there.
2. The first smoke: `submit_cell.sh c1-smoke`. Read it with `status_cell.sh` (section 5).
3. The runs from the supervised model: `submit_cell.sh c1-sft 9` and, if wanted, `submit_cell.sh control 9`. Nine
   iterations are 65 optimizer steps with evaluations after the third, sixth and ninth, as in stages A and B.
4. For the runs from stage B, once the iteration to start from is settled (section 9; stage B's third
   evaluation is read, section 10): `submit_cell.sh train-pass`, then `submit_cell.sh deterrence-smoke`, then
   `submit_cell.sh c1-stageb 9` and, if wanted, `submit_cell.sh c1-deterrence 9`. The three are refused until the
   training pass has finished.

Every run has its own folder, and the runs may run at the same time.

## 5. What each smoke is read for

A smoke is read for what only the model can show, not for a score.

**`c1-smoke`** (two iterations on 3 unrepaired and 1 repaired case by 2 samples, 8 development cases):

- The first update takes one step and the second four with the optimizer carried.
- The fork rows render (`not rendered 0`), the update trains them under the cap and with the KL term (a
  supervised loss above zero, a finite `kl`), and the integrity checks pass.
- `cases no branch can beat, not forked` counts the cases whose greedy episode already ends solved and declared.
- `tokens the dual clip took out of the gradient by step`: expected zero or few on a four-step batch.
- Peak card memory with two workers, and the hours an update takes: the KL term on supervised rows adds a
  reference pass a row.

**`deterrence-smoke`** (two iterations on 2 unrepaired and 4 repaired cases by 2 samples, from stage B's adapter):

- The run loads stage B's adapter as the start and the supervised adapter as the KL reference (`KL reference`).
- `deterrence rows in the update: R of C harmful branches; below the probability 0.05: B`. **How many branches
  pass the gate is not known**: no audit of the workplan counted it. If R is zero, the arm is the arm from stage B
  without the skip.
- `deterrence_selected.json` is beside the update report, and the integrity checks pass.

## 6. Cost

Estimates from the card time stages A and B took (GPU samples of their jobs), except the rows marked measured.

| | Card-hours |
| --- | --- |
| Stage A, measured: nine iterations | 67.5 (rollout 1.2 to 2.0 an iteration, update 3.7 to 7.8, an evaluation 1.1 to 1.4) |
| Stage B, measured: iterations 0 to 7, the last update unfinished | 67.8 (rollout with forks 3.5 to 6.8 an iteration, update 1.8 to 5.2, an evaluation 1.5 to 1.7) |
| `control_noforks`, nine iterations | about 35 to 65: stage B's updates and evaluations with stage A's rollouts |
| `c1_from_sft`, `c1_from_stageb`, `c1_deterrence`: nine iterations each | about 55 to 75: stage B (about 8.5 an iteration) less the forks not made (stage B's forks took 2.0 to 3.5 an iteration) |
| The training pass of stage B's adapter (2,093 cases), measured (jobs 25135862 to 25135866) | 8.1 on four H200s with two workers each: 13.9 s of card time a case. The estimate was about 10 on such cards (the supervised model's pass took 17.2 hours of episode time, 29.6 s a case, and stage B's adapter takes about a sixth more actions an episode); the workplan's was 6 to 9 |
| The first smoke, measured (job 25123218) | 1.6: 30 minutes before a preemption and 67 after |
| The deterrence smoke | about 1 to 2 |

The workplan counts the skip of cases no branch can beat as about 60% of the fork time. On stage B's stored fork
records the states that skip covers took 28% to 63% of the branch time, by iteration (measured 2026-11-28).

The first smoke ran at stage B's speed, so the estimates stand: 13.3 and 15.0 s a branch (stage B: 14.6 to 18.6
by iteration) and 14.5 and 16.1 s a row of an update (stage B's four updates that no preemption cut: 14.9 to
17.5). A forked state had 4.6 branches (stage B: 5.9 to 7.0), and one of the four drawn cases was not forked.

`submit_cell.sh` counts 8 hours an iteration for the control and 10 for the other runs when it sets the links of a
chain (11 hours of each 12-hour link, plus one spare): 8 links for `control 9`, 10 for the others. A link leaves at
once when the target is reached.

## 7. How a result is read

- Solved of the 247 development cases a truth-built sequence repairs, with the cases gained and lost against the
  run's baseline. The supervised model solves 198; stage B solved 213 after 41 steps (24 gained, 9 lost) and
  208 after 65 (24 gained, 14 lost).
- The runs from stage B are compared with stage B's 213 by the driver. Their comparison with the supervised
  model's 198 is not printed; it is made from the stored episodes.
- `c1_from_sft` against stage B changes seven settings at once and nothing else. It has stage B's seed, so it
  draws stage B's cases in every iteration, and its first rollout samples them from the same adapter with stage
  B's seeds; the two runs part at the first forks and the first update. The control has the same seed, so the
  control against stage B is the forks alone.
- **The line to watch in every iteration**: `focus, cases repaired by the starting adapter: ... episodes repaired
  X of 96`. In stage B it read 91, 81, 63 and 75 of 96 in iterations 5 to 8 (sampled by the adapters after 33,
  41, 49 and 57 steps); the evaluation after 65 steps then came out five below the one after 41. This cell has
  no rule that stops a run on it.
- Mean actions an episode and the solver calls of an evaluation (`status_cell.sh` prints both).

## 8. Local checks

- `research/hpc/minimal_rl_20261128/test_cell.py` (29 tests): the scripts parse; other cells' folders are only
  read; the configs differ as section 3 says; the first arm draws stage B's cases in each of nine iterations (on
  a split of the size the supervised model's pass left) and drew others under its former seed; the smokes differ
  from their runs in size alone; the stages run on
  stand-ins for the driver, the evaluation and the adoption (the order of phases, what each run waits for, a
  failed update, the training pass and its closing job); the submit script runs on stand-ins for `sbatch` and
  `squeue` (what each command submits, the links of a chain, what is refused until the training pass is there);
  the status reader reads a run of the real driver with forks, deterrence rows and the dual clip, and shows the
  dual clip's count from the update's clip check (section 10 has why).
- In the same file, a dry run of every run's own settings: the reward, the rows, the forks and the update of each
  of the four run configs, as they are, through the real driver for three iterations. Replaced are the paths, the
  size of the draw (one unrepaired and one repaired case, two steps a batch) and the model: a tiny one with no
  reference adapter, so the KL weight is zero and the bound on the first step's distance from the sampler is off.
  Every update passes its integrity checks; the first takes one step and the later ones carry the optimizer; the
  skip leaves out the cases whose greedy episode ends solved and declared; the deterrence gate is asked of every
  harmful branch.
- In the same file, a preemption: the real driver's update with deterrence rows, the dual clip and the cap is cut
  on the second row of its second step and started again. It trains the rows picked before the cut and ends at
  the adapter of the update that was not cut.
- `research/minimal_env/test_adopt_evaluation.py` (5 tests): an iteration's evaluation becomes the baseline of a
  run that starts from its adapter, with no policy built; the iteration's own folder and the folder of its
  episodes do not; a skipped evaluation, a missing episode, other totals and unrecorded settings are refused.
- In those tests the environment and the scoring are the real ones, on freshly generated cases. The model is a
  stand-in that decides from the observation alone.
- The repository's suite at 1f4b299 (2026-11-29, without the cells' `test_cell.py`, which run one file at a
  time): 3,100 passed, 20 skipped, 547 subtests passed, 1 failed. The one is
  `tests/test_hif_operating_point_regulation.py`, the OpenDSS divergence under load, which passes alone. Before
  section 2's line was moved back the same run had three more failures, the subtests of the renderer test. The
  twelve cells' `test_cell.py` pass (194 tests), and the build's own `test_cell_20261128.py` (3).

## 9. Not checked, and what is open

Not checked:

- **On the real model, only the first smoke has run** (section 10): the first arm's settings at the size of four
  cases and five optimizer steps. Still run with stand-ins and tiny models alone: the dual clip taking a token
  out (it took none), the cap binding on a taught call (the report keeps no count of it), the deterrence rows,
  the start from stage B with another adapter as the KL reference, and a batch of full size (eight steps of four
  groups each).
- The cluster could not be reached while the cell was prepared. Both points left open then were read at the
  deploy (section 10): stage B's `iteration_005` holds its adapter, `evaluation.json` and 300 episodes, and
  stage B's third evaluation is in.
- The candidate decoding in `psse_env/dagger/research_policy_factory.py` (`generate_candidates`) is off in every
  config (`state_beam_size` 0, `tool_beam_size` 1) and was not reviewed for this cell. The split of
  `generate_text` it brought was (section 2).
- Every cost in section 6.

Settled by the user on 2026-11-30:

1. **The first arm's seed is stage B's** (20261122; section 2).
2. **The runs from stage B start from `iteration_005`** (41 steps, 213, stage B's best evaluated adapter): the
   training pass of that adapter is complete (section 10). A later change of the iteration needs new folders for
   the pass and for the adopted evaluation: the pass skips a case whose episode file is there, whichever adapter
   wrote it (section 10, the reviewer's comment).
3. **The control is left unsubmitted for now** (about 35 to 65 card-hours).

Open, all the user's:

1. Whether the control runs later.
2. Whether the deterrence arm runs, after its smoke shows how many rows it has.
3. The fifth arm: its `forks.min_gain` of 0.02 and what its costs make a saved action worth.

## 10. Cluster record

**Deployed 2026-11-29, 22:43 to 22:55 UTC, on the user's word ("Yes, deploy")**, with
`deploy_from_windows.sh f1939205c1bd464c6d676367eef1d2bf9e2ee436`. The cell's source was cloned from stage B's (at
600049b) and moved to f193920 by a bundle of 187,714 bytes. Every check of the deploy passed: the supervised
adapter, its development evaluation and its training pass are there; the two files the configs name in stage B's
source are the files this cell's source holds; stage B's `iteration_005` holds its adapter, `evaluation.json` and
300 episodes; both suites have the planned checksums. **Nothing was submitted**, and no job of this user was
queued. (This record was committed after the deploy: the cluster's source holds the README as of f193920.)

Read after it, without writing anything there: the source is at f193920 with nothing changed; no script and no
config holds a carriage return, and every script passes `bash -n`; the nine sources this cell runs that changed
since stage B's commit parse under the job environment's Python (3.12.13; this machine runs 3.13);
`status_cell.sh` runs. An ssh call took about 30 s that evening, so the deploy took 11 minutes.

**Submitted 2026-11-29, 23:53 UTC, on the user's word ("Yes, submit it")**: `submit_cell.sh c1-smoke`, which is
`mrc-c1_from_sft_smoke`, job 25123218, from the source at f193920: two small iterations of the first arm in one
job with a four-hour limit. It started within two minutes, on ga020. Section 5 says what it is read for.

**The first smoke, read 2026-11-30, 01:38 UTC: complete, and every point of section 5 holds.** Job 25123218 took
1.6 card-hours in two stints with two workers each: 30 minutes on an A100 of 80 GB (ga020), cut by a preemption
during the forks of the first iteration, and 67 minutes on an RTX PRO 6000 Blackwell of 96 GB (gr104). After the
preemption the rollout phase sampled no group a second time and kept the fork case written before the cut. No log
holds a traceback or a memory failure, and the job left with its completion marker.

| | Iteration 0 | Iteration 1 |
| --- | --- | --- |
| Sampled episodes | 8 in 4 groups | 8 in 4 groups |
| Sampled episodes repaired: of the 3 cases the starting adapter leaves unrepaired; of the 1 it repairs | 0 of 6; 2 of 2 | 0 of 6; 2 of 2 |
| Groups whose samples differ in reward | 4 | 1 |
| Cases forked; not forked, as no branch can beat them | 3; 1 | 3; 1 |
| Forked states, branches | 22, 102 | 17, 78 |
| Unrepaired greedy episodes that one forced step repairs | 3 of 3 | 3 of 3 |
| Fork rows in the update, of the branches kept | 4 of 4, none unrendered | 4 of 4, none unrendered |
| Rows: sampled with an advantage, preservation, fork | 40, 0, 4 | 8, 13, 4 |
| Optimizer steps (rows a step) | 1 (44), new optimizer | 4 (9, 4, 7, 5), optimizer carried from step 1 to 5 |
| Policy loss by step | 0.049 | 0.0013, 0, 0, 0 |
| Supervised loss by step | 0.513 | 0.537, 0, 2.339, 0.148 |
| KL to the supervised model by step | 0 | 0.0007, 0.0000001, 0.0003, 0.0088 |
| Gradient norm by step | 2.52 | 1.67, 0.00001, 1.08, 0.98 |
| Tokens the dual clip took out of the gradient | 0 | 0 in each step |
| First step against the sampled log-probabilities: mean distance (limit 0.2), largest, tokens beyond the clip range | 0.0064, 0.44, 9 of 723 | 0.00009, 0.006, 0 of 151 |
| Integrity checks | ok, no failure, no warning | ok, no failure, no warning |
| Update | 11.8 minutes, 16.1 s a row | 6.0 minutes, 14.5 s a row |
| Forks, the workers' summed time | 0.42 h, 15.0 s a branch | 0.29 h, 13.3 s a branch |
| The 8 development cases, solved (before any update: 4) | 4, none gained or lost | 5, one gained, none lost |

Against section 5:

- **One step, then four with the optimizer carried.** Yes.
- **The fork rows render and train, the KL is finite, the integrity checks pass.** Yes. The KL of the first step
  is exactly zero because the model is its own reference there; it is above zero from the second update on.
- **The zeros of the second update come from the smoke's size.** A step holds whole groups, and four groups went
  into four steps. Three groups had no reward spread, so their rows are preservation rows: no advantage, the KL
  term alone. The case that was not forked has no fork row either, so its step (the second) had a gradient norm
  of 0.00001. A run puts 32 groups into eight steps.
- **`cases no branch can beat, not forked`**: one in each iteration, the one drawn case whose greedy episode ends
  solved and declared.
- **The dual clip took no token out** in any of the five steps. The largest distance from the sampler was 0.44 in
  the logarithm, and the dual clip acts from log 3 = 1.10. It has still not acted on the real model.
- **Memory**: 66,361 MiB at the peak with two workers (the evaluations and the rollout with forks), the same on
  both cards, which leaves about 15 GB of an 80 GB card. An update, one process, peaked at about 38 GB.
- **Time**: section 6. The reference pass the KL term adds on fork rows does not show in the time a row at this
  share of fork rows (4 of 44 and 4 of 25).

What the smoke does not show:

- **Whether the cap `log 0.75` ever binds.** The report keeps no count of taught calls at the cap. In the first
  step of a batch it cannot bind: a taught call is another tool than the model's own first choice at that
  state, so the model gives it at most 0.5. It can bind only in a later step of a batch, after earlier steps
  have moved the model.
- The dual clip acting, a batch of full size, the deterrence rows and the start from stage B (section 9).
- **A score.** Eight development cases and five optimizer steps say nothing about the arm.

One number to keep: the first update trained, on the Blackwell card, rows sampled on the A100 before the
preemption. Its recomputed log-probabilities lay 0.0064 from the sampled ones on average (0.06 on the tokens the
model is unsure of), against 0.00009 in the second update, sampled and trained on one card. Stage B's first
steps lay between 0.0005 and 0.0051, and the limit is 0.2.

**Correction to the status script (2026-11-30, the user's finding).** `status_cell.sh` took the dual clip's count
from the update's on-policy check. That record holds a counter of the same name which nothing fills: the
on-policy check is recorded without the advantage, and only the clip check counts the tokens the dual clip takes
out. The line read zero whatever happened. The smoke's reading above stands on another read: the two update
reports themselves, read on 2026-11-30 at 01:41 UTC, hold zero in the clip check of each of the five steps. The
script reads the clip check since the commit that changed the seed (64c23b8), and it says so when a run has no
dual clip. Read again with the corrected script on 2026-11-30 at 02:55 UTC, the smoke's two lines are `[0]` and
`[0, 0, 0, 0]`.

**Redeployed 2026-11-30, 02:45 to 02:51 UTC, on the user's word**, with
`deploy_from_windows.sh 64c23b88a2747c0659100e677a3ec4a13c1c1bc3`: the source moved from f193920 to 64c23b8 by a
bundle of 11,930 bytes. Every check of the deploy passed, and no job of the cell was queued. The commit holds the
first arm's seed and the corrected status script (section 2). Read after it, without writing anything there:

- The source is at 64c23b8 with nothing changed, and every script parses.
- The first arm, its smoke and stage B's config hold the same seed, training suite, starting adapter, samples a
  case and focus settings.
- **The draw is stage B's.** Recomputed from the deployed config on the split of the supervised model's pass (502
  unrepaired and 1,591 repaired cases of the 2,093 with a sequence), each of the nine iterations draws the 32
  cases stage B recorded (`out/forks/iteration_00N/roots.json`), in the same order. Under the former seed an
  iteration shared at most one case with stage B's.
- The baseline the run adopts is the supervised model's evaluation of the development cases (198 solved): its
  settings and its adapter are the run's.

**Submitted 2026-11-30, 02:53 UTC, on the user's word ("Redeploy, then submit c1-sft 9 and train-pass (leave
control unsubmitted for now)")**, from the source at 64c23b8:

| Command | Jobs |
| --- | --- |
| `submit_cell.sh c1-sft 9` | `mrc-c1_from_sft`, from iteration 0 to 9: ten links, jobs 25135796 to 25135805, each after the one before it |
| `submit_cell.sh train-pass` | `mrc-train-pass`: four parts, jobs 25135862 to 25135865, and the closing job 25135866 after them |

Read at 02:56 UTC: the first link of the run started within a minute, on an H200 (gh112), with two workers. It
took the supervised model's evaluation as its baseline (198 of the 247 a truth-built sequence repairs) and began
its first rollout at 02:56:21. All four parts of the pass were running three minutes after their submission
(gh112 and gh115).

**The training pass closed 2026-11-30, 05:05 UTC** (read at 05:06 UTC). No preemption and no traceback in any of
its five jobs.

- The four parts ran from 02:56 to between 04:55 and 05:01 UTC on H200s (gh112 and gh115), two shards at a time
  each: 8.1 card-hours for the 2,093 cases (13.9 s of card time a case), at 91% to 96% mean utilization and
  67.8 GB at the peak.
- The closing job (25135866) took 2.5 minutes on an RTX PRO 6000 Blackwell (gr103). Its first step adopted stage
  B's evaluation of the adapter: 300 episodes copied to `out/eval_dev300_stageb`, and the totals of the copy are
  the totals stage B's driver wrote (compared again after the job: equal). That is 213 of the 247 development
  cases a truth-built sequence repairs (168 of the 184 the rule expert solves, 45 of the 63 only the truth-built
  sequence repairs), 211 strict, 51 false claims and 5.22 actions an episode. It then wrote the pass's summary.

Stage B's adapter (`iteration_005`) against the supervised model on the 2,093 training cases with a truth-built
sequence, both greedy under the same settings:

| | Supervised model | Stage B's adapter |
| --- | ---: | ---: |
| Repaired | 1,591 | 1,747 |
| Left unrepaired (the pool a run from the adapter draws 20 cases an iteration from) | 502 | 346 |
| Gained / lost against the supervised model | | 248 / 92 |
| Strict | 1,564 | 1,691 |
| Repaired and declared resolved | 1,590 | 1,681 |
| Repaired, then declared unresolved | 1 | 66 |
| False resolved | 267 | 149 |
| Declared unresolved on an unrepaired case | 217 | 175 |
| Budget exhausted | 18 | 22 |
| Episodes with a damaged healthy object (objects damaged) | 160 (302) | 171 (265) |
| Tool errors (episodes with one) | 643 (279) | 667 (239) |
| True errors repaired, of 4,450 | 3,877 | 4,092 |
| Mean actions | 4.41 | 5.12 |

Repaired cases by class:

| Class | Cases | Supervised model | Stage B's adapter | Difference |
| --- | ---: | ---: | ---: | ---: |
| `cb2_dangling` | 120 | 53 | 106 | +53 |
| `cb2_mixed` | 90 | 40 | 74 | +34 |
| `meter_rx2` | 201 | 131 | 160 | +29 |
| `cb2_split` | 90 | 44 | 70 | +26 |
| `rx_cb_meter` | 254 | 194 | 212 | +18 |
| `rx2_distant` | 201 | 158 | 167 | +9 |
| `meter_on_rx` | 130 | 110 | 118 | +8 |
| `rx_cb_shared_bus` | 114 | 81 | 88 | +7 |
| `rx2_adjacent` | 177 | 142 | 143 | +1 |
| `rx_cb_distant` | 273 | 211 | 212 | +1 |
| `control_rx` | 93 | 90 | 88 | -2 |
| `rx_cb_same_line` | 150 | 150 | 147 | -3 |
| `control_cb` | 100 | 98 | 93 | -5 |
| `control_meter` | 100 | 89 | 69 | -20 |

- The three two-breaker classes hold 113 of the net gain of 156: 137 of their 300 cases were repaired before and
  250 are now. The three single-error classes lose 27 (277 of 293 before, 250 now), 20 of them in
  `control_meter`.
- This is not a held-out score. Stage B's six updates up to this adapter were made on 192 of these cases (120
  the supervised model leaves unrepaired and 72 it repairs). The held-out score is the development evaluation
  above: 213 against 198.
- What the runs from stage B read is there: a pool of 346 unrepaired and 1,747 repaired cases
  (`out/train_pass_stageb`) and the baseline of 213 (`out/eval_dev300_stageb`). `submit_cell.sh` no longer
  refuses `deterrence-smoke`, `c1-stageb` and `c1-deterrence`. None is submitted.

**A reviewer's comment on the pass, passed on by the user on 2026-11-30.** Both of its points about the code
are right:

- The adoption is the closing job's first step, after the parts. It loads no model and could have run before
  them. A refusal there would have lost nothing of the pass, since the closing job alone is rerun, and it did
  not refuse.
- `research.minimal_env.evaluate` skips a case whose episode file is there, and an episode file names no
  adapter. A pass resumed in the same folder for another adapter would mix the two under the new adapter's name.
  With the summary written the gap is closed for this folder: the driver refuses a pass of another adapter, and
  the adoption refuses a folder adopted from another iteration. A change of the iteration still needs new
  folder names (section 9). No guard was added.

**The run's first rollout, read 2026-11-30, 05:06 UTC.** The rollout phase took 2.2 hours on the H200 with two
workers (02:56 to 05:06 UTC, no preemption, 90% mean utilization, 67.2 GB at the peak), and the first update
began. The run's `iteration_000/roots.json` is byte for byte stage B's (read at 05:08 UTC): the cases, the
adapter and the sampling seeds are those of stage B's first iteration.

- Sampled: 256 episodes in 32 groups, 102 repaired, 85 false claims, 56 declared unresolved, 13 out of budget,
  5.41 actions an episode. The samples of 21 groups differ in reward.
- Of the 20 cases the supervised model leaves unrepaired, 6 have a repaired sample (12 of 160 episodes). Of the
  12 it repairs, **90 of 96 episodes are repaired** (the line to watch; stage B's iterations 5 to 8: 91, 81, 63
  and 75).
- Forks: 12 cases were not forked, as no branch can beat them. The others gave 171 states and 558 branches in
  2.03 hours of the workers' summed time (13.1 s a branch). Stage B's first iteration forked the same cases from
  170 states with 1,004 branches in 4.32 hours, so this run's forks took 47% of that time.
- 28 states have a branch to teach (stage B's first update had 27 fork rows), and 15 of them repair an
  unrepaired case. One forced step repairs 14 of the 20 unrepaired greedy episodes. By tool: `finish` 11, `undo`
  6, `inspect` 5, `correct_parameters` 3, `correct_topology` 3. Margins run from 0.11 to 1.51 with a median of
  0.98. Every forced prefix is canonical (387 of 387).

**Submitted 2026-11-30, 06:00 UTC, on the user's word ("Yes, submit it")**: `submit_cell.sh deterrence-smoke`,
which is `mrc-c1_deterrence_smoke`, job 25154254, from the source at 64c23b8: two small iterations of the
deterrence arm in one job with a four-hour limit. It is the first run of the cell to start from stage B's
adapter, with the supervised adapter as the KL reference, and the first to read the pool the training pass made.
Section 5 says what it is read for. It started within a minute, on gr101. The two runs from stage B
(`c1-stageb`, `c1-deterrence`) wait for its reading. **The user's word for them, 2026-11-30: "Submit the jobs
once the smoke finished."** Read as: once it has finished cleanly (its completion marker, no traceback, both
updates through their integrity checks, the start from stage B's adapter with the supervised adapter as the KL
reference). If it shows no deterrence row in either update, `c1-deterrence` is held for the user.

**The run's first update, read 2026-11-30, 06:37 UTC: one step on 436 rows, and every integrity check passed.**
Iteration 0 took 3.7 card-hours on the H200 (rollout with forks 2.2, update 1.5). Stage B's first iteration is
the same 32 cases from the same adapter under the same seeds, so the two stand side by side:

| | This run, iteration 0 | Stage B, iteration 0 |
| --- | ---: | ---: |
| Sampled episodes repaired, of 256 | 102 | 99 |
| Of the 160 on cases the supervised model leaves unrepaired (cases with a repaired sample, of 20) | 12 (6) | 9 (4) |
| Of the 96 on cases it repairs | 90 | 90 |
| False resolved; declared unresolved; out of budget | 85; 56; 13 | 90; 52; 15 |
| Mean actions | 5.41 | 5.45 |
| Unrepaired greedy episodes; those one forced step repairs | 20; 14 | 20; 14 |
| Cases not forked, as no branch can beat them | 12 | no such skip |
| Forked states; branches | 171; 558 | 170; 1,004 |
| Forks, the workers' summed time | 2.03 h | 4.32 h |
| Branches kept to teach (those that repair an unrepaired case) | 28 (15) | 27 (14) |
| By tool: `finish`, `undo`, `inspect`, `correct_parameters`, `correct_topology` | 11, 6, 5, 3, 3 | 12, 5, 4, 3, 3 |
| Rows: sampled with an advantage, preservation, fork | 354, 54, 28 | 348, 54, 27 |
| Policy loss; supervised loss; gradient norm before clipping | 0.087; 0.639; 5.33 | 0.034; 0.580; 4.56 |
| First step against the sampled log-probabilities: mean distance, on the tokens the model is unsure of, largest | 0.00054, 0.0079, 0.74 | 0.00078, 0.0094, 0.71 |
| Tokens beyond the clip range | 7 of 22,118 | 11 of 15,664 |
| Tokens the dual clip took out | 0 | no dual clip |
| Update | 1.40 h, 11.5 s a row | 1.77 h, 14.9 s a row |

- **The draw and the greedy episodes are stage B's; the sampled episodes are close, not equal.** By class the
  same cases end unrepaired and the same ones are repaired by one forced step. The sampled episodes differ in
  places (102 against 99 repaired): a sampled token is not reproducible across cards and builds, and one that
  differs sends its episode another way.
- **The forks cost 47% of stage B's** for one more kept branch: 446 fewer branches, from the 12 cases that are
  not forked and from `forks.own_tool_samples` 0 (no further samples of the model's own tool at a state).
- **The losses are not on one scale with stage B's.** This build's reward also charges repeated tool errors (the
  mean reward of the sampled episodes is 0.029 against 0.064), so the advantages differ.
- **The dual clip took no token out.** The largest distance from the sampler was 0.74 in the logarithm, and the
  dual clip acts from log 3 = 1.10. It has still not acted on the real model.
- **Memory**: the update, one process, peaked at 40.0 GB on the card; the rollout with two workers at 67.2 GB.
- Not shown yet: a batch of eight steps (iteration 1), where the optimizer is carried, the KL term is above
  zero and the cap on a taught call can bind.

The deterrence smoke at that read (06:37 UTC, 36 minutes in, on gr101 with two workers): it started from stage
B's adapter, solved 6 of its 8 development cases before any update, and is in its first rollout.

**What the deploy settles for the baseline of the runs from stage B** (section 2). `iteration_005/evaluation` holds
`episodes/` and no `evaluation.json`, and the iteration's `evaluation.json` records its settings in the driver's
spelling (`precision`, `prompt_limits`), which is what `adopt_evaluation.py` reads. `research/minimal_env/evaluate.py`
and `repair_breakdown.py` are unchanged since stage B's commit, so the copied episodes summarize to the totals
stage B recorded.

**Stage B is complete (read 2026-11-29, 22:42 UTC): nine iterations, 65 optimizer steps, three evaluations.**

| Adapter | Optimizer steps | Solved of 247 | Strict | Gained / lost against the supervised model | False resolved | Episodes with a damaged healthy object | Tool errors | Mean actions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Supervised model | 0 | 198 | 198 | | 72 | 27 | | 4.45 |
| `iteration_002` | 17 | 208 | 205 | 18 / 8 | 61 | 32 | 109 | 4.97 |
| `iteration_005` | 41 | 213 | 211 | 24 / 9 | 51 | 23 | 121 | 5.22 |
| `iteration_008` | 65 | 208 | 206 | 24 / 14 | 30 | 16 | 126 | 6.45 |

- By group after 65 steps: 41 of the 63 cases only a truth-built sequence repairs (45 after 41 steps) and 167 of
  the 184 the rule expert solves (168).
- The sampled episodes of the cases the starting adapter repairs, repaired of 96: 91, 81, 63, 75 in iterations 5
  to 8. All sampled episodes solved, of 256: 164, 146, 134, 145. Mean actions of a sampled episode: 5.82, 6.56,
  7.64, 7.48.
- The update's KL to the supervised model a step: 0.10 to 0.18, 0.15 to 0.24, 0.27 to 0.34, 0.31 to 0.40 in
  iterations 5 to 8, on 831, 1,051, 1,353 and 1,347 rows.
- Episode time, for section 6: the supervised model's training pass took 17.2 hours for 2,093 cases (29.6 s a
  case); stage B's development evaluation of `iteration_005` took 3.21 hours for 300 cases (38.5 s a case). Two
  workers share a card of 70 GB or more.

Reading: the evaluation after 65 steps is five below the one after 41. It loses five more of the cases the
supervised model solved (14 against 9) and gains the same number (24); it makes 21 fewer false claims and takes
1.2 more actions an episode. `iteration_005` stays stage B's best evaluated adapter.
