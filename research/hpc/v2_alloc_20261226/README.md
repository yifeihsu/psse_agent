# Full-spectrum RL arm on adaptive rollout allocation

**State (2026-12-26, evening UTC): the run is held, on the user's word. No run was launched and no job of the
cell is queued. The folder on torch stands at `3525b4d` with the shake-down's results on checkpoint-1408 of the
SFT-v2.1 pass: the check passed; the smoke of `plain` completed a round in small through one preemption; the
smoke of `forks` used up its time inside the fork search; no sampled episode and no fork branch repaired its case
(section 11). After it the fork arms were changed on this machine only (section 12): a fork row now needs a
branch that ends repaired and declared, and a smoke of an arm with forks forks a case at its first state only.
The folder on torch is sealed with the earlier settings, so the change takes effect in a new folder at the next
deploy.**
The launch, like every later cluster step, needs the user's word.

## 1. What the arm is

One run of the RL driver (`research/minimal_env/rl_train.py`) under `minimal_env_v2`, from a supervised adapter
of that contract (SFT-v2.1; which checkpoint is named when the run is pinned).

Every round:

1. **Draw** one training case of each of the 32 error classes (32 cases).
2. **Screen** each with 4 sampled episodes.
3. **Stop** a case all four solve. **Top up** every other case to 8.
4. **Fork** the cases none of whose 8 samples is solved (arms `forks` and `looks`).
5. **Update** on the groups whose returns differ by 0.2 or more, plus one supervised row for every forked state
   with a branch that ends repaired and declared (a return of at least 0.55) and returns more than going on could
   still reach. A forked case that no branch repairs gives no row.
6. **Evaluate** after every fourth round on the 767 development cases (714 the true diagnosis repairs).

| Arm | What is forced on an unsolved case |
| --- | --- |
| `forks` | every other tool, once, at every state of the adapter's greedy episode (the fork arm of the first contract) |
| `looks` | only looks: the `inspect` the policy writes, and the looks at the phasors and at the spectra given whole |
| `plain` | nothing: the allocation alone (the control) |

The three configs are identical outside the forks, and `forks` and `looks` give rows by the same rule
(`test_arm.py` checks both).

## 2. Settings, and where each comes from

| Block | Setting | From |
| --- | --- | --- |
| Rule | screen 4, mixed to 8, unsolved to 8, policy rows from a return spread of 0.2, plain GRPO's baseline | `psse_env/rl/allocation.py`; the user's word of 2026-12-25 |
| Draw | one case of every `compound_class` a round | the same |
| Forks | `min_gain` 0.1, a refused forced call ends its branch, looks that show nothing new are left out, a case whose greedy episode is within 0.1 of the best return is not forked | `research/hpc/minimal_rl_20261128/rl_stage_c1_from_sft.json` |
| Which branch gives a row | one whose episode returns at least 0.55, the line the rule calls solved (`forks.min_target_return`) | added 2026-12-26 on the user's word, after the first smoke of `forks` (sections 11 and 12) |
| Fork rows | one weight per case of the step, the row bound scaled by the weight, KL on them too, no push above a call probability of 0.75 | `rl_stage_c1_from_sft.json` again |
| Update | learning rate 1.5e-5, KL 0.04 to the start, clip 0.2 against the sampler, DAPO, 1 step while the optimizer is new and 8 a round after, gradient log on | G0 of `v2_probe_20261214`; the log is new |
| Reward | the second contract's, with the charge for repeated tool errors | G0 |
| Episode | 16 calls, 2 versions' tables, prompts up to 32,768 tokens | G0 |

**Why the ladder ends at eight.** The driver's example takes a case nothing solved in 8 samples to 16. Here such a
case goes to the forks instead. By my estimate from G0's two rounds, the second rung would cost about 100 episodes
and their update rows a round (about 12 cases x 8) to spare the forks one to three cases. `plain` has the same
ladder so that the arms differ in the forks alone. Changing it is one value (`ALLOCATION` in `arm.py`).

**What is not filtered.** 34 of the roster's 512 cases are not repaired even by the true diagnosis (478 are).
They stay in: the choice of cases reads no outcome. Such a case is unsolved in every sample, so it is forked each
time it is drawn, without result (about 2 of a round's 32 cases).

**Which branch gives a row.** Read on returns alone, a forked case that no branch repairs still has a best
branch: to declare it unresolved at once. That ends above the failed own episode by the false claim it avoids and
the actions it saves, so it was a row. The arm forks exactly the cases its samples did not solve, and from a start
that repairs little nearly every row would be that call (section 11: the first smoke found nothing else). So a
row now needs a branch whose whole episode returns 0.55 or more. Under this reward that is an episode that ends
repaired and declared resolved: any other returns 0.5 at most. Three kinds of branch therefore give no row:

- one that hands the case off ("unresolved"), whatever it saves;
- one that repairs the case and does not say so (0.5 less its costs);
- one that repairs and declares it but is charged enough for refused calls to fall under the line: more than
  0.29 for an episode of 16 actions, which returns 0.84 before those charges.

A row that stays is weighted by the same rule: how far its branch lies above what going on can still reach.
What going on can still reach no longer counts a hand-off at a later state, so a repairing row that stood
before one is now measured against the own return and weighs more, by that hand-off's margin. The line is the
scalar return's and nothing else is read: the repaired flags stay in `fork_audit/`. The search is the same and
costs the same. The harness's two `finish` calls are still tried at every state (they need no model call), so
the audit still shows what a hand-off would have returned.

**What the fork arms no longer train: when to declare a case unresolved.** The smoke showed a clear signal for
it (a hand-off returned -0.01 to -0.28 where every claim of success returned -0.51 or less). That decision is
one the project lists for RL (calibrated abstention). If it is to be trained it wants an arm of its own, named
as such, so that its effect can be read apart from the repairs. None is built.

## 3. Data

- **Training roster** (`output/v2_alloc_20261226/data`, 298 MB, not in git; built by `arm.py roster`): 512 cases,
  16 of each class, from the 2,872 training cases of the SFT-v2.1 selection. None of the 192 cases that pass held
  out. No case shares an id, a physical fingerprint or its readings with any of the 767 development cases. One
  case a class a round, so 16 rounds pass before a case repeats. `roster.json` names every case and the digests of
  its sources; `SHA256SUMS` is checked at every job start.
- **Development suite**: `/scratch/yx3882/minimal_v2_sft_20261207/data/suites/dev` (on torch already, read in place).
- **Old cases**: `/scratch/yx3882/compound_rl_20261107/data/suites/ieee14_dev300.json` (stage `old300`).

## 4. The starting adapter

Not chosen here. `submit.sh preflight NAME ADAPTER` names it: the stage copies the adapter's files into
`frozen/NAME` (a supervised pass that is still running rotates its checkpoints away), writes the three arms'
configs and `out/anchor.json`. From then on every phase refuses another adapter, roster or config.

A folder is bound to one adapter. A run from another checkpoint takes a folder of its own: deploy again with
`V2AL_HOME=/scratch/yx3882/<another folder>` and run that folder's `submit.sh` with the same variable set.

## 5. No rule and no truth in the training path

- The rule reads a sample's scalar return and the tokens the policy sampled. The class label is read by the draw
  and by the report's table by class, and is in no record the update reads.
- Sampled episodes are stored scalar-only: observations, calls, sampling records, one return.
- A forked case is stored without its repaired flags and its class. The record as the fork code wrote it goes to
  `out/<arm>/fork_audit/`, which no update reads (`arm.py forks ARM ITERATION` reads it afterwards). Which rows are
  kept is decided on returns alone.
- "Repaired" in the rule for a fork row is a line on the scalar return (0.55), the same line the rule draws for a
  solved sample. The repaired flag is not read: a branch marked as repairing that returns under the line gives
  no row, and one above it gives a row whatever its mark (`psse_env/minimal/test_forks.py`).
- No tool is gated and no order is prescribed. `looks` restricts which calls the harness forces, from the tool's
  name alone; it does not say when the policy should look.

## 6. What a round costs (my estimates, not measurements of this cell)

From G0, G1 and G2 on the same contract (10.95 s a model call, 24 s an update row) and from the plan sizes
measured on 64 roster cases without a model (12.1 planned branches a state when every other tool is forced, 2.0
when only looks are).

| Part | One card | Basis |
| --- | --- | --- |
| Rollouts, about 240 episodes | about 2.5 h | G0: 256 episodes in 2 h 33 min on an RTX PRO 6000 |
| Forks, about 12 cases, `forks` | 15 to 22 process-hours, so 5 to 11 h | about 400 to 600 model calls a case |
| Forks, about 12 cases, `looks` | 3 to 4 process-hours, so 1 to 2 h | about 90 to 110 model calls a case |
| Update, about 1,000 rows | 7 to 10 h | G1, G2: 7.3 to 8.1 card-hours unbroken; G0: 10.2 with eight starts |
| Evaluation, every fourth round | 2 to 4 h | 767 cases, about 8 process-hours |

A round is therefore about 15 to 21 card-hours for `forks`, 11 to 14 for `looks`, 10 to 13 for `plain`; eight
rounds about 130 to 180, 95 to 120 and 85 to 110, with the baseline and two evaluations. The smoke measures the
first three lines on the real model before a run is launched.

### Measured by the two smokes (2026-12-26, checkpoint-1408; the record is section 11)

| What | Measured | On |
| --- | --- | --- |
| A model call while sampling | about 6.8 s | B200, four workers on the card; 136 calls |
| A model call inside a fork branch | 10.4 s | RTX PRO 6000, two workers on the card; 714 calls |
| A sampled episode | 8.5 calls, about 58 s of one worker | B200; a worker's start-up about 4 min |
| A fork branch | 57 s on average (median 43, longest 229), 5.4 calls | RTX PRO 6000; 133 branches |
| The forks of one state | 12.7 branches, 9.6 min of one worker | RTX PRO 6000; the one case searched whole |
| An update row | about 16 s | B200; 95 rows |
| An evaluated case | 73 s of one worker (49 to 102), 8 actions | B200, four workers; 4 cases |

The basis of the estimates holds: 10.95 s a call and 24 s a row were read on an RTX PRO 6000, and a case of
eight states comes to about 550 calls. Two things differ at this checkpoint. No sampled episode repaired its
case, so nearly all 32 cases of a round would be forked where the estimate took about 12; and an evaluated case
took 8 actions. For a start like this one (256 episodes a round, 1,000 to 1,600 update rows, about 29 forked
cases of 6 to 9 states), my corrected estimates in card-hours are:

| Part | B200 (four workers) | RTX PRO 6000 (two workers) |
| --- | --- | --- |
| Rollouts, 256 episodes | about 1 | about 3 |
| Forks, `forks` | 4.5 to 7 | 14 to 21 |
| Update | 4.5 to 7 | 7 to 11 |
| Evaluation of the 767 cases | about 4 | about 10 |
| A round of `plain` | 5.5 to 8 | 10 to 14 |
| A round of `forks` | 10 to 15 | 24 to 35 |
| Eight rounds with three evaluations, `plain` | 56 to 76 | 109 to 141 |
| Eight rounds with three evaluations, `forks` | 92 to 132 | 221 to 309 |

These rest on little: one case searched whole (three states), four evaluated cases, and an update whose rows
were timed across a preemption. The B200 column scales the fork time by the two cards' seconds a call. A run
takes whichever card the queue gives it.

The floor on a fork row's branch (section 2) changes which branches give rows, not the search: the fork lines
above stand. From a start like this one the `forks` arm would pay them for almost no row.

### A smoke's size and time (changed 2026-12-26, section 12)

A smoke draws 4 cases, screens each with 2 episodes and tops up to 4, updates once and evaluates 4 development
cases. A smoke of `forks` or `looks` also forks every case none of whose samples is solved, **at its first state
only** (`allocation.fork_max_states` 1). The first smoke of `forks` forked its cases whole and ran out of time.

| Part of a smoke | Measured | On |
| --- | --- | --- |
| Sampling, 16 episodes | 9 min 46 s; about 14 min | B200 (four workers); RTX PRO 6000 (two workers) |
| Update, 95 rows | about 27 min | B200, across a preemption (16 s a row) |
| Evaluation, 4 cases, and the round's close | about 4 min | B200 |
| The forks of a case's first state, every tool | 12.2, 15.0 and 16.6 min of one worker; 13 branches each | RTX PRO 6000, the three cases the first smoke began |
| The same, looks only | 4.3 to 6.3 min of one worker; 2 branches each | the same branches |

My estimates of a whole smoke from these, in minutes of one card. Only the first row of the first column is a
measurement of a whole smoke (0.73 card-hours).

| Smoke | B200 (four workers) | RTX PRO 6000 (two workers) | A card with one worker (A100, H100) | Time a start has | Job limit |
| --- | --- | --- | --- | --- | --- |
| `plain` | 44 (measured) | about 65 | 55 to 80 | 95 | 1 h 45 min |
| `looks` | about 50 | 75 to 80 | 70 to 110 | 170 | 3 h |
| `forks`, all four cases forked | 55 to 60 | 90 to 100 | 90 to 150 | 170 | 3 h |

The RTX column takes 24 s an update row (the earlier arms' figure on that card). The one-worker column is not
measured at all: such a card runs each process alone, and I took its seconds a call and a row between the
B200's and the RTX PRO 6000's; a slower card would not fit. A smoke ends itself ten minutes before its job's
limit and writes its read-outs; one that is cut off goes on from its files when it is submitted again. A
preempted smoke starts again with its whole time. No card type is asked for.

What the bound leaves out of a smoke: branches at later states, which replay the calls before them. The first
smoke ran 94 of those (states 1 to 4) and none drifted from the own episode.

## 7. Order of work (each step on the user's word)

On this machine, with a live SSH master:

```bash
bash research/hpc/v2_alloc_20261226/deploy_from_windows.sh <commit40>
```

On torch:

```bash
C=/scratch/yx3882/v2_alloc_20261226/source/research/hpc/v2_alloc_20261226
bash $C/submit.sh preflight NAME /path/to/adapter     # check (no card), then the smoke of the plain arm (1 h 45 min at most)
bash $C/submit.sh smoke forks                         # before a run of forks: a round in small with forks (3 h at most)
bash $C/status.sh                                     # read-only, at any time
bash $C/submit.sh launch forks 8                      # the run: 8 rounds, links of 12 h one after the other
bash $C/submit.sh old300 forks baseline               # the old cases, for the start and later for a round
```

A link goes on from the run's manifest; one that finds the rounds done exits at once. `launch forks 12` later
continues the same run. A failed stage is submitted again after removing `jobs/<name>.id`.

**The next deploy takes a new folder.** `/scratch/yx3882/v2_alloc_20261226` is bound to checkpoint-1408 and its
six configs are sealed with the fork settings of the shake-down. The settings of section 12, like any other
starting adapter, need a folder of their own: `V2AL_HOME=/scratch/yx3882/<a new folder>` for the deploy and for
every `submit.sh` and `status.sh` call there (section 4). The deploy sends the roster again (an archive of 83
MB). The jobs are named `v2al-*` in every folder, and a deploy is refused while one is queued.

The check stage needs no card and starts within seconds. Besides the tests, the pin and the driver's check it
looks up the base model's config and weights the way the loader does, in the model cache the job's environment
names (`arm.py`, `model_files`), so a card job is not the first to find that the model is out of reach. The
cache is `/scratch/yx3882/.cache/huggingface`, set by `stage.sh` itself (`V2AL_HF_HOME` names another for a dry
run); an `HF_HOME` in the environment of the shell that submits is not used.

## 8. What was checked, and what was not

Checked on this machine:

- `test_arm.py` (13 tests then, 16 since section 12): the roster's choice and its refusals; the three configs; the look-up of the base
  model's files (found at the pinned revision; a cache without the model, a snapshot without weights and one of
  another model refused); a pinned smoke round of the
  `forks` arm through the real driver with the driver's stand-ins for the model (shards, the closing call, forks
  on the unsolved cases, the update under the arm's own settings, the evaluation); the `looks` arm forcing looks
  only; the job loop of `stage.sh` with a stand-in for `arm.py` (the order of the calls for the baseline and three
  rounds, a failed shard, a changed source; the smoke's round, its time box and a failing phase; every process
  of a job reading the model cache the cell names, whatever `HF_HOME` the job's environment came with).
- The driver's own tests for the pieces this cell leans on (`psse_env/rl/test_allocation.py`,
  `psse_env/minimal/test_forks.py`, `research/minimal_env/test_allocation_training.py`).
- The real roster through the driver's check with the real development suite, a smoke round of the `forks` and
  of the `looks` arm on real roster cases with stand-in policies, and the two deploy scripts against a local
  stand-in for the login node (section 9).
- The new and changed Python files compile under Python 3.12 (the jobs' interpreter is 3.12; this machine's 3.13).

Not checked on this machine: the real model, the cluster's scheduler and file system, the deploy against torch
itself, and what a fork branch costs on the real model. The shake-down on torch has since covered these (section
11): the deploy, the scheduler and the job loop; on the real model the sampling, the update with a preemption in
its middle, the evaluation, and the fork search with a file for every branch. Still not checked on the real
model: the close of a round that holds fork records, the update on fork rows, the `looks` arm, a round at full
size, and a run's 12-hour links.

Added with the change of section 12, on this machine (stand-ins for the model, as above):

- The floor: both fork arms carry it at the rule's solved line, and a smoke carries its arm's. A forked case
  that no forced call repairs gives no row, where the returns alone would have made "declare it unresolved" its
  row; the update then runs on the sampled rows and passes its checks; the audit still counts the cases forked
  and unrepaired. A case that a forced correction repairs gives its row as before.
- The bound: with a greedy episode of two states the run's rule forks both and its smoke the first; the first
  state's branches are the same branches in the same order, bound or not; the round's record names the bound
  where it is set and holds nothing of it where it is not, so the records of rounds made before it still verify.
- The limits: `submit.sh` against a stand-in for `sbatch` asks 1 h 45 min for the smoke of `plain` and 3 h for a
  smoke of `forks` or `looks`, each after the check, with the preemption comment and no single card type; the
  stage gives a start 95 and 170 minutes.
- Not checked: the changed smoke on the real model. Whether a smoke exercises the update **on fork rows** is not
  in the cell's hands: it needs a branch that repairs, which the model finds or does not. A smoke on a start
  that repairs nothing shows the close with fork records and an update without fork rows.

## 9. Local dry runs (2026-12-26)

- **Roster.** `arm.py roster` on the local training suite and the supervised pass's `selection_cases.json`
  (sha256 `66cdfff3...`): 512 cases, 478 of them repaired by the true diagnosis, no repeat inside the roster
  (ids, fingerprints, readings), none shared with the 767 development cases.
- **The driver's check on it**, with the 767 development cases and their reference: no problem found; 32 cases
  drawn for the first round, one of every class; 128 screen episodes a round and at most 256; no case in both
  suites; every development case in the reference.
- **A smoke round on real cases**, both fork arms, through `arm.py`'s phases (two rollout shards, the closing call,
  the update, the evaluation), with stand-in policies and the driver tests' tiny model. 4 roster cases, 14
  episodes: one case solved in the screen, one mixed, two unsolved, and those two forked. `forks`: 52 branches at
  4 states (13 a state), 8 of them refused by the environment. `looks`: 10 branches (2.5 a state), every one an
  `inspect`. In both the stored fork records hold no repaired flag, the update with its fork rows passes the
  integrity checks, and the run stands at the next round. The stand-in's greedy policy goes on along the true
  path once any forced call takes it off its script, so what its forks repair says nothing about the model.
- **Plan sizes**, no model: on 64 roster cases (2 a class), with an own episode that follows the truth-built
  sequence and leaves its last correction out, the fork code plans 12.1 branches a state when every other tool is
  forced and 2.0 when only looks are. 1,258 of the 3,206 planned calls are given whole (both outcomes of
  `finish`, both reductions, the two auxiliary looks) and need no model call for the forced step.

- **Deploy.** `deploy_from_windows.sh` with `deploy_remote.sh` against a local stand-in (a folder for the cell,
  a clone at the commit the supervised pass's source stands at for the base, a shell for `ssh`): a pack of 83 MB
  (bundle 0.5 MB, roster 82.6 MB packed), the source cloned and moved to the commit by the bundle, the roster's
  34 checksums passed, the scripts parsed and the Python files compiled; a second deploy of the same commit
  found the roster in place and changed nothing. The first run stopped at the clone: an apostrophe inside a
  `${4:?...}` message had swallowed two assignments while the script still parsed. Fixed, and `test_arm.py` now
  refuses an apostrophe in such a word.

- **The check stage.** `stage.sh check c384 <a stand-in adapter folder>` inside that stand-in deployment, with
  this machine's interpreter and the local copy of the development suite (`V2AL_DEV_SUITE`): the receipts, the
  compile, 44 tests run from the deployed clone, the pin (the adapter copied, six configs, the anchor), and the
  driver's check of the three arms and of a smoke config, each without a problem. The `smoke` and `run` stages
  need the model; their loops ran with a stand-in for `arm.py` (section 8).
- **The fix of the model cache** (`3525b4d`), before it went to torch: the commit deployed onto that stand-in
  folder as it stood, pinned and two commits behind (the roster found in place, the source moved by the bundle,
  the pinned configs untouched); then `stage.sh check` there with a stand-in model cache named by `V2AL_HF_HOME`
  and another folder in `HF_HOME`, as a job on torch gets one: 47 tests, the second pin accepted, the base
  model's files found for the three arms and the smoke config. `arm.py check` with the other folder as the
  cache is refused and names the model, the revision and the cache it looked in.

## 10. Files

| File | What it is |
| --- | --- |
| `arm.py` | the roster, the pin, the configs, the phases, the read-outs |
| `read_status.py` | a run's files in a few numbers a round; standard library only, so a login node can run it |
| `stage.sh` | one Slurm stage: `check`, `smoke`, `run`, `old300` |
| `submit.sh` | submits stages: `preflight`, `smoke`, `launch`, `old300` |
| `status.sh` | read-only: the cell's jobs and each arm's place |
| `deploy_from_windows.sh`, `deploy_remote.sh` | the source at a commit and the roster, to torch |
| `test_arm.py` | the tests above |

## 11. On torch (record)

2026-12-26, on the user's word ("Please proceed with your suggestions.", to the question whether to copy the cell
to torch and submit its shake-down on the step-1,408 checkpoint, with no eight-round run started):

- **Deployed** 05:07 to 05:14 UTC to `/scratch/yx3882/v2_alloc_20261226`: the source at
  `ec1f95e62ca699ed6d4af5964ffc1d0f23120ad0` (a bundle of 0.5 MB on a clone of the supervised pass's clone, which
  stood at `6ed788b`), the roster's 34 files checked there against their digests.
- **The starting adapter of this folder**, named `c1408`:
  `/scratch/yx3882/minimal_v2_1_sft_20261220/out/pass_base/training/checkpoint-1408`. Step 1,408 of 13,642 (10.3%
  of the pass), validation loss 0.1528, LoRA of rank 16 on `google/gemma-4-12B-it`. The pass kept it (a multiple
  of 128); it stood at step 1,432 and was not running. The check job copies it into `frozen/c1408`.
- **Submitted** 05:14:44 UTC:

  | Job | Id | What | Limit |
  | --- | --- | --- | --- |
  | `v2al-check` | 28080025 | no card: the tests, the pin, the driver's check of every arm | 1 h 30 min |
  | `v2al-smoke-plain` | 28080026 | one card, after the check: a round in small without forks | 1 h 45 min |
  | `v2al-smoke-forks` | 28080027 | one card, after the check: a round in small with forks | 1 h 45 min |

- **The check** (28080025) started two seconds after it was submitted on a CPU node (`cs641`) and completed at
  05:20:07 UTC, 5 min 21 s: the 44 tests passed under the jobs' interpreter in 146 s; checkpoint-1408 was copied
  into `frozen/c1408` (six files) and the folder bound to it; the driver's check of `forks`, `looks`, `plain` and
  of a smoke config found no problem (512 training cases, 32 drawn for the first round, 767 development cases,
  128 screen episodes a round and at most 256). The two smokes then waited for a card.
- **Both smokes failed at their first model load.** `v2al-smoke-plain` (28080026) started at 10:16:12 UTC on
  `gr101` (an RTX PRO 6000 Blackwell, 97,887 MiB: two workers) after 5 h 01 min in the queue and ended at
  10:18:25 (2 min 13 s, exit 1). `v2al-smoke-forks` (28080027) took the same card at 10:19:37 and ended at
  10:21:22 (1 min 45 s, exit 1). In both, each rollout worker read the processor from `frozen/c1408` and then
  failed on the base model: "couldn't find them in the cached files". No episode was sampled; `out/smoke_plain`
  and `out/smoke_forks` held empty folders only. About four minutes of one card were used.
- **Cause.** `stage.sh` set `HF_HOME` only when its environment had none. `submit.sh` hands a job the variables
  of the shell that submits, and the login shell on torch has `HF_HOME=/scratch/yx3882/.huggingface`, a folder
  without a model hub. The model (`google/gemma-4-12B-it` at `707f0a3b`) is under
  `/scratch/yx3882/.cache/huggingface`, which every other cell names outright. The check had passed because
  nothing in it read the model cache.
- **Fix** (`3525b4d`): `stage.sh` names the cache itself; the check looks up the base model's config and weights
  in the cache the job's environment names; the check's digest list names its seven files; tests for the first
  two (section 8), a local dry run (section 9).
- **Deployed again** 10:37:44 to 10:39:50 UTC at `3525b4dccf27d07b6769de5265b652ae73cfd635`: the roster was in
  place, the pinned configs and the adapter unchanged. The three id files of the first submission were removed
  and the same three stages **submitted again** at 10:40:33 UTC:

  | Job | Id | What | Limit |
  | --- | --- | --- | --- |
  | `v2al-check` | 28109588 | no card: the tests, the pin again, the driver's check, the model look-up | 1 h 30 min |
  | `v2al-smoke-plain` | 28109590 | one card, after the check: a round in small without forks | 1 h 45 min |
  | `v2al-smoke-forks` | 28109592 | one card, after the check: a round in small with forks | 1 h 45 min |

- **The second check** (28109588) ran on `cs632` from 10:40:38 to 10:47:22 UTC (6 min 44 s, exit 0): 47 tests
  passed under the jobs' interpreter in 169 s; the second pin of the same adapter changed nothing; the driver's
  check found no problem (32 cases drawn for the first round, 4 for a smoke); and for the three arms and the
  smoke config the base model was found at
  `/scratch/yx3882/.cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`
  with `model.safetensors`. The two smokes then waited for a card.
- **The smoke of `plain` completed** (28109590, 0.73 card-hours over two starts). It started at 11:09:59 UTC on
  `gb007` (an NVIDIA B200, 183,359 MiB: four workers) after 29 min in the queue. Sampling took 9 min 46 s: 16
  episodes on 4 cases (2 each, then 2 more each because none was solved), 136 model calls. The update began at
  11:20:42 and the job was **preempted at 11:45:55** with 88 of its 95 rows done and saved. It started again at
  12:36:05 on `gb006` (a B200) after 50 min, went on from row 88 and took the one optimizer step: 95 rows (85
  policy, 10 preservation), gradient norm 4.47, 7 rows clipped, every row once, integrity ok. The adapter, the
  optimizer and the gradient log (82 rows sketched) were written. It then evaluated 4 development cases (none
  solved, all 4 declared resolved) and ended at 12:43:47 (7 min 42 s) with the manifest at "1 rollout".
- **The smoke of `forks` used up its time box inside the fork search** (28109592, 1.34 card-hours). It started at
  11:18:07 UTC on `gr104` (an RTX PRO 6000 Blackwell: two workers) after 37 min and ended at 12:38:43 (1 h 20 min
  36 s, exit 0), cut by the 4,800 s box as designed. It sampled 16 episodes on the same 4 cases in about 14 min
  (none solved), then ran 133 fork branches in 64 min of both workers (7,642 s of branches, 7,400 s of them in
  the model). One case was searched whole (`r0_d40744857860`, class `rx_hif_distant`: 3 states, 38 branches, 29
  min); two were cut at 55 and 40 branches with states left; the fourth was not begun. **Not reached: the close
  of the phase with its fork records, the update on fork rows, the evaluation.** Every finished branch is a file
  under `out/smoke_forks/fork_audit/`, so a later smoke job in this folder would go on from them. I sized this
  smoke too large for its box: four cases, all of them forked, at 38 or more branches each.
- **What the 133 branches found: no repair.** 19 were the harness's own `finish` (10 "unresolved", 9 "resolved")
  and 25 were ended by the harness after the forced call (23 calls the environment refused, 2 looks that showed
  nothing new). In the other 89 the policy went on by itself: it claimed success in 76 and ran out of actions in
  13, and it declared "unresolved" in none. Returns run from -2.01 to -0.01, median -0.82. At every state the
  best branch was `finish` with "unresolved" (-0.01 to -0.28 by state); every branch that ended in a claim of
  success returned -0.51 or less. By forced tool: `inspect` 25 (104 s each on average), `reduce_readings` 21,
  `finish` 19, `correct_measurements` 11, `correct_parameters` 11, the three locating tools 10 each,
  `correct_topology` 8, `undo` 8.
- **What the fork rows would teach.** On the case searched whole the own episode returned -0.78 (a look at the
  breakers, a line correction that the reward counts as damage, a claim of success). The two branches kept as
  better both declare "unresolved": after the look (-0.02, gain 0.76) and after the correction (-0.28, gain
  0.50). So with the pinned settings (`min_gain` 0.1, no floor on a kept branch's return) the fork rows of a
  case that no branch repairs teach an earlier "unresolved", not a repair. `forks.min_target_return` at the
  solved line (0.55) would keep only branches that repair; it is not set, and this folder's configs are sealed.
- **Reading of the start, from 8 cases only.** Checkpoint-1408 repaired none of the 4 training cases in 32
  sampled episodes and 133 branches, and none of the 4 development cases, all of which it declared resolved.
  Eight cases are not a rate. It agrees with the first half of the evaluation of step 384 of the same pass (5 of
  62 cases repaired; another session's cell, array 28061415).
- **Measured costs and the corrected estimates**: section 6.
- **My reading (the launch is the user's decision).** `plain` is ready to run. `forks` is not shown end to end,
  and from this start it would fork nearly every case, cost 24 to 35 card-hours a round on the usual card, and
  train mostly on "unresolved". A start that repairs few cases gives one-step forks nothing to find, because the
  same policy continues every branch.
- **Not started**: the run (`submit.sh launch`), the old 300 cases, the smoke of `looks`, a second smoke of
  `forks`. No job of the cell is queued (12:46 UTC).

## 12. After the shake-down: the run held, the fork arms changed on this machine (record)

2026-12-26, on the user's word ("Hold and fix forks: Launch nothing; fork rows only from repairing branches,
local work only", to the question whether to hold the eight-round run and change the forks arm locally so that
only branches that repair a case give training rows, with nothing submitted to the cluster):

- **Held.** No run is launched, from this folder or another. Nothing was submitted, deployed or cancelled after
  the shake-down, and this section's changes were made and tested on this machine only.
- **A fork row needs a branch that ends repaired and declared.** `FORKS` in `arm.py` carries
  `min_target_return`, set to the rule's `solved_return` (0.55), for `forks` and for `looks`. It is an existing
  setting of the fork code (`psse_env/minimal/forks.py`, `better_branches`): a branch under the line is no
  candidate at its state. What falls under it, and what the arms no longer train, is in section 2. Read with it,
  the first smoke's records give no row at all: none of its 133 branches returned more than -0.01, and the two
  rows of the case searched whole were both "unresolved". The driver's example
  (`research/minimal_env/rl_allocation_v2_forks_config_example.json`) carries the same line.
- **A smoke of an arm with forks forks a case at its first state only.** `allocation.fork_max_states` is new
  (`psse_env/rl/allocation.py`; the driver builds a planner for it,
  `research/minimal_env/allocation_training.py`, `ForkPlan`). It counts the states the fork code asks about and
  reads nothing of the case. The run's configs leave it out: a repair can lie at any state. The smoke's configs
  of `forks` and `looks` set it to 1. Its sizes and my estimates of its time are in section 6.
- **A smoke's time.** A start of the `plain` smoke has 95 minutes (it had 80) in its job of 1 h 45 min. A start
  of a smoke with forks has 170 minutes in a job of 3 h (it had 80 in 1 h 45 min).
- **The check stage reads every smoke's config** (it read the plain one's), so a smoke config the driver refuses
  is found by the job without a card.
- **Unchanged**: the `plain` arm and its smoke, apart from the time; the fork search of a run and what it costs;
  the rule that weights a row (section 2 says where a weight comes out larger); the roster; the update.
- **Checked** (section 8 has what each test reads): `test_arm.py` 16 tests, the four modules the check stage
  runs 52 tests, the driver's and the fork code's own suites 67 tests, all passing on this machine; the scripts
  parse and hold no carriage return; the changed Python files compile under Python 3.12, the jobs' version. The
  driver's check of the six configs on the real roster and the 767 development cases found no problem (4 cases
  drawn for a smoke and 8 to 16 episodes; 32 for a run and 128 to 256; the bound in the two fork smokes and
  nowhere else). A dry round of the changed smoke configs on real roster cases with stand-in
  policies, as in section 9: 4 cases, 14 episodes, two cases unsolved and forked. `forks`: 26 branches, 13 at the
  first state of each case (the dry run of section 9 had 52 at 4 states). `looks`: 4 branches, 2 at the first
  state of each case, every one an `inspect` (it had 10). In both, each forked case gives one row, from a branch
  that returns 0.94 or more; the update with the two rows passes its checks, the stored fork records hold no
  repaired flag, and the run stands at the next round. As in section 9, the stand-in goes on along the true
  path after a forced call, so what its forks repair says nothing about the model; the case that nothing
  repairs is in `test_arm.py`.
- **What this does not change.** The `forks` arm is still not shown end to end on the real model. From a start
  that repairs as little as checkpoint-1408 its search costs what section 6 says (24 to 35 card-hours a round on
  the usual card) and would now give almost no row; it is an arm for a start that repairs a fair share of cases.
- **The folder on torch still holds the earlier fork arms.** `/scratch/yx3882/v2_alloc_20261226` is sealed at
  `3525b4d`: `submit.sh launch forks` there would run the arm as it was, rows from hand-offs included. A run or
  a smoke of `forks` or `looks` under this section's settings goes from a new folder (section 7).
- **Not done, and nothing of it is prepared**: any cluster step; an arm that trains when to declare a case
  unresolved; a bound on how many cases a round forks.
