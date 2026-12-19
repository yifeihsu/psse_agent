# GF: the fork arm matched to the V2 probes

**State (2026-12-19): built and checked locally. Not deployed. Nothing of it is on the cluster, and no job of it
has been submitted.** Every cluster step below needs the user's word.

## 1. What the arm is

The probes of the second contract (`minimal_env_v2`) are another session's cell, `v2_probe_20261214`. Each of
its arms starts from a frozen copy of the second supervised cell's `checkpoint-4864` and makes two on-policy
rounds: 32 training cases a round (64 fixed cases in two fixed draws), 8 sampled episodes a case, one optimizer
step after the first round and eight after the second, then one greedy pass over 128 fixed development cases.

| Arm | What its update reads beside the sampled rows |
| --- | --- |
| G0 | nothing |
| G1 | supervised rows from forced looks at the phasors or the spectra |
| G2 | G1's rows and matched pairs of decisions after a look |
| **GF** (this cell) | supervised rows from one-step forks |

GF is G0 with the one-step forks of `psse_env/minimal/forks.py` switched on, as the fork arm of the first
contract ran them (`research/hpc/minimal_rl_20261128/rl_stage_c1_from_stageb.json`). In every round the current
adapter's greedy episode on each of the round's 32 cases is run once. At every state of it every other tool is
forced and the episode continued: about 13 branches a state under the ten tools (each other tool once, `finish` in
both its forms, `reduce_readings` in both its forms, and the looks at `phasors` and at `spectra` as whole calls).
A state whose best branch returns more than going on can still reach gives one supervised row, weighted by that
margin, beside the round's sampled rows. A case whose own episode is within 0.1 of the best possible return is
not forked.

It answers the question left open on 2026-12-18: the fork RL arm of F3 is built as one more arm matched to the
probes, not at full scale ("Yes, matched arm").

## 2. What is G0's, and what differs

**G0's, to the letter.** The runtime (the probe's `source`, commit `79b29e6`), the driver wrapper (`train_v2.py`:
the scalar-only sampler, the two fixed draws, the scoring), the data, the starting adapter, the seed, every
setting of the sampled rows and of the update, and the first round's 256 sampled episodes, which are copied from
G0 file by file. The checks that hold this:

- `matched`: the plan this arm seals is G0's plan with the declared entries replaced; anything else is refused.
- `share`: G0's 32 first-round group files are copied and checked against the digests G0 sealed.
- First update: the sampled rows must be G0's batch, row for row, dealt to the optimizer step as G0 dealt them.
  The two digests in G0's update report (`batch_digest`, `row_accounting.plan_digest`) are required to be this
  arm's.
- Second update: each arm samples from its own adapter, so the rows are not G0's and only the procedure is. The
  sampled rows are dealt to the eight steps as they would be without the forks; a fork's row joins the step its
  case is in (`deal`).
- Every update seals a receipt (`iteration_NNN/onpolicy.json`) with the rows and the tokens of each step, sampled
  and forked apart.

**What differs, and is declared** (`FORKS`, `SUPERVISED` in `gf_train.py`). The fork settings and four update
settings, all taken from the earlier fork arm. Three of the four are read by supervised rows alone (how they are
normalized, bounded and capped). The fourth, `kl_on_supervised`, holds the forks' rows to the reference too, and
so adds their tokens to the count the KL term of every row of the step is divided by. That is the one place
where the sampled rows of a step do not weigh exactly as in G0, and the receipt holds both counts.

## 3. No rule and no truth in the training path

- No tool is gated, no order is prescribed, no name is matched: the forks force every other tool at every state.
- Which rows are kept is decided on returns alone (`psse_env.minimal.forks.better_branches`), as in the earlier
  fork arm. The return is the reward `psse_env/minimal/scoring.py` gives at the end of an episode.
- G0's sampler drops every audit field when an episode closes. The forks keep that boundary here: a fork record
  as the trainer stores it holds returns, calls and statuses. The repaired flags and the case's class, which
  `fork_case` also writes, go to `rl/GF/fork_audit/`. No update reads that folder; `gf_eval.py audit` reads it
  afterwards.
- One thing under `fork_audit` is read again during the forks, and only by the fork code itself. Under the second
  contract the forks of one case take hours, and the fork code stores a case only when all its branches are done.
  So every finished branch is kept as a file (`kept_branches`), and a case cut off by a preemption or a time
  limit goes on at the branch it was in. A kept branch is handed back to the fork code exactly as an unbroken run
  would hold it in memory. The files sit under `fork_audit` because a branch as the fork code writes it holds the
  repaired flags.

## 4. What it reads from other folders, and what it writes

It writes only under `/scratch/yx3882/v2_fork_20261218` (`$GF`). It reads, in place and behind the hash receipts
the probe sealed for them:

| From | What |
| --- | --- |
| `/scratch/yx3882/v2_probe_20261214` (`$V`) | `code/env.sh` (sourced), `code/train_v2.py`, `code/metrics.py`, `code/test_train_v2.py` (its toy model, by the tests), `source` (the runtime), `data` (the 64 + 128 cases), the frozen adapter, `audit/*.sha256`, `rl/G0/v2_plan.json`, G0's first-round group files and the report of its first update |
| the same, for the comparison only | the evaluations of G0 and G1, `out/rl_paired.json` |
| `/scratch/yx3882/v2_g2_20261216` | G2's evaluation, if it has finished |
| `/scratch/yx3882/minimal_v2_sft_fast_20261209/out/eval_dev_base_ckpt4864` | the starting adapter's episodes on the 128 cases |

Nothing there is written, moved or linked (the tests copy the data they use). Python runs with
`PYTHONDONTWRITEBYTECODE=1`, the card log goes to `$GF/logs`, and no job of another cell is cancelled, held or
resubmitted.

## 5. Files

| File | What |
| --- | --- |
| `gf_train.py` | the arm: the plan, the share, the scalar fork records, the kept branches, the deal, the phases |
| `gf_eval.py` | `compare` (the 128 cases beside SFT, G0, G1, G2) and `audit` (the forks read with the truth, offline) |
| `test_gf.py` | 10 quick tests and one dry run of both rounds on the real 64 + 128 cases with a toy model |
| `stage.sh` | one stage of the arm as a Slurm job |
| `submit.sh` | `preflight` and `launch` |
| `deploy_from_windows.sh`, `deploy_remote.sh` | the deployment of a commit's files to `$GF/code` |

## 6. Stages

`submit.sh preflight`:

| Job | Card | What |
| --- | --- | --- |
| `v2gf-check` | none | the runtime's receipt, the arm's tests (the dry run on the probe's data included), the plan |
| `v2gf-share` | none | G0's first-round samples, copied and checked |
| `v2gf-smoke` | one, at most 1.5 h | the forks of single cases for an hour by the arm's own path: measures what a branch costs on the real model. What it forks is kept for the run |

`submit.sh launch` (refuses unless the share and the smoke have completed):

| Job | Card | What |
| --- | --- | --- |
| `v2gf-fork0a`, `b`, `c` | 4 in an array, three links | the first round's forks by the starting adapter |
| `v2gf-first` | one | the first update (one optimizer step) |
| `v2gf-roll1a`, `b`, `c` | 4 in an array, three links | the second round's samples and forks by the arm's adapter |
| `v2gf-last` | one | the second update (eight steps) and the greedy pass over the 128 cases |
| `v2gf-compare` | none | the fork audit and the comparison |

A link starts when the one before it has ended, however it ended, and goes on from the cases and branches
already finished; a link with nothing left loads no model and exits. The update starts only if the last link
ended well, which it does only when every case of the round is forked. Card jobs take the widest pool the cell's
memory allows without naming a partition, opt into preemption with a requeue, and ask for 16 CPUs.

To deploy (from this checkout, once the commit is pushed): `bash deploy_from_windows.sh <commit>`. It refuses a
commit whose fork, update, row or rollout code differs from the probe's runtime, and the remote half refuses to
overwrite a sealed plan standing on other code. A job that failed takes the jobs after it with it (the scheduler
cancels them). They are submitted again by removing `jobs/<name>.id` of the failed job and of every job after
it and running the same `submit.sh` line; every stage resumes from the files it wrote. That is also what a fork
stage unfinished after its three links needs, and an update that runs out of its 11 h 45 min.

## 7. The probes' results so far (read 2026-12-19 17:02 UTC, read only)

Of the 128 development cases a truth-built sequence repairs 118. No arm solves any of the other 10.

| Arm | Solved of the 118 solvable (128 in the panel) | False "resolved" | Mean calls |
| --- | --- | --- | --- |
| SFT (the starting adapter) | 55 | 39 | 7.88 |
| G0, after 9 steps | 52 | 33 | 7.38 |
| G1, after 9 steps | 58 | 29 | 7.19 |
| G2 | evaluation running (24 of 128 episodes) | | |

Pairs: G0 against SFT gained 9 and lost 12; G1 against SFT gained 12 and lost 9; G1 against G0 gained 15 and lost
9 (exact two-sided p 0.31). **One pass over 128 cases does not tell arms apart that differ by fewer than about
ten cases.** GF will be read by the same measures on the same files; a gain of that size is what it would take.

## 8. What it costs

Read from the starting adapter's stored episodes on the 128 panel cases (the 64 training cases have none stored):

- 51 of 128 episodes are within 0.1 of the best return, so their cases would not be forked; 77 would (60%), about
  19 of a round's 32.
- Those 77 episodes have 749 states (mean 9.7, 11 of them at the 16-call limit) and 10.95 seconds a call.
- Of a state's 13 branches, 11 go on after the forced call. If each continues as long as the own episode did from
  that state, a forked case costs about 600 model calls, about 1.8 hours of one process; a 16-call case about
  4.4 hours. If every branch ran to the 16-call limit it would be about twice that. Branches whose forced call is
  refused stop there, which lowers it (213 of the 749 own calls were refused). Later calls carry longer prompts
  than the mean, which raises it.

| Part | Process-hours (my arithmetic) |
| --- | --- |
| Forks, each round | about 35 |
| Second round's 256 sampled episodes | about 6 |
| Two updates (G1 and G2 took 7.3 to 8.1 hours for an unbroken one) | about 15 |
| The greedy pass over 128 cases | about 3 |
| **GF in all** | **about 95** |
| G0 by the same count | about 30 |

A card runs two or three fork processes, and how much they slow one another is not measured, so in card-hours
the arm is somewhere between about 50 and 95: three times G0 or more. The smoke replaces the estimate of a
branch's cost by a measurement before anything larger is spent. Cheaper forms exist (forks in the first round
only, the policy's own shortlist of tools in place of every tool, a cap on the states), but each changes the
method and none is built.

## 9. What was checked locally, and what was not

Checked (2026-12-19):

- The 10 quick tests and the dry run, against the probe's exact runtime commit and against this branch's source.
  The dry run makes both rounds of a toy G0 and of GF on the real 64 + 128 cases in the real second-contract
  environment: the shared first round, the forks, a fork shard cut off after 7 branches and resumed (no branch
  runs twice), the first update interrupted and resumed, the second update, the evaluations, the comparison and
  the audit. Every pairing check of section 2 passes in it. The comparison is also run beside G1 and G2 folders:
  each has a trainer and a plan of its own and is read by its manifest and its episodes, and one that has not
  finished, lacks a case, or does not give the probe's sealed numbers again is left out with the reason. G0 and
  GF are required, with both of their updates verified.
- The comparison's reading on real files: the evaluation episodes of the starting adapter, G0 and G1, copied from
  the cluster (5 MB, read only), give the probe's own sealed summaries and its three pair tables again
  (55, 52 and 58 solved).
- The whole job chain against a local stand-in of the two cluster folders with a stub scheduler: the remote
  deployment, `submit.sh preflight`, check, share, smoke, `submit.sh launch`, both fork stages as four parallel
  array tasks with a second link that finds nothing left, both updates, the evaluation, the comparison. The
  scheduler lines it recorded are the ones in section 6.
- `deploy_from_windows.sh` at commit `14bedb6` against a stand-in for `wsl` that records its calls and contacts
  nothing: the pack it would send holds the commit's six files byte for byte, without carriage returns, and the
  remote script goes as committed.
- `bash -n` on the four scripts.

Not checked: anything with the real model (the toy model stands in for it everywhere), the real `sbatch`, the
probe's `env.sh` on a node as this arm sources it, the upload itself, and the cost of a branch. The preflight is
what checks them.
