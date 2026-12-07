# Supervised pass on rows of `minimal_env_v2` (phase F3)

**Status, 2026-12-07: prepared on this machine. Nothing is deployed and nothing is submitted; no call to the
cluster was made for it.** Every step under "Order of work" waits for the user's word.

The cell is the first supervised pass's (`research/hpc/minimal_sft_20261115`: the same trainer and the same 24
trainer options, one for one) with the rows, the suites and the prompt of the second contract: ten tools where the
first has six, the views `phasors` and `spectra`, and the 32 classes of
`output/fault_families_v2_20261206` (workplan `docs/fault_scalability_workplan_20261204.md`, section 9.3). Its work
directory is its own, `/scratch/yx3882/minimal_v2_sft_20261207`. It reads two things in place and writes to
neither: the first supervised pass's source and adapter (`/scratch/yx3882/minimal_sft_20261115`) and the old 300
development cases (`/scratch/yx3882/compound_rl_20261107/data/suites/ieee14_dev300.json`). Nothing in it names the
RL cell's directory; the deploy script refuses that directory as a source.

## The rows

Built on this machine from the train suite at `3ee24e4`, with nothing uncommitted (20 workers, 28 minutes):

```bash
python -m research.minimal_env.build_demonstrations --suite output/fault_families_v2_20261206/train \
    --output-dir output/minimal_v2_f3_20261207/demonstrations_train --contract minimal_env_v2 --recoveries 1 --workers 20
python -m research.minimal_env.select_rows --demonstrations output/minimal_v2_f3_20261207/demonstrations_train \
    --output-dir output/minimal_v2_f3_20261207/selection_train
```

| | |
| --- | --- |
| Cases, classes | 3,064 (the whole train suite), 32 |
| Sequences | 3,064 success paths and 2,595 recovery paths; 24,288 rows |
| Success paths that end repaired | 2,843 of 3,064, by both audits: the same cases as the suite's truth pass, with the same number of actions, in all 3,064 |
| Order of the corrections | the first order repairs 2,784; another order was needed in 59; 221 are not repaired by any order tried |
| Recovery paths that end repaired | 2,559 of 2,595 (469 cases have none: the wrong call was refused, or none could be staged) |
| Actions of a success path | 5.14 on average (2 for `no_error`, 8 with a harmonic source beside another disturbance) |
| Looks on the success paths | `breakers` 3,357, `phasors` 1,244, `spectra` 575: one at each view a case's disturbances need, none skipped, none repeated |
| Healthy objects damaged | 0 |

The selection (`select_rows`, the first pass's settings: seed 20261115, 6% of every class held out):

| | Training view | Validation view |
| --- | --- | --- |
| Cases | 2,872 (88 to 90 a class) | 192 held out (6 a class); the 256 rows come from 144 of them |
| Rows | 22,518 | 256, sampled from the 1,505 rows of the held-out cases, the step kinds in equal shares |
| Success paths | 14,400 rows (4,852 looks, 6,794 corrections, 2,754 `finish`) | |
| Recovery paths | 8,118 rows (2,402 `undo`, 572 looks, 2,742 corrections, 2,402 `finish`) | |
| sha256 | `16376209e7ec...` (559.6 MB) | `887b1953268c...` (6.5 MB) |

Targets of the training view by tool: `inspect` 5,424, `finish` 5,156 (5,068 `resolved`, 88 `unresolved`), `undo`
2,402, `reduce_readings` 2,162 (1,463 of the phasors, 699 of the spectra), `correct_parameters` 1,922,
`correct_topology` 1,636, `locate_hif` 1,079, `correct_measurements` 1,008, `locate_harmonic_source` 868,
`locate_unbalance` 861.

The 221 cases the true diagnosis does not repair give their steps too: each names a true target. Their last step,
`finish unresolved`, is kept where the final estimate fails (96 cases, 88 of them in the training view) and left out
where it passes (125): there the prompt cannot tell the state from a repaired one. In 143 repaired cases the final
estimate fails its test (about 5%, the test's own level); their last step is `finish resolved`, as the truth says.

## What the demonstrations show, and what they do not

They are the truth pass the suites were admitted with, executed again through the environment. These are the
choices in them; each is the user's to change before a pass is spent on them.

1. **Looks.** One look at the breakers first. A look at `phasors` or `spectra` once, before the first reduction or
   location that reads it, on the cases that have that disturbance and on no other (decision 3 of the workplan).
   That is the truth deciding, not a rule: the supervised pass shows where a look was needed, and cannot teach when
   to look from what the estimate shows. No rule of the kind "look whenever the estimate fails" is in the rows.
2. **Order.** Breakers, reductions, locations, lines, meters, and the first order that repairs the case where that
   one does not (59 cases; in `rx_hif_same_line` the fit has to come before the fault's location, section 9.3,
   finding 3). An order is in every demonstration; this one is the truth pass's and no cue chooses it.
3. **Recovery paths.** One wrong correction of the first contract's kinds on a healthy object (943 breakers, 920
   meters, 732 lines), then `undo`, the rest of the true corrections and `finish`. The wrong call is never a
   target: every path's first row is its `undo` (checked on all 8,806 recovery rows). No recovery path stages a
   wrong location: for an unbalanced load or a harmonic source the estimate clears for most wrong buses (299 of
   312, section 9.3), so an `undo` after one would teach a guess.
4. **Not in the rows.** No refusal paths, no paths with the breakers last, no second look at a view, no rule
   expert's episode. The reference of the development suite has no rule-expert column: the expert is not
   translated to this contract.

## Checks made on this machine

- **The trainer's row gate on every row** (`research/minimal_env/row_gate.py gate`, the trainer's own row
  preparation, run in 16 parts under the base conda Python with the tokenizer and chat template of a sibling
  Gemma 4 model, since no Gemma 4 12B is on this machine): all 22,518 and 256 rows render with their ten tools and
  tokenize, every tool call reads back, no prompt and no target is cut, no row is without a supervised token, no
  row is changed, and no case is in both views.

  | Tokens with the tools | Median | 95% | 99% | Longest | Sum |
  | --- | --- | --- | --- | --- | --- |
  | Training rows (22,518) | 13,031 | 16,964 | 18,013 | 19,088 | 277.8 million |
  | of them success paths (14,400) | 12,198 | | | 18,101 | 164.1 million |
  | Validation rows (256) | 13,201 | 17,312 | | 18,643 | 3.26 million |
  | Target, training rows | 13 | | | 37 | 0.33 million |

  The limit is 32,768. The first pass's rows: median 9,896, longest 15,237, about 145 million. The 12B's own
  tokenizer first meets the rows in `mv2-row-gate`.
- **What a prompt must not hold** (system and user messages and the tool list of all 22,774 rows): one system
  prompt and one tool list; no scenario id, root id or case fingerprint; no truth field's name; no path. The class
  label `harmonic` and the word `injected` are in every row alike: both are words of the tools' own descriptions.
  The first prompt has one layout in all 32 classes.
- **The environment under random calls.** Building the rows found a call that raised instead of answering (a line
  fit beside a reduction after a breaker correction had changed the layout of the readings; fixed in `3ee24e4`
  with a test). A probe then played 1,536 episodes of random calls of all ten tools on 384 development cases,
  20,008 steps, 6,278 of them refused: nothing raised.
- **The cell's steps.** The smoke cuts (`row_gate.py rows`: 200 and 32 rows, the longest row first, every tool
  among the targets; `row_gate.py suite`: one development case of every class, 29 of the 32 solvable), the training
  stage's row count (22,518 rows, 5,630 optimizer steps; 200 rows, 50), the row gate on the smoke rows, the rows
  manifest, and the evaluation call with the stage's arguments, the model replaced by a policy that replays the
  true sequences: two shards, then the summary, which has 29 of the 29 solvable cases solved, the split by the
  reference, the classes and `"contract": "minimal_env_v2"` in its settings; `status_cell.sh`'s reader prints it.
  `test_cell.py`: 25 tests.
- **Not run here, because it needs the cluster:** `deploy_from_windows.sh`, the stages under Slurm, a forward pass.
  The smoke is what tests them.

## What it runs

| Job | Stage | What |
| --- | --- | --- |
| `mv2-row-gate` | `stage_row_gate.sbatch` (CPU, 64G) | every row through the 12B's chat template and tokenizer; its result is kept for the pass's restarts |
| `mv2-train-START` | `stage_train.sbatch` (one card of `a100\|h100\|h200\|rtx6000\|b200`, 96G, preemptible, requeued) | the pass, a chain of 12-hour links, each resuming from the newest checkpoint |
| `mv2-eval-dev-START` | `stage_eval.sbatch` (one card of `a100\|h100\|h200\|rtx6000`) | the pass's adapter, greedy, bf16, 16 actions, on the 767 development cases |
| `mv2-eval-old300-START` | the same stage | the same adapter on the old 300 development cases, under `minimal_env_v2` |
| `mv2-smoke-START`, `mv2-eval-smoke-START` | the same stages | two optimizer steps on 200 rows, the longest first; that adapter on one case of every class, read for prompt length, memory, refusals and files only |

No partition and no card type is pinned. Results are read as solved of the cases the true diagnosis repairs, with
the whole suite's count beside it: 714 of 767 for the development suite (`dev_reference.json`), 247 of 300 for the
old cases (`dev300_reference.json`, the first pass's file).

## Where the pass starts

`START` is `base` or `sft1`, the second word of every `submit_cell.sh` command; the two keep their output apart, so
both can be run.

| | `base` (default) | `sft1` |
| --- | --- | --- |
| `--initial-adapter` | none: a new LoRA on the base model | the first supervised pass's adapter, read in place |
| Learning rate | 1e-4 | 3e-5 |

`base` was the user's choice for the first pass (2026-11-15): nothing is inherited from an adapter that read
another prompt. `sft1` read the six tools and the prompt of `minimal_env_v1` and solves 198 of the 247 solvable old
cases. An RL adapter as the start (215 to 222 of 247) is not offered here: those adapters are in the RL cell's
directory, and a copy out of it needs the user's own word.

Everything else is the first pass's setting: micro-batch 1 with 4 accumulation, one epoch, LoRA rank 16, 4-bit,
seed 20261107, save every 16 steps, the last step taken, `--supervised-logits-only`. One number differs: the
validation view is read every 256 steps and not every 128.

## Estimates (mine, from the first pass's measured rates; nothing here is measured on these rows)

- **The pass.** 5,630 optimizer steps of about 49,400 tokens. The first pass ran 35 to 40 s a step of 39,000 tokens
  on an H200, 40 to 52 on an RTX PRO 6000, and 51 over its 52 hours with 24 preemptions. At those rates this pass
  takes 49 to 65 s a step: **about 80 to 105 card-hours**, validations included, against 45 to 90 in the workplan.
  Longer rows may run a few percent slower per token. `submit_cell.sh` counts 80 s a step and submits 13 links; a
  link that finds nothing left exits at once.
- **Without the recovery paths** (`--skip-demonstrations recovery`; the selection is at
  `output/minimal_v2_f3_20261207/selection_train_success`): 14,400 rows, 3,600 steps, **about 48 to 63
  card-hours**. The model then never sees `undo` as a target.
- **Card memory.** The first pass held 22.5 GB on rows of up to 15,237 tokens; these reach 19,088. Every card of
  the list has 80 GB or more.
- **Evaluations.** At the first pass's 6.4 s a generated step on prompts three quarters as long, the 767 cases take
  10 to 15 hours of one process and the old 300 about 3. A process is counted at 45,000 MiB of card (33 GB measured
  on prompts of up to 15,500 tokens; these can reach the 32,768 limit), so an 80 GB card runs one, a 96 GB card
  two, a 141 GB card three. One process may leave an 80 GB card under the cluster's utilization line; the smoke's
  log gives the card's use by the minute, and `EVAL_WORKERS` at submission sets the count.

## Order of work

Each line is a cluster action and waits for the user's word. The deploy needs a live WSL SSH master for `torch`.

```bash
bash research/hpc/minimal_v2_sft_20261207/deploy_from_windows.sh "$(git rev-parse HEAD)"   # submits nothing
wsl -- ssh torch bash -s -- smoke base < research/hpc/minimal_v2_sft_20261207/submit_cell.sh
wsl -- ssh torch bash -s < research/hpc/minimal_v2_sft_20261207/status_cell.sh             # read-only
wsl -- ssh torch bash -s -- all base < research/hpc/minimal_v2_sft_20261207/submit_cell.sh
```

Read the smoke before `all`: the row gate's count with the 12B's tokenizer, the two steps' card memory on the
longest row, the span-only loss (`kept`, not `ignored` or `refused`), the resume path, and the evaluation smoke's
card memory and refused calls.

## What a result here can and cannot say

- **The gate of F3** is on the old cases: paired, not worse than the adapter at 215 of 247. That is a gate for the
  phase, with the fork RL after this pass. The first supervised pass reached 198 from 2,398 training cases of the
  first contract's classes; this one has 1,257 of them among its 2,872 (the 14 classes of that kind), so on the old
  cases alone it may read below 198.
- **The old cases hold no phasors and no spectra**, and every case of the new suites does, whatever its class. On
  the old cases a look at one of those views, a reduction or a location is a refused call that costs an action,
  which no training row shows. The 336 development cases of the 14 old classes (295 solvable) are the same question
  asked inside the new suites.
- **What the pass is not expected to learn** (workplan section 8 and section 9.3, finding 8): when to look and
  reduce, which column names an unbalanced bus beside a fault, the fit before the location on a faulted stale line,
  and when to look again after a breaker correction. The rows show the outcome of each on the true path and no cue
  for it. These are the fork RL's.
