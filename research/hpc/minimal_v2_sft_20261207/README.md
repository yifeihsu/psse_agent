# Supervised pass on rows of `minimal_env_v2` (phase F3)

**Status, 2026-12-07: deployed to its own directory at `79b29e6` and smoked from the base model, on the user's word
("Yes, deploy and smoke"). Both smoke jobs completed and found no defect ("Deploy and smoke" below). The pass from
the base model, with its row gate and its two evaluations, was then submitted at 18:31 UTC on the user's word
("Yes, submit"): "Submission of the pass" below has the jobs. No result yet.** The commits after `79b29e6` change
records only, so the source on the cluster is the one the pass runs.

**Status, 2026-12-12 (read at 19:20 UTC): the pass is at step 5,424 of 5,630 and its training went wrong early.**
Its loss was lowest over steps 95 to 158, jumped at steps 193 to 212 and again at 316 to 322, and has sat between
0.16 and 0.28 since step 513 with gradient norms near 0.2; the validation loss is 0.164 and the token accuracy
0.925 at step 5,376, where the first supervised pass ended at 0.0445 and 0.9885. No evaluation has run. "Progress"
under "Submission of the pass" has the numbers, and "The same rows on two cards" below has a second cell that
trains the same rows in bf16 on two cards, which this session did not make. The pass was not read between
2026-12-08 04:42 UTC and this read: the job watch ended with the app on 2026-12-08 and was not set again.

**Status, 2026-12-13 (read at 02:50 UTC): the pass is complete, and it ended as it stood at the last read.** Link
25918173 took step 5,630 in its twenty-second stint and ended at 02:42 UTC with the receipt
(`out/pass_base/training.done`) and the adapter (`out/pass_base/training/lora`) written; the reload check passed.
The last validation, at step 5,630, reads loss 0.162 and token accuracy 0.926 (0.164 and 0.925 at step 5,376; the
first supervised pass ended at 0.0445 and 0.9885), so this is the adapter I expected to be weak. The pass took
119.0 card-hours in 53 stints. No evaluation has run. At the read six links were still queued, each to find the
receipt and exit, with the two evaluations behind the last of them; at 03:00 UTC the account cancelled those links
and the queued evaluations and submitted the evaluations anew without the dependency (26446502 to 26446506; not
done by this session). The old-300 evaluation started at 03:44 UTC and the development evaluation at 04:30 UTC.
**Read at 04:38 UTC, with neither ended: 0 of 60 old cases and 0 of 18 development cases solved, and every
episode is the same script** (a look at the breakers, a look at the phasors, then on the old cases the same
refused look fourteen more times, and on the development cases a reduction and `finish` `resolved`). **The
old-300 evaluation was cancelled at 05:02 UTC on the user's word, at 0 of 88; the development evaluation runs on
(0 of 137 at 05:04 UTC).** "The pass's end" and the bullets after it under "Progress" have the numbers.

**Status, 2026-12-13 (read at 08:31 to 08:40 UTC): the development evaluation is complete, and the adapter solves
19 of the 714 development cases the true diagnosis repairs (19 of 767 in all).** All 19 are `no_error` cases, where
its script changes nothing in the model; in the other 31 classes it solves 0 of 743. Over 767 episodes and 3,179
steps it made six distinct calls: a look at the breakers, a look at the phasors, a reduction from the phasors and
`finish` `resolved` in every episode, and before the `finish` a `locate_unbalance` at bus 13 in 99 episodes or a
`locate_hif` on line 1, phase a, in 12. It never corrected a breaker, a line or a meter and never looked at the
spectra, and it declared every case resolved, 748 of them wrongly. So this adapter is not a reading of the rows or
of the environment, and it does not meet the gate of F3: the old-300 evaluation was cancelled at 0 of 88 and has no
result. Every job of this cell that does work has ended. The two links left of the development evaluation
(26446505, 26446506) found `evaluation.json` and exited at 09:03 and 09:24 UTC, so **no job of this cell is in
the queue since 09:24 UTC**. The reading of the rows is left to the second cell's pass, at step 4,898 of 5,630 at
09:30 UTC with validation loss 0.0354 at its step 4,864. "The development evaluation's end" under "Progress" has
the numbers.

**Status, 2026-12-13 (read at 20:29 to 21:35 UTC, on the user's request): the second cell's pass is complete, and
its validation loss ends on an abrupt rise.** It wrote step 5,630 of 5,630 at 19:38:59 UTC (39 starts, 154.9
card-hours over 4.0 days). Its validation loss read 0.0354 at step 4,864 and 0.0434 at 5,120, then **0.1506 at
5,376 and 0.1338 at the last step**. It had risen abruptly twice before (steps 768 to 1,536, and step 3,328) and
come back both times; the third rise is where it ends. The training loss turned at step 5,142, inside a stint,
with a learning rate of 8.7e-6 left. Found beside it: **a start of that pass that resumes from a checkpoint does
not always compute what the stint before it computed** (three loss levels over seven starts from
`checkpoint-4096`), where this cell's pass repeats to three digits; the cause is not found. The first episodes of
that cell's evaluations (read 21:25 UTC, not a result): `checkpoint-4864` solves 52 and the final adapter 18 of
the 97 solvable old cases both have run, 20 and 3 of 36 development cases. "The pass's end" under "The same rows
on two cards" has the numbers. Nothing on the cluster was changed for this read.

**Status, 2026-12-18 (read at 06:06 UTC): the second cell's evaluations have ended; `checkpoint-4864` solves 330
of the 714 solvable development cases and 117 of the 247 solvable old cases.** Read in that cell's folder, which
is not this cell's; nothing on the cluster was changed.

| Adapter of the second cell | Suite | Solved, of the cases the true diagnosis repairs | Declared resolved without a repair | At the 16-action limit | Mean actions |
|---|---|---|---|---|---|
| `checkpoint-4864` | development, 767 cases | **330 of 714** (329 with the declaration) | 248 | 45 | 7.66 |
| `checkpoint-4864` | old 300 | **117 of 247** (103 of the 184 the rule expert solves, 14 of the other 63) | 91 | 24 | 7.29 |
| final adapter, step 5,630 | old 300 | 43 of 247 (38 and 5; 40 with the declaration) | 117 | 81 | 11.31 |
| final adapter, step 5,630 | development, stopped by request at 673 episodes | 100 on those 673 cases, where `checkpoint-4864` solves 283 | 347, against 221 | 103, against 41 | not read |

No case the true diagnosis does not repair was solved (0 of 53 in either suite). On the development cases
`checkpoint-4864` repairs 879 of the 1,415 true errors and damages 552 healthy objects, in 331 episodes. What
follows for the phase:

- *The supervised adapter of the second contract is `checkpoint-4864` of the second cell.* This cell's pass reads
  19 of 714 and the second cell's last step 100 of the 673 development cases it ran.
- *The gate on the old cases is far from met by the supervised adapter.* The gate is "not worse than 215 of 247"
  (workplan, section 9.4, item 4); the first contract's supervised adapter read 198 of the same 247 cases in its
  own contract, and this one reads 117. The cases are the same; the prompt, the ten tools and the rows are not
  (1,257 training cases of the 14 old classes here, 2,398 there). The gate is the phase's with RL: RL would have
  to bring 98 cases.
- *The RL trainer takes the contract* (`research/minimal_env/rl_train.py`, `contract`, commit `d0882af`): a run
  of the fork RL names `minimal_env_v2` in its config. The arm is built as one more arm matched to the probes
  of the next item (`research/hpc/v2_fork_20261218`, 2026-12-19, the user's choice over a full-scale cell): local,
  checked with a toy model, not deployed.
- *Other sessions have run probes from a copy of `checkpoint-4864` since 2026-12-14*, in folders of their own:
  `/scratch/yx3882/v2_probe_20261214` (jobs `v20-*`), `/scratch/yx3882/v2_g2_20261216` (jobs `v2g2-*`) and a
  recovery harness in `/scratch/yx3882/rl_recovery_20261217` (jobs `rc17-*`). By their scripts' own headers:
  two on-policy rounds on 64 fixed training cases (G0), the same with supervised rows from forced looks at the
  phasors or the spectra (G1), and that with matched pairs of decisions after a look (G2), each read on 128
  development cases. They are not this cell's, nothing here reads their output, and no job of this cell is
  in the queue. Read on 2026-12-19, of the 118 of those 128 cases a truth-built sequence repairs: the copy of
  `checkpoint-4864` solves 55, G0 52 and G1 58 after nine optimizer steps (G1 against G0: gained 15, lost 9,
  exact p 0.31); G2's evaluation was running.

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
  tokenizer met 232 of the rows in the smoke and all of them in `mv2-row-gate` ("Submission of the pass" below):
  it counts 4 tokens a row more (longest 19,092).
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
  The smoke is what tests them: next section.

## Deploy and smoke, 2026-12-07

On the user's word ("Yes, deploy and smoke"). Times are UTC. Nothing else was submitted, and nothing outside the
cell's own directory was written.

**Deploy** (`deploy_from_windows.sh`, 15:42 to 16:00, most of it the 560 MB of rows). Read back on the cluster
afterwards: the source is a clone at `79b29e6` with no tracked change; the rows are whole (22,518 and 256 rows, this
machine's checksums after unpacking); the development suite's 33 files match their checksums; the first pass's
adapter, the old 300 cases and the jobs' Python are where `cell.env` names them; the six scripts parse and hold no
carriage return; 93 source files compile under the jobs' Python 3.12.13 and both contracts import there.

**Training smoke** (`mv2-smoke-base`, job 25905751: 36 s in the queue, 9 min 14 s on an RTX PRO 6000 of 97,887 MiB).
Completed.

| | |
| --- | --- |
| Row gate with the 12B's tokenizer | 232 rows in 57.9 s (0.25 s a row): all pass, ten tools in every row, nothing cut, no row without a supervised token |
| Tokens | 4 a row more than the sibling tokenizer counted: longest training row 19,092, longest validation row 18,647 |
| Two optimizer steps from the base model at 1e-4 | loss 1.5644, then 1.2561; gradient norm 1,224, then 163, before clipping; validation loss on 32 rows 1.5327 |
| Loss on the supervised span only | on: 41 calls kept (largest span 32 tokens), none ignored, none refused, none run in full |
| Speed | 81.2 s a step on the first 8 rows (126,635 tokens): 1.28 ms a token. 32 validation rows in 1 min 50 s: 0.25 ms a token |
| Card memory, one sample a minute | 39,549 MiB at the most (the longest row is in the first step), then 21,739 to 24,067 MiB; utilization 100% |
| Adapter | saved, loaded again on a fresh base model, and it generates a call that parses (`inspect breakers` where the row's target is `undo`: two steps teach nothing and are not meant to) |
| Resume | the stage names `checkpoint-2` as where a restart would resume |

**Evaluation smoke** (`mv2-eval-smoke-base`, job 25905752, after the training smoke: 46 min 22 s on the same card
type, two processes). Completed. It tests the evaluation's steps under `minimal_env_v2`, not the adapter: an adapter
of two steps is the base model, which has never seen these tools.

| | |
| --- | --- |
| Episodes | 32 of 32 written (one development case of every class), scored, and summarized against the reference; settings `"contract": "minimal_env_v2"`, greedy, bf16, 16 actions |
| Prompts | 512 generated steps of 6,243 to 21,165 tokens (median 12,804, 95% 19,601). The limit is 32,768: no prompt reached it and no answer was cut at 256 new tokens |
| Speed | 10.2 s a generated step with two processes on the card (median 9.9, most 21.6): 0.79 ms a prompt token for each process. The environment's own work was 44 s of the episodes' 5,331 s |
| Card | utilization 96% on average; 71,398 MiB in use at the most with two processes (median 63,928) |
| Calls | 477 looks (`estimate` 352, `phasors` 69, `breakers` 46, `spectra` 10), 17 breaker corrections, 14 line fits, 3 reductions of the phasors, 1 unreadable. No `finish`: every episode ran to its 16 actions |
| Refused calls | 8, each an ordinary refusal. 5 breaker calls that change nothing in the operator's model; 2 line fits the solver did not complete (replayed on this machine: the same answer); 1 call the model wrote without the string marks, `locate_hif{line:14,phase:b}` |
| End states | 3 repaired, none declared: `no_error` (its one correction was refused), `control_rx` and `rx_cb_same_line` (one correction each, after which the audit finds every error repaired). 15 episodes end with a healthy object damaged. None of this is a result |
| Logs | no traceback, no preemption |

What the smoke changes: the estimates below, which are now this cell's own measurements on one card type. Nothing
in the cell's code or settings.

## Submission of the pass, 2026-12-07

On the user's word ("Yes, submit", in answer to the smoke's report), at 18:31 UTC, with
`submit_cell.sh all base`: the base model as the start and the rows with their recovery paths, as smoked. Read on
the cluster right before: source at `79b29e6` with no tracked change, the rows in place, no row gate result yet,
no job of the cell in the queue.

| Job | Ids | Starts |
| --- | --- | --- |
| `mv2-row-gate` | 25918166 | when a CPU node is free |
| `mv2-train-base`, 13 links | 25918168 to 25918171, 25918173 to 25918181 | the first if the row gate ends well, each next when the one before it ends |
| `mv2-eval-dev-base`, 3 links | 25918182 to 25918184 | the first if the pass's last link (25918181) ends well |
| `mv2-eval-old300-base`, 2 links | 25918185, 25918186 | the same |

A link that finds the pass complete exits at once, so the evaluations start when the last of the 13 has done so.
If the pass is not complete when the 13th link ends at its time limit, the evaluations do not start, and more
links are a new submission (`submit_cell.sh pass base N`, then `eval base`).

**Progress.**

- *Row gate* (25918166, 18:32 to 18:44 UTC: 11 min 48 s on a CPU node, 27.7 GB of memory at the most). Every row
  passes with the 12B's own tokenizer and chat template: 22,518 training rows and 256 validation rows, ten tools in
  each, no prompt and no target cut, no row without a supervised token. Tokens a training row: median 13,035, 95%
  16,968, 99% 18,017, longest 19,092; a validation row: median 13,203, longest 18,647; a target: 37 at the most. The
  targets by tool are the selection's counts, tool for tool. The result is kept (5.4 GB) and every link of the pass
  loads it.
- *The pass, first link* (25918168, started 18:52 UTC on an RTX PRO 6000, 8 minutes after the gate). It loaded the
  gate's result (2 minutes) and counts 22,518 rows and 5,630 steps. Read at 19:34 UTC: 26 steps in 30.5 minutes,
  70 s a step of 50,700 tokens, which is 1.39 ms a token against the smoke's 1.28 on two steps; at that rate the
  pass is about 112 card-hours on this card type. Loss 2.63 at the first step and 0.16 to 0.46 over steps 21 to
  26; `checkpoint-16` is written; 25.4 GB of card at the most; no traceback.
- *The pass at step 5,424 of 5,630* (read 2026-12-12 19:20 UTC, five days after the submission). `checkpoint-5424`
  is the newest; the fifth link, 25918173, is back in the queue after its fifteenth preemption; eight links and
  the two evaluation chains wait behind it. No traceback in any log.

  | Link | Stints | Preemptions | Ended | Step at its end |
  | --- | --- | --- | --- | --- |
  | 25918168 | 17 | 16 | its 12-hour limit, 12-10 07:02 UTC | 2,802 |
  | 25918169 | 11 | 10 | its 12-hour limit, 12-11 12:19 UTC | 4,391 |
  | 25918170 | 2 | 1 | cancelled by root, 12-11 18:30 UTC | 4,514 |
  | 25918171 | 1 | 0 | cancelled by root, 12-11 20:05 UTC | 4,590 |
  | 25918173 | 15 so far | 15 | waiting to start again | 5,424 saved |

  - Seconds a step of four rows, between the first step after a resume and the last of the stint: 70.9 on an RTX
    PRO 6000 (4,171 steps), 57.7 on an H200 (339), 48.5 on a B200 (1,110), 99.7 on an A100 (68). 26.1 GB of card
    at the most; 87 to 94% mean utilization a link.
  - 46 stints computed about 5,780 steps for the 5,424 kept: 350 steps (6%) were run again after a restart, 15 at
    the most a stint, because a checkpoint is written every 16 steps. On an A100 a stint that is preempted at its
    thirtieth minute saves nothing: 16 steps take 25 minutes there and the start takes about 5.
  - *Cancelled by root.* Six jobs of this account were cancelled by user 0 between 12-10 20:00 and 12-11 20:05
    UTC, every one on an RTX PRO 6000 node: the two links above, two links of the second cell and two jobs of
    another session (`grB25-GR`). The times fall on the half hour (20:00, 17:30, 18:30, 19:30, 20:05). The card
    samples of these jobs give 89 to 97% mean utilization over the two hours before, so the low-utilization rule
    does not explain them by our own numbers. The cause is not known; each cost 44 steps at the most.
- *The training went wrong at step 193 and did not come back* (same read).

  | Steps | Mean loss | Loss, 10% / 50% / 90% of steps | Token accuracy | Gradient norm, median |
  | --- | --- | --- | --- | --- |
  | 1 to 512 | 0.297 | 0.063 / 0.234 / 0.571 | 0.910 | 29.7 |
  | 513 to 1,024 | 0.280 | 0.151 / 0.248 / 0.391 | 0.893 | 0.61 |
  | 1,025 to 1,536 | 0.229 | 0.139 / 0.221 / 0.319 | 0.905 | 0.34 |
  | 1,537 to 2,048 | 0.203 | 0.109 / 0.199 / 0.298 | 0.914 | 0.20 |
  | 2,049 to 2,560 | 0.191 | 0.098 / 0.187 / 0.293 | 0.916 | 0.20 |
  | 2,561 to 3,072 | 0.191 | 0.102 / 0.180 / 0.281 | 0.919 | 0.25 |
  | 3,073 to 3,584 | 0.177 | 0.085 / 0.169 / 0.272 | 0.923 | 0.20 |
  | 3,585 to 4,096 | 0.170 | 0.078 / 0.162 / 0.266 | 0.926 | 0.18 |
  | 4,097 to 4,608 | 0.166 | 0.077 / 0.157 / 0.257 | 0.928 | 0.20 |
  | 4,609 to 5,120 | 0.173 | 0.078 / 0.163 / 0.266 | 0.926 | 0.23 |
  | 5,121 to 5,424 | 0.162 | 0.072 / 0.157 / 0.254 | 0.932 | 0.28 |

  - By blocks of 64 steps the loss is 0.313, 0.121 and 0.120 over steps 1 to 192 (token accuracy 0.931, 0.957,
    0.957), the lowest 64 steps are 95 to 158 (0.108), and then 0.434, 0.335, 0.512 over steps 193 to 384: step
    200 reads 1.81 and step 320 reads 2.08. From step 705 the median gradient norm of a block is under 1 and from
    step 769 it is 0.2 to 0.3, where it was 39 to 57 over the first 192 steps and 7 to 25 over steps 193 to 704.
    Since step 513 no more than one step in a hundred has a loss under 0.02 and one to four in a hundred have
    every token right.
  - Validation loss, every 256 steps from 256 to 5,376: 0.261, 0.250, 0.268, 0.237, 0.225, 0.213, 0.209, 0.204,
    0.187, 0.185, 0.180, 0.179, 0.186, 0.179, 0.176, 0.173, 0.174, 0.173, 0.169, 0.173, 0.164; token accuracy
    0.916 at step 256, 0.890 at step 768 and 0.925 at step 5,376.
  - Against the first supervised pass (`research/hpc/minimal_sft_20261115`, the same trainer and options, other
    rows): validation loss 0.104 at step 128 and 0.0445 at its end, token accuracy 0.960 and 0.9885; gradient
    norms of 84 to 146 a block throughout. That pass also rose once (steps 961 to 1,152) and came back.
  - The adapter's weights have the ordinary size: the norm of all `lora_B` matrices is 25.0 at step 5,424 and of
    all `lora_A` 47.8, against 28.4 and 49.0 in the second cell's adapter at step 4,288. So the weights did not
    blow up; the small gradients have another cause, which I have not found.
  - What this says and does not say: by its own log the pass has predicted its targets no better since step 513
    than it did at step 100, so I expect its adapter to solve clearly fewer cases than a pass that trained as the
    first one did. How many is not known before the evaluation, which is still queued behind the pass.
- *The pass's end* (read 2026-12-13 02:50 UTC). Step 5,630 of 5,630 was taken at about 02:27 UTC in link
  25918173's twenty-second stint (gr103, an RTX PRO 6000, resumed from `checkpoint-5600` at 01:45). The last
  validation ran 14 minutes; `checkpoint-5630` and the adapter were written at 02:41, the receipt at 02:42:03, and
  the job ended COMPLETED at 02:42:05. Link 25918174 started 85 s later on the same node, found the receipt and
  ended after 13 s. No traceback in any log.

  | Link | Stints | Preemptions | Ended | Step at its end | Card-hours |
  | --- | --- | --- | --- | --- | --- |
  | 25918168 | 17 | 16 | its 12-hour limit, 12-10 07:02 UTC | 2,802 | 58.9 |
  | 25918169 | 11 | 10 | its 12-hour limit, 12-11 12:19 UTC | 4,391 | 28.5 |
  | 25918170 | 2 | 1 | cancelled by root, 12-11 18:30 UTC | 4,514 | 3.2 |
  | 25918171 | 1 | 0 | cancelled by root, 12-11 20:05 UTC | 4,590 | 1.6 |
  | 25918173 | 22 | 21 | completed, 12-13 02:42 UTC | 5,630 | 26.9 |
  | 25918174 | 1 | 0 | completed after 13 s: the receipt was there | | 0.0 |

  - **Cost: 119.0 card-hours** in 53 stints with 48 preemptions, 5 days 8 hours after the first start. My
    estimate was about 104 on RTX PRO 6000s before preemptions. About 410 of 6,040 computed steps (7%) were run
    again after a restart. Both A100 stints of the last day (ga032 at 20:24 UTC, ga002 at 00:15 UTC) were
    preempted at their thirtieth minute with 14 steps computed and none kept, as the note on that card above says.
  - **The last steps read as the ones before them.** Steps 5,121 to 5,630: mean loss 0.163, 10% / 50% / 90% of
    steps 0.078 / 0.151 / 0.258, token accuracy 0.930, median gradient norm 0.30 (the table's last row, to step
    5,424: 0.162, 0.072 / 0.157 / 0.254, 0.932, 0.28). The last 62 steps: 0.167, 0.926 and 0.44. The learning
    rate ended at 1.8e-8, as the linear schedule has it. The log holds all 5,630 steps, none missing.
  - **Validation at step 5,630: loss 0.1623, token accuracy 0.9258** (0.1637 and 0.9249 at step 5,376): the
    twenty-second reading, the trainer's own at the end of a pass. The first supervised pass ended at 0.0445 and
    0.9885; the second cell below reads 0.050 at its step 4,352.
  - **The receipt and the adapter.** `research_run.json` passed; the receipt names 22,518 rows, 5,630 steps, the
    start `base`, the rate 1e-4 and the adapter's tree checksum `967c7d8fc934c259`; the adapter file is 262.4 MB.
    The loss on the supervised span alone held to the end: 375 calls kept in the last stint, none ignored,
    refused or run in full.
  - **The reload check passes, on the wrong call.** The adapter was loaded again on a newly built base model and
    generated one call that parses, which is all the check asks for: `finish` with `resolved`, where that row's
    target is `correct_parameters` on line 20. One row says little; it does not speak against the reading above.
  - **A number not to read.** `training_metrics.train_loss` in `research_run.json` is 0.00085. That is not the
    pass's loss: the trainer divides the summed loss of the last stint's 30 steps by all 5,630. The loss of
    every step is in `trainer_state.json`.
  - **Checkpoints kept**: every 256th step and the last three (5,600, 5,616, 5,630), 24 in all.
  - **What follows by itself.** 25918175 waits for a card with no dependency left; 25918176 to 25918181 each
    wait for the one before. Each should find the receipt and exit within seconds, as 25918174 did.
    `mv2-eval-dev-base` (25918182) and `mv2-eval-old300-base` (25918185) start when 25918181 has ended well. By
    "Estimates" below the 767 development cases are about 11 hours of one process if the adapter takes about
    the true sequences' five actions a case and up to 35 if it runs to the 16-action limit, which a weak adapter
    may do more often; the old 300 are about 3.
- *The queue changed at 03:00 UTC, not by this session* (found by the job watch, read 03:05 UTC). Link 25918175
  had started at 02:53:41 on an H200 node, found the receipt and ended after 13 s. At 03:00:24 the six links left
  (25918176 to 25918181) and the five queued evaluation jobs (25918182 to 25918186) were cancelled while waiting,
  by the account itself (`CANCELLED by 4493930`, which is `yx3882`; not root). At 03:00:25 five evaluation jobs
  were submitted without a dependency; `out/submissions.log`, a file this cell's scripts do not write, calls them
  "direct after training.done".

  | Job | Ids | Time limit | Starts |
  | --- | --- | --- | --- |
  | `mv2-eval-old300-base` | 26446502 | 3 h | when a card is free |
  | | 26446503 | 12 h | after 26446502 ends |
  | `mv2-eval-dev-base` | 26446504 | 6 h | when a card is free |
  | | 26446505, 26446506 | 12 h each | each after the one before |

  They run this cell's own `stage_eval.sbatch` from this cell's source, which is unchanged (`79b29e6`, no changed
  file, every file dated 12-07), with the same card list, 16 CPUs, 96 GB and preemption settings, and they write
  to this cell's `logs` and `out`. So the evaluations are the ones designed here, started without the wait for
  six empty links; the first link of each chain has a shorter limit than the 12 hours `submit_cell.sh` gives. An
  evaluation is resumable case by case, so a link that ends at its limit leaves the rest to the next. This
  cell's `submitted_jobs.txt` does not list the new ids.
- *The old-300 evaluation's start* (26446502, read 03:50 UTC). It started at 03:43:59 UTC on gr104, an RTX PRO
  6000 of 97,887 MiB, 43 minutes after it was submitted. Its first lines name what was designed: source
  `79b29e6`, contract `minimal_env_v2`, prompt limit 32,768, the pass's adapter (`out/pass_base/training/lora`),
  the old 300 cases read in place, output `out/eval_old300_base`, two processes on the card. Four episodes were
  written in its first five minutes; the card is 100% busy with 59.6 GB in use; no traceback. Its limit is 3
  hours and what is not done by then is left to 26446503. The development evaluation (26446504) was still
  waiting for a card.
- *The development evaluation's start, and an early read of both evaluations* (read 04:31 to 04:38 UTC; no
  evaluation has ended, so these are counts over the episodes stored so far, not results). 26446504 started at
  04:30:17 UTC on gh105, an H200 of 143,771 MiB, with three processes, 1 h 29 min after it was submitted: the same
  source, contract, adapter and prompt limit, the development suite, output `out/eval_dev_base`. **The adapter
  runs one script whatever the case, and has solved nothing yet.**
  - **Old 300 cases: 60 episodes, 0 solved, nothing declared, every one at the 16-action limit.** All 60 are the
    same: `inspect` `breakers`, then `inspect` `phasors` fifteen times. The old cases hold no phasors, so each of
    those fifteen calls is refused (`auxiliary_data_missing: the case holds no phasors`) and the adapter asks
    again. The 60 are of six classes (`cb2_dangling` 14, `control_cb` 12, `control_meter` 12, `cb2_mixed` 11,
    `cb2_split` 10, `control_rx` 1); 54 of the first 54 are cases the true diagnosis repairs. An episode takes
    103 s, so the 300 cases are about 4.4 card-hours: the first job ends at its 3-hour limit (06:44 UTC) with
    about 200 done and 26446503 has the rest.
  - **Development cases: 18 episodes, 0 solved, all 18 declared resolved, the estimator passes at the end of
    none.** All 18 are `cb2_dangling` (the suite is in class order). 13 are `inspect` `breakers`, `inspect`
    `phasors`, `reduce_readings` from the phasors, `finish` `resolved`; 5 have a `locate_unbalance` before the
    `finish`. No call was refused and none was unreadable. At this rate (about four episodes a minute) the 767
    cases take three to four hours, inside the first job's 6-hour limit.
  - **What the rows teach at these steps** (`selection_train/train.jsonl`, counted on this machine): the first
    target is `inspect` `breakers` in all 2,872 cases; the second is `inspect` `phasors` in 985 (35%),
    `correct_topology` in 983 (35%), `correct_parameters` in 421, `inspect` `spectra` in 270,
    `correct_measurements` in 90 and `finish` in 90. So the adapter takes one of the two most frequent second
    steps on every case, including cases with two breaker errors, where the true second step is
    `correct_topology`: it does not read the case. No training row holds a refused call in its history (0 of
    22,518), which is why it has nothing to do but repeat on the old cases; "What a result here can and cannot
    say" named that risk for the old cases.
  - **What this says.** It agrees with the log (validation token accuracy 0.926; the training loss at 0.16 to
    0.28 since step 513): the pass learned the calls' form and the most frequent path, not the choice between
    paths. The old-300 number is decided by the refused look and will read 0 or close to it; the development
    number will be what one fixed script solves. Neither is a reading of the rows or of the environment: the
    second cell's pass on the same rows has validation loss 0.041 to 0.050 and training token accuracy 0.99.
- *The old-300 evaluation cancelled, 2026-12-13 05:02:04 UTC, on the user's word ("Yes, cancel them")*, after
  the read above was reported with the question whether to cancel its two jobs and leave the development
  evaluation running.
  - *The cancel.* One `scancel 26446503 26446502`, the waiting job first so that it could not start in between,
    after a read that each was still in the queue, this account's, named `mv2-eval-old300-base` and run from this
    cell's folder. Both read `CANCELLED by 4493930`: 26446502 after 1 h 18 min on its card (1.3 card-hours),
    26446503 while waiting. Nothing else was cancelled or changed: the development evaluation (26446504 running,
    26446505 and 26446506 waiting) and the second cell's nine jobs read the same before and after.
  - *What it had stored.* 88 episodes in `out/eval_old300_base/episodes` and no `evaluation.json`, so there is
    no result of this evaluation, only this count: **0 of 88 solved (85 of them cases the true diagnosis repairs),
    nothing declared, every episode at the 16-action limit and every one the same script**, `inspect` `breakers`
    then the refused `inspect` `phasors` fifteen times (1,320 refused calls). The 88 are of seven classes
    (`meter_on_rx` 17, `cb2_dangling` 14, `control_cb` 12, `control_meter` 12, `control_rx` 12, `cb2_mixed` 11,
    `cb2_split` 10). The folder is left as it is; a later link of this evaluation would skip the 88 stored cases
    and run the other 212.
  - *The development evaluation at the same read* (05:04 UTC, 34 minutes after its start): 137 episodes, **0
    solved, all 137 declared resolved, the estimator passes at the end of none**, over the first six classes in
    the suite's order (`cb2_dangling` 24, `cb2_mixed` 24, `cb2_split` 24, `cb_harmonic` 24, `cb_hif` 23,
    `cb_unbalance` 18). Three scripts: the look at the breakers, the look at the phasors, the reduction and
    `finish` in 114; a `locate_unbalance` before the `finish` in 20; a `locate_hif` there in 3. One call was
    refused. An episode takes 40 s and 4.2 actions, about 4.3 episodes a minute with three processes, so the
    other 630 cases take about two and a half hours.
- *The development evaluation's end* (26446504 completed at 08:28:57 UTC; read 08:31 to 08:40 UTC). **Solved: 19
  of the 714 cases the true diagnosis repairs, 19 of 767 in all, and 0 of the 53 that neither repairs** (strict
  19). The result is in `out/eval_dev_base/evaluation.json`. Greedy, bf16, 16 actions and tables of two versions
  are the first supervised pass's evaluation settings too, and that adapter was also trained in 4-bit, so the step
  from a 4-bit pass to a bf16 evaluation is not what parts the two results.
  - *The job.* Two starts: gh105 (an H200, three processes) from 04:30:17 UTC, preempted at 05:11:36 after 41
    minutes; gr106 (an RTX PRO 6000, two processes) from 05:23:04 to the end, 3 h 06 min. 3.8 card-hours in all,
    the card 96% busy over 228 sampled minutes with 103,526 MiB in use at the most. 767 episode files, 37.5 s an
    episode on average (median 35.7, longest 56.0). No traceback, no unreadable call, no prompt refused for length
    (median 12,532 tokens, longest 17,252), no episode at the 16-action limit (mean 4.14 actions).
  - *Where the 19 are.* All in `no_error`, 19 of its 24 cases, by the four-call script: it changes nothing in the
    model, and a reduction of the phasor readings is not counted as damage. The other five `no_error` episodes are
    the ones with a location call (four `locate_unbalance`, one `locate_hif`): a false location, which is counted
    as a damaged healthy object. Every other class reads 0: 0 of 743 cases. The demonstrated sequence of a
    `no_error` case is the look at the breakers and `finish`, two calls; the adapter takes four or five.
  - *What the adapter does.* Six distinct calls in 3,179 steps: `inspect` `breakers` 767 times, `inspect`
    `phasors` 767, `reduce_readings` from the phasors 767, `finish` `resolved` 767, `locate_unbalance` at bus 13
    in 99 episodes and `locate_hif` on line 1, phase a, in 12, each before the `finish`. That is three scripts:
    the four calls alone in 656 episodes, with `locate_unbalance` in 99, with `locate_hif` in 12. They are the
    demonstrated sequences of the `unbalance` and `hif` classes, with and without the location call, and no other
    class's sequence appears. No episode holds a `correct_topology`, a `correct_parameters`, a
    `correct_measurements`, a look at the spectra, a `locate_harmonic_source` or an `undo`: of the 1,415 injected
    errors (408 lines, 335 breakers, 193 meters, 191 HIFs, 144 unbalances, 144 harmonic sources) no call repaired
    or located one.
  - *The location calls.* The same arguments every time, and none of the 111 located a disturbance. The rows'
    targets are spread: bus 13 is the target of 110 of the 861 `locate_unbalance` rows (bus 3 of 171, twelve buses
    in all), line 1, phase a, of 58 of the 1,079 `locate_hif` rows (21 line and phase pairs). Five of the twelve
    `locate_hif` calls were refused by the tool (`hif_fit_failure`: no position inside the line with a positive
    resistance), the evaluation's only refused calls; the other 106 went through and are the 106 episodes with a
    damaged healthy object. The call comes in 104 of the 456 episodes of the 19 classes that hold no HIF and no
    unbalance (23%) and in 7 of the 311 of the 13 classes that hold one (2%); none of the 24 `unbalance` episodes
    has it. So something in the case does move the adapter between its scripts, away from the cases a location
    belongs to.
  - *Declared and tested.* All 767 episodes end in `finish` `resolved`: 748 false. The estimator's test passes at
    the end of 54: 22 `no_error`, and 32 where the reduction alone makes it pass (`unbalance` 23 of 24,
    `hif_unbalance` 5, `rx_unbalance` 3, `unbalance_harmonic` 1). None of those 32 is solved: the unbalance is
    reduced, not located.
  - *The repair read-out* (`minimal_repair_breakdown_v1`): 36 of the 1,415 injected errors count as repaired
    (2.5%), none of them by a call. 24 are the lines of `rx_cb_same_line`, isolated by the wrong breaker that was
    left in place and counted as not applicable. 12 are lines whose whole error is inside their root's tolerance
    (`meter_rx2` 4, `rx2_adjacent` 3, `rx_cb_meter` 3, `rx2_distant` 2): a root declares one absolute tolerance
    for its lines, in the two roots read a tenth of its largest true value, so a small line beside a large one is
    inside it from the start (line 7 at 0.0050 + j0.0046 against the model's 0.0134 + j0.0421, in a root whose
    tolerance is 0.077). By episode: no error repaired 707, some 36, every error repaired with a healthy object
    damaged 5 (the five `no_error`), solved 19.
  - *What this says.* The read of 04:38 UTC stands for the whole suite: the pass learned the calls' form and one
    path, and this number is what that path solves, the cases with nothing to repair. It is not a reading of the
    rows, of the environment or of F3's question. The gate of F3 is on the old cases, where this adapter has no
    result (0 of 88 when its evaluation was cancelled), and it cannot be the start of the fork RL. Why this pass
    went wrong at step 193 and did not come back, where the second cell's pass on the same rows rose twice and
    came back, is not found: "Not the same experiment" below has what is known.
  - *The two links left* (read 09:30 UTC). 26446505 started at 09:03:23 UTC on gh131 and 26446506 at 09:23:56 UTC
    on gh114, both H200 nodes, 6 h 02 min and 6 h 23 min after they were submitted. Each printed "evaluation.json
    present; nothing to do" and ended as COMPLETED after 16 s, as `stage_eval.sbatch` has it; each wrote its own
    five-line log and nothing else. The result file is as it was (234,542 bytes, written 08:28:56 UTC, sha256
    `3325d1ec0339416a`; 767 cases, 19 solved, 767 episode files). **No job of this cell is in the queue, and none
    is submitted: its work on the cluster is over.** This session's job watch ended with that and is not set
    again; it never watched the second cell's jobs (`mv2f-*`), which are not this session's.

## The same rows on two cards: a second cell, read 2026-12-12

A second cell trains the same 22,518 rows on two cards. This session did not make it: I found it on 2026-12-12 on
the user's request to check the jobs and review the two-card change.

- **Where.** `/scratch/yx3882/minimal_v2_sft_fast_20261209`, jobs `mv2f-*`. Its source is a clone of this cell's
  source at `79b29e6` with 17 files changed and not committed; its logs and its `submitted_jobs.txt` still print
  `source 79b29e6`. `cell.env` there was last changed on 2026-12-10 14:09 cluster time, while the pass ran, and
  every stint reads it when it starts. This worktree holds a later revision of the same change in 15 files, also
  not committed and never run on the cluster; the two revisions differ in 11 files beyond the folder and the
  job names.
- **What it runs.** Two processes under `torchrun`, one card each, one row a process and two accumulation steps:
  four rows a step and 5,630 steps as here. Beside the second card it changes the base model to bf16 (4-bit
  here), the optimizer's kernel to fused AdamW, TF32 on, two data-loader workers, and a checkpoint every 64 steps
  (16 here).
- **The same rows in the same steps.** Both passes use seed 20261107 and the trainer's seeded sampler; rank 0
  takes every second row of the same order. The tokens a step agree with that: rank 0's two rows correlate 0.704
  with this pass's four rows at the same step over 4,257 steps (0.707 is expected, 0.016 with this pass shifted
  by one step) and are fewer at every step. The learning rate is the same at steps 1, 1,000 and 4,000.
- **Speed.** 41.6 s a step on two RTX PRO 6000 (70.9 on one here: 1.70 times), 33.4 on two H200 (57.7: 1.73),
  54.3 on two A100 (99.7: 1.84). Both cards run at 90 to 98% once the model is loaded, with 43 GB each. A step costs 9 to 17% more
  card-time than here; how much of that is the second card and how much bf16 is not separated, since no one-card
  bf16 pass exists.
- **State.** Step 4,288 of 5,630 at the read, its link 26136068 waiting after a thirteenth preemption; three links
  and its evaluations are queued behind it. Its first chain (26114975 to 26114980, 12-09 15:40 UTC) failed
  within 3 to 8 minutes a link and its logs are gone; the second chain started at 19:17 UTC the same day.
- **Its training looks as the first supervised pass's did.** Validation loss every 256 steps from 256 to 4,096:
  0.192, 0.130, 0.161, 0.210, 0.168, 0.221, 0.095, 0.109, 0.070, 0.062, 0.062, 0.069, 0.172, 0.083, 0.059, 0.041
  (this pass at 4,096: 0.173). It rose twice (steps 833 to 960, where a 64-step block reads 2.52, and steps 3,137
  to 3,264) and came back both times; its median gradient norm stays between 3 and 28. The token accuracy in its
  log (0.982 at step 4,096) counts rank 0's half of the validation rows; the loss counts all 256.
- **What the checkpoint interval costs it.** A stint that is preempted before its 64th step saves nothing, and 64
  steps take 36 to 58 minutes on two cards where the cluster may preempt after 30. Nine of the thirteen stints of
  link 26136068 kept no step. From 12-12 07:04 to 18:36 UTC the pass kept 192 steps on two cards; this pass kept
  416 on one card from 07:35 to 18:34. Over the whole pass about 650 of 4,950 computed steps were discarded (13%).
- **The interval set to 16 in its `cell.env`, 2026-12-12 23:36:36 UTC, on the user's word ("Yes, set it to
  16").** Line 43 of `/scratch/yx3882/minimal_v2_sft_fast_20261209/source/research/hpc/minimal_v2_sft_20261207/cell.env`:
  `SFT_SAVE_STEPS=64` became `SFT_SAVE_STEPS=16`, one token, written to a copy and moved into place after the
  copy's checksum matched the intended file (sha256 `3d800987eb52032f` before, `480264a0c7b0254f` after; 189
  lines, the same mode, no other file touched, 17 changed files in that source as before). Every start sources
  that file, so every start from then on passes `--save-steps 16`. The stint running at that moment (the link's
  sixteenth start, gr103, 23:14 UTC, at step 4,322 at 23:43) keeps its 64. The three starts before it (18:45,
  19:34 and 21:55 UTC) each resumed from `checkpoint-4288` and kept nothing: no step kept since 17:41 UTC.
- **That change alone does not shorten the interval of this pass.** Found after the change, by reading the
  trainer on the cluster and by a run here. The trainer (transformers 5.10.4: `trainer.py` lines 1537 to 1553,
  `trainer_callback.py` lines 583 to 589) takes the intervals from the arguments, then replaces its state with
  the resumed checkpoint's `trainer_state.json`, and saves when `global_step % state.save_steps == 0`; an
  argument that differs only prints a warning. Every checkpoint of the pass holds `"save_steps": 64`. A real
  trainer on a four-weight model on this machine (transformers 5.4.0, the same lines; a scratch probe, not
  tracked), for a pass that saved every 8 steps, was cut after step 8 and resumed with `--save-steps 2`:

  | Resumed with | New checkpoints | Warning |
  | --- | --- | --- |
  | the argument changed only (what the change above does) | 16, 24 | `save_steps: 2 (from args) != 8` |
  | the argument and the field in the checkpoint's state | 10, 12, ... 24 | none |
  | the field in the checkpoint's state only | 10, 12, ... 24 | `save_steps: 8 (from args) != 2` |
  | the argument, and the intervals read from the arguments again in code | 10, 12, ... 24 | as in the first row |

  Seen on the cluster at the pass's next start (26136068's seventeenth, gr102, 2026-12-13 00:30 UTC): the stage
  printed `save every 16, validate every 256`, it resumed from `checkpoint-4352`, and each of the two processes
  printed `save_steps: 16 (from args) != 64 (from trainer_state.json)`. The start before it (gr103, 23:14 to
  00:18 UTC, 64 minutes) had kept 64 steps, validated at step 4,352 (loss 0.050, 0.041 at step 4,096) and lost
  10 steps to its preemption; `checkpoint-4352`, written by it, holds 64 as well.

  The starts after it show the cost again (read 2026-12-13 02:53 UTC). The start of 00:30 UTC was preempted at
  01:10:00 at step 4,401 and the next one (01:13 UTC) at 01:47:47 at step 4,394: 49 and 42 steps computed from
  `checkpoint-4352`, none kept, each after printing `save every 16` and the same warning. With a checkpoint every
  16 steps and the same preemptions the first would have kept 48 of its steps and the second, starting from
  4,400, 32. The third (01:57 UTC, gr102) wrote `checkpoint-4416` at 02:47:06 UTC, whose state holds 64 again,
  and was at step 4,423 at 02:53. The training itself is healthy: over steps 4,353 to 4,416 the mean loss is
  0.056, the median 0.028, the token accuracy on rank 0's half 0.990 and the median gradient norm 3.4.

  So the pass saves every 16 steps only from a start that resumes from a checkpoint whose state holds 16. Two
  ways, neither taken without the user's word: the field `"save_steps"` in the `trainer_state.json` of the
  checkpoint the next start resumes from, 64 to 16 (two bytes; rehearsed on a copy of `checkpoint-4288`'s file:
  every other field equal, the same size, the trainer's own loader reads it), repeated on any checkpoint the
  stint running now still writes; or a callback in the cell's `research_cli.py` that calls
  `state.compute_steps(args, state.max_steps)` when training begins. A pass started from step 0 with 16 in
  `cell.env`, as this worktree's revision of the cell would be, needs neither.
- **The field set to 16 in the newest checkpoint's state, 2026-12-13 03:07:18 UTC, on the user's word ("Yes, set
  it").** The question put to the user named the newest checkpoint's `trainer_state.json`, 64 to 16, and the same
  again on any newer checkpoint a running stint still writes with 64, until a stint saves every 16 steps.
  - *The change.* In
    `/scratch/yx3882/minimal_v2_sft_fast_20261209/out/pass_base/training/checkpoint-4416/trainer_state.json`,
    `"save_steps": 64` became `"save_steps": 16`: two bytes, at offsets 1,150,835 and 1,150,836 of 1,151,226
    (sha256 `b7a9db39e9450dba` before, `07861310cd5a1a64` after). The edited text was written to a file in the
    same folder and moved into place after the script had checked that the state's step is the folder's, that the
    field stands in the file once, that the file was more than two minutes old, and that every other field of the
    edited state equals the original's. The file's mode and its time (02:47:06 UTC) are kept; the folder holds
    its 13 files as before. No other checkpoint and no other file was touched. To take it back: the same two
    bytes, 16 to 64.
  - *Read before it.* The cell's checkpoint picker (the deployed revision) takes one thing from this file, that
    `global_step` equals the folder's step, and nothing in the cell holds a checksum of it. The pruning at each
    start sorts by step, not by file time, and keeps the last three, every 256th and the one resumed from; the
    trainer deletes none itself. Room: a checkpoint is 783 MB, at most 76 more are written before the pass's end,
    and the account uses 1.51 of its 5 TB of scratch.
  - *Read after it.* On the cluster: checksum, size, mode and time as said; the state has the keys of
    `checkpoint-4352`'s, step 4,416, validation every 256, and 4,433 log entries of which the first 4,369 are
    that checkpoint's. On a copy fetched to this machine (the same checksum): turning the two bytes back gives
    the checksum recorded before the change; the cell's own picker function reads the file and finds step 4,416;
    the trainer's loader (`TrainerState.load_from_json`, transformers 5.4.0) gives `save_steps` 16, and the
    trainer's comparison with the argument `--save-steps 16` prints no warning (with 64 it prints the one seen
    in the logs, so the comparison does speak). A start resumed from it saves next at steps 4,432 and 4,448.
  - *What it does not change.* The stint running then (26136068's nineteenth start, gr102, since 01:57 UTC, at
    step 4,446 at 03:08) holds 64 in memory and writes `checkpoint-4480` with 64 if it gets that far, about
    03:30 UTC. The older checkpoints (4,352 and before) still hold 64; a start resumes from one of them only if
    the newest is incomplete.
  - *The repeat.* A loop on this machine (`save16_keeper.py`, a scratch file, not tracked; started 03:11 UTC)
    reads the pass every 150 s and runs the same script, with the same checks, on a newest checkpoint that holds
    64 once its state file is 130 s old. It writes nothing else and ends by itself when a checkpoint off the
    64-step grid holds 16, which is a stint saving every 16 steps. Its rules were checked without the cluster on
    made-up reads and on the script's saved output (19 cases).
  - *What the loop has done.* The stint reached step 4,480 and wrote `checkpoint-4480` at 03:31:17 UTC with 64.
    The loop saw it 8 s later, waited for its age, and the script changed it at 03:34:32 UTC, 3 min 15 s after
    it was written: two bytes at offsets 1,167,288 and 1,167,289 of 1,167,679 (sha256 `ddc560c2f9d475e5`
    after; `aea300fda5aa6932` as it was, found by turning the two bytes back on a fetched copy). Read afterwards
    as the first one: 13 files, the file's time kept, the keys of `checkpoint-4416`'s state, 4,497 log entries
    of which the first 4,433 are that checkpoint's, and the picker's and the trainer's loaders read step 4,480
    and `save_steps` 16. The stint was still running at step 4,508 at 03:51 UTC, 1 h 53 min after its start;
    its next checkpoint, 4,544, will hold 64 again. Loss over steps 4,417 to 4,480: mean 0.041, median 0.029,
    token accuracy on rank 0's half 0.988, median gradient norm 2.6. From 03:52 UTC the loop also keeps the
    script's whole answer for each change.
  - *The loop's second change.* The same stint wrote `checkpoint-4544` at 04:13:59 UTC with 64. The loop read it
    116 s later (too young), and at its next read the script changed it, at 04:19:13 UTC, 5 min 14 s after it
    was written: two bytes at offsets 1,183,767 and 1,183,768 of 1,184,158, sha256 `8ab88197ace18a91` before
    (the script's own read) and `2c0849c628cd66bb` after. Checked as the others, on the cluster and on a fetched
    copy. The stint was at step 4,572 at 04:32 UTC, 2 h 34 min after its start, at about 43 s a step, so
    `checkpoint-4608` (also a validation step) comes at about 04:58 UTC with 64 again. Loss over steps 4,481 to
    4,544: mean 0.050, median 0.032, token accuracy 0.985, median gradient norm 5.5; the last validation is
    still the one at step 4,352 (0.050).
  - *The end: a stint saves every 16 steps (05:05:52 UTC), and the loop has stopped.* The long stint (restart 18)
    was preempted at 04:45:17 UTC at step 4,592, 2 h 41 min after its start, so the 48 steps after
    `checkpoint-4544` were not kept. The next start (restart 19, gr103, 04:49:32 UTC) printed "save every 16",
    resumed from the edited `checkpoint-4544` and printed no mismatch warning, where the three starts before it
    each printed it. It wrote `checkpoint-4560` at 05:05:52 UTC, the first checkpoint off the 64-step grid, with
    `save_steps` 16 by itself: 13 files, 4,577 log entries of which the first 4,561 are `checkpoint-4544`'s.
    The loop read it at 05:08:30 UTC and ended. So the edit was made three times (4,416 by hand, 4,480 and
    4,544 by the loop) and is not needed again: a stint now reads 16 from the checkpoint it resumes from and
    writes 16 into each one it saves. A preemption now costs at most 15 steps, where the last three cost 49, 42
    and 48. The start's own pruning removed checkpoints 4,224 and 4,288 (it keeps every 256th, the newest three
    and the one it resumes from); this session deleted nothing.
- **State on 2026-12-13 at 08:40 UTC: step 4,838 of 5,630, and the first preemption under the 16-step interval
  cost 8 steps.** The stint that wrote `checkpoint-4560` (restart 19) was preempted at 05:51:49 UTC at step 4,616;
  the next (restart 20, gr105, 05:55:11 UTC) resumed from `checkpoint-4608` and runs at 32 s a step. Its newest
  checkpoints are 16 steps apart (4,720 to 4,832 at the read). Loss over steps 4,577 to 4,832: mean 0.037, median
  0.017, token accuracy 0.988, median gradient norm 4.9 (the last 64 steps: 0.044, 0.023, 0.987 and 4.3).
  **Validation at step 4,608: 0.0375**, its lowest reading (0.0411 at 4,096, 0.0499 at 4,352), with token accuracy
  0.985 on rank 0's half of the rows. 792 steps are left, about 7 hours of steps at this stint's rate, so its end
  is not before about 15:45 UTC. Its three links and its evaluations (`mv2f-eval-dev-base` 26352448, 26352453 and
  26352455; `mv2f-eval-old300-base` 26352460 and 26352461) wait behind it. With this cell's adapter solving 19 of
  714, that pass's adapter is the one that can say what the rows teach.
  - *At 09:30 UTC:* step 4,898 in the same stint, checkpoints to 4,896. **Validation at step 4,864: 0.0354**, the
    lowest again. Loss over steps 4,833 to 4,896: mean 0.047, median 0.029, token accuracy 0.983, median gradient
    norm 9.1. The 60 steps since the read above took 50 minutes, about 17 of them the validation reading, so with
    three readings still to come (5,120, 5,376 and the last step) the pass's end is not before about 17:00 UTC;
    the 15:45 above counted the steps alone.
- **The pass's end, read 2026-12-13 20:29 to 21:35 UTC on the user's request: complete at 19:38:59 UTC, and its
  validation loss rose abruptly at the end.** Every call of this read only read files and the queue; nothing of
  that cell was changed.
  - *How it ended.* Restart 20 (gr105) was preempted at step 5,201 (12:58 UTC), restart 21 (gr101) at 5,297 and
    restart 22 (gr103) at 5,337, with `checkpoint-5328` kept. At 15:51:19 UTC the account cancelled the waiting
    link and submitted a short chain (not this session). Job 26489465 started at 15:55 UTC on gr106 (two RTX PRO
    6000), resumed from `checkpoint-5328` and completed at 19:39:01 UTC. `out/pass_base/training.done` holds
    `global_step` 5,630 of 5,630 and `research_run_passed: true`; the adapter is `out/pass_base/training/lora`
    (262,373,216 bytes, tree sha256 `5ca89f66f6511362`). The receipt's counters are those of the last stint:
    860 calls kept, none ignored, whole or refused, at most 38 supervised positions, longest sequence 19,092.
    Its reload canary passed on a wrong call (it generated `finish` `resolved` where the row's target is
    `correct_parameters` on line 20); that is one row and not a result. Checkpoints kept: every 256th from 256
    to 5,376, and 5,600, 5,616 and 5,630.
  - *What it cost.* 39 starts (24 preempted, 7 failed, 4 cancelled, 2 at the time limit, 1 requeued, 1
    completed), 77.45 hours on two cards, so 154.9 card-hours over 4.0 days (57.6 of the hours on RTX PRO 6000
    nodes, 17.7 on H200, 1.6 on A100). This cell's pass: 119.0 card-hours over 5.3 days.
  - *Validation loss, the same 256 rows every 256 steps.* The token accuracy of the second cell counts rank 0's
    half of the rows.

    | Step | This pass: loss | accuracy | Second cell: loss | accuracy |
    | ---: | ---: | ---: | ---: | ---: |
    | 256 | 0.2613 | 0.9155 | 0.1915 | 0.9644 |
    | 512 | 0.2504 | 0.9029 | 0.1303 | 0.9674 |
    | 768 | 0.2675 | 0.8895 | 0.1614 | 0.9590 |
    | 1,024 | 0.2372 | 0.9007 | 0.2101 | 0.9365 |
    | 1,280 | 0.2251 | 0.9063 | 0.1680 | 0.9358 |
    | 1,536 | 0.2133 | 0.9129 | 0.2211 | 0.9270 |
    | 1,792 | 0.2085 | 0.9129 | 0.0945 | 0.9748 |
    | 2,048 | 0.2042 | 0.9162 | 0.1094 | 0.9687 |
    | 2,304 | 0.1866 | 0.9159 | 0.0703 | 0.9775 |
    | 2,560 | 0.1849 | 0.9156 | 0.0620 | 0.9809 |
    | 2,816 | 0.1799 | 0.9226 | 0.0620 | 0.9822 |
    | 3,072 | 0.1788 | 0.9210 | 0.0685 | 0.9818 |
    | 3,328 | 0.1863 | 0.9221 | 0.1719 | 0.9569 |
    | 3,584 | 0.1785 | 0.9223 | 0.0830 | 0.9695 |
    | 3,840 | 0.1761 | 0.9224 | 0.0586 | 0.9761 |
    | 4,096 | 0.1733 | 0.9236 | 0.0411 | 0.9823 |
    | 4,352 | 0.1742 | 0.9246 | 0.0499 | 0.9837 |
    | 4,608 | 0.1727 | 0.9235 | 0.0375 | 0.9850 |
    | 4,864 | 0.1692 | 0.9226 | 0.0354 | 0.9874 |
    | 5,120 | 0.1730 | 0.9240 | 0.0434 | 0.9864 |
    | 5,376 | 0.1637 | 0.9249 | 0.1506 | 0.9676 |
    | 5,630 | 0.1623 | 0.9258 | 0.1338 | 0.9749 |

    The second cell's series changes abruptly three times: up from 0.130 to 0.161, 0.210, 0.168 and 0.221 over
    steps 768 to 1,536 and down to 0.095 at 1,792; up from 0.069 to 0.172 at 3,328 and down to 0.083 at 3,584; up
    from 0.043 to 0.151 at 5,376 (3.5 times), where it stays (0.134 at the last step). Rank 0's accuracy falls
    with the last rise (0.987 to 0.968 and 0.975), so the saved weights are worse and not only the logged mean.
    Its lowest readings are 0.0354 (4,864), 0.0375 (4,608), 0.0411 (4,096) and 0.0434 (5,120). This pass's series
    has no jump (0.162 to 0.268, the largest rise between two readings 1.07 times): its collapse at step 193
    comes before its first reading.
  - *Where the second cell's training loss turned (means of 64 steps before and after).* Step 881: 0.313 to
    3.14 (7.14 at step 882), inside the first stint, back to 0.38 at step 962, at a learning rate of 8.4e-5.
    Step 3,165: 0.066 to 1.63 (4.76 at step 3,175), 93 steps into a stint, at 4.4e-5. Step 3,201: the next start
    read 3.365 with gradient norm 2,304 where the stint before it, continuing, read 0.157; 0.21 from step 3,239
    and 0.04 from 3,602. Steps 4,097 to 4,224: 0.039 to 0.141 and back to 0.037, both at starts (below). **Step
    5,142: 0.042 to 0.127, 534 steps into restart 20, after gradient norms of 248, 301 and 301 at steps 5,130,
    5,133 and 5,134, at a learning rate of 8.7e-6; 0.13 to 0.16 from there to the end.** The earlier turns came
    back with ten and five times that learning rate left; this one did not. Means of 256 steps from step 1:
    0.216, 0.135, 0.139, 1.099, 0.217, 0.182, 0.144, 0.106, 0.103, 0.082, 0.066, 0.062, 0.546, 0.159, 0.053,
    0.048, 0.091, 0.045, 0.038, 0.047, 0.115, 0.146.
  - *What the second cell's log counts, corrected.* Its training `loss` is the mean over both processes
    (transformers 5.10.4 `trainer.py` line 2074 gathers the two and averages). The data agree: a wrong token
    costs at least ln 2, so rank 0's own loss is at least ln 2 times one minus its accuracy, and 68 of the 2,850
    steps with a wrong token read less than that (step 2,107: 0.0150 at accuracy 0.9615, where rank 0 alone gives
    0.0267 or more), none less than half of it; in this pass no step of 5,493 does. Its `mean_token_accuracy`
    and `num_tokens` are rank 0's two rows. The validation loss covers all 256 rows and
    the validation accuracy rank 0's half. The saved adapter is rank 0's. Where the bullets above give "loss"
    and "token accuracy" of that pass side by side, they are these two different sets of rows.
  - ***A start that resumes does not always compute what the stint before it computed.*** From
    `checkpoint-4096`, eight starts computed steps 4,097 to 4,101 and read three levels:

    | Starts | 4,097 | 4,098 | 4,099 | 4,100 | 4,101 |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | the stint that wrote it, continuing (gr102), and restarts 1 (gr106), 4 (ga019), 6 (gh010) | 0.0087 to 0.0095 | 0.0044 to 0.0045 | 0.128 to 0.133 | 0.037 to 0.040 | 0.0003 to 0.0004 |
    | restarts 3 (gh133) and 5 (gh116) | 0.0228 | 0.066 | 0.124 to 0.128 | 0.060 to 0.062 | 0.0071 to 0.0080 |
    | restarts 2 (gh133) and 7 (gr102) | 0.0512 to 0.0521 | 0.134 to 0.136 | 0.251 to 0.254 | 0.147 to 0.150 | 0.075 to 0.078 |

    Rank 0's token counts are the same to four digits in all eight and its accuracy the same at the first steps.
    The level is not the card type or the node: gh133 gave two levels and gr102 two. The third group never reads
    below 0.034 over 19 steps where the first reads down to 0.0003. Restart 7 was the one kept: it wrote
    `checkpoint-4160`, and restarts 8 and 9 (from 4,160 and 4,224) repeat its values to two digits; restart 10,
    from the same `checkpoint-4224` as restart 9, reads 0.0456 where 9 reads 0.0956 and was kept. That is the
    turn at 4,097 and back at 4,225. From `checkpoint-4288`, restarts 11, 13, 14 and 15 repeat restart 10
    (0.0238, 0.0221, 0.0220, 0.0221) and restart 12 (ga021) does not (0.0129; at step 4,293, 0.2357 against
    0.058 to 0.091).
    From `checkpoint-4352`, restarts 16 and 17 repeat restart 15 (0.0003, 0.0002, 0.062 to 0.065) and restart
    18, on the same node and the same two cards, does not (0.0021, 0.0046, 0.0173, 0.1489) and was kept. From
    `checkpoint-5328`, the last start reads 1.88 times the stint before it over the nine steps both computed
    (0.0918 against 0.0436 at step 5,329): **the last 302 steps, both last validation readings and the final
    adapter come from a start that began above the stint it continued.**
    - *The rows are the same.* The progress bar's step durations of a repeating and a deviating start on equal
      cards agree step for step: restarts 1 and 7 over 40 steps (correlation 0.998, largest difference 5%),
      restarts 2 and 3 on gh133 over 44 steps (0.997, 6%), restarts 16 and 18 on the same two cards over 48
      steps (0.998, 3%). A step waits for both processes and its duration follows the rows' lengths (17 to 58 s
      in these steps), so the second process took rows of the same lengths at every step. It computed a
      different loss on them.
    - *This cell's pass repeats.* At steps 945 to 957 five starts (gr102 continuing, ga029, ga017, ga029, gr105)
      read 0.2812 or 0.2813 with gradient norm 0.57, and agree to three digits step after step; the same at
      steps 4,385 to 4,398, 5,425 to 5,438 and 5,569 to 5,582, across RTX PRO 6000, A100, B200, H100 and H200.
      In the second cell the gradient norm does not repeat even where the loss does (step 4,099 in the first
      group: 4.8, 5.3 and 30.3).
    - *The cause was not found then. It was on 2026-12-22 (workplan, section 9.4): joining the two processes can swap
      the second one's position tables, and `PYTHONHASHSEED=0` prevents it.* Read then on the cluster (transformers
      5.10.4, torch 2.10.0, accelerate 1.13.0, trl 0.24.0, peft 0.19.1) and in the deployed change: the stage picks one
      checkpoint for both processes; each
      process loads the adapter from it before the two are joined, and joining copies rank 0's weights to the
      other; each loads the optimizer's state; the sampler is seeded with the same seed in both and each skips
      the same number of its own rows; batches hold one row, so nothing is padded; the dtype cast of
      `--bf16-full-eval` runs only outside training; gradient checkpointing is on for all these cards; a
      repeating and a deviating start print the same start-up lines. By that reading both processes hold the
      same weights and rows at the first step, and the log says they do not compute the same loss. A test would
      settle which of the three differs: resume twice from one checkpoint on two cards and print, for each
      process at the first step, its own loss, a checksum of its rows' tokens and labels and a checksum of its
      adapter. It needs a few minutes of two cards and the user's word, and was not run.
    - *What this does to the readings above.* A validation reading of that pass belongs to the start that took
      it (4,096: restart 0; 4,352: restart 15; 4,608: restart 19; 4,864 and 5,120: restart 20; 5,376 and 5,630:
      the last job). The turn at step 5,142 is inside restart 20 and is not a start; the starts at 5,200, 5,296
      and 5,328 come after it. My review of the two-card change on 2026-12-12 did not find this.
  - *That cell's evaluations, not this session's, at 21:25 UTC, none ended.* The final adapter on the old 300
    cases (26489470, since 19:59 UTC) and on the development cases (26489468, since 20:18 UTC); `checkpoint-4864`
    on both (`mv2f-4864-old300` 26502471, `mv2f-4864-dev` 26502473, queued about 20:28 UTC), and two pairing jobs
    behind them (`mv2f-pair-old300` 26502798, `mv2f-pair-dev` 26502799, `out/compare_4864_5630`). Episodes so
    far, too few for a result and not a random draw of the cases:

    | | Old 300 cases | Development cases |
    | --- | --- | --- |
    | Final adapter, episodes run | 153: 23 of 128 solvable solved, 38 at the 16-action limit | 49: 5 of 49 solvable solved, 20 at the limit |
    | `checkpoint-4864`, episodes run | 108: 52 of 97 solvable solved, 6 at the limit | 36: 20 of 36 solvable solved, 5 at the limit |
    | Solvable cases both have run | 97: 52 against 18 (only `checkpoint-4864` 39, only the final adapter 5, both 13) | 36: 20 against 3 (17, 0, 3) |
    | Mean actions on the cases both have run | 6.8 against 11.1 | 7.8 against 12.7 |

    This cell's adapter solved 19 of the 714 solvable development cases, all of them `no_error` cases.
- **One stint hung.** 26136064's second start (gr105, 12-10 17:50 UTC) waited 30 minutes in the first collective
  call between the two processes and failed; `cell.env` there has set `NCCL_P2P_DISABLE` and `NCCL_IB_DISABLE`
  on RTX PRO 6000 nodes since. Whether that is the cure is not shown: stints ran 22 hours on gr106 before the
  change without a hang, and none has run on gr105 since.
- **Not the same experiment.** The two passes differ in the base model's precision, the optimizer's kernel and
  TF32 as well as in the number of cards, so a difference between their adapters cannot be put on any one of
  them. They took the same rows in the same order and this one went wrong at step 193, which points at the
  arithmetic; that is a reading, not a test.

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

## Estimates (from the smoke's rates on an RTX PRO 6000; the H200 figures use the first pass's ratio between the cards)

- **The pass.** 5,630 optimizer steps of about 49,400 tokens. The smoke ran 1.28 ms a token on an RTX PRO 6000, the
  first pass's rate on that card (1.3; it ran 1.0 on an H200). That is 63 s a step on an RTX PRO 6000 and about 49
  on an H200: 99 and 77 hours of steps. The validation view is read 22 times, 14 minutes a reading on an RTX PRO
  6000 (from the smoke's 32 rows) and about 8 on an H200. Together **about 104 card-hours on RTX PRO 6000s and
  about 80 on H200s**, against 45 to 90 in the workplan, and more with preemptions: the first pass had 24 in its
  52 hours, each costing at most 16 steps and a start. `submit_cell.sh` counts 80 s a step and submits 13 links; a
  link that finds nothing left exits at once.
- **Without the recovery paths** (`--skip-demonstrations recovery`; the selection is at
  `output/minimal_v2_f3_20261207/selection_train_success`): 14,400 rows, 3,600 steps, **about 62 card-hours on
  RTX PRO 6000s and about 48 on H200s**. The model then never sees `undo` as a target.
- **The row gate.** It took 11 minutes for the 22,774 rows (0.03 s a row). My figure before it ran was 95 minutes,
  from the smoke's 0.25 s a row on 232 rows; that time was mostly the processor's load.
- **Card memory.** 39.5 GB at the most in the smoke, in the step that holds the longest row, and 22 to 24 GB
  after it. Every card of the list has 80 GB or more.
- **Evaluations.** Measured: 0.79 ms a prompt token for each of two processes on an RTX PRO 6000, and 35.7 GB a
  process at the most on prompts of up to 21,165 tokens. If the pass's adapter takes about the 5.14 actions of the
  true sequences, the 767 development cases are about 49 million prompt tokens: about 11 hours of one process, so
  5 to 6 hours of the job with two on a 96 GB card. If it used all 16 actions on every case, as the smoke's adapter
  did, 35 hours of one process. The three 12-hour links of `mv2-eval-dev-START` cover both, the second narrowly
  where a card runs one process. One process alone on an 80 GB card was not measured; its time a token should be
  no more than a sharing process's. The old 300 cases are
  about 3 hours of one process (their prompt lengths under this contract are not measured). A process is counted at
  45,000 MiB of card, so an 80 GB card runs one, a 96 GB card two, a 141 GB card three; `EVAL_WORKERS` at
  submission sets another count. The environment's work was under 1% of the smoke's episode time, so one process
  keeps a card busy too.

## Order of work

Each line is a cluster action and was run on the user's word, all on 2026-12-07 ("Deploy and smoke" and
"Submission of the pass" above). The deploy needs a live WSL SSH master for `torch`.

```bash
bash research/hpc/minimal_v2_sft_20261207/deploy_from_windows.sh "$(git rev-parse HEAD)"   # done at 79b29e6; submits nothing
wsl -- ssh torch bash -s -- smoke base < research/hpc/minimal_v2_sft_20261207/submit_cell.sh   # done
wsl -- ssh torch bash -s < research/hpc/minimal_v2_sft_20261207/status_cell.sh             # read-only
wsl -- ssh torch bash -s -- all base < research/hpc/minimal_v2_sft_20261207/submit_cell.sh     # submitted 18:31 UTC
```

The smoke was read before `all`, for what it was run to show: the row gate's count with the 12B's tokenizer, the
two steps' card memory on the longest row, the span-only loss (`kept`, not `ignored` or `refused`), the resume
path, and the evaluation smoke's card memory and refused calls.

`all base` submits the row gate on a CPU node, the 13 links of the pass after it, and after the pass's last link
the two evaluations (three links for the 767 development cases, two for the old 300).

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
- **What this pass's result says** (2026-12-13): nothing about the three points above. Its adapter runs one path
  whatever the case and solves 19 of the 714 solvable development cases, all of them cases with nothing to repair;
  its old-case evaluation was cancelled at 0 of 88, so the gate has no reading from it. The gate and the three
  points stay open, for an adapter whose training did not go wrong.
