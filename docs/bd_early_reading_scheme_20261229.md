# Early reading of passes B and D on the 128 cases

Draft scheme, 2026-12-29. Nothing in it is built or submitted.

Passes B and D and their cell (`research/hpc/sft_bd_clean_20261227`, work folder
`/scratch/yx3882/bd_full_20261229`) belong to the B/D session. This note was written at the user's request by the
session that ran the SFT-v2.2 launch cancelled on 2026-12-29, for the B/D session to build if the user approves.

## What it adds

The cell evaluates each pass on the 128 cases once, at step 8,819. This scheme adds a reading at a few earlier
steps. It is taken beside the passes and changes nothing in them.

## Why

1. **The first number is far away.** `clean_eval.py` accepts only step 8,819, and the trainer keeps the newest four
   checkpoints. D needs about 78 more hours of running and B about 114 before anyone sees whether an adapter
   repairs a case.
2. **Loss does not say whether an adapter repairs anything.** In the cancelled launch the control pass (original
   prompt, rate 1e-4) had, at step 768, a training loss of 0.21 to 0.27, a token accuracy of 0.92 and a validation
   loss of 0.215. Its adapter solved 0 of the 128 cases. The older supervised adapter solves 50 on the same
   evaluator.
3. **The cell's stop rule does not see a slow fall.** It acts on a probe loss above 2 that has jumped by 1.5, and
   the cell's README says it does not catch slow degradation.
4. **RL could start sooner.** If an adapter at step 3,072 already repairs a healthy share of the cases, preparing
   RL need not wait for step 8,819. Using an early adapter is a separate decision (see "How the readings are
   used").

## State when this was written (2026-12-30 00:05 UTC)

| | B | D |
|---|---|---|
| Prompt | original (`classic`) | measurements joined to devices (`joined_meters_v1`) |
| Step | 354, waiting in the queue | 928, running |
| Validation loss at 256 / 512 / 768 | 0.120 / not yet / not yet | 0.114 / 0.100 / 0.096 |
| Training loss, last 96 steps | 0.12 to 0.14 | 0.08 to 0.10 |
| Time for a step | about 46 s | about 33 s (19 to 22 s on H100 cards) |

D is past every step where the cancelled launch fell (265 for its control, 482 to 570 for its main pass) and its
validation loss is still falling. B is past 265.

## What is read

- **Steps:** 768, 1,536, 3,072 and 6,144, the same list for both passes. A step that a pass has already left
  behind is skipped, so D starts at 1,536. A step missed for a technical reason is replaced by the next multiple of
  256 that the pass reaches, and is reported under its real step.
- **Cases:** the frozen panel `rlval.json` (128 cases, SHA-256 `ad7cabdf...4b37ec`), the file the final evaluation
  uses.
- **Mode:** the model's own actions only (`natural` in `clean_eval.py`): greedy decoding, at most 16 actions,
  32,768 input tokens, 256 new tokens, contract `minimal_env_v2`, the pass's own observation format. The forced
  look stays with the final evaluation.

That is seven readings: four for B and three for D.

## How a checkpoint is taken

- A small job without a GPU looks at `runs/full/<pass>/` once a minute. When `checkpoint-<step>` for a listed step
  has its receipt `clean_checkpoint.json`, the job copies what the evaluator loads from an adapter folder, the
  receipt and `trainer_state.json` to a folder outside the cell, for example
  `/scratch/yx3882/bd_early_20261229/<pass>/checkpoint-<step>/`, with the pass's `minimal_observation.json` placed
  where the evaluator expects it. The optimizer and the random states are not needed.
- A copy is accepted only if the SHA-256 values of `adapter_model.safetensors` and `adapter_config.json` equal
  those in the receipt and the receipt's `step` is the listed step. A copy that fails is deleted, and the next
  checkpoint that has a receipt is tried under its real step.
- There is time for it: a checkpoint stays on disk for 32 more steps, which is at least 10 minutes on the fastest
  cards. Since release 369840a a checkpoint at a multiple of 256 is sealed before the validation, which adds about
  10 minutes more.
- Reading is all the job does in the cell. It takes no lock and writes nothing under the cell's folder.

The B/D session may prefer to take the copy inside the trainer, in a callback after the seal. That removes the
race with the checkpoint rotation, but it changes the training code again, so it would have to go through that
session's release procedure with its resume tests. The copy from outside needs no change to the pinned release,
which is why it is proposed here.

## How it is evaluated

- One job on one card per reading, on the evaluation cards (`l40s|a100|rtx6000`, no single type pinned), about
  1.3 hours each.
- The job calls `research.minimal_env.evaluate` with the arguments that `clean_eval.run` uses for the `natural`
  mode, on the copied adapter, and writes to `<early folder>/<pass>/step_<step>/natural/`.
- `clean_eval.py` is not used and not changed. It is tied to step 8,819 and seals its results under
  `runs/full/eval/`, which must hold nothing before the final evaluation.
- The scoring of each case reuses `clean_eval.features`, so an early number means what the final number means.

## What each reading reports

Numbers and no verdict:

- solved of 128, and by the groups of the final report: compound (100), harmonic (24), harmonic compound (20),
  without harmonic (104); solved under the strict audit;
- wrong "resolved" claims, episodes with no claim, episodes at the action limit, cases with damage to healthy
  devices, tool errors, mean actions;
- two read-outs of sameness: the share of episodes that follow the most frequent action sequence, and the most
  frequent target of `correct_topology` with its share. The damaged control ran one five-call sequence in 51 of 128
  episodes and named one breaker in 35 of 38 topology corrections. An adapter that is only unfinished should not
  look like that;
- against the same pass's previous reading: the cases gained and the cases lost, by case;
- the step, the adapter's SHA-256, the card type and the evaluator's commit.

A difference of a few cases between two readings is not evidence. In this project, evaluations of one adapter on
different card types have differed by a few cases.

## How the readings are used

- They are diagnostic. Nothing is selected by them and no setting changes by rule. The passes run on whatever a
  reading says.
- The comparison of D against B stays where the cell put it: step 8,819, both modes, `clean_eval.py`, unchanged.
  Early readings are reported beside it and never mixed into it.
- One alarm: a reading with 0 solved is told to the user at once. That is what the damaged control showed (0 of
  128 at step 768). Stopping a pass is the user's decision.
- The copies are kept with their format binding. Starting RL from an early adapter would be a decision of its own
  and would be recorded as one. The cell forbids choosing a checkpoint by panel score for its claim about D against
  B, and this scheme does not change that.
- The panel has been used many times. These are seven more looks at it. They select nothing, and a claim about
  generalization still needs the held-out cases, as the cell's README says.

## What must not change

1. Nothing under `/scratch/yx3882/bd_full_20261229` is written, moved, deleted or locked. `runs/full/eval/` is
   not created early.
2. The recipe, the row order, the optimizer, the checkpoint rotation and the pinned release stay as they are.
3. An evaluation job asks for one card. It is submitted only after its copy has been accepted.
4. A failure of a copy or of an evaluation stays its own. It is reported, and nothing in the passes is retried or
   touched because of it.
5. Before the first real reading the whole path is tried once on a checkpoint that is on disk at that moment, on
   a few cases, with a listing of `runs/full` before and after to show that nothing there changed. The trial is not
   a reading.

## Cost and timing

Running time still needed from the state above, with about 10 minutes for the validation at every 256th step:

| Reading | B (from step 354) | D (from step 928) |
|---|---:|---:|
| 768 | 6 h | skipped |
| 1,536 | 16 h | 6 h |
| 3,072 | 37 h | 21 h |
| 6,144 | 78 h | 51 h |
| 8,819 (final, by the cell) | 114 h | 78 h |

- Running time is not time on the clock. Since they started on 2026-12-29, D has run about 75% of the time and B
  about 40%, because of preemptions.
- D reaches step 1,536 at about 06:00 UTC on 2026-12-30 if it is not preempted. If the scheme is not live by then,
  D's first reading is the next multiple of 256 after it is.
- Seven evaluations of about 1.3 hours on one card are about 9 GPU-hours. The copy job uses no GPU. Seven copies
  take about 0.3 GB each.

## Choices that are the user's

- the list of steps (768 and 6,144 can be dropped);
- own actions only, or the forced look as well;
- the one alarm (0 solved), another line, or none;
- the card types for the evaluations;
- whether an early adapter may be used to start RL.

## Yardsticks

For orientation only: these come from other rows and other evaluators.

| Adapter | Step | Solved of 128, own actions | Evaluator |
|---|---:|---:|---|
| Cancelled launch, control pass, damaged | 768 | 0 | the launch's |
| Older supervised adapter (the launch's reference) | 4,864 | 50 | the launch's |
| SFT-v2.1 pass, before its first excursion | 384 | 10 | SFT-v2.1's |
| SFT-v2.1 pass, after its excursions | 1,504 | 5 | SFT-v2.1's |
| Two older supervised adapters | end of their passes | 55 and 65 | SFT-v2.1's |
