# Isolated `SFT-v2.1` 2-Card `bf16` Cell (`minimal_v2_1_sft_20261220`)

## Purpose

Trains the de-biased `SFT-v2.1` adapter on IEEE 14-bus (`case14`, with 65-node substation auxiliary telemetry) rows of
`minimal_env_v2` in its own isolated cluster directory (`/scratch/yx3882/minimal_v2_1_sft_20261220`, Slurm prefix
`mv21-*`) without touching any running RL or earlier SFT cell.

## What `SFT-v2.1` Changes (Post-Review Revision)

1. **Zero-unconditional-look quiet-table exposure & Preservation contrast (`--negative-views 1`)**:
   - `psse_env.minimal.truth.build_negative_view` executes `inspect("spectra")` on non-harmonic cases and
     `inspect("phasors")` on non-three-phase cases as `KIND_PREFIX` (`Loss = 0`, never a supervised target).
   - Supervises only post-look actions: rejecting `reduce_readings` / `locate_*` on quiet noise tables, performing
     conditional cross-view elimination (`quiet phasors` + alarming WLS on a harmonic case $\rightarrow$ supervised
     `inspect("spectra")`), and **Preservation** (`after == len(order)` on disturbance cases: valid recorded location
     supported by its table + quiet second view $\rightarrow$ `finish("resolved")` instead of indiscriminate `undo`).
2. **Immediate (`undo {}`) AND Delayed (`undo {"version": v_clean}`) false-location recovery (`--recoveries 1`)**:
   - Stages false `locate_unbalance`, `locate_harmonic_source` (quiet-table `argmin fit` and true-harmonic high-`total`
     traps), `locate_hif`, and `v1` model/meter errors with the corresponding view shown in context (`KIND_PREFIX`).
   - Splits recovery supervision across **immediate `undo {}`** and **delayed `undo {"version": v_clean}`** (where 1–2
     valid repairs follow an earlier mistake before rolling back to `v_clean` and re-applying the valid repairs).
3. **Numerical refusal classification, conflict-free `breakers_last`, and action ordering**:
   - `FAMILY_ORDER` fits stale lines after `reduce_readings` and before `locate_hif`.
   - `classify_refusal` separates `numerical_line_fit_refusal` and `numerical_hif_fit_refusal` from post-split
     `scan_dimension_mismatch` `ValueError`s (rejecting structural scan mismatches by default under `v2`) and enforces
     terminal `solved and strict.solved` on `v2` refusals.
   - `build_breakers_last` marks the opening inspection and initial diverging non-breaker step as `KIND_PREFIX`,
     eliminating identical-prompt target conflicts with `build_success` (`0` conflicting prompts).
4. **Option-A balanced multi-fault restoration (`--repeat-class v1_compound=2`) & `v1` JSON byte-identity**:
   - Restores multi-fault balanced training share while keeping `validation.jsonl` untouched and non-empty.
   - `RewardWeights.as_dict()` omits zero-valued `v2` query fees so `v1` `episode_reward` JSON stays byte-identical.
5. **2-card `bf16` training, `v2_4864` warm-start, preemption checkpoints, and fail-closed gates**:
   - Supports `SFT_START=base` (`1e-4`), `SFT_START=v2_4864` (`3e-5` from V2 `checkpoint-4864`, optional
     `SFT_MAX_STEPS_OVERRIDE`), and `SFT_START=sft1` (`3e-5` from V1 SFT).
   - Full training saves every 8 optimizer steps (`SFT_SAVE_STEPS`) and validates every 128 (`SFT_EVAL_STEPS`) by default.
     On resume each rank uses the requested save interval even when an older checkpoint recorded 32.
     The smoke test still saves every 2 steps and validates every 4. Full training publishes the checkpoint with
     the lowest validation loss via `--publish-best-eval-checkpoint`.
   - `SFT_MODE=smoke` runs a real 2-GPU continuous-vs-resumed equivalence check (`resume_equivalence.json`).
   - Separates evaluation completion (`evaluation.json`) from RL-readiness certification (`rl_ready.done`), requiring
     paired 128-case natural (`panel128`) and forced-spectra (`panel128_forced_spectra`) runs.

## What A Pass Spends Outside Training (2026-12-25)

Measured on the base pass (two RTX PRO 6000 cards, 54,566 rows, 13,642 steps) over its first 1,216 kept steps: 61 s of
running time for each kept step, of which 44.5 s is the step itself, and 64% of the wall clock waiting in the queue.

- **Starts.** Each start rebuilt the trainer's row tables from the row gate's 13.9 GB pickle, one rank after the other
  (five minutes a rank, 9 to 14 minutes a start, cards idle), and a pass on preemptible nodes starts again every one to
  four hours. `psse_env/sft/compact_rows.py` keeps the two tables on disk (`out/row_gate_cache.compact`, about 6 GB a
  set) and later starts memory-map them. The first start builds them as before, writes them, reads them back and
  compares them with what it built; every start checks each file against the checksum taken then, and anything that
  does not fit is a miss, never an error. The tables follow the row gate's cache: they are keyed by the gate's own key
  and by the state of `out/row_gate_cache.pkl`, so whatever makes the gate run again, deleting that file included,
  makes them be built again. Each key has its own directory, and a directory in place is never rewritten or removed (a
  start on another node may have it mapped): after a change of rows or code the old one stays until someone deletes
  it, with no pass running. `SFT_COMPACT_ROWS=0` turns all of this off. It is set in `cell.env`, so links already
  queued take it up at their next start.
- **Cores.** A link asks for 4 cores a card (`SFT_TRAIN_CPUS`), where it asked for 8: the two ranks kept 1.7 to 3.6
  cores of their 16 busy (sacct, nine starts), and this cluster charges fair-share usage by the cores requested, so
  the pass is charged half. This is accounting, not speed: the request itself counts a little toward the job's place
  in the queue (16 cores are 21 priority points of about 12,300 in `rtx6000`, 8 cores 10). Memory stays at 224 GB,
  which the first start after a change of rows still needs (and which is not charged).
- **Time limit.** A link asks for 12 hours and takes any slot of at least 2 (`SFT_TRAIN_TIME`, `SFT_TRAIN_TIME_MIN`;
  an empty floor asks for the whole time only). Every start was a backfill start, which had to find the whole 12
  hours free ahead of the other jobs' planned starts, and none was left running longer than 4.3. With the floor the
  scheduler places the link in a shorter gap and still gives it as much of the 12 hours as the gap holds; a start
  costs about three minutes and a save comes every 8 steps, so a two-hour slot keeps about nine tenths of its time.
  `submit_cell.sh pass` counts its links from the steps still to do and the floor, because only a link that reaches
  its limit is used up (110 links for the 12,362 steps left on 2026-12-25). How much sooner links start with the
  floor is not measured: the scheduler's test mode gives the same estimate for every time limit.
- **Validation.** One validation of the 256 rows takes about ten minutes. `SFT_EVAL_STEPS` now takes effect at the
  next start of a pass under way, as `SFT_SAVE_STEPS` does; `SFT_KEEP_EVERY` (128) is its own number, so validating
  less often deletes no checkpoint kept so far. The default stays 128.
- **The end of a pass.** The link that writes the receipt cancels the links still waiting, all but the last, which the
  evaluations wait for. Before, each leftover link had to be given two cards in turn only to find the receipt.

Resubmitting a pass under way without stopping its running link: cancel the waiting links and evaluations, then
`SFT_AFTER_ANY_JOB=<running link> bash submit_cell.sh all base`. The new links wait until that link has ended; cancel
it while it sits in the queue after a preemption and they take over from its newest checkpoint.

## When The Adapter Collapses (2026-12-26)

The base pass lost its adapter at step 1,764, 36 steps into a stint: the training loss went from 0.13 to 7.4 in one
step and stayed above 3 for eighty steps, and the validation loss at step 1,792 was 3.51 with 14% token accuracy
(0.177 and 93% at step 1,664). The weights stayed finite and moved little; what moved was the top of the model (layer
47 moved 4.8 times its usual 128-step movement, layers 0 to 27 as usual). The pass ran on from there: each start
resumes from the newest checkpoint, and the start after the collapse pruned the checkpoints just before it, so the
newest good one left was 1,664.

`psse_env/sft/collapse_guard.py` ends a stint at such a collapse. `SFT_COLLAPSE_GUARD` is on by default in
`cell.env`, which every start reads, so links already queued take it up at their next start. To turn it off for
those links, change that default in the deployed `cell.env`: a variable set at a later submission does not reach
them.

- **The rule.** Past step 64: each of the last 4 training losses is at or above 2.0 and at or above ten times the
  median of the 64 steps before them; or a loss or a gradient norm is not finite (the trainer logs the loss of such a
  step as zero, so the gradient norm is what shows it). 2.0 is well above what the untrained model loses on these
  rows (about 1.2): the rule asks for an adapter that does harm, four steps running. On the pass's first 1,896 steps
  it finds step 1,767, the fourth step of the collapse, and nothing else.
- **What it is meant to miss.** The losses of 0.8 to 2.0 over steps 420 to 429 of the same pass, after which the
  validation loss went from 0.119 (step 384) to 0.255 (step 512): those steps ran twice (a stint from checkpoint
  320, then one from 416) and the loss rose both times, to a mean of 0.73 and of 1.25. Ending a stint there would
  only meet them again. A slow rise is not found either. These are for a person reading the loss.
- **What it does.** Every rank stops at that step, with no validation and no save. Rank 0 moves the checkpoints from
  six steps before the first raised loss on into `training/collapse_guard/` (nothing is deleted: about 0.8 GB a
  checkpoint, left for a person to remove), appends the event to `training/collapse_guard/events.jsonl`, and sends
  TERM to the shell that runs the batch script. The link then exits 143 through the stage script's own TERM trap,
  which records no failure, and the next link replays from the newest checkpoint left. (A real preemption on this
  cluster does not go through that trap: the job is killed thirty seconds after the notice and requeued. A link
  ended by the guard shows as FAILED with exit code 143.)
- **Counting.** A second collapse within 32 steps of an earlier one is replayed from at least 64 steps further
  back. A third at one place, or the seventh of the pass wherever it is, ends as a failure: the link exits 1, the
  stage script writes `training.failed`, and every later link stops at once until a person clears it.
  `events.jsonl` carries the count: move it away to start again.
- **What it does not do.** It changes nothing of what is trained: the same rows in the same order at the same
  learning rate. If a collapse repeats on replay, that is the finding, and what to change is a person's choice.
- **Each start prints** `[collapse guard] on: ...` with whether it found the batch shell it would signal. Where it
  finds none, a collapse ends as a failure at the first event.
- The numbers are `PSSE_SFT_COLLAPSE_GUARD_WINDOW`, `_BASELINE`, `_FACTOR`, `_FLOOR`, `_GRACE`, `_MARGIN`,
  `_RETRIES`, `_DEEPER`, `_SAME_PLACE` and `_MAX_EVENTS`; a queued link sees them only if `cell.env` exports them.

Each event uses up one link of the chain. The ending was tested under a real shell on Linux, with a launcher that
outlives its workers, and the stopping on a real trainer on the CPU (`psse_env/sft/tests/test_collapse_guard.py`);
it has not yet run in a job on the cluster.

## Local Full-Suite Row Build Command

```bash
python -m research.minimal_env.build_sft_v2_1 \
    --suite output/fault_families_v2_20261206/train \
    --output-dir output/minimal_v2_1_sft_20261220 \
    --workers 20
```
