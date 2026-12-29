# SFT-v2.2: the compact-prompt pass and its classic control (`sft_v22_20261228`)

Prepared 2026-12-28; deployed at commit 80b4285 and submitted the same day on the user's word (see "As run" below).
Work directory on the cluster: `/scratch/yx3882/sft_v22_20261228`, job prefix `v22-`. It writes into no other
cell's folder.

## What it is

A supervised pass from the base model (`google/gemma-4-12B-it`) that replaces the SFT-v2.1 pass, which lost its
adapter at step 1,764 and whose checkpoints of steps 384 and 1,504 repair 10 and 5 of the 128 development cases
(the earlier supervised adapter repairs 55).

| Arm | Prompt | Runs | Tokens a row (mean) |
|---|---|---|---:|
| `compact_v1` (main) | `psse_env/minimal/compact_format.py` | the whole pass, 11,514 optimizer steps | 9,159 |
| `classic` (control) | as SFT-v2.1 | the same samples in the same order, stopped at step 1,536 | 12,978 |

Both arms: the same 46,054 rows (35,276 protected rows, the 584 restored decisions, the 10,194 copies of the
compound classes), the same seed, the same recipe, two cards in bf16, four rows a step. The control's schedule is
the whole pass's, so it can be continued from its checkpoint if it is the arm to keep.

## The recipe

| | SFT-v2.1 | SFT-v2.2 |
|---|---|---|
| Learning rate | 1e-4, linear decay | the same |
| Warm-up | none | **128 steps**, linear from zero |
| Adam | betas (0.9, 0.999), eps 1e-8 | betas (0.9, **0.99**), eps 1e-8 |
| Gradient clipping | global norm 1.0 | the same |
| TF32 | on | **off** |
| Collapse guard | added after the collapse | **on from the first step** |
| LoRA | rank 16, alpha 16, no dropout, q/k/v/o and the MLP of all 48 layers | the same |
| Software | torch 2.10.0, transformers 5.10.4, trl 0.24.0, peft 0.19.1 | **torch 2.16.0+cu132, transformers 5.27.1, trl 1.20.0, peft 0.22.0** |
| Rows | 54,566 | **46,054** |
| Validation | every 128 steps (ten minutes each) | every 256 steps |

Why these: the saved Adam states of the SFT-v2.1 pass hold thousands of parameters stepping 2 to 5 learning rates
(a typical one steps 0.15); with beta2 0.999 a parameter whose gradient has just grown can step up to 7.3 rates for
hundreds of steps, with 0.99 at most 2.35. The warm-up lets the second-moment average fill before the rate is at its
peak. Neither is proven to be the cause of the collapse; the guard is there for that. Each of the five settings is a
line of `cell.env` (`SFT_LEARNING_RATE`, `SFT_ADAM_BETA2`, `SFT_WARMUP_STEPS`, `SFT_TF32`, `SFT_COLLAPSE_GUARD`).

`USE_HUB_KERNELS=0` is set in every job: Transformers 5.27 replaces layers with kernels from the Hub by default.

## The stages

Each needs the user's word. `submit_cell.sh all` submits them in one call, each waiting for what it needs.

1. **Rows** (`v22-rows`, CPU): both arms' rows from the SFT-v2.1 rows (read only), checked against
   `expected_rows.json` (the local build), then the tokenizer's row gate per arm.
2. **Smoke** (`v22-smoke`, two cards, about two hours): the pass's own trainer call on 32 rows of each arm for eight
   steps. It is the first run of this trainer, these rows and the windowed kernel on the new stack. Per arm a run
   with the stock attention and one with the windowed kernel. For the main arm also a run stopped at step four,
   resumed to step eight, and started once more from the last step's checkpoint (a link preempted while it
   finished); then four cases evaluated with the smoke's adapter, the evaluator's first run on this stack with the
   compact prompt. `out/smoke/smoke.md` says whether it passed and which kernel the passes take. It passes only
   when every reading is there: the adapters, the saved optimizer's beta2, the rising learning rate, the row tables
   kept by the first start and memory-mapped by the later ones, a resume whose losses agree with the unbroken
   run's, and the evaluation's result. A smoke that failed runs again what failed.
3. **Calibration** (`v22-ref-sft4864-*`, one card each): the earlier supervised adapter (`checkpoint-4864`, read
   only) on the 128 cases with this cell's evaluator on this stack, free and with the spectra looked at first.
   The 55 of 128 quoted for it came from another harness on the old stack; this is the number the arms are read
   against. It needs neither rows nor smoke and starts at once.
4. **Pass** (`v22-train-<arm>`, two cards a link): each arm as a chain of links of at most 12 hours. A link resumes
   from the newest checkpoint; the link that finishes the arm cancels the ones still waiting; the seal
   (`v22-seal-<arm>`, CPU) closes the chain. All links wait for the smoke: if it fails, the chain leaves the queue.
   A start that cannot train for a reason the next link would meet too (no rows, another stack, no kernel settled,
   no checkpoint that can be resumed from) ends the chain with `pass.failed` instead of using up the links.
   A link whose trainer ends in an error hands on to the next link, which resumes from the newest checkpoint; three
   starts in a row that fail before writing a checkpoint end the chain (`TRAIN_FAILED_STARTS_MAX`; the starts are
   listed with their node and card in `out/pass_<arm>/failed_starts.txt`).

### As run (2026-12-29): two faults of the cell as deployed

The cell on the cluster (source 80b4285) was not changed; this folder was, after the fact.

- `SFT_GRADIENT_CHECKPOINTING` was `auto`, the SFT-v2.1 cell's setting: the trainer then turns gradient
  checkpointing off on a card of 170,000 MiB or more. Every link had started on RTX PRO 6000 cards (97,887 MiB)
  until the main arm's link 28429793 started on two B200 cards (183,359 MiB) and ran out of memory in its first
  step (174.74 GiB in use of 178.36). The setting is `on` now, on every card.
- A trainer error ended the chain at once (`pass.failed`, the waiting links cancelled). That one start ended the
  main arm's chain at checkpoint 384, after its four collapses (steps 482, 501, 549 and 570, each replayed by the
  guard). A link now hands on, as written above.

## The attention kernel

`V22_ATTN` is `stock`, `sdpa_windowed` or `auto` (default): the smoke's choice. The windowed kernel computes the
40 sliding-window layers over their window only: the same function, 1.82 times faster a step on the SFT-v2.1 rows
(measured on the old stack). The smoke chooses it when the kernel passes its own check against the stock attention
on random states and, on both arms, its run completes, computes its sliding layers over the window, agrees with
the stock run's losses step by step, and its median step takes under 0.9 of the stock one's. The bound on the
losses is the larger of 0.02 and twice the noise (two independent runs of steps one to four), never above 0.05.
A kernel that was measured and falls short means the stock kernel for both arms. A kernel that could not be
measured (no step times, no call count) fails the smoke: the difference is a third of the pass's cost, and it is
not settled by default. The first training link writes the kernel to `out/pass_kernel.txt` and every later start
of either arm follows that file.

As run (2026-12-28 and 29): the smoke ended "not passed" on the 0.05 cap. The stock kernel differs from itself by
0.062 on these steps, so the cap was below the trainer's own run-to-run difference; the rule is left in the code as
it ran. Both passes were then started without a smoke job, with `out/pass_kernel.txt` written by hand as `stock`.
The float32 check (`research/hpc/float32_check_20261228`) found the two kernels equal to 7e-5 in loss at identical
parameters. On the user's word the kernel file is changed to `sdpa_windowed` once the control arm has ended, after
a rehearsal of such a change on one card: `research/hpc/kernel_switch_20261229`. `out/kernel_changes.txt` records
the change, and the main arm's receipt names the kernel of its last link.

## Evaluations while the pass runs

An arm is evaluated at the steps of `EVAL_POINTS` it passes (768, 1,536, then every 1,536 to 10,752) and at the
step it ends on, on the 128 development cases, free and with the spectra looked at first; the main arm's end also
on the 300 old cases. A training link copies a point's adapter into `out/points_<arm>/step_<S>/adapter` once the
pass is 16 steps past it (the guard sets a collapsing checkpoint aside within nine). So the control and the main
arm are compared at steps 768 and 1,536 while the main arm trains on, and every later point says whether the pass
is still improving.

This cluster lets a user change nothing about a queued job (no hold, release or update), so the evaluation jobs
cannot wait held. Each point has a **gate** (`v22-gate-<arm>-s<S>`, one CPU): it waits until the adapter's copy is
recorded and then ends well, and the point's evaluation jobs wait for it (`afterok`). The gates of an arm wait for
one another, so one runs at a time. A gate ends badly, and its evaluations leave the queue, when the pass has
failed, or the arm has had no link queued or running for ten minutes. The gates, the rows job and the seals run in
the short CPU partition (`cpu_short`: six hours at most, jobs start within seconds; `cs` had 1,358 jobs waiting on
priority on 2026-12-28). After five hours of one run a gate puts itself back in the queue for a new time limit (a
job may do that here: probe job 28391477). `submit_cell.sh eval` submits whatever a gate's end left unevaluated.

`out/report/report.md` is rewritten at the end of every evaluation job: the training of both arms, every
evaluation step by step, the two arms case by case at the steps both were evaluated at, and every adapter against
the reference adapter case by case (exact McNemar test; one run per arm).

## What it costs

Predicted for two RTX PRO 6000 cards from three timings, none of them of this cell (the smoke measures it):

- the SFT-v2.1 pass: 44.5 to 44.9 s a step over 1,570 steps, classic rows 2% longer than these;
- another session's benchmark of 2026-12-28 on this stack (job `bd-micro`, stock kernel): 43.93 s a step on six
  steps of classic rows, and 18 pairs of one step in two prompt lengths, where the time goes with the row length
  to the power 1.7 to 1.9 (single steps, a few seconds of noise each);
- the kernel's 15 paired steps of 2026-12-26: windowed = 5.4 + 0.44 x stock, in seconds a step.

TF32 was on in all three and is off here. Row lengths: 12,978 tokens `classic`, 9,159 `compact_v1` (every 20th row).

| | Stock kernel | Windowed kernel |
|---|---:|---:|
| Seconds a step, `compact_v1` | about 24 (21 to 27) | about 16 (15 to 18) |
| Seconds a step, `classic` | about 43 (41 to 45) | about 24 (23 to 26) |
| Main pass, hours of steps alone | 77 | 51 |
| Main pass, hours of running (with its 44 validations) | about 81 | about 54 |
| Control to step 1,536, hours of running | about 19 | about 11 |
| First evaluation point (step 768) of the main arm, hours of steps | 5.1 | 3.4 |
| Training card-hours, both arms | about 200 | about 130 |

(The first version of this table said 30 / 18 and 48 / 26 seconds a step: operation counts for the compact rows,
and the kernel job's own 15 steps for the classic ones.)

Evaluations: about 2.6 card-hours for the 128 cases in one mode (72 seconds an episode in the SFT-v2.1
evaluations); 22 such evaluations for the main arm's nine steps and the control's two, the calibration's two, and
the 300 old cases once: about 85 card-hours on L40S, A100 or RTX PRO 6000 cards. The gates: one CPU per arm while
its pass runs. Wall-clock time is longer than running time: the SFT-v2.1 links held their cards 36% to 76% of the
time (queue waits and preemptions).

## How to run it

```bash
# 1. from this checkout, with the branch committed: source only, submits nothing
bash research/hpc/sft_v22_20261228/deploy_from_windows.sh <commit40>
# 2. on torch
CELL=/scratch/yx3882/sft_v22_20261228/source/research/hpc/sft_v22_20261228
bash $CELL/submit_cell.sh all           # rows, smoke, calibration, both passes with their evaluations
bash $CELL/status_cell.sh
```

Or one by one: `rows`, `smoke`, `calibrate`, `pass [MAIN_LINKS] [CONTROL_LINKS]` (defaults 60 and 14; unused links
are cancelled), `eval` (whatever can be evaluated now and is neither done nor queued). `V22_ARMS="compact_v1"`
restricts `pass` and `eval` to one arm.

- **A chain that ran out of links** leaves no receipt; the seal fails, and the gates and evaluation jobs still
  waiting leave the queue. `submit_cell.sh pass` submits a new chain from the newest checkpoint, with new gates.
- **A call of `submit_cell.sh` that stops half way** (the scheduler refuses a job) prints the ids it had submitted
  and the `scancel` call that removes them.
- **A collapse**: the guard ends the stint within four steps, sets the checkpoints the collapse may have written
  aside in `training/collapse_guard/` and the next link replays from the newest one left; a third collapse at one
  place ends the chain as a failure (`pass.failed`), for a person to look at.
- **To continue the control** past step 1,536: remove its `pass.done`, `training/lora` and
  `training/research_run.json`, and submit `pass` with `V22_CONTROL_STEPS=11514 V22_ARMS=classic`.
- A pass keeps the stack of its first start (`stack.txt`); a start on other package versions is refused unless
  `V22_ALLOW_STACK_CHANGE=1`.

## What is not in it

- The RL drivers are not wired for the compact prompt: an RL run from a `compact_v1` adapter needs the policy to be
  given the format (`minimal_policy_factory(..., prompt_format=...)`); today it refuses rather than mix formats.
- No change to what a row holds, no per-layer learning rate, no limit on the size of an update: one recipe change
  at a time, so that what the pass does can be read against SFT-v2.1.

## Files

| File | What it is |
|---|---|
| `cell.env` | the settings, and the functions every job shares (the trainer call, the points, the kernel) |
| `expected_rows.json` | what the rows stage must build |
| `stage_rows.sbatch` | CPU: build both arms' rows, check them, row gate |
| `stage_smoke.sbatch`, `smoke_report.py` | the smoke and what it found |
| `stage_train.sbatch`, `points.py` | one link of one arm's pass; the adapters of the evaluation points and the receipt |
| `stage_gate.sbatch` | CPU: waits for one evaluation point's adapter; the point's evaluations wait for it |
| `stage_seal.sbatch` | CPU: the end of an arm's chain |
| `stage_eval.sbatch` | one adapter on one set of cases |
| `submit_cell.sh`, `status_cell.sh`, `deploy_from_windows.sh` | submit, read, deploy the source |
| `report.py` | the passes and the evaluations side by side |
| `test_cell.py` | the report and the helpers; a whole training link and the submission against stand-ins |

Tests: `python -m pytest research/hpc/sft_v22_20261228/test_cell.py psse_env/sft/tests
psse_env/minimal/test_compact_format.py research/minimal_env/test_format_rows.py`.

Checked on the new stack from the login node (2026-12-28, nothing written): the windowed kernel registers with
Transformers 5.27.1 and equals the stock attention on small random states; TRL's configuration takes every
argument of the trainer call, with Adam's betas (0.9, 0.99) and the 128-step warm-up. The job scripts have not run
on the cluster: the smoke is their first run. An independent review of the scripts (2026-12-28) found that held
jobs cannot be released here, that the smoke passed on missing readings and on a resume it never compared, and a
race on the kernel file; all three are changed, with the smaller findings.
