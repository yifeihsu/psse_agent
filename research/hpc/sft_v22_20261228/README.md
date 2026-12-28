# SFT-v2.2: the compact-prompt pass and its classic control (`sft_v22_20261228`)

Prepared 2026-12-28. **Nothing is deployed and no job is submitted.** Work directory on the cluster, once deployed:
`/scratch/yx3882/sft_v22_20261228`, job prefix `v22-`. It writes into no other cell's folder.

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
2. **Smoke** (`v22-smoke`, two cards, about 1.5 hours): the pass's own trainer call on 32 rows of each arm for eight
   steps. It is the first run of this trainer, these rows and the windowed kernel on the new stack. Per arm a run
   with the stock attention and one with the windowed kernel; for the main arm also a run stopped at step four and
   resumed. `out/smoke/smoke.md` says whether it passed and which kernel the passes take.
3. **Calibration** (`v22-ref-sft4864-*`, one card each): the earlier supervised adapter (`checkpoint-4864`, read
   only) on the 128 cases with this cell's evaluator on this stack, free and with the spectra looked at first.
   The 55 of 128 quoted for it came from another harness on the old stack; this is the number the arms are read
   against. It needs neither rows nor smoke and starts at once.
4. **Pass** (`v22-train-<arm>`, two cards a link): each arm as a chain of links of at most 12 hours. A link resumes
   from the newest checkpoint; the link that finishes the arm cancels the ones still waiting; the seal
   (`v22-seal-<arm>`, CPU) closes the chain. All links wait for the smoke: if it fails, the chain leaves the queue.

## The attention kernel

`V22_ATTN` is `stock`, `sdpa_windowed` or `auto` (default): the smoke's choice. The windowed kernel computes the
40 sliding-window layers over their window only: the same function, 1.82 times faster a step on the SFT-v2.1 rows
(measured on the old stack). The smoke chooses it when, on both arms, its run completes, its losses agree with the
stock run's step by step (within the larger of 0.02 and twice what a resumed run differs from an unbroken one),
and its median step takes under 0.9 of the stock one's; and when the kernel passes its own check against the stock
attention on random states. Otherwise both arms train with the stock kernel. The first training link writes the
kernel to `out/pass_kernel.txt` and every later start of either arm follows that file.

## Evaluations while the pass runs

An arm is evaluated at the steps of `EVAL_POINTS` it passes (768, 1,536, then every 1,536 to 10,752) and at the
step it ends on, on the 128 development cases, free and with the spectra looked at first; the main arm's end also
on the 300 old cases. The evaluation jobs of a point wait held in the queue. A training link copies the point's
adapter into `out/points_<arm>/step_<S>/adapter` once the pass is 16 steps past it (the guard sets a collapsing
checkpoint aside within nine) and releases the jobs. So the control and the main arm are compared at steps 768 and
1,536 while the main arm trains on, and every later point says whether the pass is still improving.

`out/report/report.md` is rewritten at the end of every evaluation job: the training of both arms, every
evaluation step by step, the two arms case by case at the steps both were evaluated at, and every adapter against
the reference adapter case by case (exact McNemar test; one run per arm).

## What it costs

By arithmetic from the SFT-v2.1 pass and the kernel's timing on two RTX PRO 6000 (the smoke measures it):

| | Stock kernel | Windowed kernel |
|---|---:|---:|
| Seconds a step, `compact_v1` | about 30 | about 18 |
| Seconds a step, `classic` | about 48 | about 26 |
| Main pass, hours of running | about 100 | about 62 |
| Control to step 1,536, hours of running | about 21 | about 12 |
| First evaluation point (step 768) of the main arm, hours of running | 6.4 | 3.9 |
| Training card-hours, both arms | about 245 | about 150 |

Evaluations: about 2.6 card-hours for the 128 cases in one mode (72 seconds an episode in the SFT-v2.1
evaluations); 22 such evaluations for the main arm's nine steps and the control's two, the calibration's two, and
the 300 old cases once: about 85 card-hours on L40S, A100 or RTX PRO 6000 cards. Wall-clock time is longer than
running time: the SFT-v2.1 links held their cards 36% to 76% of the time (queue waits and preemptions).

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

- **A chain that ran out of links** leaves no receipt; the seal fails, and the evaluation jobs still held leave the
  queue. `submit_cell.sh pass` submits a new chain from the newest checkpoint, and the held jobs again.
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
on the cluster: the smoke is their first run.
