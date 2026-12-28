# Float32 check of the attention kernels (2026-12-28)

One job on one card, beside the SFT-v2.2 pass (`research/hpc/sft_v22_20261228`), in its own folder
`/scratch/yx3882/float32_check_20261228`.

## Why

The pass's smoke compared the stock attention with the windowed kernel in bf16, where neither is the reference:

- two runs of the same steps with the stock kernel differ by up to 0.062 in a step's loss, the windowed kernel
  from the stock one by up to 0.13 (medians 0.031 and 0.022 to 0.025);
- the same rows at the same parameters gave a gradient norm of 537 with one kernel and 56 with the other.

The smoke stopped the launch on that. The passes were started again on the stock kernel; this check says what the
smoke could not.

## What it runs

The pass's own trainer call (`cell.env`, `run_trainer`) on the smoke's 32 rows of `compact_v1`, four steps, on one
card: the four rows of a step go through one after the other, which is the same rows and the same mean gradient as
two rows on each of two cards. The learning rate is zero at step one, so the parameters are the same in every run
at steps one and two.

| run | kernel | precision |
|---|---|---|
| `bf16_stock` | stock | bf16 autocast, as the pass trains |
| `bf16_windowed` | windowed | bf16 autocast |
| `float32_stock` | stock | float32, TF32 off, no autocast |
| `float32_windowed` | windowed | float32, TF32 off, no autocast |
| `bf16_stock_again` | stock | bf16 autocast, a second run |

The float32 runs use `float32_tools/train_sft.py`, which hands the trainer's loading call float32 and changes
nothing else, with the trainer's own `--no-bf16`.

## What to read

`out/report.md`, rewritten after every run:

- **float32, windowed against stock**: whether the windowed kernel is the same computation inside the model. In
  float32 the two should give the same loss and the same gradient norm to several digits.
- **bf16 against float32**: what a step's loss and gradient norm are without bf16's rounding, with each kernel.

The cards asked for hold the model in float32 with a row's activations (about 80 GB): `h200`, `rtx6000`, `b200`.
The classic prompt is left out: its longest row does not fit in float32 on a 96 GB card, and the kernel does not
read the prompt's format.

## Run

```
bash research/hpc/float32_check_20261228/deploy_from_windows.sh <commit>      # from Windows
bash /scratch/yx3882/float32_check_20261228/source/research/hpc/float32_check_20261228/submit_check.sh   # on torch
```

A run with a good record is not run again; a run that was cut goes on from its last step's checkpoint.
