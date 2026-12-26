# Windowed attention against the stock kernel on two cards (2026-12-26)

The SFT-v2.1 pass (`research/hpc/minimal_v2_1_sft_20261220`) spends 44.5 s on an optimizer step of four rows of
13,246 tokens on average. Forty of Gemma 4 12B's 48 layers attend within a window of 1,024 tokens, and Transformers
5.10.4 computes them over the whole row under a band mask. `psse_env/sft/windowed_attention.py` computes the same
attention over the window only. This cell measures what that is worth in the trainer itself.

## What the job does

`smoke.sbatch` (job `wk-smoke`, two cards, its own folder `/scratch/yx3882/window_kernel_smoke_20261226`):

1. **The kernel alone**, on one card: the windowed function against the masked dense one on random states in double
   precision (outputs and gradients), then both timed in bf16 at the pass's sizes (16 heads over 8 key heads of width
   256, rows of 8,842 to 20,529 tokens). Written to `out/kernel.txt`.
2. **Rows**: 64 train rows cut from the pass's own train view by the pass's smoke rule (its longest row, then every
   kind of row in turn, seed 20261107), 8 validation rows. The pass's files are read, never written.
3. **Two runs of the trainer**, started as the pass starts it (two ranks, bf16, LoRA rank 16, one row a rank and two
   accumulated, activation checkpointing on, logits at the supervised tokens only) for 16 optimizer steps on those 64
   rows, without saves or validation on the way: `dense` with the stock attention, `windowed` with
   `--attn-implementation sdpa_windowed`. Same rows, same order, same seed.
4. **The comparison**: `out/result.md` and `out/result.json`.

Each line the trainer prints is stamped as it arrives (`stamp.py`), and the time of a step is the gap between the lines
of two logged steps, so the first step has none. `summarize.py` reads the stamps, the losses and gradient norms of both
runs, the cards' peak memory (sampled every two seconds) and the count of attention calls the windowed function
answered itself or handed to the stock one.

## Reading the result

- The time saved is that of steps 2 to 16, the same rows in both runs. One pair of runs, so no error bar: the spread of
  the per-step ratios says how even it is.
- The losses are logged to four digits. The two kernels do the same sums in another order, in bf16, so the first step
  should agree to the last digit or two and later steps drift apart slowly, as two runs of one kernel on two card types
  do. This is a check that the kernel computes the model's attention, not a claim that a pass trained with it follows
  the same path.
- Activation checkpointing is forced on, as on the pass's 96 GB cards; on a card the trainer's `auto` would leave it
  off for, the times are those of the pass's regime all the same.

## Not part of this

The pass itself is unchanged: `sdpa_windowed` is a name the trainer accepts, nothing sets it. Whether to train with
it, from which checkpoint, and after which gate is a decision for after the numbers.
