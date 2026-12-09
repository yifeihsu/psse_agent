# G-R on the historical Control + Fork sampling pool

This follow-up uses **privileged case selection**. Keep its results separate from the preregistered full-suite A/G-R experiment at `31d6b08`. The trial starts independently at Control 218, with seed 20261202, and evaluates after 1, 9 and 17 actual optimizer steps. Stop after three rounds.

## What changes

* Reproduce the ordered roster used by `c2_from_control` (B). A successful historical demonstration selects 2,093 of 2,550 IDs. The initial physical evaluation splits these into 309 failed and 1,784 solved. The sampler takes 16 from each using B's original suite order and seeds. A missing demonstration does not prove impossibility. The six archived lists are checked element by element. Only the first three are used here.
* Raise the **first whole-batch** Improve norm target from 0.20 to 0.30. Keep Preserve at 0.10. Calibrate fresh coefficients as target times base norm divided by the corresponding auxiliary norm, before global clipping. Freeze the coefficients thereafter. The ratio can change across blocks. There is no dynamic cap in this trial.
* Collect independent trajectories and branches. The original A first batch covers different cases. The initial adapter, seed and ordered cases match historical B. Generated trajectories may differ and later policies diverge.

## Information boundary

Only the offline roster exporter opens historical demonstrations and solved flags for selection. The training sampler consumes two ordered ID lists with a pinned checksum. No demonstration actions, physical labels, or audit reasons enter the observation, state gate, CE targets or gradient weights. As before, the simulator uses hidden references to produce the terminal scalar reward. The full 2,550-case scalar index is reused unchanged for input identity and coverage validation. It does not determine the strata here. The driver reports both the full environment inventory and the eligible count.

G-R keeps eta 0.25, scalar state threshold 0.55, zero additional fit cost, exact zero-sum conditional CE coefficients without micro-clipping, the existing optimizer norm limits and the same GRPO settings. A zero sum cancels a common shift of scores within one candidate set. It does not guarantee that the unrestricted policy or other states stay fixed.

## Validation and execution on Torch

Use the isolated checkout under `/scratch/yx3882/minimal_gr_b_20261208/source`. Its sibling `ops/env.sh` pins the deployed commit, sets the same model cache, CPU and prompt settings as the original run, and exports WORK, SRC, CELL, CFG and PY. Place byte-identical copies of the full index and its source seal under `data/`. The CPU check builds or verifies the immutable pool, runs the real driver check, replays the six draws through the training entry point, verifies input fingerprints, and writes a checksummed receipt. After a successful check, submit once.

```sh
source /scratch/yx3882/minimal_gr_b_20261208/ops/env.sh
sbatch "$CELL/preflight.sbatch"
# After validation, inspect audit/preflight.json and the scheduler first.
bash "$CELL/submit.sh"
```

Each link uses one GPU. The remaining links are conditional on failures of all predecessors and can continue an unfinished run after resource interruptions. Inspect any code or integrity failure before recovery. Preserve the sealed pool, per-round receipts, optimizer state and calibration on resume.

## Interpretation

At each matched step compare dev300 physical repair, strict audit, gains and losses from 218, the 63 difficult cases, false claims, healthy damage, fit counts, undo and GPU time. Report Improve/Preserve roots and states, gradient ratios and angles by block. Compare against historical B on the same draw schedule, allowing for different proposal filters and learning rules. The comparison with full-suite G-R changes both the sampling distribution and Improve target, so it cannot isolate either effect. The original paired comparison tool requires identical sampling and a shared first batch and should remain restricted to the original A/G-R pair.
