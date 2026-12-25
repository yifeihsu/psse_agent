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

## Local Full-Suite Row Build Command

```bash
python -m research.minimal_env.build_sft_v2_1 \
    --suite output/fault_families_v2_20261206/train \
    --output-dir output/minimal_v2_1_sft_20261220 \
    --workers 20
```
