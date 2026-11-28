# Minimal RL Streamlined Stage C Cell (`minimal_rl_20261128`)

Prepared locally on branch `claude/minimal-rl-wave1-20261128` after the 2026-11-28 peer review of the initial accuracy-and-efficiency workplan. **Nothing here is deployed or submitted until `mrp-forks` (`minimal_rl_20261122`) completes Iteration 8 (65 steps) and the user approves deployment.**

## Arms Prepared

1. **`rl_control_noforks.json`** — Exact Stage B config (`lr=2e-5`, `clip_ratio=0.2`, `20/12` draw, `merge_shared_steps=true`) with `forks.enabled: false`, isolating how much of Stage B's gain (`198 -> 213` at step 41) comes from stabilized GRPO alone versus one-step lookahead forks.
2. **`rl_stage_c1_from_sft.json`** — Cold-starts from Supervised SFT (`198/247`), adding:
   - `update.dual_clip_ratio: 3.0`, `kl_on_supervised: true`, `supervised_max_seq_logprob: -0.287682` (`log(0.75)` on full call joint probability),
   - `reward.repeat_tool_error: 0.05` (cap `1.0`),
   - `forks.own_tool_samples: 0` (eliminating the ~90% duplicate branches), `forks.skip_unbeatable_cases: true` (skipping cases where `max_episode_reward - own_return <= min_gain`, saving ~60% of fork GPU-hours with zero truth-boolean access).
3. **`rl_stage_c1_from_stageb.json`** — Parallel warm-start arm from `mrp-forks` best evaluated adapter (`iteration_005` `213/247` or `iteration_008` once complete), paired with a greedy pass over `train_truth_sequences.json` (`out/train_pass_stageb`) to refresh the 502-case failed pool and `kl_reference_adapter` anchored to SFT (`pass_base`).
4. **`rl_stage_c1_deterrence.json`** — Optional probability-gated deterrence arm (`deterrence_weight: 0.5`, `deterrence_harm_margin: 0.25`, `deterrence_min_prob: 0.05`), penalizing harmful branches via sequence unlikelihood **only** where the current policy itself assigns joint call probability $\ge 5\%$.
5. **`rl_stage_c2_efficiency.json`** — Subsequent efficiency arm warm-started from `Stage C1` best adapter, turning on deterministic solver-count costs (`action_cost: 0.02`, `substation_solve_cost: 0.003`, `parameter_fit_cost: 0.005`, `wls_solve_cost: 0.002`) with `forks.min_gain: 0.02` and scalar return floor `forks.min_target_return: 0.55` (excluding failed/unresolved shortcuts purely by scalar reward, evaluated against the measured oracle references of `3.75` actions and `1,692` substation solves on `dev300`).
