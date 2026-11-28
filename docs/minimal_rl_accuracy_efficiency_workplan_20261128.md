# Minimal Environment RL Work Plan (V2 — Peer-Reviewed Streamlined Build)

**Date**: 2026-11-28 (Revised after Peer Review & Live Cluster Verification)  
**Implemented Branch**: `claude/minimal-rl-wave1-20261128`  
**Predecessor Plans**: `docs/minimal_rl_plan_20261122.md`, `docs/rl_improvement_workplan_20261110.md`

---

## 0. Governing Zero-Domain-Rule Contract & Integrity Invariants

> [!CAUTION]
> **Strict Zero-Domain-Rule Redline**: Every mechanism in this plan operates strictly on **scalar episode returns** ($R$), **token/sequence log-probabilities** ($\log \pi_\theta(y \mid s)$, $\log \pi_{\text{ref}}(y \mid s)$), **exact call signatures**, and **environment execution status** (`status == "ok"`).
> - **Zero domain object or tool-subset rules**: `CORRECTION_TOOLS` has been removed from `psse_env/minimal/forks.py`.
> - **Zero hidden truth-boolean branching**: Outside offline scoring (`psse_env/minimal/scoring.py`), neither case skipping nor shortcut selection may read `own["solved"]` or `branch["solved"]`. Both are formulated purely via scalar reward bounds (`max_episode_reward - own_return <= min_gain` and `branch_return >= min_target_return`).
> - **Zero changes to `MinimalDiagnosisEnv`**: `psse_env/minimal/env.py`, `psse_env/minimal/episode.py`, and `psse_env/minimal/rollout.py` remain byte-identical to `503ef0eb`.

---

## 1. Empirical Baseline & Peer-Review Audit Summary (`mrp-forks`)

### 1.1 Development Suite (`dev300`, `247` Truth-Solvable Scenarios; `147/300` Breaker-Free)

| Policy / Checkpoint | Solved (`/247`) | Strict (`/247`) | vs SFT (`+G / -L`, $p$) | False Resolved | Damaged Ep (Obj) | Mean Actions | Substation Solves |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Rule Expert (`expert.py`) | 187 | 184 | `-11` net | 69 | 26 (36) | 6.53 | 1,953 |
| Truth-Built Oracle (breaker-only look) | 247 | 247 | ceiling | 0 | 0 (0) | **3.75** | **1,692** |
| Truth-Built Sequences (always open-look) | 247 | 247 | ceiling | 0 | 0 (0) | 4.24 | 3,015 |
| Supervised SFT (`pass_base`) | 198 | 198 | baseline | 72 | 27 (51) | 4.45 | 2,907 |
| Stage A (`mrp-steps`, 17 / 41 / 65 steps) | 205 / 198 / 187 | 201 / 198 / 179 | regressed at 41 & 65 | 64 / 72 / 76 | 29 / 34 / 46 | 4.45 / 4.69 / 4.87 | — |
| Stage B (`mrp-forks`, 17 steps) | 208 | 205 | `+18 / -8` ($p=0.0755$) | 61 | 32 (49) | 4.97 | 3,159 |
| **Stage B (`mrp-forks`, 41 steps)** | **213** | **211** | **`+24 / -9` ($p=0.0135$)** | **51** | **23 (39)** | 5.22 | 3,393 |

*(Note: `mrp-forks` is currently finishing Iteration 7 `rollout` on `torch`; Iteration 8's 65-step evaluation must be read before locking the Stage B warm-start checkpoint.)*

### 1.2 What the Peer Review Caught & What Changed in V2

| V1 Proposal | V2 Action | Verified Reason |
| --- | --- | --- |
| Step potential + `return_to_go` (`WP1/WP4`) | **Dropped** | Telescoping $\sum_{k \ge t} r_k$ cancels `repair (+1) + undo (-1) = 0` inside $G_{i,t}$ (fails to protect early repairs) while subtracting $\bar{R}_{\text{group}}$ adds a $-w_{\text{pot}}$ bias to all post-repair actions and breaks `merge_shared_steps` cancellation. `env.py`/`episode.py`/`rollout.py` reverted to `503ef0eb`. |
| Unfiltered `harm_pairs` contrastive loss (`WP3b`) | **Redesigned as Optional Probability-Gated Deterrence** | Across Iterations `0..5`, unfiltered `harm_pairs` produced `461` pairs (`w=312.2`) vs `120` positive rows (`w=103.8`), with `249/461` pushing down harness-injected `finish(resolved)` at pre-repair states where $\pi_\theta \approx 0$. Redesigned to filter under `manifest.current_adapter` for $p_\theta(a_- \mid s_t) \ge 0.05$ (`deterrence_min_prob`), dropping zero-probability false alarms before update. |
| Token-mean `supervised_max_logprob` (`WP2`) | **Fixed to Sequence-Total `supervised_max_seq_logprob`** | Capping `logprobs.mean()` at $\log 0.85$ stopped optimization at $0.85^{13} = 0.12$ call probability on a 13-token call. Replaced by clamping `logprobs.sum()` at $\log 0.75$ (`-0.287682`), invariant to token length. |
| `online_frontier` (`WP4`) | **Replaced by Sharded `train_pass` Refresh** | `train_pass` holds `502` failed cases (`502 / 20 = 25.1` iterations/cycle), so a 9-iteration run never revisits a case. Stage B warm-start instead runs a sharded greedy pass over `train_truth_sequences.json` (~6–9 GPUh) and uses explicit `kl_reference_adapter`. |
| `state_beam_size=4` & Depth-2 (`WP3`) | **Deferred (`0` / off in configs)** | 2 shard workers already peak at ~66 GB VRAM; `num_beams=4` duplicates 10–15k prompt KV caches 4x. `own_tool_samples` set to `0` (eliminating ~90% duplicates) and `CORRECTION_TOOLS` removed from `forks.py`. |
| Forking already-solved cases (`20–22/32` per iter) | **Added Scalar Ceiling Skip (`skip_unbeatable_cases`)** | Skips branching when `max_episode_reward(weights) - own_return <= min_gain` (`0.99 - own_return <= 0.10`), saving ~60% of fork GPU-hours with zero access to `own["solved"]`. |
| Efficiency gates (`<= 3.80` act, `<= 1,450` sub solves) | **Recalibrated + Scalar Return Floor (`min_target_return`)** | Omniscient breaker-only truth sequences cost `3.75` actions and `1,692` substation solves. Efficiency arm sets `min_target_return = 0.55` (excluding `return < 0` unresolved shortcuts without reading `branch["solved"]`) and calibrates targets between SFT (`4.45` / `2,907`) and Oracle (`3.75` / `1,692`). |

---

## 2. Implemented Code Components (`claude/minimal-rl-wave1-20261128`)

1. **`psse_env/minimal/scoring.py`** *(WP1 — `scoring.py` only, `env.py` untouched)*:
   - `RewardWeights`: `repeat_tool_error` (default `0.0`), `repeat_tool_error_cap` (`1.0`), and deterministic `CostMeter` solver weights `wls_solve_cost`, `substation_solve_cost`, `parameter_fit_cost`, `measurement_repair_cost` (all default `0.0`).
   - `max_episode_reward(weights, min_actions=1)`: exact scalar ceiling `weights.success - min_actions * weights.action_cost`.
   - `repeated_tool_error_units` ($m(m-1)/2$ per repeated refused `action_signature`) in `score_episode`.
2. **`psse_env/rl/update.py` & `psse_env/rl/rows.py`** *(WP2)*:
   - `dual_clip_ratio: float | None = None`: Ye et al. (2020) negative-advantage upper ratio clamp ($r \le c$ for $A < 0$), with `dual_clipped_tokens` tracked in `OnPolicyCheck`.
   - `kl_on_supervised: bool = False`: PEFT adapter-safe reference KL on supervised/fork rows (computed before trainable forward pass).
   - `supervised_max_seq_logprob: float | None = None`: clamps full-call `logprobs.sum()` on positive supervised rows (`lifecycle_term >= 0`).
   - Negative `lifecycle_term < 0` Gated Sequence Unlikelihood (`-log(1 - p_seq) / token_count * |w|` when $p_{\text{seq}} \ge \text{deterrence\_min\_prob}$, else `0.0`) + `abs(lifecycle_term)` row bound scaling.
   - `preservation_multiplicity: "sampled" | "group"` in `RowSettings`.
3. **`psse_env/minimal/forks.py`, `psse_env/minimal/policy.py`, `psse_env/dagger/research_policy_factory.py`, & `research/minimal_env/rl_train.py`** *(WP3 & Driver)*:
   - `CORRECTION_TOOLS` completely removed from `forks.py`; candidate beam infrastructure (`generate_candidates` / `act_candidates`) available and kept off (`state_beam_size: 0, tool_beam_size: 1`) in 2-worker configs.
   - `skip_unbeatable_cases: bool = False`: skips state branching when `max_episode_reward(weights) - own_return <= min_gain` (pure scalar check).
   - `min_target_return: float | None = None`: scalar return floor in `better_branches` and `states_above_the_own_return`.
   - `kl_reference_adapter: str | None = None` in `MinimalRLConfig`.
   - `deterrence_rows` in `rl_train.py`: pre-update `torch.no_grad()` probability filter (`seq_prob >= deterrence_min_prob`), selecting at most one branch per `(case, state)` by expected counterfactual harm `seq_prob * harm`, cached in `deterrence_selected.json` for bit-exact preemption recovery.

---

## 3. Experimental Matrix (`research/hpc/minimal_rl_20261128/`)

| Arm | Config File | Purpose & Key Settings |
| --- | --- | --- |
| **Control (No Forks)** | `rl_control_noforks.json` | Stage B exact config with `forks.enabled: false` — isolates stabilized GRPO (`clip=0.2`, `lr=2e-5`, `merge_shared_steps`, `20/12`) vs one-step forks. |
| **Stage C1 — Arm 1 (From SFT)** | `rl_stage_c1_from_sft.json` | Cold-starts from SFT (`198/247`); `dual_clip_ratio=3.0`, `repeat_tool_error=0.05`, `kl_on_supervised=true`, `supervised_max_seq_logprob=log(0.75)`, `own_tool_samples=0`, `skip_unbeatable_cases=true` (~60% faster forks). |
| **Stage C1 — Arm 2 (From Stage B Best)** | `rl_stage_c1_from_stageb.json` | Warm-starts from `mrp-forks` best evaluated adapter (`iteration_005` or `iteration_008` once complete) after running greedy `train_pass_stageb`; `lr=1.5e-5`, `kl_reference_adapter` anchored to SFT. |
| **Stage C1 — Deterrence (Optional)** | `rl_stage_c1_deterrence.json` | Same as Arm 2 with `deterrence_weight=0.5`, `deterrence_harm_margin=0.25`, `deterrence_min_prob=0.05` (`skip_unbeatable_cases=false`). |
| **Stage C2 — Efficiency (Later Arm)** | `rl_stage_c2_efficiency.json` | Warm-starts from Stage C1 best; `action_cost=0.02`, `substation_solve_cost=0.003`, `parameter_fit_cost=0.005`, `wls_solve_cost=0.002`, `min_gain=0.02`, `min_target_return=0.55`. Targets calibrated against SFT (`4.45` act / `2,907` sub) and Oracle (`3.75` act / `1,692` sub): `mean_actions <= 4.15`, `substation_solves <= 2,300`, net `solved` loss `<= 1`. |
