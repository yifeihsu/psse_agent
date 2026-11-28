# Minimal Environment RL Work Plan: Accuracy & Efficiency Co-Optimization (Zero-Rule Contract)

**Date**: 2026-11-28  
**Target Branch / Worktree**: `claude/rl-project-restructure-6526b4`  
**Predecessor Plans**: `docs/minimal_rl_plan_20261122.md`, `docs/rl_improvement_workplan_20261110.md`

---

## 0. Governing Scientific & Engineering Contract (Read First)

> [!CAUTION]
> **Strict Zero-Domain-Rule Redline**: The research objective is to surpass both the rule-based expert (`184/247`) and supervised imitation (`198/247`) on **diagnostic accuracy** and **computational efficiency** purely through Reinforcement Learning. Any PR/commit that introduces domain heuristics, diagnostic thresholds, or privileged truth branching into action selection or training-row filtering is **rejected**.

### 0.1 Forbidden Patterns (Hard Redlines)
1. **No power-grid argument or tool-class heuristics**: Training, exploration, and fork selection code MUST NOT inspect or branch on domain argument fields (`line`, `meters`, `breaker`, `status`, `view`, `flip`), scenario `compound_class`, or privileged tool subsets such as `CORRECTION_TOOLS` (note: WP3 explicitly removes the legacy `own_tool in CORRECTION_TOOLS` check in `psse_env/minimal/forks.py`). The only enumerable tool expansion permitted is `FINISH` over its two schema-declared outcomes (`OUTCOMES`), which is part of the action grammar.
2. **No numerical threshold gates**: Do NOT read `chi_square`, `max_residual`, `flip_chi_square`, multipliers, or `estimator_passes` anywhere in controller, exploration, fork selection, or row weighting logic.
3. **No hidden-truth branching in row selection**: Do NOT condition `min_gain`, fork pruning, depth-2 expansion, or loss weights on `score["solved"]`, `repaired`, or `damaged` booleans. Every RL operator outside `psse_env/minimal/scoring.py` may read **only**:
   - Scalar rewards / step returns ($R$, $r_t$, $G_t$, $Q(s_t, a)$),
   - Token log-probabilities $\log \pi_\theta(y \mid s)$ and $\log \pi_{\text{ref}}(y \mid s)$,
   - Exact token-sequence or canonical JSON call equivalence (`completion_token_ids`, `signature(action)`), and
   - Environment execution status (`result["status"] == "ok"`).
4. **Single-pass greedy deployment**: `MinimalDiagnosisEnv` (`psse_env/minimal/env.py`) and `research.minimal_env.evaluate` (`research/minimal_env/evaluate.py`) remain 100% single-trajectory greedy decoding with zero test-time branching, verifiers, or retry wrappers.

### 0.2 Update Integrity Invariants (`rl_update_integrity_v1`)
All changes MUST pass `update_integrity` (`psse_env/rl/integrity.py`) with `ok == True` and zero stop conditions:
- **Critical Provenance Rule**: Counterfactual fork branches are harness interventions (`act_forced` / `act_candidates`), NOT on-policy rollout samples. They MUST NEVER be routed through the sampled `policy_row` path where `OnPolicyCheck` (`first_step_rows_without_record`) or `RowSettings(require_sampling_records=True)` expects rollout `sampling_logprobs`. Keep all fork-derived objectives in the off-policy counterfactual/supervised loss path (`row.supervised = True` or dedicated contrastive fields handled inside the `if row.supervised:` branch of `psse_env/rl/update.py`), ensuring `rows["rows"] == update["rows"]` and `each_row_once == True`.
- **Preemption Determinism**: Any new `TrainingRow` field or `UpdateSettings` field MUST participate in `batch_digest` (`psse_env/rl/update.py`) and `UpdateCheckpoint` serialization so Slurm preemptions resume bit-exactly.

---

## 1. Empirical Baseline & Bottlenecks (`mrp-forks` @ Iteration 5 / 41 Steps)

Live HPC evaluation on `dev300` (`247` truth-solvable scenarios, `53` unsolvable control/ambiguous scenarios):

| Policy / Checkpoint | Solved (`/247`) | Strict (`/247`) | vs SFT (`+G / -L`, $p$) | False Resolved | Damaged Ep (Obj) | Mean Actions | Substation Solves | Param Fits |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Rule Expert (`expert.py`) | 187 | 184 | `-11` net | 69 | 26 (36) | 6.53 | 1,953 | 966 |
| Supervised SFT (`pass_base`) | 198 | 198 | baseline | 72 | 27 (51) | **4.45** | 2,907 | 431 |
| Stage A (`mrp-steps`, 41 steps) | 198 | 198 | `+19 / -19` ($p=1.00$) | 67 | — | 4.88 | — | — |
| Stage B (`mrp-forks`, 17 steps) | 208 | 205 | `+18 / -8` ($p=0.0755$) | 61 | 32 (49) | 4.97 | 3,159 | 515 |
| **Stage B (`mrp-forks`, 41 steps)** | **213** | **211** | **`+24 / -9` ($p=0.0135$)** | **51** | **23 (39)** | 5.22 | 3,393 | 530 |

### Five Concrete Bottlenecks Identified in `iteration_005` Diagnostics
1. **Post-Repair Over-Correction & `undo` Regressions (`6` of `9` lost cases, including `3` `control_meter` losses)**:
   - In `r0_007c37519b53`, `r0_b148f259473a`, `r0_e11f8bc262e2`, `r0_94ed7eef5c97`, `r0_9f52b7579104`, and `r0_a7014fc5a4e1`, the policy **first repairs the true fault**, reaches a clean state, and instead of `finish(resolved)`, calls `undo()` followed by `correct_parameters(healthy_line)`!
   - **Root causes**:
     - `better_branches` (`psse_env/minimal/forks.py`) discards ~98% of executed branches—specifically all **negative counterfactual branches** at clean states where `undo()` or `correct_parameters(healthy)` destroys a `+0.97` return.
     - In `psse_env/rl/rows.py` (line 743), `preservation="one"` assigns `multiplicity=1` instead of `len(paired)` (`8`) on deterministic `8/8` solved groups (`reward_spread == 0`), cutting KL retention weight by **8x** on clean single-fault cases.
     - Terminal-only `episode_reward` gives the exact same negative advantage to the early steps that *repaired* all faults and the later step that *undid* them.
2. **Over-Abstention Drift (`solved_but_not_declared = 2`)**:
   - In `r0_02d0e946f124` and `r0_d9e94844595d` (even with `estimator_passes=True`!), all physical errors were repaired with zero damage, yet the policy called `finish(unresolved)`. Unanchored NLL on fork `supervised` rows (`psse_env/rl/update.py` lines 1454–1466) has no KL penalty to `reference` and no probability/margin ceiling.
3. **One-Sided PPO Clipping Spikes**:
   - `_policy_term` (`psse_env/rl/update.py` lines 1648–1665) uses `-torch.minimum(r*A, clip(r)*A)`. For $A < 0$ and $r > 1 + \epsilon$, $r A < (1+\epsilon)A$ is **unclipped**, causing late-chunk positive `policy_loss` spikes (`+0.47`) and pre-bound row gradient norms up to `1,386`.
4. **89.4% Duplicate Waste in `own_tool_samples` & Runaway Identical Refusals**:
   - Across Iterations `0..5`, `own_tool_samples` generated `934` branches: `835` (`89.4%`) were exact duplicates, and **`0` cases** were uniquely repaired by `own_tool_samples`.
   - Meanwhile, 4 episodes (`r0_c19207e4273d`, `r0_c83a69b4802b`, `r0_37d75bce0a1b`, `r0_566f34094a8a`) repeated the exact same refused call 12–15 times until `max_actions=16` expired because flat `-0.03`/step (`action_cost + tool_error`) makes looping cheaper than risking `-0.50` `false_resolved`.
5. **Mandatory Opening `inspect(breakers)` (`300/300` Episodes) & Rising Compute Cost**:
   - `100%` of `dev300` episodes open with `inspect(breakers)` (inherited from SFT), paying `9` nonlinear substation solves + `~2.8k` prompt tokens even on clear single-line/meter cases (`165/300` episodes have no breaker fault). `RewardWeights` charges `0.0` for solver work (`substation_solves`, `parameter_fits`, `wls_solves`), and `forks.min_gain = 0.1` filters out all efficiency-improving branches (`+0.01` to `+0.05`).

---

## 2. System Architecture & Dataflow

```mermaid
flowchart LR
    subgraph EnvLayer["Execution Layer (Unchanged, Truth-Free)"]
        Env["MinimalDiagnosisEnv\n(env.py + versions.py)"]
        Policy["MinimalModelPolicy\n(act / act_forced / act_candidates)"]
        Env <--> Policy
    end

    subgraph OfflineScore["WP1: Offline Scoring Layer (scoring.py)"]
        Pot["VersionStore Potential Phi(v_t)\n(Telescoping Step Returns G_t)"]
        Cost["Deterministic CostMeter Terms\n(WLS / Substation / Fit Counts)"]
        Loop["Repeated Refused Signature\nEscalation Penalty"]
    end

    subgraph Explore["WP3 & WP4: Rollout & Counterfactual Forks"]
        Beam["Without-Replacement Decoding\n(Token Beam / Gumbel-Top-K)"]
        CF["All-Branch Counterfactual Pairs\n(Positive Winner + Harmful Deterrence)"]
        Front["Online Greedy-Own\nFrontier Focus"]
    end

    subgraph Update["WP2 & WP3: Stabilized RL Update (update.py + rows.py)"]
        Dual["Dual-Clip PPO Surrogate\n(r <= c for A < 0)"]
        Pres["Group-Multiplicity\nPreservation KL"]
        Contrast["Ref-Anchored Delta-Q\nCalibrated Contrastive Loss"]
    end

    Env -->|"Finished Episode\n+ Version History"| OfflineScore
    OfflineScore -->|"Scalar R, G_t"| Explore
    Policy --> Beam --> CF
    Explore --> Update
```

---

## 3. Modular Work Packages for Coding Agents

### WP1 — Offline Potential-Based Step Shaping, Deterministic Solver Costs & Loop Escalation

**Goal**: Provide dense per-step credit in multi-fault trajectories, penalize repeated identical refused calls, and expose 100% deterministic numerical solver costs—strictly inside offline scoring after `env.done`.

**Target Files**:
- `psse_env/minimal/env.py` (lines 153–175)
- `psse_env/minimal/scoring.py` (lines 259–338)
- `psse_env/minimal/episode.py` (lines 60–82)
- `psse_env/minimal/rollout.py` & `psse_env/rl/rollout.py`

**Specifications**:
1. **Record post-step version index (`version_after`) and cumulative solver cost delta per step**:
   - In `MinimalDiagnosisEnv.step` (`psse_env/minimal/env.py`), snapshot `cost_before = self.kernel.cost.snapshot()` before `_dispatch` and record `"version_after": store.current` and `"cost_delta": {k: cost_after[k] - cost_before[k] for k in ("wls_solves", "substation_solves", "parameter_fits", "measurement_repairs")}` on `event` in `self._history` (internal history; verify `psse_env/minimal/observation.py` renders only the existing user-facing fields so prompt digests do NOT change!).
   - *Critical Check*: Verify `view.user_text(observation)` and `state_digest(observation)` remain **byte-identical** on existing episodes.
2. **Extend `RewardWeights` in `psse_env/minimal/scoring.py` (all new fields default to `0.0` for backward compatibility)**:
   ```python
   @dataclass(frozen=True)
   class RewardWeights:
       success: float = 1.0
       unclaimed_success: float = 0.5
       false_resolved: float = 0.5
       damage: float = 0.25
       damage_cap: float = 0.5
       action_cost: float = 0.01
       tool_error: float = 0.02
       tool_second: float = 0.0
       # --- WP1 additions (default 0.0 keeps v1 reward bit-exact) ---
       repeat_tool_error: float = 0.0
       repeat_tool_error_cap: float = 1.0
       wls_solve_cost: float = 0.0
       substation_solve_cost: float = 0.0
       parameter_fit_cost: float = 0.0
       measurement_repair_cost: float = 0.0
       partial_repair: float = 0.0
       step_potential_weight: float = 0.0
   ```
   *Why deterministic solver counts instead of `tool_second`*: Wall-clock `tool_second` fluctuates across heterogeneous Slurm nodes (`gr105`, `l40s`, `h100`), creating fake reward spread (`> 1e-9`) between identical trajectories. Integer counts in `CostMeter` (`wls_solves`, `substation_solves`, `parameter_fits`, `measurement_repairs`) are 100% deterministic across machines.
3. **Escalating Repeated-Refusal Penalty**:
   - In `score_episode` (`psse_env/minimal/scoring.py`), compute `repeated_tool_error_units`: group refused history events (`(event.get("result") or {}).get("status") != "ok"`) by canonical action signature `signature(event.get("action"))`. For each signature occurring $m \ge 2$ times, add $\sum_{k=2}^{m} (k - 1) = \frac{m(m-1)}{2}$ to `repeated_tool_error_units`.
   - In `episode_reward`, charge `repeat_error_cost = min(weights.repeat_tool_error * repeated_tool_error_units, weights.repeat_tool_error_cap)`. (At `repeat_tool_error = 0.05`, a single retry costs `-0.05`, while a 14-step loop costs `-1.0` capped, cleanly pricing out refusal loops.)
4. **Offline Potential-Based Step Shaping (Ng et al., 1999)**:
   - In `score_env(root, env)`, evaluate `physical_comparison(scenario, store.state(v))` once per unique `v` appearing in `{0} | {event["version_after"] for event in history}` (typically 2–6 unique versions; pure NumPy array checks, zero WLS solves).
   - Define state potential:
     $$\Phi(v) = \frac{\text{repaired}(v)}{\max(1, \text{true\_errors})} - \min\!\big(w_{\text{damage}} \cdot \text{damaged}(v),\; w_{\text{damage\_cap}}\big)$$
   - For each step $t \in \{0, \dots, T-1\}$ transitioning from $v_t$ to $v_{t+1}$, define shaped step reward:
     $$r_t = w_{\text{pot}} \big(\Phi(v_{t+1}) - \Phi(v_t)\big) - c_{\text{step}}(t) + \mathbb{I}[t = T - 1] \cdot R_{\text{terminal\_residual}}$$
     where $R_{\text{terminal\_residual}} = R_{\text{total}} - \sum_{k=0}^{T-1} \big[w_{\text{pot}}(\Phi(v_{k+1}) - \Phi(v_k)) - c_{\text{step}}(k)\big]$, guaranteeing **exact telescoping** $\sum_{t=0}^{T-1} r_t \equiv R_{\text{total}}$!
   - Persist `step_rewards: list[float]` and `step_returns_to_go: list[float]` ($G_t = \sum_{k=t}^{T-1} r_k$) in `episode["reward"]` and `StepRecord` / `Trajectory.reward`.

**Unit Tests (`tests/test_minimal_scoring_shaping.py`)**:
- Default `RewardWeights()` produces bit-identical `episode_reward` and `state_digest` to `minimal_scoring_v1`.
- Telescoping identity: `abs(sum(step_rewards) - reward["total"]) < 1e-12` across solved, damaged, `undo(2)`, and refused trajectories.
- On a `repair -> undo -> damage` trace (modeled after `r0_b148f259473a`), verify the repair step has $r_t > 0$ while the `undo` and `damage` steps have strongly negative $G_t$.
- Verify `MinimalDiagnosisEnv` still raises `ValueError` if handed unpartitioned audit fields (`test_zero_leakage`).

---

### WP2 — Updater Stabilization: Dual-Clip PPO, Group-Multiplicity Preservation & Bounded Supervision

**Goal**: Eliminate negative-advantage gradient explosions, restore full 8x KL retention weight on solved preservation groups, and stop unanchored supervised drift.

**Target Files**:
- `psse_env/rl/update.py` (lines 140–520, 1454–1666)
- `psse_env/rl/rows.py` (lines 727–766)

**Specifications**:
1. **Dual-Clip PPO Surrogate (`dual_clip_ratio: float | None = None`)**:
   - Add `dual_clip_ratio: float | None = None` to `UpdateSettings` (validate `dual_clip_ratio > 1.0 + clip_ratio` when `clip_ratio` is set; recommended value `3.0`).
   - In `_policy_term` (`psse_env/rl/update.py` lines 1648–1665):
     ```python
     surrogate = torch_module.minimum(ratio * advantage, clipped * advantage)
     if dual_clip_ratio is not None and advantage < 0.0:
         surrogate = torch_module.maximum(surrogate, float(dual_clip_ratio) * advantage)
     return -surrogate
     ```
     When $A < 0$ and $r > c$, `surrogate` becomes the constant $c A$, so its gradient with respect to `logprobs` is **identically zero**—preventing off-policy negative-advantage tokens in chunks 2–8 from exploding. Record `dual_clipped_tokens` in `OnPolicyCheck`.
2. **Exact Group-Multiplicity Preservation (`preservation_multiplicity: str = "sampled"`)**:
   - Add `preservation_multiplicity: str = "sampled"` (`"sampled" | "group"`) to `RowSettings` (`psse_env/rl/rows.py`).
   - In `build_rows` (`psse_env/rl/rows.py` lines 740–753), when `settings.preservation == "one"` and `settings.preservation_multiplicity == "group"`, set `row.multiplicity = len(paired)` on each preservation row built from `chosen = paired[:1]`. An 8-sample deterministic solved group (`control_meter`) now contributes its full `8x` KL retention weight in **one** forward/backward pass.
3. **Reference-Anchored & Confidence-Capped Supervised Rows**:
   - Add `kl_on_supervised: bool = False` and `supervised_max_logprob: float | None = None` to `UpdateSettings`.
   - In `psse_env/rl/update.py` (lines 1454–1466), when `row.supervised` is `True`:
     - If `settings.kl_on_supervised and settings.beta_kl > 0.0`, compute `reference = reference_logprobs(row).detach()` before the trainable forward pass and add the standard `kl_loss` (`settings.beta_kl * reduce(kl_term) * kl_scale`, incrementing `chunk_kl` and `chunk_row_multiplicity` consistently).
     - If `settings.supervised_max_logprob is not None` (e.g., `math.log(0.85) = -0.1625`), replace `logprobs.mean()` in `supervised_term` with `torch_module.minimum(logprobs.mean(), logprobs.new_tensor(float(settings.supervised_max_logprob)))` so already-confident actions receive zero further positive push.

**Unit Tests (`tests/test_rl_update_hardening.py`)**:
- Verify zero gradient of `_policy_term` when `advantage = -1.0`, `ratio = 4.0`, `clip_ratio = 0.2`, `dual_clip_ratio = 3.0`, and identical gradient to standard PPO at `ratio = 1.0`.
- Verify `preservation="one", preservation_multiplicity="group"` matches `preservation="all"` KL loss and gradient bit-for-bit on 8 identical trajectories while running 8x fewer forward passes.
- Verify checkpoint save/resume (`UpdateCheckpoint`) with `dual_clip_ratio`, `kl_on_supervised`, and `supervised_max_logprob` passes `batch_digest` and `plan_digest` checks.

---

### WP3 — Pure Token-Distribution Candidate Decoding & $\Delta Q$-Calibrated Contrastive Fork Credit

**Goal**: Replace wasteful, rule-tainted `own_tool_samples` (`CORRECTION_TOOLS` + 89.4% duplicates) with domain-agnostic without-replacement sequence decoding, and train on **both** winning repairs/shortcuts and destructive counterfactual branches using a single $\Delta Q$-calibrated reference-anchored objective.

**Target Files**:
- `psse_env/dagger/research_policy_factory.py` (lines 872–1055)
- `psse_env/minimal/policy.py` (lines 49–85)
- `psse_env/minimal/forks.py` (lines 92–528)
- `psse_env/rl/rows.py`, `psse_env/rl/update.py`, `research/minimal_env/rl_train.py` (lines 905–988)

**Specifications**:
1. **Domain-Agnostic Without-Replacement Sequence Decoding (`generate_candidates` / `act_candidates`)**:
   - Remove `CORRECTION_TOOLS` import and `if own_tool in CORRECTION_TOOLS` from `psse_env/minimal/forks.py` (deprecate `own_tool_samples`, keeping config parsing backward-compatible only if `0`, or raising a deprecation `ValueError` if used alongside `state_beam_size`).
   - In `_CanonicalResearchNativePolicy` (`psse_env/dagger/research_policy_factory.py`), add `generate_candidates(self, observation, *, k: int, forced_prefix: str | None = None) -> list[str]` using deterministic beam decoding (`num_beams=k, num_return_sequences=k, do_sample=False` in `model.generate`) over the exact prompt (`prefill_pad` and OOM handling identical to `generate_text`).
   - In `MinimalModelPolicy` (`psse_env/minimal/policy.py`), add `act_candidates(self, observation, *, k: int, tool: str | None = None) -> list[Any]`, validating each returned sequence via `_validated_generated_action` and deduplicating by `signature(action)` purely at the action-string level.
   - Add `state_beam_size: int = 0` and `tool_beam_size: int = 1` to `ForkSettings`:
     - `state_beam_size = 4`: At each state $s_t$, decode the policy's own top-4 complete calls **with no forced tool prefix** (`act_candidates(obs, k=4)`), naturally exploring runner-up objects/arguments wherever $\pi_\theta(\cdot \mid s_t)$ has posterior uncertainty—with **0% duplicate token sequences** and **zero tool/object rules**.
     - `tool_beam_size = 1`: Keep 1 forced greedy call (`act_forced`) per remaining tool in `offered_tools(obs)` so `0.0003`-probability tools (e.g., post-correction `inspect`) are always tested.
2. **Scalar-Reward-Only Selective Depth-2 Lookahead (`depth2_below_return`)**:
   - Add `depth2_below_return: float | None = None`, `depth2_max_state: int = 2`, and `depth2_top_branches: int = 2` to `ForkSettings`.
   - In `fork_case`, after depth-1 branches finish, check **only scalar returns**: if `depth2_below_return is not None` and `max([own_return, *(b["return"] for b in ran_branches)]) < depth2_below_return` (e.g. `0.60`), select up to `depth2_top_branches` executed, non-noop, non-`finish` depth-1 branches at `state <= depth2_max_state` (ranked by scalar `return`) and run 1 additional `act_forced` expansion at `state + 1`. Record any improved return back onto the parent state's candidate action at `state` (since only the action at `state` is trained on `observations[state]`).
3. **$\Delta Q$-Calibrated Reference-Anchored Contrastive Fork Objective (Unifying Accuracy & Efficiency Without Truth Splits)**:
   - Extract counterfactual action pairs `contrastive_fork_pairs(record, settings)` in `psse_env/minimal/forks.py`:
     - **Positive Pair (Improvement / Efficiency)**: At state $t$, if $Q(s_t, a_{\text{best}}) - V_{\text{ahead}}(s_t) > \text{min\_gain}$ (`executed` and not `noop`), emit $(a_+ = a_{\text{best}},\, a_- = a_{\text{own}},\, \Delta Q = Q(s_t, a_{\text{best}}) - V_{\text{ahead}}(s_t),\, w = \text{weight} \cdot \Delta Q)$ (provided $a_{\text{own}}$ is renderable; otherwise fall back to anchored single-action row).
     - **Negative Deterrence Pair (Preventing Post-Repair `undo` / Healthy-Line Damage)**: At state $t$, for executed branches $a_b$ whose return drops far below `own` ($Q(s_t, a_{\text{own}}) - Q(s_t, a_b) \ge \text{harm\_margin}$, e.g. `harm_margin = 0.25`, `max_harm_pairs_per_state = 1`, picking the worst executed deviation when $Q(s_t, a_{\text{own}}) > 0.5$), emit $(a_+ = a_{\text{own}},\, a_- = a_b,\, \Delta Q = Q(s_t, a_{\text{own}}) - Q(s_t, a_b),\, w = \text{harm\_weight} \cdot \Delta Q)$.
   - **Mathematical Loss (`fork_loss_mode = "calibrated_contrastive"` in `UpdateSettings`, temperature scale $\tau = \text{contrastive\_tau}$, default `0.20`)**:
     Let $\bar{\ell}_\theta(a) = \frac{1}{|a|}\sum_{j} \log \pi_\theta(a_j \mid s_t, a_{<j})$ and $\Delta_{\theta,\text{ref}}(a_+, a_-) = (\bar{\ell}_\theta(a_+) - \bar{\ell}_{\text{ref}}(a_+)) - (\bar{\ell}_\theta(a_-) - \bar{\ell}_{\text{ref}}(a_-))$. Optimize:
     $$\mathcal{L}_{\text{cf}}(s_t, a_+, a_-) = w \cdot \tau \cdot \operatorname{softplus}\!\left(\frac{\Delta Q}{\tau} - \Delta_{\theta,\text{ref}}(a_+, a_-)\right)$$
     **Why this eliminates rules and stabilizes both accuracy & efficiency**:
     - When $\Delta Q = +1.0$ (a full case repair, $\Delta Q / \tau = +5.0$ nats), $\operatorname{softplus}$ drives a full `+5.0` nat log-odds shift even when $\pi_\theta(a_+) = 0.0003$.
     - When $\Delta Q = +0.04$ (saving an unnecessary `inspect(breakers)`, $\Delta Q / \tau = +0.20$ nats), once $a_+$ gains `0.20` nats over $a_-$ relative to $\pi_{\text{ref}}$, the gradient smoothly vanishes—so small `finish(unresolved)` action-cost savings can **never** snowball into global abstention (`solved_but_not_declared`)!
     - On clean post-repair states (`control_meter`), negative deterrence pairs $(a_+ = \text{finish(resolved)}, a_- = \text{undo()})$ explicitly push down destructive post-repair `undo()` / healthy-line fits.
   - Store `negative_completion_ids: tuple[int, ...] | None = None` and `target_margin: float | None = None` on `TrainingRow` (with `row.supervised = True`, included in `batch_digest` and `observations` saved for states with either positive or deterrence pairs).

**Unit Tests (`tests/test_minimal_forks_contrastive.py`)**:
- Static AST/grep check asserting `CORRECTION_TOOLS` does not appear in `psse_env/minimal/forks.py`.
- Verify `act_candidates(obs, k=4)` returns distinct parsed calls without duplicate signatures.
- Verify `calibrated_contrastive` gradient wrt $\bar{\ell}_\theta(a_+)$ is negative and non-vanishing at $p(a_+) = 10^{-4}$, approaches `0` once $\Delta_{\theta,\text{ref}} \gg \Delta Q / \tau$, and cleanly suppresses a destructive `undo()` branch on a solved `control_meter` mock episode.
- Verify `update_integrity` passes with `ok == True` and `first_step_rows_without_record == 0`.

---

### WP4 — Per-Step Return-to-Go Group Advantages & Zero-Cost Online Frontier Focus

**Goal**: Stop punishing valid early repairs inside failed sampled trajectories, and dynamically adapt the training case draw to the current adapter's true failure frontier at zero extra GPU cost.

**Target Files**:
- `psse_env/rl/advantages.py`
- `psse_env/rl/rows.py` (lines 580–726)
- `research/minimal_env/rl_train.py` (lines 138–188, 396–453)

**Specifications**:
1. **Per-Step Return-to-Go Advantage (`step_credit_mode: str = "episode"`)**:
   - Add `step_credit_mode: str = "episode"` (`"episode" | "return_to_go"`) to `RowSettings`.
   - When `step_credit_mode == "return_to_go"` and `StepRecord` carries `return_to_go` ($G_{i,t}$ from WP1), compute step $t$'s advantage for trajectory $i$ in a group of $K$ trajectories as:
     $$A_{i,t} = G_{i,t} - \bar{R}_{\text{group}}$$
     (and at shared prefix states where multiple trajectories in the group share exact `(prompt_token_digest, completion_ids)`, `_merge_group_policy_rows` averages/sums their $A_{i,t}$ exactly as under `dapo`!).
     *Check group-centering property*: At $t = 0$, $G_{i,0} \equiv R_i$ (by WP1's exact telescoping!), so $\sum_{i=1}^{K} A_{i,0} = 0$ holds **identically** at the root state, while post-divergence steps credit actions solely by what followed them ($G_{i,t}$) rather than blaming earlier repairs!
2. **Zero-Cost Online Frontier Refresh (`FocusSettings.online_frontier: bool = False`)**:
   - Add `online_frontier: bool = False` to `FocusSettings` (`research/minimal_env/rl_train.py`).
   - In `focus_cases(config, scenarios, up_to_iteration=manifest.iteration)`: start from `focus.evaluation`'s initial `repaired: dict[str, bool]`, then scan completed earlier iterations `0 .. iteration - 1` in deterministic order and overwrite `repaired[case] = bool(record["own"]["solved"])` from `iteration_k/forks/cases/<case>.json` whenever present.
   - *Cost & Determinism*: **0 extra GPU seconds** (reuses the greedy `own` episode already executed by `fork_roots`), 100% deterministic on resume/preemption (depends only on finalized `0 .. iteration - 1` directories), automatically concentrates `failed_per_iteration` onto the shrinking set of still-unsolved training cases, and moves newly mastered cases into `solved_per_iteration` so they are actively protected against forgetting!

**Unit Tests (`tests/test_rl_step_credit_and_frontier.py`)**:
- Verify $\sum_i A_{i,0} == 0$ under `step_credit_mode="return_to_go"` and `_merge_group_policy_rows` exact cancellation on shared opening steps.
- Verify `focus_cases` with `online_frontier=True` deterministically shifts a case solved in `iteration_000/forks` from `failed` to `solved` in `iteration_001`, and matches across restarts.

---

### WP5 — Two-Phase RL Curriculum (`Stage C1` Accuracy Push $\rightarrow$ `Stage C2` Compute-Aware Efficiency Compression) & Pareto Evaluation

**Goal**: Push `dev300` accuracy past `222–228/247` (`strict >= 220`), then compress `mean_actions` from `5.22` to `< 3.80` and `substation_solves` by `> 50%` by letting RL unlearn the SFT `300/300` opening `inspect(breakers)` habit without losing solved cases.

**Target Files**:
- New cell directory: `research/hpc/minimal_rl_20261128/` (`rl_stage_c1_from_sft.json`, `rl_stage_c1_from_stageb.json`, `rl_stage_c2_efficiency.json`, `pareto_summary.py`, `README.md`)
- `research/minimal_env/evaluate.py` (add opening-action & solver-cost breakdown to `evaluation_payload` summary, backward-compatibly)

**Confirmed User Decision (2026-11-28)**: `Stage C1` submits **both** starting points in parallel:
1. `rl_stage_c1_from_sft.json`: Cold-starts from Supervised SFT (`pass_base`, `198/247`) for a clean, controlled ablation against Stage A and Stage B.
2. `rl_stage_c1_from_stageb.json`: Warm-starts from Stage B (`mrp-forks`) best evaluated checkpoint (`213/247` at step 41, or step 65 if higher upon completion; `kl_reference` anchored to Stage B's best checkpoint or SFT per config) to reach peak accuracy fastest and feed `Stage C2`.

**Curriculum & Hyperparameter Design**:

| Setting | `mrp-forks` (Stage B) | `Stage C1` (Parallel: from SFT & from Stage B) | `Stage C2` (Efficiency & Pareto) |
| --- | --- | --- | --- |
| Starting Adapter | SFT (`198/247`) | **Arm 1**: SFT (`198/247`)<br>**Arm 2**: Stage B best (`213+/247`) | Best checkpoint of `Stage C1` |
| `reward.action_cost` | `0.01` | `0.01` | **`0.02`** |
| `reward.substation_solve_cost` | `0.0` | `0.0` | **`0.003`** (`9` solves = `0.027`) |
| `reward.parameter_fit_cost` | `0.0` | `0.0` | **`0.005`** |
| `reward.wls_solve_cost` | `0.0` | `0.0` | **`0.002`** |
| `reward.repeat_tool_error` | `0.0` | **`0.05`** (cap `1.0`) | **`0.05`** (cap `1.0`) |
| `reward.step_potential_weight` | `0.0` | **`0.50`** | **`0.50`** |
| `forks.min_gain` | `0.10` | `0.08` | **`0.02`** (enabled safely by $\Delta Q$ calibration!) |
| `forks.state_beam_size` | `0` (`own_tool_samples=2`) | **`4`** (`own_tool_samples=0`) | **`4`** |
| `forks.depth2_below_return` | `null` | **`0.60`** (`top_branches=2`) | `null` (1-step forks suffice for shortcuts) |
| `forks.harm_margin` / `harm_weight` | off | **`0.25` / `0.5`** | **`0.25` / `0.5`** |
| `update.dual_clip_ratio` | `null` | **`3.0`** | **`3.0`** |
| `update.fork_loss_mode` | `"supervised"` | **`"calibrated_contrastive"`** ($\tau=0.2$) | **`"calibrated_contrastive"`** ($\tau=0.2$) |
| `rows.preservation_multiplicity` | `"sampled"` | **`"group"`** | **`"group"`** |
| `rows.step_credit_mode` | `"episode"` | **`"return_to_go"`** | **`"return_to_go"`** |
| `focus.online_frontier` | `false` | **`true`** (`20` failed / `12` solved) | **`true`** (`12` failed / `20` solved!) |

**Why `Stage C2` Discovers Adaptive Triage With Zero Rules**:
- Notice `focus` in `Stage C2` flips to `12 failed / 20 solved` and lowers `forks.min_gain` to `0.02` while charging `action_cost = 0.02` + `substation_solve_cost = 0.003`.
- At `state = 0` on a clear line/meter case, `own` runs `inspect(breakers) -> correct_parameters(L) -> finish(resolved)` (`3` actions, `9` substation solves, cost `0.093`), whereas the `act_forced` branch `correct_parameters(L)` at `state = 0` solves the case in `2` actions and `0` substation solves (cost `0.046`), earning **`\Delta Q = +0.047 > min_gain (0.02)`**!
- Conversely, at `state = 0` on a breaker or ambiguous compound fault, skipping `inspect(breakers)` either fails to repair (`\Delta Q \approx -1.0`) or triggers a harmful deterrence pair (`harm_margin = 0.25`), so `inspect(breakers)` is **retained** wherever initial WLS observables have genuine topological ambiguity!
- Meanwhile, solving an extra fault (`+1.0`) remains `> 20x` larger than saving an `inspect(breakers)` (`+0.047`), so accuracy strictly dominates efficiency in the scalar reward hierarchy.

---

## 4. Parallel Coding-Agent Execution Plan & Promotion Gates

### 4.1 Parallel Assignment Across Coding Agents
Because the interfaces are cleanly decoupled, up to **3 coding agents** can implement `WP1`, `WP2`, and `WP3a` concurrently in separate git worktrees branched from `claude/rl-project-restructure-6526b4`:

| Wave | Work Package | Assigned Scope | Touched Modules | Est. Complexity |
| --- | --- | --- | --- | --- |
| **Wave 1 (Parallel)** | **Agent A — `WP1`** | Offline potential shaping, deterministic solver costs, refusal escalation | `psse_env/minimal/{env,scoring,episode,rollout}.py`, `psse_env/rl/rollout.py` | ~180 LOC + tests |
| **Wave 1 (Parallel)** | **Agent B — `WP2`** | Dual-Clip PPO, group-multiplicity preservation, bounded/anchored supervision | `psse_env/rl/{update,rows}.py` | ~140 LOC + tests |
| **Wave 1 (Parallel)** | **Agent C — `WP3a`** | `generate_candidates` / `act_candidates` beam decoding & `CORRECTION_TOOLS` removal | `psse_env/dagger/research_policy_factory.py`, `psse_env/minimal/{policy,forks}.py` | ~160 LOC + tests |
| **Wave 2 (Sequential)** | **Agent D — `WP3b + WP4`** | $\Delta Q$-calibrated contrastive fork pairs, selective depth-2, step `return_to_go`, `online_frontier` | `psse_env/minimal/forks.py`, `psse_env/rl/{rows,update}.py`, `research/minimal_env/rl_train.py` | ~260 LOC + tests |
| **Wave 3 (Sequential)** | **Agent E — `WP5`** | `minimal_rl_20261128` configs, Pareto evaluator summary, end-to-end synthetic RL smoke | `research/hpc/minimal_rl_20261128/*`, `research/minimal_env/evaluate.py` | ~150 LOC + tests |

### 4.2 Required Local Verification Suite (Before Any HPC Deploy)
Every coding agent MUST run and pass all existing + new unit tests before merging its worktree:
```bash
pytest -q \
  tests/test_minimal_env.py \
  tests/test_minimal_forks.py \
  tests/test_minimal_rl_train.py \
  tests/test_rl_update.py \
  tests/test_rl_rows.py \
  tests/test_rl_integrity.py \
  tests/test_minimal_scoring_shaping.py \
  tests/test_rl_update_hardening.py \
  tests/test_minimal_forks_contrastive.py \
  tests/test_rl_step_credit_and_frontier.py \
  tests/test_zero_rule_invariants.py
```

`tests/test_zero_rule_invariants.py` MUST enforce automatically:
1. `psse_env/minimal/forks.py`, `psse_env/rl/*.py`, and `research/minimal_env/rl_train.py` contain zero references to `CORRECTION_TOOLS`, `chi_square`, `max_residual`, `flip_chi_square`, or `estimator_passes`.
2. `better_branches`, `contrastive_fork_pairs`, and `depth2` gating in `psse_env/minimal/forks.py` produce identical selections when `branch["solved"]` and `own["solved"]` are flipped in mock records while `return` is held fixed (proving **100% truth-boolean independence**).
3. `MinimalDiagnosisEnv.reset` and `step` emit identical `state_digest` hashes before and after WP1–WP5.

### 4.3 Quantitative Promotion & Stopping Gates (HPC `dev300`)
- **Hard Immediate Stop**: Any `update_integrity` failure (`ok == False`), `first_step_rows_without_record > 0`, `prompt_digest_mismatches > 0`, or non-finite gradient/loss.
- **Stage C1 (Accuracy Push) Target vs Stage B (`213/247`, `211` strict)**:
  - `solved >= 222 / 247` (`>= 89.9%`), `strict_solved >= 220 / 247` (`solved - strict <= 2`),
  - `solved_but_not_declared == 0`,
  - `control_meter` recovered to `>= 11 / 12` (eliminating post-repair `undo` regressions),
  - Repeated identical refused calls `<= 1` across all 300 episodes (`0` budget-exhausted refusal loops).
- **Stage C2 (Efficiency Compression) Target vs Stage C1 & SFT (`4.45` actions, `2,907` substation solves)**:
  - **Non-inferior accuracy**: net `solved` change vs Stage C1 within `>= -1` case (and `>= +22` over SFT `198`, $p < 0.005$),
  - **Action efficiency**: `mean_actions <= 3.80` on `dev300` (beating SFT's `4.45` by `>= 15%` and Rule Expert's `6.53` by `>= 42%`),
  - **Numerical compute efficiency**: `substation_solves <= 1,450` (`>= 50%` reduction vs SFT's `2,907` and `>= 57%` reduction vs Stage B's `3,393`), proving RL learned adaptive breaker inspection without any triage rule.
