# Return-only continuation from Control 218

Use **A.json** and **G-R.json** in this directory for the new comparison. The earlier physical-label A/D/E/G files remain available for reproduction. In particular, old A reads E's first batch and uses a privileged focus pool. Do not mix the two protocols. No job is submitted by any config builder or test here.

The [preregistered protocol](fork_policy.tex) fixes the common configuration field `eta=0.25` before training. Only G-R uses the teacher. A carries the same value for the paired configuration fingerprint. The primary endpoint stays at +17 optimizer steps. The [offline audit](preregistration_audit.json) records the temperature comparison and the historical pool overlap. Neither is a training input. Compile the report with `latexmk -xelatex fork_policy.tex`.

## Information contract

The claim covers this continuation from a fixed, historically supervised checkpoint. Its pretraining history and the simulator's benchmark construction are outside that claim. The simulator uses hidden physical references to score completed episodes. Only a finite total enters the learning path. Evaluation has separate access to the audit. The actor sees the same execution-only numerical evidence and action history as before.

- Build an index over **every case in the supplied training suite**. Do not pass a roster prefiltered by true repairability. The index builder runs the initial greedy policy with training reward settings, including repeated refusals. It does not import old evaluation summaries. A separate scoring-side fingerprint detects changes to the immutable source suite and scoring code. No hidden per-case attributes from it enter draws or gradients.
- Both arms draw 16 roots below 0.55 and 16 at or above 0.55 using two seeded permutations of stable execution IDs. This deliberately changes historical B's population. An index missing even one ID is rejected. No class quotas, truth-built demonstrations or reference-based difficulty labels are used. Check disjoint train/test origins in addition to the implemented ID overlap check.
- GRPO uses eight temperature-one rollouts, centered full returns, shared-prefix merging, DAPO normalization, reference KL to the initial adapter and existing clipping. Scalar trajectory files have empty evaluation, lifecycle and identity metadata and only the terminal total in reward. The step records retain observable inputs and sampling provenance. Changing the hidden reference may legitimately change the total. The invariance test holds that total fixed.
- A does no forks. It publishes the first raw sample batch. G-R checks its identity, copies the samples and runs its own greedy branches with the original adapter. It does not read A's updated adapter. Later iterations use each arm's own policy and the same case plan.
- G-R collects all replayable positions. Candidate proposal still uses the available tool interface, complete calls (including both possible finish declarations), and a width-two state beam. The selection and loss have no tool-name tests. Use the same prompt, prefix and budget, deduplicate complete calls, and exclude unverifiable or artificially terminated alternatives. Retain the real original call even after a refusal when the recorded continuation was natural and the call renders. Raw training fork records have an explicit field allowlist. Unknown fields, drift, missing provenance and stale cache identities are checked.
- Let R0 be the original total. Include each nonconstant comparable state in **improve** when R0 < 0.55 and some alternative reaches 0.55, or **preserve** when R0 >= 0.55. Flat groups and low-only groups get no auxiliary loss. Retain all comparable calls in a selected group. A difference of 0.01 is eligible. High return is an operational category, not an exact physical label.
- Both channels use conditional CE against softmax(z_old + R/0.25), where z sums the entire canonical call's log probabilities, including any forced tool prefix, on the unforced prompt. The auxiliary gradient coefficients are student minus teacher conditional probabilities. The largest component is reconstructed by the zero-sum identity. No small nonzero coefficient is clipped. The existing optimizer gradient norm limits still apply. Two passes avoid holding a full state of forward graphs. Auxiliary data stay outside GRPO and reference denominators.
- Average states inside a root and then roots inside each channel. Scale each disjoint block by the planned number of blocks so a single rare label in a block does not dominate. Calibrate auxiliary coefficients on G-R's first complete update at 0.20 and 0.10 of the pre-global-clip base gradient norm and freeze them. Explicit fixed lambda_I and lambda_P are supported for controlled checks. Do not copy synthetic smoke coefficients. A channel without a usable first calibration signal needs investigation before continuing.
- The repeat penalty and original action charge are unchanged. Parameter-fit cost remains zero. The legacy evaluation mean reward uses its own defaults. Do not reuse it as the training score. Main comparisons use greedy endpoints.

## Local verification without a server

Run commands from this checkout with its research dependencies. Offline tests can set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. The numerical driver test uses real local IEEE 14 tooling, scripted actions and a tiny student. It can take several minutes. The LoRA smoke builds a random tiny transformer in memory. Neither measures 12B policy quality.

~~~sh
python -m pytest -q tests/test_zero_rule_invariants.py psse_env/rl/test_scalar_counterfactual.py research/minimal_env/test_scalar_driver.py research/minimal_env/test_scalar_isolation.py research/minimal_env/test_scalar_groups.py research/minimal_env/test_compare_gr.py research/minimal_env/test_probe_gr.py
python -m research.minimal_env.smoke_adeg_lora --scalar --device cpu
python -m research.minimal_env.smoke_adeg_lora --scalar --device cuda
~~~

The first invariance test rebuilds both arms with flipped, opposite and absent hidden labels at a fixed score boundary. It compares the index, sampled records, replay cache, target distributions, gradient statistics and trained tiny-model parameters. Separate tests cover the analytical gradient, grouped reduction, interrupted calibration and optimizer recovery, invalid foreign fields, tool renaming, inactive branches, stale input hashes and incomplete score indices.

The two archive audits are **offline diagnostics only**. They intentionally use old proposals and are never inputs to the driver. Set MAIN to the original project root containing the local copies of those historical files. Supply the original processor via --processor or compatible local tokenizer assets via --tokenizer-files.

~~~sh
python -m research.minimal_env.audit_gr_screening --main "$MAIN" --output screening.json
python -m research.minimal_env.check_scalar_archive --raw "$MAIN/tmp/experiment0_20261206/raw" --scores "$MAIN/output/pdf/experiment0_20261206/scores" --tokenizer-files "$TOKENIZER"
~~~

The checked summaries live in ../../minimal_env/fixtures/gr_screening.json and scalar_archive_check.json. The archive checker preserves the original 0.50 replay and its hashes. Seven historical batches give coverage only. Four of them have frozen scores. The scalar gate selects 177 improvement and 294 preservation positions on those recorded proposals. At 0.25 the highest-ranked complete candidate reaches the threshold at 119/177 improvement positions, up from 71/177 at 0.50. Preservation stays at 294/294. These are teacher rankings on archived candidates. New draws, full-state collection and unrestricted student decoding need separate measurement.

## Future execution order

These commands are for a host with the full suite, model and dependencies, when separately authorized. No cluster deployment or submission script is needed for local validation. Use the new checkout as the working directory and first entry on PYTHONPATH. The supplied configurations refer to the historical model and data by absolute path. Rebuild them with --template pointing at a C2-style file with appropriate inputs on a different host. Preserve the original sources and use new run folders. Use the same C1 environment variables for both arms, including RESEARCH_MAX_NEW_TOKENS=256, RESEARCH_MAX_INPUT_TOKENS=32768, PSSE_LOCAL_DIAGNOSTIC_BUILD=1 and PSSE_EXPERT_VARIANT=baseline_compare.

~~~sh
CELL=research/hpc/minimal_gr_20261207
RUNS=/scratch/yx3882/minimal_gr_20261207/out
python -m research.minimal_env.gr_configs --runs "$RUNS" --directory "$CELL" --seed 20261202
python -m research.minimal_env.initial_returns --config "$CELL/A.json"
python -m research.minimal_env.rl_train --config "$CELL/A.json" --check
python -m research.minimal_env.rl_train --config "$CELL/G-R.json" --check
~~~

The common greedy indexing pass is additional compute. Optional --shard i/n workers write disjoint per-case records. The unsharded invocation completes missing cases and publishes the full index and separate source seal. Both arms can read that index. When reward settings, model, input files or token limits change, use a fresh index and fresh run paths. Estimate time from an initial shard. Include the index in end-to-end cost reporting.

Check --status before any restart. --iterations counts additional iterations. Complete A's first rollout before G-R. The same driver supports sharded rollout/evaluation and one unsharded update writer. Each sharded phase needs an unsharded closing invocation. Do not import later trajectories from another arm.

~~~sh
python -m research.minimal_env.rl_train --config "$CELL/A.json" --iterations 1
python -m research.minimal_env.rl_train --config "$CELL/G-R.json" --iterations 1
~~~

Use the frozen probe twice on G-R's first positions, setting ARM to A and G-R. Its unrestricted greedy calls receive an archived return only if present in the recorded set. The suffix in that comparison is still the old policy. Review missing/outside rates, both group means, drift and gradient diagnostics before interpreting the scores.

~~~sh
python -m research.minimal_env.probe_gr --gr-config "$CELL/G-R.json" --iteration 0 --adapter "$RUNS/seed_20261202/$ARM/iteration_000/adapter" --output "probe_$ARM.json"
~~~

To reach the short endpoint after one complete iteration, run two more iterations per arm. Compare paired greedy evaluations at steps 1, 9 and 17. The final command below is for the prespecified 17-step endpoint. REFERENCE denotes the development reference mapping named in the config. Repeat --seed for additional paired seeds and supply --clusters with an independently justified case-to-cluster map for bootstrap intervals.

~~~sh
python -m research.minimal_env.rl_train --config "$CELL/$ARM.json" --iterations 2
python -m research.minimal_env.compare_gr --runs "$RUNS" --reference "$REFERENCE" --seed 20261202 --iteration 2 --output paired17.json
~~~

Empty rounds can be skipped. Verify real optimizer counts. The primary difference is G-R minus A physical repair rate in the reference-covered subset. Report gains and losses against the starting successes separately, strict audit, false claims and coverage, damage, tool calls, solver costs and the full suite. Count shared work separately from per-arm costs and compare at equal GPU time as well. A later step-25 comparison with historical B is descriptive. These two arms identify only the joint effect of the added supervision under the common sampling scheme.

## Local results on December 7, 2026

Across the relevant RL, fork, invariance, comparison, probe and driver checks, 329 distinct test IDs passed (deduplicated across overlapping runs). This includes the original physical-label driver regression and two iterations of each new arm. The controlled label substitution test also compares the actual gradients presented to AdamW. It replaces the scorer boundary so the scalar can be held fixed. The real numerical environment is exercised separately. The local RTX 4080 BF16 test used random tiny weights, kept the reference frozen and reached first-step norm ratios of 0.20 and 0.10 with zero two-pass score difference.

On the same seven historical proposal batches, the scalar screen retained 237 of 240 physical rescue states and at least one rescue for 80 of 81 recoverable case-rounds. All 161 physically repaired alternatives below the cutoff were handed off. There is no measured student performance advantage for privileged screening. The old archives were collected under different sampling and cannot establish the effect on fresh training.

The four-batch rendering check used cached compatible Gemma 4 tokenizer and chat-template files. It verified 2697 full calls against archived 12B token sequences and scoring-time prompt hashes. It did not load the original model.

The shared starting index is complete. Its 2,550 totals split into 771 low and 1,779 high at 0.55. The teacher temperature is absent from the index identity because it affects only the auxiliary target after sampling. Reuse the sealed index for both checks. The earlier index closure reports the previous configuration, so retain that record separately. No A or G-R training outcome was available at registration.

## Restart evidence

Keep the run manifest, paired configuration, scalar index pin, per-round context and file receipts together. After interruption, a file without a receipt is preserved beside its original path with an .unsealed- suffix. The driver collects it again or reimports verified A samples. A receipt with altered content stops the run. Frozen score and target checksums, calibration, root schedule, token tensors, optimizer moments and RNG state are checked across resume. A partially updated student must never regenerate missing old-policy scores. Detailed independent evaluation lives under baseline/ and each iteration's evaluation folder and never supplies supervision.
