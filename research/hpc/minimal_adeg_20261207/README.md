# Paired Control continuations on IEEE 14

**Scope correction after the December 7 review.** The configurations below implement the
physical-label proposal. Do not use them to claim return-only training. D/E/G read audited
success when selecting groups. D and G also use it in their targets. The shared focus pool
uses reference repairability and the starting physical result, and the position rules distinguish
inspection and finish. Keeping audit fields out of the actor prompt does not remove these
training dependencies. A scalar-only comparison needs separate selection, sampling and
invariance checks. The column-visibility regression test covers only observation bookkeeping.

These are opt-in inputs to the existing research.minimal_env.rl_train driver. They do not submit jobs. The shipped paths describe the C1 data and adapters on their original host. No changes to B's run directory, legacy entry points or model files are needed. Use this checkout for imports. In particular, if sourcing C1's environment, reset the working directory and PYTHONPATH to this checkout afterwards. Use the same model dependencies, 32,768 input-token limit and 256 generation-token limit as C1.

## What changes between arms

All arms start with the adapter at control_noforks/iteration_014, restart AdamW, and keep that adapter as the KL reference. The 218/247 figure identifies the common development baseline. The completed B continuation at 17 additional steps is historical context. It used a different auxiliary loss. None of those 222/247 results belong to the four new arms.

| Arm | Extra loss beyond the unchanged sampled-token objective | Interpretation |
| --- | --- | --- |
| A | None | Matched continuation of GRPO |
| D | One hard repair label | First repairable state after an informative inspection |
| E | Same state rule, soft distribution over complete calls | Increment over D estimates the effect of changing the target |
| G | All of E plus a separate one-sided protection term | Increment over E estimates the effect of protecting successful cases |

Each iteration draws 16 cases the starting policy repaired and 16 it missed. Each has eight temperature-one samples. The current greedy trajectory determines eligibility, independently of that original stratum. The action budget is 16. The greedy continuation and the model producing frozen scores are those at the start of this iteration. Case truth is used only by offline selection and scoring. Development evaluation uses ordinary unconstrained greedy decoding. Its legacy mean reward uses default evaluation weights, so it omits the training penalty for repeated identical refusals. Use the physical, declaration and damage metrics for the main comparisons.

### Correction

For a current greedy failure, choose the earliest eligible opportunity after the first successful inspection that supplied new evidence. Keep the original call and comparable alternatives including both finish choices when available. The original call can itself have been refused if its suffix ran naturally. Discard duplicate calls, noncanonical forced prefixes, unexecuted alternatives, no-op inspections, artificial handoffs, truncated and unverifiable branches. Missing evidence that could change the selected state invalidates that root's auxiliary label. The reports distinguish exclusions from failures.

D chooses the highest return among physically successful candidates, using stored order within 1e-9. E and G normalize z_old + return / 0.5 over the whole group, where z is the sum of canonical full-call token log probabilities at the unforced prompt. Both losses are conditional cross entropy with the same denominator. No candidate enters GRPO importance ratios. The old return floor, backward selection, supervised probability cap and deterrence loss are inactive.

### Protection

For a current greedy success, keep the original action (also when it is finish) and comparable nonterminal alternatives. A harmful label means the recorded alternate continuation failed physical repair. It does not establish immediate damage or imply that an alternative is always bad. Among states with both endpoint labels, choose the largest harmful conditional mass u, earliest on ties. Set v = sigmoid(logit(u) − log(2)), halving the odds. With student mass w, use Bernoulli KL(v || w) only when w > v. The derivative with respect to harmful vs successful log odds is max(0,w−v). The two sets receive opposite signs in proportion to their respective within-set probabilities. This does not constrain unseen actions, new histories or the greedy endpoint.

For I or P the per-chunk multiplier is the number of planned chunks divided by the count of that type of selected root over the entire iteration, with zero contribution if none. Base DAPO and reference denominators stay separate. Frozen-target coefficients are applied to one recomputed complete call at a time, after accumulating the bounded base gradients and before global clipping and one AdamW update. Auxiliary sampling does not advance the base dropout stream. Group reports include actual losses, probabilities, gradient norms, cosines, forward differences and active protection counts recoverable from individual groups.

## Reproduce locally

Run from the new checkout. The commands in this section need no server and submit nothing. The tests use small random or scripted policies. The end-to-end driver test runs the real numerical environment and can take several minutes.

~~~sh
python -m pytest -q psse_env/rl/test_counterfactual.py psse_env/rl/test_update_auxiliary.py research/minimal_env/test_counterfactual_groups.py research/minimal_env/test_paired_training.py research/minimal_env/test_compare_adeg.py
python -m research.minimal_env.smoke_adeg_lora --device cpu
python -m research.minimal_env.smoke_adeg_lora --device cuda
~~~

The optional CUDA smoke uses a small randomly initialized Llama with BF16, two PEFT adapters and gradient checkpointing. It checks that the reference and base weights stay frozen. It provides no evidence about real repair rates, 12B memory or execution time.

To reproduce the published first-batch checks, set MAIN to the parent checkout with the Experiment 0 local archives. The default mode joins archived scores by observed prompt identity and canonical action. It uses digest lookup keys, not a fresh model pass. Supply --processor with the original local processor, or --tokenizer-files with local template/tokenizer assets to additionally check rendered IDs. See ../../minimal_env/fixtures/control0_archive_check.json for a checked example and hashes.

~~~sh
python -m research.minimal_env.check_counterfactual_archive \
  --fork-store "$MAIN/tmp/experiment0_20261206/raw/c2_from_control/iteration_000/forks" \
  --scores "$MAIN/output/pdf/experiment0_20261206/scores/control0.jsonl"
~~~

For this fixed archive only, expect 12 correction groups from 36 opportunities and 9 protection groups from 27 positions. Two selected original correction calls were refused, and one protected original was finish. All three repair arms agree on the input rows. E's offline target ranks a successful call first in 8 of 12, versus 1 before. Mean u and v on the nine selected positions are 0.13244 and 0.07404. These are teacher targets. A new draw or a changed policy need not match these counts.

## Plan and run order

The JSON files were generated with the following command. A different host can provide --template with an equivalent C2 config pointing to its local assets. Use a separate config folder per seed. The builder only writes JSON. It refuses to overwrite different configs.

~~~sh
python -m research.minimal_env.adeg_configs --runs /scratch/yx3882/minimal_adeg_20261207/out \
  --seed 20261202 --directory research/hpc/minimal_adeg_20261207
~~~

The following is the execution order **when training is authorized and the model, suites, and reference files are present**. No scheduler command is required by this code. Set CELL to research/hpc/minimal_adeg_20261207. Run the driver's --check and --status first. The configs use the existing baseline_from adoption checks.

1. Complete E's first iteration first. It produces a fresh common batch with full observations. The archived B payloads are sparse and used for the offline check only. The first E update calibrates lambda_I to 20% of the pre-global-clip base gradient norm using the soft loss.
2. Complete A, D and G through the same first iteration. They verify E's sealed batch and copy the same sampled groups. D/G also import the original fork files, frozen correction scores and verified E coefficient. G scores protection candidates and calibrates lambda_P to 10% of the first base norm. D uses the same lambda_I even though its actual norm ratio can differ. Calibration fails on unavailable, zero or nonfinite required gradients. Investigate data, support and precision before starting a new controlled run. Explicit standalone weights are supported for ablations.
3. Use the frozen-position probe below before extending. For later iterations every arm collects **its own** samples and forks. Keep the seed, draw plan and base optimizer settings matched. Advance each arm two more iterations for the short comparison. The driver's --iterations argument counts additional iterations. Check the manifest before restarting. A fresh optimizer takes one full step, subsequent iterations deal each drawn root once over up to eight blocks. Whole empty blocks skip AdamW. If the first block lacks base rows, the first block with base rows runs first for the sampler check, retaining the block membership. Inspect root_chunks and observed steps rather than inferring them solely from directory names.
4. Compare at 1, 9 and 17 actual additional steps. Reserve extensions to 41 and 65 steps for promising arms and their controls. Use fresh paired seeds (e.g. 20261207 and 20261212) and independently held-out scenarios for confirmation. Report generation, replay, scoring, backward, and evaluation time, device and peak memory separately. Charge shared work explicitly in stand-alone cost comparisons.

~~~sh
python -m research.minimal_env.rl_train --config "$CELL/E.json" --check
python -m research.minimal_env.rl_train --config "$CELL/E.json" --status
# Once per arm in the order above, replacing ARM with E, A, D or G
python -m research.minimal_env.rl_train --config "$CELL/$ARM.json" --iterations 1
~~~

The existing --phase rollout --shard i/n and evaluation shards are supported. Close each sharded phase once without --shard. Use a single update writer. Keep the C1 source and outputs intact. A config without counterfactual continues to use the old driver path. Do not point a historical job wrapper at a new arm by editing the old run in place.

## Inspect and compare

Use the same G training positions for every student. With RUNS equal to the parent of seed_20261202, repeat the probe for the four values of ARM. It verifies the candidate tensors and produces both normalized scores and the actual unrestricted greedy action on each old prompt. An outside action gets an unknown old endpoint. The stored suffix label is conditional on the old continuation. Never report it as the new greedy episode's outcome.

~~~sh
python -m research.minimal_env.probe_adeg --g-config "$CELL/G.json" --iteration 0 \
  --adapter "$RUNS/seed_20261202/$ARM/iteration_000/adapter" --output "probe_$ARM.json"
python -m research.minimal_env.compare_adeg --runs "$RUNS" --seed 20261202 --iteration 2 \
  --reference "$REFERENCE" --output paired_step17.json
~~~

Set REFERENCE to the dev300 reference mapping in the config. Repeat --seed to pool paired seeds. Supply --clusters with an independently justified scenario-to-cluster mapping for a paired bootstrap. Use --independent-cases only when justified. Report actual step counts and the uncertainty assumptions. The primary contrast is G versus E retention on starting successes at step 17. Also check gains among starting failures, new E repairs retained by G, G versus A net physical repairs, strict results, false declarations, coverage, damage, undo and solve costs. A higher retention rate with fewer gains is a tradeoff. D versus A combines position and supervision changes and cannot isolate position alone.

### Restart records

Each run binds its config and each iteration seals model, case, trajectory and branch fingerprints. frozen_scores.json is incrementally saved before optimization. frozen_targets.json records positions, actions, support, scores, targets and tensor digests. calibration.json holds first-step norms and weights. update_report.json contains the independent base and auxiliary accounting, optimizer history and integrity checks. Keep these files with the manifest. A resumed student may only read a matching frozen score. A candidate pass interrupted mid-group restarts from the last saved base gradients, with optimizer state and RNG restored. Do not mix files between arms or silently regenerate old targets from a later adapter.

## Local verification on 2026-12-07

The following two disjoint checks passed on Windows with Python 3.13. The first ran 256 tests and 20 subtests. The second ran six tests, including two full iterations of all four driver arms with the real IEEE 14 numerical environment, scripted policies and a tiny CPU language model. Those small fixtures use their own short schedule (one step then two), evaluation cases and deliberately simplified sampling. They also exercise a crash after saving weights but before advancing the manifest, a second interruption at an auxiliary boundary, a frozen probe and the paired evaluator.

~~~sh
python -m pytest -q psse_env/rl research/minimal_env/test_compare_adeg.py research/minimal_env/test_counterfactual_groups.py tests/test_rl_update_hardening.py tests/test_streamlined_v2_forks_and_driver.py
python -m pytest -q research/minimal_env/test_paired_training.py
~~~

An earlier broader regression run had 470 passes, one skip (missing ignored local classifier suite) and one Windows access denial during atomic replacement of a partial baseline. The final targeted runs above include both affected tests after providing the existing local development suite and adding bounded retries for Windows sharing errors. Permanent failures propagate and preserve the previous checkpoint. The entire earlier selection was not repeated.

The RTX 4080 BF16 smoke used PyTorch 2.6.0+cu126, Transformers 4.49.0 and PEFT 0.15.1. All four arms updated only the trainable adapter. E and G reached the requested initial correction gradient ratio of 0.20, G reached 0.10 for protection, and D used the same coefficient as E with a different resulting norm. Do not reuse the synthetic coefficients.

The archived check matched 63 prompt digests and 326 canonical candidate token sequences using compatible locally cached Gemma 4 tokenizer/template assets from the 26B package. The 12B scores were read from the archive. Neither model's weights were loaded for that check. Actual 12B generation, peak training memory, throughput, preemption on the cluster and any changes in held-out physical accuracy remain unverified. No remote jobs were submitted.
