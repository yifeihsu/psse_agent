# R1 paired continuation from Screened A +41

Frozen before training, 20 December 2026. This is a single-seed exploratory test. The primary endpoint is the paired difference in physical successes at +9 on all 306 E2 development cases. Also report +1, strict success, false claims, damaged cases, calls, handoffs, undo, fits and case-level wins and losses. An exact two-sided binomial test on discordant pairs is descriptive. This development set has been used previously.

## Inputs and controls

* Screened A, iteration 005, verified against the frozen A41 copy. The trainable adapter starts from these weights with fresh AdamW, one update on the first draw and eight on the second. Carry optimizer moments within each arm. Limit greedy evaluation to a single uninterrupted episode of at most 16 actions. Both evaluations use the full 306 cases with the existing tools.
* Begin with the existing historical demonstration-screened E2 training pool and its A41 scalar return index. Exclude all 64 IDs of the previous paired pilots before shuffling. Of 1,398 remaining roots, 64 are below 0.55 and 1,334 above or equal. Sample 16 of each per draw, without replacement over two rounds. Seed 20261220. The locked IDs in draws.json have empty intersection with R0-B and validation. Earlier SFT exposure remains possible.
* R1-A uses unmodified GRPO with the E2 baseline settings. R1-B imports its exact 32 groups of 8 first-rollout trajectories, checked by per-file SHA-256, sampling identity, ordering and base input digest. The second draw uses the same IDs and seed stream in both arms, each using its own +1 policy. Neither the GRPO ratio nor its within-case baseline sees forced alternatives.
* Only B uses extra simulations, so this tests the combined intervention and learning method, not a compute-matched comparison. Historical screening affects the population. No new physical success flag, fault metadata, demonstration target, severity annotation or validation label enters the auxiliary update.

## B intervention and update

Visit at most two decisions per greedy case, in time order, immediately after a correction or undo attempt or at a stop. At most three additional candidate calls per decision. Prioritize an explicit rollback to the visible parent if available, an alternative correction from a two-call beam, remaining correction families with policy-generated arguments and a resolved stop within that budget. Do not force a second spelling of the same rollback. Each executed intervention uses greedy continuation with the original budget. Reject truncated, refused, drifting or incomplete alternatives under the existing scalar audit. Save the model's original call as well.

The successful subset W is defined by scalar terminal return at least 0.55. Only states with both W and its complement F enter the loss. Let z be the sum of full canonical call token log probabilities at the shared prompt. With m = log 2, compute

$$
L_h=[m-\max_{a\in W} z(a)+\max_{b\in F} z(b)]_+^2 .
$$

The current model chooses the most probable high-return call and its strongest low-return rival. Break score ties by stored order. For an active pair the coefficients of the two log probabilities are -2 times the shortfall and +2 times the shortfall. Score all candidates without gradients, then backpropagate only through those two calls, preserving RNG and disabling dropout for the auxiliary forwards. The model is not rewarded for increasing a margin already met. The inherited eta field has no effect on this loss. Sequence-level ranking cannot by itself guarantee free greedy decoding.

Average within each root, then across eligible roots within each direction (original call below threshold or already above). Split the weight equally across represented directions. Chunk normalization uses the number of scheduled root chunks. With g the ordinary gradient before global clipping and u the auxiliary gradient, initialize the multiplier to 0.25 times their norm ratio on the first jointly nonzero chunk. At each step use the smaller of that initial multiplier and the current ratio times 0.25. Add nothing if either norm vanishes. Keep ordinary row limits, global clipping, and optimizer unchanged. The norm bound applies before global clipping and Adam. This is the squared-hinge treatment, without a separate projected teacher cross-entropy term.

## Execution and diagnostics

The pair uses one two-GPU allocation. Each optimizer process sees one distinct physical UUID. Shared sampling, B's interventions, and evaluation shard across both devices. A joint receipt precedes the updates. Preemptions reuse the existing atomic manifest, group receipts, and row or step checkpoints. A CPU accounting job checks terminal status and may retry up to three times for infrastructure failures and guarded hosts. Application failures stop. The source, jobs, audit, logs, locks, reports and outputs are independent of R0-B.

Once both full evaluations are sealed, replay training roots and B's selected decisions using each frozen checkpoint. A is evaluated on B's prompts for comparison. At +9, B's pre-update scores are not A's pre-update scores. Count direct adoption, successful final repairs with or without adoption, late gains and losses separately. The post-training probe data never feed the optimizer.

A development gain of at least three physical successes with no additional false claims or damage merits further study. Fewer than 30 eligible roots do not support a firm learning-rate conclusion. No automatic extension beyond +9 or modification of other jobs is part of this protocol.
