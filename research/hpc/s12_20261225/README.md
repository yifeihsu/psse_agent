# S1 and S2 on independent IEEE 14-bus cases

The starting policy is the frozen Screened A +41 adapter. Its archived greedy evaluation solves 211 of the 306 development cases, including 208 strict successes. All reported steps below count new optimizer updates from that adapter. Each trajectory permits up to 16 actions.

## Questions and comparisons

| Contrast | Root scenarios per round | Samples per root | Unique roots | Rounds | Last step |
|---|---:|---:|---:|---:|---:|
| S1 shared8 | 32 | 8 | 64 | 2 | +9 |
| S1 wide4 | 64 | 4 | 128 | 2 | +9 |
| S2 repeat8 | 32 | 8 | 64 | 8 | +57 |
| S2 fresh8 | 32 | 8 | 256 | 8 | +57 |

S1 estimates the effect of exchanging repeated attempts for additional scenarios at a fixed trajectory budget. Changing the group size also changes the GRPO advantage estimator. For example, subtracting the mean of a group including its own sample scales the conditional expected policy gradient by $(K-1)/K$ before clipping and other adjustments. Thus S1 alone cannot isolate a coverage effect. S2 fixes the group size, the number of attempts, and the number of optimizer steps. Its contrast is repeated exposure versus new cases.

Use the paired difference in physical success at +9 for S1 and +57 for S2 as the primary comparisons. Evaluate both arms at every scheduled round. Report strict success, false claims, damage, handoffs, tool counts, rollout reward, mixed-return groups, tokens, and allocated GPU time. Show gains and losses against each other and against A +41. The exact two-sided McNemar test conditions on the discordant cases. Interim looks are exploratory. One seed and a reused development panel cannot quantify between-run variance or establish independent generalization.

## How the samples are fixed

1. Generate 1,280 cases using the 14-class allocation in [design.py](design.py). Use independent per-block seeds and the original SCADA simulator. Try up to six reference repair orders to form the screened population. This is privileged sampling. Failure of that screen does not establish physical impossibility.
2. Compare IDs, physical signatures, measurements, and scan fingerprints against earlier train, dev, evaluation and pilot panels, the local smoke run, and all new examples. These checks exclude duplicate realizations, while repeated equipment and the common grid remain possible.
3. Score every eligible case once with greedy A +41 and the training reward. Treat a scalar return below 0.55 as low. A second wave adds 640 cases if either band lacks 32 complete same-family quartets. Retain old scores only on identical cases with the same scoring inputs. No reference action, truth flag, or fault label enters a policy update. The simulator and terminal reward retain their normal access to the case.
4. In each band, allocate 32 quartets across supported families, first giving one to each family with sufficient cases and then filling the largest deficits from the planned mix. Sort by return within each family and form adjacent quartets. Choose quartets systematically across the score range with a seeded offset. Alternate quartets between the two blocks and balance column totals within each block. Draw 16 low and 16 high cases in each block. See [rosters.py](rosters.py).
5. Column one defines the common first two rounds. Wide4 adds the corresponding blocks from column two. Its first rollout imports sample indices 0 through 3 from each common group, verified byte for byte. Recompute the four-sample advantages. From the second rollout each arm samples its own policy. For S2, repeat column one four times with fresh per-round seeds, or traverse all four columns. Each slot has the same family and starting band in both conditions.
6. Both S2 arms reuse the entire shared8 history through +9. They branch into isolated directories with copies of the optimizer state, a verified parent manifest and a common checkpoint. Their first distinct evaluation is +17. There are 16 unique training rounds, 4,096 trajectory slots, 3,968 freshly sampled trajectories after S1 sharing, and 16 complete dev306 evaluations. Counting each arm independently gives 512 attempts per S1 arm and 2,048 per S2 arm.

## Training and verification

Each condition uses the same pure scalar GRPO driver, no Fork, no auxiliary supervision, and the same reward including zero fit cost. Temperature is 1, learning rate is 0.000015, KL weight is 0.04 and normalization is DAPO. Both group sizes retain the KL contribution of every constant-return group. A fixed cap of 24 groups would cover different fractions of the two budgets. The first update starts a new optimizer with one step. The next rounds carry Adam state and take eight steps each. Save an interrupted update every 16 rows.

The experiment root on Torch is `/scratch/yx3882/s12_20261225`. The immutable generator and scorer use the existing simulator revision `6ab32c5` in read-only mode. The training checkout is pinned separately in `COMMIT` and `SHA256SUMS`. The data jobs are registered by [submit_data.sh](submit_data.sh). [prepare.py](prepare.py) validates the full return index and freezes a 256-case subset with a new index receipt. The driver checks and [ready.py](ready.py) must all pass before training can start. The four ordered ID lists are bound into each run configuration. The complete rosters and return distributions are in `audit/rosters.json`.

The initial score jobs retain their five original GPU types. Each new training allocation requests one A100, H100, H200, RTX 6000, B200 or L40S. Each update has one worker. On L40S, rollout and evaluation also have one worker. Other cards can run multiple isolated collection workers. A partial collection cannot close. The shared8 run releases wide4 after the first complete rollout. Its final accounting task releases both S2 branches only after the two parent evaluations have passed. Per-arm locks, signed batches, write-once submission receipts, and scheduler accounting protect restarts. A model or data integrity failure stops the corresponding stage. No scores are used to choose which training arms continue.

The L40S path keeps BF16, full prompts, checkpointing and the existing optimizer. [l40s.py](l40s.py) rejects inadequate VRAM, missing BF16, or CPU parameter offload. A verified memory refusal is intercepted before the simulator can score it as a policy error. Only a matching job, restart, arm and explicit GPU failure marker with exit 86 permits the accounting job to drop L40S for new allocations and resume the interrupted phase. Ordinary training and data errors stop for diagnosis. L40S availability and scheduling do not demonstrate numerical parity.

Use [status.py](status.py) for a single read-only snapshot, including job IDs, the queue, accounting attempts, progress, and accepted evaluations. [evidence.py](evidence.py) checks the full development manifest, each episode, optimizer lineage, and each bound rollout. Canonical reports live in `reports/<arm>/step_<step>.json`. The joint receipt in `reports/complete.json` requires both S1 and all six distinct S2 comparisons. It is separate from the scheduler exit status.

Local tests use scripted policies and a tiny model. Run the two test modules in this directory with the checkout and this directory on the Python path. The native scalar driver, isolation, paired training, R1, and gradient tests exercise the legacy behavior. The local tests do not measure accuracy.
