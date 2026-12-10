# Screened A, seed 20261202

This independent pure GRPO arm estimates the added value of screened G-R on
the same six ordered case lists. The historical labels determine the sampling
pool. No fork, teacher, deterrence, auxiliary calibration or shared first
batch is used. Control 218 is the start and fixed KL reference. Base clipping,
the optimizer, GRPO grouping, sampling and evaluation settings match screened
G-R. Step counts are relative to Control. Compare physical repair at +17,
then report +1, +9, +25, +33 and +41 as well, with strict audit, retention,
new repairs and costs. This follow-up was designed after observing G-R +17.

Use a separate Git checkout at `/scratch/yx3882/minimal_gr_b_20261208/source_A`.
Never update the sibling live checkout to launch A. Shared input files are
read-only. Training writes to `out/seed_20261202/A`. Scheduler logs, device
records, the writer lock and launch receipts live in `audit/screened_A`.

From the A checkout on Torch, after creating the separate audit directory:

~~~sh
source research/hpc/minimal_gr_b_20261208/screened_a_env.sh
sbatch --parsable "$CELL/check_screened_a.sbatch" | tee "$A_AUDIT/check.id"
# Once this job succeeds, inspect the ordered draws and driver_check.json.
bash "$CELL/submit_screened_a.sh"
~~~

The preflight compares the derived JSON with the pinned G-R config, checks
the core Git diff, calls the original driver with `--check`, then matches all
192 ordered positions to both their recorded hashes and historical B lists.
The launch script requires a successful receipt. Each of six possible links
reserves two GPUs and 24 CPUs for up to 12 hours. Later links require all earlier
ones to have failed and resume only resource interruptions. A successful
link completes all six rounds. Cancellation of the unused dependency tails
is expected. Review partial submissions before attempting recovery.

Every training allocation rechecks the driver on the first device. The
coordinator uses the smaller device's total MiB and the non-beam divisor
38,000 for rollout and evaluation. It retains the one-worker floor below
90,000 MiB and the cap of four workers per GPU. Single writers, including
baseline, update and unsharded closure, use the first GPU and 16 threads.
The GPU ID and visible count are checked in the driver process. Prefix caches
are off. Each completed round must contain exactly 300 distinct development
IDs, the expected optimizer step and zero auxiliary weights and groups.

Matching draws and seeds do not certify identical sampled trajectories.
Compare the first batch by root and sample index, including action, token,
probability and reward records, before claiming exact sample matching. Keep
the original full-pool A comparison separate. The older paired comparison
utility assumes matching configuration metadata and shared first samples.
