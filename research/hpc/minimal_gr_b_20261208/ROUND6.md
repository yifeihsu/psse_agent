# Two-GPU continuation of the screened G-R run

Continue the same manifest from iteration 3 through 6. The target is absolute.
The three additional checkpoints must have 25, 33 and 41 actual optimizer
steps and the same 300 development IDs. Keep the +17 adapter, carried AdamW
state, fixed reference, calibration and original seed schedule. The scripts
only write launch evidence and the normal next phases of the same run.

## Handoff

Run `bash "$CELL/submit_round6_2gpu.sh" --stage` to create a held first job and
five conditional successors. Use the deployed cell path. Before releasing it,
retire only the previous one-GPU chain, pending successors first. Confirm the
old writer has left the queue, and check the saved groups and receipts. Use
`bash "$CELL/submit_round6_2gpu.sh" --release` to recheck state and release.
Without an older chain, the no-argument command stages and releases together.
An existing jobs.tsv blocks duplicate submission. Review partial submissions
manually. Never start the legacy launcher against this run in parallel.

The original environment script remains pinned to the earlier commit.
The new environment retains the same model, numerical settings and serial
update path. The state check verifies Git ancestry, a clean tracked tree,
unchanged core code, original data hashes and training continuity. It runs
before launch and after every phase. The scheduler reserves both GPUs for
the lifetime of a job, including the single-GPU update. A resource interruption
may resume from the last complete group or update checkpoint. Code and
integrity failures require investigation. A successful link makes the remaining
conditional links unnecessary.

## Isolation and verification

The coordinator hides GPUs before starting Python. Separate probes map
each Slurm token to a physical UUID. Only if the mask is absent or empty
can an inventory of exactly two devices supply the tokens. Each driver process
checks its own visible count and UUID before entering the unchanged module.
Both prefix-cache switches are zero. The same gradient and optimizer code
and single CUDA RNG stream are retained. Different hardware, worker schedules
and kernels can still change generated samples or floating-point bits.

The smaller device determines 1–4 workers per GPU. Below 90,000 MiB use
one. Otherwise divide by 45,000 for rollout with forks or 38,000 for evaluation
and round down. Set GR_MAX_WORKERS_PER_GPU before submission to lower the
default cap of four. The allocation has 24 CPUs. Each shard uses the integer
share of those threads. Single writers use device zero of the assigned pair
and 16 threads. Every shard must succeed before closure. On a changed device
type the driver repartitions by ID and reuses valid receipts.

See audit/launch_round6 for jobs.tsv, scripts.sha256, the per-job stdout,
and a distinct directory for each allocation attempt. Compare the gpu_process
PID and UUID in each shard log with the process rows in gpu.jsonl. The latter
also records memory use and utilization for the assigned pair. The main job
log records unsharded calls. Empty or incomplete telemetry is not proof of
device placement.

Run the local Linux simulations from the repository root.

~~~sh
python3 -m unittest research.hpc.minimal_gr_b_20261208.test_dual_gpu research.hpc.minimal_gr_b_20261208.test_round6_audit research.hpc.minimal_gr_b_20261208.test_round6_launch
~~~
