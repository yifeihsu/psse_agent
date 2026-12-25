#!/usr/bin/env bash
#SBATCH --job-name=mv21-train
#SBATCH --account=torch_pr_627_general
#SBATCH --constraint=a100|h100|h200|rtx6000|b200
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=224G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yx3882/minimal_v2_1_sft_20261220/logs/%x-%j.out
set -euo pipefail
WORK=/scratch/yx3882/minimal_v2_1_sft_20261220
# shellcheck source=cell.env
source "$WORK/source/research/hpc/minimal_v2_1_sft_20261220/cell.env"
cell_environment
resolve_start
resolve_training
MODE=${SFT_MODE:-full}
case "$MODE" in
  full)
    STAGE_DIR=$OUT/pass_$START_NAME
    TRAIN_ROWS=$TRAIN_VIEW
    VALIDATION_ROWS=$VALIDATION_VIEW
    SAVE_STEPS=$SFT_SAVE_STEPS
    EVAL_STEPS=$SFT_EVAL_STEPS
    SELECT_BEST_ARGS=("${BEST_MODEL_ARGS[@]}")
    MODE_TRAINER_ARGS=()
    export MINIMAL_GATE_CACHE=$OUT/row_gate_cache.pkl
    ;;
  smoke)
    STAGE_DIR=$OUT/smoke_$START_NAME
    TRAIN_ROWS=$STAGE_DIR/rows/train.jsonl
    VALIDATION_ROWS=$STAGE_DIR/rows/validation.jsonl
    SAVE_STEPS=2
    EVAL_STEPS=4
    SELECT_BEST_ARGS=("${BEST_MODEL_ARGS[@]}")
    MODE_TRAINER_ARGS=(--reload-canary-pool 8)
    export MINIMAL_GATE_CACHE=$STAGE_DIR/row_gate_cache.pkl
    ;;
  *) echo "SFT_MODE must be full or smoke, got $MODE" >&2; exit 2 ;;
esac
TRAIN_COMMAND=("$PY" "$TOOLS/train_sft.py")
if (( SFT_GPUS > 1 )); then
  TORCHRUN="$(dirname "$PY")/torchrun"
  TRAIN_COMMAND=("$TORCHRUN" --standalone --nproc_per_node="$SFT_GPUS" "$TOOLS/train_sft.py")
fi
TRAIN_DIR=$STAGE_DIR/training
RECEIPT=$STAGE_DIR/training.done
FAIL_MARKER=$STAGE_DIR/training.failed
if [[ "${SFT_CLEAR_FAIL_MARKER:-0}" == "1" ]]; then
  rm -f "$FAIL_MARKER"
fi
echo "[train:$MODE:$START_NAME] job ${SLURM_JOB_ID:-manual} restart ${SLURM_RESTART_COUNT:-0} node ${SLURMD_NODENAME:-?} $(date -u +%FT%TZ)"
echo "[train:$MODE:$START_NAME] source $(git -C "$SRC" rev-parse HEAD) row limit $TRAIN_MAX_LENGTH tokens lr $START_LEARNING_RATE precision $SFT_PRECISION gpus $SFT_GPUS batch ${SFT_BATCH_SIZE}x${SFT_GRAD_ACCUM}"
if [[ -s "$RECEIPT" ]]; then
  echo "[train:$MODE:$START_NAME] receipt present; nothing to train"
  if [[ "$MODE" == full ]]; then cancel_waiting_links "$STAGE_DIR/last_link.txt" || true; fi
  echo "mv21-train-$MODE-$START_NAME-complete"
  exit 0
fi
if [[ -s "$FAIL_MARKER" ]]; then
  echo "[train:$MODE:$START_NAME] prior fatal failure marker present ($FAIL_MARKER); halting afterany relay chain (set SFT_CLEAR_FAIL_MARKER=1 or delete marker after fixing)" >&2
  cat "$FAIL_MARKER" >&2 || true
  exit 2
fi
if another_link_running; then
  echo "[train:$MODE:$START_NAME] another link of $SLURM_JOB_NAME is running; leaving it the output directory" >&2
  exit 3
fi

record_fatal_failure() {
  local reason=$1 rc=${2:-2}
  mkdir -p "$STAGE_DIR"
  "$PY" - "$FAIL_MARKER" "$MODE" "$START_NAME" "$reason" "$rc" <<'PY' || true
import datetime, json, os, sys
path, mode, start, reason, rc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
payload = {
    "failed_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "job_id": os.environ.get("SLURM_JOB_ID", "manual"),
    "node": os.environ.get("SLURMD_NODENAME", "?"),
    "restart_count": int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0),
    "mode": mode,
    "start": start,
    "rc": rc,
    "reason": reason,
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY
}

resume_equivalence_passed() {
  local json_path=$1
  [[ -s "$json_path" ]] || return 1
  "$PY" - "$json_path" <<'PY' >/dev/null 2>&1
import json, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
raise SystemExit(0 if isinstance(data, dict) and data.get("passed") is True else 1)
PY
}

research_run_passed() {
  local json_path=$1
  [[ -s "$json_path" ]] || return 1
  "$PY" - "$json_path" <<'PY' >/dev/null 2>&1
import json, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
raise SystemExit(0 if isinstance(data, dict) and data.get("passed") is True else 1)
PY
}

if [[ "$MODE" == full && "${SFT_REQUIRE_SMOKE:-1}" == "1" ]]; then
  SMOKE_STAGE_DIR=$OUT/smoke_$START_NAME
  if ! "$PY" - "$SMOKE_STAGE_DIR/training.done" "$SMOKE_STAGE_DIR/resume_equivalence.json" <<'PY'
import json, pathlib, sys
done_p, eq_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if not done_p.is_file() or not eq_p.is_file():
    print(f"missing smoke gate artifacts: done={done_p.is_file()} resume_equivalence={eq_p.is_file()}", file=sys.stderr)
    raise SystemExit(1)
done = json.loads(done_p.read_text(encoding="utf-8"))
eq = json.loads(eq_p.read_text(encoding="utf-8"))
if done.get("research_run_passed") is not True or eq.get("passed") is not True:
    print(f"smoke gate did not pass: research_run_passed={done.get('research_run_passed')} resume_passed={eq.get('passed')}", file=sys.stderr)
    raise SystemExit(1)
PY
  then
    echo "[train:$MODE:$START_NAME] refusing to start full pass before 2-GPU smoke + resume_equivalence pass" >&2
    record_fatal_failure "smoke_gate_not_passed" 2
    exit 2
  fi
fi
[[ -s "$TRAIN_VIEW" && -s "$VALIDATION_VIEW" ]] || { echo "rows missing under $DATA/rows: deploy them first" >&2; exit 2; }
if [[ -n "$START_ADAPTER" ]]; then
  [[ -s "$START_ADAPTER/adapter_model.safetensors" ]] || { echo "start adapter missing: $START_ADAPTER" >&2; exit 2; }
fi
mkdir -p "$TRAIN_DIR"
GPU_SAMPLER_PID=
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader \
    > "$LOGS/gpu-train-$MODE-$START_NAME-${SLURM_JOB_ID:-manual}-r${SLURM_RESTART_COUNT:-0}.csv" || true
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    >> "$LOGS/gpu-util-train-$MODE-$START_NAME-${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
  GPU_SAMPLER_PID=$!
fi
MEM_CSV="$LOGS/mem-train-$MODE-$START_NAME-${SLURM_JOB_ID:-manual}.csv"
if [[ ! -s "$MEM_CSV" ]]; then
  echo "timestamp,cgroup_current_gib,cgroup_peak_gib,user_rss_gib,node_mem_avail_gib" > "$MEM_CSV"
fi
(
  set +e
  while true; do
    "$PY" - <<'PY' >> "$MEM_CSV" 2>/dev/null
import datetime, os, pathlib
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
cg_cur = cg_peak = ""
try:
    rel = ""
    for line in pathlib.Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("0::"):
            rel = line.split("0::", 1)[1].strip().lstrip("/")
            break
    base = pathlib.Path("/sys/fs/cgroup") / rel if rel else pathlib.Path("/sys/fs/cgroup")
    if (base / "memory.current").is_file():
        raw = (base / "memory.current").read_text().strip()
        if raw.isdigit():
            cg_cur = f"{int(raw) / float(1 << 30):.3f}"
    if (base / "memory.peak").is_file():
        raw = (base / "memory.peak").read_text().strip()
        if raw.isdigit():
            cg_peak = f"{int(raw) / float(1 << 30):.3f}"
except Exception:
    pass
uid = os.getuid()
rss_kib = 0
for status in pathlib.Path("/proc").glob("[0-9]*/status"):
    try:
        txt = status.read_text(encoding="utf-8", errors="ignore")
        p_uid = None
        p_rss = 0
        for ln in txt.splitlines():
            if ln.startswith("Uid:"):
                p_uid = int(ln.split()[1])
            elif ln.startswith("VmRSS:"):
                p_rss = int(ln.split()[1])
        if p_uid == uid:
            rss_kib += p_rss
    except Exception:
        continue
avail_gib = ""
try:
    for ln in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("MemAvailable:"):
            avail_gib = f"{int(ln.split()[1]) / (1024.0 * 1024.0):.3f}"
            break
except Exception:
    pass
print(f"{ts},{cg_cur},{cg_peak},{rss_kib / (1024.0 * 1024.0):.3f},{avail_gib}")
PY
    sleep 30
  done
) &
MEM_SAMPLER_PID=$!
PREEMPTING=0
stage_cleanup() {
  [[ -n "${GPU_SAMPLER_PID:-}" ]] && kill "$GPU_SAMPLER_PID" 2>/dev/null || true
  [[ -n "${MEM_SAMPLER_PID:-}" ]] && kill "$MEM_SAMPLER_PID" 2>/dev/null || true
}
on_preempt_signal() {
  PREEMPTING=1
  stage_cleanup
  exit 143
}
trap stage_cleanup EXIT
trap on_preempt_signal TERM INT USR1

cd "$SRC"
if [[ "$MODE" == smoke && ! ( -s "$TRAIN_ROWS" && -s "$VALIDATION_ROWS" ) ]]; then
  "$PY" "$TOOLS/row_gate.py" rows --train "$TRAIN_VIEW" --validation "$VALIDATION_VIEW" --out-dir "$STAGE_DIR/rows" \
    --train-rows "$SMOKE_TRAIN_ROWS" --validation-rows "$SMOKE_VALIDATION_ROWS" --seed "$SFT_SEED"
fi
read -r TRAIN_MAX_STEPS TRAIN_ROW_COUNT < <(
"$PY" - "$TRAIN_ROWS" "$VALIDATION_ROWS" "$ENV_CONTRACT" <<'PY' | tail -1
import json, math, sys
from psse_env.minimal.env import CONTRACTS
ROW_PROTOCOL = sys.argv[3]
if ROW_PROTOCOL not in CONTRACTS:
    raise SystemExit(f"{ROW_PROTOCOL} is not a contract of the minimal environment")
counts = []
for path in sys.argv[1:3]:
    count = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if (row.get("metadata") or {}).get("protocol") != ROW_PROTOCOL:
                raise SystemExit(f"{path}: {row.get('example_id')} is not a row of {ROW_PROTOCOL}")
            count += 1
    counts.append(count)
if not all(counts):
    raise SystemExit("empty row file")
print(math.ceil(counts[0] / 4), counts[0])
PY
)
if [[ "$MODE" == smoke ]]; then
  TRAIN_MAX_STEPS=4
elif [[ -n "${SFT_MAX_STEPS_OVERRIDE:-}" ]]; then
  TRAIN_MAX_STEPS=$SFT_MAX_STEPS_OVERRIDE
fi
echo "[train:$MODE:$START_NAME] $TRAIN_ROW_COUNT rows -> $TRAIN_MAX_STEPS optimizer steps; save every $SAVE_STEPS, validate every $EVAL_STEPS"
if [[ "$MODE" == smoke && ! -s "$STAGE_DIR/gate_timing.json" ]]; then
  "$PY" "$TOOLS/row_gate.py" gate --train "$TRAIN_ROWS" --validation "$VALIDATION_ROWS" \
    --model-choice "$MODEL_CHOICE" --max-length "$TRAIN_MAX_LENGTH" --output-dir "$TRAIN_DIR" | tee "$STAGE_DIR/gate_timing.json"
fi

run_trainer() {
  local target_dir=$1 target_steps=$2 visible_gpus=0
  shift 2
  if (( SFT_GPUS > 1 )); then
    if command -v nvidia-smi >/dev/null 2>&1; then
      visible_gpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | grep -c . || true)
    fi
    if (( visible_gpus < SFT_GPUS )); then
      echo "SFT_GPUS=$SFT_GPUS requested, but only $visible_gpus visible CUDA devices allocated" >&2
      return 2
    fi
  fi
  "${TRAIN_COMMAND[@]}" \
    --model-choice "$MODEL_CHOICE" \
    --train "$TRAIN_ROWS" \
    --validation "$VALIDATION_ROWS" \
    "${START_ARGS[@]}" \
    --output-dir "$target_dir" \
    --max-length "$TRAIN_MAX_LENGTH" \
    --strict-prompt-length \
    --supervised-logits-only \
    --gradient-checkpointing "$SFT_GRADIENT_CHECKPOINTING" \
    "${PRECISION_ARGS[@]}" \
    "${FAST_KERNEL_ARGS[@]}" \
    "${SELECT_BEST_ARGS[@]}" \
    --batch-size "$SFT_BATCH_SIZE" \
    --gradient-accumulation-steps "$SFT_GRAD_ACCUM" \
    --learning-rate "$START_LEARNING_RATE" \
    --epochs 1 \
    --max-steps "$target_steps" \
    --logging-steps 1 \
    --save-steps "$SAVE_STEPS" \
    --eval-steps "$EVAL_STEPS" \
    --lora-rank 16 \
    --lora-alpha 16 \
    --lora-dropout 0 \
    --smoke-steps 1 \
    --reload-canaries 1 \
    "${MODE_TRAINER_ARGS[@]}" \
    --seed "$SFT_SEED" \
    --run-name "$SFT_RUN_NAME-$MODE-$START_NAME" \
    --report-to none \
    "$@"
}

if [[ ! -s "$TRAIN_DIR/lora/adapter_model.safetensors" ]] || ! research_run_passed "$TRAIN_DIR/research_run.json"; then
  resume_args=()
  checkpoint_path=$("$PY" -m psse_env.sft.research_checkpoint \
    --output-dir "$TRAIN_DIR" --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS" \
    "${CHECKPOINT_WORLD_ARGS[@]}")
  if [[ -n "$checkpoint_path" ]]; then
    echo "[train:$MODE:$START_NAME] resuming from newest complete checkpoint: $checkpoint_path"
    resume_args+=(--resume-from-checkpoint "$checkpoint_path")
  fi
  if [[ "$MODE" == full ]]; then prune_checkpoints "$TRAIN_DIR" "$checkpoint_path"; fi
  set +e
  run_trainer "$TRAIN_DIR" "$TRAIN_MAX_STEPS" "${resume_args[@]}"
  train_rc=$?
  set -e
  if (( train_rc != 0 )); then
    sleep 2
    if (( PREEMPTING == 0 && train_rc < 128 )); then
      record_fatal_failure "trainer_exited_nonzero" "$train_rc"
    fi
    exit "$train_rc"
  fi
fi

if [[ "$MODE" == smoke ]]; then
  # Real 2-GPU continuous vs. checkpoint-resumed equivalence gate (verifies data_seed, CPU-staged LoRA load on every
  # rank before/after DDP init_sync, restored AdamW optimizer state, per-rank input_ids SHA-256, and step/eval losses):
  # train 4 steps continuously above, copy checkpoint-2 into a clean sibling dir, resume to step 4, and compare.
  RESUME_PROBE_DIR=$STAGE_DIR/resume_equivalence
  RESUME_EQ_JSON=$STAGE_DIR/resume_equivalence.json
  RESUME_EQ_FAIL_JSON=$STAGE_DIR/resume_equivalence.failed.json
  if ! resume_equivalence_passed "$RESUME_EQ_JSON"; then
    rm -f "$RESUME_EQ_JSON" "$RESUME_EQ_FAIL_JSON"
    if [[ ! -s "$RESUME_PROBE_DIR/lora/adapter_model.safetensors" ]] || ! research_run_passed "$RESUME_PROBE_DIR/research_run.json"; then
      rm -rf "$RESUME_PROBE_DIR"
      mkdir -p "$RESUME_PROBE_DIR"
      cp -a "$TRAIN_DIR/checkpoint-2" "$RESUME_PROBE_DIR/checkpoint-2"
      ckpt2=$("$PY" -m psse_env.sft.research_checkpoint \
        --output-dir "$RESUME_PROBE_DIR" --expected-base-model "$MODEL_ID" --expected-world-size "$SFT_GPUS")
      if [[ -z "$ckpt2" ]]; then
        echo "checkpoint-2 missing or invalid in smoke" >&2
        record_fatal_failure "smoke_checkpoint2_missing" 2
        exit 2
      fi
      set +e
      run_trainer "$RESUME_PROBE_DIR" 4 --resume-from-checkpoint "$ckpt2"
      resume_rc=$?
      set -e
      if (( resume_rc != 0 )); then
        sleep 2
        if (( PREEMPTING == 0 && resume_rc < 128 )); then
          record_fatal_failure "smoke_resume_trainer_failed" "$resume_rc"
        fi
        exit "$resume_rc"
      fi
    fi
    set +e
    "$PY" - "$TRAIN_DIR" "$RESUME_PROBE_DIR" "$RESUME_EQ_JSON" "$RESUME_EQ_FAIL_JSON" "$SFT_GPUS" "$SFT_GRAD_ACCUM" <<'PY'
import json, os, sys, tempfile
from pathlib import Path

cont_dir = Path(sys.argv[1])
res_dir = Path(sys.argv[2])
out_path = Path(sys.argv[3])
fail_path = Path(sys.argv[4])
world_size = int(sys.argv[5])
grad_accum = int(sys.argv[6])

cont_hist = json.loads((cont_dir / "trainer_state.json").read_text(encoding="utf-8")).get("log_history") or []
res_hist = json.loads((res_dir / "trainer_state.json").read_text(encoding="utf-8")).get("log_history") or []
cont_losses = {int(e["step"]): float(e["loss"]) for e in cont_hist if "loss" in e and "step" in e}
res_losses = {int(e["step"]): float(e["loss"]) for e in res_hist if "loss" in e and "step" in e}
cont_eval = {int(e["step"]): float(e["eval_loss"]) for e in cont_hist if "eval_loss" in e and "step" in e}
res_eval = {int(e["step"]): float(e["eval_loss"]) for e in res_hist if "eval_loss" in e and "step" in e}

failures = []
for step in (3, 4):
    if step not in cont_losses or step not in res_losses:
        failures.append(f"missing_train_loss_step_{step}")
if 4 not in cont_eval or 4 not in res_eval:
    failures.append("missing_eval_loss_step_4")

diffs = {
    step: abs(cont_losses[step] - res_losses[step])
    for step in (3, 4)
    if step in cont_losses and step in res_losses
}
eval_diff = abs(cont_eval[4] - res_eval[4]) if (4 in cont_eval and 4 in res_eval) else float("inf")
# Step 3 is the immediate forward pass on restored checkpoint-2 weights/RoPE/sampler state (tight 1e-3 gate);
# Step 4 follows one non-deterministic bf16 CUDA backward reduction at lr=1e-4 (5e-2 step average, 2.5e-2 32-row eval).
step_tols = {3: 1.0e-3, 4: 5.0e-2}
eval_tol = 2.5e-2
for step, d in diffs.items():
    if d > step_tols[step]:
        failures.append(f"train_loss_diff_exceeded:step={step}:diff={d}:tol={step_tols[step]}")
if eval_diff > eval_tol:
    failures.append(f"eval_loss_diff_exceeded:{eval_diff}:tol={eval_tol}")

rank_checks = {}
res_pre_ddp_hashes = set()
res_begin_hashes = set()
res_end_hashes = set()
cont_begin_hashes = set()
cont_end_hashes = set()
expected_mb = 2 * grad_accum

for rank in range(world_size):
    c_path = cont_dir / f"rank_{rank}_telemetry.json"
    r_path = res_dir / f"rank_{rank}_telemetry.json"
    if not c_path.is_file() or not r_path.is_file():
        failures.append(f"missing_rank_{rank}_telemetry:cont={c_path.is_file()},res={r_path.is_file()}")
        continue
    c_tel = json.loads(c_path.read_text(encoding="utf-8"))
    r_tel = json.loads(r_path.read_text(encoding="utf-8"))

    r_pre = ((r_tel.get("after_load_from_checkpoint") or {}).get("lora") or {})
    r_beg = (r_tel.get("on_train_begin") or {})
    r_beg_lora = (r_beg.get("lora") or {})
    r_end_lora = ((r_tel.get("on_train_end") or {}).get("lora") or {})
    c_beg_lora = ((c_tel.get("on_train_begin") or {}).get("lora") or {})
    c_end_lora = ((c_tel.get("on_train_end") or {}).get("lora") or {})

    for label, digest in (
        ("res_after_load_ckpt", r_pre),
        ("res_on_train_begin", r_beg_lora),
        ("res_on_train_end", r_end_lora),
        ("cont_on_train_begin", c_beg_lora),
        ("cont_on_train_end", c_end_lora),
    ):
        if digest.get("available") is not True:
            failures.append(f"rank_{rank}_{label}_lora_unavailable")
        if int(digest.get("nonfinite_tensors", 1)) != 0:
            failures.append(f"rank_{rank}_{label}_nonfinite_lora")

    if r_pre.get("sha256"):
        res_pre_ddp_hashes.add(r_pre["sha256"])
    if r_beg_lora.get("sha256"):
        res_begin_hashes.add(r_beg_lora["sha256"])
    if r_end_lora.get("sha256"):
        res_end_hashes.add(r_end_lora["sha256"])
    if c_beg_lora.get("sha256"):
        cont_begin_hashes.add(c_beg_lora["sha256"])
    if c_end_lora.get("sha256"):
        cont_end_hashes.add(c_end_lora["sha256"])

    if int(r_pre.get("nonzero_lora_b_tensors", 0)) <= 0:
        failures.append(f"rank_{rank}_resumed_lora_b_all_zero")
    if r_pre.get("sha256") and r_beg_lora.get("sha256") and r_pre["sha256"] != r_beg_lora["sha256"]:
        failures.append(f"rank_{rank}_pre_vs_post_ddp_lora_mismatch")

    if int(r_beg.get("global_step", -1)) != 2:
        failures.append(f"rank_{rank}_resumed_global_step_not_2:{r_beg.get('global_step')}")
    tensor_count = int(r_beg_lora.get("tensor_count", 0))
    opt_count = int(r_beg.get("optimizer_state_count", 0))
    if tensor_count <= 0 or opt_count != tensor_count:
        failures.append(f"rank_{rank}_optimizer_state_count:{opt_count}!={tensor_count}")
    opt_steps = r_beg.get("optimizer_steps") or []
    if opt_steps != [2.0]:
        failures.append(f"rank_{rank}_optimizer_steps:{opt_steps}")

    c_step34 = [e for e in (c_tel.get("micro_batches") or []) if e.get("global_step_before") in (2, 3)]
    r_step34 = [e for e in (r_tel.get("micro_batches") or []) if e.get("global_step_before") in (2, 3)]
    if len(c_step34) != expected_mb or len(r_step34) != expected_mb:
        failures.append(f"rank_{rank}_step34_microbatch_count:{len(c_step34)}_vs_{len(r_step34)}_expected_{expected_mb}")
    c_ids = [e.get("input_ids_sha256") for e in c_step34]
    r_ids = [e.get("input_ids_sha256") for e in r_step34]
    if c_ids != r_ids or any(not h for h in c_ids):
        failures.append(f"rank_{rank}_step34_input_ids_mismatch")
    c_sup = [e.get("supervised_tokens") for e in c_step34]
    r_sup = [e.get("supervised_tokens") for e in r_step34]
    if c_sup != r_sup:
        failures.append(f"rank_{rank}_step34_supervised_tokens_mismatch:{c_sup}_vs_{r_sup}")
    local_loss_diffs = []
    for ce, re in zip(c_step34, r_step34):
        cl, rl = ce.get("local_loss_scaled"), re.get("local_loss_scaled")
        if isinstance(cl, (int, float)) and isinstance(rl, (int, float)):
            diff = round(abs(float(cl) - float(rl)), 8)
            local_loss_diffs.append(diff)
            mb_tol = 1.0e-3 if ce.get("global_step_before") == 2 else 1.0e-1
            if diff > mb_tol:
                failures.append(
                    f"rank_{rank}_local_loss_diff_exceeded:step_before={ce.get('global_step_before')}:diff={diff}:tol={mb_tol}"
                )

    r_pre_buf = r_tel.get("pre_ddp_buffers") or {}
    r_beg_buf = (r_beg.get("buffers") or {})
    if r_pre_buf.get("available") and r_beg_buf.get("available"):
        if r_pre_buf.get("positional_sha256") != r_beg_buf.get("positional_sha256"):
            failures.append(f"rank_{rank}_ddp_corrupted_buffers")

    rank_checks[str(rank)] = {
        "pythonhashseed": r_tel.get("pythonhashseed"),
        "res_pre_ddp_buffers_sha256": r_pre_buf.get("positional_sha256"),
        "res_post_ddp_buffers_sha256": r_beg_buf.get("positional_sha256"),
        "ordered_buffers": r_beg_buf.get("ordered_buffers"),
        "res_pre_ddp_lora_sha256": r_pre.get("sha256"),
        "res_on_train_begin_lora_sha256": r_beg_lora.get("sha256"),
        "res_on_train_end_lora_sha256": r_end_lora.get("sha256"),
        "cont_on_train_end_lora_sha256": c_end_lora.get("sha256"),
        "nonzero_lora_b_tensors": r_pre.get("nonzero_lora_b_tensors"),
        "optimizer_state_count": opt_count,
        "optimizer_steps": opt_steps,
        "step34_input_ids_match": c_ids == r_ids and len(c_ids) == expected_mb,
        "step34_supervised_tokens": r_sup,
        "step34_local_loss_abs_diffs": local_loss_diffs,
        "memory_phases_resumed": r_tel.get("memory_phases"),
    }

if len(res_pre_ddp_hashes) != 1:
    failures.append(f"cross_rank_pre_ddp_lora_mismatch:{sorted(res_pre_ddp_hashes)}")
if len(res_begin_hashes) != 1:
    failures.append(f"cross_rank_on_train_begin_lora_mismatch:{sorted(res_begin_hashes)}")
if len(res_end_hashes) != 1:
    failures.append(f"cross_rank_resumed_end_lora_mismatch:{sorted(res_end_hashes)}")
if len(cont_begin_hashes) != 1:
    failures.append(f"cross_rank_cont_begin_lora_mismatch:{sorted(cont_begin_hashes)}")
if len(cont_end_hashes) != 1:
    failures.append(f"cross_rank_cont_end_lora_mismatch:{sorted(cont_end_hashes)}")

passed = len(failures) == 0
report = {
    "passed": passed,
    "world_size": world_size,
    "grad_accum": grad_accum,
    "continuous_losses": cont_losses,
    "resumed_losses": res_losses,
    "step_abs_diffs": diffs,
    "eval_step4_abs_diff": eval_diff,
    "rank_checks": rank_checks,
    "failures": failures,
}
target = out_path if passed else fail_path
if not passed:
    out_path.unlink(missing_ok=True)
else:
    fail_path.unlink(missing_ok=True)
fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
with os.fdopen(fd, "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(tmp, target)
print("[smoke:resume_equivalence]", json.dumps(report, sort_keys=True))
if not passed:
    raise SystemExit(f"2-GPU checkpoint resume verification failed: {failures}")
PY
    eq_rc=$?
    set -e
    if (( eq_rc != 0 )); then
      record_fatal_failure "smoke_resume_equivalence_failed" "$eq_rc"
      exit "$eq_rc"
    fi
  fi
  if ! resume_equivalence_passed "$RESUME_EQ_JSON"; then
    echo "smoke resume_equivalence.json missing or did not pass; refusing to write training.done" >&2
    record_fatal_failure "smoke_resume_equivalence_missing" 2
    exit 2
  fi
else
  prune_checkpoints "$TRAIN_DIR"
fi

"$PY" - "$TRAIN_DIR" "$RECEIPT" "$MODE" "$TRAIN_ROW_COUNT" "$TRAIN_MAX_STEPS" "$START_NAME" "$START_ADAPTER" "$ROWS_MANIFEST" "$SAVE_STEPS" "$EVAL_STEPS" "$START_LEARNING_RATE" "$ENV_CONTRACT" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
from psse_env.dagger.release_factories import checkpoint_tree_sha256

train_dir = Path(sys.argv[1])
run = json.loads((train_dir / "research_run.json").read_text(encoding="utf-8"))
if run.get("passed") is not True:
    raise SystemExit(f"{train_dir / 'research_run.json'} did not pass: see its reload and completion_errors")
state_path = train_dir / "trainer_state.json"
state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
manifest_path = Path(sys.argv[8])
start = sys.argv[6]
payload = {
    "contract": "minimal_sft_training_done_v1",
    "environment_contract": sys.argv[12],
    "mode": sys.argv[3],
    "train_rows": int(sys.argv[4]),
    "max_steps": int(sys.argv[5]),
    "save_steps": int(sys.argv[9]),
    "eval_steps": int(sys.argv[10]),
    "global_step": state.get("global_step"),
    "published_best_checkpoint": run.get("published_best_checkpoint"),
    "start": start,
    "learning_rate": float(sys.argv[11]),
    "start_adapter_path": sys.argv[7] or None,
    "start_adapter_tree_sha256": checkpoint_tree_sha256(sys.argv[7]) if sys.argv[7] else None,
    "adapter_path": str(train_dir / "lora"),
    "adapter_tree_sha256": checkpoint_tree_sha256(train_dir / "lora"),
    "rows_manifest": json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None,
    "validation_losses": [{"step": entry.get("step"), "eval_loss": entry["eval_loss"]}
                           for entry in state.get("log_history", []) if "eval_loss" in entry],
    "reload": run.get("reload"),
    "research_run_passed": run.get("passed"),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
}
output = Path(sys.argv[2])
fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
with os.fdopen(fd, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(temporary, output)
print(json.dumps({key: payload[key] for key in ("mode", "start", "learning_rate", "train_rows", "max_steps", "global_step", "published_best_checkpoint", "research_run_passed")}))
PY
if [[ "$MODE" == full ]]; then cancel_waiting_links "$STAGE_DIR/last_link.txt" || true; fi
echo "mv21-train-$MODE-$START_NAME-complete"
