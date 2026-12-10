"""Two isolated CUDA devices for collection. The coordinator has no visible GPU.

Slurm's CUDA ordinals need not match nvidia-smi indices. Probe each original
token in a separate interpreter, identify its physical UUID and recheck the
mapping inside every process which actually enters the frozen driver.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
import time
import uuid

DRIVER = "research.minimal_env.rl_train"


@dataclass(frozen=True)
class Allocation:
    devices: tuple[str, str]
    memory_mib: int
    uuids: tuple[str, str]


def _emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), sort_keys=True), flush=True)


def _smi(field):
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()


def _tokens():
    value = os.environ.get("GR_ALLOCATED_DEVICES", "").strip()
    tokens = [x.strip() for x in (value.split(",") if value else _smi("index"))]
    if (len(tokens) != 2 or len(set(tokens)) != 2 or
            not all(re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9-]+", x) for x in tokens)):
        raise RuntimeError(f"expected exactly two distinct GPU tokens, got {tokens}")
    return tuple(tokens)


def _canonical(raw):
    if isinstance(raw, (bytes, bytearray)) and len(raw) == 16:
        return "GPU-" + str(uuid.UUID(bytes=bytes(raw)))
    return "GPU-" + str(uuid.UUID(str(raw).removeprefix("GPU-")))


def _cuda_uuid(props):
    raw = getattr(props, "uuid", None)
    if raw is not None:
        return _canonical(raw)
    # Older PyTorch builds omit the UUID. CUDA's driver API resolves the
    # process-local ordinal, including Slurm remapping and CUDA_DEVICE_ORDER.
    import ctypes as ct

    driver = ct.CDLL("libcuda.so.1")
    dev = ct.c_int()
    raw = (ct.c_ubyte * 16)()
    if driver.cuInit(0) or driver.cuDeviceGet(ct.byref(dev), 0) or driver.cuDeviceGetUuid(ct.byref(raw), dev):
        raise RuntimeError("cannot establish the UUID for CUDA device zero")
    return _canonical(bytes(raw))


def _env(token, threads):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=token, OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), PSSE_GR_PREFIX_CACHE="0",
               PSSE_GR_CACHE_FROZEN="0", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    env.pop("GR_ALLOCATED_DEVICES", None)
    return env


def _child(argv):
    token = os.environ["CUDA_VISIBLE_DEVICES"]
    if not token or "," in token:
        raise RuntimeError("a child must receive just one CUDA device")
    import torch

    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES={token} exposes {count} devices")
    props = torch.cuda.get_device_properties(0)
    physical = _cuda_uuid(props)
    if token.startswith("GPU-") and not physical.lower().startswith(token.lower()):
        raise RuntimeError(f"UUID {physical} does not match {token}")
    expected, *args = argv
    if expected != "probe" and physical != expected:
        raise RuntimeError(f"CUDA device mapping changed from {expected} to {physical}")
    preflight = args[:1] == ["--audit-script"]
    phase = args[2] if preflight else (args[args.index("--phase") + 1] if args else "probe")
    shard = args[args.index("--shard") + 1] if "--shard" in args else None
    _emit("gpu_process", pid=os.getpid(), visible=token, uuid=physical, name=props.name,
          memory_mib=props.total_memory // 2**20, device_count=count,
          omp=int(os.environ["OMP_NUM_THREADS"]), mkl=int(os.environ["MKL_NUM_THREADS"]),
          prefix_cache=os.environ["PSSE_GR_PREFIX_CACHE"], frozen_cache=os.environ["PSSE_GR_CACHE_FROZEN"],
          phase=phase, shard=shard)
    if preflight:
        _, script, action = args
        sys.path[0] = str(Path(script).parent)
        sys.argv = [script, action]
        runpy.run_path(script, run_name="__main__")
    elif expected != "probe":
        # Same interpreter and CUDA visibility as the check above. Preserve
        # the normal module entry point, current working directory and argv.
        sys.path[0] = os.getcwd()
        sys.argv = [DRIVER, *args]
        runpy.run_module(DRIVER, run_name="__main__", alter_sys=True)


def _cmd(expected, *args):
    return [sys.executable, str(Path(__file__).resolve()), expected, *args]


def discover():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("hide both GPUs from the coordinator before Python startup")
    devices = _tokens()
    inventory = {}
    for line in _smi("uuid,memory.total"):
        key, memory = line.split(",")
        inventory[_canonical(key.strip())] = int(memory)
    ids = []
    for token in devices:
        output = subprocess.check_output(_cmd("probe"), env=_env(token, 16), text=True)
        info = json.loads(output.splitlines()[-1])
        _emit(**info)
        ids.append(info["uuid"])
    if len(set(ids)) != 2 or not set(ids).issubset(inventory):
        raise RuntimeError(f"expected two different physical GPUs in nvidia-smi, got {ids}")
    memory = min(inventory[key] for key in ids)
    if memory <= 0:
        raise RuntimeError("invalid GPU memory")
    _emit("gpu_allocation", devices=devices, uuids=ids, memory_mib=memory)
    return Allocation(devices, memory, tuple(ids))


def workers_per_gpu(memory_mib, phase, *, beam=True):
    if phase not in ("rollout", "evaluate") or memory_mib <= 0:
        raise ValueError("expected a collection phase and positive memory")
    cap = int(os.environ.get("GR_MAX_WORKERS_PER_GPU", "4"))
    if not 1 <= cap <= 4:
        raise ValueError("GR_MAX_WORKERS_PER_GPU must be in 1..4")
    if memory_mib < 90_000:
        return 1
    return min(cap, memory_mib // (45_000 if phase == "rollout" and beam else 38_000))


def run_preflight(allocation, script: Path, action="preflight"):
    """Run the audit on GPU zero using the same device checks as a singleton update."""
    if action not in ("preflight", "recheck"):
        raise ValueError("expected preflight or recheck")
    subprocess.run(_cmd(allocation.uuids[0], "--audit-script", str(Path(script).resolve()), action),
                   env=_env(allocation.devices[0], 16), check=True)


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
        return True
    except ProcessLookupError:
        return False


def _terminate(jobs):
    # Only signal the sessions launched by this call. A failing process can
    # have left descendants even after its own exit.
    alive = {p.pid for p in jobs if _signal_group(p.pid, signal.SIGTERM)}
    deadline = time.monotonic() + 5
    while alive and time.monotonic() < deadline:
        for p in jobs:
            p.poll()
        alive = {pid for pid in alive if _signal_group(pid, 0)}
        if alive:
            time.sleep(.05)
    for pid in alive:
        _signal_group(pid, signal.SIGKILL)
    for p in jobs:
        p.wait()


def run_phase(allocation, config: Path, iteration: int, phase: str, logs: Path, *, beam=True):
    if phase not in ("baseline", "rollout", "update", "evaluate"):
        raise ValueError(f"unexpected phase {phase}")
    if (len(allocation.devices) != 2 or len(set(allocation.devices)) != 2 or
            len(allocation.uuids) != 2 or len(set(allocation.uuids)) != 2):
        raise ValueError("expected two distinct assigned devices")
    args = ("--config", str(config), "--phase", phase)
    logs = Path(logs)
    logs.mkdir(exist_ok=True, parents=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    per_gpu = workers_per_gpu(allocation.memory_mib, phase, beam=beam) if phase in ("rollout", "evaluate") else 0
    n = 2 * per_gpu
    threads = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "24")) // n) if n else 16
    _emit("phase_plan", iteration=iteration, phase=phase, per_gpu=per_gpu, shards=n,
          shard_threads=threads if n else None, single_device=allocation.devices[0], single_threads=16)
    interrupted = []

    def stop(signum, _frame):
        interrupted.append(signum)

    def check_signal():
        if interrupted:
            raise SystemExit(128 + interrupted[0])

    def batch(shards):
        jobs = {}
        try:
            for shard in shards:
                check_signal()
                i = 0 if shard is None else shard % 2
                cmd = _cmd(allocation.uuids[i], *args)
                env = _env(allocation.devices[i], 16 if shard is None else threads)
                path = None
                if shard is not None:
                    cmd.extend(["--shard", f"{shard}/{n}"])
                    path = logs / f"{tag}-round{iteration:03d}-{phase}-{shard}of{n}.log"
                output = path.open("ab") if path else None
                try:
                    p = subprocess.Popen(cmd, env=env, stdout=output,
                                         stderr=subprocess.STDOUT if output else None,
                                         start_new_session=True)
                    jobs[p] = path
                finally:
                    if output:
                        output.close()
            pending = set(jobs)
            while pending:
                check_signal()
                for p in list(pending):
                    rc = p.poll()
                    if rc is None:
                        continue
                    if rc != 0:
                        raise RuntimeError(f"{phase} pid={p.pid} exited {rc}, see {jobs[p] or 'job log'}")
                    pending.remove(p)
                if pending:
                    time.sleep(.1)
            check_signal()
        except BaseException:
            _terminate(jobs)
            raise

    previous = {s: signal.signal(s, stop) for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)}
    try:
        if n:
            batch(range(n))
        check_signal()
        batch([None])
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    check_signal()


if __name__ == "__main__":
    _child(sys.argv[1:])
