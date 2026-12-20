"""One CUDA device per worker, including before torch.distributed is initialized.

Use reserve() before touching CUDA in the coordinator. Slurm ordinals sometimes
differ from the physical indices in nvidia-smi. Resolve them via separate CUDA
processes, then use exact UUIDs for both updates and independent shards.
"""
from __future__ import annotations

import csv
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path


FEATURES = ("a100", "h100", "h200", "rtx6000", "b200")
CONSTRAINT = "|".join(FEATURES)


def feature(name):
    """Map torch's marketing names to exactly one approved Slurm feature."""
    hits = re.findall(r"(?<![A-Z0-9])(A100|H100|H200|B200|RTX\s*(?:PRO\s*)?6000)(?![A-Z0-9])",
                      name.upper())
    if len(hits) != 1:
        raise ValueError(f"unknown or ambiguous GPU model {name!r}")
    return "rtx6000" if hits[0].startswith("RTX") else hits[0].lower()


@dataclass(frozen=True)
class GPU:
    uuid: str
    name: str
    mem_mib: int
    index: int  # nvidia-smi physical index, never a CUDA ordinal


def _log(event, **fields):
    print(json.dumps(dict(event=event, pid=os.getpid(), **fields)), flush=True)


def _uuid(raw):
    if isinstance(raw, (bytes, bytearray)):
        return "GPU-" + str(uuid.UUID(bytes=bytes(raw)))
    return "GPU-" + str(uuid.UUID(str(raw).removeprefix("GPU-")))


def _inventory():
    data = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=60)
    table = {}
    for index, ident, name, mem in csv.reader(data.splitlines(), skipinitialspace=True):
        key = _uuid(ident.strip())
        if key in table or int(mem) <= 0:
            raise RuntimeError("ambiguous or invalid nvidia-smi inventory")
        table[key] = GPU(key, name.strip(), int(mem), int(index))
    return table


def _physical(torch):
    token = os.environ["CUDA_VISIBLE_DEVICES"]
    if not token or "," in token or torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected one visible device for {token!r}")
    props = torch.cuda.get_device_properties(0)
    ident = _uuid(props.uuid)
    if token.startswith("GPU-") and not ident.lower().startswith(token.lower()):
        raise RuntimeError(f"GPU identity changed: {token} -> {ident}")
    return ident, props.name, int(props.total_memory) // 2**20


def _check(gpus):
    if len(gpus) not in (1, 2) or len({_uuid(g.uuid) for g in gpus}) != len(gpus):
        raise ValueError("need one or two distinct physical GPUs")
    if len({g.name for g in gpus}) != 1 or min(g.mem_mib for g in gpus) <= 0:
        raise ValueError("requires the same GPU model and positive VRAM")


def reserve(world=2):
    """Consume the Slurm allocation once. Never infer an allocation from an empty CUDA mask."""
    if world not in (1, 2):
        raise ValueError("world must be one or two")
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        raise RuntimeError("coordinator has already initialized CUDA")
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    saved = os.environ.pop("GR_ALLOCATED_DEVICES", "")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if raw and saved and raw != saved:
        raise RuntimeError("conflicting GPU assignments")
    inventory = _inventory()
    if raw is None and not saved:
        tokens = list(inventory)  # permitted only when the number visible matches the request
    else:
        tokens = [t.strip() for t in (raw or saved).split(",")]
    if (len(tokens) != world or len(set(tokens)) != world or
            not all(re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9-]+", t) for t in tokens)):
        raise RuntimeError(f"expected {world} assigned GPU tokens, got {tokens}")
    devices = []
    for token in tokens:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=token)
        result = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--probe"],
                                         env=env, text=True, timeout=180)
        ident, name, mib = json.loads(result.splitlines()[-1])
        if ident not in inventory:
            raise RuntimeError(f"allocated UUID {ident} missing from nvidia-smi")
        info = inventory[ident]
        gpu = GPU(ident, name, min(info.mem_mib, mib), info.index)
        _log("gpu_probe", slurm_token=token, smi_name=info.name, **asdict(gpu))
        devices.append(gpu)
    _check(devices)
    return tuple(devices)


def verify_worker(torch):
    """Check a child against the common physical assignment before initializing NCCL."""
    assigned = [GPU(**g) for g in json.loads(os.environ["GRPO_ALLOCATION"])]
    _check(assigned)
    slot = int(os.environ["GRPO_DEVICE_SLOT"])
    rank = os.environ.get("RANK")
    if not 0 <= slot < len(assigned):
        raise RuntimeError("invalid device slot")
    if rank is not None and (int(rank) != slot or int(os.environ["WORLD_SIZE"]) != len(assigned)
                             or int(os.environ["LOCAL_RANK"]) != 0):
        raise RuntimeError("rank disagrees with GPU allocation")
    expected = assigned[slot]
    ident, name, mib = _physical(torch)
    if (os.environ["CUDA_VISIBLE_DEVICES"] != expected.uuid or ident != expected.uuid
            or name != expected.name or mib < expected.mem_mib):
        raise RuntimeError(f"worker binding changed: expected {expected}, found {(ident,name,mib)}")
    _log("gpu_worker", slot=slot, rank=rank, visible_count=1, **asdict(expected))
    return expected


def _stop(jobs):
    # Children get private sessions so their descendants are included on POSIX.
    def send(p, force):
        try:
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif p.poll() is None:
                p.kill() if force else p.terminate()
        except ProcessLookupError:
            pass

    for p in jobs:
        send(p, False)
    deadline = time.monotonic() + 3
    for p in jobs:
        try:
            p.wait(timeout=max(0., deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for p in jobs:
        send(p, True)
        p.wait()


def _run(gpus, argv, count, *, distributed, label, env, log_dir):
    _check(gpus)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("call reserve() in a CUDA-free coordinator first")
    common = dict(os.environ)
    common.update(env or {})
    for name in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "LOCAL_RANK",
                 "RANK", "GR_ALLOCATED_DEVICES", "TORCHELASTIC_USE_AGENT_STORE"):
        common.pop(name, None)
    if distributed:
        # One local server per launch. Neither rank should use a global rank as a CUDA ordinal.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        common.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(count),
                      LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")
    threads = str(max(1, int(common.get("SLURM_CPUS_PER_TASK", "16")) // count))
    common.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, PYTHONUNBUFFERED="1",
                  GRPO_ALLOCATION=json.dumps([asdict(g) for g in gpus]))
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    jobs, interrupted = [], []
    def stop(signum, _frame):
        interrupted.append(signum)
    def check_stop():
        if interrupted:
            raise SystemExit(128 + interrupted[0])

    _log("gpu_launch", label=label, workers=count, threads=int(threads), distributed=distributed)
    with ExitStack() as resources:
        for sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                resources.callback(signal.signal, sig, signal.signal(sig, stop))
        try:
            for i in range(count):
                check_stop()
                slot = i % len(gpus)
                gpu = gpus[slot]
                tmp = resources.enter_context(tempfile.TemporaryDirectory(prefix=f"grpo-{i}-"))
                child = dict(common, GRPO_DEVICE_SLOT=str(slot), CUDA_VISIBLE_DEVICES=gpu.uuid,
                             TMPDIR=tmp, TEMP=tmp, TMP=tmp, TRITON_CACHE_DIR=tmp+"/triton",
                             TORCHINDUCTOR_CACHE_DIR=tmp+"/inductor")
                if distributed:
                    child["RANK"] = str(i)
                cmd = argv(i, count) if callable(argv) else argv
                output = None
                if log_dir is not None:
                    path = Path(log_dir) / f"{label}-{common.get('SLURM_JOB_ID','local')}-{i}of{count}.log"
                    output = resources.enter_context(path.open("ab"))
                p = subprocess.Popen(cmd, env=child, stdout=output,
                                     stderr=subprocess.STDOUT if output else None,
                                     start_new_session=os.name == "posix")
                jobs.append(p)
                _log("gpu_started", label=label, worker=i, child=p.pid, uuid=gpu.uuid)
            pending = set(jobs)
            while pending:
                check_stop()
                for p in list(pending):
                    rc = p.poll()
                    if rc is not None:
                        _log("gpu_exit", label=label, child=p.pid, code=rc)
                        if rc:
                            raise subprocess.CalledProcessError(rc, p.args)
                        pending.remove(p)
                if pending:
                    time.sleep(.1)
            check_stop()
        except BaseException:
            _stop(jobs)
            raise
    check_stop()
    return count


def launch(gpus, argv, *, log_dir=None, env=None, label="train"):
    """argv is a full worker command or a callback returning argv for (rank, world)."""
    return _run(gpus, argv, len(gpus), distributed=True, label=label, env=env, log_dir=log_dir)


def shards(gpus, argv, *, log_dir=None, env=None, label="collect", beam=False):
    """Run isolated collection workers. The callback supplies argv for (shard, total)."""
    _check(gpus)
    cap = int((env or {}).get("GR_MAX_WORKERS_PER_GPU", os.environ.get("GR_MAX_WORKERS_PER_GPU", 4)))
    if not 1 <= cap <= 4 or not callable(argv):
        raise ValueError("need shard command callback and worker cap 1..4")
    mem = min(g.mem_mib for g in gpus)
    n = 1 if mem < 90_000 else min(cap, mem // (45_000 if beam else 38_000))
    return _run(gpus, argv, len(gpus)*n, distributed=False, label=label, env=env, log_dir=log_dir)


if __name__ == "__main__" and sys.argv[1:] == ["--probe"]:
    import torch
    print(json.dumps(_physical(torch)))
