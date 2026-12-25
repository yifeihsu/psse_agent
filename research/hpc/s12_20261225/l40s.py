"""Run the existing BF16 path on an L40S, or stop before committing a device failure as data."""
from __future__ import annotations

from contextlib import contextmanager
import os
import re

from design import ROOT, RANGES, save, check
from research.hpc.r1_ab_20261220 import devices

CONSTRAINT = devices.CONSTRAINT + "|l40s"
MIN_MIB = 45000
EXIT = 86
REASONS = {"vram", "cuda_oom", "cuda_kernel", "bf16", "offload", "disabled"}


def is_l40s(name):
    return bool(re.search(r"(?<![A-Za-z0-9])L40S(?![A-Za-z0-9])", name, re.IGNORECASE))


def reason(exc):
    """Only explicit CUDA resource / unsupported-architecture failures are recoverable."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc).lower()
        if (type(exc).__name__ == "OutOfMemoryError" and type(exc).__module__.startswith("torch")
                or "cuda out of memory" in text or "cuda error: out of memory" in text):
            return "cuda_oom"
        if "no kernel image is available for execution on the device" in text or "cuda error: invalid device function" in text:
            return "cuda_kernel"
        exc = exc.__cause__
    return None


class CapacityStop(BaseException):
    """Bypass the episode's ordinary exception-to-invalid-action conversion."""


def resident(model):
    # No implicit CPU/disk dispatch under device_map=auto on a smaller card.
    if any(p.device.type != "cuda" or p.device.index not in (0, None) for p in model.parameters()):
        raise CapacityStop("offload")


@contextmanager
def protect_calls(policy_class, driver):
    """Only in a single isolated L40S child. Always restore both original callables."""
    original_act = policy_class.act
    original_load = driver.load_trainable_model
    checked = None

    def act(policy, observation):
        nonlocal checked
        model = policy._bundle.model
        if checked != id(model):
            resident(model)
            checked = id(model)
        try:
            return original_act(policy, observation)
        except Exception as exc:
            metrics = getattr(policy, "_last_action_metrics", None) or {}
            if type(exc).__name__ == "PromptLimitError" and metrics.get("prompt_limit_reason") == "device_memory":
                raise CapacityStop("cuda_oom") from exc
            issue = reason(exc)
            if issue:
                raise CapacityStop(issue) from exc
            raise

    def load(*args, **kwargs):
        result = original_load(*args, **kwargs)
        resident(result[0])
        return result

    policy_class.act = act
    driver.load_trainable_model = load
    try:
        yield
    finally:
        policy_class.act = original_act
        driver.load_trainable_model = original_load


def failure_path(job, restart):
    return ROOT/"audit"/f"{job}-{restart}.l40s.json"


@contextmanager
def guard(gpu, arm, iteration, operation):
    if gpu is None or not is_l40s(gpu.name):
        yield
        return
    import torch
    from psse_env.minimal.policy import MinimalModelPolicy
    from research.minimal_env import rl_train
    try:
        if (ROOT/"jobs/no-l40s.json").exists():
            raise CapacityStop("disabled")
        if gpu.mem_mib < MIN_MIB:
            raise CapacityStop("vram")
        if not torch.cuda.is_bf16_supported():
            raise CapacityStop("bf16")
        with protect_calls(MinimalModelPolicy, rl_train):
            yield
        print("L40S_COMPLETED", arm, iteration, operation,
              "peak_allocated_mib", torch.cuda.max_memory_allocated()//2**20,
              "peak_reserved_mib", torch.cuda.max_memory_reserved()//2**20, flush=True)
        return
    except CapacityStop as exc:
        issue = str(exc)
    except Exception as exc:
        issue = reason(exc)
        if not issue:
            raise
    check(issue in REASONS,"unrecognized hardware error")
    job = os.environ["SLURM_JOB_ID"]
    restart = os.environ.get("SLURM_RESTART_COUNT","0")
    marker = dict(job=job, restart=restart, arm=arm, iteration=iteration, operation=operation,
                  gpu=gpu.name, uuid=gpu.uuid, mem_mib=gpu.mem_mib, reason=issue)
    save(failure_path(job,restart),marker)
    print("L40S_FALLBACK",marker,flush=True)
    raise SystemExit(EXIT)


def verified(marker, job, restart, arm):
    low, high = RANGES[arm]
    return (marker.get("job")==job and marker.get("restart")==restart and marker.get("arm")==arm
            and is_l40s(marker.get("gpu","")) and marker.get("reason") in REASONS
            and marker.get("operation") in ("update","rollout","evaluate")
            and type(marker.get("iteration")) is int and low <= marker["iteration"] < high)
