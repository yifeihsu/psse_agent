"""Research-only Gemma 4 LoRA continuation entry point.

This keeps the scientifically relevant processor, masking, schema, optimizer,
LoRA, and TRL checks while intentionally omitting release provenance,
attestation, baseline-approval, and checkpoint-promotion policy.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from psse_env.research_models import (
    DEFAULT_RESEARCH_MODEL,
    RESEARCH_MODEL_SPECS,
    ResearchModelSpec,
    assert_adapter_model_compatible,
    get_research_model_spec,
    resolve_research_model_spec,
)

from .collapse_guard import install as install_collapse_guard
from .collator import AssistantOnlyCollator
from .compact_rows import (
    COMPACT_ROWS_ENV,
    CompactRows,
    code_identity,
    compact_rows_key,
    defining_file,
    file_identity,
    gate_cache_of,
    load_compact_rows,
    store_compact_rows,
)
from .gates import GateError, PreparedExample, audit_dataset, load_exact_processor, load_jsonl
from .research_rows import normalize_research_rows
from .smoke import generate_single_tool_call, run_training_smoke
from .windowed_attention import WINDOWED_ATTENTION, register_windowed_attention
from .training import (
    ATTENTION_IMPLEMENTATIONS,
    GRADIENT_CHECKPOINTING_MODES,
    RESEARCH_OPTIMIZERS,
    LoraSettings,
    _records_dataset,
    _restore_trainable_parameters,
    _seed_training_rngs,
    _snapshot_trainable_parameters,
    build_lora_config,
    build_trl_config,
    configure_cuda_runtime,
    detected_cuda_total_mib,
    distributed_context,
    ensure_required_side_inputs,
    infer_required_side_input_names,
    resolve_gradient_checkpointing,
    resolve_language_lora_targets,
    validate_training_seed,
)


RESEARCH_TRAINING_CONTRACT = "research_gemma_lora_training_v1"


@dataclass(frozen=True)
class ResearchTrainerSettings:
    model_name: str
    revision: str
    output_dir: str
    architecture: str | None = None
    max_length: int = 16384
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-5
    epochs: float = 1.0
    max_steps: int = -1
    optimizer: str = "adamw_torch"
    lr_scheduler_type: str = "linear"
    logging_steps: int = 1
    save_steps: int = 8
    eval_steps: int = 8
    eval_strategy: str = "steps"
    save_strategy: str = "steps"
    seed: int = 20260720
    bf16: bool = True
    fp16: bool = False
    load_in_4bit: bool = True
    local_files_only: bool = True
    trust_remote_code: bool = False
    allow_prompt_truncation: bool = True
    report_to: str = "none"
    run_name: str | None = None
    initial_adapter_path: str | None = None
    resume_from_checkpoint: str | bool | None = None
    load_best_model_at_end: bool = False
    metric_for_best_model: str | None = None
    greater_is_better: bool | None = None
    #: Compute the loss from the logits of the supervised span alone (``psse_env.sft.supervised_logits``): the same
    #: loss, without a vocabulary row for every prompt position.  Off by default: every earlier pass ran without it.
    supervised_logits_only: bool = False
    #: Activation checkpointing strategy: ``'on'`` (default, safe on 80-141 GB cards), ``'off'``, or ``'auto'``
    #: (disables checkpointing on cards >= 170,000 MiB such as B200 and enables it on smaller cards).
    gradient_checkpointing: str = "on"
    #: Hardware throughput knobs (off/unset by default to preserve legacy receipts).
    tf32: bool = False
    bf16_full_eval: bool = False
    dataloader_num_workers: int = 0
    attn_implementation: str | None = None
    #: The optimizer's recipe beyond the learning rate.  The defaults are the trainer's own (Adam's second moment
    #: averaged with 0.999, no warm-up), which every pass before SFT-v2.2 ran with.  With 0.999 a parameter whose
    #: gradient has just grown steps several learning rates for hundreds of steps (the SFT-v2.1 pass's saved states
    #: hold steps of 2 to 5); 0.99 bounds it near 2.  The warm-up is that many optimizer steps of a learning rate
    #: rising linearly from zero, before the linear decay over the rest of the pass.
    adam_beta2: float = 0.999
    warmup_steps: int = 0
    #: Publish the saved ``checkpoint-<step>`` with lowest ``eval_loss`` (allows ``save_steps < eval_steps`` when
    #: ``eval_steps % save_steps == 0``, decoupling frequent preemption checkpoints from rarer validation sweeps).
    publish_best_eval_checkpoint: bool = False

    def resolved_model_spec(self) -> ResearchModelSpec:
        try:
            return resolve_research_model_spec(
                model=self.model_name,
                revision=self.revision,
                architecture=self.architecture,
            )
        except ValueError as exc:
            raise GateError(str(exc)) from exc

    def validate(self) -> None:
        spec = self.resolved_model_spec()
        if len(spec.revision) != 40 or any(
            character not in "0123456789abcdefABCDEF" for character in spec.revision
        ):
            raise GateError("Research model revision must be a pinned 40-character commit")
        if self.max_length <= 0 or self.batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise GateError("max_length, batch_size, and gradient accumulation must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise GateError("learning_rate must be finite and positive")
        if not math.isfinite(self.epochs) or self.epochs <= 0:
            raise GateError("epochs must be finite and positive")
        if self.optimizer not in RESEARCH_OPTIMIZERS or self.lr_scheduler_type != "linear":
            raise GateError(
                f"Research training supports optimizer in {RESEARCH_OPTIMIZERS} with a linear scheduler"
            )
        if isinstance(self.adam_beta2, bool) or not isinstance(self.adam_beta2, (int, float)) \
                or not 0.0 < float(self.adam_beta2) < 1.0:
            raise GateError("adam_beta2 must be above 0 and below 1")
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int) or self.warmup_steps < 0:
            raise GateError("warmup_steps must be a whole number of optimizer steps, 0 or more")
        if 0 < self.max_steps <= self.warmup_steps:
            raise GateError("warmup_steps must be fewer than max_steps: the rate would never reach its peak")
        if self.eval_strategy not in {"epoch", "steps"} or self.save_strategy not in {"epoch", "steps"}:
            raise GateError("eval_strategy and save_strategy must be epoch or steps")
        if self.eval_strategy == "steps" and self.eval_steps <= 0:
            raise GateError("eval_steps must be positive")
        if self.save_strategy == "steps" and self.save_steps <= 0:
            raise GateError("save_steps must be positive")
        if self.load_best_model_at_end:
            if self.eval_strategy != self.save_strategy:
                raise GateError(
                    "best-model selection requires matching eval/save strategies"
                )
            if (
                self.eval_strategy == "steps"
                and self.save_steps % self.eval_steps != 0
            ):
                raise GateError(
                    "best-model selection requires save_steps to be a multiple "
                    "of eval_steps"
                )
            if self.metric_for_best_model != "eval_loss":
                raise GateError("research best-model selection requires eval_loss")
            if self.greater_is_better is not False:
                raise GateError(
                    "research eval-loss selection requires greater_is_better=False"
                )
        if self.publish_best_eval_checkpoint:
            if self.eval_strategy != self.save_strategy:
                raise GateError(
                    "publish_best_eval_checkpoint requires matching eval/save strategies"
                )
            if (
                self.eval_strategy == "steps"
                and self.eval_steps % self.save_steps != 0
            ):
                raise GateError(
                    "publish_best_eval_checkpoint requires eval_steps to be a multiple of save_steps"
                )
        if self.bf16 and self.fp16:
            raise GateError("bf16 and fp16 cannot both be enabled")
        if self.report_to not in {"none", "wandb"}:
            raise GateError("report_to must be none or wandb")
        if self.gradient_checkpointing not in GRADIENT_CHECKPOINTING_MODES:
            raise GateError(
                f"gradient_checkpointing must be one of {GRADIENT_CHECKPOINTING_MODES}"
            )
        if self.dataloader_num_workers < 0:
            raise GateError("dataloader_num_workers must be non-negative")
        if (
            self.attn_implementation is not None
            and self.attn_implementation not in ATTENTION_IMPLEMENTATIONS
        ):
            raise GateError(
                f"attn_implementation must be None or one of {ATTENTION_IMPLEMENTATIONS}"
            )
        validate_training_seed(self.seed)
        if self.initial_adapter_path:
            adapter = Path(self.initial_adapter_path).expanduser().resolve(strict=True)
            output = Path(self.output_dir).expanduser().resolve(strict=False)
            if not adapter.is_dir():
                raise GateError(f"Initial adapter is not a directory: {adapter}")
            if adapter == output or adapter in output.parents or output in adapter.parents:
                raise GateError("Output and initial adapter paths must not overlap")
            adapter_config = _validate_adapter_files(adapter)
            try:
                assert_adapter_model_compatible(
                    spec.model_id, adapter_config.get("base_model_name_or_path")
                )
            except ValueError as exc:
                raise GateError(str(exc)) from exc


def _row_root(row: Mapping[str, Any]) -> str:
    metadata = row.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    return str(
        row.get("physical_root_fingerprint")
        or metadata.get("physical_root_fingerprint")
        or ""
    ).strip()


def validate_research_splits(
    train_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not train_rows or not validation_rows:
        raise GateError("Research training and validation splits must both be non-empty")
    roots: dict[str, set[str]] = {"train": set(), "validation": set()}
    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        for index, row in enumerate(rows):
            root = _row_root(row)
            if not root:
                raise GateError(f"{split}[{index}] lacks physical_root_fingerprint")
            roots[split].add(root)
            metadata = row.get("metadata")
            protocol = metadata.get("protocol") if isinstance(metadata, Mapping) else None
            if protocol != "canonical":
                raise GateError(f"{split}[{index}] is not a canonical-protocol SFT row")
    overlap = roots["train"] & roots["validation"]
    if overlap:
        raise GateError(
            "Research train/validation physical roots overlap: "
            + ", ".join(sorted(overlap)[:8])
        )
    return {
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_roots": len(roots["train"]),
        "validation_roots": len(roots["validation"]),
        "overlap": [],
    }


def prepare_research_examples(
    *,
    train_file: str | Path,
    validation_file: str | Path,
    settings: ResearchTrainerSettings,
) -> tuple[Any, list[PreparedExample], list[PreparedExample], dict[str, Any]]:
    settings.validate()
    raw_train_rows = load_jsonl(train_file)
    raw_validation_rows = load_jsonl(validation_file)
    split_report = validate_research_splits(raw_train_rows, raw_validation_rows)
    train_rows, train_normalization = normalize_research_rows(
        raw_train_rows, source_label="train"
    )
    validation_rows, validation_normalization = normalize_research_rows(
        raw_validation_rows, source_label="validation"
    )
    processor, processor_loader = load_exact_processor(
        settings.model_name,
        settings.revision,
        local_files_only=settings.local_files_only,
        trust_remote_code=settings.trust_remote_code,
    )
    if processor_loader != "AutoProcessor":
        raise GateError(
            "Research Gemma training requires AutoProcessor so chat rendering matches inference"
        )
    if not callable(getattr(processor, "apply_chat_template", None)):
        raise GateError("Research Gemma processor lacks apply_chat_template")
    train_audit = audit_dataset(
        train_rows,
        processor,
        max_length=settings.max_length,
        allow_prompt_truncation=settings.allow_prompt_truncation,
        require_current_registry=False,
    )
    validation_audit = audit_dataset(
        validation_rows,
        processor,
        max_length=settings.max_length,
        allow_prompt_truncation=settings.allow_prompt_truncation,
        require_current_registry=False,
    )
    failures = [*train_audit.failures, *validation_audit.failures]
    if failures:
        raise GateError("Research tokenizer/mask/schema gate failed: " + " | ".join(failures))
    return (
        processor,
        train_audit.prepared,
        validation_audit.prepared,
        {
            "processor_loader": processor_loader,
            "splits": split_report,
            "row_normalization": {
                "train": train_normalization,
                "validation": validation_normalization,
            },
            "train": train_audit.to_dict(),
            "validation": validation_audit.to_dict(),
        },
    )


def _canonicalize_module_buffers(model: Any) -> int:
    """Sort every submodule's ``_buffers`` dict by key name in-place.

    Transformers 5.10.4 ``Gemma4*TextRotaryEmbedding`` registers ``{layer_type}_inv_freq`` while iterating over
    ``set(config.layer_types)``.  If two DDP ranks iterate that ``set`` in different orders, PyTorch DDP's positional
    coalesced buffer broadcast overwrites Rank > 0's RoPE frequency tables with mismatched slices.  Sorting ``_buffers``
    before DDP wrapping guarantees deterministic buffer order across all ranks even without ``PYTHONHASHSEED=0``.
    """
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return 0
    reordered = 0
    for submodule in modules():
        buffers = getattr(submodule, "_buffers", None)
        if isinstance(buffers, dict) and len(buffers) > 1:
            keys = list(buffers.keys())
            sorted_keys = sorted(keys)
            if keys != sorted_keys:
                reordered += 1
            ordered = {key: buffers[key] for key in sorted_keys}
            buffers.clear()
            buffers.update(ordered)
    return reordered


def _load_research_base(
    settings: ResearchTrainerSettings,
    *,
    device_map: Any = "auto",
) -> Any:
    spec = settings.resolved_model_spec()
    try:
        import torch
        from transformers import AutoModelForMultimodalLM
    except Exception as exc:  # pragma: no cover - optional live dependencies.
        raise GateError(
            "Research small-model dependencies are unavailable. Install the "
            "research dependency overlay (Transformers >=5.10): "
            f"{exc}"
        ) from exc
    kwargs: dict[str, Any] = {
        "revision": settings.revision,
        "local_files_only": settings.local_files_only,
        "trust_remote_code": settings.trust_remote_code,
        "device_map": device_map,
    }
    if settings.attn_implementation is not None:
        if settings.attn_implementation == WINDOWED_ATTENTION:
            register_windowed_attention()  # a name Transformers does not know until it is registered
        kwargs["attn_implementation"] = settings.attn_implementation
    if settings.load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except Exception as exc:  # pragma: no cover
            raise GateError(f"4-bit QLoRA dependencies are unavailable: {exc}") from exc
        compute_dtype = torch.bfloat16 if settings.bf16 else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        kwargs["dtype"] = compute_dtype
    elif settings.bf16:
        kwargs["dtype"] = torch.bfloat16
    elif settings.fp16:
        kwargs["dtype"] = torch.float16
    try:
        model = AutoModelForMultimodalLM.from_pretrained(settings.model_name, **kwargs)
    except Exception as exc:  # pragma: no cover - live model/cache state.
        raise GateError(
            f"Research Gemma base-model load failed: {type(exc).__name__}: {exc}"
        ) from exc
    observed_architecture = getattr(getattr(model, "config", None), "model_type", None)
    if observed_architecture != spec.architecture:
        raise GateError(
            "Loaded research model architecture mismatch: expected "
            f"{spec.architecture!r}, got {observed_architecture!r}"
        )
    missing = [
        name
        for name in ("generate", "get_input_embeddings")
        if not callable(getattr(model, name, None))
    ]
    if missing:
        raise GateError(
            "Loaded research model lacks required capabilities: " + ", ".join(missing)
        )
    _canonicalize_module_buffers(model)
    return model


def _validate_adapter_files(path: Path) -> dict[str, Any]:
    config_path = path / "adapter_config.json"
    if not config_path.is_file() or not any(
        (path / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise GateError("Warm-start path lacks LoRA adapter config or weights")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise GateError(f"Warm-start adapter config is invalid: {exc}") from exc
    if str(config.get("peft_type") or "").upper() != "LORA":
        raise GateError("Warm-start adapter is not LoRA")
    return config


def _bind_safe_adapter_load_device(
    model: Any,
    *,
    default_torch_device: str = "cpu",
) -> Any:
    """Default ``PeftModel.load_adapter`` to CPU staging so multi-GPU ranks never copy ``cuda:0 -> cuda:k``."""
    load_adapter = getattr(model, "load_adapter", None)
    if not callable(load_adapter) or getattr(load_adapter, "_psse_safe_device_bound", False):
        return model
    try:
        parameters = inspect.signature(load_adapter).parameters
    except (TypeError, ValueError):
        return model
    accepts_torch_device = "torch_device" in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if not accepts_torch_device:
        return model

    @functools.wraps(load_adapter)
    def _safe_load_adapter(*args: Any, **kwargs: Any) -> Any:
        # Bound PeftModel.load_adapter(model_id, adapter_name, is_trainable=False, torch_device=None, ...)
        if len(args) >= 4:
            if args[3] is None:
                args = (*args[:3], default_torch_device, *args[4:])
        elif kwargs.get("torch_device") is None:
            kwargs = dict(kwargs)
            kwargs["torch_device"] = default_torch_device
        return load_adapter(*args, **kwargs)

    _safe_load_adapter._psse_safe_device_bound = True  # type: ignore[attr-defined]
    model.load_adapter = _safe_load_adapter
    return model


def _peft_safe_load_kwargs(callable_obj: Any, *, enabled: bool) -> dict[str, Any]:
    if not enabled:
        return {}
    try:
        parameters = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return {}
    if "torch_device" in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        return {"torch_device": "cpu"}
    return {}


def attach_research_adapter(
    model: Any,
    *,
    settings: ResearchTrainerSettings,
    lora: LoraSettings,
    use_gradient_checkpointing: bool = True,
    gpu_total_mib: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    try:
        from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
    except Exception as exc:  # pragma: no cover
        raise GateError(f"PEFT training dependencies are unavailable: {exc}") from exc
    if settings.load_in_4bit:
        kbit_params = inspect.signature(prepare_model_for_kbit_training).parameters
        kbit_kwargs: dict[str, Any] = {}
        if "use_gradient_checkpointing" in kbit_params:
            kbit_kwargs["use_gradient_checkpointing"] = use_gradient_checkpointing
        if use_gradient_checkpointing and "gradient_checkpointing_kwargs" in kbit_params:
            kbit_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        model = prepare_model_for_kbit_training(model, **kbit_kwargs)
    if not use_gradient_checkpointing:
        if callable(getattr(model, "gradient_checkpointing_disable", None)):
            model.gradient_checkpointing_disable()
    elif not settings.load_in_4bit:
        gc_enable = getattr(model, "gradient_checkpointing_enable", None)
        if callable(gc_enable):
            if "gradient_checkpointing_kwargs" in inspect.signature(gc_enable).parameters:
                gc_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                gc_enable()
        if callable(getattr(model, "enable_input_require_grads", None)):
            model.enable_input_require_grads()
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "use_cache"):
        config.use_cache = False
    if settings.initial_adapter_path:
        path = Path(settings.initial_adapter_path).expanduser().resolve(strict=True)
        adapter_config = _validate_adapter_files(path)
        try:
            _, _, world_size = distributed_context()
            model = PeftModel.from_pretrained(
                model,
                str(path),
                is_trainable=True,
                local_files_only=settings.local_files_only,
                **_peft_safe_load_kwargs(PeftModel.from_pretrained, enabled=world_size > 1),
            )
        except Exception as exc:  # pragma: no cover - live adapter state.
            raise GateError(
                f"Research warm-start adapter failed to load: {type(exc).__name__}: {exc}"
            ) from exc
        attachment = {
            "mode": "warm_start",
            "adapter_path": str(path),
            "adapter_recorded_base": adapter_config.get("base_model_name_or_path"),
            "tree_digest_enforced": False,
        }
    else:
        targets = resolve_language_lora_targets(model, lora.target_modules)
        scoped = LoraSettings(
            rank=lora.rank,
            alpha=lora.alpha,
            dropout=lora.dropout,
            target_modules=targets,
        )
        model = get_peft_model(model, build_lora_config(scoped))
        attachment = {"mode": "cold_start", "target_modules": list(targets)}
    _bind_safe_adapter_load_device(model, default_torch_device="cpu")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise GateError("Research adapter has no trainable parameters")
    attachment["trainable_parameter_tensors"] = len(trainable)
    attachment["gradient_checkpointing"] = bool(use_gradient_checkpointing)
    if gpu_total_mib is not None:
        attachment["gpu_total_mib"] = int(gpu_total_mib)
    return model, attachment


def _changed_trainable_parameters(model: Any, before: Mapping[str, Any]) -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        raise GateError(f"torch is unavailable for adapter-delta validation: {exc}") from exc
    current = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if set(current) != set(before):
        raise GateError("Trainable parameter names changed during research training")
    changed_tensors = 0
    changed_elements = 0
    squared_delta = 0.0
    for name, parameter in current.items():
        observed = parameter.detach().cpu()
        reference = before[name]
        if not torch.equal(observed, reference):
            changed_tensors += 1
            changed_elements += int(observed.numel())
            delta = observed.float() - reference.float()
            squared_delta += float((delta * delta).sum().item())
    report = {
        "changed_tensors": changed_tensors,
        "changed_elements": changed_elements,
        "delta_l2": math.sqrt(squared_delta),
    }
    if changed_tensors == 0:
        raise GateError("TRL completed without changing any trainable adapter tensor")
    return report


def _reload_saved_adapter(
    settings: ResearchTrainerSettings,
    processor: Any,
    output: Path,
    canary_examples: Sequence[PreparedExample],
    *,
    canary_count: int,
    canary_pool: int | None = None,
    device_map: Any = "auto",
) -> dict[str, Any]:
    """Reconstruct the saved adapter on a fresh base-model instance."""

    report: dict[str, Any] = {
        "adapter_reloaded": False,
        "fresh_base_reconstructed": False,
        "canary_mode": "parseable_single_tool_call_after_reload",
        "canaries_requested": int(canary_count),
        "canaries_selected": 0,
        "generation_canary_pass": False,
        "canaries": [],
    }
    if canary_pool is not None:
        report["canary_pool"] = max(int(canary_count), int(canary_pool))
    model: Any | None = None
    base: Any | None = None
    try:
        from peft import PeftModel

        base = _load_research_base(settings, device_map=device_map)
        report["fresh_base_reconstructed"] = True
        _, _, world_size = distributed_context()
        model = PeftModel.from_pretrained(
            base,
            str(output),
            is_trainable=False,
            local_files_only=settings.local_files_only,
            **_peft_safe_load_kwargs(
                PeftModel.from_pretrained,
                enabled=world_size > 1 or device_map != "auto",
            ),
        )
        peft_config = getattr(model, "peft_config", None)
        if not isinstance(peft_config, Mapping) or not peft_config:
            raise GateError("Saved adapter was not registered on the fresh base")
        model.eval()
        report["adapter_reloaded"] = True
        pool_limit = (
            max(int(canary_count), int(canary_pool))
            if canary_pool is not None
            else int(canary_count)
        )
        selected = [
            example for example in canary_examples if example.expected_tool_call is not None
        ][:pool_limit]
        if selected and all(isinstance(item, PreparedExample) for item in selected):
            required_side_inputs = infer_required_side_input_names(
                base, processor, settings.model_name
            )
            if required_side_inputs:
                selected = ensure_required_side_inputs(selected, required_side_inputs)
        report["canaries_selected"] = len(selected)
        passed_so_far = 0
        for index, example in enumerate(selected):
            expected = example.expected_tool_call
            try:
                parsed = generate_single_tool_call(
                    model,
                    processor,
                    example,
                )
                passed_so_far += 1
                report["canaries"].append(
                    {
                        "index": index,
                        "passed": True,
                        "generated_tool": parsed.name,
                        "generated_arguments": dict(parsed.arguments),
                        "expected_tool": expected.name if expected is not None else None,
                        "expected_arguments": (
                            dict(expected.arguments) if expected is not None else None
                        ),
                        "target_tool_match": bool(
                            expected is not None and parsed.name == expected.name
                        ),
                        "exact_action_match": parsed == expected,
                    }
                )
                if canary_pool is not None and passed_so_far >= int(canary_count):
                    break
            except Exception as exc:
                report["canaries"].append(
                    {
                        "index": index,
                        "passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    except Exception as exc:  # Preserve a usable adapter after any ordinary API failure.
        report["reload_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if model is not None:
            del model
        if base is not None:
            del base
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    report["canaries_passed"] = sum(row.get("passed") is True for row in report["canaries"])
    report["generation_canary_pass"] = (
        report["adapter_reloaded"] is True
        and report["canaries_requested"] > 0
        and report["canaries_selected"] >= report["canaries_requested"]
        and report["canaries_passed"] >= report["canaries_requested"]
    )
    return report


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _completed_adapter_settings(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return settings that must still match after training has completed."""
    comparable = dict(value)
    # Resume selection controls how Trainer reaches the completed adapter.  It is
    # no longer scientifically relevant once the atomically published lora/ tree
    # exists, and can legitimately differ on a Slurm requeue that only finalizes
    # reload/report artifacts.
    comparable.pop("resume_from_checkpoint", None)
    # Activation checkpointing and runtime throughput flags do not alter saved-adapter
    # validity across preemption requeues or legacy stage files.
    comparable.pop("gradient_checkpointing", None)
    for runtime_key in (
        "tf32",
        "bf16_full_eval",
        "dataloader_num_workers",
        "attn_implementation",
    ):
        comparable.pop(runtime_key, None)
    # These fields were added after the first mini-BC0 artifact. Missing fields
    # and their disabled defaults are equivalent for saved-adapter finalization.
    if comparable.get("load_best_model_at_end") is False:
        comparable.pop("load_best_model_at_end", None)
    if comparable.get("metric_for_best_model") is None:
        comparable.pop("metric_for_best_model", None)
    if comparable.get("greater_is_better") is None:
        comparable.pop("greater_is_better", None)
    if comparable.get("publish_best_eval_checkpoint") is False:
        comparable.pop("publish_best_eval_checkpoint", None)
    # The recipe fields of SFT-v2.2: a run made before them was made with these defaults.
    if comparable.get("adam_beta2") == 0.999:
        comparable.pop("adam_beta2", None)
    if comparable.get("warmup_steps") == 0:
        comparable.pop("warmup_steps", None)
    return _jsonable(comparable)


def _find_best_eval_checkpoint(
    output_dir: Path, log_history: Sequence[Mapping[str, Any]] | None
) -> tuple[Path, int, float] | None:
    """Return ``(checkpoint_dir, step, eval_loss)`` for the lowest-``eval_loss`` saved checkpoint on disk."""
    entries: list[tuple[float, int, Path]] = []
    history = list(log_history or [])
    if not history and (output_dir / "trainer_state.json").is_file():
        try:
            history = list(
                json.loads((output_dir / "trainer_state.json").read_text(encoding="utf-8")).get("log_history") or []
            )
        except Exception:
            history = []
    for item in history:
        if not isinstance(item, Mapping) or "eval_loss" not in item:
            continue
        loss = item.get("eval_loss")
        step = item.get("step")
        if (
            isinstance(loss, bool)
            or not isinstance(loss, (int, float))
            or not math.isfinite(float(loss))
            or isinstance(step, bool)
            or not isinstance(step, int)
            or step <= 0
        ):
            continue
        ckpt = output_dir / f"checkpoint-{step}"
        if not ckpt.is_dir():
            continue
        try:
            _validate_adapter_files(ckpt)
        except GateError:
            continue
        entries.append((float(loss), int(step), ckpt))
    if not entries:
        return None
    # Lowest eval_loss wins; break ties in favor of the later step.
    best_loss, neg_step, best_ckpt = min((loss, -step, ckpt) for loss, step, ckpt in entries)
    return best_ckpt, -neg_step, best_loss


def _comparable_data_report(payload: Mapping[str, Any]) -> Any:
    """Strip transient row-gate cache hit/timing fields while keeping cache keys and dataset digests intact."""
    comparable = dict(payload)
    gate_cache = comparable.get("row_gate_cache")
    if isinstance(gate_cache, Mapping):
        cleaned = dict(gate_cache)
        cleaned.pop("hit", None)
        cleaned.pop("seconds", None)
        comparable["row_gate_cache"] = cleaned
    return _jsonable(comparable)


def _write_report(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _teardown_distributed_if_needed() -> None:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    except Exception:
        pass


def _process_memory_snapshot() -> dict[str, Any]:
    """Best-effort Linux process RSS/HWM and cgroup v2 memory readings in GiB."""
    snapshot: dict[str, Any] = {}
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith(("VmRSS:", "VmHWM:")):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        key = "vm_rss_gib" if line.startswith("VmRSS:") else "vm_hwm_gib"
                        snapshot[key] = round(int(parts[1]) / (1024.0 * 1024.0), 4)
        except OSError:
            pass
    cgroup_proc = Path("/proc/self/cgroup")
    if cgroup_proc.is_file():
        try:
            rel_path = ""
            for line in cgroup_proc.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("0::"):
                    rel_path = line.split("0::", 1)[1].strip().lstrip("/")
                    break
            cg_dir = Path("/sys/fs/cgroup") / rel_path if rel_path else Path("/sys/fs/cgroup")
            for fname, key in (("memory.current", "cgroup_current_gib"), ("memory.peak", "cgroup_peak_gib")):
                fpath = cg_dir / fname
                if fpath.is_file():
                    raw = fpath.read_text(encoding="utf-8", errors="ignore").strip()
                    if raw.isdigit():
                        snapshot[key] = round(int(raw) / float(1 << 30), 4)
        except OSError:
            pass
    return snapshot


def _clean_trainable_param_name(name: str) -> str:
    cleaned = str(name)
    while cleaned.startswith("module."):
        cleaned = cleaned[len("module.") :]
    return cleaned


def _trainable_lora_digest(model: Any) -> dict[str, Any]:
    """Compute a deterministic SHA-256 and summary over all trainable adapter tensors on a rank."""
    try:
        import torch
    except Exception:
        return {"available": False}
    named = getattr(model, "named_parameters", None)
    if not callable(named):
        return {"available": False}
    items: list[tuple[str, Any]] = []
    for raw_name, parameter in named():
        if getattr(parameter, "requires_grad", False) and hasattr(parameter, "detach"):
            items.append((_clean_trainable_param_name(raw_name), parameter))
    items.sort(key=lambda pair: pair[0])
    if not items:
        return {"available": False, "tensor_count": 0}
    hasher = hashlib.sha256()
    squared_l2 = 0.0
    nonzero_lora_b = 0
    nonfinite_tensors = 0
    dtypes: set[str] = set()
    devices: set[str] = set()
    for clean_name, parameter in items:
        detached = parameter.detach()
        dtypes.add(str(detached.dtype))
        devices.add(str(detached.device))
        cpu_f32 = detached.to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(cpu_f32).all()):
            nonfinite_tensors += 1
        norm_sq = float((cpu_f32 * cpu_f32).sum().item())
        squared_l2 += norm_sq
        if "lora_B" in clean_name and norm_sq > 0.0:
            nonzero_lora_b += 1
        hasher.update(clean_name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(tuple(cpu_f32.shape)).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(cpu_f32.numpy().tobytes())
    return {
        "available": True,
        "sha256": hasher.hexdigest(),
        "tensor_count": len(items),
        "nonzero_lora_b_tensors": nonzero_lora_b,
        "nonfinite_tensors": nonfinite_tensors,
        "l2_norm": round(math.sqrt(squared_l2), 8),
        "dtypes": sorted(dtypes),
        "devices": sorted(devices),
    }


def _model_buffers_digest(model: Any) -> dict[str, Any]:
    """Compute a deterministic SHA-256 and ordered name/shape summary over all registered buffers (e.g., RoPE inv_freq)."""
    try:
        import torch
    except Exception:
        return {"available": False}
    named_buffers = getattr(model, "named_buffers", None)
    if not callable(named_buffers):
        return {"available": False}
    ordered_items: list[tuple[str, Any]] = []
    for raw_name, buffer in named_buffers():
        if buffer is not None and hasattr(buffer, "detach"):
            ordered_items.append((_clean_trainable_param_name(raw_name), buffer))
    if not ordered_items:
        return {"available": True, "buffer_count": 0, "sha256": hashlib.sha256(b"").hexdigest(), "ordered_names": []}
    pos_hasher = hashlib.sha256()
    named_hasher = hashlib.sha256()
    nonfinite_buffers = 0
    ordered_summary: list[str] = []
    for clean_name, buffer in ordered_items:
        detached = buffer.detach()
        cpu_f32 = detached.to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(cpu_f32).all()):
            nonfinite_buffers += 1
        shape_str = str(tuple(cpu_f32.shape))
        ordered_summary.append(f"{clean_name}:{shape_str}:nz={int((cpu_f32 != 0).sum().item())}")
        pos_hasher.update(clean_name.encode("utf-8") + b"\0" + shape_str.encode("utf-8") + b"\0" + cpu_f32.numpy().tobytes())
    for clean_name, buffer in sorted(ordered_items, key=lambda pair: pair[0]):
        cpu_f32 = buffer.detach().to(device="cpu", dtype=torch.float32).contiguous()
        shape_str = str(tuple(cpu_f32.shape))
        named_hasher.update(clean_name.encode("utf-8") + b"\0" + shape_str.encode("utf-8") + b"\0" + cpu_f32.numpy().tobytes())
    return {
        "available": True,
        "buffer_count": len(ordered_items),
        "positional_sha256": pos_hasher.hexdigest(),
        "named_sha256": named_hasher.hexdigest(),
        "nonfinite_buffers": nonfinite_buffers,
        "ordered_buffers": ordered_summary[:16],
    }


def _install_resume_save_interval(trainer: Any) -> None:
    """Let opted-in cells change save and validation frequency without editing an existing checkpoint."""
    save_from_args = os.environ.get("PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS") == "1"
    eval_from_args = os.environ.get("PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS") == "1"
    if not (save_from_args or eval_from_args):
        return
    from transformers import TrainerCallback

    class _ResumeSaveInterval(TrainerCallback):
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            # Trainer can restore save_steps and eval_steps from trainer_state.json after computing
            # them from the CLI. All ranks must agree on each save, including their RNG files, and
            # on each validation.
            if save_from_args:
                state.save_steps = args.save_steps
            requested_eval = getattr(args, "eval_steps", None)
            if eval_from_args and requested_eval:
                state.eval_steps = requested_eval

    trainer.add_callback(_ResumeSaveInterval())


STOP_AFTER_STEP_ENV = "PSSE_SFT_STOP_AFTER_STEP"


def _install_stop_after_step(trainer: Any) -> int | None:
    """Let a cell end a pass at a step before its last (a pilot that is the opening of a whole pass).

    With ``PSSE_SFT_STOP_AFTER_STEP`` naming a step, training stops once that step is done, with a checkpoint
    saved at it.  The learning-rate schedule is not touched: it is still laid out over the whole pass, so the
    stopped run is that pass's first steps, and a later start without the variable goes on from the checkpoint.
    Every rank reads the same variable and stops at the same step.  Returns the step, or ``None`` when unset.
    """
    raw = os.environ.get(STOP_AFTER_STEP_ENV, "").strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise GateError(f"{STOP_AFTER_STEP_ENV} must be a positive step number, got {raw!r}")
    stop_step = int(raw)
    from transformers import TrainerCallback

    class _StopAfterStep(TrainerCallback):
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if state.global_step >= stop_step:  # resumed at or past the step: there is nothing left to train
                control.should_training_stop = True

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if state.global_step >= stop_step:
                control.should_save = True
                control.should_training_stop = True

    trainer.add_callback(_StopAfterStep())
    return stop_step


def _install_rank_telemetry(
    trainer: Any,
    *,
    model: Any,
    output_dir: Path,
    rank: int,
    local_rank: int,
    world_size: int,
    memory_phases: Mapping[str, Any],
    max_logged_micro_batches: int = 16,
) -> tuple[dict[str, Any], Path]:
    """Record per-rank LoRA digests (pre/post DDP), early batch fingerprints, optimizer state, and RSS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = output_dir / f"rank_{rank}_telemetry.json"
    telemetry: dict[str, Any] = {
        "rank": int(rank),
        "local_rank": int(local_rank),
        "world_size": int(world_size),
        "pid": os.getpid(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "pre_ddp_buffers": _model_buffers_digest(model),
        "memory_phases": dict(memory_phases),
        "micro_batches": [],
    }

    def _flush() -> None:
        try:
            _write_report(telemetry_path, telemetry)
        except Exception:
            pass

    load_ckpt = getattr(trainer, "_load_from_checkpoint", None)
    if callable(load_ckpt):

        @functools.wraps(load_ckpt)
        def _tracked_load_from_checkpoint(*args: Any, **kwargs: Any) -> Any:
            out = load_ckpt(*args, **kwargs)
            telemetry["after_load_from_checkpoint"] = {
                "checkpoint": str(args[0]) if args else str(kwargs.get("resume_from_checkpoint")),
                "lora": _trainable_lora_digest(model),
                "memory": _process_memory_snapshot(),
            }
            _flush()
            return out

        trainer._load_from_checkpoint = _tracked_load_from_checkpoint

    train_step = getattr(trainer, "training_step", None)
    if callable(train_step):

        @functools.wraps(train_step)
        def _tracked_training_step(*args: Any, **kwargs: Any) -> Any:
            if len(telemetry["micro_batches"]) >= max_logged_micro_batches:
                return train_step(*args, **kwargs)
            batch_inputs = args[1] if len(args) >= 2 else kwargs.get("inputs")
            entry: dict[str, Any] = {
                "index": len(telemetry["micro_batches"]),
                "global_step_before": int(getattr(getattr(trainer, "state", None), "global_step", 0)),
            }
            try:
                import torch

                if isinstance(batch_inputs, Mapping) and "input_ids" in batch_inputs:
                    ids_cpu = batch_inputs["input_ids"].detach().to(device="cpu", dtype=torch.int64).contiguous()
                    entry["shape"] = list(ids_cpu.shape)
                    entry["seq_len"] = int(ids_cpu.shape[-1]) if ids_cpu.ndim >= 1 else 0
                    entry["input_ids_sha256"] = hashlib.sha256(ids_cpu.numpy().tobytes()).hexdigest()
                if isinstance(batch_inputs, Mapping) and "labels" in batch_inputs:
                    lbl_cpu = batch_inputs["labels"].detach().to(device="cpu")
                    entry["supervised_tokens"] = int((lbl_cpu != -100).sum().item())
            except Exception as exc:
                entry["input_inspect_error"] = f"{type(exc).__name__}: {exc}"
            loss = train_step(*args, **kwargs)
            try:
                entry["local_loss_scaled"] = round(float(loss.detach().cpu().item()), 8)
            except Exception:
                pass
            telemetry["micro_batches"].append(entry)
            count = len(telemetry["micro_batches"])
            if count in {1, 2, 4, 8, max_logged_micro_batches}:
                telemetry["memory_phases"][f"after_micro_batch_{count}"] = _process_memory_snapshot()
                _flush()
            return loss

        trainer.training_step = _tracked_training_step

    add_callback = getattr(trainer, "add_callback", None)
    if callable(add_callback):
        try:
            from transformers import TrainerCallback

            class _RankTelemetryCallback(TrainerCallback):
                def on_train_begin(self, _args: Any, state: Any, _control: Any, **_kw: Any) -> None:
                    live_model = getattr(trainer, "model_wrapped", None) or getattr(trainer, "model", None) or model
                    opt = getattr(trainer, "optimizer", None)
                    opt_state = getattr(opt, "state", {}) if opt is not None else {}
                    step_values: set[float] = set()
                    if isinstance(opt_state, Mapping):
                        for item in opt_state.values():
                            if isinstance(item, Mapping) and "step" in item:
                                raw_step = item["step"]
                                val = float(raw_step.detach().cpu().item()) if hasattr(raw_step, "detach") else float(raw_step)
                                step_values.add(val)
                    telemetry["on_train_begin"] = {
                        "global_step": int(getattr(state, "global_step", 0)),
                        "lora": _trainable_lora_digest(live_model),
                        "buffers": _model_buffers_digest(live_model),
                        "optimizer_state_count": len(opt_state) if isinstance(opt_state, Mapping) else 0,
                        "optimizer_steps": sorted(step_values)[:4],
                        "memory": _process_memory_snapshot(),
                    }
                    _flush()

                def on_train_end(self, _args: Any, state: Any, _control: Any, **_kw: Any) -> None:
                    live_model = getattr(trainer, "model_wrapped", None) or getattr(trainer, "model", None) or model
                    telemetry["on_train_end"] = {
                        "global_step": int(getattr(state, "global_step", 0)),
                        "lora": _trainable_lora_digest(live_model),
                        "memory": _process_memory_snapshot(),
                    }
                    _flush()

            add_callback(_RankTelemetryCallback())
        except Exception:
            pass

    _flush()
    return telemetry, telemetry_path


@contextlib.contextmanager
def _serialized_local_row_preparation(output_dir: Path, *, world_size: int):
    """Serialize row-cache unpickling + compact Arrow conversion across local DDP ranks to cap host RAM."""
    if world_size <= 1:
        yield
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows local tests
        yield
        return
    lock_path = output_dir / ".row_prep.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _select_retained_train_examples(
    train_examples: Sequence[PreparedExample],
    validation_examples: Sequence[PreparedExample],
    *,
    batch_size: int,
    smoke_steps: int,
    reload_canaries: int,
) -> tuple[list[PreparedExample], list[PreparedExample]]:
    smoke_count = max(8, int(batch_size) * int(smoke_steps))
    smoke_slice = list(train_examples[:smoke_count])
    canary_slice = list(smoke_slice)
    val_canaries = sum(1 for ex in validation_examples if ex.expected_tool_call is not None)
    needed_from_train = max(0, int(reload_canaries) - val_canaries)
    have_in_train = sum(1 for ex in canary_slice if ex.expected_tool_call is not None)
    if have_in_train < needed_from_train:
        seen = {id(ex) for ex in canary_slice}
        for ex in train_examples[smoke_count:]:
            if ex.expected_tool_call is not None and id(ex) not in seen:
                canary_slice.append(ex)
                seen.add(id(ex))
                have_in_train += 1
                if have_in_train >= needed_from_train:
                    break
    return smoke_slice, canary_slice


def _load_research_processor(settings: ResearchTrainerSettings) -> Any:
    """The processor alone, with the checks row preparation makes on it."""
    processor, processor_loader = load_exact_processor(
        settings.model_name,
        settings.revision,
        local_files_only=settings.local_files_only,
        trust_remote_code=settings.trust_remote_code,
    )
    if processor_loader != "AutoProcessor":
        raise GateError(
            "Research Gemma training requires AutoProcessor so chat rendering matches inference"
        )
    if not callable(getattr(processor, "apply_chat_template", None)):
        raise GateError("Research Gemma processor lacks apply_chat_template")
    return processor


@dataclass(frozen=True)
class _CompactRowsPlan:
    """Where a start's compact rows are kept, and all of their key but the state of the gate's cache file."""

    root: Path
    gate_file: Path
    material: Mapping[str, Any]

    def gate_state(self) -> list[int] | None:
        """Size and modification time of the gate's cache file as it is now; None while there is none."""
        return file_identity(self.gate_file)

    def key(self, state: list[int] | None = None) -> str | None:
        """The key for a state of the gate's cache file, the one it is in now unless one is given.

        None while there is no such file; never an error.
        """
        identity = self.gate_state() if state is None else state
        if identity is None:
            return None
        try:
            return compact_rows_key(**self.material, gate_file=identity)
        except Exception as exc:
            print(f"[compact rows] not used ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
            return None


def _compact_rows_plan(
    *,
    train_file: str | Path,
    validation_file: str | Path,
    settings: ResearchTrainerSettings,
    smoke_steps: int,
    reload_canaries: int,
) -> _CompactRowsPlan | None:
    """Where this start's compact rows are kept and what their key is made of; None when they are not used.

    They are used when a directory is named (PSSE_SFT_COMPACT_ROW_CACHE) and the installed row
    preparation keeps a gate cache (an entry point such as research/minimal_env/train_sft.py installs
    one).  The key then names the gate's own key (the row files, the gate's settings and code), the
    state of the gate's cache file, the rows kept as objects, and the code the tables come from: this
    store, the row objects' module, the files that hold the installed preparation, and the two
    functions that select and convert the rows.  If any of that cannot be read, no compact rows are used.
    """
    target = os.environ.get(COMPACT_ROWS_ENV)
    if not target:
        return None
    try:
        gate = gate_cache_of(prepare_research_examples)
        if gate is None:
            raise LookupError("the installed row preparation keeps no gate cache for them to follow")
        gate_key_of, gate_file = gate
        sft = Path(__file__).resolve().parent
        installed = (prepare_research_examples, normalize_research_rows, validate_research_splits)
        code = code_identity(
            files=[sft / "compact_rows.py", sft / "gates.py", *(defining_file(item) for item in installed)],
            functions=[_records_dataset, _select_retained_train_examples],
        )
        material = {
            "gate_key": str(gate_key_of(train_file, validation_file, settings)),
            "settings": settings,
            "selection": {
                "batch_size": int(settings.batch_size),
                "smoke_steps": int(smoke_steps),
                "reload_canaries": int(reload_canaries),
            },
            "code": code,
        }
        compact_rows_key(**material, gate_file=[0, 0])  # what the key is made of can be put together
        plan = _CompactRowsPlan(root=Path(target).expanduser(), gate_file=gate_file, material=material)
    except Exception as exc:
        print(
            f"[compact rows] not used ({type(exc).__name__}: {exc}); building the rows",
            file=sys.stderr,
            flush=True,
        )
        return None
    return plan


def _keep_built_rows(
    plan: _CompactRowsPlan, rows: CompactRows, *, gate_before: list[int] | None, gate_after: list[int] | None
) -> None:
    """Keep the rows this start built, if the gate's cache file they came from is known for certain.

    A preparation that took the rows from its cache read the file as it was before; one that gated the
    rows itself wrote the file.  In both cases the file must not have been written again since (by
    another process that gated the rows anew), or these rows would be kept under the newer file's key
    and outlive it.  `gate_before` and `gate_after` are the file's state around the preparation.
    """
    gate_cache = rows.data_report.get("row_gate_cache")
    gated_here = isinstance(gate_cache, Mapping) and gate_cache.get("hit") is False
    unchanged = gate_after is not None and plan.gate_state() == gate_after
    if not unchanged or (not gated_here and gate_before != gate_after):
        print(
            "[compact rows] not kept: the row gate's cache file was written again while this start prepared its rows",
            file=sys.stderr,
            flush=True,
        )
        return
    key = plan.key(gate_after)
    if key is not None:
        store_compact_rows(plan.root, key, rows)


def _prepare_training_rows(
    *,
    train_file: str | Path,
    validation_file: str | Path,
    settings: ResearchTrainerSettings,
    output_dir: Path,
    world_size: int,
    smoke_steps: int,
    reload_canaries: int,
    build_datasets: bool,
    memory_phases: dict[str, Any],
) -> tuple[Any, CompactRows]:
    """The processor and this start's rows: memory-mapped when a start has kept them, built and kept otherwise.

    Building is serialized across the ranks of a node (it holds every row as Python objects).  The first
    rank through keeps what it built, so the others, and every later start, read it from disk instead.
    """
    plan = _compact_rows_plan(
        train_file=train_file,
        validation_file=validation_file,
        settings=settings,
        smoke_steps=smoke_steps,
        reload_canaries=reload_canaries,
    )
    started = time.perf_counter()

    def kept_rows() -> CompactRows | None:
        key = plan.key() if plan is not None else None
        if key is None:
            return None
        kept = load_compact_rows(plan.root, key)
        if kept is not None and not build_datasets:
            kept.train_dataset = kept.eval_dataset = None
        return kept

    rows = kept_rows()
    if rows is None:
        with _serialized_local_row_preparation(output_dir, world_size=world_size):
            # Another rank may have kept them while this one waited for its turn.
            rows = kept_rows()
            if rows is None:
                gate_before = plan.gate_state() if plan is not None else None
                processor, train_examples, validation_examples, data_report = prepare_research_examples(
                    train_file=train_file,
                    validation_file=validation_file,
                    settings=settings,
                )
                gate_after = plan.gate_state() if plan is not None else None
                memory_phases["after_row_cache_load"] = _process_memory_snapshot()
                smoke_train_examples, canary_train_examples = _select_retained_train_examples(
                    train_examples,
                    validation_examples,
                    batch_size=settings.batch_size,
                    smoke_steps=smoke_steps,
                    reload_canaries=reload_canaries,
                )
                train_dataset = eval_dataset = None
                if build_datasets:
                    train_dataset = _records_dataset(train_examples, compact=True, consume=True)
                    eval_dataset = _records_dataset(validation_examples, compact=True, consume=False)
                del train_examples
                gc.collect()
                memory_phases["after_arrow_compact_gc"] = _process_memory_snapshot()
                rows = CompactRows(
                    train_dataset=train_dataset,
                    eval_dataset=eval_dataset,
                    smoke_train_examples=smoke_train_examples,
                    canary_train_examples=canary_train_examples,
                    validation_examples=validation_examples,
                    data_report=data_report,
                )
                if plan is not None and build_datasets:
                    _keep_built_rows(plan, rows, gate_before=gate_before, gate_after=gate_after)
                return processor, rows
    processor = _load_research_processor(settings)
    gate_cache = rows.data_report.get("row_gate_cache")
    if isinstance(gate_cache, Mapping):
        # This start's own reading; the key is the gate's and stays as it was.
        rows.data_report["row_gate_cache"] = {
            **gate_cache,
            "hit": True,
            "seconds": round(time.perf_counter() - started, 1),
        }
    snapshot = _process_memory_snapshot()
    memory_phases["after_row_cache_load"] = snapshot
    memory_phases["after_arrow_compact_gc"] = snapshot
    return processor, rows


def run_research_training(
    *,
    train_file: str | Path,
    validation_file: str | Path,
    settings: ResearchTrainerSettings,
    lora: LoraSettings = LoraSettings(),
    smoke_steps: int = 1,
    reload_canaries: int = 1,
    reload_canary_pool: int | None = None,
) -> dict[str, Any]:
    settings.validate()
    rank, local_rank, world_size = distributed_context()
    cuda_runtime = configure_cuda_runtime(
        local_rank=local_rank,
        world_size=world_size,
        tf32=settings.tf32,
    )
    reload_device_map: Any = {"": f"cuda:{local_rank}"} if world_size > 1 else "auto"
    model_selection = asdict(settings.resolved_model_spec())
    if smoke_steps <= 0 or reload_canaries <= 0:
        raise ValueError("smoke_steps and reload_canaries must be positive")
    if reload_canary_pool is not None and reload_canary_pool < reload_canaries:
        raise ValueError("reload_canary_pool must be >= reload_canaries when specified")
    effective_canary_need = max(reload_canaries, reload_canary_pool or 0)
    output_dir = Path(settings.output_dir).expanduser().resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    adapter_output = output_dir / "lora"
    if adapter_output.exists() and rank != 0:
        _teardown_distributed_if_needed()
        return {
            "passed": True,
            "resumed_saved_adapter_finalization": True,
            "distributed_worker_rank": rank,
            "world_size": world_size,
        }
    inputs = {
        "train": str(Path(train_file).expanduser().resolve()),
        "validation": str(Path(validation_file).expanduser().resolve()),
    }

    memory_phases: dict[str, Any] = {"startup": _process_memory_snapshot()}
    processor, prepared_rows = _prepare_training_rows(
        train_file=train_file,
        validation_file=validation_file,
        settings=settings,
        output_dir=output_dir,
        world_size=world_size,
        smoke_steps=smoke_steps,
        reload_canaries=effective_canary_need,
        build_datasets=not adapter_output.exists(),
        memory_phases=memory_phases,
    )
    train_dataset = prepared_rows.train_dataset
    eval_dataset = prepared_rows.eval_dataset
    smoke_train_examples = prepared_rows.smoke_train_examples
    canary_train_examples = prepared_rows.canary_train_examples
    validation_examples = prepared_rows.validation_examples
    data_report = prepared_rows.data_report

    training_stage_path = output_dir / "training_stage.json"
    if adapter_output.exists():
        completion_errors: list[str] = []
        try:
            saved_adapter_config = _validate_adapter_files(adapter_output)
            recorded_base = str(
                saved_adapter_config.get("base_model_name_or_path") or ""
            )
            if recorded_base and recorded_base != settings.model_name:
                completion_errors.append("saved_adapter_base_model_mismatch")
        except Exception as exc:
            completion_errors.append(f"saved_adapter_invalid:{type(exc).__name__}:{exc}")
        training_stage: dict[str, Any] = {}
        if training_stage_path.is_file():
            try:
                loaded_stage = json.loads(training_stage_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_stage, Mapping):
                    raise ValueError("training_stage.json is not an object")
                training_stage = dict(loaded_stage)
            except Exception as exc:
                completion_errors.append(
                    f"training_stage_invalid:{type(exc).__name__}:{exc}"
                )
        else:
            completion_errors.append("training_stage_missing")
        stage_metrics = training_stage.get("training_metrics")
        stage_metrics = stage_metrics if isinstance(stage_metrics, Mapping) else {}
        stage_loss = stage_metrics.get("train_loss")
        if (
            isinstance(stage_loss, bool)
            or not isinstance(stage_loss, (int, float))
            or not math.isfinite(float(stage_loss))
        ):
            completion_errors.append("finite_training_loss_not_preserved")
        stage_delta = training_stage.get("adapter_delta")
        stage_delta = stage_delta if isinstance(stage_delta, Mapping) else {}
        if int(stage_delta.get("changed_tensors") or 0) <= 0:
            completion_errors.append("adapter_delta_not_preserved")
        stage_settings = training_stage.get("settings")
        stage_settings = stage_settings if isinstance(stage_settings, Mapping) else {}
        if _completed_adapter_settings(stage_settings) != _completed_adapter_settings(
            asdict(settings)
        ):
            completion_errors.append("training_stage_settings_mismatch")
        stage_lora = training_stage.get("lora")
        stage_lora = stage_lora if isinstance(stage_lora, Mapping) else {}
        if _jsonable(stage_lora) != _jsonable(asdict(lora)):
            completion_errors.append("training_stage_lora_mismatch")
        stage_inputs = training_stage.get("inputs")
        stage_inputs = stage_inputs if isinstance(stage_inputs, Mapping) else {}
        if _jsonable(stage_inputs) != _jsonable(inputs):
            completion_errors.append("training_stage_inputs_mismatch")
        stage_data = training_stage.get("data")
        stage_data = stage_data if isinstance(stage_data, Mapping) else {}
        if _comparable_data_report(stage_data) != _comparable_data_report(data_report):
            completion_errors.append("training_stage_data_mismatch")
        reload_kwargs: dict[str, Any] = {"canary_count": reload_canaries}
        if reload_canary_pool is not None:
            reload_kwargs["canary_pool"] = reload_canary_pool
        if world_size > 1:
            reload_kwargs["device_map"] = reload_device_map
        reload_report = _reload_saved_adapter(
            settings,
            processor,
            adapter_output,
            [*validation_examples, *canary_train_examples],
            **reload_kwargs,
        )
        report = {
            "passed": not completion_errors
            and reload_report.get("generation_canary_pass") is True,
            "contract": RESEARCH_TRAINING_CONTRACT,
            "release_eligible": False,
            "resumed_saved_adapter_finalization": True,
            "model_selection": model_selection,
            "settings": asdict(settings),
            "lora": asdict(lora),
            "data": data_report,
            "saved_adapter": str(adapter_output),
            "preserved_training_stage": training_stage,
            "completion_errors": completion_errors,
            "reload": reload_report,
        }
        _write_report(output_dir / "research_run.json", report)
        return report

    _seed_training_rngs(settings.seed)
    base_kwargs: dict[str, Any] = {}
    if world_size > 1:
        base_kwargs["device_map"] = {"": f"cuda:{local_rank}"}
    model = _load_research_base(settings, **base_kwargs)
    required_side_inputs = infer_required_side_input_names(
        model, processor, settings.model_name
    )
    smoke_train_examples = ensure_required_side_inputs(
        smoke_train_examples, required_side_inputs
    )
    canary_train_examples = ensure_required_side_inputs(
        canary_train_examples, required_side_inputs
    )
    validation_examples = ensure_required_side_inputs(
        validation_examples, required_side_inputs
    )
    use_gc, detected_mib = resolve_gradient_checkpointing(
        settings.gradient_checkpointing,
        gpu_total_mib=(
            detected_cuda_total_mib(local_rank)
            if settings.gradient_checkpointing == "auto"
            else None
        ),
    )
    model, attachment = attach_research_adapter(
        model,
        settings=settings,
        lora=lora,
        use_gradient_checkpointing=use_gc,
        gpu_total_mib=detected_mib,
    )
    memory_phases["after_base_and_adapter_load"] = _process_memory_snapshot()
    batched_span = bool(settings.supervised_logits_only and settings.batch_size > 1)
    padding_side = "left" if batched_span else "right"
    loss_reduction = "row" if batched_span else "token"
    supervised_logits: dict[str, Any] | None = None
    if settings.supervised_logits_only:
        from .supervised_logits import keep_supervised_logits

        # Before the optimizer smoke: its first row is where a whole-sequence loss runs out of memory.
        supervised_logits = keep_supervised_logits(model, reduction=loss_reduction)
    pristine = _snapshot_trainable_parameters(model)
    smoke = run_training_smoke(
        model,
        processor,
        smoke_train_examples,
        steps=smoke_steps,
        learning_rate=settings.learning_rate,
        batch_size=settings.batch_size,
        require_loss_decrease=smoke_steps > 1,
        padding_side=padding_side,
    )
    smoke_restore = _restore_trainable_parameters(model, pristine)

    try:
        from trl import SFTTrainer
    except Exception as exc:  # pragma: no cover
        raise GateError(f"TRL training dependencies are unavailable: {exc}") from exc
    config = build_trl_config(
        settings,
        has_validation=True,
        gradient_checkpointing=use_gc,
        world_size=world_size,
    )
    collator = AssistantOnlyCollator(
        processor,
        padding_side=padding_side,
        required_side_inputs=required_side_inputs,
    )
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": config,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
    }
    signature = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in signature:
        trainer_kwargs["processing_class"] = processor
    elif "tokenizer" in signature:
        trainer_kwargs["tokenizer"] = processor
    trainer_class = SFTTrainer
    if supervised_logits is not None:
        from .supervised_logits import supervised_span_trainer

        # The stock trainer reads whole-sequence logits for its own log; the span has none to give.
        trainer_class = supervised_span_trainer(SFTTrainer)
    trainer = trainer_class(**trainer_kwargs)
    trainer.data_collator = collator
    rank_telemetry, rank_telemetry_path = _install_rank_telemetry(
        trainer,
        model=model,
        output_dir=output_dir,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        memory_phases=memory_phases,
    )
    train_kwargs = {}
    if settings.resume_from_checkpoint is not None:
        _install_resume_save_interval(trainer)
        train_kwargs["resume_from_checkpoint"] = settings.resume_from_checkpoint
    stopped_after_step = _install_stop_after_step(trainer)
    # Opted-in cells end the stint when the adapter collapses (PSSE_SFT_COLLAPSE_GUARD=1): every rank stops at the
    # same step, and nothing below (the published adapter, the run's report) is written from a collapsed state.
    # The guard speaks when the step is logged, after the stop above has asked for its save: the guard's word stands.
    collapse_guard = install_collapse_guard(trainer, output_dir=output_dir)
    result = trainer.train(**train_kwargs)
    if collapse_guard is not None and collapse_guard.trip is not None:
        collapse_guard.finish(rank=rank)
    if hasattr(trainer, "save_state"):
        trainer.save_state()
    _teardown_distributed_if_needed()
    if rank != 0:
        del result, trainer, trainer_kwargs, model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return {
            "passed": True,
            "distributed_worker_rank": rank,
            "world_size": world_size,
        }
    metrics = dict(getattr(result, "metrics", {}) or {})
    train_loss = metrics.get("train_loss")
    if isinstance(train_loss, bool) or not isinstance(train_loss, (int, float)) or not math.isfinite(float(train_loss)):
        raise GateError(f"TRL did not report a finite train_loss: {train_loss!r}")
    delta = _changed_trainable_parameters(model, pristine)
    training_stage = {
        "contract": RESEARCH_TRAINING_CONTRACT,
        "model_selection": model_selection,
        "settings": asdict(settings),
        "lora": asdict(lora),
        "inputs": inputs,
        "data": data_report,
        "required_side_inputs": list(required_side_inputs),
        "adapter_attachment": attachment,
        "optimizer_smoke": smoke.to_dict(),
        "smoke_restore": smoke_restore,
        "training_metrics": _jsonable(metrics),
        "adapter_delta": delta,
    }
    if world_size > 1 or settings.tf32:
        training_stage["cuda_runtime"] = cuda_runtime
    if supervised_logits is not None:
        # How the forward was called over the whole run: a refused or ignored span means the saving was not real.
        training_stage["supervised_logits"] = dict(supervised_logits)
    if stopped_after_step is not None:
        # The pass was ended on purpose at this step (PSSE_SFT_STOP_AFTER_STEP); its schedule runs to max_steps.
        training_stage["stopped_after_step"] = int(stopped_after_step)
    training_stage["rank0_telemetry_path"] = str(rank_telemetry_path)
    training_stage["rank0_memory_phases"] = _jsonable(rank_telemetry.get("memory_phases", {}))

    staging_output = output_dir / f".lora.tmp-{os.getpid()}"
    if staging_output.exists():
        raise GateError(
            f"Preserving an existing interrupted adapter staging directory: {staging_output}"
        )
    best_eval_selected = (
        _find_best_eval_checkpoint(
            output_dir,
            getattr(getattr(trainer, "state", None), "log_history", None),
        )
        if settings.publish_best_eval_checkpoint
        else None
    )
    if best_eval_selected is not None:
        best_ckpt, best_step, best_loss = best_eval_selected
        staging_output.mkdir(parents=True, exist_ok=False)
        for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "README.md"):
            src = best_ckpt / name
            if src.is_file():
                shutil.copy2(src, staging_output / name)
        training_stage["published_best_checkpoint"] = {
            "checkpoint": best_ckpt.name,
            "step": best_step,
            "eval_loss": best_loss,
        }
    else:
        model.save_pretrained(str(staging_output), safe_serialization=True)
    _validate_adapter_files(staging_output)
    _write_report(training_stage_path, training_stage)
    os.replace(staging_output, adapter_output)

    del result, trainer, trainer_kwargs, model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    reload_kwargs = {"canary_count": reload_canaries}
    if reload_canary_pool is not None:
        reload_kwargs["canary_pool"] = reload_canary_pool
    if world_size > 1:
        reload_kwargs["device_map"] = reload_device_map
    reload_report = _reload_saved_adapter(
        settings,
        processor,
        adapter_output,
        [*validation_examples, *canary_train_examples],
        **reload_kwargs,
    )
    passed = reload_report.get("generation_canary_pass") is True
    report = {
        "passed": passed,
        "contract": RESEARCH_TRAINING_CONTRACT,
        "release_eligible": False,
        **training_stage,
        "saved_adapter": str(adapter_output),
        "processor_assets_embedded": False,
        "reload": reload_report,
    }
    _write_report(output_dir / "research_run.json", report)
    return report


def _seed(value: str) -> int:
    try:
        parsed = int(value)
        validate_training_seed(parsed)
    except (ValueError, GateError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return parsed


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Research-only Gemma 4 LoRA/TRL continuation"
    )
    result.add_argument(
        "--model-choice",
        choices=tuple(RESEARCH_MODEL_SPECS),
        default=DEFAULT_RESEARCH_MODEL.key,
        help="Atomic pinned model preset; 12b is the reportable pilot and e4b the fast smoke",
    )
    result.add_argument(
        "--model",
        help="Advanced override for the preset model id or a local snapshot",
    )
    result.add_argument(
        "--revision",
        help="Advanced revision override; known presets supply a pinned revision",
    )
    result.add_argument(
        "--architecture",
        choices=("gemma4", "gemma4_unified"),
        help="Required only for an unregistered custom model",
    )
    result.add_argument("--train", required=True, type=Path)
    result.add_argument("--validation", required=True, type=Path)
    result.add_argument("--initial-adapter", type=Path)
    result.add_argument("--output-dir", required=True, type=Path)
    result.add_argument("--max-length", type=int, default=16384)
    result.add_argument("--strict-prompt-length", action="store_true")
    result.add_argument("--supervised-logits-only", action="store_true",
                        help="compute the loss from the logits of the supervised span alone (the same loss, far less memory)")
    result.add_argument(
        "--gradient-checkpointing",
        choices=GRADIENT_CHECKPOINTING_MODES,
        default="on",
        help="activation checkpointing: 'on' (default), 'off', or 'auto' (off on >=170,000 MiB B200 cards)",
    )
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--gradient-accumulation-steps", type=int, default=4)
    result.add_argument(
        "--optimizer",
        choices=RESEARCH_OPTIMIZERS,
        default="adamw_torch",
        help="AdamW backend ('adamw_torch' default, 'adamw_torch_fused' for single-kernel CUDA update)",
    )
    result.add_argument("--tf32", action="store_true", help="enable TensorFloat-32 CUDA matmuls")
    result.add_argument("--bf16-full-eval", action="store_true", help="run validation loop in native bf16")
    result.add_argument("--dataloader-num-workers", type=int, default=0)
    result.add_argument(
        "--attn-implementation",
        choices=ATTENTION_IMPLEMENTATIONS,
        default=None,
        help="explicit Transformers attention backend override",
    )
    result.add_argument("--learning-rate", type=float, default=3e-5)
    result.add_argument("--adam-beta2", type=float, default=0.999,
                        help="decay of Adam's second-moment average (the trainer's own 0.999 by default)")
    result.add_argument("--warmup-steps", type=int, default=0,
                        help="optimizer steps of a learning rate rising linearly from zero (none by default)")
    result.add_argument("--epochs", type=float, default=1.0)
    result.add_argument("--max-steps", type=int, default=-1)
    result.add_argument("--logging-steps", type=int, default=1)
    result.add_argument("--save-steps", type=int, default=8)
    result.add_argument("--eval-steps", type=int, default=8)
    result.add_argument("--seed", type=_seed, default=20260720)
    result.add_argument("--lora-rank", type=int, default=16)
    result.add_argument("--lora-alpha", type=int, default=16)
    result.add_argument("--lora-dropout", type=float, default=0.0)
    result.add_argument("--smoke-steps", type=int, default=1)
    result.add_argument("--reload-canaries", type=int, default=1)
    result.add_argument(
        "--reload-canary-pool",
        type=int,
        default=None,
        help="Optional candidate pool size (>= reload-canaries) for short cold-start smoke reload checks",
    )
    result.add_argument("--allow-download", action="store_true")
    result.add_argument("--trust-remote-code", action="store_true")
    result.add_argument("--no-load-in-4bit", action="store_true")
    result.add_argument("--fp16", action="store_true")
    result.add_argument("--no-bf16", action="store_true")
    result.add_argument("--report-to", choices=("none", "wandb"), default="none")
    result.add_argument("--run-name")
    result.add_argument(
        "--select-best-eval-loss",
        action="store_true",
        help="Reload the lowest-eval-loss checkpoint before publishing the adapter",
    )
    result.add_argument(
        "--publish-best-eval-checkpoint",
        action="store_true",
        help="Publish the saved checkpoint-<step> with lowest eval_loss (allows save_steps < eval_steps)",
    )
    result.add_argument(
        "--resume-from-checkpoint",
        help="Use 'auto' for the latest Trainer checkpoint or supply a checkpoint path",
    )
    return result


def _resume_value(value: str | None) -> str | bool | None:
    if value is None:
        return None
    if value.lower() == "auto":
        return True
    return str(Path(value).expanduser().resolve(strict=True))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        selected = get_research_model_spec(args.model_choice)
        model_spec = resolve_research_model_spec(
            model=args.model or selected.model_id,
            revision=args.revision,
            architecture=args.architecture,
            default=selected,
        )
        settings = ResearchTrainerSettings(
            model_name=model_spec.model_id,
            revision=model_spec.revision,
            architecture=model_spec.architecture,
            output_dir=str(args.output_dir.expanduser().resolve()),
            max_length=args.max_length,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            optimizer=args.optimizer,
            learning_rate=args.learning_rate,
            adam_beta2=args.adam_beta2,
            warmup_steps=args.warmup_steps,
            epochs=args.epochs,
            max_steps=args.max_steps,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            seed=args.seed,
            bf16=not args.no_bf16 and not args.fp16,
            fp16=args.fp16,
            load_in_4bit=not args.no_load_in_4bit,
            local_files_only=not args.allow_download,
            trust_remote_code=args.trust_remote_code,
            allow_prompt_truncation=not args.strict_prompt_length,
            supervised_logits_only=args.supervised_logits_only,
            gradient_checkpointing=args.gradient_checkpointing,
            tf32=args.tf32,
            bf16_full_eval=args.bf16_full_eval,
            dataloader_num_workers=args.dataloader_num_workers,
            attn_implementation=args.attn_implementation,
            report_to=args.report_to,
            run_name=args.run_name,
            initial_adapter_path=(
                str(args.initial_adapter.expanduser().resolve(strict=True))
                if args.initial_adapter is not None
                else None
            ),
            resume_from_checkpoint=_resume_value(args.resume_from_checkpoint),
            load_best_model_at_end=args.select_best_eval_loss,
            metric_for_best_model=(
                "eval_loss" if args.select_best_eval_loss else None
            ),
            greater_is_better=(False if args.select_best_eval_loss else None),
            publish_best_eval_checkpoint=args.publish_best_eval_checkpoint,
        )
        report = run_research_training(
            train_file=args.train,
            validation_file=args.validation,
            settings=settings,
            lora=LoraSettings(
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
            ),
            smoke_steps=args.smoke_steps,
            reload_canaries=args.reload_canaries,
            reload_canary_pool=args.reload_canary_pool,
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "passed": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    if report.get("distributed_worker_rank") not in (None, 0):
        return 0
    print(json.dumps(_jsonable(report), indent=2, sort_keys=True))
    return 0 if report.get("passed") is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
