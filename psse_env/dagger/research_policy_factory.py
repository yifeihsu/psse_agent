"""Research-only Gemma policy loading without release tree attestation.

This module deliberately reuses the canonical generation and controller-alias
path from :mod:`psse_env.dagger.release_factories`, but it does not claim a
release identity and it never computes or checks an adapter tree digest.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

from psse_env.dagger.dataset_builder import (
    CANONICAL_DAGGER_SYSTEM_PROMPT,
    validate_policy_payload,
    tool_schemas_for_observation,
    system_prompt_for_observation,
)
from psse_env.dagger.observation_modes import COMPLETE_HISTORY, HISTORY_RECORD_KEY
from psse_env.dagger.policy_adapter import LocalAliasPolicyAdapter
from psse_env.research_models import (
    GEMMA4_E2B_LEGACY,
    PROMPT_PROFILE_E2B_ALIAS,
    PROMPT_PROFILE_NATIVE,
    PROMPT_PROFILE_RELEASE,
    PROMPT_PROFILE_SMALL_FORCED,
    SUPPORTED_RESEARCH_ARCHITECTURES,
    SUPPORTED_RESEARCH_PROMPT_PROFILES,
    assert_adapter_model_compatible,
    known_research_model,
)
from psse_env.dagger.release_factories import (
    _CanonicalGemmaPolicy,
    _ModelBundle,
    _model_input_device,
    _validated_generated_action,
)
from psse_env.sft.gates import GateError
from psse_env.sft.gemma_text import (
    decode_generated_response,
    encode_text,
    get_stop_token_ids,
    render_eval_text,
    resolve_pad_token_id,
    tokenize_rendered_text,
)
from psse_env.sft.training import infer_required_side_input_names


# Keep the old spelling as a CLI/API compatibility alias.  Internally E2B and
# E4B share the same measured small-model forced-prefix contract.
PROMPT_PROFILE_E2B = PROMPT_PROFILE_E2B_ALIAS
E2B_BASE_MODEL_ID = GEMMA4_E2B_LEGACY.model_id
E2B_BASE_MODEL_REVISION = GEMMA4_E2B_LEGACY.revision
_PROMPT_PROFILES = SUPPORTED_RESEARCH_PROMPT_PROFILES
_RESEARCH_BUNDLE_CACHE: dict[tuple[Any, ...], tuple[_ModelBundle, dict[str, Any]]] = {}
_RESEARCH_BUNDLE_LOCK = threading.Lock()


class PromptLimitError(GateError):
    """A complete-history prompt that does not fit the model's input, with room left for the completion.

    The bounded mode cuts an over-long prompt from the left and goes on.
    Under ``complete_history_v1`` that cut would silently remove the very
    history the mode exists to keep, so the policy refuses to act instead:
    the evaluator records the refusal as an invalid action, the step has no
    generation record, and the RL row builder leaves the trajectory out.

    The same refusal answers a complete-history prompt that is within the
    input limit and still does not fit the device's memory
    (:data:`MEMORY_RETRY_PAUSES`): a process that died on such a prompt would
    meet it again after every restart.
    """


#: Seconds to wait before generating again after the device ran out of memory on a complete-history prompt
#: (two workers share a card, and the other one's long prompt passes); after the last pause the prompt is refused.
MEMORY_RETRY_PAUSES: tuple[float, ...] = (10.0, 30.0)
#: After a complete-history prompt of at least this many tokens the process returns its cached device memory.
#: The allocator keeps what a process once used, so without this each worker would hold the peak of its longest
#: prompt for the rest of the phase, and two workers on one card would add their peaks even when their long
#: prompts never coincide.  No bounded prompt is this long (their maximum is about 13,000 tokens).
MEMORY_RELEASE_PROMPT_TOKENS = 16384


def is_out_of_memory_error(error: BaseException) -> bool:
    """Whether ``error`` is the device running out of memory (torch's own class, or the runtime error older builds raise)."""

    if type(error).__name__ == "OutOfMemoryError":
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def release_device_memory(torch_module: Any) -> None:
    """Give the device back what this process holds and no longer uses."""

    import gc

    gc.collect()
    try:
        if torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()
    except Exception:  # pragma: no cover - a build without CUDA
        pass


def usable_prompt_tokens() -> int:
    """The longest prompt a complete-history policy accepts: the input limit less the longest completion."""

    from psse_env.dagger.preliminary_e2b_eval import MAX_INPUT_TOKENS, MAX_NEW_TOKENS

    return int(MAX_INPUT_TOKENS) - int(MAX_NEW_TOKENS)


def is_complete_history_view(observation: Mapping[str, Any]) -> bool:
    """Whether a model-visible observation was rendered under ``complete_history_v1``."""

    record = observation.get(HISTORY_RECORD_KEY) if isinstance(observation, Mapping) else None
    return isinstance(record, Mapping) and record.get("contract") == COMPLETE_HISTORY


@dataclass(frozen=True)
class GenerationOptions:
    """How the research policy decodes.

    Greedy decoding (the default, ``do_sample=False``) is what every
    evaluation uses.  Sampling is for the on-policy RL rollouts
    (:mod:`psse_env.rl`): ``seed`` fixes the first draw and every later call
    of the same policy instance advances it, so one policy instance is one
    reproducible episode.  The policy records the exact tokens it sampled
    (:attr:`_CanonicalResearchNativePolicy.last_generation`) so training can
    reuse them instead of a re-rendered target.

    Sampling always passes ``top_p`` and ``top_k`` explicitly: the Gemma 4
    generation config ships ``top_k=64`` and ``top_p=0.95``, which ``generate``
    would otherwise apply silently.  ``top_k=None`` therefore means "no top-k
    cut" (``top_k=0``), so the default draw is the policy's own distribution.
    """

    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int | None = None

    def validate(self) -> None:
        if self.do_sample:
            if not self.temperature > 0.0:
                raise ValueError("sampling needs a positive temperature")
            if not 0.0 < self.top_p <= 1.0:
                raise ValueError("top_p must lie in (0, 1]")
            if self.top_k is not None and int(self.top_k) < 0:
                raise ValueError("top_k must be nonnegative when set (0 disables the cut)")

    @property
    def truncates(self) -> bool:
        """Whether the sampling distribution is cut (nucleus or top-k), which biases a policy gradient."""

        return bool(self.do_sample and (self.top_p < 1.0 or (self.top_k is not None and int(self.top_k) > 0)))

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


#: The memory-efficient SDPA kernel (PyTorch 2.10, bfloat16, a materialized 4D
#: mask as Gemma 4 builds) corrupts the last query row of a prefill whose
#: query length is 1 modulo 8, which is the row ``generate`` draws the first
#: token from; one left pad token under a zero attention mask moves the
#: prefill to the next residue and reproduces the math kernel
#: (docs/rl_experiments_20261014.md, section 10).  ``PSSE_SDPA_PREFILL_PAD=0``
#: disables the pad, for measurements of the defect.
PREFILL_PAD_MODULUS = 8
PREFILL_PAD_RESIDUE = 1


def prefill_pad_tokens(prompt_length: int) -> int:
    """How many pad tokens to put before a prompt of ``prompt_length`` tokens so its prefill avoids the corrupted residue."""

    import os

    if str(os.environ.get("PSSE_SDPA_PREFILL_PAD", "1")).strip().lower() in {"0", "false", "no", "off"}:
        return 0
    return 1 if int(prompt_length) % PREFILL_PAD_MODULUS == PREFILL_PAD_RESIDUE else 0


def left_pad_model_inputs(model_inputs: Mapping[str, Any], *, pad_tokens: int, pad_token_id: int | None) -> dict[str, Any]:
    """``model_inputs`` with ``pad_tokens`` masked pad positions before every token-aligned tensor.

    ``input_ids`` get the pad token, ``attention_mask`` zeros and every other
    aligned tensor (token types) zeros; the padded positions carry no
    attention and keep the real tokens' positions (``generate`` derives
    positions from the attention mask).
    """

    import torch

    if pad_tokens <= 0:
        return dict(model_inputs)
    padded: dict[str, Any] = {}
    fill = int(pad_token_id) if pad_token_id is not None else 0
    for key, value in model_inputs.items():
        if not hasattr(value, "shape") or value.ndim < 2:
            padded[key] = value
            continue
        lead = torch.full((*value.shape[:-1], int(pad_tokens)), fill if key == "input_ids" else 0, dtype=value.dtype, device=value.device)
        padded[key] = torch.cat([lead, value], dim=-1)
    return padded


def sampled_token_probabilities(scores: Sequence[Any], sampled_ids: Any) -> list[float]:
    """Probability of each sampled token under the distribution it was drawn from.

    ``scores`` is ``generate``'s per-step processed logits (temperature and
    nucleus already applied, filtered tokens at minus infinity); the softmax
    of step ``t`` is therefore the sampling distribution of token ``t``.
    """

    import torch

    probabilities: list[float] = []
    ids = sampled_ids.reshape(-1)
    for step, logits in enumerate(scores):
        if step >= int(ids.shape[0]):
            break
        row = logits[0].float()
        probability = torch.softmax(row, dim=-1)[int(ids[step])]
        probabilities.append(float(probability))
    return probabilities


def sampling_summary(probabilities: Sequence[float]) -> dict[str, Any]:
    """How peaked a sampled completion was: its minimum and mean token probability.

    A completion whose every token had probability one under the sampling
    distribution is what greedy decoding would have produced; the fraction
    of such completions across a rollout says whether the policy can explore
    at all at the chosen temperature.
    """

    values = [float(value) for value in probabilities]
    if not values:
        return {"min_token_probability": None, "mean_token_probability": None, "tokens_below_0_99": 0}
    return {
        "min_token_probability": min(values),
        "mean_token_probability": sum(values) / len(values),
        "tokens_below_0_99": sum(1 for value in values if value < 0.99),
    }


def _token_repetition_metrics(token_ids: Sequence[int]) -> dict[str, Any]:
    """Detect a sustained repeated token block, not ordinary JSON reuse.

    A block is considered runaway only when it repeats consecutively at least
    four times and covers at least 24 generated tokens.  The minimum span keeps
    repeated punctuation and schema keys from being mistaken for a loop while
    still catching both single-token and phrase-level degeneration.
    """

    tokens = tuple(int(token) for token in token_ids)
    best: tuple[int, int, int] | None = None
    for start in range(len(tokens)):
        maximum_width = min(32, (len(tokens) - start) // 4)
        for width in range(1, maximum_width + 1):
            block = tokens[start : start + width]
            repeats = 1
            cursor = start + width
            while tokens[cursor : cursor + width] == block:
                repeats += 1
                cursor += width
            span = width * repeats
            if repeats >= 4 and span >= 24:
                candidate = (span, width, repeats)
                if best is None or candidate > best:
                    best = candidate
    return {
        "repetition_loop_detected": best is not None,
        "repetition_span_tokens": best[0] if best else 0,
        "repetition_ngram_width": best[1] if best else 0,
        "repetition_consecutive_repeats": best[2] if best else 0,
    }


def _validate_adapter_directory(adapter_path: str | Path) -> tuple[Path, dict[str, Any]]:
    path = Path(adapter_path).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise GateError(f"Research adapter path is not a directory: {path}")
    config_path = path / "adapter_config.json"
    weights = (
        path / "adapter_model.safetensors",
        path / "adapter_model.bin",
    )
    if not config_path.is_file() or not any(item.is_file() for item in weights):
        raise GateError(
            "Research adapter must contain adapter_config.json and PEFT adapter weights"
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise GateError(f"Research adapter_config.json is invalid: {exc}") from exc
    if str(config.get("peft_type") or "").upper() != "LORA":
        raise GateError("Research policy factory accepts only a LoRA PEFT adapter")
    return path, config


def _known_base_details() -> tuple[str, str]:
    return E2B_BASE_MODEL_ID, E2B_BASE_MODEL_REVISION


def _prompt_profile_hints(*sources: str) -> set[str]:
    matches: set[str] = set()
    for source in sources:
        spec = known_research_model(source)
        if spec is not None:
            matches.add(spec.prompt_profile)
    return matches


def _infer_prompt_profile(*sources: str) -> str | None:
    """Infer from registered model families whose prompt contracts we own."""

    matches = _prompt_profile_hints(*sources)
    if len(matches) == 1:
        return next(iter(matches))
    return None


def _resolve_prompt_profile(
    requested: str | None, *, base_model: str, recorded_base: str, adapter: Path
) -> str:
    del adapter
    hints = _prompt_profile_hints(base_model, recorded_base)
    if len(hints) > 1:
        raise ValueError(
            "The requested and adapter-recorded base models identify conflicting "
            f"prompt families: {sorted(hints)}"
        )
    inferred = next(iter(hints)) if hints else None
    if requested is not None:
        profile = str(requested).strip().lower()
        if profile not in _PROMPT_PROFILES:
            raise ValueError(
                f"prompt_profile must be one of {sorted(_PROMPT_PROFILES)}, got {requested!r}"
            )
        if profile == PROMPT_PROFILE_E2B_ALIAS:
            profile = PROMPT_PROFILE_SMALL_FORCED
        if inferred is not None and profile != inferred:
            raise ValueError(
                f"prompt_profile={profile!r} conflicts with the known {inferred!r} model family"
            )
        return profile
    if inferred is None:
        raise ValueError(
            "prompt_profile is required when the adapter/base path does not identify "
            "a registered Gemma research prompt contract"
        )
    return inferred


def _local_model_type(source: str) -> str | None:
    candidate = Path(source).expanduser()
    if not candidate.is_dir():
        return None
    config_path = candidate / "config.json"
    if not config_path.is_file():
        return None
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Local research base config.json is invalid: {exc}") from exc
    model_type = str(payload.get("model_type") or "").strip()
    return model_type or None


def _resolve_architecture(requested: str | None, *, base_model: str) -> str:
    known = known_research_model(base_model)
    inferred = known.architecture if known is not None else _local_model_type(base_model)
    architecture = str(requested or inferred or "").strip()
    if not architecture:
        raise ValueError(
            "architecture is required when an opaque research base path is used"
        )
    if architecture not in SUPPORTED_RESEARCH_ARCHITECTURES:
        raise ValueError(
            "research architecture must be one of "
            f"{sorted(SUPPORTED_RESEARCH_ARCHITECTURES)}, got {architecture!r}"
        )
    if inferred is not None and architecture != inferred:
        raise ValueError(
            f"architecture={architecture!r} conflicts with the base model's "
            f"{inferred!r} architecture"
        )
    return architecture


def _adapter_has_processor_assets(adapter: Path) -> bool:
    # A chat template alone is insufficient for AutoProcessor.  A processor
    # config is conclusive; otherwise require tokenizer configuration plus at
    # least one tokenizer/template payload.
    if any((adapter / name).is_file() for name in ("processor_config.json", "preprocessor_config.json")):
        return True
    if not (adapter / "tokenizer_config.json").is_file():
        return False
    return any(
        (adapter / name).is_file()
        for name in ("tokenizer.json", "tokenizer.model", "chat_template.jinja")
    )


def _resolve_base(
    *, recorded_base: str, base_model: str | None, base_revision: str | None
) -> tuple[str, str | None, str | None]:
    """Return loader source, loader revision, and descriptive revision.

    Existing local snapshots are already concrete byte sources, so passing a
    Hub ``revision`` to Transformers would be both invalid and unnecessary.
    """

    requested = str(base_model or "").strip()
    source = requested or recorded_base
    if not source:
        raise ValueError(
            "base_model is required when adapter_config.json records no base model"
        )
    candidate = Path(source).expanduser()
    if candidate.is_dir():
        resolved = str(candidate.resolve(strict=True))
        descriptive_revision = str(base_revision or "").strip() or None
        return resolved, None, descriptive_revision

    revision = str(base_revision or "").strip()
    if not revision:
        known = known_research_model(source)
        if known is not None:
            revision = known.revision
    if not revision:
        raise ValueError(
            "base_revision is required for a non-local base model with no known pinned revision"
        )
    return source, revision, revision


def clear_research_policy_cache() -> None:
    """Release cached research model bundles between different large adapters."""

    with _RESEARCH_BUNDLE_LOCK:
        _RESEARCH_BUNDLE_CACHE.clear()


def _load_research_bundle(
    *,
    adapter_path: str | Path,
    base_model: str | None,
    base_revision: str | None,
    load_in_4bit: bool,
    local_files_only: bool,
    trust_remote_code: bool,
    prompt_profile: str | None,
    use_cache: bool,
    architecture: str | None = None,
) -> tuple[_ModelBundle, dict[str, Any]]:
    adapter, adapter_config = _validate_adapter_directory(adapter_path)
    recorded_base = str(adapter_config.get("base_model_name_or_path") or "").strip()
    resolved_base_model, loader_revision, descriptive_revision = _resolve_base(
        recorded_base=recorded_base,
        base_model=base_model,
        base_revision=base_revision,
    )
    try:
        assert_adapter_model_compatible(resolved_base_model, recorded_base)
    except ValueError as exc:
        raise GateError(str(exc)) from exc
    resolved_architecture = _resolve_architecture(
        architecture, base_model=resolved_base_model
    )
    resolved_profile = _resolve_prompt_profile(
        prompt_profile,
        base_model=resolved_base_model,
        recorded_base=recorded_base,
        adapter=adapter,
    )
    processor_source = str(adapter) if _adapter_has_processor_assets(adapter) else resolved_base_model
    processor_revision = None if processor_source == str(adapter) else loader_revision
    adapter_stamp = tuple(
        sorted(
            (item.name, item.stat().st_size, item.stat().st_mtime_ns)
            for item in adapter.iterdir()
            if item.is_file()
        )
    )
    cache_key = (
        str(adapter),
        adapter_stamp,
        resolved_base_model,
        loader_revision or "",
        processor_source,
        resolved_profile,
        resolved_architecture,
        bool(load_in_4bit),
        bool(local_files_only),
        bool(trust_remote_code),
    )
    if use_cache:
        with _RESEARCH_BUNDLE_LOCK:
            cached = _RESEARCH_BUNDLE_CACHE.get(cache_key)
            if cached is not None:
                bundle, identity = cached
                return bundle, copy.deepcopy(identity)
            # Keep at most one very large Gemma bundle resident through this
            # cache. Callers evaluating two adapters should also drop their
            # prior policy wrapper before requesting the next one.
            _RESEARCH_BUNDLE_CACHE.clear()
            bundle, identity = _load_research_bundle_uncached(
                adapter=adapter,
                adapter_config=adapter_config,
                recorded_base=recorded_base,
                resolved_base_model=resolved_base_model,
                loader_revision=loader_revision,
                descriptive_revision=descriptive_revision,
                processor_source=processor_source,
                processor_revision=processor_revision,
                prompt_profile=resolved_profile,
                architecture=resolved_architecture,
                load_in_4bit=load_in_4bit,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )
            _RESEARCH_BUNDLE_CACHE[cache_key] = (bundle, copy.deepcopy(identity))
            return bundle, identity
    return _load_research_bundle_uncached(
        adapter=adapter,
        adapter_config=adapter_config,
        recorded_base=recorded_base,
        resolved_base_model=resolved_base_model,
        loader_revision=loader_revision,
        descriptive_revision=descriptive_revision,
        processor_source=processor_source,
        processor_revision=processor_revision,
        prompt_profile=resolved_profile,
        architecture=resolved_architecture,
        load_in_4bit=load_in_4bit,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )


def _load_research_bundle_uncached(
    *,
    adapter: Path,
    adapter_config: Mapping[str, Any],
    recorded_base: str,
    resolved_base_model: str,
    loader_revision: str | None,
    descriptive_revision: str | None,
    processor_source: str,
    processor_revision: str | None,
    prompt_profile: str,
    architecture: str,
    load_in_4bit: bool,
    local_files_only: bool,
    trust_remote_code: bool,
) -> tuple[_ModelBundle, dict[str, Any]]:
    del adapter_config

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except Exception as exc:  # pragma: no cover - optional live dependencies.
        raise GateError(
            "Research small-model policy dependencies are unavailable. Install "
            "the research dependency overlay (Transformers >=5.10): "
            f"{exc}"
        ) from exc

    model_kwargs: dict[str, Any] = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": bool(trust_remote_code),
        "device_map": "auto",
        "dtype": torch.bfloat16,
    }
    if loader_revision is not None:
        model_kwargs["revision"] = loader_revision
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except Exception as exc:  # pragma: no cover - optional live dependency.
            raise GateError(f"4-bit research policy loading is unavailable: {exc}") from exc
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    processor_kwargs: dict[str, Any] = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": bool(trust_remote_code),
    }
    if processor_revision is not None:
        processor_kwargs["revision"] = processor_revision
    try:
        processor = AutoProcessor.from_pretrained(processor_source, **processor_kwargs)
    except Exception as exc:  # pragma: no cover - live model/cache state.
        raise GateError(
            "Research Gemma processor failed to load: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not callable(getattr(processor, "apply_chat_template", None)):
        raise GateError("Research Gemma processor exposes no chat template")
    decoder = (
        processor
        if callable(getattr(processor, "decode", None))
        else getattr(processor, "tokenizer", None)
    )
    if decoder is None or not callable(getattr(decoder, "decode", None)):
        raise GateError("Research Gemma processor exposes no decoder")

    try:
        base = AutoModelForMultimodalLM.from_pretrained(
            resolved_base_model, **model_kwargs
        )
    except Exception as exc:  # pragma: no cover - live model/cache state.
        raise GateError(
            "Research Gemma base model failed to load: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    observed_architecture = getattr(getattr(base, "config", None), "model_type", None)
    if observed_architecture != architecture:
        raise GateError(
            "Research base-model architecture mismatch: expected "
            f"{architecture!r}, got {observed_architecture!r}"
        )
    missing = [
        name
        for name in ("generate", "get_input_embeddings")
        if not callable(getattr(base, name, None))
    ]
    if missing:
        raise GateError(
            "Research base model lacks required capabilities: " + ", ".join(missing)
        )

    try:
        model = PeftModel.from_pretrained(
            base,
            str(adapter),
            is_trainable=False,
            local_files_only=bool(local_files_only),
        )
    except Exception as exc:  # pragma: no cover - live adapter state.
        raise GateError(
            "Research LoRA adapter failed to load on the selected base: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    peft_config = getattr(model, "peft_config", None)
    if not isinstance(peft_config, Mapping) or not peft_config:
        raise GateError("PEFT returned a model with no active adapter configuration")
    model.eval()

    bundle = _ModelBundle(
        model=model,
        processor=processor,
        model_id=resolved_base_model,
        model_revision=descriptive_revision or "local-snapshot",
        adapter_snapshot_path=str(adapter),
    )
    identity = {
        "base_model": resolved_base_model,
        "base_revision": descriptive_revision,
        "base_loader_revision": loader_revision,
        "adapter_path": str(adapter),
        "adapter_recorded_base": recorded_base or None,
        "processor_source": processor_source,
        "prompt_profile": prompt_profile,
        "architecture": architecture,
        "tree_digest_enforced": False,
    }
    return bundle, identity


class _CanonicalResearchNativePolicy:
    """Greedy native-tool generation for the Unified 12B research model."""

    _UNIFIED_GENERATION_SUFFIX = (
        "<|turn>model\n<|channel>thought\n<channel|>"
    )

    def __init__(
        self,
        bundle: _ModelBundle,
        *,
        architecture: str,
        generation: GenerationOptions | None = None,
    ) -> None:
        from psse_env.dagger.preliminary_e2b_eval import (
            canonical_prompt_tool_schemas,
        )

        self._bundle = bundle
        self._architecture = architecture
        self._tools = canonical_prompt_tool_schemas()
        self._parameter_schemas = {
            str(row["function"]["name"]): row["function"]["parameters"]
            for row in self._tools
        }
        self._last_action_metrics: dict[str, Any] = {}
        self._generation = generation or GenerationOptions()
        self._generation.validate()
        self._generation_calls = 0
        self._last_generation: dict[str, Any] | None = None
        self._last_candidate_generations: list[dict[str, Any]] | None = None
        #: The shortest complete-history prompt the device refused since the last one it held.  An episode's
        #: history only grows, so its later prompts are tried once and not waited for again.
        self._memory_refused_tokens: int | None = None

    @property
    def last_action_metrics(self) -> dict[str, Any]:
        return copy.deepcopy(self._last_action_metrics)

    @property
    def generation_options(self) -> GenerationOptions:
        return self._generation

    @property
    def last_generation(self) -> dict[str, Any] | None:
        """The last call's model observation and the exact tokens it produced.

        ``None`` until the first call.  The RL rollout reads it after every
        action so the training row is the sampled completion itself, not a
        re-rendered target (:mod:`psse_env.rl.rollout`).
        """

        return copy.deepcopy(self._last_generation)

    @property
    def last_candidate_generations(self) -> list[dict[str, Any]] | None:
        """The latest candidate generation records from :meth:`generate_candidates`, or ``None``."""

        return copy.deepcopy(self._last_candidate_generations)

    def render_messages(
        self, observation: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """The chat messages of a model observation, with the tool schemas visible on it and their parameters by name.

        What :meth:`render_prompt` renders; the RL supervised lifecycle term
        appends the audit's choice to these messages as the assistant turn
        (:mod:`psse_env.rl.targets`), so the two render from one source.
        """

        if not isinstance(observation, Mapping):
            raise TypeError("Research Gemma policy requires a model-observation mapping")
        payload = {"state": copy.deepcopy(dict(observation))}
        validate_policy_payload(payload)
        visible_tools = tool_schemas_for_observation(self._tools, observation)
        visible_parameters = {row["function"]["name"]: row["function"]["parameters"] for row in visible_tools}
        messages = [
            {"role": "system", "content": system_prompt_for_observation(CANONICAL_DAGGER_SYSTEM_PROMPT, observation)},
            {
                "role": "user",
                "content": json.dumps(payload, sort_keys=True, allow_nan=False),
            },
        ]
        return messages, visible_tools, visible_parameters

    def render_prompt(
        self, observation: Mapping[str, Any]
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Render the exact generation prompt of a model observation.

        Shared by generation and by RL training, so a training row's prompt
        is the string the policy decoded from.  Returns the rendered text,
        the tool schemas visible on the observation and their parameter
        schemas by name.
        """

        messages, visible_tools, visible_parameters = self.render_messages(observation)
        rendered = render_eval_text(
            self._bundle.processor,
            messages,
            visible_tools,
            enable_thinking=False,
            # The pinned Unified processor inserts its own empty thought
            # channel.  A manual injection would risk duplicating the prefix.
            inject_empty_thought_channel=False,
        )
        if (
            self._architecture == "gemma4_unified"
            and not rendered.endswith(self._UNIFIED_GENERATION_SUFFIX)
        ):
            raise GateError(
                "Unified research processor produced an unexpected no-thinking "
                "generation prefix"
            )
        return rendered, visible_tools, visible_parameters

    def prompt_token_ids(self, rendered: str) -> tuple[list[int], int]:
        """Tokenize a rendered prompt exactly as generation feeds it to the model.

        Returns the token ids after the left truncation to the research input
        limit, and the untruncated length.
        """

        from psse_env.dagger.preliminary_e2b_eval import MAX_INPUT_TOKENS

        encoded = tokenize_rendered_text(self._bundle.processor, rendered)
        input_ids = encoded.get("input_ids")
        if input_ids is None or not hasattr(input_ids, "shape"):
            raise GateError("Research processor did not return tensor input_ids")
        original_prompt_length = int(input_ids.shape[-1])
        if original_prompt_length <= 0:
            raise GateError("Research processor returned an empty prompt")
        prompt_length = min(original_prompt_length, MAX_INPUT_TOKENS)
        kept = input_ids[..., -prompt_length:]
        return [int(value) for value in kept.reshape(-1).tolist()], original_prompt_length

    def _generation_kwargs(self, torch_module: Any) -> dict[str, Any]:
        """Decoding arguments for ``generate``; sampling seeds the draw per call."""

        options = self._generation
        if not options.do_sample:
            return {"do_sample": False, "temperature": 0.0}
        if options.seed is not None:
            torch_module.manual_seed(int(options.seed) + self._generation_calls)
        # Both cuts are passed explicitly so the model's generation config
        # (top_k 64, top_p 0.95 on Gemma 4) never applies behind our back.
        return {
            "do_sample": True,
            "temperature": float(options.temperature),
            "top_p": float(options.top_p),
            "top_k": int(options.top_k) if options.top_k is not None else 0,
        }

    def _record_generation(
        self,
        observation: Mapping[str, Any],
        *,
        sampled_ids: Any,
        generated_tokens: int,
        prompt_length: int,
        original_prompt_length: int,
        text: str,
        token_probabilities: Sequence[float] | None = None,
        prompt_ids: Any = None,
        forced_prefix_tokens: int = 0,
    ) -> None:
        from psse_env.rl.prompt_digest import prompt_token_digest

        completion = sampled_ids[: int(generated_tokens)]
        completion_ids = [int(value) for value in completion.reshape(-1).tolist()]
        record: dict[str, Any] = {
            "model_observation": copy.deepcopy(dict(observation)),
            "prompt_tokens": int(prompt_length),
            "original_prompt_tokens": int(original_prompt_length),
            "completion_token_ids": completion_ids,
            "text": str(text),
            "generation": self._generation.as_dict(),
            "call_index": int(self._generation_calls),
        }
        if prompt_ids is not None:
            # The ids actually fed to generate (after the left truncation), so
            # the update can refuse a row whose re-rendered prompt differs.
            flat = prompt_ids.reshape(-1).tolist() if hasattr(prompt_ids, "reshape") else list(prompt_ids)
            record["prompt_token_digest"] = prompt_token_digest(int(value) for value in flat)
        if token_probabilities is not None:
            probabilities = [float(value) for value in list(token_probabilities)[: len(completion_ids)]]
            record["completion_token_probabilities"] = probabilities
            record.update(sampling_summary(probabilities))
        if forced_prefix_tokens:
            # The first tokens of the completion were given, not generated: the record is not a sampled completion.
            record["forced_prefix_tokens"] = int(forced_prefix_tokens)
        self._last_generation = record
        self._generation_calls += 1

    def _candidate_generation_kwargs(self, torch_module: Any, beam_size: int) -> dict[str, Any]:
        """Decoding arguments for without-replacement sequence candidate generation."""

        if int(beam_size) == 1:
            return {
                **self._generation_kwargs(torch_module),
                "num_beams": 1,
                "num_return_sequences": 1,
            }
        # Pass neutral temperature=1.0 so HuggingFace GenerationConfig never
        # rejects temperature=0.0 when num_beams > 1 under do_sample=False.
        return {
            "do_sample": False,
            "temperature": 1.0,
            "num_beams": int(beam_size),
            "num_return_sequences": int(beam_size),
        }

    def _prepare_and_run_generate(
        self,
        observation: Mapping[str, Any],
        *,
        forced_prefix: str | None = None,
        want_scores: bool | None = None,
        generation_kwargs_fn: Any = None,
    ) -> tuple[Any, ...]:
        # ``want_scores`` None: as the policy decodes (its sampling setting, read once the prompt is rendered).
        from psse_env.dagger.preliminary_e2b_eval import (
            MAX_INPUT_TOKENS,
            MAX_NEW_TOKENS,
        )

        self._last_action_metrics = {}
        rendered, _visible_tools, visible_parameters = self.render_prompt(observation)
        encoded = tokenize_rendered_text(self._bundle.processor, rendered)
        input_ids = encoded.get("input_ids")
        if input_ids is None or not hasattr(input_ids, "shape"):
            raise GateError("Research processor did not return tensor input_ids")
        original_prompt_length = int(input_ids.shape[-1])
        if original_prompt_length <= 0:
            raise GateError("Research processor returned an empty prompt")
        prompt_length = min(original_prompt_length, MAX_INPUT_TOKENS)
        truncated_input_tokens = original_prompt_length - prompt_length
        if is_complete_history_view(observation) and original_prompt_length > usable_prompt_tokens():
            self._last_action_metrics = {
                "prompt_tokens": prompt_length,
                "original_prompt_tokens": original_prompt_length,
                "truncated_input_tokens": truncated_input_tokens,
                "prompt_limit_refused": True,
                "prompt_limit_reason": "input_limit",
            }
            raise PromptLimitError(
                f"the complete-history prompt has {original_prompt_length} tokens, more than the {usable_prompt_tokens()} "
                "that leave room for a completion; it is refused, not cut"
            )

        try:
            import torch
        except Exception as exc:  # pragma: no cover - optional live dependency.
            raise GateError(f"torch is required for research evaluation: {exc}") from exc
        device = _model_input_device(self._bundle.model)
        model_inputs: dict[str, Any] = {}
        for key, value in encoded.items():
            if (
                not hasattr(value, "shape")
                or int(value.shape[-1]) != original_prompt_length
            ):
                continue
            model_inputs[str(key)] = value[..., -prompt_length:].to(device)
        required = infer_required_side_input_names(
            self._bundle.model,
            self._bundle.processor,
            self._bundle.model_id,
        )
        for name in required:
            model_inputs.setdefault(name, torch.zeros_like(model_inputs["input_ids"]))

        stop_ids = get_stop_token_ids(self._bundle.processor)
        pad_token_id = resolve_pad_token_id(self._bundle.processor)
        # The prompt the record describes (and the update re-renders) is the
        # unpadded one; the pad only moves the prefill off the corrupted residue.
        prompt_ids_for_record = model_inputs["input_ids"].detach().cpu()
        forced_ids: list[int] = []
        if forced_prefix is not None:
            forced_ids = [int(value) for value in encode_text(self._bundle.processor, str(forced_prefix))["input_ids"]]
            if not forced_ids or len(forced_ids) >= MAX_NEW_TOKENS:
                raise GateError("the forced prefix does not tokenize to a usable number of tokens")
            forced = torch.tensor([forced_ids], dtype=model_inputs["input_ids"].dtype, device=device)
            for name, value in tuple(model_inputs.items()):
                if not hasattr(value, "shape") or int(value.shape[-1]) != prompt_length:
                    continue
                if name == "input_ids":
                    suffix = forced
                elif name == "attention_mask":
                    suffix = torch.ones_like(forced, dtype=value.dtype)
                else:
                    suffix = torch.zeros_like(forced, dtype=value.dtype)
                model_inputs[name] = torch.cat((value, suffix), dim=-1)
        # What the model's first pass reads: the prompt and, in a forced call, the prefix after it.
        conditioned_length = prompt_length + len(forced_ids)
        prefill_pad = prefill_pad_tokens(conditioned_length)
        if prefill_pad:
            model_inputs = left_pad_model_inputs(model_inputs, pad_tokens=prefill_pad, pad_token_id=pad_token_id)
        started = time.perf_counter()
        self._bundle.model.eval()
        if want_scores is None:
            # Sampling also records the probability each chosen token had under
            # the sampling distribution, so a run can tell a peaked policy (every
            # sample identical) from a broken one.
            want_scores = bool(self._generation.do_sample)
        complete_view = is_complete_history_view(observation)
        memory_retries = 0
        pauses = MEMORY_RETRY_PAUSES
        if self._memory_refused_tokens is not None and prompt_length >= self._memory_refused_tokens:
            pauses = ()
        kwargs_builder = generation_kwargs_fn or self._generation_kwargs
        while True:
            # Seeded per call, so an attempt repeated after the device ran out of
            # memory draws what the first one would have drawn.
            generation_kwargs = kwargs_builder(torch)
            out_of_memory = False
            try:
                with torch.inference_mode():
                    generated = self._bundle.model.generate(
                        **model_inputs,
                        max_new_tokens=MAX_NEW_TOKENS - len(forced_ids),
                        use_cache=True,
                        eos_token_id=stop_ids,
                        pad_token_id=pad_token_id,
                        return_dict_in_generate=want_scores,
                        output_scores=want_scores,
                        **generation_kwargs,
                    )
            except Exception as exc:
                # A complete-history prompt alone: its length is what that mode adds.  The bounded
                # mode fails as it always did.  Nothing of the exception is kept: it holds the
                # frames, and they the tensors the device has to get back.
                if not (complete_view and is_out_of_memory_error(exc)):
                    raise
                out_of_memory = True
            if not out_of_memory:
                break
            release_device_memory(torch)
            if memory_retries < len(pauses):
                time.sleep(float(pauses[memory_retries]))
                memory_retries += 1
                continue
            self._memory_refused_tokens = min(prompt_length, self._memory_refused_tokens or prompt_length)
            self._last_action_metrics = {
                "prompt_tokens": prompt_length,
                "original_prompt_tokens": original_prompt_length,
                "truncated_input_tokens": truncated_input_tokens,
                "prompt_limit_refused": True,
                "prompt_limit_reason": "device_memory",
                "memory_retries": memory_retries,
            }
            raise PromptLimitError(
                f"the complete-history prompt of {original_prompt_length} tokens did not fit the device's memory "
                f"({memory_retries} attempts after the first); it is refused, not cut"
            )
        generation_seconds = time.perf_counter() - started
        if self._memory_refused_tokens is not None and prompt_length >= self._memory_refused_tokens:
            self._memory_refused_tokens = None  # the device holds this length again
        return (
            torch,
            generated,
            visible_parameters,
            prompt_ids_for_record,
            forced_ids,
            prompt_length,
            original_prompt_length,
            truncated_input_tokens,
            conditioned_length,
            prefill_pad,
            pad_token_id,
            complete_view,
            memory_retries,
            generation_seconds,
        )

    def generate_text(self, observation: Mapping[str, Any], *, forced_prefix: str | None = None) -> str:
        """Generate the model's answer to ``observation``.

        ``forced_prefix`` is text the answer is made to start with: its tokens are appended to the prompt and the
        model writes what follows, so the answer is the prefix and the model's continuation of it.  Such a call
        is an intervention of the harness (a fork of an episode, ``psse_env.minimal.forks``): its record carries
        ``forced_prefix_tokens`` and no token probabilities, and it is never a sampled training row.
        """

        from psse_env.dagger.preliminary_e2b_eval import (
            MAX_NEW_TOKENS,
            normalize_episode_state_reference,
        )

        (
            torch,
            generated,
            visible_parameters,
            prompt_ids_for_record,
            forced_ids,
            prompt_length,
            original_prompt_length,
            truncated_input_tokens,
            conditioned_length,
            prefill_pad,
            pad_token_id,
            complete_view,
            memory_retries,
            generation_seconds,
        ) = self._prepare_and_run_generate(observation, forced_prefix=forced_prefix)
        # As the helper decoded: with the chosen tokens' probabilities when the policy samples.  Read after the
        # prompt is rendered, as before the helper was split off: nothing of the policy's decoding settings is
        # touched for a prompt that does not render.
        want_scores = bool(self._generation.do_sample)
        sequences = generated.sequences if want_scores else generated
        sampled_ids = sequences[0][conditioned_length + prefill_pad :].detach().cpu()
        token_probabilities = (
            sampled_token_probabilities(generated.scores, sampled_ids) if want_scores else None
        )
        if forced_ids:
            # The answer is the prefix and what the model wrote after it; the probabilities cover the latter only,
            # so the record keeps none.
            sampled_ids = torch.cat((torch.tensor(forced_ids, dtype=sampled_ids.dtype), sampled_ids))
            token_probabilities = None
        if complete_view and prompt_length >= MEMORY_RELEASE_PROMPT_TOKENS:
            # The sampled tokens are on the host by now; the output holds the prompt's cache.
            generated = sequences = None
            release_device_memory(torch)
        text, generated_tokens, trimmed_pad_tokens = decode_generated_response(
            self._bundle.processor,
            sampled_ids,
            pad_token_id=pad_token_id,
        )
        repetition = _token_repetition_metrics(
            sampled_ids[: int(generated_tokens)].tolist()
        )
        self._last_action_metrics = {
            "prompt_tokens": prompt_length,
            "original_prompt_tokens": original_prompt_length,
            "truncated_input_tokens": truncated_input_tokens,
            "generated_tokens": int(generated_tokens),
            "generation_seconds": float(generation_seconds),
            "hit_max_new_tokens": int(generated_tokens) >= MAX_NEW_TOKENS,
            "forced_tool_prefix": forced_prefix,
            "trimmed_trailing_pad_tokens": int(trimmed_pad_tokens),
            "prefill_pad_tokens": int(prefill_pad),
            **repetition,
        }
        if memory_retries:
            self._last_action_metrics["memory_retries"] = memory_retries
        self._record_generation(
            observation,
            sampled_ids=sampled_ids,
            generated_tokens=int(generated_tokens),
            prompt_length=prompt_length,
            original_prompt_length=original_prompt_length,
            text=text,
            token_probabilities=token_probabilities,
            prompt_ids=prompt_ids_for_record,
            forced_prefix_tokens=len(forced_ids),
        )
        try:
            action = _validated_generated_action(text, visible_parameters)
        except GateError:
            return text
        normalized, rewrites = normalize_episode_state_reference(action, observation)
        self._last_action_metrics["state_reference_rewrites"] = rewrites
        return json.dumps(
            {"name": normalized["tool"], "arguments": normalized["arguments"]},
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )

    def generate_candidates(
        self,
        observation: Mapping[str, Any],
        *,
        k: int,
        forced_prefix: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate ``k`` candidate completions in beam rank order without replacement.

        Uses deterministic sequence beam search (``do_sample=False, num_beams=k, num_return_sequences=k``) when
        ``k > 1`` and standard single-sequence decoding when ``k == 1``, over the exact prompt, ``forced_prefix``,
        prefill pad, and complete-history memory handling of :meth:`generate_text`.  Candidate generation is a
        harness intervention and never overwrites :attr:`last_generation`.
        """

        from psse_env.dagger.preliminary_e2b_eval import MAX_NEW_TOKENS

        if isinstance(k, bool) or not isinstance(k, int) or int(k) < 1:
            raise ValueError(f"candidate beam size k must be a positive integer, got {k!r}")
        beam_size = int(k)
        self._last_candidate_generations = None
        (
            torch,
            generated,
            _visible_parameters,
            _prompt_ids_for_record,
            forced_ids,
            prompt_length,
            original_prompt_length,
            truncated_input_tokens,
            conditioned_length,
            prefill_pad,
            pad_token_id,
            complete_view,
            memory_retries,
            generation_seconds,
        ) = self._prepare_and_run_generate(
            observation,
            forced_prefix=forced_prefix,
            want_scores=False,
            generation_kwargs_fn=lambda torch_mod: self._candidate_generation_kwargs(torch_mod, beam_size),
        )
        raw_sequences = generated.sequences if hasattr(generated, "sequences") else generated
        sliced_rows = [
            row[conditioned_length + prefill_pad :].detach().cpu()
            for row in raw_sequences
        ]
        if complete_view and prompt_length >= MEMORY_RELEASE_PROMPT_TOKENS:
            generated = raw_sequences = None
            release_device_memory(torch)
        candidates: list[dict[str, Any]] = []
        trimmed_pads: list[int] = []
        forced_tensor = (
            torch.tensor(forced_ids, dtype=sliced_rows[0].dtype)
            if (forced_ids and sliced_rows)
            else None
        )
        for seq_ids in sliced_rows:
            if forced_tensor is not None:
                seq_ids = torch.cat((forced_tensor, seq_ids))
            text, generated_tokens, trimmed_pad_tokens = decode_generated_response(
                self._bundle.processor,
                seq_ids,
                pad_token_id=pad_token_id,
            )
            completion = seq_ids[: int(generated_tokens)]
            completion_ids = [int(value) for value in completion.reshape(-1).tolist()]
            candidate: dict[str, Any] = {
                "text": str(text),
                "completion_token_ids": completion_ids,
                "generated_tokens": int(generated_tokens),
                "prompt_tokens": int(prompt_length),
                "original_prompt_tokens": int(original_prompt_length),
            }
            if forced_ids:
                candidate["forced_prefix_tokens"] = len(forced_ids)
            candidates.append(candidate)
            trimmed_pads.append(int(trimmed_pad_tokens))
        first_ids = candidates[0]["completion_token_ids"] if candidates else []
        repetition = _token_repetition_metrics(first_ids)
        self._last_action_metrics = {
            "prompt_tokens": prompt_length,
            "original_prompt_tokens": original_prompt_length,
            "truncated_input_tokens": truncated_input_tokens,
            "generated_tokens": int(candidates[0]["generated_tokens"]) if candidates else 0,
            "candidate_beam_size": int(beam_size),
            "candidates_returned": len(candidates),
            "generation_seconds": float(generation_seconds),
            "hit_max_new_tokens": any(int(item["generated_tokens"]) >= MAX_NEW_TOKENS for item in candidates),
            "forced_tool_prefix": forced_prefix,
            "trimmed_trailing_pad_tokens": int(trimmed_pads[0]) if trimmed_pads else 0,
            "prefill_pad_tokens": int(prefill_pad),
            **repetition,
        }
        if memory_retries:
            self._last_action_metrics["memory_retries"] = memory_retries
        self._generation_calls += 1
        self._last_candidate_generations = candidates
        return copy.deepcopy(candidates)

    def act(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        return _validated_generated_action(
            self.generate_text(observation),
            {row["function"]["name"]: row["function"]["parameters"]
             for row in tool_schemas_for_observation(self._tools, observation)},
        )


def _canonical_research_policy(
    bundle: _ModelBundle,
    identity: Mapping[str, Any],
    generation: GenerationOptions | None = None,
) -> Any:
    profile = str(identity.get("prompt_profile") or "")
    if generation is not None and generation.do_sample and profile != PROMPT_PROFILE_NATIVE:
        raise GateError(
            "sampled generation is implemented for the native research prompt "
            f"profile only, not {profile!r}"
        )
    if profile == PROMPT_PROFILE_SMALL_FORCED:
        # E2B and E4B share the exact no-thinking template and use the measured
        # forced native-tool prefix that keeps small adapters in tool mode.
        from psse_env.dagger.preliminary_e2b_eval import (
            _CanonicalE2BPolicy,
            _E2BBundle,
        )

        return _CanonicalE2BPolicy(
            _E2BBundle(
                model=bundle.model,
                processor=bundle.processor,
                model_id=str(identity["adapter_path"]),
                model_revision=str(identity.get("base_revision") or "local-snapshot"),
                base_model_path=str(identity["base_model"]),
            )
        )
    if profile == PROMPT_PROFILE_NATIVE:
        return _CanonicalResearchNativePolicy(
            bundle,
            architecture=str(identity.get("architecture") or ""),
            generation=generation,
        )
    if profile == PROMPT_PROFILE_RELEASE:
        return _CanonicalGemmaPolicy(bundle)
    raise GateError(f"Unknown research prompt profile: {profile!r}")


class ResearchGemmaPolicy:
    """Canonical Gemma tool policy with an explicit non-release identity."""

    def __init__(
        self,
        bundle: _ModelBundle,
        identity: Mapping[str, Any],
        generation: GenerationOptions | None = None,
    ) -> None:
        self._canonical_policy = _canonical_research_policy(bundle, identity, generation)
        self._adapter = LocalAliasPolicyAdapter(
            self._canonical_policy, protocol="canonical"
        )
        self._identity = copy.deepcopy(dict(identity))

    @property
    def canonical_policy(self) -> Any:
        """The model-facing policy (prompt rendering and decoding)."""

        return self._canonical_policy

    @property
    def last_generation(self) -> dict[str, Any] | None:
        getter = getattr(self._canonical_policy, "last_generation", None)
        return copy.deepcopy(getter) if isinstance(getter, Mapping) else getter

    @property
    def last_candidate_generations(self) -> list[dict[str, Any]] | None:
        getter = getattr(self._canonical_policy, "last_candidate_generations", None)
        return copy.deepcopy(getter) if isinstance(getter, list) else getter

    @property
    def research_policy_identity(self) -> dict[str, Any]:
        return copy.deepcopy(self._identity)

    @property
    def last_action_metrics(self) -> dict[str, Any]:
        return self._canonical_policy.last_action_metrics

    def act_model_observation(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        """Act on an already-exported canonical SFT observation.

        Closed-loop callers must use :meth:`act`, which compacts a raw
        controller observation and binds local aliases on the returned action.
        Processor/generation canaries already start at the model-visible SFT
        boundary, so sending them through that adapter a second time would
        corrupt bounded history and compare different action protocols.
        """

        validate_policy_payload(observation)
        return self._canonical_policy.act(copy.deepcopy(dict(observation)))

    def act(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        validate_policy_payload(observation)
        return self._adapter.act(copy.deepcopy(dict(observation)))


def research_gemma_policy_factory(
    adapter_path: str | Path,
    *,
    base_model: str | None = None,
    base_revision: str | None = None,
    load_in_4bit: bool = True,
    local_files_only: bool = True,
    trust_remote_code: bool = False,
    prompt_profile: str | None = None,
    architecture: str | None = None,
    cache: bool = True,
    seed: int | None = None,
    rng: Any | None = None,
    generation: GenerationOptions | None = None,
) -> ResearchGemmaPolicy:
    """Load a research LoRA directly, without source/tree/hash qualification.

    ``generation`` selects the decoding; the default is greedy.  The bundle
    cache is keyed on the adapter and base, so a sampling policy and a greedy
    one share the loaded weights.
    """

    del seed, rng
    bundle, identity = _load_research_bundle(
        adapter_path=adapter_path,
        base_model=base_model,
        base_revision=base_revision,
        load_in_4bit=load_in_4bit,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        prompt_profile=prompt_profile,
        use_cache=cache,
        architecture=architecture,
    )
    if generation is None:
        return ResearchGemmaPolicy(bundle, identity)
    return ResearchGemmaPolicy(bundle, identity, generation=generation)


__all__ = [
    "GenerationOptions",
    "MEMORY_RELEASE_PROMPT_TOKENS",
    "MEMORY_RETRY_PAUSES",
    "PromptLimitError",
    "PROMPT_PROFILE_E2B",
    "PROMPT_PROFILE_NATIVE",
    "PROMPT_PROFILE_RELEASE",
    "PROMPT_PROFILE_SMALL_FORCED",
    "ResearchGemmaPolicy",
    "clear_research_policy_cache",
    "is_complete_history_view",
    "research_gemma_policy_factory",
    "is_out_of_memory_error",
    "release_device_memory",
    "usable_prompt_tokens",
]
