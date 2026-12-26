"""Pretokenized assistant-only SFT collator."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .gates import GateError, PreparedExample


def resolve_pad_token_id(processor: Any) -> int:
    for candidate in (processor, getattr(processor, "tokenizer", None)):
        if candidate is None:
            continue
        pad = getattr(candidate, "pad_token_id", None)
        if pad is not None:
            return int(pad)
        eos = getattr(candidate, "eos_token_id", None)
        if eos is not None:
            return int(eos)
    raise GateError("Processor/tokenizer exposes neither pad_token_id nor eos_token_id.")


class AssistantOnlyCollator:
    """Pad pretokenized rows while preserving ``-100`` outside the target."""

    def __init__(
        self,
        processor: Any,
        *,
        padding_side: str = "right",
        required_side_inputs: Sequence[str] = (),
    ) -> None:
        if padding_side not in {"right", "left"}:
            raise GateError(f"padding_side must be 'right' or 'left', got {padding_side!r}.")
        normalized_side = tuple(dict.fromkeys(str(name) for name in required_side_inputs))
        unsupported = sorted(name for name in normalized_side if not name.endswith("token_type_ids"))
        if unsupported:
            raise GateError(f"Unsupported token-aligned side inputs requested: {unsupported}.")
        self.pad_token_id = resolve_pad_token_id(processor)
        self.padding_side = padding_side
        self.required_side_inputs = normalized_side

    def _pad(self, values: list[int], fill: int, count: int) -> list[int]:
        if count <= 0:
            return values
        pad = [fill] * count
        return (pad + values) if self.padding_side == "left" else (values + pad)

    def __call__(self, features: Sequence[PreparedExample | Mapping[str, Any]]) -> dict[str, Any]:
        try:
            import torch
        except Exception as exc:  # pragma: no cover - depends on training environment.
            raise GateError(f"torch is required for collation: {exc}") from exc
        if not features:
            raise GateError("AssistantOnlyCollator received an empty batch.")

        rows = [feature.model_record() if isinstance(feature, PreparedExample) else dict(feature) for feature in features]
        maximum = max(len(row["input_ids"]) for row in rows)
        keys = {"input_ids", "attention_mask", "labels", *self.required_side_inputs}
        for row in rows:
            keys.update(key for key in row if key.endswith("token_type_ids"))
        batches: dict[str, list[list[int]]] = {key: [] for key in keys}
        for row in rows:
            input_ids = list(row["input_ids"])
            attention_raw = row.get("attention_mask")
            attention = [1] * len(input_ids) if attention_raw is None else list(attention_raw)
            labels = list(row["labels"])
            if len(input_ids) != len(attention) or len(input_ids) != len(labels):
                raise GateError("Collator row has unaligned input_ids, attention_mask, or labels.")
            padding = maximum - len(input_ids)
            batches["input_ids"].append(self._pad(input_ids, self.pad_token_id, padding))
            batches["attention_mask"].append(self._pad(attention, 0, padding))
            batches["labels"].append(self._pad(labels, -100, padding))
            for key in keys - {"input_ids", "attention_mask", "labels"}:
                side_raw = row.get(key)
                values = [0] * len(input_ids) if side_raw is None else list(side_raw)
                if len(values) != len(input_ids):
                    raise GateError(f"Collator row has unaligned {key}.")
                batches[key].append(self._pad(values, 0, padding))
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batches.items()}
