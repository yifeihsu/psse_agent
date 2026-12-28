#!/usr/bin/env python3
"""The pass's trainer (``research/minimal_env/train_sft.py``) with the base model loaded in float32.

    torchrun ... research/hpc/float32_check_20261228/float32_tools/train_sft.py [the trainer's options] --no-bf16

The trainer names the model's precision only for bf16 and fp16 (``--no-bf16`` leaves it to Transformers, which
loads a checkpoint in the precision it was saved in: bf16 for Gemma 4).  This launcher changes nothing in the
trainer: it gives the loading call float32 where no precision is asked for, says on standard error what was
loaded, and hands over to the trainer's own entry point.  With ``--no-bf16`` the trainer runs no autocast, so
every operation of the model, forward and backward, is float32.

The file is named as the trainer's so that the cell's ``run_trainer`` can call it by changing a folder.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_in_float32(loader: Any, torch: Any) -> None:
    """Make ``loader.from_pretrained`` load in float32 unless the call names a precision; say what was loaded."""
    original = loader.from_pretrained.__func__

    def from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> Any:
        asked = kwargs.get("dtype", kwargs.get("torch_dtype"))
        if asked is None:
            kwargs["dtype"] = torch.float32
        model = original(cls, *args, **kwargs)
        precisions = sorted({str(parameter.dtype) for parameter in model.parameters()})
        print(f"[float32 check] base model loaded as {', '.join(precisions)} (the call asked for {asked}); "
              f"TF32 in matmul {torch.backends.cuda.matmul.allow_tf32}, in cuDNN {torch.backends.cudnn.allow_tf32}; "
              f"float32 matmul precision {torch.get_float32_matmul_precision()}", file=sys.stderr, flush=True)
        return model

    loader.from_pretrained = classmethod(from_pretrained)


def main(argv: list[str] | None = None) -> int:
    import torch
    import transformers

    load_in_float32(transformers.AutoModelForMultimodalLM, torch)
    from research.minimal_env import train_sft

    return train_sft.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
