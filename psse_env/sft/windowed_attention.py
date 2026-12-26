"""Sliding-window attention computed over the window only (attention implementation "sdpa_windowed").

Gemma 4's text stack has 40 "sliding_attention" layers among its 48: a token there may attend to itself
and the 1,023 tokens before it.  Transformers' "sdpa" implementation computes those layers like the 8
full ones: every query against every key, under a boolean band mask.  For a 13,000-token row that is
thirteen times the scores the layer uses, in forty layers, forward and backward.

The function here gives the same result from blocks.  The queries are cut into blocks of one window;
a block attends to the window of keys before it and to its own, which together hold every key any of
its queries may see, and a small mask (one block by two) keeps each query to its own window.  The work
is the row's length times two windows instead of the row's length squared.

It is used only where it is certain to be the same computation: a causal layer with a sliding window,
a whole sequence at once (queries and keys of the same length, so not a decoding step on a cache), a
sequence longer than the window, and a mask that is exactly "causal and within the window" (no padded
key, no overlay).  Every other call goes to the stock "sdpa" function unchanged.  The mask is checked
in full, once per mask (the layers of one forward pass share it).

The module imports nothing heavy until it is used, and can be run as a file:

    python psse_env/sft/windowed_attention.py --self-check [--quick] [--device cuda] [--bench]
"""

from __future__ import annotations

import atexit
import sys
import weakref
from typing import Any, Callable

WINDOWED_ATTENTION = "sdpa_windowed"
#: Calls of this process answered over the window, and calls handed to the stock function.
CALLS = {"windowed": 0, "stock": 0}
_REGISTERED = False


def build_windowed_attention() -> Callable[..., Any]:
    """The attention function, bound to the installed torch and Transformers."""
    import torch
    import torch.nn.functional as functional
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    checked: dict[int, tuple[Any, int, int, bool]] = {}
    block_masks: dict[tuple[int, int, str], Any] = {}

    def plain_causal_window(mask: Any, length: int, window: int) -> bool:
        """Whether ``mask`` lets each query see exactly itself and the ``window - 1`` keys before it."""
        if mask is None or mask.dim() != 4 or mask.shape[1] != 1 or tuple(mask.shape[-2:]) != (length, length):
            return False
        known = checked.get(id(mask))
        if known is not None and known[0]() is mask and known[1:3] == (length, window):
            return known[3]
        allowed = mask if mask.dtype == torch.bool else mask == 0
        seen = torch.clamp(torch.arange(1, length + 1, device=mask.device), max=window)
        plain = bool(
            (allowed.sum(dim=-1) == seen).all()  # as many keys as the window holds
            and not allowed.triu(diagonal=1).any()  # none after the query
            and not allowed.tril(diagonal=-window).any()  # none before its window
        )
        if len(checked) > 32:
            checked.clear()
        checked[id(mask)] = (weakref.ref(mask), length, window, plain)
        return plain

    def block_mask(blocks: int, window: int, device: Any) -> Any:
        """For each block of queries, which of its two windows of keys each query may see."""
        key = (blocks, window, str(device))
        mask = block_masks.get(key)
        if mask is None:
            query = torch.arange(window, device=device)[:, None]
            slot = torch.arange(2 * window, device=device)[None, :]
            # Slot j of block b is position (b - 1) * window + j; query i of block b is position b * window + i.
            band = (slot > query) & (slot <= query + window)
            mask = band.expand(blocks, 1, window, 2 * window).clone()
            mask[0, :, :, :window] = False  # nothing lies before the first block
            if len(block_masks) > 64:
                block_masks.clear()
            block_masks[key] = mask
        return mask

    def windowed(query: Any, key: Any, value: Any, window: int, dropout: float = 0.0, scaling: float | None = None) -> Any:
        """Attention of (batch, heads, length, width) queries over their windows; keys may have fewer heads."""
        batch, heads, length, width = query.shape
        key_heads = key.shape[1]
        blocks = -(-length // window)
        tail = blocks * window - length
        # One unused window in front of the keys, and the last block filled up; neither is ever attended to
        # by a real query, and what the filling queries return is cut off below.
        query = functional.pad(query, (0, 0, 0, tail))
        key = functional.pad(key, (0, 0, window, tail))
        value = functional.pad(value, (0, 0, window, tail))
        query = query.reshape(batch, heads, blocks, window, width).permute(0, 2, 1, 3, 4)
        query = query.reshape(batch * blocks, heads, window, width)

        def spans(states: Any) -> Any:
            cut = states.unfold(2, 2 * window, window)  # (batch, key heads, blocks, width, two windows)
            cut = cut.permute(0, 2, 1, 4, 3)  # (batch, blocks, key heads, two windows, width)
            if key_heads != heads:  # grouped keys: each key head serves heads // key_heads query heads in a row
                cut = cut[:, :, :, None].expand(batch, blocks, key_heads, heads // key_heads, 2 * window, width)
            return cut.reshape(batch * blocks, heads, 2 * window, width)

        mask = block_mask(blocks, window, query.device)
        if batch > 1:
            mask = mask.repeat(batch, 1, 1, 1)
        output = functional.scaled_dot_product_attention(
            query, spans(key), spans(value), attn_mask=mask, dropout_p=dropout, scale=scaling
        )
        output = output.reshape(batch, blocks, heads, window, width).permute(0, 2, 1, 3, 4)
        return output.reshape(batch, heads, blocks * window, width)[:, :, :length]

    def forward(
        module: Any,
        query: Any,
        key: Any,
        value: Any,
        attention_mask: Any,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        sliding_window: int | None = None,
        **kwargs: Any,
    ) -> tuple[Any, None]:
        length = query.shape[2]
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        if (
            sliding_window is None
            or not causal
            or length <= int(sliding_window)
            or key.shape[2] != length
            or value.shape[2] != length
            or query.shape[1] % key.shape[1] != 0
            or not plain_causal_window(attention_mask, length, int(sliding_window))
        ):
            CALLS["stock"] += 1
            return sdpa_attention_forward(
                module, query, key, value, attention_mask,
                dropout=dropout, scaling=scaling, is_causal=is_causal, sliding_window=sliding_window, **kwargs,
            )
        CALLS["windowed"] += 1
        output = windowed(query, key, value, int(sliding_window), dropout, scaling)
        return output.transpose(1, 2).contiguous(), None

    forward.windowed = windowed  # type: ignore[attr-defined]
    forward.plain_causal_window = plain_causal_window  # type: ignore[attr-defined]
    return forward


def _report_calls() -> None:
    if CALLS["windowed"] or CALLS["stock"]:
        print(
            f"[windowed attention] {CALLS['windowed']} calls computed over the window, "
            f"{CALLS['stock']} by the stock function",
            file=sys.stderr,
            flush=True,
        )


def register_windowed_attention() -> str:
    """Make "sdpa_windowed" a name Transformers accepts for ``attn_implementation``; returns the name."""
    global _REGISTERED
    if _REGISTERED:
        return WINDOWED_ATTENTION
    import transformers.modeling_utils as modeling_utils

    forward = build_windowed_attention()
    interface = getattr(modeling_utils, "AttentionInterface", None)
    if interface is not None:
        interface.register(WINDOWED_ATTENTION, forward)
    else:  # Transformers before the interface class: a plain mapping
        modeling_utils.ALL_ATTENTION_FUNCTIONS[WINDOWED_ATTENTION] = forward
    try:
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    except ImportError:  # older Transformers build their masks in the model
        pass
    else:
        AttentionMaskInterface.register(WINDOWED_ATTENTION, sdpa_mask)  # the masks "sdpa" gets
    atexit.register(_report_calls)
    _REGISTERED = True
    return WINDOWED_ATTENTION


def _band(length: int, window: int, device: Any) -> Any:
    import torch

    query = torch.arange(length, device=device)[:, None]
    key = torch.arange(length, device=device)[None, :]
    return ((key <= query) & (key > query - window))[None, None]


def self_check(device: str = "cpu", bench: bool = False, quick: bool = False) -> int:
    """Compare with the masked dense attention on random states; with ``bench`` time both at the pass's sizes.

    ``quick`` keeps to the small cases and also registers the kernel with the installed Transformers, which is
    all a login node should be asked for.
    """
    import time
    import types

    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    forward = build_windowed_attention()
    module = types.SimpleNamespace(num_key_value_groups=2, is_causal=True)
    worst = 0.0
    cases = ((37, 8), (64, 8), (65, 8)) + (() if quick else ((1000, 128), (5000, 1024)))
    for length, window in cases:
        generator = torch.Generator(device="cpu").manual_seed(length)
        states = [
            torch.randn(1, heads, length, 16, generator=generator, dtype=torch.float64).to(device).requires_grad_()
            for heads in (4, 2, 2)
        ]
        mask = _band(length, window, device)
        ours, _ = forward(module, *states, mask, scaling=1.0, sliding_window=window)
        theirs, _ = sdpa_attention_forward(module, *states, mask, scaling=1.0)
        ours_grads = torch.autograd.grad(ours.square().sum(), states)
        theirs_grads = torch.autograd.grad(theirs.square().sum(), states)
        error = max(
            float((ours - theirs).abs().max()),
            *(float((a - b).abs().max()) for a, b in zip(ours_grads, theirs_grads)),
        )
        worst = max(worst, error)
        print(f"length {length:5d} window {window:4d}: largest difference of outputs and gradients {error:.2e}")
    print(f"calls: {CALLS}")
    passed = worst < 1e-9 and CALLS["windowed"] == len(cases) and CALLS["stock"] == 0
    if quick:
        import transformers
        import transformers.modeling_utils as modeling_utils

        register_windowed_attention()
        interface = getattr(modeling_utils, "AttentionInterface", None)
        functions = interface._global_mapping if interface is not None else modeling_utils.ALL_ATTENTION_FUNCTIONS
        known = WINDOWED_ATTENTION in functions
        try:
            from transformers.masking_utils import AttentionMaskInterface
        except ImportError:
            masks = "this Transformers has no mask interface"
        else:
            masks = WINDOWED_ATTENTION in AttentionMaskInterface._global_mapping
            known = known and masks
        print(f"transformers {transformers.__version__} torch {torch.__version__}: "
              f"attention function registered {WINDOWED_ATTENTION in functions}, mask function registered {masks}")
        passed = passed and known
    print("self-check", "passed" if passed else "FAILED")
    if bench and passed and device != "cpu":
        module = types.SimpleNamespace(num_key_value_groups=2, is_causal=True)
        print("attention alone, bf16, 16 heads over 8 key heads of width 256, window 1024 (forward and backward, ms):")
        for length in (8842, 13246, 16950, 20529):
            states = [
                torch.randn(1, heads, length, 256, device=device, dtype=torch.bfloat16).requires_grad_()
                for heads in (16, 8, 8)
            ]
            mask = _band(length, 1024, device)
            timings = {}
            for name, function in (("dense", sdpa_attention_forward), ("windowed", forward)):
                extra = {"sliding_window": 1024} if name == "windowed" else {}
                spent = []
                for _ in range(4):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    output, _ = function(module, *states, mask, scaling=1.0, **extra)
                    torch.autograd.grad(output.float().square().sum(), states)
                    torch.cuda.synchronize()
                    spent.append(time.perf_counter() - begin)
                timings[name] = 1000 * min(spent[1:])
                del output
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(
                f"  {length:6d} tokens: dense {timings['dense']:8.1f}  windowed {timings['windowed']:8.1f}  "
                f"ratio {timings['dense'] / timings['windowed']:5.2f}  (peak so far {peak:.1f} GiB)"
            )
            del states, mask
    return 0 if passed else 1


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if "--self-check" not in arguments:
        raise SystemExit(__doc__)
    chosen = arguments[arguments.index("--device") + 1] if "--device" in arguments else "cpu"
    raise SystemExit(self_check(chosen, bench="--bench" in arguments, quick="--quick" in arguments))
