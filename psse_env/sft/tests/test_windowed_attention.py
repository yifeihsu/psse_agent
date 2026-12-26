from __future__ import annotations

import types
import unittest

try:
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
except Exception:  # pragma: no cover - the kernel needs both
    torch = None

from psse_env.sft import windowed_attention
from psse_env.sft.training import ATTENTION_IMPLEMENTATIONS
from psse_env.sft.windowed_attention import CALLS, WINDOWED_ATTENTION, build_windowed_attention


def _band(length: int, window: int):
    query = torch.arange(length)[:, None]
    key = torch.arange(length)[None, :]
    return ((key <= query) & (key > query - window))[None, None]


def _states(length: int, *, heads: int = 4, key_heads: int = 2, width: int = 8, batch: int = 1, seed: int = 0):
    generator = torch.Generator().manual_seed(seed + length)
    return [
        torch.randn(batch, count, length, width, generator=generator, dtype=torch.float64).requires_grad_()
        for count in (heads, key_heads, key_heads)
    ]


@unittest.skipIf(torch is None, "torch and transformers are needed")
class WindowedAttentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.forward = build_windowed_attention()
        self.module = types.SimpleNamespace(num_key_value_groups=2, is_causal=True)
        CALLS.update(windowed=0, stock=0)

    def _both(self, states, mask, window, **extra):
        ours, weights = self.forward(self.module, *states, mask, scaling=1.0, sliding_window=window, **extra)
        self.assertIsNone(weights)
        theirs, _ = sdpa_attention_forward(self.module, *states, mask, scaling=1.0, **extra)
        return ours, theirs

    def test_attention_over_the_window_equals_the_masked_dense_attention(self) -> None:
        # Lengths just past one window, on a block boundary, one past it, and several blocks with a ragged end.
        for length, window in ((9, 8), (16, 8), (17, 8), (64, 8), (203, 16), (300, 128)):
            for batch in (1, 2):
                with self.subTest(length=length, window=window, batch=batch):
                    states = _states(length, batch=batch)
                    mask = _band(length, window).expand(batch, 1, length, length)
                    ours, theirs = self._both(states, mask, window)
                    self.assertEqual(ours.shape, theirs.shape)
                    self.assertLess(float((ours - theirs).abs().max()), 1e-11)
                    for mine, stock in zip(torch.autograd.grad(ours.square().sum(), states),
                                           torch.autograd.grad(theirs.square().sum(), states)):
                        self.assertLess(float((mine - stock).abs().max()), 1e-11)
        self.assertEqual(CALLS["stock"], 0)
        self.assertEqual(CALLS["windowed"], 12)

    def test_keys_with_as_many_heads_as_the_queries_and_a_scale_other_than_one(self) -> None:
        self.module = types.SimpleNamespace(is_causal=True)
        states = _states(50, heads=4, key_heads=4)
        mask = _band(50, 8)
        ours, _ = self.forward(self.module, *states, mask, scaling=0.37, sliding_window=8)
        theirs, _ = sdpa_attention_forward(self.module, *states, mask, scaling=0.37)
        self.assertLess(float((ours - theirs).abs().max()), 1e-11)
        self.assertEqual(CALLS, {"windowed": 1, "stock": 0})

    def test_a_mask_given_as_zeros_and_minus_infinity_is_read_like_a_boolean_one(self) -> None:
        states = _states(40)
        boolean = _band(40, 8)
        additive = torch.zeros(1, 1, 40, 40, dtype=torch.float64).masked_fill(~boolean, float("-inf"))
        ours, theirs = self._both(states, additive, 8)
        self.assertLess(float((ours - theirs).abs().max()), 1e-11)
        self.assertEqual(CALLS, {"windowed": 1, "stock": 0})

    def test_every_call_that_is_not_plainly_a_window_goes_to_the_stock_function(self) -> None:
        length, window = 40, 8
        states = _states(length)
        band = _band(length, window)
        causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
        padded = band.clone()
        padded[..., 5] = False  # a padded key
        wider = _band(length, window + 1)
        hole = band.clone()
        hole[0, 0, 20, 17] = False
        cases = {
            "no window": dict(mask=causal, window=None),
            "sequence within one window": dict(mask=_band(8, window), window=window, states=_states(8)),
            "no mask (plain causal)": dict(mask=None, window=window),
            "full causal mask": dict(mask=causal, window=window),
            "a padded key": dict(mask=padded, window=window),
            "another window in the mask": dict(mask=wider, window=window),
            "a hole in the band": dict(mask=hole, window=window),
        }
        for name, case in cases.items():
            with self.subTest(name):
                CALLS.update(windowed=0, stock=0)
                chosen = case.get("states", states)
                ours, theirs = self._both(chosen, case["mask"], case["window"])
                self.assertEqual(CALLS, {"windowed": 0, "stock": 1})
                self.assertTrue(torch.equal(ours, theirs))
        # A decoding step: one query on cached keys.
        CALLS.update(windowed=0, stock=0)
        query = _states(1)[0]
        _, keys, values = _states(length)
        step_mask = torch.ones(1, 1, 1, length, dtype=torch.bool)
        ours, _ = self.forward(self.module, query, keys, values, step_mask, scaling=1.0, sliding_window=window)
        theirs, _ = sdpa_attention_forward(self.module, query, keys, values, step_mask, scaling=1.0)
        self.assertTrue(torch.equal(ours, theirs))
        # A layer that is not causal.
        self.module.is_causal = False
        ours, _ = self.forward(self.module, *states, band, scaling=1.0, sliding_window=window)
        self.assertEqual(CALLS, {"windowed": 0, "stock": 2})

    def test_the_mask_is_checked_once_and_a_changed_mask_again(self) -> None:
        length, window = 40, 8
        states = _states(length)
        mask = _band(length, window)
        check = self.forward.plain_causal_window
        self.assertTrue(check(mask, length, window))
        mask[0, 0, 30, 28] = False  # the same tensor, changed in place: the first answer is still the stored one
        self.assertTrue(check(mask, length, window))
        fresh = mask.clone()
        self.assertFalse(check(fresh, length, window))
        self.assertFalse(check(mask, length, window + 1))  # asked for another window
        del states

    def test_the_trainer_knows_the_name_and_registration_can_be_repeated(self) -> None:
        self.assertIn(WINDOWED_ATTENTION, ATTENTION_IMPLEMENTATIONS)
        import transformers.modeling_utils as modeling_utils

        self.assertEqual(windowed_attention.register_windowed_attention(), WINDOWED_ATTENTION)
        self.assertEqual(windowed_attention.register_windowed_attention(), WINDOWED_ATTENTION)
        interface = getattr(modeling_utils, "AttentionInterface", None)
        mapping = interface._global_mapping if interface is not None else modeling_utils.ALL_ATTENTION_FUNCTIONS
        self.assertTrue(callable(mapping[WINDOWED_ATTENTION]))


if __name__ == "__main__":
    unittest.main()
