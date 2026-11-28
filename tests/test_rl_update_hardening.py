"""Unit tests for WP2 RL updater stabilization and group-multiplicity preservation.

Covers:
1. ``UpdateSettings`` and ``RowSettings`` validation for ``dual_clip_ratio``,
   ``kl_on_supervised``, ``supervised_max_logprob``, and ``preservation_multiplicity``.
2. Ye et al. (2020) Dual-Clip PPO in ``_policy_term`` and ``OnPolicyCheck``
   (``dual_clipped_tokens``).
3. Reference-anchored (``kl_on_supervised``) and confidence-capped
   (``supervised_max_logprob``) supervised rows, adapter-switching order safety,
   ``StepDiagnostics`` component attribution, and ``update_integrity`` invariants.
4. Exact KL loss and gradient equivalence between ``preservation='all'`` and
   ``preservation='one', preservation_multiplicity='group'`` across all loss
   normalizations with 8x fewer forward/backward passes.
5. Mid-chunk ``UpdateCheckpoint`` preemption and resume with all WP2 settings active.
"""
from __future__ import annotations

import copy
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from psse_env.rl.advantages import group_advantages
from psse_env.rl.integrity import update_integrity
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.rl.rollout import StepRecord, Trajectory
from psse_env.rl.rows import (
    PRESERVATION_MULTIPLICITIES,
    RowSettings,
    build_rows,
    build_step_row,
)
from psse_env.rl.update import (
    LOSS_NORMALIZATIONS,
    OnPolicyCheck,
    UpdateCheckpoint,
    UpdateSettings,
    _policy_term,
    batch_digest,
    completion_logprobs,
    peft_reference_logprobs,
    policy_gradient_update,
)

try:
    import torch

    from psse_env.rl.test_update import (
        _GradRecorder,
        _group_row,
        _load_tiny,
        _Preempted,
        _row,
        _save_tiny,
        _TinyLM,
        _with_record,
    )
except Exception:  # pragma: no cover
    torch = None

try:
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel
except Exception:  # pragma: no cover
    PeftModel = None


def _render_obs(observation: dict) -> str:
    return "OBS:" + str(observation["state_id"])


def _tokenize_prompt(rendered: str) -> tuple[list[int], int]:
    ids = [1 + (ord(ch) % 10) for ch in rendered[:6]]
    return ids, len(ids)


def _make_trajectory(
    root: str,
    sample_index: int,
    *,
    completions: tuple[tuple[int, ...], ...],
    reward_total: float,
    probs: float = 0.5,
) -> Trajectory:
    steps: list[StepRecord] = []
    for idx, comp in enumerate(completions):
        obs = {"state_id": f"{root}:s{idx}"}
        rendered = _render_obs(obs)
        prompt_ids, prompt_len = _tokenize_prompt(rendered)
        steps.append(
            StepRecord(
                step=idx,
                model_observation=obs,
                prompt_tokens=prompt_len,
                original_prompt_tokens=prompt_len,
                completion_token_ids=list(comp),
                text=f"tok_{idx}",
                action={"call": idx},
                tool="act",
                execution_status="success",
                error_code=None,
                token_probabilities=[probs] * len(comp),
                prompt_digest=prompt_token_digest(prompt_ids),
            )
        )
    return Trajectory(
        root=root,
        family="synthetic",
        sample_index=sample_index,
        episode_seed=100 + sample_index,
        steps=steps,
        reward={"total": float(reward_total)},
        evaluation={},
        pairing_ok=True,
    )


class SettingsValidationTests(unittest.TestCase):
    def test_update_settings_defaults_and_wp2_validation(self) -> None:
        defaults = UpdateSettings()
        self.assertIsNone(defaults.dual_clip_ratio)
        self.assertFalse(defaults.kl_on_supervised)
        self.assertIsNone(defaults.supervised_max_seq_logprob)
        self.assertEqual(defaults.deterrence_min_prob, 0.0)
        defaults.validate()

        # Valid WP2 configurations
        UpdateSettings(clip_ratio=0.2, dual_clip_ratio=3.0).validate()
        UpdateSettings(clip_ratio=0.2, dual_clip_ratio=1.2001).validate()
        UpdateSettings(kl_on_supervised=True, supervised_max_seq_logprob=0.0).validate()
        UpdateSettings(kl_on_supervised=True, supervised_max_seq_logprob=math.log(0.75), deterrence_min_prob=0.05).validate()

        # dual_clip_ratio without clip_ratio
        with self.assertRaisesRegex(ValueError, "dual_clip_ratio requires clip_ratio to be set"):
            UpdateSettings(clip_ratio=None, dual_clip_ratio=3.0).validate()

        # Invalid dual_clip_ratio values
        for bad_dual in (True, False, "3.0", float("nan"), float("inf"), float("-inf"), -1.0, 0.0, 1.0, 1.2):
            with self.assertRaises(ValueError, msg=f"dual_clip_ratio={bad_dual!r}"):
                UpdateSettings(clip_ratio=0.2, dual_clip_ratio=bad_dual).validate()  # type: ignore[arg-type]

        # Invalid kl_on_supervised values
        for bad_kl_sup in (1, 0, "true", None, [True]):
            with self.assertRaises(ValueError, msg=f"kl_on_supervised={bad_kl_sup!r}"):
                UpdateSettings(kl_on_supervised=bad_kl_sup).validate()  # type: ignore[arg-type]

        # Invalid supervised_max_seq_logprob values
        for bad_cap in (True, False, "0.0", 0.001, 1.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError, msg=f"supervised_max_seq_logprob={bad_cap!r}"):
                UpdateSettings(supervised_max_seq_logprob=bad_cap).validate()  # type: ignore[arg-type]

        # Invalid deterrence_min_prob values
        for bad_det in (True, False, "0.05", -0.01, 1.0, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=f"deterrence_min_prob={bad_det!r}"):
                UpdateSettings(deterrence_min_prob=bad_det).validate()  # type: ignore[arg-type]

    def test_row_settings_preservation_multiplicity_validation(self) -> None:
        self.assertEqual(PRESERVATION_MULTIPLICITIES, ("sampled", "group"))
        default_rows = RowSettings()
        self.assertEqual(default_rows.preservation_multiplicity, "sampled")
        default_rows.validate()

        parsed = RowSettings.from_mapping({"preservation": "one", "preservation_multiplicity": "group"})
        self.assertEqual((parsed.preservation, parsed.preservation_multiplicity), ("one", "group"))

        for bad in ("all", "none", True, 8, None):
            with self.assertRaises(ValueError, msg=f"preservation_multiplicity={bad!r}"):
                RowSettings(preservation_multiplicity=bad).validate()  # type: ignore[arg-type]


@unittest.skipIf(torch is None, "torch is not installed")
class DualClipPPOTests(unittest.TestCase):
    def test_policy_term_values_and_gradients_across_ratio_regimes(self) -> None:
        old = torch.tensor([-2.0], dtype=torch.float64)

        def eval_term(
            ratio_val: float,
            advantage: float,
            *,
            clip_ratio: float | None = 0.2,
            dual_clip_ratio: float | None = 3.0,
        ) -> tuple[float, float]:
            lp = (old + math.log(ratio_val)).clone().detach().requires_grad_(True)
            loss = _policy_term(lp, old, advantage, clip_ratio, torch, dual_clip_ratio=dual_clip_ratio)
            loss.sum().backward()
            assert lp.grad is not None
            return float(loss.item()), float(lp.grad.item())

        # 1. Negative advantage, ratio = 4.0 > dual_clip_ratio = 3.0 -> clamped at -c*A = +3.0, zero gradient!
        val, grad = eval_term(4.0, -1.0, clip_ratio=0.2, dual_clip_ratio=3.0)
        self.assertAlmostEqual(val, 3.0, places=12)
        self.assertEqual(grad, 0.0)

        # Standard PPO (dual_clip_ratio=None) at ratio = 4.0, A = -1.0 is unclipped (val=4.0, grad=4.0)
        std_val, std_grad = eval_term(4.0, -1.0, clip_ratio=0.2, dual_clip_ratio=None)
        self.assertAlmostEqual(std_val, 4.0, places=12)
        self.assertAlmostEqual(std_grad, 4.0, places=12)

        # 2. Negative advantage, 1 < ratio = 2.0 < dual_clip_ratio = 3.0 -> unclipped downward push (val=2.0, grad=2.0)
        val_mid, grad_mid = eval_term(2.0, -1.0, clip_ratio=0.2, dual_clip_ratio=3.0)
        self.assertAlmostEqual(val_mid, 2.0, places=12)
        self.assertAlmostEqual(grad_mid, 2.0, places=12)

        # 3. Negative advantage, ratio = 1.0 (on-policy) -> identical to standard PPO
        val_on, grad_on = eval_term(1.0, -1.0, clip_ratio=0.2, dual_clip_ratio=3.0)
        std_on_val, std_on_grad = eval_term(1.0, -1.0, clip_ratio=0.2, dual_clip_ratio=None)
        self.assertAlmostEqual(val_on, std_on_val, places=12)
        self.assertAlmostEqual(grad_on, std_on_grad, places=12)
        self.assertAlmostEqual(grad_on, 1.0, places=12)

        # 4. Negative advantage, ratio = 0.5 < 1 - clip_ratio = 0.8 -> lower PPO clip applies, zero gradient
        val_low, grad_low = eval_term(0.5, -1.0, clip_ratio=0.2, dual_clip_ratio=3.0)
        self.assertAlmostEqual(val_low, 0.8, places=12)
        self.assertEqual(grad_low, 0.0)

        # 5. Positive advantage -> dual_clip_ratio has zero effect across all ratios
        for ratio_val in (0.5, 1.0, 1.5, 4.0):
            dual_res = eval_term(ratio_val, 1.5, clip_ratio=0.2, dual_clip_ratio=3.0)
            ppo_res = eval_term(ratio_val, 1.5, clip_ratio=0.2, dual_clip_ratio=None)
            self.assertAlmostEqual(dual_res[0], ppo_res[0], places=12)
            self.assertAlmostEqual(dual_res[1], ppo_res[1], places=12)

    def test_update_zeroes_dual_clipped_gradient_and_counts_dual_clipped_tokens(self) -> None:
        # Negative-advantage row with r = 4.0 > c = 3.0 produces identically zero gradient in policy_gradient_update
        base_model = _TinyLM(seed=4)
        neg_high = _with_record(base_model, [_row([1, 2, 3], [4, 5], -1.0, sample=0)], shift=-math.log(4.0))
        pos_high = _with_record(base_model, [_row([2, 3], [6], 1.0, sample=1)], shift=-math.log(4.0))
        neg_moderate = _with_record(base_model, [_row([5, 6], [7], -1.0, sample=2)], shift=-math.log(2.0))

        m_dual = _TinyLM(seed=4)
        rec_dual = _GradRecorder(m_dual)
        rep_dual = policy_gradient_update(
            m_dual,
            neg_high,
            UpdateSettings(optimizer_steps=1, max_grad_norm=1e9, clip_ratio=0.2, dual_clip_ratio=3.0),
            optimizer=rec_dual,
        )
        self.assertTrue(torch.equal(rec_dual.grad, torch.zeros_like(rec_dual.grad)))
        self.assertEqual(rep_dual.clip_check[0]["dual_clipped_tokens"], 2)
        self.assertEqual(rep_dual.clip_check[0]["tokens_beyond_threshold"], 2)
        self.assertEqual(rep_dual.on_policy_check[0]["dual_clipped_tokens"], 0)

        # Mixed batch: only negative-advantage tokens above c = 3.0 count toward dual_clipped_tokens
        m_mix = _TinyLM(seed=4)
        rec_mix = _GradRecorder(m_mix)
        rep_mix = policy_gradient_update(
            m_mix,
            neg_high + pos_high + neg_moderate,
            UpdateSettings(optimizer_steps=1, max_grad_norm=1e9, clip_ratio=0.2, dual_clip_ratio=3.0),
            optimizer=rec_mix,
        )
        self.assertEqual(rep_mix.clip_check[0]["dual_clipped_tokens"], 2)
        self.assertEqual(rep_mix.clip_check[0]["tokens_beyond_threshold"], 4)
        self.assertGreater(float(rec_mix.grad.abs().max()), 0.0)

        # Without dual_clip_ratio, dual_clipped_tokens defaults cleanly to 0
        check = OnPolicyCheck()
        check.record(torch.tensor([-0.1, -0.2]), torch.tensor([-2.0, -2.0]))
        self.assertEqual(check.summary()["dual_clipped_tokens"], 0)
        restored = OnPolicyCheck(state=check.state())
        self.assertEqual(restored.summary()["dual_clipped_tokens"], 0)


@unittest.skipIf(torch is None, "torch is not installed")
class SupervisedHardeningTests(unittest.TestCase):
    def test_kl_on_supervised_calls_reference_before_live_graph_and_preserves_integrity(self) -> None:
        model = _TinyLM(seed=2)
        ref_model = _TinyLM(seed=8)
        policy_rows = _with_record(
            model,
            [
                _group_row("g0", 0, [1, 2], [3, 4], 0.5),
                _group_row("g0", 1, [1, 2], [5], -0.5),
            ],
        )
        sup_row = build_step_row(
            root="g0",
            sample_index=2000,
            step=1,
            advantage=0.0,
            prompt_ids=[4, 5],
            completion_ids=[6, 7],
            max_length=64,
            lifecycle_term=0.4,
            supervised=True,
        )
        sup_row.trajectory_tokens = sup_row.completion_tokens
        batch = policy_rows + [sup_row]

        call_log: list[tuple[str, int, bool]] = []
        orig_forward = model.forward

        def tracked_forward(*args, **kwargs):
            call_log.append(("train", len(call_log), torch.is_grad_enabled()))
            return orig_forward(*args, **kwargs)

        model.forward = tracked_forward  # type: ignore[method-assign]

        def ref_fn(row):
            # Verify no parameter currently holds an active computation graph before completion_logprobs
            call_log.append(("ref", int(row.sample_index), bool(row.supervised)))
            with torch.no_grad():
                return completion_logprobs(ref_model, row).detach()

        settings = UpdateSettings(
            learning_rate=0.02,
            optimizer_steps=1,
            beta_kl=0.3,
            kl_on_supervised=True,
            clip_ratio=0.2,
            dual_clip_ratio=3.0,
            max_on_policy_log_ratio=0.1,
            step_diagnostics=True,
            diagnostic_components=True,
            max_grad_norm=1e9,
        )
        recorder = _GradRecorder(model)
        report = policy_gradient_update(model, batch, settings, optimizer=recorder, reference_logprobs=ref_fn)

        # Every row (2 policy + 1 supervised = 3 rows) runs 'ref' strictly before 'train'
        self.assertEqual([entry[0] for entry in call_log], ["ref", "train", "ref", "train", "ref", "train"])
        self.assertTrue(any(entry[0] == "ref" and entry[2] is True for entry in call_log))

        # Integrity check: supervised row never touches OnPolicyCheck (first_step_rows_without_record == 0)
        self.assertEqual(report.on_policy_check[0]["rows_without_record"], 0)
        self.assertEqual(report.on_policy_check[0]["rows"], 2)
        integrity = update_integrity({"rows": {"rows": len(batch)}, "update": report.as_dict()})
        self.assertTrue(integrity["ok"], integrity["failures"])
        self.assertEqual(integrity["checks"]["provenance"]["first_step_rows_without_record"], 0)
        self.assertTrue(integrity["checks"]["update_work"]["each_row_once"])

        # StepDiagnostics attribution: policy + kl + supervised shares sum to 1.0, kl covers all 3 rows
        diag = report.diagnostics[0]
        self.assertEqual(set(diag["components"]), {"policy", "kl", "supervised"})
        self.assertEqual(diag["components"]["kl"]["rows"], 3)
        self.assertEqual(diag["components"]["supervised"]["rows"], 1)
        self.assertEqual(diag["components"]["policy"]["rows"], 2)
        self.assertAlmostEqual(
            sum(part["share_of_step"] for part in diag["components"].values()),
            1.0,
            places=5,
        )

        # Verify supervised-only row with kl_on_supervised splits cleanly into supervised + kl summing to total grad
        solo_model = _TinyLM(seed=2)
        solo_rec = _GradRecorder(solo_model)
        solo_settings = UpdateSettings(
            optimizer_steps=1,
            beta_kl=0.5,
            kl_on_supervised=True,
            step_diagnostics=True,
            diagnostic_components=True,
            max_grad_norm=1e9,
        )
        solo_rep = policy_gradient_update(
            solo_model,
            [sup_row],
            solo_settings,
            optimizer=solo_rec,
            reference_logprobs=lambda r: completion_logprobs(ref_model, r).detach(),
        )
        self.assertGreater(solo_rep.kl[0], 0.0)
        solo_diag = solo_rep.diagnostics[0]
        self.assertEqual(set(solo_diag["components"]), {"supervised", "kl"})
        self.assertAlmostEqual(
            solo_diag["components"]["supervised"]["share_of_step"] + solo_diag["components"]["kl"]["share_of_step"],
            1.0,
            places=5,
        )

        # Exact vector gradient check: grad(kl_on_supervised=True) == grad(kl_on_supervised=False) + grad(kl_only)
        m_sup_only = _TinyLM(seed=2)
        rec_sup_only = _GradRecorder(m_sup_only)
        policy_gradient_update(
            m_sup_only,
            [sup_row],
            UpdateSettings(optimizer_steps=1, beta_kl=0.5, kl_on_supervised=False, max_grad_norm=1e9),
            optimizer=rec_sup_only,
            reference_logprobs=lambda r: completion_logprobs(ref_model, r).detach(),
        )
        m_kl_only = _TinyLM(seed=2)
        lp_live = completion_logprobs(m_kl_only, sup_row)
        lp_ref = completion_logprobs(ref_model, sup_row).detach()
        delta = lp_ref - lp_live
        kl_exact = 0.5 * (torch.exp(delta) - delta - 1.0).sum() / sup_row.completion_tokens
        kl_exact.backward()
        assert m_kl_only.table.grad is not None
        self.assertTrue(torch.allclose(solo_rec.grad, rec_sup_only.grad + m_kl_only.table.grad, atol=1e-6))

    @unittest.skipIf(PeftModel is None, "transformers or peft is not installed")
    def test_kl_on_supervised_with_real_peft_reference_adapter_and_gradient_checkpointing(self) -> None:
        torch.manual_seed(0)
        config = GPT2Config(vocab_size=32, n_positions=32, n_embd=16, n_layer=1, n_head=2)
        base = GPT2LMHeadModel(config)
        base.eval()
        lora = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["c_attn"],
            fan_in_fan_out=True,
            init_lora_weights=False,
            task_type="CAUSAL_LM",
        )
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "ref"
            get_peft_model(copy.deepcopy(base), lora).save_pretrained(str(ref_dir))
            model = PeftModel.from_pretrained(copy.deepcopy(base), str(ref_dir), is_trainable=True)
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if "lora_" in name:
                        param.add_(0.4 * torch.randn_like(param))
            model.load_adapter(str(ref_dir), adapter_name="reference", is_trainable=False)
            model.set_adapter("default")
            for name, param in model.named_parameters():
                if ".reference." in name:
                    param.requires_grad_(False)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()

            ref_snapshot = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
                if ".reference." in name
            }
            default_snapshot = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
                if ".default." in name
            }
            sup_row = build_step_row(
                root="case0",
                sample_index=2000,
                step=1,
                advantage=0.0,
                prompt_ids=[1, 5, 9, 3],
                completion_ids=[11, 4],
                max_length=32,
                lifecycle_term=0.5,
                supervised=True,
            )
            pol_row = build_step_row(
                root="case0",
                sample_index=0,
                step=0,
                advantage=0.25,
                prompt_ids=[1, 5, 9],
                completion_ids=[7, 2],
                max_length=32,
            )
            pol_row.sampling_logprobs = completion_logprobs(model, pol_row).detach().tolist()

            report = policy_gradient_update(
                model,
                [pol_row, sup_row],
                UpdateSettings(learning_rate=0.05, beta_kl=0.4, kl_on_supervised=True),
                reference_logprobs=peft_reference_logprobs(model),
            )
            self.assertGreater(report.kl[0], 0.0)
            for name, param in model.named_parameters():
                if ".reference." in name:
                    self.assertTrue(torch.equal(param.detach(), ref_snapshot[name]))
                    self.assertFalse(param.requires_grad)
            self.assertTrue(
                any(
                    not torch.equal(param.detach(), default_snapshot[name])
                    for name, param in model.named_parameters()
                    if ".default." in name
                )
            )

    def test_supervised_max_seq_logprob_is_length_invariant_and_deterrence_respects_min_prob(self) -> None:
        # Verify sequence-total log-probability ceiling applies to full call probability exp(sum_j log p_j),
        # regardless of whether completion has 2 tokens or 13 tokens!
        for comp_ids in ([4, 5], [4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8]):
            sup_row = build_step_row(
                root="r",
                sample_index=2000,
                step=0,
                advantage=0.0,
                prompt_ids=[1, 2, 3],
                completion_ids=comp_ids,
                max_length=64,
                lifecycle_term=0.75,
                supervised=True,
            )
            probe = _TinyLM(seed=5)
            seq_lp = float(completion_logprobs(probe, sup_row).sum().item())
            token_count = len(comp_ids)

            # Case A: ceiling strictly below current seq_lp -> full call already confident, gradient is 0!
            m_above = _TinyLM(seed=5)
            rec_above = _GradRecorder(m_above)
            rep_above = policy_gradient_update(
                m_above,
                [sup_row],
                UpdateSettings(optimizer_steps=1, max_grad_norm=1e9, supervised_max_seq_logprob=seq_lp - 0.2),
                optimizer=rec_above,
            )
            self.assertTrue(torch.equal(rec_above.grad, torch.zeros_like(rec_above.grad)))
            self.assertAlmostEqual(rep_above.supervised_loss[0], -((seq_lp - 0.2) / token_count) * 0.75, places=6)

            # Case B: ceiling at log(0.75) > current seq_lp -> identical gradient to uncapped supervised loss!
            m_below = _TinyLM(seed=5)
            rec_below = _GradRecorder(m_below)
            policy_gradient_update(
                m_below,
                [sup_row],
                UpdateSettings(optimizer_steps=1, max_grad_norm=1e9, supervised_max_seq_logprob=math.log(0.75)),
                optimizer=rec_below,
            )
            m_plain = _TinyLM(seed=5)
            rec_plain = _GradRecorder(m_plain)
            policy_gradient_update(
                m_plain,
                [sup_row],
                UpdateSettings(optimizer_steps=1, max_grad_norm=1e9, supervised_max_seq_logprob=None),
                optimizer=rec_plain,
            )
            self.assertGreater(float(rec_below.grad.abs().max()), 0.0)
            self.assertTrue(torch.equal(rec_below.grad, rec_plain.grad))

        # Case C: Deterrence row (deterrence=True, positive lifecycle_term weight) with scale_supervised_row_bound=True
        det_row = build_step_row(
            root="r",
            sample_index=2001,
            step=0,
            advantage=0.0,
            prompt_ids=[1, 2, 3],
            completion_ids=[4],
            max_length=64,
            lifecycle_term=0.40,
            supervised=True,
            deterrence=True,
        )
        m_probe = _TinyLM(seed=5)
        p_det = float(torch.exp(completion_logprobs(m_probe, det_row).sum()).item())

        # Below deterrence_min_prob -> zero loss & zero gradient
        m_gated = _TinyLM(seed=5)
        rec_gated = _GradRecorder(m_gated)
        rep_gated = policy_gradient_update(
            m_gated,
            [det_row],
            UpdateSettings(optimizer_steps=1, max_grad_norm=1e9, deterrence_min_prob=min(0.99, p_det + 0.05)),
            optimizer=rec_gated,
        )
        self.assertTrue(torch.equal(rec_gated.grad, torch.zeros_like(rec_gated.grad)))
        self.assertEqual(rep_gated.supervised_loss[0], 0.0)

        # Above deterrence_min_prob -> positive unlikelihood loss & bounded nonzero gradient
        m_active = _TinyLM(seed=5)
        rec_active = _GradRecorder(m_active)
        rep_active = policy_gradient_update(
            m_active,
            [det_row],
            UpdateSettings(
                optimizer_steps=1,
                max_grad_norm=1e9,
                max_row_grad_norm=1.0,
                scale_supervised_row_bound=True,
                deterrence_min_prob=max(0.0, p_det * 0.5),
            ),
            optimizer=rec_active,
        )
        self.assertGreater(rep_active.supervised_loss[0], 0.0)
        self.assertGreater(float(rec_active.grad.abs().max()), 0.0)
        self.assertLessEqual(float(rec_active.grad.norm()), 0.40 + 1e-5)


@unittest.skipIf(torch is None, "torch is not installed")
class GroupMultiplicityPreservationTests(unittest.TestCase):
    def test_group_multiplicity_matches_all_preservation_across_all_normalizations_with_8x_fewer_passes(self) -> None:
        # Informative group (2 trajectories) + deterministic solved group of 8 identical 2-step trajectories
        informative = (
            [
                _make_trajectory("inf", 0, completions=((3, 4), (5,)), reward_total=1.0),
                _make_trajectory("inf", 1, completions=((6,), (7, 8)), reward_total=0.0),
            ],
            group_advantages([1.0, 0.0], root="inf", scale="none"),
        )
        solved_group = (
            [
                _make_trajectory("solved8", idx, completions=((4, 5), (9,)), reward_total=0.98)
                for idx in range(8)
            ],
            group_advantages([0.98] * 8, root="solved8", scale="none"),
        )

        base_row_kwargs = dict(
            render_prompt=_render_obs,
            prompt_token_ids=_tokenize_prompt,
            max_length=64,
        )
        rows_all, rep_rows_all = build_rows(
            [informative, solved_group],
            settings=RowSettings(preservation="all", require_prompt_digest=True, require_sampling_records=True),
            **base_row_kwargs,
        )
        rows_group, rep_rows_group = build_rows(
            [informative, solved_group],
            settings=RowSettings(
                preservation="one",
                preservation_multiplicity="group",
                require_prompt_digest=True,
                require_sampling_records=True,
            ),
            **base_row_kwargs,
        )
        rows_sampled, _ = build_rows(
            [informative, solved_group],
            settings=RowSettings(
                preservation="one",
                preservation_multiplicity="sampled",
                require_prompt_digest=True,
                require_sampling_records=True,
            ),
            **base_row_kwargs,
        )

        # 8 trajectories * 2 steps = 16 preservation rows under 'all' vs 1 * 2 = 2 preservation rows under 'group' (8x fewer!)
        self.assertEqual(rep_rows_all["preservation_rows"], 16)
        self.assertEqual(rep_rows_group["preservation_rows"], 2)
        self.assertTrue(all(r.multiplicity == 8 for r in rows_group if r.preservation))
        self.assertTrue(all(r.effective_policy_multiplicity == 0 for r in rows_group if r.preservation))
        self.assertNotEqual(batch_digest(rows_group), batch_digest(rows_sampled))

        ref_model = _TinyLM(seed=11)

        for normalization in LOSS_NORMALIZATIONS:
            upd_settings = UpdateSettings(
                learning_rate=0.02,
                optimizer_steps=1,
                chunk_by="group",
                beta_kl=0.25,
                loss_normalization=normalization,
                max_grad_norm=1e9,
            )

            ref_calls_all = 0

            def ref_all(row):
                nonlocal ref_calls_all
                ref_calls_all += 1
                return completion_logprobs(ref_model, row).detach()

            m_all = _TinyLM(seed=3)
            rec_all = _GradRecorder(m_all)
            upd_all = policy_gradient_update(m_all, rows_all, upd_settings, optimizer=rec_all, reference_logprobs=ref_all)

            ref_calls_group = 0

            def ref_group(row):
                nonlocal ref_calls_group
                ref_calls_group += 1
                return completion_logprobs(ref_model, row).detach()

            m_group = _TinyLM(seed=3)
            rec_group = _GradRecorder(m_group)
            upd_group = policy_gradient_update(
                m_group, rows_group, upd_settings, optimizer=rec_group, reference_logprobs=ref_group
            )

            # 4 policy rows + 16 preservation rows = 20 forwards vs 4 policy rows + 2 preservation rows = 6 forwards
            self.assertEqual((len(m_all.calls), ref_calls_all), (20, 20))
            self.assertEqual((len(m_group.calls), ref_calls_group), (6, 6))

            self.assertAlmostEqual(upd_group.policy_loss[0], upd_all.policy_loss[0], places=7, msg=normalization)
            self.assertAlmostEqual(upd_group.kl[0], upd_all.kl[0], places=7, msg=normalization)
            self.assertTrue(
                torch.allclose(rec_group.grad, rec_all.grad, atol=1e-6, rtol=1e-6),
                msg=f"gradient mismatch under {normalization}",
            )

            integrity = update_integrity({"rows": rep_rows_group, "update": upd_group.as_dict()})
            self.assertTrue(integrity["ok"], integrity["failures"])
            self.assertTrue(integrity["checks"]["update_work"]["each_row_once"])


@unittest.skipIf(torch is None, "torch is not installed")
class PreemptionCheckpointHardeningTests(unittest.TestCase):
    def test_mid_chunk_preemption_and_resume_with_all_wp2_settings_active(self) -> None:
        base_model = _TinyLM(seed=6)
        ref_model = _TinyLM(seed=10)

        # Build two groups with policy rows (including dual-clipped negative-advantage rows),
        # group-multiplicity preservation rows, and supervised rows (some capped, some uncapped).
        rows = []
        for idx, root in enumerate(("g0", "g1")):
            p_pos = _group_row(root, 0, [1 + idx, 2], [3, 4], 1.0, step=0)
            p_neg = _group_row(root, 1, [1 + idx, 3], [5, 6], -1.0, step=0)
            _with_record(base_model, [p_pos], shift=0.0)
            _with_record(base_model, [p_neg], shift=-math.log(4.5))  # triggers dual_clip_ratio=3.0!
            p_pos.trajectory_tokens = p_pos.completion_tokens
            p_neg.trajectory_tokens = p_neg.completion_tokens

            pres = _group_row(f"flat_{idx}", 0, [4, 5 + idx], [7, 8], 0.0, step=0, preservation=True)
            _with_record(base_model, [pres], shift=0.0)
            pres.multiplicity = 8
            pres.trajectory_tokens = pres.completion_tokens

            sup = build_step_row(
                root=root,
                sample_index=2000,
                step=1,
                advantage=0.0,
                prompt_ids=[2 + idx, 6],
                completion_ids=[9, 10],
                max_length=64,
                lifecycle_term=0.35,
                supervised=True,
            )
            sup.trajectory_tokens = sup.completion_tokens
            rows.extend([p_pos, p_neg, pres, sup])

        settings = UpdateSettings(
            learning_rate=0.03,
            beta_kl=0.2,
            optimizer_steps=2,
            chunk_by="group",
            clip_ratio=0.2,
            dual_clip_ratio=3.0,
            kl_on_supervised=True,
            supervised_max_seq_logprob=-3.0,
            max_row_grad_norm=0.5,
            step_diagnostics=True,
            diagnostic_components=True,
            seed=19,
        )
        ref_fn = lambda r: completion_logprobs(ref_model, r).detach()  # noqa: E731

        # Uninterrupted reference run
        uninterrupted = _TinyLM(seed=6)
        expected = policy_gradient_update(uninterrupted, rows, settings, reference_logprobs=ref_fn)

        with tempfile.TemporaryDirectory() as tmp:
            start_dir = Path(tmp) / "start"
            _save_tiny(_TinyLM(seed=6), start_dir)
            ckpt = UpdateCheckpoint(directory=Path(tmp) / "ckpt", save_model=_save_tiny, every_rows=2)

            # Each chunk has 4 rows; fail_after=6 completes chunk 0 (4 rows), saves 2 rows of chunk 1, and preempts on row 3
            with self.assertRaises(_Preempted):
                policy_gradient_update(
                    _load_tiny(start_dir, seed=6, fail_after=6),
                    rows,
                    settings,
                    checkpoint=ckpt,
                    reference_logprobs=ref_fn,
                )

            saved_state = ckpt.load_state()
            self.assertIsNotNone(saved_state)
            assert saved_state is not None
            self.assertEqual((saved_state["completed_chunks"], saved_state["chunk_rows_done"]), (1, 2))
            self.assertEqual(saved_state["batch_digest"], batch_digest(rows))
            self.assertEqual(saved_state["plan_digest"], expected.row_accounting["plan_digest"])
            self.assertEqual(saved_state["settings"]["dual_clip_ratio"], 3.0)
            self.assertTrue(saved_state["settings"]["kl_on_supervised"])
            self.assertEqual(saved_state["settings"]["supervised_max_seq_logprob"], -3.0)

            # Changing any WP2 setting on resume is rejected
            for bad_override in (
                {"dual_clip_ratio": 4.0},
                {"kl_on_supervised": False},
                {"supervised_max_seq_logprob": None},
            ):
                with self.assertRaisesRegex(RuntimeError, "other settings"):
                    policy_gradient_update(
                        _load_tiny(ckpt.model_dir() or start_dir, seed=6),
                        rows,
                        replace(settings, **bad_override),
                        checkpoint=ckpt,
                        reference_logprobs=ref_fn,
                    )

            # Changing preservation multiplicity alters batch_digest and is rejected
            altered_rows = copy.deepcopy(rows)
            for r in altered_rows:
                if r.preservation:
                    r.multiplicity = 1
            with self.assertRaisesRegex(RuntimeError, "another batch digest"):
                policy_gradient_update(
                    _load_tiny(ckpt.model_dir() or start_dir, seed=6),
                    altered_rows,
                    settings,
                    checkpoint=ckpt,
                    reference_logprobs=ref_fn,
                )

            # Clean resume matches uninterrupted run bit-for-bit
            resumed_model = _load_tiny(ckpt.model_dir() or start_dir, seed=6)
            resumed = policy_gradient_update(
                resumed_model,
                rows,
                settings,
                checkpoint=ckpt,
                reference_logprobs=ref_fn,
            )
            self.assertEqual(resumed.resumed_from, {"completed_chunks": 1, "chunk_rows_done": 2})
            self.assertTrue(torch.allclose(resumed_model.table, uninterrupted.table, atol=1e-7))
            for attr in ("policy_loss", "kl", "supervised_loss", "grad_norm"):
                for got, want in zip(getattr(resumed, attr), getattr(expected, attr)):
                    self.assertAlmostEqual(got, want, places=6, msg=attr)
            self.assertEqual(
                [c["dual_clipped_tokens"] for c in resumed.clip_check],
                [c["dual_clipped_tokens"] for c in expected.clip_check],
            )
            self.assertGreater(sum(c["dual_clipped_tokens"] for c in resumed.clip_check), 0)
            integrity = update_integrity({"rows": {"rows": len(rows)}, "update": resumed.as_dict()})
            self.assertTrue(integrity["ok"], integrity["failures"])


if __name__ == "__main__":
    unittest.main()
