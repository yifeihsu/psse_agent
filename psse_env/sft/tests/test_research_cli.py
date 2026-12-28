from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from psse_env.research_models import GEMMA4_12B, GEMMA4_E2B_LEGACY, GEMMA4_E4B
from psse_env.sft import research_cli
from psse_env.sft.gates import GateError, ParsedToolCall
from psse_env.sft.research_cli import (
    ResearchTrainerSettings,
    _reload_saved_adapter,
    run_research_training,
    validate_research_splits,
)
from psse_env.sft.training import (
    LoraSettings,
    resolve_gradient_checkpointing,
    resolve_language_lora_targets,
    trl_config_kwargs,
)


REVISION = GEMMA4_E2B_LEGACY.revision


def _chat_row(root: str) -> dict:
    return {
        "example_id": root,
        "physical_root_fingerprint": root,
        "metadata": {"protocol": "canonical"},
    }


class ResearchSettingsTests(unittest.TestCase):
    def test_resume_save_interval_is_opt_in_and_changes_only_save_steps_on_each_rank(self) -> None:
        callbacks = []
        trainer = types.SimpleNamespace(add_callback=callbacks.append)
        flag = "PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS"
        with patch.dict(os.environ, {flag: "0"}):
            research_cli._install_resume_save_interval(trainer)
        self.assertFalse(callbacks)

        # Each rank reads the same legacy Trainer state. This also covers a second
        # restart after the new interval was already persisted and an explicit override.
        fake_transformers = types.SimpleNamespace(TrainerCallback=object)
        with patch.dict(sys.modules, {"transformers": fake_transformers}), patch.dict(os.environ, {flag: "1"}):
            research_cli._install_resume_save_interval(trainer)
        callback, = callbacks
        for rank in (0, 1):
            for saved, requested in ((32, 8), (8, 8), (32, 16)):
                state = types.SimpleNamespace(global_step=1216, save_steps=saved, eval_steps=128,
                                              logging_steps=1, is_world_process_zero=rank == 0)
                before = vars(state).copy()
                args = types.SimpleNamespace(save_steps=requested)
                callback.on_train_begin(args, state, types.SimpleNamespace())
                self.assertEqual(vars(state), dict(before, save_steps=requested))

    def test_a_pass_can_be_ended_at_a_named_step_with_a_checkpoint_there(self) -> None:
        callbacks = []
        trainer = types.SimpleNamespace(add_callback=callbacks.append)
        flag = research_cli.STOP_AFTER_STEP_ENV
        with patch.dict(os.environ, {flag: ""}):
            self.assertIsNone(research_cli._install_stop_after_step(trainer))
        self.assertFalse(callbacks)
        for bad in ("0", "-3", "3.5", "soon"):
            with patch.dict(os.environ, {flag: bad}), self.assertRaises(GateError):
                research_cli._install_stop_after_step(trainer)
        self.assertFalse(callbacks)

        fake_transformers = types.SimpleNamespace(TrainerCallback=object)
        with patch.dict(sys.modules, {"transformers": fake_transformers}), patch.dict(os.environ, {flag: " 384 "}):
            self.assertEqual(research_cli._install_stop_after_step(trainer), 384)
        callback, = callbacks
        args = types.SimpleNamespace(max_steps=11514, save_steps=8, eval_steps=128, learning_rate=1e-4)
        for step, stops in ((1, False), (383, False), (384, True), (390, True)):
            # The trainer clears the save flag before the callbacks of a step; the flow callback may have set it.
            for already_saving in (False, True):
                state = types.SimpleNamespace(global_step=step, max_steps=11514)
                control = types.SimpleNamespace(should_save=already_saving, should_evaluate=False, should_training_stop=False)
                self.assertIsNone(callback.on_step_end(args, state, control))
                self.assertEqual((control.should_training_stop, control.should_save), (stops, stops or already_saving))
                self.assertFalse(control.should_evaluate)                     # validation keeps its own interval
                self.assertEqual(vars(state), {"global_step": step, "max_steps": 11514})  # the schedule's length is not touched
        # A start that resumes from the checkpoint of that step has nothing left to train.
        for step, stops in ((376, False), (384, True)):
            control = types.SimpleNamespace(should_save=False, should_training_stop=False)
            callback.on_train_begin(args, types.SimpleNamespace(global_step=step), control)
            self.assertEqual((control.should_training_stop, control.should_save), (stops, False))

    def test_the_optimizer_recipe_reaches_the_trainer_only_when_it_is_not_the_default(self) -> None:
        base = dict(model_name=GEMMA4_12B.model_id, revision=GEMMA4_12B.revision, architecture=GEMMA4_12B.architecture,
                    output_dir="output", load_in_4bit=False)
        plain = ResearchTrainerSettings(**base)
        plain.validate()
        self.assertEqual((plain.adam_beta2, plain.warmup_steps), (0.999, 0))
        kwargs = trl_config_kwargs(plain, has_validation=True)
        self.assertNotIn("adam_beta2", kwargs)       # every earlier pass's arguments read as they did
        self.assertNotIn("warmup_steps", kwargs)
        recipe = ResearchTrainerSettings(**base, adam_beta2=0.99, warmup_steps=128, max_steps=11514)
        recipe.validate()
        kwargs = trl_config_kwargs(recipe, has_validation=True)
        self.assertEqual((kwargs["adam_beta2"], kwargs["warmup_steps"], kwargs["lr_scheduler_type"]), (0.99, 128, "linear"))
        for bad in (dict(adam_beta2=1.0), dict(adam_beta2=0.0), dict(adam_beta2=True), dict(adam_beta2="0.99"),
                    dict(warmup_steps=-1), dict(warmup_steps=1.5), dict(warmup_steps=True),
                    dict(warmup_steps=64, max_steps=64)):
            with self.assertRaises(GateError, msg=str(bad)):
                ResearchTrainerSettings(**base, **bad).validate()
        # A whole pass (max_steps unset) may name a warm-up; so may a pass longer than it.
        ResearchTrainerSettings(**base, warmup_steps=128).validate()
        ResearchTrainerSettings(**base, warmup_steps=128, max_steps=129).validate()

    def test_cli_carries_the_optimizer_recipe(self) -> None:
        common = ["--train", "train.jsonl", "--validation", "validation.jsonl", "--output-dir", "output"]
        plain = research_cli.parser().parse_args(common)
        self.assertEqual((plain.adam_beta2, plain.warmup_steps), (0.999, 0))
        with patch.object(research_cli, "run_research_training", return_value={"passed": True}) as run:
            code = research_cli.main(common + ["--adam-beta2", "0.99", "--warmup-steps", "128", "--max-steps", "11514",
                                              "--learning-rate", "1e-4", "--optimizer", "adamw_torch_fused"])
        self.assertEqual(code, 0)
        settings = run.call_args.kwargs["settings"]
        self.assertEqual((settings.adam_beta2, settings.warmup_steps, settings.learning_rate, settings.tf32),
                         (0.99, 128, 1e-4, False))

    def test_a_run_finished_before_the_recipe_fields_still_matches_its_settings(self) -> None:
        settings = ResearchTrainerSettings(model_name=GEMMA4_12B.model_id, revision=GEMMA4_12B.revision, output_dir="output")
        before = asdict(settings)
        before.pop("adam_beta2")
        before.pop("warmup_steps")
        same = research_cli._completed_adapter_settings
        self.assertEqual(same(before), same(asdict(settings)))
        changed = ResearchTrainerSettings(model_name=GEMMA4_12B.model_id, revision=GEMMA4_12B.revision, output_dir="output",
                                          adam_beta2=0.99, warmup_steps=128)
        self.assertNotEqual(same(asdict(changed)), same(asdict(settings)))   # another recipe is another run
        self.assertEqual((same(asdict(changed))["adam_beta2"], same(asdict(changed))["warmup_steps"]), (0.99, 128))

    def test_a_real_trainer_builds_the_optimizer_and_the_schedule_of_the_recipe(self) -> None:
        try:
            import torch
            from transformers import Trainer, TrainingArguments
        except Exception as exc:  # pragma: no cover - the training libraries are optional here
            self.skipTest(f"needs torch and transformers: {exc}")
        from psse_env.sft.training import _supported_kwargs

        with tempfile.TemporaryDirectory() as directory:
            settings = ResearchTrainerSettings(
                model_name=GEMMA4_12B.model_id, revision=GEMMA4_12B.revision, architecture=GEMMA4_12B.architecture,
                output_dir=directory, load_in_4bit=False, bf16=False, learning_rate=1e-4, max_steps=11514,
                adam_beta2=0.99, warmup_steps=128)
            settings.validate()
            kwargs = {**trl_config_kwargs(settings, has_validation=False), "use_cpu": True, "report_to": []}
            arguments = TrainingArguments(**_supported_kwargs(TrainingArguments.__init__, kwargs))
            self.assertEqual((arguments.adam_beta1, arguments.adam_beta2, arguments.adam_epsilon, arguments.max_grad_norm,
                              arguments.weight_decay), (0.9, 0.99, 1e-8, 1.0, 0.0))
            trainer = Trainer(model=torch.nn.Linear(4, 2), args=arguments)
            trainer.create_optimizer_and_scheduler(num_training_steps=11514)
            self.assertEqual(tuple(trainer.optimizer.param_groups[0]["betas"]), (0.9, 0.99))
            rates = []
            for _ in range(131):
                rates.append(trainer.lr_scheduler.get_last_lr()[0])
                trainer.optimizer.step()
                trainer.lr_scheduler.step()
            # rates[k] is the rate of optimizer step k + 1: zero at the first, the peak at step 129, then the decay.
            self.assertEqual(rates[0], 0.0)
            self.assertAlmostEqual(rates[1], 1e-4 / 128)
            self.assertAlmostEqual(rates[64], 1e-4 * 64 / 128)
            self.assertAlmostEqual(rates[128], 1e-4)
            self.assertAlmostEqual(rates[130], 1e-4 * (11514 - 130) / (11514 - 128))
            self.assertEqual(max(rates), rates[128])

    def test_cli_selects_12b_atomically_by_default(self) -> None:
        args = research_cli.parser().parse_args(
            [
                "--train",
                "train.jsonl",
                "--validation",
                "validation.jsonl",
                "--output-dir",
                "output",
            ]
        )
        self.assertEqual(args.model_choice, "12b")
        self.assertIsNone(args.model)
        self.assertIsNone(args.revision)

    def test_research_best_checkpoint_selects_lowest_eval_loss(self) -> None:
        settings = ResearchTrainerSettings(
            model_name=GEMMA4_12B.model_id,
            revision=GEMMA4_12B.revision,
            architecture=GEMMA4_12B.architecture,
            output_dir="output",
            save_steps=50,
            eval_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )
        settings.validate()
        kwargs = trl_config_kwargs(settings, has_validation=True)
        self.assertTrue(kwargs["load_best_model_at_end"])
        self.assertEqual(kwargs["metric_for_best_model"], "eval_loss")
        self.assertFalse(kwargs["greater_is_better"])

        with self.assertRaisesRegex(GateError, "multiple of eval_steps"):
            ResearchTrainerSettings(
                model_name=GEMMA4_12B.model_id,
                revision=GEMMA4_12B.revision,
                architecture=GEMMA4_12B.architecture,
                output_dir="output",
                save_steps=40,
                eval_steps=30,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            ).validate()

    def test_warm_start_requires_no_tree_digest_or_release_binding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "bc0" / "lora"
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA"}), encoding="utf-8"
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            settings = ResearchTrainerSettings(
                model_name="unsloth/gemma-4-E2B-it",
                revision=REVISION,
                output_dir=str(root / "round1"),
                initial_adapter_path=str(adapter),
            )
            settings.validate()
            self.assertFalse(hasattr(settings, "initial_adapter_revision"))
            self.assertFalse(hasattr(settings, "round1_provenance_path"))

    def test_train_and_validation_roots_must_be_disjoint(self) -> None:
        report = validate_research_splits(
            [_chat_row("train_root")], [_chat_row("validation_root")]
        )
        self.assertEqual(report["overlap"], [])
        with self.assertRaisesRegex(GateError, "overlap"):
            validate_research_splits(
                [_chat_row("shared_root")], [_chat_row("shared_root")]
            )

    def test_production_label_eligibility_is_not_a_research_split_gate(self) -> None:
        train = _chat_row("train_root")
        validation = _chat_row("validation_root")
        train["production_label_eligible"] = False
        validation["production_label_eligible"] = False
        validate_research_splits([train], [validation])

    def test_cross_model_warm_start_is_rejected_before_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "e2b"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": "unsloth/gemma-4-E2B-it",
                    }
                ),
                encoding="utf-8",
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            settings = ResearchTrainerSettings(
                model_name=GEMMA4_12B.model_id,
                revision=GEMMA4_12B.revision,
                architecture=GEMMA4_12B.architecture,
                output_dir=str(root / "output"),
                initial_adapter_path=str(adapter),
            )
            with self.assertRaisesRegex(GateError, "adapter/base mismatch"):
                settings.validate()

    def test_gradient_checkpointing_auto_gates_on_card_memory(self) -> None:
        self.assertEqual(resolve_gradient_checkpointing("on", gpu_total_mib=183359), (True, 183359))
        self.assertEqual(resolve_gradient_checkpointing("off", gpu_total_mib=81559), (False, 81559))
        # CPU/unknown (0), H100 80 GB, RTX PRO 6000 96 GB, H200 141 GB -> keep checkpointing on; B200 180 GB -> off.
        for mib, expected in ((0, True), (81559, True), (97887, True), (143771, True), (183359, False)):
            self.assertEqual(resolve_gradient_checkpointing("auto", gpu_total_mib=mib), (expected, mib))
        with self.assertRaises(GateError):
            resolve_gradient_checkpointing("invalid")
        with self.assertRaisesRegex(GateError, "gradient_checkpointing"):
            ResearchTrainerSettings(
                model_name=GEMMA4_12B.model_id,
                revision=GEMMA4_12B.revision,
                architecture=GEMMA4_12B.architecture,
                output_dir="output",
                gradient_checkpointing="invalid",
            ).validate()
        settings = ResearchTrainerSettings(
            model_name=GEMMA4_12B.model_id,
            revision=GEMMA4_12B.revision,
            architecture=GEMMA4_12B.architecture,
            output_dir="output",
            gradient_checkpointing="auto",
        )
        settings.validate()
        self.assertNotIn("gradient_checkpointing", trl_config_kwargs(settings, has_validation=True))
        self.assertFalse(trl_config_kwargs(settings, has_validation=True, gradient_checkpointing=False)["gradient_checkpointing"])
        self.assertTrue(trl_config_kwargs(settings, has_validation=True, gradient_checkpointing=True)["gradient_checkpointing"])

    def test_fast_kernel_and_ddp_settings_forward_to_trl_and_loader(self) -> None:
        fast = ResearchTrainerSettings(
            model_name=GEMMA4_12B.model_id,
            revision=GEMMA4_12B.revision,
            architecture=GEMMA4_12B.architecture,
            output_dir="output",
            optimizer="adamw_torch_fused",
            load_in_4bit=False,
            gradient_checkpointing="off",
            tf32=True,
            bf16_full_eval=True,
            dataloader_num_workers=2,
            attn_implementation="sdpa",
        )
        fast.validate()
        kwargs = trl_config_kwargs(fast, has_validation=True, gradient_checkpointing=False, world_size=4)
        self.assertEqual(kwargs["optim"], "adamw_torch_fused")
        self.assertTrue(kwargs["tf32"])
        self.assertTrue(kwargs["bf16_full_eval"])
        self.assertEqual(kwargs["dataloader_num_workers"], 2)
        self.assertTrue(kwargs["dataloader_pin_memory"])
        self.assertFalse(kwargs["ddp_find_unused_parameters"])
        self.assertFalse(kwargs["gradient_checkpointing"])

        with self.assertRaises(GateError):
            ResearchTrainerSettings(
                model_name=GEMMA4_12B.model_id,
                revision=GEMMA4_12B.revision,
                architecture=GEMMA4_12B.architecture,
                output_dir="output",
                attn_implementation="unknown_attn",
            ).validate()

    def test_attach_adapter_honours_checkpointing_in_4bit_and_bf16(self) -> None:
        calls: list[tuple[str, object]] = []

        class Parameter:
            requires_grad = True

        class FakeModel:
            config = types.SimpleNamespace(use_cache=True)

            def named_modules(self):
                return iter([("model.language_model.layers.0.self_attn.q_proj", object())])

            def named_parameters(self):
                return iter([("lora_A", Parameter())])

            def gradient_checkpointing_disable(self):
                calls.append(("disable_gc", True))

            def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
                calls.append(("enable_gc", gradient_checkpointing_kwargs))

            def enable_input_require_grads(self):
                calls.append(("input_grads", True))

        def prepare_kbit(model, use_gradient_checkpointing=True):
            calls.append(("prepare_kbit", use_gradient_checkpointing))
            return model

        peft = types.ModuleType("peft")
        peft.PeftModel = object()
        peft.get_peft_model = lambda model, _cfg: model
        peft.prepare_model_for_kbit_training = prepare_kbit
        peft.LoraConfig = lambda **kwargs: kwargs

        with patch.dict(sys.modules, {"peft": peft}):
            calls.clear()
            _, att_4bit_off = research_cli.attach_research_adapter(
                FakeModel(),
                settings=ResearchTrainerSettings(
                    model_name=GEMMA4_12B.model_id,
                    revision=GEMMA4_12B.revision,
                    architecture=GEMMA4_12B.architecture,
                    output_dir="output",
                    load_in_4bit=True,
                    gradient_checkpointing="auto",
                ),
                lora=LoraSettings(),
                use_gradient_checkpointing=False,
                gpu_total_mib=183359,
            )
            self.assertEqual(calls, [("prepare_kbit", False), ("disable_gc", True)])
            self.assertFalse(att_4bit_off["gradient_checkpointing"])
            self.assertEqual(att_4bit_off["gpu_total_mib"], 183359)

            calls.clear()
            _, att_bf16_on = research_cli.attach_research_adapter(
                FakeModel(),
                settings=ResearchTrainerSettings(
                    model_name=GEMMA4_12B.model_id,
                    revision=GEMMA4_12B.revision,
                    architecture=GEMMA4_12B.architecture,
                    output_dir="output",
                    load_in_4bit=False,
                    gradient_checkpointing="auto",
                ),
                lora=LoraSettings(),
                use_gradient_checkpointing=True,
                gpu_total_mib=81559,
            )
            self.assertEqual(
                calls,
                [("enable_gc", {"use_reentrant": False}), ("input_grads", True)],
            )
            self.assertTrue(att_bf16_on["gradient_checkpointing"])


class ResearchModelLoaderTests(unittest.TestCase):
    def _modules(self, model_type: str):
        observed = {}

        class Model:
            config = types.SimpleNamespace(model_type=model_type)

            def generate(self, *_args, **_kwargs):
                return None

            def get_input_embeddings(self):
                return object()

        class AutoModel:
            @classmethod
            def from_pretrained(cls, source, **kwargs):
                observed.update(source=source, kwargs=dict(kwargs))
                return Model()

        transformers = types.ModuleType("transformers")
        transformers.AutoModelForMultimodalLM = AutoModel
        torch = types.ModuleType("torch")
        torch.bfloat16 = object()
        torch.float16 = object()
        return observed, {"transformers": transformers, "torch": torch}

    def test_multimodal_loader_accepts_e4b_and_unified_12b(self) -> None:
        for spec in (GEMMA4_E4B, GEMMA4_12B):
            with self.subTest(spec=spec.key):
                observed, modules = self._modules(spec.architecture)
                settings = ResearchTrainerSettings(
                    model_name=spec.model_id,
                    revision=spec.revision,
                    architecture=spec.architecture,
                    output_dir="output",
                    load_in_4bit=False,
                )
                with patch.dict(sys.modules, modules):
                    model = research_cli._load_research_base(settings)
                self.assertEqual(model.config.model_type, spec.architecture)
                self.assertEqual(observed["source"], spec.model_id)
                self.assertEqual(observed["kwargs"]["revision"], spec.revision)

    def test_architecture_mismatch_is_a_clear_failure(self) -> None:
        _, modules = self._modules("gemma4")
        settings = ResearchTrainerSettings(
            model_name=GEMMA4_12B.model_id,
            revision=GEMMA4_12B.revision,
            architecture=GEMMA4_12B.architecture,
            output_dir="output",
            load_in_4bit=False,
        )
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(
            GateError, "architecture mismatch"
        ):
            research_cli._load_research_base(settings)

    def test_unified_language_targets_do_not_expand_to_multimodal_towers(self) -> None:
        class UnifiedGraph:
            def named_modules(self):
                return iter(
                    (
                        ("", self),
                        ("model.language_model.layers.0.self_attn.q_proj", object()),
                        ("model.language_model.layers.0.mlp.down_proj", object()),
                        ("model.embed_vision.patch_dense.q_proj", object()),
                        ("model.embed_audio.projection.down_proj", object()),
                    )
                )

        self.assertEqual(
            resolve_language_lora_targets(UnifiedGraph()),
            (
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.mlp.down_proj",
            ),
        )


class ResearchReloadTests(unittest.TestCase):
    def test_saved_adapter_is_actually_loaded_without_a_digest(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.peft_config = {"default": object()}
                self.evaluated = False

            def eval(self):
                self.evaluated = True

        base = object()
        observed = {}

        class FakePeftModel:
            @classmethod
            def from_pretrained(cls, model, path, **kwargs):
                observed.update(model=model, path=path, kwargs=kwargs)
                return FakeModel()

        peft = types.ModuleType("peft")
        peft.PeftModel = FakePeftModel
        with tempfile.TemporaryDirectory() as directory:
            settings = ResearchTrainerSettings(
                model_name="unsloth/gemma-4-E2B-it",
                revision=REVISION,
                output_dir=directory,
            )
            with patch.object(
                research_cli, "_load_research_base", return_value=base
            ), patch.dict(sys.modules, {"peft": peft}):
                report = _reload_saved_adapter(
                    settings,
                    object(),
                    Path(directory),
                    [],
                    canary_count=0,
                )
        self.assertTrue(report["adapter_reloaded"])
        self.assertFalse(report["generation_canary_pass"])
        self.assertTrue(report["fresh_base_reconstructed"])
        self.assertIs(observed["model"], base)
        self.assertFalse(observed["kwargs"]["is_trainable"])

    def test_reload_failure_is_reported_without_deleting_adapter(self) -> None:
        class BrokenPeftModel:
            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                raise TypeError("cannot reload")

        peft = types.ModuleType("peft")
        peft.PeftModel = BrokenPeftModel

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            marker = output / "adapter_model.safetensors"
            marker.write_bytes(b"preserve")
            settings = ResearchTrainerSettings(
                model_name="unsloth/gemma-4-E2B-it",
                revision=REVISION,
                output_dir=directory,
            )
            with patch.object(
                research_cli, "_load_research_base", return_value=object()
            ), patch.dict(sys.modules, {"peft": peft}):
                report = _reload_saved_adapter(
                    settings, object(), output, [], canary_count=0
                )
            self.assertFalse(report["adapter_reloaded"])
            self.assertIn("TypeError", report["reload_error"])
            self.assertTrue(marker.is_file())

    def test_reload_canary_requires_parseable_generation_not_exact_free_text(
        self,
    ) -> None:
        class FakeModel:
            peft_config = {"default": object()}

            def eval(self):
                return None

        class FakePeftModel:
            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                return FakeModel()

        peft = types.ModuleType("peft")
        peft.PeftModel = FakePeftModel
        expected = ParsedToolCall(
            "ask_for_more_evidence",
            {
                "case_path": "active",
                "request": "operator_escalation:recovery_options_exhausted",
            },
        )
        generated = ParsedToolCall(
            "ask_for_more_evidence",
            {
                "case_path": "active",
                "request": "Please provide additional diagnostic evidence.",
            },
        )
        example = types.SimpleNamespace(expected_tool_call=expected)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            research_cli, "_load_research_base", return_value=object()
        ), patch.object(
            research_cli,
            "generate_single_tool_call",
            return_value=generated,
        ) as generation, patch.dict(sys.modules, {"peft": peft}):
            report = _reload_saved_adapter(
                ResearchTrainerSettings(
                    model_name="unsloth/gemma-4-E2B-it",
                    revision=REVISION,
                    output_dir=directory,
                ),
                object(),
                Path(directory),
                [example],
                canary_count=1,
            )
        self.assertTrue(report["generation_canary_pass"])
        self.assertEqual(
            report["canary_mode"], "parseable_single_tool_call_after_reload"
        )
        self.assertTrue(report["canaries"][0]["target_tool_match"])
        self.assertFalse(report["canaries"][0]["exact_action_match"])
        generation.assert_called_once()

        with tempfile.TemporaryDirectory() as directory, patch.object(
            research_cli, "_load_research_base", return_value=object()
        ), patch.object(
            research_cli,
            "generate_single_tool_call",
            side_effect=GateError("no parseable tool call"),
        ), patch.dict(sys.modules, {"peft": peft}):
            malformed = _reload_saved_adapter(
                ResearchTrainerSettings(
                    model_name="unsloth/gemma-4-E2B-it",
                    revision=REVISION,
                    output_dir=directory,
                ),
                object(),
                Path(directory),
                [example],
                canary_count=1,
            )
        self.assertFalse(malformed["generation_canary_pass"])
        self.assertFalse(malformed["canaries"][0]["passed"])
        self.assertIn("no parseable tool call", malformed["canaries"][0]["error"])

        with tempfile.TemporaryDirectory() as directory, patch.object(
            research_cli, "_load_research_base", return_value=object()
        ), patch.object(
            research_cli,
            "generate_single_tool_call",
            side_effect=[GateError("unquoted enum on 4-step base"), generated],
        ) as pooled_gen, patch.dict(sys.modules, {"peft": peft}):
            pooled = _reload_saved_adapter(
                ResearchTrainerSettings(
                    model_name="unsloth/gemma-4-E2B-it",
                    revision=REVISION,
                    output_dir=directory,
                ),
                object(),
                Path(directory),
                [example, example, example],
                canary_count=1,
                canary_pool=3,
            )
        self.assertTrue(pooled["generation_canary_pass"])
        self.assertEqual(pooled["canary_pool"], 3)
        self.assertEqual(pooled["canaries_passed"], 1)
        self.assertEqual(len(pooled["canaries"]), 2)
        self.assertEqual(pooled_gen.call_count, 2)

    def test_complete_saved_adapter_can_finalize_without_retraining(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            settings = ResearchTrainerSettings(
                model_name="unsloth/gemma-4-E2B-it",
                revision=REVISION,
                output_dir=directory,
            )
            data_report = {"splits": "checked"}
            stage_settings = asdict(settings)
            stage_settings["resume_from_checkpoint"] = True
            adapter = output / "lora"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA"}), encoding="utf-8"
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            (output / "training_stage.json").write_text(
                json.dumps(
                    {
                        "training_metrics": {"train_loss": 0.5},
                        "adapter_delta": {"changed_tensors": 1},
                        "settings": stage_settings,
                        "lora": asdict(LoraSettings()),
                        "inputs": {
                            "train": str(Path("train.jsonl").resolve()),
                            "validation": str(Path("validation.jsonl").resolve()),
                        },
                        "data": data_report,
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(
                research_cli,
                "prepare_research_examples",
                return_value=(object(), [], [], data_report),
            ), patch.object(
                research_cli,
                "_reload_saved_adapter",
                return_value={
                    "adapter_reloaded": True,
                    "generation_canary_pass": True,
                },
            ) as reload_adapter, patch.object(
                research_cli, "_load_research_base"
            ) as load_base:
                report = run_research_training(
                    train_file="train.jsonl",
                    validation_file="validation.jsonl",
                    settings=settings,
                    reload_canaries=1,
                )
        self.assertTrue(report["passed"])
        self.assertTrue(report["resumed_saved_adapter_finalization"])
        self.assertTrue(
            report["preserved_training_stage"]["settings"][
                "resume_from_checkpoint"
            ]
        )
        self.assertIsNone(report["settings"]["resume_from_checkpoint"])
        reload_adapter.assert_called_once()
        load_base.assert_not_called()

    def test_saved_adapter_finalizes_across_gradient_checkpointing_requeue_or_legacy_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            settings = ResearchTrainerSettings(
                model_name="unsloth/gemma-4-E2B-it",
                revision=REVISION,
                output_dir=directory,
                gradient_checkpointing="auto",
            )
            data_report = {"splits": "checked"}
            legacy_stage_settings = asdict(settings)
            legacy_stage_settings.pop("gradient_checkpointing", None)
            adapter = output / "lora"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA"}), encoding="utf-8"
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            (output / "training_stage.json").write_text(
                json.dumps(
                    {
                        "training_metrics": {"train_loss": 0.25},
                        "adapter_delta": {"changed_tensors": 2},
                        "settings": legacy_stage_settings,
                        "lora": asdict(LoraSettings()),
                        "inputs": {
                            "train": str(Path("train.jsonl").resolve()),
                            "validation": str(Path("validation.jsonl").resolve()),
                        },
                        "data": data_report,
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(
                research_cli,
                "prepare_research_examples",
                return_value=(object(), [], [], data_report),
            ), patch.object(
                research_cli,
                "_reload_saved_adapter",
                return_value={"adapter_reloaded": True, "generation_canary_pass": True},
            ):
                report = run_research_training(
                    train_file="train.jsonl",
                    validation_file="validation.jsonl",
                    settings=settings,
                    reload_canaries=1,
                )
        self.assertTrue(report["passed"])
        self.assertEqual(report["completion_errors"], [])

    def test_configure_cuda_runtime_rejects_missing_devices_under_ddp(self) -> None:
        from psse_env.sft.training import configure_cuda_runtime

        fake_cuda_one = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            set_device=lambda _idx: None,
        )
        fake_torch_one = types.SimpleNamespace(
            cuda=fake_cuda_one,
            backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                cudnn=types.SimpleNamespace(allow_tf32=False),
            ),
        )
        with patch.dict(sys.modules, {"torch": fake_torch_one}), patch.dict(
            "os.environ", {"LOCAL_WORLD_SIZE": "2"}, clear=False
        ):
            with self.assertRaisesRegex(GateError, "at least 2 visible CUDA devices"):
                configure_cuda_runtime(local_rank=1, world_size=2)

    def test_saved_adapter_finalization_ignores_row_gate_cache_timing_jitter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            settings = ResearchTrainerSettings(
                model_name="unsloth/gemma-4-E2B-it",
                revision=REVISION,
                output_dir=directory,
            )
            initial_data = {
                "splits": "checked",
                "row_gate_cache": {"hit": False, "key": "abc123", "seconds": 412.5},
            }
            resumed_data = {
                "splits": "checked",
                "row_gate_cache": {"hit": True, "key": "abc123", "seconds": 98.2},
            }
            changed_key_data = {
                "splits": "checked",
                "row_gate_cache": {"hit": True, "key": "different", "seconds": 98.2},
            }
            adapter = output / "lora"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA"}), encoding="utf-8"
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            (output / "training_stage.json").write_text(
                json.dumps(
                    {
                        "training_metrics": {"train_loss": 0.25},
                        "adapter_delta": {"changed_tensors": 2},
                        "settings": asdict(settings),
                        "lora": asdict(LoraSettings()),
                        "inputs": {
                            "train": str(Path("train.jsonl").resolve()),
                            "validation": str(Path("validation.jsonl").resolve()),
                        },
                        "data": initial_data,
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(
                research_cli,
                "prepare_research_examples",
                return_value=(object(), [], [], resumed_data),
            ), patch.object(
                research_cli,
                "_reload_saved_adapter",
                return_value={"adapter_reloaded": True, "generation_canary_pass": True},
            ):
                ok_report = run_research_training(
                    train_file="train.jsonl",
                    validation_file="validation.jsonl",
                    settings=settings,
                    reload_canaries=1,
                )
            self.assertTrue(ok_report["passed"])
            self.assertEqual(ok_report["completion_errors"], [])

            with patch.object(
                research_cli,
                "prepare_research_examples",
                return_value=(object(), [], [], changed_key_data),
            ), patch.object(
                research_cli,
                "_reload_saved_adapter",
                return_value={"adapter_reloaded": True, "generation_canary_pass": True},
            ):
                bad_report = run_research_training(
                    train_file="train.jsonl",
                    validation_file="validation.jsonl",
                    settings=settings,
                    reload_canaries=1,
                )
            self.assertFalse(bad_report["passed"])
            self.assertIn("training_stage_data_mismatch", bad_report["completion_errors"])


class MultiGpuAdapterAndMemoryTests(unittest.TestCase):
    def test_safe_adapter_load_device_prevents_bare_cuda_p2p_on_resume_and_warm_start(self) -> None:
        load_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        class Parameter:
            requires_grad = True

        class FakePeftInstance:
            config = types.SimpleNamespace(use_cache=True)

            def named_modules(self):
                return iter([("model.language_model.layers.0.self_attn.q_proj", object())])

            def named_parameters(self):
                return iter([("lora_A", Parameter())])

            def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
                return None

            def enable_input_require_grads(self):
                return None

            def load_adapter(self, model_id, adapter_name, is_trainable=False, torch_device=None, **kwargs):
                load_calls.append(((model_id, adapter_name, is_trainable, torch_device), dict(kwargs)))
                return "loaded"

        from_pretrained_calls: list[dict[str, object]] = []

        class FakePeftModelClass:
            @classmethod
            def from_pretrained(cls, model, path, **kwargs):
                from_pretrained_calls.append(dict(kwargs))
                return FakePeftInstance()

        peft = types.ModuleType("peft")
        peft.PeftModel = FakePeftModelClass
        peft.get_peft_model = lambda model, _cfg: model
        peft.prepare_model_for_kbit_training = lambda model, **_kw: model
        peft.LoraConfig = lambda **kwargs: kwargs

        with patch.dict(sys.modules, {"peft": peft}):
            cold_model, _ = research_cli.attach_research_adapter(
                FakePeftInstance(),
                settings=ResearchTrainerSettings(
                    model_name=GEMMA4_12B.model_id,
                    revision=GEMMA4_12B.revision,
                    architecture=GEMMA4_12B.architecture,
                    output_dir="output",
                    load_in_4bit=False,
                ),
                lora=LoraSettings(),
                use_gradient_checkpointing=True,
            )
            cold_model.load_adapter("ckpt-2", "default", is_trainable=True)
            cold_model.load_adapter("ckpt-2", "default", True)
            cold_model.load_adapter("ckpt-2", "default", True, None)
            cold_model.load_adapter("ckpt-2", "default", True, "cuda:1")
            self.assertEqual(
                [call[0] for call in load_calls],
                [
                    ("ckpt-2", "default", True, "cpu"),
                    ("ckpt-2", "default", True, "cpu"),
                    ("ckpt-2", "default", True, "cpu"),
                    ("ckpt-2", "default", True, "cuda:1"),
                ],
            )

            with tempfile.TemporaryDirectory() as directory:
                adapter = Path(directory) / "warm"
                adapter.mkdir()
                (adapter / "adapter_config.json").write_text(
                    json.dumps({"peft_type": "LORA", "base_model_name_or_path": GEMMA4_12B.model_id}),
                    encoding="utf-8",
                )
                (adapter / "adapter_model.safetensors").write_bytes(b"weights")
                with patch.dict("os.environ", {"WORLD_SIZE": "2", "RANK": "1", "LOCAL_RANK": "1"}, clear=False):
                    warm_model, _ = research_cli.attach_research_adapter(
                        FakePeftInstance(),
                        settings=ResearchTrainerSettings(
                            model_name=GEMMA4_12B.model_id,
                            revision=GEMMA4_12B.revision,
                            architecture=GEMMA4_12B.architecture,
                            output_dir=str(Path(directory) / "out"),
                            load_in_4bit=False,
                            initial_adapter_path=str(adapter),
                        ),
                        lora=LoraSettings(),
                        use_gradient_checkpointing=True,
                    )
                self.assertEqual(from_pretrained_calls[-1].get("torch_device"), "cpu")
                load_calls.clear()
                warm_model.load_adapter("ckpt-32", "default", is_trainable=True)
                self.assertEqual(load_calls[-1][0], ("ckpt-32", "default", True, "cpu"))

    def test_trainable_lora_digest_strips_ddp_module_prefix_and_tracks_lora_b(self) -> None:
        import torch

        p_a = torch.nn.Parameter(torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.bfloat16))
        p_b = torch.nn.Parameter(torch.tensor([[0.25, -0.5]], dtype=torch.bfloat16))
        frozen = torch.nn.Parameter(torch.ones((2, 2)), requires_grad=False)

        class PlainModel:
            def named_parameters(self):
                return iter([
                    ("base.layers.0.q_proj.lora_A.default.weight", p_a),
                    ("base.layers.0.q_proj.lora_B.default.weight", p_b),
                    ("base.layers.0.q_proj.weight", frozen),
                ])

        class DdpWrappedModel:
            def named_parameters(self):
                return iter([
                    ("module.base.layers.0.q_proj.lora_B.default.weight", p_b),
                    ("module.base.layers.0.q_proj.lora_A.default.weight", p_a),
                    ("module.base.layers.0.q_proj.weight", frozen),
                ])

        plain_digest = research_cli._trainable_lora_digest(PlainModel())
        ddp_digest = research_cli._trainable_lora_digest(DdpWrappedModel())
        self.assertTrue(plain_digest["available"])
        self.assertEqual(plain_digest["tensor_count"], 2)
        self.assertEqual(plain_digest["nonzero_lora_b_tensors"], 1)
        self.assertEqual(plain_digest["nonfinite_tensors"], 0)
        self.assertEqual(plain_digest["sha256"], ddp_digest["sha256"])

    def test_install_rank_telemetry_records_checkpoint_batches_and_optimizer_state(self) -> None:
        import torch

        param = torch.nn.Parameter(torch.tensor([[0.5, -0.25]], dtype=torch.float32))

        class FakeModel:
            def named_parameters(self):
                return iter([("module.layers.0.lora_B.default.weight", param)])

        class FakeTrainer:
            def __init__(self) -> None:
                self.model = FakeModel()
                self.model_wrapped = self.model
                self.state = types.SimpleNamespace(global_step=2)
                self.optimizer = types.SimpleNamespace(state={param: {"step": torch.tensor(2.0)}})
                self.callbacks = []

            def _load_from_checkpoint(self, resume_path):
                return resume_path

            def training_step(self, _model, inputs, _num_items=None):
                return torch.tensor(0.375 * float(inputs["input_ids"].shape[-1]))

            def add_callback(self, cb):
                self.callbacks.append(cb)

        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            trainer = FakeTrainer()
            model = trainer.model
            telemetry, path = research_cli._install_rank_telemetry(
                trainer,
                model=model,
                output_dir=out_dir,
                rank=1,
                local_rank=1,
                world_size=2,
                memory_phases={"startup": {"vm_rss_gib": 1.25}},
            )
            self.assertEqual(trainer._load_from_checkpoint("ckpt-2"), "ckpt-2")
            for cb in trainer.callbacks:
                cb.on_train_begin(None, trainer.state, None)
            loss = trainer.training_step(
                model,
                {
                    "input_ids": torch.tensor([[11, 22, 33, 44]], dtype=torch.int64),
                    "labels": torch.tensor([[-100, -100, 33, 44]], dtype=torch.int64),
                },
            )
            self.assertAlmostEqual(float(loss.item()), 1.5, places=6)
            trainer.state.global_step = 3
            for cb in trainer.callbacks:
                cb.on_train_end(None, trainer.state, None)

            persisted = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["rank"], 1)
            self.assertEqual(
                persisted["after_load_from_checkpoint"]["lora"]["sha256"],
                persisted["on_train_begin"]["lora"]["sha256"],
            )
            self.assertEqual(persisted["on_train_begin"]["optimizer_state_count"], 1)
            self.assertEqual(persisted["on_train_begin"]["optimizer_steps"], [2.0])
            self.assertEqual(len(persisted["micro_batches"]), 1)
            mb0 = persisted["micro_batches"][0]
            self.assertEqual(mb0["global_step_before"], 2)
            self.assertEqual(mb0["supervised_tokens"], 2)
            self.assertAlmostEqual(mb0["local_loss_scaled"], 1.5, places=6)
            self.assertEqual(len(mb0["input_ids_sha256"]), 64)
            self.assertEqual(persisted["on_train_end"]["global_step"], 3)
            self.assertIs(telemetry["rank"], 1)

    def test_canonicalize_module_buffers_sorts_unordered_rope_buffers_for_ddp(self) -> None:
        import torch

        sliding = torch.linspace(1.0, 1e-4, 128)
        full = torch.cat([torch.linspace(1.0, 1e-6, 64), torch.zeros(192)])

        def build(order):
            root = torch.nn.Module()
            rot = torch.nn.Module()
            for name in order:
                buf = full if name == "full_attention" else sliding
                rot.register_buffer(f"{name}_inv_freq", buf.clone(), persistent=False)
                rot.register_buffer(f"{name}_original_inv_freq", buf.clone(), persistent=False)
            root.rotary_emb = rot
            return root

        rank0_model = build(("full_attention", "sliding_attention"))
        rank1_model = build(("sliding_attention", "full_attention"))
        self.assertNotEqual(
            [name for name, _ in rank0_model.named_buffers()],
            [name for name, _ in rank1_model.named_buffers()],
        )
        self.assertEqual(research_cli._canonicalize_module_buffers(rank0_model), 0)
        self.assertEqual(research_cli._canonicalize_module_buffers(rank1_model), 1)
        self.assertEqual(
            [name for name, _ in rank0_model.named_buffers()],
            [name for name, _ in rank1_model.named_buffers()],
        )
        d0 = research_cli._model_buffers_digest(rank0_model)
        d1 = research_cli._model_buffers_digest(rank1_model)
        self.assertEqual(d0["positional_sha256"], d1["positional_sha256"])
        self.assertEqual(d0["buffer_count"], 4)


if __name__ == "__main__":
    unittest.main()
