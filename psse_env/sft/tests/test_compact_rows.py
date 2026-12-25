from __future__ import annotations

import gc
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from psse_env.sft import compact_rows, research_cli
from psse_env.sft.compact_rows import (
    COMPACT_ROWS_ENV,
    MANIFEST_NAME,
    CompactRows,
    code_identity,
    compact_rows_key,
    load_compact_rows,
    store_compact_rows,
)
from psse_env.sft.gates import ParsedToolCall, PreparedExample
from psse_env.sft.training import _records_dataset


def _example(index: int, length: int) -> PreparedExample:
    ids = [(index * 7919 + position * 31) % 262144 for position in range(length)]
    return PreparedExample(
        input_ids=ids,
        attention_mask=[1] * length,
        labels=[-100] * (length - 3) + ids[-3:],
        completion_mask=[0] * (length - 3) + [1] * 3,
        original_length=length,
        used_length=length,
        supervised_tokens=3,
        prompt_truncated=False,
        target_truncated=False,
        empty_thought_injected=True,
        target_kind="tool_call",
        expected_tool_call=ParsedToolCall(name="inspect", arguments={"bus": index}),
        rendered_text=f"text {index}",
        rendered_prompt=f"prompt {index}",
        rendered_completion=f"completion {index}",
        side_inputs={"token_type_ids": [0] * length},
    )


def _examples(count: int, *, start: int = 0) -> list[PreparedExample]:
    return [_example(start + index, 40 + (index * 13) % 57) for index in range(count)]


def _built_rows(train: list[PreparedExample], validation: list[PreparedExample]) -> CompactRows:
    retained = list(train[:8])
    return CompactRows(
        # chunk_size 16: several record batches, as the full table has.
        train_dataset=_records_dataset(list(train), compact=True, consume=False, chunk_size=16),
        eval_dataset=_records_dataset(list(validation), compact=True, consume=False),
        smoke_train_examples=retained,
        canary_train_examples=list(retained),
        validation_examples=list(validation),
        data_report={"splits": "checked", "row_gate_cache": {"hit": False, "key": "gate", "seconds": 412.5}},
    )


def _table(dataset):
    return compact_rows._arrow_table(dataset)


def _settings(**changes):
    values = dict(
        model_name="google/gemma-4-12B-it",
        revision="0" * 40,
        max_length=32768,
        allow_prompt_truncation=False,
        batch_size=1,
        local_files_only=True,
        trust_remote_code=False,
    )
    values.update(changes)
    return types.SimpleNamespace(**values)


class _Folder:
    """A temporary folder that a still-mapped file cannot keep from being left (Windows)."""

    def __enter__(self) -> Path:
        self._folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        return Path(self._folder.name)

    def __exit__(self, *_exc) -> None:
        gc.collect()
        self._folder.cleanup()


class CompactRowsTests(unittest.TestCase):
    def test_kept_rows_read_back_value_for_value_from_a_memory_map(self) -> None:
        with _Folder() as folder:
            built = _built_rows(_examples(50), _examples(6, start=1000))
            target = folder / "rows.compact"
            self.assertTrue(store_compact_rows(target, "key-a", built))
            self.assertEqual(sorted(path.name for path in target.iterdir()),
                             ["manifest.json", "retained.pkl", "train.arrow", "validation.arrow"])
            self.assertEqual([path.name for path in folder.iterdir()], ["rows.compact"])  # no temporary left

            kept = load_compact_rows(target, "key-a")
            self.assertIsNotNone(kept)
            for name in ("train_dataset", "eval_dataset"):
                ours, theirs = getattr(kept, name), getattr(built, name)
                self.assertTrue(_table(ours).equals(_table(theirs)), name)
                self.assertEqual(ours.column_names, theirs.column_names)
                self.assertEqual(ours.features, theirs.features)
                self.assertEqual([ours[index] for index in range(len(ours))],
                                 [theirs[index] for index in range(len(theirs))])
                # Backed by the file, not copied into memory.
                self.assertEqual([Path(item["filename"]).name for item in ours.cache_files],
                                 ["train.arrow" if name == "train_dataset" else "validation.arrow"])
            # The trainer drops the all-ones mask and the all-zero side input; the kept table has them dropped too.
            self.assertEqual(kept.train_dataset.column_names, ["input_ids", "labels"])
            self.assertEqual(kept.smoke_train_examples, built.smoke_train_examples)
            self.assertEqual(kept.canary_train_examples, built.canary_train_examples)
            self.assertEqual(kept.validation_examples, built.validation_examples)
            self.assertEqual(kept.data_report, built.data_report)
            del kept

    def test_a_directory_that_does_not_fit_is_a_miss_and_never_an_error(self) -> None:
        with _Folder() as folder:
            built = _built_rows(_examples(40), _examples(4, start=500))
            target = folder / "rows.compact"
            self.assertIsNone(load_compact_rows(target, "key-a"))  # nothing there yet
            self.assertTrue(store_compact_rows(target, "key-a", built))
            self.assertIsNone(load_compact_rows(target, "key-b"))  # other rows, settings or code

            train = target / "train.arrow"
            intact = train.read_bytes()
            train.write_bytes(intact[:-64])  # cut short
            self.assertIsNone(load_compact_rows(target, "key-a"))
            damaged = bytearray(intact)
            for offset in range(len(damaged) // 2, len(damaged) // 2 + 4096):
                damaged[offset] ^= 0x5A  # same size, other values
            train.write_bytes(bytes(damaged))
            self.assertIsNone(load_compact_rows(target, "key-a"))
            train.write_bytes(intact)
            self.assertIsNotNone(load_compact_rows(target, "key-a"))
            gc.collect()

            (target / "retained.pkl").write_bytes(b"not a pickle")
            self.assertIsNone(load_compact_rows(target, "key-a"))
            (target / MANIFEST_NAME).unlink()  # an interrupted write leaves no manifest
            self.assertIsNone(load_compact_rows(target, "key-a"))

    def test_rows_of_another_key_are_replaced_whole(self) -> None:
        with _Folder() as folder:
            target = folder / "rows.compact"
            first = _built_rows(_examples(30), _examples(4, start=500))
            second = _built_rows(_examples(34, start=7), _examples(5, start=900))
            self.assertTrue(store_compact_rows(target, "key-a", first))
            self.assertTrue(store_compact_rows(target, "key-b", second))
            self.assertEqual([path.name for path in folder.iterdir()], ["rows.compact"])
            self.assertIsNone(load_compact_rows(target, "key-a"))
            kept = load_compact_rows(target, "key-b")
            self.assertTrue(_table(kept.train_dataset).equals(_table(second.train_dataset)))
            self.assertEqual(len(kept.eval_dataset), 5)
            del kept

    def test_nothing_is_kept_when_the_tables_were_not_built_or_do_not_read_back(self) -> None:
        with _Folder() as folder:
            built = _built_rows(_examples(20), _examples(3, start=500))
            target = folder / "rows.compact"
            without = CompactRows(None, None, built.smoke_train_examples, built.canary_train_examples,
                                  built.validation_examples, built.data_report)
            self.assertFalse(store_compact_rows(target, "key-a", without))
            # A write that does not read back equal is thrown away, and the start goes on with what it built.
            with patch.object(compact_rows, "_fingerprint", side_effect=["written", "written", "read", "read"]):
                self.assertFalse(store_compact_rows(target, "key-a", built))
            self.assertEqual(list(folder.iterdir()), [])

    def test_key_follows_the_rows_the_settings_the_selection_and_the_code(self) -> None:
        with _Folder() as folder:
            train, validation = folder / "train.jsonl", folder / "validation.jsonl"
            train.write_text('{"row": 1}\n', encoding="utf-8")
            validation.write_text('{"row": 2}\n', encoding="utf-8")
            selection = {"batch_size": 1, "smoke_steps": 1, "reload_canaries": 1}
            code = code_identity(files=[Path(compact_rows.__file__)], functions=[_records_dataset])

            def key(**changes):
                values = dict(train_file=train, validation_file=validation, settings=_settings(),
                              selection=selection, code=code)
                values.update(changes)
                return compact_rows_key(**values)

            base = key()
            self.assertEqual(base, key())
            self.assertNotEqual(base, key(settings=_settings(max_length=16384)))
            self.assertNotEqual(base, key(settings=_settings(revision="1" * 40)))
            self.assertNotEqual(base, key(selection=dict(selection, reload_canaries=8)))
            self.assertNotEqual(base, key(code=code_identity(files=[Path(compact_rows.__file__)],
                                                              functions=[_records_dataset, _example])))
            self.assertNotEqual(base, key(code=code_identity(files=[Path(__file__)], functions=[_records_dataset])))
            train.write_text('{"row": 3}\n', encoding="utf-8")
            self.assertNotEqual(base, key())
            # The same files and functions in another order are the same code.
            self.assertEqual(
                code_identity(files=[Path(__file__), Path(compact_rows.__file__)], functions=[_example, _records_dataset]),
                code_identity(files=[Path(compact_rows.__file__), Path(__file__)], functions=[_records_dataset, _example]),
            )


def _fake_prepare(calls: list[str], train: list[PreparedExample], validation: list[PreparedExample]):
    def prepare(*, train_file, validation_file, settings):
        calls.append("gate")
        report = {"splits": "checked", "row_gate_cache": {"hit": True, "key": "gate", "seconds": 235.6}}
        return "processor-from-gate", list(train), list(validation), report

    return prepare


class TrainerRowsTests(unittest.TestCase):
    def _rows(self, folder: Path, *, calls: list[str], world_size: int = 2, build_datasets: bool = True,
              reload_canaries: int = 1, settings=None):
        phases: dict = {}
        processor, rows = research_cli._prepare_training_rows(
            train_file=folder / "train.jsonl",
            validation_file=folder / "validation.jsonl",
            settings=settings or _settings(),
            output_dir=folder / "training",
            world_size=world_size,
            smoke_steps=1,
            reload_canaries=reload_canaries,
            build_datasets=build_datasets,
            memory_phases=phases,
        )
        self.assertEqual(sorted(phases), ["after_arrow_compact_gc", "after_row_cache_load"])
        return processor, rows

    def test_the_first_start_builds_and_keeps_the_rows_and_later_starts_memory_map_them(self) -> None:
        with _Folder() as folder:
            (folder / "train.jsonl").write_text('{"row": 1}\n', encoding="utf-8")
            (folder / "validation.jsonl").write_text('{"row": 2}\n', encoding="utf-8")
            train, validation = _examples(40), _examples(5, start=700)
            calls: list[str] = []
            target = folder / "rows.compact"
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(target)}), \
                    patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)), \
                    patch.object(research_cli, "load_exact_processor",
                                 return_value=(types.SimpleNamespace(apply_chat_template=lambda *a, **k: ""),
                                               "AutoProcessor")) as loader:
                first_processor, first = self._rows(folder, calls=calls)
                self.assertEqual(calls, ["gate"])
                self.assertEqual(first_processor, "processor-from-gate")
                self.assertTrue((target / MANIFEST_NAME).is_file())
                loader.assert_not_called()

                # The other rank of the same start, and every later start: no gate, no row objects.
                second_processor, second = self._rows(folder, calls=calls)
                self.assertEqual(calls, ["gate"])
                loader.assert_called_once()
                self.assertTrue(callable(second_processor.apply_chat_template))
                for name in ("train_dataset", "eval_dataset"):
                    self.assertTrue(_table(getattr(second, name)).equals(_table(getattr(first, name))), name)
                    self.assertTrue(getattr(second, name).cache_files)
                self.assertEqual(second.smoke_train_examples, first.smoke_train_examples)
                self.assertEqual(second.smoke_train_examples, train[:8])
                self.assertEqual(second.canary_train_examples, first.canary_train_examples)
                self.assertEqual(second.validation_examples, validation)
                # The report differs only in what the completed-adapter check already ignores.
                self.assertTrue(second.data_report["row_gate_cache"]["hit"])
                self.assertEqual(research_cli._comparable_data_report(second.data_report),
                                 research_cli._comparable_data_report(first.data_report))

                # Other rows kept as objects are other compact rows: built again, and kept in their place.
                _, third = self._rows(folder, calls=calls, reload_canaries=64)
                self.assertEqual(calls, ["gate", "gate"])
                self.assertFalse(third.train_dataset.cache_files)
                # A start that only finishes a saved adapter takes the kept rows and needs no table.
                _, finishing = self._rows(folder, calls=calls, reload_canaries=64, build_datasets=False)
                self.assertEqual(calls, ["gate", "gate"])
                self.assertIsNone(finishing.train_dataset)
                self.assertIsNone(finishing.eval_dataset)
                self.assertEqual(finishing.validation_examples, validation)
                del second, third, finishing

    def test_without_a_named_directory_or_readable_code_the_rows_are_built_as_before(self) -> None:
        with _Folder() as folder:
            (folder / "train.jsonl").write_text('{"row": 1}\n', encoding="utf-8")
            (folder / "validation.jsonl").write_text('{"row": 2}\n', encoding="utf-8")
            train, validation = _examples(20), _examples(3, start=700)
            calls: list[str] = []
            with patch.dict(os.environ, {}, clear=False), \
                    patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)):
                os.environ.pop(COMPACT_ROWS_ENV, None)
                for _ in range(2):
                    processor, rows = self._rows(folder, calls=calls, world_size=1)
                    self.assertEqual(processor, "processor-from-gate")
                    self.assertEqual(len(rows.train_dataset), 20)
                    self.assertFalse(rows.train_dataset.cache_files)
            self.assertEqual(calls, ["gate", "gate"])

            # A row preparation whose source cannot be read (here a mock) cannot be named in a key: no compact rows.
            target = folder / "rows.compact"
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(target)}), \
                    patch.object(research_cli, "prepare_research_examples",
                                 return_value=("processor-from-gate", list(train), list(validation), {"splits": "checked"})):
                processor, rows = self._rows(folder, calls=calls, world_size=1)
            self.assertEqual(len(rows.train_dataset), 20)
            self.assertFalse(target.exists())

            # A finishing start builds no table and so keeps nothing.
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(target)}), \
                    patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)):
                _, rows = self._rows(folder, calls=calls, world_size=1, build_datasets=False)
            self.assertIsNone(rows.train_dataset)
            self.assertFalse(target.exists())

    def test_key_of_the_trainer_names_the_installed_row_preparation(self) -> None:
        with _Folder() as folder:
            (folder / "train.jsonl").write_text('{"row": 1}\n', encoding="utf-8")
            (folder / "validation.jsonl").write_text('{"row": 2}\n', encoding="utf-8")

            def location():
                return research_cli._compact_rows_location(
                    train_file=folder / "train.jsonl", validation_file=folder / "validation.jsonl",
                    settings=_settings(), smoke_steps=1, reload_canaries=1)

            self.assertIsNone(location())
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(folder / "rows.compact")}):
                stock_directory, stock_key = location()
                self.assertEqual(stock_directory, folder / "rows.compact")
                self.assertEqual(location()[1], stock_key)
                # An entry point that installs its own preparation (research/minimal_env/train_sft.py) is other code.
                with patch.object(research_cli, "prepare_research_examples", _fake_prepare([], [], [])):
                    self.assertNotEqual(location()[1], stock_key)


class ResumeIntervalTests(unittest.TestCase):
    def test_validation_interval_follows_the_arguments_only_when_asked(self) -> None:
        fake_transformers = types.SimpleNamespace(TrainerCallback=object)
        save_flag, eval_flag = "PSSE_SFT_RESUME_SAVE_STEPS_FROM_ARGS", "PSSE_SFT_RESUME_EVAL_STEPS_FROM_ARGS"

        def restored(flags: dict[str, str], *, eval_steps) -> dict:
            callbacks: list = []
            trainer = types.SimpleNamespace(add_callback=callbacks.append)
            with patch.dict("sys.modules", {"transformers": fake_transformers}), patch.dict(os.environ, flags):
                for flag in (save_flag, eval_flag):
                    if flag not in flags:
                        os.environ.pop(flag, None)
                research_cli._install_resume_save_interval(trainer)
            state = types.SimpleNamespace(global_step=1216, save_steps=32, eval_steps=128, logging_steps=1)
            for callback in callbacks:
                callback.on_train_begin(types.SimpleNamespace(save_steps=8, eval_steps=eval_steps), state,
                                        types.SimpleNamespace())
            return vars(state)

        untouched = dict(global_step=1216, save_steps=32, eval_steps=128, logging_steps=1)
        self.assertEqual(restored({}, eval_steps=256), untouched)
        self.assertEqual(restored({save_flag: "1"}, eval_steps=256), dict(untouched, save_steps=8))
        self.assertEqual(restored({eval_flag: "1"}, eval_steps=256), dict(untouched, eval_steps=256))
        self.assertEqual(restored({save_flag: "1", eval_flag: "1"}, eval_steps=256),
                         dict(untouched, save_steps=8, eval_steps=256))
        # No step-based validation in the arguments: the checkpoint's interval stays.
        self.assertEqual(restored({eval_flag: "1"}, eval_steps=None), untouched)


if __name__ == "__main__":
    unittest.main()
