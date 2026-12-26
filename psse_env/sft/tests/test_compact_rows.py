from __future__ import annotations

import gc
import hashlib
import os
import tempfile
import time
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
    key_directory,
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


# As a row preparation that keeps a gate cache names it in its module (research/minimal_env/train_sft.py does).
GATE_CACHE_ENV = "PSSE_TEST_COMPACT_ROWS_GATE_CACHE"


def gate_cache_key(train_file, validation_file, settings) -> str:
    digest = hashlib.sha256(str(settings.max_length).encode("utf-8"))
    for path in (train_file, validation_file):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _stores(root: Path) -> list[str]:
    """The directories under `root` that hold kept rows."""
    return sorted(path.name for path in root.iterdir() if (path / MANIFEST_NAME).is_file()) if root.is_dir() else []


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
            root = folder / "rows.compact"
            self.assertTrue(store_compact_rows(root, "key-a", built))
            target = key_directory(root, "key-a")
            self.assertEqual(sorted(path.name for path in target.iterdir()),
                             ["manifest.json", "retained.pkl", "train.arrow", "validation.arrow"])
            self.assertEqual([path.name for path in root.iterdir()], ["key-a"])  # no temporary left

            kept = load_compact_rows(root, "key-a")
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
            root = folder / "rows.compact"
            self.assertIsNone(load_compact_rows(root, "key-a"))  # nothing there yet
            self.assertTrue(store_compact_rows(root, "key-a", built))
            self.assertIsNone(load_compact_rows(root, "key-b"))  # other rows, settings or code
            target = key_directory(root, "key-a")

            train = target / "train.arrow"
            intact = train.read_bytes()
            train.write_bytes(intact[:-64])  # cut short
            self.assertIsNone(load_compact_rows(root, "key-a"))
            damaged = bytearray(intact)
            for offset in range(len(damaged) // 2, len(damaged) // 2 + 4096):
                damaged[offset] ^= 0x5A  # same size, other values
            train.write_bytes(bytes(damaged))
            self.assertIsNone(load_compact_rows(root, "key-a"))
            for offset in (len(intact) // 3, len(intact) - 9):
                flipped = bytearray(intact)
                flipped[offset] ^= 0x01  # one bit, anywhere in the file
                train.write_bytes(bytes(flipped))
                self.assertIsNone(load_compact_rows(root, "key-a"), offset)
            train.write_bytes(intact)
            self.assertIsNotNone(load_compact_rows(root, "key-a"))
            gc.collect()

            # A file system that will not answer for the manifest is a miss too.
            with patch.object(Path, "is_file", side_effect=PermissionError("denied")):
                self.assertIsNone(load_compact_rows(root, "key-a"))
            retained = target / "retained.pkl"
            kept_bytes = retained.read_bytes()
            retained.write_bytes(bytes(byte ^ 0xFF for byte in kept_bytes))  # same size, not what was written
            self.assertIsNone(load_compact_rows(root, "key-a"))
            retained.write_bytes(b"not a pickle")
            self.assertIsNone(load_compact_rows(root, "key-a"))
            retained.write_bytes(kept_bytes)
            self.assertIsNotNone(load_compact_rows(root, "key-a"))
            gc.collect()
            (target / MANIFEST_NAME).unlink()  # an interrupted write leaves no manifest
            self.assertIsNone(load_compact_rows(root, "key-a"))

    def test_rows_of_another_key_are_kept_beside_and_nothing_is_replaced(self) -> None:
        with _Folder() as folder:
            root = folder / "rows.compact"
            first = _built_rows(_examples(30), _examples(4, start=500))
            second = _built_rows(_examples(34, start=7), _examples(5, start=900))
            self.assertTrue(store_compact_rows(root, "key-a", first))
            self.assertTrue(store_compact_rows(root, "key-b", second))
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["key-a", "key-b"])
            kept_first, kept_second = load_compact_rows(root, "key-a"), load_compact_rows(root, "key-b")
            self.assertTrue(_table(kept_first.train_dataset).equals(_table(first.train_dataset)))
            self.assertTrue(_table(kept_second.train_dataset).equals(_table(second.train_dataset)))
            self.assertEqual((len(kept_first.eval_dataset), len(kept_second.eval_dataset)), (4, 5))
            del kept_first, kept_second

    def test_rows_in_place_are_never_written_again_under_a_start_that_has_them_mapped(self) -> None:
        with _Folder() as folder:
            root = folder / "rows.compact"
            built = _built_rows(_examples(30), _examples(4, start=500))
            self.assertTrue(store_compact_rows(root, "key-a", built))
            target = key_directory(root, "key-a")

            def state() -> dict:
                return {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in target.iterdir()}

            before = state()
            reader = load_compact_rows(root, "key-a")  # a start, perhaps of another pass on another node
            time.sleep(0.05)
            self.assertTrue(store_compact_rows(root, "key-a", built))  # found in place: nothing is written
            # They appear while this start writes its own: its own are thrown away, the ones in place stay.
            with patch.object(compact_rows, "_holds", side_effect=[False, True]):
                self.assertTrue(store_compact_rows(root, "key-a", built))
            self.assertEqual(state(), before)
            self.assertEqual([path.name for path in root.iterdir()], ["key-a"])
            self.assertEqual([reader.train_dataset[index] for index in range(30)],
                             [built.train_dataset[index] for index in range(30)])
            del reader

    def test_an_unusable_directory_in_a_keys_place_is_moved_aside_and_left(self) -> None:
        with _Folder() as folder:
            root = folder / "rows.compact"
            built = _built_rows(_examples(20), _examples(3, start=500))
            target = key_directory(root, "key-a")
            target.mkdir(parents=True)
            (target / "train.arrow").write_bytes(b"left by something else")
            self.assertTrue(store_compact_rows(root, "key-a", built))
            names = sorted(path.name for path in root.iterdir())
            aside = [name for name in names if name.startswith(".unusable-key-a-")]
            self.assertEqual((len(names), len(aside)), (2, 1), names)
            self.assertEqual((root / aside[0] / "train.arrow").read_bytes(), b"left by something else")
            kept = load_compact_rows(root, "key-a")
            self.assertTrue(_table(kept.train_dataset).equals(_table(built.train_dataset)))
            del kept

    def test_good_rows_moved_aside_by_mistake_are_put_back(self) -> None:
        with _Folder() as folder:
            root = folder / "rows.compact"
            built = _built_rows(_examples(20), _examples(3, start=500))
            self.assertTrue(store_compact_rows(root, "key-a", built))
            # Two starts publish at once and this one judged the place before the other filled it: it finds
            # good rows in the directory it moved aside, puts them back and throws its own away.
            with patch.object(compact_rows, "_holds", side_effect=[False, False, True, True]):
                self.assertTrue(store_compact_rows(root, "key-a", built))
            self.assertEqual([path.name for path in root.iterdir()], ["key-a"])
            kept = load_compact_rows(root, "key-a")
            self.assertTrue(_table(kept.train_dataset).equals(_table(built.train_dataset)))
            del kept

    def test_what_a_killed_start_left_half_written_is_cleared_a_day_later(self) -> None:
        with _Folder() as folder:
            root = folder / "rows.compact"
            old, fresh = root / ".tmp-key-x-node1-11", root / ".tmp-key-y-node2-22"
            for left in (old, fresh):
                left.mkdir(parents=True)
                (left / "train.arrow").write_bytes(b"half a table")
            two_days_ago = time.time() - 2 * 24 * 3600
            os.utime(old, (two_days_ago, two_days_ago))
            self.assertIsNone(load_compact_rows(root, "key-a"))  # any start clears them
            self.assertEqual([path.name for path in root.iterdir()], [fresh.name])  # another start may be writing it

    def test_nothing_is_kept_when_the_tables_were_not_built_or_do_not_read_back(self) -> None:
        with _Folder() as folder:
            built = _built_rows(_examples(20), _examples(3, start=500))
            root = folder / "rows.compact"
            without = CompactRows(None, None, built.smoke_train_examples, built.canary_train_examples,
                                  built.validation_examples, built.data_report)
            self.assertFalse(store_compact_rows(root, "key-a", without))
            self.assertFalse(root.exists())
            # A write that does not read back equal is thrown away, and the start goes on with what it built.
            with patch.object(compact_rows, "_fingerprint", side_effect=["written", "written", "read", "read"]):
                self.assertFalse(store_compact_rows(root, "key-a", built))
            self.assertEqual(list(root.iterdir()), [])

    def test_key_follows_the_gate_its_cache_file_the_selection_and_the_code(self) -> None:
        selection = {"batch_size": 1, "smoke_steps": 1, "reload_canaries": 1}
        code = code_identity(files=[Path(compact_rows.__file__)], functions=[_records_dataset])

        def key(**changes):
            values = dict(gate_key="gate-1", gate_file=[13899534054, 5], settings=_settings(),
                          selection=selection, code=code)
            values.update(changes)
            return compact_rows_key(**values)

        base = key()
        self.assertEqual(base, key())
        self.assertNotEqual(base, key(gate_key="gate-2"))  # other rows, gate settings or gate code
        self.assertNotEqual(base, key(gate_file=[13899534054, 6]))  # the gate's cache written again
        self.assertNotEqual(base, key(gate_file=[13899534055, 5]))
        self.assertNotEqual(base, key(settings=_settings(max_length=16384)))
        self.assertNotEqual(base, key(settings=_settings(revision="1" * 40)))
        self.assertNotEqual(base, key(selection=dict(selection, reload_canaries=8)))
        self.assertNotEqual(base, key(code=code_identity(files=[Path(compact_rows.__file__)],
                                                          functions=[_records_dataset, _example])))
        self.assertNotEqual(base, key(code=code_identity(files=[Path(__file__)], functions=[_records_dataset])))
        # The same files and functions in another order are the same code.
        self.assertEqual(
            code_identity(files=[Path(__file__), Path(compact_rows.__file__)], functions=[_example, _records_dataset]),
            code_identity(files=[Path(compact_rows.__file__), Path(__file__)], functions=[_records_dataset, _example]),
        )
        self.assertEqual(key_directory(Path("rows.compact"), base), Path("rows.compact") / base[:24])


def _fake_prepare(calls: list[str], train: list[PreparedExample], validation: list[PreparedExample],
                  *, writes: Path | None = None, replaced: Path | None = None):
    def prepare(*, train_file, validation_file, settings):
        calls.append("gate")
        gated_here = writes is not None and not writes.exists()
        if gated_here:
            writes.write_bytes(b"the gated rows")  # as the gate does when it had to run
        if replaced is not None:
            replaced.write_bytes(b"gated anew by another process, call %d" % len(calls))
        report = {"splits": "checked",
                  "row_gate_cache": {"hit": not gated_here, "key": "gate", "seconds": 235.6}}
        return "processor-from-gate", list(train), list(validation), report

    return prepare


class TrainerRowsTests(unittest.TestCase):
    def _folder(self, folder: Path) -> tuple[Path, Path]:
        (folder / "train.jsonl").write_text('{"row": 1}\n', encoding="utf-8")
        (folder / "validation.jsonl").write_text('{"row": 2}\n', encoding="utf-8")
        return folder / "rows.compact", folder / "row_gate_cache.pkl"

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
            root, gate = self._folder(folder)
            gate.write_bytes(b"the gated rows")
            train, validation = _examples(40), _examples(5, start=700)
            calls: list[str] = []
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(root), GATE_CACHE_ENV: str(gate)}), \
                    patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)), \
                    patch.object(research_cli, "load_exact_processor",
                                 return_value=(types.SimpleNamespace(apply_chat_template=lambda *a, **k: ""),
                                               "AutoProcessor")) as loader:
                first_processor, first = self._rows(folder, calls=calls)
                self.assertEqual(calls, ["gate"])
                self.assertEqual(first_processor, "processor-from-gate")
                self.assertEqual(len(_stores(root)), 1)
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

                # Other rows kept as objects are other compact rows: built again, and kept beside the first.
                _, third = self._rows(folder, calls=calls, reload_canaries=64)
                self.assertEqual(calls, ["gate", "gate"])
                self.assertFalse(third.train_dataset.cache_files)
                self.assertEqual(len(_stores(root)), 2)
                # A start that only finishes a saved adapter takes the kept rows and needs no table.
                _, finishing = self._rows(folder, calls=calls, reload_canaries=64, build_datasets=False)
                self.assertEqual(calls, ["gate", "gate"])
                self.assertIsNone(finishing.train_dataset)
                self.assertIsNone(finishing.eval_dataset)
                self.assertEqual(finishing.validation_examples, validation)

                # The gate's cache written again (deleted by hand, or the rows gated again): the tables kept
                # from the old one are not used, and the start that still maps them keeps them.
                gate.write_bytes(b"the rows, gated again")
                _, again = self._rows(folder, calls=calls)
                self.assertEqual(calls, ["gate", "gate", "gate"])
                self.assertFalse(again.train_dataset.cache_files)
                self.assertEqual(len(_stores(root)), 3)
                self.assertEqual(second.train_dataset[7], first.train_dataset[7])
                _, after = self._rows(folder, calls=calls)
                self.assertEqual(calls, ["gate", "gate", "gate"])
                self.assertTrue(after.train_dataset.cache_files)
                del second, third, finishing, again, after

    def test_rows_gated_by_the_first_start_itself_are_kept_under_the_cache_file_it_wrote(self) -> None:
        with _Folder() as folder:
            root, gate = self._folder(folder)
            train, validation = _examples(24), _examples(3, start=700)
            calls: list[str] = []
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(root), GATE_CACHE_ENV: str(gate)}), \
                    patch.object(research_cli, "prepare_research_examples",
                                 _fake_prepare(calls, train, validation, writes=gate)), \
                    patch.object(research_cli, "load_exact_processor",
                                 return_value=(types.SimpleNamespace(apply_chat_template=lambda *a, **k: ""),
                                               "AutoProcessor")):
                _, first = self._rows(folder, calls=calls)  # no cache file yet, so nothing to look for
                self.assertTrue(gate.is_file())
                self.assertEqual(len(_stores(root)), 1)
                _, second = self._rows(folder, calls=calls)
                self.assertEqual(calls, ["gate"])
                self.assertTrue(second.train_dataset.cache_files)
                self.assertTrue(_table(second.train_dataset).equals(_table(first.train_dataset)))
                del second

    def test_rows_are_not_kept_when_the_gates_cache_was_written_again_while_they_were_prepared(self) -> None:
        with _Folder() as folder:
            root, gate = self._folder(folder)
            gate.write_bytes(b"the gated rows")
            train, validation = _examples(24), _examples(3, start=700)
            calls: list[str] = []
            processor = (types.SimpleNamespace(apply_chat_template=lambda *a, **k: ""), "AutoProcessor")
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(root), GATE_CACHE_ENV: str(gate)}), \
                    patch.object(research_cli, "load_exact_processor", return_value=processor):
                # Another process gates the rows anew while this start reads the old cache: which file these
                # rows came from is no longer certain, so they are not kept under the new one.
                with patch.object(research_cli, "prepare_research_examples",
                                  _fake_prepare(calls, train, validation, replaced=gate)):
                    _, first = self._rows(folder, calls=calls)
                self.assertEqual(len(first.train_dataset), 24)
                self.assertEqual(_stores(root), [])
                # The same while this start converts its rows, after the preparation has returned.
                real_convert = research_cli._records_dataset

                def convert(*args, **kwargs):
                    gate.write_bytes(b"gated anew during the conversion")
                    return real_convert(*args, **kwargs)

                with patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)), \
                        patch.object(research_cli, "_records_dataset", convert):
                    self._rows(folder, calls=calls)
                self.assertEqual(_stores(root), [])
                # With the file left alone the next start keeps its rows, and the one after maps them.
                with patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)):
                    self._rows(folder, calls=calls)
                    self.assertEqual(len(_stores(root)), 1)
                    _, mapped = self._rows(folder, calls=calls)
                self.assertEqual(calls, ["gate"] * 3)
                self.assertTrue(mapped.train_dataset.cache_files)
                del mapped

    def test_without_a_named_directory_a_gate_cache_or_readable_code_the_rows_are_built_as_before(self) -> None:
        with _Folder() as folder:
            root, gate = self._folder(folder)
            gate.write_bytes(b"the gated rows")
            train, validation = _examples(20), _examples(3, start=700)
            calls: list[str] = []

            def built_twice() -> None:
                for _ in range(2):
                    processor, rows = self._rows(folder, calls=calls, world_size=1)
                    self.assertEqual(processor, "processor-from-gate")
                    self.assertEqual(len(rows.train_dataset), 20)
                    self.assertFalse(rows.train_dataset.cache_files)

            # No directory named.
            with patch.dict(os.environ, {GATE_CACHE_ENV: str(gate)}), \
                    patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)):
                os.environ.pop(COMPACT_ROWS_ENV, None)
                built_twice()
            # A preparation that keeps no gate cache (its variable is not set): there is nothing for the tables
            # to follow, so none are kept.  The stock preparation, which renders every row at every start, is such a one.
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(root)}), \
                    patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)):
                os.environ.pop(GATE_CACHE_ENV, None)
                built_twice()
            self.assertEqual(calls, ["gate"] * 4)
            self.assertFalse(root.exists())

            # A row preparation whose source cannot be read (here a mock) cannot be named in a key: no compact rows.
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(root), GATE_CACHE_ENV: str(gate)}), \
                    patch.object(research_cli, "prepare_research_examples",
                                 return_value=("processor-from-gate", list(train), list(validation), {"splits": "checked"})):
                processor, rows = self._rows(folder, calls=calls, world_size=1)
            self.assertEqual(len(rows.train_dataset), 20)
            self.assertFalse(root.exists())

            # A finishing start builds no table and so keeps nothing.
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(root), GATE_CACHE_ENV: str(gate)}), \
                    patch.object(research_cli, "prepare_research_examples", _fake_prepare(calls, train, validation)):
                _, rows = self._rows(folder, calls=calls, world_size=1, build_datasets=False)
            self.assertIsNone(rows.train_dataset)
            self.assertFalse(root.exists())

    def test_key_of_the_trainer_follows_the_installed_preparations_gate_cache(self) -> None:
        with _Folder() as folder:
            root, gate = self._folder(folder)

            def plan():
                return research_cli._compact_rows_plan(
                    train_file=folder / "train.jsonl", validation_file=folder / "validation.jsonl",
                    settings=_settings(), smoke_steps=1, reload_canaries=1)

            self.assertIsNone(plan())  # no directory named
            with patch.dict(os.environ, {COMPACT_ROWS_ENV: str(root), GATE_CACHE_ENV: str(gate)}):
                # A preparation written in a module that names no gate cache (research_cli's own is one).
                with patch.object(research_cli, "prepare_research_examples", research_cli._select_retained_train_examples):
                    self.assertIsNone(plan())
                with patch.object(research_cli, "prepare_research_examples", _fake_prepare([], [], [])):
                    found = plan()
                    self.assertEqual((found.root, found.gate_file), (root, gate))
                    self.assertIsNone(found.key())  # the gate has not written its cache yet
                    gate.write_bytes(b"one")
                    first = found.key()
                    self.assertEqual(first, plan().key())
                    gate.write_bytes(b"three")  # written again
                    self.assertNotEqual(found.key(), first)
                    (folder / "train.jsonl").write_text('{"row": 3}\n', encoding="utf-8")  # other rows: another gate key
                    self.assertNotEqual(plan().key(), found.key())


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
