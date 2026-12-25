"""The trainer's rows in the form it trains on, kept on disk between starts.

``research-train`` turns the gated rows (``PreparedExample`` objects holding Python lists) into two
compact Arrow tables before it trains.  On a long pass that is most of every start: each rank first
holds all the Python objects (about 1.4 MB a row at 13,500 tokens, 75 GB for 54,822 rows) and then
copies them into Arrow, one rank after the other, with every card idle.  A pass on preemptible nodes
starts again after each preemption, so the cost repeats.

This module keeps the result of that conversion.  The two tables are written once as Arrow IPC
streams and memory-mapped by every later start; the few rows the trainer still needs as objects (the
optimizer-smoke rows, the reload canaries, the validation rows) and the row-gate report sit beside
them.  A start that finds the directory for its key opens no row file and unpickles no row.

The key is the caller's.  It must name everything the stored tables depend on: the row files, the
gate's settings, and the code that prepares, selects and converts the rows.  A directory that is
missing, incomplete, unreadable or for another key is a miss, never an error; the caller then builds
the tables as before.  What is written is read back and compared with what was built before any
start may use it.
"""

from __future__ import annotations

import array
import gc
import hashlib
import inspect
import json
import os
import pickle
import shutil
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

COMPACT_ROWS_ENV = "PSSE_SFT_COMPACT_ROW_CACHE"
COMPACT_ROWS_CONTRACT = "research_compact_rows_v1"
MANIFEST_NAME = "manifest.json"
RETAINED_NAME = "retained.pkl"
SPLITS = ("train", "validation")
#: Rows of each table that are hashed when it is written and again when it is opened.
FINGERPRINT_ROWS = 32


@dataclass
class CompactRows:
    """What one start of the trainer needs from its rows."""

    train_dataset: Any
    eval_dataset: Any
    smoke_train_examples: list[Any]
    canary_train_examples: list[Any]
    validation_examples: list[Any]
    data_report: dict[str, Any]


class _Miss(Exception):
    """The directory is not usable for this key; the message says why."""


def _say(message: str) -> None:
    print(f"[compact rows] {message}", file=sys.stderr, flush=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_sha256(function: Callable[..., Any]) -> str:
    """SHA-256 of a function's own source text."""
    return hashlib.sha256(inspect.getsource(function).encode("utf-8")).hexdigest()


def defining_file(function: Callable[..., Any]) -> Path:
    """The source file a function is written in (its own, also when it wraps another)."""
    path = inspect.getsourcefile(function)
    if not path or not Path(path).is_file():
        raise TypeError(f"{function!r} has no source file")
    return Path(path).resolve()


def code_identity(
    *, files: Iterable[str | Path], functions: Iterable[Callable[..., Any]]
) -> list[list[str]]:
    """Digests of whole files and of single functions, in an order that does not depend on the caller's."""
    unique = {Path(path).resolve() for path in files}
    identity = [["file", path.name, file_sha256(path)] for path in unique]
    identity += [["function", function.__qualname__, source_sha256(function)] for function in functions]
    return sorted(identity)


def _library_versions() -> dict[str, str]:
    import datasets
    import pyarrow

    return {"datasets": str(datasets.__version__), "pyarrow": str(pyarrow.__version__)}


def compact_rows_key(
    *,
    train_file: str | Path,
    validation_file: str | Path,
    settings: Any,
    selection: Mapping[str, Any],
    code: Any,
) -> str:
    """The key of the stored tables: the row files, the gate's settings, the rows kept as objects, the code."""
    payload = {
        "contract": COMPACT_ROWS_CONTRACT,
        "rows": [file_sha256(train_file), file_sha256(validation_file)],
        "settings": [
            settings.model_name,
            settings.revision,
            settings.max_length,
            settings.allow_prompt_truncation,
        ],
        "selection": dict(selection),
        "code": code,
        "libraries": _library_versions(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _arrow_table(dataset: Any) -> Any:
    """The ``pyarrow.Table`` under a ``datasets.Dataset``."""
    data = dataset.data
    return getattr(data, "table", data)


def _fingerprint(dataset: Any) -> str:
    """SHA-256 over evenly spaced rows of a table, all columns: tells another table, or a damaged one, apart."""
    count = len(dataset)
    names = list(dataset.column_names)
    digest = hashlib.sha256(f"{count}|{','.join(names)}".encode("utf-8"))
    if count:
        span = max(1, FINGERPRINT_ROWS - 1)
        for index in sorted({(position * (count - 1)) // span for position in range(FINGERPRINT_ROWS)}):
            row = dataset[index]
            for name in names:
                values = row[name]
                digest.update(f"|{index}:{name}:{len(values)}|".encode("utf-8"))
                digest.update(array.array("q", values).tobytes())
    return digest.hexdigest()


def _fsync(path: Path) -> None:
    with path.open("rb+") as stream:
        os.fsync(stream.fileno())


def _write_table(path: Path, table: Any) -> None:
    import pyarrow as pa

    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    _fsync(path)


def _read(directory: Path, key: str) -> CompactRows:
    """The stored rows of ``directory`` for ``key``; raises on anything that does not fit."""
    manifest_path = directory / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise _Miss("has no manifest") from None
    if not isinstance(manifest, Mapping) or manifest.get("contract") != COMPACT_ROWS_CONTRACT:
        raise _Miss("is not of this contract")
    if manifest.get("key") != key:
        raise _Miss("is for other rows, settings or code")
    for name, size in dict(manifest.get("files") or {}).items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != int(size):
            raise _Miss(f"holds a missing or resized {name}")
    from datasets import Dataset

    tables: dict[str, Any] = {}
    for split in SPLITS:
        recorded = dict((manifest.get("splits") or {}).get(split) or {})
        # Memory-mapped: the pages are read when a row is, and shared by every rank on the node.
        dataset = Dataset.from_file(str(directory / f"{split}.arrow"))
        if len(dataset) != recorded.get("rows") or list(dataset.column_names) != recorded.get("columns"):
            raise _Miss(f"holds another {split} table than its manifest names")
        # The row offsets are checked before any row is read: a damaged offset must be a miss, not a crash.
        _arrow_table(dataset).validate(full=True)
        if _fingerprint(dataset) != recorded.get("fingerprint"):
            raise _Miss(f"holds a {split} table that no longer matches its fingerprint")
        tables[split] = dataset
    with (directory / RETAINED_NAME).open("rb") as stream:
        retained = pickle.load(stream)
    if not isinstance(retained, Mapping) or retained.get("key") != key:
        raise _Miss("holds retained rows of another key")
    return CompactRows(
        train_dataset=tables["train"],
        eval_dataset=tables["validation"],
        smoke_train_examples=list(retained["smoke_train_examples"]),
        canary_train_examples=list(retained["canary_train_examples"]),
        validation_examples=list(retained["validation_examples"]),
        data_report=dict(retained["data_report"]),
    )


def load_compact_rows(directory: str | Path, key: str) -> CompactRows | None:
    """The stored rows for ``key``, or None when ``directory`` does not hold them (never an error)."""
    directory = Path(directory)
    if not (directory / MANIFEST_NAME).is_file():
        return None
    started = time.perf_counter()
    try:
        rows = _read(directory, key)
    except _Miss as miss:
        _say(f"{directory} {miss}; building the rows again")
        return None
    except Exception as exc:
        _say(f"{directory} unreadable ({type(exc).__name__}: {exc}); building the rows again")
        return None
    _say(
        f"{len(rows.train_dataset)} + {len(rows.eval_dataset)} rows memory-mapped from {directory} "
        f"in {time.perf_counter() - started:.1f} s"
    )
    return rows


def _publish(temporary: Path, directory: Path) -> None:
    """Put the finished directory in place: a reader sees the old rows, no rows or the new rows, never a part."""
    if not directory.exists():
        os.replace(temporary, directory)
        return
    stale = directory.with_name(f"{temporary.name}.old")
    shutil.rmtree(stale, ignore_errors=True)
    os.replace(directory, stale)
    os.replace(temporary, directory)
    # A trainer that still maps the replaced tables keeps them until it ends: they are unlinked, never rewritten.
    shutil.rmtree(stale, ignore_errors=True)


def store_compact_rows(directory: str | Path, key: str, rows: CompactRows) -> bool:
    """Write ``rows`` for later starts; True when they are in place and read back equal to what was built."""
    if rows.train_dataset is None or rows.eval_dataset is None:
        return False
    directory = Path(directory)
    temporary = directory.with_name(f"{directory.name}.tmp-{socket.gethostname()}-{os.getpid()}")
    started = time.perf_counter()
    try:
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        built = {"train": rows.train_dataset, "validation": rows.eval_dataset}
        manifest: dict[str, Any] = {
            "contract": COMPACT_ROWS_CONTRACT,
            "key": key,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "libraries": _library_versions(),
            "splits": {},
            "files": {},
        }
        for split, dataset in built.items():
            path = temporary / f"{split}.arrow"
            _write_table(path, _arrow_table(dataset))
            manifest["splits"][split] = {
                "rows": len(dataset),
                "columns": list(dataset.column_names),
                "fingerprint": _fingerprint(dataset),
            }
            manifest["files"][path.name] = path.stat().st_size
        retained_path = temporary / RETAINED_NAME
        with retained_path.open("wb") as stream:
            pickle.dump(
                {
                    "key": key,
                    "smoke_train_examples": list(rows.smoke_train_examples),
                    "canary_train_examples": list(rows.canary_train_examples),
                    "validation_examples": list(rows.validation_examples),
                    "data_report": dict(rows.data_report),
                },
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            stream.flush()
            os.fsync(stream.fileno())
        manifest["files"][RETAINED_NAME] = retained_path.stat().st_size
        manifest_path = temporary / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _fsync(manifest_path)

        # Before any start may use them: what was written is what was built, value for value.
        stored = _read(temporary, key)
        for split, dataset in (("train", stored.train_dataset), ("validation", stored.eval_dataset)):
            if not _arrow_table(dataset).equals(_arrow_table(built[split])):
                raise _Miss(f"the {split} table read back differs from the one built")
        if (
            stored.smoke_train_examples != list(rows.smoke_train_examples)
            or stored.canary_train_examples != list(rows.canary_train_examples)
            or stored.validation_examples != list(rows.validation_examples)
        ):
            raise _Miss("the retained rows read back differ from the ones built")
        del stored, dataset
        gc.collect()
        _publish(temporary, directory)
    except Exception as exc:
        _say(f"not kept in {directory} ({type(exc).__name__}: {exc}); this start trains on the rows it built")
        shutil.rmtree(temporary, ignore_errors=True)
        return False
    _say(
        f"{len(rows.train_dataset)} + {len(rows.eval_dataset)} rows kept in {directory} "
        f"in {time.perf_counter() - started:.1f} s; later starts memory-map them"
    )
    return True
