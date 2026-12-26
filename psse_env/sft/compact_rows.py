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

What the tables follow.  They are made from the rows a row preparation hands over, and only a
preparation that keeps a gate cache can say cheaply which rows those are.  Such a preparation names,
in its module, ``gate_cache_key(train_file, validation_file, settings)`` and ``GATE_CACHE_ENV`` (the
environment variable holding its cache file's path); research/minimal_env/train_sft.py does.  The key
of the tables is then the gate's key, the state of the gate's cache file (size and modification
time), the rows kept as objects, the code that selects and converts the rows, and the library
versions.  So the tables are never fresher or staler than the gate's cache: whatever makes the gate
run again, deleting its cache file included, makes the tables be built again.  With a preparation
that keeps no gate cache nothing is kept here.

Where they are kept.  The directory named by ``PSSE_SFT_COMPACT_ROW_CACHE`` holds one directory per
key.  A directory in place is never rewritten, replaced or removed by this module: a start on another
node may have its tables memory-mapped, and a file removed from another node is gone under the
reader.  Directories of keys no pass uses any more are therefore left for a person to delete.  A
directory that is missing, incomplete, damaged or for another key is a miss, never an error; the
caller then builds the tables as before.  What is written is read back and compared with what was
built before any start may use it, and every start checks each file against the checksum taken then.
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
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

COMPACT_ROWS_ENV = "PSSE_SFT_COMPACT_ROW_CACHE"
COMPACT_ROWS_CONTRACT = "research_compact_rows_v2"
MANIFEST_NAME = "manifest.json"
RETAINED_NAME = "retained.pkl"
SPLITS = ("train", "validation")
#: Rows of each table that are read through ``datasets`` and hashed when it is written and when it is opened.
FINGERPRINT_ROWS = 32
#: Leading characters of a key that name its directory.
KEY_DIRECTORY_CHARS = 24
#: A temporary directory this old belongs to a start that was killed while it wrote (a write takes minutes).
ABANDONED_AFTER_SECONDS = 24 * 3600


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


def file_crc32(path: str | Path) -> int:
    """CRC-32 of a whole file, read in pieces (the tables are several GB)."""
    value = 0
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            value = zlib.crc32(chunk, value)
    return value & 0xFFFFFFFF


def file_identity(path: str | Path) -> list[int] | None:
    """Size and modification time of a file, which change when it is written again; None when there is none.

    The file is opened first: over NFS a bare ``stat`` may answer from attributes cached before another
    node replaced the file, an open asks the server.
    """
    try:
        with Path(path).open("rb") as stream:
            status = os.fstat(stream.fileno())
    except OSError:
        return None
    return [int(status.st_size), int(status.st_mtime_ns)]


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


def gate_cache_of(prepare: Callable[..., Any]) -> tuple[Callable[..., Any], Path] | None:
    """The gate key function and the gate cache file of a row preparation that keeps one, else None.

    Read from the module the preparation is written in: ``gate_cache_key`` and the file that the
    environment variable named by ``GATE_CACHE_ENV`` points to.
    """
    scope = getattr(prepare, "__globals__", None)
    if not isinstance(scope, Mapping):
        return None
    key_function, variable = scope.get("gate_cache_key"), scope.get("GATE_CACHE_ENV")
    if not callable(key_function) or not isinstance(variable, str) or not variable:
        return None
    target = os.environ.get(variable)
    if not target:
        return None
    return key_function, Path(target)


def _library_versions() -> dict[str, str]:
    import datasets
    import pyarrow

    return {"datasets": str(datasets.__version__), "pyarrow": str(pyarrow.__version__)}


def compact_rows_key(
    *,
    gate_key: str,
    gate_file: Any,
    settings: Any,
    selection: Mapping[str, Any],
    code: Any,
) -> str:
    """The key of the stored tables: the gate's key and cache file, the rows kept as objects, the code."""
    payload = {
        "contract": COMPACT_ROWS_CONTRACT,
        "gate_key": str(gate_key),
        "gate_file": gate_file,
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


def key_directory(root: str | Path, key: str) -> Path:
    """The directory of one key under the directory that holds them all."""
    name = "".join(character for character in str(key)[:KEY_DIRECTORY_CHARS] if character.isalnum() or character in "-_")
    return Path(root) / (name or "key")


def _arrow_table(dataset: Any) -> Any:
    """The ``pyarrow.Table`` under a ``datasets.Dataset``."""
    data = dataset.data
    return getattr(data, "table", data)


def _fingerprint(dataset: Any) -> str:
    """SHA-256 over evenly spaced rows of a table, all columns, read the way the trainer reads them."""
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
    files = manifest.get("files")
    expected = {f"{split}.arrow" for split in SPLITS} | {RETAINED_NAME}
    if not isinstance(files, Mapping) or set(files) != expected:
        raise _Miss("names other files than these rows are kept in")
    for name in sorted(files):
        path = directory / name
        if not path.is_file() or path.stat().st_size != int(files[name]["size"]):
            raise _Miss(f"holds a missing or resized {name}")
    # Every byte, at every start: a file that is no longer what was written must be a miss, not training rows.
    for name in sorted(files):
        if file_crc32(directory / name) != int(files[name]["crc32"]):
            raise _Miss(f"holds a {name} that is no longer what was written")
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


def _holds(directory: Path, key: str) -> bool:
    """Whether ``directory`` holds usable rows for ``key`` (checked in full, then let go)."""
    try:
        _read(directory, key)
    except Exception:
        return False
    finally:
        gc.collect()
    return True


def _remove_abandoned_temporaries(root: Path) -> None:
    """Remove what a start left when it was killed while it wrote.  Only its writer ever opens a temporary."""
    try:
        candidates = [path for path in root.iterdir() if path.name.startswith(".tmp-")]
    except OSError:
        return
    now = time.time()
    for path in candidates:
        try:
            if now - path.stat().st_mtime > ABANDONED_AFTER_SECONDS:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue


def load_compact_rows(root: str | Path, key: str) -> CompactRows | None:
    """The stored rows for ``key`` under ``root``, or None when they are not there (never an error)."""
    started = time.perf_counter()
    directory = key_directory(root, key)
    try:
        _remove_abandoned_temporaries(Path(root))
        if not (directory / MANIFEST_NAME).is_file():
            return None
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


def _publish(temporary: Path, directory: Path, key: str) -> bool:
    """Move the finished directory to its place; False when usable rows for the key are there already.

    Nothing in place is replaced or removed.  A directory found there that is not usable for the key
    is moved aside under a name of its own and left: a rename takes no file from a start that has it
    open, a removal would.
    """
    for _ in range(3):
        try:
            os.rename(temporary, directory)
            return True
        except OSError:
            if not os.path.lexists(directory):
                raise
        if _holds(directory, key):
            shutil.rmtree(temporary, ignore_errors=True)
            return False
        aside = directory.with_name(
            f".unusable-{directory.name}-{socket.gethostname()}-{os.getpid()}-{time.time_ns()}"
        )
        os.rename(directory, aside)
        if _holds(aside, key):
            # Another start filled the place between the check and the rename: its rows go back.
            try:
                os.rename(aside, directory)
            except OSError:
                pass  # taken again meanwhile; a start that has these mapped keeps them where they are
            continue
        _say(f"{directory} held rows that cannot be used; they are left in {aside}")
    raise _Miss("its place stays taken")


def store_compact_rows(root: str | Path, key: str, rows: CompactRows) -> bool:
    """Keep ``rows`` for later starts; True when rows for ``key`` are in place under ``root``.

    They are the ones built here, read back equal to what was built, unless another start put its
    rows for the same key there first: those stay, since a start may already have them mapped.
    """
    if rows.train_dataset is None or rows.eval_dataset is None:
        return False
    root = Path(root)
    directory = key_directory(root, key)
    temporary = root / f".tmp-{directory.name}-{socket.gethostname()}-{os.getpid()}"
    started = time.perf_counter()
    try:
        root.mkdir(parents=True, exist_ok=True)
        _remove_abandoned_temporaries(root)
        if (directory / MANIFEST_NAME).is_file() and _holds(directory, key):
            _say(f"{directory} already holds these rows; they are left as they are")
            return True
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir()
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
            manifest["files"][path.name] = {"size": path.stat().st_size, "crc32": file_crc32(path)}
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
        manifest["files"][RETAINED_NAME] = {
            "size": retained_path.stat().st_size,
            "crc32": file_crc32(retained_path),
        }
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
        ours = _publish(temporary, directory, key)
    except Exception as exc:
        _say(f"not kept in {directory} ({type(exc).__name__}: {exc}); this start trains on the rows it built")
        gc.collect()
        shutil.rmtree(temporary, ignore_errors=True)
        return False
    if ours:
        _say(
            f"{len(rows.train_dataset)} + {len(rows.eval_dataset)} rows kept in {directory} "
            f"in {time.perf_counter() - started:.1f} s; later starts memory-map them"
        )
    else:
        _say(f"{directory} was filled by another start meanwhile; its rows are left as they are")
    return True
