#!/usr/bin/env python3
"""The rows of the prompt-format experiment: one selection of SFT-v2.1 rows, written in two prompt formats.

    python -m research.minimal_env.format_rows --train TRAIN.jsonl --validation VALIDATION.jsonl \\
        --output-dir OUT [--prompt-format compact_v1] [--workers N]

It reads the SFT-v2.1 training and validation rows (``research.minimal_env.build_sft_v2_1``) and writes

    OUT/classic/train.jsonl        the selected rows, byte for byte as they are
    OUT/classic/validation.jsonl   every validation row, as it is
    OUT/<format>/train.jsonl       the same rows in the same order, their system and user turns rewritten by
    OUT/<format>/validation.jsonl  ``psse_env.minimal.compact_format`` (the tool list and the target call unchanged)
    OUT/kept_examples.txt          the example ids of the selection, in order
    OUT/manifest.json              what was selected and why, and the checksums of the files

so that two passes that differ in the prompt format alone can be trained on the same samples in the same order.

**The selection** has three parts.

1. *The protected rows.*  Of every demonstration the rows a shorter pass must keep: the whole of the ``success``,
   ``negative_view`` and ``breakers_last`` demonstrations; every ``correct_topology`` and every call of a disturbance
   tool wherever it stands; and of a ``recovery`` its first two decisions (the undo and the one after), of a
   ``refusal`` its first.  The rule reads the demonstration, the position and the tool, never the class or an outcome.
   (It is the selection the SFT-v2.2 row sets B and D were built with on 2026-12-26.)
2. *The decisions that rule leaves without a row.*  A decision is a case, the state of its current version, the call
   taken on it, and which evidence stands on the screen (the phasors, the spectra, the current version's substation
   estimate).  Where no protected row teaches a decision, its first row in the file comes back: on the v2.1 rows
   these are 584 decisions, all taken with a phasor or a spectra table in view.
3. *The copies.*  SFT-v2.1 writes every row of its eleven compound classes twice (``--repeat-class v1_compound=2``).
   A kept row keeps its copy, so the share of those classes stays what v2.1 trained on.

Nothing here reads the truth: the labels used are the demonstration, the step and the tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from psse_env.minimal import actions, compact_format  # noqa: E402

ROWS_CONTRACT = "sft_format_rows_v1"
COPY_SUFFIX = ":repeat1"
#: Demonstrations kept whole, and tools kept wherever they stand.
WHOLE_DEMONSTRATIONS = frozenset({"success", "negative_view", "breakers_last"})
ALWAYS_TOOLS = frozenset({*actions.DISTURBANCE_TOOLS, actions.CORRECT_TOPOLOGY})
#: How many decisions of the other demonstrations are kept from their start.
LEADING_DECISIONS = {"recovery": 2}
DEFAULT_LEADING_DECISIONS = 1


def _call(row: Mapping[str, Any]) -> Mapping[str, Any]:
    calls = row["messages"][-1].get("tool_calls") or []
    if len(calls) != 1:
        raise ValueError(f"{row.get('example_id')}: a row teaches exactly one call")
    return calls[0]["function"]


def decision_key(row: Mapping[str, Any]) -> str:
    """A decision with the evidence on the screen: the case, its current state, the call, and the views shown."""
    user = str(row["messages"][1]["content"])
    _, marker, current = user.rpartition("\n== Version ")
    heading, _, body = current.partition("\n")
    marks = heading.partition("(")[2].rpartition(")")[0].split("; ")
    if not marker or "current" not in marks:
        raise ValueError(f"{row.get('example_id')}: the current version is not the last block of the prompt")
    state = body.partition("\nSubstation estimate:")[0].rstrip()
    call = _call(row)
    target = json.dumps({"name": call["name"], "arguments": call.get("arguments") or {}}, sort_keys=True)
    shown = ("\n== Phasors (" in user, "\n== Spectra (" in user, "\nSubstation estimate:" in body)
    payload = json.dumps([str(row.get("scenario_id")), state, target, shown])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def row_facts(row: Mapping[str, Any]) -> dict[str, Any]:
    """What the selection reads of a row."""
    example = str(row["example_id"])
    copy = example.endswith(COPY_SUFFIX)
    source = example[: -len(COPY_SUFFIX)] if copy else example
    sequence, _, step = source.rpartition(":")
    labels = row.get("minimal") or {}
    if not sequence or not step.isdigit():
        raise ValueError(f"{example}: not an SFT-v2.1 example id (case:demonstration:step)")
    return {"example": example, "source": source, "copy": copy, "sequence": sequence,
            "demonstration": str(labels.get("demonstration")), "tool": str(_call(row)["name"]),
            "class": str(labels.get("class")), "decision": None if copy else decision_key(row)}


def select(facts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Which rows of the file are kept, and as what.  ``facts`` are ``row_facts`` of the rows, in the file's order."""
    protected: set[int] = set()
    seen_in_sequence: Counter = Counter()
    by_decision: dict[str, list[int]] = {}
    copy_of: dict[int, int] = {}
    copied: set[int] = set()
    previous: int | None = None
    for index, fact in enumerate(facts):
        if fact["copy"]:
            if previous is None or facts[previous]["example"] != fact["source"] or previous in copied:
                raise ValueError(f"{fact['example']}: a copy must follow the row it copies, once")
            copy_of[index] = previous
            copied.add(previous)
            continue
        previous = index
        seen_in_sequence[fact["sequence"]] += 1
        leading = LEADING_DECISIONS.get(fact["demonstration"], DEFAULT_LEADING_DECISIONS)
        if (fact["demonstration"] in WHOLE_DEMONSTRATIONS or fact["tool"] in ALWAYS_TOOLS
                or seen_in_sequence[fact["sequence"]] <= leading):
            protected.add(index)
        by_decision.setdefault(fact["decision"], []).append(index)
    restored = sorted(indices[0] for indices in by_decision.values() if not protected.intersection(indices))
    distinct = protected | set(restored)
    copies = sorted(index for index, source in copy_of.items() if source in distinct)
    return {"protected": sorted(protected), "restored": restored, "copies": copies,
            "kept": sorted(distinct | set(copies)), "decisions": len(by_decision),
            "distinct_rows": sum(1 for fact in facts if not fact["copy"])}


def _lines(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            if line.strip():
                yield line if line.endswith("\n") else line + "\n"


def compact_line(line: str, prompt_format: str) -> str:
    """One row in ``prompt_format``: its system and user turns rewritten, everything else as it is."""
    row = json.loads(line)
    row["messages"] = compact_format.compress_messages(row["messages"], prompt_format)
    row["metadata"] = {**(row.get("metadata") or {}), "prompt_format": prompt_format}
    return json.dumps(row, sort_keys=True) + "\n"


def _compact_task(task: tuple[str, str]) -> str:
    return compact_line(task[0], task[1])


class _Writer:
    """A file written under a temporary name, with its checksum, rows and characters counted on the way."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        self._stream = self._temporary.open("w", encoding="utf-8", newline="")
        self._digest = hashlib.sha256()
        self.rows = 0
        self.characters = 0
        self.prompt_characters = 0

    def write(self, line: str, prompt_characters: int) -> None:
        self._stream.write(line)
        self._digest.update(line.encode("utf-8"))
        self.rows += 1
        self.characters += len(line)
        self.prompt_characters += prompt_characters

    def close(self) -> dict[str, Any]:
        self._stream.close()
        os.replace(self._temporary, self.path)
        return {"rows": self.rows, "sha256": self._digest.hexdigest(), "characters": self.characters,
                "prompt_characters": self.prompt_characters}


def _prompt_characters(line: str) -> int:
    row = json.loads(line)
    return sum(len(str(message.get("content") or "")) for message in row["messages"][:2])


def _batches(items: Iterable[Any], size: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def write_view(source: Path, kept: Sequence[int] | None, facts: Sequence[Mapping[str, Any]] | None, out_dir: Path,
               name: str, prompt_format: str, pool: Any) -> dict[str, Any]:
    """One row file in the classic format and in ``prompt_format``.  ``kept`` of ``None`` keeps every row.

    A copy is written from its source's conversion, so the two stay the same row in every format.
    """
    wanted = None if kept is None else set(kept)
    classic = _Writer(out_dir / compact_format.CLASSIC / f"{name}.jsonl")
    other = _Writer(out_dir / prompt_format / f"{name}.jsonl")

    def is_copy(index: int) -> bool:
        return facts is not None and bool(facts[index]["copy"])

    chosen = ((index, line) for index, line in enumerate(_lines(source)) if wanted is None or index in wanted)
    latest: tuple[str, str] | None = None        # (the source row's example id, its converted line)
    for batch in _batches(chosen, 256):          # a batch at a time, so the rows waiting for a worker stay few
        tasks = [(line, prompt_format) for index, line in batch if not is_copy(index)]
        converted = iter(pool.map(_compact_task, tasks, chunksize=8) if pool is not None else map(_compact_task, tasks))
        for index, line in batch:
            classic.write(line, _prompt_characters(line))
            if is_copy(index):
                if latest is None or latest[0] != facts[index]["source"]:
                    raise ValueError(f"{facts[index]['example']}: its source row is not the row written before it")
                row = json.loads(latest[1])
                row["example_id"] = facts[index]["example"]
                packed = json.dumps(row, sort_keys=True) + "\n"
            else:
                packed = next(converted)
                if facts is not None:
                    latest = (facts[index]["example"], packed)
            other.write(packed, _prompt_characters(packed))
    return {compact_format.CLASSIC: classic.close(), prompt_format: other.close()}


def _counts(facts: Sequence[Mapping[str, Any]], indices: Iterable[int], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(facts[index][key]) for index in indices).items()))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(train: Path, validation: Path, out_dir: Path, *, prompt_format: str = compact_format.COMPACT_V1,
          workers: int = 1, progress: Any = None) -> dict[str, Any]:
    """Select, write both formats, and return the manifest (also written to ``out_dir/manifest.json``)."""
    if prompt_format == compact_format.CLASSIC or prompt_format not in compact_format.FORMATS:
        raise ValueError(f"--prompt-format must be one of {', '.join(compact_format.FORMATS[1:])}")
    started = time.perf_counter()
    facts = [row_facts(json.loads(line)) for line in _lines(train)]
    chosen = select(facts)
    if progress:
        progress(f"read {len(facts)} rows in {time.perf_counter() - started:.0f} s: {len(chosen['protected'])} protected, "
                 f"{len(chosen['restored'])} restored, {len(chosen['copies'])} copies, {len(chosen['kept'])} kept")
    pool = multiprocessing.Pool(workers) if workers > 1 else None
    try:
        files = {"train": write_view(train, chosen["kept"], facts, out_dir, "train", prompt_format, pool),
                 "validation": write_view(validation, None, None, out_dir, "validation", prompt_format, pool)}
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    kept_path = out_dir / "kept_examples.txt"
    kept_path.write_text("".join(facts[index]["example"] + "\n" for index in chosen["kept"]), encoding="utf-8", newline="\n")
    views = {"source": range(len(facts)), "protected": chosen["protected"], "restored": chosen["restored"],
             "copies": chosen["copies"], "kept": chosen["kept"]}
    manifest = {
        "contract": ROWS_CONTRACT,
        "prompt_formats": [compact_format.CLASSIC, prompt_format],
        "source": {"train": {"path": str(train), "sha256": _sha256(train), "rows": len(facts)},
                   "validation": {"path": str(validation), "sha256": _sha256(validation)}},
        "selection": {
            "rule": {"whole_demonstrations": sorted(WHOLE_DEMONSTRATIONS), "always_tools": sorted(ALWAYS_TOOLS),
                     "leading_decisions": {**LEADING_DECISIONS, "other": DEFAULT_LEADING_DECISIONS},
                     "restored": "the first row of every decision (case, current state, call, evidence shown) "
                                 "that no protected row teaches",
                     "copies": "the copy of every kept row"},
            "rows": {name: len(indices) for name, indices in views.items()},
            "distinct_rows": {"source": chosen["distinct_rows"], "kept": len(chosen["protected"]) + len(chosen["restored"])},
            "decisions": chosen["decisions"],
            "by_tool": {name: _counts(facts, indices, "tool") for name, indices in views.items()},
            "by_demonstration": {name: _counts(facts, indices, "demonstration") for name, indices in views.items()},
            "by_class": {name: _counts(facts, indices, "class") for name, indices in views.items()},
            "kept_examples_sha256": _sha256(kept_path),
        },
        "files": files,
        "seconds": round(time.perf_counter() - started, 1),
    }
    for name, both in files.items():
        if both[compact_format.CLASSIC]["rows"] != both[prompt_format]["rows"]:
            raise ValueError(f"{name}: the two formats hold different numbers of rows")
    temporary = out_dir / f".manifest.json.tmp-{os.getpid()}"
    temporary.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, out_dir / "manifest.json")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, type=Path, help="the SFT-v2.1 training rows (train.jsonl)")
    parser.add_argument("--validation", required=True, type=Path, help="the SFT-v2.1 validation rows")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prompt-format", choices=compact_format.FORMATS[1:], default=compact_format.COMPACT_V1)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    manifest = build(args.train, args.validation, args.output_dir, prompt_format=args.prompt_format,
                     workers=max(1, int(args.workers)), progress=lambda text: print(f"[format rows] {text}", flush=True))
    rows = manifest["selection"]["rows"]
    train_files = manifest["files"]["train"]
    classic, other = train_files[compact_format.CLASSIC], train_files[args.prompt_format]
    print(json.dumps({
        "rows": rows, "decisions": manifest["selection"]["decisions"],
        "prompt_characters": {compact_format.CLASSIC: classic["prompt_characters"], args.prompt_format: other["prompt_characters"],
                              "ratio": round(other["prompt_characters"] / classic["prompt_characters"], 4)},
        "seconds": manifest["seconds"]}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
