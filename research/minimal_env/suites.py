"""The suites the minimal environment's tools read: one JSON file, or a folder with one file per class.

The suites of ``minimal_env_v1`` are one JSON file each: a list of cases, or an object that holds the list under
``scenarios`` or ``roots``.  The suites of ``research.fault_families_20261204.build_suite_v2`` are folders: a
``manifest.json`` and ``suite/<class>.json``, each a list of that class's cases.  ``load_suite`` reads either and
returns the cases in the suite's own order: a file's order, or a folder's classes in the order of its manifest's
plan with each class's cases in the order of its file.

A folder may also be moved without its manifest (``suite/`` alone, or the class files themselves): the classes
are then read in the order of their names.

``truth_reference`` is the reference file an evaluation of such a folder is split by: whether the true diagnosis
repairs each case, as the suite's builder recorded it (``audit.compound.truth_pass``).  It is read from the audit
part of the cases and is for scoring only; nothing here is read by the environment or by a policy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

SUITE_FOLDER = "suite"
MANIFEST = "manifest.json"


def is_suite_folder(path: str | Path) -> bool:
    """Whether ``path`` is a folder ``load_suite`` reads: one with class files, directly or under ``suite/``."""
    path = Path(path)
    return path.is_dir() and bool(_class_files(path))


def _class_folder(path: Path) -> Path:
    return path / SUITE_FOLDER if (path / SUITE_FOLDER).is_dir() else path


def _class_files(path: Path) -> dict[str, Path]:
    return {item.stem: item for item in sorted(_class_folder(path).glob("*.json")) if item.name != MANIFEST}


def suite_files(path: str | Path) -> list[tuple[str, Path]]:
    """The class files of a suite folder with their class names, in the order the cases are read."""
    path = Path(path)
    files = _class_files(path)
    if not files:
        raise ValueError(f"{path} holds no class file (looked for *.json there and under {SUITE_FOLDER}/)")
    manifest = path / MANIFEST
    order: list[str] = []
    if manifest.is_file():
        plan = json.loads(manifest.read_text(encoding="utf-8")).get("plan")
        if isinstance(plan, Mapping):
            order = [str(name) for name in plan]
            absent = [name for name in order if name not in files]
            if absent:
                raise ValueError(f"{path}: the manifest plans classes without a file: {', '.join(absent)}")
    order += [name for name in files if name not in order]
    return [(name, files[name]) for name in order]


def load_suite(path: str | Path, classes: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """The cases of a suite file or folder (module docstring); ``classes`` keeps a folder's named classes only."""
    path = Path(path)
    if path.is_dir():
        wanted = None if classes is None else {str(name) for name in classes}
        roots: list[dict[str, Any]] = []
        for name, source in suite_files(path):
            if wanted is not None and name not in wanted:
                continue
            payload = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"{source} is not a list of cases")
            roots.extend(dict(item) for item in payload)
        return roots
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("scenarios") or payload.get("roots") or []
    roots = [dict(item) for item in payload]
    if classes is not None:
        wanted = {str(name) for name in classes}
        roots = [root for root in roots if class_of(root) in wanted]
    return roots


def case_id(root: Mapping[str, Any]) -> str:
    return str((root.get("execution") or {}).get("scenario_id") or "")


def class_of(root: Mapping[str, Any]) -> str:
    """A case's class label: the compound class, or the family where a case has none."""
    return str(((root.get("audit") or {}).get("compound") or {}).get("class")
               or (root.get("grouping") or {}).get("scenario_family") or "")


def truth_reference(roots: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """``{case: {"expert": None, "truth": bool}}`` from the truth pass each case's builder recorded.

    The form ``research.minimal_env.evaluate --reference`` reads.  ``expert`` is ``None`` because no rule expert
    has been run on these cases; an evaluation then puts every case the true diagnosis repairs in one group.
    A case that carries no recorded truth pass is refused: the reference would be a guess.
    """
    reference: dict[str, dict[str, Any]] = {}
    for root in roots:
        case = case_id(root)
        record = ((root.get("audit") or {}).get("compound") or {}).get("truth_pass")
        if not isinstance(record, Mapping) or "solved" not in record:
            raise ValueError(f"case {case!r} carries no recorded truth pass (audit.compound.truth_pass)")
        if case in reference:
            raise ValueError(f"case {case!r} appears twice")
        reference[case] = {"expert": None, "truth": bool(record["solved"])}
    return reference


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m research.minimal_env.suites reference SUITE OUTPUT``: write a suite's truth reference."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    reference = commands.add_parser("reference", help="write the truth reference of a suite")
    reference.add_argument("suite", type=Path)
    reference.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    roots = load_suite(args.suite)
    found = truth_reference(roots)
    by_class: dict[str, list[int]] = {}
    for root in roots:
        cell = by_class.setdefault(class_of(root), [0, 0])
        cell[0] += 1
        cell[1] += int(found[case_id(root)]["truth"])
    lines = ["{"] + [f" {json.dumps(case)}: {json.dumps(entry, sort_keys=True)}{',' if number + 1 < len(found) else ''}"
                     for number, (case, entry) in enumerate(sorted(found.items()))] + ["}"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(json.dumps({"cases": len(found), "truth": sum(entry["truth"] for entry in found.values()),
                      "by_class": {name: {"cases": cell[0], "truth": cell[1]} for name, cell in sorted(by_class.items())}},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
