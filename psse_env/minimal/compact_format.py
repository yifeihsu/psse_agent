"""A shorter way of writing the prompt's tables, as a rewrite of the classic text.

``psse_env.minimal.observation`` renders what the model reads.  The tokenizer
spends one token on every digit, decimal point and comma, and the tables are
most of a prompt, so the same evidence in fewer characters is a cheaper
training row and a cheaper step of every episode.  This module rewrites the
classic user turn and system prompt into such a form, and back.  It reads
rendered text only: no observation, no audit, no truth.

Three changes, each on top of the one before:

``joined_v1``
    The meters table goes.  Every meter is written beside the residual it
    belongs to, as ``index:reading`` in a column of the bus or of the line
    table (``Vm``, ``Pinj``, ``Qinj``; ``Pf``, ``Qf``, ``Pt``, ``Qt``).  The
    classic meters table repeats the residual columns of those two tables and
    names the channel and the object again on every row.
``joined_scaled_v1``
    The numbers of the bus, line and breaker tables become whole numbers of a
    fixed unit per column (``10594`` for ``1.0594`` where the unit is 1e-4):
    the same digits without the decimal point and the leading zero.  A cell
    that does not fit its column's unit keeps its classic text; that text
    always holds a decimal point or an exponent, so it cannot be taken for a
    scaled number.
``compact_v1``
    The phasor and the spectra tables become whole numbers of a unit per
    column as well.  This is the one change that drops digits: the classic
    text carries six significant digits of quantities read with a noise of
    about 1e-4 per unit.  The power columns ``p2`` and ``p0`` are products of
    two such quantities and get a unit of 1e-9; the phase and
    positive-sequence magnitudes 1e-5; the others 1e-7.  ``fit`` is a
    statistic, not a reading, and stays as it is.

The first two are exact: ``restore_user(compress_user(text, f), f) == text``
byte for byte, and ``compress_user`` checks exactly that on every call before
it returns.  The third comes back rounded to its unit.

The system prompt goes through the same stages (``compress_system``): the
legend of each table names its units, and nothing else is touched.

Text this module does not recognise is refused (``CompactFormatError``),
never passed through half converted.
"""
from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence

CLASSIC = "classic"
JOINED_V1 = "joined_v1"
JOINED_SCALED_V1 = "joined_scaled_v1"
COMPACT_V1 = "compact_v1"
#: The prompt formats, in the order of their stages.
FORMATS = (CLASSIC, JOINED_V1, JOINED_SCALED_V1, COMPACT_V1)
_STAGE = {name: stage for stage, name in enumerate(FORMATS)}

BUS_HEADER = "bus,type,v,angle,vm,p,q"
LINE_HEADER = "line,from,to,r,x,lr,lx,pf,qf,pt,qt,note"
METER_HEADER = "index,channel,at,value,residual"
BREAKER_HEADER = "cb,status,score,theta,vm,flip_effect,line,bus,flip_chi_square,flip_progress"
PHASOR_BUS_HEADER = "bus,va,vb,vc,v0,v1,v2,p2,p0"
PHASOR_LINE_HEADER = "line,from,to,sa,sb,sc,s0,s2,f0,f1,f2,t0,t1,t2,note"
_SPECTRA_HEADER = re.compile(r"bus(,h\d+)*,total,fit\Z")

#: The channels of a table's meters, each with the residual column it belongs to, in the order of the added columns.
BUS_CHANNELS = (("Vm", "vm"), ("Pinj", "p"), ("Qinj", "q"))
LINE_CHANNELS = (("Pf", "pf"), ("Qf", "qf"), ("Pt", "pt"), ("Qt", "qt"))
_JOINED_SUFFIX = "[id:value]"
JOINED_BUS_HEADER = BUS_HEADER + "".join(f",{channel}{_JOINED_SUFFIX}" for channel, _ in BUS_CHANNELS)
JOINED_LINE_HEADER = LINE_HEADER + "".join(f",{channel}{_JOINED_SUFFIX}" for channel, _ in LINE_CHANNELS)

#: Decimal places a column's unit stands for: a cell is written as that many places' worth of whole units.
BUS_PLACES = {"v": 4, "angle": 2, "vm": 2, "p": 2, "q": 2}
LINE_PLACES = {"r": 5, "x": 5, "lr": 2, "lx": 2, "pf": 2, "qf": 2, "pt": 2, "qt": 2}
BREAKER_PLACES = {"score": 2, "theta": 2, "vm": 2, "flip_chi_square": 1, "flip_progress": 3}
READING_PLACES = 4
PHASOR_BUS_PLACES = {"va": 5, "vb": 5, "vc": 5, "v1": 5, "v0": 7, "v2": 7, "p2": 9, "p0": 9}
PHASOR_LINE_PLACES = {"sa": 7, "sb": 7, "sc": 7, "s0": 7, "s2": 7, "f0": 7, "f2": 7, "t0": 7, "t2": 7, "f1": 5, "t1": 5}
SPECTRA_PLACES = 7
#: Columns of the phasor and spectra tables that are not magnitudes and are left alone.
_AUXILIARY_KEPT = frozenset({"bus", "line", "from", "to", "note", "fit"})

_WHOLE = re.compile(r"-?\d+\Z")
_LABELS = frozenset({"buses", "lines", "breakers"})
_NOT_A_ROW = ("== ", "meters", "Estimate:", "Substation estimate:", "Disturbance model:", "(")
_METER_LABEL = re.compile(r"meters( \(.*\))?\Z")


class CompactFormatError(ValueError):
    """The text is not what this module converts; nothing was converted."""


class _Table:
    __slots__ = ("kind", "header", "rows")

    def __init__(self, kind: str, header: list[str], rows: list[list[str]]) -> None:
        self.kind, self.header, self.rows = kind, header, rows

    def column(self, name: str) -> int:
        try:
            return self.header.index(name)
        except ValueError:
            raise CompactFormatError(f"the {self.kind} table has no column {name!r}") from None


def _stage(prompt_format: str) -> int:
    try:
        return _STAGE[prompt_format]
    except KeyError:
        raise CompactFormatError(f"unknown prompt format {prompt_format!r}; one of {', '.join(FORMATS)}") from None


# ------------------------------------------------------------------ the text as lines and tables


def _kind(line: str, section: str | None, joined: bool) -> str | None:
    """Which table ``line`` is the header of, in the section it stands in; ``None`` for any other line."""
    if section == "version":
        if line in (BUS_HEADER, JOINED_BUS_HEADER, LINE_HEADER, JOINED_LINE_HEADER, METER_HEADER):
            expected = (JOINED_BUS_HEADER, JOINED_LINE_HEADER) if joined else (BUS_HEADER, LINE_HEADER, METER_HEADER)
            if line not in expected:
                raise CompactFormatError(
                    "the text is " + ("in the classic layout, not in a joined one" if joined else "already in a joined layout"))
            return "bus" if line.startswith("bus,") else "line" if line.startswith("line,") else "meter"
        if line == BREAKER_HEADER:
            return "breaker"
    elif section == "phasors":
        if line == PHASOR_BUS_HEADER:
            return "phasor_bus"
        if line == PHASOR_LINE_HEADER:
            return "phasor_line"
    elif section == "spectra" and _SPECTRA_HEADER.match(line):
        return "spectra"
    return None


def _is_row(line: str) -> bool:
    return bool(line) and line not in _LABELS and not line.startswith(_NOT_A_ROW)


def _parse(text: str, joined: bool) -> list[Any]:
    """The text as its lines, each table taken out as one item, in order."""
    lines = text.split("\n")
    items: list[Any] = []
    section: str | None = None
    position = 0
    while position < len(lines):
        line = lines[position]
        position += 1
        if line.startswith("== "):
            section = ("version" if line.startswith("== Version ") else "phasors" if line.startswith("== Phasors ")
                       else "spectra" if line.startswith("== Spectra ") else None)
            items.append(line)
            continue
        kind = _kind(line, section, joined)
        if kind is None:
            items.append(line)
            continue
        header = line.split(",")
        rows: list[list[str]] = []
        while position < len(lines) and _is_row(lines[position]):
            cells = lines[position].split(",")
            if len(cells) != len(header):
                raise CompactFormatError(f"a row of the {kind} table has {len(cells)} cells, its header {len(header)}")
            rows.append(cells)
            position += 1
        items.append(_Table(kind, header, rows))
    return items


def _render(items: Sequence[Any]) -> str:
    lines: list[str] = []
    for item in items:
        if isinstance(item, _Table):
            lines.append(",".join(item.header))
            lines.extend(",".join(row) for row in item.rows)
        else:
            lines.append(item)
    return "\n".join(lines)


def _version_blocks(items: Sequence[Any]) -> list[tuple[int, int]]:
    """The item ranges of the version blocks: from a ``== Version`` heading to the next heading or the end."""
    starts = [index for index, item in enumerate(items) if isinstance(item, str) and item.startswith("== ")]
    blocks = []
    for number, start in enumerate(starts):
        if items[start].startswith("== Version "):
            blocks.append((start, starts[number + 1] if number + 1 < len(starts) else len(items)))
    return blocks


def _block_tables(items: Sequence[Any], start: int, end: int) -> dict[str, int]:
    found: dict[str, int] = {}
    for index in range(start, end):
        item = items[index]
        if isinstance(item, _Table):
            if item.kind in found:
                raise CompactFormatError(f"a version shows two {item.kind} tables")
            found[item.kind] = index
    return found


# ------------------------------------------------------------------ stage 1: the meters beside their residuals


def _rows_by_id(table: _Table) -> dict[str, list[str]]:
    rows = {row[0]: row for row in table.rows}
    if len(rows) != len(table.rows):
        raise CompactFormatError(f"the {table.kind} table names an object twice")
    return rows


def _finite(text: str, what: str) -> None:
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise CompactFormatError(f"{what} {text!r} is not a number") from None
    if not value.is_finite():
        raise CompactFormatError(f"{what} {text!r} is not finite")


def _join(items: list[Any]) -> None:
    for start, end in _version_blocks(items):
        tables = _block_tables(items, start, end)
        present = [kind for kind in ("bus", "line", "meter") if kind in tables]
        if not present:
            continue
        if len(present) != 3:
            raise CompactFormatError("a version shows only part of its estimate tables: " + ", ".join(present))
        bus, line, meter = items[tables["bus"]], items[tables["line"]], items[tables["meter"]]
        label = items[tables["meter"] - 1]
        if not (isinstance(label, str) and _METER_LABEL.match(label)):
            raise CompactFormatError("the meters table does not follow its 'meters' line")
        places: dict[str, tuple[_Table, dict[str, list[str]], int, int]] = {}
        for table, channels in ((bus, BUS_CHANNELS), (line, LINE_CHANNELS)):
            by_id = _rows_by_id(table)
            for offset, (channel, residual) in enumerate(channels):
                places[channel] = (table, by_id, offset, table.column(residual))
        joined: dict[tuple[str, str, int], str] = {}
        previous = -1
        for index, channel, at, value, residual in meter.rows:
            if not index.isdecimal() or int(index) <= previous:
                raise CompactFormatError(f"meter index {index!r} is not a number above the one before it")
            previous = int(index)
            if channel not in places:
                raise CompactFormatError(f"meter {index}: unknown channel {channel!r}")
            table, by_id, offset, residual_column = places[channel]
            row = by_id.get(at)
            if row is None:
                raise CompactFormatError(f"meter {index}: the {table.kind} table has no {at!r}")
            if row[residual_column] != residual:
                raise CompactFormatError(f"meter {index}: its residual {residual!r} is not the {table.kind} table's {row[residual_column]!r}")
            if (table.kind, at, offset) in joined:
                raise CompactFormatError(f"meter {index}: a second {channel} meter at {at}")
            _finite(value, f"meter {index}: reading")
            joined[(table.kind, at, offset)] = f"{index}:{value}"
        for table, channels in ((bus, BUS_CHANNELS), (line, LINE_CHANNELS)):
            table.header = table.header + [f"{channel}{_JOINED_SUFFIX}" for channel, _ in channels]
            table.rows = [row + [joined.get((table.kind, row[0], offset), "") for offset in range(len(channels))] for row in table.rows]
        items[tables["meter"]] = None
    items[:] = [item for item in items if item is not None]


def _unjoin(items: list[Any]) -> None:
    insertions: list[tuple[int, _Table]] = []
    for start, end in _version_blocks(items):
        tables = _block_tables(items, start, end)
        present = [kind for kind in ("bus", "line") if kind in tables]
        if not present:
            continue
        if len(present) != 2:
            raise CompactFormatError("a version shows only part of its estimate tables: " + ", ".join(present))
        meters: list[tuple[int, list[str]]] = []
        for kind, channels in (("bus", BUS_CHANNELS), ("line", LINE_CHANNELS)):
            table = items[tables[kind]]
            base = len(table.header) - len(channels)
            for offset, (channel, residual) in enumerate(channels):
                residual_column = table.column(residual)
                for row in table.rows:
                    cell = row[base + offset]
                    if not cell:
                        continue
                    index, colon, value = cell.partition(":")
                    if not colon or not index.isdecimal():
                        raise CompactFormatError(f"{cell!r} is not index:reading")
                    meters.append((int(index), [index, channel, row[0], value, row[residual_column]]))
            table.header = table.header[:base]
            table.rows = [row[:base] for row in table.rows]
        meters.sort(key=lambda item: item[0])
        if len({index for index, _ in meters}) != len(meters):
            raise CompactFormatError("a meter index appears twice")
        label = next((index for index in range(tables["line"] + 1, end)
                      if isinstance(items[index], str) and _METER_LABEL.match(items[index])), None)
        if label is None:
            raise CompactFormatError("a version's 'meters' line is missing")
        insertions.append((label + 1, _Table("meter", METER_HEADER.split(","), [row for _, row in meters])))
    for position, table in reversed(insertions):
        items.insert(position, table)


# ------------------------------------------------------------------ stage 2: whole numbers of a unit per column


def _to_units(cell: str, places: int) -> str:
    """``cell`` as whole units of ``10**-places``, or unchanged where that would not read back as the same text."""
    if not cell:
        return cell
    try:
        value = Decimal(cell)
    except InvalidOperation:
        raise CompactFormatError(f"{cell!r} is not a number") from None
    if value.is_finite():
        moved = value.scaleb(places)
        if moved == moved.to_integral_value():
            text = ("-" if value.is_signed() else "") + str(abs(int(moved)))
            if _from_units(text, places) == cell:
                return text
    if _WHOLE.match(cell):  # cannot happen for a number: a whole number always reads back
        raise CompactFormatError(f"{cell!r} could be taken for a scaled number")
    return cell


def _from_units(cell: str, places: int) -> str:
    if not cell or not _WHOLE.match(cell):
        return cell  # empty, or a cell kept in its classic text
    negative = cell.startswith("-")
    text = format(Decimal(int(cell.lstrip("-"))).scaleb(-places), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return ("-" if negative else "") + text


def _each_scaled_cell(items: Sequence[Any], convert: Any) -> None:
    for item in items:
        if not isinstance(item, _Table) or item.kind not in ("bus", "line", "breaker"):
            continue
        by_name = BUS_PLACES if item.kind == "bus" else LINE_PLACES if item.kind == "line" else BREAKER_PLACES
        for column, name in enumerate(item.header):
            if name in by_name:
                places = by_name[name]
                for row in item.rows:
                    row[column] = convert(row[column], places)
            elif name.endswith(_JOINED_SUFFIX):
                for row in item.rows:
                    if row[column]:
                        index, colon, value = row[column].partition(":")
                        if not colon:
                            raise CompactFormatError(f"{row[column]!r} is not index:reading")
                        row[column] = f"{index}:{convert(value, READING_PLACES)}"


# ------------------------------------------------------------------ stage 3: the phasors and spectra in units (rounded)


def _round_to_units(cell: str, places: int) -> str:
    if not cell:
        return cell
    try:
        value = Decimal(cell)
    except InvalidOperation:
        raise CompactFormatError(f"{cell!r} is not a number") from None
    if not value.is_finite():
        raise CompactFormatError(f"{cell!r} is not finite")
    return str(int(value.scaleb(places).to_integral_value(rounding=ROUND_HALF_EVEN)))


def _plain_from_units(cell: str, places: int) -> str:
    if not cell:
        return cell
    if not _WHOLE.match(cell):
        raise CompactFormatError(f"{cell!r} is not a whole number of its unit")
    return _from_units(cell, places)


def _each_auxiliary_cell(items: Sequence[Any], convert: Any) -> None:
    for item in items:
        if not isinstance(item, _Table) or item.kind not in ("phasor_bus", "phasor_line", "spectra"):
            continue
        for column, name in enumerate(item.header):
            if name in _AUXILIARY_KEPT:
                continue
            if item.kind == "spectra":
                places = SPECTRA_PLACES
            else:
                by_name = PHASOR_BUS_PLACES if item.kind == "phasor_bus" else PHASOR_LINE_PLACES
                if name not in by_name:
                    raise CompactFormatError(f"the {item.kind} table has an unknown column {name!r}")
                places = by_name[name]
            for row in item.rows:
                row[column] = convert(row[column], places)


# ------------------------------------------------------------------ the user turn


def compress_user(text: str, prompt_format: str = COMPACT_V1) -> str:
    """The classic user turn in ``prompt_format``.  The exact part is read back and compared before returning."""
    stage = _stage(prompt_format)
    if stage == 0:
        return text
    items = _parse(text, joined=False)
    _join(items)
    if stage >= 2:
        _each_scaled_cell(items, _to_units)
    exact = _render(items)
    if restore_user(exact, FORMATS[min(stage, 2)]) != text:
        raise CompactFormatError("the converted text does not read back as the classic text")
    if stage >= 3:
        _each_auxiliary_cell(items, _round_to_units)
        return _render(items)
    return exact


def restore_user(text: str, prompt_format: str = COMPACT_V1) -> str:
    """The classic user turn of a text in ``prompt_format``.

    Exact for ``joined_v1`` and ``joined_scaled_v1``.  From ``compact_v1`` the phasor and spectra magnitudes come back
    as plain decimals rounded to their unit; everything else is exact.
    """
    stage = _stage(prompt_format)
    if stage == 0:
        return text
    items = _parse(text, joined=True)
    if stage >= 3:
        _each_auxiliary_cell(items, _plain_from_units)
    if stage >= 2:
        _each_scaled_cell(items, _from_units)
    _unjoin(items)
    return _render(items)


# ------------------------------------------------------------------ the system prompt

#: (stage, required, classic wording, wording from that stage on).  A rule that is not required belongs to a part of
#: the prompt that is not always there (the breakers' legend, the legend of ``minimal_env_v2``).
_LEGEND_RULES: tuple[tuple[int, bool, str, str], ...] = (
    (1, True,
     "- meters: index identifies a measurement; channel is Vm, Pinj or Qinj (at a bus) or Pf, Qf, Pt or Qt (at a "
     "line, from end or to end); value is the reading (per unit); residual is its normalized residual.\n",
     "- Vm, Pinj and Qinj (buses) and Pf, Qf, Pt and Qt (lines) are the measurements behind the normalized residuals "
     "vm, p, q and pf, qf, pt, qt, each written index:reading. The index identifies the measurement; the reading is "
     "per unit.\n"),
    (1, False, "and the meters table shows the reduced value.", "and the readings shown are the reduced values."),
    (2, True,
     "- buses: v and angle are the estimated voltage magnitude (per unit) and angle (degrees); vm, p, q are the "
     "normalized residuals of the bus's",
     "- buses: v and angle are the estimated voltage magnitude (in 1e-4 per unit) and angle (in 0.01 degree); vm, p, q "
     "are the normalized residuals (in 0.01) of the bus's"),
    (2, True,
     "- lines: r and x are the model's series resistance and reactance (per unit); lr and lx are their normalized "
     "Lagrange multipliers; pf, qf, pt, qt are the normalized residuals of the active",
     "- lines: r and x are the model's series resistance and reactance (in 1e-5 per unit); lr and lx are their "
     "normalized Lagrange multipliers (in 0.01); pf, qf, pt, qt are the normalized residuals (in 0.01) of the active"),
    (2, True,
     "The index identifies the measurement; the reading is per unit.\n",
     "The index identifies the measurement; the reading is in 1e-4 per unit.\n"),
    (2, True,
     "- An empty cell means the quantity does not exist there.\n",
     "- An empty cell means the quantity does not exist there.\n"
     "- The numbers of these tables are whole numbers of the unit named: 10594 in 1e-4 per unit is 1.0594 per unit. "
     "A number written with a decimal point or an exponent is in the plain unit.\n"),
    (2, False,
     "theta and vm are the normalized multipliers of the breaker's two constraints in the substation estimate, and "
     "score is the larger magnitude;",
     "theta and vm are the normalized multipliers (in 0.01) of the breaker's two constraints in the substation "
     "estimate, and score is the larger magnitude;"),
    (2, False,
     "flip_chi_square is the substation estimate's chi-square with that one status changed, for the breakers that "
     "were re-estimated, and flip_progress is the relative reduction.",
     "flip_chi_square is the substation estimate's chi-square (in 0.1) with that one status changed, for the breakers "
     "that were re-estimated, and flip_progress is the relative reduction (in 0.001)."),
    (3, False,
     "at the from end and at the to end. All per unit.\n",
     "at the from end and at the to end. All whole numbers: va, vb, vc, v1, f1 and t1 in 1e-5 per unit, p2 and p0 in "
     "1e-9 per unit, the others in 1e-7 per unit.\n"),
    (3, False,
     "h5 and the like are the harmonic voltage magnitudes at each order (per unit) and total is their root sum of "
     "squares;",
     "h5 and the like are the harmonic voltage magnitudes at each order and total is their root sum of squares, both "
     "whole numbers of 1e-7 per unit;"),
)


def _rewrite_system(text: str, prompt_format: str, restore: bool) -> str:
    stage = _stage(prompt_format)
    rules = [rule for rule in _LEGEND_RULES if rule[0] <= stage]
    for _, required, classic, compact in (reversed(rules) if restore else rules):
        source, target = (compact, classic) if restore else (classic, compact)
        count = text.count(source)
        if count > 1 or (required and count != 1):
            raise CompactFormatError(
                f"the system prompt holds {count} times the wording this module rewrites: {source[:60]!r}")
        if not restore and compact != classic and compact in text and classic not in compact:
            raise CompactFormatError("the system prompt is already rewritten")
        text = text.replace(source, target)
    return text


def compress_system(text: str, prompt_format: str = COMPACT_V1) -> str:
    """The classic system prompt with the legends of ``prompt_format``."""
    return _rewrite_system(text, prompt_format, restore=False)


def restore_system(text: str, prompt_format: str = COMPACT_V1) -> str:
    """The classic system prompt of one in ``prompt_format``, byte for byte."""
    return _rewrite_system(text, prompt_format, restore=True)


def compress_messages(messages: Sequence[Mapping[str, Any]], prompt_format: str = COMPACT_V1) -> list[dict[str, Any]]:
    """The turns of a prompt or of a training row in ``prompt_format``: the system and the user turn are rewritten."""
    if _stage(prompt_format) == 0:
        return [dict(message) for message in messages]
    out = []
    for message in messages:
        copied = dict(message)
        if copied.get("role") == "system":
            copied["content"] = compress_system(str(copied["content"]), prompt_format)
        elif copied.get("role") == "user":
            copied["content"] = compress_user(str(copied["content"]), prompt_format)
        out.append(copied)
    return out


# ------------------------------------------------------------------ which format an adapter reads

#: Written into a training folder: the format of the rows its adapter was trained on.
PROMPT_FORMAT_FILE = "prompt_format.json"


def write_prompt_format(folder: str | Path, prompt_format: str) -> Path:
    """Record in ``folder`` (a training folder) the format its adapter is trained on."""
    _stage(prompt_format)
    path = Path(folder) / PROMPT_FORMAT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"prompt_format": prompt_format}) + "\n", encoding="utf-8", newline="\n")
    return path


def recorded_prompt_format(adapter_path: str | Path) -> str | None:
    """The format recorded beside an adapter (in its folder or the one above), or ``None`` where none is.

    A training folder carries ``prompt_format.json``; its ``lora`` and its ``checkpoint-*`` folders are found through
    it.  No file means the classic format, as every adapter before this module has.
    """
    folder = Path(adapter_path)
    for candidate in (folder / PROMPT_FORMAT_FILE, folder.parent / PROMPT_FORMAT_FILE):
        if candidate.is_file():
            recorded = json.loads(candidate.read_text(encoding="utf-8")).get("prompt_format")
            if not isinstance(recorded, str) or recorded not in _STAGE:
                raise CompactFormatError(f"{candidate} names no known prompt format: {recorded!r}")
            return recorded
    return None


def resolve_prompt_format(adapter_path: str | Path, prompt_format: str | None) -> str:
    """The format an adapter is to be prompted in: the one asked for, which must be the one recorded beside it.

    A model prompted in a format it was not trained on is another experiment, so a mismatch is refused.  With
    nothing asked for, the recorded format is used (the classic one where none is recorded).
    """
    recorded = recorded_prompt_format(adapter_path) or CLASSIC
    chosen = prompt_format or recorded
    _stage(chosen)
    if chosen != recorded:
        raise CompactFormatError(f"the adapter at {adapter_path} was trained on {recorded!r} prompts, not on {chosen!r}")
    return chosen


__all__ = [
    "CLASSIC", "COMPACT_V1", "FORMATS", "JOINED_SCALED_V1", "JOINED_V1", "PROMPT_FORMAT_FILE", "CompactFormatError",
    "compress_messages", "compress_system", "compress_user", "recorded_prompt_format", "resolve_prompt_format",
    "restore_system", "restore_user", "write_prompt_format",
]
