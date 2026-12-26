"""The shorter prompt formats (``psse_env.minimal.compact_format``) on text the real renderer writes.

The observation here is made by hand, so the tests need no estimator: a small network with every kind of table the
prompt can hold (two versions shown in full, one of them with its breakers, a version not shown, one that did not
converge, the phasors and the spectra).  ``psse_env.minimal.observation`` renders it; the module under test only
ever sees that text.
"""
from __future__ import annotations

import copy
import json
import random
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from psse_env.minimal import compact_format as cf
from psse_env.minimal import observation as view
from psse_env.minimal.disturbances import PHASOR_BUS_COLUMNS, PHASOR_LINE_COLUMNS
from psse_env.minimal.env import CONTRACT, CONTRACT_V2

EXACT = (cf.JOINED_V1, cf.JOINED_SCALED_V1)


def _estimate(shift: float = 0.0) -> dict:
    buses = [
        {"bus": 1, "type": "ref", "v": 1.0594, "angle": 0.0, "vm": round(-0.75 + shift, 2), "p": 1.27, "q": 1.12},
        {"bus": 2, "type": "PV", "v": 1.0404, "angle": -4.1, "vm": -0.28, "p": -0.21, "q": -0.3},
        {"bus": 3, "type": "PQ", "v": 1.0, "angle": -9.93, "vm": 7.17, "p": None, "q": None},
    ]
    lines = [
        {"line": 1, "from": 1, "to": 2, "r": 0.01938, "x": 0.05917, "lr": -0.54, "lx": -1.26,
         "pf": -1.18, "qf": 0.09, "pt": 0.76, "qt": 1.46},
        {"line": 2, "from": 2, "to": 3, "r": 0.0, "x": 0.20912, "lr": 5.04, "lx": -39.19,
         "pf": -15.6, "qf": 0.97, "pt": 15.96, "qt": round(-4.4 + shift, 2), "xfmr": True},
    ]
    meters, readings = [], iter([1.0588, 1.0402, 1.0, 1.9911, 0.1284, 0.0, 0.0089, -0.1417, 0.0,
                                 1.3079, -0.0074, -0.0721, -0.014, -1.2815, 0.0107, 0.1194, -0.0158])
    for channel, rows, key in (("Vm", buses, "vm"), ("Pinj", buses, "p"), ("Qinj", buses, "q"),
                               ("Pf", lines, "pf"), ("Qf", lines, "qf"), ("Pt", lines, "pt"), ("Qt", lines, "qt")):
        for row in rows:
            meters.append({"index": len(meters), "channel": channel, "at": row.get("bus", row.get("line")),
                           "value": next(readings), "residual": row[key], "sigma": 0.001 if channel == "Vm" else 0.01})
    meters[4]["sigma"] = 0.0141421
    return {"converged": True, "chi_square": 1736.4, "chi_square_threshold": 118.8, "chi_square_dof": 95,
            "max_residual": 28.11, "residual_threshold": 4.0, "buses": buses, "lines": lines, "meters": meters}


def _summary(estimate: dict) -> dict:
    return {key: value for key, value in estimate.items() if key not in ("buses", "lines", "meters")}


BREAKERS = [
    {"cb": "CB_1_A", "status": "closed", "score": 25.1, "theta": -25.1, "vm": 4.53, "flip_effect": "dangling_line_terminal",
     "line": 2, "bus": None, "flip_chi_square": 10847.4, "flip_progress": -0.241},
    {"cb": "CB_2_B", "status": "open", "score": 8.34, "theta": None, "vm": None, "flip_effect": "merge", "line": None,
     "bus": "2+3", "flip_chi_square": None, "flip_progress": None},
    {"cb": "CB_3_C", "status": "closed", "score": 0.0, "theta": 0.0, "vm": -0.0, "flip_effect": "equivalent", "line": None,
     "bus": None, "flip_chi_square": None, "flip_progress": None},
]
SUBSTATION = {"converged": True, "chi_square": 11895.6, "chi_square_threshold": 328.6, "chi_square_dof": 288, "max_residual": 62.83}
NO_DISTURBANCE = {"reductions": [], "hif": [], "unbalance": [], "harmonic_sources": []}
PHASORS = {
    "version": 0,
    "buses": [
        {"bus": 1, "va": 1.06009, "vb": 1.05986, "vc": 1.06, "v0": 6.02427e-05, "v1": 1.05998, "v2": 9.33965e-05,
         "p2": 4.64542e-09, "p0": -2.13426e-09},
        {"bus": 2, "va": 0.972417, "vb": 0.972475, "vc": 0.972437, "v0": 0.00918, "v1": 0.972443, "v2": 0.000577,
         "p2": -1.94782e-10, "p0": 3.09e-07},
    ],
    "lines": [
        {"line": 1, "from": 1, "to": 2, "sa": 0.0554346, "sb": 0.0553554, "sc": 0.0552703, "s0": 3.51559e-05, "s2": 6.86896e-05,
         "f0": 3.07418e-05, "f1": 1.24599, "f2": 4.98287e-05, "t0": 4.49195e-06, "t1": 1.24235, "t2": 1.88629e-05, "note": None},
        {"line": 2, "from": 2, "to": 3, "sa": 0.000139236, "sb": 6.27204e-05, "sc": 0.000212137, "s0": 3.79371e-05,
         "s2": 0.000124372, "f0": 6.44283e-05, "f1": 0.628278, "f2": 0.000107777, "t0": 5.51335e-05, "t1": 0.632569,
         "t2": 8.92414e-05, "note": "xfmr"},
    ],
}
SPECTRA = {
    "version": 0, "orders": [5, 7],
    "buses": [{"bus": 1, "h5": 0.000109942, "h7": 0.000153983, "total": 0.000335263, "fit": None},
              {"bus": 2, "h5": 3.68336e-05, "h7": 0.000157555, "total": 0.000308541, "fit": 152.28},
              {"bus": 3, "h5": 0.000125812, "h7": 7.85697e-05, "total": 0.000217404, "fit": 154.771}],
}


def observation(*, contract: str = CONTRACT_V2, breakers: bool = True, views: bool = True) -> dict:
    """A hand-made observation with every part the renderer can write."""
    first, second = _estimate(), _estimate(shift=0.5)
    versions = [
        {"version": 0, "parent": None, "in_effect": True, "estimate": first},
        {"version": 1, "parent": 0, "in_effect": False, "estimate": _summary(first)},
        {"version": 2, "parent": 0, "in_effect": False, "estimate": {"converged": False, "error": "singular gain matrix"}},
        {"version": 3, "parent": 0, "in_effect": True, "estimate": second},
    ]
    if breakers:
        versions[0]["substation"] = {**SUBSTATION, "breakers": copy.deepcopy(BREAKERS)}
        versions[1]["substation"] = dict(SUBSTATION)
        versions[3]["substation"] = dict(SUBSTATION)
    if contract == CONTRACT_V2:
        for entry in versions:
            entry["disturbance_model"] = copy.deepcopy(NO_DISTURBANCE)
        versions[1]["disturbance_model"]["hif"] = [{"line": 2, "phase": "b", "fitted": True, "position": 0.995, "resistance": 5824.07}]
    modifications = [
        {"id": number, "step": 2 * number, "tool": "correct_parameters", "arguments": {"line": 2}, "from_version": 0,
         "to_version": number, "in_effect": number == 3,
         "changes": [{"object": "line", "line": 2, "field": "x", "before": 0.25202, "after": 0.20912}]}
        for number in (1, 2, 3)
    ]
    history = [
        {"step": 1, "action": {"tool": "inspect", "arguments": {"view": "breakers"}},
         "result": {"status": "ok", "view": "breakers", "version": 0, "substation": dict(SUBSTATION)}},
        {"step": 2, "action": {"tool": "correct_parameters", "arguments": {"line": 2}},
         "result": {"status": "ok", "modification": 1, "from_version": 0, "to_version": 1}},
        {"step": 3, "action": {"tool": "undo", "arguments": {}}, "result": {"status": "ok", "from_version": 1, "to_version": 0}},
    ]
    out = {"contract": contract, "breaker_model": breakers, "budget": {"limit": 16, "used": 6, "remaining": 10},
           "current_version": 3, "versions": versions, "modifications": modifications, "history": history}
    if contract == CONTRACT_V2:
        out["views"] = {"phasors": copy.deepcopy(PHASORS), "spectra": copy.deepcopy(SPECTRA)} if views else {}
    return out


def table(text: str, header: str, occurrence: int = 0) -> list[list[str]]:
    """The rows under the ``occurrence``-th line equal to ``header``."""
    lines = text.split("\n")
    start = [index for index, line in enumerate(lines) if line == header][occurrence]
    rows = []
    for line in lines[start + 1:]:
        if line.count(",") != header.count(","):
            break
        rows.append(line.split(","))
    return rows


class Headers(unittest.TestCase):
    def test_the_headers_are_the_renderers(self) -> None:
        self.assertEqual(cf.BUS_HEADER, ",".join(view.BUS_COLUMNS))
        self.assertEqual(cf.LINE_HEADER, ",".join(view.LINE_COLUMNS))
        self.assertEqual(cf.METER_HEADER, ",".join(view.METER_COLUMNS))
        self.assertEqual(cf.BREAKER_HEADER, ",".join(view.BREAKER_COLUMNS))
        self.assertEqual(cf.PHASOR_BUS_HEADER, ",".join(PHASOR_BUS_COLUMNS))
        self.assertEqual(cf.PHASOR_LINE_HEADER, ",".join(PHASOR_LINE_COLUMNS))

    def test_every_number_column_has_a_unit(self) -> None:
        for header, places, kept in ((cf.BUS_HEADER, cf.BUS_PLACES, {"bus", "type"}),
                                     (cf.LINE_HEADER, cf.LINE_PLACES, {"line", "from", "to", "note"}),
                                     (cf.BREAKER_HEADER, cf.BREAKER_PLACES, {"cb", "status", "flip_effect", "line", "bus"}),
                                     (cf.PHASOR_BUS_HEADER, cf.PHASOR_BUS_PLACES, {"bus"}),
                                     (cf.PHASOR_LINE_HEADER, cf.PHASOR_LINE_PLACES, {"line", "from", "to", "note"})):
            self.assertEqual(set(header.split(",")), set(places) | kept, header)


class UserTurn(unittest.TestCase):
    def setUp(self) -> None:
        self.classic = view.user_text(observation())

    def test_the_exact_formats_read_back_byte_for_byte(self) -> None:
        for contract, breakers, views in ((CONTRACT_V2, True, True), (CONTRACT_V2, False, False), (CONTRACT, True, False),
                                          (CONTRACT, False, False)):
            classic = view.user_text(observation(contract=contract, breakers=breakers, views=views))
            for name in EXACT:
                packed = cf.compress_user(classic, name)
                self.assertNotEqual(packed, classic, name)
                self.assertLess(len(packed), len(classic), name)
                self.assertEqual(cf.restore_user(packed, name), classic, (contract, breakers, name))

    def test_classic_is_left_alone(self) -> None:
        self.assertIs(cf.compress_user(self.classic, cf.CLASSIC), self.classic)
        self.assertIs(cf.restore_user(self.classic, cf.CLASSIC), self.classic)

    def test_the_meters_stand_beside_their_residuals(self) -> None:
        packed = cf.compress_user(self.classic, cf.JOINED_V1)
        self.assertNotIn(cf.METER_HEADER, packed)
        # The line of the declared standard deviations stays where it was, without rows under it.
        self.assertEqual(packed.count("\nmeters (standard deviation: Vm 0.001; Pinj, Qinj, Pf, Qf, Pt, Qt 0.01; meters 4 0.0141421)\n"
                                      "Substation estimate:"), 2)
        buses = table(packed, cf.JOINED_BUS_HEADER)
        self.assertEqual(buses[0], ["1", "ref", "1.0594", "0", "-0.75", "1.27", "1.12", "0:1.0588", "3:1.9911", "6:0.0089"])
        # A bus without an injection residual still has its two meters; their readings stay.
        self.assertEqual(buses[2], ["3", "PQ", "1", "-9.93", "7.17", "", "", "2:1", "5:0", "8:0"])
        lines = table(packed, cf.JOINED_LINE_HEADER)
        self.assertEqual(lines[1][-5:], ["xfmr", "10:-0.0074", "12:-0.014", "14:0.0107", "16:-0.0158"])
        # Everything outside the three estimate tables is untouched.
        self.assertEqual(packed.split("== Version 0")[0], self.classic.split("== Version 0")[0])
        self.assertEqual(table(packed, cf.BREAKER_HEADER), table(self.classic, cf.BREAKER_HEADER))

    def test_the_numbers_are_whole_units(self) -> None:
        packed = cf.compress_user(self.classic, cf.JOINED_SCALED_V1)
        self.assertEqual(table(packed, cf.JOINED_BUS_HEADER)[0], ["1", "ref", "10594", "0", "-75", "127", "112", "0:10588", "3:19911", "6:89"])
        self.assertEqual(table(packed, cf.JOINED_BUS_HEADER)[2], ["3", "PQ", "10000", "-993", "717", "", "", "2:10000", "5:0", "8:0"])
        self.assertEqual(table(packed, cf.JOINED_LINE_HEADER)[0],
                         ["1", "1", "2", "1938", "5917", "-54", "-126", "-118", "9", "76", "146", "", "9:13079", "11:-721", "13:-12815", "15:1194"])
        self.assertEqual(table(packed, cf.BREAKER_HEADER), [
            ["CB_1_A", "closed", "2510", "-2510", "453", "dangling_line_terminal", "2", "", "108474", "-241"],
            ["CB_2_B", "open", "834", "", "", "merge", "", "2+3", "", ""],
            ["CB_3_C", "closed", "0", "0", "-0", "equivalent", "", "", "", ""]])
        # The phasors and the spectra are not touched by the exact formats.
        self.assertEqual(table(packed, cf.PHASOR_BUS_HEADER), table(self.classic, cf.PHASOR_BUS_HEADER))
        self.assertEqual(table(packed, "bus,h5,h7,total,fit"), table(self.classic, "bus,h5,h7,total,fit"))

    def test_the_phasors_and_spectra_are_rounded_to_their_units(self) -> None:
        packed = cf.compress_user(self.classic, cf.COMPACT_V1)
        self.assertEqual(table(packed, cf.PHASOR_BUS_HEADER), [["1", "106009", "105986", "106000", "602", "105998", "934", "5", "-2"],
                                                               ["2", "97242", "97248", "97244", "91800", "97244", "5770", "0", "309"]])
        self.assertEqual(table(packed, cf.PHASOR_LINE_HEADER)[1],
                         ["2", "2", "3", "1392", "627", "2121", "379", "1244", "644", "62828", "1078", "551", "63257", "892", "xfmr"])
        self.assertEqual(table(packed, "bus,h5,h7,total,fit"), [["1", "1099", "1540", "3353", ""], ["2", "368", "1576", "3085", "152.28"],
                                                                ["3", "1258", "786", "2174", "154.771"]])
        # The rest is the exact format's text.
        exact = cf.compress_user(self.classic, cf.JOINED_SCALED_V1)
        self.assertEqual(packed.split("== Version 0")[1], exact.split("== Version 0")[1])
        self.assertEqual(packed.split("== Phasors")[0], exact.split("== Phasors")[0])

    def test_the_rounded_format_reads_back_within_half_a_unit(self) -> None:
        restored = cf.restore_user(cf.compress_user(self.classic, cf.COMPACT_V1), cf.COMPACT_V1)
        self.assertEqual(restored.split("== Version 0")[1], self.classic.split("== Version 0")[1])
        for header, places in ((cf.PHASOR_BUS_HEADER, cf.PHASOR_BUS_PLACES), (cf.PHASOR_LINE_HEADER, cf.PHASOR_LINE_PLACES)):
            names = header.split(",")
            for before, after in zip(table(self.classic, header), table(restored, header)):
                for name, old, new in zip(names, before, after):
                    if name in places:
                        self.assertLessEqual(abs(Decimal(old) - Decimal(new)), Decimal(5).scaleb(-places[name] - 1), (name, old, new))
                    else:
                        self.assertEqual(old, new)

    def test_text_that_is_not_the_renderers_is_refused(self) -> None:
        def changed(old: str, new: str) -> str:
            self.assertIn(old, self.classic)
            return self.classic.replace(old, new, 1)

        refused = {
            "a residual that is not the bus table's": changed("0,Vm,1,1.0588,-0.75", "0,Vm,1,1.0588,-0.76"),
            "a meter at a bus the table lacks": changed("0,Vm,1,1.0588,-0.75", "0,Vm,9,1.0588,-0.75"),
            "an unknown channel": changed("0,Vm,1,1.0588,-0.75", "0,Va,1,1.0588,-0.75"),
            "a reading that is no number": changed("0,Vm,1,1.0588,-0.75", "0,Vm,1,high,-0.75"),
            "meters out of order": changed("1,Vm,2,1.0402,-0.28", "0,Vm,2,1.0402,-0.28"),
            "a row with a cell too many": changed("2,PV,1.0404,-4.1,-0.28,-0.21,-0.3", "2,PV,1.0404,-4.1,-0.28,-0.21,-0.3,1"),
            "an estimate without its meters table": changed("\n" + cf.METER_HEADER + "\n", "\nindex,channel,at,reading,residual\n"),
            "a number column holding text": changed("CB_1_A,closed,25.1", "CB_1_A,closed,high"),
        }
        for what, text in refused.items():
            with self.assertRaises(cf.CompactFormatError, msg=what):
                cf.compress_user(text, cf.COMPACT_V1)
        packed = cf.compress_user(self.classic, cf.COMPACT_V1)
        with self.assertRaises(cf.CompactFormatError):
            cf.compress_user(packed, cf.COMPACT_V1)          # already converted
        with self.assertRaises(cf.CompactFormatError):
            cf.restore_user(self.classic, cf.COMPACT_V1)     # not converted
        with self.assertRaises(cf.CompactFormatError):
            cf.compress_user(self.classic, "compact_v9")
        unknown = self.classic.replace(cf.PHASOR_BUS_HEADER, cf.PHASOR_BUS_HEADER, 1).replace(
            "\nbus,h5,h7,total,fit\n", "\nbus,h5,h7,total,fit\n")
        self.assertEqual(cf.compress_user(unknown, cf.COMPACT_V1), packed)

    def test_a_cell_that_does_not_fit_its_unit_keeps_its_text(self) -> None:
        odd = self.classic.replace("1,1,2,0.01938,0.05917", "1,1,2,5e-06,0.123456", 1).replace(
            "CB_1_A,closed,25.1,-25.1,4.53,dangling_line_terminal,2,,10847.4", "CB_1_A,closed,25.1,-25.1,4.53,dangling_line_terminal,2,,1.23457e+06", 1)
        packed = cf.compress_user(odd, cf.JOINED_SCALED_V1)
        self.assertEqual(table(packed, cf.JOINED_LINE_HEADER)[0][3:5], ["5e-06", "0.123456"])
        self.assertEqual(table(packed, cf.BREAKER_HEADER)[0][8], "1.23457e+06")
        self.assertEqual(cf.restore_user(packed, cf.JOINED_SCALED_V1), odd)


class Units(unittest.TestCase):
    def test_every_six_digit_number_reads_back(self) -> None:
        rng = random.Random(20261226)
        cells = ["0", "-0", "1", "-1", "100", "1e+06", "1.5e-07", "nan", "inf", ""]
        for _ in range(4000):
            value = rng.choice((1.0, -1.0)) * 10 ** rng.uniform(-7, 7) * rng.random()
            cells.append(f"{value:.6g}")
            cells.append(f"{round(value, rng.randrange(0, 6)):.6g}")
        for places in range(0, 6):
            for cell in cells:
                packed = cf._to_units(cell, places)
                self.assertEqual(cf._from_units(packed, places), cell, (cell, places, packed))
                if packed != cell:
                    self.assertRegex(packed, r"^-?\d+$")
                elif cell:
                    self.assertTrue(set(cell) & set(".enaif") or cf._from_units(cell, places) == cell, cell)

    def test_examples(self) -> None:
        self.assertEqual(cf._to_units("1.0594", 4), "10594")
        self.assertEqual(cf._to_units("-0.05", 2), "-5")
        self.assertEqual(cf._to_units("0.0001", 5), "10")
        self.assertEqual(cf._to_units("-0", 2), "-0")
        self.assertEqual(cf._to_units("0.123456", 5), "0.123456")
        self.assertEqual(cf._round_to_units("-2.13426e-09", 9), "-2")
        self.assertEqual(cf._round_to_units("-4e-10", 9), "0")
        self.assertEqual(cf._round_to_units("2.5e-07", 7), "2")   # half to even
        self.assertEqual(cf._round_to_units("3.5e-07", 7), "4")


class SystemPrompt(unittest.TestCase):
    def test_every_rule_finds_its_wording_once(self) -> None:
        classic = view.system_prompt(observation())
        for stage, _required, old, new in cf._LEGEND_RULES:
            if stage == 2 and old.startswith("The index identifies"):
                continue  # the wording of stage 1, rewritten by stage 2
            self.assertEqual(classic.count(old), 1, old[:50])
            self.assertEqual(classic.count(new), 0, new[:50])

    def test_the_prompt_reads_back_in_every_layout(self) -> None:
        for contract, breakers in ((CONTRACT_V2, True), (CONTRACT_V2, False), (CONTRACT, True), (CONTRACT, False)):
            classic = view.system_prompt(observation(contract=contract, breakers=breakers))
            for name in cf.FORMATS[1:]:
                packed = cf.compress_system(classic, name)
                self.assertNotEqual(packed, classic)
                self.assertEqual(cf.restore_system(packed, name), classic, (contract, breakers, name))
                with self.assertRaises(cf.CompactFormatError):
                    cf.compress_system(packed, name)
            self.assertEqual(cf.compress_system(classic, cf.CLASSIC), classic)

    def test_the_legend_names_what_the_tables_hold(self) -> None:
        classic = view.system_prompt(observation())
        joined = cf.compress_system(classic, cf.JOINED_V1)
        self.assertNotIn("- meters:", joined)
        self.assertIn("each written index:reading", joined)
        self.assertIn("the reading is per unit.", joined)
        self.assertIn("(per unit) and angle (degrees)", joined)
        scaled = cf.compress_system(classic, cf.JOINED_SCALED_V1)
        for wording in ("(in 1e-4 per unit) and angle (in 0.01 degree)", "resistance and reactance (in 1e-5 per unit)",
                        "the reading is in 1e-4 per unit.", "chi-square (in 0.1)", "relative reduction (in 0.001).",
                        "10594 in 1e-4 per unit is 1.0594 per unit", "All per unit."):
            self.assertIn(wording, scaled)
        compact = cf.compress_system(classic, cf.COMPACT_V1)
        self.assertIn("p2 and p0 in 1e-9 per unit", compact)
        self.assertIn("both whole numbers of 1e-7 per unit", compact)
        self.assertNotIn("All per unit.", compact)
        # The units the legend names are the units the tables are written in.
        for places, wording in ((cf.BUS_PLACES["v"], "1e-4 per unit) and angle"), (cf.LINE_PLACES["r"], "1e-5 per unit); lr"),
                                (cf.READING_PLACES, "reading is in 1e-4"), (cf.PHASOR_BUS_PLACES["p0"], "p0 in 1e-9"),
                                (cf.PHASOR_BUS_PLACES["va"], "t1 in 1e-5"), (cf.SPECTRA_PLACES, "whole numbers of 1e-7")):
            self.assertIn(f"1e-{places}", wording)
            self.assertIn(wording, compact)


class Messages(unittest.TestCase):
    def test_the_renderer_writes_each_format(self) -> None:
        obs = observation()
        classic = view.messages(obs)
        self.assertEqual(classic, view.messages(obs, cf.CLASSIC))
        self.assertEqual([turn["role"] for turn in classic], ["system", "user"])
        for name in cf.FORMATS[1:]:
            turns = view.messages(obs, name)
            self.assertEqual(turns[0]["content"], cf.compress_system(classic[0]["content"], name))
            self.assertEqual(turns[1]["content"], cf.compress_user(classic[1]["content"], name))
            self.assertEqual(turns, cf.compress_messages(classic, name))

    def test_other_turns_are_kept(self) -> None:
        row = view.messages(observation()) + [view.target_call({"tool": "finish", "arguments": {"outcome": "resolved"}})]
        packed = cf.compress_messages(row, cf.COMPACT_V1)
        self.assertEqual(packed[2], row[2])
        self.assertIsNot(packed[2], row[2])
        self.assertEqual(json.dumps(view.messages(observation())), json.dumps(row[:2]))  # the input is not changed


class Policy(unittest.TestCase):
    """The run-time policy writes its prompt in the format of its adapter's rows."""

    @staticmethod
    def _bundle():
        from psse_env.dagger.release_factories import _ModelBundle

        return _ModelBundle(model=None, processor=object(), model_id="google/gemma-4-12B-it", model_revision="f" * 40,
                            adapter_snapshot_path="adapter")

    def test_the_policy_renders_the_format_it_is_given(self) -> None:
        from psse_env.minimal.policy import MinimalModelPolicy

        policy = MinimalModelPolicy(self._bundle(), architecture="gemma4_unified")
        obs = observation()
        messages, tools, parameters = policy.render_messages(obs)
        self.assertEqual(messages, view.messages(obs))
        policy.prompt_format = cf.COMPACT_V1
        compact, same_tools, same_parameters = policy.render_messages(obs)
        self.assertEqual(compact, view.messages(obs, cf.COMPACT_V1))
        self.assertEqual((tools, parameters), (same_tools, same_parameters))  # the tool list does not depend on the format

    def test_the_factory_refuses_a_format_the_adapter_was_not_trained_on(self) -> None:
        from unittest import mock

        from psse_env.minimal import policy as policy_module

        loads: list[dict] = []

        def load(**kwargs):
            loads.append(kwargs)
            return self._bundle(), {"architecture": "gemma4_unified"}

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(policy_module, "_load_research_bundle", load):
            adapter = Path(folder) / "training" / "lora"
            adapter.mkdir(parents=True)
            self.assertEqual(policy_module.minimal_policy_factory(adapter).prompt_format, cf.CLASSIC)
            with self.assertRaises(cf.CompactFormatError):
                policy_module.minimal_policy_factory(adapter, prompt_format=cf.COMPACT_V1)
            cf.write_prompt_format(adapter.parent, cf.COMPACT_V1)
            # A caller that names no format was written for the classic one: it is refused, not switched silently.
            with self.assertRaises(cf.CompactFormatError):
                policy_module.minimal_policy_factory(adapter)
            with self.assertRaises(cf.CompactFormatError):
                policy_module.minimal_policy_factory(adapter, prompt_format=cf.JOINED_V1)
            self.assertEqual(policy_module.minimal_policy_factory(adapter, prompt_format=cf.COMPACT_V1).prompt_format, cf.COMPACT_V1)
            self.assertEqual(len(loads), 2)  # a refused load reads no model


class RecordedFormat(unittest.TestCase):
    def test_an_adapter_is_prompted_in_the_format_recorded_beside_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            training = Path(folder) / "training"
            (training / "lora").mkdir(parents=True)
            (training / "checkpoint-384").mkdir()
            self.assertIsNone(cf.recorded_prompt_format(training / "lora"))
            self.assertEqual(cf.resolve_prompt_format(training / "lora", None), cf.CLASSIC)
            with self.assertRaises(cf.CompactFormatError):
                cf.resolve_prompt_format(training / "lora", cf.COMPACT_V1)
            path = cf.write_prompt_format(training, cf.COMPACT_V1)
            self.assertEqual(path.read_bytes(), b'{"prompt_format": "compact_v1"}\n')
            for adapter in (training, training / "lora", training / "checkpoint-384"):
                self.assertEqual(cf.recorded_prompt_format(adapter), cf.COMPACT_V1)
                self.assertEqual(cf.resolve_prompt_format(adapter, None), cf.COMPACT_V1)
                self.assertEqual(cf.resolve_prompt_format(adapter, cf.COMPACT_V1), cf.COMPACT_V1)
                with self.assertRaises(cf.CompactFormatError):
                    cf.resolve_prompt_format(adapter, cf.CLASSIC)
            path.write_text('{"prompt_format": "compact_v9"}', encoding="utf-8")
            with self.assertRaises(cf.CompactFormatError):
                cf.recorded_prompt_format(training / "lora")
            with self.assertRaises(cf.CompactFormatError):
                cf.write_prompt_format(training, "compact_v9")


if __name__ == "__main__":
    unittest.main()
