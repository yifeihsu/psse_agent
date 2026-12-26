"""Three-phase solves of the IEEE 14 network for one case, on the true network of that case.

One sequence serves every three-phase case, alone or beside a structural error:

1. compile the checked-in OpenDSS model (bus 3 balanced, as both corpus generators do);
2. give a stale line its true impedance;
3. put in the fault (the line becomes two segments about a hidden bus);
4. scale the loads, split the unbalanced one, apply the dispatch of the true network's optimal power flow;
5. move what a breaker error cuts off (a line end, or a section of a bus with its lines and equipment) to a bus
   of its own;
6. solve, with the source holding its bus at the dispatch's voltage;
7. read the true network: voltage, injection and both-end flows per bus and branch, and the phase quantities.

With nothing changed and the source left alone (``regulate_source=False``), steps 1, 3, 4 and 7 are the tracked
generators' own calls, so a tracked window replays exactly.  The source is regulated in the cases this module
makes: the checked-in source has a small internal impedance, which leaves its bus about 1e-5 per unit under the
dispatch's voltage while a balanced solve holds it exactly, and that difference would name the generation path.

Machines and loads (``machines``, ``load_voltages``; both off in a replay of a tracked window).  The checked-in
model has a stiff source at bus 1 and four ``Generator`` elements that hold the same power in every phase, as its
loads do.  Such an element is no path for negative-sequence current: it answers a negative-sequence voltage with
a zero-sequence current and a zero-sequence voltage with a negative-sequence one, so the whole negative-sequence
current of an unbalanced load or a fault returned at bus 1, across the network.  With ``machines`` every unit is
what a synchronous machine is to the three sequences: its dispatched power and regulated voltage in the positive
sequence, a reactance in the negative sequence (``MACHINE_X2_PU``), and no path in the zero sequence, which stays
grounded at bus 1 as it was.  With ``load_voltages`` every load is a constant impedance in each phase that draws
its nominal power at the voltage the dispatch gives its bus: a passive element, the same admittance to every
sequence.  ``research/fault_families_20261204/generator_model_check.py`` measures both on solved cases.

The solver's iteration (``careful``).  A unit holds its voltage by an iteration on its reactive power, in steps
of a fixed share of what its bus seems to need (the solver's ``pvfactor``, 0.1 as shipped).  Where a breaker
error leaves a unit's bus weakly tied to the network that step is too long and the solve does not converge.
``careful`` halves the step (``CAREFUL_STEP``); the iteration then stops when a twice smaller move is under the
tolerance, so the tolerance is halved with it (``CAREFUL_TOLERANCE``) and the solve ends as near its fixed point
as a default one.  It changes how the solution is reached and nothing of the network.

Nothing here is read by the environment or by a policy: it is the physics of the data.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

#: Ohms of one per unit on the model's base (1 kV line to line, 100 MVA).
MODEL_ZBASE_OHM = 0.01
#: The source's bus is held within this many per unit of the dispatch's voltage.
SOURCE_TOLERANCE_PU = 1e-9
SOURCE_MAX_ROUNDS = 8
#: Negative-sequence reactance of the unit at each machine bus, per unit on 100 MVA: 0.2 per unit on the unit's
#: own rating, which is taken as its largest active output in the case file (332.4, 140, 100, 100 and 100 MW).
MACHINE_RATING_MVA = {1: 332.4, 2: 140.0, 3: 100.0, 6: 100.0, 8: 100.0}
MACHINE_X2_ON_RATING_PU = 0.2
MACHINE_X2_PU = {bus: MACHINE_X2_ON_RATING_PU * 100.0 / rating for bus, rating in MACHINE_RATING_MVA.items()}
#: What stands for no path in a machine's branch, per unit.  The branch is a reactor of this reactance in the
#: positive and the zero sequence beside a capacitor bank of the same size, so the two cancel there exactly and
#: only the negative sequence sees the machine.  The solver builds a sequence-defined reactor with a rotation
#: constant of six digits, which adds about 2e-7 of this value to the negative-sequence impedance: 2e-5 per unit.
MACHINE_OPEN_PU = 100.0
#: The careful solve: the step of a unit's voltage regulation (the solver's default is 0.1) and the tolerance.
CAREFUL_STEP = 0.05
CAREFUL_TOLERANCE = 5e-9
_A = cmath.exp(2j * math.pi / 3.0)


@dataclass
class ThreePhaseState:
    """What one solve leaves: the true network's readings and phase quantities."""

    buses: list[str]                    # reading order: b1 .. b14, then the bus of the cut-off section
    vm: np.ndarray                      # per bus: the phase-A voltage magnitude the SCADA meter reads
    injection: np.ndarray               # per bus: complex power injected, fixed shunts left in the network
    flow_from: np.ndarray               # per branch row: complex power entering the branch at its from end
    flow_to: np.ndarray                 # ... and at its to end
    load: np.ndarray                    # per bus: complex power its loads draw (the part of the injection a load meter reads)
    voltage_rows: list[dict[str, Any]]  # exporter rows of the buses, in reading order
    current_rows: list[dict[str, Any]]  # exporter rows of the 20 branches
    source_pu: float                    # the source setting the solve ended on
    source_rounds: int                  # extra solves spent on holding the source's bus
    section_bus: str | None = None      # name of the cut-off section's bus
    detail: dict[str, Any] = field(default_factory=dict)

    def readings(self) -> np.ndarray:
        """The flat vector in the exporters' order (voltage, injection P and Q, flows P and Q at both ends)."""
        return np.concatenate([self.vm, self.injection.real, self.injection.imag, self.flow_from.real, self.flow_from.imag,
                               self.flow_to.real, self.flow_to.imag])


def operating_point_of(dispatch: Mapping[str, Any], reference: Mapping[str, Any], load_scale: float) -> dict[str, Any]:
    """The operating point the three-phase model takes from an optimal power flow of a true network.

    ``dispatch`` may be solved on a network whose buses were renumbered by a breaker error, so the units are
    matched by their row in the generator table (``reference`` holds the planning numbers) and each voltage is
    read at the bus its unit sits on.
    """
    from pypower.idx_bus import BUS_I, VM
    from pypower.idx_gen import GEN_BUS, GEN_STATUS, PG
    from three_phase_nlm.hif_operating_point import (
        OPF_DISPATCHED_GENERATORS, OPF_SLACK_BUS, OPFDispatchError, canonicalize_ieee14_operating_point,
    )

    planning = [int(row[GEN_BUS]) for row in np.asarray(reference["gen"], dtype=float)]
    units = np.asarray(dispatch["gen"], dtype=float)
    if units.shape[0] != len(planning):
        raise OPFDispatchError("the dispatch lost a unit of the reference network")
    level = {int(row[BUS_I]): float(row[VM]) for row in np.asarray(dispatch["bus"], dtype=float)}
    output: dict[str, float] = {}
    setpoint: dict[str, float] = {}
    for number, row in zip(planning, units):
        if row[GEN_STATUS] <= 0:
            raise OPFDispatchError(f"the unit at bus {number} is out of service")
        setpoint[f"b{number}"] = level[int(row[GEN_BUS])]
        if f"b{number}" != OPF_SLACK_BUS:
            megawatts = float(row[PG])
            output[f"b{number}"] = 0.0 if megawatts < 1e-6 else megawatts * 1000.0
    if sorted(output) != sorted(OPF_DISPATCHED_GENERATORS):
        raise OPFDispatchError(f"units at {sorted(output)}, expected {sorted(OPF_DISPATCHED_GENERATORS)}")
    return canonicalize_ieee14_operating_point({
        "load_scale": float(load_scale), "bus_load_scales": {},
        "generator_dispatch_kw": output,
        "voltage_setpoints_pu": {bus: setpoint[bus] for bus in OPF_DISPATCHED_GENERATORS},
        "source_voltage_pu": setpoint[OPF_SLACK_BUS],
    })


def _matrix(value: float) -> str:
    return f"[ {value:.12g} | 0 {value:.12g} | 0 0 {value:.12g} ]"


def _positive_sequence(bus: str) -> complex:
    """Positive-sequence voltage of a bus, in per unit of the model's base."""
    import opendssdirect as dss  # type: ignore

    dss.Circuit.SetActiveBus(bus)
    pairs = dss.Bus.VMagAngle() or []
    base = float(dss.Bus.kVBase() or 0.0) * 1000.0
    if len(pairs) < 6 or base <= 0.0:
        raise RuntimeError(f"bus {bus} has no three-phase voltage on a known base")
    a, b, c = (pairs[2 * phase] / base * cmath.exp(1j * math.radians(pairs[2 * phase + 1])) for phase in range(3))
    return (a + _A * b + _A * _A * c) / 3.0


def _load_draw(names: Sequence[str]) -> np.ndarray:
    """Complex power the loads at each named bus draw, per unit of 100 MVA.  The fault sits on a bus of its own."""
    import opendssdirect as dss  # type: ignore
    from IEEE_14_OpenDSS.export_measurement_series import element_pq_3ph_per_terminal

    position = {str(name).lower(): index for index, name in enumerate(names)}
    drawn = np.zeros(len(position), dtype=complex)
    for name in dss.Loads.AllNames() or []:
        dss.Loads.Name(name)
        if not bool(dss.CktElement.Enabled()):
            continue
        bus = str((dss.CktElement.BusNames() or [""])[0]).split(".")[0].lower()
        if bus in position:
            powers = element_pq_3ph_per_terminal()
            megawatts, megavars = powers[0] if powers else (0.0, 0.0)
            drawn[position[bus]] += complex(megawatts, megavars) / 100.0
    return drawn


def _machine_branch(bus: int) -> tuple[str, str]:
    return f"Reactor.M{int(bus)}", f"Capacitor.MC{int(bus)}"


def _apply_machines(reactance: Mapping[int, float]) -> None:
    """Make every unit of the active circuit a machine (module docstring); ``reactance`` is per unit on 100 MVA."""
    import opendssdirect as dss  # type: ignore

    for bus, x2 in sorted(reactance.items()):
        bus, x2 = int(bus), float(x2)
        if not x2 > 0.0:
            raise ValueError(f"the machine at bus {bus} needs a positive negative-sequence reactance")
        if bus == 1:
            # The source stays as stiff as it was to the positive and the zero sequence.
            dss.Vsources.Name("source")
            r1, x1, r0, x0 = (float(dss.Properties.Value(name)) for name in ("R1", "X1", "R0", "X0"))
            dss.Text.Command(f"Edit Vsource.source Z1=[{r1:.12g} {x1:.12g}] Z2=[0 {x2 * MODEL_ZBASE_OHM:.12g}] "
                             f"Z0=[{r0:.12g} {x0:.12g}]")
            continue
        # A unit connected in delta holds its power between the phases: its line currents are positive sequence
        # (a negative-sequence voltage adds a current that circulates in the delta, and it has no neutral).
        dss.Text.Command(f"Edit Generator.B{bus} conn=delta")
        reactor, capacitor = _machine_branch(bus)
        branch = 1.0 / (1.0 / x2 + 1.0 / MACHINE_OPEN_PU)       # beside the capacitor bank this is x2
        open_ohm = MACHINE_OPEN_PU * MODEL_ZBASE_OHM
        dss.Text.Command(f"New {reactor} phases=3 Bus1=B{bus} Z1=[0 {open_ohm:.12g}] Z2=[0 {branch * MODEL_ZBASE_OHM:.12g}] "
                         f"Z0=[0 {open_ohm:.12g}]")
        dss.Text.Command(f"New {capacitor} phases=3 Bus1=B{bus} kV=1 kvar={100e3 / MACHINE_OPEN_PU:.12g}")


def _apply_constant_impedance_loads(voltages: Mapping[int, float]) -> None:
    """Make every load of the active circuit an impedance that draws its nominal power at its bus's voltage."""
    import opendssdirect as dss  # type: ignore

    for name in dss.Loads.AllNames() or []:
        dss.Loads.Name(name)
        if str(name).lower().startswith("hif_") or not bool(dss.CktElement.Enabled()):
            continue
        bus = str((dss.CktElement.BusNames() or [""])[0]).split(".")[0].lower()
        number = int(bus[1:])
        if number not in voltages:
            raise ValueError(f"no voltage is given for the load at bus {number}")
        base = float(voltages[number]) * (1.0 if int(dss.Loads.Phases()) == 3 else 1.0 / math.sqrt(3.0))
        dss.Text.Command(f"Edit Load.{name} model=2 kV={base:.12g}")


def _machine_branch_draw(names: Sequence[str], machines: Mapping[int, float]) -> np.ndarray:
    """Complex power each bus's machine branches draw, per unit of 100 MVA (the exporter counts units, not these)."""
    import opendssdirect as dss  # type: ignore
    from IEEE_14_OpenDSS.export_measurement_series import element_pq_3ph_per_terminal

    position = {str(name).lower(): index for index, name in enumerate(names)}
    drawn = np.zeros(len(position), dtype=complex)
    for bus in machines:
        if int(bus) == 1:
            continue
        for element in _machine_branch(int(bus)):
            dss.Circuit.SetActiveElement(element)
            at = str((dss.CktElement.BusNames() or [""])[0]).split(".")[0].lower()
            powers = element_pq_3ph_per_terminal()
            megawatts, megavars = powers[0] if powers else (0.0, 0.0)
            drawn[position[at]] += complex(megawatts, megavars) / 100.0
    return drawn


def solve(*, op_point: Mapping[str, Any], fault: Mapping[str, Any] | None = None, unbalance: Mapping[str, Any] | None = None,
          impedances: Sequence[Mapping[str, Any]] = (), section: Mapping[str, Any] | None = None,
          regulate_source: bool = True, model_dir: Any = None, machines: Mapping[int, float] | None = None,
          load_voltages: Mapping[int, float] | None = None, careful: bool = False) -> ThreePhaseState:
    """Solve the three-phase network of one case.

    ``fault``: ``branch_row0``, ``phase``, ``position`` (from the from end, 0 to 1) and ``resistance_pu``.  With
    ``open`` the line is cut into its two segments at that position and the fault's element is left out: the
    network a fault of that place is compared with.  (Two pi segments in a row are not one pi section of the
    whole line; on a line with charging the two differ by up to 6e-4 per unit of flow.)
    ``unbalance``: ``bus`` and ``fractions`` (the shares of phases a, b, c in the bus's load).
    ``impedances``: per stale line ``branch_row0``, ``r`` and ``x`` in per unit (its true values).
    ``section``: what a breaker error cuts off from planning bus ``bus``: ``terminal_rows`` (branch rows whose
    end at that bus moves) and ``equipment`` (``gen@k``, ``load@k``, ``shunt@k``).
    ``machines``: the negative-sequence reactance of the unit at each machine bus, per unit on 100 MVA
    (``MACHINE_X2_PU``); without it the units are the checked-in model's.
    ``load_voltages``: per load bus, the voltage (per unit) at which its load draws its nominal power as a
    constant impedance; without it the loads hold their power in every phase.
    ``careful``: the units regulate their voltage in shorter steps, to a tighter tolerance (module docstring):
    for a network the default iteration does not converge on.
    """
    import opendssdirect as dss  # type: ignore
    from IEEE_14_OpenDSS.constants import BUS_ORDER
    from IEEE_14_OpenDSS.export_measurement_series import (
        extract_measurement_series, extract_three_phase_branch_current_measurements, extract_three_phase_voltage_measurements,
    )
    from three_phase_nlm import hif_parameter_estimator as hpe
    from three_phase_nlm.hif_operating_point import apply_hif_operating_point, capture_operating_point_baseline
    from three_phase_nlm.dss_hif_injector import hif_ohms_from_pu
    from three_phase_nlm.ieee14_adapter import branch_info_for_row0
    from Transmission.ieee14_full_topology import BRANCH_PAIRS

    folder = hpe._resolve_model_dir(None, "case14") if model_dir is None else model_dir
    load_scale = float(op_point["load_scale"])
    target = float(op_point["source_voltage_pu"])
    overrides: dict[str, dict[str, Any]] = {}
    new_bus = f"B{int(section['bus'])}S" if section else None
    names = [str(name) for name in BUS_ORDER] + ([new_bus.lower()] if new_bus else [])
    source_bus = "b1"
    if section and "gen@1" in (section.get("equipment") or []):
        source_bus = new_bus.lower()
    state: dict[str, Any] = {"pu": target, "rounds": 0}

    def element_of(row0: int) -> str:
        return str(branch_info_for_row0(int(row0))["dss_element"])

    def build() -> None:
        overrides.clear()
        if unbalance:
            from Transmission import generate_measurements_imbalance as imbalance

            imbalance._compile_ieee14_opendss(str(folder))
            base_loads = imbalance._read_base_loads()
        else:
            hpe._compile_base_model(folder)
        changed = {int(item["branch_row0"]): (float(item["r"]), float(item["x"])) for item in impedances}
        for row0, (r, x) in changed.items():
            element = element_of(row0)
            if not element.lower().startswith("line."):
                raise ValueError(f"{element} is not a line: its impedance cannot be changed here")
            dss.Text.Command(f"Edit {element} rmatrix={_matrix(r * MODEL_ZBASE_OHM)} xmatrix={_matrix(x * MODEL_ZBASE_OHM)}")
        if fault:
            element = element_of(int(fault["branch_row0"]))
            if not element.lower().startswith("line."):
                raise ValueError(f"{element} is not a line: it cannot carry the fault")
            tokens, _ = hpe._line_tokens(folder, element)
            overrides.update(hpe._inject_candidate(
                original_tokens=tokens, dss_element=element, alpha=float(fault["position"]), phase=str(fault["phase"]),
                r_hif_ohm=hif_ohms_from_pu(float(fault["resistance_pu"]), base_mva=100.0, kv_ll=1.0), fault_bus="FaultEst"))
            if fault.get("open"):
                dss.Text.Command("Edit Load.HIF_EST enabled=no")
            if int(fault["branch_row0"]) in changed:      # the two segments are built from the file's line code
                r, x = changed[int(fault["branch_row0"])]
                for segment in (overrides[element]["from"], overrides[element]["to"]):
                    dss.Text.Command(f"Edit {segment} rmatrix={_matrix(r * MODEL_ZBASE_OHM)} xmatrix={_matrix(x * MODEL_ZBASE_OHM)}")
        if unbalance:
            imbalance._set_loads_scaled_with_bus_unbalance(base_loads, target_bus=f"b{int(unbalance['bus'])}", load_scale=load_scale,
                                                           bus_fracs=tuple(float(value) for value in unbalance["fractions"]))
            imbalance._apply_operating_point_dispatch(op_point)
        else:
            apply_hif_operating_point(capture_operating_point_baseline(), op_point)
        if load_voltages is not None:
            _apply_constant_impedance_loads(load_voltages)
        if machines:
            _apply_machines(machines)
        if section:
            bus = int(section["bus"])
            for row0 in section.get("terminal_rows") or []:
                element = element_of(int(row0))
                from_bus, to_bus = BRANCH_PAIRS[int(row0)]
                if bus not in (from_bus, to_bus):
                    raise ValueError(f"branch row {row0} does not end at bus {bus}")
                end = "from" if from_bus == bus else "to"
                if element.lower().startswith("transformer."):
                    dss.Text.Command(f"Edit {element} Wdg={1 if end == 'from' else 2} Bus={new_bus}")
                else:
                    piece = (overrides.get(element) or {}).get(end, element)
                    dss.Text.Command(f"Edit {piece} {'Bus1' if end == 'from' else 'Bus2'}={new_bus}")
            for item in section.get("equipment") or []:
                kind, _, at = str(item).partition("@")
                if int(at) != bus:
                    raise ValueError(f"{item} is not at bus {bus}")
                if kind == "load":
                    for name in dss.Loads.AllNames() or []:
                        dss.Loads.Name(name)
                        if str(name).lower().startswith("hif_") or not bool(dss.CktElement.Enabled()):
                            continue
                        reference = str((dss.CktElement.BusNames() or [""])[0])
                        head, dot, phases = reference.partition(".")
                        if head.lower() == f"b{bus}":
                            dss.Text.Command(f"Edit Load.{name} Bus1={new_bus}{dot}{phases}")
                elif kind == "gen":
                    dss.Text.Command(f"Edit Vsource.source Bus1={new_bus}" if bus == 1 else f"Edit Generator.B{bus} Bus1={new_bus}")
                    if machines and bus != 1 and bus in machines:          # the machine's branch goes with its unit
                        for element in _machine_branch(bus):
                            dss.Text.Command(f"Edit {element} Bus1={new_bus}")
                elif kind == "shunt":
                    dss.Text.Command(f"Edit Capacitor.B{bus} Bus1={new_bus}")
                else:
                    raise ValueError(f"unknown equipment {item!r}")
        if careful:
            for name in dss.Generators.AllNames() or []:
                dss.Text.Command(f"Edit Generator.{name} pvfactor={CAREFUL_STEP:.12g}")
            dss.Text.Command(f"Set tolerance={CAREFUL_TOLERANCE:.12g}")
        dss.Vsources.Name("source")
        dss.Vsources.PU(float(state["pu"]))
        hpe._solve_or_raise()
        if new_bus:
            dss.Text.Command(f"SetkVBase Bus={new_bus} kVLL=1")

    hpe._solve_from_fresh_compile(build)
    if regulate_source:
        for _round in range(SOURCE_MAX_ROUNDS):
            level = abs(_positive_sequence(source_bus))
            if abs(level - target) <= SOURCE_TOLERANCE_PU:
                break
            state["pu"] = float(state["pu"]) * target / level
            state["rounds"] += 1
            dss.Vsources.Name("source")
            dss.Vsources.PU(float(state["pu"]))
            hpe._solve_or_raise()
        else:
            raise RuntimeError(f"the source's bus stays {abs(_positive_sequence(source_bus)) - target:+.2e} per unit off its voltage")

    series, _buses, _branches = extract_measurement_series(buses=names, branch_element_overrides=overrides, shunt_convention="ybus")
    z = np.asarray(series, dtype=float)
    nb, nl = len(names), len(BRANCH_PAIRS)
    if z.shape != (3 * nb + 4 * nl,):
        raise RuntimeError("the exporter returned a vector of another length")
    blocks = [z[3 * nb + block * nl:3 * nb + (block + 1) * nl] for block in range(4)]
    injection = z[nb:2 * nb] + 1j * z[2 * nb:3 * nb]
    if machines:
        injection = injection - _machine_branch_draw(names, machines)       # what a unit's meter reads of its machine
    return ThreePhaseState(
        buses=names, vm=z[:nb].copy(), injection=injection,
        flow_from=blocks[0] + 1j * blocks[1], flow_to=blocks[2] + 1j * blocks[3], load=_load_draw(names),
        voltage_rows=extract_three_phase_voltage_measurements(buses=names),
        current_rows=extract_three_phase_branch_current_measurements(branch_element_overrides=overrides),
        source_pu=float(state["pu"]), source_rounds=int(state["rounds"]), section_bus=new_bus.lower() if new_bus else None,
        detail={"fault": dict(fault) if fault else None, "unbalance": dict(unbalance) if unbalance else None,
                "impedances": [dict(item) for item in impedances], "section": dict(section) if section else None,
                "machines": {int(bus): float(value) for bus, value in machines.items()} if machines else None,
                "loads": "constant_impedance" if load_voltages is not None else "constant_power",
                "careful": bool(careful)})


__all__ = ["CAREFUL_STEP", "CAREFUL_TOLERANCE", "MACHINE_OPEN_PU", "MACHINE_RATING_MVA", "MACHINE_X2_ON_RATING_PU",
           "MACHINE_X2_PU", "MODEL_ZBASE_OHM", "ThreePhaseState", "operating_point_of", "solve"]
