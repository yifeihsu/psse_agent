"""Readings of a case's true network, and how a disturbance on it reaches the substation telemetry.

A case's true network is the planning network with its stale lines' true impedances and its breakers' true
statuses, contracted to buses (``Transmission.ieee14_full_measurements.flipped_case``).  A bus split, or a line
end left hanging, adds a bus and renumbers the others, so everything here is indexed by the contracted case's bus
numbers and by the 20 branch rows, which a breaker error does not reorder.

The node/breaker solve of that network gives the telemetry of the state without a disturbance.  A disturbance is
solved on the same network and dispatch with ideal breakers (the harmonic synthesis, or the three-phase solve),
and what it changes, bus by bus and line end by line end, is laid over that telemetry: voltage at every node of
the bus, flow at the line ends, injection on the meters of the bus's section, and the flows through the closed
breakers of the yard, which divide as the node/breaker solve divides them.  With no disturbance the change is
zero and the telemetry is the node/breaker solve's own.

Nothing here is read by the environment or by a policy: it is the physics of the data.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

NB, NL = 14, 20
#: An optimal power flow balances a bus to the solver's tolerance (5e-6 per unit), not exactly.  At a bus with no
#: meter that remainder has no reading to enter and is left out; anything larger is a mistake of the caller.
UNMETERED_INJECTION_LIMIT = 1e-5


@dataclass
class TrueReadings:
    """Voltage and injected power per bus of a contracted case, and power entering each branch at its two ends.

    ``load`` is the part of a bus's injection that its load meter reads (what the load draws, signed as an
    injection); the unit meter of the bus reads the rest.
    """

    vm: dict[int, float]
    injection: dict[int, complex]
    flow_from: np.ndarray
    flow_to: np.ndarray
    load: dict[int, complex] = field(default_factory=dict)

    def _combined(self, other: "TrueReadings", sign: float) -> "TrueReadings":
        if sorted(self.vm) != sorted(other.vm):
            raise ValueError("the two states are not on the same buses")
        return TrueReadings(
            vm={bus: self.vm[bus] + sign * other.vm[bus] for bus in self.vm},
            injection={bus: self.injection[bus] + sign * other.injection[bus] for bus in self.injection},
            flow_from=np.asarray(self.flow_from) + sign * np.asarray(other.flow_from),
            flow_to=np.asarray(self.flow_to) + sign * np.asarray(other.flow_to),
            load={bus: self.load.get(bus, 0j) + sign * other.load.get(bus, 0j) for bus in sorted(set(self.load) | set(other.load))})

    def minus(self, other: "TrueReadings") -> "TrueReadings":
        return self._combined(other, -1.0)

    def plus(self, other: "TrueReadings") -> "TrueReadings":
        return self._combined(other, 1.0)


def no_change(numbers: Any) -> TrueReadings:
    """The change of a state that is left as it is."""
    numbers = [int(number) for number in numbers]
    return TrueReadings(vm={number: 0.0 for number in numbers}, injection={number: 0j for number in numbers},
                        flow_from=np.zeros(NL, dtype=complex), flow_to=np.zeros(NL, dtype=complex))


def dispatch_readings(dispatch: Mapping[str, Any]) -> TrueReadings:
    """The readings of an optimal-power-flow solution: generation minus demand, fixed shunts left in the network."""
    from pypower.idx_brch import PF, PT, QF, QT
    from pypower.idx_bus import BUS_I, PD, QD, VM
    from pypower.idx_gen import GEN_BUS, GEN_STATUS, PG, QG

    base = float(dispatch["baseMVA"])
    bus = np.asarray(dispatch["bus"], dtype=float)
    branch = np.asarray(dispatch["branch"], dtype=float)
    load = {int(row[BUS_I]): -complex(row[PD], row[QD]) / base for row in bus}
    injection = dict(load)
    for row in np.asarray(dispatch["gen"], dtype=float):
        if row[GEN_STATUS] > 0:
            injection[int(row[GEN_BUS])] += complex(row[PG], row[QG]) / base
    return TrueReadings(vm={int(row[BUS_I]): float(row[VM]) for row in bus}, injection=injection, load=load,
                        flow_from=(branch[:, PF] + 1j * branch[:, QF]) / base, flow_to=(branch[:, PT] + 1j * branch[:, QT]) / base)


def section_of(entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What a single breaker error cuts off, in the form the three-phase solve takes (catalogue entry -> section)."""
    if entry is None:
        return None
    buses = [int(bus) for bus in entry.get("affected_planning_buses") or []]
    if len(buses) != 1:
        raise ValueError(f"{entry.get('cb_name')} affects buses {buses}: one bus is expected")
    minor = entry["minor_section"]
    return {"bus": buses[0], "terminal_rows": [int(row) for row in minor["terminal_rows"]],
            "equipment": [str(item) for item in minor["equipment"]], "nodes": [str(node) for node in minor["nodes"]]}


def bus_names(model: Any, node_to_bus: Mapping[str, int], section: Mapping[str, Any] | None) -> dict[str, int]:
    """Three-phase bus name -> bus number of the contracted case (``b4``; ``b4s`` for the section cut off bus 4)."""
    cut = set(section["nodes"]) if section else set()
    names: dict[str, int] = {}
    for node, number in node_to_bus.items():
        planning = int(model.nodes[node].planning_bus)
        name = f"b{planning}s" if node in cut else f"b{planning}"
        if names.setdefault(name, int(number)) != int(number):
            raise ValueError(f"{name} lies on two buses of the contracted case")
    if len(set(names.values())) != len(names):
        raise ValueError("two three-phase buses lie on one bus of the contracted case")
    return names


def three_phase_readings(state: Any, names: Mapping[str, int]) -> TrueReadings:
    """A three-phase solve's readings on the contracted case's bus numbers."""
    if sorted(state.buses) != sorted(names):
        raise ValueError(f"the solve has buses {sorted(state.buses)}, the network {sorted(names)}")
    return TrueReadings(vm={names[name]: float(state.vm[position]) for position, name in enumerate(state.buses)},
                        injection={names[name]: complex(state.injection[position]) for position, name in enumerate(state.buses)},
                        load={names[name]: -complex(state.load[position]) for position, name in enumerate(state.buses)},
                        flow_from=np.asarray(state.flow_from, dtype=complex), flow_to=np.asarray(state.flow_to, dtype=complex))


def harmonic_footprint(dispatch: Mapping[str, Any], source_bus: int, thd: float, seed: int,
                       ) -> tuple[TrueReadings, dict[int, dict[int, complex]], float]:
    """What a harmonic source at ``source_bus`` (contracted number) adds to the readings, and the spectra it makes.

    The synthesis is run twice on the dispatch's own voltages, with the source and without, so the difference is
    the source's footprint alone: the true-RMS rise of the voltage and the harmonic power the transducers add.
    What it adds to the injection of its own bus is read by the load meter there (the source is a load).
    """
    from pypower.idx_bus import BUS_I
    from Transmission.generate_hse_traces import build_trace

    bus = np.asarray(dispatch["bus"], dtype=float)
    numbers = [int(row[BUS_I]) for row in bus]
    nb = len(numbers)
    if int(source_bus) not in numbers:
        raise ValueError(f"bus {source_bus} is not in the network")

    def readings(level: float) -> tuple[TrueReadings, dict[str, Any]]:
        trace = build_trace(int(source_bus), float(level), int(seed), bus=dispatch["bus"], branch=dispatch["branch"])
        z = np.asarray(trace["z_scada_true"], dtype=float)
        if z.shape != (3 * nb + 4 * NL,):
            raise ValueError("the synthesis returned a vector of another length")
        flows = [z[3 * nb + block * NL:3 * nb + (block + 1) * NL] for block in range(4)]
        return TrueReadings(vm={number: float(z[position]) for position, number in enumerate(numbers)},
                            injection={number: complex(z[nb + position], z[2 * nb + position]) for position, number in enumerate(numbers)},
                            flow_from=flows[0] + 1j * flows[1], flow_to=flows[2] + 1j * flows[3]), trace

    with_source, trace = readings(thd)
    without, _ = readings(0.0)
    change = with_source.minus(without)
    change.load = {int(source_bus): change.injection[int(source_bus)]}
    spectra = {int(order): {number: complex(*items[position]["V_complex_true"]) for position, number in enumerate(numbers)}
               for order, items in trace["harmonic_phasors"].items()}
    return change, spectra, float(trace["actual_thd"])


def yard_flows(model: Any, states: Mapping[str, bool], entering: Mapping[str, complex],
               ) -> tuple[dict[str, complex], dict[str, complex]]:
    """Complex power through every closed breaker (``a`` to ``b``) and a potential per node, from what enters each node.

    A closed breaker is the same tiny series impedance everywhere, so inside a connected yard the current
    divides as in a network of equal conductances, and at one voltage so does the complex power: the flows are
    the differences of a potential that solves the yard's Laplacian for the node injections.  The same holds
    for a transducer reading that is linear in the current (harmonic power, phase totals).
    """
    flows = {breaker.name: 0j for breaker in model.breakers}
    potential = {name: 0j for name in model.nodes}
    for group in model.components(dict(states)):
        if len(group) < 2:
            continue
        position = {node: index for index, node in enumerate(group)}
        closed = [breaker for breaker in model.breakers if states[breaker.name] and breaker.a in position]
        laplacian = np.zeros((len(group), len(group)))
        for breaker in closed:
            a, b = position[breaker.a], position[breaker.b]
            laplacian[a, a] += 1.0
            laplacian[b, b] += 1.0
            laplacian[a, b] -= 1.0
            laplacian[b, a] -= 1.0
        injection = np.array([complex(entering.get(node, 0j)) for node in group])
        solved = np.linalg.pinv(laplacian) @ (injection - injection.mean())
        for node, index in position.items():
            potential[node] = complex(solved[index])
        for breaker in closed:
            flows[breaker.name] = complex(solved[position[breaker.a]] - solved[position[breaker.b]])
    return flows, potential


def overlay_telemetry(model: Any, telemetry: Mapping[str, Any], states: Mapping[str, bool], node_to_bus: Mapping[str, int],
                      delta: TrueReadings, *, reference: Mapping[str, Any], meter_nodes: Mapping[int, str]) -> dict[str, Any]:
    """``telemetry`` (noise-free, of the true breaker map ``states``) with a change of the true readings laid over it.

    A bus's change of injection goes to the meters of its own section: to the load meter what ``delta.load``
    names for that bus, the rest to the unit meter, or to the load meter where the section has no unit.  A fixed
    shunt has no meter and takes what the rest of its yard leaves over.  The flows through the closed breakers
    follow from what enters each node, as in a network of equal conductances (``yard_flows``), and the voltage of
    a node follows its bus, plus the change of the breakers' drop between it and the bus's voltage meter.
    """
    from pypower.idx_bus import BS, GS
    from Transmission.ieee14_full_substation import CB_R_PU, CB_X_PU
    from Transmission.ieee14_full_topology import BRANCH_PAIRS

    metered = list(telemetry["injection_metered_nodes"])
    dead = {str(node) for node in telemetry.get("dead_nodes") or []}
    meter = {name: 0j for name in metered}
    here: dict[int, dict[str, list[str]]] = defaultdict(lambda: {"gen": [], "load": []})
    for kind in ("gen", "load"):
        for node in model.equipment[kind].values():
            if node in meter and node not in here[int(node_to_bus[node])][kind]:
                here[int(node_to_bus[node])][kind].append(str(node))
    for number, total in delta.injection.items():
        section = here.get(int(number), {"gen": [], "load": []})
        drawn = complex(delta.load.get(int(number), 0j))
        rest = complex(total) - drawn
        if section["load"]:
            meter[section["load"][0]] += drawn
        elif abs(drawn) > UNMETERED_INJECTION_LIMIT:
            raise ValueError(f"bus {number} of the true network changes its load by {drawn} and has no load meter")
        else:
            rest += drawn
        target = section["gen"][0] if section["gen"] else (section["load"][0] if section["load"] else None)
        if target is not None:
            meter[target] += rest
        elif abs(rest) > UNMETERED_INJECTION_LIMIT:
            raise ValueError(f"bus {number} of the true network changes its injection by {rest} and has no meter")

    entering: dict[str, complex] = dict(meter)
    for row0, (from_bus, to_bus) in enumerate(BRANCH_PAIRS):
        near, far = model.terminals[(from_bus, to_bus)], model.terminals[(to_bus, from_bus)]
        entering[near] = entering.get(near, 0j) - complex(delta.flow_from[row0])
        entering[far] = entering.get(far, 0j) - complex(delta.flow_to[row0])
    groups = model.components(dict(states))
    group_of = {node: index for index, group in enumerate(groups) for node in group}
    ref_bus = np.asarray(reference["bus"], dtype=float)
    for bus in range(1, NB + 1):
        if ref_bus[bus - 1, GS] != 0 or ref_bus[bus - 1, BS] != 0:
            node = model.equipment["shunt"][bus]
            entering[node] = -sum(entering.get(member, 0j) for member in groups[group_of[node]] if member != node)
    flows, potential = yard_flows(model, states, entering)

    out = copy.deepcopy(dict(telemetry))
    for name in out["node_vm"]:
        level = float(out["node_vm"][name])
        if name in dead or level <= 0.0:
            continue
        change = float(delta.vm[int(node_to_bus[name])])
        anchor = meter_nodes[int(model.nodes[name].planning_bus)]
        if group_of[name] == group_of[anchor]:
            step = potential[name] - potential[anchor]
            change += (CB_R_PU * step.real + CB_X_PU * step.imag) / level
        out["node_vm"][name] = level + change
    for name in metered:
        out["node_pinj"][name] = float(out["node_pinj"][name]) + float(meter[name].real)
        out["node_qinj"][name] = float(out["node_qinj"][name]) + float(meter[name].imag)
    for key, values in (("branch_pf", delta.flow_from.real), ("branch_qf", delta.flow_from.imag),
                        ("branch_pt", delta.flow_to.real), ("branch_qt", delta.flow_to.imag)):
        out[key] = [float(old) + float(new) for old, new in zip(out[key], values)]
    for name in out["cb_p"]:
        if states[name]:
            out["cb_p"][name] = float(out["cb_p"][name]) + float(flows[name].real)
            out["cb_q"][name] = float(out["cb_q"][name]) + float(flows[name].imag)
    return out


__all__ = ["TrueReadings", "UNMETERED_INJECTION_LIMIT", "bus_names", "dispatch_readings", "harmonic_footprint", "no_change",
           "overlay_telemetry", "section_of", "three_phase_readings", "yard_flows"]
