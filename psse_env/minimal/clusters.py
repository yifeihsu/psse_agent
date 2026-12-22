"""Clusters of an estimate's alarms, and one cluster's region as its own view (2026-12-22).

On a system the size of IEEE 118 one version's tables run to about 37,000
tokens and several errors can stand at once, far apart.  This module groups
what an estimate flags into clusters, and ``RegionDiagnosisEnv`` shows one
cluster's region in the place of the whole network, in the unchanged
observation format, so that a cluster is a diagnosis problem of about the size
of IEEE 14.

The partition reads one estimate's tables and nothing else:

* a **flag** is a meter whose normalized residual reaches ``residual_flag`` in
  size, or a line whose normalized multiplier (the larger of ``lr`` and
  ``lx``) reaches ``multiplier_flag``;
* a flag touches the bus of its meter, or the two ends of its line (a flow
  meter touches the two ends of the line it is on);
* two flags are **linked** when a bus of one is within ``link_hops`` branches
  of a bus of the other, and a **cluster** is a connected set of flags;
* the cluster's **region** is the buses its flags touch with every bus within
  ``closure_hops`` of them, the lines with both ends among those buses, and
  the meters on those buses and lines.

The region's test is the estimate's chi-square test read on the region's
meters only: the whitened residual energy on those rows, against a threshold
from the first two moments of the matching block of the residual projector (a
Satterthwaite approximation).  It needs the residual covariance of the solve,
which the estimate's tables do not carry, so it costs one more solve.

These are fixed rules with fixed constants.  They decide which rows a region
shows and what its test reads; they name no error and read no truth.  The
region was chosen where the residuals are large, so its test does not hold its
nominal level on the state the region was drawn from; on a later version it
reads a set that was fixed beforehand.  A region is frozen when its episode
opens: every later version shows the same buses, lines and meters.  Models
with a substation layer are not handled (a bus split renumbers the buses a
region is made of).
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from psse_env.minimal.env import MinimalDiagnosisEnv, execution_part
from psse_env.minimal.kernel import NumericalKernel

#: Channels read at one bus; every other channel is a flow on a line.
BUS_CHANNELS = ("Vm", "Pinj", "Qinj")


@dataclass(frozen=True)
class ClusterSettings:
    """The partition's constants (the values of the October separability probe)."""

    residual_flag: float = 4.0
    multiplier_flag: float = 4.0
    link_hops: int = 1
    closure_hops: int = 1

    def __post_init__(self) -> None:
        if not (self.residual_flag > 0 and self.multiplier_flag > 0):
            raise ValueError("flag levels must be positive")
        if self.link_hops < 0 or self.closure_hops < 0:
            raise ValueError("hop counts cannot be negative")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Region:
    """One cluster of one estimate: its flags and the buses, lines and meters its region shows."""

    cluster: int
    flagged_meters: tuple[int, ...]
    flagged_lines: tuple[int, ...]
    core: tuple[int, ...]
    buses: tuple[int, ...]
    lines: tuple[int, ...]
    meters: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        return {key: (list(value) if isinstance(value, tuple) else value) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Region":
        return cls(cluster=int(data["cluster"]),
                   **{key: tuple(int(item) for item in data[key])
                      for key in ("flagged_meters", "flagged_lines", "core", "buses", "lines", "meters")})


def _size(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return abs(number) if math.isfinite(number) else 0.0


def network(estimate: Mapping[str, Any]) -> tuple[dict[int, tuple[int, int]], dict[int, set[int]]]:
    """``(ends of each line, neighbours of each bus)`` of an estimate's model; a line out of service joins no buses."""
    ends: dict[int, tuple[int, int]] = {}
    neighbours: dict[int, set[int]] = {int(row["bus"]): set() for row in estimate.get("buses") or []}
    for row in estimate.get("lines") or []:
        first, second = int(row["from"]), int(row["to"])
        ends[int(row["line"])] = (first, second)
        neighbours.setdefault(first, set())
        neighbours.setdefault(second, set())
        if not row.get("out"):
            neighbours[first].add(second)
            neighbours[second].add(first)
    return ends, neighbours


def within(neighbours: Mapping[int, set[int]], sources: Iterable[int], hops: int) -> set[int]:
    """The buses at most ``hops`` branches from one of ``sources``."""
    reached = {int(bus) for bus in sources}
    frontier = set(reached)
    for _ in range(int(hops)):
        frontier = {other for bus in frontier for other in neighbours.get(bus, ())} - reached
        if not frontier:
            break
        reached |= frontier
    return reached


def meter_buses(row: Mapping[str, Any], ends: Mapping[int, tuple[int, int]]) -> tuple[int, ...]:
    """The buses a meter touches: its own, or the two ends of the line it is on."""
    if str(row["channel"]) in BUS_CHANNELS:
        return (int(row["at"]),)
    return tuple(ends[int(row["at"])])


def flags_of(estimate: Mapping[str, Any], settings: ClusterSettings | None = None) -> list[tuple[str, int, tuple[int, ...]]]:
    """``(kind, meter index or line number, buses touched)`` of everything the estimate flags."""
    settings = settings or ClusterSettings()
    ends, _ = network(estimate)
    flags: list[tuple[str, int, tuple[int, ...]]] = []
    for row in estimate.get("meters") or []:
        if _size(row.get("residual")) >= settings.residual_flag:
            flags.append(("meter", int(row["index"]), meter_buses(row, ends)))
    for row in estimate.get("lines") or []:
        if max(_size(row.get("lr")), _size(row.get("lx"))) >= settings.multiplier_flag:
            flags.append(("line", int(row["line"]), tuple(ends[int(row["line"])])))
    return flags


def region_of(estimate: Mapping[str, Any], core: Iterable[int], *, cluster: int = 0, closure_hops: int = 1,
              flagged_meters: Sequence[int] = (), flagged_lines: Sequence[int] = ()) -> Region:
    """The region around ``core``: its buses closed by ``closure_hops``, the lines inside and the meters on both."""
    ends, neighbours = network(estimate)
    core = sorted({int(bus) for bus in core})
    buses = within(neighbours, core, closure_hops)
    lines = {number for number, (first, second) in ends.items() if first in buses and second in buses}
    meters = [int(row["index"]) for row in estimate.get("meters") or []
              if (int(row["at"]) in buses if str(row["channel"]) in BUS_CHANNELS else int(row["at"]) in lines)]
    return Region(cluster=int(cluster), flagged_meters=tuple(sorted(int(i) for i in flagged_meters)),
                  flagged_lines=tuple(sorted(int(i) for i in flagged_lines)), core=tuple(core),
                  buses=tuple(sorted(buses)), lines=tuple(sorted(lines)), meters=tuple(sorted(meters)))


def partition(estimate: Mapping[str, Any], settings: ClusterSettings | None = None) -> list[Region]:
    """The clusters of an estimate's flags (module docstring), numbered from 1 in the order of their lowest bus."""
    settings = settings or ClusterSettings()
    if not estimate.get("converged") or "meters" not in estimate:
        return []
    flags = flags_of(estimate, settings)
    if not flags:
        return []
    _, neighbours = network(estimate)
    parent = list(range(len(flags)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    touching: dict[int, list[int]] = {}
    for position, (_, _, buses) in enumerate(flags):
        for bus in buses:
            touching.setdefault(int(bus), []).append(position)
    for position, (_, _, buses) in enumerate(flags):
        for bus in within(neighbours, buses, settings.link_hops):
            for other in touching.get(bus, ()):
                first, second = find(position), find(other)
                if first != second:
                    parent[max(first, second)] = min(first, second)
    groups: dict[int, list[int]] = {}
    for position in range(len(flags)):
        groups.setdefault(find(position), []).append(position)
    ordered = sorted(groups.values(), key=lambda members: min(bus for position in members for bus in flags[position][2]))
    return [
        region_of(
            estimate, {bus for position in members for bus in flags[position][2]}, cluster=number,
            closure_hops=settings.closure_hops,
            flagged_meters=[flags[position][1] for position in members if flags[position][0] == "meter"],
            flagged_lines=[flags[position][1] for position in members if flags[position][0] == "line"],
        )
        for number, members in enumerate(ordered, start=1)
    ]


def residual_details(providers: Any, state: Mapping[str, Any]) -> dict[str, Any]:
    """The whitened residuals of a state's solve and their projector (one solve; the estimate's own inputs)."""
    from mcp_server.matpower_server import _load_python_case
    from tools import lagrangian_port

    state = providers._evidence_state(dict(state))
    z = providers._measurements(state)
    case = _load_python_case(providers._case_path(state))
    options = providers._noise_options(state, len(z))
    keywords: dict[str, Any] = {}
    if options.get("measurement_sigma") is not None:
        keywords["measurement_sigma"] = np.asarray(options["measurement_sigma"], dtype=float)
    if options.get("exact_measurement_indices"):
        keywords["exact_measurement_indices"] = list(options["exact_measurement_indices"])
    details = lagrangian_port.lagrangian_m_singlephase_details(
        z=np.asarray(z, dtype=float), result=case, ind=0, bus_data=case["bus"], **keywords)
    if not details.get("success"):
        raise RuntimeError("the solve behind the regional test did not converge")
    whiten = 1.0 / np.sqrt(np.asarray(details["measurement_variance_diag"], dtype=float))
    projector = (whiten[:, None] * np.asarray(details["residual_covariance"], dtype=float)) * whiten[None, :]
    return {
        "rows": np.asarray(details["measurement_rows"], dtype=int),
        "residual": np.asarray(details["raw_residual"], dtype=float) * whiten,
        "projector": 0.5 * (projector + projector.T),
        "dof": int(details["dof"]),
    }


def regional_test(details: Mapping[str, Any], meters: Iterable[int], alpha: float) -> dict[str, Any]:
    """The chi-square test read on ``meters`` only: energy, threshold, and the moments behind the threshold."""
    from scipy.stats import chi2

    position = {int(index): place for place, index in enumerate(details["rows"])}
    rows = np.array(sorted(position[int(index)] for index in meters if int(index) in position), dtype=int)
    if rows.size == 0:
        return {"energy": 0.0, "threshold": math.inf, "mean": 0.0, "dof": 0.0, "rows": 0, "alarm": False, "alpha": float(alpha)}
    residual = np.asarray(details["residual"], dtype=float)[rows]
    block = np.asarray(details["projector"], dtype=float)[np.ix_(rows, rows)]
    first, second = float(np.trace(block)), float(np.sum(block * block))
    energy = float(residual @ residual)
    if first <= 1e-9 or second <= 0.0:
        return {"energy": energy, "threshold": math.inf, "mean": first, "dof": 0.0, "rows": int(rows.size),
                "alarm": False, "alpha": float(alpha)}
    scale, dof = second / first, first * first / second
    threshold = float(scale * chi2.ppf(1.0 - float(alpha), dof))
    return {"energy": energy, "threshold": threshold, "mean": first, "dof": float(dof), "rows": int(rows.size),
            "alarm": bool(energy >= threshold), "alpha": float(alpha)}


def region_estimate(estimate: Mapping[str, Any], region: Region, test: Mapping[str, Any]) -> dict[str, Any]:
    """An estimate cut to a region: its rows of the three tables, and its own test where the whole network's was."""
    buses, lines, meters = set(region.buses), set(region.lines), set(region.meters)
    meter_rows = [row for row in estimate.get("meters") or [] if int(row["index"]) in meters]
    return {
        "converged": True,
        "chi_square": float(test["energy"]),
        "chi_square_threshold": float(test["threshold"]),
        "chi_square_dof": int(round(float(test["dof"]))),
        "max_residual": max((_size(row.get("residual")) for row in meter_rows), default=0.0),
        "residual_threshold": estimate.get("residual_threshold"),
        "bus_count": len(region.buses),
        "line_count": len(region.lines),
        "buses": [row for row in estimate.get("buses") or [] if int(row["bus"]) in buses],
        "lines": [row for row in estimate.get("lines") or [] if int(row["line"]) in lines],
        "meters": meter_rows,
    }


def clusters_of_state(kernel: NumericalKernel, state: Mapping[str, Any], settings: ClusterSettings | None = None,
                      alpha: float | None = None) -> dict[str, Any]:
    """A state's estimate, its clusters and each cluster's test (two solves; none of them an action)."""
    estimate = kernel.estimate(state)
    regions = partition(estimate, settings)
    tests: list[dict[str, Any]] = []
    if regions:
        details = residual_details(kernel.providers, state)
        level = float(kernel.providers.chi2_alpha if alpha is None else alpha)
        tests = [regional_test(details, region.meters, level) for region in regions]
    return {"estimate": estimate, "regions": regions, "tests": tests}


class RegionDiagnosisEnv(MinimalDiagnosisEnv):
    """The minimal environment showing one region: the same six actions on the whole network, one region's tables.

    ``open(scenario, region)`` starts an episode on ``region``; every version's
    estimate is then the region's rows with the region's test.  The actions,
    their checks and what they change are the base class's: a correction acts
    on the whole network and may name any line or meter of it.

    A case is worked one cluster after another, so an episode can start from
    the state an earlier one left: ``open(scenario, region, state=...)`` takes
    that episode's ``final_state()`` in the place of the scenario's reported
    state (the record a parameter fit leaves for the next one comes with it).

    The region and the starting state stay until ``open`` is called again, so
    ``reset`` starts the same episode anew.  With neither, the episode is the
    base class's, on the whole network.
    """

    def __init__(self, kernel: NumericalKernel | None = None, *, alpha: float | None = None, **options: Any) -> None:
        super().__init__(kernel, **options)
        self.alpha = float(self.kernel.providers.chi2_alpha if alpha is None else alpha)
        self.region: Region | None = None
        self.start: dict[str, Any] | None = None
        self._whole: dict[int, dict[str, Any]] = {}
        self._tests: dict[int, dict[str, Any]] = {}

    def aim(self, region: Region | None, state: Mapping[str, Any] | None = None) -> None:
        """Set the region and the starting state of the episodes ``reset`` starts from now on."""
        self.region = region
        self.start = None if state is None else {
            "case": state["case"], "measurements": list(state["measurements"]),
            "metadata": copy.deepcopy(dict(state.get("metadata") or {}))}

    def open(self, scenario: Mapping[str, Any], region: Region | None,
             state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.aim(region, state)
        return self.reset(scenario)

    def reset(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        self._whole, self._tests = {}, {}
        if self.start is not None:
            execution = execution_part(scenario)
            scenario = {"scenario_id": execution.get("scenario_id") or execution.get("id") or "scenario",
                        "evidence_profile": self.kernel.providers.evidence_profile, **copy.deepcopy(self.start)}
        observation = super().reset(scenario)
        if self.region is not None and self.breakers:
            raise ValueError("regions are defined on a bus-branch model; this case carries a substation layer")
        return observation

    def _estimate_version(self, version: int) -> dict[str, Any]:
        whole = super()._estimate_version(version)
        self._whole[int(version)] = whole
        if self.region is None or not whole.get("converged"):
            return whole
        try:
            details = residual_details(self.kernel.providers, self._require_store().state(version))
        except Exception as exc:  # the second solve failed where the first did not: report it as no estimate
            return {"converged": False, "error": f"{type(exc).__name__}: {exc}"}
        self.kernel.cost.wls_solves += 1
        test = regional_test(details, self.region.meters, self.alpha)
        self._tests[int(version)] = test
        return region_estimate(whole, self.region, test)

    def whole_estimate(self, version: int | None = None) -> dict[str, Any]:
        """The whole network's estimate of a version (for the driver and for scoring; no observation carries it)."""
        store = self._require_store()
        return dict(self._whole[store.current if version is None else int(version)])

    def test(self, version: int | None = None) -> dict[str, Any] | None:
        store = self._require_store()
        return self._tests.get(store.current if version is None else int(version))
