"""Variable-count error roots on a bus-branch system (IEEE 118), 2026-12-22.

The compound study drew fixed classes of two or three errors.  On a larger
system the errors of one snapshot are few and far apart, and how many there
are is itself drawn.  This generator draws

* the number of errors, ``N ~ Poisson(density x branches / 100)`` redrawn
  until ``1 <= N <= 10`` (``density`` is in errors per hundred branches);
* each error's kind, uniform over a bad meter and a line whose R and X are
  wrong (no line-status error in this version);
* each error's element, uniform over the eligible ones and distinct from the
  others, with no placement rule: two errors may share a bus, and a bad meter
  may sit on a line whose parameters are wrong.  A bad meter is a P or Q
  injection or flow; the injection rows at buses with no load, shunt or
  generator are left out, because the estimate's table shows no residual for
  them (eight buses and sixteen rows on IEEE 118);
* each error's size from its effect alone: a target drawn log-uniform over
  the effect-targeted band (1.5 to 20, ``research.classifier_triage.effect_sampler``)
  and the size fitted until the error alone, noiseless, on the reported
  model, has that effect ratio (chi-square over the alarm threshold's
  excess) within two per cent.  A meter's size is its offset.  A line's is
  the power ``k`` of a direction drawn as the compound study draws its
  factors, ``(r_factor, x_factor) = (r0 ** k, x0 ** k)``, every trial with its
  own AC OPF, which is how the compound study defines a line error alone.

Everything after the draw is the compound study's bus-branch root, unchanged
(``Round0ScenarioGenerator._compound_scenario_bus_branch``): the true network's
own AC OPF, one sensor-noise draw, eight scans, the meter offsets on the noisy
vector, and the physical admission (the reported model alarms, the true model
is clean).

Two refusals are new.  An element is refused when its target is out of reach
inside the size bounds (a meter offset above 80 sigma or under the generator's
sigma floor, line factors outside 0.1 to 5).  A line is refused when, with it, some line error of the root would
differ from the reported value by no more than the root's own audit tolerance:
the audit calls such a line repaired before anything is corrected, so it could
not tell a repair from none.  Every refusal is counted by reason.

Nothing here reaches the policy: the draw, the targets and the fits are
recorded under ``audit.compound`` only.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from psse_env.providers.matpower import measurement_index_map
from psse_env.providers.scenario_generator import (
    COMPOUND_CONTRACT,
    COMPOUND_FACTOR_RANGES,
    COMPOUND_FAMILY,
    COMPOUND_SCAN_COUNT,
    Round0ScenarioGenerator,
    ScenarioRejected,
    _canonicalize_synthesized_measurement_vector,
    build_measurement_vector,
)

SPARSE_CONTRACT = "sparse_errors_v1"
#: The effect-targeted band (``research.classifier_triage.effect_sampler.DEFAULT_BAND``).
BAND = (1.5, 20.0)
#: A fitted error's effect ratio is within this share of its target.
FIT_TOLERANCE = 0.02
MAX_COUNT = 10
KINDS = ("meter", "line")
#: Line factors stay inside the compound study's overall range.
FACTOR_LIMITS = (0.1, 5.0)
#: Largest meter offset in sigma (the bound of the IEEE 118 effect-targeted corpus).
METER_SIGMA_LIMIT = 80.0
#: Elements tried for one error before the root is refused.
ELEMENT_DRAWS = 12
#: Solves spent on one element's fit.
FIT_EVALUATIONS = 10
METER_CHANNELS = ("Pinj", "Qinj", "Pf", "Qf", "Pt", "Qt")


@dataclass(frozen=True)
class SparseSpec:
    """One class of the suite: every root drawn at the same density."""

    name: str
    density: float
    max_count: int = MAX_COUNT
    kinds: tuple[str, ...] = KINDS
    band: tuple[float, float] = BAND

    def __post_init__(self) -> None:
        if not self.density > 0:
            raise ValueError("density must be positive")
        if self.max_count < 1:
            raise ValueError("max_count must be at least 1")
        if not self.kinds or set(self.kinds) - set(KINDS):
            raise ValueError(f"kinds must come from {KINDS}")
        low, high = self.band
        if not 0 < low / (1 - FIT_TOLERANCE) < high / (1 + FIT_TOLERANCE):
            raise ValueError("band must be a positive interval wider than the fit tolerance")

    @classmethod
    def of_density(cls, density: float, **options: Any) -> "SparseSpec":
        return cls(name=f"sparse_{float(density):g}", density=float(density), **options)

    @classmethod
    def coerce(cls, value: "SparseSpec | Mapping[str, Any]") -> "SparseSpec":
        if isinstance(value, cls):
            return value
        data = dict(value)
        for key in ("kinds", "band"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "kinds": list(self.kinds), "band": list(self.band)}


def fit_scale(evaluate: Callable[[float], float | None], target: float, *, start: float, upper: float,
              lower: float = 0.0, tolerance: float = FIT_TOLERANCE,
              max_evaluations: int = FIT_EVALUATIONS) -> dict[str, Any]:
    """The size in ``[lower, upper]`` whose effect ratio is within ``tolerance`` of ``target``.

    ``evaluate(size)`` returns the effect ratio of the error at that size, or
    None when it cannot be computed.  The ratio of a small error grows about
    as the square of its size, so the search steps by that law until two sizes
    bracket the target and then interpolates between them on logarithmic axes,
    kept off the bracket's ends.  With a positive ``lower`` that size is tried
    first: a ratio above the target there means the target needs a smaller
    error than is allowed.

    Returns ``{"size", "ratio", "evaluations", "status"}``; the status is
    ``fitted``, ``below_lower`` (see above), ``out_of_reach`` (the ratio at
    ``upper`` is under the target), ``failed`` (an evaluation failed) or
    ``not_converged``.
    """
    if not (0 <= lower < upper and target > 0):
        raise ValueError("fit_scale needs 0 <= lower < upper and a positive target")
    below: tuple[float, float] | None = None
    above: tuple[float, float] | None = None
    size = float(lower) if lower > 0 else float(min(max(start, 1e-12), upper))
    ratio: float | None = None
    for count in range(1, int(max_evaluations) + 1):
        ratio = evaluate(size)
        if ratio is None or not math.isfinite(ratio) or ratio < 0:
            return {"size": size, "ratio": None, "evaluations": count, "status": "failed"}
        ratio = float(ratio)
        if abs(ratio / target - 1.0) <= tolerance:
            return {"size": size, "ratio": ratio, "evaluations": count, "status": "fitted"}
        if ratio < target:
            below = (size, ratio)
        else:
            if lower > 0 and size <= lower:
                return {"size": size, "ratio": ratio, "evaluations": count, "status": "below_lower"}
            above = (size, ratio)
        if above is None:
            if size >= upper:
                return {"size": size, "ratio": ratio, "evaluations": count, "status": "out_of_reach"}
            step = math.sqrt(target / ratio) if ratio > 0 else 8.0
            size = min(upper, size * min(max(step, 1.25), 8.0))
        elif below is None:
            size = max(lower, size * min(max(math.sqrt(target / ratio), 0.02), 0.8))
        else:
            a, b = math.log(below[0]), math.log(above[0])
            fa, fb = math.log(max(below[1], 1e-300) / target), math.log(above[1] / target)
            share = min(0.9, max(0.1, fa / (fa - fb)))
            size = math.exp(a + share * (b - a))
    return {"size": size, "ratio": ratio, "evaluations": int(max_evaluations), "status": "not_converged"}


def power_limit(*factors: float, limits: tuple[float, float] = FACTOR_LIMITS) -> float:
    """Largest power ``k`` keeping every ``factor ** k`` inside ``limits``."""
    bounds = []
    for factor in factors:
        if factor <= 0 or factor == 1.0:
            raise ValueError("a factor direction must be positive and different from one")
        bounds.append(math.log(limits[0] if factor < 1.0 else limits[1]) / math.log(factor))
    return float(min(bounds))


def line_tolerance(atoms: Sequence[Mapping[str, Any]]) -> float:
    """The audit's line tolerance of a root holding these line errors (the compound study's rule)."""
    return max(max(0.02, 0.10 * max(abs(atom["clean_r"]), abs(atom["clean_x"]))) for atom in atoms)


def inside_tolerance(atom: Mapping[str, Any], tolerance: float) -> bool:
    """Whether the audit would call this line repaired with its reported values still in place."""
    return (abs(atom["nominal_r"] - atom["clean_r"]) <= tolerance
            and abs(atom["nominal_x"] - atom["clean_x"]) <= tolerance)


class SparseErrorGenerator(Round0ScenarioGenerator):
    """``Round0ScenarioGenerator`` with the variable-count draw; the base class is unchanged."""

    def __init__(self, *, sparse_classes: Sequence[SparseSpec | Mapping[str, Any]], **options: Any) -> None:
        options.setdefault("compound_physics", "bus_branch")
        options.setdefault("compound_only", True)
        super().__init__(**options)
        if self.compound_physics != "bus_branch":
            raise ValueError("the variable-count draw is defined on the bus-branch model")
        self.sparse_classes = tuple(SparseSpec.coerce(spec) for spec in sparse_classes)
        if len({spec.name for spec in self.sparse_classes}) != len(self.sparse_classes):
            raise ValueError("sparse class names must be distinct")
        #: Elements refused while drawing, by kind and reason, over the generator's life.
        self.element_refusals: Counter = Counter()

    # ------------------------------------------------------------------ draws

    def draw_count(self, spec: SparseSpec) -> int:
        mean = spec.density * self.nl / 100.0
        while True:
            count = int(self._rng.poisson(mean))
            if 1 <= count <= spec.max_count:
                return count

    def _draw_target(self, spec: SparseSpec) -> float:
        """Log-uniform, with the band's ends drawn in so that a fitted ratio never leaves the band."""
        low, high = spec.band[0] / (1 - FIT_TOLERANCE), spec.band[1] / (1 + FIT_TOLERANCE)
        return float(math.exp(self._rng.uniform(math.log(low), math.log(high))))

    def _noiseless_effect(self, z: np.ndarray, sigma: Sequence[float]) -> dict[str, Any]:
        """One error alone on the reported model, noiseless: the compound study's solo record."""
        from research.classifier_triage.effect_sampler import threshold_excess

        options = {"sigma_z": list(sigma)}
        vector = np.asarray(z, dtype=float).tolist()
        _, detail = self._compound_detection(self.case_path, vector, **options)
        dof = self._wls_dof(self.case_path, vector, **options)
        return {"detail": detail, "dof": int(dof),
                "ratio": float(detail["chi_square"] / threshold_excess(dof, self.chi2_alpha))}

    def _meter_channels(self) -> dict[int, str]:
        index_map = measurement_index_map(self.nb, self.nl)
        return {i: channel for channel in ("Vm", *METER_CHANNELS)
                for i in range(index_map[channel].start, index_map[channel].stop)}

    def hidden_meter_rows(self) -> set[int]:
        """The injection rows at buses with no load, shunt or generator.

        The estimate's table shows no residual for them (it calls them
        structural, not meters), so a bad meter there could not be seen by its
        own row; none is drawn there.
        """
        from psse_env.providers.wls_tables import zero_injection_rows

        index_map = measurement_index_map(self.nb, self.nl)
        return {index_map[channel].start + int(row) for channel in ("Pinj", "Qinj")
                for row in zero_injection_rows(self._clean_case())}

    def _atom_buses(self, atom: Mapping[str, Any]) -> set[int]:
        if atom.get("branch_row0") is not None:
            return self._line_buses(int(atom["branch_row0"]))
        return {int(atom["bus"])}

    def _line_atom(self, row0: int, direction: tuple[float, float], power: float) -> dict[str, Any]:
        branch = np.asarray(self._clean_case()["branch"], dtype=float)
        nominal_r, nominal_x = float(branch[row0, 2]), float(branch[row0, 3])
        r_factor, x_factor = float(direction[0] ** power), float(direction[1] ** power)
        return {
            "kind": "parameter",
            "branch_row0": int(row0),
            "line_index1": int(row0) + 1,
            "from_bus": int(branch[row0, 0]),
            "to_bus": int(branch[row0, 1]),
            "nominal_r": nominal_r,
            "nominal_x": nominal_x,
            "r_factor": r_factor,
            "x_factor": x_factor,
            "clean_r": max(1e-6, nominal_r * r_factor),
            "clean_x": max(1e-6, nominal_x * x_factor),
        }

    def _smallest_visible_power(self, row0: int, direction: tuple[float, float], limit: float,
                                accepted: Sequence[Mapping[str, Any]]) -> float | None:
        """Smallest power at which no line error of the root sits inside the root's audit tolerance."""
        def clear(power: float) -> bool:
            lines = [*accepted, self._line_atom(row0, direction, power)]
            tolerance = line_tolerance(lines)
            return not any(inside_tolerance(line, tolerance) for line in lines)

        if not clear(limit):
            return None
        low, high = 0.0, float(limit)
        for _ in range(48):
            middle = 0.5 * (low + high)
            if clear(middle):
                high = middle
            else:
                low = middle
        return high

    def _fit_line(self, row0: int, target: float, reference: Mapping[str, Any], sigma: Sequence[float],
                  accepted: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any] | None, str]:
        rng = self._rng
        direction = tuple(float(rng.uniform(*COMPOUND_FACTOR_RANGES[int(rng.integers(len(COMPOUND_FACTOR_RANGES)))]))
                          for _ in range(2))
        limit = power_limit(*direction)
        floor = self._smallest_visible_power(row0, direction, limit, accepted)
        if floor is None or floor >= limit * (1 - 1e-6):
            return None, "inside_audit_tolerance"
        trials: dict[float, tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = {}

        def evaluate(power: float) -> float | None:
            atom = self._line_atom(row0, direction, power)
            solved = self._solve_ac_opf(self._with_impedances(reference, [atom]))
            if solved is None:
                return None
            z = build_measurement_vector(solved)
            try:
                effect = self._noiseless_effect(z, sigma)
            except ScenarioRejected:
                return None
            trials[power] = (atom, z, effect)
            return effect["ratio"]

        fit = fit_scale(evaluate, target, start=min(1.0, limit), upper=limit, lower=min(floor * (1 + 1e-9), limit))
        if fit["status"] != "fitted":
            return None, {"below_lower": "inside_audit_tolerance", "out_of_reach": "target_out_of_reach",
                          "failed": "solve_failed"}.get(fit["status"], fit["status"])
        atom, z, effect = trials[fit["size"]]
        lines = [*accepted, atom]
        tolerance = line_tolerance(lines)
        if any(inside_tolerance(line, tolerance) for line in lines):
            return None, "inside_audit_tolerance"
        own = line_tolerance([atom])
        atom.update(
            direction=[float(direction[0]), float(direction[1])],
            power=float(fit["size"]),
            target_effect_ratio=float(target),
            fit_evaluations=int(fit["evaluations"]),
            audit_gap=float(max(abs(atom["nominal_r"] - atom["clean_r"]), abs(atom["nominal_x"] - atom["clean_x"])) / own),
        )
        atom["_solo"] = {"z": z, **effect}
        return atom, "fitted"

    def _fit_meter(self, index: int, channel: str, target: float, z_healthy: np.ndarray,
                   sigma: Sequence[float]) -> tuple[dict[str, Any] | None, str]:
        from research.classifier_triage.effect_sampler import threshold_excess

        sign = 1.0 if self._rng.random() < 0.5 else -1.0
        deviation = float(sigma[index])
        if not deviation > 0:
            return None, "no_declared_sigma"
        trials: dict[float, tuple[np.ndarray, dict[str, Any]]] = {}

        def evaluate(magnitude: float) -> float | None:
            z = np.array(z_healthy, dtype=float, copy=True)
            z[index] += sign * magnitude
            try:
                effect = self._noiseless_effect(z, sigma)
            except ScenarioRejected:
                return None
            trials[magnitude] = (z, effect)
            return effect["ratio"]

        # A meter with half of its error left in the residual: offset^2 / (2 sigma^2) = target x excess.
        excess = threshold_excess(max(1, self.nz - self.state_count), self.chi2_alpha)
        start = deviation * math.sqrt(2.0 * target * excess)
        fit = fit_scale(evaluate, target, start=start, upper=METER_SIGMA_LIMIT * deviation)
        if fit["status"] != "fitted":
            return None, {"out_of_reach": "target_out_of_reach", "failed": "solve_failed"}.get(fit["status"], fit["status"])
        if self.min_measurement_error_sigma is not None and fit["size"] < self.min_measurement_error_sigma * deviation:
            return None, "below_sigma_floor"
        z, effect = trials[fit["size"]]
        index_map = measurement_index_map(self.nb, self.nl)
        position = index - index_map[channel].start
        element = ({"bus": int(np.asarray(self._clean_case()["bus"], dtype=float)[position, 0])}
                   if channel in ("Pinj", "Qinj") else {"branch_row0": int(position), "line_index1": int(position) + 1})
        atom = {
            "kind": "meter",
            "index": int(index),
            "channel": channel,
            **element,
            "offset": float(sign * fit["size"]),
            "sigma_multiple": float(fit["size"] / deviation),
            "target_effect_ratio": float(target),
            "fit_evaluations": int(fit["evaluations"]),
            "_solo": {"z": z, **effect},
        }
        return atom, "fitted"

    def _draw_atoms(self, spec: SparseSpec, kinds: Sequence[str], reference: Mapping[str, Any], z_healthy: np.ndarray,
                    sigma: Sequence[float], tag: str) -> tuple[list[dict[str, Any]], Counter]:
        """One fitted error per entry of ``kinds``, on distinct elements; the refusals met on the way."""
        rng = self._rng
        channels = self._meter_channels()
        hidden = self.hidden_meter_rows()
        meters = [i for i, channel in channels.items() if channel in METER_CHANNELS and i not in hidden]
        lines = self._compound_lines()
        taken_meters: set[int] = set()
        taken_lines: set[int] = set()
        atoms: list[dict[str, Any]] = []
        refusals: Counter = Counter()
        for position, kind in enumerate(kinds):
            target = self._draw_target(spec)
            atom = None
            for _ in range(ELEMENT_DRAWS):
                if kind == "meter":
                    pool = [i for i in meters if i not in taken_meters]
                    if not pool:
                        break
                    index = int(pool[int(rng.integers(len(pool)))])
                    atom, reason = self._fit_meter(index, channels[index], target, z_healthy, sigma)
                else:
                    pool = [k for k in lines if k not in taken_lines]
                    if not pool:
                        break
                    row0 = int(pool[int(rng.integers(len(pool)))])
                    atom, reason = self._fit_line(row0, target, reference, sigma,
                                                  [a for a in atoms if a["kind"] == "parameter"])
                if atom is not None:
                    break
                refusals[f"{kind}:{reason}"] += 1
            if atom is None:
                self.element_refusals.update(refusals)
                raise ScenarioRejected(
                    "sparse_no_element_reaches_target",
                    f"{tag}: error {position} ({kind}) at effect {target:.2f}",
                    metrics={"kind": kind, "target_effect_ratio": target, "refusals": dict(refusals)},
                )
            atom["draw_position"] = int(position)
            (taken_meters if kind == "meter" else taken_lines).add(int(atom["index"] if kind == "meter" else atom["branch_row0"]))
            atoms.append(atom)
        self.element_refusals.update(refusals)
        return atoms, refusals

    # --------------------------------------------------------------- one root

    def _sparse_scenario(self, spec: SparseSpec, index: int) -> dict[str, Any]:
        """One variable-count root of ``spec`` (module docstring)."""
        from psse_env.providers import compound_pairs
        from psse_env.providers.balanced_corpus import PhysicalAdmissionError, validate_balanced_solution

        rng = self._rng
        tag = f"{spec.name}:{index}"
        load_scale = self._draw_load_scale()
        count = self.draw_count(spec)
        kinds = [str(kind) for kind in rng.choice(list(spec.kinds), size=count)]
        reference = self._scaled_system_case(load_scale)
        healthy = self._solve_ac_opf(reference)
        if healthy is None:
            raise ScenarioRejected("opf_diverged", f"{tag}: healthy network")
        z_healthy = build_measurement_vector(healthy)
        sigma = [float(value) for value in self.noise_profile()]
        drawn, refusals = self._draw_atoms(spec, kinds, reference, z_healthy, sigma, tag)
        parameter_atoms = sorted((atom for atom in drawn if atom["kind"] == "parameter"), key=lambda atom: atom["branch_row0"])
        meter_atoms = sorted((atom for atom in drawn if atom["kind"] == "meter"), key=lambda atom: atom["index"])
        atoms = [*parameter_atoms, *meter_atoms]
        solos = [atom.pop("_solo") for atom in atoms]

        solved = self._solve_ac_opf(self._with_impedances(reference, parameter_atoms)) if parameter_atoms else healthy
        if solved is None:
            raise ScenarioRejected("opf_diverged", tag)
        z_true = build_measurement_vector(solved)
        try:
            validate_balanced_solution(solved, z_true)
        except PhysicalAdmissionError as exc:
            raise ScenarioRejected(f"compound_{exc.reason}", tag, metrics=exc.metrics) from exc
        sigma_array = np.asarray(sigma, dtype=float)
        noise = rng.normal(0.0, 1.0, size=z_true.shape[0]) * sigma_array
        z_clean = _canonicalize_synthesized_measurement_vector((z_true + noise).tolist())
        scans = [
            _canonicalize_synthesized_measurement_vector(
                (z_true + rng.normal(0.0, 1.0, size=z_true.shape[0]) * sigma_array).tolist()
            )
            for _ in range(COMPOUND_SCAN_COUNT)
        ]
        noise_options = {"sigma_z": sigma}
        corrected_case = self._derived_case(self._with_impedances(self._clean_case(), parameter_atoms), "r0_sparse")

        faulted_channels: set[int] = set()
        index_map = measurement_index_map(self.nb, self.nl)
        for atom in parameter_atoms:
            for channel in ("Pf", "Qf", "Pt", "Qt"):
                faulted_channels.add(index_map[channel].start + int(atom["branch_row0"]))
        z_obs = list(z_clean)
        measurement_errors: list[dict[str, Any]] = []
        for atom in meter_atoms:
            i = int(atom["index"])
            clean_value = float(z_obs[i])
            z_obs[i] = clean_value + float(atom["offset"])
            measurement_errors.append({"index": i, "channel": atom["channel"], "observed": float(z_obs[i]), "clean": clean_value})
            atom["on_faulted_element"] = i in faulted_channels
            atom["faulted_element_kind"] = "parameter_line" if i in faulted_channels else None

        solo_effects: list[dict[str, Any]] = []
        for position, (atom, solo) in enumerate(zip(atoms, solos)):
            record: dict[str, Any] = {"atom": position, "kind": atom["kind"], **solo["detail"], "dof": solo["dof"],
                                      "effect_ratio": solo["ratio"]}
            try:
                noisy_alarmed, noisy = self._effect_detection(self.case_path, (solo["z"] + noise).tolist(), **noise_options)
                record["noisy"] = {key: noisy[key] for key in ("chi_square", "effect_ratio", "max_normalized_residual")}
                record["noisy"]["alarmed"] = bool(noisy_alarmed)
            except ScenarioRejected as rejection:
                record["noisy"] = {"error": rejection.reason, "alarmed": False}
            solo_effects.append(record)

        alarmed, reported_detail = self._effect_detection(self.case_path, z_obs, **noise_options)
        true_alarmed, true_detail = self._effect_detection(corrected_case, z_clean, **noise_options)
        joint = {"joint_alarm": bool(alarmed), "true_model_clean": not true_alarmed,
                 "chi_square_ratio": reported_detail["chi_square_ratio"], "effect_ratio": reported_detail["effect_ratio"]}
        floor = self.compound_effect_floor
        if floor is not None:
            below = [effect["atom"] for effect in solo_effects if not float(effect.get("effect_ratio") or 0.0) >= floor]
            if below:
                raise ScenarioRejected(
                    "compound_atom_below_effect_floor", f"{tag}: atoms {below} below {floor}",
                    metrics={**joint, "effect_floor": floor, "atoms_below": below,
                             "kinds": [effect["kind"] for effect in solo_effects],
                             "solo_effect_ratios": [effect.get("effect_ratio") for effect in solo_effects]},
                )
        if not alarmed:
            raise ScenarioRejected(
                "compound_not_alarmed_on_reported_model",
                f"{tag}: chi2 {reported_detail['chi_square']:.1f} vs {reported_detail['chi_square_threshold']:.1f}, "
                f"max|r| {reported_detail['max_normalized_residual']:.2f}",
                metrics=joint,
            )
        if true_alarmed:
            raise ScenarioRejected(
                "compound_true_model_not_clean",
                f"{tag}: chi2 {true_detail['chi_square']:.1f} vs {true_detail['chi_square_threshold']:.1f}, "
                f"max|r| {true_detail['max_normalized_residual']:.2f}",
                metrics=joint,
            )

        buses = [self._atom_buses(atom) for atom in atoms]
        relations = [
            {"atoms": [i, j], "kinds": [atoms[i]["kind"], atoms[j]["kind"]],
             "bus_distance": int(self._bus_set_distance(buses[i], buses[j])),
             "same_line": bool(atoms[i].get("branch_row0") is not None
                               and atoms[i].get("branch_row0") == atoms[j].get("branch_row0"))}
            for i in range(len(atoms)) for j in range(i + 1, len(atoms))
        ]
        silent = [effect["atom"] for effect in solo_effects if not (effect.get("noisy") or {}).get("alarmed")]
        atom_summary = [
            *[("parameter", atom["line_index1"], round(atom["r_factor"], 6), round(atom["x_factor"], 6)) for atom in parameter_atoms],
            *[("meter", atom["index"], round(atom["offset"], 9)) for atom in meter_atoms],
        ]
        scenario = self._base_scenario(
            self._scenario_id(COMPOUND_FAMILY, spec.name, json.dumps(atom_summary), load_scale, index),
            case=self.case_path,
            measurements=z_obs,
            family=COMPOUND_FAMILY,
            sigma_z=sigma,
        )
        scenario["clean_case"] = corrected_case
        scenario["clean_measurements"] = list(z_clean)
        scenario["metadata"]["parameter_scans"] = {
            "z_scans": scans,
            "sigma_z": list(sigma),
            "initial_state_strategy": "observed_vm_plus_configured_case_angles_v1",
        }
        scenario["true_measurement_errors"] = measurement_errors
        scenario["true_parameter_errors"] = [
            {
                "branch_row0": atom["branch_row0"],
                "line_index1": atom["line_index1"],
                "parameter": "rx",
                "clean_r": atom["clean_r"],
                "clean_x": atom["clean_x"],
                "r_factor": atom["r_factor"],
                "x_factor": atom["x_factor"],
                "from_bus": atom["from_bus"],
                "to_bus": atom["to_bus"],
            }
            for atom in parameter_atoms
        ]
        scenario["true_topology_errors"] = []
        tolerance = None
        if parameter_atoms:
            tolerance = line_tolerance(parameter_atoms)
            scenario["release_audit"] = {
                "tolerances": {"final_case_abs": tolerance},
                "tolerance_basis": "multi_scan_parameter_estimator_v2",
            }
        self._declare_measurement_recovery_tolerance(scenario, [atom["index"] for atom in meter_atoms])
        measurement_tolerance = ((scenario.get("release_audit") or {}).get("tolerances") or {}).get("measurement_abs")
        if any(inside_tolerance(atom, tolerance) for atom in parameter_atoms) or any(
                abs(atom["offset"]) <= float(measurement_tolerance) for atom in meter_atoms):
            raise ScenarioRejected("sparse_error_inside_audit_tolerance", tag)
        branch = np.asarray(self._clean_case()["branch"], dtype=float)
        degree = compound_pairs.bus_degree(branch)
        scenario["compound"] = {
            "contract": COMPOUND_CONTRACT,
            "class": spec.name,
            "spec": spec.as_dict(),
            "system": self.system.case_id,
            "physics": "bus_branch",
            "load_scale": load_scale,
            "operating_point": "ac_opf",
            "atoms": atoms,
            "relations": relations,
            "meters_on_faulted_elements": sum(1 for atom in meter_atoms if atom["on_faulted_element"]),
            "not_applicable_lines": [],
            "detection": {"reported_model": reported_detail, "true_model": true_detail},
            "effect_floor": floor,
            "solo_effects": solo_effects,
            "silent_atoms": silent,
            "alarms_only_jointly": bool(solo_effects) and len(silent) == len(solo_effects),
            "multiplier_view": None,
            "line_degrees": {
                str(atom["line_index1"]): compound_pairs.line_degree(branch, atom["branch_row0"], degree) for atom in parameter_atoms
            },
            "parameter_ranking": None,
            "breaker_ranking": None,
            "operator_bus_count_after_fix": self.nb,
            "sparse": {
                "contract": SPARSE_CONTRACT,
                "density": float(spec.density),
                "count": int(count),
                "drawn_kinds": kinds,
                "band": list(spec.band),
                "fit_tolerance": FIT_TOLERANCE,
                "factor_limits": list(FACTOR_LIMITS),
                "meter_sigma_limit": METER_SIGMA_LIMIT,
                "element_refusals": dict(refusals),
                "hidden_meter_rows": sorted(self.hidden_meter_rows()),
                "line_tolerance": tolerance,
                "measurement_tolerance": measurement_tolerance,
            },
        }
        return scenario

    # ------------------------------------------------------------------ driver

    def build_sparse(self, plan: Mapping[str, int]) -> list[dict[str, Any]]:
        """Build roots per the class -> count plan (classes of ``sparse_classes``)."""
        by_name = {spec.name: spec for spec in self.sparse_classes}
        unknown = sorted(set(plan) - set(by_name))
        if unknown:
            raise ValueError(f"Unknown sparse classes: {unknown}")
        scenarios: list[dict[str, Any]] = []
        for spec in self.sparse_classes:
            count = int(plan.get(spec.name, 0))
            built: list[dict[str, Any]] = []
            attempts = 0
            while len(built) < count and attempts < count * 8:
                attempts += 1
                try:
                    scenario = self._sparse_scenario(spec, attempts)
                    self._record_built(built, COMPOUND_FAMILY, scenario, "synthesized_pypower")
                except ScenarioRejected as rejection:
                    self._record_skip(f"{COMPOUND_FAMILY}:{spec.name}", f"synthesized_{attempts}", rejection)
            scenarios.extend(built)
        return scenarios
