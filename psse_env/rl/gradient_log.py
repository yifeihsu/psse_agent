"""How far the gradients of one update agree: between its optimizer steps, and between its cases.

An update's optimizer steps each take the gradient of a few cases.  If those gradients were one common direction
plus independent noise, ``g_i = m + e_i``, the dot product of two different steps' gradients would be ``|m|^2`` on
average and a step's squared norm ``|m|^2 + s^2``.  Their ratio is the share of a step's gradient that the steps
have in common (``signal_fraction``); from it, the number of such steps whose sum holds as much signal as noise is
``(1 - f) / f``, and the signal-to-noise ratio of the sum of ``n`` of them ``n f / (1 - f)``.  That is the number
this log is for: how wide a round has to be before its gradient is mostly signal.  The same is read between the
cases of the update (the policy rows of every case, summed), which is the finer unit: a step holds a few cases.

Nothing here feeds back into the update.  The gradients are not kept: each is reduced to a sketch, a fixed
random signed bucket for every trainable weight (a count sketch).  The dot product of two sketches is an unbiased
estimate of the dot product of the two gradients, and a cosine read from sketches of ``dim`` buckets is off by
about ``1 / sqrt(dim)``.  The buckets depend on the seed, the sketch size and the order and shapes of the
trainable weights only, so sketches of different updates of one run can be compared with one another.

What to keep in mind when reading it:

* the steps of an update are taken one after another, so a later step's gradient is taken at weights the earlier
  ones moved; at the learning rates of these runs that is a small change beside the noise;
* a step's gradient is its policy term and its KL term together.  The KL term pulls every row toward the same
  reference, so it is a common direction that is not the policy signal.  In the first update of a run that takes
  the starting adapter as its reference the KL gradient is exactly zero and the reading is the policy's alone;
* a case's entry sums the gradients of its policy rows as they joined their step's sum (after the per-row bound,
  with the step's normalization), so it needs an update that takes each row's gradient alone
  (``max_row_grad_norm`` or the step diagnostics); without one only the steps are read.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

GRADIENT_LOG_CONTRACT = "rl_gradient_agreement_v1"
#: The key of the step in progress inside a partial-gradient file of the update's checkpoint.
PARTIAL_KEY = "__gradient_log__"
DEFAULT_DIM = 16384
DEFAULT_SEED = 20261225


def agreement(vectors: Any, torch_module: Any) -> dict[str, Any]:
    """The agreement of the rows of ``vectors`` (one sketch each): cosines, and the share they have in common."""
    count = int(vectors.shape[0])
    if count < 2:
        return {"vectors": count, "pairs": 0, "mean_cosine": None, "min_cosine": None, "max_cosine": None,
                "signal_fraction": None, "for_even_signal": None, "signal_to_noise_of_the_sum": None,
                "cosine_of_the_two_halves": None}
    matrix = vectors.to(dtype=torch_module.float64)
    gram = matrix @ matrix.T
    squared = torch_module.diagonal(gram)
    norms = torch_module.sqrt(torch_module.clamp(squared, min=0.0))
    upper = torch_module.triu_indices(count, count, offset=1)
    dots = gram[upper[0], upper[1]]
    scale = norms[upper[0]] * norms[upper[1]]
    cosines = dots[scale > 0.0] / scale[scale > 0.0]
    mean_square = float(squared.mean())
    fraction = (float(dots.mean()) / mean_square) if mean_square > 0.0 else None
    # The two halves of the vectors, in the order they came: one more reading of the same thing, as one number.
    first = matrix[: count // 2].sum(dim=0)
    second = matrix[count // 2:].sum(dim=0)
    halves = float(first.norm() * second.norm())
    return {
        "vectors": count,
        "pairs": int(dots.numel()),
        "mean_cosine": float(cosines.mean()) if cosines.numel() else None,
        "min_cosine": float(cosines.min()) if cosines.numel() else None,
        "max_cosine": float(cosines.max()) if cosines.numel() else None,
        # The share of one vector's squared norm that the vectors have in common (above: ``f``).
        "signal_fraction": fraction,
        # How many such vectors, summed, hold as much signal as noise; null when they share no direction.
        "for_even_signal": ((1.0 - fraction) / fraction) if fraction is not None and 0.0 < fraction < 1.0 else None,
        "signal_to_noise_of_the_sum": (count * fraction / (1.0 - fraction)) if fraction is not None and 0.0 < fraction < 1.0 else None,
        "cosine_of_the_two_halves": (float(first @ second) / halves) if halves > 0.0 else None,
    }


class GradientLog:
    """The sketches of one update's gradients and what they say (the module docstring)."""

    def __init__(self, parameters: Sequence[Any], torch_module: Any, *, dim: int = DEFAULT_DIM, seed: int = DEFAULT_SEED) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 16:
            raise ValueError("the gradient log's sketch needs at least 16 buckets")
        self._torch = torch_module
        self.dim = int(dim)
        self.seed = int(seed)
        self._parameters = list(parameters)
        # One signed bucket for every weight: an index below ``dim`` adds to that bucket, one above subtracts from it.
        generator = torch_module.Generator().manual_seed(self.seed)
        self._buckets = [
            torch_module.randint(0, 2 * self.dim, (int(parameter.numel()),), generator=generator, dtype=torch_module.int32)
            .to(parameter.device)
            for parameter in self._parameters
        ]
        self.weights = sum(int(parameter.numel()) for parameter in self._parameters)
        #: Completed optimizer steps: the step's sketch, its exact norm before the global clip, its rows, and the
        #: sketch of every case's policy rows.
        self.steps: list[dict[str, Any]] = []
        #: The step in progress: the policy rows of each case so far.
        self._cases: dict[str, Any] = {}
        self._case_rows: dict[str, int] = {}
        self.rows_sketched = 0
        #: What the log lacks, where a resumed update could not take all of it back; ``None``: nothing.
        self.incomplete: str | None = None

    # -- sketches ------------------------------------------------------------------------------------------
    def sketch(self, gradients: Sequence[Any]) -> Any:
        """The sketch of one gradient, given as the gradients of the trainable weights in order (``None``: zero)."""
        torch = self._torch
        buffers: dict[Any, Any] = {}
        for gradient, buckets in zip(gradients, self._buckets):
            if gradient is None:
                continue
            buffer = buffers.get(gradient.device)
            if buffer is None:
                buffer = buffers[gradient.device] = torch.zeros(2 * self.dim, dtype=torch.float32, device=gradient.device)
            buffer.index_add_(0, buckets, gradient.detach().reshape(-1).to(dtype=torch.float32))
        total = torch.zeros(self.dim, dtype=torch.float64)
        for buffer in buffers.values():
            folded = buffer[: self.dim] - buffer[self.dim:]
            total += folded.to(device="cpu", dtype=torch.float64)
        return total

    # -- the update's side ---------------------------------------------------------------------------------
    def add_row(self, row: Any, gradients: Sequence[Any]) -> None:
        """One row's own gradient as it joins its step's sum.  Only policy rows that carry an advantage are kept."""
        if not getattr(row, "policy_row", False) or float(getattr(row, "advantage", 0.0)) == 0.0:
            return
        sketch = self.sketch(gradients)
        root = str(row.root)
        self._cases[root] = sketch if root not in self._cases else self._cases[root] + sketch
        self._case_rows[root] = self._case_rows.get(root, 0) + 1
        self.rows_sketched += 1

    def close_step(self, sketch: Any, *, grad_norm: float, rows: int) -> None:
        """End the step in progress: ``sketch`` is :meth:`sketch` of the step's accumulated gradient, taken before
        the global clip, and ``grad_norm`` that gradient's exact norm."""
        self.steps.append({
            "sketch": sketch, "norm": float(grad_norm), "rows": int(rows),
            "cases": dict(self._cases), "case_rows": dict(self._case_rows),
        })
        self._cases = {}
        self._case_rows = {}

    # -- persistence across a preemption -------------------------------------------------------------------
    def partial_payload(self) -> dict[str, Any]:
        """The step in progress, for the partial-gradient file of the update's checkpoint."""
        return {PARTIAL_KEY: {"cases": {root: sketch.clone() for root, sketch in self._cases.items()},
                              "case_rows": dict(self._case_rows), "rows_sketched": int(self.rows_sketched),
                              "dim": self.dim, "seed": self.seed}}

    def load_partial(self, saved: Mapping[str, Any]) -> None:
        """Take the step in progress back from a partial-gradient file (one written without it restarts the step's
        cases empty, and the report says so)."""
        found = saved.get(PARTIAL_KEY) if isinstance(saved, Mapping) else None
        if not isinstance(found, Mapping) or int(found.get("dim", -1)) != self.dim or int(found.get("seed", -1)) != self.seed:
            self.incomplete = "a resumed step's rows before the checkpoint are not in the case sketches"
            return
        self._cases = {str(root): sketch.to(dtype=self._torch.float64) for root, sketch in found["cases"].items()}
        self._case_rows = {str(root): int(value) for root, value in found["case_rows"].items()}
        self.rows_sketched = int(found.get("rows_sketched") or 0)

    def save(self, path: str | Path) -> None:
        """Write the completed steps (:func:`psse_env.rl.update._save_tensors` publishes the file)."""
        from psse_env.rl.update import _save_tensors

        _save_tensors(Path(path), self.payload(), self._torch)

    def payload(self) -> dict[str, Any]:
        return {"contract": GRADIENT_LOG_CONTRACT, "dim": self.dim, "seed": self.seed, "weights": self.weights,
                "rows_sketched": int(self.rows_sketched), "incomplete": self.incomplete,
                "steps": [{"sketch": step["sketch"], "norm": step["norm"], "rows": step["rows"],
                           "cases": dict(step["cases"]), "case_rows": dict(step["case_rows"])} for step in self.steps]}

    def load(self, path: str | Path) -> None:
        found = self._torch.load(Path(path), map_location="cpu")
        if (not isinstance(found, Mapping) or found.get("contract") != GRADIENT_LOG_CONTRACT
                or int(found.get("dim", -1)) != self.dim or int(found.get("seed", -1)) != self.seed
                or int(found.get("weights", -1)) != self.weights):
            raise RuntimeError("the update checkpoint's gradient log was written for another sketch or other trainable weights")
        self.steps = [dict(step) for step in found["steps"]]
        self.rows_sketched = int(found.get("rows_sketched") or 0)
        self.incomplete = found.get("incomplete")

    # -- the report ----------------------------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        torch = self._torch
        report: dict[str, Any] = {
            "contract": GRADIENT_LOG_CONTRACT, "dim": self.dim, "seed": self.seed, "weights": self.weights,
            # A cosine read from the sketches is off by about this much.
            "cosine_error": 1.0 / math.sqrt(self.dim),
            "incomplete": self.incomplete,
            "steps": None, "step_cosines": None, "step_norms": [step["norm"] for step in self.steps],
            "step_sketch_norms": [float(step["sketch"].norm()) for step in self.steps],
            "cases": None, "rows_sketched": int(self.rows_sketched),
        }
        if self.steps:
            stacked = torch.stack([step["sketch"] for step in self.steps])
            report["steps"] = agreement(stacked, torch)
            if len(self.steps) > 1:
                norms = stacked.norm(dim=1)
                scale = torch.outer(norms, norms)
                cosines = (stacked @ stacked.T) / torch.where(scale > 0.0, scale, torch.ones_like(scale))
                report["step_cosines"] = [[round(float(value), 4) for value in line] for line in cosines]
        cases = [(root, step_index, sketch) for step_index, step in enumerate(self.steps)
                 for root, sketch in sorted(step["cases"].items())]
        if cases:
            stacked = torch.stack([sketch for _root, _step, sketch in cases])
            report["cases"] = {
                **agreement(stacked, torch),
                "rows": sum(int(value) for step in self.steps for value in step["case_rows"].values()),
                # A case's gradient beside the sum of every other case's: how many cases point with the rest.
                "with_the_rest": _with_the_rest(stacked, torch),
            }
        return report


def _with_the_rest(vectors: Any, torch_module: Any) -> dict[str, Any] | None:
    count = int(vectors.shape[0])
    if count < 3:
        return None
    total = vectors.sum(dim=0)
    cosines = []
    for index in range(count):
        rest = total - vectors[index]
        scale = float(vectors[index].norm() * rest.norm())
        if scale > 0.0:
            cosines.append(float(vectors[index] @ rest) / scale)
    if not cosines:
        return None
    ordered = sorted(cosines)
    return {"cases": len(cosines), "mean_cosine": sum(cosines) / len(cosines), "median_cosine": ordered[len(ordered) // 2],
            "cases_against_the_rest": sum(1 for value in cosines if value < 0.0)}


def read_run(run_dir: str | Path, *, file_name: str = "gradient_log.pt") -> list[dict[str, Any]]:
    """One entry per iteration of a run that kept its gradient log (``iteration_*/gradient_log.pt``).

    Besides the agreement inside each update, the cosine between an update's summed gradient and the one before
    it: whether consecutive rounds, sampled on other cases by a policy that moved in between, still point one way.
    The sketches of a run share their buckets, so the comparison needs no gradient.
    """
    import torch

    entries: list[dict[str, Any]] = []
    previous: tuple[Any, int, int] | None = None
    for folder in sorted(Path(run_dir).glob("iteration_*")):
        path = folder / file_name
        if not path.is_file():
            continue
        found = torch.load(path, map_location="cpu")
        if not isinstance(found, Mapping) or found.get("contract") != GRADIENT_LOG_CONTRACT or not found.get("steps"):
            continue
        steps = torch.stack([step["sketch"].to(dtype=torch.float64) for step in found["steps"]])
        cases = [sketch.to(dtype=torch.float64) for step in found["steps"] for _root, sketch in sorted(step["cases"].items())]
        total = steps.sum(dim=0)
        with_previous = None
        if previous is not None and previous[1:] == (int(found["dim"]), int(found["seed"])):
            scale = float(total.norm() * previous[0].norm())
            with_previous = (float(total @ previous[0]) / scale) if scale > 0.0 else None
        entries.append({
            "iteration": folder.name, "steps": agreement(steps, torch),
            "cases": agreement(torch.stack(cases), torch) if cases else None,
            "cosine_with_the_update_before": with_previous, "cosine_error": 1.0 / math.sqrt(int(found["dim"])),
            "incomplete": found.get("incomplete"),
        })
        previous = (total, int(found["dim"]), int(found["seed"]))
    return entries


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m psse_env.rl.gradient_log RUN_DIR``: a run's gradient logs, one line per iteration."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="a run's output folder (it holds iteration_*/gradient_log.pt)")
    parser.add_argument("--json", action="store_true", help="print the entries whole")
    args = parser.parse_args(argv)
    entries = read_run(args.run_dir)
    if args.json:
        print(json.dumps(entries, indent=1))
        return 0

    def show(value: Any, form: str = "{:.3f}") -> str:
        return "-" if value is None else form.format(value)

    print("iteration      steps  shared  for-even  cases  mean-cos  shared  for-even  with-previous")
    for entry in entries:
        steps, cases = entry["steps"], entry["cases"] or {}
        print(f"{entry['iteration']:<13} {steps['vectors']:>6} {show(steps['signal_fraction']):>7} {show(steps['for_even_signal'], '{:.1f}'):>9} "
              f"{show(cases.get('vectors'), '{:d}'):>6} {show(cases.get('mean_cosine')):>9} {show(cases.get('signal_fraction')):>7} "
              f"{show(cases.get('for_even_signal'), '{:.1f}'):>9} {show(entry['cosine_with_the_update_before']):>14}")
    if entries:
        print(f"(a cosine read from these sketches is off by about {entries[0]['cosine_error']:.3f}; 'shared' is the share of one "
              "vector's squared norm that the vectors have in common, 'for-even' how many of them hold as much signal as noise)")
    return 0


__all__ = ["DEFAULT_DIM", "DEFAULT_SEED", "GRADIENT_LOG_CONTRACT", "GradientLog", "PARTIAL_KEY", "agreement", "read_run"]


if __name__ == "__main__":
    raise SystemExit(main())
