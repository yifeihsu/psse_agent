"""End a training stint when the adapter collapses, and set aside what the collapse wrote.

A pass on these rows can lose its adapter in one step.  In the SFT-v2.1 pass the training loss went from 0.13 to 7.4
at step 1,764 (2026-12-26) and stayed above 3 for eighty steps.  The pass went on from there for hours: every start
resumes from the newest checkpoint, which was a collapsed one, and the start after the collapse pruned the
checkpoints just before it.  With the guard on, a stint ends within a few steps of such a jump, the checkpoints the
collapse may have written are moved out of the way (never deleted), and the newest earlier checkpoint is the one the
next start resumes from.

The rule.  The training loss of every logged step is kept (the trainer logs the mean over all ranks, the same number
on every rank, so every rank comes to the same verdict at the same step).  Past ``grace`` steps the pass counts as
collapsed when EACH of the last ``window`` losses is at or above ``max(floor, factor x median)``, the median being
that of the ``baseline`` losses before the window.  The floor, 2.0, is well above what the untrained model loses on
these rows (about 1.2), so the rule asks for an adapter that does harm, four steps running.  It is meant to miss
milder trouble: the same pass's losses of 0.8 to 2.0 over steps 420 to 429 came back on both of the two runs of
those steps, so ending a stint there would only meet them again.  On that pass's first 1,896 steps the rule finds
step 1,767 (the fourth step of the collapse) and nothing else.

A loss or a gradient norm that is not finite counts at once.  The gradient norm is what shows it: with its default
settings the trainer logs the loss of such a step as the average since the last log, zero when every step is logged.

What happens then.  Every rank tells its trainer to stop at that step, with no validation and no save.  Rank 0 then
moves the checkpoints from ``margin`` steps before the first raised loss on into ``<output>/collapse_guard/``,
appends the event to ``events.jsonl`` there, and ends the process:

    first collapse at a place     the link exits 143 through the batch script's own TERM trap, which records no
                                  failure, and the next link replays from the newest checkpoint that is left
    second at the same place      the same, from at least ``deeper`` steps further back
    third at the same place,      the stint ends as a failure (the batch script writes its failure marker and the
    or the pass's seventh         chain stops): a person decides

Nothing of what is trained changes: the same rows in the same order, from a saved optimizer state.  A replay is worth
a try because two runs of the same steps on these cards are not bit-identical; when a collapse does repeat, the
records of each are there for the person who decides.  ``events.jsonl`` carries the count: move it away to start again.

The ending.  The batch script takes a TERM signal for a preemption, not for a failure.  Rank 0 sends TERM to the
shell that runs the script (the ancestor whose command line holds ``slurm_script``, or the one started by
slurmstepd); bash acts on it once the launcher it is waiting for has exited, before it reads the launcher's status.
Where no such shell is found the exit is the plain failure.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import statistics
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

GUARD_ENV = "PSSE_SFT_COLLAPSE_GUARD"
EXIT_CODE = 86          # this process's status; under torchrun the launcher turns any failed worker into 1
FOLDER = "collapse_guard"
EVENTS = "events.jsonl"
SHELL_MARK = "slurm_script"
CHECKPOINT = re.compile(r"checkpoint-([1-9][0-9]*)")

Step = tuple[int, float, "float | None"]   # step, training loss, gradient norm before clipping (None: not logged)


@dataclass(frozen=True)
class GuardSettings:
    """The rule's numbers.  Each can be set as PSSE_SFT_COLLAPSE_GUARD_<NAME>, for example ..._FLOOR=3."""

    window: int = 4        # logged steps that must all be raised
    baseline: int = 64     # logged steps before them whose median is the pass's usual loss
    factor: float = 10.0   # raised: at or above this many times that median
    floor: float = 2.0     # and never below this
    grace: int = 64        # no verdict at or before this step: a pass from the base model starts high
    margin: int = 4        # steps before the first raised loss that are not trusted either
    retries: int = 2       # collapses at one place that are answered with a replay
    deeper: int = 64       # steps further back for the replays after the first
    same_place: int = 32   # collapses this many steps apart or less are at the same place
    max_events: int = 6    # collapses of one pass, wherever they are, that are answered with a replay

    def __post_init__(self) -> None:
        if self.window < 2 or self.baseline < 2 * self.window:
            raise ValueError(f"window must be at least 2 and baseline at least twice the window, got {self.window} and {self.baseline}")
        if not (math.isfinite(self.factor) and self.factor > 1.0 and math.isfinite(self.floor) and self.floor > 0.0):
            raise ValueError(f"factor must be above 1 and floor above 0, got {self.factor} and {self.floor}")
        if min(self.grace, self.margin, self.retries, self.deeper, self.same_place, self.max_events) < 0:
            raise ValueError("grace, margin, retries, deeper, same_place and max_events cannot be negative")

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> GuardSettings | None:
        """The settings the environment asks for, or None when the guard is off (anything but ``=1``)."""
        environ = os.environ if environ is None else environ
        if environ.get(GUARD_ENV, "") != "1":
            return None
        values: dict[str, Any] = {}
        for name, kind in (("window", int), ("baseline", int), ("factor", float), ("floor", float), ("grace", int),
                           ("margin", int), ("retries", int), ("deeper", int), ("same_place", int), ("max_events", int)):
            raw = environ.get(f"{GUARD_ENV}_{name.upper()}", "")
            if raw != "":
                values[name] = kind(raw)
        return cls(**values)


@dataclass(frozen=True)
class Trip:
    """A verdict of collapse: the step it was reached at and the numbers behind it."""

    step: int
    reason: str
    first_step: int                 # the first step that counts as collapsed
    window: tuple[float, ...]       # the last losses, the newest last
    lowest: float | None = None     # the lowest of them, for a jump
    median: float | None = None     # the median of the steps before them
    limit: float | None = None


def judge(history: Sequence[Step], settings: GuardSettings) -> Trip | None:
    """The verdict on a pass from its logged steps, oldest first, the newest being the step just logged."""
    if not history:
        return None
    step, newest, gradient = history[-1]
    recent = history[-settings.window:]
    losses = tuple(loss for _, loss, _ in recent)
    if not math.isfinite(newest):
        return Trip(step=step, reason="the loss is not finite", first_step=step, window=losses)
    if gradient is not None and not math.isfinite(gradient):
        return Trip(step=step, reason="the gradient norm is not finite", first_step=step, window=losses)
    if step <= settings.grace or len(recent) < settings.window:
        return None
    before = [loss for _, loss, _ in history[-(settings.window + settings.baseline):-settings.window]]
    if len(before) < settings.baseline // 2:
        return None
    median = statistics.median(before)
    limit = max(settings.floor, settings.factor * median)
    if min(losses) >= limit:
        return Trip(step=step, reason="the loss jumped and stayed up", first_step=recent[0][0], window=losses,
                    lowest=min(losses), median=median, limit=limit)
    return None


def _ancestors(proc: Path, start: int, depth: int) -> list[tuple[int, str]]:
    """The process id and command line of each ancestor of a process, its parent first."""
    found: list[tuple[int, str]] = []
    pid = start
    for _ in range(depth):
        try:
            stat = (proc / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
            parent = int(stat.rsplit(")", 1)[1].split()[1])   # "pid (name) state parent ...": the name may hold ")"
            if parent <= 1:
                break
            command = (proc / str(parent) / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except (OSError, ValueError, IndexError):
            break
        found.append((parent, command))
        pid = parent
    return found


def batch_shell_pid(mark: str = SHELL_MARK, *, proc: Path = Path("/proc"), start: int | None = None,
                    depth: int = 8) -> int | None:
    """The process id of the shell that runs the batch script, looked for among this process's ancestors."""
    chain = _ancestors(proc, os.getpid() if start is None else start, depth)
    for pid, command in chain:
        if mark in command:
            return pid
    for (pid, _), (_, above) in zip(chain, chain[1:]):
        if above.startswith("slurmstepd"):   # "slurmstepd: [28054837.batch]" starts the batch script
            return pid
    return None


def _plain(value: Any) -> Any:
    """A float as JSON can carry it: a number that is not finite becomes its name."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _say(text: str) -> None:
    print(f"[collapse guard] {text}", flush=True)


def _run_tag(environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    return f"{environ.get('SLURM_JOB_ID', 'manual')}_{environ.get('SLURM_RESTART_COUNT', '0') or '0'}"


def _number(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


class Guard:
    """One rank's view of the pass: the losses so far, the verdict, and (on rank 0) what is done about it."""

    def __init__(self, output_dir: Path, settings: GuardSettings) -> None:
        self.output_dir = Path(output_dir)
        self.folder = self.output_dir / FOLDER
        self.settings = settings
        self.history: deque[Step] = deque(maxlen=settings.window + settings.baseline)
        self.trip: Trip | None = None

    # -- watching ----------------------------------------------------------------------------------------------------
    def seed(self, log_history: Iterable[Mapping[str, Any]]) -> None:
        """Take the losses of the steps a resumed pass has behind it (the trainer's restored log)."""
        self.history.clear()
        rows = [(int(row["step"]), float(row["loss"]), _number(row.get("grad_norm"))) for row in log_history
                if isinstance(row, Mapping) and "loss" in row and "step" in row]
        self.history.extend(sorted(rows, key=lambda row: row[0]))

    def observe(self, step: int, loss: float, gradient: float | None = None) -> Trip | None:
        """Take one logged step.  The verdict, once reached, stays."""
        if self.trip is None and (not self.history or step > self.history[-1][0]):
            self.history.append((int(step), float(loss), _number(gradient)))
            self.trip = judge(tuple(self.history), self.settings)
        return self.trip

    # -- acting (rank 0) ---------------------------------------------------------------------------------------------
    def checkpoints(self) -> list[int]:
        if not self.output_dir.is_dir():
            return []
        return sorted(int(match.group(1)) for entry in self.output_dir.iterdir()
                      if entry.is_dir() and (match := CHECKPOINT.fullmatch(entry.name)))

    def earlier_events(self) -> list[dict[str, Any]]:
        try:
            lines = (self.folder / EVENTS).read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        events = []
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and isinstance(event.get("step"), int):
                events.append(event)
        return events

    def plan(self) -> dict[str, Any]:
        """What this collapse calls for: which attempt it is, which checkpoints go aside, how the stint ends."""
        trip = self.trip
        if trip is None:
            raise RuntimeError("no collapse was found")
        settings = self.settings
        earlier = self.earlier_events()
        attempt = 1 + sum(1 for event in earlier if abs(trip.step - event["step"]) <= settings.same_place)
        action, note = "retry", ""
        if attempt > settings.retries:
            action, note = "halt", f"collapse number {attempt} at this place"
        elif len(earlier) >= settings.max_events:
            action, note = "halt", f"collapse number {len(earlier) + 1} of this pass"
        # A checkpoint of step n holds the weights that gave the loss of step n + 1: the one saved a step before
        # the first raised loss is collapsed already.
        cutoff = trip.first_step - 2 - settings.margin
        if action == "retry" and attempt > 1:
            cutoff -= settings.deeper
        existing = self.checkpoints()
        left = [step for step in existing if step <= cutoff]
        if action == "retry" and not left:
            action, note = "halt", "no checkpoint is left to replay from"
        return {"attempt": attempt, "action": action, "note": note, "cutoff": cutoff, "events_before": len(earlier),
                "aside": [step for step in existing if step > cutoff], "resume_from": left[-1] if left else None}

    def set_aside_and_record(self, *, find_shell: Callable[[], int | None] | None = None) -> dict[str, Any]:
        """Move the checkpoints the collapse may have written, and append the event.  Returns the event."""
        trip = self.trip
        plan = self.plan()
        now = datetime.now(timezone.utc)
        target = self.folder / f"step{trip.step}_try{plan['attempt']}_{now:%Y%m%dT%H%M%SZ}"
        (target if plan["aside"] else self.folder).mkdir(parents=True, exist_ok=True)
        moved, failed = [], []
        for step in sorted(plan["aside"], reverse=True):   # the newest first: cut short, what stays is the older part
            try:
                os.rename(self.output_dir / f"checkpoint-{step}", target / f"checkpoint-{step}")
                moved.append(step)
            except OSError as exc:
                failed.append(f"checkpoint-{step}: {type(exc).__name__}: {exc}")
        action, note, shell = plan["action"], plan["note"], None
        if failed:
            action, note = "halt", "a checkpoint could not be set aside: " + "; ".join(failed)
        if action == "retry":
            try:
                shell = (find_shell or (lambda: batch_shell_pid(os.environ.get(f"{GUARD_ENV}_SHELL", "") or SHELL_MARK)))()
            except Exception as exc:
                note = f"the search for the batch shell failed ({type(exc).__name__}: {exc}); "
            if shell is None:
                action, note = "halt", note + "no batch shell among the ancestors: the exit is a plain failure"
        event = {
            "time": f"{now:%Y-%m-%dT%H:%M:%SZ}",
            "job": os.environ.get("SLURM_JOB_ID", "manual"),
            "restart": os.environ.get("SLURM_RESTART_COUNT", "0") or "0",
            "node": os.environ.get("SLURMD_NODENAME", "?"),
            "step": trip.step,
            "reason": trip.reason,
            "first_collapsed_step": trip.first_step,
            "last_losses": _plain(trip.window),
            "lowest": _plain(trip.lowest),
            "median_before": _plain(trip.median),
            "limit": _plain(trip.limit),
            "settings": asdict(self.settings),
            "attempt": plan["attempt"],
            "events_before": plan["events_before"],
            "action": action,
            "note": note,
            "set_aside": sorted(moved),
            "set_aside_in": str(target) if moved else None,
            "resume_from": plan["resume_from"],
            "batch_shell_pid": shell,
        }
        with open(self.folder / EVENTS, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
        return event

    def finish(self, *, rank: int, exit_process: Callable[[int], NoReturn] = os._exit, wait_seconds: float = 300.0,
               find_shell: Callable[[], int | None] | None = None,
               send_signal: Callable[[int, int], None] = os.kill) -> NoReturn:
        """End this process after a collapse.  Rank 0 does the work; the other ranks wait for it, then leave."""
        trip = self.trip
        if trip is None:
            raise RuntimeError("no collapse was found")
        done = self.folder / f"done_{_run_tag()}_{trip.step}"
        if rank != 0:
            # Leaving first would make the launcher stop rank 0 in the middle of its moves.
            deadline = time.monotonic() + wait_seconds
            while not done.exists() and time.monotonic() < deadline:
                time.sleep(0.5)
            _say(f"rank {rank} leaves after rank 0")
            sys.stdout.flush()
            sys.stderr.flush()
            exit_process(EXIT_CODE)
        try:
            event = self.set_aside_and_record(find_shell=find_shell)
            numbers = ("" if trip.limit is None else
                       f": each of the last {len(trip.window)} losses is at or above {trip.limit:.4g}"
                       f" (lowest {trip.lowest:.4g}; the median of the steps before is {trip.median:.4g})")
            _say(f"step {trip.step}, {trip.reason}{numbers}")
            _say(f"collapse {event['attempt']} at this place, {event['events_before'] + 1} of this pass; set aside checkpoints"
                 f" {event['set_aside']}" + (f" in {event['set_aside_in']}" if event["set_aside_in"] else "")
                 + f"; the newest checkpoint left is {event['resume_from']}")
            if event["action"] == "retry":
                _say("the link ends through the batch script's TERM trap (exit 143, no failure recorded);"
                     " the next link replays from that checkpoint")
            else:
                _say(f"the stint ends as a failure{': ' + event['note'] if event['note'] else ''}; a person decides")
            sys.stdout.flush()
            sys.stderr.flush()
            if event["action"] == "retry":
                # Before the other ranks are let go: once one of them has left, the launcher stops this process.
                send_signal(event["batch_shell_pid"], signal.SIGTERM)
            done.write_text(json.dumps({"step": trip.step, "action": event["action"]}) + "\n", encoding="utf-8")
        except Exception as exc:   # whatever went wrong, the stint must still end: as a failure, for a person
            _say(f"could not finish its work ({type(exc).__name__}: {exc}); the stint ends as a failure")
            sys.stdout.flush()
        exit_process(EXIT_CODE)


def install(trainer: Any, *, output_dir: Path, settings: GuardSettings | None = None) -> Guard | None:
    """Put the guard on a trainer.  None when the environment does not ask for it."""
    settings = GuardSettings.from_environment() if settings is None else settings
    if settings is None:
        return None
    from transformers import TrainerCallback

    guard = Guard(Path(output_dir), settings)

    class _CollapseGuard(TrainerCallback):
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            guard.seed(getattr(state, "log_history", None) or ())

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
            # The trainer's own record of the step holds the plain numbers; `logs` may have been formatted for display.
            history = getattr(state, "log_history", None) or [None]
            source = history[-1]
            if not (isinstance(source, Mapping) and "loss" in source and source.get("step") == state.global_step):
                source = logs
            if not isinstance(source, Mapping) or "loss" not in source:
                return
            if guard.observe(int(state.global_step), float(source["loss"]), source.get("grad_norm")) is not None:
                # The log comes before the step's validation and save: neither runs, and the loop ends here.
                control.should_evaluate = False
                control.should_save = False
                control.should_training_stop = True

    trainer.add_callback(_CollapseGuard())
    shell = batch_shell_pid(os.environ.get(f"{GUARD_ENV}_SHELL", "") or SHELL_MARK)
    _say(f"on: window {settings.window}, baseline {settings.baseline}, factor {settings.factor:g}, floor {settings.floor:g},"
         f" grace {settings.grace}, replays {settings.retries} at a place and {settings.max_events} in all; "
         + (f"batch shell found (process {shell})" if shell is not None else
            "NO batch shell among the ancestors: a collapse would end as a failure, with no replay"))
    return guard
