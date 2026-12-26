from __future__ import annotations

import importlib.util
import inspect
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from psse_env.sft import collapse_guard, research_cli
from psse_env.sft.collapse_guard import EXIT_CODE, GUARD_ENV, Guard, GuardSettings, Trip, batch_shell_pid, judge

LOSSES = json.loads((Path(__file__).parent / "data" / "v21_base_pass_losses_20261226.json").read_text(encoding="utf-8"))["losses"]
PASS = [(step, loss, 30.0) for step, loss in enumerate(LOSSES, start=1)]   # the SFT-v2.1 base pass, steps 1 to 1896
# Steps 417 to 446 of that pass ran twice (a stint from checkpoint 320, then one from 416).  The fixture holds the
# second run; these are the losses of the first (mv21-train-base-27729938.out).
FIRST_RUN_417 = [0.496, 0.196, 0.113, 0.757, 0.615, 0.703, 0.679, 0.360, 0.227, 0.853, 0.738, 0.656, 1.758, 0.456, 0.412,
                 0.412, 0.660, 0.475, 0.459, 0.306, 0.421, 0.493, 0.360, 0.193, 0.289, 0.187, 0.202, 0.428, 0.206, 0.445]
HAS_TRAINER = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


class Left(Exception):
    """The process would have ended here with this status."""


def leave(status: int):
    raise Left(status)


def guard_at(tmp_path: Path, step: int, checkpoints=(), settings: GuardSettings | None = None) -> Guard:
    """A guard that has seen the pass up to `step`, in a folder that holds these checkpoints."""
    for number in checkpoints:
        folder = tmp_path / f"checkpoint-{number}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "trainer_state.json").write_text(json.dumps({"global_step": number}), encoding="utf-8")
    guard = Guard(tmp_path, settings or GuardSettings())
    guard.seed({"step": s, "loss": l, "grad_norm": g} for s, l, g in PASS[:step - 1])
    guard.observe(step, LOSSES[step - 1], 30.0)
    return guard


def events(tmp_path: Path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "collapse_guard" / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def trips(history) -> list[int]:
    settings = GuardSettings()
    return [history[end - 1][0] for end in range(1, len(history) + 1) if judge(history[max(0, end - 68):end], settings) is not None]


# ---- the rule ---------------------------------------------------------------------------------------------------------

def test_the_rule_finds_the_collapse_of_the_v21_pass_and_nothing_else():
    found = trips(PASS)
    assert found[0] == 1767 and found == list(range(1767, found[-1] + 1)), "one run of verdicts, from the fourth collapsed step"
    trip = judge(PASS[1767 - 68:1767], GuardSettings())
    assert (trip.step, trip.first_step, trip.reason) == (1767, 1764, "the loss jumped and stayed up")
    assert trip.window == pytest.approx((7.37, 5.66, 7.214, 8.166), abs=0.001) and trip.lowest == pytest.approx(5.66, abs=0.001)
    assert trip.median == pytest.approx(0.105, abs=0.01) and trip.limit == 2.0


def test_the_milder_stretch_at_steps_420_to_429_is_left_alone_on_both_of_its_runs():
    # Losses of 0.8 to 2.0 that came back when the steps were run again: ending the stint there would only meet them again.
    assert max(LOSSES[419:429]) == pytest.approx(2.039, abs=0.001) and sum(LOSSES[419:429]) / 10 == pytest.approx(1.254, abs=0.001)
    assert [step for step in trips(PASS[:600]) if step > 64] == []
    first_run = PASS[:416] + [(417 + i, loss, 30.0) for i, loss in enumerate(FIRST_RUN_417)]
    assert sum(FIRST_RUN_417[3:13]) / 10 == pytest.approx(0.735, abs=0.001)
    assert trips(first_run) == []


def test_three_raised_steps_are_not_a_collapse_and_four_are():
    healthy = [(step, 0.1, 30.0) for step in range(1000, 1064)]
    three = healthy + [(1064, 9.0, 30.0), (1065, 9.0, 30.0), (1066, 9.0, 30.0)]
    assert judge(three, GuardSettings()) is None
    assert judge(three + [(1067, 0.1, 30.0)], GuardSettings()) is None, "back to the usual loss: nothing happened"
    trip = judge(three + [(1067, 2.5, 30.0)], GuardSettings())
    assert (trip.step, trip.first_step, trip.lowest, trip.limit) == (1067, 1064, 2.5, 2.0)
    assert judge(three + [(1067, 1.9, 30.0)], GuardSettings()) is None, "under the floor"
    usual_high = [(step, 0.5, 30.0) for step in range(1000, 1064)] + [(step, 4.0, 30.0) for step in range(1064, 1068)]
    assert judge(usual_high, GuardSettings()) is None, "four losses of 4.0 are under ten times a usual 0.5"
    assert judge(usual_high[:-4] + [(step, 5.0, 30.0) for step in range(1064, 1068)], GuardSettings()).limit == 5.0


def test_no_verdict_inside_the_grace_or_without_a_baseline():
    settings = GuardSettings()
    high = [(step, 9.0 if step > 60 else 0.1, 30.0) for step in range(1, 65)]
    assert judge(high, settings) is None, "step 64 is inside the grace"
    assert judge(high + [(65, 9.0, 30.0)], settings) is not None
    short = [(step, 0.1, 30.0) for step in range(100, 130)] + [(step, 9.0, 30.0) for step in range(130, 134)]
    assert judge(short, settings) is None, "30 steps before the window are not a baseline"
    assert judge([], settings) is None


def test_a_loss_or_a_gradient_norm_that_is_not_finite_counts_at_once():
    trip = judge([(1, 1.0, 30.0), (2, 0.9, 30.0), (3, float("nan"), 30.0)], GuardSettings())
    assert (trip.step, trip.first_step, trip.reason, trip.limit) == (3, 3, "the loss is not finite", None)
    assert judge([(1, 1.0, None), (2, float("inf"), None)], GuardSettings()).step == 2
    # What the trainer writes for such a step with its default settings: the loss as zero, the gradient norm as it is.
    trip = judge([(69, 0.1, 30.0), (70, 0.0, float("nan"))], GuardSettings())
    assert (trip.step, trip.first_step, trip.reason) == (70, 70, "the gradient norm is not finite")
    assert judge([(69, 0.1, 30.0), (70, 0.0, float("inf"))], GuardSettings()) is not None
    assert judge([(69, 0.1, 30.0), (70, 0.0, None)], GuardSettings()) is None, "no gradient norm logged, nothing to see"


def test_the_settings_come_from_the_environment_and_the_guard_is_off_unless_asked_for():
    assert GuardSettings.from_environment({}) is None
    assert GuardSettings.from_environment({GUARD_ENV: "0"}) is None
    assert GuardSettings.from_environment({GUARD_ENV: "1"}) == GuardSettings()
    got = GuardSettings.from_environment({GUARD_ENV: "1", GUARD_ENV + "_FACTOR": "4", GUARD_ENV + "_WINDOW": "8",
                                          GUARD_ENV + "_RETRIES": "0", GUARD_ENV + "_FLOOR": "", GUARD_ENV + "_MAX_EVENTS": "3"})
    assert (got.factor, got.window, got.retries, got.floor, got.max_events) == (4.0, 8, 0, 2.0, 3)
    for bad in ({"_WINDOW": "1"}, {"_BASELINE": "6"}, {"_FACTOR": "1"}, {"_FLOOR": "0"}, {"_RETRIES": "-1"}, {"_FACTOR": "nan"},
                {"_MARGIN": "-1"}):
        with pytest.raises(ValueError):
            GuardSettings.from_environment({GUARD_ENV: "1", **{GUARD_ENV + key: value for key, value in bad.items()}})


# ---- on the trainer (a stand-in) ----------------------------------------------------------------------------------------

def installed(tmp_path: Path):
    callbacks = []
    trainer = types.SimpleNamespace(add_callback=callbacks.append)
    with patch.dict(sys.modules, {"transformers": types.SimpleNamespace(TrainerCallback=object)}), \
            patch.dict(os.environ, {GUARD_ENV: "1"}):
        guard = collapse_guard.install(trainer, output_dir=tmp_path)
    return guard, callbacks[0]


def test_the_guard_is_not_installed_unless_the_environment_asks_for_it(tmp_path):
    callbacks = []
    with patch.dict(os.environ, {GUARD_ENV: "0"}):
        assert collapse_guard.install(types.SimpleNamespace(add_callback=callbacks.append), output_dir=tmp_path) is None
    assert callbacks == []


def test_every_rank_stops_at_the_same_step_with_no_validation_and_no_save(tmp_path):
    stopped_at = []
    for rank in (0, 1):
        guard, callback = installed(tmp_path / f"rank{rank}")
        # A resumed start: the trainer has restored its log up to the checkpoint.
        restored = [{"step": s, "loss": l, "grad_norm": g} for s, l, g in PASS[:1728]] + [{"step": 1664, "eval_loss": 0.1773}]
        state = types.SimpleNamespace(global_step=1728, log_history=restored, is_world_process_zero=rank == 0)
        callback.on_train_begin(None, state, None)
        for step in range(1729, 1800):
            control = types.SimpleNamespace(should_evaluate=step % 128 == 0, should_save=step % 8 == 0, should_training_stop=False)
            before = vars(control).copy()
            state.global_step = step
            state.log_history.append({"step": step, "loss": LOSSES[step - 1], "grad_norm": 30.0})
            # The progress display may have turned the numbers into text: the guard reads the trainer's own record.
            callback.on_log(None, state, control, logs={"loss": f"{LOSSES[step - 1]:.4g}", "grad_norm": "30"})
            if control.should_training_stop:
                assert (control.should_evaluate, control.should_save) == (False, False)
                stopped_at.append(step)
                break
            assert vars(control) == before, "a healthy step is left as the trainer set it"
        # What the trainer logs after the loop (a summary, a validation reading) changes nothing.
        control = types.SimpleNamespace(should_evaluate=True, should_save=True, should_training_stop=False)
        state.log_history.append({"step": state.global_step, "train_loss": 0.2})
        callback.on_log(None, state, control, logs={"train_loss": 0.2})
        assert (control.should_evaluate, control.should_save, control.should_training_stop) == (True, True, False)
        assert guard.trip.step == 1767
    assert stopped_at == [1767, 1767]


def test_a_step_on_which_a_save_and_a_validation_are_due_gets_neither(tmp_path):
    guard, callback = installed(tmp_path)
    state = types.SimpleNamespace(global_step=1760, log_history=[{"step": s, "loss": l, "grad_norm": g} for s, l, g in PASS[:1760]])
    callback.on_train_begin(None, state, None)
    for step in range(1761, 1769):
        state.global_step = step
        state.log_history.append({"step": step, "loss": LOSSES[step - 1], "grad_norm": 30.0})
        control = types.SimpleNamespace(should_evaluate=True, should_save=True, should_training_stop=False)   # both due at every step
        callback.on_log(None, state, control, logs={"loss": LOSSES[step - 1]})
        if control.should_training_stop:
            break
    assert step == 1767 and (control.should_evaluate, control.should_save) == (False, False)


def test_a_gradient_norm_that_is_not_finite_stops_the_trainer_though_the_loss_reads_zero(tmp_path):
    guard, callback = installed(tmp_path)
    state = types.SimpleNamespace(global_step=0, log_history=[])
    callback.on_train_begin(None, state, None)
    for step in range(1, 12):
        state.global_step = step
        record = {"step": step, "loss": 0.9, "grad_norm": 30.0} if step < 10 else {"step": step, "loss": 0.0, "grad_norm": float("nan")}
        state.log_history.append(record)
        control = types.SimpleNamespace(should_evaluate=False, should_save=True, should_training_stop=False)
        callback.on_log(None, state, control, logs=dict(record))
        if control.should_training_stop:
            break
    assert (step, guard.trip.reason, control.should_save) == (10, "the gradient norm is not finite", False), "inside the grace too"


def test_a_log_without_the_trainers_own_record_is_read_from_the_values_given(tmp_path):
    guard, callback = installed(tmp_path)
    state = types.SimpleNamespace(global_step=0, log_history=[])
    callback.on_train_begin(None, state, None)
    for step in range(1, 81):
        state.global_step = step
        control = types.SimpleNamespace(should_evaluate=False, should_save=False, should_training_stop=False)
        callback.on_log(None, state, control, logs={"loss": "0.1" if step < 73 else "5.0", "grad_norm": "30"})
        if control.should_training_stop:
            break
    assert guard.trip is not None and (guard.trip.step, guard.trip.first_step) == (76, 73)


# ---- what rank 0 does ---------------------------------------------------------------------------------------------------

def test_rank_zero_sets_the_collapsed_checkpoints_aside_and_ends_the_link_through_the_trap(tmp_path):
    guard = guard_at(tmp_path, 1767, checkpoints=(128, 1664, 1736, 1744, 1752, 1760))
    order = []

    def send(pid, sig):
        order.append(("signal", pid, sig, sorted(p.name for p in (tmp_path / "collapse_guard").glob("done_*"))))

    with pytest.raises(Left) as left:
        guard.finish(rank=0, exit_process=leave, find_shell=lambda: 4242, send_signal=send)
    assert left.value.args == (EXIT_CODE,)
    assert guard.checkpoints() == [128, 1664, 1736, 1744, 1752], "1760 is within the margin before the first raised loss (1764)"
    event, = events(tmp_path)
    assert (event["step"], event["first_collapsed_step"], event["attempt"], event["action"], event["resume_from"], event["set_aside"]) \
        == (1767, 1764, 1, "retry", 1752, [1760])
    assert (Path(event["set_aside_in"]) / "checkpoint-1760" / "trainer_state.json").is_file(), "moved, not deleted"
    assert len(event["last_losses"]) == 4 and event["limit"] == 2.0 and event["batch_shell_pid"] == 4242
    assert order == [("signal", 4242, signal.SIGTERM, [])], "the shell is told before the other ranks are let go"
    assert len(list((tmp_path / "collapse_guard").glob("done_*_1767"))) == 1


def test_the_checkpoint_saved_one_step_before_the_first_raised_loss_goes_aside(tmp_path):
    # A checkpoint of step n holds the weights that gave the loss of step n + 1.
    guard = Guard(tmp_path, GuardSettings(margin=0))
    for number in (1752, 1760, 1762, 1763, 1764):
        (tmp_path / f"checkpoint-{number}").mkdir()
    guard.trip = Trip(step=1767, reason="the loss jumped and stayed up", first_step=1764, window=(7.0,) * 4, lowest=7.0, median=0.1, limit=2.0)
    plan = guard.plan()
    assert (plan["cutoff"], plan["aside"], plan["resume_from"]) == (1762, [1763, 1764], 1762)


def test_a_second_collapse_at_the_same_place_goes_further_back_and_a_third_ends_as_a_failure(tmp_path):
    sent = []
    send = lambda pid, sig: sent.append(pid)
    with pytest.raises(Left):
        guard_at(tmp_path, 1767, checkpoints=(1536, 1664, 1736, 1744, 1752, 1760)).finish(rank=0, exit_process=leave, find_shell=lambda: 7, send_signal=send)
    # The replay from 1752 wrote 1760 again and collapsed one step later than the first time.
    second = guard_at(tmp_path, 1767, checkpoints=(1760,))
    second.trip = Trip(step=1768, reason="the loss jumped and stayed up", first_step=1765, window=(7.0,) * 4, lowest=7.0, median=0.1, limit=2.0)
    with pytest.raises(Left):
        second.finish(rank=0, exit_process=leave, find_shell=lambda: 7, send_signal=send)
    assert second.checkpoints() == [1536, 1664], "everything after step 1765 - 2 - 4 - 64 went aside"
    # The replay from 1664 collapsed again.
    third = guard_at(tmp_path, 1767, checkpoints=(1736, 1744, 1752, 1760))
    with pytest.raises(Left) as left:
        third.finish(rank=0, exit_process=leave, find_shell=lambda: 7, send_signal=send)
    assert left.value.args == (EXIT_CODE,)
    got = [(e["step"], e["attempt"], e["action"], e["resume_from"], e["set_aside"]) for e in events(tmp_path)]
    assert got == [(1767, 1, "retry", 1752, [1760]), (1768, 2, "retry", 1664, [1736, 1744, 1752, 1760]), (1767, 3, "halt", 1752, [1760])]
    assert sent == [7, 7], "the third time no signal is sent: the batch script records a failure"
    assert "collapse number 3 at this place" in events(tmp_path)[-1]["note"]


def test_collapses_are_counted_by_place_over_the_whole_record_and_by_number_over_the_pass(tmp_path):
    folder = tmp_path / "collapse_guard"
    folder.mkdir()

    def recorded(steps):
        (folder / "events.jsonl").write_text("".join(json.dumps({"step": step, "attempt": 1}) + "\n" for step in steps) + "not json\n", encoding="utf-8")

    def plan_at(step):
        (tmp_path / "checkpoint-8").mkdir(exist_ok=True)
        guard = Guard(tmp_path, GuardSettings())
        guard.trip = Trip(step=step, reason="the loss jumped and stayed up", first_step=step - 3, window=(7.0,) * 4, lowest=7.0, median=0.1, limit=2.0)
        plan = guard.plan()
        return plan["attempt"], plan["action"]

    recorded([1767, 2400])
    assert plan_at(1770) == (2, "retry"), "the collapse elsewhere in between does not start the count again"
    assert plan_at(2433) == (1, "retry") and plan_at(2432) == (2, "retry"), "32 steps apart or less is the same place"
    recorded([1767, 2400, 1765])
    assert plan_at(1770) == (3, "halt")
    recorded([1000, 1100, 1200, 1300, 1400])
    assert plan_at(1500) == (1, "retry"), "the sixth collapse of a pass is still replayed"
    recorded([1000, 1100, 1200, 1300, 1400, 1500])
    assert plan_at(1600) == (1, "halt"), "the seventh is for a person, wherever it is"


def test_without_a_batch_shell_or_a_checkpoint_to_replay_from_the_exit_is_a_failure(tmp_path):
    sent = []
    with pytest.raises(Left):
        guard_at(tmp_path / "a", 1767, checkpoints=(1752, 1760)).finish(rank=0, exit_process=leave, find_shell=lambda: None, send_signal=lambda *a: sent.append(a))
    event, = events(tmp_path / "a")
    assert event["action"] == "halt" and "no batch shell" in event["note"] and event["set_aside"] == [1760] and sent == []
    with pytest.raises(Left):
        guard_at(tmp_path / "b", 1767, checkpoints=(1760, 1768)).finish(rank=0, exit_process=leave, find_shell=lambda: 9, send_signal=lambda *a: sent.append(a))
    event, = events(tmp_path / "b")
    assert event["action"] == "halt" and "no checkpoint is left" in event["note"] and event["set_aside"] == [1760, 1768] and sent == []


def test_the_newest_checkpoint_goes_aside_first_and_one_that_cannot_be_moved_ends_the_stint_as_a_failure(tmp_path):
    guard = guard_at(tmp_path, 1767, checkpoints=(1752, 1760, 1768, 1776))
    real, asked, sent = os.rename, [], []

    def rename(source, target):
        asked.append(Path(source).name)
        if Path(source).name == "checkpoint-1768":
            raise PermissionError("held open")
        real(source, target)

    with patch.object(collapse_guard.os, "rename", rename), pytest.raises(Left):
        guard.finish(rank=0, exit_process=leave, find_shell=lambda: 9, send_signal=lambda *a: sent.append(a))
    assert asked == ["checkpoint-1776", "checkpoint-1768", "checkpoint-1760"]
    event, = events(tmp_path)
    assert event["action"] == "halt" and "checkpoint-1768: PermissionError" in event["note"] and event["set_aside"] == [1760, 1776] and sent == []


def test_whatever_goes_wrong_in_rank_zeros_work_the_process_still_ends(tmp_path):
    def broken():
        raise RuntimeError("no /proc here")

    sent = []
    with pytest.raises(Left) as left:
        guard_at(tmp_path / "a", 1767, checkpoints=(1752, 1760)).finish(rank=0, exit_process=leave, find_shell=broken, send_signal=lambda *a: sent.append(a))
    event, = events(tmp_path / "a")
    assert left.value.args == (EXIT_CODE,) and sent == [] and event["action"] == "halt" and "RuntimeError: no /proc here" in event["note"]
    # The record itself cannot be written: the collapsed checkpoint is aside all the same, and the process ends.
    guard = guard_at(tmp_path / "b", 1767, checkpoints=(1752, 1760))
    (tmp_path / "b" / "collapse_guard" / "events.jsonl").mkdir(parents=True)
    with pytest.raises(Left) as left:
        guard.finish(rank=0, exit_process=leave, find_shell=lambda: 9, send_signal=lambda *a: sent.append(a))
    assert left.value.args == (EXIT_CODE,) and sent == [] and guard.checkpoints() == [1752]


def test_a_step_that_is_not_finite_sets_aside_from_before_it_and_is_recorded_in_plain_json(tmp_path):
    for name, loss, gradient, reason in (("gradient", 0.0, float("nan"), "the gradient norm is not finite"),
                                         ("loss", float("nan"), None, "the loss is not finite")):
        guard = guard_at(tmp_path / name, 1700, checkpoints=(1680, 1688, 1696))
        assert guard.trip is None
        guard.observe(1701, loss, gradient)
        with pytest.raises(Left):
            guard.finish(rank=0, exit_process=leave, find_shell=lambda: 3, send_signal=lambda *a: None)
        event, = events(tmp_path / name)
        assert (event["reason"], event["limit"], event["set_aside"], event["resume_from"]) == (reason, None, [1696], 1688)
        assert event["last_losses"][-1] == ("nan" if name == "loss" else 0.0)
        json.loads(json.dumps(event, allow_nan=False))   # nothing in the record that a strict reader would refuse


def test_the_other_ranks_wait_for_rank_zero_before_they_leave(tmp_path):
    guard = guard_at(tmp_path, 1767)
    done = tmp_path / "collapse_guard" / f"done_{collapse_guard._run_tag()}_1767"
    threading.Timer(0.6, lambda: (done.parent.mkdir(exist_ok=True), done.write_text("x"))).start()
    started = time.monotonic()
    with pytest.raises(Left) as left:
        guard.finish(rank=1, exit_process=leave, wait_seconds=20.0)
    assert left.value.args == (EXIT_CODE,) and 0.5 <= time.monotonic() - started < 10.0
    assert not (tmp_path / "collapse_guard" / "events.jsonl").exists(), "only rank 0 writes"
    started = time.monotonic()
    with pytest.raises(Left):
        guard_at(tmp_path / "alone", 1767).finish(rank=1, exit_process=leave, wait_seconds=0.3)
    assert time.monotonic() - started < 5.0, "and they do not wait for ever"


def test_the_batch_shell_is_found_among_the_ancestors(tmp_path):
    def process(root, pid, name, parent, command):
        (root / str(pid)).mkdir(parents=True)
        (root / str(pid) / "stat").write_text(f"{pid} ({name}) S {parent} {pid} {pid} 0 -1 4194304", encoding="utf-8")
        (root / str(pid) / "cmdline").write_bytes(b"\0".join(part.encode() for part in command) + b"\0")

    named = tmp_path / "named"
    process(named, 300, "pt_main_thread", 200, ["python", "train_sft.py"])
    process(named, 200, "python (torchrun) x", 100, ["python", "/env/bin/torchrun", "--standalone", "train_sft.py"])
    process(named, 100, "slurm_script", 50, ["/usr/bin/bash", "/var/spool/slurmd/job28054837/slurm_script"])
    process(named, 50, "slurmstepd", 1, ["slurmstepd: [28054837.batch]"])
    assert batch_shell_pid(proc=named, start=300) == 100
    assert batch_shell_pid(proc=named, start=300, depth=1) is None
    assert batch_shell_pid(proc=tmp_path / "missing", start=300) is None
    # A batch script under another name: the process that slurmstepd started.
    other = tmp_path / "other"
    process(other, 300, "python", 200, ["python", "train_sft.py"])
    process(other, 200, "python", 100, ["python", "torchrun"])
    process(other, 100, "bash", 50, ["/bin/bash", "/tmp/job.sh"])
    process(other, 50, "slurmstepd", 1, ["slurmstepd: [1.batch]"])
    assert batch_shell_pid(proc=other, start=300) == 100
    # No batch system above: nothing to signal.
    plain = tmp_path / "plain"
    process(plain, 300, "python", 200, ["python", "train_sft.py"])
    process(plain, 200, "bash", 1, ["bash"])
    assert batch_shell_pid(proc=plain, start=300) is None


def test_the_trainer_start_ends_a_collapsed_stint_before_anything_is_written_from_it():
    source = inspect.getsource(research_cli.run_research_training)
    install, train, finish, save = (source.index(text) for text in (
        "collapse_guard = install_collapse_guard(trainer, output_dir=output_dir)", "result = trainer.train(**train_kwargs)",
        "collapse_guard.finish(rank=rank)", "trainer.save_state()"))
    assert install < train < finish < save
    assert research_cli.install_collapse_guard is collapse_guard.install


# ---- on a real trainer (where torch and transformers are installed) ---------------------------------------------------

def real_run(out: Path, table, max_steps: int, resume: Path | None = None, weight_loss: bool = False):
    """A real Trainer on a toy model whose training loss follows `table(step)`: two micro-batches a step, a log at
    every step, a save every 8, a validation every 16, as the cell has them."""
    import torch
    from torch import nn
    from transformers import Trainer, TrainingArguments

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))
            self.register_buffer("calls", torch.zeros((), dtype=torch.long))   # saved, so a resumed run goes on in the table

        def forward(self, x=None, labels=None):
            value = 0.25
            if self.training:
                value = table(int(self.calls.item()) // 2 + 1)
                self.calls += 1
            loss = self.w.sum() * value if weight_loss else self.w.sum() * 0.0 + torch.tensor(float(value))
            return {"loss": loss, "logits": torch.zeros(x.shape[0], 1)}

    class Rows(torch.utils.data.Dataset):
        def __len__(self):
            return 4000

        def __getitem__(self, index):
            return {"x": torch.zeros(1), "labels": torch.zeros(1)}

    arguments = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=1, per_device_eval_batch_size=4, gradient_accumulation_steps=2,
        max_steps=max_steps, logging_steps=1, save_steps=8, eval_strategy="steps", eval_steps=16, save_strategy="steps",
        report_to=[], use_cpu=True, disable_tqdm=True, save_safetensors=False, seed=1, learning_rate=1e-6)
    trainer = Trainer(model=Toy(), args=arguments, train_dataset=Rows(), eval_dataset=torch.utils.data.Subset(Rows(), range(8)))
    with patch.dict(os.environ, {GUARD_ENV: "1"}):
        guard = collapse_guard.install(trainer, output_dir=out)
    trainer.train(**({"resume_from_checkpoint": str(resume)} if resume else {}))
    return trainer, guard


@pytest.mark.skipif(not HAS_TRAINER, reason="needs torch and transformers")
def test_on_a_real_trainer_a_collapse_found_on_a_save_and_validation_step_writes_neither_and_a_replay_finds_it_again(tmp_path):
    table = lambda step: 0.1 if step < 93 else 6.0   # the fourth raised step, 96, is a save step and a validation step
    trainer, guard = real_run(tmp_path, table, max_steps=200)
    assert trainer.state.global_step == 96 and (guard.trip.step, guard.trip.first_step) == (96, 93)
    assert guard.checkpoints() == list(range(8, 96, 8)), "no checkpoint of step 96"
    assert [row["step"] for row in trainer.state.log_history if "eval_loss" in row] == [16, 32, 48, 64, 80], "no validation at step 96"
    event = guard.set_aside_and_record(find_shell=lambda: 4242)
    assert (event["attempt"], event["action"], event["set_aside"], event["resume_from"]) == (1, "retry", [88], 80)
    # The next start resumes from the newest checkpoint left, with its log restored, and meets the same collapse.
    trainer, again = real_run(tmp_path, table, max_steps=200, resume=tmp_path / "checkpoint-80")
    assert trainer.state.global_step == 96 and (again.trip.step, again.trip.first_step) == (96, 93)
    assert again.checkpoints() == list(range(8, 96, 8)), "88 was written again by the replay, 96 was not"
    plan = again.plan()
    assert (plan["attempt"], plan["action"], plan["aside"], plan["resume_from"]) == (2, "retry", [24, 32, 40, 48, 56, 64, 72, 80, 88], 16)


@pytest.mark.skipif(not HAS_TRAINER, reason="needs torch and transformers")
def test_on_a_real_trainer_weights_that_stop_being_finite_end_the_stint_at_that_step(tmp_path):
    # One loss that is not finite at step 70 poisons the weight; the trainer logs that step's loss as 0.0.
    trainer, guard = real_run(tmp_path, lambda step: float("nan") if step == 70 else 0.1, max_steps=96, weight_loss=True)
    record = [row for row in trainer.state.log_history if row.get("step") == 70 and "loss" in row][0]
    assert trainer.state.global_step == 70 and guard.trip.step == 70
    assert guard.trip.reason in ("the gradient norm is not finite", "the loss is not finite"), "by the trainer's version"
    assert guard.checkpoints() == list(range(8, 72, 8)), "nothing was saved from the weights that are not finite"
    assert record["grad_norm"] != record["grad_norm"], "the record's gradient norm shows it whatever the loss reads"
    plan = guard.plan()
    assert (plan["cutoff"], plan["aside"], plan["resume_from"]) == (64, [], 64)


# ---- under a real shell (Linux) ---------------------------------------------------------------------------------------

STAGE = r"""
#!/usr/bin/env bash
# The part of the cell's stage_train.sbatch that runs the trainer and reads its exit, in its shape: samplers in the
# background, the traps, a function with locals and a command substitution before the launcher, set +e around it.
set -euo pipefail
( set +e; while true; do sleep 1; done ) &
MEM_SAMPLER_PID=$!
sleep 600 &
GPU_SAMPLER_PID=$!
PREEMPTING=0
stage_cleanup() {
  [[ -n "${GPU_SAMPLER_PID:-}" ]] && kill "$GPU_SAMPLER_PID" 2>/dev/null || true
  [[ -n "${MEM_SAMPLER_PID:-}" ]] && kill "$MEM_SAMPLER_PID" 2>/dev/null || true
}
on_preempt_signal() {
  PREEMPTING=1
  echo "trap launcher_finished=$([[ -e $HERE/launcher.finished ]] && echo yes || echo no)" >> "$HERE/stage.log"
  stage_cleanup
  exit 143
}
trap stage_cleanup EXIT
trap on_preempt_signal TERM INT USR1
record_fatal_failure() { echo "trainer_exited_nonzero $2" > "$HERE/training.failed"; }
run_trainer() {
  local target_dir=$1 visible_gpus=0
  shift 1
  visible_gpus=$(printf 'a\nb\n' | grep -c . || true)
  if (( visible_gpus < 2 )); then
    return 2
  fi
  "$PY" "$HERE/launcher.py" "$target_dir" "$@"
}
rm -f "$HERE/launcher.finished"
if [[ ! -s "$OUT/lora/adapter_model.safetensors" ]]; then
  resume_args=()
  checkpoint_path=$(printf '%s\n' "$OUT/checkpoint-200")
  if [[ -n "$checkpoint_path" ]]; then
    resume_args+=(--resume-from-checkpoint "$checkpoint_path")
  fi
  set +e
  run_trainer "$OUT" "${resume_args[@]}"
  train_rc=$?
  set -e
  if (( train_rc != 0 )); then
    sleep 2
    if (( PREEMPTING == 0 && train_rc < 128 )); then
      record_fatal_failure "trainer_exited_nonzero" "$train_rc"
    fi
    exit "$train_rc"
  fi
fi
echo complete > "$HERE/training.done"
"""

LAUNCHER = r"""
import os, signal, subprocess, sys, time
from pathlib import Path
# torchrun: one worker for each rank, each in a session of its own.  At the first failed worker the others get
# TERM; the launcher closes down for a while after the workers are gone, then exits 1.
here = Path(sys.argv[0]).parent
workers = [subprocess.Popen([sys.executable, str(here / "worker.py"), sys.argv[1], str(rank)], start_new_session=True) for rank in (0, 1)]
failed = False
while any(worker.poll() is None for worker in workers) and not failed:
    time.sleep(0.1)
    failed = any(worker.poll() not in (None, 0) for worker in workers)
for worker in workers:
    if worker.poll() is None:
        os.killpg(worker.pid, signal.SIGTERM)
codes = [worker.wait() for worker in workers]
time.sleep(2.0)
(here / "launcher.finished").write_text("x")
sys.exit(1 if any(codes) else 0)
"""

WORKER = r"""
import sys
from pathlib import Path
from psse_env.sft.collapse_guard import Guard, GuardSettings
out, rank = Path(sys.argv[1]), int(sys.argv[2])
guard = Guard(out, GuardSettings())
guard.seed({"step": step, "loss": 0.1, "grad_norm": 30.0} for step in range(1, 201))
for step in range(201, 209):
    if guard.observe(step, 6.0, 500.0) is not None:
        break
assert guard.trip is not None and guard.trip.step == 204
guard.finish(rank=rank, wait_seconds=30.0)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="signals to a batch shell: Linux")
def test_under_a_real_shell_a_collapse_ends_the_link_through_the_trap_and_a_third_as_a_failure(tmp_path):
    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "stage.sh").write_text(STAGE.lstrip(), encoding="utf-8")
    (tmp_path / "launcher.py").write_text(textwrap.dedent(LAUNCHER), encoding="utf-8")
    (tmp_path / "worker.py").write_text(textwrap.dedent(WORKER), encoding="utf-8")
    out = tmp_path / "training"
    environment = {**os.environ, "PY": sys.executable, "HERE": str(tmp_path), "OUT": str(out), "PYTHONPATH": str(repo),
                   GUARD_ENV + "_SHELL": "stage.sh", "SLURM_JOB_ID": "777"}
    statuses = []
    for attempt in (1, 2, 3):
        for step in (120, 176, 184, 192, 200):
            (out / f"checkpoint-{step}").mkdir(parents=True, exist_ok=True)
        done = subprocess.run(["bash", str(tmp_path / "stage.sh")], env=environment, capture_output=True, text=True, timeout=120)
        statuses.append((done.returncode, (tmp_path / "training.failed").exists(), (tmp_path / "training.done").exists()))
        assert "[collapse guard] step 204" in done.stdout, done.stdout + done.stderr
    assert statuses == [(143, False, False), (143, False, False), (1, True, False)]
    # The trap ran both times only after the launcher had closed down: nothing of the job was left behind it.
    assert (tmp_path / "stage.log").read_text(encoding="utf-8").splitlines() == ["trap launcher_finished=yes"] * 2
    got = [(e["attempt"], e["action"], e["resume_from"], e["set_aside"]) for e in events(out)]
    assert got == [(1, "retry", 192, [200]), (2, "retry", 120, [176, 184, 192, 200]), (3, "halt", 192, [200])]
