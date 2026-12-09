"""Exercise the privileged offline boundary, including order and resume checks."""
import hashlib
import json
from pathlib import Path
import random

import pytest

from psse_env.rl.integrity import IntegrityError
from research.minimal_env import historical_pool as hp, rl_train as rt, truth_sequences


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


@pytest.fixture
def historical(tmp_path, monkeypatch):
    limits = dict(max_input_tokens=32768, max_new_tokens=256)
    monkeypatch.setattr(rt, "apply_prompt_limits", lambda cfg: limits)
    ids = [f"k{i:04}" for i in reversed(range(2093))]
    suite = [dict(execution=dict(scenario_id=k)) for k in ["other", *ids]]
    training = write(tmp_path / "train.json", suite)
    development = write(tmp_path / "dev.json", [dict(execution=dict(scenario_id="heldout"))])
    demonstration = dict(actions=[["finish", {"outcome": "resolved"}]], **{"class": "private"})
    sequences = write(tmp_path / "sequences.json", dict(
        contract=truth_sequences.SEQUENCES_CONTRACT, cases={k: demonstration for k in sorted(ids)}
    ))
    history = tmp_path / "B"
    cfg = rt.MinimalRLConfig(
        output_dir=str(history), training_suite=str(training), development_suite=str(development),
        initial_adapter=str(tmp_path / "adapter"), seed=20261202,
        focus=dict(truth_sequences=str(sequences), evaluation=str(tmp_path),
                   failed_per_iteration=16, solved_per_iteration=16, demonstration_weight=0.0),
    )
    settings = dict(rt.environment_record(cfg), load_in_4bit=cfg.load_in_4bit, **limits)
    write(tmp_path / "evaluation.json", dict(
        settings=settings, adapter=cfg.initial_adapter,
        episodes=list(reversed([dict(scenario_id=k, solved=i >= 309) for i, k in enumerate(ids)]))
    ))
    order = [ids[:309], ids[309:]]
    for j, group in enumerate(order):
        random.Random(cfg.seed + j).shuffle(group)
    for i in range(6):
        write(history / f"iteration_{i:03d}" / "roots.json",
              [key for group in order for key in group[16*i:16*(i+1)]])
    return cfg, history, tmp_path / "pool.json", ids, {x["execution"]["scenario_id"]: x for x in suite}


def test_export_and_load(historical, monkeypatch):
    cfg, history, path, ids, cases = historical
    result = hp.export(cfg, history, path)
    assert hp.export(cfg, history, path) == result
    assert result["matching_rounds"] == 6
    assert json.loads(path.read_bytes()) == {"failed": ids[:309], "solved": ids[309:]}
    assert result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    from types import SimpleNamespace

    settings = SimpleNamespace(historical_pool=path, historical_pool_sha256=result["sha256"],
                               low_per_iteration=16, high_per_iteration=16)
    for i in range(6):
        draw, counts = hp.draw_historical(settings, cases, cfg.seed, i)
        assert [rt.scenario_root(x) for x in draw] == json.loads(
            (history / f"iteration_{i:03d}" / "roots.json").read_text()
        )
        assert counts["eligible"] == 2093
    with monkeypatch.context() as runtime:
        runtime.setattr(rt, "focus_cases", lambda *a: pytest.fail("runtime opened legacy data"))
        failed, solved = hp.read_pool(path, result["sha256"], cases)
    assert failed + solved == [cases[k] for k in ids]
    with pytest.raises(IntegrityError, match="checksum"):
        hp.read_pool(path, "0" * 64, cases)
    write(path, {"different": True})
    with pytest.raises(IntegrityError, match="replace"):
        hp.export(cfg, history, path)
    assert json.loads(path.read_bytes()) == {"different": True}


def test_reject_wrong_order_and_ambiguous_evaluation(historical):
    cfg, history, path, _, _ = historical
    last = history / "iteration_005/roots.json"
    write(last, json.loads(last.read_bytes())[::-1])
    with pytest.raises(IntegrityError, match="order"):
        hp.export(cfg, history, path)
    ev = path.parent / "evaluation.json"
    data = json.loads(ev.read_bytes())
    data["episodes"][0]["solved"] = "False"
    write(ev, data)
    with pytest.raises(IntegrityError, match="boolean"):
        hp.export(cfg, history, path)
    write(Path(cfg.development_suite), json.loads(Path(cfg.training_suite).read_bytes())[:1])
    with pytest.raises(IntegrityError, match="overlap"):
        hp.export(cfg, history, path)
    assert not path.exists()


def test_runtime_rejects_bad_ids_and_extra_labels(historical):
    _, _, path, ids, cases = historical
    failed, solved = ids[:309], ids[309:]
    for obj in (
        dict(failed=failed, solved=solved, actions=[]),
        dict(failed=failed[1:], solved=solved),
        dict(failed=[solved[0], *failed[1:]], solved=solved),
        dict(failed=["absent", *failed[1:]], solved=solved),
        dict(failed=[{"truth": True}, *failed[1:]], solved=solved),
    ):
        write(path, obj)
        with pytest.raises(IntegrityError):
            hp.read_pool(path, hashlib.sha256(path.read_bytes()).hexdigest(), cases)
    path.write_text('{"failed": [], "failed": [], "solved": []}', encoding="utf-8")
    with pytest.raises(IntegrityError, match="duplicate JSON"):
        hp.read_pool(path, hashlib.sha256(path.read_bytes()).hexdigest(), cases)
