"""The full-spectrum RL arm on adaptive rollout allocation (``research/hpc/v2_alloc_20261226``; README.md beside this file).

One run of the RL driver (``research.minimal_env.rl_train``) under ``minimal_env_v2`` from a supervised adapter of
that contract.  Every round draws one training case of each of the 32 error classes, screens it with four sampled
episodes, tops up the cases the screen does not solve every time to eight, and updates on the groups whose returns
differ.  Three arms differ in one block:

``forks``
    The cases none of whose samples is solved are forked: the adapter's greedy episode, every other tool forced
    once at every state, the episode continued.  A state gives one supervised row when a branch there ends
    repaired and declared (a return of at least the rule's solved line) and returns more than going on can still
    reach; the row is weighted by that margin (``psse_env.minimal.forks``).  A case no branch repairs gives none.
``looks``
    The same cases and the same rows, but only looks are forced (``inspect``: the one the policy writes, and the
    looks at the phasors and at the spectra given whole).
``plain``
    No forks: the allocation alone.

Commands (``--home`` or ``V2AL_HOME`` names the run's folder; the cluster's is ``/scratch/yx3882/v2_alloc_20261226``):

    python arm.py roster --suite TRAIN_SUITE --selection selection_cases.json --dev DEV_SUITE --out DATA
        (data building, on the machine that holds the training suite)  The training cases RL may use, a fixed
        number from every class, written as a small suite folder with a record of what was chosen.
    python arm.py pin --adapter ADAPTER --name NAME [--baseline-from EVALUATION]
        Copy the starting adapter into the run's folder, write the arms' configs and the record that binds them.
    python arm.py check ARM | status ARM | phase ARM OP [--shard i/n] | report ARM
    python arm.py forks ARM ITERATION | branches ARM ITERATION | adapter ARM LABEL

Nothing here reads a case's truth except ``roster`` (which counts, for its record only, how many chosen cases the
true diagnosis repairs) and ``forks`` (the offline read of the fork audit).  The driver's phases read what the
driver reads: observations, calls, sampling records and scalar returns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CELL = "v2_alloc_20261226"
HOME_ENV = "V2AL_HOME"
DEFAULT_HOME = f"/scratch/yx3882/{CELL}"
SEED = 20261226
#: Training cases of every class in the roster: one is drawn a round, so this many rounds pass before a case repeats.
PER_CLASS = 16
ARMS = ("forks", "looks", "plain")
ROSTER_CONTRACT = "v2_alloc_roster_v1"
ANCHOR_CONTRACT = "v2_alloc_anchor_v1"
#: The files of a PEFT adapter folder the run needs, and the ones it takes along when they are there.
ADAPTER_REQUIRED = ("adapter_config.json", "adapter_model.safetensors")
ADAPTER_OPTIONAL = ("chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
#: Where the cluster already holds what the run reads in place (the 767 development cases and their reference).
#: ``V2AL_DEV_SUITE`` names another copy of the suite (a dry run of the check stage on another machine).
DEV_SUITE = os.environ.get("V2AL_DEV_SUITE") or "/scratch/yx3882/minimal_v2_sft_20261207/data/suites/dev"
DEV_REFERENCE = "research/hpc/minimal_v2_sft_20261207/dev_reference.json"

#: The rule: one case of every error class a round; a screen of four; a case the screen does not solve every time
#: to eight; policy rows from the groups whose returns differ by 0.2 or more; plain GRPO's baseline.
#: No second rung: a case no sample of eight solved goes to the forks, which cost less than the rows of eight
#: more samples and reach calls the sampling does not make (README, "Why the ladder ends at eight").
ALLOCATION: dict[str, Any] = {
    "strata": {"key": "compound_class", "per_stratum": 1}, "initial_samples": 4, "solved_return": 0.55,
    "mixed_samples": 8, "unsolved_samples": [8], "stuck_distinct": 0, "update_min_spread": 0.2, "baseline": "group",
}
#: The one-step forks of the first contract's fork arm (``research/hpc/minimal_rl_20261128/rl_stage_c1_from_sft.json``),
#: with a floor on the return of the branch a row teaches (``min_target_return``), set at the line the rule calls
#: solved.  Without it a forked case no branch repairs still gives rows: its best branch is to declare it
#: unresolved at once, and these are the cases the arm forks.  The smoke of 2026-12-26 found that and nothing
#: else (README, section 11), so a row now needs a branch that ends repaired and declared.  The floor reads the
#: scalar return alone, as the rule's own line does; the search is the same and so is its cost.
FORKS: dict[str, Any] = {
    "enabled": True, "weight": 1.0, "min_gain": 0.1, "argument_samples": 0, "own_tool_samples": 0,
    "state_beam_size": 0, "tool_beam_size": 1, "stop_on_refused_call": True, "ignore_noop_inspect": True,
    "max_consecutive_refused_states": 1, "skip_unbeatable_cases": True,
    "min_target_return": ALLOCATION["solved_return"],
}
#: How that arm's update read its supervised rows: one weight per case of the step, the per-row bound scaled by
#: the row's weight, the KL penalty on them too, and no push once the call's probability is over 0.75.
SUPERVISED: dict[str, Any] = {
    "supervised_normalization": "groups", "scale_supervised_row_bound": True, "kl_on_supervised": True,
    "supervised_max_seq_logprob": -0.287682,
}
#: The sampled rows' update, as the second contract's GRPO arm ran it (G0 of ``v2_probe_20261214``), with the
#: gradient log on: one step while the optimizer is new, eight a round after that.
UPDATE: dict[str, Any] = {
    "learning_rate": 1.5e-05, "beta_kl": 0.04, "optimizer_steps": 8, "fresh_optimizer_steps": 1, "carry_optimizer": True,
    "chunk_by": "group", "clip_ratio": 0.2, "dual_clip_ratio": 3.0, "clip_reference": "sampler",
    "first_step_baseline": "own", "loss_normalization": "dapo", "max_grad_norm": 1.0, "max_row_grad_norm": 1.0,
    "max_on_policy_log_ratio": 0.2, "gradient_log": True,
}
ROWS: dict[str, Any] = {
    "require_complete_groups": True, "reject_truncated_prompts": True, "require_prompt_digest": True,
    "require_sampling_records": True, "preservation": "one", "preservation_multiplicity": "group",
    "preservation_max_groups": 24, "merge_shared_steps": True,
}
#: What a smoke changes of its arm's config: its size alone.
SMOKE: dict[str, Any] = {
    "samples_per_root": 2, "development_limit": 4, "evaluate_every": 1, "baseline_evaluation": False,
    "allocation": {"strata": {}, "cases_per_iteration": 4, "initial_samples": 2, "mixed_samples": 4, "unsolved_samples": [4]},
}
#: And of an arm with forks, one thing more: a case is forked at its first state only.  The first smoke of
#: ``forks`` (2026-12-26, an RTX PRO 6000 with two workers) ran out of its time inside the forks of its four
#: cases: one was searched whole (3 states, 29 minutes of one worker) and two were cut off after 61 and 38
#: minutes.  A case's first state took 12 to 17 minutes of one worker there (13 branches), so one state a case
#: is about an hour of one worker for the four, however long their episodes are.  What the bound leaves out of
#: a smoke is the replay of the calls before a later state; that smoke ran 94 such branches, none of them drifted.
SMOKE_FORKS: dict[str, Any] = {"fork_max_states": 1}


def require(condition: Any, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def seal(path: Path, value: Any) -> None:
    """Write ``value`` once; a file that is there must already hold it."""
    if path.exists():
        require(read(path) == json.loads(json.dumps(value)), f"{path} was written for other inputs: it is not replaced")
        return
    write(path, value)


def home_of(value: str | Path | None) -> Path:
    return Path(value or os.environ.get(HOME_ENV) or DEFAULT_HOME).resolve()


# ------------------------------------------------------------------ the roster (data building)


def case_id(case: Mapping[str, Any]) -> str:
    return str(case["execution"]["scenario_id"])


def fingerprints(case: Mapping[str, Any]) -> tuple[str, str]:
    """What tells two cases apart beyond their ids: the physical fingerprint its builder recorded, and its readings."""
    physical = str((case.get("grouping") or {}).get("physical_root_fingerprint") or "")
    readings = hashlib.sha256(json.dumps(case["execution"].get("measurements"), sort_keys=True, allow_nan=False,
                                         default=str).encode("utf-8")).hexdigest()
    return physical, readings


def build_roster(suite: Path, selection: Path, out: Path, *, dev: Path | None = None, per_class: int = PER_CLASS,
                 seed: int = SEED) -> dict[str, Any]:
    """Choose ``per_class`` training cases of every class of ``suite`` and write them as a suite folder under ``out``.

    ``selection`` is the supervised pass's ``selection_cases.json``: only its ``train`` cases are eligible, so no
    case the pass held out for validation is ever sampled.  Within a class the eligible cases are sorted by id and
    walked in one permutation seeded by ``seed`` and the class's name: the choice reads no outcome of any model.
    ``dev`` is the development suite: a chosen case must share no id, physical fingerprint or readings with it.
    Two chosen cases with one id are refused; two with one fingerprint or the same readings are counted in the
    record (``repeated_within_the_roster``; a repeat costs a round its variety, nothing else).
    """
    from research.minimal_env import suites

    chosen_by_pass = read(selection)
    train, held = set(chosen_by_pass["train"]), set(chosen_by_pass["validation"])
    require(train and not train & held, "the selection's train and validation cases overlap or are empty")
    files = suites.suite_files(suite)
    foreign: dict[str, set[str]] = {"ids": set(), "physical": set(), "readings": set()}
    if dev is not None:
        for case in suites.load_suite(dev):
            physical, readings = fingerprints(case)
            foreign["ids"].add(case_id(case))
            foreign["physical"].add(physical)
            foreign["readings"].add(readings)
    target = out / "train"
    require(not target.exists(), f"{target} is there already: a roster is built once")
    (target / "suite").mkdir(parents=True)
    record: dict[str, Any] = {"contract": ROSTER_CONTRACT, "seed": int(seed), "per_class": int(per_class), "classes": {},
                              "source": {"suite": str(suite), "selection": str(selection), "selection_sha256": sha(selection),
                                         "suite_manifest_sha256": (sha(suite / "manifest.json") if (suite / "manifest.json").is_file() else None),
                                         "development_suite": None if dev is None else str(dev)},
                              "selection_cases": {"train": len(train), "validation": len(held)}}
    seen: dict[str, set[str]] = {"ids": set(), "physical": set(), "readings": set()}
    repeated = {"physical": 0, "readings": 0}
    sums: list[str] = []
    for name, path in files:
        cases = json.loads(path.read_text(encoding="utf-8"))
        unknown = [case_id(case) for case in cases if case_id(case) not in train and case_id(case) not in held]
        require(not unknown, f"class {name}: {len(unknown)} cases are in neither part of the selection (first: {unknown[:1]})")
        eligible = sorted((case for case in cases if case_id(case) in train), key=case_id)
        require(len(eligible) >= per_class, f"class {name} has {len(eligible)} training cases, the roster takes {per_class}")
        order = list(range(len(eligible)))
        random.Random(f"{int(seed)}:{name}").shuffle(order)
        picked = [eligible[index] for index in order[: int(per_class)]]
        for case in picked:
            physical, readings = fingerprints(case)
            for kind, value in (("ids", case_id(case)), ("physical", physical), ("readings", readings)):
                require(value not in foreign[kind], f"{case_id(case)} shares its {kind} with a development case")
                if value in seen[kind] and value:
                    require(kind != "ids", f"{case_id(case)} is chosen twice")
                    repeated[kind] += 1
                seen[kind].add(value)
        written = target / "suite" / f"{name}.json"
        written.write_text(json.dumps(picked, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        sums.append(f"{sha(written)}  train/suite/{name}.json")
        solvable = [bool((((case.get("audit") or {}).get("compound") or {}).get("truth_pass") or {}).get("solved")) for case in picked]
        record["classes"][name] = {
            "cases": [case_id(case) for case in picked], "eligible": len(eligible), "held_out": len(cases) - len(eligible),
            # Offline, for the reader: how many of the chosen cases the true diagnosis repairs.  Not a filter.
            "repaired_by_the_true_diagnosis": sum(solvable), "source_sha256": sha(path),
        }
    write(target / "manifest.json", {"contract": ROSTER_CONTRACT, "plan": {name: int(per_class) for name, _ in files},
                                     "split": "train", "roster_seed": int(seed)})
    sums.append(f"{sha(target / 'manifest.json')}  train/manifest.json")
    record["cases"] = sum(len(entry["cases"]) for entry in record["classes"].values())
    record["repaired_by_the_true_diagnosis"] = sum(entry["repaired_by_the_true_diagnosis"] for entry in record["classes"].values())
    record["repeated_within_the_roster"] = repeated
    record["disjoint_from_the_development_suite"] = None if dev is None else {"development_cases": len(foreign["ids"]), "checked": ["ids", "physical", "readings"]}
    write(out / "roster.json", record)
    sums.append(f"{sha(out / 'roster.json')}  roster.json")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    return record


def verify_data(data: Path) -> dict[str, Any]:
    """The roster's files against the digests written with them; returns the roster's record."""
    lines = (data / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    require(lines, "the data folder holds no digests")
    for line in lines:
        digest, name = line.split("  ", 1)
        require(sha(data / name) == digest, f"{name} is not the file the roster wrote")
    record = read(data / "roster.json")
    require(record.get("contract") == ROSTER_CONTRACT, "the data folder holds no roster of this cell")
    return record


# ------------------------------------------------------------------ the configs


def arm_config(home: Path, arm: str, *, adapter: Path, dev: str | Path = DEV_SUITE, reference: str | Path | None = None,
               baseline_from: str | Path | None = None, smoke: bool = False) -> dict[str, Any]:
    """The driver's config of one arm.  The arms differ in the forks alone; a smoke differs from its arm in size alone."""
    require(arm in ARMS, f"the arms are {ARMS}, got {arm!r}")
    reference = reference if reference is not None else REPO / DEV_REFERENCE
    allocation = dict(ALLOCATION)
    update = dict(UPDATE)
    forks: dict[str, Any] = {"enabled": False}
    if arm != "plain":
        forks = dict(FORKS)
        update.update(SUPERVISED)
        allocation["fork_unsolved"] = True
        if arm == "looks":
            allocation["fork_looks_only"] = True
    config: dict[str, Any] = {
        "output_dir": str(home / "out" / (f"smoke_{arm}" if smoke else arm)),
        "training_suite": str(home / "data" / "train"),
        "development_suite": str(dev), "reference": str(reference),
        "initial_adapter": str(adapter),
        "model_choice": "12b", "load_in_4bit": False, "local_files_only": True,
        "max_actions": 16, "table_versions": 2, "contract": "minimal_env_v2",
        "samples_per_root": int(ALLOCATION["initial_samples"]), "seed": SEED, "temperature": 1.0,
        "allocation": allocation,
        "max_length": 32768, "max_input_tokens": 32768,
        "advantage_method": "grpo", "advantage_scale": "none",
        "reward": {"repeat_tool_error": 0.05, "repeat_tool_error_cap": 1.0},
        "update": update, "rows": dict(ROWS), "update_checkpoint_rows": 8,
        "baseline_evaluation": True, "evaluate_every_iteration": True, "evaluate_every": 4,
        "stop_on_integrity_failure": True, "forks": forks,
    }
    if baseline_from is not None:
        config["baseline_from"] = str(baseline_from)
    if smoke:
        config.update({key: value for key, value in SMOKE.items() if key != "allocation"})
        config["allocation"] = {**allocation, **SMOKE["allocation"], **(SMOKE_FORKS if forks["enabled"] else {})}
        config["allocation"].pop("strata")
        config.pop("baseline_from", None)
    return config


def config_path(home: Path, arm: str, smoke: bool = False) -> Path:
    return home / "out" / (f"smoke_{arm}.json" if smoke else f"{arm}.json")


def adapter_digests(folder: Path) -> dict[str, str]:
    for name in ADAPTER_REQUIRED:
        require((folder / name).is_file(), f"{folder} holds no {name}: it is not an adapter folder")
    return {name: sha(folder / name) for name in (*ADAPTER_REQUIRED, *ADAPTER_OPTIONAL) if (folder / name).is_file()}


def pin(home: Path, *, adapter: Path, name: str, dev: str | Path = DEV_SUITE, reference: str | Path | None = None,
        baseline_from: str | Path | None = None) -> dict[str, Any]:
    """Bind a run: copy the starting adapter under ``home/frozen/name``, write every arm's config and the anchor.

    The adapter is copied because a supervised pass that is still running rotates its checkpoints away.  A run
    is bound once: a second call must name the same adapter, data and settings.
    """
    require(name and all(ch.isalnum() or ch in "-_." for ch in name), "the adapter's name is letters, digits, '-', '_' or '.'")
    roster = verify_data(home / "data")
    source = Path(adapter).resolve()
    found = adapter_digests(source)
    frozen = home / "frozen" / name
    frozen.mkdir(parents=True, exist_ok=True)
    for file_name, digest in found.items():
        target = frozen / file_name
        if target.is_file():
            require(sha(target) == digest, f"{target} is another adapter's file: choose another name")
            continue
        temporary = target.with_name(f".{file_name}.tmp-{os.getpid()}")
        shutil.copyfile(source / file_name, temporary)
        require(sha(temporary) == digest, f"{file_name} changed while it was copied")
        os.replace(temporary, target)
    state = source / "trainer_state.json"
    step = read(state).get("global_step") if state.is_file() else None
    configs: dict[str, str] = {}
    for arm in ARMS:
        for smoke in (False, True):
            payload = arm_config(home, arm, adapter=frozen, dev=dev, reference=reference, baseline_from=baseline_from, smoke=smoke)
            seal(config_path(home, arm, smoke), payload)
            configs[config_path(home, arm, smoke).name] = sha(config_path(home, arm, smoke))
    anchor = {
        "contract": ANCHOR_CONTRACT, "adapter": {"name": name, "source": str(source), "folder": str(frozen), "files": found,
                                                 "trainer_global_step": step},
        "data": {"sha256sums": sha(home / "data" / "SHA256SUMS"), "cases": roster["cases"], "per_class": roster["per_class"],
                 "roster_seed": roster["seed"]},
        "development_suite": str(dev), "configs": configs,
    }
    seal(home / "out" / "anchor.json", anchor)
    return anchor


def load_config(home: Path, arm: str, *, smoke: bool = False) -> Any:
    """An arm's config as the driver reads it, refused unless the anchor still binds it, the adapter and the data."""
    from research.minimal_env import rl_train as rt

    anchor = read(home / "out" / "anchor.json")
    require(anchor.get("contract") == ANCHOR_CONTRACT, "the run is not pinned")
    path = config_path(home, arm, smoke)
    require(sha(path) == anchor["configs"][path.name], f"{path.name} changed after the run was pinned")
    require(sha(home / "data" / "SHA256SUMS") == anchor["data"]["sha256sums"], "the roster changed after the run was pinned")
    frozen = Path(anchor["adapter"]["folder"])
    for name, digest in anchor["adapter"]["files"].items():
        if name in ADAPTER_REQUIRED:
            require(sha(frozen / name) == digest, f"the starting adapter's {name} changed after the run was pinned")
    config = rt.MinimalRLConfig.load(path)
    require(Path(config.initial_adapter) == frozen and config.contract == "minimal_env_v2", "the config is not this run's")
    return config


# ------------------------------------------------------------------ the run


def status(home: Path, arm: str, *, smoke: bool = False) -> str:
    from research.minimal_env import rl_train as rt

    manifest = rt.load_manifest(load_config(home, arm, smoke=smoke))
    return f"{manifest.iteration} {manifest.phase}"


def phase(home: Path, arm: str, operation: str, *, shard: str | None = None, smoke: bool = False) -> Any:
    """One phase of the run through the driver: a shard of it, or the unsharded call that closes it."""
    from research.minimal_env import rl_train as rt

    config = load_config(home, arm, smoke=smoke)
    manifest = rt.load_manifest(config)
    require(manifest.phase == operation, f"the run is at {manifest.iteration} {manifest.phase}, not at {operation}")
    return rt.run_phase(config, operation, shard=rt.parse_shard(shard), progress=rt._print_progress)


def model_files(config: Any, *, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Where a process of this environment finds the base model: its config and its weights, in a folder or in the
    model cache's snapshot at the pinned revision.  The loader's own look-up, with nothing loaded.

    A job reads the cache its environment names.  Both smokes of 2026-12-26 ended at their first model load:
    that cache was not the one that holds the model, and no check before a card was asked for had looked.
    """
    from transformers.utils import cached_file

    source = str(config.base_model)
    options: dict[str, Any] = {"local_files_only": bool(config.local_files_only)}
    named = source
    if not Path(source).is_dir():
        options["revision"] = str(config.base_revision)
        cache = cache_dir or os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME") or "the library's default"
        named = f"{source} at {options['revision']} in the model cache {cache}"
    if cache_dir is not None:
        options["cache_dir"] = str(cache_dir)
    try:
        found = cached_file(source, "config.json", **options)
    except OSError as exc:
        raise RuntimeError(f"the base model is not where this job reads it: {named}") from exc
    require(found, f"the base model is not where this job reads it: {named}")
    folder = Path(found).parent
    architecture = read(found).get("model_type")
    require(architecture == config.architecture, f"{found} is a {architecture!r} model: the run's is {config.architecture!r}")
    weights = sorted(path.name for path in folder.glob("*.safetensors") if path.is_file())
    require(weights, f"no weights beside {found}")
    return {"model": source, "revision": options.get("revision"), "folder": str(folder), "weights": weights}


def check(home: Path, arm: str, *, smoke: bool = False, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """The driver's own check of the arm, and the base model's files where this environment reads them
    (``cache_dir`` names another model cache than the environment's: the tests' stand-in)."""
    from research.minimal_env import rl_train as rt

    verify_data(home / "data")
    config = load_config(home, arm, smoke=smoke)
    found = rt.check(config)
    require(found["environment"].get("contract") == "minimal_env_v2", "the run is not in the second contract")
    found["base_model_files"] = model_files(config, cache_dir=cache_dir)
    return found


def report(home: Path, arm: str, *, smoke: bool = False) -> list[dict[str, Any]]:
    """What every iteration's files say, in a few numbers each (``read_status.report`` on the arm's folder)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import read_status

    return read_status.report(load_config(home, arm, smoke=smoke).output_dir)


def adapter_of(home: Path, arm: str, label: str) -> Path:
    """The adapter a label names: ``baseline`` (the starting adapter) or an iteration's folder name."""
    config = load_config(home, arm)
    folder = Path(config.initial_adapter) if label == "baseline" else Path(config.output_dir) / label / "adapter"
    adapter_digests(folder)
    return folder


def branches_read(home: Path, arm: str, iteration: int, *, smoke: bool = False) -> dict[str, Any]:
    """Offline: the fork branches finished so far in an iteration, of whole cases and of cases under way: how many,
    by forced tool and by status, and how long they took.  It is what a smoke reads to say what a branch costs."""
    from research.minimal_env import allocation_training

    folder = allocation_training.fork_audit_dir(load_config(home, arm, smoke=smoke), iteration) / "branches"
    by_tool: Counter = Counter()
    by_status: Counter = Counter()
    seconds: list[float] = []
    policy_seconds = 0.0
    cases = 0
    for case in sorted(folder.glob("*")):
        cases += 1
        for path in sorted(case.glob("*.json")):
            branch = read(path)["branch"]
            by_tool[str(branch.get("tool"))] += 1
            by_status[str(branch.get("status"))] += 1
            # An episode's clock: the whole branch (its replayed prefix included) and the part spent in the policy.
            clock = branch.get("seconds")
            if isinstance(clock, Mapping) and clock.get("episode") is not None:
                seconds.append(float(clock["episode"]))
                policy_seconds += float(clock.get("policy") or 0.0)
    ordered = sorted(seconds)
    return {"iteration": int(iteration), "cases_with_a_branch": cases, "branches": sum(by_tool.values()),
            "by_forced_tool": dict(sorted(by_tool.items())), "by_status": dict(sorted(by_status.items())),
            "branches_timed": len(ordered), "seconds_total": round(sum(ordered), 1),
            "seconds_in_the_policy": round(policy_seconds, 1),
            "seconds_median": ordered[len(ordered) // 2] if ordered else None,
            "seconds_longest": ordered[-1] if ordered else None}


def forks_read(home: Path, arm: str, iteration: int, *, smoke: bool = False) -> dict[str, Any]:
    """Offline: an iteration's forks read with the repaired flags of the audit copies (no update reads those)."""
    from research.minimal_env import allocation_training

    return allocation_training.fork_audit(load_config(home, arm, smoke=smoke), iteration)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", default=None, help=f"the run's folder (default: ${HOME_ENV}, else {DEFAULT_HOME})")
    commands = parser.add_subparsers(dest="command", required=True)
    roster = commands.add_parser("roster")
    roster.add_argument("--suite", required=True, type=Path)
    roster.add_argument("--selection", required=True, type=Path)
    roster.add_argument("--dev", type=Path, default=None)
    roster.add_argument("--out", required=True, type=Path)
    roster.add_argument("--per-class", type=int, default=PER_CLASS)
    roster.add_argument("--seed", type=int, default=SEED)
    pinned = commands.add_parser("pin")
    pinned.add_argument("--adapter", required=True, type=Path)
    pinned.add_argument("--name", required=True)
    pinned.add_argument("--dev", default=DEV_SUITE)
    pinned.add_argument("--reference", default=None)
    pinned.add_argument("--baseline-from", default=None)
    for name in ("check", "status", "report"):
        sub = commands.add_parser(name)
        sub.add_argument("arm", choices=ARMS)
        sub.add_argument("--smoke", action="store_true")
    run = commands.add_parser("phase")
    run.add_argument("arm", choices=ARMS)
    run.add_argument("operation", choices=("baseline", "rollout", "update", "evaluate"))
    run.add_argument("--shard", default=None)
    run.add_argument("--smoke", action="store_true")
    for name in ("forks", "branches"):
        sub = commands.add_parser(name)
        sub.add_argument("arm", choices=ARMS)
        sub.add_argument("iteration", type=int)
        sub.add_argument("--smoke", action="store_true")
    named = commands.add_parser("adapter")
    named.add_argument("arm", choices=ARMS)
    named.add_argument("label", help="baseline, or an iteration's folder name (iteration_003)")
    args = parser.parse_args(argv)
    if args.command == "roster":
        record = build_roster(args.suite, args.selection, args.out, dev=args.dev, per_class=args.per_class, seed=args.seed)
        print(json.dumps({key: record[key] for key in ("cases", "per_class", "seed", "repaired_by_the_true_diagnosis",
                                                       "selection_cases", "repeated_within_the_roster",
                                                       "disjoint_from_the_development_suite")}, indent=1))
        return 0
    home = home_of(args.home)
    if args.command == "pin":
        print(json.dumps(pin(home, adapter=args.adapter, name=args.name, dev=args.dev, reference=args.reference,
                             baseline_from=args.baseline_from), indent=1))
    elif args.command == "check":
        print(json.dumps(check(home, args.arm, smoke=args.smoke), indent=1, default=str))
    elif args.command == "status":
        print(status(home, args.arm, smoke=args.smoke))
    elif args.command == "report":
        for line in report(home, args.arm, smoke=args.smoke):
            print(json.dumps(line, default=str))
    elif args.command == "phase":
        phase(home, args.arm, args.operation, shard=args.shard, smoke=args.smoke)
    elif args.command == "forks":
        print(json.dumps(forks_read(home, args.arm, args.iteration, smoke=args.smoke), indent=1, default=str))
    elif args.command == "branches":
        print(json.dumps(branches_read(home, args.arm, args.iteration, smoke=args.smoke), indent=1, default=str))
    elif args.command == "adapter":
        print(adapter_of(home, args.arm, args.label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
