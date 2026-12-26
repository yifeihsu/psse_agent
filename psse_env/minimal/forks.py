"""One-step forks of a policy's own episode: what each other tool would have earned.

For a case, the policy's own episode is run once.  Then, at every state of that episode and for every other
tool, the episode is run again: the actions before the state are replayed through the environment, the tool is
forced (the policy writes the arguments itself, ``act_forced``), and the policy continues to the end under the
budget the episode has left.  A branch is scored like any episode (``scoring.episode_reward``), prefix included,
so its return is the return an ordinary episode with that action would have had.

``finish`` is the one tool whose calls are few enough to try them all: at every state both of its outcomes are
forked as whole calls given by the harness (the own action left out).  No model call is needed, because the
episode ends there.  That is what puts "declare the case unresolved" at the state where the own episode claimed
it resolved; a ``finish`` whose outcome the model writes is not forked.

What it is for (RL plan of 2026-11-22, stage B).  A policy-gradient update learns an action only from episodes
that sampled it, in proportion to p(1 - p): an action the policy gives a probability of 0.0003 is never learned.
A fork measures such an action's outcome directly.  A state whose best branch returned more than going on as the
own episode did can still reach names an action the policy could have taken there and done better with; the RL
update trains that action on that state's prompt, weighted by that excess (``better_branches``,
``research.minimal_env.rl_train``).

Why "can still reach" and not the own return (the probe's smoke of 2026-11-22).  Against the own return alone, a
case that one forced look repairs at its third state also taught "declare it unresolved" at its first two, because
stopping at once costs fewer actions than the own failed episode.  The two lessons contradict each other.  So a
state is compared with the best of the own return and the branches kept at later states: before a later, better
branch the own action is the right one, since it leads there.

The beam's candidate at an earlier state (``earlier_beam_rows``; the accuracy arm's first forks, 2026-12-03).
With a state beam the forks hold the call the policy ranks next at every state, often another object of its own
tool.  Where that call repairs a case at the state the own episode went wrong, a forced call a state or two
later usually repairs it too, and the comparison above gives the row to the later state: taking the better call
first is worth the actions of the detour it saves and no more, which is less than ``min_gain``.  The forks then
teach the way back and never the better call first.  With the option such a state teaches its best beam
candidate as well, when that candidate returns more than going on can still reach, by however little, and more
than the own episode by ``min_gain``; its weight is its excess over the own return.  The rows of the comparison
above stay as they are.  Only the beam's candidates are read this way: they are the policy's own next calls,
where a forced tool is the harness's choice, and the outcomes of ``finish`` judged against the own return are
the contradiction described above.

The historical selectors above use scalar returns, execution flags and proposal provenance. D/E/G subsequently
added a separate training reader that selects groups using physical outcome labels. The opt-in ``scalar_only``
format for G-R bypasses both sets of selectors, saves every original observation, and retains only scalar returns
as terminal supervision. Both ending calls remain ordinary candidates. No fork is an on-policy sample. Evaluation
uses one greedy path without branching.

Replays are checked.  At every replayed step the policy must be shown what it was shown in the own episode (a
digest of the rendered observation); a branch whose state has drifted is marked and never used.

``argument_samples`` adds branches whose forced call is written by a second, sampling policy (every tool but
``finish``, the policy's own included): they try other objects of one tool, which a forced tool with the policy's
own decoding does not.  A sampled call that repeats one already tried at the state is not run again.

``minimal_env_v2`` (physical disturbances).  Two more kinds of call are few enough to try whole, as the outcomes
of ``finish`` are: the two reductions of the readings, and a look at each of the two auxiliary views.  They are
given by the harness at every state, so neither needs the policy to have ever written one.  The six tools that
name an object are forced in the policy's own decoding, as before.  With ``ignore_noop_inspect`` a given call
that can change nothing at the state is left out of the plan: a look at a view the prompt already shows (the
phasors; the spectra on the same network model), and a reduction the current version already records.  Both
are read from the observation, as the look at shown tables is; nothing of the estimate or of the truth enters.

Branches that are kept (``branch_dir``, 2026-12-26).  A case is stored when all its branches are done, and under
``minimal_env_v2`` that is hours of one process: a job that is preempted every half hour would never finish one.
With ``branch_dir`` every finished branch is written to a file of its own, named by all that decides it (the
case, the calls before its state and the digests of the states up to it, the forced tool or the whole call
given, the calls already tried at the state, and the settings ``run_branch`` reads), and a case that was cut off
goes on at the branch it was in.  A branch is handed back as it reads from its file, kept or new, so a run that
was cut off and one that was not hold the same values.  The own episode is run again at a restart; where it
comes out differently (another card type can decode another call) the branches after the first differing state
are new ones.  A branch as written here holds the repaired flags, so the folder belongs with the audit files,
not with the records an update reads.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from psse_env.minimal import observation as view
from psse_env.minimal.actions import (
    AUXILIARY_VIEWS,
    FINISH,
    INSPECT,
    OUTCOMES,
    OUTCOME_UNRESOLVED,
    REDUCE_READINGS,
    REDUCTION_SOURCES,
    VIEW_BREAKERS,
    VIEW_ESTIMATE,
    VIEW_PHASORS,
    VIEW_SPECTRA,
    tool_schemas,
)
from psse_env.minimal.env import CONTRACT_V2, MinimalDiagnosisEnv, OUTCOME_BUDGET
from psse_env.minimal.scalar_records import SCALAR_FORK_CONTRACT, validate_payload
from psse_env.minimal.episode import run_episode
from psse_env.minimal.scoring import RewardWeights, max_episode_reward
from psse_env.rl.rollout import sample_seed, scenario_root

#: v2 (2026-11-22): both outcomes of ``finish`` given by the harness; ``better`` compares a state with what going
#: on can still reach and carries ``margin``.
FORK_CONTRACT = "minimal_one_step_forks_v2"
#: Who wrote the forced call's arguments: the policy's own greedy decoding, deterministic sequence beam decoding,
#: the legacy sampling policy, or the harness (the two outcomes of ``finish``, a whole call each).
ARGUMENTS_GREEDY = "own_decoding"
ARGUMENTS_BEAM = "beam"
ARGUMENTS_SAMPLED = "sampled"
ARGUMENTS_GIVEN = "given"
#: A branch that ran to the end of its episode with a valid call of the forced tool.
STATUS_RAN = "ran"
#: The replay showed the policy something else than the own episode did: the branch is not that state's.
STATUS_DRIFTED = "drifted"
#: What the model wrote after the tool's name is not a valid call of that tool.
STATUS_INVALID = "invalid_call"
#: The forced call repeats one already tried at the state (the own action or an earlier branch).
STATUS_DUPLICATE = "duplicate"
#: The policy raised at the forced step (a prompt over its input limit).
STATUS_NO_CALL = "no_call"
STATUSES = (STATUS_RAN, STATUS_DRIFTED, STATUS_INVALID, STATUS_DUPLICATE, STATUS_NO_CALL)
#: ``sample_index`` of the seed a case's argument-sampling policy is built with: beside the sampled episodes.
FORK_SAMPLE = 2000
_GAIN_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ForkSettings:
    """Whether a run forks, and how the update reads the branches."""

    enabled: bool = False
    #: Weight of a fork row, times the branch's margin: how far its return lies above what going on as the own
    #: episode did can still reach (the own return, or a branch kept at a later state).
    weight: float = 1.0
    #: A branch teaches only when its margin is more than this.  0 keeps every margin, the 0.01 of one action
    #: saved included.
    min_gain: float = 0.0
    #: Further branches per tool whose forced call a sampling policy writes (0: none).
    argument_samples: int = 0
    #: Legacy further sampled branches of the own episode's non-``finish`` tool alone, superseded by
    #: ``state_beam_size`` (0: none; tool-agnostic across all non-``finish`` tools).
    own_tool_samples: int = 0
    #: Unforced state-level candidate beam width decoded without replacement via ``policy.act_candidates`` (0: off).
    state_beam_size: int = 0
    #: Per-other-tool forced candidate beam width (1: standard single ``act_forced`` greedy call; >1: beam).
    tool_beam_size: int = 1
    #: End a branch immediately after a forced call the environment refused (``better_branches`` never teaches
    #: a refused call; ``False`` keeps the continuation for diagnostics such as ``fork_probe``).
    stop_on_refused_call: bool = False
    #: Treat a forced ``inspect`` whose requested tables and breaker flips are already shown at that state as a
    #: no-op: end the branch without running its continuation and never select it in ``better_branches``.
    #: Under ``minimal_env_v2`` the same holds for a look at an auxiliary view the prompt already shows and for
    #: a reduction the current version already records; a given call of either kind is not planned at all.
    ignore_noop_inspect: bool = False
    #: Skip forking states preceded by more than this many consecutive refused calls in the own episode, avoiding
    #: 16-state runaway refusal loops (``None``: fork every state).
    max_consecutive_refused_states: int | None = None
    #: Skip branching on cases whose own scalar return already lies within ``min_gain`` of the scalar reward ceiling
    #: ``max_episode_reward(weights)``, so no branch can exceed ``own_return + min_gain`` (pure scalar bound).
    skip_unbeatable_cases: bool = False
    #: Optional scalar return floor required of any kept branch (e.g., ``0.55`` in an efficiency arm so action-saving
    #: rows are kept only on high-return trajectories without reading hidden truth booleans).
    min_target_return: float | None = None
    #: Also teach the state beam's best candidate at a state the comparison with what going on can still reach
    #: leaves without a row, when it returns more than going on can still reach and more than the own episode by
    #: ``min_gain``; its weight is its excess over the own return (``better_branches``).  Needs ``state_beam_size``
    #: above 0 and no per-tool beam, whose candidates are forced tools under the same label.
    earlier_beam_rows: bool = False
    #: Optional probability-gated deterrence weight on executed branches whose scalar return drops at least
    #: ``deterrence_harm_margin`` below ``own_return`` (when ``own_return >= deterrence_min_own_return``) and to which
    #: the policy itself assigns sequence probability ``>= deterrence_min_prob`` (0.0: off).
    deterrence_weight: float = 0.0
    deterrence_harm_margin: float = 0.25
    deterrence_min_own_return: float = 0.5
    deterrence_min_prob: float = 0.05
    #: Preserve every own observation and replay metadata for grouped action comparisons.
    save_all_observations: bool = False
    #: Collect the scalar-only format. No audit labels, legacy selectors or state skips.
    scalar_only: bool = False

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "ForkSettings":
        payload = dict(payload or {})
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown forks fields: {unknown}")
        settings = cls(**payload)
        settings.validate()
        return settings

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("forks.enabled must be true or false")
        for name in ("weight", "min_gain", "deterrence_weight", "deterrence_harm_margin"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) < float("inf"):
                raise ValueError(f"forks.{name} must be finite and nonnegative")
        if self.enabled and not float(self.weight) > 0.0:
            raise ValueError("forks.weight must be positive when forks are enabled")
        if float(self.deterrence_weight) > 0.0 and not float(self.deterrence_harm_margin) > 0.0:
            raise ValueError("forks.deterrence_harm_margin must be positive when deterrence_weight > 0")
        if isinstance(self.deterrence_min_own_return, bool) or not isinstance(self.deterrence_min_own_return, (int, float)) or not (
            -float("inf") < float(self.deterrence_min_own_return) < float("inf")
        ):
            raise ValueError("forks.deterrence_min_own_return must be finite")
        if isinstance(self.deterrence_min_prob, bool) or not isinstance(self.deterrence_min_prob, (int, float)) or not (
            0.0 <= float(self.deterrence_min_prob) < 1.0
        ):
            raise ValueError("forks.deterrence_min_prob must lie in [0, 1)")
        if self.min_target_return is not None and (
            isinstance(self.min_target_return, bool)
            or not isinstance(self.min_target_return, (int, float))
            or not -float("inf") < float(self.min_target_return) < float("inf")
        ):
            raise ValueError("forks.min_target_return must be a finite float when set")
        for name in ("argument_samples", "own_tool_samples", "state_beam_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"forks.{name} must be a nonnegative integer")
        if isinstance(self.tool_beam_size, bool) or not isinstance(self.tool_beam_size, int) or self.tool_beam_size < 1:
            raise ValueError("forks.tool_beam_size must be a positive integer")
        if self.state_beam_size > 0 and self.own_tool_samples > 0:
            raise ValueError("use state_beam_size instead of legacy own_tool_samples")
        for name in ("stop_on_refused_call", "ignore_noop_inspect", "skip_unbeatable_cases", "earlier_beam_rows",
                     "save_all_observations", "scalar_only"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"forks.{name} must be true or false")
        if self.earlier_beam_rows and not (self.state_beam_size > 0 and self.tool_beam_size == 1):
            raise ValueError("forks.earlier_beam_rows reads the state beam's candidates: it needs state_beam_size "
                             "above 0 and tool_beam_size 1")
        cap = self.max_consecutive_refused_states
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
            raise ValueError("forks.max_consecutive_refused_states must be a nonnegative integer when set")
        if self.scalar_only and (not self.enabled or not self.save_all_observations or not self.ignore_noop_inspect
                                 or self.skip_unbeatable_cases or cap is not None or self.earlier_beam_rows
                                 or self.min_target_return is not None or self.deterrence_weight):
            raise ValueError("scalar_only requires complete state collection, explicit no-op recording and no legacy selectors")


# ------------------------------------------------------------------ states


def state_digest(observation: Mapping[str, Any]) -> str:
    """A digest of what the model reads at a state: the rendered user turn, and whether its tools name breakers."""
    text = ("1" if observation.get("breaker_model") else "0") + view.user_text(observation)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def offered_tools(observation: Mapping[str, Any]) -> list[str]:
    """The names of the tools an observation offers, in the order the model is shown them."""
    if observation.get("contract") == CONTRACT_V2:
        return [str(row["function"]["name"])
                for row in tool_schemas(breakers=bool(observation.get("breaker_model")), disturbances=True)]
    return [str(row["function"]["name"]) for row in tool_schemas(breakers=bool(observation.get("breaker_model")))]


def is_recorded_reduction(observation: Mapping[str, Any], action: Any) -> bool:
    """Whether ``action`` is a reduction of the readings the current version already records (``v2``)."""
    if not isinstance(action, Mapping) or action.get("tool") != REDUCE_READINGS:
        return False
    arguments = action.get("arguments")
    source = arguments.get("source") if isinstance(arguments, Mapping) else None
    current = observation.get("current_version")
    for entry in observation.get("versions") or []:
        if isinstance(entry, Mapping) and entry.get("version") == current:
            return source in ((entry.get("disturbance_model") or {}).get("reductions") or [])
    return False


def given_calls(observation: Mapping[str, Any], tool: str) -> list[dict[str, Any]] | None:
    """The whole calls of ``tool`` the harness gives at a state, or ``None`` when the policy writes the call.

    ``finish``: both outcomes.  Under ``minimal_env_v2`` also ``reduce_readings``: both sources.  A look at an
    auxiliary view is given beside the ``inspect`` the policy writes (:func:`given_looks`).
    """
    if tool == FINISH:
        return [{"tool": FINISH, "arguments": {"outcome": outcome}} for outcome in OUTCOMES]
    if tool == REDUCE_READINGS and observation.get("contract") == CONTRACT_V2:
        return [{"tool": REDUCE_READINGS, "arguments": {"source": source}} for source in REDUCTION_SOURCES]
    return None


def given_looks(observation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Under ``minimal_env_v2``: a look at the phasors and one at the spectra, each as a whole call."""
    if observation.get("contract") != CONTRACT_V2:
        return []
    return [{"tool": INSPECT, "arguments": {"view": view_name}} for view_name in AUXILIARY_VIEWS]


def signature(action: Any) -> str:
    """One string per distinct call (or per distinct unreadable text)."""
    if isinstance(action, Mapping):
        return json.dumps({"tool": action.get("tool"), "arguments": action.get("arguments") or {}}, sort_keys=True, default=str)
    return f"text:{action!r}"


def is_noop_inspect(observation: Mapping[str, Any], action: Any, *,
                    following: Mapping[str, Any] | None = None) -> bool:
    """Check visibility only. If a result is available, also check whether new evidence appeared."""
    if not isinstance(action, Mapping) or action.get("tool") != INSPECT:
        return False
    arguments = action.get("arguments")
    if not isinstance(arguments, Mapping):
        return False
    target_version = arguments.get("version", observation.get("current_version"))
    if isinstance(target_version, bool) or not isinstance(target_version, int):
        return False
    def version(view):
        versions = {int(v["version"]): v for v in view.get("versions") or [] if "version" in v}
        return versions.get(target_version, {})

    entry = version(observation)
    if not isinstance(entry, Mapping):
        return False
    kind = arguments.get("view")
    if kind == VIEW_PHASORS:
        # The table has a row per bus of a network model: shown already when the table in the prompt was drawn
        # on the buses the named version's model has.
        shown = (observation.get("views") or {}).get(VIEW_PHASORS)
        return (isinstance(shown, Mapping) and shown.get("layout_version") is not None
                and shown.get("layout_version") == entry.get("layout_version"))
    if kind == VIEW_SPECTRA:
        # The spectra's fits are computed on a network model: shown already when the table in the prompt was
        # computed on the model the named version has.
        shown = (observation.get("views") or {}).get(VIEW_SPECTRA)
        return (isinstance(shown, Mapping) and shown.get("model_version") is not None
                and shown.get("model_version") == entry.get("model_version"))
    if kind == VIEW_ESTIMATE:
        return ("meters" in (entry.get("estimate") or {})
                or (following is not None and "meters" not in (version(following).get("estimate") or {})))
    if kind == VIEW_BREAKERS:
        substation = entry.get("substation")
        after = (version(following).get("substation") or {}) if following is not None else None
        if not isinstance(substation, Mapping) or "breakers" not in substation:
            if after is None:
                return False
            return not after if not substation else "breakers" not in after
        flips = arguments.get("flip") or []
        if not flips:
            return True

        def visible(table):
            return {str(row.get("cb")) for row in table.get("breakers") or []
                    if isinstance(row, Mapping) and row.get("flip_chi_square") is not None}

        tested = visible(substation)
        return (all(str(name) in tested for name in flips)
                or (after is not None and not (visible(after) - tested)))
    return False


def class_of(root: Mapping[str, Any]) -> str:
    return str(((root.get("audit") or {}).get("compound") or {}).get("class")
               or (root.get("grouping") or {}).get("scenario_family") or "")


def informative_inspect(observation: Mapping[str, Any], step: Mapping[str, Any],
                        following: Mapping[str, Any] | None = None) -> bool:
    """An executed inspection that exposes evidence, ignoring the action log and budget.

    With no subsequent decision, the execution and pre-call visibility checks
    suffice for the audit flag. Such a final inspection has no eligible successor.
    """
    action = step.get("action")
    return (step.get("status") == "ok" and isinstance(action, Mapping)
            and action.get("tool") == INSPECT
            and not is_noop_inspect(observation, action, following=following))


class _Recorder:
    """The policy, keeping every state it was asked at and what it answered."""

    def __init__(self, policy: Any, *, keep_digest: bool = False) -> None:
        self.policy = policy
        self.keep_digest = keep_digest
        self.states: list[dict[str, Any]] = []

    @property
    def last_action_metrics(self) -> Any:
        return getattr(self.policy, "last_action_metrics", None)

    def act(self, observation: Mapping[str, Any]) -> Any:
        state: dict[str, Any] = {"observation": copy.deepcopy(dict(observation)), "action": None, "raised": None}
        self.states.append(state)
        try:
            action = self.policy.act(observation)
        except Exception as exc:
            state["raised"] = f"{type(exc).__name__}: {exc}"
            raise
        state["action"] = copy.deepcopy(action)
        if self.keep_digest:
            generation = getattr(self.policy, "last_generation", None) or {}
            state["prompt_digest"] = generation.get("prompt_token_digest")
        return action


_NOT_CALLED = object()


class ForkPolicy:
    """Replays a prefix, forces one tool, then hands the episode over to the policy.

    ``prefix`` holds the actions before the fork's state as the environment took them in the own episode (the
    call, the model's words where they were not one, ``None`` where the policy raised) and ``digests`` the
    digest of every state up to the fork's, that one included.  ``forced_policy`` writes the forced call
    (``act_forced(observation, tool)``); the policy itself unless another is named.  ``given`` is a whole call
    of ``tool`` that the harness gives instead, with no model call.  ``seen`` holds the signatures of the calls
    already tried at the state.

    After the episode: ``drifted_at`` (the first replayed step whose state was not the own episode's, or
    ``None``), ``forced`` (what the forced step returned), ``status`` and ``forced_generation`` (the tokens of
    the forced call where the policy records them).  A branch that cannot be used ends its episode at once.
    """

    def __init__(self, policy: Any, *, prefix: Sequence[Any], digests: Sequence[str], tool: str,
                 forced_policy: Any | None = None, seen: set[str] | None = None, given: Mapping[str, Any] | None = None,
                 stop_on_refused_call: bool = False, ignore_noop_inspect: bool = False) -> None:
        if len(digests) != len(prefix) + 1:
            raise ValueError("a fork needs the digest of every state up to its own: one more than its prefix has actions")
        if given is not None and given.get("tool") != str(tool):
            raise ValueError("a given call must be a call of the forced tool")
        self._policy = policy
        self._forced_policy = forced_policy if forced_policy is not None else policy
        self._given = None if given is None else copy.deepcopy(dict(given))
        self._prefix = [copy.deepcopy(action) for action in prefix]
        self._digests = [str(value) for value in digests]
        self.tool = str(tool)
        self._seen = seen
        self._stop_on_refused_call = bool(stop_on_refused_call)
        self._ignore_noop_inspect = bool(ignore_noop_inspect)
        self._position = 0
        self._acting: Any = None
        self.drifted_at: int | None = None
        self.forced: Any = _NOT_CALLED
        self.forced_generation: dict[str, Any] | None = None
        self.status: str = STATUS_NO_CALL
        self.noop: bool = False
        self.stopped_early: bool = False

    @property
    def last_action_metrics(self) -> Any:
        return getattr(self._acting, "last_action_metrics", None) if self._acting is not None else None

    @staticmethod
    def _leave() -> dict[str, Any]:
        return {"tool": FINISH, "arguments": {"outcome": OUTCOME_UNRESOLVED}}

    def act(self, observation: Mapping[str, Any]) -> Any:
        index = self._position
        self._position += 1
        self._acting = None
        if self.status in (STATUS_DRIFTED, STATUS_INVALID, STATUS_DUPLICATE) or self.noop or self.stopped_early:
            return self._leave()  # the environment's budget, not this policy, ends an episode that goes on
        if index <= len(self._prefix) and state_digest(observation) != self._digests[index]:
            self.drifted_at = index
            self.status = STATUS_DRIFTED
            return self._leave()
        if index < len(self._prefix):
            return copy.deepcopy(self._prefix[index])
        if index > len(self._prefix):
            if self._stop_on_refused_call and index == len(self._prefix) + 1:
                history = observation.get("history") or []
                if history and ((history[-1].get("result") or {}).get("status") != "ok"):
                    self.stopped_early = True
                    return self._leave()
            self._acting = self._policy
            return self._policy.act(observation)
        if self._given is not None:
            self.forced = copy.deepcopy(self._given)  # the harness's call: no model is asked
        else:
            self._acting = self._forced_policy
            self.forced = self._forced_policy.act_forced(observation, self.tool)
            generation = getattr(self._forced_policy, "last_generation", None)
            if isinstance(generation, Mapping) and generation.get("forced_prefix_tokens"):
                self.forced_generation = {"completion_token_ids": [int(value) for value in generation.get("completion_token_ids") or []],
                                          "forced_prefix_tokens": int(generation["forced_prefix_tokens"])}
        if not isinstance(self.forced, Mapping) or self.forced.get("tool") != self.tool:
            self.status = STATUS_INVALID
            return self._leave()
        if self._seen is not None and signature(self.forced) in self._seen:
            self.status = STATUS_DUPLICATE
            return self._leave()
        if self._ignore_noop_inspect and (is_noop_inspect(observation, self.forced)
                                          or is_recorded_reduction(observation, self.forced)):
            self.noop = True
            self.stopped_early = True
        self.status = STATUS_RAN
        return copy.deepcopy(self.forced)


# ------------------------------------------------------------------ one branch, one case


def _brief_action(action: Any) -> Any:
    if isinstance(action, Mapping):
        return {"tool": action.get("tool"), "arguments": copy.deepcopy(dict(action.get("arguments") or {}))}
    return None if action is None else str(action)[:600]


def _episode_details(episode: Mapping[str, Any]) -> dict[str, Any]:
    """Audit-only metadata, outside observations. Budget exhaustion is a natural terminal outcome."""
    steps = episode["steps"]
    return {
        "reward": episode["reward"],
        "damage": episode["score"]["physical"]["damage"],
        "policy_errors": [step["policy_error"] for step in steps if step.get("policy_error")],
        "generation_truncated": any((step.get("policy_metrics") or {}).get("hit_max_new_tokens") for step in steps),
    }


def _scalar_end(episode):
    """Only read the scalar returned by scoring. Execution metadata checks the continuation."""
    natural = (episode["outcome"] in (*OUTCOMES, OUTCOME_BUDGET)
               and not any(step.get("policy_error") or (step.get("policy_metrics") or {}).get("hit_max_new_tokens")
                           for step in episode["steps"]))
    return {"return": float(episode["reward"]["total"]), "natural": natural}


def _scalar_action(action):
    return _brief_action(action) if isinstance(action, Mapping) else {"tool": None, "arguments": {}}


def run_branch(root: Mapping[str, Any], *, env: MinimalDiagnosisEnv, policy: Any, prefix: Sequence[Any],
               digests: Sequence[str], tool: str, weights: RewardWeights | None = None, forced_policy: Any | None = None,
               seen: set[str] | None = None, given: Mapping[str, Any] | None = None,
               stop_on_refused_call: bool = False, ignore_noop_inspect: bool = False,
               keep_details: bool = False, scalar_only: bool = False) -> dict[str, Any]:
    """One branch: the prefix replayed, ``tool`` forced at the state after it, the policy to the end.

    ``return`` and the outcome are those of the whole episode, as scored for any episode; they mean something
    only for a branch whose ``status`` is ``ran``.  ``executed`` says whether the environment carried the forced
    call out (a call it refused changed nothing).  ``given`` is a whole call the harness gives as the forced one.
    """
    fork = ForkPolicy(policy, prefix=prefix, digests=digests, tool=tool, forced_policy=forced_policy, seen=seen, given=given,
                      stop_on_refused_call=stop_on_refused_call, ignore_noop_inspect=ignore_noop_inspect)
    episode = run_episode(env, root, fork, weights=weights, keep_observations=False)
    at = len(prefix)
    steps = episode["steps"]
    record: dict[str, Any] = {"state": at, "tool": str(tool), "status": fork.status,
                              "action": None if fork.forced is _NOT_CALLED else _brief_action(fork.forced)}
    if fork.drifted_at is not None:
        record["drifted_at"] = int(fork.drifted_at)
    if fork.forced_generation is not None:
        record["forced_generation"] = fork.forced_generation
    if fork.status != STATUS_RAN:
        return record
    forced_step = steps[at] if at < len(steps) else {}
    result = forced_step.get("result") or {}
    if scalar_only:
        record.update(_scalar_end(episode), executed=result.get("status") == "ok", noop=fork.noop,
                      stopped_early=fork.stopped_early)
        record["natural"] = record["natural"] and not fork.stopped_early
        return record
    score = episode["score"]
    record.update({
        "executed": result.get("status") == "ok",
        "error_code": result.get("error_code"),
        "return": float(episode["reward"]["total"]),
        "solved": bool(score["solved"]),
        "strict_solved": bool((score.get("strict") or {}).get("solved")),
        "declared": score.get("declared"),
        "actions": int(score.get("actions") or 0),
        "outcome": episode["outcome"],
        "continuation": [_brief_action(step.get("action")) for step in steps[at + 1:]],
        "seconds": episode["seconds"],
    })
    if fork.noop:
        record["noop"] = True
    if fork.stopped_early:
        record["stopped_early"] = True
    if keep_details:
        record.update(_episode_details(episode), stopped_early=fork.stopped_early)
    return record


def better_branches(
    record: Mapping[str, Any], min_gain: float = 0.0, *, min_target_return: float | None = None,
    earlier_beam_rows: bool = False,
) -> list[dict[str, Any]]:
    """Per state of the own episode, the branch to teach there, where there is one.

    A state's candidate is its branch with the highest return among those that ran with a call the environment
    carried out (and meeting ``min_target_return`` when set): a refused call is not an action to teach, and between
    equal returns the earlier branch is taken (a call in the policy's own decoding before a sampled one).

    The candidate is kept when its return exceeds, by more than ``min_gain``, what going on as the own episode did
    can still reach: the own return, or the return of a branch kept at a later state.  So a state before a later,
    better branch teaches nothing, because the own action there leads to that branch.  ``margin`` is that excess
    and the weight of the state's training row; ``ahead`` is what it was measured against; ``gain`` is the
    excess over the own return.  With ``min_gain`` 0 the margins of a case add up to its best return less the own.

    ``earlier_beam_rows`` adds rows and changes none of those.  A state left without a row then teaches its best
    beam candidate (the same conditions; the earlier of two equal ones), when that candidate's return exceeds
    what going on can still reach, by any amount, and the own return by more than ``min_gain``.  Here what going
    on can still reach counts the rows of this kind at later states too, so every row of a case returns more than
    every row after it.  Such a row carries ``earlier_beam``.  It is measured against the own return: ``ahead`` is
    the own return, and ``margin``, its weight, is its ``gain``; ``reach`` is what going on could still reach.
    The margins of a case then add up to more than its best return less the own.
    """
    own = float(record["own"]["return"])
    best: dict[int, dict[str, Any]] = {}
    best_of_the_beam: dict[int, dict[str, Any]] = {}
    for position, branch in enumerate(record.get("branches") or []):
        if branch.get("status") != STATUS_RAN or not branch.get("executed") or branch.get("noop"):
            continue
        branch_return = float(branch["return"])
        if min_target_return is not None and branch_return < float(min_target_return) - _GAIN_TOLERANCE:
            continue
        state = int(branch["state"])
        tables = [best]
        if earlier_beam_rows and branch.get("arguments") == ARGUMENTS_BEAM:
            tables.append(best_of_the_beam)
        for table in tables:
            held = table.get(state)
            if held is None or branch_return > held["return"] + _GAIN_TOLERANCE:
                table[state] = {
                    "state": state, "branch": position, "tool": branch["tool"], "action": copy.deepcopy(branch["action"]),
                    "arguments": branch.get("arguments"), "return": branch_return,
                    "solved": bool(branch["solved"]), "actions": int(branch["actions"]),
                    **({"beam_rank": int(branch["beam_rank"])} if "beam_rank" in branch else {}),
                }
    kept: list[dict[str, Any]] = []
    ahead = own  # what the rows kept by the comparison make reachable from here on
    reach = own  # the same with the beam's rows at earlier states counted
    for state in sorted(best, reverse=True):
        item = best[state]
        margin = item["return"] - ahead
        if margin > float(min_gain) + _GAIN_TOLERANCE:
            item.update({"gain": item["return"] - own, "margin": margin, "ahead": ahead})
            kept.append(item)
            # More than ``min_gain`` above ``ahead``, and no beam row since then is: it tops them all.
            ahead = reach = item["return"]
            continue
        candidate = best_of_the_beam.get(state)
        if candidate is None:
            continue
        gain = candidate["return"] - own
        if gain > float(min_gain) + _GAIN_TOLERANCE and candidate["return"] > reach + _GAIN_TOLERANCE:
            candidate.update({"gain": gain, "margin": gain, "ahead": own, "reach": reach, "earlier_beam": True})
            kept.append(candidate)
            reach = candidate["return"]
    return sorted(kept, key=lambda item: item["state"])


def harmful_branches(
    record: Mapping[str, Any], *, harm_margin: float = 0.25, min_own_return: float = 0.5
) -> list[dict[str, Any]]:
    """Executed non-noop branches whose scalar return drops at least ``harm_margin`` below ``own_return``.

    Selection uses scalar returns and execution flags alone (never hidden truth booleans).  Policy probability
    gating (``deterrence_min_prob``) is applied in the update phase under the current policy so low-probability
    harness-enumerated calls (such as premature ``finish(resolved)``) are discarded before training.
    """
    own = float(record["own"]["return"])
    if own < float(min_own_return) - _GAIN_TOLERANCE:
        return []
    found: list[dict[str, Any]] = []
    for position, branch in enumerate(record.get("branches") or []):
        if branch.get("status") != STATUS_RAN or not branch.get("executed") or branch.get("noop"):
            continue
        branch_return = float(branch["return"])
        harm = own - branch_return
        if harm >= float(harm_margin) - _GAIN_TOLERANCE:
            found.append({
                "state": int(branch["state"]),
                "branch": position,
                "tool": branch["tool"],
                "action": copy.deepcopy(branch["action"]),
                "arguments": branch.get("arguments"),
                "return": branch_return,
                "harm": harm,
                "actions": int(branch["actions"]),
            })
    return sorted(found, key=lambda item: (item["state"], -item["harm"], item["branch"]))


def states_above_the_own_return(record: Mapping[str, Any], *, min_target_return: float | None = None) -> list[int]:
    """The states with a carried-out branch above the own return: every state :func:`better_branches` can keep,
    whatever ``min_gain`` it is asked with."""
    own = float(record["own"]["return"])
    return sorted({
        int(branch["state"])
        for branch in record.get("branches") or []
        if branch.get("status") == STATUS_RAN
        and branch.get("executed")
        and not branch.get("noop")
        and float(branch["return"]) > own + _GAIN_TOLERANCE
        and (min_target_return is None or float(branch["return"]) >= float(min_target_return) - _GAIN_TOLERANCE)
    })


def kept_branch(directory: str | Path | None, case: str, run: Callable[[], dict[str, Any]], *, prefix: Sequence[Any],
                digests: Sequence[str], tool: str, given: Mapping[str, Any] | None, seen: set[str] | None,
                flags: Mapping[str, Any]) -> dict[str, Any]:
    """One branch: read from its file under ``directory`` where an earlier start finished it, run and kept otherwise.

    ``None`` for ``directory`` runs the branch and keeps nothing (the module docstring: "Branches that are kept").
    """
    if directory is None:
        return run()
    named = {"case": str(case), "prefix": [copy.deepcopy(action) for action in prefix], "digests": [str(value) for value in digests],
             "tool": str(tool), "given": None if given is None else copy.deepcopy(dict(given)),
             "seen": sorted(seen or ()), "flags": dict(flags)}
    key = hashlib.sha256(json.dumps(named, sort_keys=True, allow_nan=False, default=str).encode("utf-8")).hexdigest()[:40]
    path = Path(directory) / _safe_name(str(case)) / f"{key}.json"
    if not path.is_file():
        branch = run()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump({"case": str(case), "state": len(named["prefix"]), "tool": named["tool"], "branch": branch}, stream,
                      allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    return json.loads(path.read_text(encoding="utf-8"))["branch"]


def fork_case(root: Mapping[str, Any], *, env_factory: Callable[[], MinimalDiagnosisEnv], policy: Any,
              weights: RewardWeights | None = None, settings: ForkSettings | None = None, argument_policy: Any | None = None,
              planner: Any | None = None,
              canonical: Callable[[Mapping[str, Any], Mapping[str, Any], Sequence[int]], bool] | None = None,
              branch_dir: str | Path | None = None) -> dict[str, Any]:
    """The policy's own episode on ``root`` and its one-step forks.

    Returns ``{"record": ..., "observations": {state: observation}}``: the record of the own episode and of every
    branch, with ``better`` (:func:`better_branches`), and the observation of every state with a carried-out
    branch above the own return, which is what a training row of that state is rendered from (every state
    ``better_branches`` can keep, so the update may read the record with another ``min_gain``). With
    ``save_all_observations``, every own state is saved with its replay and token digests, independently
    of both legacy selectors. Branch indices refer to the original, unfiltered list in that case file.

    ``canonical(observation, action, forced_ids)`` is asked, for a forced call whose tokens the policy recorded,
    whether the tokens the harness gave are how that call's own rendering starts; the answer is kept on the
    branch (``prefix_canonical``).

    With ``scalar_only``, the result follows ``SCALAR_FORK_CONTRACT`` and contains no legacy selection fields.

    ``branch_dir`` keeps every finished branch as a file and takes a kept one back unrun (:func:`kept_branch`).
    A forced call written by a sampling policy is not a function of the state alone, so it is never kept.
    """
    settings = settings or ForkSettings(enabled=True)
    if settings.scalar_only:
        settings.validate()
    started = time.perf_counter()
    recorder = _Recorder(policy, keep_digest=settings.save_all_observations)
    own = run_episode(env_factory(), root, recorder, weights=weights, keep_observations=False)
    states = recorder.states
    digests = [state_digest(state["observation"]) for state in states]
    replay = [None if state["raised"] else state["action"] for state in states]
    own_steps = own["steps"]
    branches: list[dict[str, Any]] = []
    own_beam_ranks: dict[int, int] = {}
    skipped_refusal_states = 0
    own_return = float(own["reward"]["total"])
    ceiling = max_episode_reward(weights, min_actions=1)
    skipped_unbeatable = bool(
        settings.skip_unbeatable_cases
        and not float(settings.deterrence_weight) > 0.0
        and (ceiling - own_return) <= float(settings.min_gain) + _GAIN_TOLERANCE
    )
    for index, state in enumerate(() if skipped_unbeatable else states):
        # Optional experimental intervention policy. It receives only visible
        # history and the model's call, never the root, audit or return.
        if planner is not None and not planner.visit(state["observation"], state["action"]):
            continue
        if state["raised"]:
            continue  # the policy could not answer here: neither can a forced call
        if settings.max_consecutive_refused_states is not None:
            consecutive = 0
            for earlier in reversed(own_steps[:index]):
                if (earlier.get("result") or {}).get("status") != "ok":
                    consecutive += 1
                else:
                    break
            if consecutive > int(settings.max_consecutive_refused_states):
                skipped_refusal_states += 1
                continue
        own_action = state["action"]
        own_tool = own_action.get("tool") if isinstance(own_action, Mapping) else None
        tools = offered_tools(state["observation"])
        seen = {signature(own_action)}
        first_branch_of_the_state = len(branches)
        state_beam_ranks: dict[str, int] = {}  # every valid call the state beam proposed here, by its rank
        # Every other tool with a call the policy writes; ``finish`` with each of its outcomes as a whole call.
        # Tuple layout: (tool, arguments_kind, sample_idx, beam_rank, given_action, forced_generation_info).
        plan: list[tuple[str, str, int | None, int | None, dict[str, Any] | None, dict[str, Any] | None]] = []

        def _append_beam_candidates(beam_k: int, beam_tool: str | None) -> None:
            try:
                candidates = policy.act_candidates(state["observation"], k=int(beam_k), tool=beam_tool)
            except Exception as exc:
                if type(exc).__name__ != "PromptLimitError":
                    raise
                branches.append({
                    "state": index,
                    "tool": str(beam_tool or own_tool or ""),
                    "status": STATUS_NO_CALL,
                    "action": None,
                    "arguments": ARGUMENTS_BEAM,
                })
                return
            gen_records = getattr(policy, "last_candidate_generations", None)
            for cand_idx, cand_action in enumerate(candidates):
                gen_rec = (
                    gen_records[cand_idx]
                    if isinstance(gen_records, Sequence)
                    and cand_idx < len(gen_records)
                    and isinstance(gen_records[cand_idx], Mapping)
                    else None
                )
                beam_rank = int(gen_rec["beam_rank"]) if (gen_rec is not None and "beam_rank" in gen_rec) else cand_idx
                if not isinstance(cand_action, Mapping):
                    continue
                if beam_tool is None:
                    if cand_action.get("tool") not in tools:
                        continue
                    cand_tool = str(cand_action["tool"])
                    state_beam_ranks.setdefault(signature(cand_action), beam_rank)
                else:
                    if cand_action.get("tool") != beam_tool:
                        continue
                    cand_tool = str(beam_tool)
                if signature(cand_action) in seen:
                    continue
                gen_info: dict[str, Any] | None = None
                if gen_rec is not None and gen_rec.get("forced_prefix_tokens"):
                    gen_info = {
                        "completion_token_ids": [int(v) for v in gen_rec.get("completion_token_ids") or []],
                        "forced_prefix_tokens": int(gen_rec["forced_prefix_tokens"]),
                    }
                if settings.save_all_observations and gen_rec is not None:
                    from psse_env.dagger.preliminary_e2b_eval import MAX_NEW_TOKENS

                    if int(gen_rec.get("generated_tokens", 0)) >= MAX_NEW_TOKENS:
                        gen_info = {**(gen_info or {}), "generation_truncated": True}
                plan.append((cand_tool, ARGUMENTS_BEAM, None, beam_rank, copy.deepcopy(dict(cand_action)), gen_info))

        def _changes_nothing(call: Mapping[str, Any]) -> bool:
            """A given call the state's own observation shows to change nothing, left out under the setting."""
            return bool(settings.ignore_noop_inspect) and (
                is_noop_inspect(state["observation"], call) or is_recorded_reduction(state["observation"], call))

        for tool in tools:
            calls = given_calls(state["observation"], tool)
            if calls is not None:
                # ``finish`` (and ``reduce_readings`` under ``v2``): every call of the tool, whole, the own one left out.
                plan += [(tool, ARGUMENTS_GIVEN, None, None, call, None) for call in calls
                         if signature(call) not in seen and not _changes_nothing(call)]
            elif tool != own_tool:
                if int(settings.tool_beam_size) > 1:
                    _append_beam_candidates(int(settings.tool_beam_size), tool)
                else:
                    plan.append((tool, ARGUMENTS_GREEDY, None, None, None, None))
        plan += [(INSPECT, ARGUMENTS_GIVEN, None, None, call, None) for call in given_looks(state["observation"])
                 if INSPECT in tools and signature(call) not in seen and not _changes_nothing(call)]
        if int(settings.state_beam_size) > 0:
            _append_beam_candidates(int(settings.state_beam_size), None)
        if settings.argument_samples and argument_policy is not None:
            plan += [(tool, ARGUMENTS_SAMPLED, sample, None, None, None) for tool in tools
                     if given_calls(state["observation"], tool) is None   # every call of the others is tried whole
                     for sample in range(int(settings.argument_samples))]
        if (settings.own_tool_samples and argument_policy is not None and own_tool is not None
                and given_calls(state["observation"], str(own_tool)) is None):
            offset = int(settings.argument_samples)
            plan += [(str(own_tool), ARGUMENTS_SAMPLED, offset + sample, None, None, None)
                     for sample in range(int(settings.own_tool_samples))]
        if planner is not None:
            plan = planner.select(state["observation"], own_action, plan)
        for tool, arguments, sample, beam_rank, given, gen_info in plan:
            if given is not None and signature(given) in seen:
                continue
            def run(tool=tool, arguments=arguments, given=given) -> dict[str, Any]:
                return run_branch(root, env=env_factory(), policy=policy, prefix=replay[:index], digests=digests[: index + 1],
                                  tool=tool, weights=weights,
                                  forced_policy=argument_policy if arguments == ARGUMENTS_SAMPLED else None,
                                  seen=seen, given=given, stop_on_refused_call=settings.stop_on_refused_call,
                                  ignore_noop_inspect=settings.ignore_noop_inspect,
                                  keep_details=settings.save_all_observations, scalar_only=settings.scalar_only)

            branch = kept_branch(
                None if arguments == ARGUMENTS_SAMPLED else branch_dir, scenario_root(root), run,
                prefix=replay[:index], digests=digests[: index + 1], tool=tool, given=given, seen=seen,
                flags={"stop_on_refused_call": bool(settings.stop_on_refused_call),
                       "ignore_noop_inspect": bool(settings.ignore_noop_inspect),
                       "keep_details": bool(settings.save_all_observations), "scalar_only": bool(settings.scalar_only)})
            branch["arguments"] = arguments
            if sample is not None:
                branch["sample"] = int(sample)
            if beam_rank is not None:
                branch["beam_rank"] = int(beam_rank)
            generation = branch.pop("forced_generation", None) or gen_info
            if branch["status"] == STATUS_RAN:
                seen.add(signature(branch["action"]))
            if generation and generation.get("generation_truncated"):
                branch["generation_truncated"] = True
            if generation and generation.get("forced_prefix_tokens"):
                branch["forced_prefix_tokens"] = int(generation["forced_prefix_tokens"])
                forced_ids = generation["completion_token_ids"][: generation["forced_prefix_tokens"]]
                if settings.save_all_observations:
                    branch["forced_prefix_ids"] = list(forced_ids)
                if canonical is not None and isinstance(branch.get("action"), Mapping) and branch["status"] in (STATUS_RAN, STATUS_DUPLICATE):
                    try:
                        branch["prefix_canonical"] = bool(canonical(state["observation"], branch["action"], forced_ids))
                    except ValueError:
                        branch["prefix_canonical"] = False
            branches.append(branch)
        # A call the state beam proposed that another branch of the state had run already (a forced tool in the
        # policy's own decoding, an outcome of ``finish``) is not run twice: that branch carries the beam's rank,
        # so the record says which of its calls were the policy's own next ones.  Nothing reads the mark yet.
        for branch in branches[first_branch_of_the_state:]:
            if branch["status"] == STATUS_RAN and branch.get("arguments") != ARGUMENTS_BEAM:
                rank = state_beam_ranks.get(signature(branch["action"]))
                if rank is not None:
                    branch["state_beam_rank"] = int(rank)
        if settings.save_all_observations and signature(own_action) in state_beam_ranks:
            own_beam_ranks[index] = state_beam_ranks[signature(own_action)]
    if settings.scalar_only:
        # This path never reads episode scores, class labels or old selectors. The
        # driver binds the frozen adapter and proposal settings to the raw files.
        steps = []
        for i, step in enumerate(own_steps):
            item = dict(step=step["step"], action=_scalar_action(step.get("action")),
                        status=(step.get("result") or {}).get("status"), state_digest=digests[i],
                        prompt_digest=states[i].get("prompt_digest"))
            if i in own_beam_ranks:
                item["state_beam_rank"] = own_beam_ranks[i]
            steps.append(item)
        for i, branch in enumerate(branches):
            branch.pop("tool", None)
            branch.update(branch_index=i, action=_scalar_action(branch.get("action")))
        record = dict(contract=SCALAR_FORK_CONTRACT, scenario_id=own["scenario_id"], states=len(states),
                      own=dict(_scalar_end(own), steps=steps), branches=branches)
        observations = {str(i): s["observation"] for i, s in enumerate(states)}
        validate_payload(dict(case=own["scenario_id"], record=record, observations=observations))
        return dict(record=record, observations=observations)
    score = own["score"]
    record: dict[str, Any] = {
        "contract": FORK_CONTRACT,
        "scenario_id": own["scenario_id"],
        "class": class_of(root),
        "settings": asdict(settings),
        "own": {
            "return": float(own["reward"]["total"]),
            "solved": bool(score["solved"]),
            "strict_solved": bool((score.get("strict") or {}).get("solved")),
            "declared": score.get("declared"),
            "actions": int(score.get("actions") or 0),
            "outcome": own["outcome"],
            "steps": [{"step": int(step["step"]), "action": _brief_action(step.get("action")),
                       "status": (step.get("result") or {}).get("status"), "error_code": (step.get("result") or {}).get("error_code")}
                      for step in own["steps"]],
        },
        "states": len(states),
        "branches": branches,
        "seconds": {"own": own["seconds"], "total": round(time.perf_counter() - started, 4)},
    }
    if skipped_refusal_states:
        record["states_skipped_after_repeated_refusals"] = skipped_refusal_states
    if skipped_unbeatable:
        record["skipped_unbeatable"] = True
    record["better"] = better_branches(
        record, settings.min_gain, min_target_return=settings.min_target_return,
        earlier_beam_rows=settings.earlier_beam_rows,
    )
    kept_states = set(states_above_the_own_return(record))
    if float(settings.deterrence_weight) > 0.0:
        harmful = harmful_branches(
            record, harm_margin=settings.deterrence_harm_margin, min_own_return=settings.deterrence_min_own_return
        )
        record["harmful"] = harmful
        kept_states.update(int(item["state"]) for item in harmful)
    record["settings"].pop("scalar_only", None)
    if settings.save_all_observations:
        kept_states = set(range(len(states)))
        bundle = getattr(policy, "_bundle", None)
        record["continuation_policy"] = {
            "class": type(policy).__name__,
            **{k: str(getattr(bundle, k)) for k in ("model_id", "model_revision", "adapter_snapshot_path")
               if getattr(bundle, k, None) is not None},
        }
        record["own"].update(_episode_details(own))
        for i, step in enumerate(record["own"]["steps"]):
            following = states[i + 1]["observation"] if i + 1 < len(states) else None
            step.update(state_digest=digests[i], prompt_digest=states[i].get("prompt_digest"),
                        informative_inspect=informative_inspect(states[i]["observation"], step, following))
            if i in own_beam_ranks:
                step["state_beam_rank"] = own_beam_ranks[i]
        for i, branch in enumerate(branches):
            branch["branch_index"] = i
    else:
        # Preserve the legacy on-disk settings payload for the default path.
        record["settings"].pop("save_all_observations", None)
    observations = {str(index): states[index]["observation"] for index in sorted(kept_states)}
    return {"record": record, "observations": observations}


# ------------------------------------------------------------------ the store


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "case"


class ForkStore:
    """One file per case under ``directory/cases``, written whole and in one move."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def _path(self, case: str) -> Path:
        return self.directory / "cases" / f"{_safe_name(case)}.json"

    def has(self, case: str) -> bool:
        return self._path(case).is_file()

    def write(self, case: str, payload: Mapping[str, Any]) -> Path:
        path = self._path(case)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump({"case": str(case), **dict(payload)}, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
        return path

    def read(self, case: str) -> dict[str, Any]:
        return json.loads(self._path(case).read_text(encoding="utf-8"))

    def iter(self) -> Iterator[tuple[str, dict[str, Any]]]:
        folder = self.directory / "cases"
        if not folder.is_dir():
            return
        for path in sorted(folder.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            yield str(payload["case"]), payload


def fork_roots(scenarios: Sequence[Mapping[str, Any]], *, store: ForkStore, env_factory: Callable[[], MinimalDiagnosisEnv],
               policy_factory: Callable[[], Any], weights: RewardWeights | None = None, settings: ForkSettings | None = None,
               planner_factory: Callable[[], Any] | None = None,
               argument_policy_factory: Callable[[int], Any] | None = None, base_seed: int = 0,
               canonical_factory: Callable[[Any], Any] | None = None,
               progress: Callable[[Mapping[str, Any]], None] | None = None,
               branch_dir: str | Path | None = None) -> int:
    """Fork every case that has no file yet; returns how many were forked.

    The policy is built only when a case is left, so a start that finds everything done loads no model.
    ``argument_policy_factory(seed)`` builds the sampling policy of one case's sampled forced calls;
    ``canonical_factory(policy)`` the check of :func:`fork_case` (``None`` where the policy cannot give one).
    ``branch_dir`` keeps every finished branch of a case that is not done yet (:func:`kept_branch`).
    """
    settings = settings or ForkSettings(enabled=True)
    def root_id(scenario):
        if settings.scalar_only:
            return str(scenario.get("execution", scenario)["scenario_id"])
        return scenario_root(scenario)

    pending = [scenario for scenario in scenarios if not store.has(root_id(scenario))]
    if not pending:
        return 0
    policy = policy_factory()
    canonical = canonical_factory(policy) if canonical_factory is not None else None
    for number, scenario in enumerate(pending, start=1):
        case = root_id(scenario)
        argument_policy = None
        if (settings.argument_samples or settings.own_tool_samples) and argument_policy_factory is not None:
            argument_policy = argument_policy_factory(sample_seed(base_seed, case, FORK_SAMPLE))
        extra = {"planner": planner_factory()} if planner_factory is not None else {}
        if branch_dir is not None:
            extra["branch_dir"] = branch_dir
        payload = fork_case(scenario, env_factory=env_factory, policy=policy, weights=weights, settings=settings,
                            argument_policy=argument_policy, canonical=canonical, **extra)
        store.write(case, payload)
        if progress is not None:
            record = payload["record"]
            if settings.scalar_only:
                progress({"fork": case, "done": number, "of": len(pending), "states": record["states"],
                          "branches": len(record["branches"]), "own_return": record["own"]["return"]})
                continue
            progress({"fork": case, "done": number, "of": len(pending), "own_solved": record["own"]["solved"],
                      "states": record["states"], "branches": len(record["branches"]),
                      "better": [(item["state"], item["tool"], round(item["margin"], 4)) for item in record["better"]],
                      "seconds": record["seconds"]["total"]})
    return len(pending)


# ------------------------------------------------------------------ reading


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts over forked cases: what the branches did, and how many cases a single forced step repairs."""
    if any(r.get("contract") == SCALAR_FORK_CONTRACT for r in records):
        if any(r.get("contract") != SCALAR_FORK_CONTRACT for r in records):
            raise ValueError("mixed scalar and legacy fork records")
        statuses = Counter(b["status"] for r in records for b in r["branches"])
        return dict(contract=SCALAR_FORK_CONTRACT, cases=len(records), states=sum(r["states"] for r in records),
                    branches=sum(statuses.values()), branch_status=dict(statuses))
    totals: Counter = Counter()
    better_by_tool: Counter = Counter()
    repairing_by_tool: Counter = Counter()
    by_class: dict[str, Counter] = defaultdict(Counter)
    gains: list[float] = []
    margins: list[float] = []
    margin_of_repairs = 0.0
    seconds = 0.0
    for record in records:
        own = record["own"]
        branches = record.get("branches") or []
        cell = by_class[str(record.get("class"))]
        totals["cases"] += 1
        cell["cases"] += 1
        totals["own_episode_repaired"] += int(bool(own["solved"]))
        if record.get("skipped_unbeatable"):
            totals["cases_skipped_as_unbeatable"] += 1
        totals["states"] += int(record["states"])
        totals["branches"] += len(branches)
        for branch in branches:
            totals[f"branches_{branch['status']}"] += 1
            if branch.get("arguments") == ARGUMENTS_BEAM:
                totals["branches_beam"] += 1
            if "state_beam_rank" in branch:
                totals["branches_the_state_beam_also_proposed"] += 1
            if branch["status"] == STATUS_RAN and not branch.get("executed"):
                totals["forced_calls_the_environment_refused"] += 1
            if branch.get("noop"):
                totals["forced_calls_noop_inspect"] += 1
            if branch.get("stopped_early"):
                totals["forced_calls_stopped_early"] += 1
            if "prefix_canonical" in branch:
                totals["forced_prefixes_checked"] += 1
                totals["forced_prefixes_canonical"] += int(bool(branch["prefix_canonical"]))
        repairing = [branch for branch in branches
                     if branch["status"] == STATUS_RAN and branch.get("executed") and not branch.get("noop")
                     and branch.get("solved")]
        # A refused call changed nothing but the history the model reads.  A repair after one is not that call's
        # doing: it says how easily the own episode's last decisions tip, and is the floor to read the count
        # above against.
        after_a_refusal = [branch for branch in branches
                           if branch["status"] == STATUS_RAN and not branch.get("executed") and branch.get("solved")]
        if not own["solved"]:
            totals["own_episode_unrepaired"] += 1
            cell["own_episode_unrepaired"] += 1
            if repairing:
                totals["unrepaired_cases_one_forced_step_repairs"] += 1
                cell["unrepaired_cases_one_forced_step_repairs"] += 1
                first = min(repairing, key=lambda branch: (branch["state"], -float(branch["return"])))
                repairing_by_tool[str(first["tool"])] += 1
            if any(branch.get("arguments") != ARGUMENTS_SAMPLED for branch in repairing):
                totals["unrepaired_cases_one_forced_step_repairs_in_the_policys_own_decoding"] += 1
            if after_a_refusal:
                totals["unrepaired_cases_repaired_after_a_refused_call"] += 1
                cell["unrepaired_cases_repaired_after_a_refused_call"] += 1
        better = record.get("better") or []
        totals["cases_with_a_better_branch"] += int(bool(better))
        totals["states_with_a_better_branch"] += len(better)
        for item in better:
            repairs = bool(item["solved"]) and not own["solved"]
            better_by_tool[str(item["tool"])] += 1
            gains.append(float(item["gain"]))
            margins.append(float(item["margin"]))
            margin_of_repairs += float(item["margin"]) if repairs else 0.0
            totals["better_branches_that_repair_an_unrepaired_case"] += int(repairs)
            totals["better_branches_at_the_last_state"] += int(item["state"] == int(record["states"]) - 1)
            if item.get("arguments") == ARGUMENTS_BEAM:
                totals["better_branches_from_the_beam"] += 1
            if item.get("earlier_beam"):
                totals["better_branches_from_the_beam_at_an_earlier_state"] += 1
        seconds += float((record.get("seconds") or {}).get("total") or 0.0)

    def spread(values: list[float]) -> dict[str, Any]:
        ordered = sorted(values)
        return {"count": len(ordered), "min": ordered[0] if ordered else None,
                "median": ordered[len(ordered) // 2] if ordered else None, "max": ordered[-1] if ordered else None,
                "at_most_one_action_cost": sum(1 for value in ordered if value <= 0.05)}

    return {
        "contract": FORK_CONTRACT,
        "totals": dict(sorted(totals.items())),
        "better_branches_by_tool": dict(sorted(better_by_tool.items())),
        "first_repairing_branch_by_tool": dict(sorted(repairing_by_tool.items())),
        # ``margin`` is what a row is weighted by; ``gain`` is the same branches against the own return.
        "margin": {**spread(margins), "total": round(sum(margins), 6),
                   "total_of_branches_that_repair_an_unrepaired_case": round(margin_of_repairs, 6)},
        "gain": spread(gains),
        "by_class": {name: dict(sorted(cell.items())) for name, cell in sorted(by_class.items())},
        "seconds": round(seconds, 1),
    }


__all__ = [
    "ARGUMENTS_BEAM", "ARGUMENTS_GIVEN", "ARGUMENTS_GREEDY", "ARGUMENTS_SAMPLED", "FORK_CONTRACT", "FORK_SAMPLE",
    "ForkPolicy", "ForkSettings", "ForkStore", "STATUSES", "STATUS_DRIFTED", "STATUS_DUPLICATE", "STATUS_INVALID",
    "STATUS_NO_CALL", "STATUS_RAN", "better_branches", "class_of", "fork_case", "fork_roots", "harmful_branches",
    "kept_branch",
    "given_calls", "given_looks", "is_noop_inspect", "is_recorded_reduction", "offered_tools", "run_branch", "signature",
    "state_digest", "states_above_the_own_return",
    "summarize", "SCALAR_FORK_CONTRACT",
]
