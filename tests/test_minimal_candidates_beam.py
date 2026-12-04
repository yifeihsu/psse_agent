"""Unit tests for WP3a: domain-agnostic beam candidate decoding and rule-free fork scheduling."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from psse_env.dagger import research_policy_factory as factory
from psse_env.dagger.observation_modes import COMPLETE_HISTORY, HISTORY_RECORD_KEY
from psse_env.minimal import forks, truth
from psse_env.minimal.env import MinimalDiagnosisEnv
from psse_env.minimal.episode import ScriptedPolicy, run_episode
from psse_env.minimal.forks import (
    ARGUMENTS_BEAM,
    ARGUMENTS_GIVEN,
    ARGUMENTS_GREEDY,
    STATUS_DUPLICATE,
    STATUS_RAN,
    ForkSettings,
    better_branches,
    fork_case,
    signature,
    summarize,
)
from psse_env.minimal.kernel import NumericalKernel
from psse_env.minimal.policy import MinimalModelPolicy, PromptLimitError, forced_call_prefix
from psse_env.providers.scenario_generator import DEFAULT_COMPOUND_CLASSES, Round0ScenarioGenerator

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

GENERATOR_OPTIONS = dict(
    evidence_profile="scada_only",
    admission_mode="physical",
    normalized_residual_threshold=4.0,
    min_measurement_error_sigma=10.0,
)
ROOTS: dict[str, dict] = {}
ORDERS: dict[str, list[dict]] = {}
KERNEL: NumericalKernel | None = None


def setUpModule() -> None:
    global KERNEL
    from research.compound_errors.build_suite import envelope_of

    generator = Round0ScenarioGenerator(seed=11, **GENERATOR_OPTIONS)
    KERNEL = NumericalKernel()
    for name in ("control_meter", "meter_on_rx"):
        spec = next(item for item in DEFAULT_COMPOUND_CLASSES if item.name == name)
        root = envelope_of(generator._build_compound_class(spec, 1)[0])
        order = truth.orders(truth.truth_corrections(root), 1)[0]
        ROOTS[name], ORDERS[name] = root, order
    assert run_episode(_env(), ROOTS["control_meter"], ScriptedPolicy(ORDERS["control_meter"]))["score"]["solved"]


def _env(**options) -> MinimalDiagnosisEnv:
    return MinimalDiagnosisEnv(KERNEL, **options)


class ZeroRuleStaticTests(unittest.TestCase):
    def test_forks_module_contains_zero_references_to_correction_tools(self) -> None:
        forks_path = Path(forks.__file__).resolve()
        source = forks_path.read_text(encoding="utf-8")
        self.assertNotIn("CORRECTION_TOOLS", source)
        tree = ast.parse(source, filename=str(forks_path))
        names = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        } | {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        self.assertNotIn("CORRECTION_TOOLS", names)


@unittest.skipIf(torch is None, "torch is not installed")
class BeamCandidateGenerationTests(unittest.TestCase):
    def _make_model(self, completions: list[list[int]]):
        seen: dict = {}

        class Embeddings(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

        class StandInHFModel:
            def __init__(self) -> None:
                self.embeddings = Embeddings()
                self.calls = 0

            def get_input_embeddings(self):
                return self.embeddings

            def eval(self):
                return self

            def forward(self, input_ids, mm_token_type_ids=None):
                return input_ids, mm_token_type_ids

            def generate(self, **kwargs):
                self.calls += 1
                seen.clear()
                seen.update(kwargs)
                k = int(kwargs.get("num_return_sequences", 1))
                prefix = kwargs["input_ids"].repeat(k, 1)
                selected = completions[:k]
                max_len = max(len(row) for row in selected)
                pad_id = int(kwargs.get("pad_token_id") or 0)
                padded = [row + [pad_id] * (max_len - len(row)) for row in selected]
                suffix = torch.tensor(padded, dtype=prefix.dtype, device=prefix.device)
                return torch.cat((prefix, suffix), dim=-1)

        return StandInHFModel(), seen

    def test_generate_candidates_unforced_and_forced_respect_prefill_pad_and_beam_kwargs(self) -> None:
        # 4 distinct completion token rows of varying lengths (right-padded with 0 by HF generate).
        token_to_wire = {
            (101, 102): '<|tool_call>call:correct_parameters{line:1}<tool_call|>',
            (103, 104, 105): '<|tool_call>call:correct_parameters{line:5}<tool_call|>',
            (106,): '<|tool_call>call:inspect{view:<|"|>breakers<|"|>}<tool_call|>',
            (107, 108): '<|tool_call>call:finish{outcome:<|"|>unresolved<|"|>}<tool_call|>',
            # Forced completions (prepended with forced_ids=[41, 42]):
            (41, 42, 201, 202): '<|tool_call>call:correct_parameters{line:1}<tool_call|>',
            (41, 42, 203): '<|tool_call>call:correct_parameters{line:5}<tool_call|>',
        }
        model_unforced, seen_unforced = self._make_model([[101, 102], [103, 104, 105], [106], [107, 108]])
        bundle = factory._ModelBundle(
            model=model_unforced,
            processor=object(),
            model_id="google/gemma-4-12B-it",
            model_revision="f" * 40,
            adapter_snapshot_path="adapter",
        )
        policy = MinimalModelPolicy(bundle, architecture="gemma4_unified")
        suffix = policy._UNIFIED_GENERATION_SUFFIX
        observation = _env().reset(ROOTS["control_meter"])

        def decode(_processor, token_ids, *, pad_token_id):
            raw = [int(v) for v in token_ids.tolist()]
            while raw and raw[-1] == int(pad_token_id or 0):
                raw.pop()
            trimmed = len(token_ids.tolist()) - len(raw)
            return token_to_wire[tuple(raw)], len(raw), trimmed

        for bad_k in (0, -2, True, False, 1.5):
            with self.assertRaises(ValueError):
                policy.generate_candidates(observation, k=bad_k)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                policy.act_candidates(observation, k=bad_k)  # type: ignore[arg-type]

        # 9 prompt tokens -> 9 % 8 == 1 -> triggers 1 left prefill pad token!
        with patch.object(factory, "render_eval_text", return_value="prompt" + suffix), patch.object(
            factory,
            "tokenize_rendered_text",
            return_value={
                "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long),
                "attention_mask": torch.ones((1, 9), dtype=torch.long),
            },
        ), patch.object(factory, "get_stop_token_ids", return_value=[1]), patch.object(
            factory, "resolve_pad_token_id", return_value=0
        ), patch.object(factory, "decode_generated_response", side_effect=decode):
            actions = policy.act_candidates(observation, k=4, tool=None)

        self.assertEqual(seen_unforced["input_ids"].tolist(), [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
        self.assertEqual(seen_unforced["attention_mask"].tolist(), [[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
        self.assertEqual(
            (seen_unforced["do_sample"], seen_unforced["temperature"], seen_unforced["num_beams"], seen_unforced["num_return_sequences"]),
            (False, 1.0, 4, 4),
        )
        self.assertEqual(
            actions,
            [
                {"tool": "correct_parameters", "arguments": {"line": 1}},
                {"tool": "correct_parameters", "arguments": {"line": 5}},
                {"tool": "inspect", "arguments": {"view": "breakers"}},
                {"tool": "finish", "arguments": {"outcome": "unresolved"}},
            ],
        )
        records = policy.last_candidate_generations
        assert records is not None
        self.assertEqual(len(records), 4)
        self.assertEqual([r["completion_token_ids"] for r in records], [[101, 102], [103, 104, 105], [106], [107, 108]])
        self.assertTrue(all("forced_prefix_tokens" not in r for r in records))
        self.assertEqual(policy.last_action_metrics["candidate_beam_size"], 4)
        self.assertEqual(policy.last_action_metrics["prefill_pad_tokens"], 1)
        self.assertIsNone(policy.last_generation)  # candidate intervention never pollutes sampled rollout record

        # Forced tool="correct_parameters": 7 prompt tokens + 2 forced tokens = 9 conditioned tokens -> prefill_pad = 1.
        model_forced, seen_forced = self._make_model([[201, 202], [203]])
        forced_policy = MinimalModelPolicy(
            factory._ModelBundle(
                model=model_forced,
                processor=object(),
                model_id="google/gemma-4-12B-it",
                model_revision="f" * 40,
                adapter_snapshot_path="adapter",
            ),
            architecture="gemma4_unified",
        )
        with patch.object(factory, "render_eval_text", return_value="prompt" + suffix), patch.object(
            factory,
            "tokenize_rendered_text",
            return_value={
                "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long),
                "attention_mask": torch.ones((1, 7), dtype=torch.long),
            },
        ), patch.object(factory, "encode_text", return_value={"input_ids": [41, 42]}) as encode_mock, patch.object(
            factory, "get_stop_token_ids", return_value=[1]
        ), patch.object(factory, "resolve_pad_token_id", return_value=0), patch.object(
            factory, "decode_generated_response", side_effect=decode
        ):
            forced_actions = forced_policy.act_candidates(observation, k=2, tool="correct_parameters")
            with self.assertRaisesRegex(ValueError, "not a tool of this observation"):
                forced_policy.act_candidates(observation, k=2, tool="unknown_tool")

        self.assertEqual(encode_mock.call_args.args[1], forced_call_prefix("correct_parameters"))
        self.assertEqual(seen_forced["input_ids"].tolist(), [[0, 1, 2, 3, 4, 5, 6, 7, 41, 42]])
        self.assertEqual(
            forced_actions,
            [
                {"tool": "correct_parameters", "arguments": {"line": 1}},
                {"tool": "correct_parameters", "arguments": {"line": 5}},
            ],
        )
        forced_records = forced_policy.last_candidate_generations
        assert forced_records is not None
        self.assertEqual([r["completion_token_ids"] for r in forced_records], [[41, 42, 201, 202], [41, 42, 203]])
        self.assertEqual([r["forced_prefix_tokens"] for r in forced_records], [2, 2])
        self.assertEqual([r["generated_tokens"] for r in forced_records], [4, 3])

        # Verify k=1 on a non-sampling policy uses standard greedy kwargs (do_sample=False, temperature=0.0, num_beams=1).
        model_k1, seen_k1 = self._make_model([[106]])
        k1_policy = MinimalModelPolicy(
            factory._ModelBundle(
                model=model_k1,
                processor=object(),
                model_id="google/gemma-4-12B-it",
                model_revision="f" * 40,
                adapter_snapshot_path="adapter",
            ),
            architecture="gemma4_unified",
        )
        with patch.object(factory, "render_eval_text", return_value="prompt" + suffix), patch.object(
            factory,
            "tokenize_rendered_text",
            return_value={
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
            },
        ), patch.object(factory, "get_stop_token_ids", return_value=[1]), patch.object(
            factory, "resolve_pad_token_id", return_value=0
        ), patch.object(factory, "decode_generated_response", side_effect=decode):
            k1_raw = k1_policy.generate_candidates({HISTORY_RECORD_KEY: {"contract": COMPLETE_HISTORY}, **observation}, k=1)
        self.assertEqual(len(k1_raw), 1)
        self.assertEqual(
            (seen_k1["do_sample"], seen_k1["temperature"], seen_k1["num_beams"], seen_k1["num_return_sequences"]),
            (False, 0.0, 1, 1),
        )

    def test_generate_candidates_refuses_overlong_complete_history_prompt_and_deduplicates_signatures(self) -> None:
        model, _seen = self._make_model([[1], [2]])
        bundle = factory._ModelBundle(
            model=model,
            processor=object(),
            model_id="google/gemma-4-12B-it",
            model_revision="f" * 40,
            adapter_snapshot_path="adapter",
        )
        policy = MinimalModelPolicy(bundle, architecture="gemma4_unified")
        suffix = policy._UNIFIED_GENERATION_SUFFIX
        observation = _env().reset(ROOTS["control_meter"])
        limit = factory.usable_prompt_tokens()

        with patch.object(factory, "render_eval_text", return_value="prompt" + suffix), patch.object(
            factory,
            "tokenize_rendered_text",
            return_value={"input_ids": torch.zeros((1, limit + 1), dtype=torch.long)},
        ):
            with self.assertRaisesRegex(PromptLimitError, "refused, not cut"):
                policy.act_candidates(observation, k=4)
        self.assertTrue(policy.last_action_metrics["prompt_limit_refused"])
        self.assertIsNone(policy.last_candidate_generations)

        # Deduplication when two distinct token sequences normalize to the same canonical action signature,
        # plus graceful fallback to raw text on GateError.
        policy.generate_candidates = lambda whole, *, k, forced_prefix=None: [  # type: ignore[method-assign]
            {"text": '<|tool_call>call:correct_measurements{meters:[3]}<tool_call|>', "completion_token_ids": [11]},
            {"text": '{"name": "correct_measurements", "arguments": {"meters": [3]}}', "completion_token_ids": [12]},
            {"text": '<|tool_call>call:correct_measurements{meters:[5]}<tool_call|>', "completion_token_ids": [13]},
            {"text": "not a valid tool call", "completion_token_ids": [14]},
        ]
        deduped = policy.act_candidates(observation, k=4)
        self.assertEqual(
            deduped,
            [
                {"tool": "correct_measurements", "arguments": {"meters": [3]}},
                {"tool": "correct_measurements", "arguments": {"meters": [5]}},
                "not a valid tool call",
            ],
        )
        recs = policy.last_candidate_generations
        assert recs is not None
        self.assertEqual([r["beam_rank"] for r in recs], [0, 2, 3])
        self.assertEqual([r["completion_token_ids"] for r in recs], [[11], [13], [14]])


class ForkBeamIntegrationTests(unittest.TestCase):
    def test_state_beam_discovers_runner_up_argument_on_own_tool_with_zero_duplicates(self) -> None:
        """Pattern D wrong-object case: policy greedily picks a wrong meter on its own tool, while rank-1 of
        ``state_beam_size=4`` holds the true meter and repairs the case with zero duplicate rollouts."""
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        true_meter_call = copy.deepcopy(order[0])
        assert true_meter_call["tool"] == "correct_measurements"
        wrong_meter = 0 if true_meter_call["arguments"]["meters"] != [0] else 1
        wrong_meter_call = {"tool": "correct_measurements", "arguments": {"meters": [wrong_meter]}}

        class _WrongObjectBeamPolicy:
            def __init__(self) -> None:
                self.last_action_metrics = {"prompt_tokens": 8}
                self.last_generation: dict | None = None
                self.last_candidate_generations: list[dict] | None = None

            def _repaired_already(self, observation: dict) -> bool:
                return any(
                    rec["in_effect"] and signature({"tool": rec["tool"], "arguments": rec["arguments"]}) == signature(true_meter_call)
                    for rec in observation["modifications"]
                )

            def act(self, observation: dict) -> dict:
                if self._repaired_already(observation):
                    return {"tool": "finish", "arguments": {"outcome": "resolved"}}
                if not observation["history"]:
                    return copy.deepcopy(wrong_meter_call)
                return {"tool": "finish", "arguments": {"outcome": "resolved"}}

            def act_forced(self, observation: dict, tool: str) -> dict:
                self.last_generation = {"completion_token_ids": [7, 8, 9], "forced_prefix_tokens": 2}
                return {
                    "tool": tool,
                    "arguments": {
                        "inspect": {"view": "breakers"},
                        "correct_topology": {"breaker": "CB_NO_SUCH", "status": "open"},
                        "correct_parameters": {"line": 1},
                        "correct_measurements": copy.deepcopy(wrong_meter_call["arguments"]),
                        "undo": {},
                        "finish": {"outcome": "resolved"},
                    }[tool],
                }

            def act_candidates(self, observation: dict, *, k: int, tool: str | None = None) -> list:
                assert tool is None and k == 4
                if not observation["history"]:
                    # Rank 0 duplicates own_action; Rank 1 is the runner-up true meter on own_tool;
                    # Rank 2 duplicates greedy inspect(breakers); Rank 3 is an invalid raw string.
                    cands = [
                        copy.deepcopy(wrong_meter_call),
                        copy.deepcopy(true_meter_call),
                        {"tool": "inspect", "arguments": {"view": "breakers"}},
                        "malformed call",
                    ]
                else:
                    cands = [
                        {"tool": "finish", "arguments": {"outcome": "resolved"}},
                        {"tool": "finish", "arguments": {"outcome": "unresolved"}},
                    ]
                self.last_candidate_generations = [
                    {"beam_rank": idx, "completion_token_ids": [30 + idx], "parsed_action": copy.deepcopy(item)}
                    for idx, item in enumerate(cands)
                ]
                return cands

        payload = fork_case(
            root,
            env_factory=_env,
            policy=_WrongObjectBeamPolicy(),
            settings=ForkSettings(enabled=True, state_beam_size=4),
        )
        record = payload["record"]
        self.assertFalse(record["own"]["solved"])
        # Verify 0% duplicate action scheduling across every state!
        self.assertTrue(all(b["status"] != STATUS_DUPLICATE for b in record["branches"]))
        for state_idx in range(record["states"]):
            ran_at_state = [b for b in record["branches"] if b["state"] == state_idx and b["status"] == STATUS_RAN]
            sigs = [signature(b["action"]) for b in ran_at_state]
            self.assertEqual(len(sigs), len(set(sigs)))
            own_step_action = record["own"]["steps"][state_idx]["action"]
            self.assertNotIn(signature(own_step_action), sigs)

        beam_branches = [b for b in record["branches"] if b.get("arguments") == ARGUMENTS_BEAM]
        self.assertEqual(len(beam_branches), 1)
        self.assertEqual(
            (beam_branches[0]["state"], beam_branches[0]["tool"], beam_branches[0]["beam_rank"], beam_branches[0]["solved"]),
            (0, "correct_measurements", 1, True),
        )
        self.assertEqual(signature(beam_branches[0]["action"]), signature(true_meter_call))

        better_by_state = {item["state"]: item for item in better_branches(record)}
        self.assertIn(0, better_by_state)
        self.assertEqual(
            (
                better_by_state[0]["state"],
                better_by_state[0]["tool"],
                better_by_state[0]["arguments"],
                better_by_state[0]["beam_rank"],
                better_by_state[0]["solved"],
            ),
            (0, "correct_measurements", ARGUMENTS_BEAM, 1, True),
        )
        self.assertAlmostEqual(
            sum(item["margin"] for item in better_by_state.values()),
            better_by_state[0]["return"] - record["own"]["return"],
        )
        summary = summarize([record])
        self.assertEqual(summary["totals"]["branches_beam"], 1)
        self.assertEqual(summary["totals"]["unrepaired_cases_one_forced_step_repairs_in_the_policys_own_decoding"], 1)

    @staticmethod
    def _detour_policy(true_call: dict, first_call: dict):
        """A stand-in whose own episode makes ``first_call`` and then claims the case.  The state beam ranks the
        true correction second at the first state, and a forced ``correct_measurements`` writes it at any state."""

        class _DetourPolicy:
            def __init__(self) -> None:
                self.last_action_metrics = {"prompt_tokens": 8}
                self.last_generation: dict | None = None
                self.last_candidate_generations: list[dict] | None = None

            def act(self, observation: dict) -> dict:
                if not observation["history"]:
                    return copy.deepcopy(first_call)
                return {"tool": "finish", "arguments": {"outcome": "resolved"}}

            def act_forced(self, observation: dict, tool: str) -> dict:
                self.last_generation = {"completion_token_ids": [7, 8, 9], "forced_prefix_tokens": 2}
                return {
                    "tool": tool,
                    "arguments": {
                        "inspect": {"view": "breakers"},
                        "correct_topology": {"breaker": "CB_NO_SUCH", "status": "open"},
                        "correct_parameters": {"line": 1},
                        "correct_measurements": copy.deepcopy(true_call["arguments"]),
                        "undo": {},
                        "finish": {"outcome": "resolved"},
                    }[tool],
                }

            def act_candidates(self, observation: dict, *, k: int, tool: str | None = None) -> list:
                assert tool is None and k == 2
                if not observation["history"]:
                    cands = [copy.deepcopy(first_call), copy.deepcopy(true_call)]
                else:
                    cands = [
                        {"tool": "finish", "arguments": {"outcome": "resolved"}},
                        {"tool": "finish", "arguments": {"outcome": "unresolved"}},
                    ]
                self.last_candidate_generations = [
                    {"beam_rank": idx, "completion_token_ids": [30 + idx]} for idx, _ in enumerate(cands)
                ]
                return cands

        return _DetourPolicy()

    def test_earlier_beam_rows_teach_the_runner_up_at_the_first_state_beside_the_forced_repair_after_it(self) -> None:
        """The accuracy arm's first forks in small: the own episode corrects a healthy meter and claims the case.
        The beam's runner-up at that state is the true correction (repaired in two actions); the forced correction
        at the claim repairs the case too, one action later, and is the row of the comparison.  With
        ``earlier_beam_rows`` the runner-up is a row as well, weighted by its return above the own episode's."""
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        true_call = copy.deepcopy(order[0])
        wrong_meter = 0 if true_call["arguments"]["meters"] != [0] else 1
        wrong_call = {"tool": "correct_measurements", "arguments": {"meters": [wrong_meter]}}
        records: dict[bool, dict] = {}
        for option in (False, True):
            payload = fork_case(
                root,
                env_factory=_env,
                policy=self._detour_policy(true_call, wrong_call),
                settings=ForkSettings(enabled=True, min_gain=0.1, state_beam_size=2, earlier_beam_rows=option),
            )
            records[option] = payload["record"]
            # Both states' observations are kept either way: a row of either kind is rendered from them.
            self.assertEqual(sorted(payload["observations"]), ["0", "1"])
        self.assertEqual((records[False]["settings"]["earlier_beam_rows"], records[True]["settings"]["earlier_beam_rows"]), (False, True))
        # The forks themselves are the same: the option reads them, it does not run anything.
        strip = lambda record: [{k: v for k, v in branch.items() if k != "seconds"} for branch in record["branches"]]
        self.assertEqual(strip(records[False]), strip(records[True]))
        plain, more = records[False]["better"], records[True]["better"]
        own = records[True]["own"]["return"]
        self.assertFalse(records[True]["own"]["solved"])
        self.assertEqual(
            [(item["state"], item["tool"], item["arguments"], item["solved"]) for item in plain],
            [(1, "correct_measurements", ARGUMENTS_GREEDY, True)],
        )
        self.assertAlmostEqual(plain[0]["return"], 1.0 - 0.03)
        self.assertEqual(
            [(item["state"], item["arguments"], bool(item.get("earlier_beam"))) for item in more],
            [(0, ARGUMENTS_BEAM, True), (1, ARGUMENTS_GREEDY, False)],
        )
        self.assertEqual(more[1], plain[0])
        added = more[0]
        self.assertEqual(signature(added["action"]), signature(true_call))
        self.assertEqual((added["beam_rank"], added["solved"]), (1, True))
        for name, value in (("return", 1.0 - 0.02), ("reach", 1.0 - 0.03), ("ahead", own), ("gain", 0.98 - own), ("margin", 0.98 - own)):
            self.assertAlmostEqual(added[name], value, msg=name)
        totals = summarize([records[True]])["totals"]
        self.assertEqual((totals["better_branches_from_the_beam"], totals["better_branches_from_the_beam_at_an_earlier_state"]), (1, 1))
        # At the claim the beam's runner-up is the other outcome of ``finish``, which the harness had given.
        self.assertEqual(totals["branches_the_state_beam_also_proposed"], 1)

    def test_a_runner_up_that_repeats_a_forced_call_is_marked_on_that_branch_and_is_not_a_beam_row(self) -> None:
        """The own episode looks and claims the case.  The beam's runner-up at the first state is the true
        correction, which the forced ``correct_measurements`` had written already: it is not run twice, the forced
        branch carries the beam's rank, and ``earlier_beam_rows`` does not read it (a forced tool's row stays where
        the comparison puts it)."""
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        true_call = copy.deepcopy(order[0])
        look = {"tool": "inspect", "arguments": {"view": "estimate"}}
        record = fork_case(
            root,
            env_factory=_env,
            policy=self._detour_policy(true_call, look),
            settings=ForkSettings(enabled=True, min_gain=0.1, state_beam_size=2, earlier_beam_rows=True),
        )["record"]
        self.assertEqual([b for b in record["branches"] if b.get("arguments") == ARGUMENTS_BEAM], [])
        self.assertTrue(all(b["status"] != STATUS_DUPLICATE for b in record["branches"]))
        marked = [(b["state"], b["tool"], b["arguments"], b["state_beam_rank"]) for b in record["branches"] if "state_beam_rank" in b]
        self.assertEqual(marked, [(0, "correct_measurements", ARGUMENTS_GREEDY, 1), (1, "finish", ARGUMENTS_GIVEN, 1)])
        at_the_start = next(b for b in record["branches"] if b["state"] == 0 and b["tool"] == "correct_measurements")
        self.assertTrue(at_the_start["solved"])
        self.assertAlmostEqual(at_the_start["return"], 1.0 - 0.02)
        # It ends above the forced correction one state later (0.97), by the look it saves, and is no row.
        self.assertEqual(
            [(item["state"], item["tool"], item["arguments"]) for item in record["better"]],
            [(1, "correct_measurements", ARGUMENTS_GREEDY)],
        )
        self.assertEqual(summarize([record])["totals"]["branches_the_state_beam_also_proposed"], 2)

    def test_tool_beam_discovers_runner_up_argument_on_other_tool_and_checks_prefix_canonical(self) -> None:
        """``tool_beam_size=2`` decodes top-2 forced candidates per non-own tool, discovering a runner-up
        argument when rank-0 of that tool chooses the wrong object, and preserves ``prefix_canonical``."""
        root, order = ROOTS["control_meter"], ORDERS["control_meter"]
        true_meter_call = copy.deepcopy(order[0])
        wrong_meter = 0 if true_meter_call["arguments"]["meters"] != [0] else 1
        wrong_meter_call = {"tool": "correct_measurements", "arguments": {"meters": [wrong_meter]}}
        checked_prefixes: list[tuple[str, list[int]]] = []

        class _ToolBeamPolicy:
            def __init__(self) -> None:
                self.last_action_metrics = {"prompt_tokens": 8}
                self.last_candidate_generations: list[dict] | None = None

            def act(self, observation: dict) -> dict:
                if any(
                    rec["in_effect"] and signature({"tool": rec["tool"], "arguments": rec["arguments"]}) == signature(true_meter_call)
                    for rec in observation["modifications"]
                ):
                    return {"tool": "finish", "arguments": {"outcome": "resolved"}}
                # At state 0, policy prematurely calls finish(resolved) without acting.
                return {"tool": "finish", "arguments": {"outcome": "resolved"}}

            def act_candidates(self, observation: dict, *, k: int, tool: str | None = None) -> list:
                assert tool is not None and k == 2
                if tool == "correct_measurements":
                    cands = [copy.deepcopy(wrong_meter_call), copy.deepcopy(true_meter_call)]
                elif tool == "correct_parameters":
                    cands = [
                        {"tool": "correct_parameters", "arguments": {"line": 1}},
                        {"tool": "correct_parameters", "arguments": {"line": 2}},
                    ]
                elif tool == "inspect":
                    cands = [
                        {"tool": "inspect", "arguments": {"view": "estimate"}},
                        {"tool": "inspect", "arguments": {"view": "breakers"}},
                    ]
                elif tool == "correct_topology":
                    cands = [{"tool": "correct_topology", "arguments": {"breaker": "CB_NO_SUCH", "status": "open"}}]
                else:
                    cands = [{"tool": tool, "arguments": {}}]
                self.last_candidate_generations = [
                    {
                        "beam_rank": idx,
                        "completion_token_ids": [51, 52, 60 + idx],
                        "forced_prefix_tokens": 2,
                        "parsed_action": copy.deepcopy(item),
                    }
                    for idx, item in enumerate(cands)
                ]
                return cands

        def canonical(_obs, action, forced_ids):
            checked_prefixes.append((action["tool"], list(forced_ids)))
            return list(forced_ids) == [51, 52]

        payload = fork_case(
            root,
            env_factory=_env,
            policy=_ToolBeamPolicy(),
            settings=ForkSettings(enabled=True, tool_beam_size=2),
            canonical=canonical,
        )
        record = payload["record"]
        self.assertFalse(record["own"]["solved"])
        self.assertTrue(all(b["status"] != STATUS_DUPLICATE for b in record["branches"]))

        meter_branches = [b for b in record["branches"] if b["tool"] == "correct_measurements"]
        self.assertEqual([(b["beam_rank"], b["solved"], b["arguments"]) for b in meter_branches], [(0, False, ARGUMENTS_BEAM), (1, True, ARGUMENTS_BEAM)])
        self.assertTrue(all(b["forced_prefix_tokens"] == 2 and b["prefix_canonical"] is True for b in meter_branches))
        self.assertGreaterEqual(len(checked_prefixes), 2)

        # Finish remains grammar-enumerated via ARGUMENTS_GIVEN, never beam-forced.
        finish_branches = [b for b in record["branches"] if b["tool"] == "finish"]
        self.assertEqual([b["arguments"] for b in finish_branches], [ARGUMENTS_GIVEN])

        better = record["better"]
        self.assertEqual(len(better), 1)
        self.assertEqual(
            (better[0]["state"], better[0]["tool"], better[0]["arguments"], better[0]["beam_rank"], better[0]["solved"]),
            (0, "correct_measurements", ARGUMENTS_BEAM, 1, True),
        )
        # Verify default tool_beam_size=1 still uses ARGUMENTS_GREEDY without needing act_candidates.
        self.assertEqual(ForkSettings().tool_beam_size, 1)
        self.assertEqual(ForkSettings().state_beam_size, 0)
        self.assertEqual(ARGUMENTS_GREEDY, "own_decoding")


if __name__ == "__main__":
    unittest.main()
