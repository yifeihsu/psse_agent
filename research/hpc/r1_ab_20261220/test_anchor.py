"""CPU integration tests for R0-B's frozen likelihood and free greedy probe."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from psse_env.dagger import preliminary_e2b_eval as limits
from psse_env.dagger.release_factories import _ModelBundle
from psse_env.minimal.env import CONTRACT
from psse_env.minimal.forks import signature, state_digest
from psse_env.minimal.policy import MinimalModelPolicy
from psse_env.rl.prompt_digest import prompt_token_digest
from psse_env.research_models import get_research_model_spec
if __package__:
    from . import anchor
else:
    import anchor


OBS = dict(contract=CONTRACT, budget=dict(used=0, limit=16), current_version=0, modifications=[],
           history=[], breaker_model=True, versions=[dict(version=0, estimate=dict(converged=False))])
L2 = dict(tool="correct_parameters", arguments={"line": 2})
L19 = dict(tool="correct_parameters", arguments={"line": 19})
UNDO = dict(tool="undo", arguments={})


def wire(a):
    arg = ",".join(f"{k}:{v}" for k, v in a["arguments"].items())
    return "<|tool_call>call:"+a["tool"]+"{"+arg+"}<tool_call|><|tool_response>"


class Processor:
    pad_token_id = 0
    eos_token_id = 1
    def apply_chat_template(self, messages, **options):
        prompt = "obs=" + messages[1]["content"] + "<|turn>model\n"
        if options["add_generation_prompt"]:
            return prompt + "<|channel>thought\n<channel|>"
        call = messages[-1]["tool_calls"][0]["function"]
        return prompt + wire(dict(tool=call["name"],arguments=call["arguments"]))

    def __call__(self, text, return_tensors):
        return {"input_ids":torch.tensor([list(map(ord,text))])}

    def convert_tokens_to_ids(self, token):
        return None

    def decode(self, tokens, **kwargs):
        return "".join(map(chr,tokens.tolist()))


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.randn(128,128, generator=torch.Generator().manual_seed(15)))
        self.forwards = self.decodes = 0
        self.answer = wire(UNDO)

    def forward(self,input_ids,attention_mask,mm_token_type_ids,logits_to_keep,use_cache):
        self.forwards += 1
        assert not self.training and not torch.is_grad_enabled() and not use_cache
        assert torch.equal(attention_mask,torch.ones_like(input_ids))
        assert torch.equal(mm_token_type_ids,torch.zeros_like(input_ids))
        return SimpleNamespace(logits=self.table[input_ids[:,-logits_to_keep:]])

    def generate(self,input_ids,mm_token_type_ids,**kw):
        self.decodes += 1
        assert not self.training and not torch.is_grad_enabled() and not kw["do_sample"]
        assert torch.equal(mm_token_type_ids,torch.zeros_like(input_ids))
        return torch.cat([input_ids,torch.tensor([list(map(ord,self.answer))])],dim=-1)


class TestAnchor(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext
        stack(patch.object(limits,"MAX_NEW_TOKENS",256))
        stack(patch.object(limits,"MAX_INPUT_TOKENS",32768))
        spec=get_research_model_spec("12b")
        self.model=TinyLM()
        self.policy=MinimalModelPolicy(_ModelBundle(model=self.model,processor=Processor(),model_id=spec.model_id,
            model_revision=spec.revision,adapter_snapshot_path="dummy"),architecture=spec.architecture)
        self.loader=stack(patch.object(anchor,"minimal_policy_factory",return_value=self.policy))
        self.scorer=anchor.AnchorScorer("dummy")

    def test_full_calls_and_unconstrained_greedy(self):
        scorer=self.scorer
        actions=[L19,L2,L19]
        p,_=self.policy.prompt_token_ids(self.policy.render_prompt(self.policy._whole(OBS))[0])
        sha=prompt_token_digest(p)
        q=scorer.score(OBS,actions,expected_prompt_digest=sha,expected_state_digest=state_digest(OBS))
        self.assertEqual(q["greedy"],UNDO)
        self.assertEqual(q["greedy_signature"],signature(UNDO))
        self.assertEqual(q["signatures"],list(map(signature,actions)))
        self.assertEqual(q["prompt_tokens"],len(p))
        self.assertEqual(q["prompt_digest"],sha)
        self.assertEqual(q["completion_tokens"],list(map(len,map(wire,actions))))
        logp=self.model.table.log_softmax(-1)
        for a,measured in zip(actions,q["scores"]):
            sequence=[p[-1],*map(ord,wire(a))]
            expected=logp[sequence[:-1],sequence[1:]].sum().item()
            self.assertAlmostEqual(expected,measured,places=5)
        self.assertFalse(self.model.table.requires_grad)
        self.assertIs(scorer.policy,self.policy)
        self.assertEqual(scorer.score(OBS,[])["greedy"],UNDO)
        self.assertIsNone(scorer.score(OBS,[L2],greedy=False)["greedy_signature"])
        self.assertEqual(self.model.decodes,2)
        self.loader.assert_called_once()
        self.assertFalse(self.loader.call_args.kwargs["cache"])
        json.dumps(q,allow_nan=False)

    def test_mismatch_and_bad_candidate(self):
        for kwargs in [dict(expected_prompt_digest="wrong"),dict(expected_state_digest="wrong")]:
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                self.scorer.score(OBS,[L2],**kwargs)
        with self.assertRaises(ValueError):
            self.scorer.score(OBS,[dict(tool=None)])
        with self.assertRaises(ValueError):
            self.scorer.score(OBS,[dict(tool="made_up",arguments={})])
        self.assertEqual((self.model.decodes,self.model.forwards),(0,0))

    def test_limits(self):
        original=self.scorer.score(OBS,[],greedy=False)["prompt_tokens"]
        with self.assertRaisesRegex(ValueError,"greedy input limit"):
            anchor.AnchorScorer("dummy",max_input_tokens=original+255).score(OBS,[L2])
        with self.assertRaisesRegex(ValueError,"max_length"):
            anchor.AnchorScorer("dummy",max_length=original+1).score(OBS,[L2])
        with patch.dict(self.scorer.limits,max_length=original+1):
            with self.assertRaisesRegex(ValueError,"truncate"):
                self.scorer.score(OBS,[L2])
        with patch.dict(self.scorer.limits,max_new_tokens=len(wire(L2))-1):
            with self.assertRaisesRegex(ValueError,"over-budget"):
                self.scorer.score(OBS,[L2])
        self.assertEqual((self.model.decodes,self.model.forwards),(0,0))

    def test_generation_guard_and_truncation(self):
        self.model.answer="x"*256
        q=self.scorer.score(OBS,[])
        self.assertTrue(q["greedy_hit_limit"])
        self.assertIsNone(q["greedy_signature"])
        with patch.object(self.policy,"act",return_value=UNDO):
            self.policy._last_generation["prompt_token_digest"]="other"
            with self.assertRaisesRegex(RuntimeError,'free decode'):
                self.scorer.score(OBS,[L2])
        self.assertEqual(self.model.forwards,0)

    def test_score_finiteness_and_length(self):
        for t in [torch.tensor([]),torch.full((len(wire(L19)),),float("nan"))]:
            with patch.object(anchor,"completion_logprobs",return_value=t):
                with self.assertRaises((ValueError,RuntimeError)):
                    self.scorer.score(OBS,[L19])

if __name__=="__main__":
    unittest.main()
