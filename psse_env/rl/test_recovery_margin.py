from dataclasses import replace
import math
from unittest.mock import patch
import pytest

torch=pytest.importorskip("torch")
from .test_scalar_counterfactual import group
from .test_update import _TinyLM
from .recovery_margin import stream_margin, terms, MarginUpdate, RATIO, MARGIN
from .update import completion_logprobs


def test_hinge_invariance_and_selection():
    assert terms([.55,.54],[0.,-1.])["loss"]==0.
    assert terms([.8,.55,-.1,-.7],[-4,-3,-4,-1])==dict(pos=1,neg=3,gap=-2,shortfall=MARGIN+2,loss=(MARGIN+2)**2)
    assert terms([1,0],[-22,-3])==terms([.55,-1],[-19,0])
    for values in ([.54,.1],[.55,.99],[float("nan"),.9]):
        with pytest.raises(ValueError):terms(values,[-2.,-3.])


@pytest.mark.parametrize("values",[(-.55,.94,.2),(.98,-.55,.95)])
def test_two_graphs_equal_joint_autograd(values):
    m=_TinyLM()
    g=group(values=values)
    z=torch.stack([completion_logprobs(m,row).sum()for row in g.rows])
    delta=z[[r>=.55 for r in values]].max()-z[[r<.55 for r in values]].max()
    loss=(MARGIN-delta).relu().square()
    ref=torch.autograd.grad(loss,m.table)[0]
    state=torch.get_rng_state()
    result=stream_margin(m,g,1.5)
    assert result["loss"]==pytest.approx(loss.item(),abs=2e-5)
    assert result["max_recompute_delta"]==0
    assert torch.equal(state,torch.get_rng_state())
    grad=m.table.grad if m.table.grad is not None else torch.zeros_like(m.table)
    torch.testing.assert_close(grad,1.5*ref,rtol=2e-5,atol=2e-6)


def test_stream_dropout_rng_and_nonzero_gradient():
    class Stochastic(_TinyLM):
        def __init__(self):
            super().__init__()
            self.dropout=torch.nn.Dropout(.7)
        def forward(self,*args,**kwargs):
            out=super().forward(*args,**kwargs)
            out.logits=self.dropout(out.logits)+.01*torch.rand_like(out.logits)
            return out
    m=Stochastic()
    rng=torch.get_rng_state()
    r=stream_margin(m,group(),.1)
    assert m.training and m.dropout.training and torch.equal(rng,torch.get_rng_state())
    assert r["max_recompute_delta"]==0 and r["loss"]>0 and torch.linalg.norm(m.table.grad)>0


def test_dynamic_bound_handles_empty_and_rollback():
    model=_TinyLM()
    cal=[]
    def init(v,*_):
        cal.append(v)
        return v
    g=group()
    u=MarginUpdate(["a","b"],[g],identity="r1",read_initial=lambda: cal[0]if cal else None,save_initial=init)
    def apply(ids=("a","b")):
        return u.apply(model,roots=ids,chunk_index=0,chunk_count=1)
    assert apply()["ratio"]==0. and model.table.grad is None and not cal
    first=torch.ones_like(model.table)
    for b in (first, first*.01, first*100):
        model.table.grad=b.clone()
        r=apply()
        ratio=torch.linalg.vector_norm(model.table.grad-b)/torch.linalg.vector_norm(b)
        assert r["ratio"]<=RATIO+1.e-6 and r["ratio"]==pytest.approx(float(ratio),abs=1.e-6)
        assert r["multiplier"]<=cal[0]
    assert len(cal)==1 and cal[0]>0
    model.table.grad=first.clone()
    assert apply(("b",))["ratio"]==0.
    with patch("psse_env.rl.recovery_margin.stream_margin",side_effect=RuntimeError("abort")):
        with pytest.raises(RuntimeError,match="abort"):apply()
    torch.testing.assert_close(model.table.grad,first,atol=0,rtol=0)


def test_direction_and_per_case_weight_and_unknowns():
    m=_TinyLM()
    gs=[group(),group(state=1),group("b"),group("c",values=(.95,-.3,.92))]
    up=MarginUpdate(["a","b","c"],gs,identity="a",read_initial=lambda:.02,save_initial=None)
    m.table.grad=torch.ones_like(m.table)
    r=up.apply(m,roots=("a","b","c"),chunk_index=0,chunk_count=1)
    assert [s["scale"]for s in r["groups"]]==[.125,.125,.25,.5]
    for invalid in ([group("d")],[group(),group()],[group(values=(.95,.96,.97))]):
        with pytest.raises(ValueError):MarginUpdate(["a"],invalid,identity="a",read_initial=None,save_initial=None)
