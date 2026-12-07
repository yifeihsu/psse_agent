"""One local update per arm on a randomly initialized tiny transformer.

This exercises real PEFT reference switching, checkpointed backward and
mixed precision. The token IDs, actions and rewards are synthetic. It
does not load a pretrained checkpoint or evaluate diagnosis performance.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import replace

from psse_env.rl.rows import build_step_row
from psse_env.rl.update import UpdateSettings, completion_logprobs, policy_gradient_update


def smoke(device, *, scalar=False):
    import torch
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(72)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            use_cache=False,
        )
    ).to(device, dtype=dtype)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    template = get_peft_model(base, cfg)
    template.add_adapter("reference", cfg)
    template.set_adapter("default")
    with torch.no_grad():
        state = dict(template.named_parameters())
        for name, p in state.items():
            if ".reference." in name:
                p.copy_(state[name.replace(".reference.", ".default.")])
                p.requires_grad_(False)
    template.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    template.enable_input_require_grads()
    template.eval()

    def scores(model, group):
        with torch.no_grad():
            return [float(completion_logprobs(model, row).sum()) for row in group.rows]

    def pair(root, offset):
        return [
            build_step_row(
                root=root,
                sample_index=i,
                step=1,
                advantage=1.0 if i else -1.0,
                prompt_ids=[1, 4 + offset, 7],
                completion_ids=[13 + i, 19, 2],
                max_length=32,
            )
            for i in range(2)
        ]

    a, b = pair("repair", 0), pair("retain", 1)
    b[0].advantage, b[1].advantage = 1.0, -1.0
    for row in a + b:
        row.sampling_logprobs = completion_logprobs(template, row).detach().cpu().tolist()
    pa, pb = ([sum(x.sampling_logprobs) for x in rows] for rows in (a, b))
    if scalar:
        from psse_env.rl.scalar_counterfactual import ScalarGroup, ScalarUpdate, group_terms

        improve = ScalarGroup("repair", 1, a, pa, [-0.4, 0.9])
        protect = ScalarGroup("retain", 1, b, pb, [0.9, -0.4])
        plans = [("A", []), ("G-R", [improve, protect])]
    else:
        from psse_env.rl.counterfactual import CandidateGroup, CounterfactualUpdate, group_terms

        improve = CandidateGroup("repair", 1, "soft", a, pa, [-0.4, 0.9], [False, True])
        protect = CandidateGroup("retain", 1, "protect", b, pb, [0.9, -0.4], [True, False])
        plans = [("E", [improve]), ("A", []), ("D", [replace(improve, kind="hard")]), ("G", [improve, protect])]
    out = dict(
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        dtype=str(dtype),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        peft=peft.__version__,
        arms={},
    )
    for arm, groups in plans:
        model = copy.deepcopy(template)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        if scalar:
            aux = ScalarUpdate(["repair", "retain"], groups, arm=arm)
        else:
            shared = out["arms"]["E"]["lambda_I"] if arm in ("D", "G") else None
            aux = CounterfactualUpdate(["repair", "retain"], groups, arm=arm, shared_lambda_i=shared)
        result = policy_gradient_update(
            model,
            a + b,
            UpdateSettings(
                learning_rate=1.5e-5,
                beta_kl=0.04,
                max_row_grad_norm=1.0,
                chunk_by="group",
                clip_ratio=0.2,
                dual_clip_ratio=3.0,
                max_on_policy_log_ratio=0.2,
                first_step_baseline="own",
            ),
            auxiliary=aux,
        )
        moved = [n for n, p in model.named_parameters() if not torch.equal(p.detach(), before[n])]
        if not moved or any(".default." not in n for n in moved) or model.active_adapter != "default":
            raise AssertionError(f"unexpected trainable/reference movement: {moved}")
        step = result.auxiliary["steps"][0]
        if result.optimizer_steps != 1 or not math.isfinite(step["pre_clip_norm"]):
            raise AssertionError("invalid optimizer step")
        out["arms"][arm] = dict(
            **aux.weights,
            moved_tensors=len(moved),
            pre_clip_norm=step["pre_clip_norm"],
            ratios=step["result"]["weighted_norm_ratios"],
            max_recompute_delta=max((g["max_recompute_delta"] for g in step["result"]["groups"]), default=0.0),
            post_repair_loss=group_terms(improve, scores(model, improve))["loss"],
        )
        after = group_terms(protect, scores(model, protect))
        if scalar:
            out["arms"][arm]["post_preserve_loss"] = after["loss"]
            if arm == "G-R":
                ratios = step["result"]["weighted_norm_ratios"]
                if not (math.isclose(ratios["I"], .20) and math.isclose(ratios["P"], .10)):
                    raise AssertionError("unexpected first-step gradient calibration")
        else:
            out["arms"][arm]["post_failure_mass"] = after["failure_mass"]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--scalar", action="store_true", help="Run the scalar-return A/G-R comparison")
    args = parser.parse_args()
    print(json.dumps(smoke(args.device, scalar=args.scalar), indent=2, allow_nan=False))
