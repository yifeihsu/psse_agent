"""Tokens of the sampled prompts of a ``build_suite_v2`` output folder, through the model's own chat template.

    <python with a transformers that loads the Gemma 4 tokenizer> count_tokens_v2.py FOLDER SNAPSHOT_DIR

Reads ``prompts.jsonl`` (three prompts per sampled case, in the order first state, both views shown, end of the
true diagnosis with both views shown) and writes ``prompt_tokens.json``.  Only the tokenizer and the template
are loaded, never the model: the count is the same for every Gemma 4 size (they share the tokenizer).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

STAGES = ("first", "both_views", "after_true_diagnosis_with_both_views")


def main() -> int:
    from transformers import AutoProcessor

    folder, snapshot = Path(sys.argv[1]), sys.argv[2]
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    by_case: dict[str, list[dict]] = defaultdict(list)
    for line in (folder / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_case[row["scenario_id"]].append(row)
    counts: dict[str, list[int]] = defaultdict(list)
    chars: dict[str, list[int]] = defaultdict(list)
    per_class: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for rows in by_case.values():
        if len(rows) != len(STAGES):
            raise SystemExit(f"{rows[0]['scenario_id']}: {len(rows)} prompts, expected {len(STAGES)}")
        for stage, row in zip(STAGES, rows):
            messages = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
            text = processor.apply_chat_template(messages, tools=row["tools"], tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            counts[stage].append(len(ids))
            chars[stage].append(len(text))
            per_class[row["class"]][stage].append(len(ids))
    out = {
        "tokenizer": f"{type(tokenizer).__name__} of {Path(snapshot).parent.parent.name.replace('models--', '').replace('--', '/')}",
        "prompts": int(sum(len(values) for values in counts.values())),
        "stages": {stage: {"median": int(np.median(counts[stage])), "max": int(max(counts[stage])), "min": int(min(counts[stage])),
                           "chars_per_token": float(sum(chars[stage]) / sum(counts[stage]))} for stage in STAGES},
        "largest_by_class": {name: {stage: int(max(values)) for stage, values in stages.items()} for name, stages in sorted(per_class.items())},
    }
    (folder / "prompt_tokens.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out["stages"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
