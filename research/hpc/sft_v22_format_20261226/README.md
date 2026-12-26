# Prompt-format experiment: the same samples in the classic prompt and in `compact_v1` (`sft_v22_format_20261226`)

Prepared 2026-12-26. **Nothing is deployed and no job is submitted.** Work directory on the cluster, once deployed:
`/scratch/yx3882/sft_v22_format_20261226`, job prefix `fmt22-`.

## The question

Does a model learn as well from a prompt whose tables are written with fewer tokens, and how much cheaper is a step?
Two passes from the base model that differ in one thing, the way the prompt is written:

| Arm | Prompt | Tokens a row (mean) | Whole row set | Arithmetic of a forward pass |
|---|---|---:|---:|---:|
| `classic` | as SFT-v2.1 | 12,978 | 597.7 M | 100% |
| `compact_v1` | `psse_env/minimal/compact_format.py` | 9,159 | 421.8 M | 63% (69% with the windowed kernel) |

Token counts are the model's tokenizer on every 20th row (2,303 rows): median 13,319 against 9,557, largest 20,551
against 14,852. `compact_v1` holds 29.4% fewer tokens. Against SFT-v2.1 as trained (722.8 M tokens) the classic arm's
rows are 17% fewer tokens and the compact arm's 42% fewer.

Everything else is equal: the same 46,054 rows in the same order (the files hold the same example ids line by line),
the seed, the learning-rate schedule, the LoRA, two cards in bf16, four rows a step, and the trainer call of the
SFT-v2.1 base pass (`test_cell.py` compares the two calls option by option).

## The format

Three changes, each on top of the one before (`compact_format.FORMATS`):

1. **The meters beside their residuals** (`joined_v1`). The meters table goes; each meter is written in the bus or line
   table as `index:reading`, in a column next to the residual it belongs to. Exact.
2. **Whole numbers of a unit per column** (`joined_scaled_v1`). `10594` for `1.0594`: the same digits without the
   decimal point and the leading zero. Voltages and readings in 1e-4 per unit, line parameters in 1e-5, angles in 0.01
   degree, normalized residuals and multipliers in 0.01. A cell that does not fit its unit keeps its classic text.
   Exact.
3. **The phasors and the spectra in units** (`compact_v1`). The phase and positive-sequence magnitudes in 1e-5 per
   unit, the two sequence powers `p2` and `p0` in 1e-9, the other magnitudes in 1e-7; `fit` as it is. This is the
   one change that drops digits: the classic text has six significant digits of quantities read with a noise of about
   1e-4 per unit. At 1e-9 no case without a high-impedance fault or an unbalance has an all-zero power column.

The first two read back as the classic text byte for byte, and the rewrite checks that on every prompt before it
returns. The system prompt's legend names the units (190 tokens more than the classic one). The tool list and the
target calls are unchanged: no tool takes a number from the tables.

The format is a rewrite of the text `psse_env/minimal/observation.py` renders, by one function for training rows and
for the run-time policy (`observation.messages(observation, prompt_format)`), so the two cannot drift apart. A
training folder records its format (`prompt_format.json`); `research.minimal_env.evaluate` and the policy refuse to
prompt an adapter in another one. **The RL drivers are not wired for it**: they call the policy without a format,
which now refuses an adapter trained on `compact_v1` instead of mixing two formats in one run.

## The rows

`research.minimal_env.format_rows` selects from the 54,566 SFT-v2.1 training rows:

| Part | Rows |
|---|---:|
| Protected rows (the selection of the SFT-v2.2 sets B and D) | 35,276 |
| Decisions that selection leaves without a row, one row each | 584 |
| The copies of the kept rows of the eleven compound classes | 10,194 |
| **Kept** | **46,054** |

- A decision is a case, the state of its current version, the call taken, and the evidence on the screen. Every one of
  the 27,061 decisions of SFT-v2.1 keeps a row. The 584 restored ones are all taken with a phasor or a spectra table in
  view (324 `finish`, 96 `correct_parameters`, 91 `correct_measurements`, 73 `inspect`).
- With the copies kept, the classes keep the shares SFT-v2.1 trained on: conventional compound 44.3% (44.7% in v2.1,
  27.7% in B), with a disturbance 50.1% (49.9%; 65.1%).

| Target tool | SFT-v2.1 | B and D | Here |
|---|---:|---:|---:|
| `finish` | 14,515 | 6,322 | 8,934 |
| `inspect` | 10,451 | 7,550 | 9,519 |
| `correct_topology` | 6,461 | 3,841 | 6,461 |
| `correct_parameters` | 6,170 | 2,995 | 5,047 |
| `correct_measurements` | 2,896 | 1,325 | 2,020 |
| `undo` | 3,496 | 2,666 | 3,496 |
| the four disturbance tools | 10,577 | 10,577 | 10,577 |

The local build is in `output/sft_v22_format_20261226/rows` (not tracked; 32 seconds with 12 workers). Its checksums are
in `expected_rows.json`. The SFT-v2.1 rows on the cluster have the checksum of the local source (read 2026-12-26), so
the rows stage there writes the same files, and it stops if it does not. Checked independently on the local build: the
protected rows are exactly the rows `selection.csv` of the other session marks, and the 584 are the rows its rule adds.

## The pilot

Each arm trains the first `PILOT_STEPS` (384) optimizer steps of a whole pass over its rows (11,514 steps). The
learning-rate schedule is the whole pass's, and the trainer is told to stop (`PSSE_SFT_STOP_AFTER_STEP`, new in
`psse_env/sft/research_cli.py`). So:

- step 384 of an arm is trained like step 384 of the SFT-v2.1 pass (the same rate, 1,536 rows), whose checkpoint is
  being evaluated on the same 128 cases;
- the arm that is kept goes on from its checkpoint instead of starting again: remove its `pilot.done`,
  `training/lora` and `training/research_run.json`, and submit the pilot with a larger `PILOT_STEPS`.

What is read at the end (`compare_arms.py` writes `out/comparison/comparison.md`):

- the validation loss at steps 128, 256 and 384 on the 256 validation rows, each arm in its own format;
- tokens and seconds a step (the training job logs when each checkpoint appears);
- three evaluations of each arm's adapter, greedy, in its own format: the 128 development cases free, the same with
  the spectra looked at first, and the 300 old cases (conventional compound errors). The arms are paired case by case
  with an exact test.

**What this can and cannot show.** One run per arm. On 128 paired cases, and on 300, the test sees a difference only
from 6 cases that one arm solves and the other does not, with none the other way. Whether a 384-step model solves
enough cases to tell the arms apart is not known before the checkpoint-384 evaluation of the SFT-v2.1 pass reports;
`PILOT_STEPS` can be raised. The seconds a step are comparable only where both arms ran on the same kind of card.

**Rough cost** (by arithmetic and the SFT-v2.1 pass's 45 s a step; the experiment measures it): the classic pilot
about 5.5 hours on two cards, the compact one about 3.5; the evaluations about 30 card-hours an arm, most of it the
300 old cases (`EVAL_NAMES` in `cell.env`).

`FMT_ATTN=sdpa_windowed` trains both arms with the windowed attention kernel (1.82 times faster a step on the
classic rows, measured 2026-12-26). Default: the stock kernel, as the SFT-v2.1 pass. It must be the same in both arms.

## How to run it

Each of these needs the user's word.

```bash
# 1. from this checkout, with the branch committed: source only, submits nothing
bash research/hpc/sft_v22_format_20261226/deploy_from_windows.sh <commit40>
# 2. on torch
CELL=/scratch/yx3882/sft_v22_format_20261226/source/research/hpc/sft_v22_format_20261226
bash $CELL/submit_cell.sh rows      # one CPU job: both arms' rows, checked, and their row gates
bash $CELL/submit_cell.sh smoke     # four steps of each arm on 200 rows
bash $CELL/submit_cell.sh pilot     # each arm: a chain of four links, its seal, its three evaluations
bash $CELL/status_cell.sh
```

`submit_cell.sh all` does the three in one call, each waiting for the one before. A link that ends an arm's pilot
cancels the links still waiting; the evaluations wait for a small CPU job (the seal), not for a link.

## Files

| File | What it is |
|---|---|
| `cell.env` | the settings (those of the SFT-v2.1 base pass) and the helpers |
| `expected_rows.json` | what the rows stage must build |
| `stage_rows.sbatch` | CPU: build both arms' rows, check them, row gate |
| `stage_train.sbatch` | one link of one arm's pilot, or its smoke |
| `stage_seal.sbatch` | CPU: the end of an arm's chain |
| `stage_eval.sbatch` | one arm on one set of cases |
| `submit_cell.sh`, `status_cell.sh`, `deploy_from_windows.sh` | submit, read, deploy the source |
| `compare_arms.py` | the two arms side by side |
| `test_cell.py` | the comparison, the scripts' wiring, a dry run of the submission against stand-ins |

Tests: `python -m pytest psse_env/minimal/test_compact_format.py research/minimal_env/test_format_rows.py
research/hpc/sft_v22_format_20261226/test_cell.py psse_env/sft/tests/test_research_cli.py`.

The job scripts have not run on the cluster: the smoke is their first run.
