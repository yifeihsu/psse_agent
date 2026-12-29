# Change of the attention kernel of the SFT-v2.2 passes (2026-12-29)

Both passes of `research/hpc/sft_v22_20261228` train with the stock attention kernel. The float32 check
(`research/hpc/float32_check_20261228`) found the windowed kernel the same computation inside the model, at about
two thirds of a step's time. The user's word of 2026-12-29: rehearse a stock-to-windowed resume on one card now, and
switch the passes once the control arm has ended.

Work directory on torch: `/scratch/yx3882/kernel_switch_20261229` (its own clone of the source). Job names `ksw-*`.

## How a pass takes its kernel

A training link reads `out/pass_kernel.txt` of the pass cell once, when it starts (`cell.env`, `resolve_kernel`), and
passes that kernel to the trainer. The file is the same for both arms. The trainer compares nothing about the kernel
when it resumes from a checkpoint. So the change is one line in one file, and it reaches an arm at its next link
start. `set_pass_kernel.sh` holds the one function that writes the file (beside it, then renamed over it).

## The rehearsal: `stage_rehearsal.sbatch`

One job on one card, about 20 minutes, the pass's own trainer call on the smoke's 32 rows of the main arm (four rows
a step, as two cards with accumulation 2):

| run | what |
|---|---|
| `switched/first` | the kernel file names stock: steps 1 to 4 from the base model |
| `switched/resumed` | the kernel file is rewritten with `set_pass_kernel`, and the same folder is started again from its newest complete checkpoint: steps 5 to 8 with the windowed kernel |
| `reference/reference` | a copy of the folder as `first` left it, started again with the stock kernel: steps 5 to 8 |

`rehearsal_report.py` writes `out/report.md`, `out/report.json` and, when every check holds, `out/rehearsal.ok`:
the next start went on from step 4 and trained steps 5 to 8, with the windowed kernel, along the same learning-rate
schedule, with Adam's step count carried over, to an adapter that passed the trainer's reload check. The losses are
shown step by step against the reference and held to one coarse line (0.5), which is not a bound on noise.

What it does not cover: two cards, the pass's own rows, a change later than a pass's first steps. The link script
itself is covered by the local dry run in `test_kernel_switch.py` (a control that ends, a main link cut on the stock
kernel, the switch, the next main link on the windowed kernel).

## The switch: `stage_switch.sbatch`

One CPU for minutes. `submit_switch.sh` queues it `afterok` behind the control's seal job (`v22-seal-classic`), so it
runs when the control has its receipt. It rewrites `out/pass_kernel.txt` of the pass cell from `stock` to
`sdpa_windowed` and appends a line to `out/kernel_changes.txt` there. It changes nothing unless the rehearsal
passed, the control has its receipt, the main arm's chain has not failed, and the file names `stock`. A running
link is not touched; the main arm changes at its next link start, and that link's log says `attention kernel
sdpa_windowed` and the checkpoint it resumes from.

The main arm's receipt will name the kernel of its last link. `out/kernel_changes.txt` is the record of the change.

## Commands

    bash research/hpc/kernel_switch_20261229/deploy_from_windows.sh <commit>          # from Windows
    bash /scratch/yx3882/kernel_switch_20261229/source/research/hpc/kernel_switch_20261229/submit_rehearsal.sh
    bash /scratch/yx3882/kernel_switch_20261229/source/research/hpc/kernel_switch_20261229/submit_switch.sh

Tests: `python -m pytest research/hpc/kernel_switch_20261229/test_kernel_switch.py`.
