# Project 3: SNLI with Qwen and LoRA

Open [project.ipynb](project.ipynb). The design is in [project3.md](project3.md).
The notebook prepares data, writes Slurm arrays, and produces tables and figures
from saved results. It does not submit jobs or run GPU training itself.

For the step-by-step terminal commands, see [SNELLIUS_COMMANDS.md](SNELLIUS_COMMANDS.md).

## Run on Snellius

```bash
# Activate your CUDA-enabled environment first.
python -m pip install -r requirements.txt -r part3/requirements.txt
export HF_HOME=/path/to/shared/model-cache
export PROJECT3_RUN=/path/to/shared/project3/qwen-seed0
export PROJECT_PYTHON=/path/to/gpu-environment/bin/python
jupyter lab part3/project.ipynb
```

Use `Qwen/Qwen2.5-0.5B-Instruct` for prompting and LoRA, with seed 0 only.
Cache its weights once before submitting concurrent arrays. Use a distinct experiment directory
name for each configuration. Paths must be shared between login/compute nodes.
Follow the notebook cells and manually submit the printed commands. The generated
scripts live in [batch scripts](<batch scripts/README.md>).

The stages are:

| Stage | Tasks | Next step |
| --- | ---: | --- |
| Pilot | 9 decoding runs + 1 training fit | Freeze decoding and CV epochs |
| Prompt comparison | 16 prediction jobs | Compare zero/one/three-shot prompts |
| LoRA CV | 45 fits, then 45 prediction jobs | Collect accounting and shortlist two ranks |
| Dev training | 6 fits | Save every epoch's adapter |
| Dev prediction | 6 × maximum epochs, plus 2 baseline runs | Select alpha and epoch |
| Temperature | 6 prediction jobs | Freeze final model configuration |
| Data-size side experiment | 4 fits and 4 prediction jobs | Compare matched 60k/180k models on dev |
| Final test | 3 prediction jobs | Report three systems, seed 0 |
| Robustness | DIPPER, then reviewed-data prediction jobs | Compare winner and zero-shot baseline |

Training and prediction arrays are separate. Submit predictions after training
finishes, or attach a whole-array `afterok` dependency. Folds and candidates
run independently with one GPU per task. Completed results are skipped; failed
indices can be resubmitted. Each training retry starts fresh.

The training backend adapts the tutorial's `FineTuning` class using Transformers
Trainer instead of TRL so that **only answer tokens contribute to the loss**.
The supplied `Generation` and `DipperParaphraser` classes handle prediction and
instruction paraphrases. The old account-specific `.sh` scripts are tutorial
references; use generated SNLI scripts for this experiment.

Use a fresh `qwen-seed0` run directory. Previous `main` results have frozen
Llama/two-seed settings and must stay separate. One CV pass reports fold variation
but cannot establish seed sensitivity. The 60k/180k samples, rank/learning-rate
grid, dev/test separation, and manual batch submission protocol are retained.

## Saved files

Under `PROJECT3_RUN`: `data.pkl`, `config.pkl`, `plans/`, `selected/`, `runs/`,
`slurm/`, `accounting/`, `analysis/`, `figures/`, and `reviews/`. Adapters/tokenizers
use native Hugging Face formats; tables, predictions, and run metadata use pickle.
Use trusted local pickle files only. Generated artifacts are ignored by Git.

Collect `sacct` after jobs finish. Selection compares accuracy and actual elapsed
training-job time on matching allocations. Failed attempts count toward the total
experiment budget. `job-statistics` reports are retained where that command is
available; GPU-memory figures are supporting information. No composite score or
SBU calculation is required.

Before robustness prediction, manually validate instruction paraphrases and
negation edits in the two review CSVs. Mark decisions `yes`/`no`, provide canonical
revised labels for accepted negation edits, and freeze the reviewed datasets in
the notebook. The code cannot automatically establish semantic correctness.

## Local verification

```bash
.venv/bin/python -m unittest discover -s part3/tests -v
```

Tests use synthetic data and a tiny randomly initialised Qwen on CPU, without
model downloads. They check data isolation, matched demonstrations, all stage
counts and selection rules, strict labels, completion-only training, frozen base
weights, and adapter saving/reloading. They do not measure the real Qwen model's
accuracy, GPU memory requirements, or Snellius performance. Use the GPU pilot to
check batch size and wall-time requests before the full arrays.
