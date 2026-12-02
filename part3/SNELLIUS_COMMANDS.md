# Running Project 3 on Snellius

Run these commands **stage by stage**, waiting where indicated. Replace
`YOUR_USERNAME` and `/path/to/your/gpu-venv` with your own details. The commands
assume the repository is at `~/nlp1-student-gp57` on Snellius and use an experiment
directory named `qwen-seed0` (Qwen2.5-0.5B-Instruct, seed 0).

GPU work runs through `sbatch`. Preparation, planning, selection, and accounting
commands run on the login node. Generated scripts use the paths of the machine
where they were generated, so generate them on Snellius.

## 1. Transfer the implementation from your local computer

From your **local repository root**, copy the updated Part 3 files into the
existing Snellius checkout. This works even before committing the local changes.

```bash
rsync -av \
  --exclude 'results/' \
  --exclude '__pycache__/' \
  --exclude '.ipynb_checkpoints/' \
  --exclude 'batch scripts/*/' \
  part3/ YOUR_USERNAME@snellius.surf.nl:~/nlp1-student-gp57/part3/
```

Generated local batch scripts are excluded because they contain local paths.
If the implementation has already been committed and pushed, you can instead
update the `project3` branch in your Snellius checkout.

## 2. Log in and set up the environment

Use your existing **CUDA-enabled** Python environment. The active backbone is
`Qwen/Qwen2.5-0.5B-Instruct`, using seed 0 throughout.

```bash
ssh YOUR_USERNAME@snellius.surf.nl

cd ~/nlp1-student-gp57
source /path/to/your/gpu-venv/bin/activate

python -m pip install -r requirements.txt -r part3/requirements.txt

export PROJECT_PYTHON="$(command -v python)"
export PROJECT3_RUN="/scratch-shared/$USER/project3/qwen-seed0"
export HF_HOME="/scratch-shared/$USER/huggingface"

mkdir -p "$PROJECT3_RUN" "$HF_HOME"

hf download Qwen/Qwen2.5-0.5B-Instruct
```

The model cache and experiment directory must be visible to the compute nodes.
Keep copies of results you need beyond the scratch storage retention period.

Define these shortcuts in the same terminal:

```bash
p3() {
    "$PROJECT_PYTHON" -m part3.experiment --root "$PROJECT3_RUN" "$@"
}

P3_SCRIPTS="$PWD/part3/batch scripts/qwen-seed0"
```

After reconnecting, activate the environment and repeat the exports and shortcut
definitions. Installation and downloading need not be repeated
when they are already available.

If your course requires a specific account or reservation, add its supplied
`--account=...` or `--reservation=...` option to **each** `sbatch` command below.

Use this new run directory even if you previously prepared `main`. Old `main`
artifacts and scripts retain the previous Llama/two-seed configuration.
The pilot now contains ten tasks, and CV contains 45 training tasks.

## 3. Prepare the data and submit the pilot

```bash
p3 prepare
p3 plan pilot
sbatch "$P3_SCRIPTS/pilot.sh"
```

Monitor progress:

```bash
squeue -u "$USER"
p3 status
```

**Wait until all pilot tasks finish successfully**, then freeze the pilot choices:

```bash
p3 select pilot
```

## 4. Submit prompting and parallel cross-validation

```bash
p3 plan prompts
p3 plan cv_train
p3 plan cv_predict

sbatch "$P3_SCRIPTS/prompts.sh"

P3_CV_JOB=$(sbatch --parsable "$P3_SCRIPTS/cv_train.sh")

sbatch --dependency=afterok:"$P3_CV_JOB" \
  "$P3_SCRIPTS/cv_predict.sh"
```

Each array permits up to eight simultaneous tasks by default, using one GPU per
task. This cap applies **per array**, not to the total of all submitted arrays.
Actual concurrency depends on your allocation and available resources.

Prompting can run alongside training. The dependency makes CV prediction wait
until the entire CV training array succeeds.

**Wait until prompting and CV predictions finish successfully**, then collect
completed-job runtimes and shortlist the configurations:

```bash
p3 accounting
p3 select cv
```

## 5. Submit dev tuning

```bash
p3 plan dev_train
p3 plan dev_predict

P3_DEV_JOB=$(sbatch --parsable "$P3_SCRIPTS/dev_train.sh")

sbatch --dependency=afterok:"$P3_DEV_JOB" \
  "$P3_SCRIPTS/dev_predict.sh"
```

**Wait until dev predictions finish successfully**, then select alpha and epoch
and submit temperature evaluation:

```bash
p3 accounting
p3 select dev

p3 plan temperature
sbatch "$P3_SCRIPTS/temperature.sh"
```

**Wait until temperature evaluation finishes successfully**, then freeze the
final model configuration:

```bash
p3 accounting
p3 select final
```

## 6. Submit final test and the training-size comparison

```bash
p3 plan test
sbatch "$P3_SCRIPTS/test.sh"

p3 plan side_train
p3 plan side_predict

P3_SIDE_JOB=$(sbatch --parsable "$P3_SCRIPTS/side_train.sh")

sbatch --dependency=afterok:"$P3_SIDE_JOB" \
  "$P3_SCRIPTS/side_predict.sh"
```

After completion, refresh accounting:

```bash
p3 accounting
p3 status
```

## 7. Prepare and review robustness data

Follow **section 8 of [project.ipynb](project.ipynb)** using the same
`PROJECT3_RUN`. It prepares MNLI and negation candidates and generates the DIPPER
instruction-paraphrase batch. Submit the printed command and wait for completion.

Review `reviews/instructions.csv` and `reviews/negation.csv` under the experiment
directory. Mark every `approved` cell `yes` or `no`, add rejection reasons, and
give accepted negation edits their validated canonical labels. Then freeze the
reviews in the notebook and submit its generated robustness batch.

After robustness prediction finishes, run the notebook's analysis cells to create
the tables and figures. Do not change model settings based on final test or
robustness outcomes.

## Monitoring and retry commands

```bash
# Experiment progress and failed task indices
p3 status

# Queued and running jobs
squeue -u "$USER"

# Collect completed-job accounting and available job-statistics reports
p3 accounting

# Example: retry failed CV training tasks 3 and 17
sbatch --array=3,17 "$P3_SCRIPTS/cv_train.sh"

# Cancel a particular job or array; replace JOB_ID
scancel JOB_ID
```

Completed tasks are skipped; a failed training task starts a fresh adapter when
retried. If a training array fails, a prediction array waiting on its original
`afterok` dependency will not start. Cancel that waiting prediction array, finish
the failed training tasks, then resubmit the prediction script.

Per-task stdout and stderr are in `$PROJECT3_RUN/slurm/`. Predictions, adapters,
and run metadata are in `$PROJECT3_RUN/runs/`; collected resource reports are in
`$PROJECT3_RUN/accounting/`.
