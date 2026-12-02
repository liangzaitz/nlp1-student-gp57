# Manual Snellius batches

The project notebook writes one array script per stage under this directory,
in a subdirectory named after the experiment directory. Generate scripts on
Snellius so their repository and shared-results paths are correct. Nothing
submits automatically.

1. Install root requirements and `part3/requirements.txt`; use Qwen2.5-0.5B-Instruct.
2. Set `HF_HOME` to shared project/scratch storage and cache model weights once.
3. Set `PROJECT3_RUN` to the fresh shared `qwen-seed0` experiment directory before opening Jupyter.
4. Run notebook sections in order. Submit each printed `sbatch` command manually.
5. Finish a training array before its prediction array. Alternatively submit the
   prediction script with `--dependency=afterok:TRAIN_ARRAY_ID`.
6. Run the accounting cell on a login node after completion, then select and plan
   the next stage. Human-review CSV files precede robustness evaluation.

Each task requests one GPU, four CPUs and 64 GB host memory by default. Change
settings in the notebook before preparing a new experiment. `%8` limits each
array to eight concurrent tasks; your account's allocation still governs jobs.
`PROJECT_PYTHON` may select another GPU environment; otherwise scripts use the
repository's `.venv/bin/python`. Model caches, results and adapters must be
visible on every compute node. The GPU environment must have a CUDA build of
PyTorch compatible with the Snellius modules; the local CPU test environment
cannot run the Qwen jobs.

Each run stores `job.pkl`, `result.pkl`, and training or prediction artifacts.
Array stdout/stderr is saved under the experiment's `slurm/` directory. Failed
tasks have no completion result, so rerun only failed indices with
`sbatch --array=INDEX_LIST script.sh`. Completed tasks are skipped; duplicate
concurrent submissions cannot write the same task. Re-running a failed training
starts a fresh adapter rather than silently resuming a partial checkpoint.

The older tutorial shell scripts remain reference material. Use the generated
SNLI arrays for this project; they replace the tutorial's account-specific paths.
