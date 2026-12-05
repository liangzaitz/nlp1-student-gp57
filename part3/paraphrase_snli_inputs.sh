#!/bin/bash
#SBATCH --job-name=paraphrase_snli
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=paraphrase_snli_%j.out
#SBATCH --error=paraphrase_snli_%j.err

set -euo pipefail

cd "${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}"

scratch="/scratch-shared/$USER"
export PROJECT3_RUN="${PROJECT3_RUN:-$scratch/project3/qwen-r816}"
export HF_HOME="${HF_HOME:-$scratch/.cache/huggingface}"
export NLTK_DATA="${NLTK_DATA:-$scratch/nltk_data}"
export PYTHONUNBUFFERED=1

if [[ -z "${PROJECT_PYTHON:-}" && -z "${VIRTUAL_ENV:-}" && -x "$scratch/venv314/bin/python" ]]; then
    PROJECT_PYTHON="$scratch/venv314/bin/python"
fi

nvidia-smi
"${PROJECT_PYTHON:-python3}" -m part3.paraphrase_snli_inputs "$@"
