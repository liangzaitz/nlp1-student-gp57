#!/bin/bash
#SBATCH --job-name=paraphrase_snli
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/scur0565/project3/qwen-r816/slurm/paraphrase_%j.out
#SBATCH --error=/scratch-shared/scur0565/project3/qwen-r816/slurm/paraphrase_%j.err

set -euo pipefail

PROJECT_HOME=/scratch-shared/scur0565/nlp1-student-gp57
cd "$PROJECT_HOME"

source /scratch-shared/scur0565/venv314/bin/activate
export HF_HOME=/scratch-shared/scur0565/.cache/huggingface
export NLTK_DATA=/scratch-shared/scur0565/nltk_data
export PYTHONUNBUFFERED=1

nvidia-smi
python3 -m part3.paraphrase_snli_inputs
